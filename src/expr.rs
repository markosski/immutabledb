use crate::bitmap::Bitmap;
use crate::query::CompareOp;
use crate::segment::{ColumnData, DictCodes, Segment};
use crate::storage::{ColumnType, TableSchema, civil_from_days};
use crate::zonemap::{ColumnZoneMap, SegmentZoneMap};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

/// Calendar / clock field extracted by `EXTRACT(part FROM expr)` or MySQL-style aliases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DatePart {
    Year,
    Month,
    Day,
    Hour,
    Minute,
    Second,
}

impl DatePart {
    /// Numeric tag passed to CUDA `extract_civil_part` / `extract_ts_part` helpers.
    pub fn cuda_code(self) -> i32 {
        match self {
            DatePart::Year => 0,
            DatePart::Month => 1,
            DatePart::Day => 2,
            DatePart::Hour => 3,
            DatePart::Minute => 4,
            DatePart::Second => 5,
        }
    }
}

/// Internal storage unit of a temporal expression input to `EXTRACT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TemporalUnit {
    /// Days since 1970-01-01 (`DATE`, stored as `i32`).
    Days,
    /// Seconds since 1970-01-01 00:00:00 UTC (`TIMESTAMP`, stored as `i64`).
    Seconds,
}

/// Extract a calendar/clock component from a `DATE` (days) or `TIMESTAMP` (seconds) value.
#[inline]
pub fn extract_temporal_part(val: i64, unit: TemporalUnit, part: DatePart) -> i64 {
    match unit {
        TemporalUnit::Days => match part {
            DatePart::Hour | DatePart::Minute | DatePart::Second => 0,
            DatePart::Year | DatePart::Month | DatePart::Day => {
                let (y, m, d) = civil_from_days(val as i32);
                match part {
                    DatePart::Year => i64::from(y),
                    DatePart::Month => i64::from(m),
                    DatePart::Day => i64::from(d),
                    _ => unreachable!(),
                }
            }
        },
        TemporalUnit::Seconds => match part {
            DatePart::Hour => val.rem_euclid(86_400) / 3_600,
            DatePart::Minute => (val.rem_euclid(86_400) % 3_600) / 60,
            DatePart::Second => val.rem_euclid(60),
            DatePart::Year | DatePart::Month | DatePart::Day => {
                let days = val.div_euclid(86_400) as i32;
                let (y, m, d) = civil_from_days(days);
                match part {
                    DatePart::Year => i64::from(y),
                    DatePart::Month => i64::from(m),
                    DatePart::Day => i64::from(d),
                    _ => unreachable!(),
                }
            }
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl ArithOp {
    pub fn cuda_symbol(self) -> &'static str {
        match self {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            ArithOp::Div => "/",
        }
    }
}

/// Boolean condition inside `CASE WHEN <cond> THEN <expr> ... ELSE <expr> END`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaseCond {
    Cmp {
        left: Box<Expr>,
        op: CompareOp,
        right: Box<Expr>,
        high: Option<Box<Expr>>,
    },
    And(Vec<CaseCond>),
    Or(Vec<CaseCond>),
    Not(Box<CaseCond>),
}

impl CaseCond {
    pub fn referenced_columns(&self, out: &mut Vec<String>) {
        match self {
            CaseCond::Cmp {
                left, right, high, ..
            } => {
                left.referenced_columns(out);
                right.referenced_columns(out);
                if let Some(h) = high {
                    h.referenced_columns(out);
                }
            }
            CaseCond::And(cs) | CaseCond::Or(cs) => {
                for c in cs {
                    c.referenced_columns(out);
                }
            }
            CaseCond::Not(inner) => inner.referenced_columns(out),
        }
    }

    fn normalize(
        &self,
        schema: &TableSchema,
        params: &[i64],
        col_names: &mut Vec<String>,
        col_types: &mut Vec<ColumnType>,
        col_index: &mut HashMap<String, usize>,
        consts: &mut Vec<i64>,
    ) -> Result<NormalizedCaseCond, String> {
        match self {
            CaseCond::Cmp {
                left,
                op,
                right,
                high,
            } => Ok(NormalizedCaseCond::Cmp {
                left: Box::new(left.normalize(
                    schema, params, col_names, col_types, col_index, consts,
                )?),
                op: *op,
                right: Box::new(right.normalize(
                    schema, params, col_names, col_types, col_index, consts,
                )?),
                high: match high {
                    Some(h) => Some(Box::new(h.normalize(
                        schema, params, col_names, col_types, col_index, consts,
                    )?)),
                    None => None,
                },
            }),
            CaseCond::And(cs) => Ok(NormalizedCaseCond::And(
                cs.iter()
                    .map(|c| c.normalize(schema, params, col_names, col_types, col_index, consts))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            CaseCond::Or(cs) => Ok(NormalizedCaseCond::Or(
                cs.iter()
                    .map(|c| c.normalize(schema, params, col_names, col_types, col_index, consts))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            CaseCond::Not(inner) => Ok(NormalizedCaseCond::Not(Box::new(
                inner.normalize(schema, params, col_names, col_types, col_index, consts)?,
            ))),
        }
    }

    fn normalize_with_dummy_params(
        &self,
        schema: &TableSchema,
        col_names: &mut Vec<String>,
        col_types: &mut Vec<ColumnType>,
        col_index: &mut HashMap<String, usize>,
        consts: &mut Vec<i64>,
    ) -> Result<NormalizedCaseCond, String> {
        match self {
            CaseCond::Cmp {
                left,
                op,
                right,
                high,
            } => Ok(NormalizedCaseCond::Cmp {
                left: Box::new(left.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?),
                op: *op,
                right: Box::new(right.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?),
                high: match high {
                    Some(h) => Some(Box::new(h.normalize_with_dummy_params(
                        schema, col_names, col_types, col_index, consts,
                    )?)),
                    None => None,
                },
            }),
            CaseCond::And(cs) => Ok(NormalizedCaseCond::And(
                cs.iter()
                    .map(|c| {
                        c.normalize_with_dummy_params(
                            schema, col_names, col_types, col_index, consts,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            CaseCond::Or(cs) => Ok(NormalizedCaseCond::Or(
                cs.iter()
                    .map(|c| {
                        c.normalize_with_dummy_params(
                            schema, col_names, col_types, col_index, consts,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            CaseCond::Not(inner) => Ok(NormalizedCaseCond::Not(Box::new(
                inner.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?,
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Expr {
    Column(String),
    Literal(i64),
    /// 1-indexed prepared statement parameter (`$1`, `$2`, ...).
    Param(usize),
    Binary {
        left: Box<Expr>,
        op: ArithOp,
        right: Box<Expr>,
    },
    Extract {
        part: DatePart,
        unit: TemporalUnit,
        expr: Box<Expr>,
    },
    Case {
        whens: Vec<(CaseCond, Expr)>,
        else_expr: Box<Expr>,
    },
}

impl Expr {
    /// Returns the single column name if this expression is a simple `Expr::Column`.
    pub fn as_simple_column(&self) -> Option<&str> {
        match self {
            Expr::Column(name) => Some(name.as_str()),
            _ => None,
        }
    }

    /// Collect all referenced column names (preserving order, deduplicated).
    pub fn referenced_columns(&self, out: &mut Vec<String>) {
        match self {
            Expr::Column(name) => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Expr::Literal(_) | Expr::Param(_) => {}
            Expr::Binary { left, right, .. } => {
                left.referenced_columns(out);
                right.referenced_columns(out);
            }
            Expr::Extract { expr, .. } => expr.referenced_columns(out),
            Expr::Case { whens, else_expr } => {
                for (cond, then_expr) in whens {
                    cond.referenced_columns(out);
                    then_expr.referenced_columns(out);
                }
                else_expr.referenced_columns(out);
            }
        }
    }

    /// Compute conservative `(min, max)` integer bounds for this expression given a segment zone map.
    /// Used to qualify computed `GROUP BY` keys (e.g. `YEAR(EventDate)`, `MONTH(EventDate)`, constants)
    /// for direct-index / shared-memory perfect-hash aggregation.
    pub fn zone_map_bounds(&self, zm: &SegmentZoneMap) -> Option<(i64, i64)> {
        if zm.num_rows == 0 {
            return None;
        }
        match self {
            Expr::Column(name) => match zm.columns.get(name)? {
                ColumnZoneMap::Int { min, max } => {
                    Some((i64::try_from(*min).ok()?, i64::try_from(*max).ok()?))
                }
                ColumnZoneMap::SignedInt { min, max } => Some((*min, *max)),
                ColumnZoneMap::Bool { has_false, has_true } => {
                    let lo = if *has_false { 0 } else { 1 };
                    let hi = if *has_true { 1 } else { 0 };
                    Some((lo, hi))
                }
                ColumnZoneMap::DictString { .. } => None,
            },
            Expr::Literal(v) => Some((*v, *v)),
            Expr::Param(_) => None,
            Expr::Extract { part, unit, expr } => match part {
                DatePart::Year => {
                    let (lo, hi) = expr.zone_map_bounds(zm)?;
                    let y_lo = extract_temporal_part(lo, *unit, DatePart::Year);
                    let y_hi = extract_temporal_part(hi, *unit, DatePart::Year);
                    Some((y_lo.min(y_hi), y_lo.max(y_hi)))
                }
                DatePart::Month => Some((1, 12)),
                DatePart::Day => Some((1, 31)),
                DatePart::Hour => match unit {
                    TemporalUnit::Days => Some((0, 0)),
                    TemporalUnit::Seconds => Some((0, 23)),
                },
                DatePart::Minute | DatePart::Second => match unit {
                    TemporalUnit::Days => Some((0, 0)),
                    TemporalUnit::Seconds => Some((0, 59)),
                },
            },
            Expr::Binary { left, op, right } => {
                let (l_lo, l_hi) = left.zone_map_bounds(zm)?;
                let (r_lo, r_hi) = right.zone_map_bounds(zm)?;
                match op {
                    ArithOp::Add => Some((l_lo.checked_add(r_lo)?, l_hi.checked_add(r_hi)?)),
                    ArithOp::Sub => Some((l_lo.checked_sub(r_hi)?, l_hi.checked_sub(r_lo)?)),
                    ArithOp::Mul | ArithOp::Div => None,
                }
            }
            Expr::Case { whens, else_expr } => {
                let (mut lo, mut hi) = else_expr.zone_map_bounds(zm)?;
                for (_, then_expr) in whens {
                    let (t_lo, t_hi) = then_expr.zone_map_bounds(zm)?;
                    lo = lo.min(t_lo);
                    hi = hi.max(t_hi);
                }
                Some((lo, hi))
            }
        }
    }

    /// Normalize this expression into a schema-typed `ExprShape` (for Tier 2 NVRTC cache lookup)
    /// plus concrete bound column names and runtime `i64` constants.
    pub fn bind(
        &self,
        agg_kind: AggKind,
        schema: &TableSchema,
        params: &[i64],
    ) -> Result<BoundExpr, String> {
        let mut col_names = Vec::new();
        let mut col_types = Vec::new();
        let mut col_index = HashMap::new();
        let mut consts = Vec::new();

        let body = self.normalize(
            schema,
            params,
            &mut col_names,
            &mut col_types,
            &mut col_index,
            &mut consts,
        )?;

        Ok(BoundExpr {
            shape: ExprShape {
                col_types,
                num_consts: consts.len(),
                agg_kind,
                body,
            },
            col_names,
            consts,
        })
    }

    /// Normalize shape only (using `0` placeholders for `Param` slots) — used during `PREPARE`
    /// so Tier 2 NVRTC kernels can be eagerly compiled before runtime parameters are known!
    pub fn shape_for_prepare(
        &self,
        agg_kind: AggKind,
        schema: &TableSchema,
    ) -> Result<ExprShape, String> {
        let mut col_names = Vec::new();
        let mut col_types = Vec::new();
        let mut col_index = HashMap::new();
        let mut consts = Vec::new();

        let body = self.normalize_with_dummy_params(
            schema,
            &mut col_names,
            &mut col_types,
            &mut col_index,
            &mut consts,
        )?;

        Ok(ExprShape {
            col_types,
            num_consts: consts.len(),
            agg_kind,
            body,
        })
    }

    fn normalize(
        &self,
        schema: &TableSchema,
        params: &[i64],
        col_names: &mut Vec<String>,
        col_types: &mut Vec<ColumnType>,
        col_index: &mut HashMap<String, usize>,
        consts: &mut Vec<i64>,
    ) -> Result<NormalizedExpr, String> {
        match self {
            Expr::Column(name) => {
                if let Some(&idx) = col_index.get(name) {
                    Ok(NormalizedExpr::Col(idx))
                } else {
                    let spec = schema
                        .columns
                        .iter()
                        .find(|c| c.name == *name)
                        .ok_or_else(|| format!("unknown column in expression: '{name}'"))?;
                    let idx = col_names.len();
                    col_names.push(name.clone());
                    col_types.push(spec.col_type);
                    col_index.insert(name.clone(), idx);
                    Ok(NormalizedExpr::Col(idx))
                }
            }
            Expr::Literal(v) => {
                let idx = consts.len();
                consts.push(*v);
                Ok(NormalizedExpr::Const(idx))
            }
            Expr::Param(p) => {
                if *p == 0 || *p > params.len() {
                    return Err(format!(
                        "missing parameter ${p} (provided {} params)",
                        params.len()
                    ));
                }
                let idx = consts.len();
                consts.push(params[*p - 1]);
                Ok(NormalizedExpr::Const(idx))
            }
            Expr::Binary { left, op, right } => Ok(NormalizedExpr::Binary {
                left: Box::new(left.normalize(
                    schema, params, col_names, col_types, col_index, consts,
                )?),
                op: *op,
                right: Box::new(right.normalize(
                    schema, params, col_names, col_types, col_index, consts,
                )?),
            }),
            Expr::Extract { part, unit, expr } => Ok(NormalizedExpr::Extract {
                part: *part,
                unit: *unit,
                expr: Box::new(expr.normalize(
                    schema, params, col_names, col_types, col_index, consts,
                )?),
            }),
            Expr::Case { whens, else_expr } => {
                let norm_whens = whens
                    .iter()
                    .map(|(cond, then_e)| {
                        let nc = cond.normalize(
                            schema, params, col_names, col_types, col_index, consts,
                        )?;
                        let nt = then_e.normalize(
                            schema, params, col_names, col_types, col_index, consts,
                        )?;
                        Ok((nc, nt))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let norm_else = Box::new(else_expr.normalize(
                    schema, params, col_names, col_types, col_index, consts,
                )?);
                Ok(NormalizedExpr::Case {
                    whens: norm_whens,
                    else_expr: norm_else,
                })
            }
        }
    }

    fn normalize_with_dummy_params(
        &self,
        schema: &TableSchema,
        col_names: &mut Vec<String>,
        col_types: &mut Vec<ColumnType>,
        col_index: &mut HashMap<String, usize>,
        consts: &mut Vec<i64>,
    ) -> Result<NormalizedExpr, String> {
        match self {
            Expr::Column(name) => {
                if let Some(&idx) = col_index.get(name) {
                    Ok(NormalizedExpr::Col(idx))
                } else {
                    let spec = schema
                        .columns
                        .iter()
                        .find(|c| c.name == *name)
                        .ok_or_else(|| format!("unknown column in expression: '{name}'"))?;
                    let idx = col_names.len();
                    col_names.push(name.clone());
                    col_types.push(spec.col_type);
                    col_index.insert(name.clone(), idx);
                    Ok(NormalizedExpr::Col(idx))
                }
            }
            Expr::Literal(v) => {
                let idx = consts.len();
                consts.push(*v);
                Ok(NormalizedExpr::Const(idx))
            }
            Expr::Param(_) => {
                let idx = consts.len();
                consts.push(0);
                Ok(NormalizedExpr::Const(idx))
            }
            Expr::Binary { left, op, right } => Ok(NormalizedExpr::Binary {
                left: Box::new(left.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?),
                op: *op,
                right: Box::new(right.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?),
            }),
            Expr::Extract { part, unit, expr } => Ok(NormalizedExpr::Extract {
                part: *part,
                unit: *unit,
                expr: Box::new(expr.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?),
            }),
            Expr::Case { whens, else_expr } => {
                let norm_whens = whens
                    .iter()
                    .map(|(cond, then_e)| {
                        let nc = cond.normalize_with_dummy_params(
                            schema, col_names, col_types, col_index, consts,
                        )?;
                        let nt = then_e.normalize_with_dummy_params(
                            schema, col_names, col_types, col_index, consts,
                        )?;
                        Ok((nc, nt))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let norm_else = Box::new(else_expr.normalize_with_dummy_params(
                    schema, col_names, col_types, col_index, consts,
                )?);
                Ok(NormalizedExpr::Case {
                    whens: norm_whens,
                    else_expr: norm_else,
                })
            }
        }
    }
}

/// Unbound `GROUP BY` key expression (column, arithmetic expression, constant, or `EXTRACT`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GroupKeyExpr {
    pub expr: Expr,
}

impl GroupKeyExpr {
    pub fn column(name: impl Into<String>) -> Self {
        Self {
            expr: Expr::Column(name.into()),
        }
    }

    pub fn new(expr: Expr) -> Self {
        Self { expr }
    }

    pub fn as_simple_column(&self) -> Option<&str> {
        self.expr.as_simple_column()
    }

    pub fn referenced_columns(&self, out: &mut Vec<String>) {
        self.expr.referenced_columns(out);
    }

    pub fn bind(&self, schema: &TableSchema, params: &[i64]) -> Result<BoundGroupKey, String> {
        let mut col_names = Vec::new();
        let mut col_types = Vec::new();
        let mut col_index = HashMap::new();
        let mut consts = Vec::new();

        let body = self.expr.normalize(
            schema,
            params,
            &mut col_names,
            &mut col_types,
            &mut col_index,
            &mut consts,
        )?;

        Ok(BoundGroupKey {
            expr: self.expr.clone(),
            body,
            col_names,
            col_types,
            consts,
        })
    }
}

/// Schema-bound `GROUP BY` key ready for CPU or CUDA evaluation.
#[derive(Debug, Clone)]
pub struct BoundGroupKey {
    pub expr: Expr,
    pub body: NormalizedExpr,
    pub col_names: Vec<String>,
    pub col_types: Vec<ColumnType>,
    pub consts: Vec<i64>,
}

impl BoundGroupKey {
    pub fn as_simple_column(&self) -> Option<&str> {
        self.expr.as_simple_column()
    }

    pub fn zone_map_bounds(&self, zm: &SegmentZoneMap) -> Option<(i64, i64)> {
        self.expr.zone_map_bounds(zm)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AggKind {
    Count,
    Sum,
    Min,
    Max,
    Avg,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormalizedCaseCond {
    Cmp {
        left: Box<NormalizedExpr>,
        op: CompareOp,
        right: Box<NormalizedExpr>,
        high: Option<Box<NormalizedExpr>>,
    },
    And(Vec<NormalizedCaseCond>),
    Or(Vec<NormalizedCaseCond>),
    Not(Box<NormalizedCaseCond>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormalizedExpr {
    Col(usize),
    Const(usize),
    Binary {
        left: Box<NormalizedExpr>,
        op: ArithOp,
        right: Box<NormalizedExpr>,
    },
    Extract {
        part: DatePart,
        unit: TemporalUnit,
        expr: Box<NormalizedExpr>,
    },
    Case {
        whens: Vec<(NormalizedCaseCond, NormalizedExpr)>,
        else_expr: Box<NormalizedExpr>,
    },
}

/// Cache key for Tier 2 NVRTC JIT-compiled CUDA kernels (ADR-0010).
/// Independent of concrete column names and literal constant values.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExprShape {
    pub col_types: Vec<ColumnType>,
    pub num_consts: usize,
    pub agg_kind: AggKind,
    pub body: NormalizedExpr,
}

#[derive(Debug, Clone)]
pub struct BoundExpr {
    pub shape: ExprShape,
    pub col_names: Vec<String>,
    pub consts: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AggValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Null,
}

impl fmt::Display for AggValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AggValue::Int(v) => write!(f, "{v}"),
            AggValue::Float(v) => write!(f, "{v:.4}"),
            AggValue::Bool(b) => write!(f, "{b}"),
            AggValue::Str(s) => write!(f, "{s}"),
            AggValue::Null => write!(f, "NULL"),
        }
    }
}

/// Associative partial-aggregate state that merges cleanly across VRAM (CUDA)
/// and Host-RAM/Disk (CPU) segments (ADR-0008).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialAggState {
    Count(u64),
    Sum { sum: i64, count: u64 },
    Min(Option<i64>),
    Max(Option<i64>),
    MinStr(Option<String>),
    MaxStr(Option<String>),
    Avg { sum: i128, count: u64 },
}

impl PartialAggState {
    pub fn empty(kind: AggKind) -> Self {
        match kind {
            AggKind::Count => PartialAggState::Count(0),
            AggKind::Sum => PartialAggState::Sum { sum: 0, count: 0 },
            AggKind::Min => PartialAggState::Min(None),
            AggKind::Max => PartialAggState::Max(None),
            AggKind::Avg => PartialAggState::Avg { sum: 0, count: 0 },
        }
    }

    pub fn merge(&mut self, other: Self) {
        match (self, other) {
            (PartialAggState::Count(a), PartialAggState::Count(b)) => *a = a.saturating_add(b),
            (
                PartialAggState::Sum { sum: sa, count: ca },
                PartialAggState::Sum { sum: sb, count: cb },
            ) => {
                *sa = sa.wrapping_add(sb);
                *ca = ca.saturating_add(cb);
            }
            (PartialAggState::Min(a), PartialAggState::Min(b)) => {
                *a = match (*a, b) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) => Some(x),
                    (None, Some(y)) => Some(y),
                    (None, None) => None,
                };
            }
            (PartialAggState::Max(a), PartialAggState::Max(b)) => {
                *a = match (*a, b) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    (Some(x), None) => Some(x),
                    (None, Some(y)) => Some(y),
                    (None, None) => None,
                };
            }
            (PartialAggState::MinStr(a), PartialAggState::MinStr(b)) => {
                match (a.as_mut(), b) {
                    (Some(x), Some(y)) => {
                        if y < *x {
                            *x = y;
                        }
                    }
                    (None, Some(y)) => *a = Some(y),
                    _ => {}
                }
            }
            (PartialAggState::MaxStr(a), PartialAggState::MaxStr(b)) => {
                match (a.as_mut(), b) {
                    (Some(x), Some(y)) => {
                        if y > *x {
                            *x = y;
                        }
                    }
                    (None, Some(y)) => *a = Some(y),
                    _ => {}
                }
            }
            (
                PartialAggState::Avg { sum: sa, count: ca },
                PartialAggState::Avg { sum: sb, count: cb },
            ) => {
                *sa = sa.wrapping_add(sb);
                *ca = ca.saturating_add(cb);
            }
            _ => panic!("mismatched PartialAggState variants during merge"),
        }
    }

    pub fn finalize(&self) -> AggValue {
        match self {
            PartialAggState::Count(c) => AggValue::Int(*c as i64),
            PartialAggState::Sum { sum, count } => {
                if *count == 0 {
                    AggValue::Null
                } else {
                    AggValue::Int(*sum)
                }
            }
            PartialAggState::Min(v) | PartialAggState::Max(v) => match *v {
                Some(x) => AggValue::Int(x),
                None => AggValue::Null,
            },
            PartialAggState::MinStr(v) | PartialAggState::MaxStr(v) => match v {
                Some(s) => AggValue::Str(s.clone()),
                None => AggValue::Null,
            },
            PartialAggState::Avg { sum, count } => {
                if *count == 0 {
                    AggValue::Null
                } else {
                    AggValue::Float(*sum as f64 / *count as f64)
                }
            }
        }
    }
}

#[inline]
fn eval_norm_case_cond_row(
    cond: &NormalizedCaseCond,
    cols: &[&ColumnData],
    consts: &[i64],
    row: usize,
) -> bool {
    match cond {
        NormalizedCaseCond::Cmp {
            left,
            op,
            right,
            high,
        } => {
            let l = eval_norm_row(left, cols, consts, row);
            let r = eval_norm_row(right, cols, consts, row);
            match op {
                CompareOp::Eq => l == r,
                CompareOp::Ne => l != r,
                CompareOp::Lt => l < r,
                CompareOp::LtEq => l <= r,
                CompareOp::Gt => l > r,
                CompareOp::GtEq => l >= r,
                CompareOp::Between => {
                    let hi = high
                        .as_ref()
                        .map(|h| eval_norm_row(h, cols, consts, row))
                        .unwrap_or(r);
                    l >= r && l <= hi
                }
            }
        }
        NormalizedCaseCond::And(cs) => cs
            .iter()
            .all(|c| eval_norm_case_cond_row(c, cols, consts, row)),
        NormalizedCaseCond::Or(cs) => cs
            .iter()
            .any(|c| eval_norm_case_cond_row(c, cols, consts, row)),
        NormalizedCaseCond::Not(inner) => !eval_norm_case_cond_row(inner, cols, consts, row),
    }
}

/// Evaluate a `NormalizedExpr` at a single row index.
#[inline]
pub(crate) fn eval_norm_row(
    expr: &NormalizedExpr,
    cols: &[&ColumnData],
    consts: &[i64],
    row: usize,
) -> i64 {
    match expr {
        NormalizedExpr::Col(idx) => match cols[*idx] {
            ColumnData::Bool { bitmap } => bitmap.get(row) as i64,
            ColumnData::U8 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::U16 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::U32 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::U64 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::I8 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::I16 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::I32 { raw, .. } => raw.as_slice()[row] as i64,
            ColumnData::I64 { raw, .. } => raw.as_slice()[row],
            ColumnData::DictString { codes, .. } => i64::from(codes.get_code(row)),
        },
        NormalizedExpr::Const(idx) => consts[*idx],
        NormalizedExpr::Binary { left, op, right } => {
            let l = eval_norm_row(left, cols, consts, row);
            let r = eval_norm_row(right, cols, consts, row);
            match op {
                ArithOp::Add => l.wrapping_add(r),
                ArithOp::Sub => l.wrapping_sub(r),
                ArithOp::Mul => l.wrapping_mul(r),
                ArithOp::Div => {
                    if r == 0 {
                        0
                    } else {
                        l / r
                    }
                }
            }
        }
        NormalizedExpr::Extract { part, unit, expr } => {
            let v = eval_norm_row(expr, cols, consts, row);
            extract_temporal_part(v, *unit, *part)
        }
        NormalizedExpr::Case { whens, else_expr } => {
            for (cond, then_expr) in whens {
                if eval_norm_case_cond_row(cond, cols, consts, row) {
                    return eval_norm_row(then_expr, cols, consts, row);
                }
            }
            eval_norm_row(else_expr, cols, consts, row)
        }
    }
}

/// Batch size for vectorized CPU expression evaluation (matches one 64-row bitmap word).
pub(crate) const EXPR_BATCH: usize = 64;

/// Evaluate a `NormalizedExpr` over a contiguous 64-row slice `[base .. base + 64)` into `out`.
/// Amortizes AST dispatch 64× and enables LLVM SIMD auto-vectorization over the 64-lane loops.
#[inline]
pub(crate) fn eval_norm_batch_contig(
    expr: &NormalizedExpr,
    cols: &[&ColumnData],
    consts: &[i64],
    base: usize,
    out: &mut [i64; EXPR_BATCH],
) {
    match expr {
        NormalizedExpr::Col(idx) => match cols[*idx] {
            ColumnData::Bool { bitmap } => {
                let mut w = bitmap.words()[base >> 6];
                for dst in out.iter_mut() {
                    *dst = (w & 1) as i64;
                    w >>= 1;
                }
            }
            ColumnData::U8 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::U16 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::U32 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::U64 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::I8 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::I16 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::I32 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                for i in 0..EXPR_BATCH {
                    out[i] = src[i] as i64;
                }
            }
            ColumnData::I64 { raw, .. } => {
                let src = &raw[base..base + EXPR_BATCH];
                out.copy_from_slice(src);
            }
            ColumnData::DictString { codes, .. } => match codes {
                DictCodes::U8(raw) => {
                    let src = &raw[base..base + EXPR_BATCH];
                    for i in 0..EXPR_BATCH {
                        out[i] = src[i] as i64;
                    }
                }
                DictCodes::U16(raw) => {
                    let src = &raw[base..base + EXPR_BATCH];
                    for i in 0..EXPR_BATCH {
                        out[i] = src[i] as i64;
                    }
                }
                DictCodes::U32(raw) => {
                    let src = &raw[base..base + EXPR_BATCH];
                    for i in 0..EXPR_BATCH {
                        out[i] = src[i] as i64;
                    }
                }
            },
        },
        NormalizedExpr::Const(idx) => {
            out.fill(consts[*idx]);
        }
        NormalizedExpr::Binary { left, op, right } => {
            let mut rbuf = [0i64; EXPR_BATCH];
            eval_norm_batch_contig(left, cols, consts, base, out);
            eval_norm_batch_contig(right, cols, consts, base, &mut rbuf);
            match op {
                ArithOp::Add => {
                    for i in 0..EXPR_BATCH {
                        out[i] = out[i].wrapping_add(rbuf[i]);
                    }
                }
                ArithOp::Sub => {
                    for i in 0..EXPR_BATCH {
                        out[i] = out[i].wrapping_sub(rbuf[i]);
                    }
                }
                ArithOp::Mul => {
                    for i in 0..EXPR_BATCH {
                        out[i] = out[i].wrapping_mul(rbuf[i]);
                    }
                }
                ArithOp::Div => {
                    for i in 0..EXPR_BATCH {
                        let r = rbuf[i];
                        out[i] = if r == 0 { 0 } else { out[i] / r };
                    }
                }
            }
        }
        NormalizedExpr::Extract { part, unit, expr } => {
            eval_norm_batch_contig(expr, cols, consts, base, out);
            for slot in out.iter_mut() {
                *slot = extract_temporal_part(*slot, *unit, *part);
            }
        }
        NormalizedExpr::Case { whens, else_expr } => {
            for i in 0..EXPR_BATCH {
                let row = base + i;
                let mut matched = false;
                for (cond, then_expr) in whens {
                    if eval_norm_case_cond_row(cond, cols, consts, row) {
                        out[i] = eval_norm_row(then_expr, cols, consts, row);
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    out[i] = eval_norm_row(else_expr, cols, consts, row);
                }
            }
        }
    }
}

/// Evaluate a `NormalizedExpr` over `sel[..len]` active row indices into `out[..len]`.
#[inline]
pub(crate) fn eval_norm_batch_sel(
    expr: &NormalizedExpr,
    cols: &[&ColumnData],
    consts: &[i64],
    sel: &[usize],
    out: &mut [i64; EXPR_BATCH],
) {
    let len = sel.len();
    match expr {
        NormalizedExpr::Col(idx) => match cols[*idx] {
            ColumnData::Bool { bitmap } => {
                for i in 0..len {
                    out[i] = bitmap.get(sel[i]) as i64;
                }
            }
            ColumnData::U8 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::U16 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::U32 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::U64 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::I8 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::I16 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::I32 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]] as i64;
                }
            }
            ColumnData::I64 { raw, .. } => {
                let raw = raw.as_slice();
                for i in 0..len {
                    out[i] = raw[sel[i]];
                }
            }
            ColumnData::DictString { codes, .. } => match codes {
                DictCodes::U8(raw) => {
                    let raw = raw.as_slice();
                    for i in 0..len {
                        out[i] = raw[sel[i]] as i64;
                    }
                }
                DictCodes::U16(raw) => {
                    let raw = raw.as_slice();
                    for i in 0..len {
                        out[i] = raw[sel[i]] as i64;
                    }
                }
                DictCodes::U32(raw) => {
                    let raw = raw.as_slice();
                    for i in 0..len {
                        out[i] = raw[sel[i]] as i64;
                    }
                }
            },
        },
        NormalizedExpr::Const(idx) => {
            out[..len].fill(consts[*idx]);
        }
        NormalizedExpr::Binary { left, op, right } => {
            let mut rbuf = [0i64; EXPR_BATCH];
            eval_norm_batch_sel(left, cols, consts, sel, out);
            eval_norm_batch_sel(right, cols, consts, sel, &mut rbuf);
            match op {
                ArithOp::Add => {
                    for i in 0..len {
                        out[i] = out[i].wrapping_add(rbuf[i]);
                    }
                }
                ArithOp::Sub => {
                    for i in 0..len {
                        out[i] = out[i].wrapping_sub(rbuf[i]);
                    }
                }
                ArithOp::Mul => {
                    for i in 0..len {
                        out[i] = out[i].wrapping_mul(rbuf[i]);
                    }
                }
                ArithOp::Div => {
                    for i in 0..len {
                        let r = rbuf[i];
                        out[i] = if r == 0 { 0 } else { out[i] / r };
                    }
                }
            }
        }
        NormalizedExpr::Extract { part, unit, expr } => {
            eval_norm_batch_sel(expr, cols, consts, sel, out);
            for slot in &mut out[..len] {
                *slot = extract_temporal_part(*slot, *unit, *part);
            }
        }
        NormalizedExpr::Case { whens, else_expr } => {
            for i in 0..len {
                let row = sel[i];
                let mut matched = false;
                for (cond, then_expr) in whens {
                    if eval_norm_case_cond_row(cond, cols, consts, row) {
                        out[i] = eval_norm_row(then_expr, cols, consts, row);
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    out[i] = eval_norm_row(else_expr, cols, consts, row);
                }
            }
        }
    }
}

#[inline]
fn reduce_batch_into(local: &mut PartialAggState, vals: &[i64]) {
    let n = vals.len();
    if n == 0 {
        return;
    }
    match local {
        PartialAggState::Count(cnt) => *cnt += n as u64,
        PartialAggState::Sum { sum, count } => {
            let mut acc = 0i64;
            for &v in vals {
                acc = acc.wrapping_add(v);
            }
            *sum = sum.wrapping_add(acc);
            *count += n as u64;
        }
        PartialAggState::Avg { sum, count } => {
            let mut acc = 0i128;
            for &v in vals {
                acc += i128::from(v);
            }
            *sum = sum.wrapping_add(acc);
            *count += n as u64;
        }
        PartialAggState::Min(cur) => {
            let mut mn = vals[0];
            for &v in &vals[1..] {
                if v < mn {
                    mn = v;
                }
            }
            *cur = Some(cur.map_or(mn, |x| x.min(mn)));
        }
        PartialAggState::Max(cur) => {
            let mut mx = vals[0];
            for &v in &vals[1..] {
                if v > mx {
                    mx = v;
                }
            }
            *cur = Some(cur.map_or(mx, |x| x.max(mx)));
        }
        PartialAggState::MinStr(_) | PartialAggState::MaxStr(_) => {
            unreachable!("string min/max is resolved at segment merge")
        }
    }
}

fn eval_masked_expr_range(
    bound: &BoundExpr,
    cols: &[&ColumnData],
    m_words: &[u64],
    num_rows: usize,
    ws: usize,
    we: usize,
) -> PartialAggState {
    let mut local = PartialAggState::empty(bound.shape.agg_kind);
    let mut sel = [0usize; EXPR_BATCH];
    let mut sel_len = 0usize;
    let mut out = [0i64; EXPR_BATCH];

    for (w, &word) in m_words[ws..we].iter().enumerate() {
        let mut m = word;
        if m == 0 {
            continue;
        }
        let base = (ws + w) * 64;
        if m == u64::MAX && base + 64 <= num_rows {
            eval_norm_batch_contig(&bound.shape.body, cols, &bound.consts, base, &mut out);
            reduce_batch_into(&mut local, &out);
            continue;
        }
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            sel[sel_len] = base + tz;
            sel_len += 1;
            if sel_len == EXPR_BATCH {
                eval_norm_batch_sel(
                    &bound.shape.body,
                    cols,
                    &bound.consts,
                    &sel[..EXPR_BATCH],
                    &mut out,
                );
                reduce_batch_into(&mut local, &out);
                sel_len = 0;
            }
            m &= m - 1;
        }
    }
    if sel_len > 0 {
        eval_norm_batch_sel(
            &bound.shape.body,
            cols,
            &bound.consts,
            &sel[..sel_len],
            &mut out,
        );
        reduce_batch_into(&mut local, &out[..sel_len]);
    }
    local
}

/// Bit-exact vectorized CPU masked expression evaluator (parallel via `rayon`,
/// contiguous 64-row fast path for full words, selection-vector batching for partial words).
pub fn eval_masked_expr_agg_cpu(
    seg: &Segment,
    bound: &BoundExpr,
    mask: &Bitmap,
) -> Result<(PartialAggState, usize), String> {
    let cols: Vec<&ColumnData> = bound
        .col_names
        .iter()
        .map(|name| {
            seg.column(name)
                .ok_or_else(|| format!("missing column '{name}' in segment {}", seg.id))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let raw_bytes: usize = cols.iter().map(|c| c.raw_byte_len()).sum::<usize>() + mask.byte_len();
    let m_words = mask.words();
    let chunk_w = 1024;
    let kind = bound.shape.agg_kind;
    let num_rows = seg.num_rows;

    let state = (0..m_words.len().div_ceil(chunk_w))
        .into_par_iter()
        .map(|c| {
            let ws = c * chunk_w;
            let we = (ws + chunk_w).min(m_words.len());
            eval_masked_expr_range(bound, &cols, m_words, num_rows, ws, we)
        })
        .reduce(
            || PartialAggState::empty(kind),
            |mut a, b| {
                a.merge(b);
                a
            },
        );

    Ok((state, raw_bytes))
}

#[inline(always)]
fn eval_mask_word_fast(mask_slices: &[&[u64]], w: usize, num_rows: usize) -> u64 {
    match mask_slices {
        [] => {
            if (w + 1) * 64 <= num_rows {
                u64::MAX
            } else {
                Bitmap::tail_mask(num_rows)
            }
        }
        [s0] => s0[w],
        [s0, s1] => s0[w] & s1[w],
        [s0, s1, s2] => s0[w] & s1[w] & s2[w],
        [s0, s1, s2, s3] => s0[w] & s1[w] & s2[w] & s3[w],
        many => {
            let mut acc = many[0][w];
            for s in &many[1..] {
                acc &= s[w];
            }
            acc
        }
    }
}

/// Specialized fused single-pass `SUM(col_a * col_b)` (and `AVG`) kernel avoiding
/// intermediate `sel[64]` and `[i64; 64]` stack buffers.
fn try_eval_fused_mul_sum(
    bound: &BoundExpr,
    cols: &[&ColumnData],
    mask_slices: &[&[u64]],
    num_rows: usize,
    ws: usize,
    we: usize,
) -> Option<PartialAggState> {
    if !matches!(bound.shape.agg_kind, AggKind::Sum | AggKind::Avg) {
        return None;
    }
    let NormalizedExpr::Binary {
        left,
        op: ArithOp::Mul,
        right,
    } = &bound.shape.body
    else {
        return None;
    };
    let (NormalizedExpr::Col(li), NormalizedExpr::Col(ri)) = (left.as_ref(), right.as_ref()) else {
        return None;
    };

    macro_rules! fused_mul_loop {
        ($a:expr, $b:expr) => {{
            let a = $a.as_slice();
            let b = $b.as_slice();
            let mut sum = 0i64;
            let mut count = 0u64;
            for w in ws..we {
                let mut m = eval_mask_word_fast(mask_slices, w, num_rows);
                if m == 0 {
                    continue;
                }
                let base = w * 64;
                if m == u64::MAX && base + 64 <= num_rows {
                    let sa = &a[base..base + 64];
                    let sb = &b[base..base + 64];
                    let mut local = 0i64;
                    for i in 0..64 {
                        local = local.wrapping_add((sa[i] as i64).wrapping_mul(sb[i] as i64));
                    }
                    sum = sum.wrapping_add(local);
                    count += 64;
                } else {
                    count += m.count_ones() as u64;
                    while m != 0 {
                        let r = base + m.trailing_zeros() as usize;
                        sum = sum.wrapping_add((a[r] as i64).wrapping_mul(b[r] as i64));
                        m &= m - 1;
                    }
                }
            }
            (sum, count)
        }};
    }

    let (sum, count) = match (cols[*li], cols[*ri]) {
        (ColumnData::U32 { raw: a, .. }, ColumnData::U8 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U8 { raw: a, .. }, ColumnData::U32 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U32 { raw: a, .. }, ColumnData::U16 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U16 { raw: a, .. }, ColumnData::U32 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U32 { raw: a, .. }, ColumnData::U32 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U16 { raw: a, .. }, ColumnData::U8 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U8 { raw: a, .. }, ColumnData::U16 { raw: b, .. }) => fused_mul_loop!(a, b),
        (ColumnData::U8 { raw: a, .. }, ColumnData::U8 { raw: b, .. }) => fused_mul_loop!(a, b),
        _ => return None,
    };

    Some(match bound.shape.agg_kind {
        AggKind::Sum => PartialAggState::Sum { sum, count },
        AggKind::Avg => PartialAggState::Avg {
            sum: i128::from(sum),
            count,
        },
        _ => unreachable!(),
    })
}

/// Single-threaded vectorized CPU masked expression evaluator over a word range `[ws..we)`.
/// `mask_slices`: empty = all rows match; 1 slice = single bitmap; 2+ slices = fused on-the-fly
/// bitwise AND in registers (zero intermediate bitmap allocations).
pub fn eval_masked_expr_agg_cpu_range(
    seg: &Segment,
    bound: &BoundExpr,
    mask_slices: &[&[u64]],
    ws: usize,
    we: usize,
) -> Result<(PartialAggState, usize), String> {
    let cols: Vec<&ColumnData> = bound
        .col_names
        .iter()
        .map(|name| {
            seg.column(name)
                .ok_or_else(|| format!("missing column '{name}' in segment {}", seg.id))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let num_rows = seg.num_rows;
    let raw_bytes: usize = cols.iter().map(|c| c.raw_byte_len()).sum::<usize>();

    if let Some(st) = try_eval_fused_mul_sum(bound, &cols, mask_slices, num_rows, ws, we) {
        return Ok((st, raw_bytes));
    }

    let mut local = PartialAggState::empty(bound.shape.agg_kind);
    let mut sel = [0usize; EXPR_BATCH];
    let mut sel_len = 0usize;
    let mut out = [0i64; EXPR_BATCH];

    for w in ws..we {
        let mut m = eval_mask_word_fast(mask_slices, w, num_rows);
        if m == 0 {
            continue;
        }
        let base = w * 64;
        if m == u64::MAX && base + EXPR_BATCH <= num_rows {
            eval_norm_batch_contig(&bound.shape.body, &cols, &bound.consts, base, &mut out);
            reduce_batch_into(&mut local, &out);
            continue;
        }
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            sel[sel_len] = base + tz;
            sel_len += 1;
            if sel_len == EXPR_BATCH {
                eval_norm_batch_sel(
                    &bound.shape.body,
                    &cols,
                    &bound.consts,
                    &sel[..EXPR_BATCH],
                    &mut out,
                );
                reduce_batch_into(&mut local, &out);
                sel_len = 0;
            }
            m &= m - 1;
        }
    }
    if sel_len > 0 {
        eval_norm_batch_sel(
            &bound.shape.body,
            &cols,
            &bound.consts,
            &sel[..sel_len],
            &mut out,
        );
        reduce_batch_into(&mut local, &out[..sel_len]);
    }

    Ok((local, raw_bytes))
}

/// Single-threaded vectorized CPU masked expression evaluator (used inside
/// morsel-parallel segment workers to avoid nested Rayon barriers).
pub fn eval_masked_expr_agg_cpu_seq(
    seg: &Segment,
    bound: &BoundExpr,
    mask: &Bitmap,
) -> Result<(PartialAggState, usize), String> {
    let cols: Vec<&ColumnData> = bound
        .col_names
        .iter()
        .map(|name| {
            seg.column(name)
                .ok_or_else(|| format!("missing column '{name}' in segment {}", seg.id))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let raw_bytes: usize = cols.iter().map(|c| c.raw_byte_len()).sum::<usize>() + mask.byte_len();
    let m_words = mask.words();
    let state = eval_masked_expr_range(bound, &cols, m_words, seg.num_rows, 0, m_words.len());
    Ok((state, raw_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{compile_segment, ColumnSpec, Row, ScalarValue};

    #[test]
    fn expr_shape_normalizes_constants_and_column_names() {
        let schema = TableSchema::new(
            "id",
            vec![
                ColumnSpec::u32("id", true),
                ColumnSpec::u32("price", true),
                ColumnSpec::u8("discount", true, false),
            ],
        )
        .unwrap();

        let e1 = Expr::Binary {
            left: Box::new(Expr::Column("price".into())),
            op: ArithOp::Mul,
            right: Box::new(Expr::Binary {
                left: Box::new(Expr::Literal(100)),
                op: ArithOp::Sub,
                right: Box::new(Expr::Column("discount".into())),
            }),
        };
        let e2 = Expr::Binary {
            left: Box::new(Expr::Column("price".into())),
            op: ArithOp::Mul,
            right: Box::new(Expr::Binary {
                left: Box::new(Expr::Param(1)),
                op: ArithOp::Sub,
                right: Box::new(Expr::Column("discount".into())),
            }),
        };

        let b1 = e1.bind(AggKind::Sum, &schema, &[]).unwrap();
        let b2 = e2.bind(AggKind::Sum, &schema, &[200]).unwrap();
        assert_eq!(b1.shape, b2.shape);
        assert_eq!(b1.consts, vec![100]);
        assert_eq!(b2.consts, vec![200]);

        let seg = compile_segment(
            1,
            &schema,
            &[
                Row::new(vec![ScalarValue::U32(1), ScalarValue::U32(10), ScalarValue::U8(5)]),
                Row::new(vec![ScalarValue::U32(2), ScalarValue::U32(20), ScalarValue::U8(10)]),
            ],
        )
        .unwrap();
        let mask = Bitmap::new_ones(2);
        let (st, _) = eval_masked_expr_agg_cpu(&seg, &b1, &mask).unwrap();
        // 10 * (100 - 5) + 20 * (100 - 10) = 950 + 1800 = 2750
        assert_eq!(st.finalize(), AggValue::Int(2750));
    }
}
