use crate::backend::AggPlanItem;
use crate::engine::VramPriority;
use crate::expr::{
    AggKind, AggValue, ArithOp, BoundGroupKey, CaseCond, DatePart, Expr, ExprShape, GroupKeyExpr,
    TemporalUnit,
};
use crate::query::{CompareOp, Filter, Predicate};
use crate::storage::{
    ColumnSpec, ColumnType, DEFAULT_VARCHAR_LEN, MAX_VARCHAR_LEN, Row, ScalarValue, TableSchema,
    char_storage_width, days_from_civil, pack_char_be, pack_char_prefix_range,
};
use sqlparser::ast::{
    self, BinaryOperator, CharacterLength, ColumnOption, CopyOption, CopySource, CopyTarget,
    DataType, DateTimeField, Expr as SqlExpr, FunctionArg, FunctionArgExpr, FunctionArguments,
    GroupByExpr, OrderByExpr, SelectItem, SetExpr, Statement, TableConstraint, TableFactor,
    UnaryOperator, Value,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTier {
    /// 100% handled by startup-compiled Tier 1 BSI/bitmap/group-by primitives (0 ms compile).
    Tier1PreCompiled,
    /// Contains arbitrary cross-column arithmetic compiled via Tier 2 NVRTC JIT cache.
    Tier2Jit,
}

impl fmt::Display for ExecutionTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionTier::Tier1PreCompiled => write!(f, "Tier1(pre-compiled)"),
            ExecutionTier::Tier2Jit => write!(f, "Tier2(NVRTC-JIT)"),
        }
    }
}

/// Filter value that can be either a static literal or a `$N` prepared-statement parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterValue {
    LiteralU64(u64),
    LiteralI64(i64),
    Param(usize),
}

impl FilterValue {
    fn resolve_u64(&self, params: &[i64]) -> Result<u64, String> {
        match *self {
            FilterValue::LiteralU64(v) => Ok(v),
            FilterValue::LiteralI64(v) => u64::try_from(v).map_err(|_| {
                format!("literal {v} must be non-negative for unsigned column")
            }),
            FilterValue::Param(p) => {
                if p == 0 || p > params.len() {
                    return Err(format!(
                        "missing parameter ${p} (provided {} params)",
                        params.len()
                    ));
                }
                let v = params[p - 1];
                if v < 0 {
                    return Err(format!(
                        "parameter ${p} ({v}) must be non-negative for unsigned column"
                    ));
                }
                Ok(v as u64)
            }
        }
    }

    fn resolve_i64(&self, params: &[i64]) -> Result<i64, String> {
        match *self {
            FilterValue::LiteralI64(v) => Ok(v),
            FilterValue::LiteralU64(v) => i64::try_from(v).map_err(|_| {
                format!("literal {v} out of range for signed 64-bit column")
            }),
            FilterValue::Param(p) => {
                if p == 0 || p > params.len() {
                    return Err(format!(
                        "missing parameter ${p} (provided {} params)",
                        params.len()
                    ));
                }
                Ok(params[p - 1])
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamPredicate {
    Bool {
        column: String,
        value: bool,
    },
    Int {
        column: String,
        op: CompareOp,
        value: FilterValue,
        high: Option<FilterValue>,
    },
    SignedInt {
        column: String,
        op: CompareOp,
        value: FilterValue,
        high: Option<FilterValue>,
    },
    String {
        column: String,
        op: CompareOp,
        value: String,
        high: Option<String>,
    },
    StringPrefix {
        column: String,
        prefix: String,
        negated: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamFilter {
    Pred(ParamPredicate),
    And(Vec<ParamFilter>),
    Or(Vec<ParamFilter>),
    Not(Box<ParamFilter>),
}

impl ParamFilter {
    pub fn bind(&self, params: &[i64]) -> Result<Filter, String> {
        match self {
            ParamFilter::Pred(ParamPredicate::Bool { column, value }) => {
                Ok(Filter::Pred(Predicate::Bool {
                    column: column.clone(),
                    value: *value,
                }))
            }
            ParamFilter::Pred(ParamPredicate::Int {
                column,
                op,
                value,
                high,
            }) => Ok(Filter::Pred(Predicate::Int {
                column: column.clone(),
                op: *op,
                value: value.resolve_u64(params)?,
                high: match high {
                    Some(h) => Some(h.resolve_u64(params)?),
                    None => None,
                },
            })),
            ParamFilter::Pred(ParamPredicate::SignedInt {
                column,
                op,
                value,
                high,
            }) => Ok(Filter::Pred(Predicate::SignedInt {
                column: column.clone(),
                op: *op,
                value: value.resolve_i64(params)?,
                high: match high {
                    Some(h) => Some(h.resolve_i64(params)?),
                    None => None,
                },
            })),
            ParamFilter::Pred(ParamPredicate::String {
                column,
                op,
                value,
                high,
            }) => Ok(Filter::Pred(Predicate::String {
                column: column.clone(),
                op: *op,
                value: value.clone(),
                high: high.clone(),
            })),
            ParamFilter::Pred(ParamPredicate::StringPrefix {
                column,
                prefix,
                negated,
            }) => Ok(Filter::Pred(Predicate::StringPrefix {
                column: column.clone(),
                prefix: prefix.clone(),
                negated: *negated,
            })),
            ParamFilter::And(children) => Ok(Filter::And(
                children
                    .iter()
                    .map(|c| c.bind(params))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            ParamFilter::Or(children) => Ok(Filter::Or(
                children
                    .iter()
                    .map(|c| c.bind(params))
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            ParamFilter::Not(inner) => Ok(Filter::Not(Box::new(inner.bind(params)?))),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ProjectionItem {
    GroupCol { alias: String, group_idx: usize },
    Agg { alias: String, agg_idx: usize },
    Column { alias: String, column: String },
    Expr { alias: String, expr: Expr },
}

#[derive(Debug, Clone)]
pub struct AggDef {
    pub alias: String,
    pub kind: AggKind,
    pub expr: Option<Expr>,
}

#[derive(Debug, Clone)]
pub struct OrderByItem {
    pub col_idx: usize,
    pub asc: bool,
}

#[derive(Debug, Clone)]
pub struct SelectPlan {
    pub projections: Vec<ProjectionItem>,
    pub group_by: Vec<GroupKeyExpr>,
    pub aggs: Vec<AggDef>,
    pub filter: Option<ParamFilter>,
    pub order_by: Vec<OrderByItem>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
    pub tier: ExecutionTier,
    pub tier2_shapes: Vec<ExprShape>,
}

impl SelectPlan {
    /// Returns `true` when this query is a row-level projection (no `GROUP BY` and no aggregates).
    pub fn is_row_scan(&self) -> bool {
        self.group_by.is_empty() && self.aggs.is_empty()
    }

    pub fn bind_group_by(
        &self,
        schema: &TableSchema,
        params: &[i64],
    ) -> Result<Vec<BoundGroupKey>, String> {
        self.group_by
            .iter()
            .map(|g| g.bind(schema, params))
            .collect()
    }

    pub fn bind_aggs(&self, schema: &TableSchema, params: &[i64]) -> Result<Vec<AggPlanItem>, String> {
        self.aggs
            .iter()
            .map(|a| {
                let bound = match (&a.expr, a.kind) {
                    (Some(expr), kind) if kind != AggKind::Count && expr.as_simple_column().is_none() => {
                        Some(expr.bind(kind, schema, params)?)
                    }
                    _ => None,
                };
                Ok(AggPlanItem {
                    alias: a.alias.clone(),
                    kind: a.kind,
                    expr: a.expr.clone(),
                    bound,
                })
            })
            .collect()
    }
}

/// Prepared analytical query (ADR-0010):
/// Parsed, validated against `TableSchema`, and eagerly JIT-compiled for Tier 2
/// expressions so `execute_prepared()` incurs 0 ms parse and 0 ms compile overhead.
#[derive(Debug, Clone)]
pub struct PreparedQuery {
    pub sql: String,
    pub plan: SelectPlan,
    pub compile_ms: f64,
    pub kernels_compiled: usize,
}

#[derive(Debug, Clone)]
pub enum ParsedSql {
    Select(SelectPlan),
    Insert(Vec<Row>),
    Update {
        key: u64,
        updates: Vec<(usize, ScalarValue)>,
    },
    Delete {
        key: u64,
    },
    Optimize,
    Prepare {
        name: String,
        inner_sql: String,
    },
    Execute {
        name: String,
        params: Vec<i64>,
    },
}

#[derive(Debug, Clone)]
pub struct SqlQueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<AggValue>>,
    pub tier: ExecutionTier,
    pub manifest_version: u64,
    pub total_segments: usize,
    pub pruned_segments: usize,
    pub gpu_segments: usize,
    pub cpu_segments: usize,
    pub disk_segments: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub jit_compiled: usize,
    pub exec_ms: f64,
}

impl SqlQueryResult {
    pub fn format_table(&self) -> String {
        let mut widths: Vec<usize> = self.columns.iter().map(|c| c.len()).collect();
        let str_rows: Vec<Vec<String>> = self
            .rows
            .iter()
            .map(|r| {
                r.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let s = v.to_string();
                        if s.len() > widths[i] {
                            widths[i] = s.len();
                        }
                        s
                    })
                    .collect()
            })
            .collect();

        let mut out = String::new();
        let sep: String = widths
            .iter()
            .map(|&w| "-".repeat(w + 2))
            .collect::<Vec<_>>()
            .join("+");

        // Header
        let hdr: String = self
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| format!(" {:<width$} ", c, width = widths[i]))
            .collect::<Vec<_>>()
            .join("|");
        out.push_str(&hdr);
        out.push('\n');
        out.push_str(&sep);
        out.push('\n');

        for row in &str_rows {
            let line: String = row
                .iter()
                .enumerate()
                .map(|(i, v)| format!(" {:>width$} ", v, width = widths[i]))
                .collect::<Vec<_>>()
                .join("|");
            out.push_str(&line);
            out.push('\n');
        }
        out
    }
}

/// Parse a SQL string into a [`ParsedSql`] validated against `schema`.
pub fn parse_sql(sql: &str, schema: &TableSchema) -> Result<ParsedSql, String> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err("empty SQL statement".into());
    }

    // Handle `OPTIMIZE [table]` directly before sqlparser (not standard ANSI SQL).
    let upper = trimmed.to_ascii_uppercase();
    if upper == "OPTIMIZE" || upper.starts_with("OPTIMIZE ") {
        return Ok(ParsedSql::Optimize);
    }

    // Handle `PREPARE <name> AS <select_sql>` directly for clean raw inner SQL preservation.
    if upper.starts_with("PREPARE ") || upper.starts_with("PREPARE\n") {
        let (name, inner_sql) = split_prepare_clause(trimmed)?;
        return Ok(ParsedSql::Prepare { name, inner_sql });
    }

    // Handle `EXECUTE <name> [(p1, p2, ...)]`.
    if upper.starts_with("EXECUTE ") {
        let rest = trimmed[8..].trim();
        if let Some(open) = rest.find('(') {
            let close = rest
                .rfind(')')
                .ok_or_else(|| "missing ')' in EXECUTE".to_string())?;
            let name = rest[..open].trim().to_string();
            let args_str = rest[open + 1..close].trim();
            let params = if args_str.is_empty() {
                Vec::new()
            } else {
                args_str
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<i64>()
                            .map_err(|_| format!("invalid integer parameter '{}'", s.trim()))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            return Ok(ParsedSql::Execute { name, params });
        } else {
            return Ok(ParsedSql::Execute {
                name: rest.to_string(),
                params: Vec::new(),
            });
        }
    }

    let dialect = GenericDialect {};
    let stmts = Parser::parse_sql(&dialect, trimmed)
        .map_err(|e| format!("SQL parse error: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!("expected 1 SQL statement, got {}", stmts.len()));
    }

    match &stmts[0] {
        Statement::Query(q) => Ok(ParsedSql::Select(plan_select(q, schema)?)),
        Statement::Insert(ins) => Ok(ParsedSql::Insert(plan_insert(ins, schema)?)),
        Statement::Update {
            assignments,
            selection,
            ..
        } => {
            let (key, updates) = plan_update(assignments, selection.as_ref(), schema)?;
            Ok(ParsedSql::Update { key, updates })
        }
        Statement::Delete(del) => {
            let key = plan_delete(del.selection.as_ref(), schema)?;
            Ok(ParsedSql::Delete { key })
        }
        other => Err(format!("unsupported SQL statement: {other}")),
    }
}

fn is_agg_function_name(name: &str) -> bool {
    matches!(
        name.to_ascii_uppercase().as_str(),
        "COUNT" | "SUM" | "MIN" | "MAX" | "AVG"
    )
}

fn parse_date_part_field(field: &DateTimeField) -> Result<DatePart, String> {
    match field {
        DateTimeField::Year => Ok(DatePart::Year),
        DateTimeField::Month => Ok(DatePart::Month),
        DateTimeField::Day => Ok(DatePart::Day),
        DateTimeField::Hour => Ok(DatePart::Hour),
        DateTimeField::Minute => Ok(DatePart::Minute),
        DateTimeField::Second => Ok(DatePart::Second),
        other => Err(format!(
            "unsupported EXTRACT field '{other}' (supported: YEAR, MONTH, DAY, HOUR, MINUTE, SECOND)"
        )),
    }
}

fn parse_date_part_func_name(name: &str) -> Option<DatePart> {
    match name.to_ascii_uppercase().as_str() {
        "YEAR" => Some(DatePart::Year),
        "MONTH" => Some(DatePart::Month),
        "DAY" => Some(DatePart::Day),
        "HOUR" => Some(DatePart::Hour),
        "MINUTE" => Some(DatePart::Minute),
        "SECOND" => Some(DatePart::Second),
        _ => None,
    }
}

fn infer_temporal_unit(expr: &SqlExpr, schema: &TableSchema) -> Result<TemporalUnit, String> {
    match expr {
        SqlExpr::Identifier(id) => match col_type_of(schema, &id.value)? {
            ColumnType::Date => Ok(TemporalUnit::Days),
            ColumnType::Timestamp => Ok(TemporalUnit::Seconds),
            other => Err(format!(
                "EXTRACT requires a DATE or TIMESTAMP column, got '{}' ({other:?})",
                id.value
            )),
        },
        SqlExpr::Nested(inner) => infer_temporal_unit(inner, schema),
        other => Err(format!(
            "EXTRACT currently requires a DATE or TIMESTAMP column argument, got '{other}'"
        )),
    }
}

fn plan_select(q: &ast::Query, schema: &TableSchema) -> Result<SelectPlan, String> {
    let SetExpr::Select(sel) = q.body.as_ref() else {
        return Err("only SELECT queries are supported".into());
    };

    // Helper: look up a non-aggregate SELECT projection expression by explicit alias or 1-based ordinal.
    let select_non_agg_expr_at = |idx: usize| -> Option<&SqlExpr> {
        let item = sel.projection.get(idx)?;
        let e = match item {
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
            _ => return None,
        };
        if let SqlExpr::Function(f) = e {
            if is_agg_function_name(&f.name.to_string()) {
                return None;
            }
        }
        Some(e)
    };
    let select_expr_by_alias = |name: &str| -> Option<&SqlExpr> {
        for item in &sel.projection {
            if let SelectItem::ExprWithAlias { expr, alias } = item {
                if alias.value == name {
                    if let SqlExpr::Function(f) = expr {
                        if is_agg_function_name(&f.name.to_string()) {
                            return None;
                        }
                    }
                    return Some(expr);
                }
            }
        }
        None
    };

    // GROUP BY expressions (columns, arithmetic expressions, constants, EXTRACT / YEAR..SECOND,
    // SELECT aliases, or 1-based SELECT ordinals).
    let group_by: Vec<GroupKeyExpr> = match &sel.group_by {
        GroupByExpr::Expressions(exprs, _) => exprs
            .iter()
            .map(|e| match e {
                SqlExpr::Identifier(id) => {
                    if schema.columns.iter().any(|c| c.name == id.value) {
                        Ok(GroupKeyExpr::column(&id.value))
                    } else if let Some(aliased) = select_expr_by_alias(&id.value) {
                        Ok(GroupKeyExpr::new(convert_arith_expr(aliased, schema)?))
                    } else {
                        Err(format!("unknown column '{}' in GROUP BY", id.value))
                    }
                }
                SqlExpr::Value(Value::Number(n, _)) => {
                    if let Ok(pos) = n.parse::<usize>() {
                        if pos >= 1 {
                            if let Some(proj_expr) = select_non_agg_expr_at(pos - 1) {
                                return Ok(GroupKeyExpr::new(convert_arith_expr(
                                    proj_expr, schema,
                                )?));
                            }
                        }
                    }
                    let v: i64 = n
                        .parse()
                        .map_err(|_| format!("non-integer literal '{n}' in GROUP BY"))?;
                    Ok(GroupKeyExpr::new(Expr::Literal(v)))
                }
                other => Ok(GroupKeyExpr::new(convert_arith_expr(other, schema)?)),
            })
            .collect::<Result<Vec<_>, _>>()?,
        GroupByExpr::All(_) => return Err("GROUP BY ALL is not supported".into()),
    };

    // Projections
    let mut projections = Vec::new();
    let mut aggs = Vec::new();
    let mut tier = ExecutionTier::Tier1PreCompiled;
    let mut tier2_shapes = Vec::new();

    let has_agg = sel.projection.iter().any(|item| match item {
        SelectItem::UnnamedExpr(SqlExpr::Function(f))
        | SelectItem::ExprWithAlias {
            expr: SqlExpr::Function(f),
            ..
        } => is_agg_function_name(&f.name.to_string()),
        _ => false,
    });
    let is_aggregate_query = !group_by.is_empty() || has_agg;

    if !is_aggregate_query {
        // Row-level projection (e.g. `SELECT *`, `SELECT col1, col2`, `SELECT a * b AS c`).
        for item in &sel.projection {
            match item {
                SelectItem::Wildcard(_) => {
                    for col in &schema.columns {
                        projections.push(ProjectionItem::Column {
                            alias: col.name.clone(),
                            column: col.name.clone(),
                        });
                    }
                }
                SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
                    let explicit_alias = match item {
                        SelectItem::ExprWithAlias { alias, .. } => Some(alias.value.clone()),
                        _ => None,
                    };
                    match e {
                        SqlExpr::Identifier(id) => {
                            ensure_col_exists(schema, &id.value)?;
                            projections.push(ProjectionItem::Column {
                                alias: explicit_alias.unwrap_or_else(|| id.value.clone()),
                                column: id.value.clone(),
                            });
                        }
                        _ => {
                            let parsed_expr = convert_arith_expr(e, schema)?;
                            let alias = explicit_alias.unwrap_or_else(|| e.to_string());
                            if let Some(col_name) = parsed_expr.as_simple_column() {
                                projections.push(ProjectionItem::Column {
                                    alias,
                                    column: col_name.to_string(),
                                });
                            } else {
                                projections.push(ProjectionItem::Expr {
                                    alias,
                                    expr: parsed_expr,
                                });
                            }
                        }
                    }
                }
                _ => return Err(format!("unsupported SELECT item: {item}")),
            }
        }
    } else {
        for item in &sel.projection {
            let (expr, explicit_alias) = match item {
                SelectItem::UnnamedExpr(e) => (e, None),
                SelectItem::ExprWithAlias { expr, alias } => (expr, Some(alias.value.clone())),
                SelectItem::Wildcard(_) => {
                    return Err(
                        "SELECT * is not supported with GROUP BY or aggregate functions".into(),
                    )
                }
                _ => return Err(format!("unsupported SELECT item: {item}")),
            };

            if let SqlExpr::Function(func) = expr {
                let fname = func.name.to_string().to_ascii_uppercase();
                if is_agg_function_name(&fname) {
                    let kind = match fname.as_str() {
                        "COUNT" => AggKind::Count,
                        "SUM" => AggKind::Sum,
                        "MIN" => AggKind::Min,
                        "MAX" => AggKind::Max,
                        "AVG" => AggKind::Avg,
                        _ => unreachable!(),
                    };

                    let agg_expr = match kind {
                        AggKind::Count => None,
                        _ => {
                            let args = match &func.args {
                                FunctionArguments::List(list) => &list.args,
                                _ => return Err(format!("{fname}() requires 1 argument")),
                            };
                            if args.len() != 1 {
                                return Err(format!("{fname}() requires exactly 1 argument"));
                            }
                            let inner_sql = match &args[0] {
                                FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => e,
                                _ => return Err(format!("unsupported argument in {fname}()")),
                            };
                            let parsed_expr = convert_arith_expr(inner_sql, schema)?;
                            if parsed_expr.as_simple_column().is_none() {
                                tier = ExecutionTier::Tier2Jit;
                                let shape = parsed_expr.shape_for_prepare(kind, schema)?;
                                if !tier2_shapes.contains(&shape) {
                                    tier2_shapes.push(shape);
                                }
                            }
                            Some(parsed_expr)
                        }
                    };

                    let alias = explicit_alias.unwrap_or_else(|| expr.to_string());
                    let agg_idx = aggs.len();
                    aggs.push(AggDef {
                        alias: alias.clone(),
                        kind,
                        expr: agg_expr,
                    });
                    projections.push(ProjectionItem::Agg { alias, agg_idx });
                    continue;
                }
            }

            let parsed_expr = convert_arith_expr(expr, schema)?;
            let gidx = group_by
                .iter()
                .position(|g| g.expr == parsed_expr)
                .ok_or_else(|| {
                    format!(
                        "expression '{expr}' in SELECT must appear in GROUP BY or an aggregate function"
                    )
                })?;
            let alias = explicit_alias.unwrap_or_else(|| match expr {
                SqlExpr::Identifier(id) => id.value.clone(),
                other => other.to_string(),
            });
            projections.push(ProjectionItem::GroupCol {
                alias,
                group_idx: gidx,
            });
        }
    }

    // WHERE filter
    let filter = match &sel.selection {
        Some(w) => Some(convert_filter_expr(w, schema)?),
        None => None,
    };

    // ORDER BY
    let mut order_by = Vec::new();
    if let Some(ob) = &q.order_by {
        for OrderByExpr { expr, asc, .. } in &ob.exprs {
            let col_idx = match expr {
                SqlExpr::Identifier(id) => projections
                    .iter()
                    .position(|p| match p {
                        ProjectionItem::GroupCol { alias, group_idx } => {
                            alias == &id.value
                                || group_by[*group_idx].as_simple_column() == Some(id.value.as_str())
                        }
                        ProjectionItem::Agg { alias, .. } => alias == &id.value,
                        ProjectionItem::Column { alias, column } => {
                            alias == &id.value || column == &id.value
                        }
                        ProjectionItem::Expr { alias, .. } => alias == &id.value,
                    })
                    .ok_or_else(|| format!("ORDER BY column '{}' not in SELECT list", id.value))?,
                SqlExpr::Value(Value::Number(n, _)) => {
                    let pos: usize = n
                        .parse()
                        .map_err(|_| format!("invalid ORDER BY ordinal: {n}"))?;
                    if pos == 0 || pos > projections.len() {
                        return Err(format!("ORDER BY ordinal {pos} out of range"));
                    }
                    pos - 1
                }
                other => {
                    let target = other.to_string();
                    let by_alias = projections.iter().position(|p| match p {
                        ProjectionItem::Agg { alias, .. }
                        | ProjectionItem::Expr { alias, .. }
                        | ProjectionItem::GroupCol { alias, .. }
                        | ProjectionItem::Column { alias, .. } => {
                            alias.eq_ignore_ascii_case(&target)
                        }
                    });
                    if let Some(idx) = by_alias {
                        idx
                    } else if let Ok(parsed) = convert_arith_expr(other, schema) {
                        projections
                            .iter()
                            .position(|p| match p {
                                ProjectionItem::GroupCol { group_idx, .. } => {
                                    group_by[*group_idx].expr == parsed
                                }
                                ProjectionItem::Expr { expr: pe, .. } => pe == &parsed,
                                ProjectionItem::Column { column, .. } => {
                                    parsed.as_simple_column() == Some(column.as_str())
                                }
                                ProjectionItem::Agg { .. } => false,
                            })
                            .ok_or_else(|| format!("unsupported ORDER BY expression: {other}"))?
                    } else {
                        return Err(format!("unsupported ORDER BY expression: {other}"));
                    }
                }
            };
            order_by.push(OrderByItem {
                col_idx,
                asc: asc.unwrap_or(true),
            });
        }
    }

    // LIMIT
    let limit = match &q.limit {
        Some(SqlExpr::Value(Value::Number(n, _))) => {
            Some(n.parse::<usize>().map_err(|_| format!("invalid LIMIT: {n}"))?)
        }
        Some(other) => return Err(format!("unsupported LIMIT expression: {other}")),
        None => None,
    };

    // OFFSET
    let offset = match &q.offset {
        Some(off) => match &off.value {
            SqlExpr::Value(Value::Number(n, _)) => Some(
                n.parse::<usize>()
                    .map_err(|_| format!("invalid OFFSET: {n}"))?,
            ),
            other => return Err(format!("unsupported OFFSET expression: {other}")),
        },
        None => None,
    };

    Ok(SelectPlan {
        projections,
        group_by,
        aggs,
        filter,
        order_by,
        limit,
        offset,
        tier,
        tier2_shapes,
    })
}

fn convert_arith_expr(expr: &SqlExpr, schema: &TableSchema) -> Result<Expr, String> {
    match expr {
        SqlExpr::Identifier(id) => {
            ensure_col_exists(schema, &id.value)?;
            Ok(Expr::Column(id.value.clone()))
        }
        SqlExpr::Value(Value::Number(n, _)) => {
            let v: i64 = n
                .parse()
                .map_err(|_| format!("non-integer literal '{n}' in expression"))?;
            Ok(Expr::Literal(v))
        }
        SqlExpr::Value(Value::Placeholder(p)) => Ok(Expr::Param(parse_placeholder(p)?)),
        SqlExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => match convert_arith_expr(expr, schema)? {
            Expr::Literal(v) => Ok(Expr::Literal(-v)),
            other => Ok(Expr::Binary {
                left: Box::new(Expr::Literal(0)),
                op: ArithOp::Sub,
                right: Box::new(other),
            }),
        },
        SqlExpr::Nested(inner) => convert_arith_expr(inner, schema),
        SqlExpr::BinaryOp { left, op, right } => {
            let aop = match op {
                BinaryOperator::Plus => ArithOp::Add,
                BinaryOperator::Minus => ArithOp::Sub,
                BinaryOperator::Multiply => ArithOp::Mul,
                BinaryOperator::Divide => ArithOp::Div,
                _ => return Err(format!("unsupported arithmetic operator: {op}")),
            };
            Ok(Expr::Binary {
                left: Box::new(convert_arith_expr(left, schema)?),
                op: aop,
                right: Box::new(convert_arith_expr(right, schema)?),
            })
        }
        SqlExpr::Extract {
            field,
            expr: inner,
            ..
        } => {
            let part = parse_date_part_field(field)?;
            let unit = infer_temporal_unit(inner, schema)?;
            Ok(Expr::Extract {
                part,
                unit,
                expr: Box::new(convert_arith_expr(inner, schema)?),
            })
        }
        SqlExpr::Function(func) => {
            let fname = func.name.to_string();
            let Some(part) = parse_date_part_func_name(&fname) else {
                return Err(format!("unsupported scalar function: {fname}"));
            };
            let args = match &func.args {
                FunctionArguments::List(list) => &list.args,
                _ => return Err(format!("{fname}() requires 1 argument")),
            };
            if args.len() != 1 {
                return Err(format!("{fname}() requires exactly 1 argument"));
            }
            let inner_sql = match &args[0] {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => e,
                _ => return Err(format!("unsupported argument in {fname}()")),
            };
            let unit = infer_temporal_unit(inner_sql, schema)?;
            Ok(Expr::Extract {
                part,
                unit,
                expr: Box::new(convert_arith_expr(inner_sql, schema)?),
            })
        }
        SqlExpr::Case {
            operand,
            conditions,
            results,
            else_result,
        } => {
            if conditions.len() != results.len() || conditions.is_empty() {
                return Err("CASE expression requires at least one WHEN ... THEN ... branch".into());
            }
            let mut whens = Vec::with_capacity(conditions.len());
            if let Some(op_expr) = operand {
                let lhs_col_type = extract_ident(op_expr)
                    .ok()
                    .and_then(|c| col_type_of(schema, &c).ok());
                let lhs = convert_arith_expr(op_expr, schema)?;
                for (cond_val, res_expr) in conditions.iter().zip(results.iter()) {
                    let rhs = convert_case_rhs_for_type(cond_val, lhs_col_type, schema)?;
                    let c = CaseCond::Cmp {
                        left: Box::new(lhs.clone()),
                        op: CompareOp::Eq,
                        right: Box::new(rhs),
                        high: None,
                    };
                    whens.push((c, convert_arith_expr(res_expr, schema)?));
                }
            } else {
                for (cond_expr, res_expr) in conditions.iter().zip(results.iter()) {
                    let c = convert_case_cond(cond_expr, schema)?;
                    whens.push((c, convert_arith_expr(res_expr, schema)?));
                }
            }
            let else_expr = match else_result {
                Some(e) => Box::new(convert_arith_expr(e, schema)?),
                None => Box::new(Expr::Literal(0)),
            };
            Ok(Expr::Case { whens, else_expr })
        }
        other => Err(format!("unsupported expression: {other}")),
    }
}

fn convert_case_rhs_for_type(
    expr: &SqlExpr,
    lhs_col_type: Option<ColumnType>,
    schema: &TableSchema,
) -> Result<Expr, String> {
    match lhs_col_type {
        Some(ColumnType::Bool) => {
            if let Ok(b) = extract_bool(expr) {
                return Ok(Expr::Literal(if b { 1 } else { 0 }));
            }
        }
        Some(ColumnType::Char(len)) => {
            if let Ok(s) = extract_string_lit(expr) {
                let packed = pack_char_be(&s, len)?;
                return Ok(Expr::Literal(packed as i64));
            }
        }
        Some(ColumnType::Date) => {
            if let Ok(d) = extract_date_lit(expr) {
                return Ok(Expr::Literal(i64::from(d)));
            }
        }
        Some(ColumnType::Timestamp) => {
            if let Ok(ts) = extract_timestamp_lit(expr) {
                return Ok(Expr::Literal(ts));
            }
        }
        Some(ColumnType::Varchar(_)) => {
            return Err(
                "VARCHAR columns are not supported inside CASE WHEN conditions (use CHAR(N) or WHERE)"
                    .into(),
            );
        }
        _ => {}
    }
    convert_arith_expr(expr, schema)
}

fn convert_case_cond(expr: &SqlExpr, schema: &TableSchema) -> Result<CaseCond, String> {
    match expr {
        SqlExpr::Nested(inner) => convert_case_cond(inner, schema),
        SqlExpr::UnaryOp {
            op: UnaryOperator::Not,
            expr,
        } => Ok(CaseCond::Not(Box::new(convert_case_cond(expr, schema)?))),
        SqlExpr::Identifier(id) => {
            if col_type_of(schema, &id.value)? == ColumnType::Bool {
                Ok(CaseCond::Cmp {
                    left: Box::new(Expr::Column(id.value.clone())),
                    op: CompareOp::Eq,
                    right: Box::new(Expr::Literal(1)),
                    high: None,
                })
            } else {
                Err(format!(
                    "bare non-boolean column '{}' in CASE WHEN",
                    id.value
                ))
            }
        }
        SqlExpr::Between {
            expr,
            negated,
            low,
            high,
        } => {
            let lhs_ct = extract_ident(expr)
                .ok()
                .and_then(|c| col_type_of(schema, &c).ok());
            let left = convert_arith_expr(expr, schema)?;
            let lo = convert_case_rhs_for_type(low, lhs_ct, schema)?;
            let hi = convert_case_rhs_for_type(high, lhs_ct, schema)?;
            let cmp = CaseCond::Cmp {
                left: Box::new(left),
                op: CompareOp::Between,
                right: Box::new(lo),
                high: Some(Box::new(hi)),
            };
            Ok(if *negated {
                CaseCond::Not(Box::new(cmp))
            } else {
                cmp
            })
        }
        SqlExpr::InList {
            expr,
            list,
            negated,
        } => {
            if list.is_empty() {
                return Err("empty IN list in CASE WHEN".into());
            }
            let lhs_ct = extract_ident(expr)
                .ok()
                .and_then(|c| col_type_of(schema, &c).ok());
            let left = convert_arith_expr(expr, schema)?;
            let mut eqs = Vec::with_capacity(list.len());
            for item in list {
                let rhs = convert_case_rhs_for_type(item, lhs_ct, schema)?;
                eqs.push(CaseCond::Cmp {
                    left: Box::new(left.clone()),
                    op: CompareOp::Eq,
                    right: Box::new(rhs),
                    high: None,
                });
            }
            let combined = if eqs.len() == 1 {
                eqs.pop().expect("non-empty IN list")
            } else {
                CaseCond::Or(eqs)
            };
            Ok(if *negated {
                CaseCond::Not(Box::new(combined))
            } else {
                combined
            })
        }
        SqlExpr::BinaryOp { left, op, right } => match op {
            BinaryOperator::And => Ok(CaseCond::And(vec![
                convert_case_cond(left, schema)?,
                convert_case_cond(right, schema)?,
            ])),
            BinaryOperator::Or => Ok(CaseCond::Or(vec![
                convert_case_cond(left, schema)?,
                convert_case_cond(right, schema)?,
            ])),
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq => {
                let cmp = match op {
                    BinaryOperator::Eq => CompareOp::Eq,
                    BinaryOperator::NotEq => CompareOp::Ne,
                    BinaryOperator::Lt => CompareOp::Lt,
                    BinaryOperator::LtEq => CompareOp::LtEq,
                    BinaryOperator::Gt => CompareOp::Gt,
                    BinaryOperator::GtEq => CompareOp::GtEq,
                    _ => unreachable!(),
                };
                let lhs_ct = extract_ident(left)
                    .ok()
                    .and_then(|c| col_type_of(schema, &c).ok());
                let l = convert_arith_expr(left, schema)?;
                let r = convert_case_rhs_for_type(right, lhs_ct, schema)?;
                Ok(CaseCond::Cmp {
                    left: Box::new(l),
                    op: cmp,
                    right: Box::new(r),
                    high: None,
                })
            }
            _ => Err(format!("unsupported CASE WHEN operator: {op}")),
        },
        other => Err(format!("unsupported CASE WHEN condition: {other}")),
    }
}

/// Detect `EXTRACT(YEAR FROM col)` or `YEAR(col)` over a `DATE`/`TIMESTAMP` column for WHERE range pushdown.
fn try_extract_year_col(expr: &SqlExpr, schema: &TableSchema) -> Option<(String, ColumnType)> {
    let inner = match expr {
        SqlExpr::Extract {
            field: DateTimeField::Year,
            expr,
            ..
        } => expr.as_ref(),
        SqlExpr::Function(func) if func.name.to_string().eq_ignore_ascii_case("YEAR") => {
            let FunctionArguments::List(list) = &func.args else {
                return None;
            };
            if list.args.len() != 1 {
                return None;
            }
            match &list.args[0] {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => e,
                _ => return None,
            }
        }
        SqlExpr::Nested(n) => return try_extract_year_col(n, schema),
        _ => return None,
    };
    let col = extract_ident(inner).ok()?;
    let ct = col_type_of(schema, &col).ok()?;
    match ct {
        ColumnType::Date | ColumnType::Timestamp => Some((col, ct)),
        _ => None,
    }
}

fn year_range_bounds(year: i32, col_type: ColumnType) -> Result<(i64, i64), String> {
    match col_type {
        ColumnType::Date => Ok((
            i64::from(days_from_civil(year, 1, 1)?),
            i64::from(days_from_civil(year, 12, 31)?),
        )),
        ColumnType::Timestamp => Ok((
            i64::from(days_from_civil(year, 1, 1)?) * 86_400,
            i64::from(days_from_civil(year + 1, 1, 1)?) * 86_400 - 1,
        )),
        _ => unreachable!("year_range_bounds called on non-temporal column"),
    }
}

fn convert_filter_expr(expr: &SqlExpr, schema: &TableSchema) -> Result<ParamFilter, String> {
    match expr {
        SqlExpr::Nested(inner) => convert_filter_expr(inner, schema),
        SqlExpr::UnaryOp {
            op: UnaryOperator::Not,
            expr,
        } => Ok(ParamFilter::Not(Box::new(convert_filter_expr(
            expr, schema,
        )?))),
        SqlExpr::Between {
            expr,
            negated,
            low,
            high,
        } => {
            if let Some((col, col_type)) = try_extract_year_col(expr, schema) {
                let y_lo = i32::try_from(extract_i64_lit(low)?)
                    .map_err(|_| "year literal out of i32 range".to_string())?;
                let y_hi = i32::try_from(extract_i64_lit(high)?)
                    .map_err(|_| "year literal out of i32 range".to_string())?;
                let (lo_v, _) = year_range_bounds(y_lo, col_type)?;
                let (_, hi_v) = year_range_bounds(y_hi, col_type)?;
                let pred = ParamFilter::Pred(ParamPredicate::SignedInt {
                    column: col,
                    op: CompareOp::Between,
                    value: FilterValue::LiteralI64(lo_v),
                    high: Some(FilterValue::LiteralI64(hi_v)),
                });
                return Ok(if *negated {
                    ParamFilter::Not(Box::new(pred))
                } else {
                    pred
                });
            }
            let col = extract_ident(expr)?;
            let col_type = col_type_of(schema, &col)?;
            if col_type == ColumnType::Bool {
                return Err(format!("column '{col}' is boolean, expected integer/date/timestamp/string"));
            }
            if matches!(col_type, ColumnType::Varchar(_)) {
                let lo = extract_string_lit(low)?;
                let hi = extract_string_lit(high)?;
                let pred = ParamFilter::Pred(ParamPredicate::String {
                    column: col,
                    op: CompareOp::Between,
                    value: lo,
                    high: Some(hi),
                });
                return Ok(if *negated {
                    ParamFilter::Not(Box::new(pred))
                } else {
                    pred
                });
            }
            let lo = extract_filter_value(low, col_type)?;
            let hi = extract_filter_value(high, col_type)?;
            let pred = if col_type.is_signed() {
                ParamFilter::Pred(ParamPredicate::SignedInt {
                    column: col,
                    op: CompareOp::Between,
                    value: lo,
                    high: Some(hi),
                })
            } else {
                ParamFilter::Pred(ParamPredicate::Int {
                    column: col,
                    op: CompareOp::Between,
                    value: lo,
                    high: Some(hi),
                })
            };
            if *negated {
                Ok(ParamFilter::Not(Box::new(pred)))
            } else {
                Ok(pred)
            }
        }
        SqlExpr::InList {
            expr,
            list,
            negated,
        } => {
            if let Some((col, col_type)) = try_extract_year_col(expr, schema) {
                if list.is_empty() {
                    return Err(format!("empty IN list for YEAR({col})"));
                }
                let mut ranges = Vec::with_capacity(list.len());
                for item in list {
                    let y = i32::try_from(extract_i64_lit(item)?)
                        .map_err(|_| "year literal out of i32 range".to_string())?;
                    let (lo_v, hi_v) = year_range_bounds(y, col_type)?;
                    ranges.push(ParamFilter::Pred(ParamPredicate::SignedInt {
                        column: col.clone(),
                        op: CompareOp::Between,
                        value: FilterValue::LiteralI64(lo_v),
                        high: Some(FilterValue::LiteralI64(hi_v)),
                    }));
                }
                let combined = if ranges.len() == 1 {
                    ranges.pop().expect("non-empty IN list")
                } else {
                    ParamFilter::Or(ranges)
                };
                return Ok(if *negated {
                    ParamFilter::Not(Box::new(combined))
                } else {
                    combined
                });
            }
            let col = extract_ident(expr)?;
            let col_type = col_type_of(schema, &col)?;
            if list.is_empty() {
                return Err(format!("empty IN list for column '{col}'"));
            }
            let mut eqs = Vec::with_capacity(list.len());
            for item in list {
                let p = if col_type == ColumnType::Bool {
                    ParamFilter::Pred(ParamPredicate::Bool {
                        column: col.clone(),
                        value: extract_bool(item)?,
                    })
                } else if matches!(col_type, ColumnType::Varchar(_)) {
                    ParamFilter::Pred(ParamPredicate::String {
                        column: col.clone(),
                        op: CompareOp::Eq,
                        value: extract_string_lit(item)?,
                        high: None,
                    })
                } else {
                    let val = extract_filter_value(item, col_type)?;
                    if col_type.is_signed() {
                        ParamFilter::Pred(ParamPredicate::SignedInt {
                            column: col.clone(),
                            op: CompareOp::Eq,
                            value: val,
                            high: None,
                        })
                    } else {
                        ParamFilter::Pred(ParamPredicate::Int {
                            column: col.clone(),
                            op: CompareOp::Eq,
                            value: val,
                            high: None,
                        })
                    }
                };
                eqs.push(p);
            }
            let combined = if eqs.len() == 1 {
                eqs.pop().expect("non-empty IN list")
            } else {
                ParamFilter::Or(eqs)
            };
            if *negated {
                Ok(ParamFilter::Not(Box::new(combined)))
            } else {
                Ok(combined)
            }
        }
        SqlExpr::BinaryOp { left, op, right } => match op {
            BinaryOperator::And => {
                let mut parts = Vec::new();
                flatten_and(convert_filter_expr(left, schema)?, &mut parts);
                flatten_and(convert_filter_expr(right, schema)?, &mut parts);
                Ok(ParamFilter::And(parts))
            }
            BinaryOperator::Or => {
                let mut parts = Vec::new();
                flatten_or(convert_filter_expr(left, schema)?, &mut parts);
                flatten_or(convert_filter_expr(right, schema)?, &mut parts);
                Ok(ParamFilter::Or(parts))
            }
            BinaryOperator::Eq
            | BinaryOperator::NotEq
            | BinaryOperator::Lt
            | BinaryOperator::LtEq
            | BinaryOperator::Gt
            | BinaryOperator::GtEq => {
                if let Some((col, col_type)) = try_extract_year_col(left, schema) {
                    let y = i32::try_from(extract_i64_lit(right)?)
                        .map_err(|_| "year literal out of i32 range".to_string())?;
                    let (lo_v, hi_v) = year_range_bounds(y, col_type)?;
                    return Ok(match op {
                        BinaryOperator::Eq => ParamFilter::Pred(ParamPredicate::SignedInt {
                            column: col,
                            op: CompareOp::Between,
                            value: FilterValue::LiteralI64(lo_v),
                            high: Some(FilterValue::LiteralI64(hi_v)),
                        }),
                        BinaryOperator::NotEq => {
                            ParamFilter::Not(Box::new(ParamFilter::Pred(
                                ParamPredicate::SignedInt {
                                    column: col,
                                    op: CompareOp::Between,
                                    value: FilterValue::LiteralI64(lo_v),
                                    high: Some(FilterValue::LiteralI64(hi_v)),
                                },
                            )))
                        }
                        BinaryOperator::GtEq => ParamFilter::Pred(ParamPredicate::SignedInt {
                            column: col,
                            op: CompareOp::GtEq,
                            value: FilterValue::LiteralI64(lo_v),
                            high: None,
                        }),
                        BinaryOperator::Gt => {
                            let (next_lo, _) = year_range_bounds(y + 1, col_type)?;
                            ParamFilter::Pred(ParamPredicate::SignedInt {
                                column: col,
                                op: CompareOp::GtEq,
                                value: FilterValue::LiteralI64(next_lo),
                                high: None,
                            })
                        }
                        BinaryOperator::LtEq => ParamFilter::Pred(ParamPredicate::SignedInt {
                            column: col,
                            op: CompareOp::LtEq,
                            value: FilterValue::LiteralI64(hi_v),
                            high: None,
                        }),
                        BinaryOperator::Lt => {
                            let (_, prev_hi) = year_range_bounds(y - 1, col_type)?;
                            ParamFilter::Pred(ParamPredicate::SignedInt {
                                column: col,
                                op: CompareOp::LtEq,
                                value: FilterValue::LiteralI64(prev_hi),
                                high: None,
                            })
                        }
                        _ => unreachable!(),
                    });
                }
                let col = extract_ident(left)?;
                let col_type = col_type_of(schema, &col)?;
                if col_type == ColumnType::Bool {
                    let b = extract_bool(right)?;
                    let val = match op {
                        BinaryOperator::Eq => b,
                        BinaryOperator::NotEq => !b,
                        _ => return Err(format!("invalid operator {op} for bool column '{col}'")),
                    };
                    return Ok(ParamFilter::Pred(ParamPredicate::Bool {
                        column: col,
                        value: val,
                    }));
                }
                if matches!(col_type, ColumnType::Varchar(_)) {
                    let cmp = match op {
                        BinaryOperator::Eq => CompareOp::Eq,
                        BinaryOperator::NotEq => CompareOp::Ne,
                        BinaryOperator::Lt => CompareOp::Lt,
                        BinaryOperator::LtEq => CompareOp::LtEq,
                        BinaryOperator::Gt => CompareOp::Gt,
                        BinaryOperator::GtEq => CompareOp::GtEq,
                        _ => unreachable!(),
                    };
                    let val = extract_string_lit(right)?;
                    return Ok(ParamFilter::Pred(ParamPredicate::String {
                        column: col,
                        op: cmp,
                        value: val,
                        high: None,
                    }));
                }
                let cmp = match op {
                    BinaryOperator::Eq => CompareOp::Eq,
                    BinaryOperator::NotEq => CompareOp::Ne,
                    BinaryOperator::Lt => CompareOp::Lt,
                    BinaryOperator::LtEq => CompareOp::LtEq,
                    BinaryOperator::Gt => CompareOp::Gt,
                    BinaryOperator::GtEq => CompareOp::GtEq,
                    _ => unreachable!(),
                };
                let val = extract_filter_value(right, col_type)?;
                if col_type.is_signed() {
                    Ok(ParamFilter::Pred(ParamPredicate::SignedInt {
                        column: col,
                        op: cmp,
                        value: val,
                        high: None,
                    }))
                } else {
                    Ok(ParamFilter::Pred(ParamPredicate::Int {
                        column: col,
                        op: cmp,
                        value: val,
                        high: None,
                    }))
                }
            }
            _ => Err(format!("unsupported WHERE operator: {op}")),
        },
        SqlExpr::Like {
            negated,
            expr,
            pattern,
            ..
        } => {
            let col = extract_ident(expr)?;
            let col_type = col_type_of(schema, &col)?;
            let pat = extract_string_lit(pattern)?;
            if pat.contains('_') {
                return Err(
                    "single-char wildcard '_' in LIKE is not supported; only prefix LIKE 'abc%' or exact LIKE 'abc' is supported"
                        .into(),
                );
            }
            let (is_prefix, prefix) = if let Some(stripped) = pat.strip_suffix('%') {
                if stripped.contains('%') {
                    return Err(format!(
                        "arbitrary substring LIKE '{pat}' is not supported; only prefix LIKE 'abc%' is supported"
                    ));
                }
                (true, stripped.to_string())
            } else if pat.contains('%') {
                return Err(format!(
                    "arbitrary substring LIKE '{pat}' is not supported; only prefix LIKE 'abc%' is supported"
                ));
            } else {
                (false, pat)
            };
            match col_type {
                ColumnType::Varchar(_) => {
                    if is_prefix {
                        Ok(ParamFilter::Pred(ParamPredicate::StringPrefix {
                            column: col,
                            prefix,
                            negated: *negated,
                        }))
                    } else {
                        Ok(ParamFilter::Pred(ParamPredicate::String {
                            column: col,
                            op: if *negated {
                                CompareOp::Ne
                            } else {
                                CompareOp::Eq
                            },
                            value: prefix,
                            high: None,
                        }))
                    }
                }
                ColumnType::Char(len) => {
                    if is_prefix {
                        let (lo, hi) = pack_char_prefix_range(&prefix, len)?;
                        let pred = ParamFilter::Pred(ParamPredicate::Int {
                            column: col,
                            op: CompareOp::Between,
                            value: FilterValue::LiteralU64(lo),
                            high: Some(FilterValue::LiteralU64(hi)),
                        });
                        Ok(if *negated {
                            ParamFilter::Not(Box::new(pred))
                        } else {
                            pred
                        })
                    } else {
                        let packed = pack_char_be(&prefix, len)?;
                        Ok(ParamFilter::Pred(ParamPredicate::Int {
                            column: col,
                            op: if *negated {
                                CompareOp::Ne
                            } else {
                                CompareOp::Eq
                            },
                            value: FilterValue::LiteralU64(packed),
                            high: None,
                        }))
                    }
                }
                _ => Err(format!(
                    "LIKE is only supported on CHAR(N) and VARCHAR(N) columns, got '{col}'"
                )),
            }
        }
        SqlExpr::Identifier(id) => {
            if col_type_of(schema, &id.value)? == ColumnType::Bool {
                Ok(ParamFilter::Pred(ParamPredicate::Bool {
                    column: id.value.clone(),
                    value: true,
                }))
            } else {
                Err(format!("bare non-boolean column '{}' in WHERE", id.value))
            }
        }
        other => Err(format!("unsupported WHERE expression: {other}")),
    }
}

fn flatten_and(f: ParamFilter, out: &mut Vec<ParamFilter>) {
    match f {
        ParamFilter::And(children) => {
            for c in children {
                flatten_and(c, out);
            }
        }
        other => out.push(other),
    }
}

fn flatten_or(f: ParamFilter, out: &mut Vec<ParamFilter>) {
    match f {
        ParamFilter::Or(children) => {
            for c in children {
                flatten_or(c, out);
            }
        }
        other => out.push(other),
    }
}

fn plan_insert(ins: &ast::Insert, schema: &TableSchema) -> Result<Vec<Row>, String> {
    let source = ins
        .source
        .as_ref()
        .ok_or_else(|| "INSERT requires VALUES".to_string())?;
    let SetExpr::Values(values) = source.body.as_ref() else {
        return Err("INSERT only supports VALUES (...)".into());
    };

    // Map provided column order (or default to schema order).
    let col_order: Vec<usize> = if ins.columns.is_empty() {
        (0..schema.columns.len()).collect()
    } else {
        if ins.columns.len() != schema.columns.len() {
            return Err(format!(
                "INSERT specifies {} columns, expected all {} schema columns",
                ins.columns.len(),
                schema.columns.len()
            ));
        }
        ins.columns
            .iter()
            .map(|id| {
                schema
                    .columns
                    .iter()
                    .position(|c| c.name == id.value)
                    .ok_or_else(|| format!("unknown column '{}' in INSERT", id.value))
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    let mut rows = Vec::with_capacity(values.rows.len());
    for raw_row in &values.rows {
        if raw_row.len() != schema.columns.len() {
            return Err(format!(
                "INSERT row has {} values, expected {}",
                raw_row.len(),
                schema.columns.len()
            ));
        }
        let mut vals = vec![ScalarValue::Bool(false); schema.columns.len()];
        for (pos, expr) in raw_row.iter().enumerate() {
            let schema_idx = col_order[pos];
            let spec = &schema.columns[schema_idx];
            vals[schema_idx] = parse_scalar_expr(expr, spec.col_type)?;
        }
        rows.push(Row::new(vals));
    }
    Ok(rows)
}

fn plan_update(
    assignments: &[ast::Assignment],
    selection: Option<&SqlExpr>,
    schema: &TableSchema,
) -> Result<(u64, Vec<(usize, ScalarValue)>), String> {
    let key = extract_pk_equality(selection, schema)?;
    let mut updates = Vec::with_capacity(assignments.len());
    for a in assignments {
        let col_name = match &a.target {
            ast::AssignmentTarget::ColumnName(obj) => obj
                .0
                .last()
                .map(|i| i.value.clone())
                .ok_or_else(|| "empty assignment target".to_string())?,
            _ => return Err("unsupported UPDATE target".into()),
        };
        let col_idx = schema
            .columns
            .iter()
            .position(|c| c.name == col_name)
            .ok_or_else(|| format!("unknown column '{col_name}' in UPDATE"))?;
        let val = parse_scalar_expr(&a.value, schema.columns[col_idx].col_type)?;
        updates.push((col_idx, val));
    }
    Ok((key, updates))
}

fn plan_delete(selection: Option<&SqlExpr>, schema: &TableSchema) -> Result<u64, String> {
    extract_pk_equality(selection, schema)
}

fn extract_pk_equality(selection: Option<&SqlExpr>, schema: &TableSchema) -> Result<u64, String> {
    let sel = selection.ok_or_else(|| {
        format!(
            "UPDATE/DELETE requires WHERE {} = <primary_key>",
            schema.primary_key
        )
    })?;
    match sel {
        SqlExpr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            let col = extract_ident(left)?;
            if col != schema.primary_key {
                return Err(format!(
                    "UPDATE/DELETE currently requires WHERE {} = <key>, got '{}'",
                    schema.primary_key, col
                ));
            }
            let pk_type = col_type_of(schema, &schema.primary_key)?;
            let scalar = parse_scalar_expr(right, pk_type)?;
            scalar
                .as_u64()
                .ok_or_else(|| "UPDATE/DELETE key must be an integer".to_string())
        }
        _ => Err(format!(
            "UPDATE/DELETE requires simple WHERE {} = <key>",
            schema.primary_key
        )),
    }
}

fn parse_scalar_expr(expr: &SqlExpr, col_type: ColumnType) -> Result<ScalarValue, String> {
    match col_type {
        ColumnType::Bool => Ok(ScalarValue::Bool(extract_bool(expr)?)),
        ColumnType::U8 => {
            let v = extract_u64_lit(expr)?;
            u8::try_from(v)
                .map(ScalarValue::U8)
                .map_err(|_| format!("value {v} out of range for U8"))
        }
        ColumnType::U16 => {
            let v = extract_u64_lit(expr)?;
            u16::try_from(v)
                .map(ScalarValue::U16)
                .map_err(|_| format!("value {v} out of range for U16"))
        }
        ColumnType::U32 => {
            let v = extract_u64_lit(expr)?;
            u32::try_from(v)
                .map(ScalarValue::U32)
                .map_err(|_| format!("value {v} out of range for U32"))
        }
        ColumnType::U64 => Ok(ScalarValue::U64(extract_u64_lit(expr)?)),
        ColumnType::I8 => {
            let v = extract_i64_lit(expr)?;
            i8::try_from(v)
                .map(ScalarValue::I8)
                .map_err(|_| format!("value {v} out of range for I8"))
        }
        ColumnType::I16 => {
            let v = extract_i64_lit(expr)?;
            i16::try_from(v)
                .map(ScalarValue::I16)
                .map_err(|_| format!("value {v} out of range for I16"))
        }
        ColumnType::I32 => {
            let v = extract_i64_lit(expr)?;
            i32::try_from(v)
                .map(ScalarValue::I32)
                .map_err(|_| format!("value {v} out of range for I32"))
        }
        ColumnType::I64 => Ok(ScalarValue::I64(extract_i64_lit(expr)?)),
        ColumnType::Date => Ok(ScalarValue::I32(extract_date_lit(expr)?)),
        ColumnType::Timestamp => Ok(ScalarValue::I64(extract_timestamp_lit(expr)?)),
        ColumnType::Char(len) => {
            let s = extract_string_lit(expr)?;
            let packed = pack_char_be(&s, len)?;
            match char_storage_width(len) {
                1 => Ok(ScalarValue::U8(packed as u8)),
                2 => Ok(ScalarValue::U16(packed as u16)),
                4 => Ok(ScalarValue::U32(packed as u32)),
                _ => Ok(ScalarValue::U64(packed)),
            }
        }
        ColumnType::Varchar(max_len) => {
            let s = extract_string_lit(expr)?;
            if s.len() > max_len as usize {
                return Err(format!(
                    "string '{}' ({} bytes) exceeds VARCHAR({max_len}) limit",
                    s,
                    s.len()
                ));
            }
            Ok(ScalarValue::Str(s))
        }
    }
}

fn extract_string_lit(expr: &SqlExpr) -> Result<String, String> {
    match expr {
        SqlExpr::Value(Value::SingleQuotedString(s))
        | SqlExpr::Value(Value::DoubleQuotedString(s)) => Ok(s.clone()),
        SqlExpr::Nested(inner) => extract_string_lit(inner),
        other => Err(format!("expected string literal, got '{other}'")),
    }
}

fn ensure_col_exists(schema: &TableSchema, name: &str) -> Result<(), String> {
    if schema.columns.iter().any(|c| c.name == name) {
        Ok(())
    } else {
        Err(format!("unknown column '{name}'"))
    }
}

fn col_type_of(schema: &TableSchema, name: &str) -> Result<ColumnType, String> {
    schema
        .columns
        .iter()
        .find(|c| c.name == name)
        .map(|c| c.col_type)
        .ok_or_else(|| format!("unknown column '{name}'"))
}

fn extract_ident(expr: &SqlExpr) -> Result<String, String> {
    match expr {
        SqlExpr::Identifier(id) => Ok(id.value.clone()),
        other => Err(format!("expected column identifier, got '{other}'")),
    }
}

fn extract_bool(expr: &SqlExpr) -> Result<bool, String> {
    match expr {
        SqlExpr::Value(Value::Boolean(b)) => Ok(*b),
        other => Err(format!("expected boolean literal, got '{other}'")),
    }
}

fn extract_u64_lit(expr: &SqlExpr) -> Result<u64, String> {
    match expr {
        SqlExpr::Value(Value::Number(n, _)) => n
            .parse::<u64>()
            .map_err(|_| format!("expected unsigned integer literal, got '{n}'")),
        SqlExpr::Nested(inner) => extract_u64_lit(inner),
        other => Err(format!("expected unsigned integer literal, got '{other}'")),
    }
}

fn extract_i64_lit(expr: &SqlExpr) -> Result<i64, String> {
    match expr {
        SqlExpr::Value(Value::Number(n, _)) => n
            .parse::<i64>()
            .map_err(|_| format!("expected signed integer literal, got '{n}'")),
        SqlExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => {
            if let SqlExpr::Value(Value::Number(n, _)) = expr.as_ref() {
                format!("-{n}")
                    .parse::<i64>()
                    .map_err(|_| format!("signed integer literal '-{n}' out of range"))
            } else {
                Ok(-extract_i64_lit(expr)?)
            }
        }
        SqlExpr::UnaryOp {
            op: UnaryOperator::Plus,
            expr,
        } => extract_i64_lit(expr),
        SqlExpr::Nested(inner) => extract_i64_lit(inner),
        other => Err(format!("expected signed integer literal, got '{other}'")),
    }
}

fn extract_date_lit(expr: &SqlExpr) -> Result<i32, String> {
    match expr {
        SqlExpr::Value(Value::SingleQuotedString(s)) => crate::storage::parse_date_days(s),
        SqlExpr::TypedString { value, .. } => crate::storage::parse_date_days(value),
        SqlExpr::Nested(inner) => extract_date_lit(inner),
        other => {
            let v = extract_i64_lit(other)?;
            i32::try_from(v).map_err(|_| format!("date days {v} out of i32 range"))
        }
    }
}

fn extract_timestamp_lit(expr: &SqlExpr) -> Result<i64, String> {
    match expr {
        SqlExpr::Value(Value::SingleQuotedString(s)) => crate::storage::parse_timestamp_secs(s),
        SqlExpr::TypedString { value, .. } => crate::storage::parse_timestamp_secs(value),
        SqlExpr::Nested(inner) => extract_timestamp_lit(inner),
        other => extract_i64_lit(other),
    }
}

fn extract_filter_value(expr: &SqlExpr, col_type: ColumnType) -> Result<FilterValue, String> {
    if let SqlExpr::Value(Value::Placeholder(p)) = expr {
        return Ok(FilterValue::Param(parse_placeholder(p)?));
    }
    if let SqlExpr::Nested(inner) = expr {
        return extract_filter_value(inner, col_type);
    }
    match col_type {
        ColumnType::Date => Ok(FilterValue::LiteralI64(i64::from(extract_date_lit(expr)?))),
        ColumnType::Timestamp => Ok(FilterValue::LiteralI64(extract_timestamp_lit(expr)?)),
        ColumnType::Char(len) => {
            let s = extract_string_lit(expr)?;
            Ok(FilterValue::LiteralU64(pack_char_be(&s, len)?))
        }
        ct if ct.is_signed() => Ok(FilterValue::LiteralI64(extract_i64_lit(expr)?)),
        _ => Ok(FilterValue::LiteralU64(extract_u64_lit(expr)?)),
    }
}

fn parse_placeholder(p: &str) -> Result<usize, String> {
    let trimmed = p.trim_start_matches('$');
    let idx: usize = trimmed
        .parse()
        .map_err(|_| format!("invalid parameter placeholder '{p}' (use $1, $2, ...)"))?;
    if idx == 0 {
        return Err("parameter placeholders are 1-indexed ($1, $2, ...)".into());
    }
    Ok(idx)
}

// ============================================================================
// Catalog-Level Compliant SQL DDL & COPY Parser
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyFormat {
    Csv,
    Parquet,
}

#[derive(Debug, Clone)]
pub struct CopyFromSpec {
    pub table: String,
    pub columns: Vec<String>,
    pub path: String,
    pub format: CopyFormat,
    pub has_header: bool,
    pub delimiter: u8,
}

#[derive(Debug, Clone)]
pub enum CatalogStatement {
    CreateTable {
        name: String,
        schema: TableSchema,
        if_not_exists: bool,
    },
    DropTable {
        name: String,
        if_exists: bool,
    },
    ShowTables,
    ShowVram,
    RebalanceVram,
    SetTableVramPriority {
        table: String,
        priority: VramPriority,
    },
    DescribeTable {
        name: String,
    },
    DescribeParquet {
        path: String,
    },
    CopyFrom(CopyFromSpec),
    Optimize {
        table: Option<String>,
    },
    Prepare {
        name: String,
        table: String,
        inner_sql: String,
    },
    Execute {
        name: String,
        params: Vec<i64>,
    },
    TableSql {
        table: String,
        raw_sql: String,
    },
}

/// Parse a catalog-level SQL statement (`CREATE TABLE`, `DROP TABLE`, `SHOW TABLES`,
/// `DESCRIBE`, `COPY ... FROM`, `OPTIMIZE`, `PREPARE`, `EXECUTE`, `SELECT`, `INSERT`,
/// `UPDATE`, `DELETE`) using compliant SQL syntax.
pub fn parse_catalog_sql(sql: &str) -> Result<CatalogStatement, String> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err("empty SQL statement".into());
    }
    let upper = trimmed.to_ascii_uppercase();

    // OPTIMIZE [table_name]
    if upper == "OPTIMIZE" {
        return Ok(CatalogStatement::Optimize { table: None });
    }
    if upper.starts_with("OPTIMIZE ") {
        let tbl = trimmed[9..].trim().to_string();
        return Ok(CatalogStatement::Optimize {
            table: if tbl.is_empty() { None } else { Some(tbl) },
        });
    }

    // SHOW TABLES / SHOW VRAM
    if upper == "SHOW TABLES" {
        return Ok(CatalogStatement::ShowTables);
    }
    if upper == "SHOW VRAM" {
        return Ok(CatalogStatement::ShowVram);
    }
    if upper == "REBALANCE VRAM" {
        return Ok(CatalogStatement::RebalanceVram);
    }

    // ALTER TABLE <table> SET VRAM PRIORITY [=] <HOT|NORMAL|COLD>
    if upper.starts_with("ALTER TABLE ") {
        return parse_alter_table_vram(trimmed);
    }

    // DESCRIBE <table> / DESC <table> / DESCRIBE '<file.parquet>'
    if upper.starts_with("DESCRIBE ") || upper.starts_with("DESC ") {
        let rest = if upper.starts_with("DESCRIBE ") {
            trimmed[9..].trim()
        } else {
            trimmed[5..].trim()
        };
        if rest.is_empty() {
            return Err("expected table name or quoted Parquet file path after DESCRIBE".into());
        }
        if rest.len() >= 2 && rest.starts_with('\'') && rest.ends_with('\'') {
            let path = rest[1..rest.len() - 1].replace("''", "'");
            if path.is_empty() {
                return Err("expected non-empty Parquet file path after DESCRIBE".into());
            }
            return Ok(CatalogStatement::DescribeParquet { path });
        }
        return Ok(CatalogStatement::DescribeTable {
            name: rest.to_string(),
        });
    }

    // PREPARE <name> AS <SELECT ... FROM <table> ...>
    if upper.starts_with("PREPARE ") || upper.starts_with("PREPARE\n") {
        let (name, inner_sql) = split_prepare_clause(trimmed)?;
        let table = extract_select_table_name(&inner_sql)?;
        return Ok(CatalogStatement::Prepare {
            name,
            table,
            inner_sql,
        });
    }

    // EXECUTE <name> [(p1, p2, ...)]
    if upper.starts_with("EXECUTE ") {
        let rest = trimmed[8..].trim();
        if let Some(open) = rest.find('(') {
            let close = rest
                .rfind(')')
                .ok_or_else(|| "missing ')' in EXECUTE".to_string())?;
            let name = rest[..open].trim().to_string();
            let args_str = rest[open + 1..close].trim();
            let params = if args_str.is_empty() {
                Vec::new()
            } else {
                args_str
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<i64>()
                            .map_err(|_| format!("invalid integer parameter '{}'", s.trim()))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            return Ok(CatalogStatement::Execute { name, params });
        } else {
            return Ok(CatalogStatement::Execute {
                name: rest.to_string(),
                params: Vec::new(),
            });
        }
    }

    let dialect = GenericDialect {};
    let stmts = Parser::parse_sql(&dialect, trimmed)
        .map_err(|e| format!("SQL parse error: {e}"))?;
    if stmts.len() != 1 {
        return Err(format!("expected 1 SQL statement, got {}", stmts.len()));
    }

    match &stmts[0] {
        Statement::CreateTable(ct) => {
            let name = object_name_last(&ct.name)?;
            let mut cols = Vec::with_capacity(ct.columns.len());
            let mut pk: Option<String> = None;

            for col_def in &ct.columns {
                let col_name = col_def.name.value.clone();
                let col_type = map_sql_data_type(&col_def.data_type)?;
                for opt in &col_def.options {
                    if let ColumnOption::Unique { is_primary: true, .. } = opt.option {
                        pk = Some(col_name.clone());
                    }
                }
                let spec = match col_type {
                    ColumnType::Bool => ColumnSpec::bool(col_name),
                    ColumnType::U8 => ColumnSpec::u8(col_name, true, false),
                    ColumnType::U16 => ColumnSpec::u16(col_name, true),
                    ColumnType::U32 => ColumnSpec::u32(col_name, true),
                    // Skip BSI by default on 64-bit columns (high-entropy hashes/IDs)
                    // to avoid doubling VRAM footprint unnecessarily.
                    ColumnType::U64 => ColumnSpec::u64(col_name, false),
                    ColumnType::I8 => ColumnSpec::i8(col_name, true),
                    ColumnType::I16 => ColumnSpec::i16(col_name, true),
                    ColumnType::I32 => ColumnSpec::i32(col_name, true),
                    ColumnType::I64 => ColumnSpec::i64(col_name, false),
                    ColumnType::Date => ColumnSpec::date(col_name, true),
                    ColumnType::Timestamp => ColumnSpec::timestamp(col_name, false),
                    ColumnType::Char(len) => ColumnSpec::char(col_name, len, true),
                    ColumnType::Varchar(max_len) => ColumnSpec::varchar(col_name, max_len, true),
                };
                cols.push(spec);
            }

            // Check table-level PRIMARY KEY (col) constraint.
            for constraint in &ct.constraints {
                if let TableConstraint::PrimaryKey { columns, .. } = constraint {
                    if let Some(first) = columns.first() {
                        pk = Some(first.value.clone());
                    }
                }
            }

            // Default primary key to first integer/temporal/CHAR column if none explicitly marked.
            let pk_name = match pk {
                Some(p) => p,
                None => cols
                    .iter()
                    .find(|c| !matches!(c.col_type, ColumnType::Bool | ColumnType::Varchar(_)))
                    .map(|c| c.name.clone())
                    .ok_or_else(|| {
                        "CREATE TABLE requires at least one integer/temporal/CHAR column for PRIMARY KEY"
                            .to_string()
                    })?,
            };

            let schema = TableSchema::new(pk_name, cols)?;
            Ok(CatalogStatement::CreateTable {
                name,
                schema,
                if_not_exists: ct.if_not_exists,
            })
        }
        Statement::Drop {
            object_type: ast::ObjectType::Table,
            if_exists,
            names,
            ..
        } => {
            let first = names
                .first()
                .ok_or_else(|| "DROP TABLE requires a table name".to_string())?;
            Ok(CatalogStatement::DropTable {
                name: object_name_last(first)?,
                if_exists: *if_exists,
            })
        }
        Statement::Copy {
            source,
            to,
            target,
            options,
            legacy_options,
            ..
        } => {
            if *to {
                return Err("COPY TO is not supported yet; use COPY <table> FROM '<file.csv>'".into());
            }
            let (table, columns) = match source {
                CopySource::Table {
                    table_name,
                    columns,
                } => (
                    object_name_last(table_name)?,
                    columns.iter().map(|i| i.value.clone()).collect(),
                ),
                CopySource::Query(_) => {
                    return Err("COPY FROM requires a target table name".into());
                }
            };
            let path = match target {
                CopyTarget::File { filename } => filename.clone(),
                other => return Err(format!("unsupported COPY target: {other:?}")),
            };
            let mut explicit_format: Option<CopyFormat> = None;
            let mut has_header = true;
            let mut delimiter = b',';

            for opt in options {
                match opt {
                    CopyOption::Format(id) => {
                        if id.value.eq_ignore_ascii_case("csv") {
                            explicit_format = Some(CopyFormat::Csv);
                        } else if id.value.eq_ignore_ascii_case("parquet") {
                            explicit_format = Some(CopyFormat::Parquet);
                        } else {
                            return Err(format!(
                                "unsupported COPY FORMAT '{}'; supported: CSV, PARQUET",
                                id.value
                            ));
                        }
                    }
                    CopyOption::Header(b) => has_header = *b,
                    CopyOption::Delimiter(c) => {
                        if !c.is_ascii() {
                            return Err(format!("non-ASCII COPY delimiter '{c}'"));
                        }
                        delimiter = *c as u8;
                    }
                    _ => {}
                }
            }
            for opt in legacy_options {
                match opt {
                    ast::CopyLegacyOption::Delimiter(c) => {
                        if !c.is_ascii() {
                            return Err(format!("non-ASCII COPY delimiter '{c}'"));
                        }
                        delimiter = *c as u8;
                    }
                    ast::CopyLegacyOption::Csv(csv_opts) => {
                        explicit_format = Some(CopyFormat::Csv);
                        for co in csv_opts {
                            if matches!(co, ast::CopyLegacyCsvOption::Header) {
                                has_header = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let format = explicit_format.unwrap_or_else(|| {
                if path.to_ascii_lowercase().ends_with(".parquet") {
                    CopyFormat::Parquet
                } else {
                    CopyFormat::Csv
                }
            });

            Ok(CatalogStatement::CopyFrom(CopyFromSpec {
                table,
                columns,
                path,
                format,
                has_header,
                delimiter,
            }))
        }
        Statement::Query(q) => {
            let table = extract_query_table(q)?;
            Ok(CatalogStatement::TableSql {
                table,
                raw_sql: trimmed.to_string(),
            })
        }
        Statement::Insert(ins) => {
            let table = object_name_last(&ins.table_name)?;
            Ok(CatalogStatement::TableSql {
                table,
                raw_sql: trimmed.to_string(),
            })
        }
        Statement::Update { table, .. } => {
            let tbl = extract_table_factor_name(&table.relation)?;
            Ok(CatalogStatement::TableSql {
                table: tbl,
                raw_sql: trimmed.to_string(),
            })
        }
        Statement::Delete(del) => {
            let from_tbls = match &del.from {
                ast::FromTable::WithFromKeyword(t) | ast::FromTable::WithoutKeyword(t) => t,
            };
            let first = from_tbls
                .first()
                .ok_or_else(|| "DELETE requires a FROM table".to_string())?;
            let tbl = extract_table_factor_name(&first.relation)?;
            Ok(CatalogStatement::TableSql {
                table: tbl,
                raw_sql: trimmed.to_string(),
            })
        }
        other => Err(format!("unsupported SQL statement: {other}")),
    }
}

/// Parse `ALTER TABLE <table> SET VRAM PRIORITY [=] HOT | NORMAL | COLD`.
fn parse_alter_table_vram(trimmed: &str) -> Result<CatalogStatement, String> {
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() < 6
        || !tokens[0].eq_ignore_ascii_case("ALTER")
        || !tokens[1].eq_ignore_ascii_case("TABLE")
    {
        return Err(
            "expected: ALTER TABLE <table> SET VRAM PRIORITY HOT | NORMAL | COLD".into(),
        );
    }
    let table = tokens[2].trim_matches('"').trim_matches('`').to_string();
    if table.is_empty() {
        return Err("expected table name after ALTER TABLE".into());
    }
    if !tokens[3].eq_ignore_ascii_case("SET") || !tokens[4].eq_ignore_ascii_case("VRAM") {
        return Err(
            "unsupported ALTER TABLE clause (expected: SET VRAM PRIORITY HOT | NORMAL | COLD)"
                .into(),
        );
    }

    // Accept either `SET VRAM PRIORITY HOT`, `SET VRAM PRIORITY = HOT`, or `SET VRAM PRIORITY=HOT`
    let priority_token = if tokens[5].eq_ignore_ascii_case("PRIORITY") {
        match tokens.get(6).copied() {
            Some("=") => tokens.get(7).copied(),
            Some(v) => Some(v.trim_start_matches('=')),
            None => None,
        }
    } else if let Some(rest) = tokens[5]
        .to_ascii_uppercase()
        .strip_prefix("PRIORITY=")
        .map(|s| s.to_string())
    {
        let priority: VramPriority = rest.parse()?;
        return Ok(CatalogStatement::SetTableVramPriority { table, priority });
    } else {
        return Err(
            "expected: ALTER TABLE <table> SET VRAM PRIORITY HOT | NORMAL | COLD".into(),
        );
    };

    let raw_priority = priority_token.ok_or_else(|| {
        "expected VRAM priority (HOT, NORMAL, or COLD) after PRIORITY".to_string()
    })?;
    let priority: VramPriority = raw_priority.parse()?;
    Ok(CatalogStatement::SetTableVramPriority { table, priority })
}

fn map_sql_data_type(dt: &DataType) -> Result<ColumnType, String> {
    match dt {
        DataType::Boolean | DataType::Bool => Ok(ColumnType::Bool),
        DataType::TinyInt(_) | DataType::Int8(_) => Ok(ColumnType::I8),
        DataType::UnsignedTinyInt(_) | DataType::UInt8 => Ok(ColumnType::U8),
        DataType::SmallInt(_) | DataType::Int16 => Ok(ColumnType::I16),
        DataType::UnsignedSmallInt(_) | DataType::UInt16 => Ok(ColumnType::U16),
        DataType::Int(_) | DataType::Integer(_) | DataType::Int4(_) | DataType::Int32 => {
            Ok(ColumnType::I32)
        }
        DataType::UnsignedInt(_) | DataType::UnsignedInteger(_) | DataType::UInt32 => {
            Ok(ColumnType::U32)
        }
        DataType::BigInt(_) | DataType::Int64 => Ok(ColumnType::I64),
        DataType::UnsignedBigInt(_) | DataType::UInt64 => Ok(ColumnType::U64),
        DataType::Date => Ok(ColumnType::Date),
        DataType::Timestamp(_, _) | DataType::Datetime(_) => Ok(ColumnType::Timestamp),
        DataType::Char(len) | DataType::Character(len) => {
            let n = extract_char_len(len.as_ref()).unwrap_or(1);
            if n == 0 {
                return Err("CHAR length must be at least 1".into());
            }
            if n <= 8 {
                Ok(ColumnType::Char(n as u8))
            } else if n <= u64::from(MAX_VARCHAR_LEN) {
                Ok(ColumnType::Varchar(n as u16))
            } else {
                Err(format!(
                    "CHAR({n}) exceeds maximum bounded string length ({MAX_VARCHAR_LEN}); unbounded TEXT is not supported"
                ))
            }
        }
        DataType::Varchar(len)
        | DataType::CharVarying(len)
        | DataType::CharacterVarying(len) => {
            let n = extract_char_len(len.as_ref()).unwrap_or(u64::from(DEFAULT_VARCHAR_LEN));
            if n == 0 {
                return Err("VARCHAR length must be at least 1".into());
            }
            if n > u64::from(MAX_VARCHAR_LEN) {
                return Err(format!(
                    "VARCHAR({n}) exceeds maximum bounded string length ({MAX_VARCHAR_LEN}); unbounded TEXT is not supported"
                ));
            }
            Ok(ColumnType::Varchar(n as u16))
        }
        DataType::Text => Err(format!(
            "unbounded TEXT columns are not supported; use CHAR(N) or bounded VARCHAR(N) (max {MAX_VARCHAR_LEN})"
        )),
        DataType::Custom(obj, _) => {
            let name = object_name_last(obj)?.to_ascii_uppercase();
            match name.as_str() {
                "BOOL" | "BOOLEAN" => Ok(ColumnType::Bool),
                "TINYINT" | "INT8" | "I8" => Ok(ColumnType::I8),
                "UTINYINT" | "UINT8" | "U8" => Ok(ColumnType::U8),
                "SMALLINT" | "INT16" | "I16" => Ok(ColumnType::I16),
                "USMALLINT" | "UINT16" | "U16" => Ok(ColumnType::U16),
                "INT" | "INTEGER" | "INT32" | "I32" => Ok(ColumnType::I32),
                "UINTEGER" | "UINT32" | "U32" => Ok(ColumnType::U32),
                "BIGINT" | "INT64" | "I64" => Ok(ColumnType::I64),
                "UBIGINT" | "UINT64" | "U64" => Ok(ColumnType::U64),
                "DATE" => Ok(ColumnType::Date),
                "TIMESTAMP" | "DATETIME" => Ok(ColumnType::Timestamp),
                "CHAR" | "CHARACTER" => Ok(ColumnType::Char(1)),
                "VARCHAR" => Ok(ColumnType::Varchar(DEFAULT_VARCHAR_LEN)),
                "TEXT" | "STRING" => Err(format!(
                    "unbounded {name} columns are not supported; use CHAR(N) or bounded VARCHAR(N) (max {MAX_VARCHAR_LEN})"
                )),
                _ => Err(format!(
                    "unsupported column type '{name}' (supported: BOOLEAN, [U]TINYINT, [U]SMALLINT, [U]INT, [U]BIGINT, DATE, TIMESTAMP, CHAR(N), VARCHAR(N))"
                )),
            }
        }
        other => Err(format!(
            "unsupported column type '{other}' (supported: BOOLEAN, [U]TINYINT, [U]SMALLINT, [U]INT, [U]BIGINT, DATE, TIMESTAMP, CHAR(N), VARCHAR(N))"
        )),
    }
}

fn extract_char_len(len: Option<&CharacterLength>) -> Option<u64> {
    match len {
        Some(CharacterLength::IntegerLength { length, .. }) => Some(*length),
        _ => None,
    }
}

fn object_name_last(obj: &ast::ObjectName) -> Result<String, String> {
    obj.0
        .last()
        .map(|i| i.value.clone())
        .ok_or_else(|| "empty object name".to_string())
}

fn extract_table_factor_name(tf: &TableFactor) -> Result<String, String> {
    match tf {
        TableFactor::Table { name, .. } => object_name_last(name),
        other => Err(format!("unsupported table reference: {other}")),
    }
}

fn extract_query_table(q: &ast::Query) -> Result<String, String> {
    let SetExpr::Select(sel) = q.body.as_ref() else {
        return Err("only SELECT queries are supported".into());
    };
    let first = sel
        .from
        .first()
        .ok_or_else(|| "SELECT requires a FROM <table> clause".to_string())?;
    extract_table_factor_name(&first.relation)
}

fn split_prepare_clause(stmt: &str) -> Result<(String, String), String> {
    // Skip leading "PREPARE" keyword and whitespace.
    let rest = stmt["PREPARE".len()..].trim_start();
    // Read statement name token up to whitespace.
    let name_end = rest
        .find(char::is_whitespace)
        .ok_or_else(|| "expected syntax: PREPARE <name> AS <SELECT ...>".to_string())?;
    let name = rest[..name_end].trim().to_string();
    let after_name = rest[name_end..].trim_start();
    if after_name.len() < 2 || !after_name[..2].eq_ignore_ascii_case("AS") {
        return Err("expected AS keyword in PREPARE <name> AS <SELECT ...>".into());
    }
    let after_as = &after_name[2..];
    if !after_as.starts_with(char::is_whitespace) {
        return Err("expected whitespace after AS in PREPARE".into());
    }
    let inner_sql = after_as.trim().to_string();
    if name.is_empty() || inner_sql.is_empty() {
        return Err("invalid PREPARE syntax".into());
    }
    Ok((name, inner_sql))
}

fn extract_select_table_name(sql: &str) -> Result<String, String> {
    let dialect = GenericDialect {};
    let stmts = Parser::parse_sql(&dialect, sql)
        .map_err(|e| format!("SQL parse error in PREPARE: {e}"))?;
    if stmts.len() != 1 {
        return Err("PREPARE must wrap a single SELECT statement".into());
    }
    match &stmts[0] {
        Statement::Query(q) => extract_query_table(q),
        _ => Err("PREPARE only supports SELECT statements".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::ColumnSpec;

    fn schema() -> TableSchema {
        TableSchema::new(
            "id",
            vec![
                ColumnSpec::u32("id", true),
                ColumnSpec::u8("age", true, false),
                ColumnSpec::u8("state", true, false),
                ColumnSpec::u32("income", true),
                ColumnSpec::bool("married"),
            ],
        )
        .unwrap()
    }

    #[test]
    fn classifies_tier1_vs_tier2_and_parses_prepared_params() {
        let s = schema();
        let ParsedSql::Select(t1) = parse_sql(
            "SELECT state, COUNT(*), SUM(income), MIN(age), MAX(age), AVG(income) \
             FROM customers WHERE age >= $1 AND married = true GROUP BY state ORDER BY state LIMIT 5",
            &s,
        )
        .unwrap() else {
            panic!("expected select");
        };
        assert_eq!(t1.tier, ExecutionTier::Tier1PreCompiled);
        assert_eq!(t1.group_by, vec![GroupKeyExpr::column("state")]);
        assert_eq!(t1.aggs.len(), 5);
        assert_eq!(t1.limit, Some(5));

        let ParsedSql::Select(t2) = parse_sql(
            "SELECT SUM(income * (100 - age)) AS weighted FROM customers WHERE age >= $1",
            &s,
        )
        .unwrap() else {
            panic!("expected select");
        };
        assert_eq!(t2.tier, ExecutionTier::Tier2Jit);
        assert_eq!(t2.tier2_shapes.len(), 1);
    }
}
