use crate::query::{CompareOp, Filter, Predicate};
use crate::segment::{ColumnData, Segment};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnZoneMap {
    Bool { has_true: bool, has_false: bool },
    Int { min: u64, max: u64 },
}

/// Lightweight per-segment min/max metadata kept resident in Host RAM
/// for upfront segment pruning (ADR-0008) and untouched-segment isolation
/// during `OPTIMIZE` (ADR-0009).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentZoneMap {
    pub num_rows: usize,
    pub columns: BTreeMap<String, ColumnZoneMap>,
}

impl SegmentZoneMap {
    pub fn from_segment(seg: &Segment) -> Self {
        let mut columns = BTreeMap::new();
        if seg.num_rows == 0 {
            return Self {
                num_rows: 0,
                columns,
            };
        }

        for (name, data) in &seg.columns {
            let zm = match data {
                ColumnData::Bool { bitmap } => {
                    let ones = bitmap.count_ones() as usize;
                    ColumnZoneMap::Bool {
                        has_true: ones > 0,
                        has_false: ones < seg.num_rows,
                    }
                }
                ColumnData::U8 { raw, .. } => {
                    let mut min = u8::MAX;
                    let mut max = u8::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::Int {
                        min: min as u64,
                        max: max as u64,
                    }
                }
                ColumnData::U16 { raw, .. } => {
                    let mut min = u16::MAX;
                    let mut max = u16::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::Int {
                        min: min as u64,
                        max: max as u64,
                    }
                }
                ColumnData::U32 { raw, .. } => {
                    let mut min = u32::MAX;
                    let mut max = u32::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::Int {
                        min: min as u64,
                        max: max as u64,
                    }
                }
            };
            columns.insert(name.clone(), zm);
        }

        Self {
            num_rows: seg.num_rows,
            columns,
        }
    }

    /// Returns `true` if `key` falls within `[min, max]` of `pk_col`.
    pub fn contains_key(&self, pk_col: &str, key: u64) -> bool {
        if self.num_rows == 0 {
            return false;
        }
        match self.columns.get(pk_col) {
            Some(ColumnZoneMap::Int { min, max }) => key >= *min && key <= *max,
            _ => true,
        }
    }

    /// Returns `false` only when it is mathematically impossible for any row
    /// in this segment to satisfy `filter`.
    pub fn may_match_filter(&self, filter: &Filter) -> bool {
        if self.num_rows == 0 {
            return false;
        }
        match filter {
            Filter::Pred(p) => self.may_match_predicate(p),
            Filter::And(children) => children.iter().all(|c| self.may_match_filter(c)),
            Filter::Or(children) => children.iter().any(|c| self.may_match_filter(c)),
            Filter::Not(inner) => !self.must_match_filter(inner),
        }
    }

    /// Returns `true` only when every row in this segment is guaranteed to
    /// satisfy `filter` (used to safely prune `Filter::Not`).
    pub fn must_match_filter(&self, filter: &Filter) -> bool {
        if self.num_rows == 0 {
            return true;
        }
        match filter {
            Filter::Pred(p) => self.must_match_predicate(p),
            Filter::And(children) => children.iter().all(|c| self.must_match_filter(c)),
            Filter::Or(children) => children.iter().any(|c| self.must_match_filter(c)),
            Filter::Not(inner) => !self.may_match_filter(inner),
        }
    }

    pub fn may_match_predicate(&self, pred: &Predicate) -> bool {
        if self.num_rows == 0 {
            return false;
        }
        match pred {
            Predicate::Bool { column, value } => match self.columns.get(column) {
                Some(ColumnZoneMap::Bool {
                    has_true,
                    has_false,
                }) => {
                    if *value {
                        *has_true
                    } else {
                        *has_false
                    }
                }
                _ => true,
            },
            Predicate::Int {
                column,
                op,
                value,
                high,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::Int { min, max }) => match op {
                    CompareOp::Eq => *value >= *min && *value <= *max,
                    CompareOp::Ne => !(*min == *value && *max == *value),
                    CompareOp::Lt => *min < *value,
                    CompareOp::LtEq => *min <= *value,
                    CompareOp::Gt => *max > *value,
                    CompareOp::GtEq => *max >= *value,
                    CompareOp::Between => {
                        let hi = high.unwrap_or(*value);
                        if *value > hi {
                            false
                        } else {
                            *max >= *value && *min <= hi
                        }
                    }
                },
                _ => true,
            },
        }
    }

    pub fn must_match_predicate(&self, pred: &Predicate) -> bool {
        if self.num_rows == 0 {
            return true;
        }
        match pred {
            Predicate::Bool { column, value } => match self.columns.get(column) {
                Some(ColumnZoneMap::Bool {
                    has_true,
                    has_false,
                }) => {
                    if *value {
                        *has_true && !*has_false
                    } else {
                        *has_false && !*has_true
                    }
                }
                _ => false,
            },
            Predicate::Int {
                column,
                op,
                value,
                high,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::Int { min, max }) => match op {
                    CompareOp::Eq => *min == *value && *max == *value,
                    CompareOp::Ne => *value < *min || *value > *max,
                    CompareOp::Lt => *max < *value,
                    CompareOp::LtEq => *max <= *value,
                    CompareOp::Gt => *min > *value,
                    CompareOp::GtEq => *min >= *value,
                    CompareOp::Between => {
                        let hi = high.unwrap_or(*value);
                        *min >= *value && *max <= hi
                    }
                },
                _ => false,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitmap::{AlignedVec, Bitmap};
    use crate::query::col;

    fn make_segment(ages: &[u8], flags: &[bool]) -> Segment {
        let mut seg = Segment::new(1, ages.len());
        let mut raw = AlignedVec::<u8>::new_zeroed(ages.len());
        raw.as_mut_slice().copy_from_slice(ages);
        seg.add_column(
            "age",
            ColumnData::U8 {
                raw,
                bsi: None,
                eq_bitmaps: None,
            },
        );
        let mut bm = Bitmap::new_zeroed(flags.len());
        for (i, &f) in flags.iter().enumerate() {
            if f {
                bm.set(i);
            }
        }
        seg.add_column("active", ColumnData::Bool { bitmap: bm });
        seg
    }

    #[test]
    fn zonemap_prunes_disjoint_ranges_and_bools() {
        let seg = make_segment(&[20, 25, 30, 35], &[true, true, true, true]);
        let zm = SegmentZoneMap::from_segment(&seg);

        assert!(zm.may_match_filter(&col("age").eq(25)));
        assert!(!zm.may_match_filter(&col("age").eq(19)));
        assert!(!zm.may_match_filter(&col("age").eq(36)));
        assert!(!zm.may_match_filter(&col("age").lt(20)));
        assert!(zm.may_match_filter(&col("age").lte(20)));
        assert!(!zm.may_match_filter(&col("age").gt(35)));
        assert!(zm.may_match_filter(&col("age").gte(35)));
        assert!(!zm.may_match_filter(&col("age").between(40, 50)));
        assert!(zm.may_match_filter(&col("age").between(35, 50)));

        // All active == true
        assert!(zm.may_match_filter(&col("active").is_true()));
        assert!(!zm.may_match_filter(&col("active").is_false()));

        // NOT(age >= 20) must be pruned because every row satisfies age >= 20
        assert!(!zm.may_match_filter(&Filter::not(col("age").gte(20))));
        // NOT(age >= 30) cannot be pruned
        assert!(zm.may_match_filter(&Filter::not(col("age").gte(30))));

        // AND / OR combinations
        assert!(!zm.may_match_filter(&Filter::and(vec![
            col("age").gte(20),
            col("active").is_false(),
        ])));
        assert!(zm.may_match_filter(&Filter::or(vec![
            col("age").gt(50),
            col("active").is_true(),
        ])));
    }
}
