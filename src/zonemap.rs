use crate::query::{CompareOp, Filter, Predicate};
use crate::segment::{ColumnData, Segment};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnZoneMap {
    Bool { has_true: bool, has_false: bool },
    Int { min: u64, max: u64 },
    SignedInt { min: i64, max: i64 },
    DictString { min: String, max: String },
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
                ColumnData::U64 { raw, .. } => {
                    let mut min = u64::MAX;
                    let mut max = u64::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::Int { min, max }
                }
                ColumnData::I8 { raw, .. } => {
                    let mut min = i8::MAX;
                    let mut max = i8::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::SignedInt {
                        min: i64::from(min),
                        max: i64::from(max),
                    }
                }
                ColumnData::I16 { raw, .. } => {
                    let mut min = i16::MAX;
                    let mut max = i16::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::SignedInt {
                        min: i64::from(min),
                        max: i64::from(max),
                    }
                }
                ColumnData::I32 { raw, .. } => {
                    let mut min = i32::MAX;
                    let mut max = i32::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::SignedInt {
                        min: i64::from(min),
                        max: i64::from(max),
                    }
                }
                ColumnData::I64 { raw, .. } => {
                    let mut min = i64::MAX;
                    let mut max = i64::MIN;
                    for &v in raw.as_slice() {
                        if v < min {
                            min = v;
                        }
                        if v > max {
                            max = v;
                        }
                    }
                    ColumnZoneMap::SignedInt { min, max }
                }
                ColumnData::DictString { dict, .. } => ColumnZoneMap::DictString {
                    min: dict.min_str().unwrap_or("").to_string(),
                    max: dict.max_str().unwrap_or("").to_string(),
                },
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
            Some(ColumnZoneMap::SignedInt { min, max }) => {
                let lo = (*min as u64) ^ (1u64 << 63);
                let hi = (*max as u64) ^ (1u64 << 63);
                key >= lo && key <= hi
            }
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
                Some(ColumnZoneMap::SignedInt { min, max }) => {
                    let lo = i128::from(*min);
                    let hi_zm = i128::from(*max);
                    let v = i128::from(*value);
                    match op {
                        CompareOp::Eq => v >= lo && v <= hi_zm,
                        CompareOp::Ne => !(lo == v && hi_zm == v),
                        CompareOp::Lt => lo < v,
                        CompareOp::LtEq => lo <= v,
                        CompareOp::Gt => hi_zm > v,
                        CompareOp::GtEq => hi_zm >= v,
                        CompareOp::Between => {
                            let h = i128::from(high.unwrap_or(*value));
                            if v > h {
                                false
                            } else {
                                hi_zm >= v && lo <= h
                            }
                        }
                    }
                }
                _ => true,
            },
            Predicate::SignedInt {
                column,
                op,
                value,
                high,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::SignedInt { min, max }) => match op {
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
                Some(ColumnZoneMap::Int { min, max }) => {
                    let lo = i128::from(*min);
                    let hi_zm = i128::from(*max);
                    let v = i128::from(*value);
                    match op {
                        CompareOp::Eq => v >= lo && v <= hi_zm,
                        CompareOp::Ne => !(lo == v && hi_zm == v),
                        CompareOp::Lt => lo < v,
                        CompareOp::LtEq => lo <= v,
                        CompareOp::Gt => hi_zm > v,
                        CompareOp::GtEq => hi_zm >= v,
                        CompareOp::Between => {
                            let h = i128::from(high.unwrap_or(*value));
                            if v > h {
                                false
                            } else {
                                hi_zm >= v && lo <= h
                            }
                        }
                    }
                }
                _ => true,
            },
            Predicate::String {
                column,
                op,
                value,
                high,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::DictString { min, max }) => match op {
                    CompareOp::Eq => value.as_str() >= min.as_str() && value.as_str() <= max.as_str(),
                    CompareOp::Ne => !(min.as_str() == value.as_str() && max.as_str() == value.as_str()),
                    CompareOp::Lt => min.as_str() < value.as_str(),
                    CompareOp::LtEq => min.as_str() <= value.as_str(),
                    CompareOp::Gt => max.as_str() > value.as_str(),
                    CompareOp::GtEq => max.as_str() >= value.as_str(),
                    CompareOp::Between => {
                        let hi = high.as_deref().unwrap_or(value.as_str());
                        if value.as_str() > hi {
                            false
                        } else {
                            max.as_str() >= value.as_str() && min.as_str() <= hi
                        }
                    }
                },
                _ => true,
            },
            Predicate::StringPrefix {
                column,
                prefix,
                negated,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::DictString { min, max }) => {
                    let may_pos = if prefix.is_empty() {
                        true
                    } else {
                        let max_ok = max.as_str() >= prefix.as_str();
                        let min_ok = min.starts_with(prefix.as_str())
                            || min.as_str() < prefix.as_str();
                        max_ok && min_ok
                    };
                    let must_pos = prefix.is_empty()
                        || (min.starts_with(prefix.as_str()) && max.starts_with(prefix.as_str()));
                    if *negated { !must_pos } else { may_pos }
                }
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
            Predicate::SignedInt {
                column,
                op,
                value,
                high,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::SignedInt { min, max }) => match op {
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
            Predicate::String {
                column,
                op,
                value,
                high,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::DictString { min, max }) => match op {
                    CompareOp::Eq => min.as_str() == value.as_str() && max.as_str() == value.as_str(),
                    CompareOp::Ne => value.as_str() < min.as_str() || value.as_str() > max.as_str(),
                    CompareOp::Lt => max.as_str() < value.as_str(),
                    CompareOp::LtEq => max.as_str() <= value.as_str(),
                    CompareOp::Gt => min.as_str() > value.as_str(),
                    CompareOp::GtEq => min.as_str() >= value.as_str(),
                    CompareOp::Between => {
                        let hi = high.as_deref().unwrap_or(value.as_str());
                        min.as_str() >= value.as_str() && max.as_str() <= hi
                    }
                },
                _ => false,
            },
            Predicate::StringPrefix {
                column,
                prefix,
                negated,
            } => match self.columns.get(column) {
                Some(ColumnZoneMap::DictString { min, max }) => {
                    let may_pos = if prefix.is_empty() {
                        true
                    } else {
                        let max_ok = max.as_str() >= prefix.as_str();
                        let min_ok = min.starts_with(prefix.as_str())
                            || min.as_str() < prefix.as_str();
                        max_ok && min_ok
                    };
                    let must_pos = prefix.is_empty()
                        || (min.starts_with(prefix.as_str()) && max.starts_with(prefix.as_str()));
                    if *negated { !may_pos } else { must_pos }
                }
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

    #[test]
    fn zonemap_prunes_signed_and_64bit_ranges() {
        let mut seg = Segment::new(2, 4);
        let mut raw_i8 = AlignedVec::<i8>::new_zeroed(4);
        raw_i8.as_mut_slice().copy_from_slice(&[-5, -1, 0, 6]);
        seg.add_column("src", ColumnData::I8 { raw: raw_i8, bsi: None });

        let mut raw_i64 = AlignedVec::<i64>::new_zeroed(4);
        raw_i64
            .as_mut_slice()
            .copy_from_slice(&[-100, 10, 435_090_932_899_640_449, 500_000_000_000_000_000]);
        seg.add_column("uid", ColumnData::I64 { raw: raw_i64, bsi: None });

        let zm = SegmentZoneMap::from_segment(&seg);
        assert!(zm.may_match_filter(&col("src").eq_i64(-1)));
        assert!(!zm.may_match_filter(&col("src").eq_i64(-6)));
        assert!(!zm.may_match_filter(&col("src").gt_i64(6)));
        assert!(zm.may_match_filter(&col("src").between_i64(-10, -5)));
        assert!(!zm.may_match_filter(&col("src").between_i64(7, 10)));
        assert!(!zm.may_match_filter(&Filter::not(col("src").gte_i64(-5))));

        assert!(zm.may_match_filter(&col("uid").eq_i64(435_090_932_899_640_449)));
        assert!(!zm.may_match_filter(&col("uid").lt_i64(-100)));

        // Order-preserving signed PK lookup in zone map
        let key_in = (-50i64 as u64) ^ (1u64 << 63);
        let key_out = (-200i64 as u64) ^ (1u64 << 63);
        assert!(zm.contains_key("uid", key_in));
        assert!(!zm.contains_key("uid", key_out));
    }
}
