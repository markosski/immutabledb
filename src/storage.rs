use crate::bitmap::{AlignedVec, Bitmap};
use crate::bsi::BitSlicedIndex;
use crate::segment::{ColumnData, DictCodes, Segment, StringDict};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Default maximum byte length for `VARCHAR` columns when no `(N)` is specified.
pub const DEFAULT_VARCHAR_LEN: u16 = 256;
/// Hard upper bound on `VARCHAR(N)` length so dictionary columns stay bounded (no unbounded `TEXT`).
pub const MAX_VARCHAR_LEN: u16 = 1024;
/// Hard upper bound on distinct values per segment for dictionary-encoded `VARCHAR`.
pub const MAX_DICT_CARDINALITY_PER_SEGMENT: usize = 250_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColumnType {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    /// Calendar date stored internally as signed `i32` days since `1970-01-01`.
    Date,
    /// Timestamp stored internally as signed `i64` Unix seconds since `1970-01-01 00:00:00`.
    Timestamp,
    /// Fixed-length small string (`1 <= len <= 8` bytes), packed big-endian into `u8`/`u16`/`u32`/`u64`.
    Char(u8),
    /// Bounded dictionary-encoded string (`1 <= max_len <= MAX_VARCHAR_LEN`).
    Varchar(u16),
}

impl ColumnType {
    /// Returns `true` for signed integer and temporal (`Date`, `Timestamp`) columns.
    #[inline]
    pub fn is_signed(self) -> bool {
        matches!(
            self,
            ColumnType::I8
                | ColumnType::I16
                | ColumnType::I32
                | ColumnType::I64
                | ColumnType::Date
                | ColumnType::Timestamp
        )
    }

    /// Returns `true` for `CHAR(N)` or `VARCHAR(N)` string columns.
    #[inline]
    pub fn is_string(self) -> bool {
        matches!(self, ColumnType::Char(_) | ColumnType::Varchar(_))
    }
}

/// Fixed-width storage byte size (`1`, `2`, `4`, or `8`) for `CHAR(1..=8)`.
#[inline]
pub fn char_storage_width(len: u8) -> usize {
    match len {
        0 | 1 => 1,
        2 => 2,
        3 | 4 => 4,
        _ => 8,
    }
}

/// Pack a short string (`s.len() <= len <= 8`) into a big-endian unsigned integer
/// right-padded with `0u8` bytes up to `char_storage_width(len)` bytes.
/// Integer order on the returned `u64` matches lexicographic byte order.
pub fn pack_char_be(s: &str, len: u8) -> Result<u64, String> {
    let bytes = s.as_bytes();
    if bytes.len() > len as usize {
        return Err(format!(
            "string '{s}' ({} bytes) exceeds CHAR({len}) limit",
            bytes.len()
        ));
    }
    let width = char_storage_width(len);
    let mut val = 0u64;
    for i in 0..width {
        let b = bytes.get(i).copied().unwrap_or(0);
        val = (val << 8) | u64::from(b);
    }
    Ok(val)
}

/// Compute the inclusive `[lo, hi]` packed `u64` range matching `LIKE 'prefix%'` on `CHAR(len)`.
pub fn pack_char_prefix_range(prefix: &str, len: u8) -> Result<(u64, u64), String> {
    let bytes = prefix.as_bytes();
    if bytes.len() > len as usize {
        return Err(format!(
            "prefix '{prefix}' ({} bytes) exceeds CHAR({len}) limit",
            bytes.len()
        ));
    }
    let width = char_storage_width(len);
    let mut lo = 0u64;
    let mut hi = 0u64;
    for i in 0..width {
        let b_lo = bytes.get(i).copied().unwrap_or(0);
        let b_hi = bytes.get(i).copied().unwrap_or(0xFF);
        lo = (lo << 8) | u64::from(b_lo);
        hi = (hi << 8) | u64::from(b_hi);
    }
    Ok((lo, hi))
}

/// Unpack a big-endian `CHAR(len)` value back into a UTF-8 `String`, trimming trailing NUL padding.
pub fn unpack_char_be(val: u64, len: u8) -> String {
    let width = char_storage_width(len);
    let mut buf = [0u8; 8];
    for i in 0..width {
        let shift = (width - 1 - i) * 8;
        buf[i] = ((val >> shift) & 0xFF) as u8;
    }
    let mut end = (len as usize).min(width);
    while end > 0 && buf[end - 1] == 0 {
        end -= 1;
    }
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Convert a Gregorian `(year, month, day)` to signed days since `1970-01-01`
/// using Howard Hinnant's civil-from-days algorithm.
pub fn days_from_civil(year: i32, month: u32, day: u32) -> Result<i32, String> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(format!("invalid calendar date {year:04}-{month:02}-{day:02}"));
    }
    let y = i64::from(year) - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    i32::try_from(days).map_err(|_| format!("date out of i32 range: {year:04}-{month:02}-{day:02}"))
}

/// Convert signed days since `1970-01-01` back to `(year, month, day)`.
pub fn civil_from_days(days: i32) -> (i32, u32, u32) {
    let z = i64::from(days) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m as u32, d as u32)
}

/// Parse an ISO date string (`YYYY-MM-DD`) or raw integer days since `1970-01-01`.
pub fn parse_date_days(s: &str) -> Result<i32, String> {
    let s = s.trim();
    if let Ok(days) = s.parse::<i32>() {
        return Ok(days);
    }
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 {
        return Err(format!("invalid DATE literal '{s}' (expected YYYY-MM-DD)"));
    }
    let year: i32 = parts[0]
        .parse()
        .map_err(|_| format!("invalid year in DATE '{s}'"))?;
    let month: u32 = parts[1]
        .parse()
        .map_err(|_| format!("invalid month in DATE '{s}'"))?;
    let day: u32 = parts[2]
        .parse()
        .map_err(|_| format!("invalid day in DATE '{s}'"))?;
    days_from_civil(year, month, day)
}

/// Format days since `1970-01-01` as `YYYY-MM-DD`.
pub fn format_date_days(days: i32) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Parse an ISO timestamp (`YYYY-MM-DD HH:MM:SS`, `YYYY-MM-DDTHH:MM:SS[Z]`) or raw Unix seconds.
pub fn parse_timestamp_secs(s: &str) -> Result<i64, String> {
    let s = s.trim();
    if let Ok(secs) = s.parse::<i64>() {
        return Ok(secs);
    }
    let s_clean = s.trim_end_matches('Z').trim_end_matches('z');
    let (date_part, time_part) = s_clean
        .split_once(' ')
        .or_else(|| s_clean.split_once('T'))
        .or_else(|| s_clean.split_once('t'))
        .ok_or_else(|| {
            format!("invalid TIMESTAMP literal '{s}' (expected YYYY-MM-DD HH:MM:SS)")
        })?;
    let days = i64::from(parse_date_days(date_part)?);
    let time_no_frac = time_part.split('.').next().unwrap_or(time_part);
    let tparts: Vec<&str> = time_no_frac.split(':').collect();
    if tparts.len() != 3 {
        return Err(format!(
            "invalid time in TIMESTAMP '{s}' (expected HH:MM:SS)"
        ));
    }
    let hour: i64 = tparts[0]
        .parse()
        .map_err(|_| format!("invalid hour in TIMESTAMP '{s}'"))?;
    let min: i64 = tparts[1]
        .parse()
        .map_err(|_| format!("invalid minute in TIMESTAMP '{s}'"))?;
    let sec: i64 = tparts[2]
        .parse()
        .map_err(|_| format!("invalid second in TIMESTAMP '{s}'"))?;
    if !(0..=23).contains(&hour) || !(0..=59).contains(&min) || !(0..=59).contains(&sec) {
        return Err(format!("out-of-range time in TIMESTAMP '{s}'"));
    }
    Ok(days * 86_400 + hour * 3_600 + min * 60 + sec)
}

/// Format Unix seconds as `YYYY-MM-DD HH:MM:SS`.
pub fn format_timestamp_secs(secs: i64) -> String {
    let days = secs.div_euclid(86_400) as i32;
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02} {hour:02}:{min:02}:{sec:02}")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnSpec {
    pub name: String,
    pub col_type: ColumnType,
    pub build_bsi: bool,
    pub build_eq_bitmaps: bool,
}

impl ColumnSpec {
    pub fn bool(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::Bool,
            build_bsi: false,
            build_eq_bitmaps: false,
        }
    }

    pub fn u8(name: impl Into<String>, build_bsi: bool, build_eq_bitmaps: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::U8,
            build_bsi,
            build_eq_bitmaps,
        }
    }

    pub fn u16(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::U16,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn u32(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::U32,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn u64(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::U64,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn i8(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::I8,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn i16(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::I16,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn i32(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::I32,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn i64(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::I64,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn date(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::Date,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn timestamp(name: impl Into<String>, build_bsi: bool) -> Self {
        Self {
            name: name.into(),
            col_type: ColumnType::Timestamp,
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn char(name: impl Into<String>, len: u8, build_bsi: bool) -> Self {
        let clamped = len.clamp(1, 8);
        Self {
            name: name.into(),
            col_type: ColumnType::Char(clamped),
            build_bsi,
            build_eq_bitmaps: false,
        }
    }

    pub fn varchar(name: impl Into<String>, max_len: u16, build_bsi: bool) -> Self {
        let clamped = max_len.clamp(1, MAX_VARCHAR_LEN);
        Self {
            name: name.into(),
            col_type: ColumnType::Varchar(clamped),
            build_bsi,
            build_eq_bitmaps: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableSchema {
    pub primary_key: String,
    pub columns: Vec<ColumnSpec>,
}

impl TableSchema {
    pub fn new(primary_key: impl Into<String>, columns: Vec<ColumnSpec>) -> Result<Self, String> {
        let primary_key = primary_key.into();
        let pk_col = columns
            .iter()
            .find(|c| c.name == primary_key)
            .ok_or_else(|| format!("primary key column '{primary_key}' not found in schema"))?;
        if matches!(pk_col.col_type, ColumnType::Bool | ColumnType::Varchar(_)) {
            return Err(format!(
                "primary key column '{primary_key}' must be an integer, temporal, or CHAR(1..=8) type"
            ));
        }
        Ok(Self {
            primary_key,
            columns,
        })
    }

    pub fn pk_index(&self) -> usize {
        self.columns
            .iter()
            .position(|c| c.name == self.primary_key)
            .expect("validated primary key exists")
    }

    pub fn validate_row(&self, row: &Row) -> Result<u64, String> {
        if row.values.len() != self.columns.len() {
            return Err(format!(
                "row has {} values, expected {}",
                row.values.len(),
                self.columns.len()
            ));
        }
        for (spec, val) in self.columns.iter().zip(&row.values) {
            if !val.matches_column_type(spec.col_type) {
                return Err(format!(
                    "type mismatch for column '{}': expected {:?}",
                    spec.name, spec.col_type
                ));
            }
        }
        row.values[self.pk_index()]
            .as_u64()
            .ok_or_else(|| "primary key value is not integer".to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub enum ScalarValue {
    Bool(bool),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    Str(String),
}

impl ScalarValue {
    /// Order-preserving `u64` primary-key encoding.
    /// Unsigned values map directly; signed values flip bit 63 so negative keys
    /// sort strictly before non-negative keys in `u64` order.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            ScalarValue::U8(v) => Some(*v as u64),
            ScalarValue::U16(v) => Some(*v as u64),
            ScalarValue::U32(v) => Some(*v as u64),
            ScalarValue::U64(v) => Some(*v),
            ScalarValue::I8(v) => Some((i64::from(*v) as u64) ^ (1u64 << 63)),
            ScalarValue::I16(v) => Some((i64::from(*v) as u64) ^ (1u64 << 63)),
            ScalarValue::I32(v) => Some((i64::from(*v) as u64) ^ (1u64 << 63)),
            ScalarValue::I64(v) => Some((*v as u64) ^ (1u64 << 63)),
            ScalarValue::Bool(_) | ScalarValue::Str(_) => None,
        }
    }

    #[inline]
    pub fn matches_column_type(&self, ct: ColumnType) -> bool {
        match (ct, self) {
            (ColumnType::Bool, ScalarValue::Bool(_))
            | (ColumnType::U8, ScalarValue::U8(_))
            | (ColumnType::U16, ScalarValue::U16(_))
            | (ColumnType::U32, ScalarValue::U32(_))
            | (ColumnType::U64, ScalarValue::U64(_))
            | (ColumnType::I8, ScalarValue::I8(_))
            | (ColumnType::I16, ScalarValue::I16(_))
            | (ColumnType::I32 | ColumnType::Date, ScalarValue::I32(_))
            | (ColumnType::I64 | ColumnType::Timestamp, ScalarValue::I64(_))
            | (ColumnType::Varchar(_), ScalarValue::Str(_)) => true,
            (ColumnType::Char(len), ScalarValue::U8(_)) => char_storage_width(len) == 1,
            (ColumnType::Char(len), ScalarValue::U16(_)) => char_storage_width(len) == 2,
            (ColumnType::Char(len), ScalarValue::U32(_)) => char_storage_width(len) == 4,
            (ColumnType::Char(len), ScalarValue::U64(_)) => char_storage_width(len) == 8,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub struct Row {
    pub values: Vec<ScalarValue>,
}

impl Row {
    pub fn new(values: Vec<ScalarValue>) -> Self {
        Self { values }
    }
}

/// Append-only staged mutation (ADR-0009 Option A).
/// Staged mutations are completely orthogonal to live queries and are only
/// reconciled into new immutable BSI segments during an explicit `OPTIMIZE`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub enum StagedMutation {
    Insert { key: u64, row: Row },
    Update { key: u64, row: Row },
    /// Partial column update (used by SQL `UPDATE table SET col = val WHERE pk = key`).
    Patch {
        key: u64,
        updates: Vec<(usize, ScalarValue)>,
    },
    Delete { key: u64 },
}

impl StagedMutation {
    pub fn key(&self) -> u64 {
        match self {
            StagedMutation::Insert { key, .. }
            | StagedMutation::Update { key, .. }
            | StagedMutation::Patch { key, .. }
            | StagedMutation::Delete { key } => *key,
        }
    }
}

/// Columnar batch used by bulk loaders (`COPY ... FROM`) so millions of rows can be
/// staged without per-row `Vec<ScalarValue>` heap allocations (ADR-0009 Option A).
#[derive(Debug, Clone, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub enum ColumnBuffer {
    Bool(Vec<bool>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    Str(Vec<String>),
}

impl ColumnBuffer {
    pub fn len(&self) -> usize {
        match self {
            ColumnBuffer::Bool(v) => v.len(),
            ColumnBuffer::U8(v) => v.len(),
            ColumnBuffer::U16(v) => v.len(),
            ColumnBuffer::U32(v) => v.len(),
            ColumnBuffer::U64(v) => v.len(),
            ColumnBuffer::I8(v) => v.len(),
            ColumnBuffer::I16(v) => v.len(),
            ColumnBuffer::I32(v) => v.len(),
            ColumnBuffer::I64(v) => v.len(),
            ColumnBuffer::Str(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get_scalar(&self, row: usize) -> ScalarValue {
        match self {
            ColumnBuffer::Bool(v) => ScalarValue::Bool(v[row]),
            ColumnBuffer::U8(v) => ScalarValue::U8(v[row]),
            ColumnBuffer::U16(v) => ScalarValue::U16(v[row]),
            ColumnBuffer::U32(v) => ScalarValue::U32(v[row]),
            ColumnBuffer::U64(v) => ScalarValue::U64(v[row]),
            ColumnBuffer::I8(v) => ScalarValue::I8(v[row]),
            ColumnBuffer::I16(v) => ScalarValue::I16(v[row]),
            ColumnBuffer::I32(v) => ScalarValue::I32(v[row]),
            ColumnBuffer::I64(v) => ScalarValue::I64(v[row]),
            ColumnBuffer::Str(v) => ScalarValue::Str(v[row].clone()),
        }
    }

    pub fn slice(&self, start: usize, end: usize) -> Self {
        match self {
            ColumnBuffer::Bool(v) => ColumnBuffer::Bool(v[start..end].to_vec()),
            ColumnBuffer::U8(v) => ColumnBuffer::U8(v[start..end].to_vec()),
            ColumnBuffer::U16(v) => ColumnBuffer::U16(v[start..end].to_vec()),
            ColumnBuffer::U32(v) => ColumnBuffer::U32(v[start..end].to_vec()),
            ColumnBuffer::U64(v) => ColumnBuffer::U64(v[start..end].to_vec()),
            ColumnBuffer::I8(v) => ColumnBuffer::I8(v[start..end].to_vec()),
            ColumnBuffer::I16(v) => ColumnBuffer::I16(v[start..end].to_vec()),
            ColumnBuffer::I32(v) => ColumnBuffer::I32(v[start..end].to_vec()),
            ColumnBuffer::I64(v) => ColumnBuffer::I64(v[start..end].to_vec()),
            ColumnBuffer::Str(v) => ColumnBuffer::Str(v[start..end].to_vec()),
        }
    }
}

/// Build a lexicographically sorted per-segment dictionary-encoded `ColumnData::DictString`.
fn compile_dict_string_slice<'a>(
    col_name: &str,
    max_len: u16,
    build_bsi: bool,
    vals: impl ExactSizeIterator<Item = &'a str> + Clone,
) -> Result<ColumnData, String> {
    let n = vals.len();
    let mut uniq_set: HashMap<&'a str, ()> = HashMap::new();
    for s in vals.clone() {
        if s.len() > max_len as usize {
            return Err(format!(
                "column '{col_name}': string length {} exceeds VARCHAR({max_len}) limit",
                s.len()
            ));
        }
        uniq_set.entry(s).or_insert(());
        if uniq_set.len() > MAX_DICT_CARDINALITY_PER_SEGMENT {
            return Err(format!(
                "column '{col_name}': segment distinct count exceeds MAX_DICT_CARDINALITY_PER_SEGMENT ({MAX_DICT_CARDINALITY_PER_SEGMENT}); unbounded TEXT columns are not supported"
            ));
        }
    }
    let mut sorted: Vec<String> = uniq_set.into_keys().map(ToOwned::to_owned).collect();
    sorted.sort_unstable();
    let card = sorted.len();
    let mut lookup: HashMap<&str, u32> = HashMap::with_capacity(card);
    for (idx, s) in sorted.iter().enumerate() {
        lookup.insert(s.as_str(), idx as u32);
    }

    let (codes, bsi) = if card <= 256 {
        let mut raw = AlignedVec::<u8>::new_zeroed(n);
        let dst = raw.as_mut_slice();
        for (r, s) in vals.enumerate() {
            dst[r] = lookup[s] as u8;
        }
        let max_code = card.saturating_sub(1) as u8;
        let bsi = if build_bsi {
            let bw = if max_code == 0 {
                1
            } else {
                (8 - max_code.leading_zeros()) as usize
            };
            Some(BitSlicedIndex::from_u8(raw.as_slice(), bw))
        } else {
            None
        };
        (DictCodes::U8(raw), bsi)
    } else if card <= 65_536 {
        let mut raw = AlignedVec::<u16>::new_zeroed(n);
        let dst = raw.as_mut_slice();
        for (r, s) in vals.enumerate() {
            dst[r] = lookup[s] as u16;
        }
        let max_code = card.saturating_sub(1) as u16;
        let bsi = if build_bsi {
            let bw = if max_code == 0 {
                1
            } else {
                (16 - max_code.leading_zeros()) as usize
            };
            Some(BitSlicedIndex::from_u16(raw.as_slice(), bw))
        } else {
            None
        };
        (DictCodes::U16(raw), bsi)
    } else {
        let mut raw = AlignedVec::<u32>::new_zeroed(n);
        let dst = raw.as_mut_slice();
        for (r, s) in vals.enumerate() {
            dst[r] = lookup[s];
        }
        let max_code = card.saturating_sub(1) as u32;
        let bsi = if build_bsi {
            let bw = if max_code == 0 {
                1
            } else {
                (32 - max_code.leading_zeros()) as usize
            };
            Some(BitSlicedIndex::from_u32(raw.as_slice(), bw))
        } else {
            None
        };
        (DictCodes::U32(raw), bsi)
    };

    Ok(ColumnData::DictString {
        dict: Arc::new(StringDict::new(sorted)),
        codes,
        bsi,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub struct ColumnarBatch {
    pub num_rows: usize,
    pub columns: Vec<ColumnBuffer>,
    pub min_pk: u64,
    pub max_pk: u64,
}

/// Compile a columnar batch directly into an immutable `Segment` (chunked range `start..end`).
pub fn compile_columnar_slice(
    id: u64,
    schema: &TableSchema,
    batch: &ColumnarBatch,
    start: usize,
    end: usize,
) -> Result<Segment, String> {
    let n = end - start;
    let mut seg = Segment::new(id, n);

    for (col_idx, spec) in schema.columns.iter().enumerate() {
        let col_data = match (&spec.col_type, &batch.columns[col_idx]) {
            (ColumnType::Bool, ColumnBuffer::Bool(vals)) => {
                let mut bm = Bitmap::new_zeroed(n);
                for (r, &v) in vals[start..end].iter().enumerate() {
                    if v {
                        bm.set(r);
                    }
                }
                ColumnData::Bool { bitmap: bm }
            }
            (ColumnType::U8 | ColumnType::Char(1), ColumnBuffer::U8(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<u8>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let max_v = slice.iter().copied().max().unwrap_or(0);
                let bsi = if spec.build_bsi {
                    let bw = if max_v == 0 {
                        1
                    } else {
                        (8 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u8(raw.as_slice(), bw))
                } else {
                    None
                };
                let eq_bitmaps = if spec.build_eq_bitmaps {
                    let card = (max_v as usize) + 1;
                    let mut bms: Vec<Bitmap> = (0..card).map(|_| Bitmap::new_zeroed(n)).collect();
                    for (r, &v) in slice.iter().enumerate() {
                        bms[v as usize].set(r);
                    }
                    Some(bms)
                } else {
                    None
                };
                ColumnData::U8 {
                    raw,
                    bsi,
                    eq_bitmaps,
                }
            }
            (ColumnType::U16 | ColumnType::Char(2), ColumnBuffer::U16(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<u16>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let max_v = slice.iter().copied().max().unwrap_or(0);
                let bsi = if spec.build_bsi {
                    let bw = if max_v == 0 {
                        1
                    } else {
                        (16 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u16(raw.as_slice(), bw))
                } else {
                    None
                };
                ColumnData::U16 { raw, bsi }
            }
            (ColumnType::U32 | ColumnType::Char(3..=4), ColumnBuffer::U32(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<u32>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let max_v = slice.iter().copied().max().unwrap_or(0);
                let bsi = if spec.build_bsi {
                    let bw = if max_v == 0 {
                        1
                    } else {
                        (32 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u32(raw.as_slice(), bw))
                } else {
                    None
                };
                ColumnData::U32 { raw, bsi }
            }
            (ColumnType::U64 | ColumnType::Char(5..=8), ColumnBuffer::U64(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<u64>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let max_v = slice.iter().copied().max().unwrap_or(0);
                let bsi = if spec.build_bsi {
                    let bw = if max_v == 0 {
                        1
                    } else {
                        (64 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u64(raw.as_slice(), bw))
                } else {
                    None
                };
                ColumnData::U64 { raw, bsi }
            }
            (ColumnType::I8, ColumnBuffer::I8(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<i8>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i8(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I8 { raw, bsi }
            }
            (ColumnType::I16, ColumnBuffer::I16(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<i16>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i16(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I16 { raw, bsi }
            }
            (ColumnType::I32 | ColumnType::Date, ColumnBuffer::I32(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<i32>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i32(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I32 { raw, bsi }
            }
            (ColumnType::I64 | ColumnType::Timestamp, ColumnBuffer::I64(vals)) => {
                let slice = &vals[start..end];
                let mut raw = AlignedVec::<i64>::new_zeroed(n);
                raw.as_mut_slice().copy_from_slice(slice);
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i64(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I64 { raw, bsi }
            }
            (ColumnType::Varchar(max_len), ColumnBuffer::Str(vals)) => {
                compile_dict_string_slice(
                    &spec.name,
                    *max_len,
                    spec.build_bsi,
                    vals[start..end].iter().map(String::as_str),
                )?
            }
            _ => return Err(format!("column buffer type mismatch for '{}'", spec.name)),
        };
        seg.add_column(spec.name.clone(), col_data);
    }

    Ok(seg)
}

/// Thread-safe staging log for `INSERT`, `UPDATE`, `DELETE`, and bulk `COPY` operations.
#[derive(Debug, Default)]
pub struct StagingLog {
    entries: Mutex<Vec<StagedMutation>>,
    bulk_batches: Mutex<Vec<ColumnarBatch>>,
}

impl StagingLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append_insert(&self, schema: &TableSchema, row: Row) -> Result<u64, String> {
        let key = schema.validate_row(&row)?;
        let mut guard = self.entries.lock().unwrap();
        guard.push(StagedMutation::Insert { key, row });
        Ok(key)
    }

    pub fn append_update(&self, schema: &TableSchema, row: Row) -> Result<u64, String> {
        let key = schema.validate_row(&row)?;
        let mut guard = self.entries.lock().unwrap();
        guard.push(StagedMutation::Update { key, row });
        Ok(key)
    }

    pub fn append_patch(
        &self,
        schema: &TableSchema,
        key: u64,
        updates: Vec<(usize, ScalarValue)>,
    ) -> Result<(), String> {
        for (col_idx, val) in &updates {
            let spec = schema
                .columns
                .get(*col_idx)
                .ok_or_else(|| format!("column index {col_idx} out of bounds"))?;
            if !val.matches_column_type(spec.col_type) {
                return Err(format!(
                    "type mismatch for column '{}': expected {:?}",
                    spec.name, spec.col_type
                ));
            }
        }
        let mut guard = self.entries.lock().unwrap();
        guard.push(StagedMutation::Patch { key, updates });
        Ok(())
    }

    pub fn append_delete(&self, key: u64) {
        let mut guard = self.entries.lock().unwrap();
        guard.push(StagedMutation::Delete { key });
    }

    /// Re-insert an already-validated mutation (used during `pwal` crash recovery).
    pub fn append_raw_mutation(&self, mutation: StagedMutation) {
        self.entries.lock().unwrap().push(mutation);
    }

    pub fn append_bulk_batch(&self, batch: ColumnarBatch) {
        if batch.num_rows > 0 {
            self.bulk_batches.lock().unwrap().push(batch);
        }
    }

    pub fn pending_count(&self) -> usize {
        let row_muts = self.entries.lock().unwrap().len();
        let bulk_rows: usize = self
            .bulk_batches
            .lock()
            .unwrap()
            .iter()
            .map(|b| b.num_rows)
            .sum();
        row_muts + bulk_rows
    }

    /// Atomically drains the currently staged mutations for an `OPTIMIZE` pass.
    /// Any mutations appended after this call remain queued for the next `OPTIMIZE`.
    pub fn take_batch(&self) -> Vec<StagedMutation> {
        let mut guard = self.entries.lock().unwrap();
        std::mem::take(&mut *guard)
    }

    pub fn take_bulk_batches(&self) -> Vec<ColumnarBatch> {
        let mut guard = self.bulk_batches.lock().unwrap();
        std::mem::take(&mut *guard)
    }

    pub(crate) fn restore_batch(
        &self,
        mut mutations: Vec<StagedMutation>,
        mut bulk_batches: Vec<ColumnarBatch>,
    ) {
        let mut entries = self.entries.lock().unwrap();
        let mut batches = self.bulk_batches.lock().unwrap();
        mutations.append(&mut entries);
        bulk_batches.append(&mut batches);
        *entries = mutations;
        *batches = bulk_batches;
    }
}

/// Compile a slice of typed rows into an immutable `Segment` with raw arrays,
/// BSIs, and optional equality bitmaps according to `schema`.
pub fn compile_segment(id: u64, schema: &TableSchema, rows: &[Row]) -> Result<Segment, String> {
    let n = rows.len();
    let mut seg = Segment::new(id, n);

    for (col_idx, spec) in schema.columns.iter().enumerate() {
        let col_data = match spec.col_type {
            ColumnType::Bool => {
                let mut bm = Bitmap::new_zeroed(n);
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::Bool(true) = row.values[col_idx] {
                        bm.set(r);
                    }
                }
                ColumnData::Bool { bitmap: bm }
            }
            ColumnType::U8 | ColumnType::Char(1) => {
                let mut raw = AlignedVec::<u8>::new_zeroed(n);
                let mut max_v = 0u8;
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::U8(v) = row.values[col_idx] {
                        dst[r] = v;
                        if v > max_v {
                            max_v = v;
                        }
                    } else {
                        return Err(format!("invalid u8 value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    let bit_width = if max_v == 0 {
                        1
                    } else {
                        (8 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u8(raw.as_slice(), bit_width))
                } else {
                    None
                };
                let eq_bitmaps = if spec.build_eq_bitmaps {
                    let card = (max_v as usize) + 1;
                    let mut bms: Vec<Bitmap> = (0..card).map(|_| Bitmap::new_zeroed(n)).collect();
                    for (r, &v) in raw.as_slice().iter().enumerate() {
                        bms[v as usize].set(r);
                    }
                    Some(bms)
                } else {
                    None
                };
                ColumnData::U8 {
                    raw,
                    bsi,
                    eq_bitmaps,
                }
            }
            ColumnType::U16 | ColumnType::Char(2) => {
                let mut raw = AlignedVec::<u16>::new_zeroed(n);
                let mut max_v = 0u16;
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::U16(v) = row.values[col_idx] {
                        dst[r] = v;
                        if v > max_v {
                            max_v = v;
                        }
                    } else {
                        return Err(format!("invalid u16 value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    let bit_width = if max_v == 0 {
                        1
                    } else {
                        (16 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u16(raw.as_slice(), bit_width))
                } else {
                    None
                };
                ColumnData::U16 { raw, bsi }
            }
            ColumnType::U32 | ColumnType::Char(3..=4) => {
                let mut raw = AlignedVec::<u32>::new_zeroed(n);
                let mut max_v = 0u32;
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::U32(v) = row.values[col_idx] {
                        dst[r] = v;
                        if v > max_v {
                            max_v = v;
                        }
                    } else {
                        return Err(format!("invalid u32 value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    let bit_width = if max_v == 0 {
                        1
                    } else {
                        (32 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u32(raw.as_slice(), bit_width))
                } else {
                    None
                };
                ColumnData::U32 { raw, bsi }
            }
            ColumnType::U64 | ColumnType::Char(5..=8) => {
                let mut raw = AlignedVec::<u64>::new_zeroed(n);
                let mut max_v = 0u64;
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::U64(v) = row.values[col_idx] {
                        dst[r] = v;
                        if v > max_v {
                            max_v = v;
                        }
                    } else {
                        return Err(format!("invalid u64 value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    let bit_width = if max_v == 0 {
                        1
                    } else {
                        (64 - max_v.leading_zeros()) as usize
                    };
                    Some(BitSlicedIndex::from_u64(raw.as_slice(), bit_width))
                } else {
                    None
                };
                ColumnData::U64 { raw, bsi }
            }
            ColumnType::I8 => {
                let mut raw = AlignedVec::<i8>::new_zeroed(n);
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::I8(v) = row.values[col_idx] {
                        dst[r] = v;
                    } else {
                        return Err(format!("invalid i8 value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i8(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I8 { raw, bsi }
            }
            ColumnType::I16 => {
                let mut raw = AlignedVec::<i16>::new_zeroed(n);
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::I16(v) = row.values[col_idx] {
                        dst[r] = v;
                    } else {
                        return Err(format!("invalid i16 value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i16(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I16 { raw, bsi }
            }
            ColumnType::I32 | ColumnType::Date => {
                let mut raw = AlignedVec::<i32>::new_zeroed(n);
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::I32(v) = row.values[col_idx] {
                        dst[r] = v;
                    } else {
                        return Err(format!("invalid i32/date value in column {}", spec.name));
                    }
                }
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i32(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I32 { raw, bsi }
            }
            ColumnType::I64 | ColumnType::Timestamp => {
                let mut raw = AlignedVec::<i64>::new_zeroed(n);
                let dst = raw.as_mut_slice();
                for (r, row) in rows.iter().enumerate() {
                    if let ScalarValue::I64(v) = row.values[col_idx] {
                        dst[r] = v;
                    } else {
                        return Err(format!(
                            "invalid i64/timestamp value in column {}",
                            spec.name
                        ));
                    }
                }
                let bsi = if spec.build_bsi {
                    Some(BitSlicedIndex::from_i64(raw.as_slice()))
                } else {
                    None
                };
                ColumnData::I64 { raw, bsi }
            }
            ColumnType::Varchar(max_len) => {
                let mut refs: Vec<&str> = Vec::with_capacity(n);
                for row in rows {
                    if let ScalarValue::Str(s) = &row.values[col_idx] {
                        refs.push(s.as_str());
                    } else {
                        return Err(format!("invalid string value in column {}", spec.name));
                    }
                }
                compile_dict_string_slice(
                    &spec.name,
                    max_len,
                    spec.build_bsi,
                    refs.into_iter(),
                )?
            }
            ColumnType::Char(_) => {
                return Err(format!(
                    "unsupported CHAR width in column '{}'",
                    spec.name
                ));
            }
        };
        seg.add_column(spec.name.clone(), col_data);
    }

    Ok(seg)
}

fn segment_columns<'a>(
    schema: &TableSchema,
    seg: &'a Segment,
) -> Result<Vec<&'a ColumnData>, String> {
    schema
        .columns
        .iter()
        .map(|spec| {
            seg.column(&spec.name)
                .ok_or_else(|| format!("segment {} missing column '{}'", seg.id, spec.name))
        })
        .collect()
}

fn segment_scalar(col: &ColumnData, row: usize) -> ScalarValue {
    match col {
        ColumnData::Bool { bitmap } => ScalarValue::Bool(bitmap.get(row)),
        ColumnData::U8 { raw, .. } => ScalarValue::U8(raw[row]),
        ColumnData::U16 { raw, .. } => ScalarValue::U16(raw[row]),
        ColumnData::U32 { raw, .. } => ScalarValue::U32(raw[row]),
        ColumnData::U64 { raw, .. } => ScalarValue::U64(raw[row]),
        ColumnData::I8 { raw, .. } => ScalarValue::I8(raw[row]),
        ColumnData::I16 { raw, .. } => ScalarValue::I16(raw[row]),
        ColumnData::I32 { raw, .. } => ScalarValue::I32(raw[row]),
        ColumnData::I64 { raw, .. } => ScalarValue::I64(raw[row]),
        ColumnData::DictString { dict, codes, .. } => {
            let code = codes.get_code(row);
            ScalarValue::Str(dict.get(code).unwrap_or("").to_string())
        }
    }
}

/// Extract typed `(primary_key, Row)` pairs from an existing immutable segment.
pub fn extract_rows_from_segment(
    schema: &TableSchema,
    seg: &Segment,
) -> Result<Vec<(u64, Row)>, String> {
    let pk_idx = schema.pk_index();
    let cols = segment_columns(schema, seg)?;
    (0..seg.num_rows)
        .map(|r| {
            let values = cols.iter().map(|col| segment_scalar(col, r)).collect();
            let row = Row::new(values);
            let key = row.values[pk_idx]
                .as_u64()
                .ok_or_else(|| "primary key value is not integer".to_string())?;
            Ok((key, row))
        })
        .collect()
}

enum ReconcileSource<'a> {
    Segment(Vec<&'a ColumnData>),
    Mutations(&'a [StagedMutation]),
    Bulk(&'a ColumnarBatch),
}

impl ReconcileSource<'_> {
    fn key(&self, row: usize, pk_idx: usize) -> u64 {
        match self {
            Self::Segment(cols) => segment_scalar(cols[pk_idx], row).as_u64().unwrap(),
            Self::Mutations(mutations) => mutations[row].key(),
            Self::Bulk(batch) => batch.columns[pk_idx].get_scalar(row).as_u64().unwrap_or(0),
        }
    }

    fn apply(&self, index: usize, row: &mut Option<Row>) {
        match self {
            Self::Segment(cols) => {
                *row = Some(Row::new(
                    cols.iter().map(|col| segment_scalar(col, index)).collect(),
                ));
            }
            Self::Bulk(batch) => {
                *row = Some(Row::new(
                    batch
                        .columns
                        .iter()
                        .map(|col| col.get_scalar(index))
                        .collect(),
                ));
            }
            Self::Mutations(mutations) => match &mutations[index] {
                StagedMutation::Insert { row: value, .. }
                | StagedMutation::Update { row: value, .. } => {
                    *row = Some(value.clone());
                }
                StagedMutation::Patch { updates, .. } => {
                    if let Some(existing) = row {
                        for (col_idx, val) in updates {
                            existing.values[*col_idx] = val.clone();
                        }
                    }
                }
                StagedMutation::Delete { .. } => *row = None,
            },
        }
    }
}

struct ReconcileCursor<'a> {
    source: ReconcileSource<'a>,
    len: usize,
    order: Option<Vec<usize>>,
}

impl<'a> ReconcileCursor<'a> {
    fn new(source: ReconcileSource<'a>, len: usize, pk_idx: usize) -> Self {
        // Published segments and bulk files may arrive in either order. Only
        // unsorted inputs need an index, and equal keys retain input precedence.
        let key = |row| source.key(row, pk_idx);
        let order = if (1..len).all(|row| key(row - 1) <= key(row)) {
            None
        } else {
            let mut order: Vec<_> = (0..len).collect();
            order.sort_unstable_by_key(|&row| (key(row), row));
            Some(order)
        };
        Self { source, len, order }
    }

    fn row_index(&self, offset: usize) -> usize {
        self.order.as_ref().map_or(offset, |order| order[offset])
    }
}

/// Reconcile affected segments with staged row mutations.
pub fn reconcile_and_compile(
    schema: &TableSchema,
    affected_segments: &[Arc<Segment>],
    mutations: Vec<StagedMutation>,
    target_segment_rows: usize,
    next_segment_id: &AtomicU64,
) -> Result<Vec<Arc<Segment>>, String> {
    reconcile_batches(
        schema,
        affected_segments,
        &mutations,
        &[],
        target_segment_rows,
        next_segment_id,
    )
}

/// Merge inputs in primary-key order and expand only one output segment's rows at a time.
pub(crate) fn reconcile_batches(
    schema: &TableSchema,
    affected_segments: &[Arc<Segment>],
    mutations: &[StagedMutation],
    bulk_batches: &[ColumnarBatch],
    target_segment_rows: usize,
    next_segment_id: &AtomicU64,
) -> Result<Vec<Arc<Segment>>, String> {
    let pk_idx = schema.pk_index();
    let mut cursors = Vec::new();
    for seg in affected_segments {
        let columns = segment_columns(schema, seg)?;
        if matches!(columns[pk_idx], ColumnData::Bool { .. }) {
            return Err("primary key value is not integer".into());
        }
        cursors.push(ReconcileCursor::new(
            ReconcileSource::Segment(columns),
            seg.num_rows,
            pk_idx,
        ));
    }
    // Existing rows are followed by staged row mutations, then bulk rows.
    cursors.push(ReconcileCursor::new(
        ReconcileSource::Mutations(mutations),
        mutations.len(),
        pk_idx,
    ));
    for batch in bulk_batches {
        cursors.push(ReconcileCursor::new(
            ReconcileSource::Bulk(batch),
            batch.num_rows,
            pk_idx,
        ));
    }

    let mut next = BinaryHeap::new();
    for (source, cursor) in cursors.iter().enumerate() {
        if cursor.len > 0 {
            next.push(Reverse((
                cursor.source.key(cursor.row_index(0), pk_idx),
                source,
                0,
            )));
        }
    }

    let chunk_size = target_segment_rows.max(1);
    let mut rows = Vec::new();
    let mut compiled = Vec::new();
    while let Some(&Reverse((key, _, _))) = next.peek() {
        let mut row = None;
        while let Some(&Reverse((next_key, source, offset))) = next.peek() {
            if next_key != key {
                break;
            }
            next.pop();
            let cursor = &cursors[source];
            cursor.source.apply(cursor.row_index(offset), &mut row);
            let offset = offset + 1;
            if offset < cursor.len {
                let key = cursor.source.key(cursor.row_index(offset), pk_idx);
                next.push(Reverse((key, source, offset)));
            }
        }
        if let Some(row) = row {
            rows.push(row);
        }
        if rows.len() == chunk_size || (next.is_empty() && !rows.is_empty()) {
            let id = next_segment_id.fetch_add(1, Ordering::Relaxed);
            compiled.push(Arc::new(compile_segment(id, schema, &rows)?));
            rows.clear();
        }
    }
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_schema() -> TableSchema {
        TableSchema::new(
            "id",
            vec![
                ColumnSpec::u32("id", true),
                ColumnSpec::u8("age", true, false),
                ColumnSpec::u32("income", true),
                ColumnSpec::bool("active"),
            ],
        )
        .unwrap()
    }

    fn row(id: u32, age: u8, income: u32, active: bool) -> Row {
        Row::new(vec![
            ScalarValue::U32(id),
            ScalarValue::U8(age),
            ScalarValue::U32(income),
            ScalarValue::Bool(active),
        ])
    }

    #[test]
    fn reconcile_merges_unsorted_bulk_and_keeps_duplicate_precedence() {
        let schema = test_schema();
        let initial = compile_segment(
            1,
            &schema,
            &[
                row(9, 40, 900, true),
                row(2, 30, 200, true),
                row(1, 20, 100, false),
            ],
        )
        .unwrap();
        let bulk = ColumnarBatch {
            num_rows: 3,
            columns: vec![
                ColumnBuffer::U32(vec![4, 2, 4]),
                ColumnBuffer::U8(vec![40, 21, 45]),
                ColumnBuffer::U32(vec![400, 210, 450]),
                ColumnBuffer::Bool(vec![true, false, false]),
            ],
            min_pk: 2,
            max_pk: 4,
        };
        let mutations = [
            StagedMutation::Delete { key: 9 },
            StagedMutation::Delete { key: 2 },
            StagedMutation::Patch {
                key: 1,
                updates: vec![(2, ScalarValue::U32(110))],
            },
            StagedMutation::Patch {
                key: 1,
                updates: vec![(2, ScalarValue::U32(120))],
            },
        ];

        let segments = reconcile_batches(
            &schema,
            &[Arc::new(initial)],
            &mutations,
            &[bulk],
            2,
            &AtomicU64::new(10),
        )
        .unwrap();
        assert_eq!(segments.len(), 2);
        assert_eq!(
            extract_rows_from_segment(&schema, &segments[0]).unwrap(),
            vec![(1, row(1, 20, 120, false)), (2, row(2, 21, 210, false))]
        );
        assert_eq!(
            extract_rows_from_segment(&schema, &segments[1]).unwrap(),
            vec![(4, row(4, 45, 450, false))]
        );
    }

    #[test]
    fn reconcile_applies_insert_update_delete_in_order() {
        let schema = test_schema();
        let initial = compile_segment(
            1,
            &schema,
            &[
                row(1, 20, 100, true),
                row(2, 30, 200, false),
                row(3, 40, 300, true),
            ],
        )
        .unwrap();

        let log = StagingLog::new();
        log.append_update(&schema, row(2, 35, 250, true)).unwrap();
        log.append_delete(1);
        log.append_insert(&schema, row(4, 50, 400, false)).unwrap();

        let next_id = AtomicU64::new(10);
        let new_segs =
            reconcile_and_compile(&schema, &[Arc::new(initial)], log.take_batch(), 2, &next_id)
                .unwrap();

        // 3 surviving rows (id=2, 3, 4) chunked by 2 -> 2 segments (2 rows + 1 row)
        assert_eq!(new_segs.len(), 2);
        assert_eq!(new_segs[0].num_rows, 2);
        assert_eq!(new_segs[1].num_rows, 1);

        let extracted0 = extract_rows_from_segment(&schema, &new_segs[0]).unwrap();
        let extracted1 = extract_rows_from_segment(&schema, &new_segs[1]).unwrap();
        assert_eq!(extracted0[0].0, 2);
        assert_eq!(extracted0[0].1, row(2, 35, 250, true));
        assert_eq!(extracted0[1].0, 3);
        assert_eq!(extracted1[0].0, 4);
    }

    #[test]
    fn temporal_date_and_timestamp_roundtrip() {
        assert_eq!(parse_date_days("1970-01-01").unwrap(), 0);
        assert_eq!(format_date_days(0), "1970-01-01");
        assert_eq!(parse_date_days("1969-12-31").unwrap(), -1);
        assert_eq!(format_date_days(-1), "1969-12-31");

        let d2013 = parse_date_days("2013-07-01").unwrap();
        assert_eq!(d2013, 15_887);
        assert_eq!(format_date_days(d2013), "2013-07-01");

        let leap = parse_date_days("2000-02-29").unwrap();
        assert_eq!(format_date_days(leap), "2000-02-29");

        let ts = parse_timestamp_secs("2013-07-01 00:00:00").unwrap();
        assert_eq!(ts, 1_372_636_800);
        assert_eq!(format_timestamp_secs(ts), "2013-07-01 00:00:00");

        let ts2 = parse_timestamp_secs("2013-07-15T12:34:56Z").unwrap();
        assert_eq!(format_timestamp_secs(ts2), "2013-07-15 12:34:56");
    }
}
