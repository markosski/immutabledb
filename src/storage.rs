use crate::bitmap::{AlignedVec, Bitmap};
use crate::bsi::BitSlicedIndex;
use crate::segment::{ColumnData, Segment};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColumnType {
    Bool,
    U8,
    U16,
    U32,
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
        if pk_col.col_type == ColumnType::Bool {
            return Err(format!(
                "primary key column '{primary_key}' must be an integer type"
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
            let ok = matches!(
                (spec.col_type, val),
                (ColumnType::Bool, ScalarValue::Bool(_))
                    | (ColumnType::U8, ScalarValue::U8(_))
                    | (ColumnType::U16, ScalarValue::U16(_))
                    | (ColumnType::U32, ScalarValue::U32(_))
            );
            if !ok {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, bincode::Encode, bincode::Decode)]
pub enum ScalarValue {
    Bool(bool),
    U8(u8),
    U16(u16),
    U32(u32),
}

impl ScalarValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            ScalarValue::U8(v) => Some(v as u64),
            ScalarValue::U16(v) => Some(v as u64),
            ScalarValue::U32(v) => Some(v as u64),
            ScalarValue::Bool(_) => None,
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
}

impl ColumnBuffer {
    pub fn len(&self) -> usize {
        match self {
            ColumnBuffer::Bool(v) => v.len(),
            ColumnBuffer::U8(v) => v.len(),
            ColumnBuffer::U16(v) => v.len(),
            ColumnBuffer::U32(v) => v.len(),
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
        }
    }

    pub fn slice(&self, start: usize, end: usize) -> Self {
        match self {
            ColumnBuffer::Bool(v) => ColumnBuffer::Bool(v[start..end].to_vec()),
            ColumnBuffer::U8(v) => ColumnBuffer::U8(v[start..end].to_vec()),
            ColumnBuffer::U16(v) => ColumnBuffer::U16(v[start..end].to_vec()),
            ColumnBuffer::U32(v) => ColumnBuffer::U32(v[start..end].to_vec()),
        }
    }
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
            (ColumnType::U8, ColumnBuffer::U8(vals)) => {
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
            (ColumnType::U16, ColumnBuffer::U16(vals)) => {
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
            (ColumnType::U32, ColumnBuffer::U32(vals)) => {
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
        for &(col_idx, val) in &updates {
            let spec = schema
                .columns
                .get(col_idx)
                .ok_or_else(|| format!("column index {col_idx} out of bounds"))?;
            let ok = matches!(
                (spec.col_type, val),
                (ColumnType::Bool, ScalarValue::Bool(_))
                    | (ColumnType::U8, ScalarValue::U8(_))
                    | (ColumnType::U16, ScalarValue::U16(_))
                    | (ColumnType::U32, ScalarValue::U32(_))
            );
            if !ok {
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
            ColumnType::U8 => {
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
            ColumnType::U16 => {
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
            ColumnType::U32 => {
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
                        for &(col_idx, val) in updates {
                            existing.values[col_idx] = val;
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
}
