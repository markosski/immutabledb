//! Streaming Apache Parquet schema inspection (`DESCRIBE`) and columnar ingestion (`COPY`).

use crate::storage::{
    ColumnBuffer, ColumnType, ColumnarBatch, DEFAULT_VARCHAR_LEN, TableSchema, pack_char_be,
    parse_date_days, parse_timestamp_secs,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use std::fs::File;
use std::path::Path;

/// Number of rows decoded per Arrow `RecordBatch` while streaming a Parquet file.
const ARROW_READ_BATCH_SIZE: usize = 65_536;

/// Human-readable label shown in `DESCRIBE '<file.parquet>'` for unsupported Arrow/Parquet types.
pub const UNSUPPORTED_TYPE_LABEL: &str = "UNSUPPORTED (will not be loaded)";

/// Metadata for a single column discovered in a Parquet file footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetColumnInfo {
    /// Column name from the Parquet schema.
    pub name: String,
    /// Arrow/Parquet logical data type description (e.g. `Int64`, `Date32`, `Float64`).
    pub parquet_type: String,
    /// Mapped `immutabledb` column type, or `None` when unsupported.
    pub immutabledb_type: Option<ColumnType>,
    /// Mapped SQL type name (e.g. `BIGINT`, `DATE`, `VARCHAR(256)`), or [`UNSUPPORTED_TYPE_LABEL`].
    pub sql_type_label: String,
    /// Whether this column can be loaded by `immutabledb`.
    pub supported: bool,
}

/// Summary of a Parquet file's schema read from its footer without scanning row data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetFileSchema {
    /// Path to the inspected Parquet file.
    pub path: String,
    /// Total number of rows reported in the Parquet file metadata.
    pub num_rows: i64,
    /// Number of row groups in the Parquet file.
    pub num_row_groups: usize,
    /// All columns in file order, including unsupported columns.
    pub columns: Vec<ParquetColumnInfo>,
}

impl ParquetFileSchema {
    /// Number of columns whose Parquet type maps to a supported `immutabledb` type.
    #[must_use]
    pub fn supported_column_count(&self) -> usize {
        self.columns.iter().filter(|c| c.supported).count()
    }
}

/// Format an `immutabledb` [`ColumnType`] as its canonical SQL type name.
#[must_use]
pub fn sql_type_name(col_type: ColumnType) -> String {
    match col_type {
        ColumnType::Bool => "BOOLEAN".to_string(),
        ColumnType::U8 => "UTINYINT".to_string(),
        ColumnType::U16 => "USMALLINT".to_string(),
        ColumnType::U32 => "UINT".to_string(),
        ColumnType::U64 => "UBIGINT".to_string(),
        ColumnType::I8 => "TINYINT".to_string(),
        ColumnType::I16 => "SMALLINT".to_string(),
        ColumnType::I32 => "INT".to_string(),
        ColumnType::I64 => "BIGINT".to_string(),
        ColumnType::Date => "DATE".to_string(),
        ColumnType::Timestamp => "TIMESTAMP".to_string(),
        ColumnType::Char(len) => format!("CHAR({len})"),
        ColumnType::Varchar(max_len) => format!("VARCHAR({max_len})"),
    }
}

/// Map an Arrow [`DataType`] from a Parquet schema to an `immutabledb` [`ColumnType`].
#[must_use]
pub fn map_arrow_data_type(dt: &DataType) -> Option<ColumnType> {
    match dt {
        DataType::Boolean => Some(ColumnType::Bool),
        DataType::UInt8 => Some(ColumnType::U8),
        DataType::UInt16 => Some(ColumnType::U16),
        DataType::UInt32 => Some(ColumnType::U32),
        DataType::UInt64 => Some(ColumnType::U64),
        DataType::Int8 => Some(ColumnType::I8),
        DataType::Int16 => Some(ColumnType::I16),
        DataType::Int32 => Some(ColumnType::I32),
        DataType::Int64 => Some(ColumnType::I64),
        DataType::Date32 | DataType::Date64 => Some(ColumnType::Date),
        DataType::Timestamp(_, _) => Some(ColumnType::Timestamp),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            Some(ColumnType::Varchar(DEFAULT_VARCHAR_LEN))
        }
        DataType::Dictionary(_, value_type) => map_arrow_data_type(value_type),
        _ => None,
    }
}

/// Inspect a Parquet file's footer and return its complete schema with `immutabledb` type mapping.
///
/// # Errors
/// Returns an error if the file cannot be opened or is not a valid Parquet file.
pub fn describe_parquet(path: &Path) -> Result<ParquetFileSchema, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open Parquet '{}': {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("failed to read Parquet footer '{}': {e}", path.display()))?;

    let metadata = builder.metadata();
    let num_rows = metadata.file_metadata().num_rows();
    let num_row_groups = metadata.num_row_groups();

    let columns = builder
        .schema()
        .fields()
        .iter()
        .map(|field| {
            let immutabledb_type = map_arrow_data_type(field.data_type());
            let (sql_type_label, supported) = match immutabledb_type {
                Some(ct) => (sql_type_name(ct), true),
                None => (UNSUPPORTED_TYPE_LABEL.to_string(), false),
            };
            ParquetColumnInfo {
                name: field.name().clone(),
                parquet_type: field.data_type().to_string(),
                immutabledb_type,
                sql_type_label,
                supported,
            }
        })
        .collect();

    Ok(ParquetFileSchema {
        path: path.display().to_string(),
        num_rows,
        num_row_groups,
        columns,
    })
}

/// Streaming reader that decodes only the columns declared in a [`TableSchema`] from a
/// Parquet file and yields [`ColumnarBatch`] chunks sized to `target_segment_rows`.
pub struct ParquetBatchStream {
    reader: ParquetRecordBatchReader,
    schema: TableSchema,
    /// For each schema column index, the corresponding column index inside the projected `RecordBatch`.
    projected_col_indices: Vec<usize>,
    target_segment_rows: usize,
    pending_batch: Option<(RecordBatch, usize)>,
    finished: bool,
}

impl ParquetBatchStream {
    /// Open `path` and prepare a projected streaming reader for `schema`.
    ///
    /// When `requested_columns` is non-empty (from `COPY tbl (c1, c2) FROM ...`), it must list
    /// every table column and is matched against the Parquet schema by name; otherwise each
    /// column in `schema` is matched directly by name (case-insensitively).
    ///
    /// # Errors
    /// Returns an error if the file cannot be opened, is not valid Parquet, or is missing any
    /// required column.
    pub fn open(
        path: &Path,
        schema: &TableSchema,
        requested_columns: &[String],
        target_segment_rows: usize,
    ) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open Parquet '{}': {e}", path.display()))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read Parquet footer '{}': {e}", path.display()))?;

        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema();

        // Map each schema column index -> root column index in the Parquet file.
        let mut schema_to_parquet_root = vec![0usize; schema.columns.len()];

        if !requested_columns.is_empty() {
            if requested_columns.len() != schema.columns.len() {
                return Err(format!(
                    "COPY specifies {} columns, but table has {} columns",
                    requested_columns.len(),
                    schema.columns.len()
                ));
            }
            for col_name in requested_columns {
                let schema_idx = schema
                    .columns
                    .iter()
                    .position(|s| s.name.eq_ignore_ascii_case(col_name))
                    .ok_or_else(|| format!("unknown column '{col_name}' in COPY"))?;
                let pq_idx = find_parquet_field(&arrow_schema, col_name)?;
                schema_to_parquet_root[schema_idx] = pq_idx;
            }
        } else {
            for (schema_idx, spec) in schema.columns.iter().enumerate() {
                let pq_idx = find_parquet_field(&arrow_schema, &spec.name)?;
                schema_to_parquet_root[schema_idx] = pq_idx;
            }
        }

        // Parquet ProjectionMask always emits projected columns in ascending root-index order.
        let mut sorted_roots: Vec<usize> = schema_to_parquet_root.clone();
        sorted_roots.sort_unstable();
        sorted_roots.dedup();

        let projected_col_indices: Vec<usize> = schema_to_parquet_root
            .iter()
            .map(|root_idx| {
                sorted_roots
                    .binary_search(root_idx)
                    .expect("root index was inserted into sorted_roots")
            })
            .collect();

        let mask = ProjectionMask::roots(parquet_schema, sorted_roots);
        let batch_size = ARROW_READ_BATCH_SIZE.min(target_segment_rows.max(1));
        let reader = builder
            .with_projection(mask)
            .with_batch_size(batch_size)
            .build()
            .map_err(|e| format!("failed to build Parquet reader '{}': {e}", path.display()))?;

        Ok(Self {
            reader,
            schema: schema.clone(),
            projected_col_indices,
            target_segment_rows: target_segment_rows.max(1),
            pending_batch: None,
            finished: false,
        })
    }
}

impl Iterator for ParquetBatchStream {
    type Item = Result<ColumnarBatch, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }

        let mut acc = ColumnarBatchAccumulator::new(&self.schema, self.target_segment_rows);

        while acc.num_rows < self.target_segment_rows {
            let (batch, offset) = if let Some(pending) = self.pending_batch.take() {
                pending
            } else {
                match self.reader.next() {
                    Some(Ok(rb)) => {
                        if rb.num_rows() == 0 {
                            continue;
                        }
                        (rb, 0)
                    }
                    Some(Err(e)) => {
                        self.finished = true;
                        return Some(Err(format!("Parquet read error: {e}")));
                    }
                    None => {
                        self.finished = true;
                        break;
                    }
                }
            };

            let avail = batch.num_rows() - offset;
            let remaining = self.target_segment_rows - acc.num_rows;
            let take = avail.min(remaining);
            let slice = if offset == 0 && take == batch.num_rows() {
                batch.clone()
            } else {
                batch.slice(offset, take)
            };

            if take < avail {
                self.pending_batch = Some((batch, offset + take));
            }

            if let Err(e) = acc.append_record_batch(&slice, &self.projected_col_indices) {
                self.finished = true;
                return Some(Err(e));
            }
        }

        if acc.num_rows == 0 {
            None
        } else {
            Some(Ok(acc.finish()))
        }
    }
}

fn find_parquet_field(
    arrow_schema: &arrow_schema::Schema,
    col_name: &str,
) -> Result<usize, String> {
    arrow_schema
        .fields()
        .iter()
        .position(|f| f.name().eq_ignore_ascii_case(col_name))
        .ok_or_else(|| format!("column '{col_name}' not found in Parquet file"))
}

struct ColumnarBatchAccumulator<'a> {
    schema: &'a TableSchema,
    buffers: Vec<ColumnBuffer>,
    pk_idx: usize,
    min_pk: u64,
    max_pk: u64,
    num_rows: usize,
}

impl<'a> ColumnarBatchAccumulator<'a> {
    fn new(schema: &'a TableSchema, capacity: usize) -> Self {
        let cap = capacity.min(ARROW_READ_BATCH_SIZE);
        let buffers = schema
            .columns
            .iter()
            .map(|c| match c.col_type {
                ColumnType::Bool => ColumnBuffer::Bool(Vec::with_capacity(cap)),
                ColumnType::U8 | ColumnType::Char(1) => ColumnBuffer::U8(Vec::with_capacity(cap)),
                ColumnType::U16 | ColumnType::Char(2) => ColumnBuffer::U16(Vec::with_capacity(cap)),
                ColumnType::U32 | ColumnType::Char(3..=4) => {
                    ColumnBuffer::U32(Vec::with_capacity(cap))
                }
                ColumnType::U64 | ColumnType::Char(5..=8) | ColumnType::Char(_) => {
                    ColumnBuffer::U64(Vec::with_capacity(cap))
                }
                ColumnType::I8 => ColumnBuffer::I8(Vec::with_capacity(cap)),
                ColumnType::I16 => ColumnBuffer::I16(Vec::with_capacity(cap)),
                ColumnType::I32 | ColumnType::Date => ColumnBuffer::I32(Vec::with_capacity(cap)),
                ColumnType::I64 | ColumnType::Timestamp => {
                    ColumnBuffer::I64(Vec::with_capacity(cap))
                }
                ColumnType::Varchar(_) => ColumnBuffer::Str(Vec::with_capacity(cap)),
            })
            .collect();

        Self {
            schema,
            buffers,
            pk_idx: schema.pk_index(),
            min_pk: u64::MAX,
            max_pk: 0,
            num_rows: 0,
        }
    }

    fn append_record_batch(
        &mut self,
        batch: &RecordBatch,
        projected_col_indices: &[usize],
    ) -> Result<(), String> {
        let n = batch.num_rows();
        if n == 0 {
            return Ok(());
        }

        for (schema_idx, &batch_col_idx) in projected_col_indices.iter().enumerate() {
            let array = batch.column(batch_col_idx);
            let spec = &self.schema.columns[schema_idx];
            let is_pk = schema_idx == self.pk_idx;

            append_arrow_column(
                array.as_ref(),
                spec.col_type,
                &spec.name,
                &mut self.buffers[schema_idx],
                is_pk,
                &mut self.min_pk,
                &mut self.max_pk,
            )?;
        }

        self.num_rows += n;
        Ok(())
    }

    fn finish(self) -> ColumnarBatch {
        ColumnarBatch {
            num_rows: self.num_rows,
            columns: self.buffers,
            min_pk: if self.num_rows == 0 { 0 } else { self.min_pk },
            max_pk: self.max_pk,
        }
    }
}

#[inline]
fn record_unsigned_pk(val: u64, is_pk: bool, min_pk: &mut u64, max_pk: &mut u64) {
    if is_pk {
        *min_pk = (*min_pk).min(val);
        *max_pk = (*max_pk).max(val);
    }
}

#[inline]
fn record_signed_pk(val: i64, is_pk: bool, min_pk: &mut u64, max_pk: &mut u64) {
    if is_pk {
        let k = (val as u64) ^ (1u64 << 63);
        *min_pk = (*min_pk).min(k);
        *max_pk = (*max_pk).max(k);
    }
}

fn append_arrow_column(
    array: &dyn Array,
    target_type: ColumnType,
    col_name: &str,
    buf: &mut ColumnBuffer,
    is_pk: bool,
    min_pk: &mut u64,
    max_pk: &mut u64,
) -> Result<(), String> {
    match (target_type, buf) {
        (ColumnType::Bool, ColumnBuffer::Bool(out)) => append_bool(array, col_name, out),
        (ColumnType::U8, ColumnBuffer::U8(out)) => {
            append_unsigned::<u8>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::U16, ColumnBuffer::U16(out)) => {
            append_unsigned::<u16>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::U32, ColumnBuffer::U32(out)) => {
            append_unsigned::<u32>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::U64, ColumnBuffer::U64(out)) => {
            append_unsigned::<u64>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::I8, ColumnBuffer::I8(out)) => {
            append_signed::<i8>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::I16, ColumnBuffer::I16(out)) => {
            append_signed::<i16>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::I32, ColumnBuffer::I32(out)) => {
            append_signed::<i32>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::I64, ColumnBuffer::I64(out)) => {
            append_signed::<i64>(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::Date, ColumnBuffer::I32(out)) => {
            append_date(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::Timestamp, ColumnBuffer::I64(out)) => {
            append_timestamp(array, col_name, out, is_pk, min_pk, max_pk)
        }
        (ColumnType::Char(len), ColumnBuffer::U8(out)) => {
            append_char(array, len, col_name, |packed| {
                record_unsigned_pk(packed, is_pk, min_pk, max_pk);
                out.push(packed as u8);
            })
        }
        (ColumnType::Char(len), ColumnBuffer::U16(out)) => {
            append_char(array, len, col_name, |packed| {
                record_unsigned_pk(packed, is_pk, min_pk, max_pk);
                out.push(packed as u16);
            })
        }
        (ColumnType::Char(len), ColumnBuffer::U32(out)) => {
            append_char(array, len, col_name, |packed| {
                record_unsigned_pk(packed, is_pk, min_pk, max_pk);
                out.push(packed as u32);
            })
        }
        (ColumnType::Char(len), ColumnBuffer::U64(out)) => {
            append_char(array, len, col_name, |packed| {
                record_unsigned_pk(packed, is_pk, min_pk, max_pk);
                out.push(packed);
            })
        }
        (ColumnType::Varchar(max_len), ColumnBuffer::Str(out)) => {
            append_varchar(array, max_len, col_name, out)
        }
        _ => Err(format!(
            "internal buffer mismatch for column '{col_name}' ({target_type:?})"
        )),
    }
}

fn append_bool(array: &dyn Array, col_name: &str, out: &mut Vec<bool>) -> Result<(), String> {
    out.reserve(array.len());
    match array.data_type() {
        DataType::Boolean => {
            let a = array.as_boolean();
            for i in 0..a.len() {
                out.push(!a.is_null(i) && a.value(i));
            }
            Ok(())
        }
        DataType::Int8 => {
            let a = array.as_primitive::<Int8Type>();
            for i in 0..a.len() {
                out.push(!a.is_null(i) && a.value(i) != 0);
            }
            Ok(())
        }
        DataType::UInt8 => {
            let a = array.as_primitive::<UInt8Type>();
            for i in 0..a.len() {
                out.push(!a.is_null(i) && a.value(i) != 0);
            }
            Ok(())
        }
        dt => Err(format!(
            "cannot load Parquet type {dt} into BOOLEAN column '{col_name}'"
        )),
    }
}

fn append_unsigned<T>(
    array: &dyn Array,
    col_name: &str,
    out: &mut Vec<T>,
    is_pk: bool,
    min_pk: &mut u64,
    max_pk: &mut u64,
) -> Result<(), String>
where
    T: Copy + TryFrom<u64> + TryFrom<i64> + Into<u64> + Default,
{
    out.reserve(array.len());
    macro_rules! push_u {
        ($arr:expr) => {{
            for i in 0..$arr.len() {
                let raw = if $arr.is_null(i) {
                    0u64
                } else {
                    u64::from($arr.value(i))
                };
                let v = T::try_from(raw).map_err(|_| {
                    format!("integer value {raw} out of range for column '{col_name}'")
                })?;
                record_unsigned_pk(v.into(), is_pk, min_pk, max_pk);
                out.push(v);
            }
            Ok(())
        }};
    }
    macro_rules! push_i {
        ($arr:expr) => {{
            for i in 0..$arr.len() {
                let raw = if $arr.is_null(i) {
                    0i64
                } else {
                    i64::from($arr.value(i))
                };
                let v = T::try_from(raw).map_err(|_| {
                    format!("integer value {raw} out of range for unsigned column '{col_name}'")
                })?;
                record_unsigned_pk(v.into(), is_pk, min_pk, max_pk);
                out.push(v);
            }
            Ok(())
        }};
    }

    match array.data_type() {
        DataType::UInt8 => push_u!(array.as_primitive::<UInt8Type>()),
        DataType::UInt16 => push_u!(array.as_primitive::<UInt16Type>()),
        DataType::UInt32 => push_u!(array.as_primitive::<UInt32Type>()),
        DataType::UInt64 => push_u!(array.as_primitive::<UInt64Type>()),
        DataType::Int8 => push_i!(array.as_primitive::<Int8Type>()),
        DataType::Int16 => push_i!(array.as_primitive::<Int16Type>()),
        DataType::Int32 => push_i!(array.as_primitive::<Int32Type>()),
        DataType::Int64 => push_i!(array.as_primitive::<Int64Type>()),
        dt => Err(format!(
            "cannot load Parquet type {dt} into unsigned integer column '{col_name}'"
        )),
    }
}

fn append_signed<T>(
    array: &dyn Array,
    col_name: &str,
    out: &mut Vec<T>,
    is_pk: bool,
    min_pk: &mut u64,
    max_pk: &mut u64,
) -> Result<(), String>
where
    T: Copy + TryFrom<i64> + TryFrom<u64> + Into<i64> + Default,
{
    out.reserve(array.len());
    macro_rules! push_i {
        ($arr:expr) => {{
            for i in 0..$arr.len() {
                let raw = if $arr.is_null(i) {
                    0i64
                } else {
                    i64::from($arr.value(i))
                };
                let v = T::try_from(raw).map_err(|_| {
                    format!("integer value {raw} out of range for column '{col_name}'")
                })?;
                record_signed_pk(v.into(), is_pk, min_pk, max_pk);
                out.push(v);
            }
            Ok(())
        }};
    }
    macro_rules! push_u {
        ($arr:expr) => {{
            for i in 0..$arr.len() {
                let raw = if $arr.is_null(i) {
                    0u64
                } else {
                    u64::from($arr.value(i))
                };
                let v = T::try_from(raw).map_err(|_| {
                    format!("integer value {raw} out of range for signed column '{col_name}'")
                })?;
                record_signed_pk(v.into(), is_pk, min_pk, max_pk);
                out.push(v);
            }
            Ok(())
        }};
    }

    match array.data_type() {
        DataType::Int8 => push_i!(array.as_primitive::<Int8Type>()),
        DataType::Int16 => push_i!(array.as_primitive::<Int16Type>()),
        DataType::Int32 => push_i!(array.as_primitive::<Int32Type>()),
        DataType::Int64 => push_i!(array.as_primitive::<Int64Type>()),
        DataType::UInt8 => push_u!(array.as_primitive::<UInt8Type>()),
        DataType::UInt16 => push_u!(array.as_primitive::<UInt16Type>()),
        DataType::UInt32 => push_u!(array.as_primitive::<UInt32Type>()),
        DataType::UInt64 => push_u!(array.as_primitive::<UInt64Type>()),
        dt => Err(format!(
            "cannot load Parquet type {dt} into signed integer column '{col_name}'"
        )),
    }
}

fn append_date(
    array: &dyn Array,
    col_name: &str,
    out: &mut Vec<i32>,
    is_pk: bool,
    min_pk: &mut u64,
    max_pk: &mut u64,
) -> Result<(), String> {
    out.reserve(array.len());
    match array.data_type() {
        DataType::Date32 => {
            let a = array.as_primitive::<Date32Type>();
            for i in 0..a.len() {
                let d = if a.is_null(i) { 0 } else { a.value(i) };
                record_signed_pk(i64::from(d), is_pk, min_pk, max_pk);
                out.push(d);
            }
            Ok(())
        }
        DataType::Date64 => {
            let a = array.as_primitive::<Date64Type>();
            for i in 0..a.len() {
                let d = if a.is_null(i) {
                    0
                } else {
                    (a.value(i).div_euclid(86_400_000)) as i32
                };
                record_signed_pk(i64::from(d), is_pk, min_pk, max_pk);
                out.push(d);
            }
            Ok(())
        }
        DataType::UInt16 => {
            let a = array.as_primitive::<UInt16Type>();
            for i in 0..a.len() {
                let d = if a.is_null(i) {
                    0
                } else {
                    i32::from(a.value(i))
                };
                record_signed_pk(i64::from(d), is_pk, min_pk, max_pk);
                out.push(d);
            }
            Ok(())
        }
        DataType::Int32 => {
            let a = array.as_primitive::<Int32Type>();
            for i in 0..a.len() {
                let d = if a.is_null(i) { 0 } else { a.value(i) };
                record_signed_pk(i64::from(d), is_pk, min_pk, max_pk);
                out.push(d);
            }
            Ok(())
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            for_each_str(array, col_name, |s| {
                let d = if s.is_empty() {
                    0
                } else {
                    parse_date_days(s)
                        .map_err(|e| format!("invalid DATE '{s}' in '{col_name}': {e}"))?
                };
                record_signed_pk(i64::from(d), is_pk, min_pk, max_pk);
                out.push(d);
                Ok(())
            })
        }
        dt => Err(format!(
            "cannot load Parquet type {dt} into DATE column '{col_name}'"
        )),
    }
}

fn append_timestamp(
    array: &dyn Array,
    col_name: &str,
    out: &mut Vec<i64>,
    is_pk: bool,
    min_pk: &mut u64,
    max_pk: &mut u64,
) -> Result<(), String> {
    out.reserve(array.len());
    match array.data_type() {
        DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => {
            let a = array.as_primitive::<TimestampSecondType>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) { 0 } else { a.value(i) };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            let a = array.as_primitive::<TimestampMillisecondType>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) {
                    0
                } else {
                    a.value(i).div_euclid(1_000)
                };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            let a = array.as_primitive::<TimestampMicrosecondType>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) {
                    0
                } else {
                    a.value(i).div_euclid(1_000_000)
                };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            let a = array.as_primitive::<TimestampNanosecondType>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) {
                    0
                } else {
                    a.value(i).div_euclid(1_000_000_000)
                };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::Int64 => {
            let a = array.as_primitive::<Int64Type>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) { 0 } else { a.value(i) };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::UInt32 => {
            let a = array.as_primitive::<UInt32Type>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) {
                    0
                } else {
                    i64::from(a.value(i))
                };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::Int32 => {
            let a = array.as_primitive::<Int32Type>();
            for i in 0..a.len() {
                let ts = if a.is_null(i) {
                    0
                } else {
                    i64::from(a.value(i))
                };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
            }
            Ok(())
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            for_each_str(array, col_name, |s| {
                let ts = if s.is_empty() {
                    0
                } else {
                    parse_timestamp_secs(s)
                        .map_err(|e| format!("invalid TIMESTAMP '{s}' in '{col_name}': {e}"))?
                };
                record_signed_pk(ts, is_pk, min_pk, max_pk);
                out.push(ts);
                Ok(())
            })
        }
        dt => Err(format!(
            "cannot load Parquet type {dt} into TIMESTAMP column '{col_name}'"
        )),
    }
}

fn append_char<F>(array: &dyn Array, len: u8, col_name: &str, mut push: F) -> Result<(), String>
where
    F: FnMut(u64),
{
    for_each_str(array, col_name, |s| {
        let packed = pack_char_be(s, len)
            .map_err(|e| format!("invalid CHAR({len}) '{s}' in column '{col_name}': {e}"))?;
        push(packed);
        Ok(())
    })
}

fn append_varchar(
    array: &dyn Array,
    max_len: u16,
    col_name: &str,
    out: &mut Vec<String>,
) -> Result<(), String> {
    out.reserve(array.len());
    for_each_str(array, col_name, |s| {
        if s.len() > max_len as usize {
            return Err(format!(
                "string of {} bytes in column '{col_name}' exceeds VARCHAR({max_len}) limit",
                s.len()
            ));
        }
        out.push(s.to_string());
        Ok(())
    })
}

fn for_each_str<F>(array: &dyn Array, col_name: &str, mut f: F) -> Result<(), String>
where
    F: FnMut(&str) -> Result<(), String>,
{
    match array.data_type() {
        DataType::Utf8 => {
            let a = array.as_string::<i32>();
            for i in 0..a.len() {
                f(if a.is_null(i) { "" } else { a.value(i) })?;
            }
            Ok(())
        }
        DataType::LargeUtf8 => {
            let a = array.as_string::<i64>();
            for i in 0..a.len() {
                f(if a.is_null(i) { "" } else { a.value(i) })?;
            }
            Ok(())
        }
        DataType::Utf8View => {
            let a = array.as_string_view();
            for i in 0..a.len() {
                f(if a.is_null(i) { "" } else { a.value(i) })?;
            }
            Ok(())
        }
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => {
                let dict = array.as_dictionary::<Int8Type>();
                iterate_dict_str(dict.keys().values(), dict, col_name, f)
            }
            DataType::Int16 => {
                let dict = array.as_dictionary::<Int16Type>();
                iterate_dict_str(dict.keys().values(), dict, col_name, f)
            }
            DataType::Int32 => {
                let dict = array.as_dictionary::<Int32Type>();
                iterate_dict_str(dict.keys().values(), dict, col_name, f)
            }
            DataType::UInt8 => {
                let dict = array.as_dictionary::<UInt8Type>();
                iterate_dict_str(dict.keys().values(), dict, col_name, f)
            }
            DataType::UInt16 => {
                let dict = array.as_dictionary::<UInt16Type>();
                iterate_dict_str(dict.keys().values(), dict, col_name, f)
            }
            DataType::UInt32 => {
                let dict = array.as_dictionary::<UInt32Type>();
                iterate_dict_str(dict.keys().values(), dict, col_name, f)
            }
            other => Err(format!(
                "unsupported Parquet dictionary key type {other} for string column '{col_name}'"
            )),
        },
        dt => Err(format!(
            "cannot load Parquet type {dt} into string column '{col_name}'"
        )),
    }
}

fn iterate_dict_str<K, F>(
    keys: &[K::Native],
    dict: &arrow_array::DictionaryArray<K>,
    col_name: &str,
    mut f: F,
) -> Result<(), String>
where
    K: arrow_array::types::ArrowDictionaryKeyType,
    K::Native: TryInto<usize>,
    F: FnMut(&str) -> Result<(), String>,
{
    let values = dict.values();
    match values.data_type() {
        DataType::Utf8 => {
            let vals = values.as_string::<i32>();
            for (i, &k) in keys.iter().enumerate() {
                if dict.is_null(i) {
                    f("")?;
                } else {
                    let idx: usize = k
                        .try_into()
                        .map_err(|_| format!("negative dictionary key in column '{col_name}'"))?;
                    f(if vals.is_null(idx) {
                        ""
                    } else {
                        vals.value(idx)
                    })?;
                }
            }
            Ok(())
        }
        DataType::LargeUtf8 => {
            let vals = values.as_string::<i64>();
            for (i, &k) in keys.iter().enumerate() {
                if dict.is_null(i) {
                    f("")?;
                } else {
                    let idx: usize = k
                        .try_into()
                        .map_err(|_| format!("negative dictionary key in column '{col_name}'"))?;
                    f(if vals.is_null(idx) {
                        ""
                    } else {
                        vals.value(idx)
                    })?;
                }
            }
            Ok(())
        }
        other => Err(format!(
            "cannot load Parquet dictionary values of type {other} into string column '{col_name}'"
        )),
    }
}
