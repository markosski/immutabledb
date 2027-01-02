use crate::bitmap::{AlignedVec, Bitmap};
use crate::bsi::BitSlicedIndex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"IMDBSEG1";

#[derive(Debug)]
pub enum ColumnData {
    Bool {
        bitmap: Bitmap,
    },
    U8 {
        raw: AlignedVec<u8>,
        bsi: Option<BitSlicedIndex>,
        eq_bitmaps: Option<Vec<Bitmap>>,
    },
    U16 {
        raw: AlignedVec<u16>,
        bsi: Option<BitSlicedIndex>,
    },
    U32 {
        raw: AlignedVec<u32>,
        bsi: Option<BitSlicedIndex>,
    },
    U64 {
        raw: AlignedVec<u64>,
        bsi: Option<BitSlicedIndex>,
    },
    I8 {
        raw: AlignedVec<i8>,
        bsi: Option<BitSlicedIndex>,
    },
    I16 {
        raw: AlignedVec<i16>,
        bsi: Option<BitSlicedIndex>,
    },
    I32 {
        raw: AlignedVec<i32>,
        bsi: Option<BitSlicedIndex>,
    },
    I64 {
        raw: AlignedVec<i64>,
        bsi: Option<BitSlicedIndex>,
    },
}

impl ColumnData {
    /// Bytes read when scanning this column in raw form.
    pub fn raw_byte_len(&self) -> usize {
        match self {
            ColumnData::Bool { bitmap } => bitmap.byte_len(),
            ColumnData::U8 { raw, .. } => raw.byte_len(),
            ColumnData::U16 { raw, .. } => raw.byte_len(),
            ColumnData::U32 { raw, .. } => raw.byte_len(),
            ColumnData::U64 { raw, .. } => raw.byte_len(),
            ColumnData::I8 { raw, .. } => raw.byte_len(),
            ColumnData::I16 { raw, .. } => raw.byte_len(),
            ColumnData::I32 { raw, .. } => raw.byte_len(),
            ColumnData::I64 { raw, .. } => raw.byte_len(),
        }
    }

    pub fn bsi_byte_len(&self) -> usize {
        match self {
            ColumnData::Bool { .. } => 0,
            ColumnData::U8 { bsi, .. }
            | ColumnData::U16 { bsi, .. }
            | ColumnData::U32 { bsi, .. }
            | ColumnData::U64 { bsi, .. }
            | ColumnData::I8 { bsi, .. }
            | ColumnData::I16 { bsi, .. }
            | ColumnData::I32 { bsi, .. }
            | ColumnData::I64 { bsi, .. } => bsi.as_ref().map(|b| b.byte_len()).unwrap_or(0),
        }
    }

    pub fn eq_bitmaps_byte_len(&self) -> usize {
        match self {
            ColumnData::U8 {
                eq_bitmaps: Some(bms),
                ..
            } => bms.iter().map(|b| b.byte_len()).sum(),
            _ => 0,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MemoryBreakdown {
    pub raw_bytes: usize,
    pub bsi_bytes: usize,
    pub eq_bitmap_bytes: usize,
    pub total_bytes: usize,
}

#[derive(Debug)]
pub struct Segment {
    pub id: u64,
    pub num_rows: usize,
    pub columns: BTreeMap<String, ColumnData>,
}

impl Segment {
    pub fn new(id: u64, num_rows: usize) -> Self {
        Self {
            id,
            num_rows,
            columns: BTreeMap::new(),
        }
    }

    pub fn add_column(&mut self, name: impl Into<String>, col: ColumnData) {
        self.columns.insert(name.into(), col);
    }

    pub fn column(&self, name: &str) -> Option<&ColumnData> {
        self.columns.get(name)
    }

    pub fn memory_breakdown(&self) -> MemoryBreakdown {
        let mut raw_bytes = 0;
        let mut bsi_bytes = 0;
        let mut eq_bitmap_bytes = 0;
        for c in self.columns.values() {
            raw_bytes += c.raw_byte_len();
            bsi_bytes += c.bsi_byte_len();
            eq_bitmap_bytes += c.eq_bitmaps_byte_len();
        }
        MemoryBreakdown {
            raw_bytes,
            bsi_bytes,
            eq_bitmap_bytes,
            total_bytes: raw_bytes + bsi_bytes + eq_bitmap_bytes,
        }
    }

    /// Save segment to a simple binary snapshot file (magic + JSON header + raw buffers).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);

        let mut col_metas = Vec::with_capacity(self.columns.len());
        for (name, data) in &self.columns {
            let meta = match data {
                ColumnData::Bool { .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::Bool,
                    bsi_width: 0,
                    eq_count: 0,
                },
                ColumnData::U8 {
                    bsi, eq_bitmaps, ..
                } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::U8,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: eq_bitmaps.as_ref().map(|v| v.len()).unwrap_or(0),
                },
                ColumnData::U16 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::U16,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
                ColumnData::U32 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::U32,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
                ColumnData::U64 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::U64,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
                ColumnData::I8 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::I8,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
                ColumnData::I16 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::I16,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
                ColumnData::I32 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::I32,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
                ColumnData::I64 { bsi, .. } => ColumnMeta {
                    name: name.clone(),
                    kind: ColumnKind::I64,
                    bsi_width: bsi.as_ref().map(|b| b.bit_width()).unwrap_or(0),
                    eq_count: 0,
                },
            };
            col_metas.push(meta);
        }

        let header = SegmentHeader {
            id: self.id,
            num_rows: self.num_rows,
            columns: col_metas,
        };
        let header_bytes =
            serde_json::to_vec(&header).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        w.write_all(MAGIC)?;
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&header_bytes)?;

        for data in self.columns.values() {
            match data {
                ColumnData::Bool { bitmap } => {
                    write_u64_slice(&mut w, bitmap.words())?;
                }
                ColumnData::U8 {
                    raw,
                    bsi,
                    eq_bitmaps,
                } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                    if let Some(eqs) = eq_bitmaps {
                        for bm in eqs {
                            write_u64_slice(&mut w, bm.words())?;
                        }
                    }
                }
                ColumnData::U16 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
                ColumnData::U32 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
                ColumnData::U64 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
                ColumnData::I8 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
                ColumnData::I16 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
                ColumnData::I32 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
                ColumnData::I64 { raw, bsi } => {
                    w.write_all(raw.as_bytes())?;
                    if let Some(b) = bsi {
                        for s in b.slices() {
                            write_u64_slice(&mut w, s.words())?;
                        }
                    }
                }
            }
        }
        w.flush()
    }

    /// Load a binary segment snapshot saved by [`Segment::save`].
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid immutabledb segment magic",
            ));
        }

        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        r.read_exact(&mut header_bytes)?;
        let header: SegmentHeader = serde_json::from_slice(&header_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let num_rows = header.num_rows;
        let num_words = Bitmap::word_count_for(num_rows);
        let mut seg = Segment::new(header.id, num_rows);

        for cm in header.columns {
            let col = match cm.kind {
                ColumnKind::Bool => {
                    let words = read_u64_aligned(&mut r, num_words)?;
                    ColumnData::Bool {
                        bitmap: Bitmap::from_words(num_rows, words),
                    }
                }
                ColumnKind::U8 => {
                    let mut raw = AlignedVec::<u8>::new_zeroed(num_rows);
                    r.read_exact(raw.as_mut_slice())?;
                    let bsi = if cm.bsi_width > 0 {
                        let mut slices = Vec::with_capacity(cm.bsi_width);
                        for _ in 0..cm.bsi_width {
                            let words = read_u64_aligned(&mut r, num_words)?;
                            slices.push(Bitmap::from_words(num_rows, words));
                        }
                        Some(BitSlicedIndex::from_parts(num_rows, slices))
                    } else {
                        None
                    };
                    let eq_bitmaps = if cm.eq_count > 0 {
                        let mut bms = Vec::with_capacity(cm.eq_count);
                        for _ in 0..cm.eq_count {
                            let words = read_u64_aligned(&mut r, num_words)?;
                            bms.push(Bitmap::from_words(num_rows, words));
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
                ColumnKind::U16 => {
                    let raw = read_u16_aligned(&mut r, num_rows)?;
                    let bsi = if cm.bsi_width > 0 {
                        let mut slices = Vec::with_capacity(cm.bsi_width);
                        for _ in 0..cm.bsi_width {
                            let words = read_u64_aligned(&mut r, num_words)?;
                            slices.push(Bitmap::from_words(num_rows, words));
                        }
                        Some(BitSlicedIndex::from_parts(num_rows, slices))
                    } else {
                        None
                    };
                    ColumnData::U16 { raw, bsi }
                }
                ColumnKind::U32 => {
                    let raw = read_aligned::<u32, _>(&mut r, num_rows)?;
                    let bsi = read_bsi_opt(&mut r, num_rows, num_words, cm.bsi_width)?;
                    ColumnData::U32 { raw, bsi }
                }
                ColumnKind::U64 => {
                    let raw = read_aligned::<u64, _>(&mut r, num_rows)?;
                    let bsi = read_bsi_opt(&mut r, num_rows, num_words, cm.bsi_width)?;
                    ColumnData::U64 { raw, bsi }
                }
                ColumnKind::I8 => {
                    let raw = read_aligned::<i8, _>(&mut r, num_rows)?;
                    let bsi = read_bsi_opt(&mut r, num_rows, num_words, cm.bsi_width)?;
                    ColumnData::I8 { raw, bsi }
                }
                ColumnKind::I16 => {
                    let raw = read_aligned::<i16, _>(&mut r, num_rows)?;
                    let bsi = read_bsi_opt(&mut r, num_rows, num_words, cm.bsi_width)?;
                    ColumnData::I16 { raw, bsi }
                }
                ColumnKind::I32 => {
                    let raw = read_aligned::<i32, _>(&mut r, num_rows)?;
                    let bsi = read_bsi_opt(&mut r, num_rows, num_words, cm.bsi_width)?;
                    ColumnData::I32 { raw, bsi }
                }
                ColumnKind::I64 => {
                    let raw = read_aligned::<i64, _>(&mut r, num_rows)?;
                    let bsi = read_bsi_opt(&mut r, num_rows, num_words, cm.bsi_width)?;
                    ColumnData::I64 { raw, bsi }
                }
            };
            seg.add_column(cm.name, col);
        }

        Ok(seg)
    }
}

#[derive(Serialize, Deserialize)]
enum ColumnKind {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
}

#[derive(Serialize, Deserialize)]
struct ColumnMeta {
    name: String,
    kind: ColumnKind,
    bsi_width: usize,
    eq_count: usize,
}

#[derive(Serialize, Deserialize)]
struct SegmentHeader {
    id: u64,
    num_rows: usize,
    columns: Vec<ColumnMeta>,
}

fn write_u64_slice<W: Write>(w: &mut W, words: &[u64]) -> io::Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(words.as_ptr() as *const u8, std::mem::size_of_val(words))
    };
    w.write_all(bytes)
}

fn read_u64_aligned<R: Read>(r: &mut R, len: usize) -> io::Result<AlignedVec<u64>> {
    let mut out = AlignedVec::<u64>::new_zeroed(len);
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * std::mem::size_of::<u64>())
    };
    r.read_exact(bytes)?;
    Ok(out)
}

fn read_u16_aligned<R: Read>(r: &mut R, len: usize) -> io::Result<AlignedVec<u16>> {
    let mut out = AlignedVec::<u16>::new_zeroed(len);
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            out.as_mut_ptr() as *mut u8,
            len * std::mem::size_of::<u16>(),
        )
    };
    r.read_exact(bytes)?;
    Ok(out)
}

fn read_bsi_opt<R: Read>(
    r: &mut R,
    num_rows: usize,
    num_words: usize,
    bsi_width: usize,
) -> io::Result<Option<BitSlicedIndex>> {
    if bsi_width == 0 {
        return Ok(None);
    }
    let mut slices = Vec::with_capacity(bsi_width);
    for _ in 0..bsi_width {
        let words = read_u64_aligned(r, num_words)?;
        slices.push(Bitmap::from_words(num_rows, words));
    }
    Ok(Some(BitSlicedIndex::from_parts(num_rows, slices)))
}

fn read_aligned<T: Copy + Default, R: Read>(r: &mut R, len: usize) -> io::Result<AlignedVec<T>> {
    let mut out = AlignedVec::<T>::new_zeroed(len);
    // SAFETY: T is a plain primitive integer type; writing initialized bytes into
    // an aligned buffer of `len` elements is valid.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * std::mem::size_of::<T>())
    };
    r.read_exact(bytes)?;
    Ok(out)
}
