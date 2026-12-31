use crate::bitmap::AlignedVec;
use crate::bsi::BitSlicedIndex;
use crate::segment::{ColumnData, Segment};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

const TPCH_MAGIC: &[u8; 8] = b"TPCHLI01";

/// Days since 1990-01-01 for official TPC-H Q6 & Q1 date cutoffs:
/// - 1994-01-01 = 1461
/// - 1995-01-01 = 1826
/// - 1998-09-02 = 3166 (DATE '1998-12-01' - INTERVAL '90' DAY)
pub const DATE_1994_01_01: u16 = 1461;
pub const DATE_1995_01_01: u16 = 1826;
pub const DATE_1998_09_02: u16 = 3166;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TpchQ1Group {
    pub returnflag: u8,
    pub linestatus: u8,
    pub count_order: u64,
    pub sum_qty: u64,
    /// Fixed-point cents (`* 100`).
    pub sum_base_price_cents: u64,
    /// Fixed-point `cents * (100 - disc_pct)` (`* 10_000`).
    pub sum_disc_price_e4: u64,
    /// Fixed-point `cents * (100 - disc_pct) * (100 + tax_pct)` (`* 1_000_000`).
    pub sum_charge_e6: u64,
    /// Sum of `l_discount` in percent (`* 100`) for computing `avg_disc`.
    pub sum_disc_pct: u64,
}

impl TpchQ1Group {
    pub fn returnflag_char(&self) -> char {
        match self.returnflag {
            0 => 'A',
            1 => 'N',
            2 => 'R',
            _ => '?',
        }
    }

    pub fn linestatus_char(&self) -> char {
        match self.linestatus {
            0 => 'F',
            1 => 'O',
            _ => '?',
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpchQ1Result {
    /// Up to 6 slots (`returnflag * 2 + linestatus`), sorted by `(returnflag, linestatus)`.
    pub groups: Vec<TpchQ1Group>,
}

/// Load a binary TPC-H `lineitem` dump created by `scripts/bench_tpch.py` and compile
/// its immutable `Segment` (raw columns + exact bit-width BSIs).
pub fn load_tpch_lineitem(path: &Path, build_bsi: bool) -> io::Result<Segment> {
    let file = File::open(path)?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != TPCH_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid TPC-H lineitem binary magic",
        ));
    }

    let mut n_buf = [0u8; 8];
    r.read_exact(&mut n_buf)?;
    let num_rows = u64::from_le_bytes(n_buf) as usize;

    let shipdate = read_u16_vec(&mut r, num_rows)?;
    let quantity = read_u8_vec(&mut r, num_rows)?;
    let discount = read_u8_vec(&mut r, num_rows)?;
    let tax = read_u8_vec(&mut r, num_rows)?;
    let extendedprice = read_u32_vec(&mut r, num_rows)?;
    let returnflag = read_u8_vec(&mut r, num_rows)?;
    let linestatus = read_u8_vec(&mut r, num_rows)?;

    let shipdate_bsi = if build_bsi {
        Some(BitSlicedIndex::from_u16(&shipdate, 12))
    } else {
        None
    };
    let quantity_bsi = if build_bsi {
        Some(BitSlicedIndex::from_u8(&quantity, 6))
    } else {
        None
    };
    let discount_bsi = if build_bsi {
        Some(BitSlicedIndex::from_u8(&discount, 4))
    } else {
        None
    };
    let tax_bsi = if build_bsi {
        Some(BitSlicedIndex::from_u8(&tax, 4))
    } else {
        None
    };
    let price_bsi = if build_bsi {
        Some(BitSlicedIndex::from_u32(&extendedprice, 24))
    } else {
        None
    };

    let mut seg = Segment::new(100, num_rows);
    seg.add_column(
        "l_shipdate",
        ColumnData::U16 {
            raw: shipdate,
            bsi: shipdate_bsi,
        },
    );
    seg.add_column(
        "l_quantity",
        ColumnData::U8 {
            raw: quantity,
            bsi: quantity_bsi,
            eq_bitmaps: None,
        },
    );
    seg.add_column(
        "l_discount",
        ColumnData::U8 {
            raw: discount,
            bsi: discount_bsi,
            eq_bitmaps: None,
        },
    );
    seg.add_column(
        "l_tax",
        ColumnData::U8 {
            raw: tax,
            bsi: tax_bsi,
            eq_bitmaps: None,
        },
    );
    seg.add_column(
        "l_extendedprice",
        ColumnData::U32 {
            raw: extendedprice,
            bsi: price_bsi,
        },
    );
    seg.add_column(
        "l_returnflag",
        ColumnData::U8 {
            raw: returnflag,
            bsi: None,
            eq_bitmaps: None,
        },
    );
    seg.add_column(
        "l_linestatus",
        ColumnData::U8 {
            raw: linestatus,
            bsi: None,
            eq_bitmaps: None,
        },
    );
    Ok(seg)
}

fn read_u8_vec<R: Read>(r: &mut R, len: usize) -> io::Result<AlignedVec<u8>> {
    let mut out = AlignedVec::<u8>::new_zeroed(len);
    r.read_exact(out.as_mut_slice())?;
    Ok(out)
}

fn read_u16_vec<R: Read>(r: &mut R, len: usize) -> io::Result<AlignedVec<u16>> {
    let mut out = AlignedVec::<u16>::new_zeroed(len);
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 2)
    };
    r.read_exact(bytes)?;
    Ok(out)
}

fn read_u32_vec<R: Read>(r: &mut R, len: usize) -> io::Result<AlignedVec<u32>> {
    let mut out = AlignedVec::<u32>::new_zeroed(len);
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4)
    };
    r.read_exact(bytes)?;
    Ok(out)
}
