use crate::bitmap::{AlignedVec, Bitmap};
use crate::bsi::BitSlicedIndex;
use crate::segment::{ColumnData, Segment};
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub struct BuildOptions {
    pub build_bsi: bool,
    pub build_state_eq_bitmaps: bool,
    pub seed: u64,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            build_bsi: true,
            build_state_eq_bitmaps: true,
            seed: 0xDEAD_BEEF_CAFE_BABEu64,
        }
    }
}

/// SplitMix64 hash for fast, deterministic, per-row parallel data generation.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generate the synthetic `customers` segment:
/// - `age: u8` (`0..100`, 7-bit BSI)
/// - `income: u32` (`0..1_000_000`, 20-bit BSI)
/// - `state: u8` (`0..50`, 6-bit BSI + optional 50 equality bitmaps)
/// - `married: bool` (packed bitmap, ~50% true)
/// - `owns_house: bool` (packed bitmap, ~40% true)
pub fn generate_customers_segment(num_rows: usize, opts: BuildOptions) -> Segment {
    let mut age = AlignedVec::<u8>::new_zeroed(num_rows);
    let mut income = AlignedVec::<u32>::new_zeroed(num_rows);
    let mut state = AlignedVec::<u8>::new_zeroed(num_rows);

    let num_words = Bitmap::word_count_for(num_rows);
    let mut married_words = AlignedVec::<u64>::new_zeroed(num_words);
    let mut owns_house_words = AlignedVec::<u64>::new_zeroed(num_words);

    let seed = opts.seed;
    age.as_mut_slice()
        .par_chunks_mut(64)
        .zip(income.as_mut_slice().par_chunks_mut(64))
        .zip(state.as_mut_slice().par_chunks_mut(64))
        .zip(married_words.as_mut_slice().par_iter_mut())
        .zip(owns_house_words.as_mut_slice().par_iter_mut())
        .enumerate()
        .for_each(|(w, ((((a_chunk, i_chunk), s_chunk), m_word), h_word))| {
            let base = w * 64;
            let mut mw = 0u64;
            let mut hw = 0u64;
            for bit in 0..a_chunk.len() {
                let r = splitmix64(seed.wrapping_add((base + bit) as u64));
                a_chunk[bit] = (r % 100) as u8;
                i_chunk[bit] = ((r >> 16) % 1_000_000) as u32;
                s_chunk[bit] = ((r >> 40) % 50) as u8;
                if (r >> 48) & 1 != 0 {
                    mw |= 1u64 << bit;
                }
                if ((r >> 52) % 10) < 4 {
                    hw |= 1u64 << bit;
                }
            }
            *m_word = mw;
            *h_word = hw;
        });

    let married = Bitmap::from_words(num_rows, married_words);
    let owns_house = Bitmap::from_words(num_rows, owns_house_words);

    let age_bsi = if opts.build_bsi {
        Some(BitSlicedIndex::from_u8(&age, 7))
    } else {
        None
    };
    let income_bsi = if opts.build_bsi {
        Some(BitSlicedIndex::from_u32(&income, 20))
    } else {
        None
    };
    let state_bsi = if opts.build_bsi {
        Some(BitSlicedIndex::from_u8(&state, 6))
    } else {
        None
    };

    let state_eq_bitmaps = if opts.build_state_eq_bitmaps {
        let mut raw_eq: Vec<AlignedVec<u64>> = (0..50)
            .map(|_| AlignedVec::new_zeroed(num_words))
            .collect();
        let chunk_words = 4096;
        let num_chunks = num_words.div_ceil(chunk_words);
        let parts: Vec<Vec<Vec<u64>>> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let w_start = c * chunk_words;
                let w_end = (w_start + chunk_words).min(num_words);
                let len = w_end - w_start;
                let mut local = vec![vec![0u64; len]; 50];
                for (offset, w) in (w_start..w_end).enumerate() {
                    let row_start = w * 64;
                    let row_end = (row_start + 64).min(num_rows);
                    for r in row_start..row_end {
                        let s = state[r] as usize;
                        local[s][offset] |= 1u64 << (r - row_start);
                    }
                }
                local
            })
            .collect();
        for (c, local) in parts.into_iter().enumerate() {
            let w_start = c * chunk_words;
            for s in 0..50 {
                raw_eq[s][w_start..w_start + local[s].len()].copy_from_slice(&local[s]);
            }
        }
        Some(
            raw_eq
                .into_iter()
                .map(|w| Bitmap::from_words(num_rows, w))
                .collect(),
        )
    } else {
        None
    };

    let mut seg = Segment::new(1, num_rows);
    seg.add_column(
        "age",
        ColumnData::U8 {
            raw: age,
            bsi: age_bsi,
            eq_bitmaps: None,
        },
    );
    seg.add_column(
        "income",
        ColumnData::U32 {
            raw: income,
            bsi: income_bsi,
        },
    );
    seg.add_column(
        "state",
        ColumnData::U8 {
            raw: state,
            bsi: state_bsi,
            eq_bitmaps: state_eq_bitmaps,
        },
    );
    seg.add_column("married", ColumnData::Bool { bitmap: married });
    seg.add_column("owns_house", ColumnData::Bool { bitmap: owns_house });
    seg
}

/// Export the `customers` segment to CSV so DuckDB can benchmark the exact same dataset.
pub fn export_customers_csv(seg: &Segment, path: &Path) -> io::Result<()> {
    let age = match seg.column("age") {
        Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "missing age")),
    };
    let income = match seg.column("income") {
        Some(ColumnData::U32 { raw, .. }) => raw.as_slice(),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "missing income")),
    };
    let state = match seg.column("state") {
        Some(ColumnData::U8 { raw, .. }) => raw.as_slice(),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "missing state")),
    };
    let married = match seg.column("married") {
        Some(ColumnData::Bool { bitmap }) => bitmap,
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "missing married")),
    };
    let owns_house = match seg.column("owns_house") {
        Some(ColumnData::Bool { bitmap }) => bitmap,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "missing owns_house",
            ))
        }
    };

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    writeln!(w, "age,income,state,married,owns_house")?;
    for i in 0..seg.num_rows {
        writeln!(
            w,
            "{},{},{},{},{}",
            age[i],
            income[i],
            state[i],
            married.get(i),
            owns_house.get(i)
        )?;
    }
    w.flush()
}
