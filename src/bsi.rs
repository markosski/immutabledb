use crate::bitmap::{AlignedVec, Bitmap};
use rayon::prelude::*;

const PARALLEL_WORD_THRESHOLD: usize = 2_048;

/// Bit-Sliced Index (BSI) storing an unsigned integer column as `bit_width`
/// packed `u64` bit-planes (index 0 = LSB, index `bit_width - 1` = MSB).
#[derive(Clone, Debug)]
pub struct BitSlicedIndex {
    num_rows: usize,
    bit_width: usize,
    slices: Vec<Bitmap>,
}

impl BitSlicedIndex {
    pub fn from_parts(num_rows: usize, slices: Vec<Bitmap>) -> Self {
        let bit_width = slices.len();
        for s in &slices {
            assert_eq!(s.num_rows(), num_rows);
        }
        Self {
            num_rows,
            bit_width,
            slices,
        }
    }

    pub fn from_u8(values: &[u8], bit_width: usize) -> Self {
        assert!(bit_width <= 8);
        let num_rows = values.len();
        let num_words = Bitmap::word_count_for(num_rows);
        let mut raw_slices: Vec<AlignedVec<u64>> = (0..bit_width)
            .map(|_| AlignedVec::new_zeroed(num_words))
            .collect();

        // Transpose word-by-word across threads (each thread owns disjoint word ranges).
        let chunk_words = 4096;
        let num_chunks = num_words.div_ceil(chunk_words);
        let chunk_results: Vec<Vec<Vec<u64>>> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let w_start = c * chunk_words;
                let w_end = (w_start + chunk_words).min(num_words);
                let len = w_end - w_start;
                let mut local = vec![vec![0u64; len]; bit_width];
                let mut planes = [0u64; 8];
                for (offset, w) in (w_start..w_end).enumerate() {
                    let row_start = w * 64;
                    let row_end = (row_start + 64).min(num_rows);
                    if row_end - row_start == 64 {
                        let block: &[u8; 64] = values[row_start..row_end].try_into().unwrap();
                        crate::simd::transpose_u8_64(block, bit_width, &mut planes);
                        for k in 0..bit_width {
                            local[k][offset] = planes[k];
                        }
                    } else {
                        for r in row_start..row_end {
                            let v = values[r] as u64;
                            let bit_pos = 1u64 << (r - row_start);
                            for k in 0..bit_width {
                                if (v >> k) & 1 != 0 {
                                    local[k][offset] |= bit_pos;
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();

        for (c, local) in chunk_results.into_iter().enumerate() {
            let w_start = c * chunk_words;
            for k in 0..bit_width {
                let dst = &mut raw_slices[k][w_start..w_start + local[k].len()];
                dst.copy_from_slice(&local[k]);
            }
        }

        let slices = raw_slices
            .into_iter()
            .map(|w| Bitmap::from_words(num_rows, w))
            .collect();
        Self {
            num_rows,
            bit_width,
            slices,
        }
    }

    pub fn from_u16(values: &[u16], bit_width: usize) -> Self {
        assert!(bit_width <= 16);
        let num_rows = values.len();
        let num_words = Bitmap::word_count_for(num_rows);
        let mut raw_slices: Vec<AlignedVec<u64>> = (0..bit_width)
            .map(|_| AlignedVec::new_zeroed(num_words))
            .collect();

        let chunk_words = 4096;
        let num_chunks = num_words.div_ceil(chunk_words);
        let chunk_results: Vec<Vec<Vec<u64>>> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let w_start = c * chunk_words;
                let w_end = (w_start + chunk_words).min(num_words);
                let len = w_end - w_start;
                let mut local = vec![vec![0u64; len]; bit_width];
                let mut planes = [0u64; 16];
                for (offset, w) in (w_start..w_end).enumerate() {
                    let row_start = w * 64;
                    let row_end = (row_start + 64).min(num_rows);
                    if row_end - row_start == 64 {
                        let block: &[u16; 64] = values[row_start..row_end].try_into().unwrap();
                        crate::simd::transpose_u16_64(block, bit_width, &mut planes);
                        for k in 0..bit_width {
                            local[k][offset] = planes[k];
                        }
                    } else {
                        for r in row_start..row_end {
                            let v = values[r] as u64;
                            let bit_pos = 1u64 << (r - row_start);
                            for k in 0..bit_width {
                                if (v >> k) & 1 != 0 {
                                    local[k][offset] |= bit_pos;
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();

        for (c, local) in chunk_results.into_iter().enumerate() {
            let w_start = c * chunk_words;
            for k in 0..bit_width {
                let dst = &mut raw_slices[k][w_start..w_start + local[k].len()];
                dst.copy_from_slice(&local[k]);
            }
        }

        let slices = raw_slices
            .into_iter()
            .map(|w| Bitmap::from_words(num_rows, w))
            .collect();
        Self {
            num_rows,
            bit_width,
            slices,
        }
    }

    pub fn from_u32(values: &[u32], bit_width: usize) -> Self {
        assert!(bit_width <= 32);
        let num_rows = values.len();
        let num_words = Bitmap::word_count_for(num_rows);
        let mut raw_slices: Vec<AlignedVec<u64>> = (0..bit_width)
            .map(|_| AlignedVec::new_zeroed(num_words))
            .collect();

        let chunk_words = 4096;
        let num_chunks = num_words.div_ceil(chunk_words);
        let chunk_results: Vec<Vec<Vec<u64>>> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let w_start = c * chunk_words;
                let w_end = (w_start + chunk_words).min(num_words);
                let len = w_end - w_start;
                let mut local = vec![vec![0u64; len]; bit_width];
                let mut planes = [0u64; 32];
                for (offset, w) in (w_start..w_end).enumerate() {
                    let row_start = w * 64;
                    let row_end = (row_start + 64).min(num_rows);
                    if row_end - row_start == 64 {
                        let block: &[u32; 64] = values[row_start..row_end].try_into().unwrap();
                        crate::simd::transpose_u32_64(block, bit_width, &mut planes);
                        for k in 0..bit_width {
                            local[k][offset] = planes[k];
                        }
                    } else {
                        for r in row_start..row_end {
                            let v = values[r] as u64;
                            let bit_pos = 1u64 << (r - row_start);
                            for k in 0..bit_width {
                                if (v >> k) & 1 != 0 {
                                    local[k][offset] |= bit_pos;
                                }
                            }
                        }
                    }
                }
                local
            })
            .collect();

        for (c, local) in chunk_results.into_iter().enumerate() {
            let w_start = c * chunk_words;
            for k in 0..bit_width {
                let dst = &mut raw_slices[k][w_start..w_start + local[k].len()];
                dst.copy_from_slice(&local[k]);
            }
        }

        let slices = raw_slices
            .into_iter()
            .map(|w| Bitmap::from_words(num_rows, w))
            .collect();
        Self {
            num_rows,
            bit_width,
            slices,
        }
    }

    pub fn from_u64(values: &[u64], bit_width: usize) -> Self {
        assert!(bit_width <= 64);
        let num_rows = values.len();
        let num_words = Bitmap::word_count_for(num_rows);
        let mut raw_slices: Vec<AlignedVec<u64>> = (0..bit_width)
            .map(|_| AlignedVec::new_zeroed(num_words))
            .collect();

        let chunk_words = 4096;
        let num_chunks = num_words.div_ceil(chunk_words);
        let chunk_results: Vec<Vec<Vec<u64>>> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let w_start = c * chunk_words;
                let w_end = (w_start + chunk_words).min(num_words);
                let len = w_end - w_start;
                let mut local = vec![vec![0u64; len]; bit_width];
                for (offset, w) in (w_start..w_end).enumerate() {
                    let row_start = w * 64;
                    let row_end = (row_start + 64).min(num_rows);
                    for r in row_start..row_end {
                        let v = values[r];
                        let bit_pos = 1u64 << (r - row_start);
                        for k in 0..bit_width {
                            if (v >> k) & 1 != 0 {
                                local[k][offset] |= bit_pos;
                            }
                        }
                    }
                }
                local
            })
            .collect();

        for (c, local) in chunk_results.into_iter().enumerate() {
            let w_start = c * chunk_words;
            for k in 0..bit_width {
                let dst = &mut raw_slices[k][w_start..w_start + local[k].len()];
                dst.copy_from_slice(&local[k]);
            }
        }

        let slices = raw_slices
            .into_iter()
            .map(|w| Bitmap::from_words(num_rows, w))
            .collect();
        Self {
            num_rows,
            bit_width,
            slices,
        }
    }

    /// Build an order-preserving BSI for `i8` by flipping the MSB (`v ^ 0x80`).
    pub fn from_i8(values: &[i8]) -> Self {
        let encoded: Vec<u8> = values.iter().map(|&v| (v as u8) ^ 0x80).collect();
        Self::from_u8(&encoded, 8)
    }

    /// Build an order-preserving BSI for `i16` by flipping the MSB (`v ^ 0x8000`).
    pub fn from_i16(values: &[i16]) -> Self {
        let encoded: Vec<u16> = values.iter().map(|&v| (v as u16) ^ 0x8000).collect();
        Self::from_u16(&encoded, 16)
    }

    /// Build an order-preserving BSI for `i32` by flipping the MSB (`v ^ 0x8000_0000`).
    pub fn from_i32(values: &[i32]) -> Self {
        let encoded: Vec<u32> = values.iter().map(|&v| (v as u32) ^ 0x8000_0000).collect();
        Self::from_u32(&encoded, 32)
    }

    /// Build an order-preserving BSI for `i64` by flipping the MSB (`v ^ (1 << 63)`).
    pub fn from_i64(values: &[i64]) -> Self {
        let encoded: Vec<u64> = values
            .iter()
            .map(|&v| (v as u64) ^ 0x8000_0000_0000_0000)
            .collect();
        Self::from_u64(&encoded, 64)
    }

    #[inline]
    pub fn encode_signed(value: i64, bits: u32) -> u64 {
        match bits {
            8 => ((value as i8) as u8 ^ 0x80) as u64,
            16 => ((value as i16) as u16 ^ 0x8000) as u64,
            32 => ((value as i32) as u32 ^ 0x8000_0000) as u64,
            64 => (value as u64) ^ 0x8000_0000_0000_0000,
            _ => unreachable!("unsupported signed BSI bit width {bits}"),
        }
    }

    #[inline]
    pub fn decode_signed(encoded: u64, bits: u32) -> i64 {
        match bits {
            8 => ((encoded as u8) ^ 0x80) as i8 as i64,
            16 => ((encoded as u16) ^ 0x8000) as i16 as i64,
            32 => ((encoded as u32) ^ 0x8000_0000) as i32 as i64,
            64 => (encoded ^ 0x8000_0000_0000_0000) as i64,
            _ => unreachable!("unsupported signed BSI bit width {bits}"),
        }
    }

    /// Convert an unsigned sum of MSB-flipped signed values back to the exact signed `i64` sum.
    #[inline]
    pub fn decode_signed_sum(encoded_sum: u64, count: u64, bits: u32) -> i64 {
        let sign_bit = 1u64 << (bits - 1);
        encoded_sum.wrapping_sub(count.wrapping_mul(sign_bit)) as i64
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn bit_width(&self) -> usize {
        self.bit_width
    }

    #[inline]
    pub fn slices(&self) -> &[Bitmap] {
        &self.slices
    }

    pub fn byte_len(&self) -> usize {
        self.slices.iter().map(|s| s.byte_len()).sum()
    }

    #[inline]
    fn max_representable(&self) -> u64 {
        if self.bit_width == 64 {
            u64::MAX
        } else {
            (1u64 << self.bit_width) - 1
        }
    }

    /// Evaluate `value >= threshold` word-by-word across bit-planes (MSB -> LSB).
    /// Automatically skips trailing zero bits of `threshold`.
    pub fn gte(&self, threshold: u64) -> Bitmap {
        if threshold == 0 {
            return Bitmap::new_ones(self.num_rows);
        }
        if threshold > self.max_representable() {
            return Bitmap::new_zeroed(self.num_rows);
        }
        let low_bit = threshold.trailing_zeros() as usize;
        let num_words = Bitmap::word_count_for(self.num_rows);
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        let mut out = AlignedVec::new_zeroed(num_words);

        if num_words >= PARALLEL_WORD_THRESHOLD {
            let chunk = 4096;
            out.as_mut_slice()
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(c, dst)| {
                    crate::simd::bsi_gte_range(&slice_refs, low_bit, threshold, c * chunk, dst);
                });
        } else {
            crate::simd::bsi_gte_range(&slice_refs, low_bit, threshold, 0, out.as_mut_slice());
        }
        Bitmap::from_words(self.num_rows, out)
    }

    /// Single-threaded `value >= threshold` (used inside morsel-parallel segment workers).
    pub fn gte_seq(&self, threshold: u64) -> Bitmap {
        if threshold == 0 {
            return Bitmap::new_ones(self.num_rows);
        }
        if threshold > self.max_representable() {
            return Bitmap::new_zeroed(self.num_rows);
        }
        let low_bit = threshold.trailing_zeros() as usize;
        let num_words = Bitmap::word_count_for(self.num_rows);
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        let mut out = AlignedVec::new_zeroed(num_words);
        crate::simd::bsi_gte_range(&slice_refs, low_bit, threshold, 0, out.as_mut_slice());
        Bitmap::from_words(self.num_rows, out)
    }

    pub fn gt(&self, threshold: u64) -> Bitmap {
        match threshold.checked_add(1) {
            Some(t) => self.gte(t),
            None => Bitmap::new_zeroed(self.num_rows),
        }
    }

    pub fn gt_seq(&self, threshold: u64) -> Bitmap {
        match threshold.checked_add(1) {
            Some(t) => self.gte_seq(t),
            None => Bitmap::new_zeroed(self.num_rows),
        }
    }

    pub fn lt(&self, threshold: u64) -> Bitmap {
        self.gte(threshold).not()
    }

    pub fn lt_seq(&self, threshold: u64) -> Bitmap {
        self.gte_seq(threshold).not_seq()
    }

    pub fn lte(&self, threshold: u64) -> Bitmap {
        self.gt(threshold).not()
    }

    pub fn lte_seq(&self, threshold: u64) -> Bitmap {
        self.gt_seq(threshold).not_seq()
    }

    pub fn eq(&self, value: u64) -> Bitmap {
        if value > self.max_representable() {
            return Bitmap::new_zeroed(self.num_rows);
        }
        let num_words = Bitmap::word_count_for(self.num_rows);
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        let mut out = AlignedVec::new_zeroed(num_words);

        if num_words >= PARALLEL_WORD_THRESHOLD {
            let chunk = 4096;
            out.as_mut_slice()
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(c, dst)| {
                    crate::simd::bsi_eq_range(&slice_refs, value, c * chunk, dst);
                });
        } else {
            crate::simd::bsi_eq_range(&slice_refs, value, 0, out.as_mut_slice());
        }
        Bitmap::from_words(self.num_rows, out)
    }

    pub fn eq_seq(&self, value: u64) -> Bitmap {
        if value > self.max_representable() {
            return Bitmap::new_zeroed(self.num_rows);
        }
        let num_words = Bitmap::word_count_for(self.num_rows);
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        let mut out = AlignedVec::new_zeroed(num_words);
        crate::simd::bsi_eq_range(&slice_refs, value, 0, out.as_mut_slice());
        Bitmap::from_words(self.num_rows, out)
    }

    pub fn ne(&self, value: u64) -> Bitmap {
        self.eq(value).not()
    }

    pub fn ne_seq(&self, value: u64) -> Bitmap {
        self.eq_seq(value).not_seq()
    }

    /// Inclusive range: `low <= value <= high` (fused single-pass SIMD).
    pub fn between(&self, low: u64, high: u64) -> Bitmap {
        if low > high || low > self.max_representable() {
            return Bitmap::new_zeroed(self.num_rows);
        }
        if high >= self.max_representable() {
            return self.gte(low);
        }
        let high_plus_one = high + 1;
        let num_words = Bitmap::word_count_for(self.num_rows);
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        let mut out = AlignedVec::new_zeroed(num_words);

        if num_words >= PARALLEL_WORD_THRESHOLD {
            let chunk = 4096;
            out.as_mut_slice()
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(c, dst)| {
                    crate::simd::bsi_between_range(
                        &slice_refs,
                        low,
                        high_plus_one,
                        c * chunk,
                        dst,
                    );
                });
        } else {
            crate::simd::bsi_between_range(
                &slice_refs,
                low,
                high_plus_one,
                0,
                out.as_mut_slice(),
            );
        }
        Bitmap::from_words(self.num_rows, out)
    }

    /// Single-threaded inclusive range: `low <= value <= high`.
    pub fn between_seq(&self, low: u64, high: u64) -> Bitmap {
        if low > high || low > self.max_representable() {
            return Bitmap::new_zeroed(self.num_rows);
        }
        if high >= self.max_representable() {
            return self.gte_seq(low);
        }
        let high_plus_one = high + 1;
        let num_words = Bitmap::word_count_for(self.num_rows);
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        let mut out = AlignedVec::new_zeroed(num_words);
        crate::simd::bsi_between_range(&slice_refs, low, high_plus_one, 0, out.as_mut_slice());
        Bitmap::from_words(self.num_rows, out)
    }

    /// Compute `SUM(col)` over rows where `mask` is 1 using:
    /// `SUM = sum_{k=0}^{bit_width-1} (1 << k) * popcount(mask & slice[k])`.
    /// Skips zero words of `mask` for fast sparse reductions.
    pub fn sum_masked(&self, mask: &Bitmap) -> u64 {
        assert_eq!(mask.num_rows(), self.num_rows);
        let m_words = mask.words();
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();

        if m_words.len() >= PARALLEL_WORD_THRESHOLD {
            let chunk = 4096;
            (0..m_words.len().div_ceil(chunk))
                .into_par_iter()
                .map(|c| {
                    let s = c * chunk;
                    let e = (s + chunk).min(m_words.len());
                    crate::simd::bsi_sum_masked_range(&slice_refs, m_words, s, e)
                })
                .reduce(|| 0u64, |a, b| a.wrapping_add(b))
        } else {
            crate::simd::bsi_sum_masked_range(&slice_refs, m_words, 0, m_words.len())
        }
    }

    /// Single-threaded `SUM(col)` over rows where `mask` is 1.
    pub fn sum_masked_seq(&self, mask: &Bitmap) -> u64 {
        assert_eq!(mask.num_rows(), self.num_rows);
        let m_words = mask.words();
        let slice_refs: Vec<&[u64]> = self.slices.iter().map(|s| s.words()).collect();
        crate::simd::bsi_sum_masked_range(&slice_refs, m_words, 0, m_words.len())
    }

    /// Compute `MAX(col)` over rows where `mask` is 1 via MSB -> LSB bit-plane narrowing
    /// (zero raw column reads, Tier 1 primitive per ADR-0010).
    pub fn max_masked(&self, mask: &Bitmap) -> Option<u64> {
        assert_eq!(mask.num_rows(), self.num_rows);
        if mask.words().iter().all(|&w| w == 0) {
            return None;
        }
        let mut candidates = mask.words().to_vec();
        let mut result = 0u64;
        for k in (0..self.bit_width).rev() {
            let s = self.slices[k].words();
            let has_one = candidates.iter().zip(s.iter()).any(|(&c, &b)| (c & b) != 0);
            if has_one {
                result |= 1u64 << k;
                for (c, &b) in candidates.iter_mut().zip(s.iter()) {
                    *c &= b;
                }
            }
        }
        Some(result)
    }

    /// Compute `MIN(col)` over rows where `mask` is 1 via MSB -> LSB bit-plane narrowing
    /// (zero raw column reads, Tier 1 primitive per ADR-0010).
    pub fn min_masked(&self, mask: &Bitmap) -> Option<u64> {
        assert_eq!(mask.num_rows(), self.num_rows);
        if mask.words().iter().all(|&w| w == 0) {
            return None;
        }
        let mut candidates = mask.words().to_vec();
        let mut result = 0u64;
        for k in (0..self.bit_width).rev() {
            let s = self.slices[k].words();
            let has_zero = candidates.iter().zip(s.iter()).any(|(&c, &b)| (c & !b) != 0);
            if has_zero {
                for (c, &b) in candidates.iter_mut().zip(s.iter()) {
                    *c &= !b;
                }
            } else {
                result |= 1u64 << k;
            }
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bsi_comparisons_and_sum_match_raw() {
        let vals: Vec<u32> = (0..5000).map(|i| (i * 197 + 13) % 100_000).collect();
        let bsi = BitSlicedIndex::from_u32(&vals, 17);

        let ge = bsi.gte(50_000);
        let expected_ge: u64 = vals.iter().filter(|&&v| v >= 50_000).count() as u64;
        assert_eq!(ge.count_ones(), expected_ge);

        let btw = bsi.between(20_000, 60_000);
        let expected_btw: u64 = vals
            .iter()
            .filter(|&&v| (20_000..=60_000).contains(&v))
            .count() as u64;
        assert_eq!(btw.count_ones(), expected_btw);

        let eq = bsi.eq(vals[123] as u64);
        let expected_eq: u64 = vals.iter().filter(|&&v| v == vals[123]).count() as u64;
        assert_eq!(eq.count_ones(), expected_eq);

        let sum = bsi.sum_masked(&btw);
        let expected_sum: u64 = vals
            .iter()
            .filter(|&&v| (20_000..=60_000).contains(&v))
            .map(|&v| v as u64)
            .sum();
        assert_eq!(sum, expected_sum);

        let expected_min = vals
            .iter()
            .copied()
            .filter(|&v| (20_000..=60_000).contains(&v))
            .min()
            .map(|v| v as u64);
        let expected_max = vals
            .iter()
            .copied()
            .filter(|&v| (20_000..=60_000).contains(&v))
            .max()
            .map(|v| v as u64);
        assert_eq!(bsi.min_masked(&btw), expected_min);
        assert_eq!(bsi.max_masked(&btw), expected_max);
        assert_eq!(bsi.min_masked(&Bitmap::new_zeroed(vals.len())), None);
        assert_eq!(bsi.max_masked(&Bitmap::new_zeroed(vals.len())), None);
    }

    #[test]
    fn signed_and_64bit_bsi_comparisons_sum_minmax_match_raw() {
        let vals_i8: Vec<i8> = (-128i8..=127i8).cycle().take(1000).collect();
        let bsi8 = BitSlicedIndex::from_i8(&vals_i8);
        let ge_neg10 = bsi8.gte(BitSlicedIndex::encode_signed(-10, 8));
        let exp_ge_neg10 = vals_i8.iter().filter(|&&v| v >= -10).count() as u64;
        assert_eq!(ge_neg10.count_ones(), exp_ge_neg10);

        let btw_8 = bsi8.between(
            BitSlicedIndex::encode_signed(-50, 8),
            BitSlicedIndex::encode_signed(25, 8),
        );
        let exp_sum_8: i64 = vals_i8
            .iter()
            .filter(|&&v| (-50..=25).contains(&v))
            .map(|&v| i64::from(v))
            .sum();
        let got_sum_8 = BitSlicedIndex::decode_signed_sum(
            bsi8.sum_masked(&btw_8),
            btw_8.count_ones(),
            8,
        );
        assert_eq!(got_sum_8, exp_sum_8);
        assert_eq!(
            bsi8.min_masked(&btw_8)
                .map(|x| BitSlicedIndex::decode_signed(x, 8)),
            Some(-50)
        );
        assert_eq!(
            bsi8.max_masked(&btw_8)
                .map(|x| BitSlicedIndex::decode_signed(x, 8)),
            Some(25)
        );

        let vals_i64: Vec<i64> = vec![
            i64::MIN,
            -1_000_000_000_000,
            -1,
            0,
            42,
            435_090_932_899_640_449,
            i64::MAX,
        ];
        let bsi64 = BitSlicedIndex::from_i64(&vals_i64);
        let eq_uid = bsi64.eq(BitSlicedIndex::encode_signed(435_090_932_899_640_449, 64));
        assert_eq!(eq_uid.count_ones(), 1);
        assert!(eq_uid.get(5));

        let neg_mask = bsi64.lt(BitSlicedIndex::encode_signed(0, 64));
        assert_eq!(neg_mask.count_ones(), 3);
        assert_eq!(
            bsi64
                .min_masked(&neg_mask)
                .map(|x| BitSlicedIndex::decode_signed(x, 64)),
            Some(i64::MIN)
        );
        assert_eq!(
            bsi64
                .max_masked(&neg_mask)
                .map(|x| BitSlicedIndex::decode_signed(x, 64)),
            Some(-1)
        );

        let sub_mask = bsi64.between(
            BitSlicedIndex::encode_signed(-1_000_000_000_000, 64),
            BitSlicedIndex::encode_signed(435_090_932_899_640_449, 64),
        );
        let exp_sum_64: i64 = -1_000_000_000_000i64 - 1 + 42 + 435_090_932_899_640_449;
        let got_sum_64 = BitSlicedIndex::decode_signed_sum(
            bsi64.sum_masked(&sub_mask),
            sub_mask.count_ones(),
            64,
        );
        assert_eq!(got_sum_64, exp_sum_64);
    }
}
