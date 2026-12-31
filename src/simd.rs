//! Architecture-specific SIMD kernels (aarch64 NEON, x86_64 AVX2) with portable scalar fallbacks.
//!
//! All public functions are safe and handle arbitrary slice lengths (including non-multiple-of-64
//! tails). Buffers in `immutabledb` are 128-byte aligned (`AlignedVec`), though these kernels
//! use unaligned loads so they work safely on any sub-slice.

use crate::query::CompareOp;

/// Count total set bits across a slice of `u64` words.
#[inline]
pub fn popcount_words(words: &[u64]) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        return unsafe { neon::popcount_words(words) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            return unsafe { avx2::popcount_words(words) };
        }
        if std::arch::is_x86_feature_detected!("popcnt") {
            return unsafe { x86_popcnt::popcount_words(words) };
        }
    }
    #[allow(unreachable_code)]
    scalar::popcount_words(words)
}

/// Count set bits of `(a[i] & b[i])` across equal-length word slices.
#[inline]
pub fn and_popcount_words(a: &[u64], b: &[u64]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::and_popcount_words(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            return unsafe { avx2::and_popcount_words(a, b) };
        }
        if std::arch::is_x86_feature_detected!("popcnt") {
            return unsafe { x86_popcnt::and_popcount_words(a, b) };
        }
    }
    #[allow(unreachable_code)]
    scalar::and_popcount_words(a, b)
}

/// Count set bits of bitwise AND across multiple equal-length word slices.
#[inline]
pub fn and_all_popcount_words(slices: &[&[u64]]) -> u64 {
    if slices.is_empty() {
        return 0;
    }
    if slices.len() == 1 {
        return popcount_words(slices[0]);
    }
    if slices.len() == 2 {
        return and_popcount_words(slices[0], slices[1]);
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::and_all_popcount_words(slices) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            return unsafe { avx2::and_all_popcount_words(slices) };
        }
        if std::arch::is_x86_feature_detected!("popcnt") {
            return unsafe { x86_popcnt::and_all_popcount_words(slices) };
        }
    }
    #[allow(unreachable_code)]
    scalar::and_all_popcount_words(slices)
}

/// Evaluate an integer comparison predicate over up to 64 `u8` values, returning a 64-bit mask.
#[inline]
pub fn eval_pred_u8_64(slice: &[u8], op: CompareOp, value: u64, high: Option<u64>) -> u64 {
    if slice.len() == 64 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::eval_pred_u8_64(slice.as_ptr(), op, value, high) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { avx2::eval_pred_u8_64(slice.as_ptr(), op, value, high) };
            }
        }
    }
    scalar::eval_pred_u8(slice, op, value, high)
}

/// Evaluate an integer comparison predicate over up to 64 `u16` values, returning a 64-bit mask.
#[inline]
pub fn eval_pred_u16_64(slice: &[u16], op: CompareOp, value: u64, high: Option<u64>) -> u64 {
    if slice.len() == 64 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::eval_pred_u16_64(slice.as_ptr(), op, value, high) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { avx2::eval_pred_u16_64(slice.as_ptr(), op, value, high) };
            }
        }
    }
    scalar::eval_pred_u16(slice, op, value, high)
}

/// Evaluate an integer comparison predicate over up to 64 `u32` values, returning a 64-bit mask.
#[inline]
pub fn eval_pred_u32_64(slice: &[u32], op: CompareOp, value: u64, high: Option<u64>) -> u64 {
    if slice.len() == 64 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::eval_pred_u32_64(slice.as_ptr(), op, value, high) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { avx2::eval_pred_u32_64(slice.as_ptr(), op, value, high) };
            }
        }
    }
    scalar::eval_pred_u32(slice, op, value, high)
}

/// Transpose 64 `u8` values into `bit_width` (`<= 8`) packed `u64` bit-plane words.
#[inline]
pub fn transpose_u8_64(values: &[u8; 64], bit_width: usize, out: &mut [u64]) {
    debug_assert!(bit_width <= 8 && out.len() >= bit_width);
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::transpose_u8_64(values.as_ptr(), bit_width, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::transpose_u8_64(values.as_ptr(), bit_width, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::transpose_u8_64(values, bit_width, out);
}

/// Transpose 64 `u16` values into `bit_width` (`<= 16`) packed `u64` bit-plane words.
#[inline]
pub fn transpose_u16_64(values: &[u16; 64], bit_width: usize, out: &mut [u64]) {
    debug_assert!(bit_width <= 16 && out.len() >= bit_width);
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::transpose_u16_64(values.as_ptr(), bit_width, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::transpose_u16_64(values.as_ptr(), bit_width, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::transpose_u16_64(values, bit_width, out);
}

/// Transpose 64 `u32` values into `bit_width` (`<= 32`) packed `u64` bit-plane words.
#[inline]
pub fn transpose_u32_64(values: &[u32; 64], bit_width: usize, out: &mut [u64]) {
    debug_assert!(bit_width <= 32 && out.len() >= bit_width);
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::transpose_u32_64(values.as_ptr(), bit_width, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::transpose_u32_64(values.as_ptr(), bit_width, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::transpose_u32_64(values, bit_width, out);
}

/// Evaluate BSI `value >= threshold` over word range `[w_start .. w_start + out.len())`.
#[inline]
pub fn bsi_gte_range(
    slices: &[&[u64]],
    low_bit: usize,
    threshold: u64,
    w_start: usize,
    out: &mut [u64],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::bsi_gte_range(slices, low_bit, threshold, w_start, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::bsi_gte_range(slices, low_bit, threshold, w_start, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::bsi_gte_range(slices, low_bit, threshold, w_start, out);
}

/// Evaluate BSI `value == target` over word range `[w_start .. w_start + out.len())`.
#[inline]
pub fn bsi_eq_range(slices: &[&[u64]], target: u64, w_start: usize, out: &mut [u64]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::bsi_eq_range(slices, target, w_start, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::bsi_eq_range(slices, target, w_start, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::bsi_eq_range(slices, target, w_start, out);
}

/// Evaluate fused BSI `low <= value <= high` (i.e. `value >= low && !(value >= high + 1)`)
/// in a single pass over word range `[w_start .. w_start + out.len())`.
#[inline]
pub fn bsi_between_range(
    slices: &[&[u64]],
    low: u64,
    high_plus_one: u64,
    w_start: usize,
    out: &mut [u64],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::bsi_between_range(slices, low, high_plus_one, w_start, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::bsi_between_range(slices, low, high_plus_one, w_start, out) };
            return;
        }
    }
    #[allow(unreachable_code)]
    scalar::bsi_between_range(slices, low, high_plus_one, w_start, out);
}

/// Compute `sum_{k=0}^{bw-1} (1 << k) * popcount(mask[w] & slices[k][w])` over `w in w_start..w_end`.
#[inline]
pub fn bsi_sum_masked_range(
    slices: &[&[u64]],
    mask: &[u64],
    w_start: usize,
    w_end: usize,
) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::bsi_sum_masked_range(slices, mask, w_start, w_end) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("popcnt")
        {
            return unsafe { avx2::bsi_sum_masked_range(slices, mask, w_start, w_end) };
        }
        if std::arch::is_x86_feature_detected!("popcnt") {
            return unsafe { x86_popcnt::bsi_sum_masked_range(slices, mask, w_start, w_end) };
        }
    }
    #[allow(unreachable_code)]
    scalar::bsi_sum_masked_range(slices, mask, w_start, w_end)
}

/// Sum `u32` values selected by a 64-bit `mask` (fast SIMD path for full/dense words).
#[inline]
pub fn masked_sum_u32_word(slice: &[u32], mask: u64) -> u64 {
    if mask == 0 {
        return 0;
    }
    if mask == u64::MAX && slice.len() == 64 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::sum_u32_64(slice.as_ptr()) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { avx2::sum_u32_64(slice.as_ptr()) };
            }
        }
    }
    // For dense masks (>= 20 set bits out of 64), branchless SIMD masked accumulation beats
    // the serial `trailing_zeros` dependency chain.
    if slice.len() == 64 && mask.count_ones() >= 20 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::masked_sum_u32_64(slice.as_ptr(), mask) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { avx2::masked_sum_u32_64(slice.as_ptr(), mask) };
            }
        }
    }
    scalar::masked_sum_u32_word(slice, mask)
}

/// Sum `u8` values selected by a 64-bit `mask` (fast SIMD path for full/dense words).
#[inline]
pub fn masked_sum_u8_word(slice: &[u8], mask: u64) -> u64 {
    if mask == 0 {
        return 0;
    }
    if mask == u64::MAX && slice.len() == 64 {
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { neon::sum_u8_64(slice.as_ptr()) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { avx2::sum_u8_64(slice.as_ptr()) };
            }
        }
    }
    scalar::masked_sum_u8_word(slice, mask)
}

/// Compute TPC-H Q1 per-row derived values (`dp`, `ch`, `grp`) for a 64-row block.
/// Uses AVX2 on x86_64 (via runtime dispatch) and NEON auto-vectorization on aarch64.
#[inline]
pub fn q1_compute_block64(
    rf: &[u8; 64],
    ls: &[u8; 64],
    price: &[u32; 64],
    disc: &[u8; 64],
    tax: &[u8; 64],
    dp_out: &mut [u64; 64],
    ch_out: &mut [u64; 64],
    grp_out: &mut [u8; 64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                avx2::q1_compute_block64(rf, ls, price, disc, tax, dp_out, ch_out, grp_out);
            }
            return;
        }
    }
    scalar::q1_compute_block64(rf, ls, price, disc, tax, dp_out, ch_out, grp_out);
}

// ============================================================================
// Portable Scalar Fallbacks
// ============================================================================

pub(crate) mod scalar {
    use crate::query::CompareOp;

    #[inline]
    pub fn eval_int_op(v: u64, op: CompareOp, target: u64, high: Option<u64>) -> bool {
        match op {
            CompareOp::Eq => v == target,
            CompareOp::Ne => v != target,
            CompareOp::Lt => v < target,
            CompareOp::LtEq => v <= target,
            CompareOp::Gt => v > target,
            CompareOp::GtEq => v >= target,
            CompareOp::Between => v >= target && v <= high.unwrap_or(target),
        }
    }

    #[inline]
    pub fn popcount_words(words: &[u64]) -> u64 {
        words.iter().map(|&w| w.count_ones() as u64).sum()
    }

    #[inline]
    pub fn and_popcount_words(a: &[u64], b: &[u64]) -> u64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x & y).count_ones() as u64)
            .sum()
    }

    #[inline]
    pub fn and_all_popcount_words(slices: &[&[u64]]) -> u64 {
        let n = slices[0].len();
        let mut total = 0u64;
        for w in 0..n {
            let mut acc = slices[0][w];
            for s in &slices[1..] {
                acc &= s[w];
            }
            total += acc.count_ones() as u64;
        }
        total
    }

    #[inline]
    pub fn eval_pred_u8(slice: &[u8], op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        let mut mask = 0u64;
        for (bit, &v) in slice.iter().enumerate() {
            if eval_int_op(v as u64, op, value, high) {
                mask |= 1u64 << bit;
            }
        }
        mask
    }

    #[inline]
    pub fn eval_pred_u16(slice: &[u16], op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        let mut mask = 0u64;
        for (bit, &v) in slice.iter().enumerate() {
            if eval_int_op(v as u64, op, value, high) {
                mask |= 1u64 << bit;
            }
        }
        mask
    }

    #[inline]
    pub fn eval_pred_u32(slice: &[u32], op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        let mut mask = 0u64;
        for (bit, &v) in slice.iter().enumerate() {
            if eval_int_op(v as u64, op, value, high) {
                mask |= 1u64 << bit;
            }
        }
        mask
    }

    #[inline]
    pub fn transpose_u8_64(values: &[u8; 64], bit_width: usize, out: &mut [u64]) {
        for slot in out.iter_mut().take(bit_width) {
            *slot = 0;
        }
        for (bit, &v) in values.iter().enumerate() {
            let v = v as u64;
            let bit_pos = 1u64 << bit;
            for k in 0..bit_width {
                if (v >> k) & 1 != 0 {
                    out[k] |= bit_pos;
                }
            }
        }
    }

    #[inline]
    pub fn transpose_u16_64(values: &[u16; 64], bit_width: usize, out: &mut [u64]) {
        for slot in out.iter_mut().take(bit_width) {
            *slot = 0;
        }
        for (bit, &v) in values.iter().enumerate() {
            let v = v as u64;
            let bit_pos = 1u64 << bit;
            for k in 0..bit_width {
                if (v >> k) & 1 != 0 {
                    out[k] |= bit_pos;
                }
            }
        }
    }

    #[inline]
    pub fn transpose_u32_64(values: &[u32; 64], bit_width: usize, out: &mut [u64]) {
        for slot in out.iter_mut().take(bit_width) {
            *slot = 0;
        }
        for (bit, &v) in values.iter().enumerate() {
            let v = v as u64;
            let bit_pos = 1u64 << bit;
            for k in 0..bit_width {
                if (v >> k) & 1 != 0 {
                    out[k] |= bit_pos;
                }
            }
        }
    }

    #[inline]
    pub fn bsi_gte_range(
        slices: &[&[u64]],
        low_bit: usize,
        threshold: u64,
        w_start: usize,
        out: &mut [u64],
    ) {
        let bw = slices.len();
        for (i, dst) in out.iter_mut().enumerate() {
            let w = w_start + i;
            let mut gt = 0u64;
            let mut eq = u64::MAX;
            for k in (low_bit..bw).rev() {
                let b = slices[k][w];
                if (threshold >> k) & 1 != 0 {
                    eq &= b;
                } else {
                    gt |= eq & b;
                    eq &= !b;
                }
            }
            *dst = gt | eq;
        }
    }

    #[inline]
    pub fn bsi_eq_range(slices: &[&[u64]], target: u64, w_start: usize, out: &mut [u64]) {
        let bw = slices.len();
        for (i, dst) in out.iter_mut().enumerate() {
            let w = w_start + i;
            let mut eq = u64::MAX;
            for k in (0..bw).rev() {
                let b = slices[k][w];
                if (target >> k) & 1 != 0 {
                    eq &= b;
                } else {
                    eq &= !b;
                }
            }
            *dst = eq;
        }
    }

    #[inline]
    pub fn bsi_between_range(
        slices: &[&[u64]],
        low: u64,
        high_plus_one: u64,
        w_start: usize,
        out: &mut [u64],
    ) {
        let bw = slices.len();
        let low_bit_lo = if low == 0 { bw } else { low.trailing_zeros() as usize };
        let low_bit_hi = high_plus_one.trailing_zeros() as usize;
        for (i, dst) in out.iter_mut().enumerate() {
            let w = w_start + i;
            let mut gt_lo = 0u64;
            let mut eq_lo = u64::MAX;
            let mut gt_hi = 0u64;
            let mut eq_hi = u64::MAX;
            for k in (low_bit_lo.min(low_bit_hi)..bw).rev() {
                let b = slices[k][w];
                if k >= low_bit_lo {
                    if (low >> k) & 1 != 0 {
                        eq_lo &= b;
                    } else {
                        gt_lo |= eq_lo & b;
                        eq_lo &= !b;
                    }
                }
                if k >= low_bit_hi {
                    if (high_plus_one >> k) & 1 != 0 {
                        eq_hi &= b;
                    } else {
                        gt_hi |= eq_hi & b;
                        eq_hi &= !b;
                    }
                }
            }
            let ge_lo = if low == 0 { u64::MAX } else { gt_lo | eq_lo };
            let ge_hi = gt_hi | eq_hi;
            *dst = ge_lo & !ge_hi;
        }
    }

    #[inline]
    pub fn bsi_sum_masked_range(
        slices: &[&[u64]],
        mask: &[u64],
        w_start: usize,
        w_end: usize,
    ) -> u64 {
        let bw = slices.len();
        let mut total = 0u64;
        for w in w_start..w_end {
            let m = mask[w];
            if m == 0 {
                continue;
            }
            for k in 0..bw {
                total += ((m & slices[k][w]).count_ones() as u64) << k;
            }
        }
        total
    }

    #[inline]
    pub fn masked_sum_u32_word(slice: &[u32], mut m: u64) -> u64 {
        let mut s = 0u64;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            s += slice[tz] as u64;
            m &= m - 1;
        }
        s
    }

    #[inline]
    pub fn masked_sum_u8_word(slice: &[u8], mut m: u64) -> u64 {
        let mut s = 0u64;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            s += slice[tz] as u64;
            m &= m - 1;
        }
        s
    }

    #[inline]
    pub fn q1_compute_block64(
        rf: &[u8; 64],
        ls: &[u8; 64],
        price: &[u32; 64],
        disc: &[u8; 64],
        tax: &[u8; 64],
        dp_out: &mut [u64; 64],
        ch_out: &mut [u64; 64],
        grp_out: &mut [u8; 64],
    ) {
        for i in 0..64 {
            let p = price[i] as u64;
            let d = disc[i] as u64;
            let t = tax[i] as u64;
            let dp = p * (100 - d);
            dp_out[i] = dp;
            ch_out[i] = dp * (100 + t);
            grp_out[i] = rf[i] * 2 + ls[i];
        }
    }
}

// ============================================================================
// aarch64 NEON Implementation
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod neon {
    use crate::query::CompareOp;
    use std::arch::aarch64::*;

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    /// Pack four 16-byte boolean masks (`0x00` or `0xFF` per lane) into one 64-bit mask.
    #[inline(always)]
    unsafe fn pack_64_u8_masks(
        m0: uint8x16_t,
        m1: uint8x16_t,
        m2: uint8x16_t,
        m3: uint8x16_t,
    ) -> u64 {
        let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
        let b0 = vandq_u8(m0, weights);
        let b1 = vandq_u8(m1, weights);
        let b2 = vandq_u8(m2, weights);
        let b3 = vandq_u8(m3, weights);
        let p0 = vpaddq_u8(b0, b1);
        let p1 = vpaddq_u8(b2, b3);
        let p2 = vpaddq_u8(p0, p1);
        let p3 = vpaddq_u8(p2, p2);
        vgetq_lane_u64(vreinterpretq_u64_u8(p3), 0)
    }

    #[inline(always)]
    unsafe fn hsum_u8x16(acc: uint8x16_t) -> u64 {
        let s16 = vpaddlq_u8(acc);
        let s32 = vpaddlq_u16(s16);
        let s64 = vpaddlq_u32(s32);
        vaddvq_u64(s64)
    }

    #[inline]
    pub unsafe fn popcount_words(words: &[u64]) -> u64 {
        let n = words.len();
        let ptr = words.as_ptr() as *const u8;
        let mut total = 0u64;
        let mut i = 0usize;

        // Process 2 u64 words (16 bytes) per step, accumulating up to 31 steps in uint8x16_t
        // (max per lane = 31 * 8 = 248 <= 255).
        while i + 2 <= n {
            let mut acc = vdupq_n_u8(0);
            let limit = (i + 62).min(n & !1);
            while i < limit {
                let v = vld1q_u8(ptr.add(i * 8));
                acc = vaddq_u8(acc, vcntq_u8(v));
                i += 2;
            }
            total += hsum_u8x16(acc);
        }
        while i < n {
            total += words[i].count_ones() as u64;
            i += 1;
        }
        total
    }

    #[inline]
    pub unsafe fn and_popcount_words(a: &[u64], b: &[u64]) -> u64 {
        let n = a.len();
        let pa = a.as_ptr() as *const u8;
        let pb = b.as_ptr() as *const u8;
        let mut total = 0u64;
        let mut i = 0usize;

        while i + 2 <= n {
            let mut acc = vdupq_n_u8(0);
            let limit = (i + 62).min(n & !1);
            while i < limit {
                let va = vld1q_u8(pa.add(i * 8));
                let vb = vld1q_u8(pb.add(i * 8));
                acc = vaddq_u8(acc, vcntq_u8(vandq_u8(va, vb)));
                i += 2;
            }
            total += hsum_u8x16(acc);
        }
        while i < n {
            total += (a[i] & b[i]).count_ones() as u64;
            i += 1;
        }
        total
    }

    #[inline]
    pub unsafe fn and_all_popcount_words(slices: &[&[u64]]) -> u64 {
        let n = slices[0].len();
        let mut total = 0u64;
        let mut i = 0usize;

        // Specialized 3-way fast path (very common: e.g. 3 predicates in AND).
        if slices.len() == 3 {
            let p0 = slices[0].as_ptr() as *const u8;
            let p1 = slices[1].as_ptr() as *const u8;
            let p2 = slices[2].as_ptr() as *const u8;
            while i + 2 <= n {
                let mut acc = vdupq_n_u8(0);
                let limit = (i + 62).min(n & !1);
                while i < limit {
                    let v = vandq_u8(
                        vandq_u8(vld1q_u8(p0.add(i * 8)), vld1q_u8(p1.add(i * 8))),
                        vld1q_u8(p2.add(i * 8)),
                    );
                    acc = vaddq_u8(acc, vcntq_u8(v));
                    i += 2;
                }
                total += hsum_u8x16(acc);
            }
            while i < n {
                total += (slices[0][i] & slices[1][i] & slices[2][i]).count_ones() as u64;
                i += 1;
            }
            return total;
        }

        while i + 2 <= n {
            let mut acc = vdupq_n_u8(0);
            let limit = (i + 62).min(n & !1);
            while i < limit {
                let mut v = vld1q_u8((slices[0].as_ptr() as *const u8).add(i * 8));
                for s in &slices[1..] {
                    v = vandq_u8(v, vld1q_u8((s.as_ptr() as *const u8).add(i * 8)));
                }
                acc = vaddq_u8(acc, vcntq_u8(v));
                i += 2;
            }
            total += hsum_u8x16(acc);
        }
        while i < n {
            let mut acc = slices[0][i];
            for s in &slices[1..] {
                acc &= s[i];
            }
            total += acc.count_ones() as u64;
            i += 1;
        }
        total
    }

    #[inline(always)]
    unsafe fn cmp_u8x16(v: uint8x16_t, op: CompareOp, target: uint8x16_t, hi: uint8x16_t) -> uint8x16_t {
        match op {
            CompareOp::Eq => vceqq_u8(v, target),
            CompareOp::Ne => vmvnq_u8(vceqq_u8(v, target)),
            CompareOp::Lt => vcltq_u8(v, target),
            CompareOp::LtEq => vcleq_u8(v, target),
            CompareOp::Gt => vcgtq_u8(v, target),
            CompareOp::GtEq => vcgeq_u8(v, target),
            CompareOp::Between => vandq_u8(vcgeq_u8(v, target), vcleq_u8(v, hi)),
        }
    }

    #[inline]
    pub unsafe fn eval_pred_u8_64(ptr: *const u8, op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        // Handle out-of-range targets cleanly before narrowing to u8.
        if value > u8::MAX as u64 {
            return match op {
                CompareOp::Ne | CompareOp::Lt | CompareOp::LtEq => u64::MAX,
                CompareOp::Eq | CompareOp::Gt | CompareOp::GtEq | CompareOp::Between => 0,
            };
        }
        let target = vdupq_n_u8(value as u8);
        let hi_val = high.unwrap_or(value).min(u8::MAX as u64) as u8;
        let hi = vdupq_n_u8(hi_val);
        let m0 = cmp_u8x16(vld1q_u8(ptr), op, target, hi);
        let m1 = cmp_u8x16(vld1q_u8(ptr.add(16)), op, target, hi);
        let m2 = cmp_u8x16(vld1q_u8(ptr.add(32)), op, target, hi);
        let m3 = cmp_u8x16(vld1q_u8(ptr.add(48)), op, target, hi);
        pack_64_u8_masks(m0, m1, m2, m3)
    }

    #[inline(always)]
    unsafe fn cmp_u16x8(v: uint16x8_t, op: CompareOp, target: uint16x8_t, hi: uint16x8_t) -> uint16x8_t {
        match op {
            CompareOp::Eq => vceqq_u16(v, target),
            CompareOp::Ne => vmvnq_u16(vceqq_u16(v, target)),
            CompareOp::Lt => vcltq_u16(v, target),
            CompareOp::LtEq => vcleq_u16(v, target),
            CompareOp::Gt => vcgtq_u16(v, target),
            CompareOp::GtEq => vcgeq_u16(v, target),
            CompareOp::Between => vandq_u16(vcgeq_u16(v, target), vcleq_u16(v, hi)),
        }
    }

    #[inline]
    pub unsafe fn eval_pred_u16_64(ptr: *const u16, op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        if value > u16::MAX as u64 {
            return match op {
                CompareOp::Ne | CompareOp::Lt | CompareOp::LtEq => u64::MAX,
                CompareOp::Eq | CompareOp::Gt | CompareOp::GtEq | CompareOp::Between => 0,
            };
        }
        let target = vdupq_n_u16(value as u16);
        let hi_val = high.unwrap_or(value).min(u16::MAX as u64) as u16;
        let hi = vdupq_n_u16(hi_val);

        let m0 = vcombine_u8(
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr), op, target, hi)),
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(8)), op, target, hi)),
        );
        let m1 = vcombine_u8(
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(16)), op, target, hi)),
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(24)), op, target, hi)),
        );
        let m2 = vcombine_u8(
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(32)), op, target, hi)),
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(40)), op, target, hi)),
        );
        let m3 = vcombine_u8(
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(48)), op, target, hi)),
            vmovn_u16(cmp_u16x8(vld1q_u16(ptr.add(56)), op, target, hi)),
        );
        pack_64_u8_masks(m0, m1, m2, m3)
    }

    #[inline(always)]
    unsafe fn cmp_u32x4(v: uint32x4_t, op: CompareOp, target: uint32x4_t, hi: uint32x4_t) -> uint32x4_t {
        match op {
            CompareOp::Eq => vceqq_u32(v, target),
            CompareOp::Ne => vmvnq_u32(vceqq_u32(v, target)),
            CompareOp::Lt => vcltq_u32(v, target),
            CompareOp::LtEq => vcleq_u32(v, target),
            CompareOp::Gt => vcgtq_u32(v, target),
            CompareOp::GtEq => vcgeq_u32(v, target),
            CompareOp::Between => vandq_u32(vcgeq_u32(v, target), vcleq_u32(v, hi)),
        }
    }

    #[inline(always)]
    unsafe fn cmp_u32x16_to_u8x16(
        ptr: *const u32,
        op: CompareOp,
        target: uint32x4_t,
        hi: uint32x4_t,
    ) -> uint8x16_t {
        let c0 = vmovn_u32(cmp_u32x4(vld1q_u32(ptr), op, target, hi));
        let c1 = vmovn_u32(cmp_u32x4(vld1q_u32(ptr.add(4)), op, target, hi));
        let c2 = vmovn_u32(cmp_u32x4(vld1q_u32(ptr.add(8)), op, target, hi));
        let c3 = vmovn_u32(cmp_u32x4(vld1q_u32(ptr.add(12)), op, target, hi));
        vcombine_u8(vmovn_u16(vcombine_u16(c0, c1)), vmovn_u16(vcombine_u16(c2, c3)))
    }

    #[inline]
    pub unsafe fn eval_pred_u32_64(ptr: *const u32, op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        if value > u32::MAX as u64 {
            return match op {
                CompareOp::Ne | CompareOp::Lt | CompareOp::LtEq => u64::MAX,
                CompareOp::Eq | CompareOp::Gt | CompareOp::GtEq | CompareOp::Between => 0,
            };
        }
        let target = vdupq_n_u32(value as u32);
        let hi_val = high.unwrap_or(value).min(u32::MAX as u64) as u32;
        let hi = vdupq_n_u32(hi_val);

        let m0 = cmp_u32x16_to_u8x16(ptr, op, target, hi);
        let m1 = cmp_u32x16_to_u8x16(ptr.add(16), op, target, hi);
        let m2 = cmp_u32x16_to_u8x16(ptr.add(32), op, target, hi);
        let m3 = cmp_u32x16_to_u8x16(ptr.add(48), op, target, hi);
        pack_64_u8_masks(m0, m1, m2, m3)
    }

    #[inline(always)]
    unsafe fn extract_byte_planes(
        v0: uint8x16_t,
        v1: uint8x16_t,
        v2: uint8x16_t,
        v3: uint8x16_t,
        count: usize,
        out: &mut [u64],
    ) {
        for k in 0..count {
            let bit = vdupq_n_u8(1u8 << k);
            let m0 = vtstq_u8(v0, bit);
            let m1 = vtstq_u8(v1, bit);
            let m2 = vtstq_u8(v2, bit);
            let m3 = vtstq_u8(v3, bit);
            out[k] = pack_64_u8_masks(m0, m1, m2, m3);
        }
    }

    #[inline]
    pub unsafe fn transpose_u8_64(ptr: *const u8, bit_width: usize, out: &mut [u64]) {
        let v0 = vld1q_u8(ptr);
        let v1 = vld1q_u8(ptr.add(16));
        let v2 = vld1q_u8(ptr.add(32));
        let v3 = vld1q_u8(ptr.add(48));
        extract_byte_planes(v0, v1, v2, v3, bit_width, out);
    }

    #[inline]
    pub unsafe fn transpose_u16_64(ptr: *const u16, bit_width: usize, out: &mut [u64]) {
        // De-interleave low/high bytes of 64 u16s via 4 x vld2q_u8.
        let bptr = ptr as *const u8;
        let d0 = vld2q_u8(bptr);
        let d1 = vld2q_u8(bptr.add(32));
        let d2 = vld2q_u8(bptr.add(64));
        let d3 = vld2q_u8(bptr.add(96));

        let lo_bits = bit_width.min(8);
        extract_byte_planes(d0.0, d1.0, d2.0, d3.0, lo_bits, &mut out[..lo_bits]);
        if bit_width > 8 {
            let hi_bits = bit_width - 8;
            extract_byte_planes(d0.1, d1.1, d2.1, d3.1, hi_bits, &mut out[8..8 + hi_bits]);
        }
    }

    #[inline]
    pub unsafe fn transpose_u32_64(ptr: *const u32, bit_width: usize, out: &mut [u64]) {
        // De-interleave all 4 byte lanes of 64 u32s via 4 x vld4q_u8.
        let bptr = ptr as *const u8;
        let d0 = vld4q_u8(bptr);
        let d1 = vld4q_u8(bptr.add(64));
        let d2 = vld4q_u8(bptr.add(128));
        let d3 = vld4q_u8(bptr.add(192));

        let b0 = bit_width.min(8);
        extract_byte_planes(d0.0, d1.0, d2.0, d3.0, b0, &mut out[..b0]);
        if bit_width > 8 {
            let b1 = (bit_width - 8).min(8);
            extract_byte_planes(d0.1, d1.1, d2.1, d3.1, b1, &mut out[8..8 + b1]);
        }
        if bit_width > 16 {
            let b2 = (bit_width - 16).min(8);
            extract_byte_planes(d0.2, d1.2, d2.2, d3.2, b2, &mut out[16..16 + b2]);
        }
        if bit_width > 24 {
            let b3 = (bit_width - 24).min(8);
            extract_byte_planes(d0.3, d1.3, d2.3, d3.3, b3, &mut out[24..24 + b3]);
        }
    }

    #[inline]
    pub unsafe fn bsi_gte_range(
        slices: &[&[u64]],
        low_bit: usize,
        threshold: u64,
        w_start: usize,
        out: &mut [u64],
    ) {
        let bw = slices.len();
        let len = out.len();
        let mut i = 0usize;
        let ones = vdupq_n_u64(u64::MAX);
        let zeros = vdupq_n_u64(0);

        while i + 2 <= len {
            let w = w_start + i;
            let mut gt = zeros;
            let mut eq = ones;
            for k in (low_bit..bw).rev() {
                let b = vld1q_u64(slices[k].as_ptr().add(w));
                if (threshold >> k) & 1 != 0 {
                    eq = vandq_u64(eq, b);
                } else {
                    gt = vorrq_u64(gt, vandq_u64(eq, b));
                    eq = vbicq_u64(eq, b);
                }
            }
            vst1q_u64(out.as_mut_ptr().add(i), vorrq_u64(gt, eq));
            i += 2;
        }
        if i < len {
            super::scalar::bsi_gte_range(slices, low_bit, threshold, w_start + i, &mut out[i..]);
        }
    }

    #[inline]
    pub unsafe fn bsi_eq_range(slices: &[&[u64]], target: u64, w_start: usize, out: &mut [u64]) {
        let bw = slices.len();
        let len = out.len();
        let mut i = 0usize;
        let ones = vdupq_n_u64(u64::MAX);

        while i + 2 <= len {
            let w = w_start + i;
            let mut eq = ones;
            for k in (0..bw).rev() {
                let b = vld1q_u64(slices[k].as_ptr().add(w));
                if (target >> k) & 1 != 0 {
                    eq = vandq_u64(eq, b);
                } else {
                    eq = vbicq_u64(eq, b);
                }
            }
            vst1q_u64(out.as_mut_ptr().add(i), eq);
            i += 2;
        }
        if i < len {
            super::scalar::bsi_eq_range(slices, target, w_start + i, &mut out[i..]);
        }
    }

    #[inline]
    pub unsafe fn bsi_between_range(
        slices: &[&[u64]],
        low: u64,
        high_plus_one: u64,
        w_start: usize,
        out: &mut [u64],
    ) {
        let bw = slices.len();
        let low_bit_lo = if low == 0 { bw } else { low.trailing_zeros() as usize };
        let low_bit_hi = high_plus_one.trailing_zeros() as usize;
        let min_bit = low_bit_lo.min(low_bit_hi);
        let len = out.len();
        let mut i = 0usize;
        let ones = vdupq_n_u64(u64::MAX);
        let zeros = vdupq_n_u64(0);

        while i + 2 <= len {
            let w = w_start + i;
            let mut gt_lo = zeros;
            let mut eq_lo = ones;
            let mut gt_hi = zeros;
            let mut eq_hi = ones;
            for k in (min_bit..bw).rev() {
                let b = vld1q_u64(slices[k].as_ptr().add(w));
                if k >= low_bit_lo {
                    if (low >> k) & 1 != 0 {
                        eq_lo = vandq_u64(eq_lo, b);
                    } else {
                        gt_lo = vorrq_u64(gt_lo, vandq_u64(eq_lo, b));
                        eq_lo = vbicq_u64(eq_lo, b);
                    }
                }
                if k >= low_bit_hi {
                    if (high_plus_one >> k) & 1 != 0 {
                        eq_hi = vandq_u64(eq_hi, b);
                    } else {
                        gt_hi = vorrq_u64(gt_hi, vandq_u64(eq_hi, b));
                        eq_hi = vbicq_u64(eq_hi, b);
                    }
                }
            }
            let ge_lo = if low == 0 { ones } else { vorrq_u64(gt_lo, eq_lo) };
            let ge_hi = vorrq_u64(gt_hi, eq_hi);
            vst1q_u64(out.as_mut_ptr().add(i), vbicq_u64(ge_lo, ge_hi));
            i += 2;
        }
        if i < len {
            super::scalar::bsi_between_range(
                slices,
                low,
                high_plus_one,
                w_start + i,
                &mut out[i..],
            );
        }
    }

    #[inline]
    pub unsafe fn bsi_sum_masked_range(
        slices: &[&[u64]],
        mask: &[u64],
        w_start: usize,
        w_end: usize,
    ) -> u64 {
        let bw = slices.len();
        let mut total = 0u64;
        let mut w = w_start;

        // Tile 62 words (31 NEON 128-bit pairs) at a time so each bit-plane's `vcntq_u8`
        // accumulates without u8 overflow (31 * 8 = 248 <= 255) and we only reduce once per tile!
        while w + 2 <= w_end {
            let tile_end = (w + 62).min(w_end & !1);
            // Quick check if entire tile has any non-zero mask words.
            let mut any = 0u64;
            for mw in &mask[w..tile_end] {
                any |= *mw;
            }
            if any == 0 {
                w = tile_end;
                continue;
            }
            let m_ptr = mask.as_ptr() as *const u8;
            for k in 0..bw {
                let s_ptr = slices[k].as_ptr() as *const u8;
                let mut acc = vdupq_n_u8(0);
                let mut i = w;
                while i < tile_end {
                    let vm = vld1q_u8(m_ptr.add(i * 8));
                    let vs = vld1q_u8(s_ptr.add(i * 8));
                    acc = vaddq_u8(acc, vcntq_u8(vandq_u8(vm, vs)));
                    i += 2;
                }
                total += hsum_u8x16(acc) << k;
            }
            w = tile_end;
        }
        if w < w_end {
            total += super::scalar::bsi_sum_masked_range(slices, mask, w, w_end);
        }
        total
    }

    #[inline]
    pub unsafe fn sum_u32_64(ptr: *const u32) -> u64 {
        let mut acc0 = vdupq_n_u64(0);
        let mut acc1 = vdupq_n_u64(0);
        let mut i = 0usize;
        while i < 64 {
            let v0 = vld1q_u32(ptr.add(i));
            let v1 = vld1q_u32(ptr.add(i + 4));
            acc0 = vpadalq_u32(acc0, v0);
            acc1 = vpadalq_u32(acc1, v1);
            i += 8;
        }
        vaddvq_u64(vaddq_u64(acc0, acc1))
    }

    #[inline]
    pub unsafe fn masked_sum_u32_64(ptr: *const u32, mut mask: u64) -> u64 {
        const LANE_BITS: [u32; 4] = [1, 2, 4, 8];
        let bits = vld1q_u32(LANE_BITS.as_ptr());
        let mut acc0 = vdupq_n_u64(0);
        let mut acc1 = vdupq_n_u64(0);
        let mut i = 0usize;
        while i < 64 {
            let m0 = vtstq_u32(vdupq_n_u32((mask & 0xF) as u32), bits);
            let m1 = vtstq_u32(vdupq_n_u32(((mask >> 4) & 0xF) as u32), bits);
            let v0 = vandq_u32(vld1q_u32(ptr.add(i)), m0);
            let v1 = vandq_u32(vld1q_u32(ptr.add(i + 4)), m1);
            acc0 = vpadalq_u32(acc0, v0);
            acc1 = vpadalq_u32(acc1, v1);
            mask >>= 8;
            i += 8;
        }
        vaddvq_u64(vaddq_u64(acc0, acc1))
    }

    #[inline]
    pub unsafe fn sum_u8_64(ptr: *const u8) -> u64 {
        let v0 = vld1q_u8(ptr);
        let v1 = vld1q_u8(ptr.add(16));
        let v2 = vld1q_u8(ptr.add(32));
        let v3 = vld1q_u8(ptr.add(48));
        let s16 = vaddq_u16(
            vaddq_u16(vpaddlq_u8(v0), vpaddlq_u8(v1)),
            vaddq_u16(vpaddlq_u8(v2), vpaddlq_u8(v3)),
        );
        vaddvq_u16(s16) as u64
    }
}

// ============================================================================
// x86_64 POPCNT + AVX2 Implementations
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod x86_popcnt {
    #[target_feature(enable = "popcnt")]
    pub unsafe fn popcount_words(words: &[u64]) -> u64 {
        words.iter().map(|&w| w.count_ones() as u64).sum()
    }

    #[target_feature(enable = "popcnt")]
    pub unsafe fn and_popcount_words(a: &[u64], b: &[u64]) -> u64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x & y).count_ones() as u64)
            .sum()
    }

    #[target_feature(enable = "popcnt")]
    pub unsafe fn and_all_popcount_words(slices: &[&[u64]]) -> u64 {
        let n = slices[0].len();
        let mut total = 0u64;
        for w in 0..n {
            let mut acc = slices[0][w];
            for s in &slices[1..] {
                acc &= s[w];
            }
            total += acc.count_ones() as u64;
        }
        total
    }

    #[target_feature(enable = "popcnt")]
    pub unsafe fn bsi_sum_masked_range(
        slices: &[&[u64]],
        mask: &[u64],
        w_start: usize,
        w_end: usize,
    ) -> u64 {
        let bw = slices.len();
        let mut total = 0u64;
        for w in w_start..w_end {
            let m = mask[w];
            if m == 0 {
                continue;
            }
            for k in 0..bw {
                total += ((m & slices[k][w]).count_ones() as u64) << k;
            }
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx2 {
    use crate::query::CompareOp;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn popcnt256_vpshufb(v: __m256i) -> __m256i {
        let lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0f);
        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, lo),
            _mm256_shuffle_epi8(lookup, hi),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_sad_u64(acc_bytes: __m256i) -> u64 {
        let sad = _mm256_sad_epu8(acc_bytes, _mm256_setzero_si256());
        let mut tmp = [0u64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, sad);
        tmp[0] + tmp[1] + tmp[2] + tmp[3]
    }

    #[target_feature(enable = "avx2", enable = "popcnt")]
    pub unsafe fn popcount_words(words: &[u64]) -> u64 {
        let n = words.len();
        let ptr = words.as_ptr() as *const __m256i;
        let mut total = 0u64;
        let mut i = 0usize;
        while i + 4 <= n {
            let mut acc = _mm256_setzero_si256();
            let limit = (i + 124).min(n & !3);
            while i < limit {
                let v = _mm256_loadu_si256(ptr.add(i / 4));
                acc = _mm256_add_epi8(acc, popcnt256_vpshufb(v));
                i += 4;
            }
            total += hsum_sad_u64(acc);
        }
        while i < n {
            total += words[i].count_ones() as u64;
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2", enable = "popcnt")]
    pub unsafe fn and_popcount_words(a: &[u64], b: &[u64]) -> u64 {
        let n = a.len();
        let pa = a.as_ptr() as *const __m256i;
        let pb = b.as_ptr() as *const __m256i;
        let mut total = 0u64;
        let mut i = 0usize;
        while i + 4 <= n {
            let mut acc = _mm256_setzero_si256();
            let limit = (i + 124).min(n & !3);
            while i < limit {
                let va = _mm256_loadu_si256(pa.add(i / 4));
                let vb = _mm256_loadu_si256(pb.add(i / 4));
                acc = _mm256_add_epi8(acc, popcnt256_vpshufb(_mm256_and_si256(va, vb)));
                i += 4;
            }
            total += hsum_sad_u64(acc);
        }
        while i < n {
            total += (a[i] & b[i]).count_ones() as u64;
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2", enable = "popcnt")]
    pub unsafe fn and_all_popcount_words(slices: &[&[u64]]) -> u64 {
        let n = slices[0].len();
        let mut total = 0u64;
        let mut i = 0usize;
        while i + 4 <= n {
            let mut acc = _mm256_setzero_si256();
            let limit = (i + 124).min(n & !3);
            while i < limit {
                let mut v = _mm256_loadu_si256((slices[0].as_ptr() as *const __m256i).add(i / 4));
                for s in &slices[1..] {
                    let rhs = _mm256_loadu_si256((s.as_ptr() as *const __m256i).add(i / 4));
                    v = _mm256_and_si256(v, rhs);
                }
                acc = _mm256_add_epi8(acc, popcnt256_vpshufb(v));
                i += 4;
            }
            total += hsum_sad_u64(acc);
        }
        while i < n {
            let mut acc = slices[0][i];
            for s in &slices[1..] {
                acc &= s[i];
            }
            total += acc.count_ones() as u64;
            i += 1;
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_u8x32(v: __m256i, op: CompareOp, target: __m256i, hi: __m256i) -> __m256i {
        let bias = _mm256_set1_epi8(-128i8);
        let ones = _mm256_set1_epi8(-1i8);
        let vs = _mm256_xor_si256(v, bias);
        let ts = _mm256_xor_si256(target, bias);
        match op {
            CompareOp::Eq => _mm256_cmpeq_epi8(v, target),
            CompareOp::Ne => _mm256_xor_si256(_mm256_cmpeq_epi8(v, target), ones),
            CompareOp::Gt => _mm256_cmpgt_epi8(vs, ts),
            CompareOp::Lt => _mm256_cmpgt_epi8(ts, vs),
            CompareOp::GtEq => _mm256_xor_si256(_mm256_cmpgt_epi8(ts, vs), ones),
            CompareOp::LtEq => _mm256_xor_si256(_mm256_cmpgt_epi8(vs, ts), ones),
            CompareOp::Between => {
                let hs = _mm256_xor_si256(hi, bias);
                let ge = _mm256_xor_si256(_mm256_cmpgt_epi8(ts, vs), ones);
                let le = _mm256_xor_si256(_mm256_cmpgt_epi8(vs, hs), ones);
                _mm256_and_si256(ge, le)
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_pred_u8_64(ptr: *const u8, op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        if value > u8::MAX as u64 {
            return match op {
                CompareOp::Ne | CompareOp::Lt | CompareOp::LtEq => u64::MAX,
                CompareOp::Eq | CompareOp::Gt | CompareOp::GtEq | CompareOp::Between => 0,
            };
        }
        let target = _mm256_set1_epi8(value as i8);
        let hi = _mm256_set1_epi8(high.unwrap_or(value).min(u8::MAX as u64) as i8);
        let c0 = cmp_u8x32(_mm256_loadu_si256(ptr as *const __m256i), op, target, hi);
        let c1 = cmp_u8x32(_mm256_loadu_si256(ptr.add(32) as *const __m256i), op, target, hi);
        let lo = _mm256_movemask_epi8(c0) as u32 as u64;
        let hi_m = _mm256_movemask_epi8(c1) as u32 as u64;
        lo | (hi_m << 32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_u16x16(v: __m256i, op: CompareOp, target: __m256i, hi: __m256i) -> __m256i {
        let bias = _mm256_set1_epi16(i16::MIN);
        let ones = _mm256_set1_epi16(-1i16);
        let vs = _mm256_xor_si256(v, bias);
        let ts = _mm256_xor_si256(target, bias);
        match op {
            CompareOp::Eq => _mm256_cmpeq_epi16(v, target),
            CompareOp::Ne => _mm256_xor_si256(_mm256_cmpeq_epi16(v, target), ones),
            CompareOp::Gt => _mm256_cmpgt_epi16(vs, ts),
            CompareOp::Lt => _mm256_cmpgt_epi16(ts, vs),
            CompareOp::GtEq => _mm256_xor_si256(_mm256_cmpgt_epi16(ts, vs), ones),
            CompareOp::LtEq => _mm256_xor_si256(_mm256_cmpgt_epi16(vs, ts), ones),
            CompareOp::Between => {
                let hs = _mm256_xor_si256(hi, bias);
                let ge = _mm256_xor_si256(_mm256_cmpgt_epi16(ts, vs), ones);
                let le = _mm256_xor_si256(_mm256_cmpgt_epi16(vs, hs), ones);
                _mm256_and_si256(ge, le)
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_pred_u16_64(ptr: *const u16, op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        if value > u16::MAX as u64 {
            return match op {
                CompareOp::Ne | CompareOp::Lt | CompareOp::LtEq => u64::MAX,
                CompareOp::Eq | CompareOp::Gt | CompareOp::GtEq | CompareOp::Between => 0,
            };
        }
        let target = _mm256_set1_epi16(value as i16);
        let hi = _mm256_set1_epi16(high.unwrap_or(value).min(u16::MAX as u64) as i16);
        let c0 = cmp_u16x16(_mm256_loadu_si256(ptr as *const __m256i), op, target, hi);
        let c1 = cmp_u16x16(_mm256_loadu_si256(ptr.add(16) as *const __m256i), op, target, hi);
        let c2 = cmp_u16x16(_mm256_loadu_si256(ptr.add(32) as *const __m256i), op, target, hi);
        let c3 = cmp_u16x16(_mm256_loadu_si256(ptr.add(48) as *const __m256i), op, target, hi);
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c0, c1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c2, c3));
        let lo = _mm256_movemask_epi8(p01) as u32 as u64;
        let hi_m = _mm256_movemask_epi8(p23) as u32 as u64;
        lo | (hi_m << 32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_u32x8(v: __m256i, op: CompareOp, target: __m256i, hi: __m256i) -> __m256i {
        let bias = _mm256_set1_epi32(i32::MIN);
        let ones = _mm256_set1_epi32(-1i32);
        let vs = _mm256_xor_si256(v, bias);
        let ts = _mm256_xor_si256(target, bias);
        match op {
            CompareOp::Eq => _mm256_cmpeq_epi32(v, target),
            CompareOp::Ne => _mm256_xor_si256(_mm256_cmpeq_epi32(v, target), ones),
            CompareOp::Gt => _mm256_cmpgt_epi32(vs, ts),
            CompareOp::Lt => _mm256_cmpgt_epi32(ts, vs),
            CompareOp::GtEq => _mm256_xor_si256(_mm256_cmpgt_epi32(ts, vs), ones),
            CompareOp::LtEq => _mm256_xor_si256(_mm256_cmpgt_epi32(vs, ts), ones),
            CompareOp::Between => {
                let hs = _mm256_xor_si256(hi, bias);
                let ge = _mm256_xor_si256(_mm256_cmpgt_epi32(ts, vs), ones);
                let le = _mm256_xor_si256(_mm256_cmpgt_epi32(vs, hs), ones);
                _mm256_and_si256(ge, le)
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_pred_u32_64(ptr: *const u32, op: CompareOp, value: u64, high: Option<u64>) -> u64 {
        if value > u32::MAX as u64 {
            return match op {
                CompareOp::Ne | CompareOp::Lt | CompareOp::LtEq => u64::MAX,
                CompareOp::Eq | CompareOp::Gt | CompareOp::GtEq | CompareOp::Between => 0,
            };
        }
        let target = _mm256_set1_epi32(value as i32);
        let hi = _mm256_set1_epi32(high.unwrap_or(value).min(u32::MAX as u64) as i32);
        let mut mask = 0u64;
        for chunk in 0..8 {
            let v = _mm256_loadu_si256(ptr.add(chunk * 8) as *const __m256i);
            let c = cmp_u32x8(v, op, target, hi);
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(c)) as u32 as u64;
            mask |= m << (chunk * 8);
        }
        mask
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn transpose_u8_64(ptr: *const u8, bit_width: usize, out: &mut [u64]) {
        let mut v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let mut v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        // Shift MSB into bit 7 and extract with movemask_epi8.
        let lead_shift = 8 - bit_width;
        for _ in 0..lead_shift {
            v0 = _mm256_add_epi8(v0, v0);
            v1 = _mm256_add_epi8(v1, v1);
        }
        for k in (0..bit_width).rev() {
            let lo = _mm256_movemask_epi8(v0) as u32 as u64;
            let hi = _mm256_movemask_epi8(v1) as u32 as u64;
            out[k] = lo | (hi << 32);
            v0 = _mm256_add_epi8(v0, v0);
            v1 = _mm256_add_epi8(v1, v1);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn transpose_u16_64(ptr: *const u16, bit_width: usize, out: &mut [u64]) {
        // De-interleave low/high bytes into two 64-byte stack buffers, then reuse u8 transpose.
        let mut lo_bytes = [0u8; 64];
        let mut hi_bytes = [0u8; 64];
        for i in 0..64 {
            let v = *ptr.add(i);
            lo_bytes[i] = v as u8;
            hi_bytes[i] = (v >> 8) as u8;
        }
        let b0 = bit_width.min(8);
        transpose_u8_64(lo_bytes.as_ptr(), b0, &mut out[..b0]);
        if bit_width > 8 {
            let b1 = bit_width - 8;
            transpose_u8_64(hi_bytes.as_ptr(), b1, &mut out[8..8 + b1]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn transpose_u32_64(ptr: *const u32, bit_width: usize, out: &mut [u64]) {
        let mut b0_buf = [0u8; 64];
        let mut b1_buf = [0u8; 64];
        let mut b2_buf = [0u8; 64];
        let mut b3_buf = [0u8; 64];
        for i in 0..64 {
            let v = *ptr.add(i);
            b0_buf[i] = v as u8;
            b1_buf[i] = (v >> 8) as u8;
            b2_buf[i] = (v >> 16) as u8;
            b3_buf[i] = (v >> 24) as u8;
        }
        let n0 = bit_width.min(8);
        transpose_u8_64(b0_buf.as_ptr(), n0, &mut out[..n0]);
        if bit_width > 8 {
            let n1 = (bit_width - 8).min(8);
            transpose_u8_64(b1_buf.as_ptr(), n1, &mut out[8..8 + n1]);
        }
        if bit_width > 16 {
            let n2 = (bit_width - 16).min(8);
            transpose_u8_64(b2_buf.as_ptr(), n2, &mut out[16..16 + n2]);
        }
        if bit_width > 24 {
            let n3 = (bit_width - 24).min(8);
            transpose_u8_64(b3_buf.as_ptr(), n3, &mut out[24..24 + n3]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bsi_gte_range(
        slices: &[&[u64]],
        low_bit: usize,
        threshold: u64,
        w_start: usize,
        out: &mut [u64],
    ) {
        let bw = slices.len();
        let len = out.len();
        let mut i = 0usize;
        let ones = _mm256_set1_epi64x(-1);
        let zeros = _mm256_setzero_si256();
        while i + 4 <= len {
            let w = w_start + i;
            let mut gt = zeros;
            let mut eq = ones;
            for k in (low_bit..bw).rev() {
                let b = _mm256_loadu_si256(slices[k].as_ptr().add(w) as *const __m256i);
                if (threshold >> k) & 1 != 0 {
                    eq = _mm256_and_si256(eq, b);
                } else {
                    gt = _mm256_or_si256(gt, _mm256_and_si256(eq, b));
                    eq = _mm256_andnot_si256(b, eq);
                }
            }
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, _mm256_or_si256(gt, eq));
            i += 4;
        }
        if i < len {
            super::scalar::bsi_gte_range(slices, low_bit, threshold, w_start + i, &mut out[i..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bsi_eq_range(slices: &[&[u64]], target: u64, w_start: usize, out: &mut [u64]) {
        let bw = slices.len();
        let len = out.len();
        let mut i = 0usize;
        let ones = _mm256_set1_epi64x(-1);
        while i + 4 <= len {
            let w = w_start + i;
            let mut eq = ones;
            for k in (0..bw).rev() {
                let b = _mm256_loadu_si256(slices[k].as_ptr().add(w) as *const __m256i);
                if (target >> k) & 1 != 0 {
                    eq = _mm256_and_si256(eq, b);
                } else {
                    eq = _mm256_andnot_si256(b, eq);
                }
            }
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, eq);
            i += 4;
        }
        if i < len {
            super::scalar::bsi_eq_range(slices, target, w_start + i, &mut out[i..]);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bsi_between_range(
        slices: &[&[u64]],
        low: u64,
        high_plus_one: u64,
        w_start: usize,
        out: &mut [u64],
    ) {
        let bw = slices.len();
        let low_bit_lo = if low == 0 { bw } else { low.trailing_zeros() as usize };
        let low_bit_hi = high_plus_one.trailing_zeros() as usize;
        let min_bit = low_bit_lo.min(low_bit_hi);
        let len = out.len();
        let mut i = 0usize;
        let ones = _mm256_set1_epi64x(-1);
        let zeros = _mm256_setzero_si256();
        while i + 4 <= len {
            let w = w_start + i;
            let mut gt_lo = zeros;
            let mut eq_lo = ones;
            let mut gt_hi = zeros;
            let mut eq_hi = ones;
            for k in (min_bit..bw).rev() {
                let b = _mm256_loadu_si256(slices[k].as_ptr().add(w) as *const __m256i);
                if k >= low_bit_lo {
                    if (low >> k) & 1 != 0 {
                        eq_lo = _mm256_and_si256(eq_lo, b);
                    } else {
                        gt_lo = _mm256_or_si256(gt_lo, _mm256_and_si256(eq_lo, b));
                        eq_lo = _mm256_andnot_si256(b, eq_lo);
                    }
                }
                if k >= low_bit_hi {
                    if (high_plus_one >> k) & 1 != 0 {
                        eq_hi = _mm256_and_si256(eq_hi, b);
                    } else {
                        gt_hi = _mm256_or_si256(gt_hi, _mm256_and_si256(eq_hi, b));
                        eq_hi = _mm256_andnot_si256(b, eq_hi);
                    }
                }
            }
            let ge_lo = if low == 0 { ones } else { _mm256_or_si256(gt_lo, eq_lo) };
            let ge_hi = _mm256_or_si256(gt_hi, eq_hi);
            _mm256_storeu_si256(
                out.as_mut_ptr().add(i) as *mut __m256i,
                _mm256_andnot_si256(ge_hi, ge_lo),
            );
            i += 4;
        }
        if i < len {
            super::scalar::bsi_between_range(
                slices,
                low,
                high_plus_one,
                w_start + i,
                &mut out[i..],
            );
        }
    }

    #[target_feature(enable = "avx2", enable = "popcnt")]
    pub unsafe fn bsi_sum_masked_range(
        slices: &[&[u64]],
        mask: &[u64],
        w_start: usize,
        w_end: usize,
    ) -> u64 {
        let bw = slices.len();
        let mut total = 0u64;
        let mut w = w_start;
        while w + 4 <= w_end {
            let tile_end = (w + 124).min(w_end & !3);
            let mut any = 0u64;
            for mw in &mask[w..tile_end] {
                any |= *mw;
            }
            if any == 0 {
                w = tile_end;
                continue;
            }
            for k in 0..bw {
                let mut acc = _mm256_setzero_si256();
                let mut i = w;
                while i < tile_end {
                    let vm = _mm256_loadu_si256(mask.as_ptr().add(i) as *const __m256i);
                    let vs = _mm256_loadu_si256(slices[k].as_ptr().add(i) as *const __m256i);
                    acc = _mm256_add_epi8(acc, popcnt256_vpshufb(_mm256_and_si256(vm, vs)));
                    i += 4;
                }
                total += hsum_sad_u64(acc) << k;
            }
            w = tile_end;
        }
        if w < w_end {
            total += super::x86_popcnt::bsi_sum_masked_range(slices, mask, w, w_end);
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sum_u32_64(ptr: *const u32) -> u64 {
        let zero = _mm256_setzero_si256();
        let mut acc = zero;
        let mut i = 0usize;
        while i < 64 {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let lo = _mm256_unpacklo_epi32(v, zero);
            let hi = _mm256_unpackhi_epi32(v, zero);
            acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi));
            i += 8;
        }
        let mut tmp = [0u64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        tmp[0] + tmp[1] + tmp[2] + tmp[3]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn masked_sum_u32_64(ptr: *const u32, mut mask: u64) -> u64 {
        let zero = _mm256_setzero_si256();
        let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let mut acc = zero;
        let mut i = 0usize;
        while i < 64 {
            let m_byte = _mm256_set1_epi32((mask & 0xFF) as i32);
            let lane_mask = _mm256_cmpeq_epi32(_mm256_and_si256(m_byte, bit_mask), bit_mask);
            let v = _mm256_and_si256(_mm256_loadu_si256(ptr.add(i) as *const __m256i), lane_mask);
            let lo = _mm256_unpacklo_epi32(v, zero);
            let hi = _mm256_unpackhi_epi32(v, zero);
            acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi));
            mask >>= 8;
            i += 8;
        }
        let mut tmp = [0u64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        tmp[0] + tmp[1] + tmp[2] + tmp[3]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sum_u8_64(ptr: *const u8) -> u64 {
        let zero = _mm256_setzero_si256();
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        let s = _mm256_add_epi64(_mm256_sad_epu8(v0, zero), _mm256_sad_epu8(v1, zero));
        let mut tmp = [0u64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, s);
        tmp[0] + tmp[1] + tmp[2] + tmp[3]
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn q1_compute_block64(
        rf: &[u8; 64],
        ls: &[u8; 64],
        price: &[u32; 64],
        disc: &[u8; 64],
        tax: &[u8; 64],
        dp_out: &mut [u64; 64],
        ch_out: &mut [u64; 64],
        grp_out: &mut [u8; 64],
    ) {
        for i in 0..64 {
            let p = price[i] as u64;
            let d = disc[i] as u64;
            let t = tax[i] as u64;
            let dp = p * (100 - d);
            dp_out[i] = dp;
            ch_out[i] = dp * (100 + t);
            grp_out[i] = rf[i] * 2 + ls[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_matches_scalar_preds_and_boundaries() {
        let ops = [
            CompareOp::Eq,
            CompareOp::Ne,
            CompareOp::Lt,
            CompareOp::LtEq,
            CompareOp::Gt,
            CompareOp::GtEq,
            CompareOp::Between,
        ];

        let u8_vals: [u8; 64] = std::array::from_fn(|i| match i {
            0 => 0,
            1 => 127,
            2 => 128,
            3 => 255,
            _ => ((i * 37 + 11) % 256) as u8,
        });
        for op in ops {
            for &(v, h) in &[
                (0u64, Some(0)),
                (127, Some(128)),
                (128, Some(255)),
                (255, Some(255)),
                (300, Some(400)),
            ] {
                assert_eq!(
                    eval_pred_u8_64(&u8_vals, op, v, h),
                    scalar::eval_pred_u8(&u8_vals, op, v, h),
                    "u8 mismatch op={op:?} v={v} h={h:?}"
                );
            }
        }

        let u16_vals: [u16; 64] = std::array::from_fn(|i| match i {
            0 => 0,
            1 => 32767,
            2 => 32768,
            3 => 65535,
            _ => ((i * 4099 + 13) % 65536) as u16,
        });
        for op in ops {
            for &(v, h) in &[
                (0u64, Some(100)),
                (32767, Some(32768)),
                (65535, Some(65535)),
                (70000, Some(80000)),
            ] {
                assert_eq!(
                    eval_pred_u16_64(&u16_vals, op, v, h),
                    scalar::eval_pred_u16(&u16_vals, op, v, h),
                    "u16 mismatch op={op:?} v={v} h={h:?}"
                );
            }
        }

        let u32_vals: [u32; 64] = std::array::from_fn(|i| match i {
            0 => 0,
            1 => i32::MAX as u32,
            2 => (i32::MAX as u32) + 1,
            3 => u32::MAX,
            _ => (i as u32).wrapping_mul(2654435761),
        });
        for op in ops {
            for &(v, h) in &[
                (0u64, Some(1000)),
                (i32::MAX as u64, Some((i32::MAX as u64) + 1)),
                (u32::MAX as u64, Some(u32::MAX as u64)),
                ((u32::MAX as u64) + 10, Some((u32::MAX as u64) + 20)),
            ] {
                assert_eq!(
                    eval_pred_u32_64(&u32_vals, op, v, h),
                    scalar::eval_pred_u32(&u32_vals, op, v, h),
                    "u32 mismatch op={op:?} v={v} h={h:?}"
                );
            }
        }
    }

    #[test]
    fn simd_matches_scalar_transposes_and_sums() {
        let u8_vals: [u8; 64] = std::array::from_fn(|i| ((i * 73 + 19) % 256) as u8);
        let mut s_out = [0u64; 8];
        let mut v_out = [0u64; 8];
        scalar::transpose_u8_64(&u8_vals, 8, &mut s_out);
        transpose_u8_64(&u8_vals, 8, &mut v_out);
        assert_eq!(v_out, s_out);

        let u16_vals: [u16; 64] = std::array::from_fn(|i| ((i * 1237 + 91) % 65536) as u16);
        let mut s16 = [0u64; 16];
        let mut v16 = [0u64; 16];
        scalar::transpose_u16_64(&u16_vals, 13, &mut s16);
        transpose_u16_64(&u16_vals, 13, &mut v16);
        assert_eq!(&v16[..13], &s16[..13]);

        let u32_vals: [u32; 64] = std::array::from_fn(|i| (i as u32).wrapping_mul(19349663));
        let mut s32 = [0u64; 32];
        let mut v32 = [0u64; 32];
        scalar::transpose_u32_64(&u32_vals, 27, &mut s32);
        transpose_u32_64(&u32_vals, 27, &mut v32);
        assert_eq!(&v32[..27], &s32[..27]);

        for mask in [0u64, 1, 0xAAAA_AAAA_AAAA_AAAA, 0xFFFF_FFFF_0000_FFFF, u64::MAX] {
            assert_eq!(
                masked_sum_u32_word(&u32_vals, mask),
                scalar::masked_sum_u32_word(&u32_vals, mask)
            );
            assert_eq!(
                masked_sum_u8_word(&u8_vals, mask),
                scalar::masked_sum_u8_word(&u8_vals, mask)
            );
        }
    }

    #[test]
    fn simd_matches_scalar_popcount() {
        let a: Vec<u64> = (0..131).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        let b: Vec<u64> = (0..131).map(|i| (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)).collect();
        let c: Vec<u64> = (0..131).map(|i| (i as u64).wrapping_mul(0x94D0_49BB_1331_11EB)).collect();
        assert_eq!(popcount_words(&a), scalar::popcount_words(&a));
        assert_eq!(and_popcount_words(&a, &b), scalar::and_popcount_words(&a, &b));
        assert_eq!(
            and_all_popcount_words(&[&a, &b, &c]),
            scalar::and_all_popcount_words(&[&a, &b, &c])
        );
    }
}
