use rayon::prelude::*;
use std::alloc::{self, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;

/// 128-byte alignment for GPU warp/cache-line coalescing and wide CPU SIMD.
pub const BUFFER_ALIGN: usize = 128;

/// Parallel threshold in 64-bit bitmap words (~131K rows, so 1M-row segments parallelize).
const PARALLEL_WORD_THRESHOLD: usize = 2_048;

/// Contiguous 128-byte aligned buffer for `Copy` primitive types.
pub struct AlignedVec<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

unsafe impl<T: Copy + Send> Send for AlignedVec<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedVec<T> {}

impl<T: Copy> AlignedVec<T> {
    fn layout_for(cap: usize) -> Layout {
        let size = cap
            .checked_mul(std::mem::size_of::<T>())
            .expect("AlignedVec size overflow");
        let align = BUFFER_ALIGN.max(std::mem::align_of::<T>());
        Layout::from_size_align(size, align).expect("invalid AlignedVec layout")
    }

    pub fn new_zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                cap: 0,
            };
        }
        let layout = Self::layout_for(len);
        // SAFETY: layout size > 0 and align is power of two >= align_of::<T>().
        let raw = unsafe { alloc::alloc_zeroed(layout) } as *mut T;
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        Self {
            ptr,
            len,
            cap: len,
        }
    }

    pub fn from_slice(src: &[T]) -> Self {
        let mut buf = Self::new_zeroed(src.len());
        buf.as_mut_slice().copy_from_slice(src);
        buf
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: ptr is valid for `len` initialized elements.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: ptr is uniquely owned and valid for `len` elements.
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            let byte_len = self.len * std::mem::size_of::<T>();
            // SAFETY: T is Copy and initialized; reading raw bytes is valid.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr() as *const u8, byte_len) }
        }
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

impl<T: Copy> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl<T: Copy> Deref for AlignedVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for AlignedVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Self::layout_for(self.cap);
            // SAFETY: ptr was allocated with `layout`.
            unsafe { alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout) };
        }
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for AlignedVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedVec")
            .field("len", &self.len)
            .field("align", &BUFFER_ALIGN)
            .finish()
    }
}

/// 128-byte aligned packed `u64` bitmap.
///
/// Invariant: trailing bits in the last `u64` word (`bit >= num_rows % 64`,
/// when `num_rows % 64 != 0`) are strictly guaranteed to be `0`.
#[derive(Clone, Debug)]
pub struct Bitmap {
    num_rows: usize,
    words: AlignedVec<u64>,
}

impl Bitmap {
    #[inline]
    pub fn word_count_for(num_rows: usize) -> usize {
        num_rows.div_ceil(64)
    }

    #[inline]
    pub fn tail_mask(num_rows: usize) -> u64 {
        let rem = num_rows % 64;
        if rem == 0 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        }
    }

    pub fn new_zeroed(num_rows: usize) -> Self {
        Self {
            num_rows,
            words: AlignedVec::new_zeroed(Self::word_count_for(num_rows)),
        }
    }

    pub fn new_ones(num_rows: usize) -> Self {
        let mut words = AlignedVec::new_zeroed(Self::word_count_for(num_rows));
        words.as_mut_slice().fill(u64::MAX);
        if let Some(last) = words.as_mut_slice().last_mut() {
            *last &= Self::tail_mask(num_rows);
        }
        Self { num_rows, words }
    }

    pub fn from_words(num_rows: usize, mut words: AlignedVec<u64>) -> Self {
        assert_eq!(words.len(), Self::word_count_for(num_rows));
        if let Some(last) = words.as_mut_slice().last_mut() {
            *last &= Self::tail_mask(num_rows);
        }
        Self { num_rows, words }
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn num_words(&self) -> usize {
        self.words.len()
    }

    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.words.byte_len()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < self.num_rows);
        (self.words[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.num_rows);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < self.num_rows);
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    /// Mask out any stray padding bits in the final word.
    #[inline]
    pub fn clear_tail(&mut self) {
        if let Some(last) = self.words.as_mut_slice().last_mut() {
            *last &= Self::tail_mask(self.num_rows);
        }
    }

    pub fn count_ones(&self) -> u64 {
        let w = self.words.as_slice();
        if w.len() >= PARALLEL_WORD_THRESHOLD {
            w.par_chunks(8192).map(crate::simd::popcount_words).sum()
        } else {
            crate::simd::popcount_words(w)
        }
    }

    /// Single-threaded popcount (used inside morsel-parallel segment workers).
    pub fn count_ones_seq(&self) -> u64 {
        crate::simd::popcount_words(self.words.as_slice())
    }

    pub fn and(&self, other: &Bitmap) -> Bitmap {
        assert_eq!(self.num_rows, other.num_rows);
        if self.words.len() >= PARALLEL_WORD_THRESHOLD {
            let mut out = AlignedVec::new_zeroed(self.words.len());
            let a = self.words.as_slice();
            let b = other.words.as_slice();
            out.as_mut_slice()
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| *dst = a[i] & b[i]);
            Bitmap {
                num_rows: self.num_rows,
                words: out,
            }
        } else {
            self.and_seq(other)
        }
    }

    /// Single-threaded bitwise AND (used inside morsel-parallel segment workers).
    pub fn and_seq(&self, other: &Bitmap) -> Bitmap {
        assert_eq!(self.num_rows, other.num_rows);
        let mut out = AlignedVec::new_zeroed(self.words.len());
        let a = self.words.as_slice();
        let b = other.words.as_slice();
        for (dst, (&x, &y)) in out.as_mut_slice().iter_mut().zip(a.iter().zip(b.iter())) {
            *dst = x & y;
        }
        Bitmap {
            num_rows: self.num_rows,
            words: out,
        }
    }

    /// In-place single-threaded bitwise AND, avoiding intermediate allocations.
    pub fn and_assign_seq(&mut self, other: &Bitmap) {
        assert_eq!(self.num_rows, other.num_rows);
        for (dst, &rhs) in self
            .words
            .as_mut_slice()
            .iter_mut()
            .zip(other.words.as_slice().iter())
        {
            *dst &= rhs;
        }
    }

    pub fn or(&self, other: &Bitmap) -> Bitmap {
        assert_eq!(self.num_rows, other.num_rows);
        if self.words.len() >= PARALLEL_WORD_THRESHOLD {
            let mut out = AlignedVec::new_zeroed(self.words.len());
            let a = self.words.as_slice();
            let b = other.words.as_slice();
            out.as_mut_slice()
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| *dst = a[i] | b[i]);
            Bitmap {
                num_rows: self.num_rows,
                words: out,
            }
        } else {
            self.or_seq(other)
        }
    }

    /// Single-threaded bitwise OR (used inside morsel-parallel segment workers).
    pub fn or_seq(&self, other: &Bitmap) -> Bitmap {
        assert_eq!(self.num_rows, other.num_rows);
        let mut out = AlignedVec::new_zeroed(self.words.len());
        let a = self.words.as_slice();
        let b = other.words.as_slice();
        for (dst, (&x, &y)) in out.as_mut_slice().iter_mut().zip(a.iter().zip(b.iter())) {
            *dst = x | y;
        }
        Bitmap {
            num_rows: self.num_rows,
            words: out,
        }
    }

    /// In-place single-threaded bitwise OR, avoiding intermediate allocations.
    pub fn or_assign_seq(&mut self, other: &Bitmap) {
        assert_eq!(self.num_rows, other.num_rows);
        for (dst, &rhs) in self
            .words
            .as_mut_slice()
            .iter_mut()
            .zip(other.words.as_slice().iter())
        {
            *dst |= rhs;
        }
    }

    pub fn not(&self) -> Bitmap {
        if self.words.len() >= PARALLEL_WORD_THRESHOLD {
            let mut out = AlignedVec::new_zeroed(self.words.len());
            let a = self.words.as_slice();
            out.as_mut_slice()
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| *dst = !a[i]);
            let mut bm = Bitmap {
                num_rows: self.num_rows,
                words: out,
            };
            bm.clear_tail();
            bm
        } else {
            self.not_seq()
        }
    }

    /// Single-threaded bitwise NOT (used inside morsel-parallel segment workers).
    pub fn not_seq(&self) -> Bitmap {
        let mut out = AlignedVec::new_zeroed(self.words.len());
        let a = self.words.as_slice();
        for (dst, &x) in out.as_mut_slice().iter_mut().zip(a.iter()) {
            *dst = !x;
        }
        let mut bm = Bitmap {
            num_rows: self.num_rows,
            words: out,
        };
        bm.clear_tail();
        bm
    }

    pub fn and_count(&self, other: &Bitmap) -> u64 {
        assert_eq!(self.num_rows, other.num_rows);
        let a = self.words.as_slice();
        let b = other.words.as_slice();
        if a.len() >= PARALLEL_WORD_THRESHOLD {
            a.par_chunks(8192)
                .zip(b.par_chunks(8192))
                .map(|(ca, cb)| crate::simd::and_popcount_words(ca, cb))
                .sum()
        } else {
            crate::simd::and_popcount_words(a, b)
        }
    }

    /// Fused multi-bitmap AND + popcount without materializing an intermediate bitmap.
    pub fn and_all_count(bitmaps: &[&Bitmap]) -> u64 {
        assert!(!bitmaps.is_empty());
        let n_words = bitmaps[0].num_words();
        for bm in bitmaps {
            assert_eq!(bm.num_rows, bitmaps[0].num_rows);
        }
        let slices: Vec<&[u64]> = bitmaps.iter().map(|b| b.words()).collect();
        if n_words >= PARALLEL_WORD_THRESHOLD {
            let chunk = 8192;
            (0..n_words.div_ceil(chunk))
                .into_par_iter()
                .map(|c| {
                    let s = c * chunk;
                    let e = (s + chunk).min(n_words);
                    let sub: Vec<&[u64]> = slices.iter().map(|sl| &sl[s..e]).collect();
                    crate::simd::and_all_popcount_words(&sub)
                })
                .sum()
        } else {
            crate::simd::and_all_popcount_words(&slices)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_and_tail_invariant() {
        let mut bm = Bitmap::new_ones(130);
        assert_eq!(bm.words().as_ptr() as usize % BUFFER_ALIGN, 0);
        assert_eq!(bm.count_ones(), 130);
        let inv = bm.not();
        assert_eq!(inv.count_ones(), 0);
        bm.clear(0);
        bm.clear(129);
        assert_eq!(bm.count_ones(), 128);
        assert_eq!(bm.not().count_ones(), 2);
    }
}
