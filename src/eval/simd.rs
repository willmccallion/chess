//! SIMD kernels shared by the networks' accumulators: fused row updates, with a scalar
//! fallback for builds without AVX2.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::{
    __m256i, _mm_loadu_si128, _mm256_add_epi16, _mm256_cvtepi8_epi16, _mm256_loadu_si256,
    _mm256_storeu_si256, _mm256_sub_epi16,
};

/// A weight matrix whose rows are `N` lanes wide, stored as i16 or i8.
pub trait WeightRows<const N: usize> {
    fn row_count(&self) -> usize;
    /// Adds (or subtracts) row `row` to `acc` without SIMD.
    fn apply_scalar(&self, row: usize, acc: &mut [i16; N], subtract: bool);
    /// # Safety
    /// AVX2 must be available and `row < self.row_count()`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn load(&self, row: usize, lane: usize) -> __m256i;
}

impl<const N: usize> WeightRows<N> for [i16] {
    fn row_count(&self) -> usize {
        self.len() / N
    }

    fn apply_scalar(&self, row: usize, acc: &mut [i16; N], subtract: bool) {
        for (value, &w) in acc.iter_mut().zip(&self[row * N..(row + 1) * N]) {
            *value = if subtract {
                value.wrapping_sub(w)
            } else {
                value.wrapping_add(w)
            };
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn load(&self, row: usize, lane: usize) -> __m256i {
        // SAFETY: row < row_count and lane + 16 <= N keep the 16 lanes inside the slice.
        unsafe { _mm256_loadu_si256(self.as_ptr().add(row * N + lane).cast()) }
    }
}

impl<const N: usize> WeightRows<N> for [i8] {
    fn row_count(&self) -> usize {
        self.len() / N
    }

    fn apply_scalar(&self, row: usize, acc: &mut [i16; N], subtract: bool) {
        for (value, &w) in acc.iter_mut().zip(&self[row * N..(row + 1) * N]) {
            let w = i16::from(w);
            *value = if subtract {
                value.wrapping_sub(w)
            } else {
                value.wrapping_add(w)
            };
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn load(&self, row: usize, lane: usize) -> __m256i {
        // SAFETY: row < row_count and lane + 16 <= N keep the 16 bytes inside the slice.
        unsafe {
            let bytes = _mm_loadu_si128(self.as_ptr().add(row * N + lane).cast());
            _mm256_cvtepi8_epi16(bytes)
        }
    }
}

/// `acc += Σ rows[adds] − Σ rows[subs]`, lane-wise with wrapping, in one pass over `acc`.
/// Rows past the end of the matrix are ignored; feature indices never produce them.
pub fn update_rows<const N: usize, W: WeightRows<N> + ?Sized>(
    acc: &mut [i16; N],
    rows: &W,
    adds: &[usize],
    subs: &[usize],
) {
    let count = rows.row_count();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if N.is_multiple_of(TILE_LANES) && adds.iter().chain(subs).all(|&row| row < count) {
        // SAFETY: AVX2 is enabled at compile time, every row is < row_count, and N is a
        // multiple of the tile width; reading and writing the same array is allowed.
        let base = acc.as_mut_ptr();
        unsafe { update_rows_avx2(base.cast_const(), base, rows, adds, subs) };
        return;
    }
    for &row in adds.iter().filter(|&&r| r < count) {
        rows.apply_scalar(row, acc, false);
    }
    for &row in subs.iter().filter(|&&r| r < count) {
        rows.apply_scalar(row, acc, true);
    }
}

/// `dst = src + Σ rows[adds] − Σ rows[subs]`; like `update_rows` without a separate copy.
pub fn update_rows_from<const N: usize, W: WeightRows<N> + ?Sized>(
    src: &[i16; N],
    dst: &mut [i16; N],
    rows: &W,
    adds: &[usize],
    subs: &[usize],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if N.is_multiple_of(TILE_LANES) && adds.iter().chain(subs).all(|&row| row < rows.row_count()) {
        // SAFETY: AVX2 is enabled at compile time, every row is < row_count, N is a multiple
        // of the tile width, and src and dst are distinct N-lane arrays.
        unsafe { update_rows_avx2(src.as_ptr(), dst.as_mut_ptr(), rows, adds, subs) };
        return;
    }
    dst.copy_from_slice(src);
    update_rows(dst, rows, adds, subs);
}

/// Rows of one weight matrix to add to an accumulator and rows to subtract from it.
pub struct RowChanges<'a, W: ?Sized> {
    pub rows: &'a W,
    pub adds: &'a [usize],
    pub subs: &'a [usize],
}

impl<W: ?Sized> RowChanges<'_, W> {
    fn are_in<const N: usize>(&self) -> bool
    where
        W: WeightRows<N>,
    {
        let count = self.rows.row_count();
        self.adds.iter().chain(self.subs).all(|&row| row < count)
    }
}

/// `dst = src` plus both matrices' added rows minus their subtracted ones, in one pass, so
/// that sums of two matrices with different weight types share one accumulator.
pub fn update_rows_from_both<const N: usize, A, B>(
    src: &[i16; N],
    dst: &mut [i16; N],
    first: &RowChanges<A>,
    second: &RowChanges<B>,
) where
    A: WeightRows<N> + ?Sized,
    B: WeightRows<N> + ?Sized,
{
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if N.is_multiple_of(TILE_LANES) && first.are_in() && second.are_in() {
        for tile in (0..N).step_by(TILE_LANES) {
            // SAFETY: AVX2 is enabled at compile time, every row is in range, and
            // tile + TILE_LANES <= N keeps every access inside src, dst and each row.
            unsafe {
                let mut regs = load_tile(src.as_ptr(), tile);
                apply_rows(&mut regs, tile, first.rows, first.adds, first.subs);
                apply_rows(&mut regs, tile, second.rows, second.adds, second.subs);
                store_tile(dst.as_mut_ptr(), tile, &regs);
            }
        }
        return;
    }
    dst.copy_from_slice(src);
    update_rows(dst, first.rows, first.adds, first.subs);
    update_rows(dst, second.rows, second.adds, second.subs);
}

const TILE_REGS: usize = 8;
const REG_LANES: usize = 16;
const TILE_LANES: usize = TILE_REGS * REG_LANES;

/// # Safety
/// AVX2 must be available, every row must be < `rows.row_count()`, `N` must be a multiple of
/// `TILE_LANES`, and `src` and `dst` must each point to `N` lanes (they may be the same).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn update_rows_avx2<const N: usize, W: WeightRows<N> + ?Sized>(
    src: *const i16,
    dst: *mut i16,
    rows: &W,
    adds: &[usize],
    subs: &[usize],
) {
    for tile in (0..N).step_by(TILE_LANES) {
        // SAFETY: tile + TILE_LANES <= N keeps every 16-lane access inside src and dst; each
        // tile is fully loaded before it is stored, so src == dst is fine; the caller
        // guarantees AVX2 and in-range rows.
        unsafe {
            let mut regs = load_tile(src, tile);
            apply_rows(&mut regs, tile, rows, adds, subs);
            store_tile(dst, tile, &regs);
        }
    }
}

/// The `TILE_LANES` lanes of `src` from `tile` on.
///
/// # Safety
/// AVX2 must be available and `src` must point to at least `tile + TILE_LANES` lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn load_tile(src: *const i16, tile: usize) -> [__m256i; TILE_REGS] {
    // SAFETY: the caller guarantees AVX2 and that the tile lies inside src.
    std::array::from_fn(|k| unsafe { _mm256_loadu_si256(src.add(tile + k * REG_LANES).cast()) })
}

/// # Safety
/// AVX2 must be available and `dst` must point to at least `tile + TILE_LANES` lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn store_tile(dst: *mut i16, tile: usize, regs: &[__m256i; TILE_REGS]) {
    for (k, reg) in regs.iter().enumerate() {
        // SAFETY: the caller guarantees AVX2 and that the tile lies inside dst.
        unsafe { _mm256_storeu_si256(dst.add(tile + k * REG_LANES).cast(), *reg) };
    }
}

/// Adds rows `adds` to and subtracts rows `subs` from the tile's lanes in `regs`.
///
/// # Safety
/// AVX2 must be available, every row must be < `rows.row_count()`, and every row must hold
/// at least `tile + TILE_LANES` lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn apply_rows<const N: usize, W: WeightRows<N> + ?Sized>(
    regs: &mut [__m256i; TILE_REGS],
    tile: usize,
    rows: &W,
    adds: &[usize],
    subs: &[usize],
) {
    // SAFETY: the caller guarantees AVX2, in-range rows, and that the tile lies inside
    // every row, as `load` requires.
    unsafe {
        for &row in adds {
            for (k, reg) in regs.iter_mut().enumerate() {
                *reg = _mm256_add_epi16(*reg, rows.load(row, tile + k * REG_LANES));
            }
        }
        for &row in subs {
            for (k, reg) in regs.iter_mut().enumerate() {
                *reg = _mm256_sub_epi16(*reg, rows.load(row, tile + k * REG_LANES));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_row_updates_match_one_row_at_a_time() {
        const N: usize = 256;
        let wide: Vec<i16> = (0..N * 6)
            .map(|i| ((i * 7919) % 65_536) as u16 as i16)
            .collect();
        let narrow: Vec<i8> = (0..N * 6).map(|i| ((i * 31) % 256) as u8 as i8).collect();
        let start: [i16; N] = std::array::from_fn(|i| (i as i16).wrapping_mul(97));
        let (adds, subs) = ([0usize, 3, 5], [1usize, 4]);

        let mut fused = start;
        update_rows::<N, [i16]>(&mut fused, &wide, &adds, &subs);
        let mut stepwise = start;
        for &r in &adds {
            WeightRows::<N>::apply_scalar(wide.as_slice(), r, &mut stepwise, false);
        }
        for &r in &subs {
            WeightRows::<N>::apply_scalar(wide.as_slice(), r, &mut stepwise, true);
        }
        assert_eq!(fused, stepwise);

        let mut fused = start;
        update_rows::<N, [i8]>(&mut fused, &narrow, &adds, &subs);
        let mut stepwise = start;
        for &r in &adds {
            WeightRows::<N>::apply_scalar(narrow.as_slice(), r, &mut stepwise, false);
        }
        for &r in &subs {
            WeightRows::<N>::apply_scalar(narrow.as_slice(), r, &mut stepwise, true);
        }
        assert_eq!(fused, stepwise);
    }

    #[test]
    fn updating_from_two_matrices_matches_updating_from_each_in_turn() {
        const N: usize = 256;
        let wide: Vec<i16> = (0..N * 6)
            .map(|i| ((i * 7919) % 65_536) as u16 as i16)
            .collect();
        let narrow: Vec<i8> = (0..N * 6).map(|i| ((i * 31) % 256) as u8 as i8).collect();
        let start: [i16; N] = std::array::from_fn(|i| (i as i16).wrapping_mul(97));
        let pieces = RowChanges {
            rows: wide.as_slice(),
            adds: &[0, 3],
            subs: &[5],
        };
        let threats = RowChanges {
            rows: narrow.as_slice(),
            adds: &[1, 2, 4],
            subs: &[0, 5],
        };

        let mut both = [0; N];
        update_rows_from_both(&start, &mut both, &pieces, &threats);

        let mut in_turn = start;
        update_rows(&mut in_turn, pieces.rows, pieces.adds, pieces.subs);
        update_rows(&mut in_turn, threats.rows, threats.adds, threats.subs);
        assert_eq!(both, in_turn);
    }
}
