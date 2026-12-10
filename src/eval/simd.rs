//! SIMD kernels shared by the networks: fused accumulator updates and the `SCReLU` output
//! dot product, each with a scalar fallback for builds without AVX2.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::{
    __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_shuffle_epi32,
    _mm256_add_epi16, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_max_epi16,
    _mm256_min_epi16, _mm256_mullo_epi16, _mm256_set1_epi16, _mm256_setzero_si256,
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
            let regs = load_tile(src, tile, rows, adds, subs);
            for (k, reg) in regs.iter().enumerate() {
                _mm256_storeu_si256(dst.add(tile + k * REG_LANES).cast(), *reg);
            }
        }
    }
}

/// The `TILE_LANES` lanes of `src` from `tile` on, plus rows `adds` minus rows `subs`.
///
/// # Safety
/// AVX2 must be available, every row must be < `rows.row_count()`, and `src` must point to
/// at least `tile + TILE_LANES` lanes, as must every row.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn load_tile<const N: usize, W: WeightRows<N> + ?Sized>(
    src: *const i16,
    tile: usize,
    rows: &W,
    adds: &[usize],
    subs: &[usize],
) -> [__m256i; TILE_REGS] {
    // SAFETY: the caller guarantees AVX2, that the tile lies inside src and every row, and
    // in-range rows for `load`.
    unsafe {
        let mut regs = [_mm256_setzero_si256(); TILE_REGS];
        for (k, reg) in regs.iter_mut().enumerate() {
            *reg = _mm256_loadu_si256(src.add(tile + k * REG_LANES).cast());
        }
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
        regs
    }
}

/// Sum of the eight i32 lanes of `v`.
///
/// # Safety
/// AVX2 must be available.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub unsafe fn horizontal_sum(v: __m256i) -> i32 {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let quad = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let pair = _mm_add_epi32(quad, _mm_shuffle_epi32(quad, 0b01_00_11_10));
        let single = _mm_add_epi32(pair, _mm_shuffle_epi32(pair, 0b10_11_00_01));
        _mm_cvtsi128_si32(single)
    }
}

/// Lanes whose output terms the SIMD kernel sums in i32 before widening to i64.
pub const OUTPUT_SUM_LANES: usize = TILE_LANES;

/// `Σ clamp(a, 0, clip)² × w` over the lanes, where `a` is `base` plus rows `adds`: the
/// `SCReLU` output of an accumulator with extra features, without storing their sum.
/// Exact when every `clip × w` fits in i16 and every `OUTPUT_SUM_LANES` lanes' terms sum
/// within i32. Rows past the end of the matrix are ignored, as `update_rows` ignores them.
#[inline(always)]
pub fn screlu_dot_with_rows<const N: usize, W: WeightRows<N> + ?Sized>(
    base: &[i16; N],
    rows: &W,
    adds: &[usize],
    weights: &[i16; N],
    clip: i16,
) -> i64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if N.is_multiple_of(TILE_LANES) && adds.iter().all(|&row| row < rows.row_count()) {
        // SAFETY: AVX2 is enabled at compile time, every row is < row_count, and N is a
        // multiple of the tile width.
        return unsafe { screlu_dot_with_rows_avx2(base, rows, adds, weights, clip) };
    }
    let mut activations = *base;
    update_rows(&mut activations, rows, adds, &[]);
    screlu_dot_scalar(&activations, weights, clip)
}

fn screlu_dot_scalar<const N: usize>(activations: &[i16; N], weights: &[i16; N], clip: i16) -> i64 {
    activations
        .iter()
        .zip(weights)
        .map(|(&a, &w)| {
            let clipped = i64::from(a.clamp(0, clip));
            clipped * clipped * i64::from(w)
        })
        .sum()
}

/// Multiplies the clipped activation by its weight in i16 first, so one `madd` multiplies
/// by the activation again and sums neighbouring lanes into i32.
///
/// # Safety
/// AVX2 must be available, every row must be < `rows.row_count()`, and `N` must be a
/// multiple of `TILE_LANES`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn screlu_dot_with_rows_avx2<const N: usize, W: WeightRows<N> + ?Sized>(
    base: &[i16; N],
    rows: &W,
    adds: &[usize],
    weights: &[i16; N],
    clip: i16,
) -> i64 {
    let mut total = 0;
    for tile in (0..N).step_by(TILE_LANES) {
        // SAFETY: tile + TILE_LANES <= N keeps every load inside base, weights and each
        // row; the caller guarantees AVX2 and in-range rows.
        unsafe {
            let zero = _mm256_setzero_si256();
            let ceiling = _mm256_set1_epi16(clip);
            let mut sum = zero;
            for (k, a) in load_tile(base.as_ptr(), tile, rows, adds, &[])
                .iter()
                .enumerate()
            {
                let w = _mm256_loadu_si256(weights.as_ptr().add(tile + k * REG_LANES).cast());
                let clipped = _mm256_min_epi16(_mm256_max_epi16(*a, zero), ceiling);
                let weighted = _mm256_mullo_epi16(clipped, w);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(weighted, clipped));
            }
            total += i64::from(horizontal_sum(sum));
        }
    }
    total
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
    fn screlu_dot_with_rows_matches_scalar_at_the_clip_and_weight_bounds() {
        const N: usize = 256;
        const CLIP: i16 = 255;
        let base: [i16; N] = std::array::from_fn(|i| {
            [CLIP, i16::MAX - 300, i16::MIN + 300, -5, 17, CLIP + 1][i % 6]
        });
        let weights: [i16; N] = std::array::from_fn(|i| if i % 3 == 0 { -128 } else { 128 });
        let rows: Vec<i16> = (0..N * 4).map(|i| [255, -255, 0, 40][i % 4]).collect();
        let adds = [1usize, 3];

        let fast = screlu_dot_with_rows::<N, [i16]>(&base, &rows, &adds, &weights, CLIP);

        let mut activations = base;
        for &r in &adds {
            WeightRows::<N>::apply_scalar(rows.as_slice(), r, &mut activations, false);
        }
        assert_eq!(fast, screlu_dot_scalar(&activations, &weights, CLIP));
        let saturated = activations.iter().filter(|&&a| a >= CLIP).count();
        assert!(saturated > 0 && activations.iter().any(|&a| a < 0));
    }

    #[test]
    fn screlu_dot_with_no_rows_is_the_plain_output() {
        const N: usize = 128;
        let base: [i16; N] = std::array::from_fn(|i| i as i16 * 3 - 100);
        let weights: [i16; N] = std::array::from_fn(|i| 64 - i as i16);

        let fast = screlu_dot_with_rows::<N, [i16]>(&base, &[0i16; 0][..], &[], &weights, 255);

        assert_eq!(fast, screlu_dot_scalar(&base, &weights, 255));
    }
}
