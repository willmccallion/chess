//! SIMD kernels for the layers after a network's accumulators: the pairwise product that
//! turns accumulators into 8-bit activations, and 8-bit dense and sparse affine layers. The
//! accumulator kernels are in `crate::eval::simd`.

use crate::eval::simd::{WeightRows, update_rows};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm_add_epi16, _mm_loadu_si128, _mm_set1_epi16, _mm_storeu_si128, _mm256_add_epi16,
    _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_dpbusd_avx_epi32,
    _mm256_loadu_si256, _mm256_max_epi16, _mm256_min_epi16, _mm256_movemask_ps, _mm256_mulhi_epi16,
    _mm256_mulhrs_epi16, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi16, _mm256_storeu_si256,
};
#[cfg(all(
    feature = "stockfish-nnue",
    target_arch = "x86_64",
    target_feature = "avx2"
))]
use std::arch::x86_64::{
    _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_castsi256_si128,
    _mm256_extracti128_si256,
};

/// Dot product of activations (0..=127) and weights; exact for any length.
#[cfg(feature = "stockfish-nnue")]
#[inline(always)]
pub fn dot_u8_i8(input: &[u8], weights: &[i8]) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        dot_u8_i8_avx2(input, weights)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        dot_u8_i8_scalar(input, weights)
    }
}

#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
pub fn dot_u8_i8_scalar(input: &[u8], weights: &[i8]) -> i32 {
    input
        .iter()
        .zip(weights)
        .map(|(&x, &w)| i32::from(x) * i32::from(w))
        .sum()
}

/// Multiplies 32 u8 activations by 32 i8 weights and adds groups of four to `acc`.
///
/// With AVX-VNNI this is one exact `dpbusd`. Otherwise `maddubs` sums adjacent pairs into
/// i16; with activations <= 127 a pair lies within ±`32_512`, so it never saturates.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn dpbusd(acc: __m256i, x: __m256i, w: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    {
        // SAFETY: AVX-VNNI is enabled at compile time.
        unsafe { _mm256_dpbusd_avx_epi32(acc, x, w) }
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        // SAFETY: AVX2 is enabled at compile time.
        unsafe {
            let pairs = _mm256_maddubs_epi16(x, w);
            _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
        }
    }
}

/// Sum of the eight i32 lanes of `v`.
///
/// # Safety
/// AVX2 must be available.
#[cfg(all(
    feature = "stockfish-nnue",
    target_arch = "x86_64",
    target_feature = "avx2"
))]
#[inline(always)]
unsafe fn horizontal_sum(v: __m256i) -> i32 {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let quad = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let pair = _mm_add_epi32(quad, _mm_shuffle_epi32(quad, 0b01_00_11_10));
        let single = _mm_add_epi32(pair, _mm_shuffle_epi32(pair, 0b10_11_00_01));
        _mm_cvtsi128_si32(single)
    }
}

#[cfg(all(
    feature = "stockfish-nnue",
    target_arch = "x86_64",
    target_feature = "avx2"
))]
#[inline(always)]
fn dot_u8_i8_avx2(input: &[u8], weights: &[i8]) -> i32 {
    const LANES: usize = 32;
    let len = input.len().min(weights.len());
    let chunks = len / LANES;
    // SAFETY: AVX2 is enabled at compile time; every load reads LANES bytes inside
    // both slices because offset + LANES <= chunks * LANES <= len.
    let mut sum = unsafe {
        let mut acc = _mm256_setzero_si256();
        for chunk in 0..chunks {
            let offset = chunk * LANES;
            let x = _mm256_loadu_si256(input.as_ptr().add(offset).cast());
            let w = _mm256_loadu_si256(weights.as_ptr().add(offset).cast());
            acc = dpbusd(acc, x, w);
        }
        horizontal_sum(acc)
    };
    for i in chunks * LANES..len {
        sum += i32::from(input[i]) * i32::from(weights[i]);
    }
    sum
}

/// How the pairwise product rounds `clip(a) × clip(b) / 512` to an integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairwiseRounding {
    /// Toward zero, as Stockfish does.
    #[cfg_attr(not(feature = "stockfish-nnue"), allow(dead_code))]
    Down,
    /// To the nearest integer, so the activations carry no downward bias.
    Nearest,
}

/// Pairwise product of clipped first-layer halves: `out[j] = clip(a[j]) * clip(b[j]) / 512`,
/// rounded as asked, where each half is the piece-square sum plus the optional threat sum
/// (wrapping).
pub fn pairwise_clipped_product(
    first: &[i16],
    second: &[i16],
    threats: Option<(&[i16], &[i16])>,
    clip: i16,
    rounding: PairwiseRounding,
    out: &mut [u8],
) {
    let len = out.len().min(first.len()).min(second.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if len.is_multiple_of(32) && threats.is_none_or(|(a, b)| a.len() >= len && b.len() >= len) {
        // SAFETY: AVX2 is enabled at compile time and every slice holds at least `len`
        // elements, a multiple of 32.
        unsafe {
            pairwise_clipped_product_avx2(first, second, threats, clip, rounding, &mut out[..len]);
        };
        return;
    }
    for j in 0..len {
        let (mut a, mut b) = (first[j], second[j]);
        if let Some((ta, tb)) = threats {
            a = a.wrapping_add(ta[j]);
            b = b.wrapping_add(tb[j]);
        }
        out[j] = pairwise_scalar(a, b, clip, rounding);
    }
}

/// Pairwise product of the clipped halves of `acc` plus rows `adds` of `rows`: the
/// accumulator's first half times its second, with extra features added on the way, so the
/// sum is never stored. `out` holds one activation per pair, `N / 2`.
pub fn pairwise_with_rows<const N: usize, W: WeightRows<N> + ?Sized>(
    acc: &[i16; N],
    rows: &W,
    adds: &[usize],
    clip: i16,
    rounding: PairwiseRounding,
    out: &mut [u8],
) {
    let half = N / 2;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if half.is_multiple_of(32)
        && out.len() == half
        && adds.iter().all(|&row| row < rows.row_count())
    {
        // SAFETY: AVX2 is enabled at compile time, every row is in range, and both halves
        // and `out` split into whole blocks of 32 lanes.
        unsafe { pairwise_with_rows_avx2(acc, rows, adds, clip, rounding, out) };
        return;
    }
    let mut summed = *acc;
    update_rows(&mut summed, rows, adds, &[]);
    let (first, second) = summed.split_at(half);
    pairwise_clipped_product(first, second, None, clip, rounding, out);
}

fn pairwise_scalar(a: i16, b: i16, clip: i16, rounding: PairwiseRounding) -> u8 {
    let product = i32::from(a.clamp(0, clip)) * i32::from(b.clamp(0, clip));
    let rounded = match rounding {
        PairwiseRounding::Down => product / 512,
        PairwiseRounding::Nearest => (product + 256) / 512,
    };
    rounded as u8
}

/// # Safety
/// AVX2 must be available; `first`, `second` and both threat slices must hold at least
/// `out.len()` elements, and `out.len()` must be a multiple of 32.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn pairwise_clipped_product_avx2(
    first: &[i16],
    second: &[i16],
    threats: Option<(&[i16], &[i16])>,
    clip: i16,
    rounding: PairwiseRounding,
    out: &mut [u8],
) {
    // SAFETY: every load and store covers lanes j..j + 32 with j + 32 <= out.len(), which
    // the caller guarantees is within each slice.
    unsafe {
        let load = |slice: &[i16], j: usize| _mm256_loadu_si256(slice.as_ptr().add(j).cast());
        for j in (0..out.len()).step_by(32) {
            let mut a = [load(first, j), load(first, j + 16)];
            let mut b = [load(second, j), load(second, j + 16)];
            if let Some((ta, tb)) = threats {
                a = [0, 16].map(|k| _mm256_add_epi16(a[k / 16], load(ta, j + k)));
                b = [0, 16].map(|k| _mm256_add_epi16(b[k / 16], load(tb, j + k)));
            }
            let products = pairwise_block(a, b, clip, rounding);
            _mm256_storeu_si256(out.as_mut_ptr().add(j).cast(), products);
        }
    }
}

/// # Safety
/// AVX2 must be available, every row must be < `rows.row_count()`, `N / 2` must be a
/// multiple of 32 and `out.len()` must be `N / 2`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn pairwise_with_rows_avx2<const N: usize, W: WeightRows<N> + ?Sized>(
    acc: &[i16; N],
    rows: &W,
    adds: &[usize],
    clip: i16,
    rounding: PairwiseRounding,
    out: &mut [u8],
) {
    let half = N / 2;
    // SAFETY: lanes j..j + 32 and half + j..half + j + 32 lie inside `acc` and every row
    // because j + 32 <= half; the store covers j..j + 32 inside `out`; the caller
    // guarantees AVX2 and in-range rows.
    unsafe {
        let lanes = |base: usize| {
            let mut regs =
                [base, base + 16].map(|lane| _mm256_loadu_si256(acc.as_ptr().add(lane).cast()));
            for &row in adds {
                regs = [0, 1].map(|k| _mm256_add_epi16(regs[k], rows.load(row, base + 16 * k)));
            }
            regs
        };
        for j in (0..half).step_by(32) {
            let products = pairwise_block(lanes(j), lanes(half + j), clip, rounding);
            _mm256_storeu_si256(out.as_mut_ptr().add(j).cast(), products);
        }
    }
}

/// 32 pairwise products, in lane order, of the 16-lane registers `a` and `b`.
///
/// # Safety
/// AVX2 must be available.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn pairwise_block(
    a: [__m256i; 2],
    b: [__m256i; 2],
    clip: i16,
    rounding: PairwiseRounding,
) -> __m256i {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi16(clip);
        // clip(a) << 7 times min(b, clip), keeping the high half, is clip(a) * clip(b) / 512
        // rounded down whenever b >= 0; clip(a) << 6 through mulhrs rounds it to nearest.
        // For b < 0 either is at most 0, and packus turns it into 0.
        let a = a.map(|a| _mm256_max_epi16(_mm256_min_epi16(a, max), zero));
        let b = b.map(|b| _mm256_min_epi16(b, max));
        let [p0, p1] = [0, 1].map(|k| match rounding {
            PairwiseRounding::Down => _mm256_mulhi_epi16(_mm256_slli_epi16(a[k], 7), b[k]),
            PairwiseRounding::Nearest => _mm256_mulhrs_epi16(_mm256_slli_epi16(a[k], 6), b[k]),
        });
        _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0b11_01_10_00)
    }
}

/// First-layer weights reordered for sparse input: `[input chunk of 4][output][4]`.
pub fn scramble_for_sparse(weights: &[i8], inputs: usize, outputs: usize) -> Vec<i8> {
    let mut scrambled = vec![0i8; weights.len()];
    for output in 0..outputs {
        for input in 0..inputs {
            let chunk = input / 4;
            scrambled[(chunk * outputs + output) * 4 + input % 4] =
                weights[output * inputs + input];
        }
    }
    scrambled
}

/// `biases + W x` for 16 outputs, skipping all-zero groups of four inputs. `scrambled` comes
/// from `scramble_for_sparse`; inputs must be at most 127.
pub fn sparse_affine_16(input: &[u8], scrambled: &[i8], biases: &[i32; 16]) -> [i32; 16] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if input.len().is_multiple_of(32)
        && input.len() <= SPARSE_MAX_INPUTS
        && scrambled.len() >= input.len() * 16
    {
        // SAFETY: AVX2 is enabled at compile time, the input length is a multiple of 32 and
        // the weights cover 16 outputs for every input.
        return unsafe { sparse_affine_16_avx2(input, scrambled, biases) };
    }
    let mut out = *biases;
    for (chunk, group) in input.as_chunks::<4>().0.iter().enumerate() {
        if *group == [0; 4] {
            continue;
        }
        for (o, sum) in out.iter_mut().enumerate() {
            let w = &scrambled[(chunk * 16 + o) * 4..(chunk * 16 + o) * 4 + 4];
            *sum += group
                .iter()
                .zip(w)
                .map(|(&x, &w)| i32::from(x) * i32::from(w))
                .sum::<i32>();
        }
    }
    out
}

const SPARSE_MAX_INPUTS: usize = 1024;
/// Independent sums the sparse layer keeps in flight, enough to cover dpbusd's latency.
const SPARSE_CHAINS: usize = 4;
const SPARSE_MAX_CHUNKS: usize = SPARSE_MAX_INPUTS / 4;

/// For every 8-bit mask, the positions of its set bits, padded with zeros.
const fn set_bit_positions() -> [[u16; 8]; 256] {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut count = 0;
        let mut bit = 0;
        while bit < 8 {
            if mask & (1 << bit) != 0 {
                table[mask][count] = bit as u16;
                count += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
}

static SET_BIT_POSITIONS: [[u16; 8]; 256] = set_bit_positions();

/// # Safety
/// AVX2 must be available, `input.len()` a multiple of 32 and at most `SPARSE_MAX_INPUTS`,
/// and `scrambled.len()` at least `16 * input.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
unsafe fn sparse_affine_16_avx2(input: &[u8], scrambled: &[i8], biases: &[i32; 16]) -> [i32; 16] {
    // Each block writes 8 entries at `count`, so keep 8 spare slots past the last chunk.
    let mut nonzero = [0u16; SPARSE_MAX_CHUNKS + 8];
    let mut count = 0usize;
    // SAFETY: block loads stay inside `input`; `count` is at most the number of chunks
    // seen so far (<= SPARSE_MAX_CHUNKS), so each 8-entry store fits in `nonzero`; every
    // nonzero chunk c reads weights c * 64 .. c * 64 + 64 inside `scrambled`; the caller
    // guarantees AVX2.
    unsafe {
        let zero = _mm256_setzero_si256();
        for block in 0..input.len() / 32 {
            let v = _mm256_loadu_si256(input.as_ptr().add(block * 32).cast());
            let zero_lanes = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero)));
            let mask = !zero_lanes as usize & 0xFF;
            let positions = _mm_loadu_si128(SET_BIT_POSITIONS[mask].as_ptr().cast());
            let chunks = _mm_add_epi16(_mm_set1_epi16((block * 8) as i16), positions);
            _mm_storeu_si128(nonzero.as_mut_ptr().add(count).cast(), chunks);
            count += mask.count_ones() as usize;
        }
        // Several chunks per step into separate sums, so each dpbusd need not wait for the
        // last; the sums meet at the end.
        let mut low = [_mm256_setzero_si256(); SPARSE_CHAINS];
        let mut high = [_mm256_setzero_si256(); SPARSE_CHAINS];
        low[0] = _mm256_loadu_si256(biases.as_ptr().cast());
        high[0] = _mm256_loadu_si256(biases.as_ptr().add(8).cast());
        let accumulate = |chunk: u16, low: &mut __m256i, high: &mut __m256i| {
            let chunk = usize::from(chunk);
            let x = _mm256_set1_epi32(input.as_ptr().add(chunk * 4).cast::<i32>().read_unaligned());
            let w = scrambled.as_ptr().add(chunk * 64);
            *low = dpbusd(*low, x, _mm256_loadu_si256(w.cast()));
            *high = dpbusd(*high, x, _mm256_loadu_si256(w.add(32).cast()));
        };
        let (groups, rest) = nonzero[..count].as_chunks::<SPARSE_CHAINS>();
        for group in groups {
            for (k, &chunk) in group.iter().enumerate() {
                accumulate(chunk, &mut low[k], &mut high[k]);
            }
        }
        for (k, &chunk) in rest.iter().enumerate() {
            accumulate(chunk, &mut low[k], &mut high[k]);
        }
        let low = low
            .into_iter()
            .reduce(|a, b| _mm256_add_epi32(a, b))
            .unwrap_or(low[0]);
        let high = high
            .into_iter()
            .reduce(|a, b| _mm256_add_epi32(a, b))
            .unwrap_or(high[0]);
        let mut out = [0i32; 16];
        _mm256_storeu_si256(out.as_mut_ptr().cast(), low);
        _mm256_storeu_si256(out.as_mut_ptr().add(8).cast(), high);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "stockfish-nnue")]
    #[test]
    fn simd_dot_product_matches_scalar_at_extreme_values() {
        let lengths = [32usize, 512, 37];
        for len in lengths {
            let input: Vec<u8> = (0..len)
                .map(|i| if i % 3 == 0 { 127 } else { (i * 7 % 128) as u8 })
                .collect();
            let weights: Vec<i8> = (0..len)
                .map(|i| match i % 4 {
                    0 => -128,
                    1 => 127,
                    _ => ((i * 13) % 256) as u8 as i8,
                })
                .collect();
            assert_eq!(
                dot_u8_i8(&input, &weights),
                dot_u8_i8_scalar(&input, &weights),
                "len {len}"
            );
        }
    }

    #[test]
    fn pairwise_product_matches_scalar_reference() {
        let first: Vec<i16> = (0..64).map(|i| (i * 37 % 600) as i16 - 200).collect();
        let second: Vec<i16> = (0..64).map(|i| (i * 53 % 700) as i16 - 250).collect();
        let ta: Vec<i16> = (0..64).map(|i| (i * 11 % 90) as i16 - 45).collect();
        let tb: Vec<i16> = (0..64).map(|i| (i * 17 % 80) as i16 - 40).collect();
        let cases = [(None, 254i16), (Some((ta.as_slice(), tb.as_slice())), 255)];
        for ((threats, clip), rounding) in cases
            .into_iter()
            .flat_map(|case| [PairwiseRounding::Down, PairwiseRounding::Nearest].map(|r| (case, r)))
        {
            let mut fast = [0u8; 64];
            pairwise_clipped_product(&first, &second, threats, clip, rounding, &mut fast);
            for j in 0..64 {
                let (mut a, mut b) = (first[j], second[j]);
                if let Some((ta, tb)) = threats {
                    a = a.wrapping_add(ta[j]);
                    b = b.wrapping_add(tb[j]);
                }
                let product = f64::from(a.clamp(0, clip)) * f64::from(b.clamp(0, clip)) / 512.0;
                let expected = match rounding {
                    PairwiseRounding::Down => product.floor(),
                    PairwiseRounding::Nearest => (product + 0.5).floor(),
                } as u8;
                assert_eq!(fast[j], expected, "lane {j}, {rounding:?}");
            }
        }
    }

    #[test]
    fn pairwise_with_rows_matches_summing_the_rows_first() {
        const N: usize = 128;
        let acc: [i16; N] = std::array::from_fn(|i| (i * 37 % 600) as i16 - 200);
        let rows: Vec<i16> = (0..N * 5).map(|i| (i * 29 % 160) as i16 - 80).collect();
        let adds = [4usize, 0, 2];
        for rounding in [PairwiseRounding::Down, PairwiseRounding::Nearest] {
            let mut fused = [0u8; N / 2];
            pairwise_with_rows(&acc, rows.as_slice(), &adds, 255, rounding, &mut fused);

            let mut summed = acc;
            update_rows(&mut summed, rows.as_slice(), &adds, &[]);
            let expected: Vec<u8> = (0..N / 2)
                .map(|j| pairwise_scalar(summed[j], summed[j + N / 2], 255, rounding))
                .collect();
            assert_eq!(fused.as_slice(), expected.as_slice(), "{rounding:?}");
        }
    }

    #[test]
    fn sparse_affine_matches_dense_dot_products() {
        const INPUTS: usize = 128;
        let input: Vec<u8> = (0..INPUTS)
            .map(|i| {
                if i % 3 == 0 || i / 4 % 5 == 0 {
                    0
                } else {
                    (i * 13 % 128) as u8
                }
            })
            .collect();
        let weights: Vec<i8> = (0..16 * INPUTS)
            .map(|i| ((i * 29) % 256) as u8 as i8)
            .collect();
        let biases: [i32; 16] = std::array::from_fn(|o| o as i32 * 100 - 700);

        let sparse = sparse_affine_16(&input, &scramble_for_sparse(&weights, INPUTS, 16), &biases);

        for o in 0..16 {
            let dense =
                biases[o] + dot_u8_i8_scalar(&input, &weights[o * INPUTS..(o + 1) * INPUTS]);
            assert_eq!(sparse[o], dense, "output {o}");
        }
    }
}
