//! The network's weights, read from the `quantised.bin` a bullet checkpoint saves, and the
//! layers after its accumulators: each side's piece and threat accumulators, summed and
//! clipped, are halved and the halves multiplied into 8-bit activations, which a stack of
//! small layers chosen by piece count turns into the evaluation.

use crate::eval::full_threats::THREAT_DIMENSIONS;
use crate::eval::layer_simd::{
    PairwiseRounding, pairwise_clipped_product, scramble_for_sparse, sparse_affine_16,
};
use crate::types::Centipawns;
use std::fmt;
use std::path::Path;

/// Piece-square inputs per king bucket: own and enemy halves of 6 piece kinds × 64 squares.
pub const PIECE_SQUARE_INPUTS: usize = 768;
/// Each side's king square to its input bucket, for files a–d, rank 1 first.
///
/// The board is mirrored when the king is on e–h. Each square of the first two ranks has
/// its own bucket; further up, pairs of files share one, and pairs of ranks from the fifth.
#[rustfmt::skip]
pub const KING_BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];
pub const KING_BUCKETS: usize = bucket_count(&KING_BUCKET_LAYOUT);
/// Every king bucket's piece inputs.
pub const PIECE_INPUTS: usize = PIECE_SQUARE_INPUTS * KING_BUCKETS;
/// One input per attacker-target pair, shared by every king bucket.
pub const THREAT_INPUTS: usize = THREAT_DIMENSIONS;
/// Width of each perspective's accumulator.
pub const HIDDEN: usize = 1024;
/// Activations per perspective: one product for each pair of accumulator halves.
pub const PAIRS: usize = HIDDEN / 2;
/// Inputs of the first layer after the accumulators: both perspectives' activations.
pub const L1_INPUTS: usize = 2 * PAIRS;
/// Neurons of the layers after the accumulators.
pub const L1: usize = 16;
pub const L2: usize = 32;
/// Layer stacks, one per band of piece counts.
pub const OUTPUT_BUCKETS: usize = 8;
/// Quantisation of the first layer's weights and biases.
pub const QA: i16 = 255;
/// Quantisation of the weights of the first layer after the accumulators.
pub const Q_L1: i16 = 64;
const QA_I32: i32 = QA as i32;
/// Centipawns per unit of the network's output. Chosen so the network's centipawns match
/// Stockfish 18's, which the search's margins were tuned for.
pub const EVAL_SCALE: i32 = 115;

/// The pairwise product is stored as `clip(a) × clip(b) / 512`, rounded, so a stored activation
/// times this is the product of the two halves as fractions of `QA`.
const PAIRWISE_SHIFT: f32 = 512.0;
/// Turns an 8-bit layer sum back into the float the trainer computed.
const L1_DEQUANTISE: f32 = PAIRWISE_SHIFT / (QA_I32 * QA_I32 * Q_L1 as i32) as f32;

/// The trainer clips each bucket's input weights and the factoriser it folds into them to
/// ±0.95 apiece, so a merged weight is within ±1.9, which quantises within ±485.
const MAX_FEATURE_WEIGHT: i32 = 485;
/// The trainer clips threat weights to ±127 / 255, so they quantise within an i8's range
/// without its lone -128.
const MAX_THREAT_WEIGHT: i8 = 127;
/// Bullet clips other weights to ±1.98, so they quantise within ±2 × their factor.
const MAX_BIAS_WEIGHT: i32 = 2 * QA_I32;
/// Most pieces on a board, each with its piece input.
const MAX_ACTIVE_FEATURES: i32 = 32;
/// Most threat inputs a game's position can have: no piece attacks more than 8 others, as
/// a slider stops at the first piece on each of its rays.
pub const MAX_ACTIVE_THREATS: usize = 8 * 32;
/// Keeps evaluations clear of the search's mate scores, which start near 22 000 cp.
const MAX_EVAL_CP: i32 = 20_000;

// The bias, every active feature and one feature added before its removal.
const _: () = assert!(
    MAX_BIAS_WEIGHT + (MAX_ACTIVE_FEATURES + 2) * MAX_FEATURE_WEIGHT <= i16::MAX as i32,
    "the piece accumulator can overflow i16"
);
// Every active threat and one added before its removal; threats carry no bias.
const _: () = assert!(
    (MAX_ACTIVE_THREATS as i32 + 1) * MAX_THREAT_WEIGHT as i32 <= i16::MAX as i32,
    "the threat accumulator can overflow i16"
);
const _: () = assert!(L1 == 16, "the sparse kernel computes exactly 16 outputs");
const _: () = assert!(
    PAIRS.is_multiple_of(32),
    "the pairwise kernel works in blocks of 32 activations"
);

const FILE_BYTES: usize = (PIECE_INPUTS * HIDDEN * 2
    + THREAT_INPUTS * HIDDEN
    + HIDDEN * 2
    + OUTPUT_BUCKETS * L1 * L1_INPUTS
    + 4 * OUTPUT_BUCKETS * (L1 + L2 * L1 + L2 + L2 + 1))
    .div_ceil(64)
    * 64;

const fn bucket_count(layout: &[usize]) -> usize {
    let mut highest = 0;
    let mut i = 0;
    while i < layout.len() {
        if layout[i] > highest {
            highest = layout[i];
        }
        i += 1;
    }
    highest + 1
}

/// One accumulator's worth of values: a column of the first layer, its biases, or the sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Column(pub [i16; HIDDEN]);

impl Column {
    pub const ZERO: Self = Self([0; HIDDEN]);
}

/// Which output layer evaluates a position, chosen by its piece count as bullet's
/// `MaterialCount` chooses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputBucket(usize);

impl OutputBucket {
    /// Piece counts per bucket, so 32 pieces span them all.
    const PIECES_PER_BUCKET: u32 = 32_u32.div_ceil(OUTPUT_BUCKETS as u32);

    /// The bucket for a position with `pieces` on the board, kings included. Positions with
    /// more pieces than a game can have share the last bucket.
    pub fn for_pieces(pieces: u32) -> Self {
        let bucket = pieces.saturating_sub(2) / Self::PIECES_PER_BUCKET;
        Self((bucket as usize).min(OUTPUT_BUCKETS - 1))
    }

    pub const fn index(self) -> usize {
        self.0
    }
}

/// One side's input to the output layer: the sums of its piece inputs and of its threat
/// inputs.
#[derive(Clone, Copy)]
pub struct Perspective<'a> {
    pub pieces: &'a Column,
    pub threats: &'a Column,
}

/// One piece-count band's layers after the accumulators.
struct LayerStack {
    /// First-layer weights in the layout `sparse_affine_16` reads.
    l1_weights: Box<[i8]>,
    l1_bias: [f32; L1],
    /// Input by input, so each input's contribution to every output is one vector step.
    l2_weights_by_input: [[f32; L2]; L1],
    l2_bias: [f32; L2],
    l3_weights: [f32; L2],
    l3_bias: f32,
}

impl LayerStack {
    /// The network's output, in units of the logistic its training targets used.
    fn forward(&self, activations: &[u8; L1_INPUTS]) -> f32 {
        let sums = sparse_affine_16(activations, &self.l1_weights, &[0; L1]);
        let hidden: [f32; L1] =
            std::array::from_fn(|i| screlu(sums[i] as f32 * L1_DEQUANTISE + self.l1_bias[i]));
        let mut sums = self.l2_bias;
        for (&input, weights) in hidden.iter().zip(&self.l2_weights_by_input) {
            for (sum, &weight) in sums.iter_mut().zip(weights) {
                *sum += input * weight;
            }
        }
        dot(&self.l3_weights, &sums.map(screlu)) + self.l3_bias
    }
}

/// Bullet's `SCReLU`: clipped to [0, 1] and squared.
fn screlu(x: f32) -> f32 {
    let clipped = x.clamp(0.0, 1.0);
    clipped * clipped
}

/// Lanes of independent partial sums in `dot`, one vector register's worth.
const DOT_LANES: usize = 8;
const _: () = assert!(L2.is_multiple_of(DOT_LANES), "dot sums whole vectors");

/// Summed in `DOT_LANES` independent lanes, so the adds need not wait on one another.
fn dot(a: &[f32; L2], b: &[f32; L2]) -> f32 {
    let mut lanes = [0.0; DOT_LANES];
    for (a, b) in a
        .as_chunks::<DOT_LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<DOT_LANES>().0)
    {
        for ((lane, &x), &y) in lanes.iter_mut().zip(a).zip(b) {
            *lane += x * y;
        }
    }
    lanes.iter().sum()
}

/// Both perspectives' activations, aligned for SIMD loads.
#[repr(C, align(64))]
struct Activations([u8; L1_INPUTS]);

pub struct Network {
    /// What each piece input adds to an accumulator: `HIDDEN` values per input, in input
    /// order.
    feature_weights: Box<[i16]>,
    /// What each threat input adds to a threat accumulator, laid out likewise.
    threat_weights: Box<[i8]>,
    pub(super) feature_bias: Column,
    layer_stacks: Box<[LayerStack]>,
}

#[derive(Debug)]
pub enum NetLoadError {
    Io(std::io::Error),
    /// The file is not a quantised network of this build's architecture.
    WrongSize {
        expected: usize,
        found: usize,
    },
    /// A weight is larger than the trainer's clipping allows, so sums could overflow.
    WeightOutOfRange {
        layer: &'static str,
        value: i16,
    },
    /// A float weight is infinite or not a number.
    NotFinite {
        layer: &'static str,
    },
}

impl fmt::Display for NetLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::WrongSize { expected, found } => write!(
                f,
                "expected a {expected}-byte quantised ({PIECE_INPUTS} + {THREAT_INPUTS} -> \
                 {HIDDEN})x2 -> {L1} -> {L2} -> 1 network with {OUTPUT_BUCKETS} buckets, found \
                 {found} bytes"
            ),
            Self::WeightOutOfRange { layer, value } => write!(
                f,
                "{layer} weight {value} is outside the range weight clipping allows"
            ),
            Self::NotFinite { layer } => write!(f, "a {layer} weight is not a finite number"),
        }
    }
}

/// Little-endian values read in file order.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl Reader<'_> {
    const fn take<const N: usize>(&mut self) -> [u8; N] {
        let (value, rest) = self.bytes.split_at(N);
        self.bytes = rest;
        let mut array = [0; N];
        array.copy_from_slice(value);
        array
    }

    fn i16_within(&mut self, layer: &'static str, bound: i32) -> Result<i16, NetLoadError> {
        let value = i16::from_le_bytes(self.take());
        if i32::from(value).abs() > bound {
            return Err(NetLoadError::WeightOutOfRange { layer, value });
        }
        Ok(value)
    }

    const fn i8(&mut self) -> i8 {
        i8::from_le_bytes(self.take())
    }

    fn i8_within(&mut self, layer: &'static str, bound: i8) -> Result<i8, NetLoadError> {
        let value = self.i8();
        if value.unsigned_abs() > bound.unsigned_abs() {
            return Err(NetLoadError::WeightOutOfRange {
                layer,
                value: value.into(),
            });
        }
        Ok(value)
    }

    const fn f32(&mut self, layer: &'static str) -> Result<f32, NetLoadError> {
        let value = f32::from_le_bytes(self.take());
        if !value.is_finite() {
            return Err(NetLoadError::NotFinite { layer });
        }
        Ok(value)
    }

    fn f32s<const N: usize>(&mut self, layer: &'static str) -> Result<[f32; N], NetLoadError> {
        let mut values = [0.0; N];
        for value in &mut values {
            *value = self.f32(layer)?;
        }
        Ok(values)
    }
}

impl Network {
    pub fn load(path: &Path) -> Result<Self, NetLoadError> {
        let bytes = std::fs::read(path).map_err(NetLoadError::Io)?;
        Self::from_bytes(&bytes)
    }

    /// Reads a network from bullet's layout: every layer's weights for all buckets, then
    /// its biases, layer by layer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetLoadError> {
        if bytes.len() != FILE_BYTES {
            return Err(NetLoadError::WrongSize {
                expected: FILE_BYTES,
                found: bytes.len(),
            });
        }
        let mut reader = Reader { bytes };
        let feature_weights = (0..PIECE_INPUTS * HIDDEN)
            .map(|_| reader.i16_within("feature", MAX_FEATURE_WEIGHT))
            .collect::<Result<_, _>>()?;
        let threat_weights = (0..THREAT_INPUTS * HIDDEN)
            .map(|_| reader.i8_within("threat", MAX_THREAT_WEIGHT))
            .collect::<Result<_, _>>()?;
        let mut feature_bias = Column::ZERO;
        for value in &mut feature_bias.0 {
            *value = reader.i16_within("feature bias", MAX_BIAS_WEIGHT)?;
        }
        let l1_weights: Vec<Vec<i8>> = (0..OUTPUT_BUCKETS)
            .map(|_| (0..L1 * L1_INPUTS).map(|_| reader.i8()).collect())
            .collect();
        let l1_biases = (0..OUTPUT_BUCKETS)
            .map(|_| reader.f32s::<L1>("layer 1 bias"))
            .collect::<Result<Vec<_>, _>>()?;
        let l2_weights = (0..OUTPUT_BUCKETS)
            .map(|_| {
                let mut rows = [[0.0; L1]; L2];
                for row in &mut rows {
                    *row = reader.f32s("layer 2")?;
                }
                Ok(rows)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let l2_biases = (0..OUTPUT_BUCKETS)
            .map(|_| reader.f32s::<L2>("layer 2 bias"))
            .collect::<Result<Vec<_>, _>>()?;
        let l3_weights = (0..OUTPUT_BUCKETS)
            .map(|_| reader.f32s::<L2>("output"))
            .collect::<Result<Vec<_>, _>>()?;
        let l3_biases = reader.f32s::<OUTPUT_BUCKETS>("output bias")?;
        let layer_stacks = (0..OUTPUT_BUCKETS)
            .map(|b| LayerStack {
                l1_weights: scramble_for_sparse(&l1_weights[b], L1_INPUTS, L1).into(),
                l1_bias: l1_biases[b],
                l2_weights_by_input: std::array::from_fn(|i| {
                    std::array::from_fn(|o| l2_weights[b][o][i])
                }),
                l2_bias: l2_biases[b],
                l3_weights: l3_weights[b],
                l3_bias: l3_biases[b],
            })
            .collect();
        Ok(Self {
            feature_weights,
            threat_weights,
            feature_bias,
            layer_stacks,
        })
    }

    pub(super) fn feature_weights(&self) -> &[i16] {
        &self.feature_weights
    }

    pub(super) fn threat_weights(&self) -> &[i8] {
        &self.threat_weights
    }

    /// Centipawns for the side to move, from its perspective and the other side's.
    pub fn output(&self, us: Perspective, them: Perspective, bucket: OutputBucket) -> Centipawns {
        let mut activations = Activations([0; L1_INPUTS]);
        let (ours, theirs) = activations.0.split_at_mut(PAIRS);
        Self::activate(us, ours);
        Self::activate(them, theirs);
        let output = self.layer_stacks[bucket.index()].forward(&activations.0);
        let cp = (output * EVAL_SCALE as f32).round() as i32;
        Centipawns::new(cp.clamp(-MAX_EVAL_CP, MAX_EVAL_CP))
    }

    /// One perspective's 8-bit activations: its piece and threat sums added, clipped, and
    /// each of the first half's values multiplied by its twin in the second.
    fn activate(side: Perspective, out: &mut [u8]) {
        let (pieces, threats) = (&side.pieces.0, &side.threats.0);
        pairwise_clipped_product(
            &pieces[..PAIRS],
            &pieces[PAIRS..],
            Some((&threats[..PAIRS], &threats[PAIRS..])),
            QA,
            PairwiseRounding::Nearest,
            out,
        );
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// One bucket's layers after the accumulators, as floats and 8-bit weights.
    #[derive(Clone)]
    pub struct StackWeights {
        /// Row by row: `L1` rows of `L1_INPUTS` weights.
        pub l1: Vec<i8>,
        pub l1_bias: [f32; L1],
        pub l2: [[f32; L1]; L2],
        pub l2_bias: [f32; L2],
        pub l3: [f32; L2],
        pub l3_bias: f32,
    }

    impl StackWeights {
        pub fn zero() -> Self {
            Self {
                l1: vec![0; L1 * L1_INPUTS],
                l1_bias: [0.0; L1],
                l2: [[0.0; L1]; L2],
                l2_bias: [0.0; L2],
                l3: [0.0; L2],
                l3_bias: 0.0,
            }
        }
    }

    /// Weights of the inputs and the accumulator bias, each a function of the input and the
    /// accumulator lane it feeds.
    #[derive(Clone, Copy)]
    pub struct FirstLayer {
        pub feature: fn(usize, usize) -> i16,
        pub threat: fn(usize, usize) -> i8,
        pub bias: fn(usize) -> i16,
    }

    impl FirstLayer {
        pub const ZERO: Self = Self {
            feature: |_, _| 0,
            threat: |_, _| 0,
            bias: |_| 0,
        };
    }

    /// A file in bullet's layout from the given values, padded as bullet pads it.
    pub fn net_bytes(first: FirstLayer, stack: impl Fn(usize) -> StackWeights) -> Vec<u8> {
        let stacks: Vec<StackWeights> = (0..OUTPUT_BUCKETS).map(stack).collect();
        let mut bytes = Vec::with_capacity(FILE_BYTES);
        for input in 0..PIECE_INPUTS {
            bytes.extend((0..HIDDEN).flat_map(|h| (first.feature)(input, h).to_le_bytes()));
        }
        for input in 0..THREAT_INPUTS {
            bytes.extend((0..HIDDEN).flat_map(|h| (first.threat)(input, h).to_le_bytes()));
        }
        bytes.extend((0..HIDDEN).flat_map(|h| (first.bias)(h).to_le_bytes()));
        let floats = |bytes: &mut Vec<u8>, values: &[f32]| {
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        };
        bytes.extend(
            stacks
                .iter()
                .flat_map(|s| s.l1.iter().map(|&w| w.to_le_bytes()[0])),
        );
        for s in &stacks {
            floats(&mut bytes, &s.l1_bias);
        }
        for s in &stacks {
            floats(&mut bytes, s.l2.as_flattened());
        }
        for s in &stacks {
            floats(&mut bytes, &s.l2_bias);
        }
        for s in &stacks {
            floats(&mut bytes, &s.l3);
        }
        let l3_biases: Vec<f32> = stacks.iter().map(|s| s.l3_bias).collect();
        floats(&mut bytes, &l3_biases);
        bytes.resize(FILE_BYTES, 0);
        bytes
    }

    /// The trainer's float forward pass of `stack` on accumulators `us` and `them`.
    fn float_output(us: &Column, them: &Column, stack: &StackWeights) -> f32 {
        let pairwise = |column: &Column| -> Vec<f32> {
            let clip = |v: i16| f32::from(v.clamp(0, QA)) / f32::from(QA);
            (0..PAIRS)
                .map(|j| clip(column.0[j]) * clip(column.0[j + PAIRS]))
                .collect()
        };
        let input: Vec<f32> = pairwise(us).into_iter().chain(pairwise(them)).collect();
        let hidden1: Vec<f32> = (0..L1)
            .map(|o| {
                let row = &stack.l1[o * L1_INPUTS..(o + 1) * L1_INPUTS];
                let sum: f32 = row
                    .iter()
                    .zip(&input)
                    .map(|(&w, x)| f32::from(w) / f32::from(Q_L1) * x)
                    .sum();
                screlu(sum + stack.l1_bias[o])
            })
            .collect();
        let hidden2: Vec<f32> = (0..L2)
            .map(|o| {
                let sum: f32 = stack.l2[o].iter().zip(&hidden1).map(|(w, x)| w * x).sum();
                screlu(sum + stack.l2_bias[o])
            })
            .collect();
        stack
            .l3
            .iter()
            .zip(&hidden2)
            .map(|(w, x)| w * x)
            .sum::<f32>()
            + stack.l3_bias
    }

    /// A stack whose every layer passes on enough signal to tell inputs apart.
    pub fn varied_stack(seed: usize) -> StackWeights {
        let mut stack = StackWeights::zero();
        for (i, w) in stack.l1.iter_mut().enumerate() {
            *w = ((i * 37 + seed * 11) % 61) as i8 - 30;
        }
        stack.l1_bias = std::array::from_fn(|i| 0.05 * i as f32 - 0.3);
        stack.l2 = std::array::from_fn(|o| {
            std::array::from_fn(|i| ((o * 7 + i * 3) % 9) as f32 * 0.1 - 0.4)
        });
        stack.l2_bias = std::array::from_fn(|o| 0.02 * o as f32);
        stack.l3 = std::array::from_fn(|i| (i % 5) as f32 * 0.3 - 0.5);
        stack.l3_bias = 0.1 * seed as f32;
        stack
    }

    #[test]
    fn a_file_of_the_wrong_size_is_rejected() {
        let mut bytes = net_bytes(FirstLayer::ZERO, |_| StackWeights::zero());
        bytes.truncate(FILE_BYTES - 64);

        let result = Network::from_bytes(&bytes);

        assert!(matches!(result, Err(NetLoadError::WrongSize { .. })));
    }

    #[test]
    fn feature_weights_beyond_the_clipping_range_are_rejected() {
        let bytes = net_bytes(
            FirstLayer {
                feature: |input, _| if input == 5 { 600 } else { 0 },
                ..FirstLayer::ZERO
            },
            |_| StackWeights::zero(),
        );

        let result = Network::from_bytes(&bytes);

        assert!(matches!(
            result,
            Err(NetLoadError::WeightOutOfRange { value: 600, .. })
        ));
    }

    #[test]
    fn a_threat_weight_of_minus_128_is_rejected() {
        let bytes = net_bytes(
            FirstLayer {
                threat: |input, h| if (input, h) == (9, 3) { -128 } else { 127 },
                ..FirstLayer::ZERO
            },
            |_| StackWeights::zero(),
        );

        let result = Network::from_bytes(&bytes);

        assert!(matches!(
            result,
            Err(NetLoadError::WeightOutOfRange { value: -128, .. })
        ));
    }

    #[test]
    fn a_float_weight_that_is_not_a_number_is_rejected() {
        let mut broken = StackWeights::zero();
        broken.l2[3][4] = f32::NAN;
        let bytes = net_bytes(FirstLayer::ZERO, |b| {
            if b == 2 {
                broken.clone()
            } else {
                StackWeights::zero()
            }
        });

        let result = Network::from_bytes(&bytes);

        assert!(matches!(result, Err(NetLoadError::NotFinite { .. })));
    }

    #[test]
    fn the_output_matches_the_trainers_float_inference() {
        let stacks: Vec<StackWeights> = (0..OUTPUT_BUCKETS).map(varied_stack).collect();
        let net = Network::from_bytes(&net_bytes(FirstLayer::ZERO, |b| stacks[b].clone())).unwrap();
        let us = Column(std::array::from_fn(|i| ((i * 97) % 400) as i16 - 60));
        let them = Column(std::array::from_fn(|i| ((i * 53) % 330) as i16 - 40));

        for bucket in [0, 5] {
            let cp = net.output(
                without_threats(&us),
                without_threats(&them),
                OutputBucket(bucket),
            );

            let expected = float_output(&us, &them, &stacks[bucket]) * EVAL_SCALE as f32;
            let gap = (cp.get() as f32 - expected).abs();
            assert!(
                gap <= 3.0,
                "bucket {bucket}: engine {cp:?}, float {expected}"
            );
        }
    }

    #[test]
    fn threat_sums_are_added_to_piece_sums_before_clipping() {
        let stacks: Vec<StackWeights> = (0..OUTPUT_BUCKETS).map(varied_stack).collect();
        let net = Network::from_bytes(&net_bytes(FirstLayer::ZERO, |b| stacks[b].clone())).unwrap();
        let pieces = Column(std::array::from_fn(|i| ((i * 97) % 400) as i16 - 60));
        let threats = Column(std::array::from_fn(|i| ((i * 31) % 300) as i16 - 150));
        let summed = Column(std::array::from_fn(|i| pieces.0[i] + threats.0[i]));
        let them = Column(std::array::from_fn(|i| ((i * 53) % 330) as i16 - 40));
        let bucket = OutputBucket(3);

        let split = net.output(
            Perspective {
                pieces: &pieces,
                threats: &threats,
            },
            without_threats(&them),
            bucket,
        );

        let whole = net.output(without_threats(&summed), without_threats(&them), bucket);
        assert_eq!(split, whole);
        assert_ne!(
            split,
            net.output(without_threats(&pieces), without_threats(&them), bucket)
        );
    }

    #[test]
    fn each_bucket_uses_its_own_layers() {
        let net = Network::from_bytes(&net_bytes(FirstLayer::ZERO, |b| {
            let mut stack = StackWeights::zero();
            stack.l3_bias = b as f32;
            stack
        }))
        .unwrap();

        let outputs: Vec<i32> = (0..OUTPUT_BUCKETS)
            .map(|b| {
                net.output(
                    without_threats(&Column::ZERO),
                    without_threats(&Column::ZERO),
                    OutputBucket(b),
                )
                .get()
            })
            .collect();

        let expected: Vec<i32> = (0..OUTPUT_BUCKETS).map(|b| b as i32 * EVAL_SCALE).collect();
        assert_eq!(outputs, expected);
    }

    pub const fn without_threats(pieces: &Column) -> Perspective<'_> {
        Perspective {
            pieces,
            threats: &Column::ZERO,
        }
    }

    #[test]
    fn buckets_split_piece_counts_as_bullets_material_count_does() {
        let buckets: Vec<usize> = [2, 5, 6, 17, 29, 32]
            .map(|pieces| OutputBucket::for_pieces(pieces).index())
            .to_vec();

        assert_eq!(buckets, [0, 0, 1, 3, 6, 7]);
    }

    #[test]
    fn more_pieces_than_a_game_allows_use_the_last_bucket() {
        assert_eq!(OutputBucket::for_pieces(64).index(), OUTPUT_BUCKETS - 1);
    }
}
