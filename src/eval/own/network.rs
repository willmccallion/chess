//! The network's weights, read from the `quantised.bin` a bullet checkpoint saves, and its
//! output layer.

use super::threats::THREAT_INPUTS;
use crate::eval::simd::{OUTPUT_SUM_LANES, screlu_dot_with_rows};
use crate::types::Centipawns;
use std::fmt;
use std::path::Path;

/// Piece-square inputs per king bucket: own and enemy halves of 6 piece kinds × 64 squares.
pub const PIECE_SQUARE_INPUTS: usize = 768;
/// Each side's king square to its input bucket, for files a–d, rank 1 first; the board is
/// mirrored when the king is on e–h.
///
/// One bucket for now: mirroring alone helped on 59M positions (held-out loss 0.03548
/// against 0.03563), while four buckets overfit (0.03726).
pub const KING_BUCKET_LAYOUT: [usize; 32] = [0; 32];
pub const KING_BUCKETS: usize = bucket_count(&KING_BUCKET_LAYOUT);
/// Every king bucket's piece inputs, then the threat inputs.
pub const INPUTS: usize = PIECE_SQUARE_INPUTS * KING_BUCKETS + THREAT_INPUTS;
/// Width of each perspective's accumulator.
pub const HIDDEN: usize = 1024;
/// Output layers, one per band of piece counts.
pub const OUTPUT_BUCKETS: usize = 8;
/// Quantisation of the first layer's weights and biases.
pub const QA: i16 = 255;
/// Quantisation of the output weights.
pub const QB: i16 = 64;
const QA_I32: i32 = QA as i32;
const QB_I32: i32 = QB as i32;
/// Centipawns per unit of the network's output, the trainer's `eval_scale`. Chosen so the
/// network's centipawns match Stockfish 18's, which the search's margins were tuned for.
pub const EVAL_SCALE: i32 = 115;

/// The trainer clips input weights to ±0.99, so they quantise within ±QA.
const MAX_FEATURE_WEIGHT: i32 = QA_I32;
/// Bullet clips other weights to ±1.98, so they quantise within ±2 × their factor.
const MAX_BIAS_WEIGHT: i32 = 2 * QA_I32;
const MAX_OUTPUT_WEIGHT: i32 = 2 * QB_I32;
/// Most pieces on a board, each with its piece input and at most one threat input.
const MAX_ACTIVE_FEATURES: i32 = 2 * 32;
/// Keeps evaluations clear of the search's mate scores, which start near 22 000 cp.
const MAX_EVAL_CP: i32 = 20_000;

// The bias, every active feature and one feature added before its removal.
const _: () = assert!(
    MAX_BIAS_WEIGHT + (MAX_ACTIVE_FEATURES + 2) * MAX_FEATURE_WEIGHT <= i16::MAX as i32,
    "the accumulator can overflow i16"
);
const _: () = assert!(
    HIDDEN.is_multiple_of(OUTPUT_SUM_LANES),
    "the hidden layer must split into whole SIMD output tiles"
);
const _: () = assert!(
    QA_I32 as i64 * QA_I32 as i64 * MAX_OUTPUT_WEIGHT as i64 * OUTPUT_SUM_LANES as i64
        <= i32::MAX as i64,
    "an output chunk's sum can overflow i32"
);
const _: () = assert!(
    QA_I32 * MAX_OUTPUT_WEIGHT <= i16::MAX as i32,
    "a clipped activation times an output weight can overflow i16"
);

const WEIGHT_COUNT: usize = INPUTS * HIDDEN + HIDDEN + OUTPUT_BUCKETS * 2 * HIDDEN + OUTPUT_BUCKETS;
/// Bullet pads the quantised file to a multiple of 64 bytes.
const FILE_BYTES: usize = (WEIGHT_COUNT * 2).div_ceil(64) * 64;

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

/// One side's input to the output layer: its accumulator and the threat features to add
/// to it.
#[derive(Clone, Copy)]
pub struct Perspective<'a> {
    pub accumulator: &'a Column,
    pub threats: &'a [usize],
}

/// One bucket's output layer.
struct OutputLayer {
    /// Weights for the side to move's accumulator, then the other side's.
    weights: [Column; 2],
    bias: i32,
}

pub struct Network {
    /// What each input feature adds to an accumulator: `HIDDEN` values per feature, in
    /// feature order.
    feature_weights: Box<[i16]>,
    pub(super) feature_bias: Column,
    output_layers: Box<[OutputLayer]>,
}

#[derive(Debug)]
pub enum NetLoadError {
    Io(std::io::Error),
    /// The file is not a quantised network of this build's architecture.
    WrongSize {
        expected: usize,
        found: usize,
    },
    /// A weight is larger than bullet's clipping allows, so sums could overflow.
    WeightOutOfRange {
        layer: &'static str,
        value: i16,
    },
}

impl fmt::Display for NetLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::WrongSize { expected, found } => write!(
                f,
                "expected a {expected}-byte quantised ({INPUTS} -> {HIDDEN})x2 -> {OUTPUT_BUCKETS} network, found {found} bytes"
            ),
            Self::WeightOutOfRange { layer, value } => write!(
                f,
                "{layer} weight {value} is outside the range weight clipping allows"
            ),
        }
    }
}

/// Little-endian `i16`s read in file order.
struct Values<'a> {
    pairs: std::slice::Iter<'a, [u8; 2]>,
    file_bytes: usize,
}

impl Values<'_> {
    fn next_bounded(&mut self, layer: &'static str, bound: i32) -> Result<i16, NetLoadError> {
        let &bytes = self.pairs.next().ok_or(NetLoadError::WrongSize {
            expected: FILE_BYTES,
            found: self.file_bytes,
        })?;
        let value = i16::from_le_bytes(bytes);
        if i32::from(value).abs() > bound {
            return Err(NetLoadError::WeightOutOfRange { layer, value });
        }
        Ok(value)
    }

    fn column(&mut self, layer: &'static str, bound: i32) -> Result<Column, NetLoadError> {
        let mut column = Column::ZERO;
        for value in &mut column.0 {
            *value = self.next_bounded(layer, bound)?;
        }
        Ok(column)
    }
}

impl Network {
    pub fn load(path: &Path) -> Result<Self, NetLoadError> {
        let bytes = std::fs::read(path).map_err(NetLoadError::Io)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetLoadError> {
        if bytes.len() != FILE_BYTES {
            return Err(NetLoadError::WrongSize {
                expected: FILE_BYTES,
                found: bytes.len(),
            });
        }
        let mut values = Values {
            pairs: bytes.as_chunks::<2>().0.iter(),
            file_bytes: bytes.len(),
        };
        let feature_weights = (0..INPUTS * HIDDEN)
            .map(|_| values.next_bounded("feature", MAX_FEATURE_WEIGHT))
            .collect::<Result<_, _>>()?;
        let feature_bias = values.column("feature bias", MAX_BIAS_WEIGHT)?;
        // Bullet writes every bucket's weights, bucket by bucket, before any bias.
        let output_weights = (0..OUTPUT_BUCKETS)
            .map(|_| {
                Ok([
                    values.column("output", MAX_OUTPUT_WEIGHT)?,
                    values.column("output", MAX_OUTPUT_WEIGHT)?,
                ])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output_layers = output_weights
            .into_iter()
            .map(|weights| {
                let bias = values.next_bounded("output bias", MAX_OUTPUT_WEIGHT * QA_I32)?;
                Ok(OutputLayer {
                    weights,
                    bias: i32::from(bias),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            feature_weights,
            feature_bias,
            output_layers,
        })
    }

    pub(super) fn feature_weights(&self) -> &[i16] {
        &self.feature_weights
    }

    /// Centipawns for the side to move, from its perspective and the other side's.
    pub fn output(&self, us: Perspective, them: Perspective, bucket: OutputBucket) -> Centipawns {
        let layer = &self.output_layers[bucket.index()];
        let sum = self.perspective_sum(us, &layer.weights[0])
            + self.perspective_sum(them, &layer.weights[1]);
        let output = sum / i64::from(QA_I32) + i64::from(layer.bias);
        let cp = output * i64::from(EVAL_SCALE) / i64::from(QA_I32 * QB_I32);
        Centipawns::new(cp.clamp(-i64::from(MAX_EVAL_CP), i64::from(MAX_EVAL_CP)) as i32)
    }

    /// `Σ SCReLU(activation) × weight` over one perspective's accumulator and threats.
    fn perspective_sum(&self, side: Perspective, weights: &Column) -> i64 {
        screlu_dot_with_rows(
            &side.accumulator.0,
            self.feature_weights(),
            side.threats,
            &weights.0,
            QA,
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A file in bullet's layout from the given layer values, padded as bullet pads it.
    pub fn net_bytes(
        feature: impl Fn(usize, usize) -> i16,
        bias: impl Fn(usize) -> i16,
        output: impl Fn(usize, usize) -> i16,
        output_bias: impl Fn(usize) -> i16,
    ) -> Vec<u8> {
        let mut values = Vec::with_capacity(WEIGHT_COUNT);
        for input in 0..INPUTS {
            values.extend((0..HIDDEN).map(|h| feature(input, h)));
        }
        values.extend((0..HIDDEN).map(bias));
        for bucket in 0..OUTPUT_BUCKETS {
            values.extend((0..2 * HIDDEN).map(|h| output(bucket, h)));
        }
        values.extend((0..OUTPUT_BUCKETS).map(output_bias));
        let mut bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes.resize(FILE_BYTES, 0);
        bytes
    }

    #[test]
    fn a_file_of_the_wrong_size_is_rejected() {
        let mut bytes = net_bytes(|_, _| 0, |_| 0, |_, _| 0, |_| 0);
        bytes.truncate(FILE_BYTES - 64);

        let result = Network::from_bytes(&bytes);

        assert!(matches!(result, Err(NetLoadError::WrongSize { .. })));
    }

    #[test]
    fn weights_beyond_the_clipping_range_are_rejected() {
        let bytes = net_bytes(
            |input, _| if input == 5 { 600 } else { 0 },
            |_| 0,
            |_, _| 0,
            |_| 0,
        );

        let result = Network::from_bytes(&bytes);

        assert!(matches!(
            result,
            Err(NetLoadError::WeightOutOfRange { value: 600, .. })
        ));
    }

    const BUCKET: usize = 5;

    pub fn without_threats(accumulator: &Column) -> Perspective<'_> {
        Perspective {
            accumulator,
            threats: &[],
        }
    }

    /// Bucket `BUCKET` has output weights 64 on our side and -32 on theirs and bias 1000;
    /// every other bucket is zero.
    fn net_with_one_live_bucket() -> Network {
        let output = |bucket, h| match (bucket, h < HIDDEN) {
            (BUCKET, true) => 64,
            (BUCKET, false) => -32,
            _ => 0,
        };
        let output_bias = |bucket| if bucket == BUCKET { 1000 } else { 0 };
        Network::from_bytes(&net_bytes(|_, _| 0, |_| 0, output, output_bias)).unwrap()
    }

    #[test]
    fn the_output_follows_bullets_quantised_inference() {
        let net = net_with_one_live_bucket();
        let mut us = Column::ZERO;
        let mut them = Column::ZERO;
        us.0[0] = 255;
        us.0[1] = 300;
        us.0[2] = -40;
        them.0[0] = 100;

        let cp = net.output(
            without_threats(&us),
            without_threats(&them),
            OutputBucket(BUCKET),
        );

        let sum = 2 * 255 * 255 * 64 - 100 * 100 * 32;
        let expected = (sum / QA_I32 + 1000) * EVAL_SCALE / (QA_I32 * QB_I32);
        assert_eq!(cp, Centipawns::new(expected));
    }

    #[test]
    fn each_bucket_uses_its_own_weights_and_bias() {
        let net = net_with_one_live_bucket();
        let mut us = Column::ZERO;
        us.0[0] = 255;

        let live = net.output(
            without_threats(&us),
            without_threats(&Column::ZERO),
            OutputBucket(BUCKET),
        );
        let other = net.output(
            without_threats(&us),
            without_threats(&Column::ZERO),
            OutputBucket(BUCKET - 1),
        );

        assert_ne!(live, Centipawns::ZERO);
        assert_eq!(other, Centipawns::ZERO);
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
