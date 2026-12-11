//! The network bullet trains, built in one place so training and `check-net` agree on it.
//! The architecture and quantisation come from `chess::eval::own`, so a checkpoint's
//! `quantised.bin` loads with `--eval own --own-net`.

pub mod binpack;
mod inputs;

pub use inputs::{
    FACTORISER_OFFSET, PIECE_TRAINING_INPUTS, PiecesAndThreats, THREAT_OFFSET, TRAINING_INPUTS,
};

use bullet::game::outputs::MaterialCount;
use bullet::nn::InitSettings;
use bullet::nn::optimiser::{AdamW, AdamWOptimiser, AdamWParams};
use bullet::trainer::save::SavedFormat;
use bullet::value::{ValueTrainer, ValueTrainerBuilder};
use chess::eval::own::{HIDDEN, L1, L1_INPUTS, L2, OUTPUT_BUCKETS, PAIRS, Q_L1, QA, THREAT_INPUTS};

pub type Network = ValueTrainer<AdamWOptimiser, PiecesAndThreats, MaterialCount<OUTPUT_BUCKETS>>;

/// Clipping for the piece weights, the factoriser's included, so that a bucket's weight
/// plus the factoriser's stays within the ±1.9 the engine's accumulator bounds assume.
const INPUT_WEIGHT_LIMIT: f32 = 0.95;
/// Clipping for the threat weights, so that they quantise into an i8 without its -128.
const THREAT_WEIGHT_LIMIT: f32 = 127.0 / QA as f32;
/// Roughly how many inputs a position activates: a piece input and its factoriser twin
/// per piece, and twenty or so threats.
const ACTIVE_INPUTS: usize = 84;

/// The engine's piece weights from the trained ones: the factoriser's weights added to
/// every king bucket's, and dropped. Weights are input by input, `HIDDEN` each, as bullet
/// stores them.
pub fn fold_factoriser(weights: &[f32]) -> Vec<f32> {
    let (bucketed, factoriser) = weights.split_at(FACTORISER_OFFSET * HIDDEN);
    let shared = factoriser.iter().cycle();
    bucketed
        .iter()
        .zip(shared)
        .map(|(weight, shared)| weight + shared)
        .collect()
}

/// A freshly initialised network, saving checkpoints in the engine's format: the piece
/// weights and biases quantised to i16, the threat weights and the next layer to i8, and
/// the small layers after as floats. Every layer after the accumulators is stored output
/// row by output row.
pub fn network() -> Network {
    let mut network = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(PiecesAndThreats::default())
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|_, weights| fold_factoriser(&weights))
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0t").round().quantise::<i8>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w")
                .transpose()
                .round()
                .quantise::<i8>(Q_L1),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // Scaled for the inputs a position activates, not every input there is.
            let init = || InitSettings::Normal {
                mean: 0.0,
                stdev: (2.0 / ACTIVE_INPUTS as f32).sqrt(),
            };
            let piece_weights = builder.new_weights("l0w", (HIDDEN, PIECE_TRAINING_INPUTS), init());
            let threat_weights = builder.new_weights("l0t", (HIDDEN, THREAT_INPUTS), init());
            let l0b = builder.new_weights("l0b", (HIDDEN, 1), InitSettings::Zeroed);
            // Both tensors as one, input by input, so one sparse product reads them all.
            let l0w = piece_weights
                .reshape((HIDDEN * PIECE_TRAINING_INPUTS, 1))
                .concat(threat_weights.reshape((HIDDEN * THREAT_INPUTS, 1)))
                .reshape((HIDDEN, TRAINING_INPUTS));
            let l1 = builder.new_affine("l1", L1_INPUTS, OUTPUT_BUCKETS * L1);
            let l2 = builder.new_affine("l2", L1, OUTPUT_BUCKETS * L2);
            let l3 = builder.new_affine("l3", L2, OUTPUT_BUCKETS);
            // Each accumulator, clipped, with its first half multiplied by its second.
            let activations = |inputs| {
                let accumulator = l0w.matmul(inputs) + l0b;
                let half = |start, end| accumulator.slice_rows(start, end).crelu();
                half(0, PAIRS) * half(PAIRS, HIDDEN)
            };
            let hidden = activations(stm_inputs).concat(activations(ntm_inputs));
            let hidden = l1.forward(hidden).select(output_buckets).screlu();
            let hidden = l2.forward(hidden).select(output_buckets).screlu();
            l3.forward(hidden).select(output_buckets)
        });
    let clipped_to = |limit| AdamWParams {
        max_weight: limit,
        min_weight: -limit,
        ..Default::default()
    };
    network
        .optimiser
        .set_params_for_weight("l0w", clipped_to(INPUT_WEIGHT_LIMIT));
    network
        .optimiser
        .set_params_for_weight("l0t", clipped_to(THREAT_WEIGHT_LIMIT));
    network
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::eval::own::{KING_BUCKETS, PIECE_INPUTS, PIECE_SQUARE_INPUTS};

    #[test]
    fn folding_adds_the_factoriser_to_every_buckets_pieces() {
        let mut weights = vec![1.0; PIECE_INPUTS * HIDDEN];
        let factoriser: Vec<f32> = (0..PIECE_SQUARE_INPUTS * HIDDEN)
            .map(|i| i as f32)
            .collect();
        weights.extend(&factoriser);

        let folded = fold_factoriser(&weights);

        assert_eq!(folded.len(), KING_BUCKETS * PIECE_SQUARE_INPUTS * HIDDEN);
        for (i, &weight) in folded.iter().enumerate() {
            assert_eq!(weight, 1.0 + factoriser[i % factoriser.len()]);
        }
    }

    #[test]
    fn threat_weights_at_the_clip_quantise_within_an_i8_without_minus_128() {
        let quantised = (THREAT_WEIGHT_LIMIT * f32::from(QA)).round();

        assert_eq!(quantised, 127.0);
    }
}
