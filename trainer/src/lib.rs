//! The network bullet trains, built in one place so training and `check-net` agree on it.
//! The architecture and quantisation come from `chess::eval::own`, so a checkpoint's
//! `quantised.bin` loads with `--eval own --own-net`.

pub mod binpack;
mod inputs;

pub use inputs::{PiecesAndThreats, THREAT_OFFSET, TRAINING_INPUTS};

use bullet::game::outputs::MaterialCount;
use bullet::nn::InitSettings;
use bullet::nn::optimiser::{AdamW, AdamWOptimiser, AdamWParams};
use bullet::trainer::save::SavedFormat;
use bullet::value::{ValueTrainer, ValueTrainerBuilder};
use chess::eval::own::{
    HIDDEN, KING_BUCKETS, L1, L1_INPUTS, L2, OUTPUT_BUCKETS, PAIRS, PIECE_INPUTS,
    PIECE_SQUARE_INPUTS, Q_L1, QA, THREAT_INPUTS,
};
use clap::ValueEnum;

pub type Network = ValueTrainer<AdamWOptimiser, PiecesAndThreats, MaterialCount<OUTPUT_BUCKETS>>;

/// Clipping for the piece weights, the factoriser's included, so that a bucket's weight
/// plus the factoriser's stays within the ±1.9 the engine's accumulator bounds assume.
const INPUT_WEIGHT_LIMIT: f32 = 0.95;
/// Clipping for the threat weights, so that they quantise into an i8 without its -128.
const THREAT_WEIGHT_LIMIT: f32 = 127.0 / QA as f32;
/// Clipping for the first hidden layer's weights, so that they quantise into an i8.
const L1_WEIGHT_LIMIT: f32 = 127.0 / Q_L1 as f32;
/// Roughly how many inputs a position activates: one per piece and twenty or so threats.
const ACTIVE_INPUTS: usize = 52;

/// How training scores the gap between the network's expected result and the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Loss {
    /// The squared gap.
    Squared,
    /// The gap to the power 2.5, as Stockfish's trainer uses, weighing large misses more.
    #[value(name = "power-2.5")]
    Power2_5,
}

/// The engine's piece weights from the trained ones: the factoriser's weights, shared by
/// every king bucket, added to each bucket's. Weights are input by input, `HIDDEN` each,
/// as bullet stores them.
pub fn fold_factoriser(bucketed: &[f32], factoriser: &[f32]) -> Vec<f32> {
    bucketed
        .iter()
        .zip(factoriser.iter().cycle())
        .map(|(weight, shared)| weight + shared)
        .collect()
}

/// A freshly initialised network, saving checkpoints in the engine's format: the piece
/// weights and biases quantised to i16, the threat weights and the next layer to i8, and
/// the small layers after as floats. Every layer after the accumulators is stored output
/// row by output row. `loss` matters only to training.
pub fn network(loss: Loss) -> Network {
    let trainer_builder = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(PiecesAndThreats::default())
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    fold_factoriser(&weights, store.get("l0f").values.f32())
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0t").round().quantise::<i8>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w")
                // A no-op for weights trained with the clip, but checkpoints from before it
                // can hold a few beyond.
                .transform(|_, weights| {
                    weights
                        .iter()
                        .map(|w| w.clamp(-L1_WEIGHT_LIMIT, L1_WEIGHT_LIMIT))
                        .collect()
                })
                .transpose()
                .round()
                .quantise::<i8>(Q_L1),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ]);
    // bullet takes a plain function pointer, so each loss is its own closure.
    let trainer_builder = match loss {
        Loss::Squared => {
            trainer_builder.loss_fn(|output, target| output.sigmoid().squared_error(target))
        }
        Loss::Power2_5 => {
            trainer_builder.loss_fn(|output, target| output.sigmoid().power_error(target, 2.5))
        }
    };
    let mut network = trainer_builder.build(|builder, stm_inputs, ntm_inputs, output_buckets| {
        // Scaled for the inputs a position activates, not every input there is.
        let init = || InitSettings::Normal {
            mean: 0.0,
            stdev: (2.0 / ACTIVE_INPUTS as f32).sqrt(),
        };
        // The buckets start equal, as the shared factoriser alone, and learn only how
        // they differ, so a bucket the king rarely visits adds no noise of its own.
        let buckets = builder.new_weights("l0w", (HIDDEN, PIECE_INPUTS), InitSettings::Zeroed);
        let factoriser = builder.new_weights("l0f", (HIDDEN, PIECE_SQUARE_INPUTS), init());
        let threat_weights = builder.new_weights("l0t", (HIDDEN, THREAT_INPUTS), init());
        let l0b = builder.new_weights("l0b", (HIDDEN, 1), InitSettings::Zeroed);
        let piece_weights = buckets + factoriser.repeat(KING_BUCKETS);
        // Both tensors as one, input by input, so one sparse product reads them all.
        let l0w = piece_weights
            .reshape((HIDDEN * PIECE_INPUTS, 1))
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
    for weights in ["l0w", "l0f"] {
        network
            .optimiser
            .set_params_for_weight(weights, clipped_to(INPUT_WEIGHT_LIMIT));
    }
    network
        .optimiser
        .set_params_for_weight("l0t", clipped_to(THREAT_WEIGHT_LIMIT));
    network
        .optimiser
        .set_params_for_weight("l1w", clipped_to(L1_WEIGHT_LIMIT));
    network
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folding_adds_the_factoriser_to_every_buckets_pieces() {
        let bucketed = vec![1.0; PIECE_INPUTS * HIDDEN];
        let factoriser: Vec<f32> = (0..PIECE_SQUARE_INPUTS * HIDDEN)
            .map(|i| i as f32)
            .collect();

        let folded = fold_factoriser(&bucketed, &factoriser);

        assert_eq!(folded.len(), PIECE_INPUTS * HIDDEN);
        for (i, &weight) in folded.iter().enumerate() {
            assert_eq!(weight, 1.0 + factoriser[i % factoriser.len()]);
        }
    }

    #[test]
    fn a_network_builds_with_every_loss() {
        for &loss in Loss::value_variants() {
            network(loss);
        }
    }

    #[test]
    fn first_hidden_layer_weights_at_the_clip_quantise_within_an_i8() {
        let quantised = (L1_WEIGHT_LIMIT * f32::from(Q_L1)).round();

        assert_eq!(quantised, 127.0);
    }

    #[test]
    fn threat_weights_at_the_clip_quantise_within_an_i8_without_minus_128() {
        let quantised = (THREAT_WEIGHT_LIMIT * f32::from(QA)).round();

        assert_eq!(quantised, 127.0);
    }
}
