//! The network bullet trains, built in one place so training and `check-net` agree on it.
//! The architecture and quantisation come from `chess::eval::own`, so a checkpoint's
//! `quantised.bin` loads with `--eval own --own-net`.

pub mod binpack;
mod inputs;

pub use inputs::{FACTORISER_OFFSET, PiecesAndThreats, TRAINING_INPUTS};

use bullet::game::outputs::MaterialCount;
use bullet::nn::optimiser::{AdamW, AdamWOptimiser, AdamWParams};
use bullet::trainer::save::SavedFormat;
use bullet::value::{ValueTrainer, ValueTrainerBuilder};
use chess::eval::own::{
    HIDDEN, KING_BUCKETS, L1, L1_INPUTS, L2, OUTPUT_BUCKETS, PAIRS, PIECE_SQUARE_INPUTS, Q_L1, QA,
};

pub type Network = ValueTrainer<AdamWOptimiser, PiecesAndThreats, MaterialCount<OUTPUT_BUCKETS>>;

/// Clipping for the input weights, the factoriser's included, so that a bucket's weight
/// plus the factoriser's stays within the ±1.9 the engine's accumulator bounds assume.
const INPUT_WEIGHT_LIMIT: f32 = 0.95;
/// Roughly how many inputs a position activates: a piece input and its factoriser twin
/// per piece, and a few threats.
const ACTIVE_INPUTS: usize = 64;

/// The engine's input weights from the trained ones: the factoriser's weights added to
/// every king bucket's piece weights, and dropped. Weights are input by input, `HIDDEN`
/// each, as bullet stores them.
pub fn fold_factoriser(weights: &[f32]) -> Vec<f32> {
    let (engine_weights, factoriser) = weights.split_at(FACTORISER_OFFSET * HIDDEN);
    let piece_weights = KING_BUCKETS * PIECE_SQUARE_INPUTS * HIDDEN;
    let shared = factoriser.iter().cycle().take(piece_weights);
    let (bucketed, threats) = engine_weights.split_at(piece_weights);
    bucketed
        .iter()
        .zip(shared)
        .map(|(weight, shared)| weight + shared)
        .chain(threats.iter().copied())
        .collect()
}

/// A freshly initialised network, saving checkpoints in the engine's format: the first
/// layer quantised to i16, the next to i8, and the small layers after as floats. Every
/// layer after the accumulators is stored output row by output row.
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
            let l0 = builder.new_affine("l0", TRAINING_INPUTS, HIDDEN);
            // Scaled for the inputs a position activates, not every input there is.
            l0.init_with_effective_input_size(ACTIVE_INPUTS);
            let l1 = builder.new_affine("l1", L1_INPUTS, OUTPUT_BUCKETS * L1);
            let l2 = builder.new_affine("l2", L1, OUTPUT_BUCKETS * L2);
            let l3 = builder.new_affine("l3", L2, OUTPUT_BUCKETS);
            // Each accumulator, clipped, with its first half multiplied by its second.
            let activations = |inputs| {
                let half = |start, end| l0.slice(start, end).forward(inputs).crelu();
                half(0, PAIRS) * half(PAIRS, HIDDEN)
            };
            let hidden = activations(stm_inputs).concat(activations(ntm_inputs));
            let hidden = l1.forward(hidden).select(output_buckets).screlu();
            let hidden = l2.forward(hidden).select(output_buckets).screlu();
            l3.forward(hidden).select(output_buckets)
        });
    let clipping = AdamWParams {
        max_weight: INPUT_WEIGHT_LIMIT,
        min_weight: -INPUT_WEIGHT_LIMIT,
        ..Default::default()
    };
    network.optimiser.set_params_for_weight("l0w", clipping);
    network
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::eval::own::INPUTS;

    #[test]
    fn folding_adds_the_factoriser_to_every_buckets_pieces_but_not_to_threats() {
        let mut weights = vec![1.0; INPUTS * HIDDEN];
        let factoriser: Vec<f32> = (0..PIECE_SQUARE_INPUTS * HIDDEN)
            .map(|i| i as f32)
            .collect();
        weights.extend(&factoriser);

        let folded = fold_factoriser(&weights);

        let piece_weights = KING_BUCKETS * PIECE_SQUARE_INPUTS * HIDDEN;
        assert_eq!(folded.len(), INPUTS * HIDDEN);
        for (i, &weight) in folded[..piece_weights].iter().enumerate() {
            assert_eq!(weight, 1.0 + factoriser[i % factoriser.len()]);
        }
        assert!(folded[piece_weights..].iter().all(|&weight| weight == 1.0));
    }
}
