//! The network bullet trains, built in one place so training and `check-net` agree on it.
//! The architecture and quantisation come from `chess::eval::own`, so a checkpoint's
//! `quantised.bin` loads with `--eval own --own-net`.

pub mod binpack;
mod inputs;

pub use inputs::PiecesAndThreats;

use bullet::game::outputs::MaterialCount;
use bullet::nn::optimiser::{AdamW, AdamWOptimiser, AdamWParams};
use bullet::trainer::save::SavedFormat;
use bullet::value::{ValueTrainer, ValueTrainerBuilder};
use chess::eval::own::{
    HIDDEN, INPUTS, KING_BUCKETS, L1, L1_INPUTS, L2, OUTPUT_BUCKETS, PAIRS, Q_L1, QA,
};

// Several king buckets want a factoriser shared across them, shaped to leave the threat
// inputs out; it has to be rebuilt before the layout gets more than one bucket.
const _: () = assert!(
    KING_BUCKETS == 1,
    "king buckets need a factoriser that skips the threat inputs"
);

pub type Network = ValueTrainer<AdamWOptimiser, PiecesAndThreats, MaterialCount<OUTPUT_BUCKETS>>;

/// Clipping for the input weights, which the engine quantises within ±QA so that a piece
/// input and a threat input for each of 32 pieces cannot overflow its accumulator.
const INPUT_WEIGHT_LIMIT: f32 = 0.99;
/// Roughly how many inputs a position activates: a piece input per piece, and a few threats.
const ACTIVE_INPUTS: usize = 32;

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
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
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
            let l0 = builder.new_affine("l0", INPUTS, HIDDEN);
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
