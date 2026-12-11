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
use chess::eval::own::{HIDDEN, INPUTS, KING_BUCKETS, OUTPUT_BUCKETS, QA, QB};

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

/// A freshly initialised network, saving checkpoints in the engine's format.
pub fn network() -> Network {
    let mut network = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(PiecesAndThreats::default())
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // Bucket by bucket, as the engine reads it.
            SavedFormat::id("l1w")
                .round()
                .quantise::<i16>(QB)
                .transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", INPUTS, HIDDEN);
            let l1 = builder.new_affine("l1", 2 * HIDDEN, OUTPUT_BUCKETS);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden))
                .select(output_buckets)
        });
    let clipping = AdamWParams {
        max_weight: INPUT_WEIGHT_LIMIT,
        min_weight: -INPUT_WEIGHT_LIMIT,
        ..Default::default()
    };
    network.optimiser.set_params_for_weight("l0w", clipping);
    network
}
