//! The network bullet trains, built in one place so training and `check-net` agree on it.
//! The architecture and quantisation come from `chess::eval::own`, so a checkpoint's
//! `quantised.bin` loads with `--eval own --own-net`.

use bullet::game::inputs::ChessBucketsMirrored;
use bullet::game::outputs::MaterialCount;
use bullet::nn::optimiser::{AdamW, AdamWOptimiser, AdamWParams};
use bullet::nn::{InitSettings, Shape};
use bullet::trainer::save::SavedFormat;
use bullet::value::{ValueTrainer, ValueTrainerBuilder};
use chess::eval::own::{
    HIDDEN, INPUTS, KING_BUCKET_LAYOUT, KING_BUCKETS, OUTPUT_BUCKETS, PIECE_SQUARE_INPUTS, QA, QB,
};

pub type Network =
    ValueTrainer<AdamWOptimiser, ChessBucketsMirrored, MaterialCount<OUTPUT_BUCKETS>>;

/// Clipping for the bucketed weights and the factoriser shared by every bucket, so their
/// merged sum stays within the ±1.98 the engine's quantisation bounds assume.
const FACTORISED_WEIGHT_LIMIT: f32 = 0.99;

/// A freshly initialised network, saving checkpoints in the engine's format.
pub fn network() -> Network {
    let mut network = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(KING_BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            // The factoriser is a training aid: fold it into every bucket's weights.
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(KING_BUCKETS);
                    weights
                        .into_iter()
                        .zip(factoriser)
                        .map(|(w, f)| w + f)
                        .collect()
                })
                .round()
                .quantise::<i16>(QA),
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
            // Weights every bucket shares, so rarely seen buckets still learn the basics.
            let l0f = builder.new_weights(
                "l0f",
                Shape::new(HIDDEN, PIECE_SQUARE_INPUTS),
                InitSettings::Zeroed,
            );
            let mut l0 = builder.new_affine("l0", INPUTS, HIDDEN);
            l0.weights = l0.weights + l0f.repeat(KING_BUCKETS);
            let l1 = builder.new_affine("l1", 2 * HIDDEN, OUTPUT_BUCKETS);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden))
                .select(output_buckets)
        });
    let clipping = AdamWParams {
        max_weight: FACTORISED_WEIGHT_LIMIT,
        min_weight: -FACTORISED_WEIGHT_LIMIT,
        ..Default::default()
    };
    network.optimiser.set_params_for_weight("l0w", clipping);
    network.optimiser.set_params_for_weight("l0f", clipping);
    network
}
