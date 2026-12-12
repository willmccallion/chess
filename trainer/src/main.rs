//! Trains the engine's own network with bullet on shuffled bulletformat data or on
//! Stockfish binpacks.

use bullet::trainer::schedule::{TrainingSchedule, TrainingSteps, lr, wdl};
use bullet::trainer::settings::LocalSettings;
use bullet::value::loader::{DirectSequentialDataLoader, SfBinpackLoader};
use chess::eval::own::{EVAL_SCALE, WdlShare};
use chess_trainer::binpack::{self, is_quiet_training_position};
use clap::Parser;
use std::fs::File;

const BATCH_SIZE: usize = 16_384;
/// About 100M positions per superbatch.
const BATCHES_PER_SUPERBATCH: usize = 6104;
/// The cosine schedule ends at this fraction of the starting learning rate.
const FINAL_LR_FRACTION: f32 = 0.3 * 0.3 * 0.3 * 0.3 * 0.3;
/// Memory for positions decoded from binpacks ahead of the GPU.
const BINPACK_BUFFER_MB: usize = 4096;

/// How the training files store positions, told apart by extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DataFormat {
    Bullet,
    StockfishBinpack,
}

impl DataFormat {
    fn of(path: &str) -> Self {
        if path.ends_with(".binpack") {
            Self::StockfishBinpack
        } else {
            Self::Bullet
        }
    }

    /// Score units per unit of the logistic that turns a score into an expected result.
    const fn score_scale(self) -> f32 {
        match self {
            Self::Bullet => EVAL_SCALE as f32,
            Self::StockfishBinpack => binpack::SCORE_SCALE,
        }
    }
}

#[derive(Parser)]
#[command(about = "Train the engine's own network on shuffled bulletformat data or binpacks")]
struct Args {
    /// Shuffled bulletformat files, made from `chess datagen` output by `bullet-utils`, or
    /// Stockfish `.binpack` files; all of one kind
    #[arg(required = true)]
    data: Vec<String>,
    /// Name of this network; checkpoints are written as <net-id>-<superbatch>
    #[arg(long)]
    net_id: String,
    /// Superbatches to train for; the learning rate reaches its floor at the last one
    #[arg(long, default_value_t = 60)]
    superbatches: usize,
    /// Share of each target taken from the game result rather than the search score
    #[arg(long, default_value_t = WdlShare::DEFAULT.get())]
    wdl: f32,
    /// Starting learning rate, decayed along a cosine to a small fraction of it
    #[arg(long, default_value_t = 0.002)]
    lr: f32,
    /// Save a checkpoint every this many superbatches (and always after the last)
    #[arg(long, default_value_t = 10)]
    save_rate: usize,
    #[arg(long, default_value = "checkpoints")]
    out: String,
    /// Threads that load data while the GPU trains
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Start from the weights of this checkpoint directory, with a fresh optimiser
    #[arg(long)]
    from: Option<String>,
    /// Score units per unit of the logistic that turns a score into an expected result,
    /// for data scored on another scale than the format's usual one (`binpack_stats` fits it)
    #[arg(long)]
    score_scale: Option<f32>,
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let paths: Vec<&str> = args.data.iter().map(String::as_str).collect();
    let format = DataFormat::of(paths[0]);
    if let Some(other) = paths.iter().find(|path| DataFormat::of(path) != format) {
        return Err(format!(
            "{other} is not {format:?} data like {}; train on one kind at a time",
            paths[0]
        ));
    }

    let mut trainer = chess_trainer::network();
    if let Some(checkpoint) = &args.from {
        let weights = format!("{checkpoint}/optimiser_state/weights.bin");
        // bullet unwraps its own open of this file, so report a bad path here.
        File::open(&weights).map_err(|e| format!("{weights}: {e}"))?;
        trainer
            .optimiser
            .load_weights_from_file(&weights)
            .map_err(|e| format!("loading {weights}: {e:?}"))?;
    }

    let schedule = TrainingSchedule {
        net_id: args.net_id,
        eval_scale: args.score_scale.unwrap_or_else(|| format.score_scale()),
        steps: TrainingSteps {
            batch_size: BATCH_SIZE,
            batches_per_superbatch: BATCHES_PER_SUPERBATCH,
            start_superbatch: 1,
            end_superbatch: args.superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: args.wdl },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: args.lr,
            final_lr: args.lr * FINAL_LR_FRACTION,
            final_superbatch: args.superbatches,
        },
        save_rate: args.save_rate,
    };
    let settings = LocalSettings {
        threads: args.threads,
        test_set: None,
        output_directory: &args.out,
        batch_queue_size: 64,
    };
    match format {
        DataFormat::Bullet => {
            trainer.run(
                &schedule,
                &settings,
                &DirectSequentialDataLoader::new(&paths),
            );
        }
        DataFormat::StockfishBinpack => {
            let data = SfBinpackLoader::new_concat_multiple(
                &paths,
                BINPACK_BUFFER_MB,
                args.threads,
                is_quiet_training_position,
            );
            trainer.run(&schedule, &settings, &data);
        }
    }
    Ok(())
}
