//! Trains the engine's own network with bullet on shuffled bulletformat data or on
//! Stockfish binpacks.

use bullet::trainer::schedule::{TrainingSchedule, TrainingSteps, lr, wdl};
use bullet::trainer::settings::LocalSettings;
use bullet::value::loader::{DirectSequentialDataLoader, SfBinpackLoader};
use chess::eval::own::{EVAL_SCALE, WdlShare};
use chess_trainer::Loss;
use chess_trainer::binpack::{self, is_quiet_training_position};
use clap::Parser;
use std::fs::File;

const DEFAULT_BATCH_SIZE: usize = 16_384;
/// About 100M positions per superbatch, whatever the batch size, so schedules compare.
const SUPERBATCH_POSITIONS: usize = 6104 * DEFAULT_BATCH_SIZE;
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
    /// Move the game result's share in a straight line from --wdl at the first superbatch
    /// to this at the last; without it the share stays at --wdl
    #[arg(long)]
    wdl_end: Option<f32>,
    /// How each position's miss is scored
    #[arg(long, value_enum, default_value_t = Loss::Squared)]
    loss: Loss,
    /// Positions per batch; it must split a superbatch evenly, as any power of two up to
    /// 131072 does, so a superbatch keeps the same positions in fewer, larger batches
    #[arg(long, default_value_t = DEFAULT_BATCH_SIZE, value_parser = parse_batch_size)]
    batch_size: usize,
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
    #[arg(long, conflicts_with = "resume")]
    from: Option<String>,
    /// Continue a run from this checkpoint directory (named <net-id>-<superbatch>): its
    /// weights and optimiser state, at the superbatch after it in the same schedule
    #[arg(long)]
    resume: Option<String>,
    /// Score units per unit of the logistic that turns a score into an expected result,
    /// for data scored on another scale than the format's usual one (`binpack_stats` fits it)
    #[arg(long)]
    score_scale: Option<f32>,
}

/// A batch size that splits a superbatch into whole batches.
fn parse_batch_size(text: &str) -> Result<usize, String> {
    let batch_size: usize = text.parse().map_err(|e| format!("{text}: {e}"))?;
    if !SUPERBATCH_POSITIONS.is_multiple_of(batch_size) {
        return Err(format!(
            "{batch_size} does not divide a superbatch of {SUPERBATCH_POSITIONS} positions"
        ));
    }
    Ok(batch_size)
}

/// The game result's share of each target over the run, constant unless --wdl-end is given.
fn wdl_schedule(args: &Args) -> wdl::LinearWDL {
    wdl::LinearWDL {
        start: args.wdl,
        end: args.wdl_end.unwrap_or(args.wdl),
    }
}

/// The files bullet writes for an AdamW optimiser's state.
const OPTIMISER_STATE_FILES: [&str; 3] = ["weights.bin", "momentum.bin", "velocity.bin"];

/// Fails with the path if any file can't be opened; bullet unwraps its own opens of them.
fn ensure_readable(paths: &[impl AsRef<str>]) -> Result<(), String> {
    for path in paths {
        let path = path.as_ref();
        File::open(path).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}

/// The superbatch a checkpoint was saved after, from its directory name, <net-id>-<superbatch>.
fn checkpoint_superbatch(checkpoint: &str) -> Result<usize, String> {
    let name = checkpoint
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or_default();
    name.rsplit_once('-')
        .and_then(|(_, superbatch)| superbatch.parse().ok())
        .filter(|&superbatch| superbatch > 0)
        .ok_or_else(|| format!("{checkpoint} is not named <net-id>-<superbatch>"))
}

/// Loads a checkpoint's weights and optimiser state into `trainer` and returns the
/// superbatch to carry on from, which must lie within a run of `superbatches`.
fn resume(
    trainer: &mut chess_trainer::Network,
    checkpoint: &str,
    superbatches: usize,
) -> Result<usize, String> {
    let finished = checkpoint_superbatch(checkpoint)?;
    if finished >= superbatches {
        return Err(format!(
            "{checkpoint} already finished superbatch {finished} of {superbatches}"
        ));
    }
    let state = format!("{checkpoint}/optimiser_state");
    ensure_readable(&OPTIMISER_STATE_FILES.map(|file| format!("{state}/{file}")))?;
    trainer
        .optimiser
        .load_from_checkpoint(&state)
        .map_err(|e| format!("loading {state}: {e:?}"))?;
    Ok(finished + 1)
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

    let mut trainer = chess_trainer::network(args.loss);
    if let Some(checkpoint) = &args.from {
        let weights = format!("{checkpoint}/optimiser_state/weights.bin");
        ensure_readable(&[&weights])?;
        trainer
            .optimiser
            .load_weights_from_file(&weights)
            .map_err(|e| format!("loading {weights}: {e:?}"))?;
    }
    let start_superbatch = match &args.resume {
        Some(checkpoint) => resume(&mut trainer, checkpoint, args.superbatches)?,
        None => 1,
    };

    let wdl_scheduler = wdl_schedule(&args);
    let schedule = TrainingSchedule {
        net_id: args.net_id,
        eval_scale: args.score_scale.unwrap_or_else(|| format.score_scale()),
        steps: TrainingSteps {
            batch_size: args.batch_size,
            batches_per_superbatch: SUPERBATCH_POSITIONS / args.batch_size,
            start_superbatch,
            end_superbatch: args.superbatches,
        },
        wdl_scheduler,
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

#[cfg(test)]
mod tests {
    use super::{Args, Loss, checkpoint_superbatch, wdl_schedule};
    use bullet::trainer::schedule::wdl::WdlScheduler;
    use clap::Parser;

    fn parse(extra: &[&str]) -> Args {
        let required = ["chess-trainer", "data.binpack", "--net-id", "net"];
        Args::try_parse_from(required.iter().chain(extra)).unwrap()
    }

    #[test]
    fn training_uses_the_squared_loss_unless_told_otherwise() {
        assert_eq!(parse(&[]).loss, Loss::Squared);
    }

    #[test]
    fn the_power_loss_is_chosen_by_name() {
        assert_eq!(parse(&["--loss", "power-2.5"]).loss, Loss::Power2_5);
    }

    #[test]
    fn batch_sizes_that_split_a_superbatch_are_accepted() {
        assert_eq!(parse(&[]).batch_size, 16_384);
        assert_eq!(parse(&["--batch-size", "65536"]).batch_size, 65_536);
        assert_eq!(parse(&["--batch-size", "131072"]).batch_size, 131_072);
    }

    #[test]
    fn batch_sizes_that_leave_part_of_a_superbatch_are_rejected() {
        let required = ["chess-trainer", "data.binpack", "--net-id", "net"];
        for batch_size in ["0", "10000", "262144", "big"] {
            let flag = ["--batch-size", batch_size];

            let parsed = Args::try_parse_from(required.iter().chain(&flag));

            assert!(parsed.is_err(), "{batch_size}");
        }
    }

    #[test]
    fn the_result_share_stays_put_without_an_end() {
        let schedule = wdl_schedule(&parse(&["--wdl", "0.15"]));

        assert_eq!(schedule.blend(0, 1, 60), 0.15);
        assert_eq!(schedule.blend(0, 60, 60), 0.15);
    }

    #[test]
    fn the_result_share_moves_from_start_to_end_over_the_run() {
        let schedule = wdl_schedule(&parse(&["--wdl", "0.0", "--wdl-end", "0.3"]));

        assert_eq!(schedule.blend(0, 1, 61), 0.0);
        assert!((schedule.blend(0, 31, 61) - 0.15).abs() < 1e-6);
        assert!((schedule.blend(0, 61, 61) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn superbatch_is_read_from_the_checkpoint_directory_name() {
        assert_eq!(checkpoint_superbatch("checkpoints/all-kb16-100"), Ok(100));
        assert_eq!(checkpoint_superbatch("/abs/thr11m-kb16-40/"), Ok(40));
    }

    #[test]
    fn checkpoint_names_without_a_superbatch_are_rejected() {
        assert!(checkpoint_superbatch("checkpoints/all-kb16-200-q128").is_err());
        assert!(checkpoint_superbatch("checkpoints/nodash").is_err());
        assert!(checkpoint_superbatch("checkpoints/net-0").is_err());
        assert!(checkpoint_superbatch("").is_err());
    }
}
