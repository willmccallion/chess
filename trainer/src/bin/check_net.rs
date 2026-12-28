//! Compares the engine's quantised evaluation of a checkpoint with bullet's float evaluation
//! of the same checkpoint, position by position. Quantisation costs a few centipawns; a
//! layout mismatch between trainer and engine costs far more.

use chess::datagen::parse_training_line;
use chess::eval::Evaluator;
use chess::eval::own::{EVAL_SCALE, Network};
use chess_trainer::Loss;
use clap::Parser;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Gaps beyond this are counted separately, as worth a look.
const NOTABLE_GAP_CP: f64 = 5.0;

#[derive(Parser)]
#[command(about = "Compare a checkpoint's quantised engine evaluation with bullet's float one")]
struct Args {
    /// Checkpoint directory written by the trainer, holding `quantised.bin`
    checkpoint: String,
    /// Positions in datagen's `<FEN> | <score> | <result>` format; only the FENs are used
    #[arg(long)]
    data: PathBuf,
    /// Compare at most this many positions from the start of --data
    #[arg(long, default_value_t = 2000)]
    positions: usize,
}

/// One position's evaluation by both networks, in centipawns for the side to move.
struct Comparison {
    fen: String,
    float_cp: f64,
    engine_cp: f64,
}

impl Comparison {
    fn gap(&self) -> f64 {
        (self.float_cp - self.engine_cp).abs()
    }
}

fn main() {
    let args = Args::parse();
    let quantised = Path::new(&args.checkpoint).join("quantised.bin");
    let engine = Network::load(&quantised)
        .unwrap_or_else(|e| fail(&format!("{}: {e}", quantised.display())));
    let mut float = chess_trainer::network(Loss::Squared);
    float.load_from_checkpoint(&args.checkpoint);

    let comparisons = compare(&args, &engine, &mut float);
    report(&comparisons);
}

fn compare(args: &Args, engine: &Network, float: &mut chess_trainer::Network) -> Vec<Comparison> {
    let data_name = args.data.display();
    let file = File::open(&args.data).unwrap_or_else(|e| fail(&format!("{data_name}: {e}")));
    let mut comparisons = Vec::new();
    for (index, line) in BufReader::new(file)
        .lines()
        .take(args.positions)
        .enumerate()
    {
        let line = line.unwrap_or_else(|e| fail(&format!("{data_name}: {e}")));
        let position = parse_training_line(&line)
            .unwrap_or_else(|e| fail(&format!("{data_name}:{}: {e}", index + 1)));
        let fen = position.board.to_fen();
        let engine_cp = engine.evaluate(&mut engine.new_state(), position.board.position_view());
        comparisons.push(Comparison {
            float_cp: f64::from(float.eval(&fen)) * f64::from(EVAL_SCALE),
            engine_cp: f64::from(engine_cp),
            fen,
        });
    }
    if comparisons.is_empty() {
        fail(&format!("{data_name}: no positions"));
    }
    comparisons
}

fn report(comparisons: &[Comparison]) {
    let mean_gap = comparisons.iter().map(Comparison::gap).sum::<f64>() / comparisons.len() as f64;
    let notable = comparisons
        .iter()
        .filter(|c| c.gap() > NOTABLE_GAP_CP)
        .count();
    let widest = comparisons
        .iter()
        .max_by(|a, b| a.gap().total_cmp(&b.gap()))
        .unwrap_or_else(|| fail("no positions compared"));
    println!("{} positions", comparisons.len());
    println!("mean gap {mean_gap:.2} cp, {notable} over {NOTABLE_GAP_CP} cp");
    println!(
        "widest gap {:.2} cp: float {:.1}, engine {:.0} at {}",
        widest.gap(),
        widest.float_cp,
        widest.engine_cp,
        widest.fen
    );
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}
