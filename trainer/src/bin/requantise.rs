//! Writes a checkpoint's quantised network again, for when the engine's quantisation
//! changes but the trained weights need not.

use chess_trainer::Loss;
use clap::Parser;

#[derive(Parser)]
#[command(about = "Quantise a checkpoint's weights again in the engine's current format")]
struct Args {
    /// Checkpoint directory written by the trainer
    checkpoint: String,
    /// Where to write the quantised network
    out: String,
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let mut net = chess_trainer::network(Loss::Squared);
    net.load_from_checkpoint(&args.checkpoint);
    net.save_quantised(&args.out)
        .map_err(|e| format!("{}: {e}", args.out))
}
