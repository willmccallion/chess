//! Writes an evenly spread sample of a Stockfish binpack's training positions as
//! `<FEN> | <score> | <result>` lines from White's side, scores in the engine's centipawns,
//! so `chess validate` can measure networks on positions none of them trained on.

use chess::eval::own::EVAL_SCALE;
use chess_trainer::binpack::{SCORE_SCALE, is_quiet_training_position};
use clap::Parser;
use sfbinpack::chess::color::Color;
use sfbinpack::{CompressedTrainingDataEntryReader, TrainingDataEntry};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Sample a binpack's training positions as validation text")]
struct Args {
    binpack: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Keep one in this many positions that pass the training filter
    #[arg(long, default_value_t = 1000)]
    every: u64,
}

/// `entry` as a validation line, or `None` if its position does not convert to a FEN.
fn validation_line(entry: &TrainingDataEntry) -> Option<String> {
    let fen = entry.pos.fen().ok()?;
    let white_to_move = entry.pos.side_to_move() == Color::White;
    let sign = if white_to_move { 1.0 } else { -1.0 };
    let centipawns = (f32::from(entry.score) * EVAL_SCALE as f32 / SCORE_SCALE * sign).round();
    let result = match entry.result * if white_to_move { 1 } else { -1 } {
        1 => "1.0",
        -1 => "0.0",
        _ => "0.5",
    };
    Some(format!("{fen} | {centipawns} | {result}"))
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let name = args.binpack.display();
    let file = File::open(&args.binpack).map_err(|e| format!("opening {name}: {e}"))?;
    let mut reader = CompressedTrainingDataEntryReader::new(file)
        .map_err(|e| format!("reading {name}: {e:?}"))?;
    let out =
        File::create(&args.out).map_err(|e| format!("creating {}: {e}", args.out.display()))?;
    let mut out = BufWriter::new(out);
    let (mut eligible, mut written) = (0u64, 0u64);
    while reader.has_next() {
        let entry = reader.next();
        if !is_quiet_training_position(&entry) {
            continue;
        }
        eligible += 1;
        if eligible % args.every != 0 {
            continue;
        }
        let Some(line) = validation_line(&entry) else {
            continue;
        };
        writeln!(out, "{line}").map_err(|e| format!("writing {}: {e}", args.out.display()))?;
        written += 1;
    }
    out.flush()
        .map_err(|e| format!("writing {}: {e}", args.out.display()))?;
    println!("wrote {written} of {eligible} filtered positions");
    Ok(())
}
