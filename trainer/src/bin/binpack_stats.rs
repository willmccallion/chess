//! Counts a Stockfish binpack's positions, how many pass the training filter, and fits the
//! scale that turns their scores into expected results.

use chess_trainer::binpack::is_quiet_training_position;
use clap::Parser;
use sfbinpack::CompressedTrainingDataEntryReader;
use std::fs::File;
use std::path::PathBuf;

/// Scores are grouped in buckets this wide for the fit.
const BUCKET_WIDTH: i32 = 8;
const BUCKETS: usize = 2 * 10_000 / BUCKET_WIDTH as usize + 1;
/// Candidate scales tried, in score units.
const SCALES: std::ops::RangeInclusive<u32> = 50..=1500;

#[derive(Parser)]
#[command(about = "Count a binpack's positions and fit its score scale")]
struct Args {
    binpack: PathBuf,
}

/// Positions and summed results (0, ½ or 1 for the side to move) per score bucket.
struct ScoreBuckets {
    positions: Vec<u64>,
    results: Vec<f64>,
}

impl ScoreBuckets {
    fn new() -> Self {
        Self {
            positions: vec![0; BUCKETS],
            results: vec![0.0; BUCKETS],
        }
    }

    fn add(&mut self, score: i16, result: i16) {
        let bucket = (i32::from(score) + 10_000) / BUCKET_WIDTH;
        let Ok(bucket) = usize::try_from(bucket) else {
            return;
        };
        if bucket < BUCKETS {
            self.positions[bucket] += 1;
            self.results[bucket] += f64::from(result + 1) / 2.0;
        }
    }

    /// Mean cross-entropy of `sigmoid(score / scale)` against the results.
    fn loss(&self, scale: f64) -> f64 {
        let mut total = 0.0;
        let mut count = 0.0;
        for (bucket, (&positions, &results)) in self.positions.iter().zip(&self.results).enumerate()
        {
            if positions == 0 {
                continue;
            }
            let score = (bucket as f64 + 0.5) * f64::from(BUCKET_WIDTH) - 10_000.0;
            let p = (1.0 / (1.0 + (-score / scale).exp())).clamp(1e-9, 1.0 - 1e-9);
            let n = positions as f64;
            total -= results * p.ln() + (n - results) * (1.0 - p).ln();
            count += n;
        }
        total / count
    }

    fn best_scale(&self) -> u32 {
        SCALES
            .min_by(|&a, &b| self.loss(f64::from(a)).total_cmp(&self.loss(f64::from(b))))
            .unwrap_or(*SCALES.start())
    }
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let file = File::open(&args.binpack)
        .map_err(|e| format!("opening {}: {e}", args.binpack.display()))?;
    let mut reader = CompressedTrainingDataEntryReader::new(file)
        .map_err(|e| format!("reading {}: {e:?}", args.binpack.display()))?;
    let (mut total, mut kept) = (0u64, 0u64);
    let mut buckets = ScoreBuckets::new();
    while reader.has_next() {
        let entry = reader.next();
        total += 1;
        if is_quiet_training_position(&entry) {
            kept += 1;
            buckets.add(entry.score, entry.result);
        }
    }
    println!("positions: {total}");
    println!("kept by the training filter: {kept}");
    println!("best-fitting score scale: {}", buckets.best_scale());
    Ok(())
}
