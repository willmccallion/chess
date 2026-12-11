//! Interleaves Stockfish binpacks into one, chunk by chunk, so training that reads the
//! result front to back sees every input mixed throughout rather than one after another.
//! Each next chunk comes from an input chosen in proportion to the bytes it has left, so
//! the inputs run out together.

use clap::Parser;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sfbinpack::read_chunk_into;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;

const MAGIC: &[u8; 4] = b"BINP";

#[derive(Parser)]
#[command(about = "Interleave binpacks chunk by chunk into one")]
struct Args {
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

struct Input {
    path: PathBuf,
    reader: BufReader<File>,
    bytes_left: u64,
}

fn open(path: &PathBuf) -> Result<Input, String> {
    let file = File::open(path).map_err(|e| format!("opening {}: {e}", path.display()))?;
    let bytes_left = file
        .metadata()
        .map_err(|e| format!("reading {}: {e}", path.display()))?
        .len();
    Ok(Input {
        path: path.clone(),
        reader: BufReader::new(file),
        bytes_left,
    })
}

/// An input picked with probability proportional to its bytes left, or `None` once no
/// input has any.
fn pick(bytes_left: &[u64], rng: &mut impl Rng) -> Option<usize> {
    let total: u64 = bytes_left.iter().sum();
    if total == 0 {
        return None;
    }
    let mut target = rng.gen_range(0..total);
    bytes_left.iter().position(|&left| {
        let here = target < left;
        target = target.saturating_sub(left);
        here
    })
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let mut inputs = args
        .inputs
        .iter()
        .map(open)
        .collect::<Result<Vec<_>, _>>()?;
    let out_name = args.out.display().to_string();
    let out = File::create(&args.out).map_err(|e| format!("creating {out_name}: {e}"))?;
    let mut out = BufWriter::new(out);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut chunk = Vec::new();
    let mut chunks = 0u64;
    let bytes_left =
        |inputs: &[Input]| -> Vec<u64> { inputs.iter().map(|i| i.bytes_left).collect() };
    while let Some(index) = pick(&bytes_left(&inputs), &mut rng) {
        let input = &mut inputs[index];
        let has_chunk = read_chunk_into(&mut input.reader, &mut chunk)
            .map_err(|e| format!("reading {}: {e:?}", input.path.display()))?;
        if !has_chunk {
            input.bytes_left = 0;
            continue;
        }
        let size = u32::try_from(chunk.len())
            .map_err(|_| format!("chunk too large in {}", input.path.display()))?;
        input.bytes_left = input.bytes_left.saturating_sub(u64::from(size) + 8);
        out.write_all(MAGIC)
            .and_then(|()| out.write_all(&size.to_le_bytes()))
            .and_then(|()| out.write_all(&chunk))
            .map_err(|e| format!("writing {out_name}: {e}"))?;
        chunks += 1;
    }
    out.flush()
        .map_err(|e| format!("writing {out_name}: {e}"))?;
    println!("wrote {chunks} chunks");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_picked_once_every_input_is_used_up() {
        let mut rng = StdRng::seed_from_u64(1);

        assert_eq!(pick(&[0, 0], &mut rng), None);
        assert_eq!(pick(&[], &mut rng), None);
    }

    #[test]
    fn inputs_are_picked_in_proportion_to_what_they_have_left() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut counts = [0u32; 3];
        for _ in 0..40_000 {
            if let Some(index) = pick(&[100, 0, 300], &mut rng) {
                counts[index] += 1;
            }
        }

        assert_eq!(counts[1], 0);
        let share = f64::from(counts[2]) / 40_000.0;
        assert!((share - 0.75).abs() < 0.01, "{counts:?}");
    }
}
