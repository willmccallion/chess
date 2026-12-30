#!/usr/bin/env python3
"""Build the checked-out commit, bench it with both evaluators and append the speeds to
data/bench.tsv. Speeds only compare between runs on a machine that is otherwise quiet."""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from experiment_logs import data_dir

BENCH_FILE = "bench.tsv"
COLUMNS = ["date", "commit", "own_nodes", "own_nps", "stockfish_nodes", "stockfish_nps", "load", "subject"]
ROOT = Path(__file__).resolve().parent.parent
BENCH_DEPTH = "15"
BUSY_LOAD_PER_THREAD = 0.5
NODES = re.compile(r"^Nodes searched\s*: (\d+)", re.M)
NODES_PER_SECOND = re.compile(r"^Nodes/second\s*: (\d+)", re.M)


def output_of(*command):
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout


def bench(evaluator_args, runs):
    """The node count and the median nodes per second of `runs` benches."""
    outputs = [
        output_of("target/release/chess", "bench", BENCH_DEPTH, *evaluator_args) for _ in range(runs)
    ]
    speeds = [int(NODES_PER_SECOND.search(output)[1]) for output in outputs]
    return int(NODES.search(outputs[0])[1]), round(statistics.median(speeds))


def previous_row(history):
    if not history.exists():
        return None
    with open(history, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return rows[-1] if rows else None


def append_row(history, row):
    is_new = not history.exists()
    with open(history, "a", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, delimiter="\t", lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def print_comparison(row, previous):
    for evaluator in ("own", "stockfish"):
        nodes, speed = row[f"{evaluator}_nodes"], row[f"{evaluator}_nps"]
        line = f"{evaluator:9}  {nodes} nodes  {speed} nodes/s"
        if previous:
            change = speed / int(previous[f"{evaluator}_nps"]) - 1
            searched = "same" if nodes == int(previous[f"{evaluator}_nodes"]) else "different"
            line += f"  {change:+.1%} against {previous['commit']}, {searched} nodes"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("own_net", type=Path, help="our network's quantised.bin")
    parser.add_argument("--runs", type=int, default=5, help="benches per evaluator; the median counts")
    args = parser.parse_args()

    if output_of("git", "status", "--porcelain", "--untracked-files=no"):
        sys.exit("commit or stash your changes first, so the speed belongs to a commit")
    subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
    load = os.getloadavg()[0]
    if load > BUSY_LOAD_PER_THREAD * os.cpu_count():
        print(f"warning: the load is {load:.0f}, so these speeds will be noisy and low", file=sys.stderr)

    own_nodes, own_nps = bench(["--eval", "own", "--own-net", str(args.own_net.resolve())], args.runs)
    stockfish_nodes, stockfish_nps = bench([], args.runs)
    commit, subject = output_of("git", "log", "-1", "--format=%h\t%s").strip().split("\t")
    row = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": commit,
        "own_nodes": own_nodes,
        "own_nps": own_nps,
        "stockfish_nodes": stockfish_nodes,
        "stockfish_nps": stockfish_nps,
        "load": f"{load:.1f}",
        "subject": subject,
    }
    history = data_dir() / BENCH_FILE
    print_comparison(row, previous_row(history))
    append_row(history, row)


if __name__ == "__main__":
    main()
