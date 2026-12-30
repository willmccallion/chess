#!/usr/bin/env python3
"""Append finished matches to data/results.tsv, one line each.

The settings column holds the trainer flags of the match's first net, read from its training
log beside the match log.
"""
import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

from experiment_logs import data_dir, format_elo, parse_match, training_settings

RESULTS_FILE = "results.tsv"
COLUMNS = ["finished", "net", "rival", "pace", "games", "elo", "sprt", "verdict", "settings", "log"]


def settings_of(net, logs):
    """`net`'s trainer flags; its training log is named after it without the superbatch."""
    for net_id in (net, re.sub(r"-\d+$", "", net)):
        log = logs / f"{net_id}-train.log"
        if log.exists():
            return training_settings(log.read_text(errors="replace"))
    return ""


def result_row(log):
    match = parse_match(log.read_text(errors="replace"))
    if match is None or not match.is_finished:
        return None
    return {
        "finished": datetime.fromtimestamp(log.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        "net": match.net,
        "rival": match.rival,
        "pace": match.pace,
        "games": match.games,
        "elo": format_elo(match.elo, match.elo_error),
        "sprt": match.sprt_bounds,
        "verdict": match.verdict or "fixed length",
        "settings": settings_of(match.net, log.parent),
        "log": log.name,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="match logs")
    args = parser.parse_args()

    results = data_dir() / RESULTS_FILE
    is_new = not results.exists()
    unfinished = []
    with open(results, "a", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, delimiter="\t", lineterminator="\n")
        if is_new:
            writer.writeheader()
        for log in args.logs:
            row = result_row(log)
            if row is None:
                unfinished.append(log)
            else:
                writer.writerow(row)
    for log in unfinished:
        print(f"{log}: not a finished match, so not recorded", file=sys.stderr)
    return 1 if unfinished else 0


if __name__ == "__main__":
    sys.exit(main())
