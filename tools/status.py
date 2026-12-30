#!/usr/bin/env python3
"""Show what is training and playing now, and the latest results. Only reads logs."""
import argparse
import csv
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from bench_history import BENCH_FILE
from experiment_logs import data_dir, format_elo, parse_match, parse_training
from record_result import RESULTS_FILE

# Trainers and matches write far more often than this, so a quieter log has stopped.
QUIET_SECONDS = 5 * 60
RECENT_SECONDS = 24 * 3600
RECENT_RESULTS = 6
RECENT_LOSSES = 5
BAR_WIDTH = 30
CLEAR_SCREEN = "\x1b[H\x1b[2J"


def progress_bar(fraction):
    filled = int(fraction * BAR_WIDTH)
    return f"[{'#' * filled}{'.' * (BAR_WIDTH - filled)}] {fraction:4.0%}"


def finish_time(now, seconds_left):
    finish = datetime.fromtimestamp(now + seconds_left)
    day = "" if finish.date() == datetime.fromtimestamp(now).date() else f"{finish:%a} "
    left = str(timedelta(seconds=int(seconds_left) // 60 * 60))[:-3]
    return f"{day}{finish:%H:%M} ({left} left)"


def training_lines(training, now):
    losses = "  ".join(f"{loss:.6f}" for loss in training.losses[-RECENT_LOSSES:])
    return [
        f"TRAINING  {training.net_id}",
        f"  {progress_bar(training.fraction_done)}  superbatch {training.superbatch}/{training.end_superbatch}",
        f"  speed  {training.positions_per_second / 1000:.0f}k positions/s",
        f"  loss   {losses or 'after the first superbatch'}",
        f"  done   {finish_time(now, training.seconds_left)}",
    ]


def match_lines(match, started, now):
    lines = [
        f"MATCH     {match.net} vs {match.rival}",
        f"  {progress_bar(match.games / match.rounds)}  game {match.games}/{match.rounds}, {match.concurrency} at once",
    ]
    if match.games == 0:
        return lines
    lines.append(f"  score  {format_elo(match.elo, match.elo_error)} Elo")
    if match.llr:
        lines.append(f"  SPRT   {match.sprt_bounds}: LLR {match.llr}")
    games_per_second = match.games / max(now - started, 1)
    seconds_left = (match.rounds - match.games) / games_per_second
    limit = "by" if match.sprt_bounds else "at"
    lines.append(f"  speed  {games_per_second * 3600:.0f} games/hour")
    lines.append(f"  done   {limit} {finish_time(now, seconds_left)}")
    return lines


def creation_time(log):
    return float(subprocess.run(["stat", "-c", "%W", log], capture_output=True, text=True, check=True).stdout)


def run_lines(log, now):
    """What the run logging to `log` is doing, or nothing if it finished or isn't a run."""
    text = log.read_text(errors="replace")
    if match := parse_match(text):
        run, lines = match, match_lines(match, creation_time(log), now)
    elif training := parse_training(text):
        run, lines = training, training_lines(training, now)
    else:
        return []
    if run.is_finished:
        return []
    quiet_seconds = now - log.stat().st_mtime
    if quiet_seconds > QUIET_SECONDS:
        stopped = datetime.fromtimestamp(log.stat().st_mtime)
        return [f"STOPPED   {log.name}, unfinished, last written {stopped:%a %H:%M}", ""]
    return [*lines, f"  log    {log}", ""]


def last_rows(tsv, count):
    if not tsv.exists():
        return []
    with open(tsv, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))[-count:]


def result_lines(data):
    rows = last_rows(data / RESULTS_FILE, RECENT_RESULTS)
    return ["RESULTS   newest first"] + [
        f"  {row['finished'][5:]}  {row['net']} vs {row['rival']}: {row['elo']} Elo, "
        f"{row['games']} games, {row['verdict']}" + (f" ({row['sprt']})" if row["sprt"] else "")
        for row in reversed(rows)
    ]


def bench_lines(data):
    return [
        "",
        *(
            f"SPEED     {row['commit']}  {int(row['own_nps']) / 1000:.0f}k nodes/s own net, "
            f"{int(row['stockfish_nps']) / 1000:.0f}k Stockfish net"
            for row in last_rows(data / BENCH_FILE, 1)
        ),
    ]


def status(data, now):
    logs = [log for log in data.glob("*.log") if now - log.stat().st_mtime < RECENT_SECONDS]
    logs.sort(key=lambda log: log.stat().st_mtime, reverse=True)
    runs = [line for log in logs for line in run_lines(log, now)]
    if not any(line.startswith(("TRAINING", "MATCH")) for line in runs):
        runs = ["IDLE      nothing is writing a training or match log", "", *runs]
    heading = f"{datetime.fromtimestamp(now):%a %H:%M:%S}"
    return "\n".join([heading, "", *runs, *result_lines(data), *bench_lines(data)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="print the status once instead of live")
    parser.add_argument("--interval", type=float, default=5, help="seconds between updates")
    parser.add_argument("--data", type=Path, help="directory of logs; the main checkout's data/ by default")
    args = parser.parse_args()

    data = args.data or data_dir()
    if args.once:
        print(status(data, time.time()))
        return
    try:
        while True:
            print(CLEAR_SCREEN + status(data, time.time()), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
