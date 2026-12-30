#!/usr/bin/env python3
"""Show what is training and playing now, and the latest results. Only reads logs."""
import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from bench_history import BENCH_FILE
from experiment_logs import ANSI, data_dir, format_elo, parse_match, parse_training
from record_result import RESULTS_FILE

# Trainers and matches write far more often than this, so a quieter log has stopped.
QUIET_SECONDS = 5 * 60
RECENT_SECONDS = 24 * 3600
RECENT_RESULTS = 6
RECENT_LOSSES = 5
BAR_WIDTH = 40
TITLE_WIDTH = 10
CURSOR_HOME = "\x1b[H"
CLEAR_LINE_END = "\x1b[K"
CLEAR_BELOW = "\x1b[J"

# The terminal's own palette, so the view follows its theme.
BOLD, DIM, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN = (1, 2, 31, 32, 33, 34, 35, 36)


def styled(text, *codes):
    return f"\x1b[{';'.join(map(str, codes))}m{text}\x1b[0m"


def title(name, color, text=""):
    return styled(f"{name:{TITLE_WIDTH}}", BOLD, color) + text


def field(name, value):
    return f"  {styled(f'{name:6}', DIM)} {value}"


def progress_bar(fraction, color):
    filled = int(fraction * BAR_WIDTH)
    bar = styled("█" * filled, color) + styled("░" * (BAR_WIDTH - filled), DIM)
    return f"{bar} {styled(f'{fraction:4.0%}', BOLD)}"


def elo_color(elo, elo_error):
    """Green for a gain and red for a loss beyond the error, yellow when it can't tell."""
    if elo - elo_error > 0:
        return GREEN
    return RED if elo + elo_error < 0 else YELLOW


def finish_time(now, seconds_left):
    finish = datetime.fromtimestamp(now + seconds_left)
    day = "" if finish.date() == datetime.fromtimestamp(now).date() else f"{finish:%a} "
    left = str(timedelta(seconds=int(seconds_left) // 60 * 60))[:-3]
    return f"{styled(f'{day}{finish:%H:%M}', BOLD)} {styled(f'({left} left)', DIM)}"


def training_lines(training, now):
    *earlier, latest = training.losses[-RECENT_LOSSES:] or ["after the first superbatch"]
    losses = "".join(styled(f"{loss:.6f}  ", DIM) for loss in earlier) + str(latest)
    superbatch = f"superbatch {training.superbatch}/{training.end_superbatch}"
    return [
        title("TRAINING", CYAN, styled(training.net_id, BOLD)),
        f"  {progress_bar(training.fraction_done, CYAN)}  {superbatch}",
        field("speed", f"{training.positions_per_second / 1000:.0f}k positions/s"),
        field("loss", losses),
        field("done", finish_time(now, training.seconds_left)),
    ]


def match_lines(match, started, now):
    game = f"game {match.games}/{match.rounds}, {match.concurrency} at once, {match.pace}"
    lines = [
        title("MATCH", MAGENTA, f"{styled(match.net, BOLD)} vs {match.rival}"),
        f"  {progress_bar(match.games / match.rounds, MAGENTA)}  {game}",
    ]
    if match.games == 0:
        return lines
    elo = styled(f"{format_elo(match.elo, match.elo_error)} Elo", BOLD, elo_color(match.elo, match.elo_error))
    lines.append(field("score", elo))
    if match.llr:
        lines.append(field("SPRT", f"{match.sprt_bounds}: LLR {match.llr}"))
    games_per_second = match.games / max(now - started, 1)
    seconds_left = (match.rounds - match.games) / games_per_second
    limit = "by" if match.sprt_bounds else "at"
    lines.append(field("speed", f"{games_per_second * 3600:.0f} games/hour"))
    lines.append(field("done", f"{limit} {finish_time(now, seconds_left)}"))
    return lines


def creation_time(log):
    return float(subprocess.run(["stat", "-c", "%W", log], capture_output=True, text=True, check=True).stdout)


def run_lines(log, now):
    """What the run logging to `log` is doing, or nothing if it finished, stopped or isn't a run."""
    text = log.read_text(errors="replace")
    if match := parse_match(text):
        run, lines = match, match_lines(match, creation_time(log), now)
    elif training := parse_training(text):
        run, lines = training, training_lines(training, now)
    else:
        return [], []
    if run.is_finished:
        return [], []
    written = log.stat().st_mtime
    if now - written > QUIET_SECONDS:
        when = styled(f"unfinished, last written {datetime.fromtimestamp(written):%a %H:%M}", DIM)
        return [], [title("STOPPED", RED, f"{log.name}  {when}")]
    return [*lines, field("log", styled(log, DIM)), ""], []


def last_rows(tsv, count):
    if not tsv.exists():
        return []
    with open(tsv, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))[-count:]


def verdict_text(verdict, bounds):
    color = {"H1 accepted": GREEN, "H0 accepted": RED}.get(verdict, DIM)
    return styled(verdict, color) + (styled(f" ({bounds})", DIM) if bounds else "")


def recorded_elo_color(elo):
    """The colour of an Elo as results.tsv holds it, such as `+9 ±5` or `-inf`."""
    estimate, _, error = elo.partition(" ±")
    return elo_color(float(estimate), float(error or 0))


def result_lines(data):
    rows = last_rows(data / RESULTS_FILE, RECENT_RESULTS)[::-1]
    names = [f"{row['net']} vs {row['rival']}" for row in rows]
    name_width = max(map(len, names), default=0)
    return [title("RESULTS", BLUE, styled("newest first", DIM))] + [
        f"  {styled(row['finished'][5:], DIM)}  {name:{name_width}}  "
        f"{styled(f'{row['elo']:>10} Elo', recorded_elo_color(row['elo']))}  "
        f"{row['games']:>5} games  {styled(f'{row['pace']:9}', DIM)}  {verdict_text(row['verdict'], row['sprt'])}"
        for row, name in zip(rows, names)
    ]


def bench_lines(data):
    return [
        title("SPEED", BLUE, styled(row["commit"], DIM))
        + f"  {int(row['own_nps']) / 1000:.0f}k nodes/s own net, "
        f"{int(row['stockfish_nps']) / 1000:.0f}k Stockfish net"
        for row in last_rows(data / BENCH_FILE, 1)
    ]


def status(data, now):
    logs = [log for log in data.glob("*.log") if now - log.stat().st_mtime < RECENT_SECONDS]
    logs.sort(key=lambda log: log.stat().st_mtime, reverse=True)
    running, stopped = [], []
    for log in logs:
        running_lines, stopped_lines = run_lines(log, now)
        running += running_lines
        stopped += stopped_lines
    if not running:
        running = [title("IDLE", YELLOW, "nothing is writing a training or match log"), ""]
    if stopped:
        stopped.append("")
    heading = styled(f"{datetime.fromtimestamp(now):%a %H:%M:%S}", DIM)
    return "\n".join([heading, "", *running, *stopped, *result_lines(data), "", *bench_lines(data)])


def redraw(text):
    """Draws over the last view in place, which flickers less than clearing the screen."""
    lines = "".join(f"{line}{CLEAR_LINE_END}\n" for line in text.splitlines())
    print(CURSOR_HOME + lines + CLEAR_BELOW, end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="print the status once instead of live")
    parser.add_argument("--interval", type=float, default=5, help="seconds between updates")
    parser.add_argument("--data", type=Path, help="directory of logs; the main checkout's data/ by default")
    args = parser.parse_args()

    data = args.data or data_dir()
    if args.once:
        view = status(data, time.time())
        shows_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        print(view if shows_color else ANSI.sub("", view))
        return
    try:
        while True:
            redraw(status(data, time.time()))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
