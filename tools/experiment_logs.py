"""Reads the logs training runs and engine matches write to data/."""
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NET_NAME = re.compile(r"Net Name\s*: (\S+)")
END_SUPERBATCH = re.compile(r"End Superbatch\s*: (\d+)")
SUPERBATCH_POSITIONS = re.compile(r"Positions / Superbatch\s*: (\d+)")
SUPERBATCH_PROGRESS = re.compile(r"superbatch (\d+) \[([\d.]+)% \(\d+/\d+ batches, (\d+) pos/sec")
SUPERBATCH_DONE = re.compile(r"superbatch (\d+) \| time [\d.]+s \| running loss ([\d.]+) \| (\d+) pos/sec")
TRAINER_COMMAND = re.compile(r"chess-trainer \S+ (--.*?)`?$", re.M)
TRAINING_FINISHED = "Total Training Time"
# Trainer flags that say where a run reads and writes, not how it trains.
BOOKKEEPING_FLAGS = {"--net-id", "--out", "--threads", "--save-rate", "--resume"}

TOURNAMENT = re.compile(r"^Tournament: (\S+) vs (\S+)$", re.M)
ROUNDS = re.compile(r"^Rounds: (\d+), Concurrency: (\d+)", re.M)
NODES_PER_MOVE = re.compile(r"^Nodes per move: (\d+)", re.M)
TIME_CONTROL = re.compile(r"^Time control: (\d+)ms \+ (\d+)ms/move$", re.M)
SPRT_BOUNDS = re.compile(r"^SPRT: elo0=(\S+) elo1=(\S+)", re.M)
GAME = re.compile(r"^Game +\d+/\d+: (\S+) vs \S+ -> (1-0|0-1|1/2-1/2) ", re.M)
RUNNING_LLR = re.compile(r"^  SPRT: LLR (\S+) \[(\S+), (\S+)\]", re.M)
FINAL_SCORE = re.compile(r"^  Score: \S+ - \S+  \[(\S+)(?: \+/- (\d+))? Elo\]", re.M)
VERDICT = re.compile(r"^  SPRT:  (H1 accepted|H0 accepted|inconclusive)", re.M)

Z_95 = 1.96


def data_dir():
    """The main checkout's data/, which every worktree's experiments share."""
    git_dir = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
    ).stdout.strip()
    return Path(git_dir).parent / "data"


@dataclass(frozen=True)
class Training:
    net_id: str
    superbatch: int
    end_superbatch: int
    fraction_done: float
    positions_per_second: int
    losses: tuple[float, ...]
    seconds_left: float
    is_finished: bool


@dataclass(frozen=True)
class Match:
    net: str
    rival: str
    games: int
    rounds: int
    concurrency: int
    pace: str
    elo: float
    elo_error: float
    sprt_bounds: str
    llr: str
    verdict: str
    is_finished: bool


def parse_training(text):
    """The training run `text` logs, or None if it hasn't reached its first superbatch."""
    text = ANSI.sub("", text)
    net_id, end, positions = (p.search(text) for p in (NET_NAME, END_SUPERBATCH, SUPERBATCH_POSITIONS))
    if not (net_id and end and positions):
        return None
    done = SUPERBATCH_DONE.findall(text)
    in_progress = SUPERBATCH_PROGRESS.findall(text)
    if not in_progress:
        return None
    superbatch, percent, speed = in_progress[-1]
    completed = int(superbatch) - 1 + float(percent) / 100
    if done and done[-1][0] == superbatch:
        completed = int(superbatch)
        speed = done[-1][2]
    remaining_positions = (int(end[1]) - completed) * int(positions[1])
    return Training(
        net_id=net_id[1],
        superbatch=int(superbatch),
        end_superbatch=int(end[1]),
        fraction_done=completed / int(end[1]),
        positions_per_second=int(speed),
        losses=tuple(float(loss) for _, loss, _ in done),
        seconds_left=remaining_positions / max(int(speed), 1),
        is_finished=TRAINING_FINISHED in text,
    )


def training_settings(text):
    """The trainer flags that define the recipe in a training log, or an empty string."""
    command = TRAINER_COMMAND.search(ANSI.sub("", text))
    if not command:
        return ""
    flags = re.findall(r"(--\S+) (\S+)", command[1])
    return " ".join(f"{flag} {value}" for flag, value in flags if flag not in BOOKKEEPING_FLAGS)


def elo_with_error(wins, draws, losses):
    """The Elo a score implies and its 95% error, counting games as independent."""
    games = wins + draws + losses
    points = wins + draws / 2
    if points in (0, games):
        return (math.inf if wins else -math.inf if losses else 0.0), math.inf
    score = points / games
    variance = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score**2) / games
    elo = -400 * math.log10(1 / score - 1)
    elo_per_score = 400 / math.log(10) / (score * (1 - score))
    return elo, Z_95 * math.sqrt(variance / games) * elo_per_score


def match_pace(text):
    """What limited the engines: `10+0.1` seconds or `10k nodes`, or `time odds`."""
    if nodes := NODES_PER_MOVE.search(text):
        return f"{int(nodes[1]) / 1000:g}k nodes"
    if clock := TIME_CONTROL.search(text):
        return f"{int(clock[1]) / 1000:g}+{int(clock[2]) / 1000:g}"
    return "time odds"


def parse_match(text):
    """The match `text` logs, or None if it isn't a match log."""
    players, rounds = TOURNAMENT.search(text), ROUNDS.search(text)
    if not (players and rounds):
        return None
    net, rival = players.groups()
    wins = draws = losses = 0
    for white, result in GAME.findall(text):
        if result == "1/2-1/2":
            draws += 1
        elif (result == "1-0") == (white == net):
            wins += 1
        else:
            losses += 1
    elo, elo_error = elo_with_error(wins, draws, losses)
    final = FINAL_SCORE.search(text)
    if final and final[2]:
        elo, elo_error = float(final[1]), float(final[2])
    bounds, llrs, verdict = SPRT_BOUNDS.search(text), RUNNING_LLR.findall(text), VERDICT.search(text)
    return Match(
        net=net,
        rival=rival,
        games=wins + draws + losses,
        rounds=int(rounds[1]),
        concurrency=int(rounds[2]),
        pace=match_pace(text),
        elo=elo,
        elo_error=elo_error,
        sprt_bounds=f"{bounds[1]},{bounds[2]}" if bounds else "",
        llr="{} [{}, {}]".format(*llrs[-1]) if llrs else "",
        verdict=verdict[1] if verdict else "",
        is_finished=final is not None,
    )


def format_elo(elo, elo_error):
    if math.isinf(elo):
        return "+inf" if elo > 0 else "-inf"
    # Rounding to an integer first keeps a score just below even from showing as -0.
    estimate = round(elo)
    return f"{estimate:+d} ±{elo_error:.0f}" if estimate else f"0 ±{elo_error:.0f}"
