# Training and match steps shared by pipeline.sh and long-run.sh, which source this.
# A net is named by its checkpoint directory, <net-id>-<superbatch>.

tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Always the main checkout, which holds the data and checkpoints every worktree shares.
root=$(dirname "$(git -C "$tools" rev-parse --path-format=absolute --git-common-dir)")
data=$root/data
checkpoints=$root/trainer/checkpoints
trainer_binaries=$root/trainer/target/release
engine=$data/bin/pgo-all-kb16-bin
runner=$data/bin/chess-runner
validation=$data/val-leela-may24.txt

# The match opponent that is Stockfish 18's own net, built into the engine.
stockfish_net=sf18-net
loader_threads=10
# Screening matches search this many nodes a move, about 8 times the games an hour of 10+0.1.
# They pick the same winner as timed matches but show larger gaps: +18 against +5 Elo, and
# -14 against -7. So they decide what to test further, not how much a net gains.
screening_nodes=10000
screening_rounds=20000
timed_rounds=4000
time_control=(--time 10000 --inc 100)
# Concurrency 22 played 2717 games/hour on the idle machine, 18 played 2276.
idle_concurrency=22

# `exec` leaves no shell in between, so that a signal to this job's child reaches the command.
in_trainer_shell() {
    (cd "$root/trainer" && exec nix develop "$root#trainer" -c "$@")
}

in_engine_shell() {
    (cd "$root" && nix develop -c "$@")
}

# Builds every trainer binary once, so source edits during a run can't change it.
build_trainer() {
    local log=$1
    in_trainer_shell cargo build --release --bins >"$log" 2>&1 ||
        { echo "trainer build FAILED, see $log"; return 1; }
}

# train <net-id> <training data> <trainer args...>
train() {
    local net_id=$1 training_data=$2 log=$data/$1-train.log
    shift 2
    local command=("$trainer_binaries/chess-trainer" "$training_data" --net-id "$net_id"
        --threads "$loader_threads" --out "$checkpoints" "$@")
    # record_result.py reads the recipe from this line.
    echo "Running ${command[*]}" >>"$log"
    in_trainer_shell "${command[@]}" >>"$log" 2>&1 ||
        { echo "$net_id: training FAILED, see $log"; return 1; }
    echo "$net_id: $(grep -a "Total Training" "$log" | tail -n 1)"
}

# Prints the net's loss on May against game results alone, then against scores alone.
validate_net() {
    local net=$1 result_share
    for result_share in 1.0 0.0; do
        echo "$net wdl $result_share $("$engine" validate --data "$validation" --positions 300000 \
            --wdl "$result_share" "$checkpoints/$net/quantised.bin" | tail -n 1)"
    done
}

# Prints how far the engine's quantised scores are from the trainer's float ones.
check_engine_against_float() {
    local net=$1
    in_trainer_shell "$trainer_binaries/check_net" "$checkpoints/$net" --data "$validation" \
        --positions 2000 2>&1 | tail -n 3
}

# player_options <e1|e2> <net>, one argument per line
player_options() {
    local side=$1 net=$2
    printf '%s\n' "--$side-name" "$net" "--$side-option" OwnBook=false
    [[ $net == "$stockfish_net" ]] && return
    printf '%s\n' "--$side-option" Evaluator=own \
        "--$side-option" "OwnEvalFile=$checkpoints/$net/quantised.bin"
}

# play_match <match name> <net> <rival> <rounds> <concurrency> [runner args...]
# The match name picks the log, data/<match name>.log, and the openings, so matches with
# different names start from different positions and a rerun from the same ones.
play_match() {
    local name=$1 net=$2 rival=$3 rounds=$4 concurrency=$5 log=$data/$1.log seed
    shift 5
    seed=$(cksum <<<"$name" | cut -d ' ' -f 1)
    local options
    mapfile -t options < <(player_options e1 "$net"; player_options e2 "$rival")
    # shellcheck disable=SC2016 # expanded inside the dev shell, which sets the book
    in_engine_shell bash -c '"$@" --openings "$CHESS_BOOK_UHO"' _ \
        "$runner" challenge "$engine" "$engine" "${options[@]}" \
        --rounds "$rounds" --concurrency "$concurrency" --seed "$seed" "$@" >"$log" 2>&1 ||
        { echo "$name: match FAILED, see $log"; return 1; }
    echo "== $name (concurrency $concurrency, opening seed $seed)"
    # The verdict has two spaces after "SPRT:", the running LLR lines one.
    grep -E "Score:|Games:|SPRT:  " "$log" | tail -n 3
    in_engine_shell "$tools/record_result.py" "$log"
}

# passes_sprt <net> <rival> <elo0,elo1> <concurrency>, searching fixed nodes
passes_sprt() {
    local net=$1 rival=$2 bounds=$3 concurrency=$4 name=$1-vs-$2
    play_match "$name" "$net" "$rival" "$screening_rounds" "$concurrency" \
        --nodes "$screening_nodes" "--sprt=$bounds" && grep -q "H1 accepted" "$data/$name.log"
}

# Plays a net that passed again on the clock, at a fixed length and on other openings: an
# SPRT that stops early overstates the gain, and a node count hides a slower net. Needs an
# otherwise idle machine.
confirm_on_the_clock() {
    local net=$1 rival=$2
    play_match "$net-vs-$rival-confirm" "$net" "$rival" "$timed_rounds" "$idle_concurrency" \
        "${time_control[@]}"
}
