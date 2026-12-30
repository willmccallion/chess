#!/usr/bin/env bash
# Usage: pipeline.sh <plan file>
# Screen training changes, training the next net while the last one plays its matches.
#
# Each line of the plan is one screen; blank lines and lines starting with # are skipped:
#   <net-id> <baseline net> <elo0,elo1> <trainer args...>
#   fin-jun-x fin-jun-orig-60 0,10 --lr 0.001 --wdl 0.15
# It trains 60 superbatches on June 2024. While that runs, the superbatch-20 checkpoint plays
# the baseline's, and training stops if it is clearly behind. A net that finishes is
# validated on May, checked against float and plays an SPRT at fixed nodes against the
# baseline. Those that pass play 4000 timed games once all training is over. The baseline
# may come from an earlier line. To play a net that is already trained, write "trained" in
# place of the trainer args.
set -uo pipefail
# shellcheck source=experiment_steps.sh
source "$(dirname "$0")/experiment_steps.sh"

superbatches=60
training_data=$data/leela/test80-2024-06-jun-2tb7p.min-v2.v6.binpack
# Fixed-node matches at this concurrency left training at full speed.
training_concurrency=14
# Three recipes scored -14, -18 and +8 Elo here and -14, -10 and +8 at superbatch 60.
early_superbatch=20
# Low bounds, so that only nets clearly behind are stopped: recipes that change over the run
# are judged part-way through their change.
early_bounds=-20,0
early_rounds=3000
checkpoint_poll_seconds=${CHECKPOINT_POLL_SECONDS:-20}

plan=${1:?usage: pipeline.sh <plan file>}
state=$(mktemp -d)
trap 'rm -r "$state"' EXIT

# Prints what is wrong with the plan, so a mistake in the last line shows before hours of
# training rather than after.
check_plan() {
    local net_id baseline bounds trainer_args net planned=" " problems=0
    while read -r net_id baseline bounds trainer_args; do
        net=$net_id-$superbatches
        if [[ -z $trainer_args ]]; then
            echo "$net_id: expected <net-id> <baseline net> <elo0,elo1> <trainer args...>"
            problems=1
            continue
        fi
        if [[ $trainer_args == trained && ! -e $checkpoints/$net/quantised.bin ]]; then
            echo "$net_id: marked trained, but $checkpoints/$net has no quantised.bin"
            problems=1
        elif [[ $trainer_args != trained && -e $checkpoints/$net ]]; then
            echo "$net_id: $checkpoints/$net already exists; pick another id or mark it trained"
            problems=1
        fi
        if [[ $planned == *" $net "* ]]; then
            echo "$net_id: planned twice"
            problems=1
        fi
        if [[ $planned != *" $baseline "* && ! -e $checkpoints/$baseline/quantised.bin ]]; then
            echo "$net_id: baseline $baseline is neither trained nor earlier in the plan"
            problems=1
        fi
        planned+="$net "
    done <"$state/screens"
    return "$problems"
}

match_concurrency() {
    if [[ -e $state/training-finished ]]; then
        echo "$idle_concurrency"
    else
        echo "$training_concurrency"
    fi
}

is_running() {
    kill -0 "$1" 2>/dev/null
}

# Waits until the trainer has saved the net, or fails if `training`, its job, ends first.
wait_for_checkpoint() {
    local net=$1 training=$2 log=$3
    # The trainer colours the name, so an escape code or a bracket follows it.
    until grep -aqE "Saved \[.*$net[^0-9]" "$log" 2>/dev/null; do
        is_running "$training" || return 1
        sleep "$checkpoint_poll_seconds"
    done
}

# Plays the net's early checkpoint against the baseline's, and ends `training`, the job
# training the net, if it is clearly behind.
take_early_look() {
    local net_id=$1 baseline_id=${2%-*} training=$3
    local early=$net_id-$early_superbatch rival=$baseline_id-$early_superbatch
    if [[ ! -e $checkpoints/$rival/quantised.bin ]]; then
        echo "$net_id: no early look, $rival has no quantised.bin"
        return
    fi
    wait_for_checkpoint "$early" "$training" "$data/$net_id-train.log" || return
    (
        flock 9
        is_running "$training" || exit
        play_match "$early-vs-$rival" "$early" "$rival" "$early_rounds" "$training_concurrency" \
            --nodes "$screening_nodes" "--sprt=$early_bounds" || exit
        if grep -q "H0 accepted" "$data/$early-vs-$rival.log" && is_running "$training"; then
            touch "$state/$net_id-behind"
            # The job is a shell; the trainer is its child.
            pkill -P "$training"
        fi
    ) 9>"$state/match-lock"
}

# Trains the net, unless its early checkpoint shows it clearly behind the baseline.
train_unless_behind() {
    local net_id=$1 baseline=$2 training outcome
    shift 2
    train "$net_id" "$training_data" --superbatches "$superbatches" "$@" >"$state/$net_id-outcome" &
    training=$!
    take_early_look "$net_id" "$baseline" "$training" &
    wait "$training"
    outcome=$?
    if [[ -e $state/$net_id-behind ]]; then
        echo "$net_id: stopped early, clearly behind $baseline at superbatch $early_superbatch"
        return 1
    fi
    cat "$state/$net_id-outcome"
    return "$outcome"
}

# Trains the net if needed and measures it, keeping all GPU work out of the match jobs.
prepare_net() {
    local net_id=$1 baseline=$2 net=$1-$superbatches
    shift 2
    if [[ $* != trained ]]; then
        train_unless_behind "$net_id" "$baseline" "$@" || return 1
    fi
    validate_net "$net"
    check_engine_against_float "$net"
}

# Plays the net's SPRT once no other match is being played, and notes a pass for later.
play_screen() {
    local net=$1 baseline=$2 bounds=$3
    (
        flock 9
        passes_sprt "$net" "$baseline" "$bounds" "$(match_concurrency)" || exit
        echo "$net $baseline" >>"$state/passed"
        echo "$net: passed, to be confirmed on the clock after all training"
    ) 9>"$state/match-lock"
}

run_screens() {
    local net_id baseline bounds trainer_args
    while read -r -u 3 net_id baseline bounds trainer_args; do
        if [[ ! -e $checkpoints/$baseline/quantised.bin ]]; then
            echo "$net_id: skipped, its baseline $baseline was not trained"
            continue
        fi
        # shellcheck disable=SC2086 # the plan's trainer args are split on spaces
        prepare_net "$net_id" "$baseline" $trainer_args || continue
        play_screen "$net_id-$superbatches" "$baseline" "$bounds" &
    done 3<"$state/screens"
    touch "$state/training-finished"
    wait
}

confirm_passes() {
    local net baseline
    [[ -e $state/passed ]] || return
    while read -r -u 3 net baseline; do
        confirm_on_the_clock "$net" "$baseline"
    done 3<"$state/passed"
}

grep -vE '^[[:space:]]*(#|$)' "$plan" >"$state/screens" || { echo "$plan has no screens"; exit 1; }
check_plan || exit 1
build_trainer "$data/pipeline-build.log" || exit 1
run_screens
confirm_passes
echo "pipeline done"
