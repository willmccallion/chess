#!/usr/bin/env bash
# Usage: pipeline.sh <plan file>
# Screen training changes, training the next net while the last one plays its matches.
#
# Each line of the plan is one screen; blank lines and lines starting with # are skipped:
#   <net-id> <baseline net> <elo0,elo1> <trainer args...>
#   fin-jun-x fin-jun-orig-60 0,10 --lr 0.001 --wdl 0.15
# It trains 60 superbatches on June 2024, validates on May, checks the engine against float
# and plays an SPRT at fixed nodes against the baseline, then 4000 timed games if that
# passes. The baseline may come from an earlier line. To play a net that is already trained, write
# "trained" in place of the trainer args.
set -uo pipefail
# shellcheck source=experiment_steps.sh
source "$(dirname "$0")/experiment_steps.sh"

superbatches=60
training_data=$data/leela/test80-2024-06-jun-2tb7p.min-v2.v6.binpack
# Leaves the loader its 10 of the machine's 28 threads, and 2 spare.
training_concurrency=16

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

# Trains the net if needed and measures it, keeping all GPU work out of the match jobs.
prepare_net() {
    local net_id=$1 net=$1-$superbatches
    shift
    if [[ $* != trained ]]; then
        train "$net_id" "$training_data" --superbatches "$superbatches" "$@" || return 1
    fi
    validate_net "$net"
    check_engine_against_float "$net"
}

# Plays the net's matches once no other screen's are being played.
play_screen() {
    local net=$1 baseline=$2 bounds=$3
    (
        flock 9
        sprt_then_confirm "$net" "$baseline" "$bounds" match_concurrency
    ) 9>"$state/match-lock"
}

run_screens() {
    local net_id baseline bounds trainer_args
    while read -r -u 3 net_id baseline bounds trainer_args; do
        # shellcheck disable=SC2086 # the plan's trainer args are split on spaces
        prepare_net "$net_id" $trainer_args || continue
        play_screen "$net_id-$superbatches" "$baseline" "$bounds" &
    done 3<"$state/screens"
    touch "$state/training-finished"
    wait
}

grep -vE '^[[:space:]]*(#|$)' "$plan" >"$state/screens" || { echo "$plan has no screens"; exit 1; }
check_plan || exit 1
build_trainer "$data/pipeline-build.log" || exit 1
run_screens
echo "pipeline done"
