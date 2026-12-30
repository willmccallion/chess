#!/usr/bin/env bash
# Usage: long-run.sh <net-id> <trainer args...>
# A long run like all-kb16's, 1000 superbatches on the full Leela binpack, with the recipe
# in <trainer args>, for example
#   long-run.sh all-b64k --lr 0.001 --wdl 0.15 --batch-size 65536
# To continue a stopped run, repeat its arguments and add --resume <checkpoint directory>.
# Then validate every 100th checkpoint on May, check the engine against float, play an SPRT
# at fixed nodes against all-kb16-1000 (and 4000 timed games if it passes), and play 1000 rounds
# against Stockfish 18's net.
set -uo pipefail
# shellcheck source=experiment_steps.sh
source "$(dirname "$0")/experiment_steps.sh"

superbatches=1000
best_net=all-kb16-1000

net_id=${1:?usage: long-run.sh <net-id> <trainer args...>}
shift
[[ $# -gt 0 ]] || { echo "usage: long-run.sh <net-id> <trainer args...>"; exit 1; }
net=$net_id-$superbatches
[[ ! -e $checkpoints/$net ]] || { echo "$checkpoints/$net already exists"; exit 1; }

build_trainer "$data/$net_id-build.log" || exit 1
train "$net_id" "$data/leela/train-all.binpack" --superbatches "$superbatches" --save-rate 50 \
    --score-scale 282 "$@" || exit 1

for superbatch in $(seq 100 100 "$superbatches"); do
    validate_net "$net_id-$superbatch"
done
check_engine_against_float "$net"

idle_machine_concurrency() { echo "$idle_concurrency"; }
sprt_then_confirm "$net" "$best_net" 0,10 idle_machine_concurrency
play_match "$net-vs-$stockfish_net" "$net" "$stockfish_net" 1000 "$idle_concurrency" "${time_control[@]}"
echo "long run done"
