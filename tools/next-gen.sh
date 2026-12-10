#!/usr/bin/env bash
# Turn a finished generation of self-play data into a network and test it: hold out
# positions for validation, convert and shuffle the rest, mix them with every earlier
# generation, train, compare held-out loss with a baseline network and play an SPRT match
# against it.
#
# Usage: tools/next-gen.sh <generation> <net-id> <baseline quantised.bin> [engine]
#
# Run inside `nix develop` from the directory holding data/ and trainer/checkpoints/. Reads
# every data/gen<N>[a-z].txt part and data/gen<0..N-1>-shuffled.data. The trainer and the
# default engine (target/release/chess) come from this script's checkout, so the network
# is trained and played at the same architecture.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "usage: $0 <generation> <net-id> <baseline quantised.bin> [engine]" >&2
    exit 1
fi
: "${CHESS_BOOK_UHO:?run inside nix develop}"

generation=$1
net_id=$2
root=$(cd "$(dirname "$0")/.." && pwd)
baseline=$(realpath "$3")
engine=$(realpath "${4:-$root/target/release/chess}")
data=$PWD/data
checkpoints=$PWD/trainer/checkpoints
held_out_lines=1000000
# Leaves a few of the machine's threads free for the match runner itself.
match_concurrency=18

shopt -s nullglob
parts=("$data/gen$generation"[a-z].txt)
shopt -u nullglob
if [[ ${#parts[@]} -eq 0 ]]; then
    echo "no data/gen${generation}[a-z].txt parts in $PWD" >&2
    exit 1
fi

validation="$data/val-gen$generation.txt"
training="$data/gen$generation-train.txt"
awk -v held_out="$held_out_lines" -v validation="$validation" -v training="$training" \
    'NR <= held_out { print > validation; next } { print > training }' "${parts[@]}"

shuffled=()
for earlier in $(seq 0 "$generation"); do
    shuffled+=("$data/gen$earlier-shuffled.data")
done
mix="$data/gen0-$generation-mix.data"
# shellcheck disable=SC2016 # expanded by the inner shell, from the arguments after `_`
nix develop "$root#trainer" -c bash -c '
    set -euo pipefail
    training=$1 converted=$2 shuffled=$3 mix=$4
    shift 4
    bullet-utils convert --from text --input "$training" --output "$converted"
    bullet-utils shuffle --input "$converted" --output "$shuffled" --mem-used-mb 16000
    bullet-utils interleave "$@" --output "$mix" >/dev/null
' _ "$training" "$data/gen$generation.data" "${shuffled[-1]}" "$mix" "${shuffled[@]}"

(cd "$root/trainer" && nix develop "$root#trainer" -c cargo run --release --bin chess-trainer -- \
    "$mix" --net-id "$net_id" --out "$checkpoints") >"$data/$net_id-train.log" 2>&1
network=$(printf '%s\n' "$checkpoints/$net_id"-*/quantised.bin | sort -V | tail -n 1)

for held_out in "$data/val-gen$((generation - 1)).txt" "$validation"; do
    [[ -e $held_out ]] || continue
    echo "== $(basename "$held_out")"
    "$engine" validate --data "$held_out" "$baseline" "$network" | tail -n 2
done

baseline_name=$(basename "$(dirname "$baseline")")
new_name=$(basename "$(dirname "$network")")
"$engine" challenge "$engine" "$engine" --e1-name "$new_name" --e2-name "$baseline_name" \
    --e1-option OwnBook=false --e1-option Evaluator=own --e1-option "OwnEvalFile=$network" \
    --e2-option OwnBook=false --e2-option Evaluator=own --e2-option "OwnEvalFile=$baseline" \
    --time 10000 --inc 100 --rounds 4000 --concurrency "$match_concurrency" --openings "$CHESS_BOOK_UHO" \
    --sprt 0,10 >"$data/$new_name-vs-$baseline_name.log" 2>&1
grep -E "Score:|Games:|SPRT: " "$data/$new_name-vs-$baseline_name.log" | tail -n 3
