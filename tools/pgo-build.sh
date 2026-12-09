#!/usr/bin/env bash
# Profile-guided release build: build an instrumented engine, run it on searches with both
# evaluators and on own-network self-play, then rebuild with the recorded profile.
#
# Usage: tools/pgo-build.sh <own-network quantised.bin>
# Run inside `nix develop`. The optimised binary ends up at target/pgo/release/chess.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 <own-network quantised.bin>" >&2
    exit 1
fi

own_net=$(realpath "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
profile_dir="$root/target/pgo-profiles"
instrumented_target="$root/target/pgo-instrumented"
optimised_target="$root/target/pgo"
llvm_profdata="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-profdata"
# Self-play positions to profile; enough for every search path to show up often. One
# thread, since instrumented threads all contend for the same profile counters.
profile_positions=2000

cd "$root"
rm -rf "$profile_dir"

# `--config` appends to the rustflags in .cargo/config.toml rather than replacing them,
# so target-cpu=native and the other flags still apply.
cargo build --release --target-dir "$instrumented_target" \
    --config "build.rustflags=[\"-Cprofile-generate=$profile_dir\"]"
instrumented="$instrumented_target/release/chess"

"$instrumented" bench >/dev/null
"$instrumented" --eval own --own-net "$own_net" bench >/dev/null
selfplay=$(mktemp -d)
trap 'rm -rf "$selfplay"' EXIT
"$instrumented" datagen --eval own --own-net "$own_net" --out "$selfplay/positions.txt" \
    --positions "$profile_positions" --threads 1 --seed 1 >/dev/null 2>&1

"$llvm_profdata" merge -o "$profile_dir/merged.profdata" "$profile_dir"
cargo build --release --target-dir "$optimised_target" \
    --config "build.rustflags=[\"-Cprofile-use=$profile_dir/merged.profdata\"]"
echo "$optimised_target/release/chess"
