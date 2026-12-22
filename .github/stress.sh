#!/usr/bin/env bash
# Usage: stress.sh MINUTES LIMIT_SECONDS OUT_DIR [CARGO_TEST_ARGS...]
# Alternates release and debug `cargo test` runs (all tests of the
# workspace by default; MODES=debug for debug only) for MINUTES.
# A run over LIMIT_SECONDS is a hang: the stacks of its test processes and
# its output are saved under OUT_DIR, then it is killed.
set -u
set -m  # each run in its own process group, so a hang is killed whole
minutes=$1 limit=$2 out=$3
shift 3
[ $# -eq 0 ] && set -- --workspace
modes=(--release "")
[ "${MODES:-}" = debug ] && modes=("")
mkdir -p "$out"
end=$(( $(date +%s) + minutes * 60 ))
runs=0 fails=0 hangs=0

stacks() {  # stacks of cargo's children (the running test binary) into $1
    for pid in $(pgrep -P "$2"); do
        echo "=== pid $pid: $(ps -o command= -p "$pid")"
        if [ "$(uname)" = Darwin ]; then
            sample "$pid" 3 -file "$1.$pid.sample" >/dev/null 2>&1
            echo "(see $(basename "$1").$pid.sample)"
        else
            sudo gdb -p "$pid" -batch -ex 'thread apply all bt' 2>&1
        fi
    done > "$1"
}

while [ "$(date +%s)" -lt "$end" ]; do
    for mode in "${modes[@]}"; do
        runs=$((runs + 1))
        log="$out/run.log"
        cargo test $mode "$@" >"$log" 2>&1 &
        pid=$!
        t0=$(date +%s)
        while kill -0 "$pid" 2>/dev/null && [ $(( $(date +%s) - t0 )) -lt "$limit" ]; do
            sleep 2
        done
        if kill -0 "$pid" 2>/dev/null; then
            hangs=$((hangs + 1))
            name="$out/hang-$runs${mode:+-release}"
            echo "run $runs ($mode): over ${limit}s"
            grep 'has been running for over' "$log" || true
            stacks "$name.stacks" "$pid"
            cp "$log" "$name.log"
            kill -9 -- "-$pid" 2>/dev/null
            wait "$pid" 2>/dev/null
        elif ! wait "$pid"; then
            fails=$((fails + 1))
            echo "run $runs ($mode): failed"
            grep -E '^test .* FAILED|panicked' "$log" | head -20
            cp "$log" "$out/fail-$runs${mode:+-release}.log"
        fi
    done
done
rm -f "$out/run.log"
echo "runs=$runs fails=$fails hangs=$hangs" | tee "$out/summary.txt"
[ "$hangs" -eq 0 ]
