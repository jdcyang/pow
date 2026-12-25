#!/usr/bin/env bash
# Run one benchmark set through the C++ bench_runner.
# Usage: run_set.sh <set_name> <json_dir> <time_limit_seconds>
set -u
SET=$1
DIR=$2
LIMIT=${3:-300}
HERE=$(cd "$(dirname "$0")" && pwd)
RUNNER=$HERE/cpp/bench_runner
EXTRA_ARGS=${4:-}
OUT=$HERE/results/cpp_${SET}.csv
mkdir -p "$HERE/results"
# one file per invocation keeps progress robust; runner prints header each
# time, so strip duplicates
first=1
for f in "$DIR"/*.json; do
    if [ $first -eq 1 ]; then
        "$RUNNER" --time-limit "$LIMIT" $EXTRA_ARGS "$f" > "$OUT"
        first=0
    else
        "$RUNNER" --time-limit "$LIMIT" $EXTRA_ARGS "$f" | tail -n +2 >> "$OUT"
    fi
    echo "$(basename $f) done" >&2
done
echo "wrote $OUT" >&2
