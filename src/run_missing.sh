#!/usr/bin/env bash
# run_missing.sh <set> <runner_name> <json_dir> <time_limit> [extra_args]
# Runs only problems not yet present in results/<runner_name>.csv and appends.
set -u
SET=$1
NAME=$2
DIR=$3
LIM=$4
EXTRA=${5:-}
ROOT=$(cd "$(dirname "$0")" && pwd)
OUT=$ROOT/results/${NAME}.csv
mkdir -p $ROOT/results
# existing problem names in csv
HAVE=$(mktemp)
[ -f "$OUT" ] && tail -n +2 "$OUT" | cut -d, -f1 | sort > $HAVE || : > $HAVE
HEADER=0
[ -f "$OUT" ] || HEADER=1
for f in "$DIR"/*.json; do
    name=$(basename "$f" .json)
    grep -qx "$name" $HAVE && continue
    if [ $HEADER -eq 1 ]; then
        $ROOT/cpp/bench_runner --time-limit "$LIM" $EXTRA "$f" > "$OUT"
        HEADER=0
    else
        $ROOT/cpp/bench_runner --time-limit "$LIM" $EXTRA "$f" | tail -n +2 >> "$OUT"
    fi
    echo "$name done" >&2
    echo "$name" >> $HAVE
done
rm -f $HAVE
echo "run_missing $NAME complete" >&2
