#!/usr/bin/env bash
# Clarabel paper reproduction pipeline (idempotent).
# Usage:
#   ./reproduce.sh            # run all incomplete stages
#   ./reproduce.sh selftest   # end-to-end smoke test on 2 tiny problems
#   ./reproduce.sh data|gen|run|analyze|report
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
JULIA=/home/yang/potf/toolchain/julia-1.10.10/bin/julia
PROJ=$ROOT/gen
export PATH=$(dirname $JULIA):$PATH

# expected problem counts per set (dir:count:time_limit)
SETS="maros:138:300 sslsq:46:300 mpc:71:300 netlib_feasible:117:300 netlib_infeasible:29:300 cblib_exp:47:300 opf_lp:198:300 opf_socp:183:300 sdplib:64:1800"

count_json() { ls "$ROOT/problems/$1" 2>/dev/null | grep -c '\.json$'; }
count_rows() { [ -f "$2" ] && echo $(( $(wc -l < "$2") - 1 )) || echo 0; }

stage_data() {
    echo "=== data inventory ==="
    for s in $SETS; do
        set -- ${s//:/ }
        printf "%-18s json=%s (expect %s)\n" "$1" "$(count_json $1)" "$2"
    done
}

stage_gen() {
    echo "=== generation (Julia) ==="
    for s in $SETS; do
        set -- ${s//:/ }
        have=$(count_json $1)
        if [ "$have" -ne "$2" ]; then
            echo "generating $1 (have $have/$2)"
            (cd $PROJ && $JULIA --project=. generate.jl $1) || echo "GEN FAILED: $1"
        fi
    done
}

stage_run() {
    echo "=== solving ==="
    mkdir -p $ROOT/results
    for s in $SETS; do
        set -- ${s//:/ } ; name=$1 ; lim=$3
        csv=$ROOT/results/cpp_${name}.csv
        have=$(count_rows $name $csv)
        if [ "$have" -lt "$2" ]; then
            echo "cpp $name: $have/$2 (missing only)"
            $ROOT/run_missing.sh $name cpp_$name $ROOT/problems/$name $lim \
                2>$ROOT/results/${name}_cpp.log
        fi
        jcsv=$ROOT/results/jl_${name}.csv
        have=$(count_rows $name $jcsv)
        if [ "$have" -lt "$2" ]; then
            echo "julia $name: $have/$2"
            (cd $PROJ && $JULIA --project=. julia_runner.jl $jcsv $lim $ROOT/problems/$name/*.json 2>/dev/null)
        fi
    done
    # sdplib extra: no-chordal config
    nc=$ROOT/results/cpp_sdplib_nochordal.csv
    have=$(count_rows x $nc)
    if [ "$have" -lt 64 ]; then
        echo "cpp sdplib_nochordal: $have/64 (missing only)"
        $ROOT/run_missing.sh sdplib cpp_sdplib_nochordal $ROOT/problems/sdplib \
            1800 "--no-chordal" 2>$ROOT/results/sdplib_nc_cpp.log
    fi
}

stage_analyze() {
    echo "=== analysis ==="
    cd $ROOT/analysis
    for s in $SETS; do
        set -- ${s//:/ }
        cpp=$ROOT/results/cpp_$1.csv
        jl=$ROOT/results/jl_$1.csv
        [ -f "$cpp" ] || continue
        args="$cpp"
        [ -f "$jl" ] && args="$args $jl"
        extra=""
        [ "$1" = "netlib_infeasible" ] && extra="--infeasible"
        python3 benchmark_analysis.py $args --title "$1" $extra \
            --plot fig_$1.png --time-limit $3 >/dev/null 2>&1 || true
    done
    python3 make_report.py
}

selftest() {
    echo "=== selftest ==="
    T=/tmp/clarabel_selftest
    rm -rf $T && mkdir -p $T/mat
    # two tiny maros-format problems
    $JULIA --project=$PROJ -e '
    using MAT, SparseArrays
    mkpath("/tmp/clarabel_selftest/mat")
    P1 = sparse([4.0 1.0; 1.0 2.0]); q1=[1.0,1.0]
    A1 = sparse([1.0 1.0; 1.0 0.0; 0.0 1.0]); l1=[1.0,0,0]; u1=[1.0,Inf,Inf]
    matwrite("/tmp/clarabel_selftest/mat/T1.mat", Dict("n"=>2,"m"=>3,"P"=>P1,"q"=>q1,"A"=>A1,"l"=>l1,"u"=>u1,"r"=>0.0))
    P2 = sparse([6.0 0.0; 0.0 4.0]); q2=[-1.0,-4.0]
    A2 = sparse([1.0 -2.0; 1.0 0.0; 0.0 1.0; -1.0 0.0; 0.0 -1.0]); l2=[-Inf,-Inf,-Inf,-Inf,-Inf]; u2=[0.0,1,1,1,1]
    matwrite("/tmp/clarabel_selftest/mat/T2.mat", Dict("n"=>2,"m"=>5,"P"=>P2,"q"=>q2,"A"=>A2,"l"=>l2,"u"=>u2,"r"=>0.0))
    println("mats written")' || { echo "selftest: mat gen failed"; return 1; }
    mkdir -p $T/maros/targets && ln -sfn $T/mat $T/maros/targets/mat
    (cd $PROJ && BENCH_ROOT=$T $JULIA --project=. generate.jl maros) || {
        echo "selftest: generation failed"; return 1; }
    mv $ROOT/problems/maros/T1.json $ROOT/problems/maros/T2.json $T/ 2>/dev/null || true
    $ROOT/cpp/bench_runner $T/T1.json $T/T2.json > $T/cpp.csv
    (cd $PROJ && $JULIA --project=. julia_runner.jl $T/jl.csv 300 $T/T1.json $T/T2.json 2>/dev/null)
    python3 - <<'EOF'
import pandas as pd, numpy as np, sys
cpp = pd.read_csv('/tmp/clarabel_selftest/cpp.csv').set_index('name')
jl = pd.read_csv('/tmp/clarabel_selftest/jl.csv').set_index('name')
ok = True
for p in ['T1', 'T2']:
    s1, s2 = cpp.loc[p,'status'], jl.loc[p,'status']
    o1, o2 = cpp.loc[p,'obj_val'], jl.loc[p,'obj_val']
    i1, i2 = cpp.loc[p,'iterations'], jl.loc[p,'iterations']
    match = (s1.upper()==s2.upper()) and abs(o1-o2) < 1e-8 and i1==i2
    print(f"{p}: cpp={s1}/{o1:.10f}/{i1}it  jl={s2}/{o2:.10f}/{i2}it  match={match}")
    ok &= match
sys.exit(0 if ok else 1)
EOF
    rc=$?
    [ $rc -eq 0 ] && echo "selftest PASSED" || echo "selftest FAILED"
    return $rc
}

cmd=${1:-all}
case $cmd in
    selftest) selftest ;;
    data) stage_data ;;
    gen) stage_gen ;;
    run) stage_run ;;
    analyze) stage_analyze ;;
    report) (cd $ROOT/analysis && python3 make_report.py) ;;
    all) stage_data; stage_gen; stage_run; stage_analyze ;;
    *) echo "unknown stage: $cmd"; exit 1 ;;
esac
