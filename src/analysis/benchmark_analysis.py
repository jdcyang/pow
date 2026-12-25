#!/usr/bin/env python3 -I
"""Benchmark analysis reproducing the metrics of the Clarabel paper
(Goulart & Chen, "Clarabel: An interior-point solver for conic programs
with quadratic objectives").

For each benchmark set:
  * shifted geometric mean of solve times (shift k=1, failures = time limit),
    normalized so the best solver has score 1
  * failure rates at full accuracy (status Solved) and reduced accuracy
    (Solved or AlmostSolved / equivalent)
  * relative and absolute performance profile plots

Input: one CSV per solver with columns
  name,status,solve_time,iterations,...
produced by the C++ bench_runner or the Julia runner.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

# statuses (lowercased) counting as success at "full accuracy"
FULL_OK = {"solved", "optimal", "locally_solved"}
# statuses counting as success at "reduced accuracy" (adds Almost*)
LOW_OK = FULL_OK | {
    "almostsolved", "almost_optimal", "almostoptimal",
    "primalinfeasible", "dualinfeasible",  # certified infeasibility counts as success
    "almostprimalinfeasible", "almostdualinfeasible",
    "infeasible", "dual_infeasible", "inf_or_unbd",
}

# for infeasible problem sets, correct infeasibility detection is the success
INF_FULL_OK = {"primalinfeasible", "infeasible"}
INF_LOW_OK = INF_FULL_OK | {"almostprimalinfeasible"}


def shifted_geomean(times, shift=1.0):
    times = np.asarray(times, dtype=float)
    return np.exp(np.mean(np.log(times + shift))) - shift


def _norm_status(s):
    return str(s).lower().replace("_", "")


def load_results(files):
    """files: list of (solver_name, csv_path). Returns DataFrame indexed by
    problem name with columns (solver, 'time'/'status'/'iter')."""
    frames = {}
    for solver, path in files:
        df = pd.read_csv(path).set_index("name")
        frames[solver] = df
    names = sorted(set().union(*[set(f.index) for f in frames.values()]))
    return names, frames


def summarize(names, frames, time_limit, infeasible=False):
    rows = []
    full_ok = INF_FULL_OK if infeasible else FULL_OK
    low_ok = INF_LOW_OK if infeasible else LOW_OK
    for solver, df in frames.items():
        times, stat = [], []
        for p in names:
            if p in df.index:
                t = float(df.loc[p, "solve_time"])
                s = str(df.loc[p, "status"])
            else:
                t, s = time_limit, "Missing"
            ok_full = _norm_status(s) in full_ok
            ok_low = _norm_status(s) in low_ok
            times.append(t if ok_low else time_limit)
            stat.append((ok_full, ok_low))
        gm = shifted_geomean(times)
        n = len(names)
        fail_full = 100.0 * sum(1 for f, _ in stat if not f) / n
        fail_low = 100.0 * sum(1 for _, l in stat if not l) / n
        rows.append(dict(solver=solver, shifted_gm=gm, fail_full=fail_full,
                         fail_low=fail_low))
    out = pd.DataFrame(rows).set_index("solver")
    out["normalized"] = out["shifted_gm"] / out["shifted_gm"].min()
    return out


def perf_profile(names, frames, time_limit, infeasible=False, absolute=False):
    """Returns dict solver -> (tau_grid, frac)."""
    full_ok = INF_FULL_OK if infeasible else FULL_OK
    times = {}
    for solver, df in frames.items():
        t = np.full(len(names), time_limit)
        for i, p in enumerate(names):
            if p in df.index and _norm_status(df.loc[p, "status"]) in (INF_LOW_OK if infeasible else LOW_OK):
                t[i] = float(df.loc[p, "solve_time"])
        times[solver] = t
    T = np.vstack(list(times.values()))  # solvers x problems
    best = T.min(axis=0)
    out = {}
    if absolute:
        taus = np.logspace(-3, np.log10(time_limit), 200)
        for j, s in enumerate(times):
            out[s] = (taus, np.array([(T[j] <= tau).mean() for tau in taus]))
    else:
        taus = np.logspace(0, 4, 200)  # ratio up to 1e4
        for j, s in enumerate(times):
            ratio = T[j] / best
            out[s] = (taus, np.array([(ratio <= tau).mean() for tau in taus]))
    return out


def plot_profiles(names, frames, time_limit, title, outpath, infeasible=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, absolute, label in ((axes[0], False, "relative"),
                                (axes[1], True, "absolute")):
        pp = perf_profile(names, frames, time_limit, infeasible, absolute)
        for solver, (tau, frac) in pp.items():
            ax.plot(tau, frac, label=solver, lw=1.8)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.set_title(f"{title} ({label})")
        ax.set_xlabel("factor of best" if not absolute else "time [s]")
        ax.set_ylabel("fraction solved")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"wrote {outpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="solver.csv files; solver name = basename")
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--title", default="benchmark")
    ap.add_argument("--infeasible", action="store_true")
    ap.add_argument("--plot", default=None, help="output path for profile plot")
    args = ap.parse_args()

    files = [(os.path.splitext(os.path.basename(p))[0], p) for p in args.csv]
    names, frames = load_results(files)
    summary = summarize(names, frames, args.time_limit, args.infeasible)
    pd.set_option("display.float_format", lambda v: f"{v:.2f}")
    print(f"\n=== {args.title} : {len(names)} problems ===")
    print(summary[["shifted_gm", "normalized", "fail_full", "fail_low"]])
    if args.plot:
        plot_profiles(names, frames, args.time_limit, args.title, args.plot,
                      args.infeasible)


if __name__ == "__main__":
    main()
