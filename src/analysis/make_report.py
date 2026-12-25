#!/usr/bin/env python3 -I
"""Aggregate all benchmark set results into a markdown report with
comparison against the paper's reported values (paper_reference.csv)."""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_analysis import (summarize, load_results, plot_profiles,
                                FULL_OK, LOW_OK, INF_FULL_OK, INF_LOW_OK)

ROOT = "/home/yang/potf/paper_bench"
RESULTS = os.path.join(ROOT, "results")

SETS = [  # (set_key, title, infeasible, time_limit, [(label, csv, refcol)])
    ("maros", "Maros-Meszaros QP (Fig.1)", False, 300,
     [("ClarabelCpp", "cpp_maros.csv", None),
      ("ClarabelJl", "jl_maros.csv", "ClarabelJl")]),
    ("sslsq", "SuiteSparse least-squares (Fig.2)", False, 300,
     [("ClarabelCpp", "cpp_sslsq.csv", None),
      ("ClarabelJl", "jl_sslsq.csv", "ClarabelJl")]),
    ("mpc", "Optimal control (Fig.3)", False, 300,
     [("ClarabelCpp", "cpp_mpc.csv", None),
      ("ClarabelJl", "jl_mpc.csv", "ClarabelJl")]),
    ("netlib_feasible", "NETLIB feasible LP (Fig.4)", False, 300,
     [("ClarabelCpp", "cpp_netlib_feasible.csv", None),
      ("ClarabelJl", "jl_netlib_feasible.csv", "ClarabelJl")]),
    ("netlib_infeasible", "NETLIB infeasible LP (Fig.5)", True, 300,
     [("ClarabelCpp", "cpp_netlib_infeasible.csv", None),
      ("ClarabelJl", "jl_netlib_infeasible.csv", "ClarabelJl")]),
    ("cblib_exp", "CBLIB exponential cone (Fig.6)", False, 300,
     [("ClarabelCpp", "cpp_cblib_exp.csv", None),
      ("ClarabelJl", "jl_cblib_exp.csv", "ClarabelJl")]),
    ("opf_lp", "OPF LP (Fig.7)", False, 300,
     [("ClarabelCpp", "cpp_opf_lp.csv", None),
      ("ClarabelJl", "jl_opf_lp.csv", "ClarabelJl")]),
    ("opf_socp", "OPF SOCP (Fig.8)", False, 300,
     [("ClarabelCpp", "cpp_opf_socp.csv", None),
      ("ClarabelJl", "jl_opf_socp.csv", "ClarabelJl")]),
    ("sdplib", "SDPLIB SDP (Fig.9)", False, 1800,
     [("ClarabelCpp", "cpp_sdplib.csv", None),
      ("ClarabelCppNoChordal", "cpp_sdplib_nochordal.csv", "ClarabelRs_nochordal"),
      ("ClarabelJl", "jl_sdplib.csv", "ClarabelRs")]),
]


def main():
    ref = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "paper_reference.csv")).set_index(["set", "solver"])
    out = []
    out.append("# Clarabel 论文基准复现结果（clarabel-cpp vs Clarabel.jl vs 论文值）\n")
    out.append("求解器默认设置（含 presolve），单线程 QDLDL；时限 300s（SDPLIB 1800s）。\n")
    out.append("论文值取自论文图 1–9 表格（ClarabelRs/Clarabel 列）。\n")

    for key, title, infeas, limit, cols in SETS:
        files = []
        for label, csv, _ in cols:
            p = os.path.join(RESULTS, csv)
            if os.path.exists(p):
                files.append((label, p))
        if not files:
            out.append(f"\n## {title}\n\n(结果尚未生成)\n")
            continue
        names, frames = load_results(files)
        summary = summarize(names, frames, limit, infeas)
        out.append(f"\n## {title} — {len(names)} 问题\n")
        out.append("| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |")
        out.append("|---|---|---|---|---|---|---|")
        for label, csv, refcol in cols:
            if label not in summary.index:
                continue
            r = summary.loc[label]
            ref_txt = gm_txt = "-"
            if refcol and (key, refcol) in ref.index:
                rr = ref.loc[(key, refcol)]
                gm_txt = f"{rr['shifted_gm_full']}/{rr['shifted_gm_low']}"
                ref_txt = f"{rr['fail_full_pct']}/{rr['fail_low_pct']}"
            out.append(f"| {label} | {r['shifted_gm']:.3g} | {r['normalized']:.2f} "
                       f"| {r['fail_full']:.1f} | {r['fail_low']:.1f} | {gm_txt} | {ref_txt} |")
        plot = os.path.join(ROOT, "analysis", f"fig_{key}.png")
        try:
            plot_profiles(names, frames, limit, title, plot, infeas)
            out.append(f"\n![profiles](fig_{key}.png)")
        except Exception as e:
            out.append(f"\n(绘图失败: {e})")

    report = os.path.join(ROOT, "analysis", "REPORT.md")
    with open(report, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
