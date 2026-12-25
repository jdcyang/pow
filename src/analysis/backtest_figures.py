#!/usr/bin/env python3 -I
"""Backtest analysis: DRMV vs Markowitz on FF48 industry portfolios."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SUB, GRID = "#191919", "#666666", "#dddddd"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "axes.titlesize": 10.5, "axes.labelsize": 10,
    "xtick.color": SUB, "ytick.color": SUB,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "font.size": 10, "legend.frameon": False,
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
})

OUT = "/home/yang/potf/paper_bench/analysis/portfolio"

bt = pd.read_csv("/tmp/ff_backtest.csv")
bt["date"] = pd.to_datetime(bt["date"], format="%Y%m")

# risk-free rate from F-F factors
rf = {}
with open("/home/yang/potf/paper_bench/data/ff/F-F_Research_Data_Factors.csv") as f:
    indata = False
    for line in f:
        if not indata:
            if line.strip().startswith(",Mkt-RF"):
                indata = True
            continue
        if not line.strip() or not line.strip()[0].isdigit():
            break
        parts = line.split(",")
        if len(parts) >= 5:
            rf[pd.to_datetime(parts[0].strip(), format="%Y%m")] = float(parts[4]) / 100.0
bt["rf"] = bt["date"].map(rf).fillna(0.0)
bt["excess"] = bt["ret"] - bt["rf"]

rows = []
for (model, sd), g in bt.groupby(["model", "sqrt_delta"]):
    g = g.sort_values("date")
    ex = g["excess"].values
    wealth = np.cumprod(1 + g["ret"].values)
    peak = np.maximum.accumulate(wealth)
    mdd = (wealth / peak - 1).min()
    rows.append(dict(
        model=model, sqrt_delta=sd,
        mean_m=ex.mean(), vol_m=ex.std(ddof=1),
        sharpe=ex.mean() / ex.std(ddof=1) * np.sqrt(12),
        ret_ann=(1 + g["ret"]).prod() ** (12 / len(g)) - 1,
        vol_ann=ex.std(ddof=1) * np.sqrt(12),
        mdd=mdd, turnover=g["turnover"].mean(),
        norm2=g["norm2"].mean()))
mets = pd.DataFrame(rows).sort_values("sqrt_delta")
print(mets.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
mets.to_csv("/tmp/ff_backtest_metrics.csv", index=False)

# --- fig 9: cumulative wealth ------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 3.8))
colors = {0.0: SUB, 0.002: AQUA, 0.005: BLUE, 0.01: ORANGE,
          0.02: "#6a4ce2", 0.04: "#ec4647"}
for (model, sd), g in bt.groupby(["model", "sqrt_delta"]):
    g = g.sort_values("date")
    w = np.cumprod(1 + g["ret"].values)
    lbl = "Markowitz" if model == "mv" else f"DRMV √δ={sd:g}"
    lw = 2.4 if model == "mv" else 1.4
    ax.plot(g["date"], w, color=colors[sd], lw=lw, label=lbl)
ax.set_yscale("log")
ax.set_ylabel("累计财富（对数轴）")
ax.grid(alpha=0.5)
ax.legend(fontsize=8, loc="upper left")
ax.set_title("图 9  样本外累计财富：DRMV vs Markowitz（FF48，2000–2017）")
fig.tight_layout()
fig.savefig(f"{OUT}_ff_wealth.png", dpi=180)
plt.close(fig)

# --- fig 10: risk-return & turnover -------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax = axes[0]
mv = mets[mets.model == "mv"].iloc[0]
dr = mets[mets.model == "drmv"]
ax.plot(dr.vol_ann, dr.ret_ann, "o-", color=ORANGE, ms=5,
        label="DRMV（δ 增大）")
ax.plot(mv.vol_ann, mv.ret_ann, "D", color=BLUE, ms=7,
        label="Markowitz")
offs = {0.002: (6, -4), 0.005: (6, -8), 0.01: (6, 6), 0.02: (6, -12), 0.04: (-78, 8)}
for r in dr.itertuples():
    ax.annotate(f"√δ={r.sqrt_delta:g}", (r.vol_ann, r.ret_ann),
                textcoords="offset points", xytext=offs.get(r.sqrt_delta, (6, 6)),
                fontsize=7.5, color=INK)
ax.set_xlabel("年化波动率")
ax.set_ylabel("年化收益")
ax.grid(alpha=0.5)
ax.legend(fontsize=8.5, loc="lower right")
ax.set_title("(a) 样本外风险–收益")
ax = axes[1]
x = np.arange(len(dr))
ax.bar(x - 0.2, dr.turnover, width=0.4, color=ORANGE, label="DRMV")
ax.bar(x + 0.2, np.full(len(dr), mv.turnover), width=0.4, color=BLUE,
       label="Markowitz")
ax.set_xticks(x, [f"√δ={v:g}" for v in dr.sqrt_delta], fontsize=8)
ax.set_ylabel("平均月度换手率")
ax.grid(alpha=0.5, axis="y")
ax.legend(fontsize=8.5)
ax.set_title("(b) 换手率对比")
fig.suptitle("图 10  DRMV 的风险收缩与交易平滑（2000–2017）", y=1.03)
fig.tight_layout()
fig.savefig(f"{OUT}_ff_risk.png", dpi=180)
plt.close(fig)
print("figures done")
