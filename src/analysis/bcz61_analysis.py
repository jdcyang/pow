#!/usr/bin/env python3 -I
"""Analysis of BCZ replication runs (paper Table/Fig-style comparison)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, SUB, GRID = "#191919", "#666666", "#dddddd"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": SUB, "axes.labelcolor": INK,
    "axes.titlesize": 10.5, "axes.labelsize": 10,
    "xtick.color": SUB, "ytick.color": SUB,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "font.size": 10, "legend.frameon": False,
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
})

bt = pd.read_csv("/tmp/bcz61_runs.csv")
bt["date"] = pd.to_datetime(bt["date"], format="%Y%m")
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
        p = line.split(",")
        if len(p) >= 5:
            rf[pd.to_datetime(p[0].strip(), format="%Y%m")] = float(p[4]) / 100.0
bt["rf"] = bt["date"].map(rf).fillna(0.0)
bt["excess"] = bt["ret"] - bt["rf"]

rows = []
for (uid, model), g in bt.groupby(["uid", "model"]):
    g = g.sort_values("date")
    ex = g["excess"].values
    w = np.cumprod(1 + g["ret"].values)
    peak = np.maximum.accumulate(w)
    rows.append(dict(uid=uid, model=model,
                     sharpe=ex.mean() / ex.std(ddof=1) * np.sqrt(12),
                     ret_ann=(1 + g["ret"]).prod() ** (12 / len(g)) - 1,
                     vol_ann=ex.std(ddof=1) * np.sqrt(12),
                     mdd=(w / peak - 1).min(),
                     turnover=g["turnover"].mean(),
                     norm2=g["norm2"].mean(),
                     wealth=w[-1]))
df = pd.DataFrame(rows)

order = ["drmv_rwpi", "mv", "ff3", "bl", "gi", "od", "eqw"]
labels = {"drmv_rwpi": "DRMV (RWPI)", "mv": "Markowitz", "ff3": "Fama–French",
          "bl": "Black–Litterman", "gi": "Goldfarb–Iyengar",
          "od": "Olivares-Nadal–DeMiguel", "eqw": "1/N"}
summ = (df[df.uid == 0].set_index("model").loc[order]
        [["sharpe", "ret_ann", "vol_ann", "mdd", "turnover", "norm2", "wealth"]])
print("=== full universe (61 stocks) ===")
print(summ.round(4).to_string())
sub = df[df.uid > 0].groupby("model")[["sharpe", "ret_ann", "vol_ann", "mdd"]].agg(["mean", "std"]).loc[order]
print("\n=== 20 random 50-stock subsets: mean ± sd ===")
print(sub.round(3).to_string())
summ.to_csv("/tmp/bcz61_summary.csv")
sub.to_csv("/tmp/bcz61_subsets.csv")

# ---- wealth curves (full universe) -----------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 3.8))
colors = {"drmv_rwpi": ORANGE, "mv": SUB, "ff3": BLUE, "bl": "#6a4ce2",
          "gi": "#ec4647", "od": "#f2a600", "eqw": "#00b894"}
for model in order:
    g = bt[(bt.uid == 0) & (bt.model == model)].sort_values("date")
    w = np.cumprod(1 + g["ret"].values)
    ax.plot(g["date"], w, color=colors[model], lw=1.8 if model == "drmv_rwpi" else 1.2,
            label=labels[model])
ax.set_ylabel("累计财富")
ax.grid(alpha=0.5)
ax.legend(fontsize=8, loc="upper left")
ax.set_title("图 B1  各模型样本外累计财富（61 只股票池，2000–2016）")
fig.tight_layout()
fig.savefig("/home/yang/potf/paper_bench/analysis/portfolio_bcz61_wealth.png", dpi=180)
plt.close(fig)

# ---- Sharpe distribution: DRMV vs each model (paper Fig.7-style) -----------
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
dr = df[(df.uid > 0) & (df.model == "drmv_rwpi")]["sharpe"]
for ax, other in zip(axes.flat, ["mv", "ff3", "bl", "gi", "od", "eqw"]):
    o = df[(df.uid > 0) & (df.model == other)]["sharpe"]
    bins = np.linspace(min(dr.min(), o.min()) - 0.05,
                       max(dr.max(), o.max()) + 0.05, 12)
    ax.hist(o, bins=bins, alpha=0.75, color=ORANGE, label=labels[other])
    ax.hist(dr, bins=bins, alpha=0.65, color=BLUE, label="DRMV")
    ax.set_title(f"DRMV vs {labels[other]}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle("图 B2  Sharpe 分布对比（20 个随机 50 股子集）", y=1.0)
fig.tight_layout()
fig.savefig("/home/yang/potf/paper_bench/analysis/portfolio_bcz61_hist.png", dpi=180)
plt.close(fig)
print("figures done")
