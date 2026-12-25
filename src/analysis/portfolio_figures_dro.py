#!/usr/bin/env python3 -I
"""Additional figures for the Wasserstein DRO section (report v2)."""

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

nom = pd.read_csv("/tmp/portfolio_frontier.csv").sort_values("risk")
dro = pd.read_csv("/tmp/dro_frontier.csv")
shr = pd.read_csv("/tmp/dro_shrinkage.csv")
traj = pd.read_csv("/tmp/dro_traj.csv")

# --- fig 7: DRO frontier overlay on nominal frontier ------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.plot(nom.risk, nom.ret, "-", color=BLUE, lw=2,
        label="名义均值–方差前沿（min 方差 − 收益）")
ax.plot(dro.risk, dro.ret, "o", color=ORANGE, ms=4.5,
        label="DRO σ–收益扫描（min σ − λμᵀx）")
ax.set_xlabel("风险  σ = √x′Σx")
ax.set_ylabel("期望收益  μᵀx")
ax.grid(alpha=0.5)
ax.legend(loc="lower right", fontsize=8.5)
ax.set_title("图 7  DRO 解仍在经典有效前沿上（λ 扫描，δ = 0.05）")
fig.tight_layout()
fig.savefig(f"{OUT}_dro_frontier.png", dpi=180)
plt.close(fig)

# --- fig 8: shrinkage: frontier points + diversification + trajectory -------
fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.4))
ax = axes[0]
ax.plot(nom.risk, nom.ret, "-", color=GRID, lw=1.5)
sc = ax.scatter(shr.sigma, shr.ret, c=np.log10(shr.delta + 1e-4),
                cmap="viridis", s=28, zorder=3)
offsets = {0.0: (8, -2), 0.05: (6, 8), 0.4: (-40, -14)}
for r in shr.itertuples():
    if r.delta in offsets:
        ax.annotate(f"δ={r.delta:g}", (r.sigma, r.ret),
                    textcoords="offset points", xytext=offsets[r.delta],
                    fontsize=8, color=INK)
ax.set_xlabel("风险 σ")
ax.set_ylabel("期望收益 μᵀx")
ax.grid(alpha=0.5)
ax.set_title("(a) δ 增大 ⇒ 沿前沿向左下收缩")
ax = axes[1]
ax.plot(shr.delta, shr.nnz, "o-", color=BLUE, ms=4)
ax.set_xlabel("Wasserstein 半径 δ")
ax.set_ylabel("非零持仓数")
ax.grid(alpha=0.5)
ax.set_title("(b) 非零持仓数 vs δ")
ax = axes[2]
ax.plot(shr.delta, shr.top5sum, "s-", color=ORANGE, ms=4)
ax.set_xlabel("Wasserstein 半径 δ")
ax.set_ylabel("前 5 大持仓权重和")
ax.grid(alpha=0.5)
ax.set_title("(c) 集中度 vs δ")
ax = axes[3]
ax.semilogy(traj.iter, traj.gap_abs, "o-", color=BLUE, ms=3.5,
            label="对偶间隙")
ax.semilogy(traj.iter, traj.res_primal, "s-", color=ORANGE, ms=3.5,
            label="原始残差")
ax.semilogy(traj.iter, traj.res_dual, "^-", color=AQUA, ms=3.5,
            label="对偶残差")
ax.set_xlabel("迭代次数")
ax.grid(alpha=0.5)
ax.legend(fontsize=8, loc="lower left")
ax.set_title("(d) DRO-SOCP 收敛轨迹")
fig.suptitle("图 8  Wasserstein DRO 的方差收缩效应（λ = 1）", y=1.04)
fig.tight_layout()
fig.savefig(f"{OUT}_dro_shrinkage.png", dpi=180)
plt.close(fig)

print("done")
