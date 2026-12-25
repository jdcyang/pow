#!/usr/bin/env python3 -I
"""Figures for the portfolio report (clarabel-cpp trajectory + frontier).
Light-mode static figures per dataviz skill: validated palette slots
1-3, 2px lines, recessive grid, direct labels, no dual axes."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SUB, GRID = "#191919", "#666666", "#dddddd"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": SUB,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.color": SUB,
    "ytick.color": SUB,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2,
    "font.size": 10,
    "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
    "legend.frameon": False,
})

OUT = "/home/yang/potf/paper_bench/analysis/portfolio"

traj = pd.read_csv("/tmp/portfolio_traj.csv")
front = pd.read_csv("/tmp/portfolio_frontier.csv")
w = pd.read_csv("/tmp/portfolio_weights.csv")

# --- fig 1: convergence (gap + residuals, log scale) -----------------------
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.semilogy(traj.iter, traj.gap_abs, "o-", color=BLUE, ms=4,
            label="对偶间隙 |p−d|")
ax.semilogy(traj.iter, traj.res_primal, "s-", color=ORANGE, ms=4,
            label="原始残差")
ax.semilogy(traj.iter, traj.res_dual, "^-", color=AQUA, ms=4,
            label="对偶残差")
ax.set_xlabel("迭代次数")
ax.set_ylabel("量级（对数轴）")
ax.grid(alpha=0.5)
ax.legend(loc="lower left", fontsize=9)
ax.set_title("图 1  内点法收敛轨迹：间隙与残差")
fig.tight_layout()
fig.savefig(f"{OUT}_convergence.png", dpi=180)
plt.close(fig)

# --- fig 2: primal/dual objective approaching ------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(traj.iter, traj.pcost, "o-", color=BLUE, ms=4, label="原始目标 p(x)")
ax.plot(traj.iter, traj.dcost, "s-", color=ORANGE, ms=4, label="对偶目标 d(z)")
ax.set_xlabel("迭代次数")
ax.set_ylabel("目标值")
ax.grid(alpha=0.5)
ax.legend(loc="center right", fontsize=9)
ax.set_title("图 2  原始/对偶目标的夹逼")
fig.tight_layout()
fig.savefig(f"{OUT}_objective.png", dpi=180)
plt.close(fig)

# --- fig 3: central path: mu and step length (two panels, no dual axis) ----
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
ax = axes[0]
ax.semilogy(traj.iter, traj.mu, "o-", color=BLUE, ms=4)
ax.set_xlabel("迭代次数")
ax.set_ylabel("μ（对数轴）")
ax.grid(alpha=0.5)
ax.set_title("中心路径参数 μ")
ax = axes[1]
ax.plot(traj.iter, traj.step_length, "o-", color=ORANGE, ms=4)
ax.set_xlabel("迭代次数")
ax.set_ylabel("步长 α")
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.5)
ax.set_title("线搜索步长")
fig.suptitle("图 3  内点路径参数与步长", y=1.02)
fig.tight_layout()
fig.savefig(f"{OUT}_path.png", dpi=180)
plt.close(fig)

# --- fig 4: efficient frontier ---------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.plot(front.risk, front.ret, "-", color=BLUE, lw=2)
ax.plot(front.risk, front.ret, "o", color=BLUE, ms=3.5)
i1 = int(np.argmin(np.abs(front.gamma - 1.0)))
ax.plot(front.risk[i1], front.ret[i1], "o", color=ORANGE, ms=9, mfc="none",
        mew=2)
ax.annotate("γ = 1（本例）",
            (front.risk[i1], front.ret[i1]),
            textcoords="offset points", xytext=(12, -16), color=INK,
            fontsize=9)
ax.annotate("γ → 0.01（激进）",
            (front.risk.iloc[0], front.ret.iloc[0]),
            textcoords="offset points", xytext=(-125, 2), color=SUB,
            fontsize=9)
ax.annotate("γ → 100（保守）",
            (front.risk.iloc[-1], front.ret.iloc[-1]),
            textcoords="offset points", xytext=(12, -4), color=SUB,
            fontsize=9)
ax.set_xlabel("风险  √x′Σx")
ax.set_ylabel("期望收益  μᵀx")
ax.grid(alpha=0.5)
ax.set_title("图 4  均值–方差有效前沿（33 个 γ 采样点）")
fig.tight_layout()
fig.savefig(f"{OUT}_frontier.png", dpi=180)
plt.close(fig)

# --- fig 5: top-20 holdings -------------------------------------------------
top = w.nlargest(20, "x")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
labels = [f"x{int(i)}" for i in top.i]
ax.bar(labels, top.x, color=BLUE, width=0.7)
for k, v in enumerate(top.x):
    ax.text(k, v + 0.001, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
ax.set_ylabel("权重")
ax.set_ylim(0, top.x.max() * 1.18)
ax.grid(alpha=0.5, axis="y")
ax.tick_params(axis="x", labelsize=8)
ax.set_title(f"图 5  最优组合前 20 大持仓（γ = 1，共 "
             f"{int((w.x > 1e-6).sum())} 只非零资产）")
fig.tight_layout()
fig.savefig(f"{OUT}_weights.png", dpi=180)
plt.close(fig)

# --- fig 6: iterations / solve time vs gamma (two panels) -------------------
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
ax = axes[0]
ax.semilogx(front.gamma, front.iterations, "o-", color=BLUE, ms=3.5)
ax.set_xlabel("γ（对数轴）")
ax.set_ylabel("迭代次数")
ax.grid(alpha=0.5)
ax.set_title("迭代次数 vs γ")
ax = axes[1]
ax.loglog(front.gamma, front.solve_time, "o-", color=ORANGE, ms=3.5)
ax.set_xlabel("γ（对数轴）")
ax.set_ylabel("求解时间 [s]")
ax.grid(alpha=0.5)
ax.set_title("求解时间 vs γ")
fig.suptitle("图 6  参数化问题的求解成本", y=1.02)
fig.tight_layout()
fig.savefig(f"{OUT}_cost_gamma.png", dpi=180)
plt.close(fig)

print("figures written to", OUT + "_*.png")
print("nonzero holdings:", int((w.x > 1e-6).sum()), "of", len(w))
print("frontier risk range:", front.risk.min(), "-", front.risk.max())
print("frontier ret range:", front.ret.min(), "-", front.ret.max())
