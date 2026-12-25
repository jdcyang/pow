# 论文概念地图与复现路线（2026-12-25）

## 1 总体结构：一个求解引擎 × 若干独立建模流派

本项目涉及的论文之间**不存在"主线–附属"关系**。真实的结构是：
若干相互独立的建模流派（它们的模型分别落在 LP/QP/SOCP/SDP 等锥规划
可解形式中），共享一个公共计算引擎——锥规划求解器（本项目为
clarabel-cpp，Clarabel v0.11.1 的 C++20 移植）。

```
                       【求解引擎层】
   Clarabel (Goulart & Chen, 2024) ─ cuClarabel (GPU) ─ PDCS ─ QOCO/DiffQCP
   * 本项目：用 clarabel-cpp 重现其全部 9 组基准（已完成 ✅）
                                    │
        ┌───────────────┬───────────┼───────────────┬──────────────┐
        │               │           │              │              │
   【稳健/分布鲁棒】 【随机占优】  【稀疏/基数】  【多周期/AI】  【基准评估】
   El Ghaoui 2003   Leshno&Levy  Bertsimas      Boyd 2017       DeMiguel 2009
   Goldfarb–Iy.2003     →C3       Wiegele–Zhao  Skaf&Boyd 2009  (1/N)
        │            (独立分支)     (独立分支)    JRFM 2025       (独立基准)
        └──→ BCZ 2022 ──┬→ Gao 2024（正则化理论）
             (Wasserstein ├→ Pun 2023（体制切换CVaR)
             DRO⇔收缩)   ├→ Fan-Ji-Lejeune 2024（Copula模糊）
                         ├→ EJOR 2023（基数DRO）
                         └→ B4/B8/B9（新模糊集形态）
```

- **学术上**：B–E 各篇均为独立工作，各有自己的模糊集、风险度量、约束
  结构与算法贡献；时间线上 C 组（2002–2009）是 BCZ 的前辈而非衍生。
- **工程上**：它们全部可写为锥规划，因此可由同一个引擎（clarabel-cpp）
  求解——这是工具复用，不是方法依赖。

## 2 论文总表

图例：复现 ✅ 完成 / 🟡 部分 / ⬜ 未开始；数据 ✅ 齐备 / 🟡 部分 / ❌ 缺。

### 2.1 求解引擎层（本项目已完成复现）

| 论文 | 作者（机构） | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| Clarabel: An interior-point solver for conic programs with quadratic objectives (2024) | Paul Goulart, Yuwen Chen（牛津） | 齐次嵌入 IPM + QDLDL | ✅ 官方基准仓库（9 集合 948 题，MPC 71/72） | ✅ 完成（C++/Julia 与论文一致） | ★★★（维护） |
| CuClarabel (2024) | Yue Yu, Tianqi Wang, Shen Li, Yuwen Chen | GPU 内点锥求解 | ✅ 本机已有 | 🟡 已了解 | ★★ |
| PDCS: GPU 一阶锥求解 (2025) | — | GPU 一阶法（含 Boyd MPO 算例） | ✅ 本机已有 | ⬜ | ★★（大规模组合新路径） |
| QOCO / CusPQCP & DiffQCP (2025–26) | — | GPU/可微分锥求解 | ✅ 本机已有 | ⬜ | ★★（接 KSE 微分器） |

### 2.2 稳健/分布鲁棒流派（含 BCZ 及其平行发展）

| 论文 | 作者 | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| Worst-Case VaR and Robust Portfolio Optimization (OR 2003) | Laurent El Ghaoui（伯克利）、Maksim Oks、Francois Oustry | 矩不确定锥规划 | ✅ Berkeley 全文 | ⬜ | ★★ |
| Robust Portfolio Selection Problems (MOR 2003) | Donald Goldfarb、Garud Iyengar（哥伦比亚） | 椭球不确定 QP/SOCP | ✅ 38 页全本 | 🟡 已内置回测基准 | ★★★ |
| **Distributionally Robust Mean-Variance Portfolio Selection with Wasserstein Distances (MS 2022)** | Jose Blanchet（斯坦福）、Lin Chen、Xun Yu Zhou（哥伦比亚） | Wasserstein DRO⇔方差收缩/正则化 | 🟡 FF48/FF100/S&P17 齐备；62 只补洞中 | 🟡 等价性✓收缩✓RWPI✓FF 回测✓；大股票池补洞中 | ★★★（收官阶段） |
| Wasserstein DRO and Variation Regularization (OR 2024) | Rui Gao（UT Austin）、Xin Chen、Anton Kleywegt（GIT） | DRO=变差正则化理论 | ✅ arXiv | ⬜ | ★★ |
| Data-Driven DR CVaR Portfolio Optimization under Regime-Switching Ambiguity (M&SOM 2023) | Chi Seng Pun（NUS）、Tianyu Wang、Zhenzhen Yan（NTU） | 体制切换模糊集+HMM | ❌ INFORMS 付费 | ⬜ | ★★★（先取全文） |
| DR Portfolio Optimization under Marginal and Copula Ambiguity (JOTA 2024) | Zhengyang Fan、Ran Ji、Miguel Lejeune | 边际+Copula 双重模糊 | ✅ d-nb 全文 | ⬜ | ★★ |
| Cardinality-constrained DR Portfolio Optimization (EJOR 2023) | Yuanyuan Li, Zhiping Chen 等 | MISDO+割平面 | ✅ arXiv | ⬜ | ★★ |
| Robust MCVaR with RKHS Uncertainty (2025) | — | 核方法不确定集 | ✅ arXiv | ⬜ | ★★ |
| Multiperiod DR Portfolio Selection with Regime-Switching under CVaR (AIMS 2025) | — | 体制切换多周期 | ✅ HEP 全文 | ⬜ | ★★ |
| Sensitivity of Multiperiod Optimization w.r.t. Adapted Wasserstein Distance (SIAM JFM 2023) | Daniel Bartl, Johannes Wiesel（维也纳） | 多阶段适应 W 敏感性 | ✅ arXiv | ⬜ | ★ |
| Robustifying Conditional Portfolio Decisions via Optimal Transport | — | 条件组合 OT | ✅ HEC 全文 | ⬜ | ★ |
| Don't Look Back in Anger: WDRO with Nonstationary Data (2025) | — | 非平稳数据 WDRO | ✅ arXiv | ⬜ | ★★ |
| Uncertainty Learning for High-dimensional Mean-variance Portfolio (2024) | Wu 等 | 高维不确定学习 | ✅ arXiv | ⬜ | ★★ |
| On Cost-Sensitive DR Log-Optimal Portfolio (2024) | — | 增长最优组合 DR | ✅ arXiv | ⬜ | ★ |

### 2.3 随机占优流派（独立分支）

| 论文 | 作者 | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| Almost Stochastic Dominance (MS 2002) | Moshe Leshno、Haim Levy（希伯来） | 随机占优概念 | ❌ 付费 | ⬜ | ★ |
| Portfolio Optimization Based on Almost Second-degree Stochastic Dominance (MS 2025) | Chunling Luo（杭师大）、Piao Chen（浙大）、Patrick Jaillet（MIT） | ASSD 离散化+割平面（QP/QCP） | ✅ MIT 全文 56p | ⬜ | ★★★（复刻成本最低） |

### 2.4 稀疏/基数流派（独立分支）

| 论文 | 作者 | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| A Scalable Algorithm for Sparse Portfolio Selection (2018) | Dimitris Bertsimas、Ryan Cory-Wright（MIT） | 外逼近精确解 | ✅ OO 全文 | ⬜ | ★★ |
| Tight SDP Relaxations for Cardinality-constrained Problems (2024) | Angelika Wiegele、Shudian Zhao | SDP 紧松弛 | ✅ arXiv | ⬜ | ★★ |

### 2.5 多周期/AI 流派（独立分支）

| 论文 | 作者 | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| Multi-Period Trading via Convex Optimization (FnT 2017) | Stephen Boyd 等（斯坦福） | 多周期凸优化框架 | ✅ Stanford 全文 | ⬜ | ★★ |
| Multi-Period Portfolio Optimization with Constraints and Transaction Costs (2009) | Joelle Skaf、Stephen Boyd | 随机控制+交易成本 | ✅ Stanford 全文 | ⬜ | ★ |
| Multi-Period Portfolio Optimization Model with Cone Constraints and Discrete Decisions (JRFM 2025) | — | MISOCP+热启动外逼近 | ✅ MDPI 全文 | ⬜ | ★★★（与热启动主线最近） |
| Integrated Prediction and Multi-period Portfolio Optimization (2025) | — | 深度预测+优化一体化 | ✅ arXiv | ⬜ | ★★ |
| skfolio: Portfolio Optimization in Python (2025) | Hugo Delatte 等 | 组合优化库 | ✅ arXiv | ⬜ | ★ |

### 2.6 基准评估（独立分支）

| 论文 | 作者 | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| Optimal Versus Naive Diversification (RFS 2009) | Victor DeMiguel（LBS）、Lorenzo Garlappi、Raman Uppal | 1/N 基准评估 | ❌ SSRN 反爬 | 🟡 已内置回测 | ★ |

### 2.7 其他算法文献

| 论文 | 作者 | 方法类型 | 数据 | 复现 | 优先级 |
|---|---|---|---|---|---|
| On the Complexity of p-Order Cone Programs (2025) | — | p 阶锥复杂度 | ✅ arXiv | ⬜ | ★ |
| Quantum and Classical Algorithms for SOCP based on Multiplicative Weights (2025) | — | MWU 法 SOCP | ✅ arXiv | ⬜ | ★ |
| Warm-start 系列（Chen-Goulart-Jones 2025; warmstart-socp-online 2026; stable-ir-wu 2025） | 多作者 | 平滑算子热启动 IPM | ✅ 本机已有 | 🟡 KSE 项目已应用 | ★★★（本组主线） |

## 3 建议的下一步（按优先级）

1. **完成 BCZ 收官**：tushare 补洞任务跑完（约 2 天）→ 62 只全量股票池回测 + 报告 v5。
2. **C3（Luo-Chen-Jaillet ASSD）**：QP/QCP 割平面与 clarabel-cpp 完全兼容、
   数据同构，是复刻成本最低的 MS 新文。
3. **E3（JRFM MISOCP）**：多周期 + 锥约束 + 热启动，与本组 KSE 热启动
   主线直接相关；先复现连续松弛。
4. **Pun (M&SOM 2023)**：体制切换 CVaR 与 KSE 体制问题结构相近；
   先解决全文获取（INFORMS 付费/作者索取）。
5. **稀疏方向（B2+D1+D2 合并）**：需 MIP 后端，标记为独立课题。
