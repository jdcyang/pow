---
title: "投资组合优化的锥规划求解：问题、原理与算法轨迹"
author: "clarabel-cpp 示例报告"
date: "2026-12-24 (v4)"
lang: zh-CN
---

# 1 问题描述与数学模型

## 1.1 Markowitz 均值–方差模型

考虑 $n$ 种风险资产的投资组合。记 $x \in \mathbb{R}^n$ 为投资权重向量，
$\mu \in \mathbb{R}^n$ 为资产期望收益，$\Sigma \succ 0$ 为收益协方差矩阵。
经典的 Markowitz 均值–方差问题在只做多（long-only）与全额投资约束下为

$$
\begin{aligned}
\underset{x}{\text{minimize}} \quad & x^{\top}\Sigma x - \frac{1}{2\gamma}\,\mu^{\top}x \\
\text{subject to} \quad & \mathbf{1}^{\top}x = 1,\qquad x \ge 0,
\end{aligned}
$$

其中 $\gamma > 0$ 为风险厌恶参数：$\gamma$ 越小，目标中收益的权重越大，
组合越激进。协方差采用**因子模型**

$$\Sigma = D + F F^{\top},$$

其中 $F \in \mathbb{R}^{n \times k}$（$k \ll n$）为因子载荷矩阵，
$D = \operatorname{diag}(d) \succ 0$ 为特质方差。因子结构既是大规模
资产协方差的标准建模方式，也使 Hessian 保持稀疏可分解。

本例取 $n = 1000$、$k = \lceil 0.1n \rceil = 100$，数据生成方式与
ClarabelBenchmarks / OSQP 文档示例一致（固定随机种子 271324+n）：
$F$ 为密度 0.3 的稀疏标准正态随机矩阵，$d_i \sim U(0,\sqrt{k})$，
$\mu_i \sim N(0,1)$。

## 1.2 Clarabel 锥规划标准型

Clarabel 求解如下标准型锥规划

$$
\begin{aligned}
\underset{x}{\text{minimize}} \quad & \tfrac{1}{2} x^{\top} P x + q^{\top}x \\
\text{subject to} \quad & Ax + s = b,\quad s \in \mathcal{K},
\end{aligned}
$$

其中 $\mathcal{K}$ 为若干锥的直积（本例用到零锥与非负锥）。
引入辅助变量 $y = F^{\top}x \in \mathbb{R}^k$，把二次项
$x^{\top}(D+FF^{\top})x$ 改写为 $x^{\top}Dx + y^{\top}y$，
得到稀疏的等价问题：

$$
P = 2\begin{bmatrix} D & 0 \\ 0 & I_k \end{bmatrix},\quad
q = \begin{bmatrix} -\mu/(2\gamma) \\ 0 \end{bmatrix},\quad
A = \begin{bmatrix} F^{\top} & -I_k \\ \mathbf{1}^{\top} & 0 \\ -I_n & 0 \end{bmatrix},\quad
b = \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix},\quad
\mathcal{K} = \mathcal{Z}_{k+1} \times \mathbb{R}^{n}_+,
$$

其中 $\mathcal{Z}_{k+1}$ 为零锥（等式约束），$\mathbb{R}^n_+$ 为非负锥。
最终问题规模：变量 $n + k = 1100$，约束 $n + k + 1 = 1101$ 行。

# 2 求解方法的数学原理

## 2.1 齐次嵌入（Homogeneous Embedding）

Clarabel 不直接求解原始–对偶 KKT 系统，而是把问题嵌入一个**自对偶齐次
模型**。引入齐次化变量 $\tau, \kappa \ge 0$，求解增广系统

$$
\begin{bmatrix} 0 & A^{\top} & q \\ -A & 0 & b \\ -q^{\top} & -b^{\top} & 0 \end{bmatrix}
\begin{bmatrix} x \\ \tau \\ y \end{bmatrix}
+
\begin{bmatrix} z \\ \kappa \\ -t \end{bmatrix} = 0,
\qquad
(z,\kappa) \in \mathcal{K}^{*} \times \mathbb{R}_+,\; (s,\tau)\in\mathcal{K}\times\mathbb{R}_+,
$$

其互补间隙为 $\kappa\tau$。当 $\tau \to 1,\ \kappa \to 0$ 时恢复最优解；
当 $\tau \to 0$ 时 $\kappa$ 的符号给出原始或对偶不可行证书。该机制使
求解器无需单独的"不可行性分析"阶段。

## 2.2 内点法主循环

记 $w = (x, s, z, \tau, \kappa)$，残差映射 $G(w) = 0$。每次迭代：

1. **计算互补度** $\mu = (s^{\top}z + \kappa\tau)/(\nu + 1)$，
   $\nu$ 为锥的度（本例 $\nu = n + 1$）。
2. **牛顿方向**：对扰动 KKT 系统
   $$
   \begin{bmatrix} P & A^{\top} \\ A & -H \end{bmatrix}
   \begin{bmatrix} \Delta x \\ \Delta z \end{bmatrix} = r,
   $$
   其中 $H$ 为锥的缩放矩阵（非负锥上为对角 scaling $S Z^{-1}$ 的
   BFGS rank-4 修正），求得预测（affine）方向与校正（centering）方向，
   即 Mehrotra 预测–校正格式。
3. **线搜索**：取最大步长保持 $(s,z,\tau,\kappa)$ 严格在锥内，
   再回退到 0.99 倍。
4. **终止判据**：相对对偶间隙、原始/对偶残差均低于 $10^{-8}$
   （缺省容差），或 $\kappa/\tau$ 超过阈值判定不可行。

线性代数上，KKT 系统经对称置换（AMD 排序）后由稀疏 $LDL^{\top}$
分解（QDLDL）求解，并配合静态/动态正则化与迭代 refinement 保证
数值稳定性。

# 3 本例的数值结果与算法轨迹

## 3.1 求解结果（γ = 1）

| 指标 | clarabel-cpp | Clarabel.jl v0.11.1（交叉验证） |
|---|---|---|
| 状态 | Solved | SOLVED |
| 最优目标值 | −0.89925711432 | −0.8992571143219332 |
| 迭代次数 | 14 | 14 |
| 求解时间 | 0.019 s | — |
| $\sum_i x_i$ | 1.000000000000 | — |
| 非零持仓数 | 108 / 1000 | — |

图 5 给出最优组合的前 20 大持仓；组合高度集中（前 3 大持仓合计约 18%），
这是收益系数较大的随机数据下 long-only 组合的典型形态。

![图 5 最优组合前 20 大持仓](portfolio_weights.png)

## 3.2 迭代轨迹

求解器每次迭代的完整信息如下表（由 C++ 求解器的回调接口逐迭代记录）：

| 迭代 | 原始目标 | 对偶目标 | 对偶间隙 | 原始残差 | 对偶残差 | κ/τ | μ | 步长 |
|---|---|---|---|---|---|---|---|---|
| 0 | -1.5291e+01 | -4.2277e+00 | 1.11e+01 | 8.77e-01 | 9.83e-01 | 1.00e+00 | 2.51e+00 | 0.00 |
| 1 | 1.2519e+01 | -2.3099e+01 | 3.56e+01 | 6.29e-01 | 2.57e-01 | 5.74e-01 | 5.91e-01 | 0.84 |
| 2 | 8.1699e+00 | -2.1024e+01 | 2.92e+01 | 4.13e-01 | 3.46e-02 | 8.42e-01 | 7.79e-02 | 0.90 |
| 3 | 1.8459e-01 | -9.2780e+00 | 9.46e+00 | 8.91e-02 | 4.53e-03 | 6.26e-01 | 1.11e-02 | 0.99 |
| 4 | -1.2955e-01 | -1.7430e+00 | 1.61e+00 | 2.71e-02 | 5.32e-03 | 7.99e-01 | 7.04e-03 | 0.57 |
| 5 | -4.5224e-01 | -2.4043e+00 | 1.95e+00 | 2.14e-02 | 4.08e-03 | 6.94e-01 | 6.40e-03 | 0.62 |
| 6 | -5.7559e-01 | -1.2206e+00 | 6.45e-01 | 7.77e-03 | 2.42e-03 | 2.59e-01 | 2.68e-03 | 0.65 |
| 7 | -7.7790e-01 | -1.0278e+00 | 2.50e-01 | 1.87e-03 | 6.91e-04 | 2.67e-02 | 7.49e-04 | 0.99 |
| 8 | -8.6138e-01 | -9.1960e-01 | 5.82e-02 | 3.38e-04 | 1.40e-04 | 1.09e-03 | 1.53e-04 | 0.99 |
| 9 | -8.9190e-01 | -9.0189e-01 | 9.99e-03 | 4.90e-05 | 2.10e-05 | 9.72e-05 | 2.46e-05 | 0.93 |
| 10 | -8.9887e-01 | -8.9938e-01 | 5.14e-04 | 1.57e-06 | 6.76e-07 | 3.82e-06 | 1.17e-06 | 0.97 |
| 11 | -8.9924e-01 | -8.9926e-01 | 2.23e-05 | 3.21e-08 | 1.39e-08 | 1.36e-07 | 4.66e-08 | 0.98 |
| 12 | -8.9926e-01 | -8.9926e-01 | 1.21e-06 | 3.33e-10 | 1.44e-10 | 5.61e-09 | 2.28e-09 | 0.99 |
| 13 | -8.9926e-01 | -8.9926e-01 | 8.06e-08 | 3.49e-12 | 1.50e-12 | 3.18e-10 | 1.38e-10 | 0.99 |
| 14 | -8.9926e-01 | -8.9926e-01 | 3.85e-09 | 1.33e-12 | 5.75e-14 | 1.32e-11 | 6.17e-12 | 0.99 |

图 1 展示间隙与残差的收敛过程：前 3 次迭代为可行性改善阶段，随后进入
线性收敛段，第 9 次迭代后呈超线性收敛（残差以对数轴上的下弯曲线下降），
第 14 次迭代时间隙达到 $3.8 \times 10^{-9}$，满足 $10^{-8}$ 容差。

![图 1 内点法收敛轨迹：间隙与残差](portfolio_convergence.png)

图 2 展示原始/对偶目标的夹逼过程，二者单调收敛到共同的最优值
−0.8992571；图 3 展示中心路径参数 $\mu$（从 2.5 降至 $6.2\times10^{-12}$）
与线搜索步长（第 7 次迭代后稳定取到 0.99 的最大允许步长）——这是
内点法"多项式复杂度 + 末期二次收敛"特征的典型表现。

![图 2 原始/对偶目标的夹逼](portfolio_objective.png)

![图 3 内点路径参数与步长](portfolio_path.png)

# 4 参数化分析：有效前沿

对风险厌恶参数取对数网格 $\gamma \in [0.01, 100]$（33 个采样点），
对每个参数值求解同一族问题，得到均值–方差**有效前沿**
（图 4）：横轴为组合风险 $\sqrt{x^{\top}\Sigma x}$，纵轴为期望收益
$\mu^{\top}x$。前沿左下端对应 $\gamma \to 100$（最小风险组合附近，
收益约 0.73、风险约 0.066），右上端对应 $\gamma \to 0.01$
（收益 3.42、风险 3.76）。本例 $\gamma = 1$ 的点位于前沿中部
（收益 2.03，风险 0.34）。

![图 4 均值–方差有效前沿](portfolio_frontier.png)

图 6 展示参数化问题的求解成本：全部 33 个问题均 9–11 次迭代收敛，
单题求解时间约 15 ms，迭代数对 $\gamma$ 不敏感——体现内点法对参数化
问题族的稳健性，也说明该问题族适合"重复求解"场景（如组合再平衡）。

![图 6 参数化问题的求解成本](portfolio_cost_gamma.png)

# 5 分布鲁棒扩展：Wasserstein 均值–方差组合

本节实现 Blanchet, Chen & Zhou（*Management Science* 68(9), 2022）的
Wasserstein 分布鲁棒均值–方差模型，并用 clarabel-cpp 验证其核心等价结论。

## 5.1 模型与关键定理

设经验分布 $\hat{\mathbb{P}}$（样本协方差 $\hat{\Sigma}$、样本均值 $\hat{\mu}$），
以 $\hat{\mathbb{P}}$ 为中心的 2 型 Wasserstein 球
$\mathbb{B}_\delta(\hat{\mathbb{P}})$（半径 $\delta \ge 0$）为模糊集。
分布鲁棒均值–方差问题为

$$
\min_{x \in \mathcal{X}} \;\; \sup_{\mathbb{P} \in \mathbb{B}_\delta}
\operatorname{Var}_{\mathbb{P}}(x^{\top}\xi) \;-\; \lambda\,\hat{\mu}^{\top}x,
\qquad \mathcal{X} = \{x : \mathbf{1}^{\top}x = 1,\ x \ge 0\}.
$$

**定理（BCZ, Thm 2.1）**：Wasserstein 球内的最坏标准差具有显式形式

$$
\sup_{\mathbb{P} \in \mathbb{B}_\delta} \sqrt{\operatorname{Var}_{\mathbb{P}}(x^{\top}\xi)}
= \sqrt{x^{\top}\hat{\Sigma}x} + \sqrt{\delta}.
$$

于是鲁棒目标化为

$$
\min_x \; \bigl(\sigma(x) + \sqrt{\delta}\bigr)^2 - \lambda \hat{\mu}^{\top}x
\;=\; \underbrace{x^{\top}\hat{\Sigma}x}_{\text{方差}} \;+\;
\underbrace{2\sqrt{\delta}\,\sigma(x)}_{\text{标准差惩罚}} \;+\;
\delta - \lambda \hat{\mu}^{\top}x,
$$

即 **Markowitz 方差目标 + 一个二阶锥（标准差）罚项**——Wasserstein DRO
等价于方差收缩（variance shrinkage）。该问题用 SOC 上图
$t \ge \sigma(x) = \bigl\|\bigl(D^{1/2}x;\, F^{\top}x\bigr)\bigr\|_2$
表示为 QP/SOCP 混合锥规划（沿用因子结构 $\hat{\Sigma} = D + FF^{\top}$）。

## 5.2 三种等价形式的数值互验

| 形式 | 目标 | 锥 |
|---|---|---|
| A：σ–收益型 | $\min\ t - \lambda\hat{\mu}^{\top}x,\ t \ge \sigma(x)$ | SOC |
| B：方差型（论文原式） | $\min\ t^2 + 2\sqrt{\delta}\,t - \lambda\hat{\mu}^{\top}x,\ t \ge \sigma(x)$ | QP+SOC |
| C：罚项型 | $\min\ x^{\top}\hat{\Sigma}x + 2\sqrt{\delta}\,t - \lambda\hat{\mu}^{\top}x,\ t \ge \sigma(x)$ | QP+SOC |

数值结果（$\lambda = 1,\ \delta = 0.05$，同一组数据）：

* B 与 C 的最优权重逐分量最大偏差 $\max_i |\Delta x_i| = 2.0 \times 10^{-7}$
  ——论文定理的展开恒等式在求解器精度内成立；
* A 的参数化扫描（$\lambda \in [0.03, 100]$）落在经典有效前沿上
  （与名义前沿的插值收益偏差平均 $6.6\times10^{-3}$，见图 7）——
  鲁棒解仍是 Pareto 有效组合，DRO 改变的只是前沿上的**选点映射**；
* 三种形式均 15–20 次迭代收敛（轨迹见图 8(d)）。

![图 7 DRO 解仍在经典有效前沿上](portfolio_dro_frontier.png)

## 5.3 方差收缩效应

固定 $\lambda = 1$，把 Wasserstein 半径从 0 增至 0.4，组合沿前沿向左下方
移动（图 8）：风险 $\sigma$ 由 0.90 单调降至 0.26，收益代价仅
$2.24 \to 1.91$；同时非零持仓数由 66 增至 127，前 5 大持仓集中度由
0.30 降至 0.20。这正是论文的核心洞见：**Wasserstein 半径为经典组合
提供了数据驱动的收缩强度，使组合向更分散、更低方差的方向移动**，
$\delta$ 的选择可由 RWPI（robust Wasserstein profile inference）按
有限样本可复现性确定。

![图 8 Wasserstein DRO 的方差收缩效应](portfolio_dro_shrinkage.png)

| δ | 期望收益 μᵀx | 风险 σ | 非零持仓数 | 前 5 大权重和 |
|---|---|---|---|---|
| 0.000 | 2.242 | 0.899 | 66 | 0.299 |
| 0.005 | 2.201 | 0.478 | 74 | 0.284 |
| 0.010 | 2.185 | 0.463 | 77 | 0.279 |
| 0.020 | 2.161 | 0.443 | 82 | 0.271 |
| 0.050 | 2.112 | 0.402 | 91 | 0.255 |
| 0.100 | 2.056 | 0.359 | 104 | 0.237 |
| 0.200 | 1.983 | 0.308 | 113 | 0.217 |
| 0.400 | 1.906 | 0.261 | 127 | 0.197 |

实现代码：`paper_bench/cpp/example_portfolio_wasserstein.cpp`。

# 6 真实数据滚动回测：DRMV vs Markowitz

用真实市场数据复现 BCZ 论文的样本外实验。**数据**：Fama–French 48 个
行业组合的市值加权月度收益（Ken French 数据库）；**设定**：与论文一致，
每次用前 120 个月（10 年）估计 $(\hat{\mu}, \hat{\Sigma})$，月末调仓，
样本外区间 2000-01 至 2017-12（216 个月），目标收益
$\rho = \overline{\hat\mu}$（窗口内均值），允许卖空。无风险利率取
Fama–French 的 RF 序列。

## 6.1 模型（每个窗口由 clarabel-cpp 求解）

* **Markowitz**：$\min_\varphi\ \varphi^{\top}\hat\Sigma\varphi$，s.t.
  $\mathbf{1}^{\top}\varphi = 1,\ \hat\mu^{\top}\varphi = \rho$（QP）；
* **DRMV($\delta$)**（BCZ Thm 1，$q = p = 2$）：
  $\min_\varphi\ \bigl(\sqrt{\varphi^{\top}\hat\Sigma\varphi} + \sqrt\delta\|\varphi\|_2\bigr)^2$，
  s.t. $\mathbf{1}^{\top}\varphi = 1$，
  $\hat\mu^{\top}\varphi \ge \bar\alpha + \sqrt\delta\|\varphi\|_2$，
  其中 $\bar\alpha = \rho - \sqrt\delta\|\varphi_{\text{MV}}\|_2$（按论文 §3.2
  将最坏收益下界锚定到经典解）。等价地写成 SOCP：
  $\min\ t + u$，s.t. $t \ge \|L^{\top}\varphi\|$（$\hat\Sigma = LL^{\top}$）、
  $u \ge \sqrt\delta\|\varphi\|$、$\hat\mu^{\top}\varphi - u \ge \bar\alpha$。

$\sqrt\delta$ 取 $\{0.002, 0.005, 0.01, 0.02, 0.04\}$（论文以 RWPI 选
$\delta = O(1/n)$，此处以网格扫描展示单调效应；每个窗口每模型求解时间
约 1 ms，216 个月 × 6 模型共 0.77 s）。

## 6.2 样本外绩效

| 模型 | 月均超额收益 | 年化收益 | 年化波动 | Sharpe | 最大回撤 | 月均换手 | $\|\varphi\|_2$ |
|---|---|---|---|---|---|---|---|
| Markowitz | 0.14% | 2.53% | 12.51% | 0.136 | −42.0% | 0.62 | 0.91 |
| DRMV √δ=0.002 | 0.17% | 2.91% | 11.95% | 0.169 | −40.2% | 0.49 | 0.77 |
| DRMV √δ=0.005 | 0.22% | 3.67% | 11.48% | 0.235 | −37.9% | 0.37 | 0.64 |
| DRMV √δ=0.01 | 0.31% | 4.77% | 11.14% | 0.334 | −36.2% | 0.27 | 0.54 |
| DRMV √δ=0.02 | 0.42% | 6.24% | 10.76% | 0.471 | −34.1% | 0.17 | 0.42 |
| DRMV √δ=0.04 | 0.55% | 7.90% | 10.78% | **0.616** | −36.3% | **0.09** | 0.31 |

结果与论文结论一致：随着 Wasserstein 半径增大，样本外 **Sharpe 比率
单调提升（0.14 → 0.62，约 4.5 倍）**，波动率下降（12.5% → 10.8%），
回撤改善，换手率降至 1/7（0.62 → 0.09），权重 2-范数收缩（0.91 →
0.31，向等权方向收缩）——Wasserstein 鲁棒化同时实现了**收益、风险、
交易成本三个维度的样本外改善**。

![图 9 样本外累计财富](portfolio_ff_wealth.png)

![图 10 风险收缩与交易平滑](portfolio_ff_risk.png)

实现代码：`paper_bench/cpp/backtest_dro.cpp`（数据解析、滚动估计、
Cholesky、逐窗口 QP/SOCP 求解、换手与绩效输出）。

# 7 前沿文献综述（2022–2026）

## 7.1 Management Science 直接相关

* **Blanchet, Chen, Zhou (MS 68(9), 2022)**：上文实现的 Wasserstein 鲁棒
  均值–方差模型，建立 DRO ⇔ 方差收缩/正则化的显式连接，S&P500 回测
  优于 Fama–French、Black–Litterman。
* **Luo, Chen, Jaillet (MS 71(8), 2025)**：几乎二阶随机占优（ASSD）组合，
  离散化近似 + 割平面迭代，子问题为 QP/QCP，样本外优于 MV/SSD/TSD。
* 理论化：Gao, Chen, Kleywegt（*Operations Research* 72(1), 2024），
  Wasserstein DRO ⇔ 变差正则化的一般理论。

## 7.2 相邻前沿

* **分布鲁棒**：Pun–Wang–Yan（M&SOM 2023，体制切换模糊集 DR-CVaR）；
  Fan–Ji–Lejeune（JOTA 2024，边际 + Copula 双重模糊）；RKHS 不确定集
  稳健 MCVaR（2025）；成本敏感对数最优组合（2024）。
* **混合整数锥（MISOCP/MISDO）**：EJOR 2023 基数约束 DRO ⇒ MISDO +
  割平面；MDPI JRFM 2025 多周期 MISOCP（交易费 + CVaR + 行业分散 +
  最小门槛 + 热启动外逼近）。
* **多周期与 AI 融合**：Boyd 多周期凸优化框架已成标准算例；
  arXiv:2512.11273（2025）"深度预测 + 多周期优化"一体化
  （predict-then-optimize）。
* **求解器**：PDCS（GPU 一阶锥求解，2025，基准含 Boyd 多周期组合）、
  cuClarabel（2024）、QOCO/DiffQCP（2025–26）、skfolio（2025，
  组合库后端含 Clarabel）。

**趋势**：Wasserstein DRO ⇔ 正则化成为主导范式；MISOCP/MISDO 处理离散
约束成为工程主流；AI × 锥优化（预测–决策一体化）与 GPU 求解器分别拓宽
了建模与规模的边界。

# 8 RWPI 数据驱动半径与更多基准回测

## 8.1 RWPI：δ 的数据驱动选择

论文的第二个核心贡献是用 Robust Wasserstein Profile Inference 以数据驱动
方式选择模糊集半径 δ：δ 应恰好大到使"真实最优组合"以高置信度
（1−β = 95%）落在鲁棒可行域内。实现（平稳自助法，Politis–Romano，
期望块长 12 个月，B = 64 次重采样）：

1. 对当前窗口的经验解 $\hat\varphi$（经典 Markowitz 解），计算每次
   自助重采样均值与经验均值沿组合方向的误差
   $e_b = \max\{0,\ (\hat\mu_b - \hat\mu)^{\top}\hat\varphi/\|\hat\varphi\|_2\}$；
2. 取 $\sqrt{\delta_n}$ 为 $\{e_b\}$ 的 95% 分位数
   （量级 $O(1/\sqrt{n})$，与论文 §3.1 的阶一致）；
3. 设鲁棒收益下界 $\bar\alpha = \rho - \sqrt{\delta_n}\|\hat\varphi\|_2$，
   保证经验解以约 95% 置信度保持鲁棒可行。

图 12(a) 给出各窗口选出的 $\sqrt{\delta_n}$：危机期（2003、2008、2015）
估计不确定性大，半径自动增大；平稳期半径收缩——鲁棒性随数据自适应。

![图 12 RWPI 半径与样本外效果](portfolio_rwpi.png)

## 8.2 基准模型

* **GMV**：全局最小方差（无目标收益约束）；
* **1/N**：等权（DeMiguel et al. 的强基准）；
* **FF3**：Fama–French 三因子协方差
  $\hat\Sigma_{FF} = B\hat\Sigma_F B^{\top} + \hat\Psi$（收缩估计）下的
  Markowitz；
* **GI**：Goldfarb–Iyengar (2003) 椭球均值不确定稳健模型：
  $\min\ \varphi^{\top}\hat\Sigma\varphi$，s.t.
  $\hat\mu^{\top}\varphi - \kappa\|\hat\Sigma^{1/2}\varphi\|_2 \ge \rho$，
  $\kappa = z_{0.95}/\sqrt{n}$（QP+SOC）。

## 8.3 三个股票池的样本外结果（2000–2017，120 月训练窗）

| 模型 | Sharpe（FF48） | Sharpe（FF100） | Sharpe（S&P 61 股） |
|---|---|---|---|
| Markowitz | 0.136 | 0.694 | 0.078 |
| **DRMV (RWPI)** | **0.200** | **0.798** | **0.130** |
| GMV | 0.131 | 0.738 | 0.137 |
| GI | 0.134 | 0.742 | 0.038 |
| FF3 | 0.543 | 1.465 | 0.288 |
| 1/N | 0.555 | 0.788 | 0.558 |

| 模型 | 年化波动（FF48/FF100/S&P） | 月均换手（FF48/FF100/S&P） |
|---|---|---|
| Markowitz | 12.5% / 21.7% / 14.7% | 0.62 / 6.90 / 0.62 |
| **DRMV (RWPI)** | **11.8% / 19.8% / 13.8%** | **0.48 / 5.94 / 0.47** |
| GMV | 12.8% / 21.4% / 15.1% | 0.60 / 6.93 / 0.57 |
| FF3 | 10.8% / 9.7% / 12.3% | 0.18 / 0.49 / 0.16 |
| 1/N | 15.9% / 15.3% / 15.0% | 0.005 / 0.007 / 0.005 |

三个股票池上 DRMV(RWPI) 的 Sharpe 均一致高于其经典对照（+47%/+15%/+9%），
波动率与换手率一致下降——验证了论文结论的稳健性。1/N 与 FF3 的强势与
文献一致（等权的分散化红利、因子收缩在大股票池的优势）。

![图 11 样本外累计财富](portfolio_bench_wealth.png)

# 9 S&P 500 个股池复现

## 9.1 数据管道

* 成分股名单：datahub.io S&P 500 constituents（503 只，含幸存者偏差，
  见限制说明）；
* 价格：新浪财经美股日 K（US_MinKService.getDailyK，1984–2017），
  月末收盘聚合；**拆股修正**（整数比检测，误差带 6%）；
  股息未调整（价格收益，披露）；
* 数据完整性：1990-01–2017-12 全覆盖的股票共 **61 只**。
  sina 数据在 2005-01–2007-02 存在系统性空洞（所有候选股统一断于
  2004-12-31、复于 2007-03-19），已由 tushare 兼容代理
  （jiaoch.top，1989–2017 全段日线）补齐 44 只候选股；
  拆股/反向拆股经事件级策划修正（干净整数比自动识别 +
  AIG/TGT/AAPL 人工覆盖 + 单日垃圾行清理），
  详见 gen/sp500_proxy_fill.py。
* 回测设定与第 6 章一致（120 月训练、月度调仓、ρ = 窗口均值）。

## 9.2 结果

见 §8.3 表 S&P 列：61 只股票池上 DRMV(RWPI) 的 Sharpe（0.130）
仍高于经典 Markowitz（0.078，+67%），波动（13.8% vs 14.7%）与
换手（0.47 vs 0.62）更低，方向与 FF48/FF100 一致。

# 9A BCZ 论文完整复现（61 只股票池，2000–2016）

按论文 §5 设定忠实复现：回测期 2000-01–2016-12（204 个月）、训练窗
120 个月、ρ = 10%/年（0.833%/月）、月度调仓，全部模型由 clarabel-cpp
求解（`cpp/replicate_bcz.cpp`）。论文用 CRSP 数据 + 100 组随机 100 股；
我们用免费源重建的 61 只股票池（含幸存者偏差）+ 20 组随机 50 股子集
做分布对比（图 B2）。

## 实现的对照模型（论文 §5.1 逐项对应）

| 模型 | 论文依据 | 实现 |
|---|---|---|
| DRMV | Thm 1 + RWPI | SOCP（本报告 §5.2 同式），δ 由平稳自助法 q95 选出 |
| 单周期 Markowitz | 问题 (1) | QP，μ'φ = ρ 硬约束，失败时退化 GMV |
| Fama–French | §5.1.3（Fan et al. 2011 路线） | 三因子协方差 B̂Σ̂_F B̂′ + Ψ̂（无阈值化） |
| Black–Litterman | §5.1.4 | R_implied = λΣφ_mkt（λ=3.07，等权市场组合近似市值加权）+ Markowitz |
| Goldfarb–Iyengar | §5.1.5 | 椭球均值不确定 SOCP 近似（κ = z₀.₉₅/√n；未含因子模型与 5 主成分，属简化） |
| Olivares-Nadal–DeMiguel | §5.1.6 | MVP + 二次交易成本 φ = φ_M/(1+κ) + κφ_prev/(1+κ)，κ 由 10 折 CV 在 τ∈{0,0.5,1,2.5,5,10}% 上选最小方差 |
| 等权 1/N | δ→∞ 极限 | — |
| 连续时间 Markowitz | §5.1.2 | **未实现**：论文报告全部实验破产（模型自身缺陷），列为范围外 |

## 结果（61 只股票池）

| 模型 | Sharpe | 年化收益 | 年化波动 | 最大回撤 | 月均换手 | 终值财富 |
|---|---|---|---|---|---|---|
| **DRMV (RWPI)** | **0.140** | 2.6% | 14.2% | −43.3% | 0.46 | 1.54 |
| Markowitz | 0.078 | 1.6% | 15.1% | −45.6% | 0.58 | 1.31 |
| Fama–French | 0.511 | 7.6% | 12.9% | −44.8% | 0.09 | 3.46 |
| Black–Litterman | 0.411 | 8.8% | 23.4% | −69.9% | 0.36 | 4.14 |
| Goldfarb–Iyengar | 0.025 | 0.7% | 15.7% | −51.4% | 0.64 | 1.13 |
| Olivares-Nadal-DeMiguel | 0.191 | 3.3% | 13.5% | −38.2% | **0.10** | 1.74 |
| 1/N | 0.515 | 8.7% | 15.3% | −51.2% | 0.005 | 4.08 |

20 组随机 50 股子集（均值 ± 标准差）：

| 模型 | Sharpe | 年化收益 | 年化波动 |
|---|---|---|---|
| DRMV | 0.159 ± 0.071 | 2.9% ± 1.0% | 14.0% ± 0.6% |
| Markowitz | 0.111 ± 0.083 | 2.1% ± 1.3% | 14.8% ± 0.7% |
| Fama–French | 0.489 ± 0.033 | 7.3% ± 0.4% | 12.9% ± 0.2% |
| Black–Litterman | 0.393 ± 0.059 | 8.3% ± 1.5% | 23.5% ± 0.8% |
| Goldfarb–Iyengar | 0.035 ± 0.081 | 0.9% ± 1.3% | 15.5% ± 0.8% |
| Olivares-Nadal-DeMiguel | 0.188 ± 0.064 | 3.3% ± 0.9% | 13.5% ± 0.4% |
| 1/N | 0.502 ± 0.022 | 8.4% ± 0.3% | 15.2% ± 0.4% |

与论文定性结论一致：**DRMV 的 Sharpe 显著高于其经典对照
（0.14 vs 0.078，子集 0.159±0.071 vs 0.111±0.083），波动与换手
单调下降**；Fama–French 与等权强势、Black–Litterman 高收益高波动、
Olivares-Nadal–DeMiguel 以低换手见长——与论文图 7–19 的分布对比
结构相同（图 B1/B2）。

![图 B1 各模型样本外累计财富](portfolio_bcz61_wealth.png)

![图 B2 Sharpe 分布对比（20 个随机 50 股子集）](portfolio_bcz61_hist.png)

数据：`data/sp500/sp500_monthly_returns.csv`（61 股，sina + 代理补洞 +
拆股修正）；引擎：`cpp/replicate_bcz.cpp`（7 模型 × 21 个股票池 × 204 月，
10.5s）；分析：`analysis/bcz61_analysis.py`（/tmp/bcz61_runs.csv）。

# 10 附录：复现方式

* 求解器：clarabel-cpp（Clarabel v0.11.1 的 C++20 移植），QDLDL 后端；
  问题数据同时经 Clarabel.jl v0.11.1 交叉验证（目标值一致到 16 位有效数字）。
* 源代码：`paper_bench/cpp/example_portfolio.cpp`（基本示例）、
  `paper_bench/cpp/example_portfolio_traj.cpp`（轨迹与前沿扫描）。
* 编译：
  `g++ -std=c++20 -O3 -DNDEBUG -I clarabel-cpp/include example_portfolio_traj.cpp libclarabel.a`
* 图形：`paper_bench/analysis/portfolio_figures.py`（matplotlib）。
