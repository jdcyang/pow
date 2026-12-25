---
title: "Clarabel 论文基准复现：9 集合 948 题的数学描述、求解方法与代码结构"
author: "clarabel-cpp 复现项目"
date: "2026-12-25"
lang: zh-CN
---

# 1 总览：问题形式与求解方法

## 1.1 Clarabel 标准型

论文（Goulart & Chen, "Clarabel: An interior-point solver for conic
programs with quadratic objectives", 2024）的所有基准问题最终都化为
Clarabel 标准型：

$$
\begin{aligned}
\underset{x}{\text{minimize}} \quad & \tfrac{1}{2} x^{\top} P x + q^{\top} x \\
\text{subject to} \quad & Ax + s = b,\quad s \in \mathcal{K},
\end{aligned}
$$

其中 $\mathcal{K} = \prod_i \mathcal{K}_i$ 为锥的直积。9 个基准集用到的锥：

| 锥（JSON 名） | 含义 | 出现于 |
|---|---|---|
| `ZeroConeT(d)` | $\{0\}^d$，等式约束 | 全部集合 |
| `NonnegativeConeT(d)` | $\mathbb{R}_+^d$，不等式/界 | 全部集合 |
| `SecondOrderConeT(d)` | 二阶锥 $\{(t,x):\|x\|_2\le t\}$ | OPF SOCP |
| `ExponentialConeT` | 指数锥（3 维） | CBLIB |
| `PSDTriangleConeT(d)` | $d\times d$ 对称半正定锥（三角存储） | SDPLIB |

## 1.2 求解算法（论文方法）

**齐次嵌入（homogeneous embedding）**：引入 $\tau,\kappa \ge 0$，解自对偶
齐次模型

$$
Q\begin{bmatrix} x \\ \tau \\ y \end{bmatrix}
+ \begin{bmatrix} z \\ \kappa \\ -t \end{bmatrix} = 0,\qquad
Q = \begin{bmatrix} 0 & A^{\top} & q \\ -A & 0 & b \\ -q^{\top} & -b^{\top} & 0 \end{bmatrix},
$$

互补间隙 $\kappa\tau$；$\tau\to 1,\kappa\to 0$ 时恢复最优解，$\tau\to 0$ 时
$\kappa$ 的符号给出原始/对偶**不可行证书**——这是 NETLIB 不可行集与
OPF `__sad` 案例的正确判定机制。

**内点主循环**（Mehrotra 预测–校正）：每迭代计算互补度
$\mu = (s^{\top}z + \kappa\tau)/(\nu+1)$，对扰动 KKT 系统

$$
\begin{bmatrix} P & A^{\top} \\ A & -H \end{bmatrix}
\begin{bmatrix} \Delta x \\ \Delta z \end{bmatrix} = r
$$

求牛顿方向（$H$ 为锥缩放：对称锥用 Nesterov–Todd，非负锥用对角
scaling 的 BFGS rank-4 修正），线搜索保持严格内点、步长回退 0.99。
KKT 经 AMD 对称置换后用稀疏 $LDL^{\top}$（QDLDL）分解，配静态/动态
正则化与迭代 refinement。SDP 还可启用 **chordal 分解**（§2.9）。

**终止判据**：相对对偶间隙与原始/对偶残差 $< 10^{-8}$（full accuracy，
状态 `Solved`）；$< 10^{-4}$（reduced accuracy，`AlmostSolved`）。

# 2 九个基准集：数学描述与复现方式

## 2.1 Maros–Meszaros QP（Fig.1，138 题）

**来源**：Maros–Meszaros 标准 QP 测试集（OSQP 形式的 `.mat` 文件：
$P,q,A,l,u$，$l\le Ax\le u$）。

**锥形式转换**（`gen/generate.jl: maros_load`）：把区间约束拆为等式与
不等式：

$$
l_i = u_i \Rightarrow \text{移入 } (A_{eq}, b_{eq});\qquad
\begin{bmatrix} A_{ineq} \\ -A_{ineq} \end{bmatrix} x
\le \begin{bmatrix} u_{ineq} \\ -l_{ineq} \end{bmatrix},
$$

并删除含 $\pm\infty$ 的行（`dropinfs`，阈值 $10^{20}$）。
**JuMP 模型**：

$$
\min\ c^{\top}x + \tfrac{1}{2}x^{\top}Px \quad
\text{s.t.}\ A_{ineq}x \le b_{ineq},\ A_{eq}x = b_{eq},
$$

即 $\mathcal{K} = \mathcal{Z}_{m_{eq}} \times \mathbb{R}_+^{2m_{ineq}}$。
该集含数值困难问题（病态、秩亏、缩放差），论文中 ClarabelRs 失败率
8.8%/2.2%，我们 C++/Julia 为 10.1%/1.4%。

## 2.2 SuiteSparse 最小二乘（Fig.2，23 矩阵 × 2 = 46 题）

**来源**：SuiteSparse 矩阵 $A \in \mathbb{R}^{m\times n}, b$（HB/NYPA/
ANSYS/Pereyra 系列）。两种鲁棒拟合 QP（`gen/generate.jl: gen_sslsq`）：

**Huber 问题**（$M=1$）：$\min_x \sum_i \phi(a_i^{\top}x - b_i)$，
Huber 损失 $\phi$（$|w|\le M$ 二次、$|w|>M$ 线性），等价 QP

$$
\min_{x,u,r,s}\ u^{\top}u + 2M\mathbf{1}^{\top}(r+s)
\quad \text{s.t.}\ Ax - b - u = r - s,\ (r,s) \ge 0.
$$

**LASSO 问题**（$\lambda = \|A^{\top}b\|_\infty$）：
$\min_x \|Ax-b\|_2^2 + \lambda\|x\|_1$，等价 QP

$$
\min_{x,y,t}\ y^{\top}y + \lambda\mathbf{1}^{\top}t
\quad \text{s.t.}\ Ax - b = y,\ -t \le x \le t.
$$

论文：Clarabel 与 Gurobi 是唯一全题满分的求解器；我们两端 0% 失败 ✓。

## 2.3 约束最优控制 MPC（Fig.3，71 题）

**来源**：Kouzoupis 等的嵌入式 MPC 基准（21 个系统 × 变体），MATLAB
脚本生成数据（我们用 Octave 11.3 + control 4.3.0 复现，
`gen/run_mpc_export.m`）。

**模型**（`gen/mpc_build.jl`，时域 $k = 0,\dots,N-1$）：

$$
\begin{aligned}
\min \ & \sum_{k=0}^{N-1}
\begin{bmatrix} y_k - y^r_k \\ u_k - u^r_k \end{bmatrix}^{\top}
\begin{bmatrix} Q_k & S_k \\ S_k^{\top} & R_k \end{bmatrix}
\begin{bmatrix} y_k - y^r_k \\ u_k - u^r_k \end{bmatrix}
+ (x_N - x^r_N)^{\top} P (x_N - x^r_N)\\
\text{s.t.}\ & x_{k+1} = A_k x_k + B_k u_k + f_k,\quad
y_k = C_k x_k + D_k u_k + e_k,\\
& d_{\ell,k} \le M_k x_k + N_k u_k \le d_{u,k},\
u_k \in \mathcal{U}_k,\ y_k \in \mathcal{Y}_k,\ x_N \in \mathcal{T}.
\end{aligned}
$$

$Q_k \succeq 0, R_k \succeq 0, P \succ 0$ 保证凸 QP；状态维数 $\le 12$、
输入维数 $\le 4$、时域 $N \le 100$。论文：Clarabel 是唯一 100% 全精度
成功的求解器；我们两端 0% 失败 ✓（71/72，shell 系统因 MATLAB 分数阶
时滞 c2d 在 Octave 不可精确复现而缺失）。

## 2.4 NETLIB 可行 LP（Fig.4，117 题）

**来源**：NETLIB（源文件 ≤ 2.5MB），`.mat` 存 LP 形式
$\min c^{\top}x,\ Ax = b,\ l \le x \le u$。

**锥形式转换**（`gen/generate.jl: netlib_load_file`）：
固定变量（$l_i = u_i$）移入等式块，其余界展开：

$$
\begin{bmatrix} A \\ I_{eq} \end{bmatrix} x =
\begin{bmatrix} b \\ l_{eq} \end{bmatrix},\qquad
\begin{bmatrix} I \\ -I \end{bmatrix}_{ineq} x
\le \begin{bmatrix} u \\ -l \end{bmatrix}_{ineq},
$$

删除 $\pm\infty$ 界（阈值 $5\times 10^{19}$）。
困难题：nug20/nug30/pds_20（nug30 的 KKT 为 81 万维稀疏系统，
单次分解超 300s 预算，按超时计）。

## 2.5 NETLIB 不可行 LP（Fig.5，29 题）

形式同 2.4，但问题本质不可行。考查的是**不可行性检测**：由齐次嵌入的
$\kappa/\tau$ 比率判定（`PrimalInfeasible` 为正确答案）。
论文 ClarabelRs 失败率 3.4%（1/29 误判），我们 10.3%（3/29）。

## 2.6 CBLIB 指数锥（Fig.6，47 题）

**来源**：CBLIB 的 exp 组（`.cbf.gz`，Conic Benchmark Format）。
含对数效用（`LogExpCR`）、几何规划（`gp_dave`）、网络流（`isil`）等。

**指数锥**：$\mathcal{K}_{\exp} = \{(x,y,z) :
y e^{x/y} \le z,\ y,z \ge 0\}$，是**非对称锥**（检验求解器对一般锥的
牛顿系统与 scaling 的支持）。经 `MOI.read_from_file` 读入 JuMP 后导出。
论文 ClarabelRs 失败 2.6%/0%，我们 2.1%/0% ✓。

## 2.7 OPF 直流潮流 LP（Fig.7，198 题）

**来源**：PGLib-OPF 电网 + PowerModels.jl 建模
（`DCPPowerModel`，直流近似）。变量：发电机有功 $p_g$、母线相角
$\theta_v$；约束：

$$
\sum_g p_g = \sum_d p_d,\quad
p_\ell^{ij} = -B_{ij}(\theta_i - \theta_j),\
\underline{p}_g \le p_g \le \bar{p}_g,\
|p_\ell| \le \bar{s}_\ell,\
\underline{\theta}_{ij} \le \theta_i - \theta_j \le \bar{\theta}_{ij},
$$

目标 $\min \sum_g c_g(p_g)$（分段线性成本）。
`__sad` 变体收紧相角差限幅，45/66 在 DC 模型下真实不可行
（两端一致判定 `PrimalInfeasible`，对应论文的排除规则）。

## 2.8 OPF 二阶锥松弛（Fig.8，183 题）

**来源**：同上，`SOCWRConicPowerModel`（AC 潮流的二阶锥松弛）。
引入电压幅值变量 $w_i$ 与乘积变量 $w_{ij} \approx v_i v_j$，松弛约束
$w_{ij}^2 \le w_i w_j$（旋转二阶锥）配合二阶锥潮流方程；大规模
（节点数 ≤ 19000）。全求解器普遍难以满精度收敛：
论文 ClarabelRs 失败 16.7%/0.7%，我们 26.8%/3.3%（集合扩充所致）。

## 2.9 SDPLIB 半正定规划（Fig.9，64 题）

**来源**：SDPLIB（`.dat-s`，稀疏 SDPA 格式），可行且 Mosek 可解的
64 题。形式：

$$
\min_X\ \langle C, X \rangle \quad
\text{s.t.}\ \langle A_i, X \rangle = b_i\ (i=1..m),\ X \succeq 0,
$$

即 `PSDTriangleConeT`（三角存储）上的线性目标 SDP。
**chordal 分解**（论文 §2.5）：利用聚合稀疏模式把大 PSD 块分解为
小团块（clique），合并小约束；论文显示 ARCH 系列近 100× 加速
（我们实测 arch0：chordal 53s vs no-chordal 2284s ≈ 43×）。
注意：论文该组用 faer 超节点分解，我们用 QDLDL（大 PSD 块慢 ~30×，
theta3/4/5 为主要慢点）。时限 1800s。

# 3 指标体系（与论文一致）

**平移几何平均**（shift $k=1$，失败按限时计）：

$$
g_s = \left(\prod_{p=1}^{N}(t_{p,s} + 1)\right)^{1/N} - 1,\qquad
r_s = g_s \Big/ \min_s g_s .
$$

**失败率**：full accuracy = `Solved` 占比的补；low accuracy =
`Solved` 或 `AlmostSolved`（不可行集为 `PrimalInfeasible(/Almost)`）。

**Performance profiles**：相对剖面
$f^{r}_s(\tau) = \frac{1}{N}\sum_p \mathbb{1}[t_{p,s} \le
\tau \min_s t_{p,s}]$；
绝对剖面 $f^{a}_s(\tau) = \frac{1}{N}\sum_p \mathbb{1}[t_{p,s} \le \tau]$。
各集合的 profile 图见 `analysis/fig_<set>.png`。

# 4 代码结构

## 4.1 目录布局（/home/yang/potf/paper_bench/）

```
paper_bench/
├── reproduce.sh            # 幂等复现管线（data/gen/run/analyze/report/selftest）
├── run_set.sh              # 整集合求解驱动（逐题子进程）
├── run_missing.sh          # 断点补跑（只补缺失题，不截断）
├── cpp/
│   ├── bench_runner.cpp    # C++ 求解器驱动：JSON → solve → CSV 行
│   └── build/libclarabel_release.a   # clarabel-cpp release（-O3 -DNDEBUG）
├── gen/
│   ├── generate.jl         # 九集合问题生成（复刻官方构造逻辑）
│   ├── julia_runner.jl     # Julia 端基准求解器（含 chordal bug 绕过开关）
│   ├── mpc_build.jl        # MPC 的 JuMP 建模（官方 examples_mpc.jl 移植）
│   ├── run_mpc_export.m    # Octave 生成 MPC targets/*.mat
│   └── Project.toml        # Julia 环境（本地 Clarabel.jl dev）
├── analysis/
│   ├── benchmark_analysis.py   # shifted GM、失败率、profiles、绘图
│   ├── make_report.py          # 汇总 REPORT.md（含论文参考值对照）
│   └── paper_reference.csv     # 论文图 1–9 报告值（GM/失败率）
├── problems/               # 生成的 JSON（Clarabel serde 格式，9 目录 948 题）
├── results/                # 求解结果 CSV（status/obj/time/iters/residuals）
├── ClarabelBenchmarks/     # 官方基准仓库（含全部问题数据，1.3GB）
└── data/pglib-opf/         # OPF 电网数据
```

## 4.2 数据流

```
原始数据(.mat/.cbf.gz/.dat-s/.m)
   │  gen/generate.jl（JuMP/MOI 建模，presolve+chordal 关）
   ▼
problems/<set>/*.json  {P,q,A,b,cones,settings}
   │  CSC(colptr/rowval/nzval, 0-based) + 锥数组（serde 兼容）
   ├──→ cpp/bench_runner ─────────→ results/cpp_<set>.csv
   └──→ gen/julia_runner.jl ──────→ results/jl_<set>.csv
                                        │
                    analysis/benchmark_analysis.py → fig_*.png
                    analysis/make_report.py        → REPORT.md
```

## 4.3 关键文件职责

| 文件 | 职责 |
|---|---|
| `gen/generate.jl` | 九集合生成入口；`dump_problem` 用 `MOI.copy_to` 把 JuMP 模型复制到 `Clarabel.Optimizer`（关 presolve/chordal）后 `save_to_file` 导出原始问题 JSON |
| `cpp/bench_runner.cpp` | `DefaultSolver::load_from_file(path, settings)`（外部设置覆盖文件内设置）→ `solve()` → 输出 `name,n,m,status,obj,obj_dual,solve_time,iterations,r_prim,r_dual`；支持 `--time-limit` / `--no-chordal` |
| `gen/julia_runner.jl` | Julia 同构 runner；`JL_NO_COMPLETE_DUAL=1` 时设 `chordal_decomposition_complete_dual=false`（绕过 v0.11.1 chordal 对偶补全 bug） |
| `gen/mpc_build.jl` | MPC 数据清理（MATLAB empty→nothing）与全状态空间 JuMP 建模 |
| `analysis/benchmark_analysis.py` | 指标与绘图；状态归一化（大小写/下划线）、不可行集合专用判据 |
| `reproduce.sh` | 幂等调度；`selftest` 用 2 个微型 QP 验证 C++/Julia 逐位一致 |

## 4.4 结果总览（详见 REPORT.md 与 SUMMARY.md）

| 集合 | C++ GM | C++ 失败率 full/low % | 论文 Rs 失败率 | Jl/Cpp 时间比（论文 Jl/Rs） |
|---|---|---|---|---|
| Maros | 0.29 | 10.1 / 1.4 | 8.8 / 2.2 | 1.07（~1.02） |
| SuiteSparse | 1.32 | 0 / 0 | 0 / 0 | 1.18（1.06） |
| MPC | 0.006 | 0 / 0 | 0 / 0 | 1.49（1.06） |
| NETLIB 可行 | 0.69 | 6.0 / 2.6 | 0.9 / 0.9 | 1.05（1.04） |
| NETLIB 不可行 | 0.89 | 10.3 / 10.3 | 3.4 / 3.4 | 1.05（1.92） |
| CBLIB exp | 0.31 | 2.1 / 0 | 2.6 / 0 | 1.35（1.49） |
| OPF LP | 0.29 | 23.7* / 0 | 3.3 / 1.3 | 1.82（1.04） |
| OPF SOCP | 4.64 | 26.8 / 3.3 | 16.7 / 0.7 | 1.17（1.07） |
| SDPLIB chordal | 20.5 | 46.0 / 19.0 | 10.2 / 1.7 | —（补跑中） |

\* OPF LP 的"失败"几乎全部是 45 个 `__sad` 案例的真实原始不可行
（论文排除规则范围；计为成功则 full 失败率约 1%）。
