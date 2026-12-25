# Clarabel 论文基准复现结果（clarabel-cpp vs Clarabel.jl vs 论文值）

求解器默认设置（含 presolve），单线程 QDLDL；时限 300s（SDPLIB 1800s）。

论文值取自论文图 1–9 表格（ClarabelRs/Clarabel 列）。


## Maros-Meszaros QP (Fig.1) — 138 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 0.29 | 1.00 | 10.1 | 1.4 | - | - |
| ClarabelJl | 0.309 | 1.07 | 10.1 | 1.4 | 1.02/1.1 | 8.8/2.9 |

![profiles](fig_maros.png)

## SuiteSparse least-squares (Fig.2) — 46 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 1.32 | 1.00 | 0.0 | 0.0 | - | - |
| ClarabelJl | 1.56 | 1.18 | 0.0 | 0.0 | 1.06/1.06 | 0.0/0.0 |

![profiles](fig_sslsq.png)

## Optimal control (Fig.3) — 71 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 0.00601 | 1.00 | 0.0 | 0.0 | - | - |
| ClarabelJl | 0.00896 | 1.49 | 0.0 | 0.0 | 1.06/1.06 | 0.0/0.0 |

![profiles](fig_mpc.png)

## NETLIB feasible LP (Fig.4) — 117 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 0.688 | 1.00 | 6.0 | 2.6 | - | - |
| ClarabelJl | 0.721 | 1.05 | 4.3 | 1.7 | 1.04/1.04 | 0.9/0.9 |

![profiles](fig_netlib_feasible.png)

## NETLIB infeasible LP (Fig.5) — 29 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 0.894 | 1.00 | 10.3 | 10.3 | - | - |
| ClarabelJl | 0.935 | 1.05 | 13.8 | 10.3 | 1.92/1.92 | 3.4/3.4 |

![profiles](fig_netlib_infeasible.png)

## CBLIB exponential cone (Fig.6) — 47 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 0.307 | 1.00 | 2.1 | 0.0 | - | - |
| ClarabelJl | 0.416 | 1.35 | 6.4 | 0.0 | - | - |

![profiles](fig_cblib_exp.png)

## OPF LP (Fig.7) — 198 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 0.291 | 1.00 | 23.7 | 0.0 | - | - |
| ClarabelJl | 0.529 | 1.82 | 25.8 | 1.0 | 1.04/1.07 | 2.6/0.7 |

![profiles](fig_opf_lp.png)

## OPF SOCP (Fig.8) — 183 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 4.64 | 1.00 | 26.8 | 3.3 | - | - |
| ClarabelJl | 5.42 | 1.17 | 33.9 | 3.3 | 1.07/1.33 | 13.8/2.2 |

![profiles](fig_opf_socp.png)

## SDPLIB SDP (Fig.9) — 64 问题

| 求解器 | shifted GM | 归一化 | 失败率 full% | 失败率 low% | 论文 GM full/low | 论文失败率 full/low |
|---|---|---|---|---|---|---|
| ClarabelCpp | 31.2 | 1.00 | 46.9 | 20.3 | - | - |
| ClarabelCppNoChordal | 1.6e+03 | 51.23 | 98.4 | 98.4 | 2.53/2.17 | 22.0/10.2 |
| ClarabelJl | 1.08e+03 | 34.67 | 79.7 | 78.1 | 1.0/1.0 | 10.2/1.7 |

![profiles](fig_sdplib.png)
