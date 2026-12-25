# 优化求解器版图：主场、时间线、标配与前沿、硬件形态（2026-12-25）

## 1 各家优化器的"主场"

| 软件 | 主场 |
|---|---|
| **COPT（杉数）** | 国产通用商用求解器（LP/MIP/QP/SOCP/SDP 全覆盖），对标 Gurobi 的"国产替代"，客户为国内电网、物流、航空、金融企业，卖点是工程完备性 + 本土支持 |
| **MindOpt（阿里达摩院）** | 国产云端通用求解器（LP/MIP/QP），与阿里云/达摩院生态绑定 |
| CPLEX | 企业级通用（LP/MIP 老牌标杆）+ CP Optimizer（调度/约束满足） |
| Gurobi | 高性能通用 MIP/LP（MIP 第一梯队）+ 云算力与自动调参 |
| Mosek | 锥优化专家（SOCP/SDP/exp/幂锥 + 唯一商业锥-MIP） |
| FICO Xpress | 通用 + 能源/工业垂直行业 |
| BARON / KNITRO | 非凸/全局 NLP（化工过程、工程设计） |
| SCIP | 开源 MIP + 全局 MINLP 研究平台（ZIB） |
| Ipopt | 大规模非凸 NLP（过程工程、PDE 约束优化） |
| SDPT3/SeDuMi/SDPA/CSDP/DSDP | 学术 SDP（MATLAB/C 时代标准工具） |
| HiGHS | 开源通用 LP/QP/MILP"全家桶" |
| ECOS | 嵌入式 SOCP（小型 C 库，机载/控制器） |
| SCS | 一阶 ADMM 锥求解（超大规模、低精度可接受场景） |
| OSQP | 一阶 QP（嵌入式 MPC、warm-start 友好） |
| COSMO | Julia 锥 + chordal 分解路线代表 |
| Hypatia | 非对称锥前沿（广义幂锥、超多项式锥） |
| **Clarabel** | **带二次目标的锥规划 + chordal SDP + 嵌入式友好** |
| cuClarabel / PDCS / QOCO | GPU 锥求解（内点派 vs 一阶派） |
| DiffQCP / cvxpylayers | 可微分优化层（优化嵌入神经网络） |
| Tulip | LP 内点法研究 |

## 2 七个方法域的出现时间线

```
1947  LP（Dantzig 单纯形）
1952  凸 QP（Markowitz；Wolfe 1959 算法化）
1958-60 MIP（Gomory 割平面；Land-Doig 分支定界）
1983-88 商业 LP（Xpress 1983、CPLEX 1988）
1984  LP 内点法（Karmarkar）→ 90 年代商业化
1990s SOCP/SDP（Nesterov-Nemirovski 理论；SDPA'95、SDPT3'96-99、SeDuMi'98）
1996  全局 NLP（BARON；空间分支定界）
1987-90s 约束规划（ILOG/CP Optimizer）
1998-07 非对称锥理论（Tuncel-Nemirovski）→ 2013-17 实用化（ECOS、Mosek exp 锥）
2011-17 一阶法复兴（Chambolle-Pock 2011、SCS 2013、OSQP 2017）
2017-26 可微优化层（OptNet 2017、cvxpylayers 2019、DiffQCP 2025-26）
2018-26 新锥时代（Hypatia/COSMO/HiGHS、Clarabel、GPU：cuPDLP/cuClarabel/PDCS/QOCO）
```

## 3 标配 vs 差异化 vs 前沿

### 标配层（必须提供，比的是性能）
| 域 | 说明 |
|---|---|
| LP（单纯形 + 内点） | 一切的基座 |
| 凸 QP | 金融/工程刚需，内点法是基本盘 |
| MIP（至少 MILP） | 商用通用求解器标配 |
| SOCP | 2010 年代后的新标配 |

### 成熟差异化层（选赛道，比的是覆盖）
| 域 | 说明 |
|---|---|
| SDP | Mosek/SDPT3/SeDuMi/SDPA/Clarabel/COSMO/Hypatia/COPT |
| 非凸 NLP / 全局 | BARON、KNITRO、SCIP、Gurobi（双凸 QP） |
| 约束规划 | CP Optimizer、Kalis |

### 前沿竞争层（技术路线未定）
| 域 | 竞争格局 |
|---|---|
| GPU 锥求解 | 内点派（cuClarabel、QOCO）vs 一阶派（PDHG/cuPDLP、PDCS） |
| 非对称锥算法 | Hypatia vs ECOS vs Clarabel（barrier/scaling 无定论） |
| chordal 分解 | Clarabel（clique graph）vs COSMO vs Mosek |
| 一阶 vs 内点 | PDHG 系 vs IPM 系（精度 vs 规模） |
| 可微优化层 | OptNet vs cvxpylayers vs DiffQCP |
| 热启动 IPM | Chen-Goulart-Jones 平滑算子 vs 经典启发式 |
| 混合精度 IPM | f32/f64 性价比 vs 可靠性 |
| 非凸/全局 | 空间分支定界 vs McCormick vs SDP 界 |
| 锥-MIP | 仅 Mosek（商业）+ SCIP-SDP（开源），工程空白区 |

## 4 硬件/芯片形态

**连续优化（LP/QP/锥规划）没有任何商用芯片产品**——核心运算
（FP64 稠密/稀疏线代 + 不规则控制流）对通用 CPU 友好、对专用芯片
（需确定性流水线、规则数据流）不友好，且市场规模远小于 ML 芯片。

| 硬件形态 | 代表 | 状态 | LP/锥规划？ |
|---|---|---|---|
| FPGA 原型 | Xilinx Zynq/Intel FPGA 上的 QP/IPM 求解器（嵌入式 MPC） | 学术/内部项目，无商业产品 | ✅ 微小 QP，靠确定性 |
| 量子/退火 | D-Wave、Fujitsu Digital Annealer（ASIC）、Hitachi CMOS annealing | **有商业产品**，仅 QUBO/Ising | ❌ 不同范式 |
| 光子/模拟 | NTT Coherent Ising Machine、LightSolver、忆阻器交叉阵列 | 研究原型 | ❌ 限于 QUBO/采样 |
| 神经形态 | IBM TrueNorth 等 | 研究 | ❌ 脉冲网络用途 |

**结论**：GPU 已是性价比最高的硬件加速形态；专用化（FPGA→ASIC）
只在嵌入式 MPC（确定性延迟）有不可替代的位置，其余场景无芯片故事。
