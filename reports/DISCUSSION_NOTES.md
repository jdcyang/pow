---
title: "优化求解器技术讨论纪要：耗时构成、加速路径、硬件形态与语言生态"
date: "2026-12-25"
lang: zh-CN
---

# 1 背景

本文整理围绕 Clarabel 论文复现项目（948 道基准题，clarabel-cpp 求解）
展开的多轮技术讨论：实测耗时构成、计算密集任务类型、各类加速路径的
适配性（GPU / OpenMP / FPGA / SIMD / faer 超节点）、硬件形态边界，
以及编程语言生态对求解器开发的影响。

# 2 实测耗时构成（884/948 题，C++ 单线程 QDLDL）

| 集合 | 中位耗时 | 均值 | P90 | 最大 | 中位迭代 |
|---|---|---|---|---|---|
| Maros QP | 5.7 ms | 0.93 s | 0.30 | 38.7 s | 13 |
| SuiteSparse LS | 7.0 ms | 10.1 s | 30.0 | 139.6 s | 8 |
| MPC | 0.4 ms | 0.01 | 0.02 | 0.1 s | 9 |
| NETLIB 可行 | 21 ms | 14.6 s | 3.9 | 631.6 s | 21 |
| NETLIB 不可行 | 4.0 ms | 0.07 | 0.06 | 1.4 s | 9 |
| CBLIB exp | 4.8 ms | 1.07 | 1.06 | 22.7 s | 19 |
| OPF LP | 97 ms | 0.60 | 0.97 | 19.9 s | 17 |
| OPF SOCP | 3.5 s | 11.5 | 31.2 | 95.3 s | 75 |
| SDPLIB | 2.9 s | 615 s | 1971 | 4072 s | 18 |

**核心规律**：内点迭代数与规模基本无关（9–80 次），耗时差异全部来自
单次迭代成本；theta5（59628 约束）单次迭代 10225 秒触限，是 QDLDL
的结构性极限（论文 faer 超节点 11.1 秒/迭代）。

## 2.1 计算密集任务的四种类型

1. **稀疏 KKT 分解型**（LP/QP 主体）：成本 ∝ LDL 填充元；含稠密列的
   题（nug20/30、pds_20）填充爆炸，单次分解 200s–1h+。
2. **锥内稠密线代型**（SDPLIB）：PSD 块 d³ 特征分解/Cholesky +
   近稠密 KKT（theta4 为 20100 阶）→ 双主导瓶颈。
3. **收敛难度型**（OPF SOCP）：单步便宜但迭代数爆炸（中位 75 次），
   算法问题不是硬件问题。
4. **非对称锥牛顿型**（CBLIB exp）：小锥内牛顿，便宜但步数略多。

# 3 加速路径评估

## 3.1 判据：算术强度与依赖结构

| 操作 | 算术强度 | GPU | CPU SIMD/OpenMP | FPGA |
|---|---|---|---|---|
| 稠密对称分解/BLAS-3（PSD 锥、稠密 KKT） | 高（~n） | ★★★ | ★★★ | ★（FP64 弱） |
| 稀疏 LDL（QDLDL，间接寻址+消去树） | 低（~1） | ★ | ★（树级并行） | ★ |
| 图算法（AMD 排序） | — | ★ | ★ | ★ |
| 微小 QP 实时循环（MPC） | 延迟敏感 | 开销不划算 | 有抖动 | ★★★（确定性） |

## 3.2 各方案结论

- **题间 OpenMP**：884 题互相独立，8–10 并发 → 整轮基准**近线性**
  墙钟加速，零算法风险，**性价比第一**。
- **GPU（cuSOLVER/cuBLAS）**：只对**少数巨型稠密块**有效——SDPLIB
  的 PSD 锥操作与 theta 类近稠密 KKT 是 948 题中唯一值得 GPU 化的
  部分（10× 级潜力，cuClarabel/PDCS 路线）；nug30 类填充爆炸 GPU 无补。
- **FPGA**：仅嵌入式 MPC（>1kHz 控制环 / 硬实时）有不可替代性，
  卖点是**确定性延迟而非速度**；混合精度分解（f32 分解 + f64
  refinement）是唯一沾边的研究向形态。
- **faer 超节点 + SIMD 内核（论文 §5.3 同款路径）**：把稀疏标量 LDL
  重组为稠密分块 BLAS-3 运算（缓存局部性 + BLAS-3 占比 + AVX-512
  内核），对 SDPLIB 类问题 **10–30×**；这是算法重组与指令集内核的
  双重红利，**应先于此再考虑 GPU**。
- **指令集（AVX-512，Zen5 全宽）**：编译器自动向量化已有 0–10% 免费
  收益；PSD 稠密核接 AOCL/OpenBLAS 约 1.5–3×；QDLDL 对 ISA 免疫。

# 4 硬件形态边界

**连续优化（LP/QP/锥规划）没有任何商用芯片产品**。核心运算
（FP64 稠密/稀疏线代 + 不规则控制流）对通用 CPU 友好、对专用芯片
（需确定性流水线、规则数据流）不友好；市场规模也远小于 ML 芯片。

| 硬件 | 状态 | LP/锥规划？ |
|---|---|---|
| FPGA 原型（嵌入式 MPC QP/IPM） | 学术/内部项目 | ✅ 微小 QP，靠确定性 |
| 量子/退火芯片（D-Wave、Fujitsu DA、Hitachi CMOS） | **有商业产品**，仅 QUBO/Ising | ❌ 不同计算范式 |
| 光子/模拟（CIM、LightSolver、忆阻器） | 研究原型 | ❌ 限于 QUBO |
| 神经形态（TrueNorth 等） | 研究 | ❌ 脉冲网络用途 |

GPU 已是性价比最高的硬件加速形态；专用化（FPGA→ASIC）只在嵌入式
MPC 有不可替代位置。

# 5 编程语言与求解器

## 5.1 语言决定的不是峰值性能

90%+ 时间花在共享底层数值内核（BLAS/LAPACK），语言差异被拉平；
真正的差异在**工程属性**：稀疏数据结构表达力、内存安全、部署形态、
FFI 生态、并发/GPU 工具链、人才供给。

## 5.2 为什么不用 Fortran（今天的角度）

Fortran 曾是求解器母语（MINOS、LANCELOT、IPOPT 主体、NAG），今天
新项目不选它：人才断层、表达力欠债（哈希/图/错误处理/泛型）、分发
困难（FFI 与运行时）、GPU/并发生态窄。Fortran 退守气象/CFD/量化
学等传统 HPC 领地（fpm/stdlib/LFortran 小幅复兴）。

## 5.3 Clarabel 为什么选 Rust

无 GC 内存安全（嵌入式可预测延迟）+ C ABI 嵌入面（Julia/Python/
MATLAB 可调）+ faer 使"纯 Rust 高性能 LA"成立 + 类型系统契合锥抽象。
三实现分工：Julia 版做生态（JuMP/MOI）、Rust 版做产品（嵌入式）、
C++ 版做工程（无 VM、静态链接、可定制），共享同一数学内核。

## 5.4 faer 与 Rust 火爆的因果关系

**faer 是 Rust 火爆的受益者而非原因**。Rust 火爆（2016 起"最受喜爱
语言"、2022 Linux 内核接纳、CISA/NSA 内存安全背书）远在 faer 出现
之前；faer 的意义是证明"纯 Rust 可写出 Fortran/C++ 级 SIMD 数值
内核"，补齐 Rust 科学计算短板，成为"Rust 可搞 HPC"的证据之一——
Clarabel.rs 拿它做 SDPLIB 后端就是标志性案例。

# 6 求解器版图（详见 SOLVER_LANDSCAPE.md）

- **标配层**（必须有，比性能）：LP、凸 QP、MIP、SOCP。
- **差异化层**（选赛道，比覆盖）：SDP、非凸/全局、约束规划。
- **前沿竞争层**（路线未定）：GPU 锥求解（内点派 cuClarabel/QOCO vs
  一阶派 PDHG/PDCS）、非对称锥算法、chordal 分解、一阶 vs 内点、
  可微优化层（OptNet/cvxpylayers/DiffQCP）、热启动 IPM、混合精度。
- **国产位**：COPT（杉数）/ MindOpt（阿里）卡位标配+差异化层的国产
  替代，Clarabel 处于前沿竞争层。

# 7 948 题的行业映射（详见 DOMAIN_MAP.md）

| 领域 | 集合 | 计算瓶颈 → 策略 |
|---|---|---|
| 能源/电力 | NETLIB 部分 + OPF LP/SOCP（~400） | 稀疏大 LP + 难收敛 SOCP → 热启动 + 算法 |
| 金融/经济 | Maros 部分 + CBLIB + NETLIB 部分 | 病态 QP/指数锥 → 数值稳定性 |
| 结构工程 | SDPLIB truss/arch/vibra + sslsq ANSYS | 唯一稠密密集 → GPU / 超节点 |
| 控制/自动化 | MPC（71）+ SDPLIB hinf/control | 实时小 QP → FPGA 确定性 / 热启动 |
| 组合优化/图论 | SDPLIB qap/gpp/theta/mcp | chordal 分解（论文近 100×） |
| 数据科学/统计 | sslsq huber/lasso（46） | 常规大稀疏 QP → 题间 OpenMP |

**耗时榜澄清**：948 中最耗时的问题（theta4 4072s、control10/11、
gpp124、mcp250、nug30）全部来自**图论、控制与运筹**——金融类问题
（CBLIB LogExpCR、NETLIB 金融 LP）耗时全部在毫秒–秒级；金融论文的
复杂度"不在大，在稳"（病态、鲁棒性、整数约束），只有 PDCS 基准的
多周期组合（数百万变量 QP）接近 948 中的大题。

# 8 复现当前状态（2026-12-25）

- **8/9 集合全部完成**（C++/Julia 双端 884/948）；
- SDPLIB chordal 主列 64/64 完成（theta5 MaxTime）；
- no-chordal 尾跑 11/64、Julia 尾跑 30/50（带 chordal 对偶补全 bug
  绕过开关），后台继续；
- S&P 62 只补洞（tushare 定时任务，1 次/小时）进行中；
- 报告：portfolio_report v4（docx/html）、REPORT.md、
  BENCHMARK_SETS.docx/html、SOLVER_LANDSCAPE.docx、ROADMAP.docx。
