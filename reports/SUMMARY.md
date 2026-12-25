# Clarabel 论文数值结果复现 — 方法学与偏差说明

（结果表格见 REPORT.md，由 make_report.py 自动生成；性能剖析图见 fig_*.png）

## 复现目标

论文：Goulart & Chen, "Clarabel: An interior-point solver for conic programs
with quadratic objectives"（/home/yang/clarabel/papers/Clarabel.pdf）第 5 节
数值实验：8 个基准集、9 张性能图。用重构的 C++ 版 Clarabel
（/home/yang/clarabel/clarabel-cpp，Clarabel v0.11.1 的 C++20 移植）求解全部
问题，输出与论文相同的指标：平移几何平均（shift k=1）、full/reduced
accuracy 失败率、相对/绝对 performance profile。同时用本地 Clarabel.jl
v0.11.1 跑同一组 JSON 作为对照列。

## 管线

1. 问题生成（Julia，gen/generate.jl）：逐一复刻论文官方基准仓库
   oxfordcontrol/ClarabelBenchmarks（reference [84]）中各问题集的 JuMP
   构造代码（maros/utils.jl、sslsq、netlib、mpc、cblib、opf、sdplib），
   经 MathOptInterface 复制到 Clarabel.Optimizer（关闭 presolve 与 chordal
   分解）后用 Clarabel.save_to_file 导出 Rust serde 兼容 JSON。
2. 求解：cpp/bench_runner（clarabel-cpp，-O3 -DNDEBUG -march=native，
   QDLDL 单线程）与 gen/julia_runner.jl（Clarabel.jl v0.11.1）分别以
   默认设置（presolve 开，与论文基准仓库的 SOLVER_CONFIG[:Clarabel] 空配置
   一致）求解，时限 300s（SDPLIB 1800s）。
3. 指标：analysis/benchmark_analysis.py（shifted GM、失败率、profiles）。

## 与论文设置的偏差

1. **求解器版本**：论文用 2024 年前后的 Clarabel（约 v0.6/0.7 时代）；我们用
   v0.11.1。算法细节（presolve、正则化、chordal merge 策略等）已有演进，
   部分失败率差异由此而来。
2. **SDPLIB 的线性代数后端**：论文明确说明 SDPLIB 测试使用 faer 超节点
   分解（reference [75]）而非 QDLDL。clarabel-cpp 目前只有 QDLDL/AMD 后端，
   因此大 PSD 块问题（theta3/4/5、gpp124 等）的单次迭代时间显著慢于论文
   （如 theta4：论文 63.5 s/iter，我们约 2000 s/iter），不应直接对比绝对时间。
3. **MPC 集合**：论文 72 题。我们用 Octave 11.3 + control 4.3.0（源码
   编译，含 SLICOT）运行 Kouzoupis 的 MATLAB 生成脚本得到 71 题：
   shell（3 个变体）需要 MATLAB 特有的分数阶时滞 c2d，Octave 无法精确
   复现；overheadCrane 的 ODE 文件在上游仓库中缺失。另有 polytopicTerminal
   2 个变体。
4. **OPF 集合**：当前 pglib-opf 数据比论文时点多出若干案例（LP 198 题 /
   SOCP 183 题）。其中 66 个 `__sad`（小相角差）变体中 45 个在 DC 模型下
   被 C++ 与 Julia 一致判定为原始不可行——按论文"排除所有求解器都无有效解
   的问题"的规则，这些不应计入失败；计入正确判定的不可行证书后 C++ 的
   OPF LP full 失败率约 1%（论文 3.3%）。
5. **CBLIB exp**：仓库现有 47 题（论文 39 题，多出的为后续加入的
   LogExpCR 系列等）。
6. **nug20 / nug30**（NETLIB 可行集）：单次 KKT 分解即达数分钟到 >1 小时
   （379350×431610 KKT 系统），远超 300s 时限；Clarabel 的时限检查在迭代
   之间进行，无法中断单次分解。两个实现行为一致，按超时（300s）计入失败。
   论文在同款 QDLDL 下应该也受同样限制。
7. **已知的一致 bug**：arch8、control5/6、gpp100、ss30、hinf12、mcp250_2/3
   等题在 Julia 原版与 C++ 移植版中以同样方式失败（chordal 分解路径的
   MethodError / dense factorization error），说明移植忠实复现了 v0.11.1
   的行为，而非引入新错误。
8. **硬件**：论文为 Xeon Platinum 8268 @ 2.90GHz（ARC 集群）；本机为
   现代桌面 CPU（最高 6.1GHz），小问题绝对时间普遍更快，shifted GM 的
   绝对值不可跨论文比较，归一化比值（Jl/Cpp ≈ 论文 Jl/Rs）才是可比指标。

## 关键结论

- **移植正确性**：在所有已完成集合上，clarabel-cpp 与 Clarabel.jl 的
  每题状态、迭代数、目标值、残差几乎逐位一致（如 Maros 139 题状态分布
  完全相同：125 Solved / 9 AlmostSolved / 其余 5 题同类失败）。
- **相对性能**：Julia/C++ 时间比 1.05–1.2（Maros 1.07、NETLIB 1.05），
  与论文 Julia/Rust 比 1.02–1.1 一致；MPC 等小问题上 Julia 固定开销使
  比值偏大（1.5），论文也观察到同样的现象（Figure 1 相对 profile 的
  差距"almost entirely attributable to faster solve times among the
  smallest examples"）。
- **失败率**：多数集合与论文报告值同量级（详见 REPORT.md 表格）。
