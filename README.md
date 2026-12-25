# BCZ 复现包（blanchet-chen-zhou-2022，Management Science 68(9)）

**内容**：Blanchet, Chen & Zhou《Distributionally Robust Mean-Variance
Portfolio Selection with Wasserstein Distances》论文、全部复现代码与
依赖、复现数据、结果与报告。在一台新机器上可独立完成编译、运行并
验证论文结论。

## 目录说明

```
bcz_package/
├── README.md                     # 本文件（包索引）
├── paper/
│   └── blanchet-chen-zhou-2022-wasserstein-mv.pdf   # 论文正式版（48p）
├── data/
│   ├── sp500/sp500_monthly_returns.csv  # 61 股月度收益矩阵（1990-01..2017-12）
│   ├── sp500_ts/                        # 45 只候选股日线（tushare 代理，拆股修正源）
│   ├── sp500_raw/                       # 17 只完整覆盖股日线（sina 原始 JSON）
│   └── ff/                              # F-F 48/100 行业组合 + 三因子（含 RF）
├── vendor/
│   └── clarabel-cpp/                    # 依赖：Clarabel v0.11.1 的 C++20 移植
│                                          （自包含、无第三方依赖，含 Makefile）
├── src/
│   ├── cpp/
│   │   ├── replicate_bcz.cpp            # ★ BCZ 论文复现主程序（7 模型回测）
│   │   ├── backtest_bench.cpp           # RWPI + 基准模型回测引擎（旧版）
│   │   ├── backtest_dro.cpp             # δ 网格 DRO 回测引擎
│   │   ├── example_portfolio.cpp        # 组合优化基础示例
│   │   ├── example_portfolio_traj.cpp   # 示例 + 迭代轨迹/有效前沿采集
│   │   ├── example_portfolio_wasserstein.cpp  # Wasserstein DRO 三形式互验
│   │   └── bench_runner.cpp             # 通用 JSON 问题求解器（Clarabel 基准）
│   ├── gen/
│   │   ├── generate.jl                  # Clarabel 九集合问题生成（可选）
│   │   ├── julia_runner.jl              # Julia 端对照求解器
│   │   ├── mpc_build.jl                 # MPC 问题建模
│   │   ├── run_mpc_export.m             # Octave 生成 MPC targets
│   │   ├── sp500_proxy_fill.py          # ★ 61 股数据管道（下载+拆股修正+矩阵）
│   │   ├── sp500_sina.py                # sina 美股日线 + 拆股修正
│   │   ├── sp500_tushare.py             # tushare 官方慢速下载器（备用）
│   │   └── market_download.py           # 沪深+美股全量日线/周线/月线
│   ├── analysis/
│   │   ├── bcz61_analysis.py            # ★ BCZ 结果分析（指标/图 B1/B2）
│   │   ├── benchmark_analysis.py        # shifted GM/失败率/profile（Clarabel 线）
│   │   ├── make_report.py               # 基准报告生成
│   │   ├── portfolio_figures.py         # 组合报告图形
│   │   ├── portfolio_figures_dro.py     # DRO 章节图形
│   │   └── paper_reference.csv          # Clarabel 论文报告值对照
│   ├── reproduce.sh                     # 幂等复现管线（Clarabel 线）
│   ├── run_set.sh / run_missing.sh      # 整集合/断点补跑驱动
├── results/
│   ├── csv/                             # 全部结果 CSV（bcz61_runs 为主）
│   └── figures/                         # 报告插图（portfolio_*.png）
├── reports/
│   ├── portfolio_report.{md,docx,html}  # ★ 复现总报告 v6（含 §9A BCZ 复现）
│   ├── REPORT.md / SUMMARY.md           # Clarabel 九集合结果与方法学
│   ├── ROADMAP.{md,docx}                # 文献概念地图与路线
│   ├── SOLVER_LANDSCAPE.{md,docx}       # 求解器版图
│   ├── BENCHMARK_SETS.{md,docx,html}    # 948 题数学描述与代码结构
│   ├── DISCUSSION_NOTES.{md,docx}       # 技术讨论纪要（加速/硬件/语言）
│   ├── COMPLETION_STATUS.{md,docx}      # Clarabel 复现完成度
│   ├── data-acquisition-guide.md        # 数据获取实战手册（零基础）
│   ├── sina-data-guide.md               # sina 接口经验
│   └── INDEX.md                         # 文献库索引
└── docs/
    ├── DEVELOPER.md                     # 开发者部署文档（见下）
    ├── DEVELOPER.docx
    └── DEVELOPER.html
```

## 快速验证（30 秒）

```bash
cd vendor/clarabel-cpp && make lib
g++ -std=c++20 -O3 -Ivendor/clarabel-cpp/include \
    src/cpp/replicate_bcz.cpp vendor/clarabel-cpp/build/libclarabel.a \
    -o /tmp/replicate_bcz
/tmp/replicate_bcz data/sp500/sp500_monthly_returns.csv \
    data/ff/F-F_Research_Data_Factors.csv /tmp/bcz61 --subset 20 50
# 预期：~10 秒完成；DRMV Sharpe ≈ 0.14 > Markowitz ≈ 0.08
```
