# BCZ 复现程序开发者部署文档

目标：在一台**全新 Linux 机器**上，从本包出发完成编译、运行并验证
Blanchet–Chen–Zhou (2022, Management Science) 论文的核心结论
（Wasserstein 分布鲁棒均值-方差组合优于经典 Markowitz）。

## 1 环境要求

| 组件 | 最低要求 | 说明 |
|---|---|---|
| 编译器 | g++ ≥ 11（C++20）或 clang++ ≥ 14 | 构建 clarabel-cpp 与复现程序 |
| Python | ≥ 3.10 + numpy, pandas, matplotlib | 结果分析与绘图 |
| pandoc（可选） | ≥ 3.0 | 重新生成 docx/html 报告 |
| Julia（可选） | 1.10 | 仅当需要重新生成 Clarabel 基准问题 JSON 时 |

**无其他第三方依赖**：clarabel-cpp 为自包含实现
（QDLDL + AMD 后端内置，无需 BLAS/LAPACK）。

## 2 构建

### 2.1 构建 clarabel-cpp（release）

```bash
cd vendor/clarabel-cpp
make lib                    # 生成 build/libclarabel.a（-O2）
# 或更快（并行 + 本机指令集）：
find src -name '*.cpp' | xargs -P $(nproc) -I{} sh -c \
  'g++ -std=c++20 -O3 -DNDEBUG -march=native -Iinclude -c {} -o /tmp/$(echo {} | md5sum | cut -c1-8).o'
find /tmp -name '*.o' | xargs ar rcs build/libclarabel.a
```

### 2.2 构建复现主程序

```bash
g++ -std=c++20 -O3 -DNDEBUG -march=native \
    -I vendor/clarabel-cpp/include \
    src/cpp/replicate_bcz.cpp vendor/clarabel-cpp/build/libclarabel.a \
    -o replicate_bcz
```

## 3 运行

```bash
./replicate_bcz \
    data/sp500/sp500_monthly_returns.csv \
    data/ff/F-F_Research_Data_Factors.csv \
    bcz61 --subset 20 50
```

- 运行时间：约 10 秒（61 只股票池 + 20 组随机 50 股子集 × 204 月 × 7 模型）。
- 输出：`bcz61_runs.csv`（每行：uid, date, model, param, ret, turnover,
  norm2, status）。

## 4 验证论文结论

```bash
python3 src/analysis/bcz61_analysis.py     # 需把脚本内 CSV 路径指向 bcz61_runs.csv
```

**预期结果**（允许 ±10% 波动，因随机子集）：

| 模型 | Sharpe（全股票池） |
|---|---|
| **DRMV (RWPI)** | **~0.14** |
| Markowitz | ~0.08 |
| Fama–French | ~0.51 |
| Black–Litterman | ~0.41 |
| Goldfarb–Iyengar | ~0.03 |
| Olivares–Nadal–DeMiguel | ~0.19 |
| 1/N | ~0.52 |

**验收标准**：DRMV Sharpe 显著高于 Markowitz（子集均值
0.16 ± 0.07 vs 0.11 ± 0.08），且波动率与换手率更低。同时产出
`portfolio_bcz61_wealth.png`（财富曲线）与
`portfolio_bcz61_hist.png`（Sharpe 分布对比）。

## 5 数据管线（重建/扩展数据）

61 股矩阵的来源与重建方式：

1. **sina 美股日线**（`src/gen/sp500_sina.py`）：503 只成分股，
   17 只 1990–2017 完整覆盖；
2. **jiaoch.top tushare 兼容代理**（`src/gen/sp500_proxy_fill.py`）：
   44 只候选股补齐 2005–2007 空洞（token 见包外 `~/potf/MCP.txt`，
   过期后按 `docs/data-acquisition-guide.md` 换源：stooq/eastmoney/
   tushare 官方）；
3. **拆股修正**：整数比自动识别 + AIG/TGT/AAPL 人工覆盖 +
   单日垃圾行清理 + 危机/分拆排除（`sp500_proxy_fill.py` 的
   `split_correct` / `OVERRIDES` / `EXCLUDE`）；
4. **Fama–French**：`data/ff/`（Ken French 数据库直链，见数据手册）。

更换数据后重跑 §3–§4 即可，**无需改动任何代码**。

## 6 重新生成报告

```bash
cd reports
pandoc portfolio_report.md -o portfolio_report.docx
pandoc portfolio_report.md -s --embed-resources \
    --mathjax=https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js \
    -o portfolio_report.html
```

## 7 常见问题

| 问题 | 处理 |
|---|---|
| `make lib` 慢 | 用 §2.1 的并行编译命令 |
| 运行报 `DualInfeasible` 于个别月份 | 目标收益 ρ 不可达月份，程序已自动退化 GMV，属预期 |
| Python 图中文乱码 | 安装 Noto Sans CJK / 文泉驿字体 |
| 换机器后结果略有差异 | 数值层面来自编译器/CPU 指令差异，正常；结论量级应一致 |

## 8 复现边界（诚实声明）

- 论文用 **CRSP**（机构库）+ 100 组随机 100 股（PIT 无幸存者偏差）；
  本包用免费源重建的 **61 只股票池**（含幸存者偏差），属同级规模复现，
  结论方向一致但绝对数值不同。
- 连续时间 Markowitz（Cui et al. 2012）未实现——论文报告其全部
  实验破产（模型自身缺陷）。
- Goldfarb–Iyengar 为简化版（未含因子模型与 5 主成分）。
