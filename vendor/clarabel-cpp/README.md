# Clarabel.cpp

Clarabel 内点法锥优化求解器的 C++ 移植版，移植自
[Clarabel.jl](https://github.com/oxfordcontrol/Clarabel.jl) /
[Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs) v0.11.1
（Oxford Control，Apache-2.0）。本移植以 Rust 版源码为蓝本逐行改写，算法行为与其保持一致。

求解如下形式的凸优化问题：

```
minimize    (1/2)xᵀPx + qᵀx
subject to  Ax + s = b
            s ∈ K
```

其中 `K` 为以下凸锥的任意组合：

| 锥 | API |
|---|---|
| 零锥（等式约束） | `SupportedConeT::ZeroConeT(dim)` |
| 非负象限 | `SupportedConeT::NonnegativeConeT(dim)` |
| 二阶锥（Lorenz 锥） | `SupportedConeT::SecondOrderConeT(dim)` |
| 指数锥 | `SupportedConeT::ExponentialConeT()` |
| 幂锥 | `SupportedConeT::PowerConeT(alpha)` |
| 广义幂锥 | `SupportedConeT::GenPowerConeT(alpha, dim2)` |
| 半定锥（上三角打包） | `SupportedConeT::PSDTriangleConeT(n)` |

特性：二次目标无需上图形化重写（区别于标准 HSDE 求解器）；基于齐次嵌入的不可行性检测；PSD 问题的和弦分解（chordal decomposition）；Ruiz 数据平衡；presolve 约束约简；参数化数据更新；平滑算子热启动（warm start，arXiv:2512.00693）；混合精度 KKT 后端（float32 分解 + double 迭代求精，对标 CuClarabel 的 CUDSSDirectLDLSolverMixed）。

## 构建

**完全自包含，零第三方依赖**（无需 BLAS/LAPACK/Eigen）。需要支持 C++20 的编译器（开发环境为 g++ 13）。

```bash
make            # 静态库 build/libclarabel.a + 测试 + 示例
make run-tests  # 运行全部测试套件
```

也提供 `CMakeLists.txt`（cmake ≥ 3.16）：

```bash
cmake -B build -S . && cmake --build build && ctest --test-dir build
```

## 用法

```cpp
#include "clarabel/clarabel.hpp"
using namespace clarabel;

// min (1/2)x'Px + q'x  s.t.  Ax + s = b, s ∈ K
CscMatrix P{{6., 0.}, {0., 4.}};                 // 以稠密行构造
std::vector<double> q = {-1., -4.};
CscMatrix A{{1., -2.}, {1., 0.}, {0., 1.}, {-1., 0.}, {0., -1.}};
std::vector<double> b = {0., 1., 1., 1., 1.};
std::vector<SupportedConeT> cones = {
    SupportedConeT::ZeroConeT(1),
    SupportedConeT::NonnegativeConeT(4),
};

DefaultSettings settings;                        // 默认值与 Rust 版一致
DefaultSolver solver(P, q, A, b, cones, settings);
solver.solve();

// solver.solution.{x, z, s, obj_val, obj_val_dual, status, iterations, ...}
```

`CscMatrix` 也可由 CSC 数组直接构造：`CscMatrix(m, n, colptr, rowval, nzval)`。

更多示例见 `examples/`（LP、QP、SOCP、SDP、指数锥、幂锥、回调、数据更新等）。

### 参数化数据更新

```cpp
solver.update_P(P2);                    // 保持稀疏模式，仅更新数值
solver.update_A(std::span<const double>(A2.nzval));
solver.update_q(q2);
solver.update_b(b2);
solver.solve();
// (索引, 数值) 对部分更新：
solver.update_P({{1, 2}, {3., 5.}});
```

注意：当 presolve / 和弦分解 / 零元素丢弃改变了问题结构时更新会被拒绝（抛出 `DataUpdateError`）。要保证可更新，请在设置中关闭 `presolve_enable`、`chordal_decomposition_enable` 与 `input_sparse_dropzeros`。

### 热启动（Warm Start）

```cpp
// 求解一个问题后，用平滑算子从上次解热启动相近的新问题
DefaultSolver s2(P, q, A, b2, cones, settings);
s2.warm_start(x_prev, s_prev, z_prev);   // 可选 mu0, lambda 参数
s2.solve();
```
对非负锥/二阶锥/PSD 锥使用解析平滑算子（见 arXiv:2512.00693）。
要求问题结构（维度、稀疏模式、锥）不变；presolve 与 chordal 需关闭。

### 混合精度 KKT

```cpp
DefaultSettings settings;
settings.direct_solve_method = "qdldl_mixed"; // float32 分解 + double IR
```
对标 CuClarabel 的 CUDSSDirectLDLSolverMixed。KKT 数值以 float32
分解并回代，迭代求精在 double 下进行，精度与全 double 一致。

### 解的可微（Differentiable Layer）

对 Zero + Nonnegative 锥的 LP/QP，活动集 KKT 单次 LU 分解即得解对
数据的导数（Agrawal et al. 2019 / dOPT 风格）：

```cpp
Differentiator diff(solver.data, solver.solution);
std::vector<double> dx_dq, dx_db;
diff.forward_differentiate(dx_dq, dx_db);          // dx*/dq, dx*/db
std::vector<double> adj_q, adj_b;
diff.reverse_differentiate(seed_x, adj_q, adj_b);  // 反向模式伴随
```
要求严格互补；活动集退化时用 Tikhonov 对角正则化（构造函数参数），使用稠密 LU，适合中小规模问题（如 KSE 家计 DP 的 LP 形式化）。

### JSON 读写

```cpp
solver.save_to_file("problem.json");
auto solver2 = DefaultSolver::load_from_file("problem.json");
```

### 终止回调

```cpp
solver.set_termination_callback([](const DefaultInfo &info) {
    return info.iterations >= 10;   // true 终止
});
```

### 打印控制

```cpp
solver.print_to_stdout();
solver.print_to_sink();
solver.print_to_buffer(std::make_shared<std::ostringstream>());
solver.print_to_stream(my_ostream);
```

## 架构（与 Rust 版模块对应）

```
include/clarabel/         公共头文件
  algebra/                FloatT(=double)、向量运算、CscMatrix、DenseMatrix
  amd.hpp                 AMD 近似最小度排序（移植自 amd crate / SuiteSparse AMD）
  qdldl.hpp               QDLDL LDLᵀ 分解
  solver/
    cones/                锥接口 Cone、CompositeCone、全部锥实现
    core/kktsolvers/      拟定 KKT 系统装配 + QDLDL 后端
    chordal/              和弦分解
    implementations/default/  DefaultProblemData / Variables / Residuals /
                              KKTSystem / Info / Solution / Settings / Solver
  utils/, timers/, io/    工具、计时、打印/JSON
src/                      对应实现
tests/                    移植自 Clarabel.rs tests/ 与模块单测
examples/                 移植自 Clarabel.rs examples/rust/
```

与 Rust 版的主要差异（有意为之）：

- 浮点类型固定为 `double`（`FloatT` 别名），不泛型化。
- BLAS/LAPACK 以自实现替代：对称特征分解（Householder 三对角化 + 隐式 QL）、稠密 Cholesky、单边 Jacobi SVD、部分主元 LU；2×2/3×3 走 Rust 自带的解析路径（含 Kopp 解析 + Jacobi 回退）。
- 线性后端仅 QDLDL（`direct_solve_method = "auto"`/`"qdldl"`）；faer/pardiso 未移植。
- Rust 的 trait 体系（`Cone`、`Variables`、`KKTSystem` 等）具体化为 C++ 抽象基类 + 默认实现类。
- FFI（C API）、Python/Julia 绑定不在移植范围内。
- Rust 的 `panic!`/`assert!` 对应为 C `assert`（默认构建未定义 `NDEBUG`，断言保持激活）；错误返回（`Result`）对应为 C++ 异常。
- 计时差异：`solution.solve_time` 只统计 IPM 求解阶段，不含问题构建/预处理时间（Rust 版包含 setup 计时）。
- 以下上游参考实现中的既有行为被原样保留（与 Rust 版逐字符一致，非移植引入）：`GenPowerCone::gradient_primal` 使用 Hessian 更新向量 `data.r` 而非输入切片（疑似上游 bug，已在代码中标注）；`QDLDL` 的 `invperm` 对特定重复排列的哨兵检查与上游一致。
- **唯一有意的行为分歧（安全修复）**：当 presolve 实际消除了约束、且 PSD 锥（dim > 3）触发和弦分解时，构造函数直接抛出异常。Rust 0.11.1 参考实现此时会 panic 或静默求解错位数据（上游潜伏缺陷，其测试套件从未覆盖该组合）。需要该组合时请将 `presolve_enable` 置为 `false`。
- `CscMatrix` 的花括号构造为 `explicit`，以避免 `update_P({{1,2},{3.,5.}})` 与（索引， 数值）重载产生歧义。
- `solution.solve_time` 与 `time_limit` 检查不含 setup 阶段（presolve/分解/平衡化）耗时；Rust 版包含。求解结果不受影响。
- `print_to_stream(std::ostream&)` 为非拥有引用，流的生命周期须覆盖后续 `solve()` 调用。
- `DefaultSolver` 可移动不可拷贝（与 Rust 语义一致）。

## 验证

`make run-tests` 运行 24+ 个测试套件，包括移植自 Clarabel.rs 的求解器级测试
（basic_lp/qp/socp/expcone/powcone/genpowcone/sdp、mixed_conic、presolve、
equilibration_bounds、data_updating、api_dimension_checks、callbacks、
print_streams、json_io、sdp_chordal），断言均为原版内置的参考目标值。
