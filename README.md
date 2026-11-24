# swift-matrix

`swift-matrix` 是一个 C++23 模块化科学计算库：以 `np::Mat<T>` 提供 NumPy 风格的矩阵/张量 API，并带有并行执行、分块矩阵乘法、SIMD 向量化和运行时调优。

本仓库同时包含 `cmaes/`：以 `reference/cma-es`（libcmaes 0.10）为蓝本的 1:1 C++ 移植，底层完全基于 `np::Mat`，不依赖 Eigen，也不依赖 libsvm。核心 cmaes 与 15 个算法分支已逐位对齐，对应 tag `cmaes-1to1`；公共导出的严格收口对应 tag `strict-b`。

## 构建：必须开启宽指令集

矩阵后端通过 `__AVX2__` / `__AVX512F__` 等编译期宏选择 `np::SimdTraits`。**CMake 默认显式开启 AVX2；如果关闭，`static_assert` 会直接拒绝编译**，避免“看似构建成功、实际没有加速”。

```powershell
cmake -S . -B build-avx2 -G "Visual Studio 18 2026" -A x64 -DNP_SIMD_ARCH=avx2
cmake --build build-avx2 --config Release --target matrix_tests cmaes_tests cmaes_example
```

可用参数：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `NP_SIMD_ARCH` | `avx2` | `avx512` / `avx2` / `sse2` / `native` / `off` |
| `NP_REQUIRE_WIDE_SIMD` | `ON` | 要求 `simd_traits<double>::vec_size >= 4`，否则编译失败 |
| `NP_BUILD_TESTS` | `ON` | 构建测试 |
| `NP_BUILD_EXAMPLES` | `ON` | 构建示例 |
| `NP_BUILD_BENCHMARKS` | `ON` | 构建 `matrix_benchmark` 性能对比程序 |

GCC / Clang 下对应 `-mavx2 -mfma`；AVX-512 使用 `-mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma`。

## 测试

所有测试只使用 `deps/` 中的工具：

- `utils::console("...", ...).wait()`：异步、带颜色和线程安全的多生产者打印；
- `aver::verify(condition, "描述")`：带源码位置的断言，失败即终止。

```powershell
ctest --test-dir build-avx2 -C Release --output-on-failure
```

测试内容：

- `matrix_tests`
  - SIMD 宽度（`double >= 4`、`float >= 8`）与 AVX2 宏；
  - 构造、工厂函数、逐元素运算、惰性表达式、广播、切片/索引；
  - 统计/轴向归约、矩阵乘法、转置、求逆、点积、稀疏矩阵；
  - NaN/Inf、随机数、FFT、NumPy 风格接口、复数；
  - `np::linalg` 的对称特征分解、逆平方根、`diag` / `outer`；
  - 多线程异步打印。
- `cmaes_tests`
  - 全部 15 个算法枚举（vanilla / active / sep / VD × CMA / IPOP / BIPOP）；
  - 参数公式、权重、协方差更新（普通/active/sep）、特征分解、采样器；
  - 全部停止条件分支、边界变换、线性缩放、梯度注入、TPA；
  - 确定性、从已有解重启、手动 `ask/tell` 循环、直接 `ESOptimizer`；
  - 球函数、椭球函数、Rosenbrock 函数收敛验证。
- `cmaes_example`：5 维球函数示例。

## 性能对比

`benchmarks/matrix_benchmark.cpp` 提供 scalar 基准 vs `np::Mat` 的逐元素加法、点积、矩阵乘法对比，并支持 AVX2 / SSE2 对照。完整数据见 [benchmarks/RESULTS.md](benchmarks/RESULTS.md)。

本机（Intel Core Ultra 7 155H，22 线程，MSVC Release，AVX2，best-of-7）代表性结果：

| 场景 | 规模 | scalar | np::Mat | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| 逐元素加法 | 8M | 8.20 ms | 2.99 ms | 2.7x |
| 点积 | 32M | 58.6 ms | 6.96 ms | 8.4x |
| 矩阵乘法 | 256² | 6.47 ms | 0.84 ms | 7.7x |
| 矩阵乘法 | 512² | 51.1 ms | 3.42 ms | 15.0x |

AVX2 相对 SSE2 在 512² 矩阵乘法上约 **2.3x**，验证了宽指令集确实带来收益；逐元素加法受内存带宽限制，两者接近。

## 非拥有视图 MatView（std::span）

`np::MatView<T>` 使用 `std::span<T>` + shape + strides，**不拥有内存、不延长生命周期、不做引用计数**。底层 `Mat` 必须由调用方保证存活；需要独立数据时用 `to_owned()`。详见 [docs/MAT_VIEW.md](docs/MAT_VIEW.md)。

```cpp
import np;
np::Mat<double> owner = {1, 2, 3, 4};
np::MatView<double> view(owner);
view[1] = 20.0; // owner[1] 同步改变
```

## NumPy 兼容层（np::compat）

**没有完全复刻 NumPy 的所有函数。** 当前已启动“数值核心兼容”分阶段实现，入口为 `include/np/compat.hpp`，详细范围与批次状态见 [docs/NUMPY_COMPAT_STATUS.md](docs/NUMPY_COMPAT_STATUS.md)，完整差距清单见 [docs/NUMPY_COVERAGE.md](docs/NUMPY_COVERAGE.md)。

- 批次 1（已完成）：一元/二元数学、比较/逻辑、NaN/Inf 谓词、复数、归约/统计，约 144 个名字；测试目标 `numpy_compat_tests`。
- 批次 2（已完成）：数组操作、切分/连接、排序/查找、对角/三角、广播/网格，约 57 个名字；测试目标 `numpy_manipulation_tests`。
- 批次 3（已完成）：`linalg` 的分解/求解/谱范数，约 26 个名字；测试目标 `numpy_linalg_tests`。
- 批次 4（已完成）：`fft`、`random`、`polynomial`，约 44 个名字；测试目标 `numpy_fft_tests`。
- 批次 5（已完成）：计数/直方图/插值、选择/压缩、索引写入、索引工具、`vectorize`/`einsum`，约 23 个名字；测试目标 `numpy_extras_tests`。
- 批次 6（已完成）：卷积/分区/集合、random 扩展分布、`poly1d`，约 42 个名字；测试目标 `numpy_extras2_tests`。
- 批次 7（已完成）：位操作/唯一值/块矩阵/`histogramdd`/`zipf`/`vonmises`/`wald`/`tensorinv`，约 21 个名字；测试目标 `numpy_extras3_tests`。
- 批次 8（已完成）：创建/转换/工厂/范围、位计数/掩码、random 补充、`polyroots`，约 30 个名字；测试目标 `numpy_extras4_tests`。
- 批次 9（已完成）：`diff`/`gradient`/`trapezoid`/`unwrap`/`*_indices_from`/`require`/`where`/`f`，约 11 个名字；测试目标 `numpy_extras5_tests`。
- 2026-11-08 增补：一般非对称 `eig`（复数结果）、多操作数 `einsum`、多轴 `tensordot`；测试目标仍为 `numpy_linalg_tests` / `numpy_extras_tests`。
- 2026-11-23 结构整理：`extras.hpp`、`extras2..6.hpp`、`random_extra.hpp`、`view_extras.hpp` 已合并为单一 `include/np/compat/extras.hpp`；批次 6–9 的测试也已合并进唯一的 `numpy_extras_tests` target。
- 仍待完成：少量顶层边界、谱/核范数、`MatView` 全函数接入、覆盖率门禁。
- 明确排除：运行时 dtype、ndarray view/strides、`ma`、I/O、datetime/string/object。

```cpp
import np;

np::Mat<double> a = { 1.0, 2.0, 3.0 };
np::Mat<double> b = np::compat::sin(a);
double total = np::compat::sum(a);
```

## 矩阵库设计

- `np::Mat<T>`：动态形状、行主序 dense 存储、稀疏 CSR 转换、切片/广播/归约。
- 公开实现实体（不再使用 `np::detail` / `np::kernel`）：
  - `np::SimdTraits<T>`：SSE2 / AVX / AVX2 / AVX-512 / NEON 的可移植向量抽象；
  - `np::MatElementwiseKernel`：逐元素与标量 SIMD 内核；
  - `np::MatExpressionKernel<T, Op>`：惰性表达式内核；
  - `np::dense_blocked_matmul` 已收口为非导出内部实现，公开入口为 `np::Mat` 的乘法；
  - `np::dot_unrolled`：多累加器 SIMD 点积；
  - `np::transpose_dense`：并行转置；
  - 运行时 cache-aware 调优。
- `np::linalg`：对称精确特征分解、对称逆平方根、`diag` / `outer` / `matvec` 等 CMA-ES 所需的小型线性代数层。

## cmaes：libcmaes 0.10 的 np::Mat 移植

目录：

```
cmaes/include/libcmaes/
  cmaes.hpp                 总入口与 cmaes() 分发
  cmaparameters.hpp         参数与公式
  cmasolutions.hpp          解容器、协方差、历史
  cmastopcriteria.hpp       全部停止条件
  eigenmvn.hpp              多元正态采样
  updates.hpp               CovarianceUpdate / ACovarianceUpdate / VDCMAUpdate
  esostrategy.hpp           eval / gradf / edm / tpa
  cmastrategy.hpp           ask / tell / stop / optimize
  restarts.hpp              IPOP / BIPOP
  esoptimizer.hpp           ESOptimizer
  genopheno.hpp             基因型/表现型变换
  scaling.hpp               linear scaling
  noboundstrategy.hpp       / pwq_bound_strategy.hpp
cmaes/src/cmaes.cpp
cmaes/tests/test_cmaes.cpp
cmaes/examples/example_sphere.cpp
```

示例：

```cpp
import np;

libcmaes::FitFunc sphere = [](const double* x, const int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += x[i] * x[i];
    return sum;
};

std::vector<double> x0 = { 4.0, -3.0, 2.0 };
libcmaes::CMAParameters<> parameters(x0, 0.5, 24, 20240917);
parameters.set_algo(aCMAES);
auto solutions = libcmaes::cmaes(sphere, parameters);
```

### 移植范围

已移植：核心 CMA-ES 全/对角/VD 更新、active 更新、IPOP/BIPOP 重启、参数、解、停止条件、边界/缩放、采样器、梯度注入、TPA、`ESOptimizer`、`cmaes()`/`surrcmaes()` 分发，以及 `errstats`、`contour`、`RankingSVM`、`RSVMSurrogateStrategy`、ACMS 代理评估流程。

对齐验证：

- 核心 2D–10D、lambda20：54 代逐位一致；
- lambda11：54 代逐位一致；
- 15/15 算法分支一致；
- `surrcmaes` 的 ACMS 评估次数与选择候选逐位一致；
- 与 `reference/cma-es` 的差分脚本位于 `tests/differential/`。

`reference/cma-es` 中不存在 `lli` 的实现或公开头文件，因此不存在该移植缺口；本仓库未引入任何 reference 之外的旁路依赖。

## TODO

未完成项、冻结项和完成标准见 [docs/TODO.md](docs/TODO.md)。

## 规则

仓库根目录 [AGENTS.md](AGENTS.md) 与 [.cursor/rules/martrix.mdc](.cursor/rules/martrix.mdc) 记录了强制约束：

1. C++23 模块（`import std;`、`export module`）+ RAII，禁止裸资源管理；
2. CMake 必须开启宽指令集，`static_assert` 不得弱化；
3. 测试只用 `utils::console` 与 `aver::verify`；
4. 新增功能必须补测试并通过 `ctest`；
5. cma-es 保持 1:1 API/公式，`reference/` 只读；
6. 公共导出的唯一依据是 `docs/MODULE_PUBLIC_API.md`，`scripts/audit_exports.ps1` 对导出实体做双向 diff，非空即失败。

## 参考

- `reference/cma-es`：libcmaes 0.10 原始源码（只读对照）。
- `reference/eigen`：原 libcmaes 的 Eigen 依赖；本移植不链接 Eigen，仅作算法对照。