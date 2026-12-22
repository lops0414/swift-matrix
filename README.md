# swift-matrix

`swift-matrix` 是一个 C++23 模块化科学计算库：以 `np::Mat<T>` 与 `np::MatView<T>` 提供 NumPy 风格的矩阵/张量 API，内置基于 C++26 `std::execution`（P2300）思想设计的 **PIMPL 异构执行后端**（CPU AVX2+FMA GotoBLAS 微内核 + **Intel NPU Level Zero 硬件加速与无 NPU 自动回退** + GPU 调度器占位）。

本仓库同时包含 `cmaes/`：以 `reference/cma-es`（libcmaes 0.10）为蓝本的 1:1 C++ 移植，底层完全基于 `np::Mat`，不依赖 Eigen，也不依赖 libsvm。

## 目录结构（每目录 ≤ 6 文件）

```text
include/np/
  np.cmake                     外部消费单一 CMake 入口（include/np 根目录仅保留此文件）
  core/
    np.hpp                     单一 C++23 模块接口（export module np;）
    execution.hpp              C++26 P2300 Senders/Receivers/Schedulers 与 PIMPL 后端声明
    execution_backend.cpp      PIMPL 模块实现单元（Intel NPU Level Zero / VCL / 自动回退）
    matrix.hpp                 np::Mat<T>、np::MatView<T>、SIMD 与表达式内核
    linalg.hpp                 对称特征分解（精确 Householder/QR 与 Jacobi）、逆平方根等
    compat.hpp                 np::compat 汇总入口
  compat/
    math.hpp                   一元/二元数学、比较、位运算、归约与统计
    manipulation.hpp           形状变换、拼接切分、排序索引、einsum、广播
    linalg.hpp                 QR / SVD / Cholesky / LU / eig / pinv / solve / norm
    spectral_random.hpp        FFT、多项式（poly1d / roots）与随机分布

cmaes/include/libcmaes/
  cmaes.hpp                    顶层入口、算法枚举、CMARunner、cmaes() / surrcmaes()
  types.hpp                    OPTI_*、dVec/dMat、Candidate、边界/缩放、GenoPheno
  state.hpp                    Parameters、CMAParameters、EigenMultivariateNormal、CMASolutions、CMAStopCriteria
  strategy.hpp                 CovarianceUpdate / ACovarianceUpdate / VDCMAUpdate、CMAStrategy、IPOP/BIPOP、ESOptimizer
  surrogates.hpp               errstats、pli、contour、SurrogateStrategy、RankingSVM、RSVMSurrogateStrategy
```

## 构建：必须开启宽指令集

矩阵后端通过 `__AVX2__` / `__AVX512F__` 等编译期宏选择 `np::SimdTraits`。**CMake 默认显式开启 AVX2；如果关闭，`static_assert` 会直接拒绝编译**，避免“看似构建成功、实际没有加速”。

```powershell
cmake -S . -B build-avx2 -G "Visual Studio 18 2026" -A x64 -DNP_SIMD_ARCH=avx2
cmake --build build-avx2 --config Release -- /m
```

外部项目接入（单一入口）：

```cmake
include("<path>/include/np/np.cmake")
target_link_libraries(your_app PRIVATE swift_matrix_modules) # import np;
```

可用参数：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `NP_SIMD_ARCH` | `avx2` | `avx512` / `avx2` / `sse2` / `native` / `off` |
| `NP_REQUIRE_WIDE_SIMD` | `ON` | 要求 `SimdTraits<double>::vec_size >= 4`，否则编译失败 |
| `NP_BUILD_TESTS` | `ON` | 构建全部测试目标 |
| `NP_BUILD_EXAMPLES` | `ON` | 构建示例 |
| `NP_BUILD_BENCHMARKS` | `ON` | 构建 `matrix_benchmark` 与 `mat_view_benchmark` |

GCC / Clang 下对应 `-mavx2 -mfma`；AVX-512 使用 `-mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma`。

## 异构执行后端（`np::execution`，C++26 P2300 + PIMPL）

`np::execution` 提供完整的 Senders / Receivers / Schedulers 抽象，后端运行期实现通过 **PIMPL**（`std::unique_ptr<impl>`，实现隔离在 [execution_backend.cpp](include/np/core/execution_backend.cpp)）完全隐藏 Win32 / Level Zero ABI：

- **CPU 后端（`cpu_context` / `cpu_scheduler`）**：持久化 `std::jthread` 线程池 + GotoBLAS 三级分块 AVX2+FMA 寄存器微内核（FP64 `6×8`、FP32 `6×16`）。
- **Intel NPU 后端（`npu_context` / `npu_scheduler`）**：零外部 SDK 依赖，动态加载 `ze_loader.dll`，通过 Level Zero `zeInitDrivers(NPU)` + `ZE_extension_graph` 驱动内 VCL 编译器执行 FP32/FP16 MatMul 与 FP32 Elementwise，内置计算图与零拷贝主机内存缓存。
- **自动探测与无 NPU 回退（`backend_context` / `backend_scheduler`）**：默认优先使用 Intel NPU；若运行环境无 Intel NPU 或算子不支持，自动无缝回退至 CPU AVX2+FMA（也可设 `allow_cpu_fallback = false` 严格报错）。
- **GPU 后端占位（`gpu_context` / `gpu_scheduler`）**：满足同一 `scheduler` 概念，便于后续挂载 CUDA / Vulkan / SYCL。

```cpp
import np;
namespace ex = np::execution;

// 1. P2300 管道
auto val = ex::sync_wait(ex::just(6, 7) | ex::then([](int a, int b) { return a * b; }));

// 2. 自动后端（检测到 Intel NPU 走 NPU FP16，否则无缝回退 CPU AVX2+FMA）
ex::backend_context ctx(ex::backend_kind::npu, ex::npu_precision::fp16, true);
np::Mat<float> C = A.matmul(ctx.get_scheduler(), B);
```

## 性能实测（CPU AVX2+FMA & Intel NPU）

运行 `.\build-avx2\Release\matrix_benchmark.exe`（本机：Intel Core Ultra 7 155H / 22 线程 + **Intel(R) AI Boost NPU**，MSVC Release AVX2）：

| 基准项 | 规模 | 标量基线 (ms) | 加速后 (ms) | 加速比 | 吞吐 (GFLOPS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逐元素加法（AVX2 + 线程池） | 32M | 31.591 | 12.511 | 2.53x | 2.6 |
| 点积（AVX2 + 线程池） | 32M | 60.395 | 6.929 | 8.72x | 9.2 |
| CPU FP64 GEMM（AVX2+FMA `6×8`） | 512² | 37.065 | 1.564 | **23.70x** | 171.7 |
| CPU FP64 GEMM（AVX2+FMA `6×8`） | 1024² | 306.481 | 8.770 | **34.95x** | 244.9 |
| CPU FP32 GEMM（AVX2+FMA `6×16`） | 512² | 36.465 | 0.802 | **45.45x** | 334.5 |
| CPU FP32 GEMM（AVX2+FMA `6×16`） | 1024² | 299.315 | 4.275 | **70.02x** | 502.4 |
| **Intel NPU FP32 GEMM（pinned）** | 1024² | 298.413 | 4.115 | **72.52x** | 521.9 |
| **Intel NPU FP16 GEMM（pinned）** | 512² | 37.554 | 0.487 | **77.07x** | 550.9 |
| **Intel NPU FP16 GEMM（pinned）** | 1024² | 298.413 | 1.634 | **182.66x** | **1314.5 (1.31 TFLOPS)** |

## 测试与导出审计

所有测试仅使用 `deps/` 中的 `utils::console(...).wait()` 与 `aver::verify(...)`：

```powershell
ctest --test-dir build-avx2 -C Release --output-on-failure
powershell -ExecutionPolicy Bypass -File scripts\audit_exports.ps1
```

当前共 **15 个 `ctest` 目标**（全部通过）：
- `module_smoke_tests`、`matrix_tests`、`mat_view_tests`
- `execution_npu_tests`（P2300 管道、CPU 非对齐 GEMM、本机 Intel NPU 真机 MatMul/Elementwise、PIMPL 自动回退与核心 Bug 回归）
- `numpy_compat_tests`、`numpy_manipulation_tests`、`numpy_linalg_tests`、`numpy_fft_tests`、`numpy_extras_tests`
- `view_manipulation_tests`、`view_linalg_tests`、`view_fft_poly_tests`、`view_extras_tests`
- `cmaes_tests`、`cmaes_example`

导出审计 `scripts/audit_exports.ps1` 对 [docs/MODULE_PUBLIC_API.md](docs/MODULE_PUBLIC_API.md) 执行双向严格校验（当前 `179 == 179`，0 EXTRA / 0 MISSING）。

## 非拥有视图 `MatView`（`std::span`）

`np::MatView<T>` 使用 `std::span<T>` + shape + strides，**不拥有内存、不延长生命周期、不做引用计数**。底层 `Mat` 必须由调用方保证存活；需要独立数据时调用 `to_owned()`。详见 [docs/MAT_VIEW.md](docs/MAT_VIEW.md)。

```cpp
import np;
np::Mat<double> owner = {1, 2, 3, 4};
np::MatView<double> view(owner);
view[1] = 20.0; // owner[1] 同步改变
```

## NumPy 兼容层（`np::compat`）

覆盖一元/二元数学、比较/逻辑/位运算、归约/统计、数组操作、线性代数（QR/SVD/Cholesky/LU/eig/pinv/solve/norm）、FFT、多项式（`poly1d`/`roots`）、随机分布、`einsum`/`tensordot` 及 `MatView` 适配，已统一收敛为 `include/np/compat/` 下的 4 个头文件。详细覆盖状态见 [docs/NUMPY_COMPAT_STATUS.md](docs/NUMPY_COMPAT_STATUS.md) 与 [docs/NUMPY_COVERAGE.md](docs/NUMPY_COVERAGE.md)。

## `cmaes`：libcmaes 0.10 的 `np::Mat` 1:1 移植

支持全部 15 个算法分支（vanilla / active / sep / VD × CMA / IPOP / BIPOP）、边界变换（`pwqBoundStrategy`）、线性缩放（`linScalingStrategy`）、梯度注入、TPA、全部停止条件、`errstats` / `pli` / `contour`、`RankingSVM` / `RSVMSurrogateStrategy` 与 `surrcmaes()`。

```cpp
import np;

libcmaes::FitFunc sphere = [](const double* x, const int& n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += x[i] * x[i];
    return sum;
};

std::vector<double> x0 = { 4.0, -3.0, 2.0 };
libcmaes::CMAParameters<> parameters(x0, 0.5, 24, 20240917);
parameters.set_algo(aCMAES);
auto solutions = libcmaes::cmaes(sphere, parameters);
```

与 `reference/cma-es` 的差分脚本位于 `tests/differential/`（`sepCMAES` / `sepaCMAES` 达到 0-ULP 逐位一致，`VD_CMAES` 目标值与步长 0-ULP 一致，全协方差分支 RNG 流与前 14–16 位有效数字完全一致）。

## 规则与参考

- 仓库根目录 [AGENTS.md](AGENTS.md) 记录了 C++23 模块、RAII、宽指令集强制断言、测试规范与 CMA-ES 对齐纪律。
- `reference/cma-es`：libcmaes 0.10 原始源码（只读对照）；`reference/eigen`：算法对照（本库不链接 Eigen）。
