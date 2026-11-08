# np::Mat 加速性能对比

## 测试环境

| 项 | 值 |
| --- | --- |
| CPU | Intel Core Ultra 7 155H（16 核 / 22 逻辑线程，混合 P/E 核） |
| 内存 | 32 GB |
| 系统 | Windows 11 x64 |
| 编译器 | MSVC 19.51.36260（VS 2026） |
| 构建 | Release，`/O2` + `/arch:AVX2` |
| SIMD | AVX2 + FMA，`double` 4 lane，`float` 8 lane |
| 线程 | `np::Mat` 运行时线程池/`std::async`，最多 22 线程 |
| 计时 | `std::chrono::steady_clock`，预热后取 7 次中的最好值 |
| 基准程序 | `benchmarks/matrix_benchmark.cpp` → `matrix_benchmark.exe` |

> 说明：CPU 为混合架构，Windows 调度与频率调节会带来波动；`matmul 512`、`dot 1M` 等小样本尤其明显。表中数据为一次代表性运行，另附稳定性范围。

## 1. 逐元素加法（scalar vs np::Mat）

`np::Mat` 走 `simd_traits` + `parallel_for_chunks`；scalar 基准关闭自动向量化。

| 规模 | scalar (ms) | np::Mat (ms) | 加速比 |
| --- | ---: | ---: | ---: |
| 200,000（SIMD 单线程，低于并行阈值） | 0.121 | 0.132 | 0.92x |
| 1,000,000（SIMD + 并行） | 0.698 | 0.262 | 2.66x |
| 8,000,000 | 8.197 | 2.987 | 2.74x |
| 32,000,000 | 35.401 | 13.255 | 2.67x |

结论：逐元素加法是**内存带宽瓶颈**，小规模（< 256K）几乎无收益；大规模主要收益来自多线程并行，稳定在 **2.5–2.8x**。

## 2. 点积（scalar vs np::Mat）

`np::Mat::dot` 走 `dot_unrolled`（4 路累加 + SIMD）+ `parallel_reduce_chunks`。

| 规模 | scalar (ms) | np::Mat (ms) | 加速比 |
| --- | ---: | ---: | ---: |
| 200,000（SIMD 单线程） | 0.353 | 0.040 | 8.75x |
| 1,000,000 | 1.887 | 0.199 | 9.50x |
| 8,000,000 | 15.025 | 1.683 | 8.93x |
| 32,000,000 | 58.629 | 6.955 | 8.43x |

结论：点积是计算密集型，SIMD 本身贡献明显；大规模稳定在 **8–9.5x**。1M 规模因计时粒度和调度，不同运行在 9–16x 之间波动。

## 3. 矩阵乘法（scalar vs np::Mat）

`np::Mat` 走分块 `dense_blocked_matmul` + 转置 RHS + `std::async` 并行；scalar 为 i-k-j 顺序、关闭自动向量化。

| 规模 | scalar (ms) | np::Mat (ms) | 加速比 |
| --- | ---: | ---: | ---: |
| 64×64（单线程分块） | 0.094 | 0.024 | 3.95x |
| 128×128（分块 + 并行） | 0.743 | 0.173 | 4.30x |
| 256×256 | 6.471 | 0.838 | 7.72x |
| 512×512 | 51.141 | 3.418 | 14.96x |

结论：矩阵乘法收益最大，512×512 达到 **约 15x**；规模越大，分块 + 多线程 + SIMD 的组合收益越明显。

## 4. AVX2 vs SSE2（宽指令集收益）

同一台机器、同一基准程序，用 `NP_SIMD_ARCH=sse2`（`double` 2 lane，无 FMA）对比 `avx2`（4 lane + FMA）：

| 规模 | SSE2 np::Mat (ms) | AVX2 np::Mat (ms) | AVX2 相对 SSE2 |
| --- | ---: | ---: | ---: |
| 64×64 matmul | 0.059 | 0.024 | 2.46x |
| 128×128 matmul | 0.265 | 0.173 | 1.53x |
| 256×256 matmul | 1.153 | 0.838 | 1.38x |
| 512×512 matmul | 8.012 | 3.418 | 2.34x |
| 8M dot | 2.130 | 1.683 | 1.27x |
| 32M add | 13.155 | 13.255 | ≈1.0x（带宽瓶颈） |

结论：AVX2 对矩阵乘法收益明显（1.4–2.5x），对纯粹的内存带宽型逐元素加法几乎没有额外收益；这正是 `CMakeLists.txt` 默认开启 AVX2 并加 `static_assert` 的原因。

## 5. 复现

```powershell
cmake -S . -B build-avx2 -G "Visual Studio 18 2026" -A x64 -DNP_SIMD_ARCH=avx2
cmake --build build-avx2 --config Release --target matrix_benchmark
.\build-avx2\Release\matrix_benchmark.exe
```

SSE2 对照：

```powershell
cmake -S . -B build-sse2-bench -G "Visual Studio 18 2026" -A x64 `
  -DNP_SIMD_ARCH=sse2 -DNP_REQUIRE_WIDE_SIMD=OFF -DNP_BUILD_TESTS=OFF -DNP_BUILD_EXAMPLES=OFF
cmake --build build-sse2-bench --config Release --target matrix_benchmark
.\build-sse2-bench\Release\matrix_benchmark.exe
```

基准程序使用 `utils::console` 输出、`aver::verify` 校验 SIMD 结果与 scalar 结果一致，不会把错误结果计入性能。

## 6. 解读

- 逐元素加法：瓶颈在内存带宽，SIMD 收益有限；多线程在大规模下有 2.5–2.8x。
- 点积：SIMD + 多线程 8–9.5x，是最能体现向量化的场景之一。
- 矩阵乘法：分块 + 转置 + SIMD + 多线程，512×512 约 15x；AVX2 比 SSE2 快 1.4–2.5x。
- 小规模（< 并行阈值 262144）只走 SIMD 单线程，收益取决于计算/内存比；逐元素加法可能持平甚至略慢。
- 实际工程中建议：大矩阵乘法/点积用 `np::Mat`；纯逐元素小数组不要期望 SIMD 有数量级提升。