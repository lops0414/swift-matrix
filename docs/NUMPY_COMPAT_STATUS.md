# NumPy 2.5.4 数值核心兼容：批次 1 状态

## 目标与边界

目标版本：**NumPy 2.5.4**（`numpy.__all__` 实测）。

| 模块 | 公开名字数 |
| --- | ---: |
| `numpy` 顶层 | 496 |
| `numpy.linalg` | 32 |
| `numpy.fft` | 18 |
| `numpy.random` | 60 |
| `numpy.polynomial` | 13 |
| `numpy.ma` | 226 |
| `numpy.testing` | 50 |

用户选择的范围：**数值核心兼容**。即顶层数值函数 + `linalg` / `fft` / `random` / `polynomial`；明确排除：

- 运行时 `dtype` 对象、casting 规则；
- `ndarray` 视图/strides/`base` 共享语义；
- `numpy.ma`、`numpy.testing`；
- `load/save/loadtxt/savetxt` 等 I/O；
- datetime/string/object/structured dtype；
- `numpy.char`、`rec`、`ctypeslib`、`f2py` 等旁路模块。

当前库的数据模型仍是 `np::Mat<T>`：编译期元素类型、行主序 dense、切片返回拷贝。完整 NumPy 语义需要重构数据模型，不在本兼容层范围内。

## 批次 1（已完成）

实现位置：`include/np/compat/math.hpp`、`include/np/compat/reductions.hpp`，总入口 `include/np/compat.hpp`。

测试：`tests/test_numpy_compat.cpp`，每个函数至少一条 `aver::verify`，并加入 `ctest`。

### 一元数学（44 + 5）

`abs`、`absolute`、`fabs`、`negative`、`positive`、`sqrt`、`cbrt`、`square`、`exp`、`exp2`、`expm1`、`log`、`log2`、`log10`、`log1p`、`sin`、`cos`、`tan`、`asin`、`arcsin`、`acos`、`arccos`、`atan`、`arctan`、`sinh`、`cosh`、`tanh`、`asinh`、`arcsinh`、`acosh`、`arccosh`、`atanh`、`arctanh`、`degrees`、`rad2deg`、`radians`、`deg2rad`、`floor`、`ceil`、`trunc`、`rint`、`fix`、`reciprocal`、`sinc`；`sign`、`logical_not`、`invert`、`bitwise_not`、`bitwise_invert`。

### 复数 / 谓词（7 + 7）

`abs(complex)`、`absolute(complex)`、`conj`、`conjugate`、`real`、`imag`、`angle`；`isfinite`、`isinf`、`isnan`、`isneginf`、`isposinf`、`signbit`、`nan_to_num`。

### 二元数学（24）

`add`、`subtract`、`multiply`、`divide`、`true_divide`、`floor_divide`、`power`、`pow`、`float_power`、`mod`、`remainder`、`fmod`、`maximum`、`minimum`、`fmax`、`fmin`、`hypot`、`atan2`、`arctan2`、`copysign`、`nextafter`、`logaddexp`、`logaddexp2`、`heaviside`。

### 整数 / 逻辑 / 比较（7 + 3 + 6 + 3 + 1）

`gcd`、`lcm`、`bitwise_and`、`bitwise_or`、`bitwise_xor`、`left_shift`、`right_shift`；`logical_and`、`logical_or`、`logical_xor`；`equal`、`not_equal`、`less`、`less_equal`、`greater`、`greater_equal`；`isclose`、`allclose`、`array_equal`；`divmod`。

### 归约 / 统计（37）

`sum`、`prod`、`cumsum`、`cumprod`、`mean`、`var`、`stddev`、`std`、`average`、`min`、`max`、`amin`、`amax`、`argmin`、`argmax`、`ptp`、`all`、`any`、`count_nonzero`、`median`、`percentile`、`quantile`、`nanmedian`、`nanpercentile`、`nanquantile`、`nansum`、`nanmean`、`nanvar`、`nanstd`、`nanmin`、`nanmax`、`nanprod`、`nanargmin`、`nanargmax`、`cov`、`corrcoef`。

**批次 1 约 144、批次 2 约 57、批次 3 约 26、批次 4 约 44、批次 5 约 23、批次 6 约 42、批次 7 约 21、批次 8 约 30、批次 9 约 11，合计约 398 个公开名字/别名。**每个名字在对应测试中都有至少一条 `aver::verify`。

## 批次 2（已完成）

实现位置：`include/np/compat/manipulation.hpp`；测试：`tests/test_numpy_manipulation.cpp`。

覆盖约 **57 个名字**：

- 形状：`reshape`、`ravel`、`transpose`、`permute_dims`、`swapaxes`、`moveaxis`、`squeeze`、`expand_dims`、`atleast_1d`、`atleast_2d`、`atleast_3d`
- 重排：`flip`、`fliplr`、`flipud`、`rot90`、`roll`、`repeat`、`tile`
- 连接：`concatenate`、`stack`、`vstack`、`hstack`、`dstack`、`column_stack`
- 切分：`split`、`array_split`、`hsplit`、`vsplit`、`dsplit`
- 编辑：`append`、`delete_`（C++ 关键字规避）、`insert`、`pad`、`trim_zeros`
- 唯一值：`unique`（values/indices/inverse/counts）
- 排序/查找：`sort`、`argsort`、`searchsorted`
- 非零：`nonzero`、`flatnonzero`、`argwhere`
- 对角/三角：`diag`、`diagflat`、`diagonal`、`eye`、`identity`、`tri`、`tril`、`triu`、`trace`、`vander`
- 广播/网格：`broadcast_shapes`、`broadcast_to`、`broadcast_arrays`、`meshgrid`、`indices`

测试目标 `numpy_manipulation_tests` 已加入 ctest。

## 批次 3（已完成）

实现位置：`include/np/compat/linalg.hpp`；测试：`tests/test_numpy_linalg.cpp`。

覆盖约 **26 个名字**：

- 乘积：`dot`、`vdot`、`inner`、`outer`、`matmul`、`kron`、`tensordot`、`multi_dot`
- 分解：`lu_decompose`（内部辅助）、`qr`、`cholesky`、`eigh`、`eigvalsh`、`eig`（当前仅对称矩阵）、`svd`、`svdvals`
- 求解：`solve`、`inv`、`det`、`slogdet`、`lstsq`、`pinv`
- 谱/范数：`matrix_rank`、`cond`、`norm`、`matrix_power`

测试目标 `numpy_linalg_tests` 已加入 ctest。

已知限制：

- `eig` 已扩展为一般实矩阵：对称走 Jacobi `eigh`，非对称走 Faddeev-LeVerrier 特征多项式 + Durand-Kerner 求根 + 反迭代特征向量；返回 `Mat<Complex>`，大矩阵数值稳定性有限。
- `tensordot` 支持 `axes=1` 和任意 `{{lhs_axes},{rhs_axes}}` 轴对。
- `norm` 矩阵的 2-范数目前按 Frobenius 处理；谱范数需 SVD 最大奇异值，尚未暴露参数。
- `lstsq` 通过 `pinv` 实现，未复刻 NumPy 的 `rcond`/多右端项全部边界行为。

## 批次 4（已完成）

实现位置：`include/np/compat/fft.hpp`、`random.hpp`、`polynomial.hpp`；测试：`tests/test_numpy_fft_random_poly.cpp`。

覆盖约 **44 个名字**：

- FFT：`fft`、`ifft`、`rfft`、`irfft`、`hfft`、`ihfft`、`fft2`、`ifft2`、`fftn`、`ifftn`、`fftshift`、`ifftshift`、`fftfreq`、`rfftfreq`
- random：`seed`、`random`、`rand`、`randn`、`standard_normal`、`randint`、`normal`、`uniform`、`choice`、`shuffle`、`permutation`、`exponential`、`gamma`、`beta`、`binomial`、`poisson`、`chisquare`、`logistic`、`lognormal`、`rayleigh`
- polynomial：`polyval`、`polyfit`、`roots`、`poly`、`polyadd`、`polysub`、`polymul`、`polydiv`、`polyder`、`polyint`

测试目标 `numpy_fft_tests` 已加入 ctest。

已知限制：

- `rfft`/`irfft` 当前按 1-D 处理；`fftn`/`ifftn` 为逐轴 O(n²) DFT，未使用基 2/混合基优化。
- random 缺少 `Generator`/`RandomState` 类、`multivariate_normal`、`dirichlet`、`weibull`、`pareto`、`zipf` 等分布。
- polynomial 缺少 `poly1d` 类、`polyvalfromroots`、`polyroots` 及多变量多项式。

## 批次 5（已完成）

实现位置：`include/np/compat/extras.hpp`；测试：`tests/test_numpy_extras.cpp`。

覆盖约 **23 个名字**：

- 计数/插值/直方图：`bincount`、`digitize`、`interp`、`histogram`、`histogram2d`
- 选择：`piecewise`、`select`、`compress`、`extract`
- 索引写入：`take`、`put`、`putmask`、`place`、`fill_diagonal`
- 索引工具：`unravel_index`、`ravel_multi_index`、`diag_indices`、`tril_indices`、`triu_indices`
- 函数式：`fromfunction`、`apply_along_axis`、`vectorize`、`einsum`（两操作数、显式输出标签）

测试目标 `numpy_extras_tests` 已加入 ctest。

## 批次 6（已完成）

实现位置：`include/np/compat/extras2.hpp`、`random_extra.hpp`，并在 `polynomial.hpp` 增加 `poly1d`；测试：`tests/test_numpy_extras2.cpp`。

覆盖约 **42 个名字**：

- 数组/序列：`partition`、`argpartition`、`choose`、`convolve`、`correlate`、`cross`、`cumulative_sum`、`cumulative_prod`、`ediff1d`、`frexp`、`ldexp`、`modf`、`resize`、`rollaxis`
- 集合/索引：`isin`、`setdiff1d`、`intersect1d`、`union1d`、`setxor1d`、`take_along_axis`、`put_along_axis`、`histogram_bin_edges`、`einsum_path`
- random 扩展：`weibull`、`pareto`、`geometric`、`gumbel`、`laplace`、`cauchy`、`standard_cauchy`、`standard_exponential`、`standard_gamma`、`standard_t`、`triangular`、`power`、`hypergeometric`、`negative_binomial`、`multinomial`、`dirichlet`、`multivariate_normal`、`Generator`、`default_rng`
- polynomial：`poly1d`、`polyvalfromroots`

测试目标 `numpy_extras2_tests` 已加入 ctest。

## 批次 7（已完成）

实现位置：`include/np/compat/extras3.hpp`、`random_extra.hpp`、`linalg.hpp` 的 `tensorinv`/`tensorsolve`；测试：`tests/test_numpy_extras3.cpp`。

覆盖约 **21 个名字**：

- 位/谱/唯一值：`packbits`、`unpackbits`、`spacing`、`sort_complex`、`unique_all`、`unique_counts`、`unique_inverse`、`unique_values`
- 组合/轴操作：`block`、`bmat`、`apply_over_axes`、`histogramdd`
- 随机扩展：`zipf`、`vonmises`、`wald`、`RandomState`、`Generator::choice/shuffle/permutation`
- 张量辅助：`tensorinv`、`tensorsolve`

测试目标 `numpy_extras3_tests` 已加入 ctest。

## 批次 8（已完成）

实现位置：`include/np/compat/extras4.hpp`、`random_extra.hpp`、`polynomial.hpp`；测试：`tests/test_numpy_extras4.cpp`。

覆盖约 **30 个名字**：

- 创建/转换：`array`、`asarray`、`asanyarray`、`ascontiguousarray`、`asfortranarray`、`copy`、`copyto`
- 工厂：`empty`、`empty_like`、`zeros`、`zeros_like`、`ones`、`ones_like`、`full`、`full_like`
- 范围：`arange`、`linspace`、`logspace`、`geomspace`
- 位/掩码：`bitwise_count`、`mask_indices`
- random：`f_distribution`、`noncentral_chisquare`、`noncentral_f`、`logseries`、`random_sample`、`ranf`、`sample`、`random_bytes`
- polynomial：`polyroots`

测试目标 `numpy_extras4_tests` 已加入 ctest。

## 批次 9（已完成）

实现位置：`include/np/compat/extras5.hpp`；测试：`tests/test_numpy_extras5.cpp`。

覆盖约 **11 个名字**：

- 差分/梯度：`diff`、`gradient`
- 积分/相位：`trapezoid`、`trapz`、`unwrap`
- 索引辅助：`diag_indices_from`、`tril_indices_from`、`triu_indices_from`
- 其他：`require`、`where`（三元/条件坐标）、`f`

测试目标 `numpy_extras5_tests` 已加入 ctest。

## 仍待完成

| 内容 | 预计名字数 |
| --- | ---: |
| 顶层：`fromiter`、`histogramdd` 3-D+、`nanmedian`/`nanpercentile` 轴版本、`unique` 轴版本、`block`/`bmat` 边界、`bytes` 别名等 | ~10 |
| `linalg`：谱/核范数；一般 `eig` 的大矩阵稳定性；多操作数 `einsum` 的收缩顺序优化 | ~4 |
| `random`：`bytes` 别名、`logseries` 边界、`Generator` 其余方法 | ~3 |
| `polynomial`：少量兼容别名 | ~1 |
| 覆盖率门禁 + API 清单冻结 | — |


## 2026-11-08 增补：一般 eig / 多操作数 einsum / 多轴 tensordot

- `eig`：新增 `GeneralEigenResult { Mat<Complex> values; Mat<Complex> vectors; }`。对称矩阵走 `eigh`；非对称矩阵用 Faddeev-LeVerrier 特征多项式 + Durand-Kerner 求根 + 反迭代特征向量。新增 `eigvals`。测试覆盖 2×2 旋转矩阵（±i）和 3×3 上三角矩阵。
- `einsum`：新增 `std::vector<Mat<T>>` 重载与 3+ 操作数可变参数重载；支持 `"ij,jk,kl->il"`、`"ij->ji"`、`"ii->i"`、`"i,i->"` 和隐式输出。映射到 `include/np/compat/einsum.hpp`，原两操作数实现已删除，避免重复定义。
- `tensordot`：新增 `std::pair<std::vector<int>,std::vector<int>>` 轴对重载；按自由轴/收缩轴重排、reshape 成矩阵、matmul、再 reshape 回自由轴形状。测试覆盖 3-D × 2-D 收缩。
- `MatView` 已补 `std::span` 非拥有视图和连续 `sum/mean/dot` SIMD+并行内核；`math.hpp` 已改为无宏 `DenseArray` 模板，同时接受 `Mat` 与 `MatView`；`view_manipulation.hpp`、`view_linalg.hpp`、`view_fft_poly.hpp`、`view_extras.hpp` 已提供结构/线代/FFT/多项式/extras view 入口（返回 `Mat` 时按值物化）；无数组输入的函数（工厂/随机输出等）不需要 view 入口。

## 当前验证

```powershell
cmake -S . -B build-avx2 -G "Visual Studio 18 2026" -A x64 -DNP_SIMD_ARCH=avx2
cmake --build build-avx2 --config Release
ctest --test-dir build-avx2 -C Release --output-on-failure
```

结果：`matrix_tests`、`cmaes_tests`、`numpy_compat_tests`、`numpy_manipulation_tests`、`numpy_linalg_tests`、`numpy_fft_tests`、`numpy_extras_tests`、`numpy_extras2_tests`、`numpy_extras3_tests`、`numpy_extras4_tests`、`numpy_extras5_tests`、`numpy_extras6_tests`、`view_manipulation_tests`、`view_linalg_tests`、`view_fft_poly_tests`、`view_extras_tests`、`mat_view_tests`、`cmaes_example` 全部通过（18/18）。

> 注意：这不是“完整 NumPy”。当前约 398 个名字/别名有实现与 `aver::verify` 测试；剩余项见上表。运行时 dtype、ndarray view/strides、ma、IO、datetime/string/object 仍明确排除。