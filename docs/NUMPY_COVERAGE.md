# NumPy 覆盖情况

## 结论

**没有完全复刻 Python NumPy 的所有函数。** 本文件描述整体差距；其中批次 1 的 144 个数值核心函数已经在 `np::compat` 中实现并有 `aver::verify` 测试，详见 [NUMPY_COMPAT_STATUS.md](NUMPY_COMPAT_STATUS.md)。 `swift-matrix` 是一个 NumPy 风格的核心矩阵子集，目标是服务本项目的矩阵运算与 CMA-ES 移植，而不是提供完整的 NumPy 兼容层。

NumPy 的公开 API 包含顶层函数、`numpy.linalg`、`numpy.random`、`numpy.fft`、`numpy.polynomial`、`numpy.ma`、`numpy.testing` 等子模块，公开函数有数百个；本项目的 `np::Mat<T>` 只有其中核心的一小部分，并且接口形态也不同（成员函数/模板类型，而非 Python 的 `np.xxx` 自由函数与 `ndarray` 对象）。

## 已覆盖（有测试）

| 类别 | 已有接口 | 测试位置 |
| --- | --- | --- |
| 创建 | 初始化列表、`std::array`/`std::vector` 形状、`zeros`、`ones`、`full`、`eye`、`arange`、`linspace`、`rand`、`randn`、`randint`、`uninitialized` | `matrix.cpp` |
| 形状/布局 | `ndim`、`size`、`shape`、`reshape`、`flatten`、`ravel`、`transpose` | `matrix.cpp` |
| 逐元素运算 | `+ - * /`、标量左右运算、原地 `+= -= *= /=`、惰性表达式 | `matrix.cpp` |
| 数学函数 | `abs`、`square`、`sqrt`、`exp`、`log`、`sin`、`cos`、`tan`、`power`、`clip` | `matrix.cpp` |
| 统计/归约 | `sum`、`mean`、`var`、`std`、`max`、`min`、`argmax`、`argmin`、`all`、`any`（含部分 axis 版本） | `matrix.cpp` |
| 索引/选择 | 切片、负步长、整数索引、`ellipsis`、`new_axis`、`take`、`gather`、`boolean_mask`、`where`（条件/坐标） | `matrix.cpp` |
| 组合 | `concatenate`、`vstack`、`hstack` | `matrix.cpp` |
| 线性代数 | `matmul`、`matmul_into`、`prepare_matmul_rhs`、`dot`、`inv`、`fft`、`ifft` | `matrix.cpp` |
| 稀疏 | `to_sparse`、`to_dense`、`CSRMatrix`、`csr_matmul` | `matrix.cpp` |
| 缺失值 | `isnan`、`isinf`、`fillna`、`fillna_mean` | `matrix.cpp` |
| 类型转换 | `astype<T>`（基础算术/`bool`/`Complex`） | `matrix.cpp` |
| 新增小线性代数 | `symmetric_eigen`、`inverse_sqrt_symmetric`、`sqrt_symmetric`、`diag_mat`、`diagonal_of`、`outer`、`matvec`、`identity`、`constant_vec` | `matrix.cpp`、`cmaes/tests/test_cmaes.cpp` |
| 复数 | `np::Complex` 基本算术、共轭、模、`fft/ifft` | `matrix.cpp` |

## 未覆盖（与 NumPy 的差距）

### `numpy.linalg`

未提供：`solve`、`lstsq`、`eig`、`eigh`（仅有内部 Jacobi 对称特征分解）、`svd`、`qr`、`cholesky`（仅内部采样用）、`det`、`slogdet`、`matrix_rank`、`norm`、`cond`、`pinv`、`trace`、`kron`、`tensordot`、`einsum`、`matrix_power`、`tensorinv`、`tensorsolve`。

### 数组操作

未提供：`split`/`array_split`/`hsplit`/`vsplit`、`repeat`、`tile`、`roll`、`flip`/`flipud`/`fliplr`、`rot90`、`swapaxes`、`moveaxis`、`squeeze`、`expand_dims`、`atleast_1d/2d/3d`、`pad`、`delete`、`insert`、`append`、`unique`、`sort`、`argsort`、`partition`、`searchsorted`、`nonzero`、`flatnonzero`、`select`、`compress`、`put`、`putmask`、`resize`、`trim_zeros`。

### 数学/统计

未提供：`prod`、`cumsum`、`cumprod`、`nansum`/`nanmean`/`nanstd`/`nanvar`、`median`、`percentile`、`quantile`、`average`、`cov`、`corrcoef`、`histogram`、`histogram2d`、`bincount`、`digitize`、`diff`、`gradient`、`trapz`、`unwrap`、`sinc`、`i0`、`erf`、`gamma`、`log2`/`log10`/`log1p`、`expm1`、`arcsin`/`arccos`/`arctan`/`arctan2`、`sinh`/`cosh`/`tanh`、`floor`/`ceil`/`trunc`/`round`/`fix`、`sign`、`mod`/`remainder`/`divmod`、`maximum`/`minimum`/`fmax`/`fmin`、`isclose`/`allclose`/`array_equal`。

### 随机

`random` 只有均匀 `rand`、正态 `randn`、整数 `randint`。未提供：`seed`/`RandomState`/`Generator`、`choice`、`shuffle`/`permutation`、`beta`/`binomial`/`gamma`/`poisson`/`exponential`/`uniform`（具名分布）等。

### FFT

只有一维复数 `fft`/`ifft`。未提供：`rfft`/`irfft`、`fft2`/`ifft2`、`fftn`/`ifftn`、`fftfreq`/`rfftfreq`、`hfft`/`ihfft`。

### I/O 与高级类型

未提供：`load`/`save`/`savez`/`loadtxt`/`savetxt`/`genfromtxt`/`fromfile`/`tofile`/`frombuffer`/`memmap`；结构化 dtype、字符串/日期时间/对象数组、masked array、record array、`np.matrix`、子类化、`__array_ufunc__` 协议。

### 语义差异

- **拷贝语义**：`np::Mat` 的切片/索引返回新矩阵（深拷贝），不是 NumPy 的 strided view；没有 `base`/view 共享内存语义。
- **布局**：行主序 dense；没有可配置的 `order='F'/'C'`、任意 strides、负 strides。
- **dtype**：类型由模板 `T` 在编译期决定；不是 NumPy 的运行时 dtype 系统，也没有完整的 `dtype`/casting 规则。
- **API 形态**：`np::Mat` 成员函数 + `np::` 命名空间，不是 Python 的 `np.ndarray` 方法/`np.xxx` 自由函数；没有 `axis=None` 的完整组合、负 axis、`keepdims`、`out=`、`where=` 等参数。
- **广播**：支持常见尾部维度广播，但不是 NumPy 广播规则的全集/全部错误检查。
- **性能库**：没有 BLAS/LAPACK 后端；矩阵乘法是自带的分块 + SIMD + `std::async` 实现。

## 项目实际需要

CMA-ES 移植只依赖：`np::Mat` 的创建/逐元素/`matmul`/`dot`/转置/切片，以及 `np::linalg` 的对称特征分解、逆平方根、`diag`/`outer`/`matvec`。这些都有测试覆盖；NumPy 的其余 API 不在当前移植范围内。

如果后续需要某个 NumPy 函数，请按 `AGENTS.md` 规则在 `np::` 或 `np::linalg` 中新增，并补 `utils::console` + `aver::verify` 测试。