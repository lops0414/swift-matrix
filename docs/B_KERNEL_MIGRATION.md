# B 方案：kernel 迁移清单

目标：`np::Mat` / `np::linalg` / `libcmaes` 的导出模板不再引用公开 `np::kernel` 中的自由函数；这些依赖必须成为导出类型的成员，或成为明确的公开非 detail 类型。

## 当前状态

- 模块、三目录消费者、`ctest 19/19` 已通过。
- 内部 kernel 仍在 `np::kernel` / `libcmaes::kernel`。
- `Mat<T>` 的模板体依赖以下链路。

## 迁移顺序

### 1. 基础类型/常量

- [ ] `SimdTraits<T>`（原 `kernel::simd_traits<T>`，含 float/double 特化）
- [ ] `MatmulTuning`、`TransposeTuning`、`DotTuning`
- [ ] `HardwareInfo`、`PreparedMatmulRhs`、`MatmulWorkspace<T>`
- [ ] `NoInitAllocator<T>`、`Slice`、`IndexSpec`
- [ ] `abs_value`、`conj_value`、三角函数/指数/对数 helper
- [ ] `worker_count`、`thread_local_dense_buffer`

这些应成为 `Mat` 的公开/私有嵌套类型，或独立公开 `struct MatKernelTypes`。

### 2. Mat 内存/表达式内核

- [ ] `dense_add`、`dense_sub`、`dense_mul`、`dense_div`
- [ ] `dense_expr_kernel<T, Op>`
- [ ] `broadcast_offset`、`compute_strides`
- [ ] `transpose_dense`、`transpose_dense_into`
- [ ] `dot_unrolled`

这些被 `Mat` 的 operator/expr 模板直接引用。

### 3. Strassen / blocked matmul

- [ ] `dense_leaf_matmul_square`
- [ ] `dense_strassen_square_recursive`
- [ ] `dense_strassen_square_padded`
- [ ] `dense_blocked_matmul`
- [ ] `dense_matmul_dispatch`

依赖顺序：leaf -> recursive -> padded -> blocked -> dispatch。

### 4. 稀疏/索引

- [ ] `csr_matmul`、`CSRMatrix` 相关 helper
- [ ] `IndexSpec` 构造/解析 helper

### 5. linalg

- [ ] `SymmetricEigen` 的 Jacobi 内部循环
- [ ] `inverse_sqrt_symmetric` / `sqrt_symmetric` 的 kernel

### 6. libcmaes

- [ ] `libcmaes::kernel::run_strategy`
- [ ] `CMAStrategy` / `IPOPCMAStrategy` / `BIPOPCMAStrategy` 的采样/更新依赖
- [ ] `errstats` 的 linesearch kernel

## 迁移规则

1. 每次只搬一个依赖簇，保持 `ctest` 绿。
2. 搬完后从 `np::kernel`/`libcmaes::kernel` 删除同名实体，确保消费者不再能通过 kernel 命名空间绕过。
3. 每个新成员/类型必须有 `aver::verify` 测试。
4. 三目录消费者每轮至少跑一次 `import np;`。
5. 全部搬完后删除 `np::kernel`/`libcmaes::kernel` 的导出，改为 `module :private` 内部实现或彻底移除。

## 完成判据

- `rg "np::kernel|libcmaes::kernel"` 在导出模板体内为零；
- 消费者不依赖任何 `kernel` 命名空间；
- `ctest` 19/19；
- 三目录消费者 exit 0；
- `np.cmake` 仍是唯一 CMake 入口。

'## 当前结构（已核实）

`matrix.hpp` 的 kernel 结构不是嵌套：

- 149：第一个 `kernel` 块，正常关闭
- 665：仅 `worker_count` 的小 `kernel` 块，675 关闭
- 656–950：`export { SimdTraits ... }`，不在 kernel 内
- 950–1769：一个大 `kernel` 块，承载 dense/expr/RNG
- 1769 之后：`export using kernel::...` 公开别名

### 下一步顺序

'### 下一步顺序

1. 扁平化 matrix.hpp 的 kernel 命名空间边界；
2. 迁移 `AddOp/SubOp/MulOp/DivOp`、`dense_expr_kernel`；
3. 迁移 `broadcast_offset/compute_strides`；
4. 迁移 `transpose_*`、`dot_*`；
5. 迁移 Strassen/blocked matmul 整链；
6. linalg、libcmaes 最后。
## 2026-11-21 完成

- `np::kernel` / `libcmaes::kernel` / `detail` 已全部移除。
- 表达式类、MatExpressionKernel、MatElementwiseKernel、并行/广播/转置/dot/Strassen/blocked matmul 均为公开 `np` 实体。
- libcmaes 的 `run_strategy` 已提升为公开 `libcmaes::CMARunner`。
- 三目录消费者 exit 0，`ctest 19/19`。
## 最终完成

- `modules/`、`.cppm`、`NP_MODULE_PARTITION`、`export { #include ... }` 均不存在。
- `np::kernel` / `libcmaes::kernel` / `detail` 命名空间已全部消除。
- 表达式类、MatExpressionKernel、MatElementwiseKernel、并行/广播/转置/dot/Strassen/blocked matmul 均为公开 `np` 实体。
- `libcmaes::CMARunner` 取代 `libcmaes::kernel::run_strategy`。
- cmaes 公开头与 API 补齐，代理模型使用自有 RBF 核岭回归，不引入 libsvm/SVM。
- `include/np/np.cmake` 单入口；上一级、下一级、平级消费者 exit 0。
- `ctest` 19/19。