# 公共 API 清单（严格 B）

本清单是模块导出的唯一依据。导出审计脚本 `scripts/audit_exports.ps1` 会对比
`scripts/extract_exports.ps1` 提取的导出实体与本清单；EXTRA（导出但未登记）或
MISSING（登记但未导出）任意一项非空都会失败。

实体按最外层命名空间登记。`np::types` / `np::config` 等实现细节命名空间通过
`export using` 平坦化到 `np`，因此只登记对导入方可见的 `np::` 名字。

## 核心类型

- `np::Mat`
- `np::MatView`
- `np::CSRMatrix`
- `np::SymmetricEigen`
- `np::SelfAdjointEigenResult`
- `np::SimdTraits`
- `np::RNG`
- `np::MatElementwiseKernel`
- `np::MatExpressionKernel`
- `np::NoInitAllocator`
- `np::Slice`
- `np::IndexSpec`
- `np::ExprStorage`

## 表达式类型

- `np::BinaryExpr`
- `np::ScalarExpr`
- `np::LeftScalarExpr`
- `np::BoolBinaryExpr`
- `np::BoolScalarExpr`
- `np::BoolLeftScalarExpr`
- `np::BoolUnaryExpr`

## 表达式 tag

- `np::AddOp`
- `np::SubOp`
- `np::MulOp`
- `np::DivOp`
- `np::CompareKind`
- `np::CompareOp`
- `np::LogicalAndOp`
- `np::LogicalOrOp`
- `np::LogicalXorOp`
- `np::LogicalNotOp`

## 配置 / 调优

- `np::MatmulTuning`
- `np::TransposeTuning`
- `np::DotTuning`
- `np::HardwareInfo`
- `np::PreparedMatmulRhs`
- `np::MatmulWorkspace`
- `np::bandwidth_threads`
- `np::reduction_threads`
- `np::dot_threads`
- `np::matmul_threads`
- `np::simd_width_double`
- `np::simd_width_float`

## 数学 / 工具函数

- `np::abs_value`
- `np::conj_value`
- `np::sin_value`
- `np::cos_value`
- `np::tan_value`
- `np::exp_value`
- `np::log_value`
- `np::sqrt_value`
- `np::pow_value`
- `np::real_component`
- `np::is_mat` / `np::is_mat_v`
- `np::is_initializer_list`
- `np::_isnan` / `np::_isinf` / `np::is_overflow`
- `np::ShapeContainer`
- `np::LazyArrayExpr`
- `np::make_expr_storage`
- `np::access_expr_storage`
- `np::broadcast_shape`
- `np::broadcast_offset`
- `np::compute_strides`
- `np::unravel_index`
- `np::ravel_index`
- `np::transpose_dense`
- `np::transpose_dense_into`
- `np::dot_unrolled`
- `np::parallel_for_chunks`
- `np::parallel_reduce_chunks`
- `np::worker_count`
- `np::csr_matmul`

## 特征分解

- `np::eigen_selfadjoint_exact`
- `np::symmetric_eigen`
- `np::inverse_sqrt_symmetric`
- `np::sqrt_symmetric`
- `np::diag_mat`
- `np::outer`
- `np::identity`
- `np::zero_vec`
- `np::zero_mat`

## 核心别名与工具

- `np::Matrix`
- `np::Vec`
- `np::Complex`
- `np::PrecisionMode`
- `np::NumericType`
- `np::constant_vec`
- `np::constant_mat`
- `np::diagonal_of`
- `np::matvec`
- `np::ellipsis`
- `np::new_axis`
- `np::none`
- `np::cmaes_module_version`
- `np::compat_module_version`

## 异构执行后端（C++26 std::execution）

- `np::execution`（公开命名空间，整命名空间导出，包含 P2300 `scheduler`/`sender`/`receiver`/`operation_state`、`cpu_context`/`cpu_scheduler`、`npu_context`/`npu_scheduler`（Intel NPU Level Zero）、`gpu_context`/`gpu_scheduler`（占位）、`schedule`/`just`/`then`/`bulk`/`starts_on`/`on`/`sync_wait`/`matmul_sender`/`elementwise_sender`）

## NumPy 兼容层

- `np::compat`（公开命名空间，整命名空间导出）
- 子模块：`math`、`manipulation`、`linalg`、`spectral_random`

## CMA-ES 策略与求解器

- `libcmaes::CMAParameters`
- `libcmaes::CMASolutions`
- `libcmaes::CMAStopCriteria`
- `libcmaes::StopCriteria`
- `libcmaes::CMAStopCritType`
- `libcmaes::CMAStrategy`
- `libcmaes::IPOPCMAStrategy`
- `libcmaes::BIPOPCMAStrategy`
- `libcmaes::CovarianceUpdate`
- `libcmaes::ACovarianceUpdate`
- `libcmaes::VDCMAUpdate`
- `libcmaes::EigenMultivariateNormal`
- `libcmaes::ESOptimizer`
- `libcmaes::ESOStrategy`
- `libcmaes::CMARunner`
- `libcmaes::Candidate`
- `libcmaes::RankedCandidate`
- `libcmaes::Parameters`
- `libcmaes::cmaes`
- `libcmaes::surrcmaes`
- `libcmaes::version`
- `cma`（`libcmaes` 别名命名空间）

## CMA-ES 代理模型

- `libcmaes::SurrogateStrategy`
- `libcmaes::RSVMSurrogateStrategy`
- `libcmaes::RankingSVM`
- `libcmaes::SVMKernel`
- `libcmaes::RBFKernel`
- `libcmaes::LinearKernel`
- `libcmaes::PolyKernel`
- `libcmaes::errstats`
- `libcmaes::contour`
- `libcmaes::fcross`
- `libcmaes::pli`

## CMA-ES 边界 / 缩放 / 表型

- `libcmaes::GenoPheno`
- `libcmaes::NoBoundStrategy`
- `libcmaes::pwqBoundStrategy`
- `libcmaes::NoScalingStrategy`
- `libcmaes::linScalingStrategy`

## CMA-ES 回调与矩阵兼容层

- `libcmaes::FitFunc`
- `libcmaes::GradFunc`
- `libcmaes::TransFunc`
- `libcmaes::ProgressFunc`
- `libcmaes::PlotFunc`
- `libcmaes::CSurrFunc`
- `libcmaes::SurrFunc`
- `libcmaes::dVec`
- `libcmaes::dMat`
- `libcmaes::eoMatrix`
- `libcmaes::empty_mat`
- `libcmaes::rows`
- `libcmaes::cols`
- `libcmaes::size`
- `libcmaes::mat_at`
- `libcmaes::zero_vec`
- `libcmaes::constant_vec`
- `libcmaes::zero_mat`
- `libcmaes::constant_mat`
- `libcmaes::identity_mat`

## CMA-ES 算法选择常量

<!-- enum:start -->

- `CMAES_DEFAULT`
- `IPOP_CMAES`
- `BIPOP_CMAES`
- `aCMAES`
- `aIPOP_CMAES`
- `aBIPOP_CMAES`
- `sepCMAES`
- `sepIPOP_CMAES`
- `sepBIPOP_CMAES`
- `sepaCMAES`
- `sepaIPOP_CMAES`
- `sepaBIPOP_CMAES`
- `VD_CMAES`
- `VD_IPOP_CMAES`
- `VD_BIPOP_CMAES`

## CMA-ES 优化返回码

- `OPTI_SUCCESS`
- `OPTI_STOP`
- `OPTI_ALREADY_MINIMIZED`
- `OPTI_ERR_UNKNOWN`
- `OPTI_ERR_OUTOFMEMORY`
- `OPTI_ERR_INVALID_N`
- `OPTI_ERR_TERMINATION`

<!-- enum:end -->

<!-- manifest:end -->

## 明确不导出

- `np::detail`
- `np::kernel`
- `libcmaes::kernel`
- 矩阵内部实现（显式非导出）：`dense_binary_apply`、`dense_blocked_matmul`、
  `dense_expr_ptr_or_null`、`dense_leaf_matmul_square`、`dense_matmul_dispatch`、
  `dense_strassen_square_padded`、`dense_strassen_square_recursive`、
  `copy_square_block`、`write_square_block`
- 运算符重载：属于其操作数类型的能力，不单独登记为顶层实体
- libsvm / SVM 外部依赖