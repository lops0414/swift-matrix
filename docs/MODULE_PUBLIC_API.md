# 公共 API 清单（严格 B）

本清单是模块导出的唯一依据。导出审计脚本 `scripts/audit_exports.ps1` 必须通过。

## 核心类型

- `np::Mat<T>`
- `np::MatView<T>`
- `np::CSRMatrix<T>`
- `np::SymmetricEigen`
- `np::SparseEigen`
- `np::SimdTraits<T>`
- `np::RNG`
- `np::MatElementwiseKernel`
- `np::MatExpressionKernel<T, Op>`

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
- `np::NoInitAllocator<T>`
- `np::Slice`
- `np::IndexSpec`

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
- `np::ExprStorage`
- `np::make_expr_storage`
- `np::access_expr_storage`
- `np::LazyArrayExpr`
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

## CMA-ES

- `libcmaes::CMAParameters`
- `libcmaes::CMASolutions`
- `libcmaes::CMAStopCriteria`
- `libcmaes::CMAStrategy`
- `libcmaes::IPOPCMAStrategy`
- `libcmaes::BIPOPCMAStrategy`
- `libcmaes::CovarianceUpdate`
- `libcmaes::ACovarianceUpdate`
- `libcmaes::VDCMAUpdate`
- `libcmaes::EigenMultivariateNormal`
- `libcmaes::ESOptimizer`
- `libcmaes::CMARunner`
- `libcmaes::Candidate`
- `libcmaes::RankingSVM`
- `libcmaes::RBFKernel`
- `libcmaes::LinearKernel`
- `libcmaes::PolyKernel`
- `libcmaes::RSVMSurrogateStrategy`
- `libcmaes::cmaes`
- `libcmaes::surrcmaes`
- `cma`（`libcmaes` 别名命名空间）

## 核心别名与工具

- `np::Matrix`
- `np::Vec`
- `np::Complex`
- `np::PrecisionMode`
- `np::constant_vec`
- `np::constant_mat`
- `np::diagonal_of`
- `np::matvec`
- `np::SelfAdjointEigenResult`
- `np::worker_count`
- `np::types`
- `np::indexing`
- `np::cmaes_module_version`
- `np::compat_module_version`

## NumPy 兼容层

- `np::compat`（公开命名空间，整命名空间导出）
- 子模块：`math`、`reductions`、`manipulation`、`linalg`、`fft`、`random`、`polynomial`、`extras`、`view_algorithms`、`view_manipulation`、`view_linalg`、`view_fft_poly`

## 明确不导出

- `np::detail`
- `np::kernel`
- `libcmaes::kernel`
- libsvm / SVM 外部依赖