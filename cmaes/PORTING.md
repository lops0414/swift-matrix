# libcmaes 0.10 → np::Mat 移植对照

本目录以 `reference/cma-es`（libcmaes 0.10）为蓝本，保持公开类名、方法名、算法枚举值与核心公式。区别只在底层容器：Eigen 的 `VectorXd` / `MatrixXd` 被替换为 `np::Mat<double>` 别名 `libcmaes::dVec` / `libcmaes::dMat`。

## 文件对照

| 参考文件 | 移植文件 | 说明 |
| --- | --- | --- |
| `include/libcmaes/eo_matrix.h` | `include/libcmaes/eo_matrix.hpp` | `dVec` / `dMat` 别名与矩阵辅助函数 |
| `include/libcmaes/candidate.h` | `include/libcmaes/candidate.hpp` | `Candidate` / `RankedCandidate` |
| `include/libcmaes/parameters.h` | `include/libcmaes/parameters.hpp` | 通用参数、目标函数、预算、随机种子 |
| `include/libcmaes/cmaparameters.h` + `src/cmaparameters.cc` | `include/libcmaes/cmaparameters.hpp` | 全部初始化公式（`mu`、`weights`、`csigma`、`cc`、`c1`、`cmu`、`chi`、`fact_ps`、`fact_pc`） |
| `include/libcmaes/cmasolutions.h` + `src/cmasolutions.cc` | `include/libcmaes/cmasolutions.hpp` | `CMASolutions`、协方差/历史/特征值、`corr`/`full_cov`/`stds`/`errors` |
| `include/libcmaes/cmastopcriteria.h` + `src/cmastopcriteria.cc` | `include/libcmaes/cmastopcriteria.hpp` | 全部 13 个停止条件分支 |
| `include/libcmaes/eigenmvn.h` | `include/libcmaes/eigenmvn.hpp` | 对称特征分解 + 多元正态采样 |
| `include/libcmaes/covarianceupdate.h` + `src/covarianceupdate.cc` | `include/libcmaes/updates.hpp` | `CovarianceUpdate` |
| `include/libcmaes/acovarianceupdate.h` + `src/acovarianceupdate.cc` | `include/libcmaes/updates.hpp` | `ACovarianceUpdate` |
| `include/libcmaes/vdcmaupdate.h` + `src/vdcmaupdate.cc` | `include/libcmaes/updates.hpp` | `VDCMAUpdate` |
| `include/libcmaes/esostrategy.h` + `src/esostrategy.cc` | `include/libcmaes/esostrategy.hpp` | `eval`、`gradf`、`gradgp`、`edm`、`tpa_update`、UH |
| `include/libcmaes/cmastrategy.h` + `src/cmastrategy.cc` | `include/libcmaes/cmastrategy.hpp` | `ask` / `tell` / `stop` / `optimize` |
| `include/libcmaes/ipopcmastrategy.h` + `src/ipopcmastrategy.cc` | `include/libcmaes/restarts.hpp` | IPOP 重启、`lambda` 翻倍 |
| `include/libcmaes/bipopcmastrategy.h` + `src/bipopcmastrategy.cc` | `include/libcmaes/restarts.hpp` | BIPOP 双种群预算 |
| `include/libcmaes/esoptimizer.h` | `include/libcmaes/esoptimizer.hpp` | `ESOptimizer` 与耗时统计 |
| `include/libcmaes/cmaes.h` | `include/libcmaes/cmaes.hpp` | 算法枚举与 `cmaes()` 分发 |
| `include/libcmaes/noboundstrategy.h` | `include/libcmaes/noboundstrategy.hpp` | 无边界策略 |
| `include/libcmaes/pwq_bound_strategy.h` + `src/pwq_bound_strategy.cc` | `include/libcmaes/pwq_bound_strategy.hpp` | PWQ 边界变换 |
| `include/libcmaes/scaling.h` | `include/libcmaes/scaling.hpp` | 线性缩放 |
| `include/libcmaes/genopheno.h` | `include/libcmaes/genopheno.hpp` | 基因型/表现型组合 |
| `include/libcmaes/opti_err.h` | `include/libcmaes/opti_err.hpp` | 优化返回码 |

## 关键实现细节

- `dVec` 与 `dMat` 都别名 `np::Mat<double>`，因此 `GenoPheno::pheno` / `geno` 用同一个入口，通过 `ndim()` 区分 rank-1 与 rank-2；矩阵按列对应一个候选解。
- 对称特征分解使用 `np::symmetric_eigen`（循环 Jacobi），特征值升序，特征向量按列存放，行为与 `Eigen::SelfAdjointEigenSolver` 对齐。
- `EigenMultivariateNormal::setCovar` 对一维/列向量协方差自动转成对角矩阵；`samples_ind` 对对角变换按元素缩放。
- `CMAStrategy` 的 `_fplotstream` 使用 `std::unique_ptr<std::ofstream>`（RAII），不使用参考实现的裸 `new/delete`。
- `CMASolutions::status_msg` 简化为状态编号字符串；`CMAStopCriteria::scriterias()` 提供完整参考消息表。
- UH（不确定性处理）实现为按目标值重排的简化版本，保留开关与接口；参考实现的完整双排名算法未逐行复制。
- 未移植：`errstats`、`surrogates`、`contour`、`lli`、`logging` 等旁路工具。它们不在核心 CMA-ES 调用链上。

## 公式校验

`cmaes/tests/test_cmaes.cpp` 对以下内容做了 `aver::verify` 校验：

- `mu = floor(lambda/2)`、权重归一化、`muw`、`csigma`、`c1`、`cmu`、`chi`、`fact_ps`；
- 协方差更新的均值、对称性、正对角、`psigma`/`pc` 维度、sigma 正性；
- active 更新与 separable 更新；
- 采样器均值/方差/协方差与逆平方根恒等式；
- 全部停止条件分支；
- 全部 15 个算法在球函数/椭球/Rosenbrock 上的收敛；
- 边界、缩放、梯度、TPA、确定性、重启。