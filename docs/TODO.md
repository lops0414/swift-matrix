# TODO / 未完成项

当前基线：`ctest` 18/18 全绿，AVX2 构建，`np::compat` 约 400 个数值名字/别名。
本文档记录**尚未完成**或**明确冻结**的事项；未打勾项在完成前不得宣称“全 NumPy API 完成”。

## P0：MatView / DenseArray 的剩余语义

- [ ] 结构性函数目前返回 `Mat<T>`，`MatView` 输入会 `to_owned()` 物化：
  - `reshape`、`ravel`、`transpose`、`permute_dims`、`flip`、`roll`、`repeat`、`tile`
  - `concatenate`、`stack`、`split`、`pad`、`sort`、`unique`
  - `fft`/`polyfit`/`linalg` 的 view 输入
  - 目标：能返回 view 的返回 `MatView`，不能的显式标注“物化”。
- [ ] `Mat<bool>` 不能做 `MatView`：
  - 根因：`std::vector<bool>` 没有 `data()`，`Mat<bool>::data_span()` 已 `static_assert`。
  - 方案：为 bool 单独使用 `std::vector<unsigned char>` 或独立 mask 容器；不要偷偷拷贝。
- [ ] axis 版 view 归约缺口：
  - `var(view, axis)`、`std(view, axis)`
  - `median(view, axis)`、`percentile/quantile(view, axis, q)`
  - `nanmedian/nanpercentile/nanquantile(view, axis)`
  - 目标全部走 `DenseArray`，不先物化。
- [ ] `dot` 的 view 语义：
  - 当前 `view_algorithms::dot` 对标量点积，2-D view 会按扁平化处理。
  - 需要按 rank 区分：1-D 返回标量，2-D 返回矩阵；或拆成 `dot`/`matmul` 明确 API。
- [ ] `take/put/take_along_axis/put_along_axis` 的 indices 仍是 `Mat<size_t>`，不支持 `MatView<size_t>`。
- [ ] `select/piecewise` 的 conditions 仍是 `Mat<bool>`（受 bool view 限制）。

## P1：完整 NumPy 数据模型（明确未做）

以下不是“补几个函数”，而是数据模型级改造：

- [ ] 运行时 dtype/casting
  - 当前 `Mat<T>`/`MatView<T>` 的 `T` 是编译期类型。
  - 需要 `ndarray` + runtime dtype + type-erased buffer。
- [ ] 完整 ndarray view/strides/`base`
  - 当前 `MatView` 只是 `std::span<T>` + shape + strides 的非拥有视图。
  - 没有 NumPy 的 view 链、`base`、负 strides、任意轴切片、broadcast view。
- [ ] `numpy.ma`（masked array）
- [ ] I/O：`load/save/savez/loadtxt/savetxt/genfromtxt/fromfile/frombuffer/memmap`
- [ ] datetime/string/object/structured dtype
- [ ] `numpy.testing`
- [ ] `numpy.char`、`rec`、`ctypeslib`、`f2py` 等旁路模块

## P2：数值 API 边界

- [ ] 一般 `eig`：
  - 当前 Faddeev-LeVerrier + Durand-Kerner + 反迭代，测试矩阵较小。
  - 需要大矩阵数值稳定性、复数矩阵输入、重复特征值/近重根处理。
- [ ] `einsum`：
  - 无 ellipsis；
  - 无收缩顺序优化；
  - 仅支持字母标签。
- [ ] `tensordot`：
  - 轴对所有权组合已支持，但大张量路径未做 reshape 缓存/优化。
- [ ] `histogramdd`：
  - 已支持任意维，但 bins 仅标量；未支持每维不同 bins、范围参数。
- [ ] `unique`：
  - 已支持 axis=0/1 的 2-D 行/列，未支持 N-D axis。
- [ ] `block/bmat`：
  - 基本嵌套已支持，边界（不同行高、空块、标量块）未覆盖。
- [ ] `polyfit`：
  - 通过 `lstsq/pinv` 实现，未复刻 NumPy 的 `rcond`、`full`、`cov` 返回值。
- [ ] `random`：
  - 部分分布为近似实现（如 `noncentral_chisquare`、`noncentral_f`）；
  - 无 `Generator` 全方法、无 `RandomState` 完整兼容。
- [ ] `linalg.norm`：
  - 字符串阶数已补，但矩阵 `norm(a, 2.0)` 仍按 Frobenius；需要区分 `ord=2` 的谱范数语义。
- [ ] `qr`：
  - 修改 Gram-Schmidt，数值稳定性不如 Householder；未支持 `mode='complete'/'r'`。

## P3：覆盖率与工程化

- [ ] 生成 NumPy 2.5.4 全量 API 清单（496 顶层 + 399 子模块名字），逐项标记：
  - implemented / materialized / frozen / unsupported。
- [ ] 覆盖率门禁：
  - 每个 implemented 函数必须有 `aver::verify`；
  - 每个 frozen/unsupported 必须有文档理由；
  - CI 检查清单与测试目标一致。
- [ ] 为所有 `np::compat` 函数补 `MatView`/`Mat` 双路径测试；当前是分组覆盖，不是逐函数一一对应。
- [ ] 性能基准补充：
  - strided view 的 sum/dot；
  - view 与 Mat 的 `matmul` 对比；
  - `MatView` 生命周期零开销验证。

## 明确冻结（不在当前目标内）

- 运行时 dtype/ndarray 完整语义；
- `numpy.ma`、I/O、datetime/string/object、testing；
- 所有函数返回 `MatView` 的 API 重构（会破坏现有 `Mat` 调用方）；
- 通过共享所有权（`shared_ptr`）兜底 view 生命周期；`MatView` 坚持 `std::span`，生命周期调用方负责。

## 完成标准

任何 TODO 项合入前必须：

1. 有 `aver::verify` 测试；
2. 加入 `ctest`；
3. `ctest --test-dir build-avx2 -C Release --output-on-failure` 全绿；
4. 更新本文件与 [NUMPY_COMPAT_STATUS.md](NUMPY_COMPAT_STATUS.md)。