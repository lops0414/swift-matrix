# MatView：基于 std::span 的非拥有视图

## 原则

`np::MatView<T>` 只保存：

- `std::span<T>`：底层缓冲区的非拥有视图；
- `std::vector<std::size_t> shape`；
- `std::vector<std::ptrdiff_t> strides`。

**不保存 `shared_ptr`，不保存 `unique_ptr`，不保存任何 owner。**
`MatView` 不延长底层 `Mat`（或外部 buffer）的生命周期。底层对象销毁后继续使用 view 是未定义行为，库不检测、不兜底、不引用计数。

## 入口

```cpp
#include <np/mat_view.hpp>

np::Mat<double> owner = {1, 2, 3, 4};
np::MatView<double> view(owner);          // 非拥有视图
view[1] = 20.0;                            // 直接改 owner
```

`np::Mat<T>` 只新增了两个方法：

```cpp
std::span<T> data_span();
std::span<const T> data_span() const;
```

它们返回底层 `dense_data` 的非拥有 span。`Mat` 的存储、所有权、拷贝语义都没有改变。

## 能力

- `operator[]`、`at(coords)`、二维 `operator()(row, col)`；
- `subview(offsets, new_shape)`；
- `slice(start, stop, step)`，仅一维、正步长；
- `transpose()`：交换 shape/strides，返回新 view；
- `to_owned()`：显式深拷贝成 `Mat<T>`；
- `is_contiguous()`、`shape()`、`strides()`、`size()`、`ndim()`。

## 生命周期契约

```cpp
np::MatView<double> make_view() {
    np::Mat<double> local = {1, 2, 3};
    return np::MatView<double>(local);   // 错误：local 已销毁
}
```

上面的 view 是悬空的。正确做法是：

- 保证 owner 比 view 活得更久；
- 跨作用域时用 `to_owned()` 复制；
- 或者在调用方自己管理外部 buffer 的生命周期。

`MatView` 构造时会 `assert` 底层 span 足够大，但**不会**、也无法检查 owner 是否存活。

## 与 np::compat 的关系

当前 `np::compat` 的函数签名仍以 `np::Mat<T>` 为主，`MatView` 是新的基础类型，还没有自动参与所有兼容函数。

下一步要按“手术刀”方式逐函数接入，而不是重写：

```cpp
template <class A>
concept ArrayLike = requires(A a, std::size_t i) {
    { a[i] } -> std::convertible_to<double&>;
    { a.shape() } -> std::convertible_to<const std::vector<std::size_t>&>;
};
```

然后一次只改一个 `np::compat::xxx`：

1. 增加 `ArrayLike` 重载；
2. 保留原 `Mat<T>` 重载；
3. 测试里同时覆盖 `Mat` 与 `MatView`；
4. 跑 `ctest`；
5. 提交。

不要一次性把所有 `np::compat` 函数改成 `MatView`，也不要改 `np::Mat` 的 owner 模型。


## 性能路径与实测

`MatView` 本身只借用数据；真正的性能来自：

- `is_contiguous()` 预计算，连续视图 `operator[]` 直接 `data[flat]`，不做除法/取模；
- `to_owned()` 连续时走 `std::copy_n`；
- `np::compat::sum/mean/dot` 对连续视图复用 `simd_traits` + `parallel_reduce_chunks`；
- strided 视图走显式索引回退，正确性优先，不假装连续。

本机 AVX2、32,000,000 个 `double`、best-of-3：

| 操作 | scalar 基准 | MatView | 加速比 |
| --- | ---: | ---: | ---: |
| `sum` | 61.560 ms | 3.400 ms | 18.11x |
| `dot` | 59.427 ms | 7.069 ms | 8.41x |

复现：

```powershell
cmake --build build-avx2 --config Release --target mat_view_benchmark
.\build-avx2\Release\mat_view_benchmark.exe
```

## 运行时 dtype 还没有解决

`MatView<T>` 的 `T` 仍是编译期类型。它解决的是 **view/strides 生命周期**，不是运行时 dtype、casting、`ndarray` 的 type-erased 数据模型。要支持 `dtype=np.float32` 这类运行时行为，需要另加 `ndarray`/dtype 层，不能靠 `MatView` 单独完成。