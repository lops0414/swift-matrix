# C++23 模块与消费者接入

## 结构

- 模块接口直接位于 `include/np/`，后缀保持 `.hpp`：
  - `np.hpp`：主模块 `np`
  - `np_core.hpp`：`np:core`
  - `np_compat.hpp`：`np:compat`
- 不使用 `modules/` 目录、不使用 `.cppm`、不使用 `export { #include ... }`、不使用 `NP_MODULE_PARTITION`。
- 每个模块单元只 `import std;`，不包含标准库头文件；平台头在 `include/np/platform.hpp` 的全局模块片段中处理。
- 公共 API 显式 `export`；实现实体直接位于公开 `np` / `libcmaes`；不再有 `np::kernel` / `libcmaes::kernel` / `detail` 命名空间。

## 消费者

任意目录布局：

```cmake
include("<path>/include/np/np.cmake")
target_link_libraries(app PRIVATE swift_matrix_modules)
```

```cpp
import std;
import np;
```

`include/np/np.cmake` 是唯一的消费者入口：内部直接定义 `swift_matrix_modules`，使用 `FILE_SET CXX_MODULES TYPE CXX_MODULES BASE_DIRS ...`，不再有 `include/np/CMakeLists.txt`；SIMD 选项通过 `swift_matrix_modules` / `swift_matrix` 的 `PUBLIC` 编译选项传播。

已实测三种布局：

- 上一级：`D:\contribute\np-consumer-parent`
- 下一级：`D:\contribute\martrix-test\consumer-child`
- 平级：`D:\contribute\np-consumer-sibling`

三者均 `import np;` 编译并运行成功。

## 构建

```powershell
cmake -S . -B build-mod2 -G "Visual Studio 18 2026" -A x64 -DNP_SIMD_ARCH=avx2
cmake --build build-mod2 --config Release
ctest --test-dir build-mod2 -C Release --output-on-failure
```

当前：19/19 通过。

## 未完成

- cmaes 仍缺 reference/cma-es 的 `errstats`、`contour`、`lli`、`llogging`、`surrogates` 等公开头。
- `np::kernel` 是模板实现依赖，不是完整 B 方案的“类成员”迁移；后续可继续收进 `Mat` 成员。
