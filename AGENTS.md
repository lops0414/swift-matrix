# 项目规则（AGENTS.md）

本仓库是 `swift-matrix` C++23 科学计算库，并在 `cmaes/` 下以 `reference/cma-es`（libcmaes 0.10）为蓝本做 1:1 移植。所有接手者必须遵守以下规则。

## 0. 执行纪律（强制）

- 禁止以“预算不足”“时间不足”“token 不足”“工作量大”为理由停止、降级或缩小目标。
- 禁止以“统计等价”“非逐位等价”“可接受差异”“近似一致”为理由交付或结束任务；CMA-ES 必须与 reference 逐位对齐，否则继续。
- 不得臆想资源限制；任何“无法完成/无法继续”的结论必须附带代码、构建、测试或 reference 实际行为的证据。
- 只有目标真实完成，或存在可复现、可证明的外部阻塞时，才允许停止；停止前必须写明阻塞条件和所需决策。

## 1. 语言与代码风格

- 使用 **C++23** 模块：`import std;`、`export module`、`std::span`、`concept`、`requires`、`constexpr`。
- 模块接口直接放在 `include/np/*.hpp`，禁止 `modules/` 目录、禁止 `.cppm` 后缀、禁止 `export { #include ... }`、禁止 `NP_MODULE_PARTITION`。
- 标准库只用 `import std;`；模块路径不得包含标准库头文件。
- 只显式 `export` 公共 `class`/`struct`/函数/类型别名；不再使用 `np::kernel` / `libcmaes::kernel` / `detail`；实现实体直接位于公开 `np` / `libcmaes`，导出模板只依赖公开实体。
- 遵循 **RAII**：
  - 禁止裸 `new` / `delete` / `malloc` / `free`；
  - 资源（文件、线程、锁、缓冲）必须由拥有所有权的对象管理，优先 `std::unique_ptr`、`std::vector`、`std::ofstream`、`std::jthread`；
  - 类型默认遵循 Rule of Zero；需要自定义析构时，同时正确处理拷贝/移动（Rule of Five）。
- 优先值语义与 `const` 正确性；不要把拥有所有权的裸指针放进接口。
- 矩阵/向量统一使用 `np::Mat<T>`；CMA-ES 移植层使用 `libcmaes::dVec` / `libcmaes::dMat` 别名，不引入 Eigen。
- 模块接口使用显式 `export`；实现尽量 `inline` / 模板化，避免 ODR 问题。
- 注释、提交说明、对用户的回复使用中文；标识符使用英文。

## 2. CMake 与宽指令集（强制）

矩阵后端通过编译期宏选择 `np::detail::simd_traits`。**如果 CMake 没有真正打开宽指令集，库不会加速，测试必须失败。**

- 顶层 `CMakeLists.txt` 必须保持：
  - `NP_SIMD_ARCH` 默认 `avx2`；
  - `NP_REQUIRE_WIDE_SIMD` 默认 `ON`；
  - MSVC 使用 `/arch:AVX2`（或 `/arch:AVX512`），GCC/Clang 使用 `-mavx2 -mfma`（或 AVX-512 组合）；
  - 目标必须继承 `NP_REQUIRE_WIDE_SIMD=1` 与 `NP_SIMD_ARCH_NAME="..."` 编译定义。
- `include/np/matrix.hpp` 中的 `static_assert(simd_traits<double>::vec_size >= 4, ...)` 不得删除或弱化。
- 测试必须显式断言：
  - `np::simd_width_double >= 4`；
  - `np::simd_width_float >= 8`；
  - `NP_SIMD_ARCH_NAME` 与运行时日志一致。
- 默认构建命令（Windows / VS 2026）：

```powershell
cmake -S . -B build-avx2 -G "Visual Studio 18 2026" -A x64 -DNP_SIMD_ARCH=avx2
cmake --build build-avx2 --config Release --target matrix_tests cmaes_tests cmaes_example
```

- 如果机器不支持 AVX2，必须显式说明，并用 `-DNP_SIMD_ARCH=native` 或 `sse2` 重新配置；不得静默关闭 SIMD。

## 3. 测试规则（强制）

所有新增/修改的测试必须使用 `deps/` 中的工具，不允许另起一套日志或断言：

```cpp
#include <utils/console.hpp>
#include <utils/aver.hpp>

utils::console("iteration = {}\n", value).wait();     // 异步打印
aver::verify(condition, "清楚的中文断言描述");          // 断言
```

- 断言 **只用** `aver::verify`；不要用 `assert`、`EXPECT_TRUE`、手写 `if (...) std::abort()`。
- 日志 **只用** `utils::console(...)`；测试中不要用 `std::cout` / `printf` / `fprintf`。
- 每条 `console(...)` 都要 `.wait()`，保证输出顺序并在进程退出前冲刷。
- 每个测试函数以中文/英文小节标题输出，失败信息必须能定位到功能点。
- 覆盖要求：新增库功能必须同时新增测试；矩阵库的每个公开接口、CMA-ES 的每个算法分支、停止条件、边界/缩放、协方差更新、特征分解、采样器都要有测试。
- 测试必须能在 `ctest` 下通过：

```powershell
ctest --test-dir build-avx2 -C Release --output-on-failure
```

- 性能测试只做冒烟验证，不得把耗时基准放进默认 `ctest`。

## 4. CMA-ES 移植规则（1:1）

- 目标：把 `reference/cma-es` 的公开接口与核心行为 1:1 移植到 `cmaes/`，底层使用 `np::Mat`。
- 命名空间保持 `libcmaes`，并提供 `namespace cma = libcmaes;`；算法枚举保持 `CMAES_DEFAULT`、`IPOP_CMAES`、`BIPOP_CMAES`、`aCMAES`、`sepCMAES`、`VD_CMAES` 等原值。
- 保持参考实现的类名与方法名：`CMAParameters`、`CMASolutions`、`CMAStopCriteria`、`CovarianceUpdate`、`ACovarianceUpdate`、`VDCMAUpdate`、`EigenMultivariateNormal`、`CMAStrategy`、`IPOPCMAStrategy`、`BIPOPCMAStrategy`、`ESOptimizer`、`cmaes()`。
- 公式必须与 `reference/cma-es/src/*.cc` 对齐，包括：
  - 参数初始化（`mu`、`weights`、`csigma`、`cc`、`c1`、`cmu`、`chi`、`fact_ps`、`fact_pc`）；
  - 协方差更新 Eq. (2)–(9)；
  - 停止条件阈值与历史窗口；
  - IPOP/BIPOP 重启与 `lambda` 增长。
- `reference/` 只读，不得修改；需要对照时直接读取。
- 不得为了“能跑”而删除算法分支；暂不支持的子功能必须显式标注并有测试说明。

## 5. 目录约定

```
include/np/matrix.hpp      矩阵/向量库（从 matrix.cpp 抽出的公共头）
include/np/linalg.hpp      对称特征分解、逆平方根、diag/outer 等
matrix.cpp                 矩阵库自测（console + aver）
cmaes/include/libcmaes/    1:1 移植头文件
cmaes/src/                 非模板实现
cmaes/tests/               CMA-ES 测试
cmaes/examples/            示例
deps/utils/                console.hpp / aver.hpp（只读依赖）
reference/cma-es/          libcmaes 原始参考（只读）
```

## 6. 完成标准

1. `cmake` 配置明确启用 AVX2（或更宽）且 `static_assert` 通过；
2. `matrix_tests` 与 `cmaes_tests` 全部通过；
3. `ctest` 全部通过；
4. 新增/修改的公开接口都有 `aver::verify` 覆盖；
5. 回复与文档使用中文，说明构建命令、SIMD 宽度、测试结果。