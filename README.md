# swift-matrix

`swift-matrix` is a C++20 scientific computing prototype focused on high-performance matrix operations with a NumPy-like design approach.

## Design Goals

- Provide a NumPy-inspired tensor/matrix API for C++.
- Implement dense and sparse matrix operations, broadcasting, slicing, reshaping, and transpose functionality.
- Use modern C++20 features such as `concept`, `constexpr`, and strong type safety for clarity and correctness.
- Improve large-scale matrix performance through parallel execution, cache-friendly blocked matmul, and hardware-aware thread usage.

## Core Architecture

- `np::Mat<T>`
  - Represents a matrix/tensor object with dynamic shape and dense storage.
  - Supports constructors from `std::array`, `std::vector`, and initializer lists.
  - Provides methods such as `transpose()`, `reshape()`, `flatten()`, `slice()`, `take()`, and `gather()`.
  - Includes sparse matrix support and conversion between dense and CSR sparse formats.

- `np::detail` backend
  - `transpose_dense`: parallel transpose implementation used before matmul.
  - `dense_blocked_matmul`: blocked matrix multiplication that iterates over `block_m` / `block_n` / `block_k` to improve cache locality.
  - `dot_unrolled`: unrolled vector dot product for better single-core throughput.
  - `parallel_for_chunks`: task-based parallel data partitioning using `std::async`.

- Tuning strategy
  - Uses fixed parallel thresholds and hardware-aware thread counts.
  - Exposes `runtime_transpose_tuning`, `runtime_matmul_tuning`, and `runtime_dot_tuning`.
  - Performs microbenchmarks at startup to tune transpose, matmul, and dot operations.

## Features

- Elementwise arithmetic: `+`, `-`, `*`, `/`.
- Linear algebra: matrix multiplication, transpose, dot product.
- Data manipulation: slicing, indexing, broadcasting, reshape, flatten.
- Sparse support: threshold-based sparse conversion and CSR storage.
- Built-in tests and benchmarks executed from `main()`.

## Build Instructions

```bash
mkdir -p build
cd build
cmake ..
cmake --build .
```

Run the resulting executable:

```bash
./matrix
```

## Coding Style

- Adopts C++20 with `concept`, `constexpr`, and modern type safety.
- Organizes code under `namespace np`, with `detail` for internal implementation.
- Uses `std::vector` for dynamic storage and a custom allocator to reduce initialization overhead.
- Splits parallel algorithms into data chunks, and schedules work with `std::async` to avoid global locking.
- Clearly separates dense and sparse storage paths for common matrix scenarios.
- Maintains a self-contained interface, where users can directly operate on `np::Mat<double>`.

## Example Usage

```cpp
np::Mat<double> a({2, 3}, 1.0);
np::Mat<double> b({3, 2}, 2.0);
np::Mat<double> c = a @ b; // matrix multiplication example
```

## Notes

This repository is intended as a C++ scientific computing prototype with a strong focus on matrix performance and parallel execution, not a full NumPy compatibility layer.
