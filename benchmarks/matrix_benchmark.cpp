import np;

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;

alignas(64) volatile double benchmark_sink = 0.0;

#if defined(_MSC_VER)
#define NP_BENCH_NO_VECTOR _Pragma("loop(no_vector)")
#else
#define NP_BENCH_NO_VECTOR
#endif

// 标量参考基线（禁用自动向量化 + volatile 累加器）
double scalar_dot(const double* lhs, const double* rhs, std::size_t n) {
    volatile double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) sum = sum + lhs[i] * rhs[i];
    return sum;
}

void scalar_add(const double* lhs, const double* rhs, double* out, std::size_t n) {
    NP_BENCH_NO_VECTOR
    for (std::size_t i = 0; i < n; ++i) out[i] = lhs[i] + rhs[i];
}

template <class T>
void scalar_matmul(const T* lhs, const T* rhs, T* out, std::size_t m, std::size_t n, std::size_t p) {
    std::fill(out, out + m * p, T(0));
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            const T lhs_value = lhs[i * n + k];
            NP_BENCH_NO_VECTOR
            for (std::size_t j = 0; j < p; ++j) out[i * p + j] += lhs_value * rhs[k * p + j];
        }
    }
}

template <class Fn>
double best_milliseconds(Fn&& fn, int samples = 7) {
    double best = std::numeric_limits<double>::max();
    for (int sample = 0; sample < samples; ++sample) {
        const auto start = clock_type::now();
        fn();
        const double elapsed = std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
        best = std::min(best, elapsed);
    }
    return best;
}

void log_header() {
    utils::console("\n{:<36} {:>10} {:>13} {:>13} {:>10} {:>11}\n",
        std::string_view("benchmark"), std::string_view("size"),
        std::string_view("scalar (ms)"), std::string_view("accel (ms)"),
        std::string_view("speedup"), std::string_view("GFLOPS")).wait();
}

void log_row(std::string_view label, std::size_t size, double scalar_ms, double accel_ms, double flops = 0.0) {
    const double gflops = (flops > 0.0 && accel_ms > 0.0) ? (flops / (accel_ms * 1e6)) : 0.0;
    utils::console("{:<36} {:>10} {:>13.3f} {:>13.3f} {:>9.2f}x {:>10.1f}\n",
        label, size, scalar_ms, accel_ms, scalar_ms / accel_ms, gflops).wait();
}

void benchmark_elementwise() {
    utils::console("\n===== element-wise add: scalar vs np::Mat (AVX2 + pool) =====\n").wait();
    log_header();
    for (const std::size_t n : { std::size_t{200'000}, std::size_t{1'000'000}, std::size_t{8'000'000}, std::size_t{32'000'000} }) {
        std::vector<double> lhs(n, 1.0), rhs(n, 2.0), scalar_out(n, 0.0);
        np::Mat<double> mat_lhs(std::array<std::size_t, 1>{n}, 1.0);
        np::Mat<double> mat_rhs(std::array<std::size_t, 1>{n}, 2.0);
        np::Mat<double> mat_out = np::Mat<double>::uninitialized(std::array<std::size_t, 1>{n});

        scalar_add(lhs.data(), rhs.data(), scalar_out.data(), n);
        np::MatElementwiseKernel::add(mat_lhs.dense_data.data(), mat_rhs.dense_data.data(), mat_out.dense_data.data(), n);
        aver::verify(scalar_out[0] == mat_out[0] && scalar_out[n - 1] == mat_out[n - 1],
            "element-wise SIMD 结果与标量参考一致");

        const double scalar_ms = best_milliseconds([&] {
            scalar_add(lhs.data(), rhs.data(), scalar_out.data(), n);
            benchmark_sink += scalar_out[0] + scalar_out[n - 1];
        });
        const double np_ms = best_milliseconds([&] {
            np::MatElementwiseKernel::add(mat_lhs.dense_data.data(), mat_rhs.dense_data.data(),
                mat_out.dense_data.data(), n);
            benchmark_sink += mat_out[0] + mat_out[n - 1];
        });
        log_row(n < 262'144 ? "add (AVX2, single thread)" : "add (AVX2 + thread pool)", n, scalar_ms, np_ms, static_cast<double>(n));
    }
}

void benchmark_dot() {
    utils::console("\n===== dot product: scalar vs np::Mat (AVX2 + pool) =====\n").wait();
    log_header();
    for (const std::size_t n : { std::size_t{200'000}, std::size_t{1'000'000}, std::size_t{8'000'000}, std::size_t{32'000'000} }) {
        std::vector<double> lhs(n, 1.0), rhs(n, 2.0);
        np::Mat<double> mat_lhs(std::array<std::size_t, 1>{n}, 1.0);
        np::Mat<double> mat_rhs(std::array<std::size_t, 1>{n}, 2.0);

        const double scalar_result = scalar_dot(lhs.data(), rhs.data(), n);
        const double np_result = mat_lhs.dot(mat_rhs);
        aver::verify(std::abs(scalar_result - np_result) < 1e-6, "dot SIMD 结果与标量参考一致");

        const double scalar_ms = best_milliseconds([&] { benchmark_sink += scalar_dot(lhs.data(), rhs.data(), n); });
        const double np_ms = best_milliseconds([&] { benchmark_sink += mat_lhs.dot(mat_rhs); });
        log_row(n < 262'144 ? "dot (AVX2, single thread)" : "dot (AVX2 + thread pool)", n, scalar_ms, np_ms, 2.0 * static_cast<double>(n));
    }
}

void benchmark_cpu_gemm() {
    utils::console("\n===== CPU GEMM (FP64 & FP32): scalar vs GotoBLAS AVX2+FMA =====\n").wait();
    log_header();
    for (const std::size_t size : { std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{1024} }) {
        const double flops = 2.0 * static_cast<double>(size) * static_cast<double>(size) * static_cast<double>(size);
        {
            std::vector<double> lhs(size * size), rhs(size * size), scalar_out(size * size, 0.0);
            for (std::size_t i = 0; i < size * size; ++i) {
                lhs[i] = static_cast<double>(static_cast<int>(i % 13) - 6) * 0.125;
                rhs[i] = static_cast<double>(static_cast<int>(i % 11) - 5) * 0.125;
            }
            np::Mat<double> mat_lhs(std::array<std::size_t, 2>{size, size}, 0.0);
            np::Mat<double> mat_rhs(std::array<std::size_t, 2>{size, size}, 0.0);
            std::copy(lhs.begin(), lhs.end(), mat_lhs.dense_data.begin());
            std::copy(rhs.begin(), rhs.end(), mat_rhs.dense_data.begin());
            np::Mat<double> mat_out = np::Mat<double>::uninitialized(std::array<std::size_t, 2>{size, size});

            const double scalar_ms = best_milliseconds([&] {
                scalar_matmul(lhs.data(), rhs.data(), scalar_out.data(), size, size, size);
                benchmark_sink += scalar_out[0] + scalar_out[size * size - 1];
            }, size >= 1024 ? 1 : 3);
            mat_lhs.matmul_into(mat_rhs, mat_out);
            aver::verify(std::abs(scalar_out[0] - mat_out[0]) < 1e-7 &&
                std::abs(scalar_out[size * size - 1] - mat_out[size * size - 1]) < 1e-7,
                "CPU FP64 GEMM 结果与标量参考一致");
            const double np_ms = best_milliseconds([&] {
                mat_lhs.matmul_into(mat_rhs, mat_out);
                benchmark_sink += mat_out.dense_data[0] + mat_out.dense_data[size * size - 1];
            });
            log_row("CPU FP64 GEMM (AVX2+FMA 6x8)", size, scalar_ms, np_ms, flops);
        }
        {
            std::vector<float> lhs(size * size), rhs(size * size), scalar_out(size * size, 0.0f);
            for (std::size_t i = 0; i < size * size; ++i) {
                lhs[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
                rhs[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.125f;
            }
            np::Mat<float> mat_lhs(std::array<std::size_t, 2>{size, size}, 0.0f);
            np::Mat<float> mat_rhs(std::array<std::size_t, 2>{size, size}, 0.0f);
            std::copy(lhs.begin(), lhs.end(), mat_lhs.dense_data.begin());
            std::copy(rhs.begin(), rhs.end(), mat_rhs.dense_data.begin());
            np::Mat<float> mat_out = np::Mat<float>::uninitialized(std::array<std::size_t, 2>{size, size});

            const double scalar_ms = best_milliseconds([&] {
                scalar_matmul(lhs.data(), rhs.data(), scalar_out.data(), size, size, size);
                benchmark_sink += scalar_out[0] + scalar_out[size * size - 1];
            }, size >= 1024 ? 1 : 3);
            mat_lhs.matmul_into(mat_rhs, mat_out);
            aver::verify(std::abs(scalar_out[0] - mat_out[0]) < 1e-3f &&
                std::abs(scalar_out[size * size - 1] - mat_out[size * size - 1]) < 1e-3f,
                "CPU FP32 GEMM 结果与标量参考一致");
            const double np_ms = best_milliseconds([&] {
                mat_lhs.matmul_into(mat_rhs, mat_out);
                benchmark_sink += mat_out.dense_data[0] + mat_out.dense_data[size * size - 1];
            });
            log_row("CPU FP32 GEMM (AVX2+FMA 6x16)", size, scalar_ms, np_ms, flops);
        }
    }
}

void benchmark_intel_npu_gemm() {
    utils::console("\n===== Intel NPU GEMM (FP32 & FP16): scalar vs Intel NPU (Level Zero) =====\n").wait();
    if (!np::execution::npu_available()) {
        utils::console("  [skip] 本机未检测到可用 Intel NPU 设备\n").wait();
        return;
    }
    const auto& info = np::execution::npu_device_info();
    utils::console("  NPU Device: {} (vendor=0x{:x}, dev=0x{:x}, clock={} MHz, VCL={}.{})\n",
        info.name, info.vendor_id, info.device_id, info.clock_mhz, info.compiler_major, info.compiler_minor).wait();
    log_header();

    auto& rt = np::execution::intel_npu_runtime::instance();
    for (const std::size_t size : { std::size_t{256}, std::size_t{512}, std::size_t{1024} }) {
        const double flops = 2.0 * static_cast<double>(size) * static_cast<double>(size) * static_cast<double>(size);
        std::vector<float> lhs(size * size), rhs(size * size), scalar_out(size * size, 0.0f), npu_out(size * size, 0.0f);
        for (std::size_t i = 0; i < size * size; ++i) {
            lhs[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
            rhs[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f;
        }
        const double scalar_ms = best_milliseconds([&] {
            scalar_matmul(lhs.data(), rhs.data(), scalar_out.data(), size, size, size);
            benchmark_sink += scalar_out[0] + scalar_out[size * size - 1];
        }, size >= 1024 ? 1 : 3);

        // 1. NPU FP32 (via pinned session to isolate pure NPU kernel execution)
        {
            auto sch = np::execution::default_npu_scheduler(np::execution::npu_precision::fp32);
            const auto used = np::execution::execute_matmul(sch, lhs.data(), rhs.data(), npu_out.data(), size, size, size);
            aver::verify(used == np::execution::backend_kind::npu, "FP32 MatMul 实际在 Intel NPU 上执行");
            float max_err = 0.0f;
            for (std::size_t i = 0; i < size * size; ++i) max_err = std::max(max_err, std::abs(scalar_out[i] - npu_out[i]));
            aver::verify(max_err < 1e-2f, "Intel NPU FP32 MatMul 误差在允许范围内");

            auto sess = rt.prepare_matmul_session(static_cast<std::uint32_t>(size),
                static_cast<std::uint32_t>(size), static_cast<std::uint32_t>(size), np::execution::npu_precision::fp32);
            std::copy(lhs.begin(), lhs.end(), static_cast<float*>(sess.a_ptr()));
            std::copy(rhs.begin(), rhs.end(), static_cast<float*>(sess.b_ptr()));
            rt.execute_session(sess); // warmup
            const double npu_ms = best_milliseconds([&] {
                rt.execute_session(sess);
                benchmark_sink += static_cast<const float*>(sess.c_ptr())[0];
            }, 10);
            log_row("Intel NPU FP32 GEMM (pinned)", size, scalar_ms, npu_ms, flops);
        }

        // 2. NPU FP16 (peak TFLOPS pinned session)
        {
            auto sch = np::execution::default_npu_scheduler(np::execution::npu_precision::fp16);
            const auto used = np::execution::execute_matmul(sch, lhs.data(), rhs.data(), npu_out.data(), size, size, size);
            aver::verify(used == np::execution::backend_kind::npu, "FP16 MatMul 实际在 Intel NPU 上执行");
            float max_err = 0.0f;
            for (std::size_t i = 0; i < size * size; ++i) max_err = std::max(max_err, std::abs(scalar_out[i] - npu_out[i]));
            aver::verify(max_err < 1.0f, "Intel NPU FP16 MatMul 误差在半精度范围内");

            auto sess = rt.prepare_matmul_session(static_cast<std::uint32_t>(size),
                static_cast<std::uint32_t>(size), static_cast<std::uint32_t>(size), np::execution::npu_precision::fp16);
            np::execution::convert_f32_to_f16_bulk(lhs.data(), static_cast<std::uint16_t*>(sess.a_ptr()), size * size);
            np::execution::convert_f32_to_f16_bulk(rhs.data(), static_cast<std::uint16_t*>(sess.b_ptr()), size * size);
            rt.execute_session(sess); // warmup
            const double npu_ms = best_milliseconds([&] {
                rt.execute_session(sess);
                benchmark_sink += static_cast<const std::uint16_t*>(sess.c_ptr())[0];
            }, 10);
            log_row("Intel NPU FP16 GEMM (pinned)", size, scalar_ms, npu_ms, flops);
        }
    }
}

} // namespace

int main() {
    utils::console("===== swift-matrix 性能基准测试 (CPU AVX2+FMA & Intel NPU) =====\n").wait();
    utils::console("SIMD double width = {}, float width = {}\n", np::simd_width_double, np::simd_width_float).wait();
    utils::console("hardware threads = {}\n", std::thread::hardware_concurrency()).wait();

    benchmark_elementwise();
    benchmark_dot();
    benchmark_cpu_gemm();
    benchmark_intel_npu_gemm();

    utils::console("\nbenchmark sink = {:.6g}\n", static_cast<double>(benchmark_sink)).wait();
    utils::console("===== benchmark finished =====\n").wait();
    return 0;
}
