#include <np/matrix.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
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

// Scalar reference kernels. The volatile accumulator / no-vector pragma stops
// the compiler from turning the "baseline" into the accelerated version.
double scalar_dot(const double* lhs, const double* rhs, std::size_t n) {
    volatile double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) sum = sum + lhs[i] * rhs[i];
    return sum;
}

void scalar_add(const double* lhs, const double* rhs, double* out, std::size_t n) {
    NP_BENCH_NO_VECTOR
        for (std::size_t i = 0; i < n; ++i) out[i] = lhs[i] + rhs[i];
}

void scalar_matmul(const double* lhs, const double* rhs, double* out,
    std::size_t m, std::size_t n, std::size_t p) {
    std::fill(out, out + m * p, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            const double lhs_value = lhs[i * n + k];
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
    utils::console("\n{:<30} {:>10} {:>14} {:>14} {:>10}\n",
        std::string_view("benchmark"), std::string_view("size"),
        std::string_view("scalar (ms)"), std::string_view("np::Mat (ms)"),
        std::string_view("speedup")).wait();
}

void log_row(std::string_view label, std::size_t size, double scalar_ms, double np_ms) {
    utils::console("{:<30} {:>10} {:>14.3f} {:>14.3f} {:>9.2f}x\n",
        label, size, scalar_ms, np_ms, scalar_ms / np_ms).wait();
}

void benchmark_elementwise() {
    utils::console("\n===== element-wise add: scalar vs np::Mat =====\n").wait();
    log_header();
    for (const std::size_t n : { std::size_t{200'000}, std::size_t{1'000'000}, std::size_t{8'000'000}, std::size_t{32'000'000} }) {
        std::vector<double> lhs(n, 1.0);
        std::vector<double> rhs(n, 2.0);
        std::vector<double> scalar_out(n, 0.0);
        np::Mat<double> mat_lhs(std::array<std::size_t, 1>{n}, 1.0);
        np::Mat<double> mat_rhs(std::array<std::size_t, 1>{n}, 2.0);
        np::Mat<double> mat_out = np::Mat<double>::uninitialized(std::array<std::size_t, 1>{n});

        scalar_add(lhs.data(), rhs.data(), scalar_out.data(), n);
        np::detail::dense_add(mat_lhs.dense_data.data(), mat_rhs.dense_data.data(), mat_out.dense_data.data(), n);
        aver::verify(scalar_out[0] == mat_out[0] && scalar_out[n - 1] == mat_out[n - 1],
            "element-wise SIMD result matches scalar reference");

        const double scalar_ms = best_milliseconds([&] {
            scalar_add(lhs.data(), rhs.data(), scalar_out.data(), n);
            benchmark_sink += scalar_out[0] + scalar_out[n - 1];
            });
        const double np_ms = best_milliseconds([&] {
            np::detail::dense_add(mat_lhs.dense_data.data(), mat_rhs.dense_data.data(),
                mat_out.dense_data.data(), n);
            benchmark_sink += mat_out[0] + mat_out[n - 1];
            });
        log_row(n < 262'144 ? "add (SIMD, single thread)" : "add (SIMD + parallel)", n, scalar_ms, np_ms);
    }
}

void benchmark_dot() {
    utils::console("\n===== dot product: scalar vs np::Mat =====\n").wait();
    log_header();
    for (const std::size_t n : { std::size_t{200'000}, std::size_t{1'000'000}, std::size_t{8'000'000}, std::size_t{32'000'000} }) {
        std::vector<double> lhs(n, 1.0);
        std::vector<double> rhs(n, 2.0);
        np::Mat<double> mat_lhs(std::array<std::size_t, 1>{n}, 1.0);
        np::Mat<double> mat_rhs(std::array<std::size_t, 1>{n}, 2.0);

        const double scalar_result = scalar_dot(lhs.data(), rhs.data(), n);
        const double np_result = mat_lhs.dot(mat_rhs);
        aver::verify(std::abs(scalar_result - np_result) < 1e-6, "dot SIMD result matches scalar reference");

        const double scalar_ms = best_milliseconds([&] {
            benchmark_sink += scalar_dot(lhs.data(), rhs.data(), n);
            });
        const double np_ms = best_milliseconds([&] {
            benchmark_sink += mat_lhs.dot(mat_rhs);
            });
        log_row(n < 262'144 ? "dot (SIMD, single thread)" : "dot (SIMD + parallel)", n, scalar_ms, np_ms);
    }
}

void benchmark_matmul() {
    utils::console("\n===== matrix multiplication: scalar vs np::Mat =====\n").wait();
    log_header();
    for (const std::size_t size : { std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512} }) {
        std::vector<double> lhs(size * size, 1.0);
        std::vector<double> rhs(size * size, 2.0);
        std::vector<double> scalar_out(size * size, 0.0);
        np::Mat<double> mat_lhs(std::array<std::size_t, 2>{size, size}, 1.0);
        np::Mat<double> mat_rhs(std::array<std::size_t, 2>{size, size}, 2.0);
        const auto prepared_rhs = mat_rhs.prepare_matmul_rhs<double>();
        np::Mat<double> mat_out = np::Mat<double>::uninitialized(std::array<std::size_t, 2>{size, size});

        scalar_matmul(lhs.data(), rhs.data(), scalar_out.data(), size, size, size);
        mat_lhs.matmul_into(prepared_rhs, mat_out);
        aver::verify(std::abs(scalar_out[0] - mat_out[0]) < 1e-9 &&
            std::abs(scalar_out[size * size - 1] - mat_out[size * size - 1]) < 1e-9,
            "matmul SIMD result matches scalar reference");

        const double scalar_ms = best_milliseconds([&] {
            scalar_matmul(lhs.data(), rhs.data(), scalar_out.data(), size, size, size);
            benchmark_sink += scalar_out[0] + scalar_out[size * size - 1];
            });
        const double np_ms = best_milliseconds([&] {
            mat_lhs.matmul_into(prepared_rhs, mat_out);
            benchmark_sink += mat_out.dense_data[0] + mat_out.dense_data[size * size - 1];
            });
        log_row(size < 128 ? "matmul (blocked, single thread)" : "matmul (blocked + parallel)",
            size, scalar_ms, np_ms);
    }
}

} // namespace

int main() {
    utils::console("===== np::Mat acceleration benchmark =====\n").wait();
    utils::console("SIMD double width = {}\n", np::detail::simd_traits<double>::vec_size).wait();
    utils::console("hardware threads = {}\n", std::thread::hardware_concurrency()).wait();
    utils::console("note: the scalar baseline is compiled with vectorization disabled and a volatile accumulator.\n").wait();

    benchmark_elementwise();
    benchmark_dot();
    benchmark_matmul();

    utils::console("\nbenchmark sink = {:.6g}\n", static_cast<double>(benchmark_sink)).wait();
    utils::console("===== benchmark finished =====\n").wait();
    return 0;
}