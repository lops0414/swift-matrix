#include <np/mat_view.hpp>
#include <np/compat/view_algorithms.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;
alignas(64) volatile double sink = 0.0;

double scalar_sum(std::span<const double> data) {
    volatile double result = 0.0;
    for (double value : data) result = result + value;
    return result;
}

double scalar_dot(std::span<const double> lhs, std::span<const double> rhs) {
    volatile double result = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) result = result + lhs[i] * rhs[i];
    return result;
}

template <class Fn>
double best_ms(Fn&& fn, int samples = 3) {
    double best = std::numeric_limits<double>::max();
    for (int sample = 0; sample < samples; ++sample) {
        const auto start = clock_type::now();
        fn();
        best = std::min(best, std::chrono::duration<double, std::milli>(clock_type::now() - start).count());
    }
    return best;
}

} // namespace

int main() {
    constexpr std::size_t n = 32'000'000;
    np::Mat<double> lhs(std::vector<std::size_t>{ n }, 1.0);
    np::Mat<double> rhs(std::vector<std::size_t>{ n }, 2.0);
    np::MatView<double> lhs_view(lhs);
    np::MatView<double> rhs_view(rhs);

    utils::console("===== MatView high-performance kernels =====\n").wait();
    utils::console("elements = {}, contiguous = {}\n", n, lhs_view.is_contiguous()).wait();

    aver::verify(std::abs(np::compat::sum(lhs_view) - static_cast<double>(n)) < 1e-6, "view sum correctness");
    aver::verify(std::abs(np::compat::dot(lhs_view, rhs_view) - 2.0 * static_cast<double>(n)) < 1e-6,
        "view dot correctness");

    const double scalar_sum_ms = best_ms([&] { sink += scalar_sum(lhs_view.data()); });
    const double view_sum_ms = best_ms([&] { sink += np::compat::sum(lhs_view); });
    const double scalar_dot_ms = best_ms([&] { sink += scalar_dot(lhs_view.data(), rhs_view.data()); });
    const double view_dot_ms = best_ms([&] { sink += np::compat::dot(lhs_view, rhs_view); });

    utils::console("sum: scalar {:.3f} ms / MatView {:.3f} ms / {:.2f}x\n",
        scalar_sum_ms, view_sum_ms, scalar_sum_ms / view_sum_ms).wait();
    utils::console("dot: scalar {:.3f} ms / MatView {:.3f} ms / {:.2f}x\n",
        scalar_dot_ms, view_dot_ms, scalar_dot_ms / view_dot_ms).wait();

    np::Mat<double> strided_owner = np::Mat<double>::arange(0.0, static_cast<double>(2 * n), 1.0);
    np::MatView<double> strided(strided_owner);
    np::MatView<double> even = strided.slice(0, 2 * n, 2);
    const double strided_sum = np::compat::sum(even);
    const double expected = static_cast<double>(n) * static_cast<double>(n - 1);
    aver::verify(std::abs(strided_sum - expected) < 1e-6, "strided view sum correctness");
    utils::console("strided sum = {:.6g}, contiguous = {}\n", strided_sum, even.is_contiguous()).wait();

    utils::console("sink = {:.6g}\n", static_cast<double>(sink)).wait();
    return 0;
}