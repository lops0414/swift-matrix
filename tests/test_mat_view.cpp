#include <np/mat_view.hpp>
#include <np/compat/view_algorithms.hpp>
#include <np/compat/math.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cstddef>
#include <span>
#include <string_view>

using np::Mat;
using np::MatView;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

void test_contiguous_view() {
    log_title("contiguous std::span view");
    Mat<double> owner = { 1.0, 2.0, 3.0, 4.0 };
    MatView<double> view(owner);
    view[1] = 20.0;
    aver::verify(owner[1] == 20.0, "MatView writes through std::span");
    aver::verify(view.size() == 4 && view.ndim() == 1, "MatView size/ndim");
    aver::verify(view.is_contiguous(), "MatView contiguous");

    std::span<double> direct = owner.data_span();
    direct[0] = 10.0;
    aver::verify(owner[0] == 10.0, "Mat::data_span is a non-owning std::span");

    Mat<double> copy = view.to_owned();
    view[2] = 30.0;
    aver::verify(owner[2] == 30.0 && copy[2] == 3.0, "MatView::to_owned copies");
}

void test_strided_and_transposed_view() {
    log_title("strided / transposed view");
    Mat<double> owner = { 1.0, 2.0, 3.0, 4.0 };
    MatView<double> view(owner);
    MatView<double> even = view.slice(0, 4, 2);
    aver::verify(even.size() == 2 && even[0] == 1.0 && even[1] == 3.0, "MatView::slice step");
    even[1] = 33.0;
    aver::verify(owner[2] == 33.0, "strided view writes owner");

    Mat<double> matrix = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
    MatView<double> matrix_view(matrix);
    MatView<double> transposed = matrix_view.transpose();
    aver::verify(transposed.shape()[0] == 3 && transposed.shape()[1] == 2, "MatView::transpose shape");
    transposed(1, 0) = 99.0;
    aver::verify(matrix[1] == 99.0, "transposed view writes owner");
    aver::verify(transposed(0, 1) == 4.0, "transposed view reads owner");
}

void test_subview() {
    log_title("subview");
    Mat<double> matrix = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
    MatView<double> view(matrix);
    MatView<double> sub = view.subview({ 1, 1 }, { 1, 2 });
    aver::verify(sub.size() == 2 && sub[0] == 5.0 && sub[1] == 6.0, "MatView::subview");
    sub[0] = 50.0;
    aver::verify(matrix[4] == 50.0, "subview writes owner");
}

void test_simd_parallel_view_kernels() {
    log_title("contiguous / strided sum and dot");
    Mat<double> large(std::vector<std::size_t>{ 1'000'000 }, 1.0);
    MatView<double> large_view(large);
    aver::verify(large_view.is_contiguous(), "large view contiguous");
    aver::verify(np::compat::sum(large_view) == 1'000'000.0, "MatView contiguous SIMD sum");
    aver::verify(np::compat::mean(large_view) == 1.0, "MatView contiguous SIMD mean");

    Mat<double> multiplier(std::vector<std::size_t>{ 1'000'000 }, 2.0);
    MatView<double> multiplier_view(multiplier);
    aver::verify(np::compat::dot(large_view, multiplier_view) == 2'000'000.0,
        "MatView contiguous SIMD dot");

    Mat<double> small_values = { 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 };
    MatView<double> small_view(small_values);
    MatView<double> even = small_view.slice(0, 10, 2);
    aver::verify(!even.is_contiguous(), "strided view not contiguous");
    aver::verify(np::compat::sum(even) == 20.0, "MatView strided sum");
    aver::verify(np::compat::dot(even, even) == 120.0, "MatView strided dot");

    Mat<double> owned = even.to_owned();
    aver::verify(owned[0] == 0.0 && owned[4] == 8.0 && owned.size() == 5, "MatView strided to_owned");
}
void test_math_on_views() {
    log_title("math functions accept MatView");
    Mat<double> owner = { 0.0, 1.0, 2.0, 3.0 };
    MatView<double> view(owner);

    const Mat<double> sines = np::compat::sin(view);
    aver::verify(sines.size() == 4 && std::abs(sines[2] - std::sin(2.0)) < 1e-12,
        "np::compat::sin(MatView)");
    const Mat<double> shifted = np::compat::add(view, 10.0);
    aver::verify(shifted[0] == 10.0 && shifted[3] == 13.0, "np::compat::add(MatView, scalar)");
    const Mat<double> summed = np::compat::add(view, view);
    aver::verify(summed[0] == 0.0 && summed[3] == 6.0, "np::compat::add(MatView, MatView)");
    const Mat<bool> less = np::compat::less(view, 2.0);
    aver::verify(less[0] && less[1] && !less[2], "np::compat::less(MatView, scalar)");
    const Mat<double> squares = np::compat::square(view);
    aver::verify(squares[0] == 0.0 && squares[3] == 9.0, "np::compat::square(MatView)");

    MatView<double> even = view.slice(0, 4, 2);
    const Mat<double> strided = np::compat::exp(even);
    aver::verify(strided.size() == 2 && std::abs(strided[1] - std::exp(2.0)) < 1e-12,
        "np::compat::exp(strided MatView)");
}
void test_view_reductions() {
    log_title("reductions accept MatView");
    Mat<double> owner = { 1.0, 2.0, 3.0, 4.0 };
    MatView<double> view(owner);
    aver::verify(np::compat::prod(view) == 24.0, "np::compat::prod(MatView)");
    aver::verify(np::compat::min(view) == 1.0 && np::compat::max(view) == 4.0, "np::compat::min/max(MatView)");
    aver::verify(np::compat::argmin(view) == 0 && np::compat::argmax(view) == 3, "np::compat::argmin/argmax(MatView)");
    aver::verify(np::compat::count_nonzero(view) == 4, "np::compat::count_nonzero(MatView)");
    aver::verify(np::compat::ptp(view) == 3.0, "np::compat::ptp(MatView)");
    aver::verify(std::abs(np::compat::var(view) - 1.25) < 1e-12, "np::compat::var(MatView)");
    aver::verify(std::abs(np::compat::stddev(view) - std::sqrt(1.25)) < 1e-12, "np::compat::stddev(MatView)");
    aver::verify(np::compat::cumsum(view)[3] == 10.0, "np::compat::cumsum(MatView)");
    aver::verify(np::compat::cumprod(view)[3] == 24.0, "np::compat::cumprod(MatView)");

    Mat<double> flags = { 1.0, 0.0, 1.0 };
    MatView<double> flag_view(flags);
    aver::verify(!np::compat::all(flag_view) && np::compat::any(flag_view), "np::compat::all/any(MatView)");
}
} // namespace

int main() {
    utils::console("===== np::MatView std::span tests =====\n").wait();

    test_contiguous_view();
    test_strided_and_transposed_view();
    test_subview();
    test_simd_parallel_view_kernels();
    test_math_on_views();
    test_view_reductions();

    utils::console("\n===== ALL MatView TESTS PASSED =====\n").wait();
    return 0;
}