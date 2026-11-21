import np;

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

void test_counts_and_interpolation() {
    log_title("bincount / digitize / interp / histogram");
    const Mat<std::size_t> counts = np::compat::bincount(Mat<int>{ 1, 1, 2, 4 });
    aver::verify(counts.size() == 5 && counts[1] == 2 && counts[2] == 1 && counts[4] == 1, "np::compat::bincount");

    const Mat<std::size_t> bins = np::compat::digitize(Mat<double>{ 0.5, 1.5, 2.5 }, Mat<double>{ 0.0, 1.0, 2.0, 3.0 });
    aver::verify(bins[0] == 1 && bins[1] == 2 && bins[2] == 3, "np::compat::digitize");

    const Mat<double> interpolated = np::compat::interp(Mat<double>{ 0.5, 1.5 }, Mat<double>{ 0.0, 1.0, 2.0 }, Mat<double>{ 0.0, 10.0, 20.0 });
    aver::verify(std::abs(interpolated[0] - 5.0) < 1e-12 && std::abs(interpolated[1] - 15.0) < 1e-12,
        "np::compat::interp");

    const np::compat::HistogramResult histogram = np::compat::histogram(Mat<double>{ 0.0, 1.0, 2.0, 3.0 }, 4);
    aver::verify(histogram.counts.size() == 4 && histogram.counts[0] == 1 && histogram.counts[3] == 1,
        "np::compat::histogram");
    const np::compat::Histogram2DResult histogram2d = np::compat::histogram2d(
        Mat<double>{ 0.0, 1.0 }, Mat<double>{ 0.0, 1.0 }, 2);
    aver::verify(histogram2d.counts.shape[0] == 2 && histogram2d.counts.shape[1] == 2 &&
        histogram2d.x_edges.size() == 3, "np::compat::histogram2d");
}

void test_selection() {
    log_title("piecewise / select / compress / extract");
    const Mat<double> input = { 1.0, 2.0, 3.0, 4.0 };
    const Mat<double> piecewise = np::compat::piecewise(input,
        { np::compat::less(input, 2.0), np::compat::greater(input, 3.0) },
        { Mat<double>(input.shape, -1.0), Mat<double>(input.shape, 10.0) });
    aver::verify(piecewise[0] == -1.0 && piecewise[2] == 0.0 && piecewise[3] == 10.0, "np::compat::piecewise");

    const Mat<double> selected = np::compat::select(
        { np::compat::less(input, 2.0), np::compat::greater(input, 3.0) },
        { Mat<double>(input.shape, -1.0), Mat<double>(input.shape, 10.0) }, 5.0);
    aver::verify(selected[0] == -1.0 && selected[1] == 5.0 && selected[3] == 10.0, "np::compat::select");

    const Mat<double> compressed = np::compat::compress(Mat<bool>{ true, false, true }, Mat<double>{ 1.0, 2.0, 3.0 });
    aver::verify(compressed.size() == 2 && compressed[0] == 1.0 && compressed[1] == 3.0, "np::compat::compress");

    const Mat<double> extracted = np::compat::extract(Mat<bool>{ true, false, true }, Mat<double>{ 1.0, 2.0, 3.0 });
    aver::verify(extracted.size() == 2 && extracted[1] == 3.0, "np::compat::extract");
}

void test_take_put() {
    log_title("take / put / putmask / place / fill_diagonal");
    const Mat<double> taken = np::compat::take(Mat<double>{ 10.0, 20.0, 30.0 }, Mat<std::size_t>{ 2, 0 });
    aver::verify(taken.size() == 2 && taken[0] == 30.0 && taken[1] == 10.0, "np::compat::take");

    const Mat<double> put_result = np::compat::put(Mat<double>{ 1.0, 2.0, 3.0 }, Mat<std::size_t>{ 0, 2 }, Mat<double>{ 9.0, 8.0 });
    aver::verify(put_result[0] == 9.0 && put_result[1] == 2.0 && put_result[2] == 8.0, "np::compat::put");

    const Mat<double> putmask_result = np::compat::putmask(Mat<double>{ 1.0, 2.0, 3.0 },
        Mat<bool>{ true, false, true }, Mat<double>{ 9.0 });
    aver::verify(putmask_result[0] == 9.0 && putmask_result[1] == 2.0 && putmask_result[2] == 9.0,
        "np::compat::putmask");

    const Mat<double> place_result = np::compat::place(Mat<double>{ 1.0, 2.0, 3.0, 4.0 },
        Mat<bool>{ true, false, true, false }, Mat<double>{ 8.0, 9.0 });
    aver::verify(place_result[0] == 8.0 && place_result[2] == 9.0 && place_result[3] == 4.0, "np::compat::place");

    Mat<double> diagonal = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    np::compat::fill_diagonal(diagonal, 5.0);
    aver::verify(diagonal[0] == 5.0 && diagonal[3] == 5.0 && diagonal[1] == 2.0, "np::compat::fill_diagonal");
}

void test_indices() {
    log_title("indices helpers");
    const Mat<std::size_t> unraveled = np::compat::unravel_index(Mat<int>{ 3 }, { 2, 2 });
    aver::verify(unraveled.shape[0] == 1 && unraveled.shape[1] == 2 && unraveled[0] == 1 && unraveled[1] == 1,
        "np::compat::unravel_index");
    const Mat<std::size_t> raveled = np::compat::ravel_multi_index(Mat<int>{ { 1, 1 } }, { 2, 2 });
    aver::verify(raveled.size() == 1 && raveled[0] == 3, "np::compat::ravel_multi_index");

    const auto [diag_rows, diag_cols] = np::compat::diag_indices(3);
    aver::verify(diag_rows.size() == 3 && diag_rows[2] == 2 && diag_cols[1] == 1, "np::compat::diag_indices");
    const auto [tril_rows, tril_cols] = np::compat::tril_indices(2);
    aver::verify(tril_rows.size() == 3 && tril_rows[0] == 0 && tril_rows[2] == 1 && tril_cols[2] == 1,
        "np::compat::tril_indices");
    const auto [triu_rows, triu_cols] = np::compat::triu_indices(2);
    aver::verify(triu_rows.size() == 3 && triu_rows[2] == 1 && triu_cols[2] == 1, "np::compat::triu_indices");
}

void test_functional() {
    log_title("fromfunction / apply_along_axis / vectorize / einsum");
    const Mat<int> generated = np::compat::fromfunction<int>(
        [](const std::vector<std::size_t>& coordinates) { return static_cast<int>(coordinates[0] * 10 + coordinates[1]); },
        { 2, 2 });
    aver::verify(generated[0] == 0 && generated[1] == 1 && generated[2] == 10 && generated[3] == 11,
        "np::compat::fromfunction");

    const Mat<double> matrix = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
    const Mat<double> row_sum = np::compat::apply_along_axis(
        [](const Mat<double>& slice) { return np::compat::sum(slice); }, 1, matrix);
    const Mat<double> column_sum = np::compat::apply_along_axis(
        [](const Mat<double>& slice) { return np::compat::sum(slice); }, 0, matrix);
    aver::verify(row_sum.size() == 2 && row_sum[0] == 6.0 && row_sum[1] == 15.0, "np::compat::apply_along_axis row");
    aver::verify(column_sum.size() == 3 && column_sum[0] == 5.0 && column_sum[2] == 9.0,
        "np::compat::apply_along_axis column");

    const auto doubled = np::compat::vectorize([](double value) { return value * 2.0; });
    const Mat<double> vectorized_values = doubled(Mat<double>{ 1.0, 2.0, 3.0 });
    aver::verify(vectorized_values[0] == 2.0 && vectorized_values[2] == 6.0, "np::compat::vectorize");

    const Mat<double> einsum_product = np::compat::einsum("ij,jk->ik",
        Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } },
        Mat<double>{ { 5.0, 6.0 }, { 7.0, 8.0 } });
    aver::verify(einsum_product.shape[0] == 2 && einsum_product[0] == 19.0 && einsum_product[3] == 50.0,
        "np::compat::einsum matmul");
    const Mat<double> einsum_dot = np::compat::einsum("i,i->",
        Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 });
    aver::verify(einsum_dot.size() == 1 && einsum_dot[0] == 11.0, "np::compat::einsum dot");
}

} // namespace

int main() {
    utils::console("===== np::compat extras tests (batch 5) =====\n").wait();

    test_counts_and_interpolation();
    test_selection();
    test_take_put();
    test_indices();
    test_functional();

    utils::console("\n===== ALL np::compat BATCH 5 TESTS PASSED =====\n").wait();
    return 0;
}
