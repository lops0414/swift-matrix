#include <np/compat/extras6.hpp>
#include <np/compat/extras3.hpp>
#include <np/compat/linalg.hpp>
#include <np/compat/random_extra.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_fromiter_and_unique_axis() {
    log_title("fromiter / unique_axis");
    const std::vector<int> values = { 3, 1, 2 };
    const Mat<int> generated = np::compat::fromiter<int>(values);
    aver::verify(generated.size() == 3 && generated[0] == 3 && generated[2] == 2, "np::compat::fromiter");

    const Mat<double> rows = { { 1.0, 2.0 }, { 3.0, 4.0 }, { 1.0, 2.0 } };
    const Mat<double> unique_rows = np::compat::unique_axis(rows, 0);
    aver::verify(unique_rows.shape[0] == 2 && unique_rows[0] == 1.0 && unique_rows[2] == 3.0,
        "np::compat::unique_axis rows");
    const Mat<double> unique_columns = np::compat::unique_axis(rows.transpose(), 0);
    aver::verify(unique_columns.shape[0] == 2, "np::compat::unique_axis columns");
}

void test_histogramdd_3d() {
    log_title("histogramdd 3-D");
    const Mat<double> x = { 0.0, 0.5, 1.0, 1.5 };
    const Mat<double> y = { 0.0, 0.5, 1.0, 1.5 };
    const Mat<double> z = { 0.0, 0.5, 1.0, 1.5 };
    const np::compat::HistogramDDResult result = np::compat::histogramdd(std::vector<Mat<double>>{ x, y, z }, 2);
    aver::verify(result.counts.shape.size() == 3 && result.counts.shape[0] == 2 &&
        result.counts.shape[1] == 2 && result.counts.shape[2] == 2, "np::compat::histogramdd shape");
    aver::verify(result.edges.size() == 3 && result.edges[0].size() == 3, "np::compat::histogramdd edges");
    std::size_t total = 0;
    for (std::size_t i = 0; i < result.counts.size(); ++i) total += result.counts.dense_data[i];
    aver::verify(total == 4, "np::compat::histogramdd total");
}

void test_norm_orders_and_bytes() {
    log_title("norm orders / bytes");
    const Mat<double> matrix = { { 3.0, 0.0 }, { 4.0, 0.0 } };
    aver::verify(close(np::compat::norm(matrix), 5.0), "np::compat::norm fro default");
    aver::verify(close(np::compat::norm(matrix, "fro"), 5.0), "np::compat::norm fro string");
    aver::verify(close(np::compat::norm(matrix, "2"), 5.0), "np::compat::norm spectral");
    aver::verify(close(np::compat::norm(matrix, "nuc"), 5.0), "np::compat::norm nuclear");
    aver::verify(close(np::compat::norm(matrix, "1"), 7.0), "np::compat::norm 1");
    aver::verify(close(np::compat::norm(matrix, "inf"), 4.0), "np::compat::norm inf");

    np::compat::seed(1357);
    const Mat<int> bytes = np::compat::bytes<int>(16);
    aver::verify(bytes.size() == 16, "np::compat::bytes");
}

} // namespace

int main() {
    utils::console("===== np::compat extras6 tests =====\n").wait();
    test_fromiter_and_unique_axis();
    test_histogramdd_3d();
    test_norm_orders_and_bytes();
    utils::console("\n===== ALL np::compat EXTRAS6 TESTS PASSED =====\n").wait();
    return 0;
}