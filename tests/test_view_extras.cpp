#include <np/compat/view_extras.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

using np::Complex;
using np::Mat;
using np::MatView;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_counts_and_selection() {
    log_title("bincount / histogram / take / partition");
    Mat<int> counts_source = { 1, 1, 2, 4 };
    MatView<int> counts_view(counts_source);
    const Mat<std::size_t> counts = np::compat::bincount(counts_view);
    aver::verify(counts.size() == 5 && counts[1] == 2, "np::compat::bincount(MatView)");

    Mat<double> histogram_source = { 0.0, 1.0, 2.0, 3.0 };
    const np::compat::HistogramResult histogram = np::compat::histogram(MatView<double>(histogram_source), 4);
    aver::verify(histogram.counts.size() == 4, "np::compat::histogram(MatView)");

    Mat<double> take_source = { 10.0, 20.0, 30.0 };
    Mat<std::size_t> indices = { 2, 0 };
    const Mat<double> taken = np::compat::take(MatView<double>(take_source), indices);
    aver::verify(taken[0] == 30.0 && taken[1] == 10.0, "np::compat::take(MatView)");

    Mat<double> partition_source = { 3.0, 1.0, 2.0 };
    const Mat<double> partitioned = np::compat::partition(MatView<double>(partition_source), 1);
    aver::verify(partitioned[1] == 2.0, "np::compat::partition(MatView)");
}

void test_signals_and_sets() {
    log_title("convolve / setdiff / block / einsum");
    Mat<double> signal = { 1.0, 2.0 };
    Mat<double> kernel = { 1.0, 1.0 };
    const Mat<double> convolved = np::compat::convolve(MatView<double>(signal), MatView<double>(kernel));
    aver::verify(convolved.size() == 3 && convolved[0] == 1.0 && convolved[1] == 3.0, "np::compat::convolve(MatView)");
    Mat<int> left = { 1, 2, 3 };
    Mat<int> right = { 2 };
    const Mat<int> difference = np::compat::setdiff1d(MatView<int>(left), MatView<int>(right));
    aver::verify(difference.size() == 2 && difference[1] == 3, "np::compat::setdiff1d(MatView)");

    Mat<double> a = { { 1.0 } };
    Mat<double> b = { { 2.0 } };
    const Mat<double> block_matrix = np::compat::block<double>({ { MatView<double>(a), MatView<double>(b) } });
    aver::verify(block_matrix.shape[1] == 2 && block_matrix[1] == 2.0, "np::compat::block(MatView)");

    const Mat<double> einsum_result = np::compat::einsum("ij,jk->ik",
        std::vector<MatView<double>>{ MatView<double>(a), MatView<double>(b) });
    aver::verify(einsum_result[0] == 2.0, "np::compat::einsum(MatView)");
}

void test_unique_and_diagonal() {
    log_title("unique / sort_complex / fill_diagonal");
    Mat<int> source = { 1, 1, 2 };
    const auto unique = np::compat::unique_all(MatView<int>(source));
    aver::verify(unique.values.size() == 2 && unique.counts[0] == 2, "np::compat::unique_all(MatView)");

    Mat<Complex> complex_values = { Complex(2.0, 1.0), Complex(1.0, 2.0) };
    const Mat<Complex> sorted = np::compat::sort_complex(MatView<Complex>(complex_values));
    aver::verify(sorted[0].real_part == 1.0 && sorted[1].real_part == 2.0, "np::compat::sort_complex(MatView)");

    Mat<double> diagonal = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    MatView<double> diagonal_view(diagonal);
    np::compat::fill_diagonal(diagonal_view, 9.0);
    aver::verify(diagonal[0] == 9.0 && diagonal[3] == 9.0, "np::compat::fill_diagonal(MatView)");
}

} // namespace

int main() {
    utils::console("===== np::compat view_extras tests =====\n").wait();
    test_counts_and_selection();
    test_signals_and_sets();
    test_unique_and_diagonal();
    utils::console("\n===== ALL view_extras TESTS PASSED =====\n").wait();
    return 0;
}