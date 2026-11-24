import np;

#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>
#include <string>
#include <utils/aver.hpp>
#include <utils/console.hpp>
#include <vector>

namespace extras_batch1 {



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

int batch1_main() {
    utils::console("===== np::compat extras tests (batch 5) =====\n").wait();

    test_counts_and_interpolation();
    test_selection();
    test_take_put();
    test_indices();
    test_functional();

    utils::console("\n===== ALL np::compat BATCH 5 TESTS PASSED =====\n").wait();
    return 0;
}
} // namespace extras_batch1

namespace extras_batch2 {



using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_arrays_extra() {
    log_title("partition / choose / convolution / cross");
    const Mat<double> values = { 3.0, 1.0, 2.0 };
    const Mat<double> partitioned = np::compat::partition(values, 1);
    aver::verify(partitioned.size() == 3 && partitioned[1] == 2.0, "np::compat::partition");
    const Mat<std::size_t> argpartition = np::compat::argpartition(values, 1);
    aver::verify(argpartition.size() == 3 && values.dense_data[argpartition[1]] == 2.0, "np::compat::argpartition");

    const Mat<double> chosen = np::compat::choose(Mat<int>{ 0, 1, 0 },
        { Mat<double>(std::vector<std::size_t>{ 3 }, 0.0), Mat<double>(std::vector<std::size_t>{ 3 }, 10.0) });
    aver::verify(chosen[0] == 0.0 && chosen[1] == 10.0 && chosen[2] == 0.0, "np::compat::choose");

    const Mat<double> full = np::compat::convolve(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 1.0, 1.0 }, "full");
    aver::verify(full.size() == 3 && full[0] == 1.0 && full[1] == 3.0 && full[2] == 2.0, "np::compat::convolve");
    const Mat<double> same = np::compat::convolve(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 1.0, 1.0 }, "same");
    aver::verify(same.size() == 2 && close(same[1], 3.0), "np::compat::convolve same");
    const Mat<double> valid = np::compat::convolve(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 1.0, 1.0 }, "valid");
    aver::verify(valid.size() == 1 && close(valid[0], 3.0), "np::compat::convolve valid");
    const Mat<double> correlated = np::compat::correlate(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 1.0, 1.0 }, "full");
    aver::verify(correlated.size() == 3 && close(correlated[0], 1.0) && close(correlated[2], 2.0),
        "np::compat::correlate");

    const Mat<double> crossed = np::compat::cross(Mat<double>{ 1.0, 0.0, 0.0 }, Mat<double>{ 0.0, 1.0, 0.0 });
    aver::verify(crossed.size() == 3 && close(crossed[2], 1.0) && close(crossed[0], 0.0), "np::compat::cross");
}

void test_sequence_helpers() {
    log_title("cumulative / ediff / frexp / modf / resize / rollaxis");
    const Mat<double> cumulative_sum = np::compat::cumulative_sum(Mat<double>{ 1.0, 2.0, 3.0 });
    const Mat<double> cumulative_prod = np::compat::cumulative_prod(Mat<double>{ 1.0, 2.0, 3.0 });
    aver::verify(cumulative_sum[2] == 6.0 && cumulative_prod[2] == 6.0, "np::compat::cumulative_sum/prod");

    const Mat<double> differences = np::compat::ediff1d(Mat<double>{ 1.0, 3.0, 6.0 });
    aver::verify(differences.size() == 2 && differences[0] == 2.0 && differences[1] == 3.0, "np::compat::ediff1d");

    const auto [mantissa, exponent] = np::compat::frexp(Mat<double>{ 8.0 });
    const Mat<double> restored = np::compat::ldexp(mantissa, exponent);
    aver::verify(close(mantissa[0], 0.5) && exponent[0] == 4 && close(restored[0], 8.0), "np::compat::frexp/ldexp");

    const auto [fractional, integral] = np::compat::modf(Mat<double>{ 2.75 });
    aver::verify(close(fractional[0], 0.75) && close(integral[0], 2.0), "np::compat::modf");

    const Mat<double> resized = np::compat::resize(Mat<double>{ 1.0, 2.0, 3.0 }, { 2, 3 });
    aver::verify(resized.shape[0] == 2 && resized.shape[1] == 3 && resized[5] == 3.0, "np::compat::resize");

    const Mat<double> rolled = np::compat::rollaxis(Mat<double>(std::vector<std::size_t>{ 2, 3, 4 }, 1.0), 2, 0);
    aver::verify(rolled.shape[0] == 4 && rolled.shape[1] == 2 && rolled.shape[2] == 3, "np::compat::rollaxis");
}

void test_set_and_indexing() {
    log_title("set operations / take_along_axis / histogram_bin_edges");
    const Mat<bool> membership = np::compat::isin(Mat<int>{ 1, 3 }, Mat<int>{ 2, 3 });
    aver::verify(!membership[0] && membership[1], "np::compat::isin");

    const Mat<int> difference = np::compat::setdiff1d(Mat<int>{ 1, 2, 3 }, Mat<int>{ 2 });
    const Mat<int> intersection = np::compat::intersect1d(Mat<int>{ 1, 2, 3 }, Mat<int>{ 2, 4 });
    const Mat<int> union_values = np::compat::union1d(Mat<int>{ 1, 2 }, Mat<int>{ 2, 3 });
    const Mat<int> symmetric_difference = np::compat::setxor1d(Mat<int>{ 1, 2, 3 }, Mat<int>{ 2, 4 });
    aver::verify(difference.size() == 2 && difference[0] == 1 && difference[1] == 3, "np::compat::setdiff1d");
    aver::verify(intersection.size() == 1 && intersection[0] == 2, "np::compat::intersect1d");
    aver::verify(union_values.size() == 3 && union_values[2] == 3, "np::compat::union1d");
    aver::verify(symmetric_difference.size() == 3 && symmetric_difference[0] == 1 && symmetric_difference[2] == 4,
        "np::compat::setxor1d");

    const Mat<double> matrix = { { 10.0, 20.0, 30.0 }, { 40.0, 50.0, 60.0 } };
    const Mat<std::size_t> indices = { { 2, 0, 1 }, { 0, 1, 2 } };
    const Mat<double> taken = np::compat::take_along_axis(matrix, indices, 1);
    aver::verify(taken[0] == 30.0 && taken[1] == 10.0 && taken[5] == 60.0, "np::compat::take_along_axis");
    const Mat<double> put = np::compat::put_along_axis(matrix, indices, Mat<double>(matrix.shape, 0.0), 1);
    aver::verify(put[0] == 0.0 && put[2] == 0.0 && put[3] == 0.0, "np::compat::put_along_axis");

    const Mat<double> edges = np::compat::histogram_bin_edges(Mat<double>{ 0.0, 1.0, 2.0 }, 2);
    aver::verify(edges.size() == 3 && close(edges[0], 0.0) && close(edges[2], 2.0), "np::compat::histogram_bin_edges");
    const std::vector<std::string> path = np::compat::einsum_path("ij,jk->ik");
    aver::verify(!path.empty() && path[0] == "ij,jk->ik", "np::compat::einsum_path");
}

void test_random_extra() {
    log_title("random distributions (extra)");
    np::compat::seed(98765);
    const Mat<double> weibull = np::compat::weibull<double>(2.0, 1.0, { 1024 });
    const Mat<double> pareto = np::compat::pareto<double>(2.0, { 1024 });
    const Mat<int> geometric = np::compat::geometric<int>(0.5, { 1024 });
    const Mat<double> gumbel = np::compat::gumbel<double>(0.0, 1.0, { 1024 });
    const Mat<double> laplace = np::compat::laplace<double>(0.0, 1.0, { 1024 });
    const Mat<double> cauchy = np::compat::cauchy<double>(0.0, 1.0, { 1024 });
    const Mat<double> standard_cauchy = np::compat::standard_cauchy<double>({ 1024 });
    const Mat<double> standard_exponential = np::compat::standard_exponential<double>({ 1024 });
    const Mat<double> standard_gamma = np::compat::standard_gamma<double>(2.0, { 1024 });
    const Mat<double> standard_t = np::compat::standard_t<double>(5.0, { 1024 });
    const Mat<double> triangular = np::compat::triangular<double>(0.0, 0.5, 1.0, { 1024 });
    const Mat<double> power = np::compat::power<double>(2.0, { 1024 });
    const Mat<int> hypergeometric = np::compat::hypergeometric<int>(10, 20, 5, { 1024 });
    const Mat<int> negative_binomial = np::compat::negative_binomial<int>(5, 0.5, { 1024 });
    const Mat<int> multinomial = np::compat::multinomial<int>(10, { 0.2, 0.3, 0.5 }, 128);
    const Mat<double> dirichlet = np::compat::dirichlet<double>({ 1.0, 2.0, 3.0 }, 128);

    aver::verify(weibull.size() == 1024 && pareto.size() == 1024, "np::compat::weibull/pareto");
    aver::verify(geometric.size() == 1024, "np::compat::geometric");
    aver::verify(gumbel.size() == 1024 && laplace.size() == 1024 && cauchy.size() == 1024,
        "np::compat::gumbel/laplace/cauchy");
    aver::verify(standard_cauchy.size() == 1024 && standard_exponential.size() == 1024 &&
        standard_gamma.size() == 1024 && standard_t.size() == 1024, "np::compat::standard distributions");
    aver::verify(triangular.size() == 1024 && power.size() == 1024, "np::compat::triangular/power");
    aver::verify(hypergeometric.size() == 1024 && negative_binomial.size() == 1024,
        "np::compat::hypergeometric/negative_binomial");
    aver::verify(multinomial.shape[0] == 128 && multinomial.shape[1] == 3, "np::compat::multinomial");
    aver::verify(dirichlet.shape[0] == 128 && dirichlet.shape[1] == 3 && close(dirichlet[0] + dirichlet[1] + dirichlet[2], 1.0),
        "np::compat::dirichlet");

    const Mat<double> mean = { 1.0, 2.0 };
    const Mat<double> covariance = { { 1.0, 0.0 }, { 0.0, 4.0 } };
    const Mat<double> multivariate = np::compat::multivariate_normal(mean, covariance, 256);
    aver::verify(multivariate.shape[0] == 256 && multivariate.shape[1] == 2, "np::compat::multivariate_normal");

    np::compat::Generator generator(1234);
    const Mat<double> generated_random = generator.random({ 64 });
    const Mat<double> generated_normal = generator.normal(0.0, 1.0, { 64 });
    const Mat<int> generated_integers = generator.integers(0, 10, { 64 });
    aver::verify(generated_random.size() == 64 && generated_normal.size() == 64 && generated_integers.size() == 64,
        "np::compat::Generator");
    const Mat<double> default_values = np::compat::default_rng(99).random({ 16 });
    aver::verify(default_values.size() == 16, "np::compat::default_rng");
}

void test_poly1d() {
    log_title("poly1d / polyvalfromroots");
    const np::compat::poly1d polynomial({ 1.0, -2.0, 1.0 });
    aver::verify(polynomial.order() == 2 && polynomial.size() == 3, "np::compat::poly1d size/order");
    aver::verify(close(polynomial(2.0), 1.0), "np::compat::poly1d call");
    const np::compat::poly1d derivative = polynomial.deriv();
    const np::compat::poly1d integral = polynomial.integ();
    aver::verify(close(derivative(2.0), 2.0), "np::compat::poly1d deriv");
    aver::verify(close(integral(0.0), 0.0), "np::compat::poly1d integ");
    const Mat<np::Complex> roots = polynomial.roots();
    aver::verify(roots.size() == 2 && close(roots[0].real_part, 1.0, 1e-6), "np::compat::poly1d roots");

    const Mat<double> values = np::compat::polyvalfromroots(Mat<double>{ 0.0, 1.0, 2.0 },
        Mat<np::Complex>{ np::Complex(1.0, 0.0), np::Complex(1.0, 0.0) });
    aver::verify(close(values[0], 1.0) && close(values[1], 0.0), "np::compat::polyvalfromroots");
}

} // namespace

int batch2_main() {
    utils::console("===== np::compat extras2 tests (batch 6) =====\n").wait();

    test_arrays_extra();
    test_sequence_helpers();
    test_set_and_indexing();
    test_random_extra();
    test_poly1d();

    utils::console("\n===== ALL np::compat BATCH 6 TESTS PASSED =====\n").wait();
    return 0;
}
} // namespace extras_batch2

namespace extras_batch3 {



using np::Complex;
using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_bits_and_spacing() {
    log_title("packbits / unpackbits / spacing / sort_complex");
    const Mat<int> packed = np::compat::packbits(Mat<int>{ 1, 0, 1, 0, 0, 0, 0, 0 });
    aver::verify(packed.size() == 1 && packed[0] == static_cast<int>(0xA0), "np::compat::packbits");
    const Mat<int> unpacked = np::compat::unpackbits(packed, 8);
    aver::verify(unpacked.size() == 8 && unpacked[0] == 1 && unpacked[1] == 0 && unpacked[2] == 1,
        "np::compat::unpackbits");

    const Mat<double> spacings = np::compat::spacing(Mat<double>{ 1.0, 1000.0 });
    aver::verify(spacings[0] > 0.0 && spacings[1] > spacings[0], "np::compat::spacing");

    const Mat<Complex> sorted = np::compat::sort_complex(Mat<Complex>{
        Complex(2.0, 1.0), Complex(1.0, 2.0), Complex(1.0, 1.0) });
    aver::verify(sorted.size() == 3 && sorted[0].real_part == 1.0 && sorted[0].imag_part == 1.0 &&
        sorted[2].real_part == 2.0, "np::compat::sort_complex");
}

void test_unique_variants() {
    log_title("unique_all / counts / inverse / values");
    const Mat<int> input = { 1, 1, 2 };
    const auto all = np::compat::unique_all(input);
    const auto counts = np::compat::unique_counts(input);
    const auto inverse = np::compat::unique_inverse(input);
    const Mat<int> values = np::compat::unique_values(input);
    aver::verify(all.values.size() == 2 && all.counts[0] == 2 && all.inverse[0] == 0,
        "np::compat::unique_all");
    aver::verify(counts.values.size() == 2 && counts.counts[1] == 1, "np::compat::unique_counts");
    aver::verify(inverse.inverse[2] == 1, "np::compat::unique_inverse");
    aver::verify(values.size() == 2 && values[0] == 1 && values[1] == 2, "np::compat::unique_values");
}

void test_block_and_histogramdd() {
    log_title("block / bmat / apply_over_axes / histogramdd");
    const Mat<double> a = { { 1.0 } };
    const Mat<double> b = { { 2.0 } };
    const Mat<double> c = { { 3.0 } };
    const Mat<double> d = { { 4.0 } };
    const Mat<double> block_matrix = np::compat::block<double>({ { a, b }, { c, d } });
    aver::verify(block_matrix.shape[0] == 2 && block_matrix.shape[1] == 2 && block_matrix[0] == 1.0 &&
        block_matrix[3] == 4.0, "np::compat::block");
    const Mat<double> bmat_matrix = np::compat::bmat<double>({ { a, b }, { c, d } });
    aver::verify(bmat_matrix.shape[0] == 2 && bmat_matrix[2] == 3.0, "np::compat::bmat");

    const Mat<double> matrix = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const Mat<double> reduced = np::compat::apply_over_axes(
        [](const Mat<double>& input, int axis) { return np::compat::sum(input, axis); }, matrix, { 1, 0 });
    aver::verify(reduced.size() == 1 && reduced[0] == 10.0, "np::compat::apply_over_axes");

    const auto dd1 = np::compat::histogramdd(std::vector<Mat<double>>{ Mat<double>{ 0.0, 1.0, 2.0 } }, 2);
    const auto dd2 = np::compat::histogramdd(std::vector<Mat<double>>{ Mat<double>{ 0.0, 1.0 }, Mat<double>{ 0.0, 1.0 } }, 2);
    aver::verify(dd1.counts.size() == 2 && dd1.edges.size() == 1, "np::compat::histogramdd 1-D");
    aver::verify(dd2.counts.shape[0] == 2 && dd2.counts.shape[1] == 2 && dd2.edges.size() == 2,
        "np::compat::histogramdd 2-D");
}

void test_random_extra2() {
    log_title("zipf / vonmises / wald / Generator methods");
    np::compat::seed(555);
    const Mat<int> zipf = np::compat::zipf<int>(1.5, { 512 });
    const Mat<double> vonmises = np::compat::vonmises<double>(0.0, 2.0, { 512 });
    const Mat<double> wald = np::compat::wald<double>(1.0, 2.0, { 512 });
    aver::verify(zipf.size() == 512 && zipf[0] >= 1, "np::compat::zipf");
    aver::verify(vonmises.size() == 512 && std::abs(vonmises[0]) <= 3.14159265358979323846 + 1e-9,
        "np::compat::vonmises");
    aver::verify(wald.size() == 512 && wald[0] > 0.0, "np::compat::wald");

    np::compat::Generator generator(777);
    const Mat<int> population = { 1, 2, 3, 4 };
    const Mat<int> chosen = generator.choice(population, 32);
    const Mat<int> permuted = generator.permutation(8);
    Mat<int> shuffled = population;
    generator.shuffle(shuffled);
    aver::verify(chosen.size() == 32 && chosen[0] >= 1 && chosen[0] <= 4, "np::compat::Generator::choice");
    aver::verify(permuted.size() == 8, "np::compat::Generator::permutation");
    aver::verify(shuffled.size() == 4, "np::compat::Generator::shuffle");
    np::compat::RandomState state(123);
    aver::verify(state.random({ 8 }).size() == 8, "np::compat::RandomState");
}

void test_tensor_helpers() {
    log_title("tensorinv / tensorsolve");
    const Mat<double> matrix = { { 4.0, 2.0 }, { 1.0, 3.0 } };
    const Mat<double> inverse = np::compat::tensorinv(matrix);
    const Mat<double> identity = matrix.matmul(inverse);
    aver::verify(close(identity[0], 1.0) && close(identity[3], 1.0), "np::compat::tensorinv");
    const Mat<double> rhs = { 1.0, 2.0 };
    const Mat<double> solution = np::compat::tensorsolve(matrix, rhs);
    const Mat<double> residual = matrix.matmul(solution.reshape<2>({ 2, 1 }));
    aver::verify(close(residual[0], 1.0) && close(residual[1], 2.0), "np::compat::tensorsolve");
}

} // namespace

int batch3_main() {
    utils::console("===== np::compat extras3 tests (batch 7) =====\n").wait();

    test_bits_and_spacing();
    test_unique_variants();
    test_block_and_histogramdd();
    test_random_extra2();
    test_tensor_helpers();

    utils::console("\n===== ALL np::compat BATCH 7 TESTS PASSED =====\n").wait();
    return 0;
}
} // namespace extras_batch3

namespace extras_batch4 {



using np::Complex;
using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_creation_aliases() {
    log_title("creation / conversion aliases");
    const Mat<double> source = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    aver::verify(np::compat::array(source)[0] == 1.0, "np::compat::array");
    aver::verify(np::compat::array<double>({ 1.0, 2.0 }).size() == 2, "np::compat::array initializer_list");
    aver::verify(np::compat::asarray(source)[3] == 4.0, "np::compat::asarray");
    aver::verify(np::compat::asanyarray(source)[2] == 3.0, "np::compat::asanyarray");
    aver::verify(np::compat::ascontiguousarray(source)[1] == 2.0, "np::compat::ascontiguousarray");
    aver::verify(np::compat::asfortranarray(source)[1] == 2.0, "np::compat::asfortranarray");
    aver::verify(np::compat::copy(source)[2] == 3.0, "np::compat::copy");

    aver::verify(np::compat::empty<double>({ 2, 2 }).size() == 4, "np::compat::empty");
    aver::verify(np::compat::empty_like(source).size() == 4, "np::compat::empty_like");
    aver::verify(np::compat::zeros<double>({ 2, 2 }).sum() == 0.0, "np::compat::zeros");
    aver::verify(np::compat::zeros_like(source).sum() == 0.0, "np::compat::zeros_like");
    aver::verify(np::compat::ones<double>({ 2, 2 }).sum() == 4.0, "np::compat::ones");
    aver::verify(np::compat::ones_like(source).sum() == 4.0, "np::compat::ones_like");
    aver::verify(np::compat::full<double>({ 2, 2 }, 3.0).sum() == 12.0, "np::compat::full");
    aver::verify(np::compat::full_like(source, 5.0)[3] == 5.0, "np::compat::full_like");

    Mat<double> destination = { { 0.0, 0.0 }, { 0.0, 0.0 } };
    np::compat::copyto(destination, source);
    aver::verify(destination[3] == 4.0, "np::compat::copyto");
}

void test_ranges() {
    log_title("arange / linspace / logspace / geomspace");
    const Mat<double> range = np::compat::arange(0.0, 5.0, 1.0);
    const Mat<double> linear = np::compat::linspace(0.0, 1.0, 5);
    const Mat<double> logarithmic = np::compat::logspace(0.0, 2.0, 3);
    const Mat<double> geometric = np::compat::geomspace(1.0, 100.0, 3);
    aver::verify(range.size() == 5 && range[4] == 4.0, "np::compat::arange");
    aver::verify(linear.size() == 5 && close(linear[4], 1.0), "np::compat::linspace");
    aver::verify(logarithmic.size() == 3 && close(logarithmic[0], 1.0) && close(logarithmic[2], 100.0),
        "np::compat::logspace");
    aver::verify(geometric.size() == 3 && close(geometric[0], 1.0) && close(geometric[2], 100.0),
        "np::compat::geomspace");
}

void test_bits_and_masks() {
    log_title("bitwise_count / mask_indices");
    const Mat<int> counts = np::compat::bitwise_count(Mat<unsigned int>{ 7u, 8u });
    aver::verify(counts[0] == 3 && counts[1] == 1, "np::compat::bitwise_count");
    const Mat<std::size_t> upper = np::compat::mask_indices(2, true);
    const Mat<std::size_t> lower = np::compat::mask_indices(2, false);
    aver::verify(upper.size() == 3 && upper[0] == 0 && upper[2] == 3, "np::compat::mask_indices upper");
    aver::verify(lower.size() == 3 && lower[1] == 2, "np::compat::mask_indices lower");
}

void test_random_final() {
    log_title("random f / noncentral / logseries / aliases");
    np::compat::seed(2468);
    const Mat<double> f_values = np::compat::f_distribution<double>(5.0, 10.0, { 512 });
    const Mat<double> noncentral_chi = np::compat::noncentral_chisquare<double>(3.0, 1.0, { 512 });
    const Mat<double> noncentral_f = np::compat::noncentral_f<double>(5.0, 10.0, 1.0, { 512 });
    const Mat<double> logseries = np::compat::logseries<double>(0.5, { 512 });
    const Mat<int> bytes = np::compat::random_bytes<int>(32);
    aver::verify(f_values.size() == 512 && noncentral_chi.size() == 512 && noncentral_f.size() == 512,
        "np::compat::f/noncentral");
    aver::verify(logseries.size() == 512 && bytes.size() == 32, "np::compat::logseries/random_bytes");
    aver::verify(np::compat::random_sample<double>({ 16 }).size() == 16, "np::compat::random_sample");
    aver::verify(np::compat::ranf<double>({ 16 }).size() == 16, "np::compat::ranf");
    aver::verify(np::compat::sample<double>({ 16 }).size() == 16, "np::compat::sample");
}

void test_polyroots() {
    log_title("polyroots");
    const Mat<Complex> roots = np::compat::polyroots(Mat<double>{ 1.0, -3.0, 2.0 });
    aver::verify(roots.size() == 2, "np::compat::polyroots");
    const double product = roots[0].real_part * roots[1].real_part;
    aver::verify(close(product, 2.0, 1e-6), "np::compat::polyroots product");
}

} // namespace

int batch4_main() {
    utils::console("===== np::compat extras4 tests (batch 8) =====\n").wait();

    test_creation_aliases();
    test_ranges();
    test_bits_and_masks();
    test_random_final();
    test_polyroots();

    utils::console("\n===== ALL np::compat BATCH 8 TESTS PASSED =====\n").wait();
    return 0;
}
} // namespace extras_batch4

namespace extras_batch5 {



using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_difference_and_gradient() {
    log_title("diff / gradient");
    const Mat<double> differences = np::compat::diff(Mat<double>{ 1.0, 3.0, 6.0, 10.0 });
    aver::verify(differences.size() == 3 && differences[0] == 2.0 && differences[2] == 4.0, "np::compat::diff");
    const Mat<double> second = np::compat::diff(Mat<double>{ 1.0, 3.0, 6.0, 10.0 }, 2);
    aver::verify(second.size() == 2 && second[0] == 1.0 && second[1] == 1.0, "np::compat::diff n=2");

    const std::vector<Mat<double>> gradient = np::compat::gradient(Mat<double>{ 1.0, 4.0, 9.0 });
    aver::verify(gradient.size() == 1 && close(gradient[0][1], 4.0), "np::compat::gradient");
}

void test_integration_and_unwrap() {
    log_title("trapezoid / trapz / unwrap");
    const double area = np::compat::trapezoid(Mat<double>{ 1.0, 2.0, 3.0 });
    const double alias = np::compat::trapz(Mat<double>{ 1.0, 2.0, 3.0 });
    aver::verify(close(area, 4.0) && close(alias, 4.0), "np::compat::trapezoid/trapz");

    const Mat<double> wrapped = { 0.0, 2.0, 4.0 };
    const Mat<double> unwrapped = np::compat::unwrap(wrapped);
    aver::verify(unwrapped.size() == 3 && std::isfinite(unwrapped[2]), "np::compat::unwrap");
}

void test_index_helpers() {
    log_title("diag/tril/triu indices_from / require");
    const Mat<double> matrix = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const auto [diag_rows, diag_cols] = np::compat::diag_indices_from(matrix);
    const auto [tril_rows, tril_cols] = np::compat::tril_indices_from(matrix);
    const auto [triu_rows, triu_cols] = np::compat::triu_indices_from(matrix);
    aver::verify(diag_rows.size() == 2 && diag_cols[1] == 1, "np::compat::diag_indices_from");
    aver::verify(tril_rows.size() == 3 && tril_cols[2] == 1, "np::compat::tril_indices_from");
    aver::verify(triu_rows.size() == 3 && triu_cols[2] == 1, "np::compat::triu_indices_from");
    aver::verify(np::compat::require(matrix)[3] == 4.0, "np::compat::require");
}

void test_where_and_f() {
    log_title("where / f alias");
    const Mat<bool> condition = { { true, false }, { false, true } };
    const Mat<double> x = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const Mat<double> y = { { 10.0, 20.0 }, { 30.0, 40.0 } };
    const Mat<double> selected = np::compat::where(condition, x, y);
    aver::verify(selected[0] == 1.0 && selected[1] == 20.0 && selected[2] == 30.0 && selected[3] == 4.0,
        "np::compat::where");
    const Mat<std::size_t> indices = np::compat::where(condition);
    aver::verify(indices.size() == 2 && indices[0] == 0 && indices[1] == 3, "np::compat::where condition");
    const Mat<double> f_values = np::compat::f<double>(5.0, 10.0, { 64 });
    aver::verify(f_values.size() == 64, "np::compat::f");
}

} // namespace

int batch5_main() {
    utils::console("===== np::compat extras5 tests (batch 9) =====\n").wait();

    test_difference_and_gradient();
    test_integration_and_unwrap();
    test_index_helpers();
    test_where_and_f();

    utils::console("\n===== ALL np::compat BATCH 9 TESTS PASSED =====\n").wait();
    return 0;
}
} // namespace extras_batch5

namespace extras_batch6 {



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

int batch6_main() {
    utils::console("===== np::compat extras6 tests =====\n").wait();
    test_fromiter_and_unique_axis();
    test_histogramdd_3d();
    test_norm_orders_and_bytes();
    utils::console("\n===== ALL np::compat EXTRAS6 TESTS PASSED =====\n").wait();
    return 0;
}
} // namespace extras_batch6

int main() {
    utils::console("===== np::compat extras merged tests =====\n").wait();
    extras_batch1::batch1_main();
    extras_batch2::batch2_main();
    extras_batch3::batch3_main();
    extras_batch4::batch4_main();
    extras_batch5::batch5_main();
    extras_batch6::batch6_main();
    utils::console("\n===== ALL np::compat EXTRAS TESTS PASSED =====\n").wait();
    return 0;
}