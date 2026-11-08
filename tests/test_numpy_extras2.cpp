#include <np/compat/extras2.hpp>
#include <np/compat/random_extra.hpp>
#include <np/compat/polynomial.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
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

int main() {
    utils::console("===== np::compat extras2 tests (batch 6) =====\n").wait();

    test_arrays_extra();
    test_sequence_helpers();
    test_set_and_indexing();
    test_random_extra();
    test_poly1d();

    utils::console("\n===== ALL np::compat BATCH 6 TESTS PASSED =====\n").wait();
    return 0;
}