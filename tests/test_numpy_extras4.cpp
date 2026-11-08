#include <np/compat/extras4.hpp>
#include <np/compat/random_extra.hpp>
#include <np/compat/polynomial.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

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

int main() {
    utils::console("===== np::compat extras4 tests (batch 8) =====\n").wait();

    test_creation_aliases();
    test_ranges();
    test_bits_and_masks();
    test_random_final();
    test_polyroots();

    utils::console("\n===== ALL np::compat BATCH 8 TESTS PASSED =====\n").wait();
    return 0;
}