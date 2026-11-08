#include <np/compat/fft.hpp>
#include <np/compat/random.hpp>
#include <np/compat/polynomial.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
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

void test_fft() {
    log_title("FFT");
    const Mat<double> ones = { 1.0, 1.0, 1.0, 1.0 };
    const Mat<Complex> spectrum = np::compat::fft(ones);
    aver::verify(close(spectrum[0].real_part, 4.0) && close(spectrum[1].real_part, 0.0) &&
        close(spectrum[2].real_part, 0.0), "np::compat::fft");
    const Mat<Complex> restored = np::compat::ifft(spectrum);
    aver::verify(close(restored[0].real_part, 1.0) && close(restored[3].real_part, 1.0),
        "np::compat::ifft");

    const Mat<Complex> half = np::compat::rfft(ones);
    aver::verify(half.size() == 3 && close(half[0].real_part, 4.0), "np::compat::rfft");
    const Mat<double> real_restored = np::compat::irfft(half, 4);
    aver::verify(close(real_restored[0], 1.0) && close(real_restored[3], 1.0), "np::compat::irfft");

    const Mat<double> image = { { 1.0, 1.0 }, { 1.0, 1.0 } };
    const Mat<Complex> spectrum2 = np::compat::fft2(image);
    aver::verify(close(spectrum2[0].real_part, 4.0) && close(spectrum2[3].real_part, 0.0),
        "np::compat::fft2");
    const Mat<Complex> restored2 = np::compat::ifft2(spectrum2);
    aver::verify(close(restored2[0].real_part, 1.0) && close(restored2[3].real_part, 1.0),
        "np::compat::ifft2");

    const Mat<Complex> spectrum_n = np::compat::fftn(image);
    const Mat<Complex> restored_n = np::compat::ifftn(spectrum_n);
    aver::verify(close(spectrum_n[0].real_part, 4.0) && close(restored_n[0].real_part, 1.0),
        "np::compat::fftn/ifftn");

    const Mat<double> shifted = np::compat::fftshift(Mat<double>{ 1.0, 2.0, 3.0, 4.0 });
    const Mat<double> unshifted = np::compat::ifftshift(shifted);
    aver::verify(shifted[0] == 3.0 && shifted[3] == 2.0, "np::compat::fftshift");
    aver::verify(unshifted[0] == 1.0 && unshifted[3] == 4.0, "np::compat::ifftshift");

    const Mat<double> frequencies = np::compat::fftfreq(4);
    const Mat<double> real_frequencies = np::compat::rfftfreq(4);
    aver::verify(close(frequencies[0], 0.0) && close(frequencies[1], 0.25) && close(frequencies[2], -0.5),
        "np::compat::fftfreq");
    aver::verify(real_frequencies.size() == 3 && close(real_frequencies[2], 0.5), "np::compat::rfftfreq");

    const Mat<Complex> hermitian = np::compat::hfft(ones);
    const Mat<double> hermitian_restored = np::compat::ihfft(hermitian, 4);
    aver::verify(hermitian.size() == 3 && close(hermitian_restored[0], 1.0), "np::compat::hfft/ihfft");
}

template <class T>
bool in_range(const Mat<T>& values, double low, double high) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double value = static_cast<double>(values.dense_data[i]);
        if (value < low || value > high) return false;
    }
    return true;
}

void test_random() {
    log_title("random");
    np::compat::seed(12345);
    const Mat<double> uniform_values = np::compat::random<double>({ 4096 });
    aver::verify(in_range(uniform_values, 0.0, 1.0), "np::compat::random range");
    aver::verify(close(np::compat::mean(uniform_values), 0.5, 0.05), "np::compat::random mean");

    const Mat<double> rand_values = np::compat::rand<double>({ 16 });
    aver::verify(rand_values.size() == 16 && in_range(rand_values, 0.0, 1.0), "np::compat::rand");
    const Mat<double> normal_values = np::compat::randn<double>({ 4096 });
    aver::verify(close(np::compat::mean(normal_values), 0.0, 0.1) &&
        close(np::compat::stddev(normal_values), 1.0, 0.1), "np::compat::randn");
    const Mat<double> standard = np::compat::standard_normal<double>({ 1024 });
    aver::verify(standard.size() == 1024, "np::compat::standard_normal");

    const Mat<int> integers = np::compat::randint<int>(0, 10, { 4096 });
    aver::verify(in_range(integers, 0, 9), "np::compat::randint");
    const Mat<double> normal_shifted = np::compat::normal<double>(5.0, 2.0, { 2048 });
    aver::verify(close(np::compat::mean(normal_shifted), 5.0, 0.2), "np::compat::normal");
    const Mat<double> uniform_shifted = np::compat::uniform<double>(1.0, 2.0, { 2048 });
    aver::verify(in_range(uniform_shifted, 1.0, 2.0), "np::compat::uniform");

    const Mat<int> population = { 1, 2, 3, 4, 5 };
    const Mat<int> chosen = np::compat::choice(population, 100);
    aver::verify(chosen.size() == 100 && in_range(chosen, 1, 5), "np::compat::choice");
    const Mat<int> chosen_unique = np::compat::choice(population, 5, false);
    aver::verify(chosen_unique.size() == 5, "np::compat::choice without replacement");

    Mat<int> shuffled = population;
    np::compat::shuffle(shuffled);
    aver::verify(shuffled.size() == 5, "np::compat::shuffle");
    const Mat<int> permuted = np::compat::permutation(10);
    aver::verify(permuted.size() == 10 && in_range(permuted, 0, 9), "np::compat::permutation");

    const Mat<double> exponential = np::compat::exponential<double>(2.0, { 2048 });
    aver::verify(exponential.size() == 2048 && in_range(exponential, 0.0, std::numeric_limits<double>::infinity()),
        "np::compat::exponential");
    const Mat<double> gamma = np::compat::gamma<double>(2.0, 1.0, { 2048 });
    aver::verify(gamma.size() == 2048, "np::compat::gamma");
    const Mat<double> beta = np::compat::beta<double>(2.0, 2.0, { 2048 });
    aver::verify(in_range(beta, 0.0, 1.0), "np::compat::beta");
    const Mat<int> binomial = np::compat::binomial<int>(10, 0.5, { 1024 });
    aver::verify(in_range(binomial, 0, 10), "np::compat::binomial");
    const Mat<int> poisson = np::compat::poisson<int>(3.0, { 1024 });
    aver::verify(poisson.size() == 1024, "np::compat::poisson");
    const Mat<double> chi_squared = np::compat::chisquare<double>(3.0, { 1024 });
    aver::verify(chi_squared.size() == 1024 && in_range(chi_squared, 0.0, std::numeric_limits<double>::infinity()),
        "np::compat::chisquare");
    const Mat<double> logistic = np::compat::logistic<double>(0.0, 1.0, { 1024 });
    aver::verify(logistic.size() == 1024, "np::compat::logistic");
    const Mat<double> lognormal = np::compat::lognormal<double>(0.0, 1.0, { 1024 });
    aver::verify(lognormal.size() == 1024 && in_range(lognormal, 0.0, std::numeric_limits<double>::infinity()),
        "np::compat::lognormal");
    const Mat<double> rayleigh = np::compat::rayleigh<double>(1.0, { 1024 });
    aver::verify(rayleigh.size() == 1024 && in_range(rayleigh, 0.0, std::numeric_limits<double>::infinity()),
        "np::compat::rayleigh");
}

void test_polynomial() {
    log_title("polynomial");
    const Mat<double> coefficients = { 1.0, 0.0, -1.0 };
    aver::verify(close(np::compat::polyval(coefficients, 2.0), 3.0), "np::compat::polyval scalar");
    const Mat<double> values = np::compat::polyval(coefficients, Mat<double>{ 0.0, 1.0, 2.0 });
    aver::verify(close(values[0], -1.0) && close(values[2], 3.0), "np::compat::polyval array");
    aver::verify(close(np::compat::polyval(coefficients, Complex(2.0, 0.0)).real_part, 3.0),
        "np::compat::polyval complex");

    const Mat<double> x = { 0.0, 1.0, 2.0 };
    const Mat<double> y = { 1.0, 4.0, 9.0 };
    const Mat<double> fitted = np::compat::polyfit(x, y, 2);
    aver::verify(close(fitted[0], 1.0, 1e-8) && close(fitted[1], 2.0, 1e-8) && close(fitted[2], 1.0, 1e-8),
        "np::compat::polyfit");

    const Mat<Complex> roots = np::compat::roots(Mat<double>{ 1.0, -2.0, 1.0 });
    aver::verify(roots.size() == 2 && close(roots[0].real_part, 1.0, 1e-6) && close(roots[1].real_part, 1.0, 1e-6),
        "np::compat::roots");
    const Mat<double> from_roots = np::compat::poly(Mat<Complex>{ Complex(1.0, 0.0), Complex(1.0, 0.0) });
    aver::verify(close(from_roots[0], 1.0) && close(from_roots[1], -2.0) && close(from_roots[2], 1.0),
        "np::compat::poly");

    const Mat<double> added = np::compat::polyadd(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 });
    const Mat<double> subtracted = np::compat::polysub(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 });
    aver::verify(close(added[0], 4.0) && close(added[1], 6.0), "np::compat::polyadd");
    aver::verify(close(subtracted[0], -2.0) && close(subtracted[1], -2.0), "np::compat::polysub");

    const Mat<double> multiplied = np::compat::polymul(Mat<double>{ 1.0, 1.0 }, Mat<double>{ 1.0, -1.0 });
    aver::verify(close(multiplied[0], 1.0) && close(multiplied[1], 0.0) && close(multiplied[2], -1.0),
        "np::compat::polymul");
    const auto [quotient, remainder] = np::compat::polydiv(Mat<double>{ 1.0, 0.0, -1.0 }, Mat<double>{ 1.0, -1.0 });
    aver::verify(quotient.size() == 2 && close(quotient[0], 1.0) && close(quotient[1], 1.0) && remainder.size() == 0,
        "np::compat::polydiv");

    const Mat<double> derivative = np::compat::polyder(Mat<double>{ 3.0, 2.0, 1.0 });
    const Mat<double> integral = np::compat::polyint(Mat<double>{ 2.0, 0.0 });
    aver::verify(close(derivative[0], 6.0) && close(derivative[1], 2.0), "np::compat::polyder");
    aver::verify(close(integral[0], 1.0) && close(integral[1], 0.0) && close(integral[2], 0.0),
        "np::compat::polyint");
}

} // namespace

int main() {
    utils::console("===== np::compat fft/random/polynomial tests (batch 4) =====\n").wait();

    test_fft();
    test_random();
    test_polynomial();

    utils::console("\n===== ALL np::compat BATCH 4 TESTS PASSED =====\n").wait();
    return 0;
}