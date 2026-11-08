#include <np/compat/view_fft_poly.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>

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

void test_fft_view() {
    log_title("FFT on MatView");
    Mat<double> owner = { 1.0, 1.0, 1.0, 1.0 };
    MatView<double> view(owner);
    const Mat<Complex> spectrum = np::compat::fft(view);
    aver::verify(close(spectrum[0].real_part, 4.0), "np::compat::fft(MatView)");
    const Mat<Complex> restored = np::compat::ifft(spectrum);
    aver::verify(close(restored[0].real_part, 1.0), "np::compat::ifft(MatView)");
    const Mat<Complex> half = np::compat::rfft(view);
    aver::verify(half.size() == 3, "np::compat::rfft(MatView)");
    const Mat<double> real_restored = np::compat::irfft(half, 4);
    aver::verify(close(real_restored[0], 1.0), "np::compat::irfft(MatView)");
    const Mat<double> shifted = np::compat::fftshift(MatView<double>(owner));
    aver::verify(shifted.size() == 4, "np::compat::fftshift(MatView)");
}

void test_polynomial_view() {
    log_title("polynomial on MatView");
    Mat<double> coefficients = { 1.0, -2.0, 1.0 };
    Mat<double> points = { 0.0, 1.0, 2.0 };
    Mat<double> values = np::compat::polyval(MatView<double>(coefficients), MatView<double>(points));
    aver::verify(values.size() == 3 && close(values[0], 1.0) && close(values[1], 0.0), "np::compat::polyval(MatView)");
    const Mat<Complex> roots = np::compat::roots(MatView<double>(coefficients));
    aver::verify(roots.size() == 2, "np::compat::roots(MatView)");
    const Mat<double> fitted = np::compat::polyfit(MatView<double>(points), MatView<double>(values), 2);
    aver::verify(fitted.size() == 3, "np::compat::polyfit(MatView)");
}

void test_choice_and_shuffle_view() {
    log_title("choice / shuffle on MatView");
    Mat<int> population = { 1, 2, 3, 4 };
    MatView<int> view(population);
    const Mat<int> chosen = np::compat::choice(view, 8);
    aver::verify(chosen.size() == 8, "np::compat::choice(MatView)");
    np::compat::shuffle(view);
    aver::verify(population.size() == 4, "np::compat::shuffle(MatView)");
}

} // namespace

int main() {
    utils::console("===== np::compat view_fft_poly tests =====\n").wait();
    test_fft_view();
    test_polynomial_view();
    test_choice_and_shuffle_view();
    utils::console("\n===== ALL view_fft_poly TESTS PASSED =====\n").wait();
    return 0;
}