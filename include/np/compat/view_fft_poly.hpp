#pragma once
#ifndef NP_COMPAT_VIEW_FFT_POLY_HPP
#define NP_COMPAT_VIEW_FFT_POLY_HPP

// FFT / polynomial entry points for MatView inputs. These materialize because
// the current result/coefficient types own their storage.
#include <np/mat_view.hpp>
#include <np/compat/fft.hpp>
#include <np/compat/polynomial.hpp>
#include <np/compat/random_extra.hpp>

#include <cstddef>
#include <utility>
#include <vector>

namespace np::compat {

template <NumericType T>
Mat<Complex> fft(const MatView<T>& input, int n = -1, int axis = -1) { return fft(input.to_owned(), n, axis); }
template <NumericType T>
Mat<Complex> ifft(const MatView<T>& input, int n = -1, int axis = -1) { return ifft(input.to_owned(), n, axis); }
template <NumericType T>
Mat<Complex> rfft(const MatView<T>& input, int n = -1) { return rfft(input.to_owned(), n); }
template <NumericType T>
Mat<double> irfft(const MatView<T>& input, int n = -1) { return irfft(input.to_owned(), n); }
template <NumericType T>
Mat<Complex> hfft(const MatView<T>& input, int n = -1) { return hfft(input.to_owned(), n); }
template <NumericType T>
Mat<double> ihfft(const MatView<T>& input, int n = -1) { return ihfft(input.to_owned(), n); }
template <NumericType T>
Mat<Complex> fft2(const MatView<T>& input) { return fft2(input.to_owned()); }
template <NumericType T>
Mat<Complex> ifft2(const MatView<T>& input) { return ifft2(input.to_owned()); }
template <NumericType T>
Mat<Complex> fftn(const MatView<T>& input) { return fftn(input.to_owned()); }
template <NumericType T>
Mat<Complex> ifftn(const MatView<T>& input) { return ifftn(input.to_owned()); }
template <NumericType T>
Mat<T> fftshift(const MatView<T>& input) { return fftshift(input.to_owned()); }
template <NumericType T>
Mat<T> ifftshift(const MatView<T>& input) { return ifftshift(input.to_owned()); }

template <NumericType T>
Mat<double> polyval(const MatView<double>& coefficients, const MatView<T>& values) {
    return polyval(coefficients.to_owned(), values.to_owned());
}
Mat<double> polyfit(const MatView<double>& x, const MatView<double>& y, int degree) {
    return polyfit(x.to_owned(), y.to_owned(), degree);
}
Mat<Complex> roots(const MatView<double>& coefficients) { return roots(coefficients.to_owned()); }
Mat<double> poly(const MatView<Complex>& roots_input) { return poly(roots_input.to_owned()); }
Mat<double> polyadd(const MatView<double>& lhs, const MatView<double>& rhs) { return polyadd(lhs.to_owned(), rhs.to_owned()); }
Mat<double> polysub(const MatView<double>& lhs, const MatView<double>& rhs) { return polysub(lhs.to_owned(), rhs.to_owned()); }
Mat<double> polymul(const MatView<double>& lhs, const MatView<double>& rhs) { return polymul(lhs.to_owned(), rhs.to_owned()); }
std::pair<Mat<double>, Mat<double>> polydiv(const MatView<double>& lhs, const MatView<double>& rhs) {
    return polydiv(lhs.to_owned(), rhs.to_owned());
}
Mat<double> polyder(const MatView<double>& input) { return polyder(input.to_owned()); }
Mat<double> polyint(const MatView<double>& input, double constant = 0.0) { return polyint(input.to_owned(), constant); }

template <std::integral T>
Mat<T> choice(const MatView<T>& population, std::size_t size, bool replace = true) {
    return choice(population.to_owned(), size, replace);
}
template <NumericType T>
void shuffle(MatView<T>& view) {
    for (std::size_t i = view.size(); i > 1; --i) {
        std::uniform_int_distribution<std::size_t> distribution(0, i - 1);
        const std::size_t j = distribution(random_engine());
        std::swap(view[i - 1], view[j]);
    }
}

} // namespace np::compat

#endif // NP_COMPAT_VIEW_FFT_POLY_HPP