#pragma once
#ifndef NP_COMPAT_FFT_HPP
#define NP_COMPAT_FFT_HPP

#include <np/matrix.hpp>
#include <np/compat/math.hpp>
#include <np/compat/manipulation.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <vector>

namespace np::compat {

using np::Complex;
using np::Mat;

inline Complex make_complex(double real, double imag = 0.0) { return Complex(real, imag); }

template <NumericType T>
Mat<Complex> to_complex(const Mat<T>& input) {
    Mat<Complex> out = Mat<Complex>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (is_complex_v<T>) out.dense_data[i] = input.dense_data[i];
        else out.dense_data[i] = Complex(static_cast<double>(input.dense_data[i]), 0.0);
    }
    return out;
}

inline Complex complex_exp(double angle) {
    return Complex(std::cos(angle), std::sin(angle));
}

inline std::vector<Complex> dft_1d(const std::vector<Complex>& input, bool inverse) {
    const std::size_t n = input.size();
    std::vector<Complex> output(n);
    const double sign = inverse ? 1.0 : -1.0;
    for (std::size_t k = 0; k < n; ++k) {
        Complex sum(0.0, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            const double angle = sign * 2.0 * std::numbers::pi_v<double> * static_cast<double>(j * k) / static_cast<double>(n);
            sum += input[j] * complex_exp(angle);
        }
        output[k] = inverse ? sum / static_cast<double>(n) : sum;
    }
    return output;
}

template <NumericType T>
Mat<Complex> fft(const Mat<T>& input, int n = -1, int axis = -1) {
    Mat<Complex> complex_input = to_complex(input);
    const int ndim = static_cast<int>(complex_input.ndim());
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    const std::size_t transform_size = n < 0 ? complex_input.shape[normalized] : static_cast<std::size_t>(n);
    std::vector<std::size_t> out_shape = complex_input.shape;
    out_shape[normalized] = transform_size;
    Mat<Complex> out = Mat<Complex>::uninitialized(out_shape, complex_input.precision_mode);

    const std::size_t pre = shape_product(complex_input.shape, 0, normalized);
    const std::size_t post = shape_product(complex_input.shape, normalized + 1, complex_input.shape.size());
    const std::size_t input_axis = complex_input.shape[normalized];
    std::vector<Complex> line(transform_size);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            for (std::size_t k = 0; k < transform_size; ++k) {
                line[k] = k < input_axis ? complex_input.dense_data[p * input_axis * post + k * post + q] : Complex(0.0, 0.0);
            }
            const std::vector<Complex> transformed = dft_1d(line, false);
            for (std::size_t k = 0; k < transform_size; ++k) {
                out.dense_data[p * transform_size * post + k * post + q] = transformed[k];
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<Complex> ifft(const Mat<T>& input, int n = -1, int axis = -1) {
    Mat<Complex> complex_input = to_complex(input);
    const int ndim = static_cast<int>(complex_input.ndim());
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    const std::size_t transform_size = n < 0 ? complex_input.shape[normalized] : static_cast<std::size_t>(n);
    std::vector<std::size_t> out_shape = complex_input.shape;
    out_shape[normalized] = transform_size;
    Mat<Complex> out = Mat<Complex>::uninitialized(out_shape, complex_input.precision_mode);
    const std::size_t pre = shape_product(complex_input.shape, 0, normalized);
    const std::size_t post = shape_product(complex_input.shape, normalized + 1, complex_input.shape.size());
    const std::size_t input_axis = complex_input.shape[normalized];
    std::vector<Complex> line(transform_size);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            for (std::size_t k = 0; k < transform_size; ++k) {
                line[k] = k < input_axis ? complex_input.dense_data[p * input_axis * post + k * post + q] : Complex(0.0, 0.0);
            }
            const std::vector<Complex> transformed = dft_1d(line, true);
            for (std::size_t k = 0; k < transform_size; ++k) {
                out.dense_data[p * transform_size * post + k * post + q] = transformed[k];
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<Complex> rfft(const Mat<T>& input, int n = -1) {
    const Mat<Complex> spectrum = fft(input, n, -1);
    const std::size_t bins = spectrum.shape.back() / 2 + 1;
    Mat<Complex> out = Mat<Complex>::uninitialized(std::vector<std::size_t>{ bins }, spectrum.precision_mode);
    for (std::size_t i = 0; i < bins; ++i) out.dense_data[i] = spectrum.dense_data[i];
    return out;
}

template <NumericType T>
Mat<double> irfft(const Mat<T>& input, int n = -1) {
    Mat<Complex> half = to_complex(input);
    const std::size_t full_size = n < 0 ? 2 * (half.size() - 1) : static_cast<std::size_t>(n);
    std::vector<Complex> full(full_size, Complex(0.0, 0.0));
    for (std::size_t k = 0; k < half.size() && k < full_size; ++k) full[k] = half.dense_data[k];
    for (std::size_t k = full_size / 2 + 1; k < full_size; ++k) {
        const std::size_t mirror = full_size - k;
        if (mirror < half.size()) full[k] = np::conj_value(half.dense_data[mirror]);
    }
    const std::vector<Complex> transformed = dft_1d(full, true);
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ full_size }, input.precision_mode);
    for (std::size_t i = 0; i < full_size; ++i) out.dense_data[i] = transformed[i].real_part;
    return out;
}

template <NumericType T>
Mat<Complex> hfft(const Mat<T>& input, int n = -1) { return rfft(input, n); }
template <NumericType T>
Mat<double> ihfft(const Mat<T>& input, int n = -1) { return irfft(input, n); }

template <NumericType T>
Mat<Complex> fftn(const Mat<T>& input) {
    Mat<Complex> result = to_complex(input);
    for (int axis = 0; axis < static_cast<int>(input.ndim()); ++axis) {
        result = fft(result, -1, axis);
    }
    return result;
}
template <NumericType T>
Mat<Complex> ifftn(const Mat<T>& input) {
    Mat<Complex> result = to_complex(input);
    for (int axis = 0; axis < static_cast<int>(input.ndim()); ++axis) {
        result = ifft(result, -1, axis);
    }
    return result;
}
template <NumericType T>
Mat<Complex> fft2(const Mat<T>& input) {
    Mat<Complex> result = fft(input, -1, 0);
    return fft(result, -1, 1);
}
template <NumericType T>
Mat<Complex> ifft2(const Mat<T>& input) {
    Mat<Complex> result = ifft(input, -1, 0);
    return ifft(result, -1, 1);
}

template <NumericType T>
Mat<T> fftshift(const Mat<T>& input) {
    Mat<T> result = input;
    for (int axis = 0; axis < static_cast<int>(input.ndim()); ++axis) {
        result = roll(result, static_cast<int>(input.shape[static_cast<std::size_t>(axis)] / 2), axis);
    }
    return result;
}
template <NumericType T>
Mat<T> ifftshift(const Mat<T>& input) {
    Mat<T> result = input;
    for (int axis = 0; axis < static_cast<int>(input.ndim()); ++axis) {
        result = roll(result, -static_cast<int>(input.shape[static_cast<std::size_t>(axis)] / 2), axis);
    }
    return result;
}

inline Mat<double> fftfreq(int n, double d = 1.0) {
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ static_cast<std::size_t>(n) }, PrecisionMode::DOUBLE);
    const int half = (n + 1) / 2;
    for (int i = 0; i < n; ++i) {
        const int frequency = i < half ? i : i - n;
        out.dense_data[static_cast<std::size_t>(i)] = static_cast<double>(frequency) / (static_cast<double>(n) * d);
    }
    return out;
}
inline Mat<double> rfftfreq(int n, double d = 1.0) {
    const int bins = n / 2 + 1;
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ static_cast<std::size_t>(bins) }, PrecisionMode::DOUBLE);
    for (int i = 0; i < bins; ++i) out.dense_data[static_cast<std::size_t>(i)] = static_cast<double>(i) / (static_cast<double>(n) * d);
    return out;
}

} // namespace np::compat

#endif // NP_COMPAT_FFT_HPP