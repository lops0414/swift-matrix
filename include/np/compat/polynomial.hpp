#pragma once
#ifndef NP_COMPAT_POLYNOMIAL_HPP
#define NP_COMPAT_POLYNOMIAL_HPP

#include <np/matrix.hpp>
#include <np/compat/linalg.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace np::compat {

using np::Complex;
using np::Mat;

inline Complex evaluate_complex(const std::vector<Complex>& coefficients, Complex value) {
    Complex result(0.0, 0.0);
    for (const Complex& coefficient : coefficients) result = result * value + coefficient;
    return result;
}

inline double evaluate_real(const std::vector<double>& coefficients, double value) {
    double result = 0.0;
    for (double coefficient : coefficients) result = result * value + coefficient;
    return result;
}

inline double polyval(const Mat<double>& coefficients, double value) {
    std::vector<double> values(coefficients.dense_data.begin(), coefficients.dense_data.end());
    return evaluate_real(values, value);
}
inline Mat<double> polyval(const Mat<double>& coefficients, const Mat<double>& values) {
    std::vector<double> coefficients_vector(coefficients.dense_data.begin(), coefficients.dense_data.end());
    Mat<double> out = Mat<double>::uninitialized(values.shape, values.precision_mode);
    for (std::size_t i = 0; i < values.size(); ++i) out.dense_data[i] = evaluate_real(coefficients_vector, values.dense_data[i]);
    return out;
}
inline Complex polyval(const Mat<double>& coefficients, Complex value) {
    std::vector<Complex> values;
    values.reserve(coefficients.size());
    for (double coefficient : coefficients.dense_data) values.emplace_back(coefficient, 0.0);
    return evaluate_complex(values, value);
}
inline Mat<Complex> polyval(const Mat<double>& coefficients, const Mat<Complex>& values) {
    std::vector<Complex> coefficient_values;
    coefficient_values.reserve(coefficients.size());
    for (double coefficient : coefficients.dense_data) coefficient_values.emplace_back(coefficient, 0.0);
    Mat<Complex> out = Mat<Complex>::uninitialized(values.shape, values.precision_mode);
    for (std::size_t i = 0; i < values.size(); ++i) out.dense_data[i] = evaluate_complex(coefficient_values, values.dense_data[i]);
    return out;
}

inline Mat<Complex> roots(const Mat<double>& coefficients) {
    std::vector<Complex> coefficients_vector;
    for (double coefficient : coefficients.dense_data) coefficients_vector.emplace_back(coefficient, 0.0);
    std::size_t degree = coefficients_vector.size();
    while (degree > 0 && std::abs(coefficients_vector[degree - 1].real_part) < 1e-15 &&
        std::abs(coefficients_vector[degree - 1].imag_part) < 1e-15) {
        --degree;
    }
    if (degree <= 1) return Mat<Complex>();
    const std::size_t count = degree - 1;
    std::vector<Complex> estimates(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double angle = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / static_cast<double>(count);
        estimates[i] = Complex(0.4 * std::cos(angle) + 0.9 * std::sin(angle),
            0.4 * std::sin(angle) + 0.9 * std::cos(angle));
    }
    for (int iteration = 0; iteration < 200; ++iteration) {
        for (std::size_t i = 0; i < count; ++i) {
            const Complex numerator = evaluate_complex(coefficients_vector, estimates[i]);
            Complex denominator(1.0, 0.0);
            for (std::size_t j = 0; j < count; ++j) {
                if (i != j) denominator *= (estimates[i] - estimates[j]);
            }
            if (np::abs_value(denominator) > 1e-30) estimates[i] -= numerator / denominator;
        }
    }
    Mat<Complex> out = Mat<Complex>::uninitialized(std::vector<std::size_t>{ count }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < count; ++i) out.dense_data[i] = estimates[i];
    return out;
}

inline Mat<double> poly(const Mat<Complex>& roots_input) {
    std::vector<Complex> coefficients{ Complex(1.0, 0.0) };
    for (std::size_t i = 0; i < roots_input.size(); ++i) {
        std::vector<Complex> next(coefficients.size() + 1, Complex(0.0, 0.0));
        for (std::size_t j = 0; j < coefficients.size(); ++j) {
            next[j] += coefficients[j];
            next[j + 1] -= coefficients[j] * roots_input.dense_data[i];
        }
        coefficients = std::move(next);
    }
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ coefficients.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < coefficients.size(); ++i) out.dense_data[i] = coefficients[i].real_part;
    return out;
}

inline Mat<double> polyfit(const Mat<double>& x, const Mat<double>& y, int degree) {
    assert(x.size() == y.size());
    const std::size_t rows = x.size();
    const std::size_t columns = static_cast<std::size_t>(degree + 1);
    Mat<double> vandermonde = Mat<double>::uninitialized(std::vector<std::size_t>{ rows, columns }, PrecisionMode::DOUBLE);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            vandermonde.dense_data[row * columns + column] =
                std::pow(x.dense_data[row], static_cast<double>(columns - 1 - column));
        }
    }
    return lstsq(vandermonde, y.reshape<2>({ rows, 1 })).flatten();
}

inline Mat<double> polyadd(const Mat<double>& lhs, const Mat<double>& rhs) {
    const std::size_t size = std::max(lhs.size(), rhs.size());
    Mat<double> out = Mat<double>(std::vector<std::size_t>{ size }, 0.0);
    for (std::size_t i = 0; i < size; ++i) {
        const std::size_t lhs_index = lhs.size() + i - size;
        const std::size_t rhs_index = rhs.size() + i - size;
        if (i >= size - lhs.size()) out.dense_data[i] += lhs.dense_data[lhs_index];
        if (i >= size - rhs.size()) out.dense_data[i] += rhs.dense_data[rhs_index];
    }
    return out;
}
inline Mat<double> polysub(const Mat<double>& lhs, const Mat<double>& rhs) {
    const std::size_t size = std::max(lhs.size(), rhs.size());
    Mat<double> out = Mat<double>(std::vector<std::size_t>{ size }, 0.0);
    for (std::size_t i = 0; i < size; ++i) {
        if (i >= size - lhs.size()) out.dense_data[i] += lhs.dense_data[lhs.size() + i - size];
        if (i >= size - rhs.size()) out.dense_data[i] -= rhs.dense_data[rhs.size() + i - size];
    }
    return out;
}
inline Mat<double> polymul(const Mat<double>& lhs, const Mat<double>& rhs) {
    Mat<double> out = Mat<double>(std::vector<std::size_t>{ lhs.size() + rhs.size() - 1 }, 0.0);
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        for (std::size_t j = 0; j < rhs.size(); ++j) {
            out.dense_data[i + j] += lhs.dense_data[i] * rhs.dense_data[j];
        }
    }
    return out;
}
inline std::pair<Mat<double>, Mat<double>> polydiv(const Mat<double>& dividend, const Mat<double>& divisor) {
    std::vector<double> quotient(dividend.size(), 0.0);
    std::vector<double> remainder(dividend.dense_data.begin(), dividend.dense_data.end());
    const std::size_t divisor_degree = divisor.size() - 1;
    for (std::size_t i = 0; i + divisor_degree < remainder.size(); ++i) {
        const double factor = remainder[i] / divisor.dense_data[0];
        quotient[i] = factor;
        for (std::size_t j = 0; j < divisor.size(); ++j) remainder[i + j] -= factor * divisor.dense_data[j];
    }
    std::size_t remainder_size = divisor_degree;
    while (remainder_size > 0 && std::abs(remainder[remainder_size - 1]) < 1e-15) --remainder_size;
    remainder.resize(remainder_size);
    std::size_t quotient_size = quotient.size();
    while (quotient_size > 0 && std::abs(quotient[quotient_size - 1]) < 1e-15) --quotient_size;
    Mat<double> quotient_out = Mat<double>::uninitialized(std::vector<std::size_t>{ quotient_size }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < quotient_size; ++i) quotient_out.dense_data[i] = quotient[i];
    Mat<double> remainder_out = Mat<double>::uninitialized(std::vector<std::size_t>{ remainder.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < remainder.size(); ++i) remainder_out.dense_data[i] = remainder[i];
    return { quotient_out, remainder_out };
}

inline Mat<double> polyder(const Mat<double>& input) {
    if (input.size() <= 1) return Mat<double>(std::vector<std::size_t>{ 1 }, 0.0);
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ input.size() - 1 }, PrecisionMode::DOUBLE);
    const double degree = static_cast<double>(input.size() - 1);
    for (std::size_t i = 0; i + 1 < input.size(); ++i) {
        out.dense_data[i] = input.dense_data[i] * (degree - static_cast<double>(i));
    }
    return out;
}

inline Mat<double> polyint(const Mat<double>& input, double constant = 0.0) {
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ input.size() + 1 }, PrecisionMode::DOUBLE);
    const double degree = static_cast<double>(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        out.dense_data[i] = input.dense_data[i] / (degree - static_cast<double>(i));
    }
    out.dense_data[input.size()] = constant;
    return out;
}

inline Mat<Complex> polyroots(const Mat<double>& coefficients) { return roots(coefficients); }
inline Mat<double> polyvalfromroots(const Mat<double>& values, const Mat<Complex>& roots_input) {
    const Mat<double> coefficients = poly(roots_input);
    return polyval(coefficients, values);
}

class poly1d {
public:
    explicit poly1d(const Mat<double>& coefficients) : _coefficients(ravel(coefficients)) {}
    poly1d(std::initializer_list<double> coefficients) : _coefficients(coefficients) {}

    const Mat<double>& coeffs() const { return _coefficients; }
    int order() const { return static_cast<int>(_coefficients.size()) - 1; }
    std::size_t size() const { return _coefficients.size(); }

    double operator()(double value) const { return polyval(_coefficients, value); }
    Mat<double> operator()(const Mat<double>& values) const { return polyval(_coefficients, values); }

    poly1d deriv() const { return poly1d(polyder(_coefficients)); }
    poly1d integ(double constant = 0.0) const { return poly1d(polyint(_coefficients, constant)); }
    Mat<Complex> roots() const { return np::compat::roots(_coefficients); }

private:
    Mat<double> _coefficients;
};
} // namespace np::compat

#endif // NP_COMPAT_POLYNOMIAL_HPP