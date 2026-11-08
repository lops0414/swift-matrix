#pragma once
#ifndef NP_COMPAT_EXTRAS4_HPP
#define NP_COMPAT_EXTRAS4_HPP

#include <np/matrix.hpp>
#include <np/compat/manipulation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T>
Mat<T> array(const Mat<T>& input) { return input; }

template <NumericType T>
Mat<T> array(std::initializer_list<T> values) { return Mat<T>(values); }

template <NumericType T>
Mat<T> asarray(const Mat<T>& input) { return input; }

template <NumericType T>
Mat<T> asanyarray(const Mat<T>& input) { return input; }

template <NumericType T>
Mat<T> ascontiguousarray(const Mat<T>& input) { return input; }

template <NumericType T>
Mat<T> asfortranarray(const Mat<T>& input) { return input; }

template <NumericType T>
Mat<T> copy(const Mat<T>& input) { return input; }

template <NumericType T>
Mat<T> empty(const std::vector<std::size_t>& shape) { return Mat<T>::uninitialized(shape); }

template <NumericType T>
Mat<T> empty_like(const Mat<T>& input) { return Mat<T>::uninitialized(input.shape, input.precision_mode); }

template <NumericType T>
Mat<T> zeros(const std::vector<std::size_t>& shape) { return Mat<T>(shape, T(0)); }

template <NumericType T>
Mat<T> zeros_like(const Mat<T>& input) { return Mat<T>(input.shape, T(0), input.precision_mode); }

template <NumericType T>
Mat<T> ones(const std::vector<std::size_t>& shape) { return Mat<T>(shape, T(1)); }

template <NumericType T>
Mat<T> ones_like(const Mat<T>& input) { return Mat<T>(input.shape, T(1), input.precision_mode); }

template <NumericType T>
Mat<T> full(const std::vector<std::size_t>& shape, T value) { return Mat<T>(shape, value); }

template <NumericType T>
Mat<T> full_like(const Mat<T>& input, T value) { return Mat<T>(input.shape, value, input.precision_mode); }

template <NumericType T>
Mat<T> copyto(Mat<T>& destination, const Mat<T>& source) {
    destination = source;
    return destination;
}

template <NumericType T>
Mat<T> arange(T start, T stop, T step = T(1)) { return Mat<T>::arange(start, stop, step); }

template <NumericType T>
Mat<T> linspace(T start, T stop, std::size_t count = 50) { return Mat<T>::linspace(start, stop, count); }

template <NumericType T>
Mat<T> logspace(T start, T stop, std::size_t count = 50, T base = T(10)) {
    Mat<T> exponents = linspace(start, stop, count);
    Mat<T> out = Mat<T>::uninitialized(exponents.shape, exponents.precision_mode);
    for (std::size_t i = 0; i < exponents.size(); ++i) out.dense_data[i] = static_cast<T>(std::pow(static_cast<double>(base), static_cast<double>(exponents.dense_data[i])));
    return out;
}

template <NumericType T>
Mat<T> geomspace(T start, T stop, std::size_t count = 50) {
    const double log_start = std::log(static_cast<double>(start));
    const double log_stop = std::log(static_cast<double>(stop));
    Mat<T> exponents = linspace(static_cast<T>(log_start), static_cast<T>(log_stop), count);
    Mat<T> out = Mat<T>::uninitialized(exponents.shape, exponents.precision_mode);
    for (std::size_t i = 0; i < exponents.size(); ++i) out.dense_data[i] = static_cast<T>(std::exp(static_cast<double>(exponents.dense_data[i])));
    return out;
}

template <std::integral T>
Mat<int> bitwise_count(const Mat<T>& input) {
    Mat<int> out = Mat<int>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) {
        out.dense_data[i] = static_cast<int>(std::popcount(static_cast<unsigned long long>(input.dense_data[i])));
    }
    return out;
}

inline Mat<std::size_t> mask_indices(std::size_t n, bool upper, int k = 0) {
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const bool keep = upper ? static_cast<long long>(j) >= static_cast<long long>(i) + k
                : static_cast<long long>(j) <= static_cast<long long>(i) + k;
            if (keep) indices.push_back(i * n + j);
        }
    }
    Mat<std::size_t> out(std::vector<std::size_t>{ indices.size() }, 0);
    for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = indices[i];
    return out;
}

} // namespace np::compat

#endif // NP_COMPAT_EXTRAS4_HPP