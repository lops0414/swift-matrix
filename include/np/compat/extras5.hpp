#pragma once
#ifndef NP_COMPAT_EXTRAS5_HPP
#define NP_COMPAT_EXTRAS5_HPP

#include <np/matrix.hpp>
#include <np/compat/extras4.hpp>
#include <np/compat/extras.hpp>
#include <np/compat/random_extra.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T>
Mat<T> diff(const Mat<T>& input, int n = 1, int axis = -1) {
    Mat<T> result = input;
    for (int order = 0; order < n; ++order) {
        if (result.size() <= 1) return Mat<T>(std::vector<std::size_t>{ 0 }, T(0));
        if (result.ndim() == 1) {
            Mat<T> next = Mat<T>::uninitialized(std::vector<std::size_t>{ result.size() - 1 }, result.precision_mode);
            for (std::size_t i = 1; i < result.size(); ++i) next.dense_data[i - 1] = result.dense_data[i] - result.dense_data[i - 1];
            result = next;
        }
        else {
            const std::size_t normalized = normalize_axis_index(axis, static_cast<int>(result.ndim()));
            std::vector<std::size_t> shape = result.shape;
            shape[normalized] -= 1;
            Mat<T> next = Mat<T>::uninitialized(shape, result.precision_mode);
            const std::size_t axis_size = result.shape[normalized];
            const std::size_t pre = shape_product(result.shape, 0, normalized);
            const std::size_t post = shape_product(result.shape, normalized + 1, result.shape.size());
            for (std::size_t p = 0; p < pre; ++p) {
                for (std::size_t k = 0; k + 1 < axis_size; ++k) {
                    for (std::size_t q = 0; q < post; ++q) {
                        next.dense_data[p * (axis_size - 1) * post + k * post + q] =
                            result.dense_data[p * axis_size * post + (k + 1) * post + q] -
                            result.dense_data[p * axis_size * post + k * post + q];
                    }
                }
            }
            result = next;
        }
    }
    return result;
}

template <NumericType T>
std::vector<Mat<T>> gradient(const Mat<T>& input, T spacing = T(1), int axis = -1) {
    std::vector<Mat<T>> result;
    const int ndim = static_cast<int>(input.ndim());
    if (ndim == 1) {
        Mat<T> derivative = Mat<T>::uninitialized(input.shape, input.precision_mode);
        const std::size_t n = input.size();
        if (n == 1) {
            derivative.dense_data[0] = T(0);
        }
        else {
            derivative.dense_data[0] = (input.dense_data[1] - input.dense_data[0]) / spacing;
            derivative.dense_data[n - 1] = (input.dense_data[n - 1] - input.dense_data[n - 2]) / spacing;
            for (std::size_t i = 1; i + 1 < n; ++i) {
                derivative.dense_data[i] = (input.dense_data[i + 1] - input.dense_data[i - 1]) / (T(2) * spacing);
            }
        }
        result.push_back(derivative);
        return result;
    }
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    Mat<T> derivative = Mat<T>::uninitialized(input.shape, input.precision_mode);
    const std::size_t axis_size = input.shape[normalized];
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t k = 0; k < axis_size; ++k) {
            for (std::size_t q = 0; q < post; ++q) {
                auto at = [&](std::size_t index) {
                    return input.dense_data[p * axis_size * post + index * post + q];
                };
                if (axis_size == 1) derivative.dense_data[p * axis_size * post + k * post + q] = T(0);
                else if (k == 0) derivative.dense_data[p * axis_size * post + k * post + q] = (at(1) - at(0)) / spacing;
                else if (k + 1 == axis_size) derivative.dense_data[p * axis_size * post + k * post + q] = (at(k) - at(k - 1)) / spacing;
                else derivative.dense_data[p * axis_size * post + k * post + q] = (at(k + 1) - at(k - 1)) / (T(2) * spacing);
            }
        }
    }
    result.push_back(derivative);
    return result;
}

template <NumericType T>
T trapezoid(const Mat<T>& values, T spacing = T(1)) {
    Mat<T> flat = ravel(values);
    if (flat.size() < 2) return T(0);
    T result = T(0);
    for (std::size_t i = 1; i < flat.size(); ++i) {
        result += (flat.dense_data[i - 1] + flat.dense_data[i]) * T(0.5) * spacing;
    }
    return result;
}

template <NumericType T>
T trapz(const Mat<T>& values, T spacing = T(1)) { return trapezoid(values, spacing); }

template <NumericType T>
Mat<T> unwrap(const Mat<T>& input, T discontinuity = static_cast<T>(std::numbers::pi_v<double>)) {
    Mat<T> flat = ravel(input);
    Mat<T> out = Mat<T>::uninitialized(flat.shape, flat.precision_mode);
    if (flat.size() == 0) return out;
    out.dense_data[0] = flat.dense_data[0];
    T offset = T(0);
    for (std::size_t i = 1; i < flat.size(); ++i) {
        T difference = flat.dense_data[i] - flat.dense_data[i - 1];
        while (difference > discontinuity) {
            difference -= static_cast<T>(2.0 * std::numbers::pi_v<double>);
            offset -= static_cast<T>(2.0 * std::numbers::pi_v<double>);
        }
        while (difference < -discontinuity) {
            difference += static_cast<T>(2.0 * std::numbers::pi_v<double>);
            offset += static_cast<T>(2.0 * std::numbers::pi_v<double>);
        }
        out.dense_data[i] = flat.dense_data[i] + offset;
    }
    return out;
}

template <NumericType T>
std::pair<Mat<std::size_t>, Mat<std::size_t>> diag_indices_from(const Mat<T>& input) {
    assert(input.ndim() == 2);
    return diag_indices(std::min(input.shape[0], input.shape[1]));
}

template <NumericType T>
std::pair<Mat<std::size_t>, Mat<std::size_t>> tril_indices_from(const Mat<T>& input, int k = 0) {
    assert(input.ndim() == 2);
    return tril_indices(input.shape[0], k, input.shape[1]);
}

template <NumericType T>
std::pair<Mat<std::size_t>, Mat<std::size_t>> triu_indices_from(const Mat<T>& input, int k = 0) {
    assert(input.ndim() == 2);
    return triu_indices(input.shape[0], k, input.shape[1]);
}

template <NumericType T>
Mat<T> require(const Mat<T>& input, int requirements = 0) {
    (void)requirements;
    return input;
}

template <NumericType T>
Mat<T> where(const Mat<bool>& condition, const Mat<T>& x, const Mat<T>& y) {
    const std::vector<std::size_t> shape = detail::broadcast_shape(condition.shape, x.shape);
    Mat<T> out = Mat<T>::uninitialized(shape, x.precision_mode);
    const auto out_strides = detail::compute_strides(shape);
    const auto condition_strides = detail::compute_strides(condition.shape);
    const auto x_strides = detail::compute_strides(x.shape);
    const auto y_strides = detail::compute_strides(y.shape);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const bool select = condition.dense_data[detail::broadcast_offset(i, shape, out_strides, condition.shape, condition_strides)];
        out.dense_data[i] = select
            ? x.dense_data[detail::broadcast_offset(i, shape, out_strides, x.shape, x_strides)]
            : y.dense_data[detail::broadcast_offset(i, shape, out_strides, y.shape, y_strides)];
    }
    return out;
}

inline Mat<std::size_t> where(const Mat<bool>& condition) {
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < condition.size(); ++i) if (condition.dense_data[i]) indices.push_back(i);
    Mat<std::size_t> out(std::vector<std::size_t>{ indices.size() }, 0);
    for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = indices[i];
    return out;
}

template <NumericType T>
Mat<T> f(double dfn, double dfd, const std::vector<std::size_t>& shape_value) {
    return f_distribution<T>(dfn, dfd, shape_value);
}

} // namespace np::compat

#endif // NP_COMPAT_EXTRAS5_HPP