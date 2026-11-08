#pragma once
#ifndef NP_COMPAT_EXTRAS2_HPP
#define NP_COMPAT_EXTRAS2_HPP

#include <np/matrix.hpp>
#include <np/compat/extras.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T>
Mat<T> partition(const Mat<T>& input, std::size_t kth, int axis = -1) {
    Mat<T> out = input;
    if (input.ndim() == 1) {
        kth = std::min(kth, out.size() - 1);
        std::nth_element(out.dense_data.begin(), out.dense_data.begin() + static_cast<std::ptrdiff_t>(kth), out.dense_data.end());
        return out;
    }
    const std::size_t normalized = normalize_axis_index(axis, static_cast<int>(input.ndim()));
    const std::size_t axis_size = input.shape[normalized];
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    std::vector<T> buffer(axis_size);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            for (std::size_t k = 0; k < axis_size; ++k) buffer[k] = input.dense_data[p * axis_size * post + k * post + q];
            const std::size_t index = std::min(kth, axis_size - 1);
            std::nth_element(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(index), buffer.end());
            for (std::size_t k = 0; k < axis_size; ++k) out.dense_data[p * axis_size * post + k * post + q] = buffer[k];
        }
    }
    return out;
}

template <NumericType T>
Mat<std::size_t> argpartition(const Mat<T>& input, std::size_t kth, int axis = -1) {
    Mat<T> flat = ravel(input);
    std::vector<std::size_t> indices(flat.size());
    std::iota(indices.begin(), indices.end(), 0);
    kth = std::min(kth, indices.size() - 1);
    std::nth_element(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(kth), indices.end(),
        [&](std::size_t lhs, std::size_t rhs) { return flat.dense_data[lhs] < flat.dense_data[rhs]; });
    Mat<std::size_t> out(std::vector<std::size_t>{ indices.size() }, 0);
    for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = indices[i];
    (void)axis;
    return out;
}

template <NumericType T>
Mat<T> choose(const Mat<int>& indices, const std::vector<Mat<T>>& choices) {
    Mat<T> out = Mat<T>::uninitialized(indices.shape, choices.front().precision_mode);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const int index = indices.dense_data[i];
        assert(index >= 0 && static_cast<std::size_t>(index) < choices.size());
        out.dense_data[i] = choices[static_cast<std::size_t>(index)].dense_data[i];
    }
    return out;
}
template <NumericType T>
Mat<T> choose(const Mat<int>& indices, std::initializer_list<Mat<T>> choices) {
    return choose(indices, std::vector<Mat<T>>(choices));
}

template <NumericType T>
Mat<T> convolve(const Mat<T>& input, const Mat<T>& kernel, std::string_view mode = "full") {
    Mat<T> a = ravel(input);
    Mat<T> b = ravel(kernel);
    const std::size_t full_size = a.size() + b.size() - 1;
    Mat<T> full = Mat<T>(std::vector<std::size_t>{ full_size }, T(0));
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) full.dense_data[i + j] += a.dense_data[i] * b.dense_data[j];
    }
    if (mode == "full") return full;
    if (mode == "same") {
        const std::size_t offset = (b.size() - 1) / 2;
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ a.size() }, full.precision_mode);
        for (std::size_t i = 0; i < a.size(); ++i) out.dense_data[i] = full.dense_data[i + offset];
        return out;
    }
    if (mode == "valid") {
        const std::size_t valid_size = full_size - 2 * (b.size() - 1);
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ valid_size }, full.precision_mode);
        for (std::size_t i = 0; i < valid_size; ++i) out.dense_data[i] = full.dense_data[i + b.size() - 1];
        return out;
    }
    throw std::invalid_argument("np::compat::convolve: unknown mode");
}

template <NumericType T>
Mat<T> correlate(const Mat<T>& input, const Mat<T>& kernel, std::string_view mode = "valid") {
    Mat<T> reversed = flip(ravel(kernel), 0);
    return convolve(input, reversed, mode);
}

template <NumericType T>
Mat<T> cross(const Mat<T>& lhs, const Mat<T>& rhs) {
    Mat<T> a = ravel(lhs);
    Mat<T> b = ravel(rhs);
    assert(a.size() == 3 && b.size() == 3);
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ 3 }, lhs.precision_mode);
    out.dense_data[0] = a[1] * b[2] - a[2] * b[1];
    out.dense_data[1] = a[2] * b[0] - a[0] * b[2];
    out.dense_data[2] = a[0] * b[1] - a[1] * b[0];
    return out;
}

template <NumericType T>
Mat<T> cumulative_sum(const Mat<T>& input) { return cumsum(input); }
template <NumericType T>
Mat<T> cumulative_sum(const Mat<T>& input, int axis) { return cumsum(input, axis); }
template <NumericType T>
Mat<T> cumulative_prod(const Mat<T>& input) { return cumprod(input); }
template <NumericType T>
Mat<T> cumulative_prod(const Mat<T>& input, int axis) { return cumprod(input, axis); }

template <NumericType T>
Mat<T> ediff1d(const Mat<T>& input) {
    Mat<T> flat = ravel(input);
    if (flat.size() <= 1) return Mat<T>(std::vector<std::size_t>{ 0 }, T(0));
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ flat.size() - 1 }, input.precision_mode);
    for (std::size_t i = 1; i < flat.size(); ++i) out.dense_data[i - 1] = flat.dense_data[i] - flat.dense_data[i - 1];
    return out;
}

template <NumericType T>
std::pair<Mat<T>, Mat<int>> frexp(const Mat<T>& input) {
    Mat<T> mantissa = Mat<T>::uninitialized(input.shape, input.precision_mode);
    Mat<int> exponent = Mat<int>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) {
        int power = 0;
        mantissa.dense_data[i] = static_cast<T>(std::frexp(static_cast<double>(input.dense_data[i]), &power));
        exponent.dense_data[i] = power;
    }
    return { mantissa, exponent };
}

template <NumericType T>
Mat<T> ldexp(const Mat<T>& input, const Mat<int>& exponents) {
    Mat<T> out = Mat<T>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) {
        out.dense_data[i] = static_cast<T>(std::ldexp(static_cast<double>(input.dense_data[i]), exponents.dense_data[i]));
    }
    return out;
}

template <NumericType T>
std::pair<Mat<T>, Mat<T>> modf(const Mat<T>& input) {
    Mat<T> fractional = Mat<T>::uninitialized(input.shape, input.precision_mode);
    Mat<T> integral = Mat<T>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) {
        double integral_part = 0.0;
        fractional.dense_data[i] = static_cast<T>(std::modf(static_cast<double>(input.dense_data[i]), &integral_part));
        integral.dense_data[i] = static_cast<T>(integral_part);
    }
    return { fractional, integral };
}

template <NumericType T>
Mat<T> resize(const Mat<T>& input, const std::vector<std::size_t>& shape) {
    Mat<T> flat = ravel(input);
    std::size_t total = 1;
    for (std::size_t dimension : shape) total *= dimension;
    Mat<T> out = Mat<T>::uninitialized(shape, input.precision_mode);
    for (std::size_t i = 0; i < total; ++i) out.dense_data[i] = flat.dense_data[i % flat.size()];
    return out;
}

template <NumericType T>
Mat<T> rollaxis(const Mat<T>& input, int axis, int start = 0) {
    const int ndim = static_cast<int>(input.ndim());
    axis = static_cast<int>(normalize_axis_index(axis, ndim));
    if (start < 0) start += ndim;
    std::vector<int> axes(static_cast<std::size_t>(ndim));
    std::iota(axes.begin(), axes.end(), 0);
    const int moved = axes[static_cast<std::size_t>(axis)];
    axes.erase(axes.begin() + axis);
    if (start > axis) --start;
    start = std::clamp(start, 0, ndim - 1);
    axes.insert(axes.begin() + start, moved);
    return transpose(input, axes);
}

template <NumericType T>
Mat<bool> isin(const Mat<T>& elements, const Mat<T>& test_elements) {
    Mat<T> tests = ravel(test_elements);
    Mat<T> flat = ravel(elements);
    Mat<bool> out = Mat<bool>::uninitialized(std::vector<std::size_t>{ flat.size() });
    for (std::size_t i = 0; i < flat.size(); ++i) {
        out.dense_data[i] = std::find(tests.dense_data.begin(), tests.dense_data.end(), flat.dense_data[i]) != tests.dense_data.end();
    }
    return out;
}

template <NumericType T>
Mat<T> setdiff1d(const Mat<T>& lhs, const Mat<T>& rhs) {
    Mat<T> left = unique(lhs).values;
    Mat<T> right = unique(rhs).values;
    std::vector<T> result;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (std::find(right.dense_data.begin(), right.dense_data.end(), left.dense_data[i]) == right.dense_data.end()) {
            result.push_back(left.dense_data[i]);
        }
    }
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ result.size() }, lhs.precision_mode);
    for (std::size_t i = 0; i < result.size(); ++i) out.dense_data[i] = result[i];
    return out;
}

template <NumericType T>
Mat<T> intersect1d(const Mat<T>& lhs, const Mat<T>& rhs) {
    Mat<T> left = unique(lhs).values;
    Mat<T> right = unique(rhs).values;
    std::vector<T> result;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (std::find(right.dense_data.begin(), right.dense_data.end(), left.dense_data[i]) != right.dense_data.end()) {
            result.push_back(left.dense_data[i]);
        }
    }
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ result.size() }, lhs.precision_mode);
    for (std::size_t i = 0; i < result.size(); ++i) out.dense_data[i] = result[i];
    return out;
}

template <NumericType T>
Mat<T> union1d(const Mat<T>& lhs, const Mat<T>& rhs) {
    std::vector<T> combined(lhs.dense_data.begin(), lhs.dense_data.end());
    combined.insert(combined.end(), rhs.dense_data.begin(), rhs.dense_data.end());
    std::sort(combined.begin(), combined.end());
    combined.erase(std::unique(combined.begin(), combined.end()), combined.end());
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ combined.size() }, lhs.precision_mode);
    for (std::size_t i = 0; i < combined.size(); ++i) out.dense_data[i] = combined[i];
    return out;
}

template <NumericType T>
Mat<T> setxor1d(const Mat<T>& lhs, const Mat<T>& rhs) {
    const Mat<T> left_only = setdiff1d(lhs, rhs);
    const Mat<T> right_only = setdiff1d(rhs, lhs);
    return union1d(left_only, right_only);
}

template <NumericType T>
Mat<T> take_along_axis(const Mat<T>& input, const Mat<std::size_t>& indices, int axis = 0) {
    assert(input.ndim() == 2 && indices.ndim() == 2);
    const std::size_t normalized = normalize_axis_index(axis, 2);
    assert(indices.shape[0] == input.shape[0] && indices.shape[1] == input.shape[1]);
    Mat<T> out = Mat<T>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t row = 0; row < input.shape[0]; ++row) {
        for (std::size_t column = 0; column < input.shape[1]; ++column) {
            const std::size_t index = indices.dense_data[row * input.shape[1] + column];
            out.dense_data[row * input.shape[1] + column] = normalized == 1
                ? input.dense_data[row * input.shape[1] + index]
                : input.dense_data[index * input.shape[1] + column];
        }
    }
    return out;
}

template <NumericType T>
Mat<T> put_along_axis(Mat<T> input, const Mat<std::size_t>& indices, const Mat<T>& values, int axis = 0) {
    assert(input.ndim() == 2 && indices.ndim() == 2);
    const std::size_t normalized = normalize_axis_index(axis, 2);
    Mat<T> value_flat = ravel(values);
    for (std::size_t row = 0; row < input.shape[0]; ++row) {
        for (std::size_t column = 0; column < input.shape[1]; ++column) {
            const std::size_t index = indices.dense_data[row * input.shape[1] + column];
            const T value = value_flat.dense_data[row * input.shape[1] + column];
            if (normalized == 1) input.dense_data[row * input.shape[1] + index] = value;
            else input.dense_data[index * input.shape[1] + column] = value;
        }
    }
    return input;
}

template <NumericType T>
Mat<double> histogram_bin_edges(const Mat<T>& input, std::size_t bins = 10) {
    return histogram(input, bins).edges;
}

inline std::vector<std::string> einsum_path(std::string_view equation) {
    return std::vector<std::string>{ std::string(equation) };
}

} // namespace np::compat

#endif // NP_COMPAT_EXTRAS2_HPP