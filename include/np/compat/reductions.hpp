#pragma once
#ifndef NP_COMPAT_REDUCTIONS_HPP
#define NP_COMPAT_REDUCTIONS_HPP

#include <np/matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>

namespace np::compat {

using np::Mat;

inline int normalize_axis(int axis, int ndim) {
    if (axis < 0) axis += ndim;
    return axis;
}

template <class T, class Op>
Mat<T> reduce_axis(const Mat<T>& input, int axis, T init, Op op) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    assert(axis >= 0 && axis < ndim);
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    std::size_t pre = 1;
    std::size_t post = 1;
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];

    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) {
        if (i != axis) out_shape.push_back(input.shape[static_cast<std::size_t>(i)]);
    }
    if (out_shape.empty()) out_shape = { 1 };

    Mat<T> out(out_shape, init);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            T accumulator = init;
            for (std::size_t k = 0; k < axis_size; ++k) {
                accumulator = op(accumulator, input.dense_data[p * axis_size * post + k * post + q]);
            }
            out.dense_data[p * post + q] = accumulator;
        }
    }
    return out;
}

template <class T, class Init, class Op>
Mat<size_t> arg_reduce_axis(const Mat<T>& input, int axis, Init init, Op better) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    assert(axis >= 0 && axis < ndim);
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    std::size_t pre = 1;
    std::size_t post = 1;
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];

    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) {
        if (i != axis) out_shape.push_back(input.shape[static_cast<std::size_t>(i)]);
    }
    if (out_shape.empty()) out_shape = { 1 };

    Mat<size_t> out(out_shape, 0);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            T best = init;
            std::size_t best_index = 0;
            bool first = true;
            for (std::size_t k = 0; k < axis_size; ++k) {
                const T value = input.dense_data[p * axis_size * post + k * post + q];
                if (first || better(value, best)) {
                    best = value;
                    best_index = k;
                    first = false;
                }
            }
            out.dense_data[p * post + q] = best_index;
        }
    }
    return out;
}

// --------------------------- sums / products --------------------------------
template <NumericType T>
T sum(const Mat<T>& input) {
    return input.sum();
}
template <NumericType T>
Mat<T> sum(const Mat<T>& input, int axis) {
    return input.sum(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim()))));
}

template <NumericType T>
T prod(const Mat<T>& input) {
    T result = T(1);
    for (std::size_t i = 0; i < input.size(); ++i) result *= input.dense_data[i];
    return result;
}
template <NumericType T>
Mat<T> prod(const Mat<T>& input, int axis) {
    return reduce_axis(input, axis, T(1), [](T a, T b) { return a * b; });
}

template <NumericType T>
Mat<T> cumsum(const Mat<T>& input) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{input.size()}, input.precision_mode);
    T accumulator = T(0);
    for (std::size_t i = 0; i < input.size(); ++i) {
        accumulator += input.dense_data[i];
        out.dense_data[i] = accumulator;
    }
    return out;
}
template <NumericType T>
Mat<T> cumsum(const Mat<T>& input, int axis) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    Mat<T> out = input;
    std::size_t pre = 1;
    std::size_t post = 1;
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            T accumulator = T(0);
            for (std::size_t k = 0; k < axis_size; ++k) {
                const std::size_t index = p * axis_size * post + k * post + q;
                accumulator += input.dense_data[index];
                out.dense_data[index] = accumulator;
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> cumprod(const Mat<T>& input) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{input.size()}, input.precision_mode);
    T accumulator = T(1);
    for (std::size_t i = 0; i < input.size(); ++i) {
        accumulator *= input.dense_data[i];
        out.dense_data[i] = accumulator;
    }
    return out;
}
template <NumericType T>
Mat<T> cumprod(const Mat<T>& input, int axis) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    Mat<T> out = input;
    std::size_t pre = 1;
    std::size_t post = 1;
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            T accumulator = T(1);
            for (std::size_t k = 0; k < axis_size; ++k) {
                const std::size_t index = p * axis_size * post + k * post + q;
                accumulator *= input.dense_data[index];
                out.dense_data[index] = accumulator;
            }
        }
    }
    return out;
}

// --------------------------- means / variance -------------------------------
template <NumericType T>
T mean(const Mat<T>& input) { return input.mean(); }
template <NumericType T>
Mat<T> mean(const Mat<T>& input, int axis) {
    return input.mean(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim()))));
}
template <NumericType T>
T var(const Mat<T>& input) { return input.var(); }
template <NumericType T>
Mat<T> var(const Mat<T>& input, int axis) {
    return input.var(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim()))));
}
template <NumericType T>
T stddev(const Mat<T>& input) { return input.std(); }
template <NumericType T>
Mat<T> stddev(const Mat<T>& input, int axis) {
    return input.std(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim()))));
}
template <NumericType T>
T std(const Mat<T>& input) { return stddev(input); }
template <NumericType T>
Mat<T> std(const Mat<T>& input, int axis) { return stddev(input, axis); }

template <NumericType T>
T average(const Mat<T>& input) { return mean(input); }
template <NumericType T>
Mat<T> average(const Mat<T>& input, int axis) { return mean(input, axis); }

// --------------------------- extrema / args ---------------------------------
template <NumericType T>
T min(const Mat<T>& input) { return input.min(); }
template <NumericType T>
Mat<T> min(const Mat<T>& input, int axis) {
    return input.min(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim()))));
}
template <NumericType T>
T max(const Mat<T>& input) { return input.max(); }
template <NumericType T>
Mat<T> max(const Mat<T>& input, int axis) {
    return input.max(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim()))));
}
template <NumericType T>
T amin(const Mat<T>& input) { return min(input); }
template <NumericType T>
Mat<T> amin(const Mat<T>& input, int axis) { return min(input, axis); }
template <NumericType T>
T amax(const Mat<T>& input) { return max(input); }
template <NumericType T>
Mat<T> amax(const Mat<T>& input, int axis) { return max(input, axis); }

template <NumericType T>
size_t argmin(const Mat<T>& input) { return input.argmin(); }
template <NumericType T>
Mat<size_t> argmin(const Mat<T>& input, int axis) { return input.argmin(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim())))); }
template <NumericType T>
size_t argmax(const Mat<T>& input) { return input.argmax(); }
template <NumericType T>
Mat<size_t> argmax(const Mat<T>& input, int axis) { return input.argmax(static_cast<std::size_t>(normalize_axis(axis, static_cast<int>(input.ndim())))); }

template <NumericType T>
T ptp(const Mat<T>& input) { return max(input) - min(input); }
template <NumericType T>
Mat<T> ptp(const Mat<T>& input, int axis) {
    return max(input, axis) - min(input, axis);
}

// --------------------------- predicates -------------------------------------
template <NumericType T>
bool all(const Mat<T>& input) { return input.all(); }
template <NumericType T>
Mat<bool> all(const Mat<T>& input, int axis) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    std::size_t pre = 1;
    std::size_t post = 1;
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];
    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) if (i != axis) out_shape.push_back(input.shape[static_cast<std::size_t>(i)]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<bool> out(out_shape, true);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            bool accumulator = true;
            for (std::size_t k = 0; k < axis_size; ++k) {
                accumulator = accumulator && (input.dense_data[p * axis_size * post + k * post + q] != T(0));
            }
            out.dense_data[p * post + q] = accumulator;
        }
    }
    return out;
}
template <NumericType T>
bool any(const Mat<T>& input) { return input.any(); }
template <NumericType T>
Mat<bool> any(const Mat<T>& input, int axis) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    std::size_t pre = 1;
    std::size_t post = 1;
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];
    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) if (i != axis) out_shape.push_back(input.shape[static_cast<std::size_t>(i)]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<bool> out(out_shape, false);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            bool accumulator = false;
            for (std::size_t k = 0; k < axis_size; ++k) {
                accumulator = accumulator || (input.dense_data[p * axis_size * post + k * post + q] != T(0));
            }
            out.dense_data[p * post + q] = accumulator;
        }
    }
    return out;
}

template <NumericType T>
size_t count_nonzero(const Mat<T>& input) {
    size_t count = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input.dense_data[i] != T(0)) ++count;
    }
    return count;
}

// --------------------------- order statistics -------------------------------
template <NumericType T>
T median(const Mat<T>& input) {
    std::vector<T> values(input.dense_data.begin(), input.dense_data.end());
    if (values.empty()) return T(0);
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    const T upper = values[middle];
    if (values.size() % 2 == 1) return upper;
    std::nth_element(values.begin(), values.begin() + middle - 1, values.begin() + middle);
    return (values[middle - 1] + upper) / T(2);
}

template <NumericType T>
T percentile(const Mat<T>& input, double q) {
    std::vector<T> values(input.dense_data.begin(), input.dense_data.end());
    if (values.empty()) return T(0);
    std::sort(values.begin(), values.end());
    const double rank = (static_cast<double>(values.size()) - 1.0) * (q / 100.0);
    const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upper = std::min(lower + 1, values.size() - 1);
    const double fraction = rank - static_cast<double>(lower);
    return static_cast<T>(values[lower] * (1.0 - fraction) + values[upper] * fraction);
}

template <NumericType T>
T quantile(const Mat<T>& input, double q) { return percentile(input, q * 100.0); }

template <NumericType T>
T nanmedian(const Mat<T>& input) {
    std::vector<T> values;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isnan(input.dense_data[i])) values.push_back(input.dense_data[i]);
        }
        else values.push_back(input.dense_data[i]);
    }
    if (values.empty()) return std::numeric_limits<T>::quiet_NaN();
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    const T upper = values[middle];
    if (values.size() % 2 == 1) return upper;
    std::nth_element(values.begin(), values.begin() + middle - 1, values.begin() + middle);
    return (values[middle - 1] + upper) / T(2);
}

template <NumericType T>
T nanpercentile(const Mat<T>& input, double q) {
    std::vector<T> values;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isnan(input.dense_data[i])) values.push_back(input.dense_data[i]);
        }
        else values.push_back(input.dense_data[i]);
    }
    if (values.empty()) return std::numeric_limits<T>::quiet_NaN();
    std::sort(values.begin(), values.end());
    const double rank = (static_cast<double>(values.size()) - 1.0) * (q / 100.0);
    const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upper = std::min(lower + 1, values.size() - 1);
    const double fraction = rank - static_cast<double>(lower);
    return static_cast<T>(values[lower] * (1.0 - fraction) + values[upper] * fraction);
}
template <NumericType T>
T nanquantile(const Mat<T>& input, double q) { return nanpercentile(input, q * 100.0); }

// --------------------------- NaN-aware reductions ---------------------------
template <NumericType T>
T nansum(const Mat<T>& input) {
    T result = T(0);
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isnan(input.dense_data[i])) result += input.dense_data[i];
        }
        else result += input.dense_data[i];
    }
    return result;
}
template <NumericType T>
T nanmean(const Mat<T>& input) {
    T sum_value = T(0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isnan(input.dense_data[i])) { sum_value += input.dense_data[i]; ++count; }
        }
        else { sum_value += input.dense_data[i]; ++count; }
    }
    return count == 0 ? std::numeric_limits<T>::quiet_NaN() : sum_value / static_cast<T>(count);
}
template <NumericType T>
T nanvar(const Mat<T>& input) {
    const T average = nanmean(input);
    T accumulator = T(0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isnan(input.dense_data[i])) {
                const T difference = input.dense_data[i] - average;
                accumulator += difference * difference;
                ++count;
            }
        }
        else {
            const T difference = input.dense_data[i] - average;
            accumulator += difference * difference;
            ++count;
        }
    }
    return count == 0 ? std::numeric_limits<T>::quiet_NaN() : accumulator / static_cast<T>(count);
}
template <NumericType T>
T nanstd(const Mat<T>& input) { return static_cast<T>(std::sqrt(static_cast<double>(nanvar(input)))); }
template <NumericType T>
T nanmin(const Mat<T>& input) {
    T result = std::numeric_limits<T>::max();
    bool found = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(input.dense_data[i])) continue;
        }
        result = found ? std::min(result, input.dense_data[i]) : input.dense_data[i];
        found = true;
    }
    return found ? result : std::numeric_limits<T>::quiet_NaN();
}
template <NumericType T>
T nanmax(const Mat<T>& input) {
    T result = std::numeric_limits<T>::lowest();
    bool found = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(input.dense_data[i])) continue;
        }
        result = found ? std::max(result, input.dense_data[i]) : input.dense_data[i];
        found = true;
    }
    return found ? result : std::numeric_limits<T>::quiet_NaN();
}
template <NumericType T>
T nanprod(const Mat<T>& input) {
    T result = T(1);
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(input.dense_data[i])) continue;
        }
        result *= input.dense_data[i];
    }
    return result;
}
template <NumericType T>
size_t nanargmin(const Mat<T>& input) {
    size_t best = 0;
    bool found = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(input.dense_data[i])) continue;
        }
        if (!found || input.dense_data[i] < input.dense_data[best]) { best = i; found = true; }
    }
    return best;
}
template <NumericType T>
size_t nanargmax(const Mat<T>& input) {
    size_t best = 0;
    bool found = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(input.dense_data[i])) continue;
        }
        if (!found || input.dense_data[i] > input.dense_data[best]) { best = i; found = true; }
    }
    return best;
}

// --------------------------- covariance / correlation -----------------------
template <NumericType T>
double cov(const Mat<T>& lhs, const Mat<T>& rhs) {
    assert(lhs.size() == rhs.size());
    const double lhs_mean = static_cast<double>(mean(lhs));
    const double rhs_mean = static_cast<double>(mean(rhs));
    double accumulator = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        accumulator += (static_cast<double>(lhs.dense_data[i]) - lhs_mean) *
            (static_cast<double>(rhs.dense_data[i]) - rhs_mean);
    }
    return accumulator / static_cast<double>(lhs.size() - 1);
}
template <NumericType T>
double corrcoef(const Mat<T>& lhs, const Mat<T>& rhs) {
    assert(lhs.size() == rhs.size());
    const double lhs_mean = static_cast<double>(mean(lhs));
    const double rhs_mean = static_cast<double>(mean(rhs));
    double covariance = 0.0;
    double lhs_variance = 0.0;
    double rhs_variance = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const double lhs_difference = static_cast<double>(lhs.dense_data[i]) - lhs_mean;
        const double rhs_difference = static_cast<double>(rhs.dense_data[i]) - rhs_mean;
        covariance += lhs_difference * rhs_difference;
        lhs_variance += lhs_difference * lhs_difference;
        rhs_variance += rhs_difference * rhs_difference;
    }
    return covariance / std::sqrt(lhs_variance * rhs_variance);
}


template <NumericType T, class Fn>
Mat<T> nan_axis_reduce(const Mat<T>& input, int axis, Fn function) {
    const int ndim = static_cast<int>(input.ndim());
    axis = normalize_axis(axis, ndim);
    const std::size_t axis_size = input.shape[static_cast<std::size_t>(axis)];
    std::size_t pre = 1, post = 1;
    for (int i = 0; i < axis; ++i) pre *= input.shape[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= input.shape[static_cast<std::size_t>(i)];
    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) if (i != axis) out_shape.push_back(input.shape[static_cast<std::size_t>(i)]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    std::vector<T> values;
    values.reserve(axis_size);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            values.clear();
            for (std::size_t k = 0; k < axis_size; ++k) {
                const T value = input.dense_data[p * axis_size * post + k * post + q];
                if constexpr (std::is_floating_point_v<T>) {
                    if (std::isnan(value)) continue;
                }
                values.push_back(value);
            }
            out.dense_data[p * post + q] = function(values);
        }
    }
    return out;
}

template <NumericType T>
Mat<T> nanmedian(const Mat<T>& input, int axis) {
    return nan_axis_reduce(input, axis, [](std::vector<T>& values) {
        if (values.empty()) return std::numeric_limits<T>::quiet_NaN();
        const std::size_t middle = values.size() / 2;
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle), values.end());
        const T upper = values[middle];
        if (values.size() % 2 == 1) return upper;
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle - 1), values.begin() + static_cast<std::ptrdiff_t>(middle));
        return (values[middle - 1] + upper) / T(2);
        });
}

template <NumericType T>
Mat<T> nanpercentile(const Mat<T>& input, double q, int axis) {
    return nan_axis_reduce(input, axis, [q](std::vector<T>& values) {
        if (values.empty()) return std::numeric_limits<T>::quiet_NaN();
        std::sort(values.begin(), values.end());
        const double rank = (static_cast<double>(values.size()) - 1.0) * (q / 100.0);
        const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
        const std::size_t upper = std::min(lower + 1, values.size() - 1);
        const double fraction = rank - static_cast<double>(lower);
        return static_cast<T>(values[lower] * (1.0 - fraction) + values[upper] * fraction);
        });
}
template <NumericType T>
Mat<T> nanquantile(const Mat<T>& input, double q, int axis) { return nanpercentile(input, q * 100.0, axis); }
} // namespace np::compat

#endif // NP_COMPAT_REDUCTIONS_HPP