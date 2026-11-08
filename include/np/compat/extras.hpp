#pragma once
#ifndef NP_COMPAT_EXTRAS_HPP
#define NP_COMPAT_EXTRAS_HPP

#include <np/matrix.hpp>
#include <np/compat/manipulation.hpp>
#include <np/compat/einsum.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T>
Mat<std::size_t> bincount(const Mat<T>& input, std::size_t minlength = 0) {
    Mat<T> flat = ravel(input);
    std::size_t maximum = minlength;
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const long long value = static_cast<long long>(flat.dense_data[i]);
        if (value < 0) throw std::invalid_argument("np::compat::bincount: negative values are not allowed");
        maximum = std::max(maximum, static_cast<std::size_t>(value + 1));
    }
    Mat<std::size_t> counts(std::vector<std::size_t>{ maximum }, 0);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        counts.dense_data[static_cast<std::size_t>(flat.dense_data[i])]++;
    }
    return counts;
}

template <NumericType T>
Mat<std::size_t> digitize(const Mat<T>& input, const Mat<T>& bins, bool right = false) {
    Mat<T> flat = ravel(input);
    Mat<T> sorted_bins = sort(bins);
    Mat<std::size_t> out(std::vector<std::size_t>{ flat.size() }, 0);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const auto iterator = right
            ? std::upper_bound(sorted_bins.dense_data.begin(), sorted_bins.dense_data.end(), flat.dense_data[i])
            : std::lower_bound(sorted_bins.dense_data.begin(), sorted_bins.dense_data.end(), flat.dense_data[i]);
        out.dense_data[i] = static_cast<std::size_t>(iterator - sorted_bins.dense_data.begin());
    }
    return out;
}

inline Mat<double> interp(const Mat<double>& x, const Mat<double>& xp, const Mat<double>& fp) {
    Mat<double> points = ravel(xp);
    Mat<double> values = ravel(fp);
    Mat<double> query = ravel(x);
    Mat<double> out = Mat<double>::uninitialized(std::vector<std::size_t>{ query.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < query.size(); ++i) {
        if (query.dense_data[i] <= points.dense_data.front()) out.dense_data[i] = values.dense_data.front();
        else if (query.dense_data[i] >= points.dense_data.back()) out.dense_data[i] = values.dense_data.back();
        else {
            const auto upper = std::upper_bound(points.dense_data.begin(), points.dense_data.end(), query.dense_data[i]);
            const std::size_t high = static_cast<std::size_t>(upper - points.dense_data.begin());
            const std::size_t low = high - 1;
            const double fraction = (query.dense_data[i] - points.dense_data[low]) /
                (points.dense_data[high] - points.dense_data[low]);
            out.dense_data[i] = values.dense_data[low] + fraction * (values.dense_data[high] - values.dense_data[low]);
        }
    }
    return out;
}

struct HistogramResult {
    Mat<std::size_t> counts;
    Mat<double> edges;
};

template <NumericType T>
HistogramResult histogram(const Mat<T>& input, std::size_t bins = 10) {
    Mat<T> flat = ravel(input);
    const double minimum = static_cast<double>(np::compat::min(flat));
    const double maximum = static_cast<double>(np::compat::max(flat));
    const double width = maximum > minimum ? (maximum - minimum) / static_cast<double>(bins) : 1.0;
    HistogramResult result;
    result.edges = Mat<double>::uninitialized(std::vector<std::size_t>{ bins + 1 }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i <= bins; ++i) result.edges.dense_data[i] = minimum + width * static_cast<double>(i);
    result.counts = Mat<std::size_t>(std::vector<std::size_t>{ bins }, 0);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        std::size_t index = static_cast<std::size_t>((static_cast<double>(flat.dense_data[i]) - minimum) / width);
        if (index >= bins) index = bins - 1;
        result.counts.dense_data[index]++;
    }
    return result;
}

struct Histogram2DResult {
    Mat<std::size_t> counts;
    Mat<double> x_edges;
    Mat<double> y_edges;
};

template <NumericType T>
Histogram2DResult histogram2d(const Mat<T>& x, const Mat<T>& y, std::size_t bins = 10) {
    const HistogramResult x_histogram = histogram(x, bins);
    const HistogramResult y_histogram = histogram(y, bins);
    Histogram2DResult result;
    result.counts = Mat<std::size_t>(std::vector<std::size_t>{ bins, bins }, 0);
    result.x_edges = x_histogram.edges;
    result.y_edges = y_histogram.edges;
    const double x_min = x_histogram.edges.dense_data[0];
    const double x_width = x_histogram.edges.dense_data[1] - x_histogram.edges.dense_data[0];
    const double y_min = y_histogram.edges.dense_data[0];
    const double y_width = y_histogram.edges.dense_data[1] - y_histogram.edges.dense_data[0];
    Mat<T> x_flat = ravel(x);
    Mat<T> y_flat = ravel(y);
    for (std::size_t i = 0; i < x_flat.size(); ++i) {
        std::size_t xi = static_cast<std::size_t>((static_cast<double>(x_flat.dense_data[i]) - x_min) / x_width);
        std::size_t yi = static_cast<std::size_t>((static_cast<double>(y_flat.dense_data[i]) - y_min) / y_width);
        xi = std::min(xi, bins - 1);
        yi = std::min(yi, bins - 1);
        result.counts.dense_data[xi * bins + yi]++;
    }
    return result;
}

template <NumericType T>
Mat<T> piecewise(const Mat<T>& input, const std::vector<Mat<bool>>& conditions, const std::vector<Mat<T>>& values) {
    assert(conditions.size() == values.size());
    Mat<T> out = Mat<T>::zeros_like(input);
    for (std::size_t i = 0; i < input.size(); ++i) {
        for (std::size_t branch = 0; branch < conditions.size(); ++branch) {
            if (conditions[branch].dense_data[i]) {
                out.dense_data[i] = values[branch].dense_data[i];
                break;
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> select(const std::vector<Mat<bool>>& conditions, const std::vector<Mat<T>>& choices, T default_value = T(0)) {
    assert(conditions.size() == choices.size());
    Mat<T> out = Mat<T>::full(conditions.front().shape, default_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t branch = 0; branch < conditions.size(); ++branch) {
            if (conditions[branch].dense_data[i]) {
                out.dense_data[i] = choices[branch].dense_data[i];
                break;
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> compress(const Mat<bool>& condition, const Mat<T>& input, int axis = 0) {
    const std::size_t normalized = normalize_axis_index(axis, static_cast<int>(input.ndim()));
    std::size_t selected = 0;
    for (std::size_t i = 0; i < condition.size(); ++i) if (condition.dense_data[i]) ++selected;
    std::vector<std::size_t> out_shape = input.shape;
    out_shape[normalized] = selected;
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    const std::size_t axis_size = input.shape[normalized];
    std::size_t cursor = 0;
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t k = 0; k < axis_size; ++k) {
            if (!condition.dense_data[k]) continue;
            for (std::size_t q = 0; q < post; ++q) {
                out.dense_data[p * selected * post + cursor * post + q] = input.dense_data[p * axis_size * post + k * post + q];
            }
            ++cursor;
        }
        cursor = 0;
    }
    return out;
}

template <NumericType T>
Mat<T> extract(const Mat<bool>& condition, const Mat<T>& input) {
    Mat<bool> mask = ravel(condition);
    Mat<T> flat = ravel(input);
    std::size_t selected = 0;
    for (std::size_t i = 0; i < mask.size(); ++i) if (mask.dense_data[i]) ++selected;
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ selected }, input.precision_mode);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < flat.size(); ++i) if (mask.dense_data[i]) out.dense_data[cursor++] = flat.dense_data[i];
    return out;
}

template <NumericType T>
Mat<T> take(const Mat<T>& input, const Mat<std::size_t>& indices, int axis = 0) {
    const std::size_t normalized = normalize_axis_index(axis, static_cast<int>(input.ndim()));
    std::vector<std::size_t> out_shape = input.shape;
    out_shape[normalized] = indices.size();
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    const std::size_t axis_size = input.shape[normalized];
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t k = 0; k < indices.size(); ++k) {
            const std::size_t source = indices.dense_data[k];
            assert(source < axis_size);
            for (std::size_t q = 0; q < post; ++q) {
                out.dense_data[p * indices.size() * post + k * post + q] =
                    input.dense_data[p * axis_size * post + source * post + q];
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> put(Mat<T> input, const Mat<std::size_t>& indices, const Mat<T>& values) {
    Mat<T> flat = ravel(input);
    Mat<T> value_flat = ravel(values);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        flat.dense_data[indices.dense_data[i]] = value_flat.dense_data[i % value_flat.size()];
    }
    flat.shape = input.shape;
    return flat;
}

template <NumericType T>
Mat<T> putmask(Mat<T> input, const Mat<bool>& mask, const Mat<T>& values) {
    Mat<T> value_flat = ravel(values);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (mask.dense_data[i]) input.dense_data[i] = value_flat.dense_data[cursor++ % value_flat.size()];
    }
    return input;
}

template <NumericType T>
Mat<T> place(Mat<T> input, const Mat<bool>& mask, const Mat<T>& values) {
    Mat<T> value_flat = ravel(values);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (mask.dense_data[i]) input.dense_data[i] = value_flat.dense_data[cursor++];
    }
    return input;
}

template <NumericType T>
void fill_diagonal(Mat<T>& input, T value) {
    assert(input.ndim() == 2);
    const std::size_t n = std::min(input.shape[0], input.shape[1]);
    for (std::size_t i = 0; i < n; ++i) input.dense_data[i * input.shape[1] + i] = value;
}

template <NumericType T>
Mat<std::size_t> unravel_index(const Mat<T>& flat_indices, const std::vector<std::size_t>& shape) {
    Mat<T> flat = ravel(flat_indices);
    Mat<std::size_t> out = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ flat.size(), shape.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const std::vector<std::size_t> coords = detail::unravel_index(static_cast<std::size_t>(flat.dense_data[i]), shape);
        for (std::size_t j = 0; j < coords.size(); ++j) out.dense_data[i * shape.size() + j] = coords[j];
    }
    return out;
}

template <NumericType T>
Mat<std::size_t> ravel_multi_index(const Mat<T>& coordinates, const std::vector<std::size_t>& shape) {
    assert(coordinates.ndim() == 2 && coordinates.shape[1] == shape.size());
    Mat<std::size_t> out = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ coordinates.shape[0] }, PrecisionMode::DOUBLE);
    for (std::size_t row = 0; row < coordinates.shape[0]; ++row) {
        std::size_t index = 0;
        std::size_t stride = 1;
        for (std::size_t axis = shape.size(); axis-- > 0;) {
            const std::size_t coordinate = static_cast<std::size_t>(coordinates.dense_data[row * shape.size() + axis]);
            index += coordinate * stride;
            stride *= shape[axis];
        }
        out.dense_data[row] = index;
    }
    return out;
}

inline std::pair<Mat<std::size_t>, Mat<std::size_t>> diag_indices(std::size_t n, std::size_t ndim = 2) {
    Mat<std::size_t> rows = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ n }, PrecisionMode::DOUBLE);
    Mat<std::size_t> cols = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ n }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < n; ++i) {
        rows.dense_data[i] = i;
        cols.dense_data[i] = i;
    }
    return { rows, cols };
}

inline std::pair<Mat<std::size_t>, Mat<std::size_t>> tril_indices(std::size_t n, int k = 0, std::size_t m = 0) {
    if (m == 0) m = n;
    std::vector<std::size_t> rows;
    std::vector<std::size_t> cols;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            if (static_cast<long long>(j) <= static_cast<long long>(i) + k) {
                rows.push_back(i);
                cols.push_back(j);
            }
        }
    }
    Mat<std::size_t> rows_out = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ rows.size() }, PrecisionMode::DOUBLE);
    Mat<std::size_t> cols_out = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ cols.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows_out.dense_data[i] = rows[i];
        cols_out.dense_data[i] = cols[i];
    }
    return { rows_out, cols_out };
}

inline std::pair<Mat<std::size_t>, Mat<std::size_t>> triu_indices(std::size_t n, int k = 0, std::size_t m = 0) {
    if (m == 0) m = n;
    std::vector<std::size_t> rows;
    std::vector<std::size_t> cols;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            if (static_cast<long long>(j) >= static_cast<long long>(i) + k) {
                rows.push_back(i);
                cols.push_back(j);
            }
        }
    }
    Mat<std::size_t> rows_out = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ rows.size() }, PrecisionMode::DOUBLE);
    Mat<std::size_t> cols_out = Mat<std::size_t>::uninitialized(std::vector<std::size_t>{ cols.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows_out.dense_data[i] = rows[i];
        cols_out.dense_data[i] = cols[i];
    }
    return { rows_out, cols_out };
}

template <NumericType T, class Fn>
Mat<T> fromfunction(Fn function, const std::vector<std::size_t>& shape) {
    Mat<T> out = Mat<T>::uninitialized(shape, PrecisionMode::DOUBLE);
    for (std::size_t index = 0; index < out.size(); ++index) {
        out.dense_data[index] = function(detail::unravel_index(index, shape));
    }
    return out;
}

template <NumericType T, class Fn>
Mat<T> apply_along_axis(Fn function, int axis, const Mat<T>& input) {
    const std::size_t normalized = normalize_axis_index(axis, static_cast<int>(input.ndim()));
    std::vector<std::size_t> out_shape;
    for (std::size_t i = 0; i < input.ndim(); ++i) if (i != normalized) out_shape.push_back(input.shape[i]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    const std::size_t axis_size = input.shape[normalized];
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            Mat<T> slice = Mat<T>::uninitialized(std::vector<std::size_t>{ axis_size }, input.precision_mode);
            for (std::size_t k = 0; k < axis_size; ++k) {
                slice.dense_data[k] = input.dense_data[p * axis_size * post + k * post + q];
            }
            out.dense_data[p * post + q] = function(slice);
        }
    }
    return out;
}

template <class Fn>
class vectorized {
public:
    explicit vectorized(Fn function) : _function(std::move(function)) {}

    template <NumericType T>
    Mat<T> operator()(const Mat<T>& input) const {
        Mat<T> out = Mat<T>::uninitialized(input.shape, input.precision_mode);
        for (std::size_t i = 0; i < input.size(); ++i) {
            out.dense_data[i] = static_cast<T>(_function(input.dense_data[i]));
        }
        return out;
    }

private:
    Fn _function;
};

template <class Fn>
vectorized<Fn> vectorize(Fn function) { return vectorized<Fn>(std::move(function)); }

} // namespace np::compat

#endif // NP_COMPAT_EXTRAS_HPP