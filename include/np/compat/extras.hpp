#pragma once
#ifndef NP_COMPAT_EXTRAS_HPP
#define NP_COMPAT_EXTRAS_HPP

#include <np/matrix.hpp>
#include <np/mat_view.hpp>
#include <np/compat/manipulation.hpp>
#include <np/compat/einsum.hpp>
#include <np/compat/random.hpp>
#include <np/linalg.hpp>

export namespace np::compat {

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
        const std::vector<std::size_t> coords = np::unravel_index(static_cast<std::size_t>(flat.dense_data[i]), shape);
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
        out.dense_data[index] = function(np::unravel_index(index, shape));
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



using np::Mat;

template <NumericType T>
Mat<int> packbits(const Mat<T>& input, int axis = -1) {
    Mat<T> flat = ravel(input);
    const std::size_t byte_count = (flat.size() + 7) / 8;
    Mat<int> out(std::vector<std::size_t>{ byte_count }, 0);
    for (std::size_t i = 0; i < flat.size(); ++i) {
        if (flat.dense_data[i] != T(0)) out.dense_data[i / 8] |= (1 << (7 - static_cast<int>(i % 8)));
    }
    (void)axis;
    return out;
}

template <NumericType T>
Mat<int> unpackbits(const Mat<T>& input, int count = -1) {
    Mat<T> flat = ravel(input);
    const std::size_t total = count < 0 ? flat.size() * 8 : static_cast<std::size_t>(count);
    Mat<int> out(std::vector<std::size_t>{ total }, 0);
    for (std::size_t i = 0; i < total; ++i) {
        const std::size_t byte = i / 8;
        if (byte >= flat.size()) break;
        const int value = static_cast<int>(flat.dense_data[byte]);
        out.dense_data[i] = (value >> (7 - static_cast<int>(i % 8))) & 1;
    }
    return out;
}

template <NumericType T>
Mat<T> spacing(const Mat<T>& input) {
    Mat<T> out = Mat<T>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) {
        out.dense_data[i] = static_cast<T>(std::nextafter(static_cast<double>(input.dense_data[i]),
            std::numeric_limits<double>::infinity()) - static_cast<double>(input.dense_data[i]));
    }
    return out;
}

inline Mat<Complex> sort_complex(const Mat<Complex>& input) {
    Mat<Complex> flat = input.flatten();
    std::vector<Complex> values(flat.dense_data.begin(), flat.dense_data.end());
    std::sort(values.begin(), values.end(), [](const Complex& lhs, const Complex& rhs) {
        if (lhs.real_part != rhs.real_part) return lhs.real_part < rhs.real_part;
        return lhs.imag_part < rhs.imag_part;
        });
    Mat<Complex> out = Mat<Complex>::uninitialized(std::vector<std::size_t>{ values.size() }, PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < values.size(); ++i) out.dense_data[i] = values[i];
    return out;
}

template <NumericType T>
struct UniqueAllResult {
    Mat<T> values;
    Mat<std::size_t> indices;
    Mat<std::size_t> inverse;
    Mat<std::size_t> counts;
};

template <NumericType T>
UniqueAllResult<T> unique_all(const Mat<T>& input) {
    const UniqueResult<T> result = unique(input, true, true, true);
    return { result.values, result.indices, result.inverse, result.counts };
}

template <NumericType T>
struct UniqueCountsResult {
    Mat<T> values;
    Mat<std::size_t> counts;
};

template <NumericType T>
UniqueCountsResult<T> unique_counts(const Mat<T>& input) {
    const UniqueResult<T> result = unique(input, false, false, true);
    return { result.values, result.counts };
}

template <NumericType T>
struct UniqueInverseResult {
    Mat<T> values;
    Mat<std::size_t> inverse;
};

template <NumericType T>
UniqueInverseResult<T> unique_inverse(const Mat<T>& input) {
    const UniqueResult<T> result = unique(input, false, true, false);
    return { result.values, result.inverse };
}

template <NumericType T>
Mat<T> unique_values(const Mat<T>& input) { return unique(input).values; }

template <NumericType T>
Mat<T> block(const std::vector<std::vector<Mat<T>>>& rows) {
    assert(!rows.empty());
    std::vector<Mat<T>> row_results;
    row_results.reserve(rows.size());
    for (const auto& row : rows) {
        assert(!row.empty());
        row_results.push_back(concatenate(row, 1));
    }
    return concatenate(row_results, 0);
}

template <NumericType T>
Mat<T> bmat(const std::vector<std::vector<Mat<T>>>& rows) { return block(rows); }

template <NumericType T, class Fn>
Mat<T> apply_over_axes(Fn function, const Mat<T>& input, const std::vector<int>& axes) {
    Mat<T> result = input;
    for (int axis : axes) result = function(result, axis);
    return result;
}

struct HistogramDDResult {
    Mat<std::size_t> counts;
    std::vector<Mat<double>> edges;
};

template <NumericType T>
HistogramDDResult histogramdd(const std::vector<Mat<T>>& samples, std::size_t bins = 10) {
    if (samples.empty()) throw std::invalid_argument("np::compat::histogramdd: no samples");
    const std::size_t sample_count = samples.front().size();
    for (const auto& sample : samples) {
        if (sample.size() != sample_count) throw std::invalid_argument("np::compat::histogramdd: sample lengths differ");
    }

    const std::size_t dimensions = samples.size();
    std::vector<double> minimums(dimensions);
    std::vector<double> widths(dimensions);
    HistogramDDResult result;
    for (std::size_t dimension = 0; dimension < dimensions; ++dimension) {
        const Mat<T> flat = ravel(samples[dimension]);
        const double minimum = static_cast<double>(np::compat::min(flat));
        const double maximum = static_cast<double>(np::compat::max(flat));
        minimums[dimension] = minimum;
        widths[dimension] = maximum > minimum ? (maximum - minimum) / static_cast<double>(bins) : 1.0;
        Mat<double> edges = Mat<double>::uninitialized(std::vector<std::size_t>{ bins + 1 }, PrecisionMode::DOUBLE);
        for (std::size_t edge = 0; edge <= bins; ++edge) {
            edges.dense_data[edge] = minimum + widths[dimension] * static_cast<double>(edge);
        }
        result.edges.push_back(edges);
    }

    std::vector<std::size_t> shape(dimensions, bins);
    result.counts = Mat<std::size_t>(shape, 0);
    std::vector<std::size_t> coordinates(dimensions, 0);
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
        std::size_t index = 0;
        for (std::size_t dimension = 0; dimension < dimensions; ++dimension) {
            const double value = static_cast<double>(samples[dimension].dense_data[sample]);
            std::size_t coordinate = static_cast<std::size_t>((value - minimums[dimension]) / widths[dimension]);
            coordinate = std::min(coordinate, bins - 1);
            coordinates[dimension] = coordinate;
            index = index * bins + coordinate;
        }
        result.counts.dense_data[index]++;
    }
    return result;
}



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
    const std::vector<std::size_t> shape = np::broadcast_shape(condition.shape, x.shape);
    Mat<T> out = Mat<T>::uninitialized(shape, x.precision_mode);
    const auto out_strides = np::compute_strides(shape);
    const auto condition_strides = np::compute_strides(condition.shape);
    const auto x_strides = np::compute_strides(x.shape);
    const auto y_strides = np::compute_strides(y.shape);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const bool select = condition.dense_data[np::broadcast_offset(i, shape, out_strides, condition.shape, condition_strides)];
        out.dense_data[i] = select
            ? x.dense_data[np::broadcast_offset(i, shape, out_strides, x.shape, x_strides)]
            : y.dense_data[np::broadcast_offset(i, shape, out_strides, y.shape, y_strides)];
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



using np::Mat;

template <NumericType T, class Iterator>
Mat<T> fromiter(Iterator first, Iterator last) {
    const std::size_t count = static_cast<std::size_t>(std::distance(first, last));
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ count }, PrecisionMode::DOUBLE);
    std::size_t index = 0;
    for (auto iterator = first; iterator != last; ++iterator) out.dense_data[index++] = static_cast<T>(*iterator);
    return out;
}

template <NumericType T, class Container>
Mat<T> fromiter(const Container& container) {
    return fromiter<T>(std::begin(container), std::end(container));
}

template <NumericType T>
Mat<T> unique_axis(const Mat<T>& input, int axis = 0) {
    assert(input.ndim() == 2);
    const int normalized = static_cast<int>(normalize_axis_index(axis, 2));
    Mat<T> working = normalized == 0 ? input : input.transpose();
    const std::size_t rows = working.shape[0];
    const std::size_t columns = working.shape[1];
    std::vector<std::vector<T>> row_values;
    row_values.reserve(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        std::vector<T> values(columns);
        for (std::size_t column = 0; column < columns; ++column) values[column] = working.dense_data[row * columns + column];
        row_values.push_back(std::move(values));
    }
    std::sort(row_values.begin(), row_values.end());
    row_values.erase(std::unique(row_values.begin(), row_values.end()), row_values.end());
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ row_values.size(), columns }, PrecisionMode::DOUBLE);
    for (std::size_t row = 0; row < row_values.size(); ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            out.dense_data[row * columns + column] = row_values[row][column];
        }
    }
    return normalized == 0 ? out : out.transpose();
}



using np::Mat;

template <NumericType T = double>
Mat<T> weibull(double shape, double scale, const std::vector<std::size_t>& shape_value) {
    std::weibull_distribution<double> distribution(shape, scale);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> pareto(double shape, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(std::pow(1.0 - u, -1.0 / shape));
    }
    return out;
}

template <std::integral T = int>
Mat<T> geometric(double probability, const std::vector<std::size_t>& shape_value) {
    std::geometric_distribution<int> distribution(probability);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> gumbel(double location, double scale, const std::vector<std::size_t>& shape_value) {
    std::extreme_value_distribution<double> distribution(location, scale);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> laplace(double location, double scale, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(-0.5, 0.5);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(location - scale * (u < 0.0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::abs(u)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> cauchy(double location, double scale, const std::vector<std::size_t>& shape_value) {
    std::cauchy_distribution<double> distribution(location, scale);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_cauchy(const std::vector<std::size_t>& shape_value) { return cauchy<T>(0.0, 1.0, shape_value); }

template <NumericType T = double>
Mat<T> standard_exponential(const std::vector<std::size_t>& shape_value) {
    std::exponential_distribution<double> distribution(1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_gamma(double shape, const std::vector<std::size_t>& shape_value) {
    std::gamma_distribution<double> distribution(shape, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_t(double degrees_of_freedom, const std::vector<std::size_t>& shape_value) {
    std::student_t_distribution<double> distribution(degrees_of_freedom);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> triangular(double left, double mode, double right, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    const double split = (mode - left) / (right - left);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        if (u < split) out.dense_data[i] = static_cast<T>(left + std::sqrt(u * (right - left) * (mode - left)));
        else out.dense_data[i] = static_cast<T>(right - std::sqrt((1.0 - u) * (right - left) * (right - mode)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> power(double exponent, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out.dense_data[i] = static_cast<T>(std::pow(distribution(random_engine()), 1.0 / exponent));
    }
    return out;
}

template <std::integral T = int>
Mat<T> hypergeometric(int good, int bad, int samples, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        int remaining_good = good;
        int remaining_bad = bad;
        int drawn_good = 0;
        for (int draw = 0; draw < samples; ++draw) {
            const double probability = static_cast<double>(remaining_good) /
                static_cast<double>(remaining_good + remaining_bad);
            if (distribution(random_engine()) < probability) {
                ++drawn_good;
                --remaining_good;
            }
            else {
                --remaining_bad;
            }
        }
        out.dense_data[i] = static_cast<T>(drawn_good);
    }
    return out;
}

template <std::integral T = int>
Mat<T> negative_binomial(int successes, double probability, const std::vector<std::size_t>& shape_value) {
    std::negative_binomial_distribution<int> distribution(successes, probability);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <std::integral T = int>
Mat<T> multinomial(int trials, const std::vector<double>& probabilities, std::size_t samples) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ samples, probabilities.size() });
    for (std::size_t sample = 0; sample < samples; ++sample) {
        int remaining = trials;
        double remaining_probability = 1.0;
        for (std::size_t category = 0; category < probabilities.size(); ++category) {
            if (category + 1 == probabilities.size()) {
                out.dense_data[sample * probabilities.size() + category] = static_cast<T>(remaining);
                break;
            }
            const double conditional = std::min(1.0, probabilities[category] / remaining_probability);
            std::binomial_distribution<int> distribution(remaining, conditional);
            const int drawn = distribution(random_engine());
            out.dense_data[sample * probabilities.size() + category] = static_cast<T>(drawn);
            remaining -= drawn;
            remaining_probability = std::max(1e-15, remaining_probability - probabilities[category]);
        }
    }
    return out;
}

template <NumericType T = double>
Mat<T> dirichlet(const std::vector<double>& alpha, std::size_t samples) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ samples, alpha.size() });
    for (std::size_t sample = 0; sample < samples; ++sample) {
        double sum = 0.0;
        for (std::size_t category = 0; category < alpha.size(); ++category) {
            std::gamma_distribution<double> distribution(alpha[category], 1.0);
            const double value = distribution(random_engine());
            out.dense_data[sample * alpha.size() + category] = static_cast<T>(value);
            sum += value;
        }
        for (std::size_t category = 0; category < alpha.size(); ++category) {
            out.dense_data[sample * alpha.size() + category] /= static_cast<T>(sum);
        }
    }
    return out;
}

template <NumericType T = double>
Mat<T> multivariate_normal(const Mat<T>& mean, const Mat<T>& covariance, std::size_t samples) {
    const np::SymmetricEigen eigen = np::symmetric_eigen(covariance);
    const std::size_t dimension = mean.size();
    Mat<T> transform = Mat<T>(eigen.vectors.shape, T(0));
    for (std::size_t column = 0; column < dimension; ++column) {
        const double scale = std::sqrt(std::max(0.0, eigen.values.dense_data[column]));
        for (std::size_t row = 0; row < dimension; ++row) {
            transform.dense_data[row * dimension + column] = static_cast<T>(eigen.vectors.dense_data[row * dimension + column] * scale);
        }
    }
    std::normal_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ samples, dimension });
    for (std::size_t sample = 0; sample < samples; ++sample) {
        std::vector<double> z(dimension);
        for (std::size_t i = 0; i < dimension; ++i) z[i] = distribution(random_engine());
        for (std::size_t row = 0; row < dimension; ++row) {
            double value = static_cast<double>(mean.dense_data[row]);
            for (std::size_t column = 0; column < dimension; ++column) {
                value += static_cast<double>(transform.dense_data[row * dimension + column]) * z[column];
            }
            out.dense_data[sample * dimension + row] = static_cast<T>(value);
        }
    }
    return out;
}

template <std::integral T = int>
Mat<T> zipf(double exponent, const std::vector<std::size_t>& shape_value, std::size_t support = 1000) {
    std::vector<double> weights(support);
    for (std::size_t i = 0; i < support; ++i) weights[i] = 1.0 / std::pow(static_cast<double>(i + 1), exponent);
    std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()) + 1);
    return out;
}

template <NumericType T = double>
Mat<T> vonmises(double mean, double kappa, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    if (kappa < 1e-9) {
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(mean + (uniform(random_engine()) - 0.5) * 2.0 * 3.14159265358979323846);
        return out;
    }
    const double a = 1.0 + std::sqrt(1.0 + 4.0 * kappa * kappa);
    const double b = (a - std::sqrt(2.0 * a)) / (2.0 * kappa);
    const double r = (1.0 + b * b) / (2.0 * b);
    for (std::size_t i = 0; i < out.size(); ++i) {
        while (true) {
            const double u1 = uniform(random_engine());
            const double u2 = uniform(random_engine());
            const double u3 = uniform(random_engine());
            const double z = std::cos(3.14159265358979323846 * u1);
            const double f = (1.0 + r * z) / (r + z);
            const double c = kappa * (r - f);
            if (c * (2.0 - c) - u2 > 0.0 || std::log(c / u2) + 1.0 - c >= 0.0) {
                const double sign = u3 > 0.5 ? 1.0 : -1.0;
                out.dense_data[i] = static_cast<T>(mean + sign * std::acos(f));
                break;
            }
        }
    }
    return out;
}

template <NumericType T = double>
Mat<T> wald(double mean, double scale, const std::vector<std::size_t>& shape_value) {
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double v = normal(random_engine());
        const double y = v * v;
        const double x = mean + (mean * mean * y) / (2.0 * scale) -
            (mean / (2.0 * scale)) * std::sqrt(4.0 * mean * scale * y + mean * mean * y * y);
        out.dense_data[i] = static_cast<T>(uniform(random_engine()) <= mean / (mean + x) ? x : mean * mean / x);
    }
    return out;
}
template <NumericType T = double>
Mat<T> f_distribution(double dfn, double dfd, const std::vector<std::size_t>& shape_value) {
    std::fisher_f_distribution<double> distribution(dfn, dfd);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> noncentral_chisquare(double degrees_of_freedom, double noncentrality, const std::vector<std::size_t>& shape_value) {
    // Approximation: central chi-square with shifted degrees of freedom.
    std::chi_squared_distribution<double> distribution(degrees_of_freedom + 2.0 * noncentrality);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> noncentral_f(double dfn, double dfd, double noncentrality, const std::vector<std::size_t>& shape_value) {
    const Mat<T> numerator = noncentral_chisquare<T>(dfn, noncentrality, shape_value);
    const Mat<T> denominator = chisquare<T>(dfd, shape_value);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out.dense_data[i] = static_cast<T>((static_cast<double>(numerator.dense_data[i]) / dfn) /
            (static_cast<double>(denominator.dense_data[i]) / dfd));
    }
    return out;
}

template <NumericType T = double>
Mat<T> logseries(double probability, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(std::floor(std::log(1.0 - u * (1.0 - probability)) / std::log(1.0 - probability)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> random_sample(const std::vector<std::size_t>& shape_value) { return random<T>(shape_value); }
template <NumericType T = double>
Mat<T> ranf(const std::vector<std::size_t>& shape_value) { return random<T>(shape_value); }
template <NumericType T = double>
Mat<T> sample(const std::vector<std::size_t>& shape_value) { return random<T>(shape_value); }

template <std::integral T = int>
Mat<T> random_bytes(std::size_t length) {
    std::uniform_int_distribution<int> distribution(0, 255);
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ length });
    for (std::size_t i = 0; i < length; ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}
class Generator {
public:
    explicit Generator(uint64_t seed_value = std::mt19937_64::default_seed) : _engine(seed_value) {}
    void seed(uint64_t seed_value) { _engine.seed(seed_value); }

    Mat<double> random(const std::vector<std::size_t>& shape) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        Mat<double> out = Mat<double>::uninitialized(shape);
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = distribution(_engine);
        return out;
    }
    Mat<double> normal(double location, double scale, const std::vector<std::size_t>& shape) {
        std::normal_distribution<double> distribution(location, scale);
        Mat<double> out = Mat<double>::uninitialized(shape);
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = distribution(_engine);
        return out;
    }
    Mat<int> integers(int low, int high, const std::vector<std::size_t>& shape) {
        std::uniform_int_distribution<int> distribution(low, high - 1);
        Mat<int> out = Mat<int>::uninitialized(shape);
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = distribution(_engine);
        return out;
    }

    template <NumericType T>
    Mat<T> choice(const Mat<T>& population, std::size_t size, bool replace = true) {
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ size });
        if (replace) {
            std::uniform_int_distribution<std::size_t> distribution(0, population.size() - 1);
            for (std::size_t i = 0; i < size; ++i) out.dense_data[i] = population.dense_data[distribution(_engine)];
        }
        else {
            std::vector<T> pool(population.dense_data.begin(), population.dense_data.end());
            std::shuffle(pool.begin(), pool.end(), _engine);
            for (std::size_t i = 0; i < size; ++i) out.dense_data[i] = pool[i];
        }
        return out;
    }
    template <NumericType T>
    void shuffle(Mat<T>& input) { std::shuffle(input.dense_data.begin(), input.dense_data.end(), _engine); }
    template <std::integral T = int>
    Mat<T> permutation(T n) {
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ static_cast<std::size_t>(n) });
        for (T i = 0; i < n; ++i) out.dense_data[static_cast<std::size_t>(i)] = i;
        std::shuffle(out.dense_data.begin(), out.dense_data.end(), _engine);
        return out;
    }

private:
    std::mt19937_64 _engine;
};

using RandomState = Generator;
template <std::integral T = int>
Mat<T> bytes(std::size_t length) { return random_bytes<T>(length); }

inline Mat<double> random_sample(const std::vector<std::size_t>& shape_value) { return random_sample<double>(shape_value); }
inline Mat<double> ranf(const std::vector<std::size_t>& shape_value) { return ranf<double>(shape_value); }
inline Mat<double> sample(const std::vector<std::size_t>& shape_value) { return sample<double>(shape_value); }

inline Generator default_rng(uint64_t seed_value = std::mt19937_64::default_seed) { return Generator(seed_value); }



template <NumericType T>
Mat<std::size_t> bincount(const MatView<T>& input, std::size_t minlength = 0) {
    return bincount(input.to_owned(), minlength);
}
template <NumericType T>
Mat<std::size_t> digitize(const MatView<T>& input, const MatView<T>& bins, bool right = false) {
    return digitize(input.to_owned(), bins.to_owned(), right);
}
inline Mat<double> interp(const MatView<double>& x, const MatView<double>& xp, const MatView<double>& fp) {
    return interp(x.to_owned(), xp.to_owned(), fp.to_owned());
}
template <NumericType T>
HistogramResult histogram(const MatView<T>& input, std::size_t bins = 10) {
    return histogram(input.to_owned(), bins);
}
template <NumericType T>
Histogram2DResult histogram2d(const MatView<T>& x, const MatView<T>& y, std::size_t bins = 10) {
    return histogram2d(x.to_owned(), y.to_owned(), bins);
}
template <NumericType T>
Mat<T> piecewise(const MatView<T>& input, const std::vector<Mat<bool>>& conditions, const std::vector<Mat<T>>& values) {
    return piecewise(input.to_owned(), conditions, values);
}
template <NumericType T>
Mat<T> compress(const Mat<bool>& condition, const MatView<T>& input, int axis = 0) {
    return compress(condition, input.to_owned(), axis);
}
template <NumericType T>
Mat<T> extract(const Mat<bool>& condition, const MatView<T>& input) {
    return extract(condition, input.to_owned());
}
template <NumericType T>
Mat<T> take(const MatView<T>& input, const Mat<std::size_t>& indices, int axis = 0) {
    return take(input.to_owned(), indices, axis);
}
template <NumericType T>
Mat<T> put(const MatView<T>& input, const Mat<std::size_t>& indices, const MatView<T>& values) {
    return put(input.to_owned(), indices, values.to_owned());
}
template <NumericType T>
Mat<T> putmask(const MatView<T>& input, const Mat<bool>& mask, const MatView<T>& values) {
    return putmask(input.to_owned(), mask, values.to_owned());
}
template <NumericType T>
Mat<T> place(const MatView<T>& input, const Mat<bool>& mask, const MatView<T>& values) {
    return place(input.to_owned(), mask, values.to_owned());
}
template <NumericType T>
void fill_diagonal(MatView<T>& input, T value) {
    assert(input.ndim() == 2);
    const std::size_t count = std::min(input.shape()[0], input.shape()[1]);
    for (std::size_t i = 0; i < count; ++i) input(i, i) = value;
}
template <NumericType T>
Mat<std::size_t> unravel_index(const MatView<T>& flat_indices, const std::vector<std::size_t>& shape) {
    return unravel_index(flat_indices.to_owned(), shape);
}
template <NumericType T>
Mat<std::size_t> ravel_multi_index(const MatView<T>& coordinates, const std::vector<std::size_t>& shape) {
    return ravel_multi_index(coordinates.to_owned(), shape);
}
template <NumericType T>
Mat<std::size_t> unique_axis(const MatView<T>& input, int axis = 0) {
    return unique_axis(input.to_owned(), axis);
}

template <NumericType T>
Mat<T> partition(const MatView<T>& input, std::size_t kth, int axis = -1) {
    return partition(input.to_owned(), kth, axis);
}
template <NumericType T>
Mat<std::size_t> argpartition(const MatView<T>& input, std::size_t kth, int axis = -1) {
    return argpartition(input.to_owned(), kth, axis);
}
template <NumericType T>
Mat<T> choose(const Mat<int>& indices, const std::vector<MatView<T>>& choices) {
    std::vector<Mat<T>> owned;
    owned.reserve(choices.size());
    for (const auto& value : choices) owned.push_back(value.to_owned());
    return choose(indices, owned);
}
template <NumericType T>
Mat<T> convolve(const MatView<T>& input, const MatView<T>& kernel, std::string_view mode = "full") {
    return convolve(input.to_owned(), kernel.to_owned(), mode);
}
template <NumericType T>
Mat<T> correlate(const MatView<T>& input, const MatView<T>& kernel, std::string_view mode = "valid") {
    return correlate(input.to_owned(), kernel.to_owned(), mode);
}
template <NumericType T>
Mat<T> cross(const MatView<T>& lhs, const MatView<T>& rhs) { return cross(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> cumulative_sum(const MatView<T>& input) { return cumulative_sum(input.to_owned()); }
template <NumericType T>
Mat<T> cumulative_sum(const MatView<T>& input, int axis) { return cumulative_sum(input.to_owned(), axis); }
template <NumericType T>
Mat<T> cumulative_prod(const MatView<T>& input) { return cumulative_prod(input.to_owned()); }
template <NumericType T>
Mat<T> cumulative_prod(const MatView<T>& input, int axis) { return cumulative_prod(input.to_owned(), axis); }
template <NumericType T>
Mat<T> ediff1d(const MatView<T>& input) { return ediff1d(input.to_owned()); }
template <NumericType T>
std::pair<Mat<T>, Mat<int>> frexp(const MatView<T>& input) { return frexp(input.to_owned()); }
template <NumericType T>
Mat<T> ldexp(const MatView<T>& input, const Mat<int>& exponents) { return ldexp(input.to_owned(), exponents); }
template <NumericType T>
std::pair<Mat<T>, Mat<T>> modf(const MatView<T>& input) { return modf(input.to_owned()); }
template <NumericType T>
Mat<T> resize(const MatView<T>& input, const std::vector<std::size_t>& shape) { return resize(input.to_owned(), shape); }
template <NumericType T>
Mat<T> rollaxis(const MatView<T>& input, int axis, int start = 0) { return rollaxis(input.to_owned(), axis, start); }
template <NumericType T>
Mat<bool> isin(const MatView<T>& elements, const MatView<T>& test_elements) {
    return isin(elements.to_owned(), test_elements.to_owned());
}
template <NumericType T>
Mat<T> setdiff1d(const MatView<T>& lhs, const MatView<T>& rhs) { return setdiff1d(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> intersect1d(const MatView<T>& lhs, const MatView<T>& rhs) { return intersect1d(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> union1d(const MatView<T>& lhs, const MatView<T>& rhs) { return union1d(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> setxor1d(const MatView<T>& lhs, const MatView<T>& rhs) { return setxor1d(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> take_along_axis(const MatView<T>& input, const Mat<std::size_t>& indices, int axis = 0) {
    return take_along_axis(input.to_owned(), indices, axis);
}
template <NumericType T>
Mat<T> put_along_axis(const MatView<T>& input, const Mat<std::size_t>& indices, const MatView<T>& values, int axis = 0) {
    return put_along_axis(input.to_owned(), indices, values.to_owned(), axis);
}
template <NumericType T>
Mat<double> histogram_bin_edges(const MatView<T>& input, std::size_t bins = 10) {
    return histogram_bin_edges(input.to_owned(), bins);
}
template <NumericType T>
Mat<int> packbits(const MatView<T>& input, int axis = -1) { return packbits(input.to_owned(), axis); }
template <NumericType T>
Mat<int> unpackbits(const MatView<T>& input, int count = -1) { return unpackbits(input.to_owned(), count); }
template <NumericType T>
Mat<T> spacing(const MatView<T>& input) { return spacing(input.to_owned()); }
inline Mat<Complex> sort_complex(const MatView<Complex>& input) { return sort_complex(input.to_owned()); }

template <NumericType T>
UniqueAllResult<T> unique_all(const MatView<T>& input) { return unique_all(input.to_owned()); }
template <NumericType T>
UniqueCountsResult<T> unique_counts(const MatView<T>& input) { return unique_counts(input.to_owned()); }
template <NumericType T>
UniqueInverseResult<T> unique_inverse(const MatView<T>& input) { return unique_inverse(input.to_owned()); }
template <NumericType T>
Mat<T> unique_values(const MatView<T>& input) { return unique_values(input.to_owned()); }

template <NumericType T>
Mat<T> block(const std::vector<std::vector<MatView<T>>>& rows) {
    std::vector<std::vector<Mat<T>>> owned;
    owned.reserve(rows.size());
    for (const auto& row : rows) {
        std::vector<Mat<T>> owned_row;
        owned_row.reserve(row.size());
        for (const auto& value : row) owned_row.push_back(value.to_owned());
        owned.push_back(std::move(owned_row));
    }
    return block(owned);
}
template <NumericType T>
Mat<T> bmat(const std::vector<std::vector<MatView<T>>>& rows) { return block(rows); }
template <NumericType T, class Fn>
Mat<T> apply_over_axes(Fn function, const MatView<T>& input, const std::vector<int>& axes) {
    return apply_over_axes(function, input.to_owned(), axes);
}
template <NumericType T>
HistogramDDResult histogramdd(const std::vector<MatView<T>>& samples, std::size_t bins = 10) {
    std::vector<Mat<T>> owned;
    owned.reserve(samples.size());
    for (const auto& sample : samples) owned.push_back(sample.to_owned());
    return histogramdd(owned, bins);
}
template <NumericType T>
Mat<T> einsum(const std::string& equation, const std::vector<MatView<T>>& operands) {
    std::vector<Mat<T>> owned;
    owned.reserve(operands.size());
    for (const auto& operand : operands) owned.push_back(operand.to_owned());
    return einsum(equation, owned);
}

} // export namespace np::compat

#endif // NP_COMPAT_EXTRAS_HPP
