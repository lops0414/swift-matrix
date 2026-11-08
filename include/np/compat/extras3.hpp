#pragma once
#ifndef NP_COMPAT_EXTRAS3_HPP
#define NP_COMPAT_EXTRAS3_HPP

#include <np/matrix.hpp>
#include <np/compat/extras2.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace np::compat {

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

} // namespace np::compat

#endif // NP_COMPAT_EXTRAS3_HPP