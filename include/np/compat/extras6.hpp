#pragma once
#ifndef NP_COMPAT_EXTRAS6_HPP
#define NP_COMPAT_EXTRAS6_HPP

#include <np/matrix.hpp>
#include <np/compat/manipulation.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <vector>

namespace np::compat {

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

} // namespace np::compat

#endif // NP_COMPAT_EXTRAS6_HPP