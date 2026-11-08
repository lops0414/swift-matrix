#pragma once
#ifndef NP_COMPAT_VIEW_MANIPULATION_HPP
#define NP_COMPAT_VIEW_MANIPULATION_HPP

// Manipulation APIs for non-owning MatView inputs.
//
// Structural functions return Mat<T>, so they materialize the result. The
// element-wise/reduction paths (math.hpp, view_algorithms.hpp) stay zero-copy;
// these overloads exist so callers can pass MatView without manual to_owned().
#include <np/mat_view.hpp>
#include <np/compat/manipulation.hpp>

#include <optional>
#include <utility>
#include <vector>

namespace np::compat {

template <NumericType T>
Mat<T> reshape(const MatView<T>& input, const std::vector<std::size_t>& shape) {
    return reshape(input.to_owned(), shape);
}
template <NumericType T>
Mat<T> ravel(const MatView<T>& input) { return input.to_owned().flatten(); }
template <NumericType T>
Mat<T> transpose(const MatView<T>& input, const std::vector<int>& axes = {}) {
    return transpose(input.to_owned(), axes);
}
template <NumericType T>
Mat<T> permute_dims(const MatView<T>& input, const std::vector<int>& axes) {
    return transpose(input, axes);
}
template <NumericType T>
Mat<T> swapaxes(const MatView<T>& input, int axis1, int axis2) {
    return swapaxes(input.to_owned(), axis1, axis2);
}
template <NumericType T>
Mat<T> moveaxis(const MatView<T>& input, int source, int destination) {
    return moveaxis(input.to_owned(), source, destination);
}
template <NumericType T>
Mat<T> flip(const MatView<T>& input, int axis = 0) { return flip(input.to_owned(), axis); }
template <NumericType T>
Mat<T> fliplr(const MatView<T>& input) { return flip(input, 1); }
template <NumericType T>
Mat<T> flipud(const MatView<T>& input) { return flip(input, 0); }
template <NumericType T>
Mat<T> rot90(const MatView<T>& input, int k = 1, int axis1 = 0, int axis2 = 1) {
    return rot90(input.to_owned(), k, axis1, axis2);
}
template <NumericType T>
Mat<T> roll(const MatView<T>& input, int shift, std::optional<int> axis = std::nullopt) {
    return roll(input.to_owned(), shift, axis);
}
template <NumericType T>
Mat<T> repeat(const MatView<T>& input, std::size_t repeats, std::optional<int> axis = std::nullopt) {
    return repeat(input.to_owned(), repeats, axis);
}
template <NumericType T>
Mat<T> tile(const MatView<T>& input, const std::vector<std::size_t>& reps) {
    return tile(input.to_owned(), reps);
}
template <NumericType T>
Mat<T> squeeze(const MatView<T>& input, std::optional<int> axis = std::nullopt) {
    return squeeze(input.to_owned(), axis);
}
template <NumericType T>
Mat<T> expand_dims(const MatView<T>& input, int axis) { return expand_dims(input.to_owned(), axis); }
template <NumericType T>
Mat<T> atleast_1d(const MatView<T>& input) { return input.to_owned(); }
template <NumericType T>
Mat<T> atleast_2d(const MatView<T>& input) { return atleast_2d(input.to_owned()); }
template <NumericType T>
Mat<T> atleast_3d(const MatView<T>& input) { return atleast_3d(input.to_owned()); }

template <NumericType T>
Mat<T> concatenate(const std::vector<MatView<T>>& arrays, int axis = 0) {
    std::vector<Mat<T>> owned;
    owned.reserve(arrays.size());
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return concatenate(owned, axis);
}
template <NumericType T>
Mat<T> stack(const std::vector<MatView<T>>& arrays, int axis = 0) {
    std::vector<Mat<T>> owned;
    owned.reserve(arrays.size());
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return stack(owned, axis);
}
template <NumericType T>
Mat<T> vstack(const std::vector<MatView<T>>& arrays) {
    std::vector<Mat<T>> owned;
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return vstack(owned);
}
template <NumericType T>
Mat<T> hstack(const std::vector<MatView<T>>& arrays) {
    std::vector<Mat<T>> owned;
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return hstack(owned);
}
template <NumericType T>
Mat<T> dstack(const std::vector<MatView<T>>& arrays) {
    std::vector<Mat<T>> owned;
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return dstack(owned);
}
template <NumericType T>
Mat<T> column_stack(const std::vector<MatView<T>>& arrays) {
    std::vector<Mat<T>> owned;
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return column_stack(owned);
}

template <NumericType T>
std::vector<Mat<T>> split(const MatView<T>& input, int sections, int axis = 0) {
    return split(input.to_owned(), sections, axis);
}
template <NumericType T>
std::vector<Mat<T>> array_split(const MatView<T>& input, int sections, int axis = 0) {
    return array_split(input.to_owned(), sections, axis);
}
template <NumericType T>
std::vector<Mat<T>> hsplit(const MatView<T>& input, int sections) { return hsplit(input.to_owned(), sections); }
template <NumericType T>
std::vector<Mat<T>> vsplit(const MatView<T>& input, int sections) { return vsplit(input.to_owned(), sections); }
template <NumericType T>
std::vector<Mat<T>> dsplit(const MatView<T>& input, int sections) { return dsplit(input.to_owned(), sections); }

template <NumericType T>
Mat<T> append(const MatView<T>& input, const MatView<T>& values, std::optional<int> axis = std::nullopt) {
    return append(input.to_owned(), values.to_owned(), axis);
}
template <NumericType T>
Mat<T> delete_(const MatView<T>& input, std::size_t index, std::optional<int> axis = std::nullopt) {
    return delete_(input.to_owned(), index, axis);
}
template <NumericType T>
Mat<T> insert(const MatView<T>& input, std::size_t index, T value, std::optional<int> axis = std::nullopt) {
    return insert(input.to_owned(), index, value, axis);
}
template <NumericType T>
Mat<T> pad(const MatView<T>& input, std::size_t width, T constant_value = T(0)) {
    return pad(input.to_owned(), width, constant_value);
}
template <NumericType T>
Mat<T> trim_zeros(const MatView<T>& input, bool front = true, bool back = true) {
    return trim_zeros(input.to_owned(), front, back);
}

template <NumericType T>
UniqueResult<T> unique(const MatView<T>& input, bool return_index = false,
    bool return_inverse = false, bool return_counts = false) {
    return unique(input.to_owned(), return_index, return_inverse, return_counts);
}
template <NumericType T>
Mat<T> sort(const MatView<T>& input, int axis = -1) { return sort(input.to_owned(), axis); }
template <NumericType T>
Mat<std::size_t> argsort(const MatView<T>& input, int axis = -1) { return argsort(input.to_owned(), axis); }
template <NumericType T>
Mat<std::size_t> searchsorted(const MatView<T>& input, const MatView<T>& values, bool right = false) {
    return searchsorted(input.to_owned(), values.to_owned(), right);
}
template <NumericType T>
std::vector<Mat<std::size_t>> nonzero(const MatView<T>& input) { return nonzero(input.to_owned()); }
template <NumericType T>
Mat<std::size_t> flatnonzero(const MatView<T>& input) { return flatnonzero(input.to_owned()); }
template <NumericType T>
Mat<std::size_t> argwhere(const MatView<T>& input) { return argwhere(input.to_owned()); }

template <NumericType T>
Mat<T> diag(const MatView<T>& input, int k = 0) { return diag(input.to_owned(), k); }
template <NumericType T>
Mat<T> diagflat(const MatView<T>& input, int k = 0) { return diagflat(input.to_owned(), k); }
template <NumericType T>
Mat<T> diagonal(const MatView<T>& input, int offset = 0) { return diagonal(input.to_owned(), offset); }
template <NumericType T>
Mat<T> tril(const MatView<T>& input, int k = 0) { return tril(input.to_owned(), k); }
template <NumericType T>
Mat<T> triu(const MatView<T>& input, int k = 0) { return triu(input.to_owned(), k); }
template <NumericType T>
T trace(const MatView<T>& input, int offset = 0) { return trace(input.to_owned(), offset); }
template <NumericType T>
Mat<T> vander(const MatView<T>& input, int columns = -1, bool increasing = false) {
    return vander(input.to_owned(), columns, increasing);
}

template <NumericType T>
Mat<T> broadcast_to(const MatView<T>& input, const std::vector<std::size_t>& shape) {
    return broadcast_to(input.to_owned(), shape);
}
template <NumericType T>
std::pair<Mat<T>, Mat<T>> broadcast_arrays(const MatView<T>& lhs, const MatView<T>& rhs) {
    return broadcast_arrays(lhs.to_owned(), rhs.to_owned());
}
template <NumericType T>
std::pair<Mat<T>, Mat<T>> meshgrid(const MatView<T>& x, const MatView<T>& y) {
    return meshgrid(x.to_owned(), y.to_owned());
}

} // namespace np::compat

#endif // NP_COMPAT_VIEW_MANIPULATION_HPP