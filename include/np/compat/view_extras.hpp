#pragma once
#ifndef NP_COMPAT_VIEW_EXTRAS_HPP
#define NP_COMPAT_VIEW_EXTRAS_HPP

// View entry points for the extras family. Structural/statistical results own
// their storage, so these overloads materialize via to_owned(); the zero-copy
// element-wise/reduction paths remain in math.hpp / view_algorithms.hpp.
#include <np/mat_view.hpp>
#include <np/compat/extras.hpp>
#include <np/compat/extras2.hpp>
#include <np/compat/extras3.hpp>
#include <np/compat/extras6.hpp>

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace np::compat {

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

} // namespace np::compat

#endif // NP_COMPAT_VIEW_EXTRAS_HPP