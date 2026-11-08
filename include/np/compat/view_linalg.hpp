#pragma once
#ifndef NP_COMPAT_VIEW_LINALG_HPP
#define NP_COMPAT_VIEW_LINALG_HPP

// Linear-algebra entry points for non-owning MatView inputs.
//
// linalg necessarily materializes because the current result types own Mat.
// The zero-copy paths are the element-wise/reduction kernels and explicit
// view sum/mean/dot in view_algorithms.hpp.
#include <np/mat_view.hpp>
#include <np/compat/linalg.hpp>

#include <string_view>
#include <utility>
#include <vector>

namespace np::compat {

template <NumericType T>
T vdot(const MatView<T>& lhs, const MatView<T>& rhs) { return vdot(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
T inner(const MatView<T>& lhs, const MatView<T>& rhs) { return inner(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> outer(const MatView<T>& lhs, const MatView<T>& rhs) { return outer(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> matmul(const MatView<T>& lhs, const MatView<T>& rhs) { return matmul(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> inv(const MatView<T>& input) { return inv(input.to_owned()); }
template <NumericType T>
T det(const MatView<T>& input) { return det(input.to_owned()); }
template <NumericType T>
std::pair<T, T> slogdet(const MatView<T>& input) { return slogdet(input.to_owned()); }
template <NumericType T>
Mat<T> solve(const MatView<T>& matrix, const MatView<T>& rhs) { return solve(matrix.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> cholesky(const MatView<T>& input) { return cholesky(input.to_owned()); }
template <NumericType T>
QRResult<T> qr(const MatView<T>& input) { return qr(input.to_owned()); }
template <NumericType T>
SymmetricEigenResult<T> eigh(const MatView<T>& input) { return eigh(input.to_owned()); }
template <NumericType T>
Mat<T> eigvalsh(const MatView<T>& input) { return eigvalsh(input.to_owned()); }
template <std::floating_point T>
GeneralEigenResult eig(const MatView<T>& input) { return eig(input.to_owned()); }
template <std::floating_point T>
Mat<Complex> eigvals(const MatView<T>& input) { return eigvals(input.to_owned()); }
template <NumericType T>
SVDResult<T> svd(const MatView<T>& input, bool full_matrices = false) { return svd(input.to_owned(), full_matrices); }
template <NumericType T>
Mat<T> svdvals(const MatView<T>& input) { return svdvals(input.to_owned()); }
template <NumericType T>
Mat<T> pinv(const MatView<T>& input, double rcond = 1e-15) { return pinv(input.to_owned(), rcond); }
template <NumericType T>
std::size_t matrix_rank(const MatView<T>& input, double tolerance = -1.0) { return matrix_rank(input.to_owned(), tolerance); }
template <NumericType T>
double cond(const MatView<T>& input) { return cond(input.to_owned()); }
template <NumericType T>
Mat<T> lstsq(const MatView<T>& matrix, const MatView<T>& rhs) { return lstsq(matrix.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> kron(const MatView<T>& lhs, const MatView<T>& rhs) { return kron(lhs.to_owned(), rhs.to_owned()); }
template <NumericType T>
Mat<T> tensordot(const MatView<T>& lhs, const MatView<T>& rhs, int axes = 1) {
    return tensordot(lhs.to_owned(), rhs.to_owned(), axes);
}
template <NumericType T>
Mat<T> tensordot(const MatView<T>& lhs, const MatView<T>& rhs,
    const std::pair<std::vector<int>, std::vector<int>>& axes) {
    return tensordot(lhs.to_owned(), rhs.to_owned(), axes);
}
template <NumericType T>
Mat<T> matrix_power(const MatView<T>& input, int exponent) { return matrix_power(input.to_owned(), exponent); }
template <NumericType T>
Mat<T> multi_dot(const std::vector<MatView<T>>& arrays) {
    std::vector<Mat<T>> owned;
    owned.reserve(arrays.size());
    for (const auto& array : arrays) owned.push_back(array.to_owned());
    return multi_dot(owned);
}
template <NumericType T>
double norm(const MatView<T>& input, double order = 2.0) { return norm(input.to_owned(), order); }
template <NumericType T>
double norm(const MatView<T>& input, std::string_view order) { return norm(input.to_owned(), order); }

} // namespace np::compat

#endif // NP_COMPAT_VIEW_LINALG_HPP