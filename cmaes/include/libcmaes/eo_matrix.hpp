#pragma once
#ifndef LIBCMAES_EO_MATRIX_HPP
#define LIBCMAES_EO_MATRIX_HPP

// 1:1 port of libcmaes' eo_matrix.h on top of the np::Mat vector/matrix library.
// dVec and dMat both alias np::Mat<double>; matrices are row-major and vectors
// are rank-1. The helpers below only add what np does not already expose under
// an ADL-visible name, so unqualified calls such as max_coeff(v) or matmul(a,b)
// resolve to the np implementation.
#include <np/matrix.hpp>
#include <np/linalg.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <vector>

namespace libcmaes {

using dVec = np::Mat<double>;
using dMat = np::Mat<double>;
using eoMatrix = np::Mat<double>;

inline dMat empty_mat() { return dMat(); }

inline int rows(const dMat& value) {
    return static_cast<int>(value.shape.empty() ? 0 : value.shape[0]);
}
inline int cols(const dMat& value) {
    return value.ndim() < 2 ? 1 : static_cast<int>(value.shape[1]);
}
inline int size(const dMat& value) { return static_cast<int>(value.size()); }

inline double& mat_at(dMat& value, int row, int col) {
    return value.dense_data[static_cast<std::size_t>(row) * value.shape[1] + static_cast<std::size_t>(col)];
}
inline double mat_at(const dMat& value, int row, int col) {
    return value.dense_data[static_cast<std::size_t>(row) * value.shape[1] + static_cast<std::size_t>(col)];
}

// Factories taking only integers cannot rely on ADL, so they stay here.
inline dVec zero_vec(int n) { return np::zero_vec(static_cast<std::size_t>(n)); }
inline dVec constant_vec(int n, double value) { return np::constant_vec(static_cast<std::size_t>(n), value); }
inline dMat zero_mat(int r, int c) { return np::zero_mat(static_cast<std::size_t>(r), static_cast<std::size_t>(c)); }
inline dMat constant_mat(int r, int c, double value) {
    return np::constant_mat(static_cast<std::size_t>(r), static_cast<std::size_t>(c), value);
}
inline dMat identity_mat(int n) { return np::identity(static_cast<std::size_t>(n)); }

inline dVec cwise_min(const dVec& lhs, const dVec& rhs) {
    dVec result = lhs;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result.dense_data[i] = std::min(lhs.dense_data[i], rhs.dense_data[i]);
    }
    return result;
}

inline dVec cwise_max(const dVec& lhs, const dVec& rhs) {
    dVec result = lhs;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result.dense_data[i] = std::max(lhs.dense_data[i], rhs.dense_data[i]);
    }
    return result;
}

inline dVec cwise_min(const dVec& value, double bound) {
    dVec result = value;
    for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] = std::min(result.dense_data[i], bound);
    return result;
}

inline dVec cwise_max(const dVec& value, double bound) {
    dVec result = value;
    for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] = std::max(result.dense_data[i], bound);
    return result;
}

inline dVec& add_inplace(dVec& target, const dVec& value) {
    target += value;
    return target;
}

inline dVec& sub_inplace(dVec& target, const dVec& value) {
    target -= value;
    return target;
}

inline dVec& scale_inplace(dVec& target, double factor) {
    target *= factor;
    return target;
}

inline double sum_coeff(const dVec& value) {
    return std::accumulate(value.dense_data.begin(), value.dense_data.end(), 0.0);
}

} // namespace libcmaes

#endif // LIBCMAES_EO_MATRIX_HPP