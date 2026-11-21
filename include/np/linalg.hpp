#pragma once
#ifndef NP_LINALG_HPP
#define NP_LINALG_HPP

// Small dense linear-algebra layer on top of np::Mat<double>.
// It intentionally stays close to the Eigen subset that libcmaes uses, so the
// CMA-ES port can be read side by side with reference/cma-es.
#include <np/matrix.hpp>

#endif

namespace np {

export using Vec = Mat<double>;
export using Matrix = Mat<double>;

inline Vec make_vec(std::initializer_list<double> values) {
    return Vec(values);
}

export inline Vec zero_vec(std::size_t n) {
    return Vec(std::vector<std::size_t>{n}, 0.0);
}

export inline Vec constant_vec(std::size_t n, double value) {
    return Vec(std::vector<std::size_t>{n}, value);
}

export inline Matrix zero_mat(std::size_t rows, std::size_t cols) {
    return Matrix(std::vector<std::size_t>{rows, cols}, 0.0);
}

export inline Matrix constant_mat(std::size_t rows, std::size_t cols, double value) {
    return Matrix(std::vector<std::size_t>{rows, cols}, value);
}

export inline Matrix identity(std::size_t n) {
    Matrix result = zero_mat(n, n);
    for (std::size_t i = 0; i < n; ++i) result.dense_data[i * n + i] = 1.0;
    return result;
}

export inline Matrix diag_mat(const Vec& diagonal) {
    const std::size_t n = diagonal.size();
    Matrix result = zero_mat(n, n);
    for (std::size_t i = 0; i < n; ++i) result.dense_data[i * n + i] = diagonal.dense_data[i];
    return result;
}

export inline Vec diagonal_of(const Matrix& matrix) {
    assert(matrix.ndim() == 2 && matrix.shape[0] == matrix.shape[1]);
    const std::size_t n = matrix.shape[0];
    Vec result = zero_vec(n);
    for (std::size_t i = 0; i < n; ++i) result.dense_data[i] = matrix.dense_data[i * n + i];
    return result;
}

export inline Matrix outer(const Vec& lhs, const Vec& rhs) {
    const std::size_t rows = lhs.size();
    const std::size_t cols = rhs.size();
    Matrix result = zero_mat(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        const double value = lhs.dense_data[i];
        for (std::size_t j = 0; j < cols; ++j) result.dense_data[i * cols + j] = value * rhs.dense_data[j];
    }
    return result;
}

inline double dot(const Vec& lhs, const Vec& rhs) {
    assert(lhs.size() == rhs.size());
    return dot_unrolled(lhs.dense_data.data(), rhs.dense_data.data(), lhs.size());
}

inline double squared_norm(const Vec& value) {
    return dot(value, value);
}

inline double norm(const Vec& value) {
    return std::sqrt(squared_norm(value));
}

inline Vec cwise_product(const Vec& lhs, const Vec& rhs) {
    return lhs * rhs;
}

inline Vec cwise_divide(const Vec& lhs, const Vec& rhs) {
    return lhs / rhs;
}

inline Vec cwise_sqrt(const Vec& value) {
    Vec result = zero_vec(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) result.dense_data[i] = std::sqrt(value.dense_data[i]);
    return result;
}

inline Vec cwise_abs(const Vec& value) {
    Vec result = zero_vec(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) result.dense_data[i] = std::abs(value.dense_data[i]);
    return result;
}

inline Vec cwise_inverse(const Vec& value) {
    Vec result = zero_vec(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) result.dense_data[i] = 1.0 / value.dense_data[i];
    return result;
}

inline Vec cwise_sqrt_inverse(const Vec& value) {
    return cwise_inverse(cwise_sqrt(value));
}

inline double max_coeff(const Vec& value) {
    assert(value.size() > 0);
    return *std::max_element(value.dense_data.begin(), value.dense_data.end());
}

inline double min_coeff(const Vec& value) {
    assert(value.size() > 0);
    return *std::min_element(value.dense_data.begin(), value.dense_data.end());
}

inline Vec column(const Matrix& matrix, std::size_t col) {
    assert(matrix.ndim() == 2 && col < matrix.shape[1]);
    Vec result = zero_vec(matrix.shape[0]);
    for (std::size_t row = 0; row < matrix.shape[0]; ++row) {
        result.dense_data[row] = matrix.dense_data[row * matrix.shape[1] + col];
    }
    return result;
}

inline void set_column(Matrix& matrix, std::size_t col, const Vec& values) {
    assert(matrix.ndim() == 2 && col < matrix.shape[1] && values.size() == matrix.shape[0]);
    for (std::size_t row = 0; row < matrix.shape[0]; ++row) {
        matrix.dense_data[row * matrix.shape[1] + col] = values.dense_data[row];
    }
}

inline Matrix from_columns(const std::vector<Vec>& columns) {
    if (columns.empty()) return Matrix();
    const std::size_t rows = columns.front().size();
    Matrix result = zero_mat(rows, columns.size());
    for (std::size_t col = 0; col < columns.size(); ++col) {
        assert(columns[col].size() == rows);
        set_column(result, col, columns[col]);
    }
    return result;
}

inline Matrix transpose(const Matrix& value) {
    if (value.ndim() != 2) {
        Matrix result = value;
        result.shape = { 1, value.size() };
        return result;
    }
    return value.transpose();
}

inline Matrix matmul(const Matrix& lhs, const Matrix& rhs) {
    return lhs.matmul(rhs);
}

export inline Vec matvec(const Matrix& lhs, const Vec& rhs) {
    assert(lhs.ndim() == 2 && lhs.shape[1] == rhs.size());
    Vec result = zero_vec(lhs.shape[0]);
    for (std::size_t row = 0; row < lhs.shape[0]; ++row) {
        double sum = 0.0;
        for (std::size_t col = 0; col < lhs.shape[1]; ++col) {
            sum += lhs.dense_data[row * lhs.shape[1] + col] * rhs.dense_data[col];
        }
        result.dense_data[row] = sum;
    }
    return result;
}

inline void remove_element(Vec& value, int index) {
    assert(index >= 0 && static_cast<std::size_t>(index) < value.size());
    value.dense_data.erase(value.dense_data.begin() + index);
    value.shape = { value.dense_data.size() };
}

export struct SymmetricEigen {
    Vec values;
    Matrix vectors;
};

// Cyclic Jacobi eigendecomposition for real symmetric matrices. Eigenvalues are
// returned in ascending order and eigenvectors are the matching columns.
export inline SymmetricEigen symmetric_eigen(const Matrix& input, double tolerance = 1e-14, std::size_t max_sweeps = 100) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1]);
    const std::size_t n = input.shape[0];
    Matrix a = input;
    Matrix v = identity(n);

    for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_diagonal = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) off_diagonal += std::abs(a.dense_data[p * n + q]);
        }
        if (off_diagonal <= tolerance * std::max(1.0, static_cast<double>(n))) break;

        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a.dense_data[p * n + q];
                if (std::abs(apq) < 1e-300) continue;
                const double app = a.dense_data[p * n + p];
                const double aqq = a.dense_data[q * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double sign = theta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;

                for (std::size_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a.dense_data[k * n + p];
                    const double akq = a.dense_data[k * n + q];
                    a.dense_data[k * n + p] = c * akp - s * akq;
                    a.dense_data[p * n + k] = a.dense_data[k * n + p];
                    a.dense_data[k * n + q] = s * akp + c * akq;
                    a.dense_data[q * n + k] = a.dense_data[k * n + q];
                }
                a.dense_data[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a.dense_data[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a.dense_data[p * n + q] = 0.0;
                a.dense_data[q * n + p] = 0.0;

                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v.dense_data[k * n + p];
                    const double vkq = v.dense_data[k * n + q];
                    v.dense_data[k * n + p] = c * vkp - s * vkq;
                    v.dense_data[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    Vec values = zero_vec(n);
    for (std::size_t i = 0; i < n; ++i) values.dense_data[i] = a.dense_data[i * n + i];

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{ 0 });
    std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        return values.dense_data[lhs] < values.dense_data[rhs];
        });

    SymmetricEigen result;
    result.values = zero_vec(n);
    result.vectors = zero_mat(n, n);
    for (std::size_t new_index = 0; new_index < n; ++new_index) {
        const std::size_t old_index = order[new_index];
        result.values.dense_data[new_index] = values.dense_data[old_index];
        for (std::size_t row = 0; row < n; ++row) {
            result.vectors.dense_data[row * n + new_index] = v.dense_data[row * n + old_index];
        }
    }
    // Eigen SelfAdjointEigenSolver normalizes each eigenvector so its first
    // nonzero component is positive. Match that convention for deterministic
    // sampling and reference comparison.
    for (std::size_t column = 0; column < n; ++column) {
        for (std::size_t row = 0; row < n; ++row) {
            const double value = result.vectors.dense_data[row * n + column];
            if (std::abs(value) <= 1e-14) continue;
            if (value < 0.0) {
                for (std::size_t flip_row = 0; flip_row < n; ++flip_row) {
                    result.vectors.dense_data[flip_row * n + column] =
                        -result.vectors.dense_data[flip_row * n + column];
                }
            }
            break;
        }
    }
    return result;
}

export inline Matrix inverse_sqrt_symmetric(const Matrix& matrix, double epsilon = 1e-15) {
    const SymmetricEigen eigen = symmetric_eigen(matrix);
    const std::size_t n = eigen.values.size();
    Matrix result = zero_mat(n, n);
    for (std::size_t col = 0; col < n; ++col) {
        const double value = std::max(eigen.values.dense_data[col], epsilon);
        const double scale = 1.0 / std::sqrt(value);
        for (std::size_t row = 0; row < n; ++row) {
            const double vector_value = eigen.vectors.dense_data[row * n + col];
            for (std::size_t other = 0; other < n; ++other) {
                result.dense_data[row * n + other] +=
                    scale * vector_value * eigen.vectors.dense_data[other * n + col];
            }
        }
    }
    return result;
}

export inline Matrix sqrt_symmetric(const Matrix& matrix, double epsilon = 1e-15) {
    const SymmetricEigen eigen = symmetric_eigen(matrix);
    const std::size_t n = eigen.values.size();
    Matrix result = zero_mat(n, n);
    for (std::size_t col = 0; col < n; ++col) {
        const double value = std::max(eigen.values.dense_data[col], epsilon);
        const double scale = std::sqrt(value);
        for (std::size_t row = 0; row < n; ++row) {
            const double vector_value = eigen.vectors.dense_data[row * n + col];
            for (std::size_t other = 0; other < n; ++other) {
                result.dense_data[row * n + other] +=
                    scale * vector_value * eigen.vectors.dense_data[other * n + col];
            }
        }
    }
    return result;
}

inline Matrix normalize_columns(const Matrix& matrix) {
    Matrix result = matrix;
    for (std::size_t col = 0; col < result.shape[1]; ++col) {
        Vec current = column(result, col);
        const double length = norm(current);
        if (length > 0.0) {
            for (std::size_t row = 0; row < result.shape[0]; ++row) current.dense_data[row] /= length;
            set_column(result, col, current);
        }
    }
    return result;
}

} // namespace np


