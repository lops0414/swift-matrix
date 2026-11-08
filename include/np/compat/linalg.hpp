#pragma once
#ifndef NP_COMPAT_LINALG_HPP
#define NP_COMPAT_LINALG_HPP

#include <np/matrix.hpp>
#include <np/linalg.hpp>
#include <np/compat/reductions.hpp>
#include <np/compat/manipulation.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T>
Mat<T> dot(const Mat<T>& lhs, const Mat<T>& rhs) {
    if (lhs.ndim() == 1 && rhs.ndim() == 1) {
        return Mat<T>{ lhs.dot(rhs) };
    }
    if (lhs.ndim() == 2 && rhs.ndim() == 2) return lhs.matmul(rhs);
    if (lhs.ndim() == 2 && rhs.ndim() == 1) return matvec(lhs, rhs);
    if (lhs.ndim() == 1 && rhs.ndim() == 2) {
        Mat<T> row = lhs.reshape<2>({ 1, lhs.size() });
        return matvec(rhs.transpose(), row.flatten());
    }
    throw std::invalid_argument("np::compat::dot expects 1-D or 2-D operands");
}

template <NumericType T>
T vdot(const Mat<T>& lhs, const Mat<T>& rhs) {
    Mat<T> a = lhs.flatten();
    Mat<T> b = rhs.flatten();
    assert(a.size() == b.size());
    return a.dot(b);
}

template <NumericType T>
T inner(const Mat<T>& lhs, const Mat<T>& rhs) {
    if (lhs.ndim() == 1 && rhs.ndim() == 1) return vdot(lhs, rhs);
    throw std::invalid_argument("np::compat::inner currently supports 1-D vectors");
}

template <NumericType T>
Mat<T> outer(const Mat<T>& lhs, const Mat<T>& rhs) {
    return np::outer(lhs.flatten(), rhs.flatten());
}

template <NumericType T>
Mat<T> matmul(const Mat<T>& lhs, const Mat<T>& rhs) {
    return lhs.matmul(rhs);
}

template <NumericType T>
Mat<T> inv(const Mat<T>& input) { return input.inv(); }

// LU decomposition with partial pivoting.
template <NumericType T>
struct LUResult {
    Mat<T> lu;
    std::vector<std::size_t> pivots;
    int sign = 1;
    bool singular = false;
};

template <NumericType T>
LUResult<T> lu_decompose(const Mat<T>& input) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1]);
    const std::size_t n = input.shape[0];
    LUResult<T> result;
    result.lu = input;
    result.pivots.resize(n);
    for (std::size_t i = 0; i < n; ++i) result.pivots[i] = i;
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        double pivot_value = std::abs(static_cast<double>(result.lu.dense_data[column * n + column]));
        for (std::size_t row = column + 1; row < n; ++row) {
            const double candidate = std::abs(static_cast<double>(result.lu.dense_data[row * n + column]));
            if (candidate > pivot_value) {
                pivot_value = candidate;
                pivot = row;
            }
        }
        if (pivot_value < 1e-15) {
            result.singular = true;
            continue;
        }
        if (pivot != column) {
            for (std::size_t k = 0; k < n; ++k) std::swap(result.lu.dense_data[column * n + k], result.lu.dense_data[pivot * n + k]);
            std::swap(result.pivots[column], result.pivots[pivot]);
            result.sign = -result.sign;
        }
        const T diagonal = result.lu.dense_data[column * n + column];
        for (std::size_t row = column + 1; row < n; ++row) {
            const T factor = result.lu.dense_data[row * n + column] / diagonal;
            result.lu.dense_data[row * n + column] = factor;
            for (std::size_t k = column + 1; k < n; ++k) {
                result.lu.dense_data[row * n + k] -= factor * result.lu.dense_data[column * n + k];
            }
        }
    }
    return result;
}

template <NumericType T>
T det(const Mat<T>& input) {
    const LUResult<T> lu = lu_decompose(input);
    if (lu.singular) return T(0);
    T result = static_cast<T>(lu.sign);
    const std::size_t n = input.shape[0];
    for (std::size_t i = 0; i < n; ++i) result *= lu.lu.dense_data[i * n + i];
    return result;
}

template <NumericType T>
std::pair<T, T> slogdet(const Mat<T>& input) {
    const LUResult<T> lu = lu_decompose(input);
    if (lu.singular) return { T(0), -std::numeric_limits<T>::infinity() };
    T sign = static_cast<T>(lu.sign);
    T log_abs = T(0);
    const std::size_t n = input.shape[0];
    for (std::size_t i = 0; i < n; ++i) {
        const T value = lu.lu.dense_data[i * n + i];
        if (value < 0) sign = -sign;
        log_abs += static_cast<T>(std::log(std::abs(static_cast<double>(value))));
    }
    return { sign, log_abs };
}

template <NumericType T>
Mat<T> solve(const Mat<T>& matrix, const Mat<T>& rhs) {
    assert(matrix.ndim() == 2 && matrix.shape[0] == matrix.shape[1]);
    const std::size_t n = matrix.shape[0];
    const LUResult<T> lu = lu_decompose(matrix);
    if (lu.singular) throw std::invalid_argument("np::compat::solve: singular matrix");
    const bool vector_rhs = rhs.ndim() == 1;
    const std::size_t columns = vector_rhs ? 1 : rhs.shape[1];
    Mat<T> source = vector_rhs ? rhs.reshape<2>({ n, 1 }) : rhs;
    Mat<T> solution = Mat<T>(std::vector<std::size_t>{ n, columns }, T(0));
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            solution.dense_data[row * columns + column] = source.dense_data[lu.pivots[row] * columns + column];
        }
    }
    for (std::size_t column = 0; column < columns; ++column) {
        for (std::size_t row = 0; row < n; ++row) {
            T value = solution.dense_data[row * columns + column];
            for (std::size_t k = 0; k < row; ++k) {
                value -= lu.lu.dense_data[row * n + k] * solution.dense_data[k * columns + column];
            }
            solution.dense_data[row * columns + column] = value;
        }
        for (std::size_t row = n; row-- > 0;) {
            T value = solution.dense_data[row * columns + column];
            for (std::size_t k = row + 1; k < n; ++k) {
                value -= lu.lu.dense_data[row * n + k] * solution.dense_data[k * columns + column];
            }
            solution.dense_data[row * columns + column] = value / lu.lu.dense_data[row * n + row];
        }
    }
    return vector_rhs ? solution.flatten() : solution;
}

template <NumericType T>
Mat<T> cholesky(const Mat<T>& input) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1]);
    const std::size_t n = input.shape[0];
    Mat<T> lower = Mat<T>(std::vector<std::size_t>{ n, n }, T(0));
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column <= row; ++column) {
            double sum = static_cast<double>(input.dense_data[row * n + column]);
            for (std::size_t k = 0; k < column; ++k) {
                sum -= static_cast<double>(lower.dense_data[row * n + k]) *
                    static_cast<double>(lower.dense_data[column * n + k]);
            }
            if (row == column) {
                if (sum <= 0.0) throw std::invalid_argument("np::compat::cholesky: matrix is not positive definite");
                lower.dense_data[row * n + column] = static_cast<T>(std::sqrt(sum));
            }
            else {
                lower.dense_data[row * n + column] =
                    static_cast<T>(sum / static_cast<double>(lower.dense_data[column * n + column]));
            }
        }
    }
    return lower;
}

template <NumericType T>
struct QRResult {
    Mat<T> q;
    Mat<T> r;
};

// Modified Gram-Schmidt QR (reduced form), sufficient for the numeric core and
// for lstsq on tall matrices.
template <NumericType T>
QRResult<T> qr(const Mat<T>& input) {
    assert(input.ndim() == 2);
    const std::size_t m = input.shape[0];
    const std::size_t n = input.shape[1];
    const std::size_t reduced = std::min(m, n);
    Mat<T> q = Mat<T>(std::vector<std::size_t>{ m, reduced }, T(0));
    Mat<T> r = Mat<T>(std::vector<std::size_t>{ reduced, n }, T(0));
    for (std::size_t column = 0; column < reduced; ++column) {
        for (std::size_t row = 0; row < m; ++row) q.dense_data[row * reduced + column] = input.dense_data[row * n + column];
        for (std::size_t previous = 0; previous < column; ++previous) {
            T projection = T(0);
            for (std::size_t row = 0; row < m; ++row) {
                projection += q.dense_data[row * reduced + previous] * q.dense_data[row * reduced + column];
            }
            r.dense_data[previous * n + column] = projection;
            for (std::size_t row = 0; row < m; ++row) {
                q.dense_data[row * reduced + column] -= projection * q.dense_data[row * reduced + previous];
            }
        }
        double length = 0.0;
        for (std::size_t row = 0; row < m; ++row) {
            length += static_cast<double>(q.dense_data[row * reduced + column]) *
                static_cast<double>(q.dense_data[row * reduced + column]);
        }
        length = std::sqrt(length);
        if (length < 1e-15) continue;
        r.dense_data[column * n + column] = static_cast<T>(length);
        for (std::size_t row = 0; row < m; ++row) q.dense_data[row * reduced + column] /= static_cast<T>(length);
    }
    return { q, r };
}

template <NumericType T>
struct SymmetricEigenResult {
    Mat<T> values;
    Mat<T> vectors;
};

template <NumericType T>
SymmetricEigenResult<T> eigh(const Mat<T>& input) {
    const np::SymmetricEigen eigen = np::symmetric_eigen(input);
    SymmetricEigenResult<T> result;
    result.values = Mat<T>(std::vector<std::size_t>{ eigen.values.size() }, T(0));
    for (std::size_t i = 0; i < eigen.values.size(); ++i) result.values.dense_data[i] = static_cast<T>(eigen.values.dense_data[i]);
    result.vectors = Mat<T>(eigen.vectors.shape, T(0));
    for (std::size_t i = 0; i < eigen.vectors.size(); ++i) result.vectors.dense_data[i] = static_cast<T>(eigen.vectors.dense_data[i]);
    return result;
}

template <NumericType T>
Mat<T> eigvalsh(const Mat<T>& input) { return eigh(input).values; }

struct GeneralEigenResult {
    Mat<Complex> values;
    Mat<Complex> vectors;
};

namespace eig_detail {

using complex = std::complex<double>;

inline std::vector<complex> characteristic_roots(const std::vector<complex>& matrix, std::size_t n) {
    if (n == 0) return {};
    std::vector<double> coefficients(n + 1, 0.0);
    coefficients[0] = 1.0;
    std::vector<complex> b(n * n, complex(0.0, 0.0));
    for (std::size_t i = 0; i < n; ++i) b[i * n + i] = complex(1.0, 0.0);
    for (std::size_t k = 1; k <= n; ++k) {
        std::vector<complex> product(n * n, complex(0.0, 0.0));
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                complex sum(0.0, 0.0);
                for (std::size_t inner = 0; inner < n; ++inner) {
                    sum += matrix[row * n + inner] * b[inner * n + column];
                }
                product[row * n + column] = sum;
            }
        }
        complex trace(0.0, 0.0);
        for (std::size_t i = 0; i < n; ++i) trace += product[i * n + i];
        const double coefficient = -trace.real() / static_cast<double>(k);
        coefficients[k] = coefficient;
        b = std::move(product);
        for (std::size_t i = 0; i < n; ++i) b[i * n + i] += complex(coefficient, 0.0);
    }

    if (n == 1) return { complex(-coefficients[1] / coefficients[0], 0.0) };
    auto evaluate = [&](complex value) {
        complex result(coefficients[0], 0.0);
        for (std::size_t i = 1; i <= n; ++i) result = result * value + complex(coefficients[i], 0.0);
        return result;
    };
    std::vector<complex> roots(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double angle = 2.0 * std::numbers::pi_v<double> * static_cast<double>(i) / static_cast<double>(n);
        roots[i] = complex(0.4 * std::cos(angle) + 0.9 * std::sin(angle),
            0.4 * std::sin(angle) + 0.9 * std::cos(angle));
    }
    for (int iteration = 0; iteration < 500; ++iteration) {
        for (std::size_t i = 0; i < n; ++i) {
            const complex numerator = evaluate(roots[i]);
            complex denominator(1.0, 0.0);
            for (std::size_t j = 0; j < n; ++j) if (i != j) denominator *= (roots[i] - roots[j]);
            if (std::abs(denominator) > 1e-30) roots[i] -= numerator / denominator;
        }
    }
    return roots;
}

inline bool solve_complex(std::vector<complex> matrix, std::vector<complex> rhs,
    std::size_t n, std::vector<complex>& solution) {
    for (std::size_t column = 0; column < n; ++column) {
        std::size_t pivot = column;
        double pivot_size = std::abs(matrix[column * n + column]);
        for (std::size_t row = column + 1; row < n; ++row) {
            const double candidate = std::abs(matrix[row * n + column]);
            if (candidate > pivot_size) {
                pivot_size = candidate;
                pivot = row;
            }
        }
        if (pivot_size < 1e-14) return false;
        if (pivot != column) {
            for (std::size_t k = 0; k < n; ++k) std::swap(matrix[column * n + k], matrix[pivot * n + k]);
            std::swap(rhs[column], rhs[pivot]);
        }
        const complex diagonal = matrix[column * n + column];
        for (std::size_t row = column + 1; row < n; ++row) {
            const complex factor = matrix[row * n + column] / diagonal;
            matrix[row * n + column] = complex(0.0, 0.0);
            for (std::size_t k = column + 1; k < n; ++k) matrix[row * n + k] -= factor * matrix[column * n + k];
            rhs[row] -= factor * rhs[column];
        }
    }
    solution.assign(n, complex(0.0, 0.0));
    for (std::size_t row = n; row-- > 0;) {
        complex value = rhs[row];
        for (std::size_t k = row + 1; k < n; ++k) value -= matrix[row * n + k] * solution[k];
        solution[row] = value / matrix[row * n + row];
    }
    return true;
}

inline std::vector<complex> eigenvector_for(const std::vector<complex>& matrix,
    std::size_t n, complex eigenvalue) {
    std::vector<complex> vector(n, complex(1.0, 0.0));
    for (int attempt = 0; attempt < 5; ++attempt) {
        std::vector<complex> shifted = matrix;
        const double epsilon = 1e-10 * std::pow(10.0, static_cast<double>(attempt));
        for (std::size_t i = 0; i < n; ++i) shifted[i * n + i] += complex(epsilon, 0.0) - eigenvalue;
        for (std::size_t i = 0; i < n; ++i) vector[i] = complex(1.0, 0.0);
        bool ok = true;
        for (int iteration = 0; iteration < 80; ++iteration) {
            std::vector<complex> next;
            if (!solve_complex(shifted, vector, n, next)) { ok = false; break; }
            double length = 0.0;
            for (const complex& value : next) length += std::norm(value);
            length = std::sqrt(length);
            if (length < 1e-30) { ok = false; break; }
            for (complex& value : next) value /= length;
            vector = std::move(next);
        }
        if (ok) return vector;
    }
    return vector;
}

} // namespace eig_detail

// General eigendecomposition. Symmetric input uses the Jacobi eigh path;
// non-symmetric input uses Faddeev-LeVerrier coefficients + Durand-Kerner
// roots + inverse iteration for the right eigenvectors.
template <std::floating_point T>
GeneralEigenResult eig(const Mat<T>& input) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1]);
    const std::size_t n = input.shape[0];
    bool symmetric = true;
    for (std::size_t row = 0; row < n && symmetric; ++row) {
        for (std::size_t column = 0; column < n; ++column) {
            if (std::abs(static_cast<double>(input.dense_data[row * n + column]) -
                static_cast<double>(input.dense_data[column * n + row])) > 1e-10) {
                symmetric = false;
                break;
            }
        }
    }
    if (symmetric) {
        const SymmetricEigenResult<T> symmetric_result = eigh(input);
        GeneralEigenResult result;
        result.values = Mat<Complex>(std::vector<std::size_t>{ n }, Complex(0.0));
        result.vectors = Mat<Complex>(std::vector<std::size_t>{ n, n }, Complex(0.0));
        for (std::size_t i = 0; i < n; ++i) result.values.dense_data[i] = Complex(symmetric_result.values.dense_data[i], 0.0);
        for (std::size_t i = 0; i < symmetric_result.vectors.size(); ++i) {
            result.vectors.dense_data[i] = Complex(symmetric_result.vectors.dense_data[i], 0.0);
        }
        return result;
    }

    std::vector<eig_detail::complex> matrix(n * n, eig_detail::complex(0.0, 0.0));
    for (std::size_t i = 0; i < n * n; ++i) matrix[i] = eig_detail::complex(static_cast<double>(input.dense_data[i]), 0.0);
    const std::vector<eig_detail::complex> eigenvalues = eig_detail::characteristic_roots(matrix, n);
    GeneralEigenResult result;
    result.values = Mat<Complex>(std::vector<std::size_t>{ n }, Complex(0.0));
    result.vectors = Mat<Complex>(std::vector<std::size_t>{ n, n }, Complex(0.0));
    for (std::size_t column = 0; column < n; ++column) {
        result.values.dense_data[column] = Complex(eigenvalues[column].real(), eigenvalues[column].imag());
        const std::vector<eig_detail::complex> vector = eig_detail::eigenvector_for(matrix, n, eigenvalues[column]);
        for (std::size_t row = 0; row < n; ++row) {
            result.vectors.dense_data[row * n + column] = Complex(vector[row].real(), vector[row].imag());
        }
    }
    return result;
}

template <std::floating_point T>
Mat<Complex> eigvals(const Mat<T>& input) { return eig(input).values; }

template <NumericType T>
struct SVDResult {
    Mat<T> u;
    Mat<T> s;
    Mat<T> vt;
};

template <NumericType T>
SVDResult<T> svd(const Mat<T>& input, bool full_matrices = false) {
    (void)full_matrices;
    const std::size_t m = input.shape[0];
    const std::size_t n = input.shape[1];
    const bool tall = m >= n;
    const Mat<T> gram = tall ? input.transpose().matmul(input) : input.matmul(input.transpose());
    const np::SymmetricEigen eigen = np::symmetric_eigen(gram);
    const std::size_t count = std::min(m, n);
    Mat<T> singular_values = Mat<T>(std::vector<std::size_t>{ count }, T(0));
    for (std::size_t i = 0; i < count; ++i) {
        const double value = eigen.values.dense_data[eigen.values.size() - 1 - i];
        singular_values.dense_data[i] = static_cast<T>(std::sqrt(std::max(0.0, value)));
    }
    Mat<T> u = Mat<T>(std::vector<std::size_t>{ m, count }, T(0));
    Mat<T> vt = Mat<T>(std::vector<std::size_t>{ count, n }, T(0));
    if (tall) {
        for (std::size_t col = 0; col < count; ++col) {
            for (std::size_t row = 0; row < n; ++row) {
                vt.dense_data[col * n + row] = static_cast<T>(eigen.vectors.dense_data[row * n + (n - 1 - col)]);
            }
        }
        for (std::size_t col = 0; col < count; ++col) {
            for (std::size_t row = 0; row < m; ++row) {
                T value = T(0);
                for (std::size_t k = 0; k < n; ++k) value += input.dense_data[row * n + k] * vt.dense_data[col * n + k];
                u.dense_data[row * count + col] = singular_values.dense_data[col] > T(1e-15)
                    ? value / singular_values.dense_data[col]
                    : T(0);
            }
        }
    }
    else {
        for (std::size_t col = 0; col < count; ++col) {
            for (std::size_t row = 0; row < m; ++row) {
                u.dense_data[row * count + col] = static_cast<T>(eigen.vectors.dense_data[row * m + (m - 1 - col)]);
            }
        }
        for (std::size_t col = 0; col < count; ++col) {
            for (std::size_t row = 0; row < n; ++row) {
                T value = T(0);
                for (std::size_t k = 0; k < m; ++k) value += input.dense_data[k * n + row] * u.dense_data[k * count + col];
                vt.dense_data[col * n + row] = singular_values.dense_data[col] > T(1e-15)
                    ? value / singular_values.dense_data[col]
                    : T(0);
            }
        }
    }
    return { u, singular_values, vt };
}

template <NumericType T>
Mat<T> svdvals(const Mat<T>& input) { return svd(input).s; }

template <NumericType T>
Mat<T> pinv(const Mat<T>& input, double rcond = 1e-15) {
    const SVDResult<T> decomposition = svd(input);
    const std::size_t count = decomposition.s.size();
    Mat<T> inverse_s = Mat<T>(std::vector<std::size_t>{ count, count }, T(0));
    for (std::size_t i = 0; i < count; ++i) {
        const double value = static_cast<double>(decomposition.s.dense_data[i]);
        if (value > rcond) inverse_s.dense_data[i * count + i] = static_cast<T>(1.0 / value);
    }
    return decomposition.vt.transpose().matmul(inverse_s).matmul(decomposition.u.transpose());
}

template <NumericType T>
std::size_t matrix_rank(const Mat<T>& input, double tolerance = -1.0) {
    const SVDResult<T> decomposition = svd(input);
    if (tolerance < 0.0 && decomposition.s.size() > 0) {
        tolerance = static_cast<double>(decomposition.s.dense_data[0]) *
            static_cast<double>(std::max(input.shape[0], input.shape[1])) *
            std::numeric_limits<double>::epsilon();
    }
    std::size_t rank = 0;
    for (std::size_t i = 0; i < decomposition.s.size(); ++i) {
        if (static_cast<double>(decomposition.s.dense_data[i]) > tolerance) ++rank;
    }
    return rank;
}

template <NumericType T>
double cond(const Mat<T>& input) {
    const SVDResult<T> decomposition = svd(input);
    const double maximum = static_cast<double>(decomposition.s.dense_data[0]);
    const double minimum = static_cast<double>(decomposition.s.dense_data[decomposition.s.size() - 1]);
    return minimum == 0.0 ? std::numeric_limits<double>::infinity() : maximum / minimum;
}

template <NumericType T>
Mat<T> lstsq(const Mat<T>& matrix, const Mat<T>& rhs) {
    return pinv(matrix).matmul(rhs);
}

template <NumericType T>
Mat<T> kron(const Mat<T>& lhs, const Mat<T>& rhs) {
    const std::size_t lhs_rows = lhs.shape[0];
    const std::size_t lhs_cols = lhs.shape[1];
    const std::size_t rhs_rows = rhs.shape[0];
    const std::size_t rhs_cols = rhs.shape[1];
    Mat<T> out = Mat<T>(std::vector<std::size_t>{ lhs_rows * rhs_rows, lhs_cols * rhs_cols }, T(0));
    for (std::size_t i = 0; i < lhs_rows; ++i) {
        for (std::size_t j = 0; j < lhs_cols; ++j) {
            for (std::size_t k = 0; k < rhs_rows; ++k) {
                for (std::size_t l = 0; l < rhs_cols; ++l) {
                    out.dense_data[(i * rhs_rows + k) * (lhs_cols * rhs_cols) + (j * rhs_cols + l)] =
                        lhs.dense_data[i * lhs_cols + j] * rhs.dense_data[k * rhs_cols + l];
                }
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> tensordot(const Mat<T>& lhs, const Mat<T>& rhs, int axes = 1) {
    if (axes != 1) throw std::invalid_argument("np::compat::tensordot integer overload supports axes=1; use the axis-pair overload");
    return np::compat::dot(lhs, rhs);
}

// General tensordot: contract lhs[axes.first] with rhs[axes.second].
template <NumericType T>
Mat<T> tensordot(const Mat<T>& lhs, const Mat<T>& rhs,
    const std::pair<std::vector<int>, std::vector<int>>& axes) {
    if (axes.first.size() != axes.second.size()) {
        throw std::invalid_argument("np::compat::tensordot: contracted axis lists must have the same length");
    }
    const int lhs_ndim = static_cast<int>(lhs.ndim());
    const int rhs_ndim = static_cast<int>(rhs.ndim());
    std::vector<int> lhs_contracted;
    std::vector<int> rhs_contracted;
    lhs_contracted.reserve(axes.first.size());
    rhs_contracted.reserve(axes.second.size());
    for (int axis : axes.first) lhs_contracted.push_back(static_cast<int>(normalize_axis_index(axis, lhs_ndim)));
    for (int axis : axes.second) rhs_contracted.push_back(static_cast<int>(normalize_axis_index(axis, rhs_ndim)));

    std::vector<bool> lhs_is_contracted(static_cast<std::size_t>(lhs_ndim), false);
    std::vector<bool> rhs_is_contracted(static_cast<std::size_t>(rhs_ndim), false);
    for (int axis : lhs_contracted) lhs_is_contracted[static_cast<std::size_t>(axis)] = true;
    for (int axis : rhs_contracted) rhs_is_contracted[static_cast<std::size_t>(axis)] = true;

    std::vector<int> lhs_free;
    std::vector<int> rhs_free;
    for (int axis = 0; axis < lhs_ndim; ++axis) if (!lhs_is_contracted[static_cast<std::size_t>(axis)]) lhs_free.push_back(axis);
    for (int axis = 0; axis < rhs_ndim; ++axis) if (!rhs_is_contracted[static_cast<std::size_t>(axis)]) rhs_free.push_back(axis);

    std::size_t contracted_size = 1;
    for (std::size_t i = 0; i < lhs_contracted.size(); ++i) {
        const std::size_t lhs_size = lhs.shape[static_cast<std::size_t>(lhs_contracted[i])];
        const std::size_t rhs_size = rhs.shape[static_cast<std::size_t>(rhs_contracted[i])];
        if (lhs_size != rhs_size) throw std::invalid_argument("np::compat::tensordot: contracted dimensions differ");
        contracted_size *= lhs_size;
    }

    std::size_t lhs_free_size = 1;
    std::vector<std::size_t> out_shape;
    for (int axis : lhs_free) {
        lhs_free_size *= lhs.shape[static_cast<std::size_t>(axis)];
        out_shape.push_back(lhs.shape[static_cast<std::size_t>(axis)]);
    }
    std::size_t rhs_free_size = 1;
    for (int axis : rhs_free) {
        rhs_free_size *= rhs.shape[static_cast<std::size_t>(axis)];
        out_shape.push_back(rhs.shape[static_cast<std::size_t>(axis)]);
    }

    std::vector<int> lhs_order = lhs_free;
    lhs_order.insert(lhs_order.end(), lhs_contracted.begin(), lhs_contracted.end());
    std::vector<int> rhs_order = rhs_contracted;
    rhs_order.insert(rhs_order.end(), rhs_free.begin(), rhs_free.end());

    const Mat<T> lhs_permuted = transpose(lhs, lhs_order);
    const Mat<T> rhs_permuted = transpose(rhs, rhs_order);
    const Mat<T> lhs_matrix = reshape(lhs_permuted, { lhs_free_size, contracted_size });
    const Mat<T> rhs_matrix = reshape(rhs_permuted, { contracted_size, rhs_free_size });
    Mat<T> product = lhs_matrix.matmul(rhs_matrix);
    if (out_shape.empty()) out_shape = { 1 };
    return reshape(product, out_shape);
}

template <NumericType T>
Mat<T> matrix_power(const Mat<T>& input, int exponent) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1]);
    if (exponent == 0) return identity<T>(input.shape[0]);
    if (exponent < 0) return matrix_power(inv(input), -exponent);
    Mat<T> result = identity<T>(input.shape[0]);
    Mat<T> base = input;
    int power = exponent;
    while (power > 0) {
        if (power & 1) result = result.matmul(base);
        base = base.matmul(base);
        power >>= 1;
    }
    return result;
}

template <NumericType T>
Mat<T> multi_dot(const std::vector<Mat<T>>& arrays) {
    assert(!arrays.empty());
    Mat<T> result = arrays.front();
    for (std::size_t i = 1; i < arrays.size(); ++i) result = result.matmul(arrays[i]);
    return result;
}

template <NumericType T>
Mat<T> multi_dot(std::initializer_list<Mat<T>> arrays) { return multi_dot(std::vector<Mat<T>>(arrays)); }

template <NumericType T>
double norm(const Mat<T>& input, double order = 2.0) {
    if (input.ndim() == 1) {
        if (order == 1.0) {
            double result = 0.0;
            for (std::size_t i = 0; i < input.size(); ++i) result += std::abs(static_cast<double>(input.dense_data[i]));
            return result;
        }
        if (std::isinf(order)) {
            double result = 0.0;
            for (std::size_t i = 0; i < input.size(); ++i) result = std::max(result, std::abs(static_cast<double>(input.dense_data[i])));
            return result;
        }
        double result = 0.0;
        for (std::size_t i = 0; i < input.size(); ++i) {
            const double value = static_cast<double>(input.dense_data[i]);
            result += value * value;
        }
        return std::pow(result, 1.0 / order);
    }
    if (order == 1.0) {
        double result = 0.0;
        for (std::size_t column = 0; column < input.shape[1]; ++column) {
            double sum = 0.0;
            for (std::size_t row = 0; row < input.shape[0]; ++row) sum += std::abs(static_cast<double>(input.dense_data[row * input.shape[1] + column]));
            result = std::max(result, sum);
        }
        return result;
    }
    if (std::isinf(order)) {
        double result = 0.0;
        for (std::size_t row = 0; row < input.shape[0]; ++row) {
            double sum = 0.0;
            for (std::size_t column = 0; column < input.shape[1]; ++column) sum += std::abs(static_cast<double>(input.dense_data[row * input.shape[1] + column]));
            result = std::max(result, sum);
        }
        return result;
    }
    // Default/2-norm for a matrix = Frobenius norm.
    double result = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double value = static_cast<double>(input.dense_data[i]);
        result += value * value;
    }
    return std::sqrt(result);
}

template <NumericType T>
Mat<T> tensorinv(const Mat<T>& input, int ind = 2) {
    if (input.ndim() != 2 || ind != 2) {
        throw std::invalid_argument("np::compat::tensorinv currently supports 2-D matrices");
    }
    return inv(input);
}

template <NumericType T>
Mat<T> tensorsolve(const Mat<T>& matrix, const Mat<T>& rhs, int ind = 2) {
    if (matrix.ndim() != 2 || ind != 2) {
        throw std::invalid_argument("np::compat::tensorsolve currently supports 2-D matrices");
    }
    return solve(matrix, rhs);
}

template <NumericType T>
double norm(const Mat<T>& input, std::string_view order) {
    if (order == "fro") return norm(input);
    if (order == "nuc") {
        const SVDResult<T> decomposition = svd(input);
        double result = 0.0;
        for (std::size_t i = 0; i < decomposition.s.size(); ++i) result += static_cast<double>(decomposition.s.dense_data[i]);
        return result;
    }
    if (order == "2" || order == "spectral") {
        const SVDResult<T> decomposition = svd(input);
        return decomposition.s.size() == 0 ? 0.0 : static_cast<double>(decomposition.s.dense_data[0]);
    }
    if (order == "1") return norm(input, 1.0);
    if (order == "inf") return norm(input, std::numeric_limits<double>::infinity());
    throw std::invalid_argument("np::compat::norm: unsupported order string");
}
} // namespace np::compat

#endif // NP_COMPAT_LINALG_HPP