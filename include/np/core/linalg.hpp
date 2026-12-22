#pragma once
#ifndef NP_LINALG_HPP
#define NP_LINALG_HPP

// Consolidated dense linear algebra & symmetric eigensolvers (merges old
// linalg.hpp and eigen_selfadjoint.hpp).
#include <np/core/matrix.hpp>

namespace np {

export using Vec = Mat<double>;
export using Matrix = Mat<double>;

export inline Vec zero_vec(std::size_t n) { return Vec(std::vector<std::size_t>{n}, 0.0); }
export inline Vec constant_vec(std::size_t n, double v) { return Vec(std::vector<std::size_t>{n}, v); }
export inline Matrix zero_mat(std::size_t r, std::size_t c) { return Matrix(std::vector<std::size_t>{r, c}, 0.0); }
export inline Matrix constant_mat(std::size_t r, std::size_t c, double v) { return Matrix(std::vector<std::size_t>{r, c}, v); }

export inline Matrix identity(std::size_t n) {
    Matrix r = zero_mat(n, n);
    for (std::size_t i = 0; i < n; ++i) r.dense_data[i * n + i] = 1.0;
    return r;
}

export inline Matrix diag_mat(const Vec& d) {
    assert(!d.is_sparse);
    const std::size_t n = d.size();
    Matrix r = zero_mat(n, n);
    for (std::size_t i = 0; i < n; ++i) r.dense_data[i * n + i] = d.dense_data[i];
    return r;
}

export inline Vec diagonal_of(const Matrix& m) {
    assert(m.ndim() == 2 && m.shape[0] == m.shape[1] && !m.is_sparse);
    const std::size_t n = m.shape[0];
    Vec r = zero_vec(n);
    for (std::size_t i = 0; i < n; ++i) r.dense_data[i] = m.dense_data[i * n + i];
    return r;
}

export inline Matrix outer(const Vec& lhs, const Vec& rhs) {
    assert(!lhs.is_sparse && !rhs.is_sparse);
    const std::size_t r = lhs.size(), c = rhs.size();
    Matrix out = Matrix::uninitialized(std::array<std::size_t, 2>{r, c});
    const double* lp = lhs.dense_data.data();
    const double* rp = rhs.dense_data.data();
    double* op = out.dense_data.data();
    for (std::size_t i = 0; i < r; ++i) {
        MatElementwiseKernel::mul_scalar(rp, lp[i], op + i * c, c);
    }
    return out;
}

inline double dot(const Vec& a, const Vec& b) {
    assert(a.size() == b.size() && !a.is_sparse && !b.is_sparse);
    return dot_unrolled(a.dense_data.data(), b.dense_data.data(), a.size());
}
inline double squared_norm(const Vec& v) { return dot(v, v); }
inline double norm(const Vec& v) { return std::sqrt(squared_norm(v)); }
inline Vec cwise_product(const Vec& a, const Vec& b) { return a * b; }

template <class Fn>
inline Vec cwise_unary_vec(const Vec& v, Fn&& fn) {
    assert(!v.is_sparse);
    Vec out = Vec::uninitialized(v.shape);
    for (std::size_t i = 0; i < v.size(); ++i) out.dense_data[i] = fn(v.dense_data[i]);
    return out;
}
inline Vec cwise_sqrt(const Vec& v) { return cwise_unary_vec(v, [](double x) { return std::sqrt(x); }); }
inline Vec cwise_abs(const Vec& v) { return cwise_unary_vec(v, [](double x) { return std::abs(x); }); }
inline Vec cwise_inverse(const Vec& v) { return cwise_unary_vec(v, [](double x) { return 1.0 / x; }); }
inline Vec cwise_sqrt_inverse(const Vec& v) { return cwise_unary_vec(v, [](double x) { return 1.0 / std::sqrt(x); }); }

inline double max_coeff(const Vec& v) {
    assert(v.size() > 0 && !v.is_sparse);
    return *std::max_element(v.dense_data.begin(), v.dense_data.end());
}
inline double min_coeff(const Vec& v) {
    assert(v.size() > 0 && !v.is_sparse);
    return *std::min_element(v.dense_data.begin(), v.dense_data.end());
}

inline Vec column(const Matrix& m, std::size_t col) {
    assert(m.ndim() == 2 && col < m.shape[1] && !m.is_sparse);
    const std::size_t rows = m.shape[0], cols = m.shape[1];
    Vec out = Vec::uninitialized(std::array<std::size_t, 1>{rows});
    for (std::size_t r = 0; r < rows; ++r) out.dense_data[r] = m.dense_data[r * cols + col];
    return out;
}

inline void set_column(Matrix& m, std::size_t col, const Vec& v) {
    assert(m.ndim() == 2 && col < m.shape[1] && v.size() == m.shape[0] && !m.is_sparse && !v.is_sparse);
    const std::size_t cols = m.shape[1];
    for (std::size_t r = 0; r < m.shape[0]; ++r) m.dense_data[r * cols + col] = v.dense_data[r];
}

inline Matrix transpose(const Matrix& v) {
    if (v.ndim() == 2) return v.transpose();
    Matrix r = v;
    if (r.is_sparse) r.to_dense();
    r.shape = {1, r.size()};
    return r;
}

inline Matrix matmul(const Matrix& a, const Matrix& b) { return a.matmul(b); }

export inline Vec matvec(const Matrix& m, const Vec& v) {
    assert(m.ndim() == 2 && m.shape[1] == v.size() && !m.is_sparse && !v.is_sparse);
    const std::size_t rows = m.shape[0], cols = m.shape[1];
    Vec out = Vec::uninitialized(std::array<std::size_t, 1>{rows});
    const double* mp = m.dense_data.data();
    const double* vp = v.dense_data.data();
    for (std::size_t r = 0; r < rows; ++r) out.dense_data[r] = dot_unrolled(mp + r * cols, vp, cols);
    return out;
}

inline void remove_element(Vec& v, int index) {
    assert(index >= 0 && static_cast<std::size_t>(index) < v.size() && !v.is_sparse);
    v.dense_data.erase(v.dense_data.begin() + index);
    v.shape = {v.dense_data.size()};
}

// ============================================================================
// Cyclic Jacobi symmetric eigensolver (scale-invariant, overflow-safe)
// ============================================================================

export struct SymmetricEigen {
    Vec values;
    Matrix vectors;
};

export inline SymmetricEigen symmetric_eigen(const Matrix& input, double tolerance = 1e-14, std::size_t max_sweeps = 100) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1]);
    const std::size_t n = input.shape[0];
    Matrix a = input;
    if (a.is_sparse) a.to_dense();
    // Enforce exact symmetry from upper triangle so a(p,q) == a(q,p).
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::abs(a.dense_data[i * n + i]));
        for (std::size_t j = i + 1; j < n; ++j) {
            const double avg = 0.5 * (a.dense_data[i * n + j] + a.dense_data[j * n + i]);
            a.dense_data[i * n + j] = a.dense_data[j * n + i] = avg;
            max_abs = std::max(max_abs, std::abs(avg));
        }
    }
    Matrix v = identity(n);
    const double scale = max_abs > 0.0 ? max_abs : 1.0;

    for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = p + 1; q < n; ++q) off += std::abs(a.dense_data[p * n + q]);
        if (off <= tolerance * scale * std::max(1.0, static_cast<double>(n))) break;

        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a.dense_data[p * n + q];
                if (std::abs(apq) < 1e-300 * scale) continue;
                const double app = a.dense_data[p * n + p];
                const double aqq = a.dense_data[q * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double sign = theta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::abs(theta) + std::hypot(theta, 1.0));
                const double c = 1.0 / std::hypot(t, 1.0);
                const double s = t * c;

                for (std::size_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a.dense_data[k * n + p], akq = a.dense_data[k * n + q];
                    a.dense_data[k * n + p] = a.dense_data[p * n + k] = c * akp - s * akq;
                    a.dense_data[k * n + q] = a.dense_data[q * n + k] = s * akp + c * akq;
                }
                a.dense_data[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a.dense_data[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a.dense_data[p * n + q] = a.dense_data[q * n + p] = 0.0;

                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v.dense_data[k * n + p], vkq = v.dense_data[k * n + q];
                    v.dense_data[k * n + p] = c * vkp - s * vkq;
                    v.dense_data[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    Vec vals = zero_vec(n);
    for (std::size_t i = 0; i < n; ++i) vals.dense_data[i] = a.dense_data[i * n + i];
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t l, std::size_t r) {
        const double lv = vals.dense_data[l], rv = vals.dense_data[r];
        if (std::isnan(lv)) return false;
        if (std::isnan(rv)) return true;
        return lv < rv;
    });

    SymmetricEigen res{zero_vec(n), zero_mat(n, n)};
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t old = order[j];
        res.values.dense_data[j] = vals.dense_data[old];
        for (std::size_t i = 0; i < n; ++i) res.vectors.dense_data[i * n + j] = v.dense_data[i * n + old];
    }
    return res;
}

template <class ScaleFn>
inline Matrix spectral_transform_symmetric(const Matrix& m, double epsilon, ScaleFn&& scale_fn) {
    const SymmetricEigen eig = symmetric_eigen(m);
    const std::size_t n = eig.values.size();
    // V_scaled = V * diag(scale(lambda)); result = V_scaled * V^T (uses AVX2 GEMM!).
    Matrix v_scaled = Matrix::uninitialized(std::array<std::size_t, 2>{n, n});
    for (std::size_t j = 0; j < n; ++j) {
        const double s = scale_fn(std::max(eig.values.dense_data[j], epsilon));
        for (std::size_t i = 0; i < n; ++i) v_scaled.dense_data[i * n + j] = eig.vectors.dense_data[i * n + j] * s;
    }
    return v_scaled.matmul(eig.vectors.transpose());
}

export inline Matrix inverse_sqrt_symmetric(const Matrix& m, double epsilon = 1e-15) {
    return spectral_transform_symmetric(m, epsilon, [](double v) { return 1.0 / std::sqrt(v); });
}

export inline Matrix sqrt_symmetric(const Matrix& m, double epsilon = 1e-15) {
    return spectral_transform_symmetric(m, epsilon, [](double v) { return std::sqrt(v); });
}

// ============================================================================
// Eigen-parity SelfAdjointEigenSolver (Householder tridiagonalization O(n^3) +
// implicit symmetric QR) — bit-exact with reference/cma-es.
// ============================================================================

export struct SelfAdjointEigenResult {
    Matrix values;
    Matrix vectors;
};

namespace selfadjoint_impl {

struct Givens { double c = 1.0, s = 0.0, r = 0.0; };

inline Givens make_givens(double p, double q) noexcept {
    Givens rot;
    if (q == 0.0) { rot.c = p < 0.0 ? -1.0 : 1.0; rot.s = 0.0; rot.r = std::abs(p); }
    else if (p == 0.0) { rot.c = 0.0; rot.s = q < 0.0 ? 1.0 : -1.0; rot.r = std::abs(q); }
    else if (std::abs(p) > std::abs(q)) {
        const double t = q / p;
        double u = std::sqrt(1.0 + t * t);
        if (p < 0.0) u = -u;
        rot.c = 1.0 / u; rot.s = -t * rot.c; rot.r = p * u;
    } else {
        const double t = p / q;
        double u = std::sqrt(1.0 + t * t);
        if (q < 0.0) u = -u;
        rot.s = -1.0 / u; rot.c = -t * rot.s; rot.r = q * u;
    }
    return rot;
}

inline void tridiagonal_qr_step(std::vector<double>& diag, std::vector<double>& subdiag,
    std::size_t start, std::size_t end, Matrix& q, std::size_t n) {
    const double td = (diag[end - 1] - diag[end]) * 0.5;
    const double e = subdiag[end - 1];
    double mu = diag[end];
    if (td == 0.0) mu -= std::abs(e);
    else if (e != 0.0) {
        const double e2 = e * e;
        const double h = std::hypot(td, e);
        if (e2 == 0.0) mu -= e / ((td + (td > 0.0 ? h : -h)) / e);
        else mu -= e2 / (td + (td > 0.0 ? h : -h));
    }
    double x = diag[start] - mu;
    double z = subdiag[start];
    double* qp = q.dense_data.data();
    for (std::size_t k = start; k < end && z != 0.0; ++k) {
        const Givens rot = make_givens(x, z);
        const double sdk = rot.s * diag[k] + rot.c * subdiag[k];
        const double dkp1 = rot.s * subdiag[k] + rot.c * diag[k + 1];
        diag[k] = rot.c * (rot.c * diag[k] - rot.s * subdiag[k]) -
                  rot.s * (rot.c * subdiag[k] - rot.s * diag[k + 1]);
        diag[k + 1] = rot.s * sdk + rot.c * dkp1;
        subdiag[k] = rot.c * sdk - rot.s * dkp1;
        if (k > start) subdiag[k - 1] = rot.c * subdiag[k - 1] - rot.s * z;
        x = subdiag[k];
        if (k < end - 1) {
            z = -rot.s * subdiag[k + 1];
            subdiag[k + 1] = rot.c * subdiag[k + 1];
        }
        for (std::size_t row = 0; row < n; ++row) {
            double& q0 = qp[row * n + k];
            double& q1 = qp[row * n + k + 1];
            const double v0 = q0, v1 = q1;
            q0 = rot.c * v0 - rot.s * v1;
            q1 = rot.s * v0 + rot.c * v1;
        }
    }
}

inline void compute_tridiagonal_eigen(std::vector<double>& diag, std::vector<double>& subdiag,
    Matrix& q, std::size_t n) {
    const double consider_as_zero = std::numeric_limits<double>::min();
    const double precision_inv = 1.0 / std::numeric_limits<double>::epsilon();
    std::size_t end = n - 1, start = 0, iterations = 0;
    const std::size_t max_iterations = 30 * n;
    while (end > 0) {
        for (std::size_t i = start; i < end; ++i) {
            if (std::abs(subdiag[i]) < consider_as_zero) subdiag[i] = 0.0;
            else {
                const double scaled = precision_inv * subdiag[i];
                if (scaled * scaled <= std::abs(diag[i]) + std::abs(diag[i + 1])) subdiag[i] = 0.0;
            }
        }
        while (end > 0 && subdiag[end - 1] == 0.0) --end;
        if (end == 0) break;
        if (++iterations > max_iterations) break;
        start = end - 1;
        while (start > 0 && subdiag[start - 1] != 0.0) --start;
        tridiagonal_qr_step(diag, subdiag, start, end, q, n);
    }
    for (std::size_t i = 0; i + 1 < n; ++i) {
        std::size_t min_idx = i;
        for (std::size_t j = i + 1; j < n; ++j) if (diag[j] < diag[min_idx]) min_idx = j;
        if (min_idx != i) {
            std::swap(diag[i], diag[min_idx]);
            for (std::size_t row = 0; row < n; ++row) {
                std::swap(q.dense_data[row * n + i], q.dense_data[row * n + min_idx]);
            }
        }
    }
}

} // namespace selfadjoint_impl

export inline SelfAdjointEigenResult eigen_selfadjoint_exact(const Matrix& input) {
    assert(input.ndim() == 2 && input.shape[0] == input.shape[1] && !input.is_sparse);
    const std::size_t n = input.shape[0];
    SelfAdjointEigenResult result{zero_vec(n), identity(n)};
    if (n == 0) return result;
    if (n == 1) { result.values.dense_data[0] = input.dense_data[0]; return result; }

    if (n == 2) {
        const double a00 = input.dense_data[0], a10 = input.dense_data[2], a11 = input.dense_data[3];
        const double shift = (a00 + a11) * 0.5;
        double s00 = a00 - shift, s10 = a10, s11 = a11 - shift;
        const double scale = std::max(std::max(std::abs(s00), std::abs(s10)), std::abs(s11));
        if (scale > 0.0) { s00 /= scale; s10 /= scale; s11 /= scale; }
        const double t0 = 0.5 * std::sqrt((s00 - s11) * (s00 - s11) + 4.0 * s10 * s10);
        const double t1 = 0.5 * (s00 + s11);
        const double r0 = t1 - t0, r1 = t1 + t0;
        result.values.dense_data[0] = r0 * scale + shift;
        result.values.dense_data[1] = r1 * scale + shift;
        if ((r1 - r0) > std::abs(r1) * std::numeric_limits<double>::epsilon()) {
            const double d00 = s00 - r1, d11 = s11 - r1;
            const double a2 = d00 * d00, c2 = d11 * d11, b2 = s10 * s10;
            const bool upper = a2 > c2;
            double v0 = upper ? -s10 : -d11;
            double v1 = upper ? d00 : s10;
            const double inv = 1.0 / std::sqrt((upper ? a2 : c2) + b2);
            v0 *= inv; v1 *= inv;
            result.vectors.dense_data[1] = v0;
            result.vectors.dense_data[3] = v1;
            result.vectors.dense_data[0] = upper ? v1 : -v1;
            result.vectors.dense_data[2] = upper ? -v0 : v0;
        }
        return result;
    }

    double scale = 0.0;
    for (double val : input.dense_data) scale = std::max(scale, std::abs(val));
    bool diagonal = true;
    const double diag_tol = scale > 0.0 ? scale * 1e-15 : 0.0;
    for (std::size_t r = 0; r < n && diagonal; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            if (r != c && std::abs(input.dense_data[r * n + c]) > diag_tol) { diagonal = false; break; }
        }
    }
    if (diagonal) {
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t l, std::size_t r) {
            return input.dense_data[l * n + l] < input.dense_data[r * n + r];
        });
        result.vectors = zero_mat(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            result.values.dense_data[i] = input.dense_data[order[i] * n + order[i]];
            result.vectors.dense_data[order[i] * n + i] = 1.0;
        }
        return result;
    }

    Matrix a = input;
    if (scale == 0.0) scale = 1.0;
    for (double& val : a.dense_data) val /= scale;

    Matrix q = identity(n);
    std::vector<double> tail(n), essential(n), left(n), qleft(n);
    double* ap = a.dense_data.data();
    double* qp = q.dense_data.data();

    for (std::size_t i = 0; i + 1 < n; ++i) {
        const std::size_t m = n - i - 1;
        for (std::size_t r = 0; r < m; ++r) tail[r] = ap[(i + 1 + r) * n + i];
        if (m == 1) {
            ap[(i + 1) * n + i] = ap[i * n + (i + 1)] = tail[0];
            continue;
        }
        double tail_sq_norm = 0.0;
        for (std::size_t r = 1; r < m; ++r) tail_sq_norm += tail[r] * tail[r];
        double beta = 0.0, tau = 0.0;
        essential[0] = 1.0;
        if (tail_sq_norm <= std::numeric_limits<double>::min()) {
            beta = tail[0];
            tau = 0.0;
            for (std::size_t r = 1; r < m; ++r) essential[r] = 0.0;
        } else {
            beta = std::sqrt(tail[0] * tail[0] + tail_sq_norm);
            if (tail[0] >= 0.0) beta = -beta;
            const double inv_denom = 1.0 / (tail[0] - beta);
            for (std::size_t r = 1; r < m; ++r) essential[r] = tail[r] * inv_denom;
            tau = (beta - tail[0]) / beta;
        }

        // O(n^3) Householder similarity update matching Eigen Tridiagonalization.h:369-375
        for (std::size_t r = 0; r < m; ++r) {
            double val = 0.0;
            const double* a_row = ap + (i + 1 + r) * n + (i + 1);
            for (std::size_t c = 0; c < m; ++c) val += a_row[c] * (tau * essential[c]);
            left[r] = val;
        }
        double dot_el = 0.0;
        for (std::size_t k = 0; k < m; ++k) dot_el += left[k] * essential[k];
        const double half_h_dot = -0.5 * tau * dot_el;
        for (std::size_t r = 0; r < m; ++r) left[r] += half_h_dot * essential[r];

        for (std::size_t r = 0; r < m; ++r) {
            double* a_row = ap + (i + 1 + r) * n + (i + 1);
            const double er = essential[r], lr = left[r];
            for (std::size_t c = 0; c < m; ++c) {
                a_row[c] -= er * left[c] + lr * essential[c];
            }
        }
        ap[(i + 1) * n + i] = ap[i * n + (i + 1)] = beta;
        for (std::size_t r = 1; r < m; ++r) ap[(i + 1 + r) * n + i] = ap[i * n + (i + 1 + r)] = 0.0;

        for (std::size_t row = 0; row < n; ++row) {
            double val = 0.0;
            const double* q_row = qp + row * n + (i + 1);
            for (std::size_t c = 0; c < m; ++c) val += q_row[c] * essential[c];
            qleft[row] = val;
        }
        for (std::size_t row = 0; row < n; ++row) {
            double* q_row = qp + row * n + (i + 1);
            const double s = tau * qleft[row];
            for (std::size_t c = 0; c < m; ++c) q_row[c] -= s * essential[c];
        }
    }

    std::vector<double> diag(n), subdiag(n > 0 ? n - 1 : 0);
    for (std::size_t i = 0; i < n; ++i) diag[i] = ap[i * n + i];
    for (std::size_t i = 0; i + 1 < n; ++i) subdiag[i] = ap[(i + 1) * n + i];

    selfadjoint_impl::compute_tridiagonal_eigen(diag, subdiag, q, n);
    for (std::size_t i = 0; i < n; ++i) result.values.dense_data[i] = diag[i] * scale;
    result.vectors = std::move(q);
    return result;
}

} // namespace np

#endif // NP_LINALG_HPP
