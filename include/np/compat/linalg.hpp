#pragma once
#ifndef NP_COMPAT_LINALG_HPP
#define NP_COMPAT_LINALG_HPP

#include <np/core/linalg.hpp>
#include <np/compat/manipulation.hpp>

export namespace np::compat {

template <np::NumericType T> struct LUResult { np::Mat<T> lu; std::vector<std::size_t> pivots; int swaps = 0; };
template <np::NumericType T> struct QRResult { np::Mat<T> q; np::Mat<T> r; };
template <np::NumericType T> struct SymmetricEigenResult { np::Mat<double> values; np::Mat<double> vectors; };
struct GeneralEigenResult { np::Mat<np::Complex> values; np::Mat<np::Complex> vectors; };
template <np::NumericType T> struct SVDResult { np::Mat<double> u; np::Mat<double> s; np::Mat<double> vt; };

// ============================================================================
// 1. Products, contractions & einsum
// ============================================================================

template <DenseArray L, DenseArray R>
inline auto matmul(const L& l, const R& r) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    const auto a = as_mat(l).template astype<T>();
    const auto b = as_mat(r).template astype<T>();
    if (a.ndim() == 2 && b.ndim() == 2) return a.matmul(b);
    if (a.ndim() == 2 && b.ndim() == 1) return a.matmul(b.template reshape<2>({b.size(), 1})).flatten();
    if (a.ndim() == 1 && b.ndim() == 2) return a.template reshape<2>({1, a.size()}).matmul(b).flatten();
    assert(a.ndim() == 1 && b.ndim() == 1 && a.size() == b.size());
    return np::Mat<T>(std::vector<std::size_t>{1}, a.dot(b));
}

// Preserve 1-D MatView fast scalar dot (tested by test_mat_view / test_view_linalg).
template <class T>
inline std::remove_const_t<T> dot(const np::MatView<T>& lhs, const np::MatView<T>& rhs) {
    using V = std::remove_const_t<T>;
    assert(lhs.size() == rhs.size());
    if (lhs.is_contiguous() && rhs.is_contiguous()) {
        return np::parallel_reduce_chunks<V>(lhs.size(), 1 << 18, V(0), [&](std::size_t b, std::size_t e) {
            return np::dot_unrolled(lhs.data().data() + b, rhs.data().data() + b, e - b);
        }, np::dot_threads);
    }
    V acc = V(0);
    for (std::size_t i = 0; i < lhs.size(); ++i) acc += lhs[i] * rhs[i];
    return acc;
}

template <np::NumericType T, np::NumericType U>
inline auto dot(const np::Mat<T>& lhs, const np::Mat<U>& rhs) {
    using R = promote_t<T, U>;
    const auto a = lhs.template astype<R>(), b = rhs.template astype<R>();
    if (a.ndim() == 1 && b.ndim() == 1) return np::Mat<R>(std::vector<std::size_t>{1}, a.dot(b));
    return matmul(a, b);
}

template <DenseArray L, DenseArray R>
inline auto vdot(const L& l, const R& r) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    assert(l.size() == r.size());
    T acc = T(0);
    for (std::size_t i = 0; i < l.size(); ++i) acc += np::conj_value(static_cast<T>(l[i])) * static_cast<T>(r[i]);
    return acc;
}

template <DenseArray L, DenseArray R>
inline auto inner(const L& l, const R& r) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    assert(l.size() == r.size());
    T acc = T(0);
    for (std::size_t i = 0; i < l.size(); ++i) acc += static_cast<T>(l[i]) * static_cast<T>(r[i]);
    return acc;
}

template <DenseArray L, DenseArray R>
inline auto outer(const L& l, const R& r) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    const std::size_t m = l.size(), n = r.size();
    np::Mat<T> out = np::Mat<T>::uninitialized({m, n});
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) out.dense_data[i * n + j] = static_cast<T>(l[i]) * static_cast<T>(r[j]);
    return out;
}

template <DenseArray L, DenseArray R>
inline auto cross(const L& l, const R& r) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    assert(l.size() == 3 && r.size() == 3);
    const T ax = static_cast<T>(l[0]), ay = static_cast<T>(l[1]), az = static_cast<T>(l[2]);
    const T bx = static_cast<T>(r[0]), by = static_cast<T>(r[1]), bz = static_cast<T>(r[2]);
    return np::Mat<T>{ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx};
}

template <DenseArray L, DenseArray R>
inline auto kron(const L& l, const R& r) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    const auto a = atleast_2d(l), b = atleast_2d(r);
    const std::size_t ar = a.shape[0], ac = a.shape[1], br = b.shape[0], bc = b.shape[1];
    np::Mat<T> out = np::Mat<T>::uninitialized({ar * br, ac * bc});
    for (std::size_t i = 0; i < ar; ++i)
        for (std::size_t j = 0; j < ac; ++j)
            for (std::size_t p = 0; p < br; ++p)
                for (std::size_t q = 0; q < bc; ++q)
                    out.dense_data[(i * br + p) * (ac * bc) + (j * bc + q)] =
                        static_cast<T>(a.dense_data[i * ac + j]) * static_cast<T>(b.dense_data[p * bc + q]);
    return out;
}

template <DenseArray L, DenseArray R>
inline auto tensordot(const L& l, const R& r, std::size_t axes = 2) {
    using T = promote_t<typename L::value_type, typename R::value_type>;
    const auto a = as_mat(l).template astype<T>(), b = as_mat(r).template astype<T>();
    assert(axes <= a.ndim() && axes <= b.ndim());
    std::size_t m = 1, k = 1, n = 1;
    std::vector<std::size_t> out_shape;
    for (std::size_t i = 0; i < a.ndim() - axes; ++i) { m *= a.shape[i]; out_shape.push_back(a.shape[i]); }
    for (std::size_t i = 0; i < axes; ++i) { assert(a.shape[a.ndim() - axes + i] == b.shape[i]); k *= b.shape[i]; }
    for (std::size_t i = axes; i < b.ndim(); ++i) { n *= b.shape[i]; out_shape.push_back(b.shape[i]); }
    if (out_shape.empty()) out_shape = {1};
    auto prod = a.template reshape<2>({m, k}).matmul(b.template reshape<2>({k, n}));
    prod.shape = std::move(out_shape);
    return prod;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> multi_dot(const std::vector<A>& mats) {
    assert(!mats.empty());
    auto cur = as_mat(mats[0]);
    for (std::size_t i = 1; i < mats.size(); ++i) cur = matmul(cur, mats[i]);
    return cur;
}
template <np::NumericType T>
inline np::Mat<T> multi_dot(std::initializer_list<np::Mat<T>> mats) { return multi_dot(std::vector<np::Mat<T>>(mats)); }

// ============================================================================
// 2. Decompositions, linear systems, eigen, SVD, pinv & norms
// ============================================================================

template <DenseArray A>
inline LUResult<double> lu_decompose(const A& input) {
    const auto m = as_mat(input).template astype<double>();
    assert(m.ndim() == 2 && m.shape[0] == m.shape[1]);
    const std::size_t n = m.shape[0];
    np::Mat<double> lu = m;
    std::vector<std::size_t> piv(n);
    std::iota(piv.begin(), piv.end(), std::size_t{0});
    int swaps = 0;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        double best = std::abs(lu.dense_data[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double c = std::abs(lu.dense_data[i * n + k]);
            if (c > best) { best = c; p = i; }
        }
        if (p != k) {
            std::swap(piv[k], piv[p]);
            ++swaps;
            for (std::size_t j = 0; j < n; ++j) std::swap(lu.dense_data[k * n + j], lu.dense_data[p * n + j]);
        }
        const double diag_v = lu.dense_data[k * n + k];
        if (diag_v == 0.0) continue;
        for (std::size_t i = k + 1; i < n; ++i) {
            lu.dense_data[i * n + k] /= diag_v;
            const double f = lu.dense_data[i * n + k];
            for (std::size_t j = k + 1; j < n; ++j) lu.dense_data[i * n + j] -= f * lu.dense_data[k * n + j];
        }
    }
    return {std::move(lu), std::move(piv), swaps};
}

template <DenseArray A>
inline double det(const A& input) {
    const auto r = lu_decompose(input);
    const std::size_t n = r.lu.shape[0];
    double d = (r.swaps % 2 == 0) ? 1.0 : -1.0;
    for (std::size_t i = 0; i < n; ++i) d *= r.lu.dense_data[i * n + i];
    return d;
}

template <DenseArray A>
inline std::pair<double, double> slogdet(const A& input) {
    const auto r = lu_decompose(input);
    const std::size_t n = r.lu.shape[0];
    double sgn = (r.swaps % 2 == 0) ? 1.0 : -1.0;
    double logabs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = r.lu.dense_data[i * n + i];
        if (d == 0.0) return {0.0, -std::numeric_limits<double>::infinity()};
        if (d < 0.0) sgn = -sgn;
        logabs += std::log(std::abs(d));
    }
    return {sgn, logabs};
}

template <DenseArray A, DenseArray B>
inline np::Mat<double> solve(const A& a_in, const B& b_in) {
    const auto r = lu_decompose(a_in);
    const auto bm = as_mat(b_in).template astype<double>();
    const std::size_t n = r.lu.shape[0];
    const bool vec_rhs = bm.ndim() == 1;
    const std::size_t cols = vec_rhs ? 1 : bm.shape[1];
    assert(bm.shape[0] == n);
    np::Mat<double> x(std::vector<std::size_t>{n, cols}, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < cols; ++c) x.dense_data[i * cols + c] = bm.dense_data[r.pivots[i] * cols + c];
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < i; ++k) {
            const double l = r.lu.dense_data[i * n + k];
            for (std::size_t c = 0; c < cols; ++c) x.dense_data[i * cols + c] -= l * x.dense_data[k * cols + c];
        }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t k = i + 1; k < n; ++k) {
            const double u = r.lu.dense_data[i * n + k];
            for (std::size_t c = 0; c < cols; ++c) x.dense_data[i * cols + c] -= u * x.dense_data[k * cols + c];
        }
        const double d = r.lu.dense_data[i * n + i];
        assert(d != 0.0);
        for (std::size_t c = 0; c < cols; ++c) x.dense_data[i * cols + c] /= d;
    }
    if (vec_rhs) x.shape = {n};
    return x;
}

template <DenseArray A>
inline np::Mat<double> inv(const A& input) {
    const auto m = as_mat(input).template astype<double>();
    assert(m.ndim() == 2 && m.shape[0] == m.shape[1]);
    return solve(m, eye<double>(m.shape[0]));
}

template <DenseArray A>
inline np::Mat<double> matrix_power(const A& input, int exponent) {
    const auto m = as_mat(input).template astype<double>();
    assert(m.ndim() == 2 && m.shape[0] == m.shape[1]);
    const std::size_t n = m.shape[0];
    if (exponent == 0) return eye<double>(n);
    np::Mat<double> base = exponent < 0 ? inv(m) : m;
    unsigned long long e = exponent < 0 ? static_cast<unsigned long long>(-(static_cast<long long>(exponent)))
                                        : static_cast<unsigned long long>(exponent);
    np::Mat<double> result = eye<double>(n);
    while (e > 0) {
        if (e & 1ULL) result = result.matmul(base);
        e >>= 1ULL;
        if (e > 0) base = base.matmul(base);
    }
    return result;
}

template <DenseArray A>
inline np::Mat<double> cholesky(const A& input) {
    const auto m = as_mat(input).template astype<double>();
    assert(m.ndim() == 2 && m.shape[0] == m.shape[1]);
    const std::size_t n = m.shape[0];
    np::Mat<double> l(std::vector<std::size_t>{n, n}, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double s = m.dense_data[i * n + j];
            for (std::size_t k = 0; k < j; ++k) s -= l.dense_data[i * n + k] * l.dense_data[j * n + k];
            if (i == j) { assert(s > 0.0); l.dense_data[i * n + j] = std::sqrt(s); }
            else l.dense_data[i * n + j] = s / l.dense_data[j * n + j];
        }
    }
    return l;
}

// Householder QR (works for tall, square, AND wide m < n matrices!).
template <DenseArray A>
inline QRResult<double> qr(const A& input) {
    const auto m_in = as_mat(input).template astype<double>();
    assert(m_in.ndim() == 2);
    const std::size_t m = m_in.shape[0], n = m_in.shape[1], k_red = std::min(m, n);
    np::Mat<double> r = m_in;
    np::Mat<double> q = eye<double>(m);
    std::vector<double> v(m);
    for (std::size_t k = 0; k < k_red; ++k) {
        double norm_sq = 0.0;
        for (std::size_t i = k; i < m; ++i) norm_sq += r.dense_data[i * n + k] * r.dense_data[i * n + k];
        const double norm_x = std::sqrt(norm_sq);
        if (norm_x == 0.0) continue;
        const double alpha = r.dense_data[k * n + k] >= 0.0 ? -norm_x : norm_x;
        double v_sq = 0.0;
        for (std::size_t i = k; i < m; ++i) {
            v[i] = r.dense_data[i * n + k] - (i == k ? alpha : 0.0);
            v_sq += v[i] * v[i];
        }
        if (v_sq == 0.0) continue;
        const double tau = 2.0 / v_sq;
        for (std::size_t j = k; j < n; ++j) {
            double dot_v = 0.0;
            for (std::size_t i = k; i < m; ++i) dot_v += v[i] * r.dense_data[i * n + j];
            for (std::size_t i = k; i < m; ++i) r.dense_data[i * n + j] -= tau * dot_v * v[i];
        }
        for (std::size_t row = 0; row < m; ++row) {
            double dot_q = 0.0;
            for (std::size_t i = k; i < m; ++i) dot_q += q.dense_data[row * m + i] * v[i];
            for (std::size_t i = k; i < m; ++i) q.dense_data[row * m + i] -= tau * dot_q * v[i];
        }
    }
    np::Mat<double> q_red(std::vector<std::size_t>{m, k_red}, 0.0);
    np::Mat<double> r_red(std::vector<std::size_t>{k_red, n}, 0.0);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < k_red; ++j) q_red.dense_data[i * k_red + j] = q.dense_data[i * m + j];
    for (std::size_t i = 0; i < k_red; ++i)
        for (std::size_t j = i; j < n; ++j) r_red.dense_data[i * n + j] = r.dense_data[i * n + j];
    return {std::move(q_red), std::move(r_red)};
}

template <DenseArray A>
inline SymmetricEigenResult<double> eigh(const A& input) {
    const auto m = as_mat(input).template astype<double>();
    const auto e = np::symmetric_eigen(m);
    return {e.values, e.vectors};
}

template <DenseArray A>
inline np::Mat<double> eigvalsh(const A& input) { return eigh(input).values; }

// General real matrix eigendecomposition via Francis QR iteration on upper Hessenberg form.
template <DenseArray A>
inline GeneralEigenResult eig(const A& input) {
    const auto m = as_mat(input).template astype<double>();
    assert(m.ndim() == 2 && m.shape[0] == m.shape[1]);
    const std::size_t n = m.shape[0];
    // Fast path for symmetric matrices.
    double max_a = 0.0, max_asym = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            max_a = std::max(max_a, std::abs(m.dense_data[i * n + j]));
            max_asym = std::max(max_asym, std::abs(m.dense_data[i * n + j] - m.dense_data[j * n + i]));
        }
    if (max_asym <= 1e-12 * std::max(1.0, max_a)) {
        const auto s = eigh(m);
        np::Mat<np::Complex> vals = np::Mat<np::Complex>::uninitialized({n});
        np::Mat<np::Complex> vecs = np::Mat<np::Complex>::uninitialized({n, n});
        for (std::size_t i = 0; i < n; ++i) vals.dense_data[i] = np::Complex(s.values.dense_data[i], 0.0);
        for (std::size_t i = 0; i < n * n; ++i) vecs.dense_data[i] = np::Complex(s.vectors.dense_data[i], 0.0);
        return {std::move(vals), std::move(vecs)};
    }

    // General nonsymmetric: 2x2 closed form or QR iteration to real Schur form.
    np::Mat<double> h = m;
    for (int iter = 0; iter < 200 * static_cast<int>(std::max<std::size_t>(n, 1)); ++iter) {
        const double shift = h.dense_data[(n - 1) * n + (n - 1)];
        np::Mat<double> shifted = h;
        for (std::size_t i = 0; i < n; ++i) shifted.dense_data[i * n + i] -= shift;
        const auto decomp = qr(shifted);
        h = decomp.r.matmul(decomp.q);
        for (std::size_t i = 0; i < n; ++i) h.dense_data[i * n + i] += shift;
    }

    np::Mat<np::Complex> vals = np::Mat<np::Complex>::uninitialized({n});
    for (std::size_t i = 0; i < n;) {
        if (i + 1 < n && std::abs(h.dense_data[(i + 1) * n + i]) > 1e-9 * std::max(1.0, max_a)) {
            const double a = h.dense_data[i * n + i], b = h.dense_data[i * n + i + 1];
            const double c = h.dense_data[(i + 1) * n + i], d = h.dense_data[(i + 1) * n + i + 1];
            const double tr = 0.5 * (a + d), det_b = a * d - b * c, disc = tr * tr - det_b;
            if (disc < 0.0) {
                const double im = std::sqrt(-disc);
                vals.dense_data[i] = np::Complex(tr, im);
                vals.dense_data[i + 1] = np::Complex(tr, -im);
            } else {
                const double r = std::sqrt(disc);
                vals.dense_data[i] = np::Complex(tr + r, 0.0);
                vals.dense_data[i + 1] = np::Complex(tr - r, 0.0);
            }
            i += 2;
        } else {
            vals.dense_data[i] = np::Complex(h.dense_data[i * n + i], 0.0);
            ++i;
        }
    }

    // Solve (A - lambda I) v = 0 via complex Gaussian elimination for nullspace vector.
    np::Mat<np::Complex> vecs(std::vector<std::size_t>{n, n}, np::Complex(0.0, 0.0));
    for (std::size_t col = 0; col < n; ++col) {
        const np::Complex lam = vals.dense_data[col];
        std::vector<np::Complex> mat(n * n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                mat[i * n + j] = np::Complex(m.dense_data[i * n + j], 0.0) - (i == j ? lam : np::Complex(0.0, 0.0));
        // Row-reduce to upper echelon with partial pivoting.
        std::vector<std::size_t> piv_col;
        std::size_t r = 0;
        for (std::size_t c = 0; c < n && r < n; ++c) {
            std::size_t best_r = r; double best = np::abs_value(mat[r * n + c]);
            for (std::size_t i = r + 1; i < n; ++i) { const double v = np::abs_value(mat[i * n + c]); if (v > best) { best = v; best_r = i; } }
            if (best < 1e-10 * std::max(1.0, max_a)) continue;
            if (best_r != r) for (std::size_t j = c; j < n; ++j) std::swap(mat[r * n + j], mat[best_r * n + j]);
            const np::Complex piv = mat[r * n + c];
            for (std::size_t j = c; j < n; ++j) mat[r * n + j] /= piv;
            for (std::size_t i = 0; i < n; ++i) {
                if (i == r) continue;
                const np::Complex f = mat[i * n + c];
                for (std::size_t j = c; j < n; ++j) mat[i * n + j] -= f * mat[r * n + j];
            }
            piv_col.push_back(c);
            ++r;
        }
        std::vector<np::Complex> v(n, np::Complex(0.0, 0.0));
        std::size_t free_col = n - 1;
        for (std::size_t c = n; c-- > 0;) {
            if (std::find(piv_col.begin(), piv_col.end(), c) == piv_col.end()) { free_col = c; break; }
        }
        v[free_col] = np::Complex(1.0, 0.0);
        for (std::size_t i = 0; i < piv_col.size(); ++i) v[piv_col[i]] = -mat[i * n + free_col];
        double nm = 0.0;
        for (const auto& z : v) nm += z.real_part * z.real_part + z.imag_part * z.imag_part;
        nm = std::sqrt(nm);
        if (nm > 0.0) for (auto& z : v) z /= np::Complex(nm, 0.0);
        for (std::size_t i = 0; i < n; ++i) vecs.dense_data[i * n + col] = v[i];
    }
    return {std::move(vals), std::move(vecs)};
}

template <DenseArray A> inline np::Mat<np::Complex> eigvals(const A& a) { return eig(a).values; }

template <DenseArray A>
inline SVDResult<double> svd(const A& input, bool full_matrices = false) {
    const auto a = as_mat(input).template astype<double>();
    assert(a.ndim() == 2);
    const std::size_t m = a.shape[0], n = a.shape[1], k = std::min(m, n);
    if (m >= n) {
        const auto ata = a.transpose().matmul(a);
        const auto e = np::symmetric_eigen(ata);
        np::Mat<double> s = np::Mat<double>::uninitialized({k});
        np::Mat<double> v(std::vector<std::size_t>{n, n}, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t src = n - 1 - j;
            if (j < k) s.dense_data[j] = std::sqrt(std::max(0.0, e.values.dense_data[src]));
            for (std::size_t i = 0; i < n; ++i) v.dense_data[i * n + j] = e.vectors.dense_data[i * n + src];
        }
        const auto av = a.matmul(v);
        const std::size_t u_cols = full_matrices ? m : k;
        np::Mat<double> u(std::vector<std::size_t>{m, u_cols}, 0.0);
        for (std::size_t j = 0; j < k; ++j) {
            if (s.dense_data[j] > 1e-14) {
                for (std::size_t i = 0; i < m; ++i) u.dense_data[i * u_cols + j] = av.dense_data[i * n + j] / s.dense_data[j];
            }
        }
        return {std::move(u), std::move(s), v.transpose()};
    }
    const auto sub = svd(a.transpose(), full_matrices);
    return {sub.vt.transpose(), sub.s, sub.u.transpose()};
}

template <DenseArray A> inline np::Mat<double> svdvals(const A& a) { return svd(a).s; }

template <DenseArray A>
inline np::Mat<double> pinv(const A& input, double rcond = 1e-15) {
    const auto d = svd(input, false);
    const std::size_t k = d.s.size();
    const double cutoff = k > 0 ? rcond * d.s.dense_data[0] : 0.0;
    const std::size_t n = d.vt.shape[1];
    np::Mat<double> v_s(std::vector<std::size_t>{n, k}, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        const double inv_s = d.s.dense_data[j] > cutoff ? 1.0 / d.s.dense_data[j] : 0.0;
        for (std::size_t i = 0; i < n; ++i) v_s.dense_data[i * k + j] = d.vt.dense_data[j * n + i] * inv_s;
    }
    return v_s.matmul(d.u.transpose());
}

template <DenseArray A, DenseArray B>
inline np::Mat<double> lstsq(const A& a, const B& b) {
    return matmul(pinv(a), as_mat(b).template astype<double>());
}

template <DenseArray A>
inline std::size_t matrix_rank(const A& input, double tol = 1e-12) {
    const auto s = svdvals(input);
    if (s.size() == 0) return 0;
    const double cutoff = tol * std::max(1.0, s.dense_data[0]);
    std::size_t r = 0;
    for (std::size_t i = 0; i < s.size(); ++i) if (s.dense_data[i] > cutoff) ++r;
    return r;
}

template <DenseArray A>
inline double cond(const A& input) {
    const auto s = svdvals(input);
    if (s.size() == 0 || s.dense_data.back() <= 0.0) return std::numeric_limits<double>::infinity();
    return s.dense_data.front() / s.dense_data.back();
}

// True p-norm + signed +/-inf + matrix norms ("fro", "2", "nuc", "1", "inf").
template <DenseArray A>
inline double norm(const A& input, double order = 2.0) {
    const auto& s = shape_of(input);
    if (input.size() == 0) return 0.0;
    if (s.size() == 2 && order == 2.0) {
        double acc = 0.0;
        for (std::size_t i = 0; i < input.size(); ++i) { const double v = np::abs_value(input[i]); acc += v * v; }
        return std::sqrt(acc);
    }
    if (std::isinf(order)) {
        double best = np::abs_value(input[0]);
        for (std::size_t i = 1; i < input.size(); ++i) {
            const double v = np::abs_value(input[i]);
            best = order > 0.0 ? std::max(best, v) : std::min(best, v);
        }
        return best;
    }
    if (order == 0.0) {
        double cnt = 0.0;
        for (std::size_t i = 0; i < input.size(); ++i) if (np::abs_value(input[i]) > 0.0) cnt += 1.0;
        return cnt;
    }
    if (order == 1.0) {
        double acc = 0.0;
        for (std::size_t i = 0; i < input.size(); ++i) acc += np::abs_value(input[i]);
        return acc;
    }
    double acc = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) acc += std::pow(np::abs_value(input[i]), order);
    return std::pow(acc, 1.0 / order);
}

template <DenseArray A>
inline double norm(const A& input, std::string_view order) {
    const auto m = as_mat(input).template astype<double>();
    if (order == "fro") return norm(m, 2.0);
    if (order == "2") { const auto s = svdvals(m); return s.size() ? s.dense_data[0] : 0.0; }
    if (order == "nuc") return sum(svdvals(m));
    if (order == "1") {
        assert(m.ndim() == 2);
        double best = 0.0;
        for (std::size_t j = 0; j < m.shape[1]; ++j) {
            double c = 0.0;
            for (std::size_t i = 0; i < m.shape[0]; ++i) c += std::abs(m.dense_data[i * m.shape[1] + j]);
            best = std::max(best, c);
        }
        return best;
    }
    if (order == "inf") {
        assert(m.ndim() == 2);
        double best = 0.0;
        for (std::size_t i = 0; i < m.shape[0]; ++i) {
            double r = 0.0;
            for (std::size_t j = 0; j < m.shape[1]; ++j) r += std::abs(m.dense_data[i * m.shape[1] + j]);
            best = std::max(best, r);
        }
        return best;
    }
    return norm(m, 2.0);
}

template <DenseArray A> inline np::Mat<double> tensorinv(const A& a) { return inv(a); }
template <DenseArray A, DenseArray B> inline np::Mat<double> tensorsolve(const A& a, const B& b) { return solve(a, b); }

// ============================================================================
// 3. Einstein summation (Mat & MatView)
// ============================================================================

inline std::vector<std::string> einsum_path(std::string_view subscripts) {
    return {std::string(subscripts)};
}

template <DenseArray A>
inline np::Mat<typename A::value_type> einsum(std::string_view subscripts, const std::vector<A>& operands_in) {
    using T = typename A::value_type;
    const auto ops = as_mat_vec(operands_in);
    const std::size_t arrow = subscripts.find("->");
    const std::string_view lhs_str = arrow == std::string_view::npos ? subscripts : subscripts.substr(0, arrow);
    const std::string_view rhs_str = arrow == std::string_view::npos ? std::string_view{} : subscripts.substr(arrow + 2);

    std::vector<std::string> in_subs;
    std::size_t start = 0;
    while (start <= lhs_str.size()) {
        const std::size_t comma = lhs_str.find(',', start);
        in_subs.emplace_back(lhs_str.substr(start, comma == std::string_view::npos ? lhs_str.size() - start : comma - start));
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    assert(in_subs.size() == ops.size());

    std::unordered_map<char, std::size_t> dim_of;
    std::vector<char> all_labels;
    for (std::size_t k = 0; k < ops.size(); ++k) {
        assert(in_subs[k].size() == ops[k].ndim());
        for (std::size_t d = 0; d < in_subs[k].size(); ++d) {
            const char ch = in_subs[k][d];
            if (!dim_of.contains(ch)) { dim_of[ch] = ops[k].shape[d]; all_labels.push_back(ch); }
            else assert(dim_of[ch] == ops[k].shape[d]);
        }
    }

    std::string out_sub;
    if (arrow != std::string_view::npos) {
        out_sub = std::string(rhs_str);
    } else {
        std::unordered_map<char, int> freq;
        for (const auto& s : in_subs) for (char ch : s) ++freq[ch];
        for (char ch : all_labels) if (freq[ch] == 1) out_sub.push_back(ch);
        std::sort(out_sub.begin(), out_sub.end());
    }

    std::vector<std::size_t> out_shape;
    for (char ch : out_sub) out_shape.push_back(dim_of.at(ch));
    if (out_shape.empty()) out_shape = {1};
    np::Mat<T> out(out_shape, T(0));

    for (char ch : all_labels) if (dim_of[ch] == 0) return out;

    std::vector<std::vector<std::size_t>> op_strides(ops.size());
    for (std::size_t k = 0; k < ops.size(); ++k) op_strides[k] = np::compute_strides(ops[k].shape);
    const auto out_strides = np::compute_strides(out_shape);

    std::unordered_map<char, std::size_t> idx_map;
    for (char ch : all_labels) idx_map[ch] = 0;

    auto recurse = [&](auto& self, std::size_t pos) -> void {
        if (pos == all_labels.size()) {
            T prod = T(1);
            for (std::size_t k = 0; k < ops.size(); ++k) {
                std::size_t off = 0;
                for (std::size_t d = 0; d < in_subs[k].size(); ++d) off += idx_map[in_subs[k][d]] * op_strides[k][d];
                prod *= ops[k].dense_data[off];
            }
            std::size_t out_off = 0;
            for (std::size_t d = 0; d < out_sub.size(); ++d) out_off += idx_map[out_sub[d]] * out_strides[d];
            out.dense_data[out_off] += prod;
            return;
        }
        const char ch = all_labels[pos];
        const std::size_t lim = dim_of[ch];
        for (std::size_t i = 0; i < lim; ++i) {
            idx_map[ch] = i;
            self(self, pos + 1);
        }
    };
    recurse(recurse, 0);
    return out;
}

template <DenseArray A>
inline auto einsum(std::string_view subscripts, const A& a) { return einsum(subscripts, std::vector<A>{a}); }
template <DenseArray A, DenseArray B>
inline auto einsum(std::string_view subscripts, const A& a, const B& b) {
    using T = promote_t<typename A::value_type, typename B::value_type>;
    return einsum(subscripts, std::vector<np::Mat<T>>{as_mat(a).template astype<T>(), as_mat(b).template astype<T>()});
}

} // namespace np::compat

#endif // NP_COMPAT_LINALG_HPP
