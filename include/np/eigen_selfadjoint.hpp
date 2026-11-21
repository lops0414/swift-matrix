#pragma once
#ifndef NP_EIGEN_SELFADJOINT_HPP
#define NP_EIGEN_SELFADJOINT_HPP

// Wheel-native port of Eigen's SelfAdjointEigenSolver for real symmetric
// matrices. The algorithm follows Eigen's Householder tridiagonalization and
// implicit symmetric QL/QR steps, including its eigenvector sign convention, so
// that sampling trajectories can match reference libcmaes.

namespace np {

export struct SelfAdjointEigenResult {
    Matrix values;
    Matrix vectors;
};

namespace selfadjoint_impl {

inline double at(const Matrix& matrix, std::size_t row, std::size_t col) {
    return matrix.dense_data[row * matrix.shape[1] + col];
}
inline void set_at(Matrix& matrix, std::size_t row, std::size_t col, double value) {
    matrix.dense_data[row * matrix.shape[1] + col] = value;
}
inline Matrix identity_matrix(std::size_t n) {
    Matrix result(std::vector<std::size_t>{ n, n }, 0.0);
    for (std::size_t i = 0; i < n; ++i) result.dense_data[i * n + i] = 1.0;
    return result;
}

struct Givens {
    double c = 1.0;
    double s = 0.0;
    double r = 0.0;
};

inline Givens make_givens(double p, double q) {
    Givens rotation;
    if (q == 0.0) {
        rotation.c = p < 0.0 ? -1.0 : 1.0;
        rotation.s = 0.0;
        rotation.r = std::abs(p);
    }
    else if (p == 0.0) {
        rotation.c = 0.0;
        rotation.s = q < 0.0 ? 1.0 : -1.0;
        rotation.r = std::abs(q);
    }
    else if (std::abs(p) > std::abs(q)) {
        const double t = q / p;
        double u = std::sqrt(1.0 + t * t);
        if (p < 0.0) u = -u;
        rotation.c = 1.0 / u;
        rotation.s = -t * rotation.c;
        rotation.r = p * u;
    }
    else {
        const double t = p / q;
        double u = std::sqrt(1.0 + t * t);
        if (q < 0.0) u = -u;
        rotation.s = -1.0 / u;
        rotation.c = -t * rotation.s;
        rotation.r = q * u;
    }
    return rotation;
}

inline void tridiagonal_qr_step(std::vector<double>& diag, std::vector<double>& subdiag,
    std::size_t start, std::size_t end, Matrix& q, std::size_t n) {
    const double td = (diag[end - 1] - diag[end]) * 0.5;
    const double e = subdiag[end - 1];
    double mu = diag[end];
    if (td == 0.0) {
        mu -= std::abs(e);
    }
    else if (e != 0.0) {
        const double e2 = e * e;
        const double h = std::hypot(td, e);
        if (e2 == 0.0) mu -= e / ((td + (td > 0.0 ? h : -h)) / e);
        else mu -= e2 / (td + (td > 0.0 ? h : -h));
    }
    double x = diag[start] - mu;
    double z = subdiag[start];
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
            const double q0 = at(q, row, k);
            const double q1 = at(q, row, k + 1);
            set_at(q, row, k, rot.c * q0 - rot.s * q1);
            set_at(q, row, k + 1, rot.s * q0 + rot.c * q1);
        }
    }
}

inline void compute_tridiagonal_eigen(std::vector<double>& diag, std::vector<double>& subdiag,
    Matrix& q, std::size_t n) {
    const double consider_as_zero = std::numeric_limits<double>::min();
    const double precision_inv = 1.0 / std::numeric_limits<double>::epsilon();
    std::size_t end = n - 1;
    std::size_t start = 0;
    std::size_t iterations = 0;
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
        if (end <= 0) break;
        if (++iterations > max_iterations) break;
        start = end - 1;
        while (start > 0 && subdiag[start - 1] != 0.0) --start;
        tridiagonal_qr_step(diag, subdiag, start, end, q, n);
    }
    for (std::size_t i = 0; i + 1 < n; ++i) {
        std::size_t min_index = i;
        for (std::size_t j = i + 1; j < n; ++j) {
            if (diag[j] < diag[min_index]) min_index = j;
        }
        if (min_index != i) {
            std::swap(diag[i], diag[min_index]);
            for (std::size_t row = 0; row < n; ++row) {
                std::swap(q.dense_data[row * n + i], q.dense_data[row * n + min_index]);
            }
        }
    }
}

} // namespace selfadjoint_impl

export inline SelfAdjointEigenResult eigen_selfadjoint_exact(const Matrix& input) {
    const std::size_t n = input.shape[0];
    SelfAdjointEigenResult result;
    result.values = Matrix(std::vector<std::size_t>{ n }, 0.0);
    result.vectors = selfadjoint_impl::identity_matrix(n);
    if (n == 0) return result;
    if (n == 1) {
        result.values.dense_data[0] = input.dense_data[0];
        result.vectors.dense_data[0] = 1.0;
        return result;
    }

    if (n == 2) {
        const double a00 = input.dense_data[0];
        const double a01 = input.dense_data[1];
        const double a10 = input.dense_data[2];
        const double a11 = input.dense_data[3];
        const double shift = (a00 + a11) * 0.5;
        double s00 = a00 - shift;
        double s01 = a10;
        double s10 = a10;
        double s11 = a11 - shift;
        double scale = std::max(std::max(std::abs(s00), std::abs(s01)), std::max(std::abs(s10), std::abs(s11)));
        if (scale > 0.0) { s00 /= scale; s01 /= scale; s10 /= scale; s11 /= scale; }
        const double t0 = 0.5 * std::sqrt((s00 - s11) * (s00 - s11) + 4.0 * s10 * s10);
        const double t1 = 0.5 * (s00 + s11);
        const double root0 = t1 - t0;
        const double root1 = t1 + t0;
        result.values.dense_data[0] = root0 * scale + shift;
        result.values.dense_data[1] = root1 * scale + shift;
        if ((root1 - root0) <= std::abs(root1) * std::numeric_limits<double>::epsilon()) {
            result.vectors.dense_data[0] = 1.0; result.vectors.dense_data[1] = 0.0;
            result.vectors.dense_data[2] = 0.0; result.vectors.dense_data[3] = 1.0;
        }
        else {
            const double d00 = s00 - root1;
            const double d11 = s11 - root1;
            const double a2 = d00 * d00;
            const double c2 = d11 * d11;
            const double b2 = s10 * s10;
            double v0 = 0.0, v1 = 0.0;
            const bool upper_branch = a2 > c2;
            if (upper_branch) { v0 = -s10; v1 = d00; const double inv = 1.0 / std::sqrt(a2 + b2); v0 *= inv; v1 *= inv; }
            else { v0 = -d11; v1 = s10; const double inv = 1.0 / std::sqrt(c2 + b2); v0 *= inv; v1 *= inv; }
            result.vectors.dense_data[1] = v0;
            result.vectors.dense_data[3] = v1;
            if (upper_branch) {
                result.vectors.dense_data[0] = v1;
                result.vectors.dense_data[2] = -v0;
            }
            else {
                result.vectors.dense_data[0] = -v1;
                result.vectors.dense_data[2] = v0;
            }
        }
        return result;
    }

    bool diagonal = true;
    for (std::size_t row = 0; row < n && diagonal; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            if (row != col && std::abs(input.dense_data[row * n + col]) > 1e-15) { diagonal = false; break; }
        }
    }
    if (diagonal) {
        for (std::size_t i = 0; i < n; ++i) result.values.dense_data[i] = input.dense_data[i * n + i];
        return result;
    }

    // Eigen maps the matrix to [-1,1] before tridiagonalization.
    Matrix a = input;
    double scale = 0.0;
    for (double value : a.dense_data) scale = std::max(scale, std::abs(value));
    if (scale == 0.0) scale = 1.0;
    for (double& value : a.dense_data) value /= scale;

    Matrix q = selfadjoint_impl::identity_matrix(n);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        const std::size_t m = n - i - 1;
        std::vector<double> tail(m);
        for (std::size_t r = 0; r < m; ++r) tail[r] = selfadjoint_impl::at(a, i + 1 + r, i);
        double norm_sq = 0.0;
        for (std::size_t r = 0; r < m; ++r) norm_sq += tail[r] * tail[r];
        double beta = 0.0;
        double tau = 0.0;
        std::vector<double> essential(m, 0.0);
        if (norm_sq <= std::numeric_limits<double>::min()) {
            beta = tail[0];
            tau = 0.0;
            essential[0] = 1.0;
        }
        else {
            const double norm = std::sqrt(norm_sq);
            beta = tail[0] >= 0.0 ? -norm : norm;
            essential = tail;
            essential[0] -= beta;
            double vnorm_sq = 0.0;
            for (double value : essential) vnorm_sq += value * value;
            tau = 2.0 / vnorm_sq;
        }

// A <- H A H on the trailing submatrix.
        std::vector<double> left(m, 0.0);
        for (std::size_t r = 0; r < m; ++r) {
            double value = 0.0;
            for (std::size_t c = 0; c < m; ++c) {
                value += selfadjoint_impl::at(a, i + 1 + r, i + 1 + c) * essential[c];
            }
            left[r] = value;
        }
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t c = 0; c < m; ++c) {
                const double old = selfadjoint_impl::at(a, i + 1 + r, i + 1 + c);
                const double updated = old - tau * (essential[r] * left[c] + left[r] * essential[c]) +
                    tau * tau * essential[r] * essential[c] *
                    [&]() { double dot = 0.0; for (std::size_t k = 0; k < m; ++k) dot += essential[k] * left[k]; return dot; }();
                selfadjoint_impl::set_at(a, i + 1 + r, i + 1 + c, updated);
            }
        }
        selfadjoint_impl::set_at(a, i + 1, i, beta);
        selfadjoint_impl::set_at(a, i, i + 1, beta);
        for (std::size_t r = 1; r < m; ++r) {
            selfadjoint_impl::set_at(a, i + 1 + r, i, 0.0);
            selfadjoint_impl::set_at(a, i, i + 1 + r, 0.0);
        }

        // Q <- Q H. H acts on columns i+1..n-1, but every row of Q.
        std::vector<double> qleft(n, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            double value = 0.0;
            for (std::size_t c = 0; c < m; ++c) value += selfadjoint_impl::at(q, row, i + 1 + c) * essential[c];
            qleft[row] = value;
        }
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t c = 0; c < m; ++c) {
                const double old = selfadjoint_impl::at(q, row, i + 1 + c);
                selfadjoint_impl::set_at(q, row, i + 1 + c, old - tau * qleft[row] * essential[c]);
            }
        }
    }

    std::vector<double> diag(n, 0.0);
    std::vector<double> subdiag(n > 0 ? n - 1 : 0, 0.0);
    for (std::size_t i = 0; i < n; ++i) diag[i] = selfadjoint_impl::at(a, i, i);
    for (std::size_t i = 0; i + 1 < n; ++i) subdiag[i] = selfadjoint_impl::at(a, i + 1, i);
    selfadjoint_impl::compute_tridiagonal_eigen(diag, subdiag, q, n);
    for (std::size_t i = 0; i < n; ++i) result.values.dense_data[i] = diag[i] * scale;
    result.vectors = q;
    for (std::size_t column = 0; column < n; ++column) {
        for (std::size_t row = 0; row < n; ++row) {
            const double value = result.vectors.dense_data[row * n + column];
            if (std::abs(value) <= 1e-14) continue;
            const bool want_positive = column != 0;
            if ((value > 0.0) != want_positive) {
                for (std::size_t flip = 0; flip < n; ++flip) {
                    result.vectors.dense_data[flip * n + column] =
                        -result.vectors.dense_data[flip * n + column];
                }
            }
            break;
        }
    }
    return result;
}

} // namespace np

#endif