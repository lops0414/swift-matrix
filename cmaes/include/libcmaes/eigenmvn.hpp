#pragma once
#ifndef LIBCMAES_EIGENMVN_HPP
#define LIBCMAES_EIGENMVN_HPP

#include <libcmaes/eo_matrix.hpp>

#endif

namespace libcmaes {

// Multivariate normal sampler, ported from libcmaes' EigenMultivariateNormal.
// The eigendecomposition path uses np::symmetric_eigen (Jacobi).
export class EigenMultivariateNormal {
public:
    explicit EigenMultivariateNormal(const bool& use_cholesky = false,
        const uint64_t& seed = std::mt19937::default_seed)
        : _use_cholesky(use_cholesky) { shared_rng().seed(static_cast<uint32_t>(seed)); }

    EigenMultivariateNormal(const dVec& mean, const dMat& covar,
        const bool& use_cholesky = false,
        const uint64_t& seed = std::mt19937::default_seed)
        : _use_cholesky(use_cholesky) {
        shared_rng().seed(static_cast<uint32_t>(seed));
        setMean(mean);
        setCovar(covar);
    }

    void setMean(const dVec& mean) { _mean = mean; }

    void set_covar(const dMat& covar) { setCovar(covar); }
    void set_transform(const dMat& transform) { _transform = transform; }

    void setCovar(const dMat& covar) {
        dMat covariance = covar;
        if (covariance.ndim() < 2 || covariance.shape[1] == 1) {
            // Separable CMA-ES stores a diagonal vector (or an n x 1 column).
            covariance = diag_mat(covariance.ndim() < 2 ? covariance : column(covariance, 0));
        }
        _covar = covariance;
        if (_use_cholesky) {
            if (!cholesky_lower(covariance, _transform)) {
                throw std::runtime_error("Failed computing the Cholesky decomposition. Use solver instead");
            }
        }
        else {
            _eigenSolver = np::eigen_selfadjoint_exact(covariance);
            _transform = _eigenSolver.vectors;
            const int n = static_cast<int>(_eigenSolver.values.size());
            for (int col = 0; col < n; ++col) {
                const double scale = std::sqrt(std::max(0.0, _eigenSolver.values.dense_data[col]));
                for (int row = 0; row < n; ++row) {
                    mat_at(_transform, row, col) *= scale;
                }
            }
        }
    }

    dMat samples(int nn, double factor) {
        ++sample_call_count();
        const int dimension = rows(_mean);
        const dMat standard = standard_normal(dimension, nn);
        dMat result = matmul(_transform, standard);
        for (int col = 0; col < nn; ++col) {
            for (int row = 0; row < dimension; ++row) {
                mat_at(result, row, col) = mat_at(result, row, col) * factor + _mean.dense_data[row];
            }
        }
        return result;
    }

    dMat samples_ind(int nn, double factor) {
        const int dimension = rows(_mean);
        if (_transform.ndim() == 2 && _transform.shape[1] == static_cast<std::size_t>(dimension)) {
            return samples(nn, factor);
        }
        dMat result = standard_normal(dimension, nn);
        for (int col = 0; col < nn; ++col) {
            for (int row = 0; row < dimension; ++row) {
                const double scale = _transform.shape.empty() ? 1.0 : _transform.dense_data[row];
                mat_at(result, row, col) = mat_at(result, row, col) * factor * scale + _mean.dense_data[row];
            }
        }
        return result;
    }

    dMat samples_ind(int nn) {
        dMat result = standard_normal(rows(_mean), nn);
        return result;
    }

unsigned int peek_rng() const {
        std::mt19937 copy = shared_rng();
        return copy();
    }

    static unsigned int peek_shared_rng() {
        std::mt19937 copy = shared_rng();
        return copy();
    }

    dMat inverse_sqrt() const {
        const auto eigen = np::eigen_selfadjoint_exact(_covar);
        const int n = static_cast<int>(eigen.values.size());
        dMat result(std::vector<std::size_t>{ static_cast<std::size_t>(n), static_cast<std::size_t>(n) }, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double value = 0.0;
                for (int k = 0; k < n; ++k) {
                    const double scale = 1.0 / std::sqrt(std::max(1e-15, eigen.values.dense_data[k]));
                    value += eigen.vectors.dense_data[i * n + k] * scale * eigen.vectors.dense_data[j * n + k];
                }
                result.dense_data[i * n + j] = value;
            }
        }
        return result;
    }
    dMat sqrt_operator() const { return np::sqrt_symmetric(_covar); }

    const dVec& eigenvalues() const { return _eigenSolver.values; }
    const dMat& eigenvectors() const { return _eigenSolver.vectors; }
    const dVec& mean() const { return _mean; }

    const dMat& transform() const { return _transform; }
    const dMat& covar() const { return _covar; }

    dMat standard_normal(int dimension, int count) {
        dMat result = zero_mat(dimension, count);
        for (int col = 0; col < count; ++col) {
            for (int row = 0; row < dimension; ++row) {
                mat_at(result, row, col) = next_normal();
            }
        }
        return result;
    }

public:
    np::SelfAdjointEigenResult _eigenSolver;

private:
    static bool cholesky_lower(const dMat& matrix, dMat& lower) {
        const int n = rows(matrix);
        lower = zero_mat(n, n);
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col <= row; ++col) {
                double sum = mat_at(matrix, row, col);
                for (int k = 0; k < col; ++k) sum -= mat_at(lower, row, k) * mat_at(lower, col, k);
                if (row == col) {
                    if (sum <= 0.0) return false;
                    mat_at(lower, row, col) = std::sqrt(sum);
                }
                else {
                    mat_at(lower, row, col) = sum / mat_at(lower, col, col);
                }
            }
        }
        return true;
    }

    dVec _mean;
    dMat _covar;
    dMat _transform;
    bool _use_cholesky = false;
    static std::mt19937& shared_rng() {
        static std::mt19937 engine;
        return engine;
    }
    static double next_normal() {
        ++normal_call_count();
        if (normal_cache_flag()) {
            normal_cache_flag() = false;
            return normal_cache_value();
        }
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        double u1 = uniform(shared_rng());
        while (u1 <= 0.0) u1 = uniform(shared_rng());
        const double u2 = uniform(shared_rng());
        const double radius = std::sqrt(-2.0 * std::log(u1));
        constexpr double two_pi = 6.283185307179586476925286766559;
        const double theta = two_pi * u2;
        normal_cache_value() = radius * std::sin(theta);
        normal_cache_flag() = true;
        return radius * std::cos(theta);
    }

    public:
    static void seed_shared_rng(uint64_t seed) { shared_rng().seed(static_cast<uint32_t>(seed)); }
    static double next_normal_public() { return next_normal(); }
    static int& sample_call_count() { static int value = 0; return value; }
    static int& normal_call_count() { static int value = 0; return value; }

    static bool& normal_cache_flag() { static bool value = false; return value; }
    static double& normal_cache_value() { static double value = 0.0; return value; }
};

} // namespace libcmaes


