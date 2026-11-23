#pragma once
#ifndef LIBCMAES_RANKINGSVM_HPP
#define LIBCMAES_RANKINGSVM_HPP

// Wheel-native 1:1 port of reference/cma-es surrogates/rankingsvm.hpp.
// No libsvm/SVM dependency: the ranking objective is optimized with the same
// coordinate-descent updates as the reference implementation.
#include <libcmaes/eo_matrix.hpp>


namespace libcmaes {

export class SVMKernel {
public:
    SVMKernel() = default;
    virtual ~SVMKernel() = default;
    double K(const dVec&, const dVec&) { return 0.0; }
    void init(const dMat&) {}
};

export class LinearKernel : public SVMKernel {
public:
    double K(const dVec& x1, const dVec& x2) {
        double sum = 0.0;
        for (std::size_t i = 0; i < x1.size(); ++i) sum += x1.dense_data[i] * x2.dense_data[i];
        return sum;
    }
};

export template <int d, int c = 1>
class PolyKernel : public SVMKernel {
public:
    double K(const dVec& x1, const dVec& x2) {
        double dot = 0.0;
        for (std::size_t i = 0; i < x1.size(); ++i) dot += x1.dense_data[i] * x2.dense_data[i];
        return std::pow(dot + static_cast<double>(c), static_cast<double>(d));
    }
};

export class RBFKernel : public SVMKernel {
public:
    double K(const dVec& x1, const dVec& x2) {
        double squared = 0.0;
        for (std::size_t i = 0; i < x1.size(); ++i) {
            const double delta = x1.dense_data[i] - x2.dense_data[i];
            squared += delta * delta;
        }
        return std::exp(-_gamma * squared);
    }

    void init(const dMat& x) {
        const int samples = static_cast<int>(x.shape.size() > 1 ? x.shape[1] : 0);
        double average_distance = 0.0;
        for (int i = 0; i < samples; ++i) {
            for (int j = i + 1; j < samples; ++j) {
                double squared = 0.0;
                for (std::size_t row = 0; row < x.shape[0]; ++row) {
                    const double delta = column(x, row, i) - column(x, row, j);
                    squared += delta * delta;
                }
                average_distance += std::sqrt(squared);
            }
        }
        const double pairs = 0.5 * static_cast<double>(samples) * (samples - 1.0);
        average_distance = pairs > 0.0 ? average_distance / pairs : 1.0;
        const double sigma = _sigma_a * std::pow(average_distance, _sigma_pow);
        _gamma = 1.0 / (2.0 * sigma * sigma);
    }

    double _gamma = 1.0;
    double _sigma_a = 1.0;
    double _sigma_pow = 1.0;

private:
    static double column(const dMat& matrix, std::size_t row, int col) {
        return matrix.dense_data[row * matrix.shape[1] + static_cast<std::size_t>(col)];
    }
};

export template <class TKernel = RBFKernel>
class RankingSVM {
public:
    RankingSVM() : _udist(0.0, 1.0) {}

    void train(dMat& x, const int& niter, const dMat& covariance_inverse, const dVec& mean) {
        const int samples = static_cast<int>(x.shape[1]);
        const int nalphas = samples - 1;
        if (nalphas <= 0) return;
        _C = dVec(std::vector<std::size_t>{ static_cast<std::size_t>(nalphas) }, _Cval);
        for (int i = 0; i < nalphas; ++i) {
            _C[static_cast<std::size_t>(nalphas - 1 - i)] = _Cval * std::pow(static_cast<double>(nalphas - i), 2.0);
        }
        _dKij = dMat(std::vector<std::size_t>{ static_cast<std::size_t>(nalphas), static_cast<std::size_t>(nalphas) }, 0.0);
        _alpha = dVec(std::vector<std::size_t>{ static_cast<std::size_t>(nalphas) }, 0.0);
        if (_encode) encode(x, covariance_inverse, mean);
        compute_training_kernel(x);
        optimize(x, niter);
    }

    void predict(dVec& fit, dMat& x_test, dMat& x_train,
        const dMat& covariance_inverse, const dVec& mean) {
        if (_alpha.size() == 0) return;
        const int tests = static_cast<int>(x_test.shape[1]);
        const int training = static_cast<int>(x_train.shape[1]);
        fit = dVec(std::vector<std::size_t>{ static_cast<std::size_t>(tests) }, 0.0);
        if (_encode) {
            encode(x_train, covariance_inverse, mean);
            encode(x_test, covariance_inverse, mean);
        }
        for (int i = 0; i < tests; ++i) {
            std::vector<double> kernel_values(static_cast<std::size_t>(training), 0.0);
            for (int j = 0; j < training; ++j) kernel_values[static_cast<std::size_t>(j)] = _kernel.K(column(x_test, i), column(x_train, j));
            double value = 0.0;
            for (int j = 0; j < training - 1; ++j) {
                value += _alpha[static_cast<std::size_t>(j)] *
                    (kernel_values[static_cast<std::size_t>(j)] - kernel_values[static_cast<std::size_t>(j + 1)]);
            }
            fit.dense_data[static_cast<std::size_t>(i)] = value;
        }
    }

    void encode(dMat& x, const dMat& covariance_inverse, const dVec& mean) {
        for (std::size_t col = 0; col < x.shape[1]; ++col) {
            for (std::size_t row = 0; row < x.shape[0]; ++row) {
                x.dense_data[row * x.shape[1] + col] -= mean.dense_data[row];
            }
        }
        if (covariance_inverse.shape.size() > 1 && covariance_inverse.shape[1] > 1) {
            dMat transformed(std::vector<std::size_t>{ covariance_inverse.shape[0], x.shape[1] }, 0.0);
            for (std::size_t row = 0; row < covariance_inverse.shape[0]; ++row) {
                for (std::size_t col = 0; col < x.shape[1]; ++col) {
                    double value = 0.0;
                    for (std::size_t inner = 0; inner < covariance_inverse.shape[1]; ++inner) {
                        value += at(covariance_inverse, row, inner) * at(x, inner, col);
                    }
                    transformed.dense_data[row * x.shape[1] + col] = value;
                }
            }
            x = std::move(transformed);
        }
        else if (!covariance_inverse.dense_data.empty()) {
            for (std::size_t col = 0; col < x.shape[1]; ++col) {
                for (std::size_t row = 0; row < x.shape[0]; ++row) {
                    x.dense_data[row * x.shape[1] + col] *= covariance_inverse.dense_data[row];
                }
            }
        }
    }

    void compute_training_kernel(dMat& x) {
        const int samples = static_cast<int>(x.shape[1]);
        _kernel.init(x);
        _K = dMat(std::vector<std::size_t>{ static_cast<std::size_t>(samples), static_cast<std::size_t>(samples) }, 0.0);
        for (int i = 0; i < samples; ++i) {
            for (int j = i; j < samples; ++j) {
                const double value = _kernel.K(column(x, i), column(x, j));
                _K.dense_data[static_cast<std::size_t>(i) * samples + static_cast<std::size_t>(j)] = value;
                _K.dense_data[static_cast<std::size_t>(j) * samples + static_cast<std::size_t>(i)] = value;
            }
        }
    }

    void optimize(const dMat&, const int& niter) {
        const int n = static_cast<int>(_dKij.shape[0]);
        std::vector<double> sum_alphas(static_cast<std::size_t>(n), 0.0);
        std::vector<double> div_dKij(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double value = at(_K, static_cast<std::size_t>(i), static_cast<std::size_t>(j)) -
                    at(_K, static_cast<std::size_t>(i), static_cast<std::size_t>(j + 1)) -
                    at(_K, static_cast<std::size_t>(i + 1), static_cast<std::size_t>(j)) +
                    at(_K, static_cast<std::size_t>(i + 1), static_cast<std::size_t>(j + 1));
                _dKij.dense_data[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] = value;
            }
            _alpha[static_cast<std::size_t>(i)] = _C[static_cast<std::size_t>(i)] * (0.95 + 0.05 * _udist(_rng));
        }
        for (int i = 0; i < n; ++i) {
            double sum_alpha = 0.0;
            for (int j = 0; j < n; ++j) {
                sum_alpha += _alpha[static_cast<std::size_t>(j)] * at(_dKij, static_cast<std::size_t>(i), static_cast<std::size_t>(j));
                div_dKij[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] =
                    at(_dKij, static_cast<std::size_t>(i), static_cast<std::size_t>(j)) /
                    at(_dKij, static_cast<std::size_t>(j), static_cast<std::size_t>(j));
            }
            sum_alphas[static_cast<std::size_t>(i)] =
                (_epsilon - sum_alpha) / at(_dKij, static_cast<std::size_t>(i), static_cast<std::size_t>(i));
        }
        for (int iteration = 0; iteration < niter; ++iteration) {
            const int index = iteration % n;
            const double old_alpha = _alpha[static_cast<std::size_t>(index)];
            double new_alpha = old_alpha + sum_alphas[static_cast<std::size_t>(index)];
            new_alpha = std::max(std::min(new_alpha, _C[static_cast<std::size_t>(index)]), 0.0);
            const double delta = new_alpha - old_alpha;
            const double dL = delta * at(_dKij, static_cast<std::size_t>(index), static_cast<std::size_t>(index)) *
                (sum_alphas[static_cast<std::size_t>(index)] - 0.5 * delta + _epsilon);
            if (dL > 0.0) {
                for (int j = 0; j < n; ++j) {
                    sum_alphas[static_cast<std::size_t>(j)] -=
                        delta * div_dKij[static_cast<std::size_t>(index) * n + static_cast<std::size_t>(j)];
                }
                _alpha[static_cast<std::size_t>(index)] = new_alpha;
            }
        }
    }

    double error(dMat& x_test, dMat& x_train, const dVec& reference_fit,
        const dMat& covariance_inverse, const dVec& mean) {
        dVec fit;
        predict(fit, x_test, x_train, covariance_inverse, mean);
        if (fit.size() == 0) return 1.0;
        double errors = 0.0;
        for (std::size_t i = 0; i < reference_fit.size(); ++i) {
            for (std::size_t j = 0; j < reference_fit.size(); ++j) {
                if (i == j) continue;
                const bool reversed = (reference_fit.dense_data[i] > reference_fit.dense_data[j] && fit.dense_data[i] < fit.dense_data[j]) ||
                    (reference_fit.dense_data[i] < reference_fit.dense_data[j] && fit.dense_data[i] > fit.dense_data[j]);
                if (reversed) errors += 1.0;
            }
        }
        const double total = static_cast<double>(reference_fit.size() * reference_fit.size() - reference_fit.size());
        return total > 0.0 ? errors / total : 0.0;
    }

public:
    bool _encode = false;
    dMat _K;
    dVec _alpha;
    dMat _dKij;
    dVec _C;
    double _Cval = 1e6;
    double _epsilon = 1.0;
    TKernel _kernel;
    std::mt19937 _rng;
    std::uniform_real_distribution<> _udist;

private:
    static double at(const dMat& matrix, std::size_t row, std::size_t col) {
        return matrix.dense_data[row * matrix.shape[1] + col];
    }
    static dVec column(const dMat& matrix, int col) {
        dVec result(std::vector<std::size_t>{ matrix.shape[0] }, 0.0);
        for (std::size_t row = 0; row < matrix.shape[0]; ++row) result.dense_data[row] = at(matrix, row, static_cast<std::size_t>(col));
        return result;
    }
};

} // namespace libcmaes

#endif