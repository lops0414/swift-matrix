#pragma once
#ifndef LIBCMAES_SURROGATESTRATEGY_H
#define LIBCMAES_SURROGATESTRATEGY_H

#include <libcmaes/cmastrategy.hpp>

namespace libcmaes {

export using CSurrFunc = std::function<int(const std::vector<Candidate>&, const dMat&)>;
export using SurrFunc = std::function<int(std::vector<Candidate>&, const dMat&)>;

export template <template <class U, class V> class TStrategy,
    class TCovarianceUpdate = CovarianceUpdate,
    class TGenoPheno = GenoPheno<NoBoundStrategy>>
class SurrogateStrategy : public TStrategy<TCovarianceUpdate, TGenoPheno> {
public:
    SurrogateStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters)
        : TStrategy<TCovarianceUpdate, TGenoPheno>(func, parameters) {}

    SurrogateStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : TStrategy<TCovarianceUpdate, TGenoPheno>(func, parameters, solutions) {}

    int train(const std::vector<Candidate>& candidates, const dMat& covariance) {
        if (_train) return _train(candidates, covariance);
        if (candidates.empty()) return -1;
        _training.clear();
        _alpha.assign(candidates.size(), 0.0);
        for (const Candidate& candidate : candidates) _training.push_back(candidate.get_x_dvec());
        const std::size_t n = candidates.size();
        std::vector<double> kernel(n * n, 0.0);
        std::vector<double> rhs(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            rhs[i] = candidates[i].get_fvalue();
            for (std::size_t j = 0; j < n; ++j) {
                kernel[i * n + j] = rbf(_training[i], _training[j]);
            }
            kernel[i * n + i] += _lambda;
        }
        if (!solve(kernel, rhs, n, _alpha)) return -2;
        return 0;
    }

    int predict(std::vector<Candidate>& candidates, const dMat& covariance) {
        if (_predict) return _predict(candidates, covariance);
        if (_alpha.empty()) return -1;
        for (Candidate& candidate : candidates) {
            const dVec x = candidate.get_x_dvec();
            double value = 0.0;
            for (std::size_t i = 0; i < _training.size(); ++i) {
                value += _alpha[i] * rbf(x, _training[i]);
            }
            candidate.set_fvalue(value);
        }
        return 0;
    }

    void set_gamma(double gamma) { _gamma = gamma; }
    void set_lambda(double lambda) { _lambda = lambda; }
    const std::vector<double>& coefficients() const { return _alpha; }

    double get_train_error() const { return _train_err; }
    double get_test_error() const { return _test_err; }
    void set_auto_nsteps(bool automatic) { _auto_nsteps = automatic; }
    bool get_auto_nsteps() const { return _auto_nsteps; }
    double compute_error(const std::vector<Candidate>& test_set, const dMat& covariance) {
        std::vector<Candidate> predicted = test_set;
        if (predict(predicted, covariance) != 0) return -1.0;
        double error = 0.0;
        for (std::size_t i = 0; i < test_set.size(); ++i) {
            error += std::abs(predicted[i].get_fvalue() - test_set[i].get_fvalue());
        }
        return test_set.empty() ? 0.0 : error / static_cast<double>(test_set.size());
    }
    bool do_train() const { return true; }
    void set_ftrain(const CSurrFunc& function) { _train = function; }
    void set_fpredict(const SurrFunc& function) { _predict = function; }
    void set_l(int l) { _l = l; }
    int get_l() const { return _l; }
    void set_exploit(bool exploit) { _exploit = exploit; }
    bool get_exploit() const { return _exploit; }
    void set_train_error(double error) { _train_err = error; }
    void set_test_error(double error) { _test_err = error; }
    void add_to_training_set(const Candidate& candidate) {
        _tset.push_back(candidate);
        _training.push_back(candidate.get_x_dvec());
        while (static_cast<int>(_tset.size()) > _l) {
            _tset.erase(_tset.begin());
            if (!_training.empty()) _training.erase(_training.begin());
        }
    }
    int get_nsteps() const { return _nsteps; }
    void set_nsteps(int steps) { _nsteps = steps; }
    void set_train_func(CSurrFunc function) { _train = std::move(function); }
    void set_predict_func(SurrFunc function) { _predict = std::move(function); }

protected:
    static bool solve(std::vector<double> matrix, std::vector<double> rhs,
        std::size_t n, std::vector<double>& solution) {
        for (std::size_t column = 0; column < n; ++column) {
            std::size_t pivot = column;
            for (std::size_t row = column + 1; row < n; ++row) {
                if (std::abs(matrix[row * n + column]) > std::abs(matrix[pivot * n + column])) pivot = row;
            }
            if (std::abs(matrix[pivot * n + column]) < 1e-14) return false;
            if (pivot != column) {
                for (std::size_t k = 0; k < n; ++k) std::swap(matrix[column * n + k], matrix[pivot * n + k]);
                std::swap(rhs[column], rhs[pivot]);
            }
            const double diagonal = matrix[column * n + column];
            for (std::size_t row = column + 1; row < n; ++row) {
                const double factor = matrix[row * n + column] / diagonal;
                for (std::size_t k = column; k < n; ++k) matrix[row * n + k] -= factor * matrix[column * n + k];
                rhs[row] -= factor * rhs[column];
            }
        }
        solution.assign(n, 0.0);
        for (std::size_t row = n; row-- > 0;) {
            double value = rhs[row];
            for (std::size_t k = row + 1; k < n; ++k) value -= matrix[row * n + k] * solution[k];
            solution[row] = value / matrix[row * n + row];
        }
        return true;
    }
    double rbf(const dVec& lhs, const dVec& rhs) const {
        double distance = 0.0;
        for (std::size_t i = 0; i < lhs.size(); ++i) {
            const double delta = lhs.dense_data[i] - rhs.dense_data[i];
            distance += delta * delta;
        }
        return std::exp(-_gamma * distance);
    }

    CSurrFunc _train;
    SurrFunc _predict;
    std::vector<dVec> _training;
    std::vector<double> _alpha;
    double _gamma = 1.0;
    double _lambda = 1e-6;
    bool _exploit = true;
    int _l = 200;
    double _train_err = 0.0;
    double _test_err = 0.0;
    int _nsteps = 1;
    bool _auto_nsteps = false;
    std::vector<Candidate> _tset;
    double _smooth_test_err = 0.5;
    double _beta_err = 0.2;
};

} // namespace libcmaes

#endif