#pragma once
#ifndef LIBCMAES_SURROGATES_HPP
#define LIBCMAES_SURROGATES_HPP

// 合并自 contour.h / pli.h / errstats.h / surrogatestrategy.h /
// surrogates/rankingsvm.hpp / surrogates/rsvm_surr_strategy.hpp

#include <libcmaes/strategy.hpp>

namespace libcmaes {

// ---------- fcross / contour ----------

export class fcross {
public:
    fcross() = default;
    fcross(double fvalue, int nevals, const dVec& x) : _fvalue(fvalue), _nevals(nevals), _x(x) {}

    double _fvalue = 0.0;
    int _nevals = 0;
    dVec _x;
};

export class contour {
public:
    contour() = default;
    void add_point(double x, double y) { _points.emplace_back(x, y); }
    void add_point(std::vector<std::pair<double, double>>::iterator position, double x, double y) {
        _points.insert(position, std::pair<double, double>(x, y));
    }

    std::ostream& print(std::ostream& out) const {
        out << "contour points: [";
        for (std::size_t i = 0; i < _points.size(); ++i) {
            out << "[" << _points[i].first << "," << _points[i].second << "]";
            if (i + 1 != _points.size()) out << ",";
        }
        out << "]";
        return out;
    }

    const std::vector<std::pair<double, double>>& points() const { return _points; }

private:
    std::vector<std::pair<double, double>> _points;
};

export inline std::ostream& operator<<(std::ostream& out, const contour& value) { return value.print(out); }

// ---------- pli (Profile Likelihood) ----------

export class pli {
public:
    pli() = default;

    pli(int k, int samplesize, int dim, const dVec& xm, double fvalue, double fup, double delta)
        : _k(k), _samplesize(samplesize),
          _fvaluem(static_cast<std::size_t>(2 * samplesize + 1), 0.0),
          _xm(std::vector<std::size_t>{ static_cast<std::size_t>(2 * samplesize + 1), static_cast<std::size_t>(dim) }, 0.0),
          _err(static_cast<std::size_t>(2 * samplesize + 1), 0),
          _fup(fup), _delta(delta) {
        _fvaluem[static_cast<std::size_t>(samplesize)] = fvalue;
        for (int col = 0; col < dim; ++col) {
            _xm.dense_data[static_cast<std::size_t>(samplesize) * static_cast<std::size_t>(dim) + static_cast<std::size_t>(col)] = xm[col];
        }
        _err[static_cast<std::size_t>(samplesize)] = 1;
    }

    std::pair<double, double> getMinMax(double fvalue, int& minindex, int& maxindex) const {
        double min_distance = std::numeric_limits<double>::infinity();
        double max_distance = std::numeric_limits<double>::infinity();
        minindex = 0;
        maxindex = 0;
        for (int i = 0; i < _samplesize; ++i) {
            const double d = std::abs(_fvaluem[static_cast<std::size_t>(i)] - fvalue);
            if (d < min_distance) { min_distance = d; minindex = i; }
        }
        for (int i = 0; i < _samplesize; ++i) {
            const std::size_t idx = static_cast<std::size_t>(_samplesize + 1 + i);
            const double d = std::abs(_fvaluem[idx] - fvalue);
            if (d < max_distance) { max_distance = d; maxindex = i; }
        }
        double lower = _xm.dense_data[static_cast<std::size_t>(minindex) * _xm.shape[1] + static_cast<std::size_t>(_k)];
        double upper = _xm.dense_data[static_cast<std::size_t>(_samplesize + 1 + maxindex) * _xm.shape[1] + static_cast<std::size_t>(_k)];
        if (lower > upper) std::swap(lower, upper);
        return { lower, upper };
    }

    void setErrMinMax() {
        int minindex = 0, maxindex = 0;
        _minmax = getMinMax(_fvaluem[static_cast<std::size_t>(_samplesize)] + _fup, minindex, maxindex);
    }

    std::pair<double, double> minmax() const { return _minmax; }

    std::ostream& print(std::ostream& out) const {
        out << "profile likelihood dimension " << _k << ": [";
        for (std::size_t i = 0; i < _fvaluem.size(); ++i) {
            out << _fvaluem[i];
            if (i + 1 != _fvaluem.size()) out << ",";
        }
        out << "]";
        return out;
    }

    int _k = 0;
    int _samplesize = 0;
    std::vector<double> _fvaluem;
    dMat _xm;
    std::pair<double, double> _minmax{ 0.0, 0.0 };
    std::vector<int> _err;
    double _fup = 0.1;
    double _delta = 0.1;
};

export inline std::ostream& operator<<(std::ostream& out, const pli& value) { return value.print(out); }

// ---------- errstats ----------

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class errstats {
public:
    static pli profile_likelihood(FitFunc& func,
        const CMAParameters<TGenoPheno>& parameters,
        CMASolutions& solutions,
        int k,
        bool = false,
        int samplesize = 10,
        double fup = 0.1,
        double delta = 0.1,
        int = 10000) {
        const int dimension = parameters._dim;
        const Candidate best = solutions.best_candidate();
        dVec center = best.get_x_dvec();
        pli result(k, samplesize, dimension, center, best.get_fvalue(), fup, delta);
        const double step = std::max(std::abs(center[k]) * 0.1, 1e-3);
        for (int i = 1; i <= samplesize; ++i) {
            for (int direction : { -1, 1 }) {
                dVec point = center;
                point.dense_data[static_cast<std::size_t>(k)] += direction * step * static_cast<double>(i);
                const double value = func(point.dense_data.data(), dimension);
                const std::size_t index = static_cast<std::size_t>(direction < 0 ? samplesize - i : samplesize + i);
                result._fvaluem[index] = value;
                for (int col = 0; col < dimension; ++col) {
                    result._xm.dense_data[index * static_cast<std::size_t>(dimension) + static_cast<std::size_t>(col)] =
                        point.dense_data[static_cast<std::size_t>(col)];
                }
                result._err[index] = 1;
            }
        }
        result.setErrMinMax();
        return result;
    }

    static CMASolutions optimize_vpk(FitFunc& func,
        const CMAParameters<TGenoPheno>& parameters,
        const CMASolutions& start,
        const std::vector<int>& k,
        const std::vector<double>& values,
        const dVec& x,
        bool verbose = false,
        bool fresh = false) {
        CMASolutions result = start;
        dVec working = x;
        for (std::size_t i = 0; i < k.size() && i < values.size(); ++i) {
            result = optimize_pk(func, parameters, result, k[i], values[i], working, verbose, fresh);
        }
        return result;
    }

    static contour contour_points(FitFunc& func, int px, int py, int npoints,
        double fup, const CMAParameters<TGenoPheno>& parameters,
        CMASolutions& solutions, double delta = 0.1, int maxiters = 10000) {
        contour result;
        pli x_profile = profile_likelihood(func, parameters, solutions, px, false, 10, fup, delta, maxiters);
        pli y_profile = profile_likelihood(func, parameters, solutions, py, false, 10, fup, delta, maxiters);
        const auto x_bounds = x_profile._minmax;
        const auto y_bounds = y_profile._minmax;
        const double center_x = 0.5 * (x_bounds.first + x_bounds.second);
        const double center_y = 0.5 * (y_bounds.first + y_bounds.second);
        const double radius_x = 0.5 * (x_bounds.second - x_bounds.first);
        const double radius_y = 0.5 * (y_bounds.second - y_bounds.first);
        const int count = std::max(npoints, 4);
        for (int i = 0; i < count; ++i) {
            const double angle = 2.0 * std::numbers::pi_v<double> * static_cast<double>(i) / static_cast<double>(count);
            result.add_point(center_x + radius_x * std::cos(angle), center_y + radius_y * std::sin(angle));
        }
        return result;
    }

    static CMASolutions optimize_pk(FitFunc& func,
        const CMAParameters<TGenoPheno>& parameters,
        const CMASolutions& start,
        int k,
        double value,
        dVec& x,
        bool = false,
        bool = false,
        int maxiters = 10000) {
        CMAParameters<TGenoPheno> local = parameters;
        local.set_max_iter(maxiters);
        FitFunc fixed = [&func, k, value](const double* point, const int& dimension) {
            dVec adjusted(std::vector<std::size_t>{ static_cast<std::size_t>(dimension) }, 0.0);
            for (int i = 0; i < dimension; ++i) adjusted.dense_data[static_cast<std::size_t>(i)] = point[i];
            if (k >= 0 && k < dimension) adjusted.dense_data[static_cast<std::size_t>(k)] = value;
            return func(adjusted.dense_data.data(), dimension);
        };
        CMASolutions sol = cmaes<TGenoPheno>(fixed, local, nullptr, nullptr, start, nullptr);
        x = sol.best_candidate().get_x_dvec();
        return sol;
    }
};

// ---------- SurrogateStrategy ----------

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
        std::vector<double> kernel(n * n, 0.0), rhs(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            rhs[i] = candidates[i].get_fvalue();
            for (std::size_t j = 0; j < n; ++j) kernel[i * n + j] = rbf(_training[i], _training[j]);
            kernel[i * n + i] += _lambda;
        }
        return solve(kernel, rhs, n, _alpha) ? 0 : -2;
    }

    int predict(std::vector<Candidate>& candidates, const dMat& covariance) {
        if (_predict) return _predict(candidates, covariance);
        if (_alpha.empty()) return -1;
        const std::size_t m = std::min(_training.size(), _alpha.size());
        for (Candidate& candidate : candidates) {
            const dVec x = candidate.get_x_dvec();
            double value = 0.0;
            for (std::size_t i = 0; i < m; ++i) value += _alpha[i] * rbf(x, _training[i]);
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
        for (std::size_t col = 0; col < n; ++col) {
            std::size_t pivot = col;
            for (std::size_t row = col + 1; row < n; ++row) {
                if (std::abs(matrix[row * n + col]) > std::abs(matrix[pivot * n + col])) pivot = row;
            }
            const double piv_abs = std::abs(matrix[pivot * n + col]);
            if (!(piv_abs >= 1e-14)) return false;
            if (pivot != col) {
                for (std::size_t k = 0; k < n; ++k) std::swap(matrix[col * n + k], matrix[pivot * n + k]);
                std::swap(rhs[col], rhs[pivot]);
            }
            const double diagonal = matrix[col * n + col];
            for (std::size_t row = col + 1; row < n; ++row) {
                const double factor = matrix[row * n + col] / diagonal;
                for (std::size_t k = col; k < n; ++k) matrix[row * n + k] -= factor * matrix[col * n + k];
                rhs[row] -= factor * rhs[col];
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

// ---------- RankingSVM & Kernels ----------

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
                    const double delta = x.dense_data[row * x.shape[1] + static_cast<std::size_t>(i)] -
                                         x.dense_data[row * x.shape[1] + static_cast<std::size_t>(j)];
                    squared += delta * delta;
                }
                average_distance += std::sqrt(squared);
            }
        }
        const double pairs = 0.5 * static_cast<double>(samples) * (samples - 1.0);
        average_distance = pairs > 0.0 ? average_distance / pairs : 1.0;
        const double sigma = _sigma_a * std::pow(average_distance, _sigma_pow);
        _gamma = (sigma > 0.0) ? 1.0 / (2.0 * sigma * sigma) : 1.0;
    }

    double _gamma = 1.0;
    double _sigma_a = 1.0;
    double _sigma_pow = 1.0;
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
        const int n_alpha = std::min(training - 1, static_cast<int>(_alpha.size()));
        for (int i = 0; i < tests; ++i) {
            std::vector<double> kernel_values(static_cast<std::size_t>(training), 0.0);
            for (int j = 0; j < training; ++j) {
                kernel_values[static_cast<std::size_t>(j)] = _kernel.K(column(x_test, i), column(x_train, j));
            }
            double value = 0.0;
            for (int j = 0; j < n_alpha; ++j) {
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
            double new_alpha = std::max(std::min(old_alpha + sum_alphas[static_cast<std::size_t>(index)],
                _C[static_cast<std::size_t>(index)]), 0.0);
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
                const bool reversed =
                    (reference_fit.dense_data[i] > reference_fit.dense_data[j] && fit.dense_data[i] < fit.dense_data[j]) ||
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
        for (std::size_t row = 0; row < matrix.shape[0]; ++row) {
            result.dense_data[row] = at(matrix, row, static_cast<std::size_t>(col));
        }
        return result;
    }
};

// ---------- RSVMSurrogateStrategy ----------

inline void to_mat_vec(std::vector<Candidate>& candidates, dMat& x, dVec& fvalues, bool training) {
    if (training) {
        std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& lhs, const Candidate& rhs) { return lhs.get_fvalue() > rhs.get_fvalue(); });
    }
    if (candidates.empty()) return;
    const std::size_t dimension = candidates.front().get_x_dvec().size();
    x = dMat(std::vector<std::size_t>{ dimension, candidates.size() }, 0.0);
    fvalues = dVec(std::vector<std::size_t>{ candidates.size() }, 0.0);
    for (std::size_t col = 0; col < candidates.size(); ++col) {
        const dVec point = candidates[col].get_x_dvec();
        for (std::size_t row = 0; row < dimension; ++row) x.dense_data[row * candidates.size() + col] = point.dense_data[row];
        fvalues.dense_data[col] = candidates[col].get_fvalue();
    }
}

export template <template <class U, class V> class TStrategy,
    class TCovarianceUpdate = CovarianceUpdate,
    class TGenoPheno = GenoPheno<NoBoundStrategy>>
class RSVMSurrogateStrategy : public SurrogateStrategy<TStrategy, TCovarianceUpdate, TGenoPheno> {
public:
    RSVMSurrogateStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters)
        : RSVMSurrogateStrategy(func, parameters, CMASolutions(parameters)) {}

    RSVMSurrogateStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : SurrogateStrategy<TStrategy, TCovarianceUpdate, TGenoPheno>(func, parameters, solutions) {
        this->_l = static_cast<int>(std::floor(30.0 * std::sqrt(static_cast<double>(parameters._dim))));
        _prelambda = 50 * parameters._lambda;
        _lambdaprime = std::max(1, static_cast<int>(std::floor(parameters._lambda / 3.0)));
        const uint32_t seed = static_cast<uint32_t>(parameters._seed == 0 ? 1 : parameters._seed);
        _gen0.seed(seed);
        _gen1.seed(seed + 1);
        _norm_sel0 = std::normal_distribution<double>(0.0, _theta_sel0 * _theta_sel0);
        _norm_sel1 = std::normal_distribution<double>(0.0, _theta_sel1 * _theta_sel1);
        this->set_train_func([this](const std::vector<Candidate>& candidates, const dMat& covariance) {
            if (candidates.empty()) return 0;
            std::vector<Candidate> ordered = candidates;
            dMat x;
            dVec fvalues;
            to_mat_vec(ordered, x, fvalues, true);
            const dVec mean = this->get_solutions().xmean();
            _rsvm = RankingSVM<RBFKernel>();
            _rsvm._encode = true;
            _rsvm.train(x, _rsvm_iter, covariance, mean);
            return 0;
        });
        this->set_predict_func([this](std::vector<Candidate>& candidates, const dMat& covariance) {
            if (candidates.empty()) return 0;
            const std::size_t dimension = candidates.front().get_x_dvec().size();
            dMat x_test(std::vector<std::size_t>{ dimension, candidates.size() }, 0.0);
            for (std::size_t col = 0; col < candidates.size(); ++col) {
                const dVec point = candidates[col].get_x_dvec();
                for (std::size_t row = 0; row < dimension; ++row) x_test.dense_data[row * candidates.size() + col] = point.dense_data[row];
            }
            std::vector<Candidate> training = this->_tset;
            dMat x_train;
            dVec fvalues;
            to_mat_vec(training, x_train, fvalues, true);
            dVec fit;
            const dVec mean = this->get_solutions().xmean();
            _rsvm.predict(fit, x_test, x_train, covariance, mean);
            if (fit.size() != 0) {
                for (std::size_t i = 0; i < candidates.size(); ++i) candidates[i].set_fvalue(fit.dense_data[i]);
            }
            return 0;
        });
    }

    ~RSVMSurrogateStrategy() = default;

    bool do_train() const {
        return (this->_niter == 0 || this->_niter % this->_nsteps == 0) &&
            static_cast<int>(this->_tset.size()) >= this->_l;
    }

    dMat ask() {
        if (this->_exploit && static_cast<int>(this->_tset.size()) >= this->_l) {
            const int lambda = this->_parameters._lambda;
            this->_parameters._lambda = static_cast<int>(_prelambda);
            dMat population = TStrategy<TCovarianceUpdate, TGenoPheno>::ask();
            this->_parameters._lambda = lambda;
            return population;
        }
        return TStrategy<TCovarianceUpdate, TGenoPheno>::ask();
    }

    void eval(const dMat& candidates, const dMat& phenocandidates) {
        if (this->_exploit && static_cast<int>(this->_tset.size()) >= this->_l) {
            pre_selection_eval(candidates);
        }
        else {
            TStrategy<TCovarianceUpdate, TGenoPheno>::eval(candidates, phenocandidates);
            for (int i = 0; i < static_cast<int>(this->_solutions.size()); ++i) {
                this->add_to_training_set(this->_solutions._candidates.at(static_cast<std::size_t>(i)));
            }
        }
    }

    void pre_selection_eval(const dMat& candidates) {
        auto& solutions = this->_solutions;
        solutions._candidates.clear();
        for (int col = 0; col < cols(candidates); ++col) {
            solutions._candidates.push_back(Candidate(0.0, column(candidates, col)));
        }
        this->predict(solutions._candidates, solutions._csqinv);
        solutions.sort_candidates();

        std::vector<Candidate> selected;
        std::unordered_set<int> used;
        selected.push_back(solutions._candidates.at(0));
        selected.at(0).set_rank(0);
        used.insert(0);
        while (static_cast<int>(selected.size()) < this->_parameters._lambda) {
            const int rank = static_cast<int>(std::floor(_prelambda * std::fabs(_norm_sel0(_gen0))));
            if (rank < static_cast<int>(solutions._candidates.size()) && used.find(rank) == used.end()) {
                used.insert(rank);
                solutions._candidates.at(static_cast<std::size_t>(rank)).set_rank(rank);
                selected.push_back(solutions._candidates.at(static_cast<std::size_t>(rank)));
            }
        }
        std::sort(selected.begin(), selected.end(),
            [](const Candidate& lhs, const Candidate& rhs) { return lhs.get_fvalue() < rhs.get_fvalue(); });

        selected.at(0).set_fvalue(this->_func(
            this->_parameters.get_gp().pheno(selected.at(0).get_x_dvec()).dense_data.data(),
            selected.at(0).get_x_size()));
        this->update_fevals(1);
        std::vector<Candidate> test_set;
        test_set.push_back(selected.at(0));
        this->add_to_training_set(selected.at(0));

        int count = 1;
        used.clear();
        used.insert(0);
        while (count < _lambdaprime) {
            const int rank = static_cast<int>(std::floor(this->_parameters._lambda * std::fabs(_norm_sel1(_gen1))));
            if (rank < static_cast<int>(selected.size()) && used.find(rank) == used.end()) {
                used.insert(rank);
                Candidate& candidate = selected.at(static_cast<std::size_t>(rank));
                candidate.set_fvalue(this->_func(
                    this->_parameters.get_gp().pheno(candidate.get_x_dvec()).dense_data.data(),
                    candidate.get_x_size()));
                test_set.push_back(candidate);
                this->add_to_training_set(candidate);
                this->update_fevals(1);
                ++count;
            }
        }
        for (std::size_t i = 1; i < selected.size(); ++i) {
            if (used.find(static_cast<int>(i)) == used.end()) {
                selected.at(i).set_fvalue(std::numeric_limits<double>::max());
            }
        }
        std::sort(selected.begin(), selected.end(), [](const Candidate& lhs, const Candidate& rhs) {
            if (lhs.get_fvalue() < rhs.get_fvalue()) return true;
            if (lhs.get_fvalue() == rhs.get_fvalue()) return lhs.get_rank() < rhs.get_rank();
            return false;
        });
        this->set_test_error(this->compute_error(test_set, solutions._csqinv));
        solutions._candidates = selected;
    }

    void tell() {
        if (!this->_exploit || static_cast<int>(this->_tset.size()) < this->_l) {
            this->_solutions.sort_candidates();
        }
        this->_solutions.update_best_candidates();
        TCovarianceUpdate::update(this->_parameters, this->_esolver, this->_solutions);
        if (!this->_parameters.is_sep() && !this->_parameters.is_vd()) {
            this->_solutions.update_eigenv(this->_esolver.eigenvalues(), this->_esolver.eigenvectors());
        }
        else {
            this->_solutions.update_eigenv(this->_solutions._sepcov,
                constant_mat(this->_parameters._dim, this->_parameters._dim, 1.0));
        }
        if (do_train()) this->train(this->_tset, this->_solutions._csqinv);
    }

    int optimize() {
        return TStrategy<TCovarianceUpdate, TGenoPheno>::optimize(
            [this](const dMat& c, const dMat& p) { this->eval(c, p); },
            [this]() { return this->ask(); },
            [this]() { this->tell(); });
    }

    RankingSVM<RBFKernel> _rsvm;
    int _rsvm_iter = 1000000;

private:
    double _prelambda = 0.0;
    int _lambdaprime = 1;
    double _theta_sel0 = 0.4;
    double _theta_sel1 = 0.8;
    std::mt19937 _gen0;
    std::mt19937 _gen1;
    std::normal_distribution<double> _norm_sel0{ 0.0, 1.0 };
    std::normal_distribution<double> _norm_sel1{ 0.0, 1.0 };
};

} // namespace libcmaes

#endif // LIBCMAES_SURROGATES_HPP
