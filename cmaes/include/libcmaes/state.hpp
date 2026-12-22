#pragma once
#ifndef LIBCMAES_STATE_HPP
#define LIBCMAES_STATE_HPP

// 合并自 parameters.hpp / cmaparameters.hpp / eigenmvn.hpp / cmasolutions.hpp / cmastopcriteria.hpp
// 与 reference/cma-es 保持逐位对齐（浮点公式与操作顺序完全一致）。

#include <libcmaes/types.hpp>

namespace libcmaes {

// ---------- Parameters ----------

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class Parameters {
public:
    Parameters() = default;

    Parameters(const int& dim, const double* x0, const int& lambda = -1,
        const uint64_t& seed = 0, const TGenoPheno& gp = TGenoPheno())
        : _dim(dim), _lambda(lambda), _seed(seed), _gp(gp) {
        if (_lambda == -1 || _lambda < 2) _lambda = 4 + static_cast<int>(std::floor(3.0 * std::log(static_cast<double>(_dim))));
        if (_seed == 0) {
            _seed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now().time_since_epoch()).count());
        }
        set_x0(x0);
    }

    ~Parameters() = default;

    void set_x0(const double& x0) { _x0min = constant_vec(_dim, x0); _x0max = _x0min; }
    void set_x0(const double* x0) {
        _x0min = zero_vec(_dim);
        _x0max = zero_vec(_dim);
        for (int i = 0; i < _dim; ++i) {
            _x0min.dense_data[static_cast<std::size_t>(i)] = x0[i];
            _x0max.dense_data[static_cast<std::size_t>(i)] = x0[i];
        }
    }
    void set_x0(const dVec& x0) { _x0min = x0; _x0max = x0; }
    void set_x0(const double& x0min, const double& x0max) {
        _x0min = constant_vec(_dim, x0min);
        _x0max = constant_vec(_dim, x0max);
    }
    void set_x0(const double* x0min, const double* x0max) {
        _x0min = zero_vec(_dim);
        _x0max = zero_vec(_dim);
        for (int i = 0; i < _dim; ++i) {
            _x0min.dense_data[static_cast<std::size_t>(i)] = x0min[i];
            _x0max.dense_data[static_cast<std::size_t>(i)] = x0max[i];
        }
    }
    void set_x0(const std::vector<double>& x0min, const std::vector<double>& x0max) { set_x0(x0min.data(), x0max.data()); }
    void set_x0(const dVec& x0min, const dVec& x0max) { _x0min = x0min; _x0max = x0max; }

    dVec get_x0min() const { return _x0min; }
    dVec get_x0max() const { return _x0max; }

    void set_fixed_p(const int& index, const double& value) { _fixed_p[index] = value; }
    void unset_fixed_p(const int& index) { _fixed_p.erase(index); }

    void set_max_iter(const int& maxiter) { _max_iter = maxiter; }
    int get_max_iter() const { return _max_iter; }
    void set_max_fevals(const int& fevals) { _max_fevals = fevals; }
    int get_max_fevals() const { return _max_fevals; }

    void set_ftarget(const double& value) { _ftarget = value; }
    void reset_ftarget() { _ftarget = -std::numeric_limits<double>::infinity(); }
    double get_ftarget() const { return _ftarget; }

    void set_seed(const int& seed) {
        if (seed == 0) {
            _seed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now().time_since_epoch()).count());
        }
        else {
            _seed = static_cast<uint64_t>(seed);
        }
    }
    int get_seed() const { return static_cast<int>(_seed); }

    void set_ftolerance(const double& value) { _ftolerance = value; }
    double get_ftolerance() const { return _ftolerance; }
    void set_xtolerance(const double& value) { _xtol = value; }
    double get_xtolerance() const { return _xtol; }

    int lambda() const { return _lambda; }
    int dim() const { return _dim; }

    void set_quiet(const bool& quiet) { _quiet = quiet; }
    bool quiet() const { return _quiet; }

    void set_algo(const int& algo) { _algo = algo; }
    int get_algo() const { return _algo; }

    void set_gp(const TGenoPheno& gp) { _gp = gp; }
    TGenoPheno get_gp() const { return _gp; }
    TGenoPheno& get_gp_ref() { return _gp; }
    const TGenoPheno& get_gp_cref() const { return _gp; }

    void set_fplot(const std::string& fplot) { _fplot = fplot; }
    void set_full_fplot(const bool& value) { _full_fplot = value; }
    std::string get_fplot() const { return _fplot; }

    void set_gradient(const bool& gradient) { _with_gradient = gradient; }
    bool get_gradient() const { return _with_gradient; }
    void set_edm(const bool& edm) { _with_edm = edm; }
    bool get_edm() const { return _with_edm; }
    void set_mt_feval(const bool& value) { _mt_feval = value; }
    bool get_mt_feval() const { return _mt_feval; }
    void set_max_hist(const int& value) { _max_hist = value; }
    void set_maximize(const bool& maximize) { _maximize = maximize; }
    bool get_maximize() const { return _maximize; }
    void set_initial_fvalue(const bool& value) { _initial_fvalue = value; }
    void set_uh(const bool& value) { _uh = value; }
    bool get_uh() const { return _uh; }
    void set_tpa(const int& value) { _tpa = value; }
    int get_tpa() const { return _tpa; }

    static std::map<std::string, int>& algos() {
        static std::map<std::string, int> table = {
            {"cmaes", 0}, {"ipop", 1}, {"bipop", 2}, {"acmaes", 3}, {"aipop", 4}, {"abipop", 5},
            {"sepcmaes", 6}, {"sepipop", 7}, {"sepbipop", 8}, {"sepacmaes", 9}, {"sepaipop", 10},
            {"sepabipop", 11}, {"vdcma", 12}, {"vdipopcma", 13}, {"vdbipopcma", 14}
        };
        return table;
    }

public:
    int _dim = 0;
    int _lambda = -1;
    int _max_iter = -1;
    int _max_fevals = -1;
    bool _quiet = true;
    std::string _fplot;
    bool _full_fplot = false;
    dVec _x0min;
    dVec _x0max;
    double _ftarget = -std::numeric_limits<double>::infinity();
    double _ftolerance = 1e-12;
    double _xtol = 1e-12;
    uint64_t _seed = 0;
    int _algo = 0;
    bool _with_gradient = false;
    bool _with_edm = false;
    std::unordered_map<int, double> _fixed_p;
    TGenoPheno _gp;
    bool _mt_feval = false;
    int _max_hist = -1;
    bool _maximize = false;
    bool _initial_fvalue = false;
    bool _uh = false;
    double _rlambda = 0.1;
    double _epsuh = 1e-7;
    double _thetauh = 0.2;
    double _csuh = 1.0;
    double _alphathuh = 1.0;
    int _tpa = 1;
    double _tpa_csigma = 0.3;
};

// ---------- CMAParameters ----------

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class CMAParameters : public Parameters<TGenoPheno> {
public:
    CMAParameters() = default;

    CMAParameters(const int& dim, const double* x0, const double& sigma,
        const int& lambda = -1, const uint64_t& seed = 0,
        const TGenoPheno& gp = TGenoPheno())
        : Parameters<TGenoPheno>(dim, x0, lambda, seed, gp), _sigma_init(sigma) {
        initialize_parameters();
    }

    CMAParameters(const std::vector<double>& x0, const double& sigma,
        const int& lambda = -1, const uint64_t& seed = 0,
        const TGenoPheno& gp = TGenoPheno())
        : Parameters<TGenoPheno>(static_cast<int>(x0.size()), x0.data(), lambda, seed, gp),
        _sigma_init(sigma) {
        initialize_parameters();
    }

    CMAParameters(const std::vector<double>& x0, const std::vector<double>& sigma,
        const int& lambda = -1,
        const std::vector<double>& lbounds = std::vector<double>(),
        const std::vector<double>& ubounds = std::vector<double>(),
        const uint64_t& seed = 0)
        : Parameters<TGenoPheno>(static_cast<int>(x0.size()), x0.data(), lambda, seed, TGenoPheno()) {
        dVec scaling = constant_vec(static_cast<int>(x0.size()), 1.0);
        for (std::size_t i = 0; i < sigma.size(); ++i) scaling.dense_data[i] = 1.0 / sigma[i];
        dVec shift = zero_vec(static_cast<int>(x0.size()));
        this->_gp = TGenoPheno(scaling, shift,
            lbounds.empty() ? nullptr : lbounds.data(),
            ubounds.empty() ? nullptr : ubounds.data());
        _sigma_init = *std::min_element(sigma.begin(), sigma.end());
        initialize_parameters();
    }

    ~CMAParameters() = default;

    void initialize_parameters() {
        _mu = static_cast<int>(std::floor(this->_lambda / 2.0));
        _weights = zero_vec(_mu);
        double sum_weights = 0.0;
        double sq_weights = 0.0;
        for (int i = 0; i < _mu; ++i) {
            _weights.dense_data[i] = std::log(static_cast<double>(_mu + 1)) - std::log(static_cast<double>(i + 1));
            sum_weights += _weights.dense_data[i];
            sq_weights += _weights.dense_data[i] * _weights.dense_data[i];
        }
        for (int i = 0; i < _mu; ++i) _weights.dense_data[i] /= sum_weights;

        _muw = sum_weights * sum_weights / sq_weights;

        if (this->_dim < 1000) {
            _csigma = (_muw + 2.0) / (this->_dim + _muw + 5.0);
        }
        else {
            _csigma = (std::sqrt(_muw) + 2.0) /
                (std::sqrt(static_cast<double>(this->_dim)) + std::sqrt(_muw) + 3.0);
        }
        _cc = (4.0 + _muw / static_cast<double>(this->_dim)) /
            (this->_dim + 4.0 + 2.0 * _muw / static_cast<double>(this->_dim));

        _c1 = 2.0 / (std::pow(this->_dim + 1.3, 2) + _muw);
        _cmu = 2.0 * (_muw - 2.0 + 1.0 / _muw) / (std::pow(this->_dim + 2.0, 2) + _muw);
        _cmu = std::min(1.0 - _c1, _cmu);

        _dsigma = 1.0 + _csigma + 2.0 * std::max(0.0,
            std::sqrt((_muw - 1) / (this->_dim + 1.0)) - 1.0);

        _fact_ps = std::sqrt(_csigma * (2.0 - _csigma) * _muw);
        _fact_pc = std::sqrt(_cc * (2.0 - _cc) * _muw);

        _chi = std::sqrt(static_cast<double>(this->_dim)) *
            (1.0 - 1.0 / (4.0 * this->_dim) + 1.0 / (21.0 * this->_dim * this->_dim));

        _lazy_value = 1.0 / (_c1 + _cmu) / this->_dim / 10.0;
        _deltamaxsigma = std::numeric_limits<double>::max();

        this->_rlambda = std::max(0.1, 2.0 / this->_lambda);
        this->_alphathuh = 1.0 + 2.0 / (this->_dim + 10.0);
    }

    void reset_as_fixed(const int& k) {
        this->_dim--;
        remove_element(this->_x0min, k);
        remove_element(this->_x0max, k);
        remove_element(_weights, k);
        this->_fixed_p.erase(k);
    }

    void set_noisy() {
        constexpr double factor = 0.2;
        constexpr double lfactor = 5.0;
        this->_lambda = static_cast<int>(this->_lambda * lfactor);
        initialize_parameters();
        _c1 *= factor;
        _cmu = std::min(1.0 - _c1,
            2.0 * factor * (_muw - 2.0 + 1.0 / _muw) / (std::pow(this->_dim + 2.0, 2) + _muw));
    }

    void set_tpa(const int& value) {
        this->_tpa = value;
        if (this->_tpa == 2) {
            _dsigma = 4.0 - 3.6 / std::sqrt(static_cast<double>(this->_dim));
        }
        else {
            _dsigma = 1.0 + _csigma + 2.0 * std::max(0.0,
                std::sqrt((_muw - 1) / (this->_dim + 1.0)) - 1.0);
        }
    }

    void set_sep() {
        _sep = true;
        _c1 *= (this->_dim + 2.0) / 3.0;
        _cmu = std::min(1.0 - _c1,
            (0.3 + _muw - 2.0 + 1.0 / _muw) /
            (this->_dim + 4.0 * std::sqrt(static_cast<double>(this->_dim)) + _muw / 2.0));
        _lazy_value = 1.0 / (_c1 + _cmu) / this->_dim / 10.0;
        _cc = (1.0 + 1.0 / static_cast<double>(this->_dim) + _muw / static_cast<double>(this->_dim)) /
            (std::sqrt(static_cast<double>(this->_dim)) + 1.0 / static_cast<double>(this->_dim) +
                2.0 * _muw / static_cast<double>(this->_dim));
    }

    void set_vd() {
        if (this->_algo != 12 && this->_algo != 13 && this->_algo != 14) return;
        _vd = true;
        _csigma = std::sqrt(_muw) / (2.0 * (std::sqrt(static_cast<double>(this->_dim)) + std::sqrt(_muw)));
        _c1 *= (this->_dim - 5) / 6.0;
        _cmu = std::min(1.0 - _c1,
            (this->_dim - 5) / 6.0 * (2.0 * (_muw - 2.0 + 1.0 / _muw) /
                (std::pow(this->_dim + 2.0, 2) + _muw)));
        if (this->_tpa == 0) {
            _dsigma = 1.0 + _csigma + 2.0 * std::max(0.0,
                std::sqrt((_muw - 1) / (this->_dim + 1.0)) - 1.0);
        }
        _fact_ps = std::sqrt(_csigma * (2.0 - _csigma) * _muw);
    }

    void set_fixed_p(const int& index, const double& value) {
        Parameters<TGenoPheno>::set_fixed_p(index, value);
        const double ndim = this->_dim - static_cast<double>(this->_fixed_p.size());
        _chi = std::sqrt(ndim) * (1.0 - 1.0 / (4.0 * ndim) + 1.0 / (21.0 * ndim * ndim));
        _lazy_value = 1.0 / (_c1 + _cmu) / ndim / 10.0;
    }

    void unset_fixed_p(const int& index) {
        Parameters<TGenoPheno>::unset_fixed_p(index);
        const double ndim = this->_dim - static_cast<double>(this->_fixed_p.size());
        _chi = std::sqrt(ndim) * (1.0 - 1.0 / (4.0 * ndim) + 1.0 / (21.0 * ndim * ndim));
        _lazy_value = 1.0 / (_c1 + _cmu) / ndim / 10.0;
    }

    void set_algo(const int& algo) { this->_algo = algo; }
    void set_restarts(const int& restarts) { _nrestarts = restarts; }
    int get_restarts() const { return _nrestarts; }
    void set_lazy_update(const bool& lazy) { _lazy_update = lazy; }
    bool get_lazy_update() const { return _lazy_update; }

    void set_elitism(const int& elitism) {
        _elitist = (elitism == 1);
        _initial_elitist = (elitism == 2);
        _initial_elitist_on_restart = (elitism == 3);
    }

    void set_stopping_criteria(const int& criteria, const bool& active) { _stoppingcrit[criteria] = active; }
    void set_tpa_dsigma(const double& value) { _dsigma = value; }

    void set_str_algo(const std::string& algo) {
        auto iter = Parameters<TGenoPheno>::algos().find(algo);
        if (iter != Parameters<TGenoPheno>::algos().end()) this->_algo = iter->second;
        if (algo.find("sep") != std::string::npos) set_sep();
        if (algo.find("vd") != std::string::npos) set_vd();
    }

    double get_sigma_init() const { return _sigma_init; }
    bool is_sep() const { return _sep; }
    bool is_vd() const { return _vd; }

public:
    int _mu = 0;
    dVec _weights;
    double _csigma = 0.0;
    double _c1 = 0.0;
    double _cmu = 0.0;
    double _cc = 0.0;
    double _muw = 0.0;
    double _dsigma = 0.0;
    double _fact_ps = 0.0;
    double _fact_pc = 0.0;
    double _chi = 0.0;
    double _sigma_init = 0.0;
    int _nrestarts = 9;
    bool _lazy_update = false;
    double _lazy_value = 0.0;
    double _cm = 1.0;
    double _alphacov = 2.0;
    double _alphaminusold = 0.5;
    double _deltamaxsigma = std::numeric_limits<double>::max();
    double _lambdamintarget = 0.66;
    double _alphaminusmin = 1.0;
    bool _sep = false;
    bool _vd = false;
    bool _elitist = false;
    bool _initial_elitist = false;
    bool _initial_elitist_on_restart = false;
    std::map<int, bool> _stoppingcrit;
};

// ---------- EigenMultivariateNormal ----------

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

    dMat samples_ind(int nn) { return standard_normal(rows(_mean), nn); }

    unsigned int peek_rng() const {
        std::mt19937 copy = shared_rng();
        return copy();
    }
    static unsigned int peek_shared_rng() {
        std::mt19937 copy = shared_rng();
        return copy();
    }

    dMat inverse_sqrt() const {
        np::SelfAdjointEigenResult local_eigen;
        const bool cached = !_use_cholesky && !_covar.shape.empty() && _eigenSolver.values.size() == _covar.shape[0];
        if (!cached) local_eigen = np::eigen_selfadjoint_exact(_covar);
        const auto& eigen = cached ? _eigenSolver : local_eigen;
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
                mat_at(result, row, col) = next_normal_member();
            }
        }
        return result;
    }

    static void seed_shared_rng(uint64_t seed) { shared_rng().seed(static_cast<uint32_t>(seed)); }
    static double next_normal_public() {
        ++normal_call_count();
        return shared_normal()(shared_rng());
    }
    static int& sample_call_count() { static int value = 0; return value; }
    static int& normal_call_count() { static int value = 0; return value; }
    static bool& normal_cache_flag() { static bool value = false; return value; }
    static double& normal_cache_value() { static double value = 0.0; return value; }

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

    static std::mt19937& shared_rng() {
        static std::mt19937 engine;
        return engine;
    }
    static std::normal_distribution<double>& shared_normal() {
        static std::normal_distribution<double> dist(0.0, 1.0);
        return dist;
    }
    double next_normal_member() const {
        ++normal_call_count();
        return _norm(shared_rng());
    }

    dVec _mean;
    dMat _covar;
    dMat _transform;
    bool _use_cholesky = false;
    mutable std::normal_distribution<double> _norm{ 0.0, 1.0 };
};

// ---------- CMASolutions ----------

export class CMASolutions {
public:
    CMASolutions() = default;

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    CMASolutions(CMAParameters<TGenoPheno>& parameters, std::mt19937* rng = nullptr) {
        initialize_from(parameters, rng);
    }

    ~CMASolutions() = default;

    template <class TGenoPheno>
    void initialize_from(CMAParameters<TGenoPheno>& p, std::mt19937* rng) {
        if (!p.is_sep() && !p.is_vd()) _cov = identity_mat(p._dim);
        else _sepcov = constant_vec(p._dim, 1.0);

        bool same_bounds = true;
        for (int i = 0; i < p._dim; ++i) {
            if (p._x0min.dense_data[i] != p._x0max.dense_data[i]) same_bounds = false;
        }

        std::mt19937 local_rng(static_cast<uint32_t>(p._seed == 0 ? 1 : p._seed));
        std::mt19937& generator = rng != nullptr ? *rng : local_rng;
        std::uniform_real_distribution<double> uniform(0.0, 1.0);

        if (same_bounds) {
            bool unbounded = true;
            for (int i = 0; i < p._dim; ++i) {
                if (p._x0min.dense_data[i] != -std::numeric_limits<double>::max()) unbounded = false;
            }
            if (unbounded) {
                _xmean = zero_vec(p._dim);
                for (int i = 0; i < p._dim; ++i) _xmean.dense_data[i] = (2.0 * uniform(generator) - 1.0) * 4.0;
            }
            else {
                _xmean = p._x0min;
            }
        }
        else {
            _xmean = zero_vec(p._dim);
            for (int i = 0; i < p._dim; ++i) {
                const double unit = uniform(generator);
                _xmean.dense_data[i] = unit * (p._x0max.dense_data[i] - p._x0min.dense_data[i]) + p._x0min.dense_data[i];
            }
        }

        for (const auto& fixed : p._fixed_p) _xmean.dense_data[fixed.first] = fixed.second;

        if (!p.get_gp().get_scalingstrategy().is_id()) {
            dVec internal = zero_vec(p._dim);
            p.get_gp().get_scalingstrategy().scale_to_internal(internal, _xmean);
            _xmean = internal;
        }

        if (p._sigma_init > 0.0) _sigma = p._sigma_init;
        else {
            p._sigma_init = 1.0 / static_cast<double>(p._dim);
            _sigma = p._sigma_init;
        }

        _psigma = zero_vec(p._dim);
        _pc = zero_vec(p._dim);
        _candidates.resize(static_cast<std::size_t>(p._lambda));
        _kcand = std::min(p._lambda - 1, static_cast<int>(1.0 + std::ceil(0.1 + p._lambda / 4.0)));
        _max_hist = (p._max_hist > 0) ? p._max_hist : static_cast<int>(10 + std::ceil(30.0 * p._dim / p._lambda));

        if (p.is_vd()) {
            EigenMultivariateNormal vd_esolver(false, static_cast<uint64_t>(p._seed));
            vd_esolver.setMean(zero_vec(p._dim));
            const dMat sample = vd_esolver.samples_ind(1);
            _v = zero_vec(p._dim);
            const double denom = std::sqrt(static_cast<double>(p._dim));
            for (int i = 0; i < p._dim; ++i) _v.dense_data[i] = mat_at(sample, i, 0) / denom;
        }
    }

    void sort_candidates() {
        std::stable_sort(_candidates.begin(), _candidates.end(),
            [](const Candidate& lhs, const Candidate& rhs) { return lhs.get_fvalue() < rhs.get_fvalue(); });
    }

    void update_best_candidates() {
        _best_candidates_hist.push_back(_candidates.at(0));
        _k_best_candidates_hist.push_back(_candidates.at(static_cast<std::size_t>(_kcand)));
        if (static_cast<int>(_best_candidates_hist.size()) > _max_hist) {
            _best_candidates_hist.erase(_best_candidates_hist.begin());
            _k_best_candidates_hist.erase(_k_best_candidates_hist.begin());
        }

        _bfvalues.push_back(_candidates.at(0).get_fvalue());
        if (_bfvalues.size() > 20) _bfvalues.erase(_bfvalues.begin());

        double median = 0.0;
        const std::size_t count = _candidates.size();
        if (count % 2 == 0) median = (_candidates[count / 2 - 1].get_fvalue() + _candidates[count / 2].get_fvalue()) / 2.0;
        else median = _candidates[count / 2].get_fvalue();
        _median_fvalues.push_back(median);
        const auto max_median_hist = static_cast<std::size_t>(
            std::ceil(0.2 * _niter + 120 + 30.0 * _xmean.size() / static_cast<double>(_candidates.size())));
        if (_median_fvalues.size() > max_median_hist) _median_fvalues.erase(_median_fvalues.begin());

        if ((_niter == 0 && _best_seen_candidate.get_x_size() == 0) ||
            _candidates.at(0).get_fvalue() < _best_seen_candidate.get_fvalue()) {
            _best_seen_candidate = _candidates.at(0);
            _best_seen_iter = _niter;
        }
        if ((_niter == 0 && _worst_seen_candidate.get_x_size() == 0) ||
            _candidates.back().get_fvalue() > _worst_seen_candidate.get_fvalue()) {
            _worst_seen_candidate = _candidates.back();
        }
    }

    void update_eigenv(const dVec& eigenvalues, const dMat& eigenvectors) {
        _max_eigenv = max_coeff(eigenvalues);
        _min_eigenv = min_coeff(eigenvalues);
        _leigenvalues = eigenvalues;
        _leigenvectors = eigenvectors;
    }

    Candidate best_candidate() const {
        if (_best_candidates_hist.empty()) {
            if (_initial_candidate.get_x_size()) return _initial_candidate;
            return Candidate(std::numeric_limits<double>::quiet_NaN(), _xmean);
        }
        return _best_candidates_hist.back();
    }

    Candidate get_best_seen_candidate() const { return _best_seen_candidate; }
    Candidate get_worst_seen_candidate() const { return _worst_seen_candidate; }
    Candidate& get_candidate(const int& index) { return _candidates.at(static_cast<std::size_t>(index)); }
    Candidate get_candidate(const int& index) const { return _candidates.at(static_cast<std::size_t>(index)); }
    std::vector<Candidate>& candidates() { return _candidates; }
    const std::vector<Candidate>& candidates() const { return _candidates; }
    int size() const { return static_cast<int>(_candidates.size()); }

    void reset() {
        _best_candidates_hist.clear();
        if (!_csqinv.dense_data.empty()) _cov = identity_mat(static_cast<int>(_csqinv.shape[0]));
        _niter = 0;
        _nevals = 0;
        const int d = !_cov.shape.empty() ? static_cast<int>(_cov.shape[0]) : static_cast<int>(_xmean.size());
        _psigma = zero_vec(d);
        _pc = zero_vec(d);
        _k_best_candidates_hist.clear();
        _bfvalues.clear();
        _median_fvalues.clear();
        _run_status = 0;
        _elapsed_time = 0;
        _elapsed_last_iter = 0;
    }

    void reset_as_fixed(const int& k) {
        remove_row(_cov, k);
        remove_column(_cov, k);
        remove_element(_xmean, k);
        remove_element(_psigma, k);
        remove_element(_pc, k);
        for (auto& candidate : _candidates) remove_element(candidate.get_x_dvec_ref(), k);
        _best_candidates_hist.clear();
        remove_element(_leigenvalues, k);
        _niter = 0;
        _nevals = 0;
        _k_best_candidates_hist.clear();
        _bfvalues.clear();
        _median_fvalues.clear();
        _run_status = 0;
    }

    int dim() const { return static_cast<int>(_xmean.size()); }
    double edm() const { return _edm; }
    dMat cov() const { return _cov; }
    const dMat& cov_ref() const { return _cov; }
    const double* cov_data() const { return _cov.dense_data.data(); }

    dMat full_cov() const {
        if (_cov.size() > 0) return _cov;
        if (_v.size() > 0) {
            dMat scaling = diag_mat(_sepcov);
            return matmul(matmul(scaling, identity_mat(static_cast<int>(_sepcov.size())) + outer(_v, _v)), scaling);
        }
        return diag_mat(_sepcov);
    }

    dMat sepcov() const { return _sepcov; }
    const dMat& sepcov_ref() const { return _sepcov; }
    const double* sepcov_data() const { return _sepcov.dense_data.data(); }
    dMat csqinv() const { return _csqinv; }
    dMat sepcsqinv() const { return _sepcsqinv; }

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    dVec stds(const CMAParameters<TGenoPheno>& parameters) const {
        const dVec phen_xmean = parameters.get_gp().pheno(_xmean);
        dVec standard_deviations = zero_vec(static_cast<int>(_xmean.size()));
        if (!parameters.is_sep() && !parameters.is_vd()) {
            standard_deviations = cwise_sqrt(diagonal_of(_cov));
        }
        else if (parameters.is_sep()) {
            standard_deviations = cwise_sqrt(_sepcov);
        }
        else if (parameters.is_vd()) {
            standard_deviations = cwise_product(
                cwise_sqrt(constant_vec(static_cast<int>(_v.size()), 1.0) + cwise_product(_v, _v)),
                _sepcov);
        }
        const dVec phen_shifted = parameters.get_gp().pheno(dVec(_xmean + standard_deviations));
        return cwise_abs(phen_shifted - phen_xmean);
    }

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    dVec errors(const CMAParameters<TGenoPheno>& parameters) const {
        dVec result = stds(parameters);
        const double root_sigma = std::sqrt(_sigma);
        for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] *= root_sigma;
        return result;
    }

    dMat corr() const {
        dMat source = _cov;
        if (source.size() == 0) {
            if (_v.size() > 0) {
                dMat scaling = diag_mat(_sepcov);
                source = matmul(matmul(scaling, identity_mat(static_cast<int>(_sepcov.size())) + outer(_v, _v)), scaling);
            }
            else return constant_mat(static_cast<int>(_sepcov.size()), 1, 1.0);
        }
        const dVec inverse_std = cwise_inverse(cwise_sqrt(diagonal_of(source)));
        dMat result = zero_mat(static_cast<int>(source.shape[0]), static_cast<int>(source.shape[1]));
        for (int row = 0; row < rows(source); ++row) {
            for (int col = 0; col < cols(source); ++col) {
                mat_at(result, row, col) = mat_at(source, row, col) * inverse_std.dense_data[row] * inverse_std.dense_data[col];
            }
        }
        return result;
    }

    double corr(const int& i, const int& j) const {
        if (i == j) return 1.0;
        if (_cov.size() > 0) {
            const dVec inverse_std = cwise_inverse(cwise_sqrt(diagonal_of(_cov)));
            return mat_at(_cov, i, j) * inverse_std.dense_data[i] * inverse_std.dense_data[j];
        }
        if (_v.size() > 0) {
            const double si = _sepcov.dense_data[i], sj = _sepcov.dense_data[j];
            const double vi = _v.dense_data[i], vj = _v.dense_data[j];
            return (si * sj * vi * vj) / (si * std::sqrt(1.0 + vi * vi) * sj * std::sqrt(1.0 + vj * vj));
        }
        return 0.0;
    }

    double sigma() const { return _sigma; }
    void set_sigma(const double& sigma) { _sigma = sigma; }
    dVec xmean() const { return _xmean; }
    void set_xmean(const dVec& xmean) { _xmean = xmean; }
    int run_status() const { return _run_status; }
    std::string status_msg() const { return "status " + std::to_string(_run_status); }
    int elapsed_time() const { return _elapsed_time; }
    int elapsed_last_iter() const { return _elapsed_last_iter; }
    int niter() const { return _niter; }
    int nevals() const { return _nevals; }
    int fevals() const { return _nevals; }
    double min_eigenv() const { return _min_eigenv; }
    double max_eigenv() const { return _max_eigenv; }
    bool updated_eigen() const { return _updated_eigen; }
    dVec eigenvalues() const { return _leigenvalues; }
    dMat eigenvectors() const { return _leigenvectors; }

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    std::ostream& print(std::ostream& out, const int& verb_level = 0,
        const TGenoPheno& gp = TGenoPheno()) const {
        if (_candidates.empty()) return out;
        const dVec best = gp.pheno(best_candidate().get_x_dvec());
        out << "best solution => f-value=" << best_candidate().get_fvalue()
            << " / fevals=" << _nevals << " / sigma=" << _sigma
            << " / iter=" << _niter << " / elaps=" << _elapsed_time << "ms / x=[";
        for (int i = 0; i < rows(best); ++i) { if (i) out << ","; out << best.dense_data[i]; }
        out << "]";
        if (verb_level) {
            auto dump = [&](const char* label, const dVec& v) {
                out << label;
                for (int i = 0; i < rows(v); ++i) { if (i) out << ","; out << v.dense_data[i]; }
                out << "]";
            };
            dump("\ncovdiag=[", _cov.shape.empty() ? _sepcov : diagonal_of(_cov));
            dump("\npsigma=[", _psigma);
            dump("\npc=[", _pc);
        }
        return out;
    }

private:
    static void remove_row(dMat& matrix, int index) {
        if (matrix.shape.empty() || index < 0 || index >= rows(matrix)) return;
        dMat result = zero_mat(rows(matrix) - 1, cols(matrix));
        int cursor = 0;
        for (int row = 0; row < rows(matrix); ++row) {
            if (row == index) continue;
            for (int col = 0; col < cols(matrix); ++col) mat_at(result, cursor, col) = mat_at(matrix, row, col);
            ++cursor;
        }
        matrix = std::move(result);
    }

    static void remove_column(dMat& matrix, int index) {
        if (matrix.shape.empty() || index < 0 || index >= cols(matrix)) return;
        dMat result = zero_mat(rows(matrix), cols(matrix) - 1);
        for (int row = 0; row < rows(matrix); ++row) {
            int cursor = 0;
            for (int col = 0; col < cols(matrix); ++col) {
                if (col == index) continue;
                mat_at(result, row, cursor++) = mat_at(matrix, row, col);
            }
        }
        matrix = std::move(result);
    }

public:
    dMat _cov, _csqinv, _sepcov, _sepcsqinv;
    dVec _xmean, _psigma, _pc;
    short _hsig = 1;
    double _sigma = 1.0;
    std::vector<Candidate> _candidates;
    std::vector<Candidate> _best_candidates_hist;
    int _max_hist = -1;
    double _max_eigenv = 0.0;
    double _min_eigenv = 0.0;
    dVec _leigenvalues;
    dMat _leigenvectors;
    int _niter = 0;
    int _nevals = 0;
    int _kcand = 1;
    std::vector<Candidate> _k_best_candidates_hist;
    std::vector<double> _bfvalues;
    std::vector<double> _median_fvalues;
    int _eigeniter = 0;
    bool _updated_eigen = true;
    int _run_status = 0;
    int _elapsed_time = 0;
    int _elapsed_last_iter = 0;
    double _edm = 0.0;
    Candidate _best_seen_candidate;
    int _best_seen_iter = 0;
    Candidate _worst_seen_candidate;
    Candidate _initial_candidate;
    dVec _v;
    std::vector<RankedCandidate> _candidates_uh;
    int _lambda_reev = 0;
    double _suh = 0.0;
    double _tpa_s = 0.0;
    int _tpa_p1 = 0;
    int _tpa_p2 = 1;
    dVec _tpa_x1, _tpa_x2, _xmean_prev;
};

export inline std::ostream& operator<<(std::ostream& out, const CMASolutions& solutions) {
    solutions.print(out, 0);
    return out;
}

// ---------- CMAStopCriteria ----------

template <class TGenoPheno>
using StopCriteriaFunc = std::function<int(const CMAParameters<TGenoPheno>&, const CMASolutions&)>;

export enum CMAStopCritType {
    CONT = 0,
    AUTOMAXITER = 7,
    TOLHISTFUN = 1,
    EQUALFUNVALS = 5,
    TOLX = 2,
    TOLUPSIGMA = -13,
    STAGNATION = 6,
    CONDITIONCOV = -15,
    NOEFFECTAXIS = 3,
    NOEFFECTCOOR = 4,
    MAXFEVALS = 8,
    MAXITER = 9,
    FTARGET = 10
};

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class StopCriteria {
public:
    explicit StopCriteria(const StopCriteriaFunc<TGenoPheno>& function) : _sfunc(function) {}
    ~StopCriteria() = default;

    bool active() const { return _active; }
    void set_active(const bool& active) { _active = active; }

    StopCriteriaFunc<TGenoPheno> _sfunc;
    bool _active = true;
};

inline double median(std::vector<double> scores) {
    if (scores.empty()) return 0.0;
    std::sort(scores.begin(), scores.end());
    const std::size_t n = scores.size();
    return (n % 2 == 0) ? (scores[n / 2 - 1] + scores[n / 2]) / 2.0 : scores[n / 2];
}

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class CMAStopCriteria {
public:
    CMAStopCriteria() : _active(true) {
        auto add = [this](CMAStopCritType key, StopCriteriaFunc<TGenoPheno> fn) {
            _scriteria.emplace(key, StopCriteria<TGenoPheno>(std::move(fn)));
        };

        add(MAXFEVALS, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            return (p._max_fevals != -1 && s._nevals >= p._max_fevals) ? static_cast<int>(MAXFEVALS) : static_cast<int>(CONT);
        });
        add(MAXITER, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            return (p._max_iter != -1 && s._niter >= p._max_iter) ? static_cast<int>(MAXITER) : static_cast<int>(CONT);
        });
        add(AUTOMAXITER, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            double threshold = 100.0 + 50.0 * std::pow(p._dim + 3.0, 2) / std::sqrt(static_cast<double>(p._lambda));
            if (p._vd && p._dim < 10) threshold *= 1000.0;
            return (s._niter >= threshold) ? static_cast<int>(AUTOMAXITER) : static_cast<int>(CONT);
        });
        add(FTARGET, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            return (p._ftarget != std::numeric_limits<double>::infinity() &&
                    s.best_candidate().get_fvalue() <= p._ftarget)
                ? static_cast<int>(FTARGET) : static_cast<int>(CONT);
        });
        add(TOLHISTFUN, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            const double threshold = std::max(p._ftolerance, 1e-12);
            const int hist_size = static_cast<int>(s._best_candidates_hist.size());
            const int hist_threshold = std::min(s._max_hist,
                static_cast<int>(10 + std::ceil(30.0 * p._dim / p._lambda)));
            const int hist_length = std::min(hist_threshold, hist_size);
            if (hist_length < hist_threshold) return static_cast<int>(CONT);
            double minimum = std::numeric_limits<double>::max();
            double maximum = -std::numeric_limits<double>::max();
            for (int i = 0; i < hist_length; ++i) {
                const double value = s._best_candidates_hist.at(static_cast<std::size_t>(hist_size - 1 - i)).get_fvalue();
                minimum = std::min(minimum, value);
                maximum = std::max(maximum, value);
            }
            return (std::abs(maximum - minimum) < threshold) ? static_cast<int>(TOLHISTFUN) : static_cast<int>(CONT);
        });
        add(EQUALFUNVALS, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            const int hist_size = static_cast<int>(s._best_candidates_hist.size());
            const int hist_length = std::min(p._dim, hist_size);
            if (hist_length < s._max_hist) return static_cast<int>(CONT);
            int count = 0;
            for (int i = 0; i < hist_length; ++i) {
                if (s._best_candidates_hist.at(static_cast<std::size_t>(hist_size - 1 - i)).get_fvalue() ==
                    s._k_best_candidates_hist.at(static_cast<std::size_t>(hist_size - 1 - i)).get_fvalue()) {
                    ++count;
                }
            }
            return (count > hist_length / 3.0) ? static_cast<int>(EQUALFUNVALS) : static_cast<int>(CONT);
        });
        add(TOLX, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            const double threshold = std::max(p._xtol, 1e-12) * (s._sigma / p._sigma_init);
            for (int i = 0; i < rows(s._pc); ++i) {
                if (s._pc.dense_data[i] >= threshold) return static_cast<int>(CONT);
            }
            const int covariance_rows = std::max(rows(s._cov), rows(s._sepcov));
            for (int i = 0; i < covariance_rows; ++i) {
                if (!p._sep && !p._vd) {
                    if (std::sqrt(mat_at(s._cov, i, i)) >= threshold) return static_cast<int>(CONT);
                }
                else if (std::sqrt(s._sepcov.dense_data[i]) >= threshold) {
                    return static_cast<int>(CONT);
                }
            }
            return static_cast<int>(TOLX);
        });
        add(TOLUPSIGMA, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            constexpr double upper_sigma = 1e20;
            return ((s._sigma / p._sigma_init) > upper_sigma * std::sqrt(std::max(0.0, s._max_eigenv)))
                ? static_cast<int>(TOLUPSIGMA) : static_cast<int>(CONT);
        });
        add(STAGNATION, [](const CMAParameters<TGenoPheno>&, const CMASolutions& s) {
            if (s._bfvalues.size() < 20 || s._median_fvalues.size() < 20) return static_cast<int>(CONT);
            const double median_best = median(s._bfvalues);
            const std::vector<double> oldest(s._median_fvalues.begin(), s._median_fvalues.begin() + 20);
            return (median_best >= median(oldest)) ? static_cast<int>(STAGNATION) : static_cast<int>(CONT);
        });
        add(CONDITIONCOV, [](const CMAParameters<TGenoPheno>&, const CMASolutions& s) {
            constexpr double bound = 1e14;
            if (s._min_eigenv <= 0.0) {
                return (s._max_eigenv > 0.0) ? static_cast<int>(CONDITIONCOV) : static_cast<int>(CONT);
            }
            return (s._max_eigenv / s._min_eigenv > bound) ? static_cast<int>(CONDITIONCOV) : static_cast<int>(CONT);
        });
        add(NOEFFECTAXIS, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            if (static_cast<int>(s._leigenvalues.size()) < p._dim) return static_cast<int>(CONT);
            const double factor = 0.1 * s._sigma;
            for (int i = 0; i < p._dim; ++i) {
                const double ei = factor * std::sqrt(std::max(0.0, s._leigenvalues.dense_data[i]));
                for (int j = 0; j < p._dim; ++j) {
                    const bool differs = (!p._sep && !p._vd)
                        ? s._xmean.dense_data[i] != s._xmean.dense_data[i] + ei * mat_at(s._leigenvectors, i, j)
                        : s._xmean.dense_data[i] != s._xmean.dense_data[i] + ei;
                    if (differs) return static_cast<int>(CONT);
                }
            }
            return static_cast<int>(NOEFFECTAXIS);
        });
        add(NOEFFECTCOOR, [](const CMAParameters<TGenoPheno>& p, const CMASolutions& s) {
            const double factor = 0.2 * s._sigma;
            for (int i = 0; i < p._dim; ++i) {
                const bool differs = (!p._sep && !p._vd)
                    ? s._xmean.dense_data[i] != s._xmean.dense_data[i] + factor * std::sqrt(std::max(0.0, mat_at(s._cov, i, i)))
                    : s._xmean.dense_data[i] != s._xmean.dense_data[i] + factor * std::sqrt(std::max(0.0, s._sepcov.dense_data[i]));
                if (differs) return static_cast<int>(CONT);
            }
            return static_cast<int>(NOEFFECTCOOR);
        });
    }

    ~CMAStopCriteria() = default;

    int stop(const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) const {
        if (!_active) return 0;
        for (const auto& entry : _scriteria) {
            if (entry.second.active()) {
                const int result = entry.second._sfunc(parameters, solutions);
                if (result != 0) return result;
            }
        }
        return 0;
    }

    int set_criteria_active(const int& criteria, const bool& active) {
        auto iter = _scriteria.find(criteria);
        if (iter == _scriteria.end()) return 1;
        iter->second._active = active;
        return 0;
    }

    static const std::map<int, std::string>& scriterias() {
        static const std::map<int, std::string> table = {
            {CONT, "OK"},
            {AUTOMAXITER, "The automatically set maximal number of iterations per run has been reached"},
            {TOLHISTFUN, "[Success] The optimization has converged"},
            {EQUALFUNVALS, "[Partial Success] The objective function values are the same over too many iterations, check the formulation of your objective function"},
            {TOLX, "[Partial Success] All components of covariance matrix are very small (e.g. < 1e-12)"},
            {TOLUPSIGMA, "[Error] Mismatch between step size increase and decrease of all eigenvalues in covariance matrix. Try to restart the optimization."},
            {STAGNATION, "[Partial Success] Median of newest values is not smaller than the median of older values"},
            {CONDITIONCOV, "[Error] The covariance matrix's condition number exceeds 1e14. Check out the formulation of your problem"},
            {NOEFFECTAXIS, "[Partial Success] Mean remains constant along search axes"},
            {NOEFFECTCOOR, "[Partial Success] Mean remains constant in coordinates"},
            {MAXFEVALS, "The maximum number of function evaluations allowed for optimization has been reached"},
            {MAXITER, "The maximum number of iterations specified for optimization has been reached"},
            {FTARGET, "[Success] The objective function target value has been reached"}
        };
        return table;
    }

private:
    std::map<int, StopCriteria<TGenoPheno>> _scriteria;
    bool _active = true;
};

} // namespace libcmaes

#endif // LIBCMAES_STATE_HPP
