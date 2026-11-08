#pragma once
#ifndef LIBCMAES_CMAPARAMETERS_HPP
#define LIBCMAES_CMAPARAMETERS_HPP

#include <libcmaes/parameters.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace libcmaes {

template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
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
        if (elitism == 0) {
            _elitist = false;
            _initial_elitist = false;
            _initial_elitist_on_restart = false;
        }
        else if (elitism == 1) {
            _elitist = true;
            _initial_elitist = false;
            _initial_elitist_on_restart = false;
        }
        else if (elitism == 2) {
            _elitist = false;
            _initial_elitist = true;
            _initial_elitist_on_restart = false;
        }
        else if (elitism == 3) {
            _elitist = false;
            _initial_elitist = false;
            _initial_elitist_on_restart = true;
        }
    }

    void set_stopping_criteria(const int& criteria, const bool& active) {
        _stoppingcrit[criteria] = active;
    }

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

} // namespace libcmaes

#endif // LIBCMAES_CMAPARAMETERS_HPP