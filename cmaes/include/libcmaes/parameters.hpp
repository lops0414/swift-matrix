#pragma once
#ifndef LIBCMAES_PARAMETERS_HPP
#define LIBCMAES_PARAMETERS_HPP

#include <libcmaes/genopheno.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace libcmaes {

template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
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

    void set_x0(const double& x0) {
        _x0min = constant_vec(_dim, x0);
        _x0max = _x0min;
    }

    void set_x0(const double* x0) {
        _x0min = zero_vec(_dim);
        _x0max = zero_vec(_dim);
        for (int i = 0; i < _dim; ++i) {
            _x0min.dense_data[i] = x0[i];
            _x0max.dense_data[i] = x0[i];
        }
    }

    void set_x0(const dVec& x0) {
        _x0min = x0;
        _x0max = x0;
    }

    void set_x0(const double& x0min, const double& x0max) {
        _x0min = constant_vec(_dim, x0min);
        _x0max = constant_vec(_dim, x0max);
    }

    void set_x0(const double* x0min, const double* x0max) {
        _x0min = zero_vec(_dim);
        _x0max = zero_vec(_dim);
        for (int i = 0; i < _dim; ++i) {
            _x0min.dense_data[i] = x0min[i];
            _x0max.dense_data[i] = x0max[i];
        }
    }

    void set_x0(const std::vector<double>& x0min, const std::vector<double>& x0max) {
        set_x0(x0min.data(), x0max.data());
    }

    void set_x0(const dVec& x0min, const dVec& x0max) {
        _x0min = x0min;
        _x0max = x0max;
    }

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
        if (_seed == 0) {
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

} // namespace libcmaes

#endif // LIBCMAES_PARAMETERS_HPP