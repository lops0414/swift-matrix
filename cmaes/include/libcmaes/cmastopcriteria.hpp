#pragma once
#ifndef LIBCMAES_CMASTOPCRITERIA_HPP
#define LIBCMAES_CMASTOPCRITERIA_HPP

#include <libcmaes/cmaparameters.hpp>
#include <libcmaes/cmasolutions.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace libcmaes {

template <class TGenoPheno>
using StopCriteriaFunc = std::function<int(const CMAParameters<TGenoPheno>&, const CMASolutions&)>;

enum CMAStopCritType {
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

template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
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
    const std::size_t size = scores.size();
    if (size % 2 == 0) return (scores[size / 2 - 1] + scores[size / 2]) / 2.0;
    return scores[size / 2];
}

template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class CMAStopCriteria {
public:
    CMAStopCriteria() : _active(true) {
        StopCriteriaFunc<TGenoPheno> max_fevals = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            if (parameters._max_fevals == -1) return static_cast<int>(CONT);
            if (solutions._nevals >= parameters._max_fevals) return static_cast<int>(MAXFEVALS);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(MAXFEVALS, StopCriteria<TGenoPheno>(max_fevals));

        StopCriteriaFunc<TGenoPheno> max_iter = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            if (parameters._max_iter == -1) return static_cast<int>(CONT);
            if (solutions._niter >= parameters._max_iter) return static_cast<int>(MAXITER);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(MAXITER, StopCriteria<TGenoPheno>(max_iter));

        StopCriteriaFunc<TGenoPheno> auto_max_iter = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            double threshold = 100.0 + 50.0 * std::pow(parameters._dim + 3.0, 2) / std::sqrt(static_cast<double>(parameters._lambda));
            if (parameters._vd && parameters._dim < 10) threshold *= 1000.0;
            if (solutions._niter >= threshold) return static_cast<int>(AUTOMAXITER);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(AUTOMAXITER, StopCriteria<TGenoPheno>(auto_max_iter));

        StopCriteriaFunc<TGenoPheno> ftarget = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            if (parameters._ftarget != std::numeric_limits<double>::infinity() &&
                solutions.best_candidate().get_fvalue() <= parameters._ftarget) {
                return static_cast<int>(FTARGET);
            }
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(FTARGET, StopCriteria<TGenoPheno>(ftarget));

        StopCriteriaFunc<TGenoPheno> tol_hist_fun = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            const double threshold = std::max(parameters._ftolerance, 1e-12);
            const int hist_size = static_cast<int>(solutions._best_candidates_hist.size());
            const int hist_threshold = std::min(solutions._max_hist,
                static_cast<int>(10 + std::ceil(30.0 * parameters._dim / parameters._lambda)));
            const int hist_length = std::min(hist_threshold, hist_size);
            if (hist_length < hist_threshold) return static_cast<int>(CONT);
            double minimum = std::numeric_limits<double>::max();
            double maximum = -std::numeric_limits<double>::max();
            for (int i = 0; i < hist_length; ++i) {
                const double value = solutions._best_candidates_hist.at(static_cast<std::size_t>(hist_size - 1 - i)).get_fvalue();
                minimum = std::min(minimum, value);
                maximum = std::max(maximum, value);
            }
            if (std::abs(maximum - minimum) < threshold) return static_cast<int>(TOLHISTFUN);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(TOLHISTFUN, StopCriteria<TGenoPheno>(tol_hist_fun));

        StopCriteriaFunc<TGenoPheno> equal_fun_vals = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            const int hist_size = static_cast<int>(solutions._best_candidates_hist.size());
            const int hist_length = std::min(parameters._dim, hist_size);
            if (hist_length < solutions._max_hist) return static_cast<int>(CONT);
            int count = 0;
            for (int i = 0; i < hist_length; ++i) {
                if (solutions._best_candidates_hist.at(static_cast<std::size_t>(hist_size - 1 - i)).get_fvalue() ==
                    solutions._k_best_candidates_hist.at(static_cast<std::size_t>(hist_size - 1 - i)).get_fvalue()) {
                    ++count;
                }
            }
            if (count > hist_length / 3.0) return static_cast<int>(EQUALFUNVALS);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(EQUALFUNVALS, StopCriteria<TGenoPheno>(equal_fun_vals));

        StopCriteriaFunc<TGenoPheno> tol_x = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            const double tolerance = std::max(parameters._xtol, 1e-12);
            const double factor = solutions._sigma / parameters._sigma_init;
            const double threshold = tolerance * factor;
            for (int i = 0; i < rows(solutions._pc); ++i) {
                if (solutions._pc.dense_data[i] >= threshold) return static_cast<int>(CONT);
            }
            const int covariance_rows = std::max(rows(solutions._cov), rows(solutions._sepcov));
            for (int i = 0; i < covariance_rows; ++i) {
                if (!parameters._sep && !parameters._vd) {
                    if (std::sqrt(mat_at(solutions._cov, i, i)) >= threshold) return static_cast<int>(CONT);
                }
                else if (std::sqrt(solutions._sepcov.dense_data[i]) >= threshold) {
                    return static_cast<int>(CONT);
                }
            }
            return static_cast<int>(TOLX);
        };
        _scriteria.emplace(TOLX, StopCriteria<TGenoPheno>(tol_x));

        StopCriteriaFunc<TGenoPheno> tol_up_sigma = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            constexpr double upper_sigma = 1e20;
            const double factor = solutions._sigma / parameters._sigma_init;
            const double rhs = upper_sigma * std::sqrt(solutions._max_eigenv);
            if (factor > rhs) return static_cast<int>(TOLUPSIGMA);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(TOLUPSIGMA, StopCriteria<TGenoPheno>(tol_up_sigma));

        StopCriteriaFunc<TGenoPheno> stagnation = [](const CMAParameters<TGenoPheno>&, const CMASolutions& solutions) {
            if (solutions._bfvalues.size() < 20 || solutions._median_fvalues.size() < 20) return static_cast<int>(CONT);
            const double median_best = median(solutions._bfvalues);
            std::vector<double> oldest(solutions._median_fvalues.begin(), solutions._median_fvalues.begin() + 20);
            const double old_median = median(oldest);
            if (median_best >= old_median) return static_cast<int>(STAGNATION);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(STAGNATION, StopCriteria<TGenoPheno>(stagnation));

        StopCriteriaFunc<TGenoPheno> condition_cov = [](const CMAParameters<TGenoPheno>&, const CMASolutions& solutions) {
            constexpr double bound = 1e14;
            const double kappa = solutions._max_eigenv / solutions._min_eigenv;
            if (kappa > bound) return static_cast<int>(CONDITIONCOV);
            return static_cast<int>(CONT);
        };
        _scriteria.emplace(CONDITIONCOV, StopCriteria<TGenoPheno>(condition_cov));

        StopCriteriaFunc<TGenoPheno> no_effect_axis = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            const double factor = 0.1 * solutions._sigma;
            for (int i = 0; i < parameters._dim; ++i) {
                const double ei = factor * std::sqrt(solutions._leigenvalues.dense_data[i]);
                for (int j = 0; j < parameters._dim; ++j) {
                    const bool differs = (!parameters._sep && !parameters._vd)
                        ? solutions._xmean.dense_data[i] != solutions._xmean.dense_data[i] + ei * mat_at(solutions._leigenvectors, i, j)
                        : solutions._xmean.dense_data[i] != solutions._xmean.dense_data[i] + ei;
                    if (differs) return static_cast<int>(CONT);
                }
            }
            return static_cast<int>(NOEFFECTAXIS);
        };
        _scriteria.emplace(NOEFFECTAXIS, StopCriteria<TGenoPheno>(no_effect_axis));

        StopCriteriaFunc<TGenoPheno> no_effect_coor = [](const CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions) {
            const double factor = 0.2 * solutions._sigma;
            for (int i = 0; i < parameters._dim; ++i) {
                const bool differs = (!parameters._sep && !parameters._vd)
                    ? solutions._xmean.dense_data[i] != solutions._xmean.dense_data[i] + factor * std::sqrt(mat_at(solutions._cov, i, i))
                    : solutions._xmean.dense_data[i] != solutions._xmean.dense_data[i] + factor * std::sqrt(solutions._sepcov.dense_data[i]);
                if (differs) return static_cast<int>(CONT);
            }
            return static_cast<int>(NOEFFECTCOOR);
        };
        _scriteria.emplace(NOEFFECTCOOR, StopCriteria<TGenoPheno>(no_effect_coor));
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

#endif // LIBCMAES_CMASTOPCRITERIA_HPP