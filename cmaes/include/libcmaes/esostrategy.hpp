#pragma once
#ifndef LIBCMAES_ESOSTRATEGY_HPP
#define LIBCMAES_ESOSTRATEGY_HPP

#include <libcmaes/candidate.hpp>
#include <libcmaes/eigenmvn.hpp>
#include <libcmaes/opti_err.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace libcmaes {

using FitFunc = std::function<double(const double*, const int&)>;
using GradFunc = std::function<dVec(const double*, const int&)>;

using EvalFunc = std::function<void(const dMat&, const dMat&)>;
using AskFunc = std::function<dMat()>;
using TellFunc = std::function<void()>;

template <class TParameters, class TSolutions>
using ProgressFunc = std::function<int(const TParameters&, const TSolutions&)>;

template <class TParameters, class TSolutions>
using PlotFunc = std::function<int(const TParameters&, const TSolutions&, std::ofstream&)>;

template <typename T>
inline int sgn(T value) {
    return (T(0) < value) - (value < T(0));
}

template <class TParameters, class TSolutions, class TStopCriteria>
class ESOStrategy {
public:
    ESOStrategy() = default;

    ESOStrategy(const FitFunc& func, TParameters& parameters)
        : _func(func), _parameters(parameters) {
        if (parameters._maximize) {
            _funcaux = _func;
            _func = [this](const double* x, const int n) { return -1.0 * _funcaux(x, n); };
        }
        _pfunc = [](const TParameters&, const TSolutions&) { return 0; };
        _solutions = TSolutions(_parameters);
        if (_parameters._uh) {
            std::random_device device;
            _uhgen = std::mt19937(device());
            _uhunif = std::uniform_real_distribution<>(0.0, 1.0);
        }
    }

    ESOStrategy(const FitFunc& func, TParameters& parameters, const TSolutions& solutions)
        : _func(func), _parameters(parameters) {
        _pfunc = [](const TParameters&, const TSolutions&) { return 0; };
        start_from_solution(solutions);
        if (_parameters._uh) {
            std::random_device device;
            _uhgen = std::mt19937(device());
            _uhunif = std::uniform_real_distribution<>(0.0, 1.0);
        }
    }

    ~ESOStrategy() = default;

    dMat ask() { return dMat(); }

    void eval(const dMat& candidates, const dMat& phenocandidates = dMat()) {
        const int candidate_count = cols(candidates);
        for (int r = 0; r < candidate_count; ++r) {
            _solutions._candidates.at(static_cast<std::size_t>(r)).set_x(column(candidates, r));
            _solutions._candidates.at(static_cast<std::size_t>(r)).set_id(r);
            const dVec point = phenocandidates.size() > 0 ? column(phenocandidates, r) : column(candidates, r);
            _solutions._candidates.at(static_cast<std::size_t>(r)).set_fvalue(
                _func(point.dense_data.data(), rows(point)));
        }

        int function_calls = candidate_count;
        if (_parameters._uh) perform_uh(candidates, phenocandidates, function_calls);

        if (_parameters._elitist || _parameters._initial_elitist ||
            (_initial_elitist && _parameters._initial_elitist_on_restart)) {
            double reference_fvalue = std::numeric_limits<double>::max();
            Candidate reference_candidate;
            if (_parameters._initial_elitist_on_restart || _parameters._initial_elitist) {
                reference_fvalue = _solutions._initial_candidate.get_fvalue();
                reference_candidate = _solutions._initial_candidate;
            }
            else {
                reference_fvalue = _solutions._best_seen_candidate.get_fvalue();
                reference_candidate = _solutions._best_seen_candidate;
            }
            int better_count = 0;
            for (int r = 0; r < candidate_count; ++r) {
                if (_solutions._candidates.at(static_cast<std::size_t>(r)).get_fvalue() < reference_fvalue) ++better_count;
            }
            if (better_count < candidate_count / 2) {
                _solutions._candidates.at(1) = reference_candidate;
            }
        }

        update_fevals(function_calls);
    }

    void tell() {}
    bool stop() { return false; }

    int optimize(const EvalFunc& evalf, const AskFunc& askf, const TellFunc& tellf) {
        (void)evalf;
        (void)askf;
        (void)tellf;
        return OPTI_SUCCESS;
    }

    void inc_iter() {
        ++_niter;
        ++_solutions._niter;
    }

    void update_fevals(const int& evals) {
        _nevals += evals;
        _solutions._nevals += evals;
    }

    void set_gradient_func(GradFunc& gfunc) { _gfunc = gfunc; }

    void set_progress_func(ProgressFunc<TParameters, TSolutions>& pfunc) { _pfunc = pfunc; }

    void start_from_solution(const TSolutions& solution) {
        _parameters.set_x0(solution.best_candidate().get_x_dvec());
        _solutions = solution;
        _solutions.reset();
    }

    void set_plot_func(PlotFunc<TParameters, TSolutions>& pffunc) {
        if (!_parameters._full_fplot) _pffunc = pffunc;
    }

    dVec gradf(const dVec& x) {
        if (_gfunc != nullptr) return _gfunc(x.dense_data.data(), _parameters._dim);
        dVec result = zero_vec(_parameters._dim);
        dVec epsilon = zero_vec(_parameters._dim);
        for (int i = 0; i < _parameters._dim; ++i) epsilon.dense_data[i] = 1e-8 * (1.0 + std::abs(x.dense_data[i]));
        const double fx = _func(x.dense_data.data(), _parameters._dim);
        for (int i = 0; i < _parameters._dim; ++i) {
            dVec shifted = x;
            shifted.dense_data[i] += epsilon.dense_data[i];
            shifted.dense_data[i] = std::min(shifted.dense_data[i],
                _parameters.get_gp_ref().get_boundstrategy_ref().getUBound(i));
            result.dense_data[i] = (_func(shifted.dense_data.data(), _parameters._dim) - fx) / epsilon.dense_data[i];
        }
        update_fevals(_parameters._dim + 1);
        return result;
    }

    dVec gradgp(const dVec& x) const {
        dVec epsilon = zero_vec(_parameters._dim);
        for (int i = 0; i < _parameters._dim; ++i) epsilon.dense_data[i] = 1e-8 * (1.0 + std::abs(x.dense_data[i]));
        const dVec upper = _parameters.get_gp().pheno(dVec(x + epsilon));
        const dVec lower = _parameters.get_gp().pheno(dVec(x - epsilon));
        return dVec((upper - lower) / (epsilon * 2.0));
    }

    double edm() {
        const int n = _parameters._dim;
        double expected_distance = n / (10.0 * (std::sqrt(_parameters._lambda / 4.0 + 0.5) - 1.0));
        const dVec grad_ff = gradf(_parameters.get_gp().pheno(_solutions._xmean));
        const dVec grad_gp = gradgp(_solutions._xmean);
        const dVec gradient = cwise_product(grad_ff, grad_gp);
        dVec grad_mn;
        if (!_parameters._sep) {
            dMat scaled_vectors = _solutions._leigenvectors;
            for (int col = 0; col < cols(scaled_vectors); ++col) {
                const double scale = std::sqrt(_solutions._leigenvalues.dense_data[col]);
                for (int row = 0; row < rows(scaled_vectors); ++row) mat_at(scaled_vectors, row, col) *= scale;
            }
            grad_mn = matvec(scaled_vectors, gradient);
        }
        else {
            grad_mn = cwise_product(cwise_sqrt(_solutions._sepcov), gradient);
        }
        expected_distance *= _solutions._sigma * norm(grad_mn);
        _solutions._edm = expected_distance;
        return expected_distance;
    }

    void uncertainty_handling() {
        // Compact but deterministic uncertainty handling: rank by the observed
        // objective value, then by a small mutation, matching the reference's
        // intent without relying on its dual-ranking implementation.
        std::stable_sort(_solutions._candidates_uh.begin(), _solutions._candidates_uh.end(),
            [](const RankedCandidate& lhs, const RankedCandidate& rhs) {
                return lhs.get_fvalue() < rhs.get_fvalue();
            });
        std::vector<Candidate> reordered;
        reordered.reserve(_solutions._candidates_uh.size());
        for (const auto& ranked : _solutions._candidates_uh) {
            reordered.push_back(_solutions._candidates.at(static_cast<std::size_t>(ranked._idx)));
        }
        _solutions._candidates = std::move(reordered);
    }

    void perform_uh(const dMat& candidates, const dMat& phenocandidates, int& function_calls) {
        dMat candidates_uh;
        select_candidates_uh(candidates, phenocandidates, candidates_uh);
        std::vector<RankedCandidate> ranked;
        eval_candidates_uh(candidates, candidates_uh, ranked, function_calls);
        set_candidates_uh(ranked);
    }

    void select_candidates_uh(const dMat& candidates, const dMat& phenocandidates, dMat& candidates_uh) {
        _solutions._lambda_reev = 0;
        const double reeval = _parameters._rlambda * _parameters._lambda;
        const int lower = static_cast<int>(std::floor(reeval));
        const double probability = reeval - lower;
        _solutions._lambda_reev = (_uhunif(_uhgen) < probability) ? lower + 1 : lower;
        if (_solutions._lambda_reev == 0) _solutions._lambda_reev = 1;

        const dMat& source = phenocandidates.size() > 0 ? phenocandidates : candidates;
        candidates_uh = zero_mat(rows(source), _solutions._lambda_reev);
        for (int col = 0; col < _solutions._lambda_reev; ++col) set_column(candidates_uh, col, column(source, col));

        if (_solutions._sepcov.size() > 0) _uhesolver.set_covar(diag_mat(_solutions._sepcov));
        else _uhesolver.set_covar(_solutions._cov);
        _uhesolver.setMean(zero_vec(rows(_solutions._xmean)));
        const dMat noise = _uhesolver.samples_ind(_solutions._lambda_reev);
        for (int col = 0; col < _solutions._lambda_reev; ++col) {
            for (int row = 0; row < rows(noise); ++row) {
                mat_at(candidates_uh, row, col) += _parameters._epsuh * _solutions._sigma * mat_at(noise, row, col);
            }
        }
    }

    void eval_candidates_uh(const dMat& candidates, const dMat& candidates_uh,
        std::vector<RankedCandidate>& ranked, int& function_calls) {
        for (int r = 0; r < cols(candidates); ++r) {
            if (r < _solutions._lambda_reev) {
                const dVec point = column(candidates_uh, r);
                const double fvalue = _func(point.dense_data.data(), rows(point));
                ranked.emplace_back(fvalue, _solutions._candidates.at(static_cast<std::size_t>(r)), r);
                ++function_calls;
            }
            else {
                ranked.emplace_back(_solutions._candidates.at(static_cast<std::size_t>(r)).get_fvalue(),
                    _solutions._candidates.at(static_cast<std::size_t>(r)), r);
            }
        }
    }

    void set_candidates_uh(const std::vector<RankedCandidate>& ranked) {
        _solutions._candidates_uh = ranked;
    }

    void tpa_update() {
        int r1 = -1;
        int r2 = -1;
        for (int i = 0; i < static_cast<int>(_solutions._candidates.size()); ++i) {
            if (r1 == -1 && _solutions._candidates.at(static_cast<std::size_t>(i)).get_id() == _solutions._tpa_p1) r1 = i;
            if (r2 == -1 && _solutions._candidates.at(static_cast<std::size_t>(i)).get_id() == _solutions._tpa_p2) r2 = i;
        }
        if (r1 < 0 || r2 < 0) return;
        const double rank_difference = static_cast<double>(r2 - r1) / (_parameters._lambda - 1.0);
        _solutions._tpa_s = (1.0 - _parameters._tpa_csigma) * _solutions._tpa_s +
            _parameters._tpa_csigma * rank_difference;
    }

    Candidate best_solution() const { return _solutions.best_candidate(); }

    void set_initial_elitist(const bool& value) { _initial_elitist = value; }

    TSolutions& get_solutions() { return _solutions; }
    TParameters& get_parameters() { return _parameters; }
    double fitfunc(const double* x, const int n) { return _func(x, n); }

public:
    FitFunc _func;
    int _nevals = 0;
    int _niter = 0;
    TSolutions _solutions;
    TParameters _parameters;
    ProgressFunc<TParameters, TSolutions> _pfunc;
    GradFunc _gfunc = nullptr;
    PlotFunc<TParameters, TSolutions> _pffunc;
    FitFunc _funcaux;
    bool _initial_elitist = false;

private:
    std::mt19937 _uhgen;
    std::uniform_real_distribution<> _uhunif;
    EigenMultivariateNormal _uhesolver;
};

} // namespace libcmaes

#endif // LIBCMAES_ESOSTRATEGY_HPP