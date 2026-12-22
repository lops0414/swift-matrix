#pragma once
#ifndef LIBCMAES_STRATEGY_HPP
#define LIBCMAES_STRATEGY_HPP

// 合并自 updates.hpp / esostrategy.hpp / cmastrategy.hpp / restarts.hpp / esoptimizer.hpp
// 与 reference/cma-es 保持逐位对齐（协方差更新 Eq.(2)-(9)、IPOP/BIPOP 重启、VD-CMA）。

#include <libcmaes/state.hpp>

namespace libcmaes {

// ---------- Callback Aliases ----------

export using FitFunc = std::function<double(const double*, const int&)>;
export using GradFunc = std::function<dVec(const double*, const int&)>;

using EvalFunc = std::function<void(const dMat&, const dMat&)>;
using AskFunc = std::function<dMat()>;
using TellFunc = std::function<void()>;

export template <class TParameters, class TSolutions>
using ProgressFunc = std::function<int(const TParameters&, const TSolutions&)>;

export template <class TParameters, class TSolutions>
using PlotFunc = std::function<int(const TParameters&, const TSolutions&, std::ofstream&)>;

template <typename T>
inline int sgn(T value) {
    return (T(0) < value) - (value < T(0));
}

// ---------- CovarianceUpdate / ACovarianceUpdate / VDCMAUpdate ----------

// 标准 CMA-ES 协方差更新（Hansen 2009，Eqs. (2)-(6)）
export class CovarianceUpdate {
public:
    template <class TGenoPheno>
    static void update(const CMAParameters<TGenoPheno>& parameters,
        EigenMultivariateNormal& esolver,
        CMASolutions& solutions) {
        dVec xmean = zero_vec(parameters._dim);
        for (int i = 0; i < parameters._mu; ++i) {
            xmean += solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() * parameters._weights.dense_data[i];
        }

        const dVec diffxmean = dVec((xmean - solutions._xmean) * (1.0 / solutions._sigma));

        if (solutions._updated_eigen && !parameters._sep) solutions._csqinv = esolver.inverse_sqrt();
        else if (parameters._sep) solutions._sepcsqinv = cwise_sqrt(cwise_inverse(solutions._sepcov));

        solutions._psigma = dVec(solutions._psigma * (1.0 - parameters._csigma));
        if (!parameters._sep) solutions._psigma += matvec(solutions._csqinv, diffxmean) * parameters._fact_ps;
        else solutions._psigma += cwise_product(solutions._sepcsqinv, diffxmean) * parameters._fact_ps;
        const double norm_ps = norm(solutions._psigma);

        solutions._hsig = 0;
        const double val_for_hsig =
            std::sqrt(1.0 - std::pow(1.0 - parameters._csigma, 2.0 * (solutions._niter + 1))) *
            (1.4 + 2.0 / (parameters._dim + 1.0 - static_cast<double>(parameters._fixed_p.size()))) *
            parameters._chi;
        if (norm_ps < val_for_hsig) solutions._hsig = 1;

        solutions._pc = dVec(solutions._pc * (1.0 - parameters._cc)) + diffxmean * (parameters._fact_pc * solutions._hsig);
        const dMat spc = parameters._sep ? cwise_product(solutions._pc, solutions._pc) : outer(solutions._pc, solutions._pc);

        const double covariance_scale =
            1.0 - parameters._c1 - parameters._cmu +
            (1.0 - solutions._hsig) * parameters._c1 * parameters._cc * (2.0 - parameters._cc);

        if (parameters._sep) {
            dVec wdiff = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                wdiff += cwise_product(difference, difference) * parameters._weights.dense_data[i];
            }
            wdiff = dVec(wdiff * (1.0 / (solutions._sigma * solutions._sigma)));
            solutions._sepcov = dVec(solutions._sepcov * covariance_scale) + spc * parameters._c1 + wdiff * parameters._cmu;
        }
        else {
            dMat wdiff = zero_mat(parameters._dim, parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                wdiff += outer(difference, difference) * parameters._weights.dense_data[i];
            }
            wdiff = dVec(wdiff * (1.0 / (solutions._sigma * solutions._sigma)));
            solutions._cov = dMat(solutions._cov * covariance_scale) + spc * parameters._c1 + wdiff * parameters._cmu;
        }

        if (parameters._tpa < 2) {
            solutions._sigma *= std::exp((parameters._csigma / parameters._dsigma) * (norm_ps / parameters._chi - 1.0));
        }
        else if (solutions._niter > 0) {
            solutions._sigma *= std::exp(solutions._tpa_s / parameters._dsigma);
        }

        if (parameters._tpa) solutions._xmean_prev = solutions._xmean;
        solutions._xmean = xmean;
    }
};

// Active CMA-ES 协方差更新（Eqs. (2)-(9)）
export class ACovarianceUpdate {
public:
    template <class TGenoPheno>
    static void update(const CMAParameters<TGenoPheno>& parameters,
        EigenMultivariateNormal& esolver,
        CMASolutions& solutions) {
        dVec xmean = zero_vec(parameters._dim);
        for (int i = 0; i < parameters._mu; ++i) {
            xmean += dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean) *
                parameters._weights.dense_data[i];
        }
        xmean = dVec(solutions._xmean + xmean * parameters._cm);

        const dVec diffxmean = dVec((xmean - solutions._xmean) * (1.0 / (solutions._sigma * parameters._cm)));

        if (solutions._updated_eigen && !parameters._sep) solutions._csqinv = esolver.inverse_sqrt();
        else if (parameters._sep) solutions._sepcsqinv = cwise_sqrt(cwise_inverse(solutions._sepcov));

        solutions._psigma = dVec(solutions._psigma * (1.0 - parameters._csigma));
        if (!parameters._sep) solutions._psigma += matvec(solutions._csqinv, diffxmean) * parameters._fact_ps;
        else solutions._psigma += cwise_product(solutions._sepcsqinv, diffxmean) * parameters._fact_ps;
        const double norm_ps = norm(solutions._psigma);

        solutions._hsig = 0;
        const double val_for_hsig =
            std::sqrt(1.0 - std::pow(1.0 - parameters._csigma, 2.0 * (solutions._niter + 1))) *
            (1.4 + 2.0 / (parameters._dim + 1.0 - static_cast<double>(parameters._fixed_p.size()))) *
            parameters._chi;
        if (norm_ps < val_for_hsig) solutions._hsig = 1;

        solutions._pc = dVec(solutions._pc * (1.0 - parameters._cc)) + diffxmean * (parameters._fact_pc * solutions._hsig);
        const dMat spc = parameters._sep ? cwise_product(solutions._pc, solutions._pc) : outer(solutions._pc, solutions._pc);

        dMat cmuplus, cmuminus;
        if (parameters._sep) {
            cmuplus = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                cmuplus += cwise_product(difference, difference) * parameters._weights.dense_data[i];
            }
            cmuplus = dVec(cmuplus * (1.0 / (solutions._sigma * solutions._sigma)));

            cmuminus = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(
                    static_cast<std::size_t>(parameters._lambda - i - 1)).get_x_dvec() - solutions._xmean);
                const dVec yl = dVec(difference / solutions._sigma);
                cmuminus += cwise_product(yl, yl) * parameters._weights.dense_data[i];
            }

            const dVec cminusdenom = cwise_product(solutions._sepcsqinv, cwise_product(cmuminus, solutions._sepcsqinv));
            const double cminustmp = max_coeff(cminusdenom);
            const double cminusmin = parameters._alphaminusmin * (1.0 - parameters._cmu) *
                (1.0 - parameters._lambdamintarget) / cminustmp;
            const double cminus = std::min(cminusmin,
                (1.0 - parameters._cmu) * parameters._alphacov / 8.0 *
                (parameters._muw / (std::pow(parameters._dim + 2.0, 1.5) + 2.0 * parameters._muw)));

            const double scale = 1.0 - parameters._c1 - parameters._cmu + cminus * parameters._alphaminusold;
            solutions._sepcov = dVec(solutions._sepcov * scale) + spc * parameters._c1 +
                cmuplus * (parameters._cmu + cminus * (1.0 - parameters._alphaminusold)) - cmuminus * cminus;
        }
        else {
            cmuplus = zero_mat(parameters._dim, parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                cmuplus += outer(difference, difference) * parameters._weights.dense_data[i];
            }
            cmuplus = dVec(cmuplus * (1.0 / (solutions._sigma * solutions._sigma)));

            cmuminus = zero_mat(parameters._dim, parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(
                    static_cast<std::size_t>(parameters._lambda - i - 1)).get_x_dvec() - solutions._xmean);
                const dVec yl = dVec(difference / solutions._sigma);
                cmuminus += outer(yl, yl) * parameters._weights.dense_data[i];
            }

            const dMat cminusdenom = matmul(matmul(solutions._csqinv, cmuminus), solutions._csqinv);
            const np::SymmetricEigen eigen = np::symmetric_eigen(cminusdenom);
            const double cminustmp = max_coeff(eigen.values);
            const double cminusmin = parameters._alphaminusmin * (1.0 - parameters._cmu) *
                (1.0 - parameters._lambdamintarget) / cminustmp;
            const double cminus = std::min(cminusmin,
                (1.0 - parameters._cmu) * parameters._alphacov / 8.0 *
                (parameters._muw / (std::pow(parameters._dim + 2.0, 1.5) + 2.0 * parameters._muw)));

            const double scale = 1.0 - parameters._c1 - parameters._cmu + cminus * parameters._alphaminusold;
            solutions._cov = dMat(solutions._cov * scale) + spc * parameters._c1 +
                cmuplus * (parameters._cmu + cminus * (1.0 - parameters._alphaminusold)) - cmuminus * cminus;
        }

        if (parameters._tpa < 2) {
            solutions._sigma *= std::min(parameters._deltamaxsigma,
                std::exp((parameters._csigma / parameters._dsigma) * (norm_ps / parameters._chi - 1.0)));
        }
        else if (solutions._niter > 0) {
            solutions._sigma *= std::exp(solutions._tpa_s / parameters._dsigma);
        }

        solutions._xmean_prev = solutions._xmean;
        solutions._xmean = xmean;
    }
};

// 线性时间 VD-CMA 更新（Akimoto, Auger, Hansen, GECCO 2014）
export class VDCMAUpdate {
public:
    template <class TGenoPheno>
    static void update(const CMAParameters<TGenoPheno>& parameters,
        EigenMultivariateNormal& esolver,
        CMASolutions& solutions) {
        (void)esolver;
        dVec xmean = zero_vec(parameters._dim);
        for (int i = 0; i < parameters._mu; ++i) {
            xmean += solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() * parameters._weights.dense_data[i];
        }

        const dVec diffxmean = dVec((xmean - solutions._xmean) * (1.0 / solutions._sigma));
        solutions._sepcsqinv = cwise_inverse(solutions._sepcov);

        const dVec scale_vector = cwise_sqrt_inverse(constant_vec(parameters._dim, 1.0) + cwise_product(solutions._v, solutions._v));
        solutions._psigma = dVec(solutions._psigma * (1.0 - parameters._csigma)) +
            cwise_product(cwise_product(scale_vector, solutions._sepcsqinv), diffxmean) * parameters._fact_ps;
        const double norm_ps = norm(solutions._psigma);

        solutions._hsig = 0;
        solutions._pc = dVec(solutions._pc * (1.0 - parameters._cc));
        const double val_for_hsig =
            std::sqrt(1.0 - std::pow(1.0 - parameters._csigma, 2.0 * (solutions._niter + 1))) *
            (1.4 + 2.0 / (parameters._dim + 1.0 - static_cast<double>(parameters._fixed_p.size()))) *
            parameters._chi;
        if (norm_ps < val_for_hsig) solutions._hsig = 1;
        if (solutions._hsig) solutions._pc += diffxmean * parameters._fact_pc;

        const double normv = squared_norm(solutions._v);
        const dVec vbar = dVec(solutions._v / std::sqrt(normv));
        const dVec vbarbar = cwise_product(vbar, vbar);

        if (parameters._cmu + parameters._c1 * solutions._hsig > 0.0) {
            const double gammav = 1.0 + normv;
            double alpha = std::sqrt(normv * normv + (2.0 - 1.0 / std::sqrt(gammav)) * gammav / max_coeff(vbarbar)) / (2.0 + normv);
            alpha = std::min(1.0, alpha);
            const double b = -(1.0 - alpha * alpha) * normv * normv / gammav + 2.0 * alpha * alpha;

            dVec Ainv = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._dim; ++i) {
                Ainv.dense_data[i] = 1.0 / (2.0 - (b + 2.0 * alpha * alpha) * vbarbar.dense_data[i]);
            }
            const dVec Ainvbb = cwise_product(Ainv, vbarbar);

            dMat y = zero_mat(parameters._dim, parameters._mu);
            for (int i = 0; i < parameters._mu; ++i) {
                set_column(y, i, dVec(cwise_product(solutions._sepcsqinv,
                    dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean)) / solutions._sigma));
            }
            const dVec ym = cwise_product(solutions._sepcsqinv, solutions._pc);
            dVec yvbar = zero_vec(parameters._mu);
            for (int col = 0; col < parameters._mu; ++col) {
                double value = 0.0;
                for (int row = 0; row < parameters._dim; ++row) value += vbar.dense_data[row] * mat_at(y, row, col);
                yvbar.dense_data[col] = value;
            }

            dVec pvec = zero_vec(parameters._dim);
            dVec qvec = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                double p = 0.0, q = 0.0;
                for (int col = 0; col < parameters._mu; ++col) {
                    const double yv = mat_at(y, row, col);
                    p += parameters._weights.dense_data[col] *
                        (yv * yv - (normv / gammav) * vbar.dense_data[row] * yvbar.dense_data[col] * yv - 1.0);
                    q += parameters._weights.dense_data[col] *
                        (yv * yvbar.dense_data[col] -
                            0.5 * vbar.dense_data[row] * (yvbar.dense_data[col] * yvbar.dense_data[col] + gammav));
                }
                pvec.dense_data[row] = p;
                qvec.dense_data[row] = q;
            }

            double yvbar_one = 0.0;
            for (int row = 0; row < parameters._dim; ++row) yvbar_one += vbar.dense_data[row] * ym.dense_data[row];

            dVec pone = zero_vec(parameters._dim);
            dVec qone = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                pone.dense_data[row] = ym.dense_data[row] * ym.dense_data[row] -
                    (normv / gammav) * vbar.dense_data[row] * yvbar_one * ym.dense_data[row] - 1.0;
                qone.dense_data[row] = ym.dense_data[row] * yvbar_one -
                    0.5 * vbar.dense_data[row] * (yvbar_one * yvbar_one + gammav);
            }

            if (solutions._hsig) {
                pvec = dVec(pvec * parameters._cmu + pone * parameters._c1);
                qvec = dVec(qvec * parameters._cmu + qone * parameters._c1);
            }
            else {
                pvec = dVec(pvec * parameters._cmu);
                qvec = dVec(qvec * parameters._cmu);
            }

            double nu = 0.0;
            for (int row = 0; row < parameters._dim; ++row) nu += vbar.dense_data[row] * qvec.dense_data[row];

            dVec rvec = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                rvec.dense_data[row] = pvec.dense_data[row] - (alpha / gammav) *
                    ((2.0 + normv) * vbar.dense_data[row] * qvec.dense_data[row] - normv * nu * vbarbar.dense_data[row]);
            }

            double nu2 = 0.0, nu3 = 0.0;
            for (int row = 0; row < parameters._dim; ++row) {
                nu2 += Ainvbb.dense_data[row] * rvec.dense_data[row];
                nu3 += Ainvbb.dense_data[row] * vbarbar.dense_data[row];
            }

            dVec svec = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                svec.dense_data[row] = rvec.dense_data[row] * Ainv.dense_data[row] -
                    (b * nu2 / (1.0 + b * nu3)) * Ainvbb.dense_data[row];
            }

            double nu4 = 0.0;
            for (int row = 0; row < parameters._dim; ++row) nu4 += svec.dense_data[row] * vbarbar.dense_data[row];

            dVec ngv = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                ngv.dense_data[row] = (qvec.dense_data[row] - alpha *
                    ((2.0 + normv) * vbar.dense_data[row] * svec.dense_data[row] - nu4 * vbar.dense_data[row])) /
                    std::sqrt(normv);
            }
            solutions._v += ngv;
            solutions._sepcov += cwise_product(solutions._sepcov, svec);
        }

        if (parameters._tpa < 2) {
            solutions._sigma *= std::exp((parameters._csigma / parameters._dsigma) * (norm_ps / parameters._chi - 1.0));
        }
        else if (solutions._niter > 0) {
            solutions._sigma *= std::exp(solutions._tpa_s / parameters._dsigma);
        }

        if (parameters._tpa) solutions._xmean_prev = solutions._xmean;
        solutions._xmean = xmean;
    }
};

// ---------- ESOStrategy ----------

export template <class TParameters, class TSolutions, class TStopCriteria>
class ESOStrategy {
public:
    ESOStrategy() = default;

    ESOStrategy(const FitFunc& func, TParameters& parameters)
        : _func(func), _parameters(parameters) {
        init_maximize_and_uh(func);
        _pfunc = [](const TParameters&, const TSolutions&) { return 0; };
        _solutions = TSolutions(_parameters);
    }

    ESOStrategy(const FitFunc& func, TParameters& parameters, const TSolutions& solutions)
        : _func(func), _parameters(parameters) {
        init_maximize_and_uh(func);
        _pfunc = [](const TParameters&, const TSolutions&) { return 0; };
        start_from_solution(solutions);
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
            if (better_count < candidate_count / 2 && candidate_count > 1) {
                _solutions._candidates.at(1) = reference_candidate;
            }
        }

        update_fevals(function_calls);
    }

    void tell() {}
    bool stop() { return false; }
    int optimize(const EvalFunc&, const AskFunc&, const TellFunc&) { return OPTI_SUCCESS; }

    void inc_iter() { ++_niter; ++_solutions._niter; }
    void update_fevals(const int& evals) { _nevals += evals; _solutions._nevals += evals; }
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

    void set_candidates_uh(const std::vector<RankedCandidate>& ranked) { _solutions._candidates_uh = ranked; }

    void tpa_update() {
        int r1 = -1, r2 = -1;
        for (int i = 0; i < static_cast<int>(_solutions._candidates.size()); ++i) {
            if (r1 == -1 && _solutions._candidates.at(static_cast<std::size_t>(i)).get_id() == _solutions._tpa_p1) r1 = i;
            if (r2 == -1 && _solutions._candidates.at(static_cast<std::size_t>(i)).get_id() == _solutions._tpa_p2) r2 = i;
        }
        if (r1 < 0 || r2 < 0) return;
        const double rank_difference = static_cast<double>(r2 - r1) / (_parameters._lambda - 1.0);
        _solutions._tpa_s = (1.0 - _parameters._tpa_csigma) * _solutions._tpa_s + _parameters._tpa_csigma * rank_difference;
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
    void init_maximize_and_uh(const FitFunc& func) {
        if (_parameters._maximize) {
            _funcaux = func;
            // 按值捕获 func，防止对象拷贝/移动后产生悬垂 this 引用
            _func = [orig = func](const double* x, const int& n) { return -1.0 * orig(x, n); };
        }
        if (_parameters._uh) {
            std::random_device device;
            _uhgen = std::mt19937(device());
            _uhunif = std::uniform_real_distribution<>(0.0, 1.0);
        }
    }

    std::mt19937 _uhgen;
    std::uniform_real_distribution<> _uhunif;
    EigenMultivariateNormal _uhesolver;
};

// ---------- CMAStrategy ----------

export template <class TCovarianceUpdate, class TGenoPheno = GenoPheno<NoBoundStrategy>>
class CMAStrategy : public ESOStrategy<CMAParameters<TGenoPheno>, CMASolutions, CMAStopCriteria<TGenoPheno>> {
public:
    using Base = ESOStrategy<CMAParameters<TGenoPheno>, CMASolutions, CMAStopCriteria<TGenoPheno>>;

    static inline ProgressFunc<CMAParameters<TGenoPheno>, CMASolutions> _defaultPFunc = nullptr;
    static inline PlotFunc<CMAParameters<TGenoPheno>, CMASolutions> _defaultFPFunc = nullptr;

    CMAStrategy() = default;

    CMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters)
        : Base(func, parameters), _esolver(false, static_cast<uint64_t>(parameters._seed)) {
        initialize_plot_and_criteria(parameters);
    }

    CMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : Base(func, parameters, solutions), _esolver(false, static_cast<uint64_t>(parameters._seed)) {
        initialize_plot_and_criteria(parameters);
    }

    ~CMAStrategy() = default;

    dMat ask() {
        if (!this->_parameters._sep && !this->_parameters._vd) {
            this->_solutions._updated_eigen = false;
            if (this->_niter == 0 || !this->_parameters._lazy_update ||
                this->_niter - this->_solutions._eigeniter > this->_parameters._lazy_value) {
                this->_solutions._eigeniter = this->_niter;
                _esolver.setMean(this->_solutions._xmean);
                _esolver.setCovar(this->_solutions._cov);
                this->_solutions._updated_eigen = true;
            }
        }
        else if (this->_parameters._sep) {
            _esolver.setMean(this->_solutions._xmean);
            _esolver.set_covar(this->_solutions._sepcov);
            _esolver.set_transform(cwise_sqrt(this->_solutions._sepcov));
        }
        else if (this->_parameters._vd) {
            _esolver.setMean(this->_solutions._xmean);
            _esolver.set_covar(this->_solutions._sepcov);
        }

        dMat population;
        if (!this->_parameters._sep && !this->_parameters._vd) {
            population = _esolver.samples(this->_parameters._lambda, this->_solutions._sigma);
        }
        else if (this->_parameters._sep) {
            population = _esolver.samples_ind(this->_parameters._lambda, this->_solutions._sigma);
        }
        else {
            population = _esolver.samples_ind(this->_parameters._lambda);
            const double normv = squared_norm(this->_solutions._v);
            const double factor = std::sqrt(1.0 + normv) - 1.0;
            const dVec vbar = dVec(this->_solutions._v / std::sqrt(normv));
            for (int col = 0; col < cols(population); ++col) {
                double projection = 0.0;
                for (int row = 0; row < rows(population); ++row) projection += vbar.dense_data[row] * mat_at(population, row, col);
                for (int row = 0; row < rows(population); ++row) {
                    mat_at(population, row, col) += factor * vbar.dense_data[row] * projection;
                    mat_at(population, row, col) = this->_solutions._xmean.dense_data[row] +
                        this->_solutions._sigma * this->_solutions._sepcov.dense_data[row] * mat_at(population, row, col);
                }
            }
        }

        if (this->_parameters._with_gradient) {
            const dVec grad_at_mean = this->gradf(this->_parameters.get_gp().pheno(this->_solutions._xmean));
            const dVec grad_gp_at_mean = this->gradgp(this->_solutions._xmean);
            const dVec gradient = cwise_product(grad_at_mean, grad_gp_at_mean);
            bool nonzero = false;
            for (int i = 0; i < rows(gradient); ++i) if (gradient.dense_data[i] != 0.0) nonzero = true;
            if (nonzero) {
                dVec next;
                if (!this->_parameters._sep && !this->_parameters._vd) {
                    const dMat sqrt_covariance = _esolver.sqrt_operator();
                    const dVec q = matvec(sqrt_covariance, gradient);
                    const double norm_q = norm(q);
                    if (norm_q > 0.0) {
                        next = dVec(this->_solutions._xmean -
                            matvec(this->_solutions._cov, gradient) *
                            (this->_solutions._sigma * std::sqrt(static_cast<double>(this->_parameters._dim)) / norm_q));
                    }
                }
                else {
                    const dVec scaled_gradient = cwise_product(cwise_sqrt(this->_solutions._sepcov), gradient);
                    const double norm_scaled = norm(scaled_gradient);
                    if (norm_scaled > 0.0) {
                        next = dVec(this->_solutions._xmean - cwise_product(this->_solutions._sepcov, gradient) *
                            (this->_solutions._sigma * std::sqrt(static_cast<double>(this->_parameters._dim)) / norm_scaled));
                    }
                }
                if (next.size() > 0) set_column(population, 0, next);
            }
        }

        if (this->_parameters._tpa == 2 && this->_niter > 0) {
            const dVec mean_shift = dVec(this->_solutions._xmean - this->_solutions._xmean_prev);
            double mean_shift_norm = 1.0;
            if (!this->_parameters._sep && !this->_parameters._vd) {
                dVec scaled = zero_vec(this->_parameters._dim);
                for (int i = 0; i < this->_parameters._dim; ++i) {
                    double projected = 0.0;
                    for (int j = 0; j < this->_parameters._dim; ++j) {
                        projected += _esolver.eigenvectors().dense_data[j * this->_parameters._dim + i] * mean_shift.dense_data[j];
                    }
                    scaled.dense_data[i] = projected / std::sqrt(_esolver.eigenvalues().dense_data[i]);
                }
                mean_shift_norm = norm(scaled) / this->_solutions._sigma;
            }
            else {
                mean_shift_norm = norm(cwise_product(cwise_sqrt_inverse(this->_solutions._sepcov), mean_shift)) / this->_solutions._sigma;
            }
            const dMat random_sample = _esolver.samples_ind(1);
            const double magnitude = norm(column(random_sample, 0));
            const dVec direction = dVec(mean_shift / mean_shift_norm);
            this->_solutions._tpa_x1 = dVec(this->_solutions._xmean + direction * magnitude);
            this->_solutions._tpa_x2 = dVec(this->_solutions._xmean - direction * magnitude);
            if (this->_parameters._with_gradient && this->_parameters._lambda > 2) {
                this->_solutions._tpa_p1 = 1;
                this->_solutions._tpa_p2 = 2;
            }
            set_column(population, this->_solutions._tpa_p1, this->_solutions._tpa_x1);
            set_column(population, this->_solutions._tpa_p2, this->_solutions._tpa_x2);
        }

        for (const auto& fixed : this->_parameters._fixed_p) {
            for (int col = 0; col < cols(population); ++col) mat_at(population, fixed.first, col) = fixed.second;
        }
        return population;
    }

    void tell() {
        if (!this->_parameters._uh) this->_solutions.sort_candidates();
        else this->uncertainty_handling();

        if (this->_parameters._tpa == 2 && this->_niter > 0) this->tpa_update();

        this->_solutions.update_best_candidates();
        TCovarianceUpdate::update(this->_parameters, _esolver, this->_solutions);

        if (this->_parameters._uh && this->_solutions._suh > 0.0) {
            this->_solutions._sigma *= this->_parameters._alphathuh;
        }

        if (!this->_parameters._sep && !this->_parameters._vd) {
            this->_solutions.update_eigenv(_esolver.eigenvalues(), _esolver.eigenvectors());
        }
        else {
            this->_solutions.update_eigenv(this->_solutions._sepcov,
                constant_mat(this->_parameters._dim, this->_parameters._dim, 1.0));
        }
    }

    bool stop() {
        if (this->_solutions._run_status < 0) return true;
        if (this->_pfunc && this->_pfunc(this->_parameters, this->_solutions)) return true;
        if (!this->_parameters._fplot.empty() && _fplotstream) plot();
        if (this->_niter == 0) return false;
        this->_solutions._run_status = _stopcriteria.stop(this->_parameters, this->_solutions);
        return this->_solutions._run_status != CONT;
    }

    int optimize(const EvalFunc& evalf, const AskFunc& askf, const TellFunc& tellf) {
        if (this->_parameters._initial_elitist || this->_parameters._elitist ||
            this->_parameters._initial_fvalue || this->_initial_elitist) {
            const dVec phenotype = this->_parameters.get_gp().pheno(this->_solutions._xmean);
            this->_solutions._initial_candidate = Candidate(
                this->_func(phenotype.dense_data.data(), this->_parameters._dim), this->_solutions._xmean);
            this->_solutions._best_seen_candidate = this->_solutions._initial_candidate;
            this->update_fevals(1);
        }

        auto start = std::chrono::steady_clock::now();
        while (!stop()) {
            const dMat candidates = askf();
            evalf(candidates, this->_parameters.get_gp().pheno(candidates));
            tellf();
            this->inc_iter();
            const auto finish = std::chrono::steady_clock::now();
            this->_solutions._elapsed_last_iter = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(finish - start).count());
            start = std::chrono::steady_clock::now();
        }

        if (this->_parameters._with_edm) this->edm();

        if (this->_parameters._initial_elitist_on_restart && !this->_initial_elitist) {
            if (this->_solutions._best_seen_candidate.get_fvalue() <
                this->_solutions.best_candidate().get_fvalue() &&
                this->_niter - this->_solutions._best_seen_iter >= 3) {
                this->set_initial_elitist(true);
                this->_parameters.set_x0(this->_solutions._best_seen_candidate.get_x_dvec());
                this->_solutions = CMASolutions(this->_parameters);
                this->_solutions._nevals = this->_nevals;
                this->_niter = 0;
                optimize(evalf, askf, tellf);
            }
        }

        return (this->_solutions._run_status >= 0) ? OPTI_SUCCESS : OPTI_ERR_TERMINATION;
    }

    int optimize() {
        return optimize(
            [this](const dMat& c, const dMat& p) { this->eval(c, p); },
            [this]() { return this->ask(); },
            [this]() { this->tell(); });
    }

    void plot() {
        if (this->_pffunc && _fplotstream) this->_pffunc(this->_parameters, this->_solutions, *_fplotstream);
    }

private:
    void initialize_plot_and_criteria(const CMAParameters<TGenoPheno>& parameters) {
        if (!this->_parameters._fplot.empty()) {
            _fplotstream = std::make_unique<std::ofstream>(this->_parameters._fplot);
            _fplotstream->precision(std::numeric_limits<double>::digits10);
        }
        for (const auto& entry : parameters._stoppingcrit) {
            _stopcriteria.set_criteria_active(entry.first, entry.second);
        }
    }

protected:
    EigenMultivariateNormal _esolver;
    CMAStopCriteria<TGenoPheno> _stopcriteria;
    std::unique_ptr<std::ofstream> _fplotstream;
};

// ---------- IPOP / BIPOP Restarts ----------

export template <class TCovarianceUpdate, class TGenoPheno>
class IPOPCMAStrategy : public CMAStrategy<TCovarianceUpdate, TGenoPheno> {
public:
    using Base = CMAStrategy<TCovarianceUpdate, TGenoPheno>;

    IPOPCMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters) : Base(func, parameters) {}
    IPOPCMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : Base(func, parameters, solutions) {}
    ~IPOPCMAStrategy() = default;

    void tell() { Base::tell(); }

    int optimize(const EvalFunc& evalf, const AskFunc& askf, const TellFunc& tellf) {
        CMASolutions best_run;
        for (int restart = 0; restart < this->_parameters._nrestarts; ++restart) {
            Base::optimize(evalf, askf, tellf);
            capture_best_solution(best_run);
            lambda_inc();
            reset_search_state();
            if (this->_parameters._max_fevals > 0 && this->_nevals >= this->_parameters._max_fevals) break;
        }
        this->_solutions = best_run;
        return (this->_solutions._run_status >= 0) ? OPTI_SUCCESS : OPTI_ERR_TERMINATION;
    }

    int optimize() {
        return optimize(
            [this](const dMat& c, const dMat& p) { this->eval(c, p); },
            [this]() { return this->ask(); },
            [this]() { this->tell(); });
    }

protected:
    void lambda_inc() {
        this->_parameters._lambda = static_cast<int>(this->_parameters._lambda * 2.0);
        this->_parameters.initialize_parameters();
    }
    void reset_search_state() {
        this->_solutions = CMASolutions(this->_parameters);
        this->_niter = 0;
    }
    void capture_best_solution(CMASolutions& best_run) {
        if (best_run._candidates.empty() ||
            this->_solutions.best_candidate().get_fvalue() < best_run.best_candidate().get_fvalue()) {
            best_run = this->_solutions;
        }
    }
};

export template <class TCovarianceUpdate, class TGenoPheno>
class BIPOPCMAStrategy : public IPOPCMAStrategy<TCovarianceUpdate, TGenoPheno> {
public:
    using Base = IPOPCMAStrategy<TCovarianceUpdate, TGenoPheno>;

    BIPOPCMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters)
        : Base(func, parameters),
        _lambda_def(parameters._lambda), _lambda_l(parameters._lambda),
        _sigma_init(parameters._sigma_init), _max_fevals(parameters._max_fevals),
        _generator(static_cast<uint32_t>(parameters._seed == 0 ? 1 : parameters._seed)) {
        this->_parameters._lambda = _lambda_def;
        this->_parameters._mu = static_cast<int>(std::floor(_lambda_def / 2.0));
        this->_solutions = CMASolutions(this->_parameters);
    }

    BIPOPCMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : Base(func, parameters, solutions),
        _lambda_def(parameters._lambda), _lambda_l(parameters._lambda),
        _sigma_init(parameters._sigma_init), _max_fevals(parameters._max_fevals),
        _generator(static_cast<uint32_t>(parameters._seed == 0 ? 1 : parameters._seed)) {
        this->_parameters._lambda = _lambda_def;
        this->_parameters._mu = static_cast<int>(std::floor(_lambda_def / 2.0));
    }

    ~BIPOPCMAStrategy() = default;

    void tell() { Base::tell(); }

    int optimize(const EvalFunc& evalf, const AskFunc& askf, const TellFunc& tellf) {
        std::array<int, 2> budgets = { 0, 0 };
        CMASolutions best_run;
        for (int restart = 0; restart < this->_parameters._nrestarts; ++restart) {
            while (budgets[0] > budgets[1]) {
                r2();
                this->_parameters.set_max_fevals(static_cast<int>(0.5 * budgets[0]));
                Base::reset_search_state();
                CMAStrategy<TCovarianceUpdate, TGenoPheno>::optimize(evalf, askf, tellf);
                budgets[1] += this->_solutions._niter * this->_parameters._lambda;
                Base::capture_best_solution(best_run);
            }
            if (restart > 0) {
                r1();
                Base::reset_search_state();
            }
            this->_parameters.set_max_fevals(_max_fevals);
            CMAStrategy<TCovarianceUpdate, TGenoPheno>::optimize(evalf, askf, tellf);
            budgets[0] += this->_solutions._niter * this->_parameters._lambda;
            Base::capture_best_solution(best_run);
        }
        this->_solutions = best_run;
        return (this->_solutions._run_status >= 0) ? OPTI_SUCCESS : OPTI_ERR_TERMINATION;
    }

    int optimize() {
        return optimize(
            [this](const dMat& c, const dMat& p) { this->eval(c, p); },
            [this]() { return this->ask(); },
            [this]() { this->tell(); });
    }

private:
    void r1() {
        this->_parameters._lambda = _lambda_l;
        Base::lambda_inc();
        _lambda_l = this->_parameters._lambda;
        this->_parameters._sigma_init = _sigma_init;
    }

    void r2() {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double u = uniform(_generator);
        const double us = uniform(_generator);
        const double nsigma = 2.0 * std::pow(10.0, -2.0 * us);
        const double ltmp = std::pow(0.5 * (_lambda_l / static_cast<double>(_lambda_def)), u);
        this->_parameters._lambda = static_cast<int>(std::ceil(_lambda_def * ltmp));
        this->_parameters._sigma_init = nsigma;
        this->_parameters.initialize_parameters();
    }

    int _lambda_def = 0;
    int _lambda_l = 0;
    double _sigma_init = 0.0;
    int _max_fevals = -1;
    std::mt19937 _generator;
};

// ---------- ESOptimizer ----------

export template <class TESOStrategy, class TParameters, class TSolutions = CMASolutions>
class ESOptimizer : public TESOStrategy {
public:
    ESOptimizer() = default;
    ESOptimizer(const FitFunc& func, TParameters& parameters) : TESOStrategy(func, parameters) {}
    ESOptimizer(const FitFunc& func, TParameters& parameters, const TSolutions& solutions)
        : TESOStrategy(func, parameters, solutions) {}
    ~ESOptimizer() = default;

    int optimize() {
        const auto start = std::chrono::steady_clock::now();
        const int result = TESOStrategy::optimize();
        const auto finish = std::chrono::steady_clock::now();
        this->_solutions._elapsed_time = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(finish - start).count());
        return result;
    }
};

} // namespace libcmaes

#endif // LIBCMAES_STRATEGY_HPP
