#pragma once
#ifndef LIBCMAES_CMASTRATEGY_HPP
#define LIBCMAES_CMASTRATEGY_HPP

#include <libcmaes/cmaparameters.hpp>
#include <libcmaes/cmasolutions.hpp>
#include <libcmaes/cmastopcriteria.hpp>
#include <libcmaes/esostrategy.hpp>
#include <libcmaes/eigenmvn.hpp>
#include <libcmaes/opti_err.hpp>
#include <libcmaes/updates.hpp>

#endif

namespace libcmaes {

export template <class TCovarianceUpdate, class TGenoPheno = GenoPheno<NoBoundStrategy>>
class CMAStrategy : public ESOStrategy<CMAParameters<TGenoPheno>, CMASolutions, CMAStopCriteria<TGenoPheno>> {
public:
    using Base = ESOStrategy<CMAParameters<TGenoPheno>, CMASolutions, CMAStopCriteria<TGenoPheno>>;

    static inline ProgressFunc<CMAParameters<TGenoPheno>, CMASolutions> _defaultPFunc = nullptr;
    static inline PlotFunc<CMAParameters<TGenoPheno>, CMASolutions> _defaultFPFunc = nullptr;

    CMAStrategy() = default;

    CMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters)
        : Base(func, parameters),
        _esolver(false, static_cast<uint64_t>(parameters._seed)) {
        initialize_plot();
        for (const auto& entry : parameters._stoppingcrit) {
            _stopcriteria.set_criteria_active(entry.first, entry.second);
        }
    }

    CMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : Base(func, parameters, solutions),
        _esolver(false, static_cast<uint64_t>(parameters._seed)) {
        initialize_plot();
        for (const auto& entry : parameters._stoppingcrit) {
            _stopcriteria.set_criteria_active(entry.first, entry.second);
        }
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
                for (int row = 0; row < rows(population); ++row) {
                    projection += vbar.dense_data[row] * mat_at(population, row, col);
                }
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
            for (int i = 0; i < rows(gradient); ++i) {
                if (gradient.dense_data[i] != 0.0) nonzero = true;
            }
            if (nonzero) {
                dVec next;
                if (!this->_parameters._sep && !this->_parameters._vd) {
                    const dMat sqrt_covariance = _esolver.sqrt_operator();
                    const dVec q = matvec(sqrt_covariance, gradient);
                    const double norm_q = norm(q);
                    if (norm_q > 0.0) {
                        next = dVec(this->_solutions._xmean -
                            matvec(this->_solutions._cov, gradient) *
                            (this->_solutions._sigma * std::sqrt(this->_parameters._dim / norm_q)));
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
                dVec scaled = cwise_product(cwise_sqrt_inverse(this->_solutions._sepcov), mean_shift);
                mean_shift_norm = norm(scaled) / this->_solutions._sigma;
            }

            const dMat random_sample = _esolver.samples_ind(1);
            const double magnitude = norm(column(random_sample, 0));
            const dVec direction = dVec(mean_shift / mean_shift_norm);
            this->_solutions._tpa_x1 = dVec(this->_solutions._xmean + direction * magnitude);
            this->_solutions._tpa_x2 = dVec(this->_solutions._xmean - direction * magnitude);
            if (this->_parameters._with_gradient) {
                if (this->_parameters._lambda > 2) {
                    this->_solutions._tpa_p1 = 1;
                    this->_solutions._tpa_p2 = 2;
                }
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
            const dMat ones = constant_mat(this->_parameters._dim, this->_parameters._dim, 1.0);
            this->_solutions.update_eigenv(this->_solutions._sepcov, ones);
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
            this->_parameters._initial_fvalue) {
            const dVec phenotype = this->_parameters.get_gp().pheno(this->_solutions._xmean);
            this->_solutions._initial_candidate = Candidate(
                this->_func(phenotype.dense_data.data(), this->_parameters._dim), this->_solutions._xmean);
            this->_solutions._best_seen_candidate = this->_solutions._initial_candidate;
            this->update_fevals(1);
        }

        auto start = std::chrono::steady_clock::now();
        while (!stop()) {
            const dMat candidates = askf();
            if (this->_niter == 0) {
                std::printf("FIRSTP");
                for (int row = 0; row < rows(candidates); ++row) std::printf(" %.17g", mat_at(candidates, row, 0));
                std::printf("\n");
            }
            evalf(candidates, this->_parameters.get_gp().pheno(candidates));
            tellf();
            this->inc_iter();
            const auto finish = std::chrono::steady_clock::now();
            this->_solutions._elapsed_last_iter = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(finish - start).count());
            start = std::chrono::steady_clock::now();
        }

        if (this->_parameters._with_edm) this->edm();

        if (this->_parameters._initial_elitist_on_restart) {
            if (this->_solutions._best_seen_candidate.get_fvalue() <
                this->_solutions.best_candidate().get_fvalue() &&
                this->_niter - this->_solutions._best_seen_iter >= 3) {
                this->set_initial_elitist(true);
                this->_parameters.set_x0(this->_solutions._best_seen_candidate.get_x_dvec());
                this->_solutions = CMASolutions(this->_parameters);
                this->_solutions._nevals = this->_nevals;
                this->_niter = 0;
                optimize();
            }
        }

        if (this->_solutions._run_status >= 0) return OPTI_SUCCESS;
        return OPTI_ERR_TERMINATION;
    }

    int optimize() {
        return optimize(
            [this](const dMat& candidates, const dMat& phenocandidates) {
                this->eval(candidates, phenocandidates);
            },
            [this]() { return this->ask(); },
            [this]() { this->tell(); });
    }

    void plot() {
        if (this->_pffunc && _fplotstream) {
            this->_pffunc(this->_parameters, this->_solutions, *_fplotstream);
        }
    }

private:
    void initialize_plot() {
        if (!this->_parameters._fplot.empty()) {
            _fplotstream = std::make_unique<std::ofstream>(this->_parameters._fplot);
            _fplotstream->precision(std::numeric_limits<double>::digits10);
        }
    }

protected:
    EigenMultivariateNormal _esolver;
    CMAStopCriteria<TGenoPheno> _stopcriteria;
    std::unique_ptr<std::ofstream> _fplotstream;
};

} // namespace libcmaes


