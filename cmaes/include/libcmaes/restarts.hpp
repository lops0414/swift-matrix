#pragma once
#ifndef LIBCMAES_RESTARTS_HPP
#define LIBCMAES_RESTARTS_HPP

#include <libcmaes/cmastrategy.hpp>

#endif

namespace libcmaes {

export template <class TCovarianceUpdate, class TGenoPheno>
class IPOPCMAStrategy : public CMAStrategy<TCovarianceUpdate, TGenoPheno> {
public:
    using Base = CMAStrategy<TCovarianceUpdate, TGenoPheno>;

    IPOPCMAStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters)
        : Base(func, parameters) {}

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
        if (this->_solutions._run_status >= 0) return OPTI_SUCCESS;
        return OPTI_ERR_TERMINATION;
    }

    int optimize() {
        return optimize(
            [this](const dMat& candidates, const dMat& phenocandidates) { this->eval(candidates, phenocandidates); },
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
                std::printf("R2RUN f=%.17g evals=%d lambda=%d niter=%d status=%d max=%d\n",
                    this->_solutions.best_candidate().get_fvalue(), this->_nevals, this->_parameters._lambda,
                    this->_niter, this->_solutions._run_status, this->_parameters._max_fevals);
                budgets[1] += this->_solutions._niter * this->_parameters._lambda;
                Base::capture_best_solution(best_run);
            }
            if (restart > 0) {
                r1();
                Base::reset_search_state();
            }
            this->_parameters.set_max_fevals(_max_fevals);
            CMAStrategy<TCovarianceUpdate, TGenoPheno>::optimize(evalf, askf, tellf);
            std::printf("MAINEND restart=%d rng=%u cache=%d %.17g\n", restart,
                this->_esolver.peek_shared_rng(), this->_esolver.normal_cache_flag() ? 1 : 0,
                this->_esolver.normal_cache_value());
            budgets[0] += this->_solutions._niter * this->_parameters._lambda;
            Base::capture_best_solution(best_run);
        }
        this->_solutions = best_run;
        if (this->_solutions._run_status >= 0) return OPTI_SUCCESS;
        return OPTI_ERR_TERMINATION;
    }

    int optimize() {
        return optimize(
            [this](const dMat& candidates, const dMat& phenocandidates) { this->eval(candidates, phenocandidates); },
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
        const int nlambda = static_cast<int>(std::ceil(_lambda_def * ltmp));
        this->_parameters._lambda = nlambda;
        this->_parameters._sigma_init = nsigma;
        this->_parameters.initialize_parameters();
    }

    int _lambda_def = 0;
    int _lambda_l = 0;
    double _sigma_init = 0.0;
    int _max_fevals = -1;
    std::mt19937 _generator;
};

} // namespace libcmaes


