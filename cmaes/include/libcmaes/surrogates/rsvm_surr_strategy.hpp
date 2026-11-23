#pragma once
#ifndef LIBCMAES_RSVM_SURR_STRATEGY_HPP
#define LIBCMAES_RSVM_SURR_STRATEGY_HPP

#include <libcmaes/surrogatestrategy.h>
#include <libcmaes/surrogates/rankingsvm.hpp>

namespace libcmaes {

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
        : RSVMSurrogateStrategy(func, parameters, CMASolutions()) {}

    RSVMSurrogateStrategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters, const CMASolutions& solutions)
        : SurrogateStrategy<TStrategy, TCovarianceUpdate, TGenoPheno>(func, parameters, solutions) {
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
    this->_l = static_cast<int>(std::floor(30.0 * std::sqrt(static_cast<double>(parameters._dim))));
    }

    ~RSVMSurrogateStrategy() = default;

    bool do_train() const {
        return (this->_niter == 0 || this->_niter % this->_nsteps == 0) &&
            static_cast<int>(this->_tset.size()) >= this->_l;
    }

    void eval(const dMat& candidates, const dMat& phenocandidates) {
        if (!this->_exploit || this->_niter % this->_nsteps == 0 ||
            static_cast<int>(this->_tset.size()) < this->_l) {
            TStrategy<TCovarianceUpdate, TGenoPheno>::eval(candidates, phenocandidates);
            for (int i = 0; i < static_cast<int>(this->_solutions.size()); ++i)
                this->add_to_training_set(this->_solutions._candidates.at(static_cast<std::size_t>(i)));
        }
        else {
            for (int col = 0; col < cols(candidates); ++col) {
                this->_solutions._candidates.at(static_cast<std::size_t>(col)).set_x(column(candidates, col));
            }
            this->predict(this->_solutions._candidates, this->_solutions._csqinv);
        }
    }

    void tell() {
        TStrategy<TCovarianceUpdate, TGenoPheno>::tell();
        if (do_train()) {
            this->train(this->_tset, this->_solutions._csqinv);
        }
    }

    int optimize() {
        return TStrategy<TCovarianceUpdate, TGenoPheno>::optimize(
            [this](const dMat& candidates, const dMat& phenocandidates) { this->eval(candidates, phenocandidates); },
            [this]() { return this->ask(); },
            [this]() { this->tell(); });
    }

    RankingSVM<RBFKernel> _rsvm;
    int _rsvm_iter = 1000000;
};

} // namespace libcmaes

#endif
