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
            std::printf("TRAIN dims %zu %zu cov %.17g %.17g %.17g f", x.shape[0], x.shape[1],
                covariance.dense_data[0], covariance.dense_data[4], covariance.dense_data[8]);
            for (int i = 0; i < 3 && i < static_cast<int>(fvalues.size()); ++i) std::printf(" %.17g", fvalues.dense_data[i]);
            std::printf(" x");
            for (std::size_t r = 0; r < x.shape[0]; ++r)
                for (std::size_t c = 0; c < 2 && c < x.shape[1]; ++c) std::printf(" %.17g", x.dense_data[r * x.shape[1] + c]);
            std::printf("\n");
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
            this->_parameters._lambda = _prelambda;
            dMat population = TStrategy<TCovarianceUpdate, TGenoPheno>::ask();
            const auto& lm = this->_esolver.mean();
            const auto& lt = this->_esolver.transform();
            std::printf("LASK n=%g rng=%u cache=%d %.17g x %.17g %.17g %.17g mean %.17g %.17g %.17g sig %.17g tr %.17g %.17g %.17g\n", _prelambda,
                EigenMultivariateNormal::peek_shared_rng(), EigenMultivariateNormal::normal_cache_flag() ? 1 : 0, EigenMultivariateNormal::normal_cache_value(),
                population.dense_data[0], population.dense_data[1], population.dense_data[2],
                lm.dense_data[0], lm.dense_data[1], lm.dense_data[2], this->_solutions._sigma,
                lt.dense_data[0], lt.dense_data[4], lt.dense_data[8]);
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
            for (int i = 0; i < static_cast<int>(this->_solutions.size()); ++i)
                this->add_to_training_set(this->_solutions._candidates.at(static_cast<std::size_t>(i)));
        }
    }

    void pre_selection_eval(const dMat& candidates) {
        std::printf("TSET n=%zu", this->_tset.size());
        for (std::size_t ti = 0; ti < this->_tset.size() && ti < 5; ++ti)
            std::printf(" %.17g", this->_tset.at(ti).get_fvalue());
        std::printf("\n");
        auto& solutions = this->_solutions;
        solutions._candidates.clear();
        for (int col = 0; col < cols(candidates); ++col)
            solutions._candidates.push_back(Candidate(0.0, column(candidates, col)));
        this->predict(solutions._candidates, solutions._csqinv);
        solutions.sort_candidates();

        std::vector<Candidate> selected;
        std::unordered_set<int> used;
        selected.push_back(solutions._candidates.at(0));
        selected.at(0).set_rank(0);
        used.insert(0);
        while (static_cast<int>(selected.size()) < this->_parameters._lambda) {
            const double draw = _prelambda * std::fabs(_norm_sel0(_gen0));
            const int rank = static_cast<int>(std::floor(draw));
            if (rank < static_cast<int>(solutions._candidates.size()) && used.find(rank) == used.end()) {
                used.insert(rank);
                solutions._candidates.at(static_cast<std::size_t>(rank)).set_rank(rank);
                selected.push_back(solutions._candidates.at(static_cast<std::size_t>(rank)));
            }
        }
        std::sort(selected.begin(), selected.end(),
            [](const Candidate& lhs, const Candidate& rhs) { return lhs.get_fvalue() < rhs.get_fvalue(); });
        std::printf("\n");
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
            const double draw = std::fabs(_norm_sel1(_gen1));
            const int rank = static_cast<int>(std::floor(this->_parameters._lambda * draw));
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
        std::printf("\n");
        std::printf("SEL2");
        for (const auto& candidate : test_set) std::printf(" (%d,%.17g)", candidate.get_rank(), candidate.get_fvalue());
        std::printf("\n");
        for (std::size_t i = 1; i < selected.size(); ++i)
            if (used.find(static_cast<int>(i)) == used.end())
                selected.at(i).set_fvalue(std::numeric_limits<double>::max());
        std::sort(selected.begin(), selected.end(), [](const Candidate& lhs, const Candidate& rhs) {
            if (lhs.get_fvalue() < rhs.get_fvalue()) return true;
            if (lhs.get_fvalue() == rhs.get_fvalue()) return lhs.get_rank() < rhs.get_rank();
            return false;
        });
        this->set_test_error(this->compute_error(test_set, solutions._csqinv));
        solutions._candidates = selected;
    }

    void tell() {
        if (!this->_exploit || static_cast<int>(this->_tset.size()) < this->_l)
            this->_solutions.sort_candidates();
        this->_solutions.update_best_candidates();
        TCovarianceUpdate::update(this->_parameters, this->_esolver, this->_solutions);
        if (!this->_parameters.is_sep() && !this->_parameters.is_vd())
            this->_solutions.update_eigenv(this->_esolver.eigenvalues(), this->_esolver.eigenvectors());
        else
            this->_solutions.update_eigenv(this->_solutions._sepcov, constant_vec(this->_parameters._dim, 1.0));
        std::printf("TELL xm %.17g %.17g %.17g sig %.17g cand", this->_solutions._xmean.dense_data[0],
            this->_solutions._xmean.dense_data[1], this->_solutions._xmean.dense_data[2], this->_solutions._sigma);
        for (int ci = 0; ci < static_cast<int>(this->_solutions._candidates.size()) && ci < 6; ++ci)
            std::printf(" %.17g", this->_solutions._candidates.at(static_cast<std::size_t>(ci)).get_fvalue());
        std::printf("\n");
        if (do_train()) this->train(this->_tset, this->_solutions._csqinv);
    }

    int optimize() {
        return TStrategy<TCovarianceUpdate, TGenoPheno>::optimize(
            [this](const dMat& candidates, const dMat& phenocandidates) { this->eval(candidates, phenocandidates); },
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

#endif
