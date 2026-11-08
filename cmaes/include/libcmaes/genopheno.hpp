#pragma once
#ifndef LIBCMAES_GENOPHENO_HPP
#define LIBCMAES_GENOPHENO_HPP

#include <libcmaes/noboundstrategy.hpp>
#include <libcmaes/pwq_bound_strategy.hpp>
#include <libcmaes/scaling.hpp>

#include <functional>
#include <vector>

namespace libcmaes {

using TransFunc = std::function<void(const double*, double*, const int&)>;

template <class TBoundStrategy = NoBoundStrategy, class TScalingStrategy = NoScalingStrategy>
class GenoPheno {
public:
    GenoPheno() : _id(true) {}

    GenoPheno(TransFunc& genof, TransFunc& phenof)
        : _genof(genof), _phenof(phenof), _id(false) {}

    GenoPheno(const double* lbounds, const double* ubounds, const int& dim)
        : _boundstrategy(lbounds, ubounds, dim), _id(true),
        _scalingstrategy(lbounds, ubounds, dim) {
        if (_scalingstrategy.is_id()) {
            _boundstrategy = TBoundStrategy(lbounds, ubounds, dim);
        }
        else {
            std::vector<double> lb(static_cast<std::size_t>(dim), _scalingstrategy._intmin);
            std::vector<double> ub(static_cast<std::size_t>(dim), _scalingstrategy._intmax);
            _boundstrategy = TBoundStrategy(lb.data(), ub.data(), lbounds, ubounds, dim);
        }
    }

    GenoPheno(TransFunc& genof, TransFunc& phenof,
        const double* lbounds, const double* ubounds, const int& dim)
        : _boundstrategy(lbounds, ubounds, dim), _genof(genof), _phenof(phenof), _id(false),
        _scalingstrategy(lbounds, ubounds, dim) {
        if (_scalingstrategy.is_id()) {
            _boundstrategy = TBoundStrategy(lbounds, ubounds, dim);
        }
        else {
            std::vector<double> lb(static_cast<std::size_t>(dim), _scalingstrategy._intmin);
            std::vector<double> ub(static_cast<std::size_t>(dim), _scalingstrategy._intmax);
            _boundstrategy = TBoundStrategy(lb.data(), ub.data(), lbounds, ubounds, dim);
        }
    }

    GenoPheno(const dVec& scaling, const dVec& shift,
        const double* lbounds = nullptr, const double* ubounds = nullptr)
        : _id(true) {
        if constexpr (requires { TScalingStrategy(scaling, shift); }) {
            _scalingstrategy = TScalingStrategy(scaling, shift);
        }
        else {
            (void)scaling;
            (void)shift;
        }
        (void)lbounds;
        (void)ubounds;
    }

    ~GenoPheno() = default;

    // A single entry point handles both dVec (rank 1) and dMat (rank 2), because
    // both aliases are np::Mat<double> in this port.
    dMat pheno(const dMat& candidates) const {
        if (candidates.ndim() <= 1) return pheno_vector(candidates);
        dMat result = candidates;
        for (int col = 0; col < cols(result); ++col) {
            set_column(result, col, pheno_vector(column(result, col)));
        }
        return result;
    }

    dMat geno(const dMat& candidates) const {
        if (candidates.ndim() <= 1) return geno_vector(candidates);
        dMat result = candidates;
        for (int col = 0; col < cols(result); ++col) {
            set_column(result, col, geno_vector(column(result, col)));
        }
        return result;
    }

    TBoundStrategy get_boundstrategy() const { return _boundstrategy; }
    TBoundStrategy& get_boundstrategy_ref() { return _boundstrategy; }
    TScalingStrategy get_scalingstrategy() const { return _scalingstrategy; }

    void remove_dimensions(const std::vector<int>& indices) {
        if (!_scalingstrategy.is_id()) _scalingstrategy.remove_dimensions(indices);
        if (!_boundstrategy.is_id()) _boundstrategy.remove_dimensions(indices);
    }

private:
    dVec pheno_vector(const dVec& candidate) const {
        dVec source = candidate;
        if (!_id) {
            dVec transformed = zero_vec(rows(candidate));
            _phenof(candidate.dense_data.data(), transformed.dense_data.data(), rows(candidate));
            source = transformed;
        }
        dVec bounded = zero_vec(rows(source));
        _boundstrategy.to_f_representation(source, bounded);
        if (!_scalingstrategy.is_id()) {
            dVec scaled = zero_vec(rows(bounded));
            _scalingstrategy.scale_to_f(bounded, scaled);
            return scaled;
        }
        return bounded;
    }

    dVec geno_vector(const dVec& candidate) const {
        dVec source = candidate;
        if (!_scalingstrategy.is_id()) {
            dVec unscaled = zero_vec(rows(candidate));
            _scalingstrategy.scale_to_internal(unscaled, candidate);
            source = unscaled;
        }
        dVec bounded = zero_vec(rows(source));
        _boundstrategy.to_internal_representation(bounded, source);
        if (!_id) {
            dVec transformed = zero_vec(rows(bounded));
            _genof(bounded.dense_data.data(), transformed.dense_data.data(), rows(bounded));
            return transformed;
        }
        return bounded;
    }

    TBoundStrategy _boundstrategy;
    TransFunc _genof;
    TransFunc _phenof;
    bool _id = false;
    TScalingStrategy _scalingstrategy;
};

} // namespace libcmaes

#endif // LIBCMAES_GENOPHENO_HPP