#pragma once
#ifndef LIBCMAES_NOBOUNDSTRATEGY_HPP
#define LIBCMAES_NOBOUNDSTRATEGY_HPP

#include <libcmaes/eo_matrix.hpp>

#include <limits>
#include <vector>

namespace libcmaes {

class NoBoundStrategy {
public:
    NoBoundStrategy(const double* lbounds = nullptr, const double* ubounds = nullptr, const int dim = 0) {
        (void)lbounds;
        (void)ubounds;
        (void)dim;
    }

    NoBoundStrategy(const double* lbounds, const double* ubounds,
        const double* plbounds, const double* pubounds, const int dim = 0) {
        (void)lbounds;
        (void)ubounds;
        (void)plbounds;
        (void)pubounds;
        (void)dim;
    }

    ~NoBoundStrategy() = default;

    void to_f_representation(const dVec& x, dVec& y) const { y = x; }
    void to_internal_representation(dVec& x, const dVec& y) const { x = y; }
    void shift_into_feasible(const dVec& x, dVec& x_s) const { x_s = x; }

    void remove_dimensions(const std::vector<int>& indices) { (void)indices; }

    bool is_id() const { return _id; }

    double getLBound(const int& k) const {
        (void)k;
        return -std::numeric_limits<double>::max();
    }
    double getUBound(const int& k) const {
        (void)k;
        return std::numeric_limits<double>::max();
    }
    double getPhenoLBound(const int& k) const {
        (void)k;
        return -std::numeric_limits<double>::max();
    }
    double getPhenoUBound(const int& k) const {
        (void)k;
        return std::numeric_limits<double>::max();
    }

private:
    bool _id = true;
};

} // namespace libcmaes

#endif // LIBCMAES_NOBOUNDSTRATEGY_HPP