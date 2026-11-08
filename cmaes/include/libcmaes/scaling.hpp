#pragma once
#ifndef LIBCMAES_SCALING_HPP
#define LIBCMAES_SCALING_HPP

#include <libcmaes/eo_matrix.hpp>

#include <cmath>
#include <limits>
#include <set>
#include <vector>

namespace libcmaes {

class NoScalingStrategy {
public:
    NoScalingStrategy() = default;

    NoScalingStrategy(const double* lbounds, const double* ubounds, const int& dim) {
        (void)lbounds;
        (void)ubounds;
        (void)dim;
    }

    ~NoScalingStrategy() = default;

    void scale_to_internal(dVec& x, const dVec& y) const { x = y; }
    void scale_to_f(const dVec& x, dVec& y) const { y = x; }
    void remove_dimensions(const std::vector<int>& indices) { (void)indices; }
    bool is_id() const { return _id; }

private:
    bool _id = true;

public:
    double _intmin = -std::numeric_limits<double>::max();
    double _intmax = std::numeric_limits<double>::max();
};

class linScalingStrategy {
public:
    linScalingStrategy()
        : _scaling(constant_vec(1, 1.0)), _shift(zero_vec(1)), _id(true) {}

    linScalingStrategy(const double* lbounds, const double* ubounds, const int& dim)
        : _id(false) {
        compute_scaling(lbounds, ubounds, dim);
    }

    linScalingStrategy(const dVec& scaling, const dVec& shift)
        : _scaling(scaling), _shift(shift), _id(false) {}

    ~linScalingStrategy() = default;

    void compute_scaling(const double* lbounds, const double* ubounds, const int& dim) {
        _scaling = zero_vec(dim);
        _shift = zero_vec(dim);
        for (int i = 0; i < dim; ++i) {
            const double lower = lbounds[i];
            const double upper = ubounds[i];
            double denominator = upper - lower;
            denominator = std::min(denominator, std::numeric_limits<double>::max());
            const double scale = (_intmax - _intmin) / denominator;
            _scaling.dense_data[i] = scale;
            _shift.dense_data[i] = _intmax - scale * upper;
        }
    }

    void scale_to_internal(dVec& x, const dVec& y) const {
        x = dVec(y * _scaling + _shift);
    }

    void scale_to_f(const dVec& x, dVec& y) const {
        y = dVec((x - _shift) / _scaling);
    }

    bool is_id() const { return _id; }

    void remove_dimensions(const std::vector<int>& indices) {
        const std::set<int> removed(indices.begin(), indices.end());
        auto filtered = [&](const dVec& source) {
            dVec result = zero_vec(rows(source) - static_cast<int>(removed.size()));
            int cursor = 0;
            for (int i = 0; i < rows(source); ++i) {
                if (removed.count(i) == 0) result.dense_data[cursor++] = source.dense_data[i];
            }
            return result;
        };
        _scaling = filtered(_scaling);
        _shift = filtered(_shift);
    }

public:
    double _intmin = 0.0;
    double _intmax = 10.0;
    dVec _scaling;
    dVec _shift;
    bool _id = true;
};

} // namespace libcmaes

#endif // LIBCMAES_SCALING_HPP