#pragma once
#ifndef LIBCMAES_PWQ_BOUND_STRATEGY_HPP
#define LIBCMAES_PWQ_BOUND_STRATEGY_HPP

#include <libcmaes/eo_matrix.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

namespace libcmaes {

// Penalty-with-quadratic-bounds transform, ported from libcmaes
// (itself based on Hansen's boundary_transformation.c).
class pwqBoundStrategy {
public:
    pwqBoundStrategy() = default;

    pwqBoundStrategy(const double* lbounds, const double* ubounds, const int& dim)
        : _lbounds(dVec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0)),
        _ubounds(dVec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0)) {
        for (int i = 0; i < dim; ++i) {
            _lbounds.dense_data[i] = lbounds[i];
            _ubounds.dense_data[i] = ubounds[i];
        }
        _phenolbounds = _lbounds;
        _phenoubounds = _ubounds;
        initialize_geometry();
    }

    pwqBoundStrategy(const double* lbounds, const double* ubounds,
        const double* plbounds, const double* pubounds, const int& dim)
        : _lbounds(dVec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0)),
        _ubounds(dVec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0)),
        _phenolbounds(dVec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0)),
        _phenoubounds(dVec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0)) {
        for (int i = 0; i < dim; ++i) {
            _lbounds.dense_data[i] = lbounds[i];
            _ubounds.dense_data[i] = ubounds[i];
            _phenolbounds.dense_data[i] = plbounds[i];
            _phenoubounds.dense_data[i] = pubounds[i];
        }
        initialize_geometry();
    }

    ~pwqBoundStrategy() = default;

    void to_f_representation(const dVec& x, dVec& y) const {
        shift_into_feasible(x, y);
        for (int i = 0; i < rows(x); ++i) {
            if (y.dense_data[i] < _lbounds.dense_data[i] + _al.dense_data[i]) {
                const double delta = y.dense_data[i] - (_lbounds.dense_data[i] - _al.dense_data[i]);
                y.dense_data[i] = _lbounds.dense_data[i] + delta * delta / 4.0 / _al.dense_data[i];
            }
            else if (y.dense_data[i] > _ubounds.dense_data[i] - _au.dense_data[i]) {
                const double delta = y.dense_data[i] - (_ubounds.dense_data[i] + _au.dense_data[i]);
                y.dense_data[i] = _ubounds.dense_data[i] - delta * delta / 4.0 / _au.dense_data[i];
            }
        }
    }

    void shift_into_feasible(const dVec& x, dVec& x_s) const {
        x_s = x;
        for (int i = 0; i < rows(x); ++i) {
            const double low = _xlow.dense_data[i];
            const double up = _xup.dense_data[i];
            const double r = _r.dense_data[i];
            if (x_s.dense_data[i] < low) {
                x_s.dense_data[i] += r * (1.0 + static_cast<int>((low - x_s.dense_data[i]) / r));
            }
            if (x_s.dense_data[i] > up) {
                x_s.dense_data[i] -= r * (1.0 + static_cast<int>((x_s.dense_data[i] - up) / r));
            }
            if (x_s.dense_data[i] < _lbounds.dense_data[i] - _al.dense_data[i]) {
                x_s.dense_data[i] += 2.0 * (_lbounds.dense_data[i] - _al.dense_data[i] - x_s.dense_data[i]);
            }
            if (x_s.dense_data[i] > _ubounds.dense_data[i] + _au.dense_data[i]) {
                x_s.dense_data[i] -= 2.0 * (x_s.dense_data[i] - _ubounds.dense_data[i] - _au.dense_data[i]);
            }
        }
    }

    void to_internal_representation(dVec& x, const dVec& y) const {
        x = y;
        for (int i = 0; i < rows(y); ++i) {
            if (x.dense_data[i] < _lbounds.dense_data[i] + _al.dense_data[i]) {
                x.dense_data[i] = (_lbounds.dense_data[i] - _al.dense_data[i]) +
                    2.0 * std::sqrt(_al.dense_data[i] * std::abs(_lbounds.dense_data[i] - x.dense_data[i]));
            }
            else if (x.dense_data[i] > _ubounds.dense_data[i] - _au.dense_data[i]) {
                x.dense_data[i] = (_ubounds.dense_data[i] + _au.dense_data[i]) -
                    2.0 * std::sqrt(_au.dense_data[i] * std::abs(x.dense_data[i] - _ubounds.dense_data[i]));
            }
        }
    }

    double getLBound(const int& k) const { return _lbounds.dense_data[k]; }
    double getUBound(const int& k) const { return _ubounds.dense_data[k]; }
    double getPhenoLBound(const int& k) const { return _phenolbounds.dense_data[k]; }
    double getPhenoUBound(const int& k) const { return _phenoubounds.dense_data[k]; }
    double getAL(const int& k) const { return _al.dense_data[k]; }
    double getAU(const int& k) const { return _au.dense_data[k]; }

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
        _lbounds = filtered(_lbounds);
        _ubounds = filtered(_ubounds);
        _al = filtered(_al);
        _au = filtered(_au);
        _xlow = filtered(_xlow);
        _xup = filtered(_xup);
        _r = filtered(_r);
        _phenolbounds = filtered(_phenolbounds);
        _phenoubounds = filtered(_phenoubounds);
    }

    bool is_id() const { return _id; }

private:
    void initialize_geometry() {
        const int dim = rows(_lbounds);
        _al = zero_vec(dim);
        _au = zero_vec(dim);
        _xlow = zero_vec(dim);
        _xup = zero_vec(dim);
        _r = zero_vec(dim);
        for (int i = 0; i < dim; ++i) {
            const double diff = _ubounds.dense_data[i] - _lbounds.dense_data[i];
            const double half = 0.5 * diff;
            const double al = std::min(half, (1.0 / 20.0) * (1.0 + std::abs(_lbounds.dense_data[i])));
            const double au = std::min(half, (1.0 / 20.0) * (1.0 + std::abs(_ubounds.dense_data[i])));
            _al.dense_data[i] = al;
            _au.dense_data[i] = au;
            _xlow.dense_data[i] = _lbounds.dense_data[i] - 2.0 * al - half;
            _xup.dense_data[i] = _ubounds.dense_data[i] + 2.0 * au + half;
            _r.dense_data[i] = 2.0 * (diff + al + au);
        }
    }

    dVec _lbounds;
    dVec _ubounds;
    dVec _al;
    dVec _au;
    dVec _xlow;
    dVec _xup;
    dVec _r;
    dVec _phenolbounds;
    dVec _phenoubounds;
    bool _id = false;
};

} // namespace libcmaes

#endif // LIBCMAES_PWQ_BOUND_STRATEGY_HPP