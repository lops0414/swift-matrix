#pragma once
#ifndef LIBCMAES_ERRSTATS_H
#define LIBCMAES_ERRSTATS_H

#include <libcmaes/pli.h>
#include <libcmaes/cmaparameters.hpp>
#include <libcmaes/cmasolutions.hpp>

namespace libcmaes {

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
class errstats {
public:
    static pli profile_likelihood(FitFunc& func,
        const CMAParameters<TGenoPheno>& parameters,
        CMASolutions& solutions,
        int k,
        bool curve = false,
        int samplesize = 10,
        double fup = 0.1,
        double delta = 0.1,
        int maxiters = 10000) {
        (void)curve;
        (void)delta;
        (void)maxiters;
        const int dimension = parameters._dim;
        const Candidate best = solutions.best_candidate();
        dVec center = best.get_x_dvec();
        const double center_value = best.get_fvalue();
        pli result(k, samplesize, dimension, center, center_value, fup, delta);
        const double step = std::max(std::abs(center[k]) * 0.1, 1e-3);
        for (int i = 1; i <= samplesize; ++i) {
            for (int direction : { -1, 1 }) {
                dVec point = center;
                point.dense_data[static_cast<std::size_t>(k)] += direction * step * static_cast<double>(i);
                const double value = func(point.dense_data.data(), dimension);
                const std::size_t index = static_cast<std::size_t>(
                    direction < 0 ? samplesize - i : samplesize + i);
                result._fvaluem[index] = value;
                for (int column = 0; column < dimension; ++column) {
                    result._xm.dense_data[index * static_cast<std::size_t>(dimension) + static_cast<std::size_t>(column)] =
                        point.dense_data[static_cast<std::size_t>(column)];
                }
                result._err[index] = 1;
            }
        }
        result.setErrMinMax();
        return result;
    }

    static CMASolutions optimize_vpk(FitFunc& func,
        const CMAParameters<TGenoPheno>& parameters,
        const CMASolutions& start,
        const std::vector<int>& k,
        const std::vector<double>& values,
        const dVec& x,
        bool verbose = false,
        bool fresh = false) {
        CMASolutions result = start;
        for (std::size_t i = 0; i < k.size() && i < values.size(); ++i) {
            result = optimize_pk(func, parameters, result, k[i], values[i], x, verbose, fresh);
        }
        return result;
    }

    static contour contour_points(FitFunc& func, int px, int py, int npoints,
        double fup, const CMAParameters<TGenoPheno>& parameters,
        CMASolutions& solutions, double delta = 0.1, int maxiters = 10000) {
        contour result;
        pli x_profile = profile_likelihood(func, parameters, solutions, px, false, 10, fup, delta, maxiters);
        pli y_profile = profile_likelihood(func, parameters, solutions, py, false, 10, fup, delta, maxiters);
        const std::pair<double, double> x_bounds = x_profile._minmax;
        const std::pair<double, double> y_bounds = y_profile._minmax;
        const double center_x = 0.5 * (x_bounds.first + x_bounds.second);
        const double center_y = 0.5 * (y_bounds.first + y_bounds.second);
        const double radius_x = 0.5 * (x_bounds.second - x_bounds.first);
        const double radius_y = 0.5 * (y_bounds.second - y_bounds.first);
        const int count = std::max(npoints, 4);
        for (int i = 0; i < count; ++i) {
            const double angle = 2.0 * std::numbers::pi_v<double> * static_cast<double>(i) / static_cast<double>(count);
            result.add_point(center_x + radius_x * std::cos(angle),
                center_y + radius_y * std::sin(angle));
        }
        return result;
    }
    static CMASolutions optimize_pk(FitFunc& func,
        const CMAParameters<TGenoPheno>& parameters,
        const CMASolutions& start,
        int k,
        double value,
        dVec& x,
        bool verbose = false,
        bool fresh = false,
        int maxiters = 10000) {
        (void)verbose;
        (void)fresh;
        CMAParameters<TGenoPheno> local = parameters;
        local.set_max_iter(maxiters);
        FitFunc fixed = [&func, k, value](const double* point, const int& dimension) {
            dVec adjusted(point, static_cast<std::size_t>(dimension));
            adjusted.dense_data[static_cast<std::size_t>(k)] = value;
            return func(adjusted.dense_data.data(), dimension);
        };
        return cmaes<TGenoPheno>(fixed, local, nullptr, nullptr, start, nullptr);
    }
};

} // namespace libcmaes

#endif