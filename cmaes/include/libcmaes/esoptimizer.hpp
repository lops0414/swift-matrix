#pragma once
#ifndef LIBCMAES_ESOPTIMIZER_HPP
#define LIBCMAES_ESOPTIMIZER_HPP

#include <libcmaes/esostrategy.hpp>

#include <chrono>

namespace libcmaes {

template <class TESOStrategy, class TParameters, class TSolutions = CMASolutions>
class ESOptimizer : public TESOStrategy {
public:
    ESOptimizer() = default;

    ESOptimizer(const FitFunc& func, TParameters& parameters)
        : TESOStrategy(func, parameters) {}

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

#endif // LIBCMAES_ESOPTIMIZER_HPP