#pragma once
#ifndef LIBCMAES_CMAES_HPP
#define LIBCMAES_CMAES_HPP

// libcmaes 0.10 顶层入口（共 5 个头文件：types / state / strategy / surrogates / cmaes）

#include <libcmaes/types.hpp>
#include <libcmaes/state.hpp>
#include <libcmaes/strategy.hpp>

export namespace cma = libcmaes;

export enum {
    CMAES_DEFAULT = 0,
    IPOP_CMAES = 1,
    BIPOP_CMAES = 2,
    aCMAES = 3,
    aIPOP_CMAES = 4,
    aBIPOP_CMAES = 5,
    sepCMAES = 6,
    sepIPOP_CMAES = 7,
    sepBIPOP_CMAES = 8,
    sepaCMAES = 9,
    sepaIPOP_CMAES = 10,
    sepaBIPOP_CMAES = 11,
    VD_CMAES = 12,
    VD_IPOP_CMAES = 13,
    VD_BIPOP_CMAES = 14
};

namespace libcmaes {

export inline const char* version() { return "0.10-port-np-mat"; }

export struct CMARunner {
    template <class TStrategy, class TGenoPheno>
    static CMASolutions run_strategy(const FitFunc& func, CMAParameters<TGenoPheno>& parameters,
        const CMASolutions& start,
        ProgressFunc<CMAParameters<TGenoPheno>, CMASolutions> progress,
        GradFunc gradient,
        PlotFunc<CMAParameters<TGenoPheno>, CMASolutions> plot) {
        const bool is_fresh = (start.cov().size() == 0 && start.sepcov().size() == 0);
        ESOptimizer<TStrategy, CMAParameters<TGenoPheno>, CMASolutions> optimizer = is_fresh
            ? ESOptimizer<TStrategy, CMAParameters<TGenoPheno>, CMASolutions>(func, parameters)
            : ESOptimizer<TStrategy, CMAParameters<TGenoPheno>, CMASolutions>(func, parameters, start);
        if (progress) optimizer.set_progress_func(progress);
        if (gradient) optimizer.set_gradient_func(gradient);
        if (plot) optimizer.set_plot_func(plot);
        optimizer.optimize();
        return optimizer.get_solutions();
    }
};

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
CMASolutions cmaes(const FitFunc& func, CMAParameters<TGenoPheno>& parameters,
    ProgressFunc<CMAParameters<TGenoPheno>, CMASolutions> progress = nullptr,
    GradFunc gradient = nullptr,
    const CMASolutions& solutions = CMASolutions(),
    PlotFunc<CMAParameters<TGenoPheno>, CMASolutions> plot = nullptr) {
    const int algorithm = parameters.get_algo();
    parameters.set_algo(algorithm);

    if (algorithm >= sepCMAES && algorithm <= sepaBIPOP_CMAES) {
        if (!parameters.is_sep()) parameters.set_sep();
    }
    if (algorithm >= VD_CMAES && algorithm <= VD_BIPOP_CMAES) {
        if (!parameters.is_vd()) parameters.set_vd();
    }

    using vanilla = CMAStrategy<CovarianceUpdate, TGenoPheno>;
    using active = CMAStrategy<ACovarianceUpdate, TGenoPheno>;
    using vdcma = CMAStrategy<VDCMAUpdate, TGenoPheno>;
    using ipop_vanilla = IPOPCMAStrategy<CovarianceUpdate, TGenoPheno>;
    using ipop_active = IPOPCMAStrategy<ACovarianceUpdate, TGenoPheno>;
    using ipop_vdcma = IPOPCMAStrategy<VDCMAUpdate, TGenoPheno>;
    using bipop_vanilla = BIPOPCMAStrategy<CovarianceUpdate, TGenoPheno>;
    using bipop_active = BIPOPCMAStrategy<ACovarianceUpdate, TGenoPheno>;
    using bipop_vdcma = BIPOPCMAStrategy<VDCMAUpdate, TGenoPheno>;

    switch (algorithm) {
    case CMAES_DEFAULT:
    case sepCMAES:
        return CMARunner::run_strategy<vanilla>(func, parameters, solutions, progress, gradient, plot);
    case IPOP_CMAES:
    case sepIPOP_CMAES:
        return CMARunner::run_strategy<ipop_vanilla>(func, parameters, solutions, progress, gradient, plot);
    case BIPOP_CMAES:
    case sepBIPOP_CMAES:
        return CMARunner::run_strategy<bipop_vanilla>(func, parameters, solutions, progress, gradient, plot);
    case aCMAES:
    case sepaCMAES:
        return CMARunner::run_strategy<active>(func, parameters, solutions, progress, gradient, plot);
    case aIPOP_CMAES:
    case sepaIPOP_CMAES:
        return CMARunner::run_strategy<ipop_active>(func, parameters, solutions, progress, gradient, plot);
    case aBIPOP_CMAES:
    case sepaBIPOP_CMAES:
        return CMARunner::run_strategy<bipop_active>(func, parameters, solutions, progress, gradient, plot);
    case VD_CMAES:
        return CMARunner::run_strategy<vdcma>(func, parameters, solutions, progress, gradient, plot);
    case VD_IPOP_CMAES:
        return CMARunner::run_strategy<ipop_vdcma>(func, parameters, solutions, progress, gradient, plot);
    case VD_BIPOP_CMAES:
        return CMARunner::run_strategy<bipop_vdcma>(func, parameters, solutions, progress, gradient, plot);
    default:
        return CMARunner::run_strategy<vanilla>(func, parameters, solutions, progress, gradient, plot);
    }
}

} // namespace libcmaes

#include <libcmaes/surrogates.hpp>

namespace libcmaes {

export template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
CMASolutions surrcmaes(FitFunc& func, CMAParameters<TGenoPheno>& parameters) {
    ESOptimizer<RSVMSurrogateStrategy<CMAStrategy, CovarianceUpdate, TGenoPheno>,
        CMAParameters<TGenoPheno>, CMASolutions> optimizer(func, parameters);
    optimizer.optimize();
    return optimizer.get_solutions();
}

} // namespace libcmaes

#endif // LIBCMAES_CMAES_HPP
