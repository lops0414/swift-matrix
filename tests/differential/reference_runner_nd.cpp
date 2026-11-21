#include <libcmaes/cmaes.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    const int dim = argc > 1 ? std::atoi(argv[1]) : 3;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 10;
    std::vector<double> x0(static_cast<std::size_t>(dim), 0.0);
    for (int i = 0; i < dim; ++i) x0[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 3.0 : -2.0;
    libcmaes::FitFunc sphere = [](const double* x, const int& n) {
        double s = 0.0; for (int i = 0; i < n; ++i) s += x[i] * x[i]; return s;
    };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 20, 12345);
    parameters.set_max_fevals(1000000);
    parameters.set_max_iter(iterations);
    const libcmaes::CMASolutions solutions = libcmaes::cmaes(sphere, parameters);
    std::printf("{\"dim\": %d, \"f\": %.17g, \"x0\": %.17g, \"evals\": %d, \"iters\": %d, \"status\": %d}\n",
        dim, solutions.best_candidate().get_fvalue(), solutions.best_candidate().get_x_dvec()(0),
        solutions.fevals(), solutions.niter(), solutions.run_status());
    return 0;
}
