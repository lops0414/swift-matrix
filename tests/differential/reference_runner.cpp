#include <libcmaes/cmaes.h>
#include <cstdio>
#include <vector>
#include <cstdlib>

int main(int argc, char** argv) {
    libcmaes::FitFunc sphere = [](const double* x, const int& n) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += x[i] * x[i];
        return s;
    };
    std::vector<double> x0 = { 3.0, -2.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 20, 12345);
    parameters.set_max_fevals(100000); parameters.set_max_iter(std::atoi(argv[1]));
    const libcmaes::CMASolutions solutions = libcmaes::cmaes(sphere, parameters);
    std::printf("DBG xm %.17g %.17g sig %.17g cov %.17g %.17g %.17g %.17g\n",
        solutions.xmean()(0), solutions.xmean()(1), solutions.sigma(),
        solutions.cov()(0,0), solutions.cov()(0,1), solutions.cov()(1,0), solutions.cov()(1,1));
    std::printf("{\"f\": %.17g, \"x0\": %.17g, \"x1\": %.17g, \"evals\": %d, \"iters\": %d, \"status\": %d}\n",
        solutions.best_candidate().get_fvalue(),
        solutions.best_candidate().get_x_dvec()(0),
        solutions.best_candidate().get_x_dvec()(1),
        solutions.fevals(), solutions.niter(), solutions.run_status());
    return 0;
}
