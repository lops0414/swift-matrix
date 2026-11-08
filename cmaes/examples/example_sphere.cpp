#include <libcmaes/cmaes.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <vector>

int main() {
    std::vector<double> x0 = { 4.0, -3.0, 2.0, 1.0, -1.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 24, 20240917);
    parameters.set_algo(aCMAES);
    parameters.set_max_fevals(5000);

    libcmaes::FitFunc sphere = [](const double* x, const int n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += x[i] * x[i];
        return sum;
    };

    utils::console("running active CMA-ES on a 5-D sphere ...\n").wait();
    const libcmaes::CMASolutions solutions = libcmaes::cmaes(sphere, parameters);
    const libcmaes::Candidate best = solutions.best_candidate();

    utils::console("best f-value = {:.12g}\n", best.get_fvalue()).wait();
    utils::console("iterations = {}, evaluations = {}, status = {}\n",
        solutions.niter(), solutions.fevals(), solutions.run_status()).wait();

    aver::verify(best.get_fvalue() < 1e-6, "example must converge on the sphere");
    aver::verify(solutions.fevals() > 0, "example must count function evaluations");
    return 0;
}