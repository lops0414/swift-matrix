#include <libcmaes/cmaes.h>
#include <libcmaes/surrcmaes.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    const int dim = argc > 1 ? std::atoi(argv[1]) : 3;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 10;
    const int algorithm = argc > 3 ? std::atoi(argv[3]) : 0;
    std::vector<double> x0(static_cast<std::size_t>(dim), 0.0);
    for (int i = 0; i < dim; ++i) x0[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 3.0 : -2.0;
    libcmaes::FitFunc sphere = [](const double* x, const int& n) {
        double s = 0.0; for (int i = 0; i < n; ++i) s += x[i] * x[i]; return s;
    };
    const int lambda = argc > 5 ? std::atoi(argv[5]) : 20;
    const double sigma = argc > 6 ? std::atof(argv[6]) : 0.5;
    libcmaes::CMAParameters<> parameters(x0, sigma, lambda, 12345);
    parameters.set_max_fevals(1000000);
    parameters.set_max_iter(iterations);
    parameters.set_algo(algorithm);
    if (argc > 4) parameters.set_restarts(std::atoi(argv[4]));
    const bool surrogate = argc > 7 && std::atoi(argv[7]) != 0;
    const libcmaes::CMASolutions solutions = surrogate ? libcmaes::surrcmaes(sphere, parameters) : libcmaes::cmaes(sphere, parameters);
    if (algorithm < 6 || algorithm > 11) {
        if (algorithm < 12) {
            const auto cov = solutions.cov();
            std::fprintf(stderr, "COV %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                cov(0,0), cov(0,1), cov(0,2), cov(1,0), cov(1,1), cov(1,2), cov(2,0), cov(2,1), cov(2,2));
        }
    }
    std::printf("{\"dim\": %d, \"f\": %.17g, \"x0\": %.17g, \"evals\": %d, \"iters\": %d, \"status\": %d}\n",
        dim, solutions.best_candidate().get_fvalue(), solutions.best_candidate().get_x_dvec()(0),
        solutions.fevals(), solutions.niter(), solutions.run_status());
    const auto xm = solutions.xmean();
    auto rngcopy = Eigen::internal::scalar_normal_dist_op<double>::rng;
    std::printf("XM %.17g %.17g %.17g SIG %.17g RNGEND %u\n", xm(0), xm(1), xm(2), solutions.sigma(), rngcopy());
    std::printf("SCOUNT %d\\n", Eigen::EigenMultivariateNormal<double>::sample_calls);
    std::printf("NCOUNT %d\\n", Eigen::internal::scalar_normal_dist_op<double>::normal_calls);
    std::printf("CACHE %d %.17g\\n", Eigen::internal::scalar_normal_dist_op<double>::has_cache ? 1 : 0, (double)Eigen::internal::scalar_normal_dist_op<double>::cached);
    return 0;
}