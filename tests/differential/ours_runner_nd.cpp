import std;
import np;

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
    if ((algorithm < 6 || algorithm > 11) && algorithm < 12) {
        const auto& cov = solutions._cov;
        std::printf("COV %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
            cov.dense_data[0], cov.dense_data[1], cov.dense_data[2], cov.dense_data[3], cov.dense_data[4],
            cov.dense_data[5], cov.dense_data[6], cov.dense_data[7], cov.dense_data[8]);
    }
    std::printf("{\"dim\": %d, \"f\": %.17g, \"x0\": %.17g, \"evals\": %d, \"iters\": %d, \"status\": %d}\n",
        dim, solutions.best_candidate().get_fvalue(), solutions.best_candidate().get_x_dvec().dense_data[0],
        solutions.fevals(), solutions.niter(), solutions.run_status());
    const auto& xm = solutions._xmean;
    std::printf("XM %.17g %.17g %.17g SIG %.17g RNGEND %u\n", xm.dense_data[0], xm.dense_data[1], xm.dense_data[2], solutions._sigma,
        libcmaes::EigenMultivariateNormal::peek_shared_rng());
    std::printf("SCOUNT %d\\n", libcmaes::EigenMultivariateNormal::sample_call_count());
    std::printf("NCOUNT %d\\n", libcmaes::EigenMultivariateNormal::normal_call_count());
    std::printf("CACHE %d %.17g\\n", libcmaes::EigenMultivariateNormal::normal_cache_flag() ? 1 : 0, libcmaes::EigenMultivariateNormal::normal_cache_value());
    return 0;
}