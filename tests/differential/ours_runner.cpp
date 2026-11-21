import std;
import np;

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
        solutions._xmean.dense_data[0], solutions._xmean.dense_data[1], solutions._sigma,
        solutions._cov.dense_data[0], solutions._cov.dense_data[1], solutions._cov.dense_data[2], solutions._cov.dense_data[3]);
    std::printf("{\"f\": %.17g, \"x0\": %.17g, \"x1\": %.17g, \"evals\": %d, \"iters\": %d, \"status\": %d}\n",
        solutions.best_candidate().get_fvalue(),
        solutions.best_candidate().get_x_dvec().dense_data[0],
        solutions.best_candidate().get_x_dvec().dense_data[1],
        solutions.fevals(), solutions.niter(), solutions.run_status());
    return 0;
}
