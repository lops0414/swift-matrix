import std;
import np;

int main() {
    np::Mat<double> values = { 1.0, 2.0, 3.0, 4.0 };
    const np::Mat<double> sines = np::compat::sin(values);
    if (sines.size() != 4) return 1;
    if (np::compat::sum(values) != 10.0) return 2;

    np::Mat<double> matrix = { { 4.0, 1.0 }, { 1.0, 3.0 } };
    const auto eigen = np::compat::eigh(matrix);
    if (eigen.values.size() != 2) return 3;

    std::vector<double> x0 = { 3.0, -2.0, 1.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.4, 12, 2024);
    libcmaes::FitFunc sphere = [](const double* x, const int n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += x[i] * x[i];
        return sum;
        };
    parameters.set_max_fevals(1500);
    const libcmaes::CMASolutions solutions = libcmaes::cmaes(sphere, parameters);
    if (solutions.best_candidate().get_fvalue() > 1e-6) return 4;

    return 0;
}