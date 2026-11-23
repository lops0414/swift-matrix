import std;
import np;

int main() {
    const int dim = 3, n = 6;
    libcmaes::dMat x(std::vector<std::size_t>{ dim, n }, 0.0);
    const double values[18] = {
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
        0.5, 1.5, 2.5, 3.5, 4.5, 5.5,
        0.0, 0.5, 1.0, 1.5, 2.0, 2.5 };
    for (int i = 0; i < 18; ++i) x.dense_data[i] = values[i];
    libcmaes::dMat cov(std::vector<std::size_t>{ dim, dim }, 0.0);
    for (int i = 0; i < dim; ++i) cov.dense_data[i * dim + i] = 1.0;
    libcmaes::dVec mean(std::vector<std::size_t>{ dim }, 0.0);
    libcmaes::RankingSVM<libcmaes::RBFKernel> ranker;
    ranker.train(x, 2000, cov, mean);
    std::printf("gamma %.17g\n", ranker._kernel._gamma);
    std::printf("alpha");
    for (int i = 0; i < ranker._alpha.size(); ++i) std::printf(" %.17g", ranker._alpha.dense_data[i]);
    std::printf("\nC");
    for (int i = 0; i < ranker._C.size(); ++i) std::printf(" %.17g", ranker._C.dense_data[i]);
    std::printf("\ndK");
    for (int i = 0; i < ranker._dKij.shape[0]; ++i) std::printf(" %.17g", ranker._dKij.dense_data[i * ranker._dKij.shape[1] + i]);
    std::printf("\n");
    libcmaes::dMat test = x;
    libcmaes::dMat train = x;
    libcmaes::dVec fit;
    ranker.predict(fit, test, train, cov, mean);
    for (int i = 0; i < n; ++i) std::printf("%.17g ", fit.dense_data[i]);
    std::printf("\n");
    return 0;
}