#include <libcmaes/cmaes.h>
#include <libcmaes/surrogates/rankingsvm.hpp>
#include <cstdio>

int main() {
    const int dim = 3, n = 6;
    dMat x(dim, n);
    const double values[18] = {
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
        0.5, 1.5, 2.5, 3.5, 4.5, 5.5,
        0.0, 0.5, 1.0, 1.5, 2.0, 2.5 };
    for (int r = 0; r < dim; ++r) for (int c = 0; c < n; ++c) x(r, c) = values[r * n + c];
    dMat cov = dMat::Identity(dim, dim);
    dVec mean = dVec::Zero(dim);
    RankingSVM<RBFKernel> ranker;
    ranker.train(x, 2000, cov, mean);
    std::printf("gamma %.17g\n", ranker._kernel._gamma);
    std::printf("alpha");
    for (int i = 0; i < ranker._alpha.size(); ++i) std::printf(" %.17g", ranker._alpha(i));
    std::printf("\nC");
    for (int i = 0; i < ranker._C.size(); ++i) std::printf(" %.17g", ranker._C(i));
    std::printf("\ndK");
    for (int i = 0; i < ranker._dKij.rows(); ++i) std::printf(" %.17g", ranker._dKij(i, i));
    std::printf("\n");
    dMat test = x;
    dMat train = x;
    dVec fit;
    ranker.predict(fit, test, train, cov, mean);
    for (int i = 0; i < n; ++i) std::printf("%.17g ", fit(i));
    std::printf("\n");
    return 0;
}