#include <libcmaes/eigenmvn.h>
#include <cstdio>

int main() {
    Eigen::EigenMultivariateNormal<double> sampler(false, 12345);
    Eigen::Matrix<double, Eigen::Dynamic, 1> mean(3);
    mean << 0.0, 0.0, 0.0;
    sampler.setMean(mean);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> cov(3, 3);
    cov << 0.96490297939872671, -0.091083256059350137, 0.097256905834229829,
           -0.091083256059350137, 0.89875941937993375, 0.062018869094199791,
           0.097256905834229829, 0.062018869094199791, 0.90821622785631106;
    sampler.setCovar(cov);
    const auto& v = sampler._eigenSolver.eigenvectors();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) std::printf("%.17g ", v(r, c));
        std::printf("\n");
    }
    const auto s = sampler.samples(11, 1.0);
    for (int c = 0; c < s.cols(); ++c) std::printf("S %d %.17g %.17g %.17g\n", c, s(0,c), s(1,c), s(2,c));
    return 0;
}