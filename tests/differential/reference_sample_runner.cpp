#include <libcmaes/eigenmvn.h>
#include <cstdio>
#include <vector>

int main() {
    Eigen::EigenMultivariateNormal<double> sampler(false, 12345);
    Eigen::Matrix<double, Eigen::Dynamic, 1> mean(2);
    mean << 0.0, 0.0;
    sampler.setMean(mean);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> cov(2, 2);
    cov << 1.0126317705618322, -0.29475595286257555, -0.29475595286257555, 1.2255516938642068;
    sampler.setCovar(cov);
    Eigen::Matrix<double, Eigen::Dynamic, -1> samples = sampler.samples(3, 1.0);
    std::printf("eig %.17g %.17g\n", sampler._eigenSolver.eigenvalues()(0), sampler._eigenSolver.eigenvalues()(1));
    std::printf("V %.17g %.17g %.17g %.17g\n", sampler._eigenSolver.eigenvectors()(0,0), sampler._eigenSolver.eigenvectors()(0,1), sampler._eigenSolver.eigenvectors()(1,0), sampler._eigenSolver.eigenvectors()(1,1));
    for (int c = 0; c < samples.cols(); ++c) {
        std::printf("s%d %.17g %.17g\n", c, samples(0, c), samples(1, c));
    }
    return 0;
}
