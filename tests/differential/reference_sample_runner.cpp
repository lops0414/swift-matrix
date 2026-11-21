#include <libcmaes/eigenmvn.h>
#include <cstdio>
#include <vector>

int main() {
    Eigen::EigenMultivariateNormal<double> sampler(false, 12345);
    Eigen::Matrix<double, Eigen::Dynamic, 1> mean(2);
    mean << 0.0, 0.0;
    sampler.setMean(mean);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> cov(2, 2);
    cov << 1.3695577361314653, -0.38070832300485768, -0.38070832300485768, 0.98834932025206035;
    sampler.setCovar(cov);
    Eigen::Matrix<double, Eigen::Dynamic, -1> samples = sampler.samples(3, 1.0);
    std::printf("eig %.17g %.17g\n", sampler._eigenSolver.eigenvalues()(0), sampler._eigenSolver.eigenvalues()(1));
    std::printf("V %.17g %.17g %.17g %.17g\n", sampler._eigenSolver.eigenvectors()(0,0), sampler._eigenSolver.eigenvectors()(0,1), sampler._eigenSolver.eigenvectors()(1,0), sampler._eigenSolver.eigenvectors()(1,1));
    for (int c = 0; c < samples.cols(); ++c) {
        std::printf("s%d %.17g %.17g\n", c, samples(0, c), samples(1, c));
    }
    return 0;
}
