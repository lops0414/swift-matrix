import std;
import np;

int main() {
    libcmaes::EigenMultivariateNormal sampler(false, 12345);
    libcmaes::dVec mean(std::vector<std::size_t>{ 2 }, 0.0);
    sampler.setMean(mean);
    libcmaes::dMat cov(std::vector<std::size_t>{ 2, 2 }, 0.0);
    cov.dense_data[0] = 1.0126317705618322; cov.dense_data[1] = -0.29475595286257555; cov.dense_data[2] = -0.29475595286257555; cov.dense_data[3] = 1.2255516938642068;
    sampler.setCovar(cov);
    const libcmaes::dMat samples = sampler.samples(3, 1.0);
    std::printf("eig %.17g %.17g\n", sampler.eigenvalues().dense_data[0], sampler.eigenvalues().dense_data[1]);
    std::printf("V %.17g %.17g %.17g %.17g\n", sampler.eigenvectors().dense_data[0], sampler.eigenvectors().dense_data[1], sampler.eigenvectors().dense_data[2], sampler.eigenvectors().dense_data[3]);
    for (int c = 0; c < 3; ++c) {
        std::printf("s%d %.17g %.17g\n", c, samples.dense_data[c], samples.dense_data[3 + c]);
    }
    return 0;
}
