import std;
import np;

int main() {
    libcmaes::EigenMultivariateNormal sampler(false, 12345);
    libcmaes::dVec mean(std::vector<std::size_t>{ 3 }, 0.0);
    sampler.setMean(mean);
    libcmaes::dMat cov(std::vector<std::size_t>{ 3, 3 }, 0.0);
    const double values[9] = {
        0.96490297939872671, -0.091083256059350137, 0.097256905834229829,
        -0.091083256059350137, 0.89875941937993375, 0.062018869094199791,
        0.097256905834229829, 0.062018869094199791, 0.90821622785631106 };
    for (int i = 0; i < 9; ++i) cov.dense_data[i] = values[i];
    sampler.setCovar(cov);
    const auto& v = sampler.eigenvectors();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) std::printf("%.17g ", v.dense_data[r * 3 + c]);
        std::printf("\n");
    }
    const auto s = sampler.samples(11, 1.0);
    for (int c = 0; c < 11; ++c) std::printf("S %d %.17g %.17g %.17g\n", c, s.dense_data[c], s.dense_data[11 + c], s.dense_data[22 + c]);
    return 0;
}