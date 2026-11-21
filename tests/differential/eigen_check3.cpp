import std;
import np;

int main() {
    constexpr int n = 3;
    np::Mat<double> a(std::vector<std::size_t>{ n, n }, 0.0);
    const double values[n * n] = { 4, 1, 2, 1, 3, 0.5, 2, 0.5, 1 };
    for (int i = 0; i < n * n; ++i) a.dense_data[i] = values[i];
    auto e = np::eigen_selfadjoint_exact(a);
    std::printf("V:\n"); for(int r=0;r<n;++r){ for(int c=0;c<n;++c) std::printf("%.17g ", e.vectors.dense_data[r*n+c]); std::printf("\\n"); } std::printf("Q^T Q:\n");
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            double value = 0.0;
            for (int k = 0; k < n; ++k) value += e.vectors.dense_data[k * n + r] * e.vectors.dense_data[k * n + c];
            std::printf("%.17g ", value);
        }
        std::printf("\n");
    }
    std::printf("Q^T A Q:\n");
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            double value = 0.0;
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
                value += e.vectors.dense_data[i * n + r] * a.dense_data[i * n + j] * e.vectors.dense_data[j * n + c];
            }
            std::printf("%.17g ", value);
        }
        std::printf("\n");
    }
}