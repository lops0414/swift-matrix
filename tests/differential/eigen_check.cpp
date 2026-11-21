import std;
import np;

int main() {
    constexpr int n = 2;
    np::Mat<double> a(std::vector<std::size_t>{ n, n }, 0.0);
    a.dense_data[0] = 2.0; a.dense_data[1] = 1.0;
    a.dense_data[2] = 1.0; a.dense_data[3] = 2.0;
    auto e = np::eigen_selfadjoint_exact(a);
    for (int i = 0; i < n; ++i) std::printf("lam %d %.17g\n", i, e.values.dense_data[i]);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) std::printf("%.17g ", e.vectors.dense_data[r * n + c]);
        std::printf("\n");
    }
    double residual = 0.0;
    for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c) {
        double av = 0.0;
        for (int k = 0; k < n; ++k) av += a.dense_data[r * n + k] * e.vectors.dense_data[k * n + c];
        residual = std::max(residual, std::abs(av - e.vectors.dense_data[r * n + c] * e.values.dense_data[c]));
    }
    std::printf("residual %.17g\n", residual);
}