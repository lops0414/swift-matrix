#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <cstdio>

int main() {
    Eigen::MatrixXd a(2, 2);
    a << 2, 1, 1, 2;
    Eigen::Tridiagonalization<Eigen::MatrixXd> tri(a);
    const Eigen::MatrixXd q = tri.matrixQ();
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) std::printf("%.17g ", q(r, c));
        std::printf("\n");
    }
    std::printf("diag %.17g %.17g %.17g\n", tri.diagonal()(0), tri.diagonal()(1), tri.diagonal()(2));
    std::printf("sub %.17g %.17g\n", tri.subDiagonal()(0), tri.subDiagonal()(1));
    return 0;
}
