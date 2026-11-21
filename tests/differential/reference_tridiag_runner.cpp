#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <cstdio>

int main() {
    Eigen::MatrixXd a(3, 3);
    a << 4, 1, 2, 1, 3, 0.5, 2, 0.5, 1;
    Eigen::Tridiagonalization<Eigen::MatrixXd> tri(a);
    const Eigen::MatrixXd q = tri.matrixQ();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) std::printf("%.17g ", q(r, c));
        std::printf("\n");
    }
    std::printf("diag %.17g %.17g %.17g\n", tri.diagonal()(0), tri.diagonal()(1), tri.diagonal()(2));
    std::printf("sub %.17g %.17g\n", tri.subDiagonal()(0), tri.subDiagonal()(1));
    return 0;
}
