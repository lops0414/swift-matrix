#include <np/compat/linalg.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_lu_and_solve() {
    log_title("LU / det / solve");
    const Mat<double> matrix = { { 4.0, 2.0, 1.0 }, { 2.0, 5.0, 3.0 }, { 1.0, 3.0, 6.0 } };
    const Mat<double> rhs = { 1.0, 2.0, 3.0 };

    const double determinant = np::compat::det(matrix);
    aver::verify(close(determinant, 67.0), "np::compat::det");
    const auto [sign, log_abs] = np::compat::slogdet(matrix);
    aver::verify(sign == 1.0 && close(log_abs, std::log(67.0)), "np::compat::slogdet");

    const Mat<double> solution = np::compat::solve(matrix, rhs);
    const Mat<double> residual = matrix.matmul(solution.reshape<2>({ 3, 1 }));
    aver::verify(close(residual[0], 1.0) && close(residual[1], 2.0) && close(residual[2], 3.0),
        "np::compat::solve");

    const Mat<double> inverse = np::compat::inv(matrix);
    const Mat<double> product = matrix.matmul(inverse);
    aver::verify(close(product[0], 1.0) && close(product[4], 1.0) && close(product[8], 1.0) &&
        close(product[1], 0.0), "np::compat::inv");

    const Mat<double> lower = np::compat::cholesky(matrix);
    const Mat<double> reconstructed = lower.matmul(lower.transpose());
    aver::verify(close(reconstructed[0], matrix[0]) && close(reconstructed[4], matrix[4]) &&
        close(reconstructed[8], matrix[8]), "np::compat::cholesky");
}

void test_qr_and_eigen() {
    log_title("QR / eigen");
    const Mat<double> tall = { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } };
    const np::compat::QRResult<double> decomposition = np::compat::qr(tall);
    const Mat<double> q_t_q = decomposition.q.transpose().matmul(decomposition.q);
    aver::verify(close(q_t_q[0], 1.0) && close(q_t_q[1], 0.0) && close(q_t_q[3], 1.0), "np::compat::qr orthogonality");
    const Mat<double> qr_product = decomposition.q.matmul(decomposition.r);
    aver::verify(close(qr_product[0], tall[0]) && close(qr_product[5], tall[5]), "np::compat::qr reconstruction");

    const Mat<double> symmetric = { { 4.0, 1.0, 0.0 }, { 1.0, 3.0, 1.0 }, { 0.0, 1.0, 2.0 } };
    const auto eigen = np::compat::eigh(symmetric);
    const Mat<double> transformed = symmetric.matmul(eigen.vectors);
    const Mat<double> scaled = eigen.vectors;
    for (std::size_t col = 0; col < 3; ++col) {
        for (std::size_t row = 0; row < 3; ++row) {
            aver::verify(close(transformed.dense_data[row * 3 + col],
                scaled.dense_data[row * 3 + col] * eigen.values.dense_data[col], 1e-8),
                "np::compat::eigh eigendecomposition");
        }
    }
    const Mat<double> eigenvalues = np::compat::eigvalsh(symmetric);
    aver::verify(close(eigenvalues[0], eigen.values[0]), "np::compat::eigvalsh");
    const auto general = np::compat::eig(symmetric);
    aver::verify(close(general.values[0].real_part, eigen.values[0]) &&
        close(general.values[0].imag_part, 0.0), "np::compat::eig symmetric");

    const Mat<double> rotation = { { 0.0, -1.0 }, { 1.0, 0.0 } };
    const auto rotation_eigen = np::compat::eig(rotation);
    double imaginary_sum = 0.0;
    for (std::size_t i = 0; i < 2; ++i) {
        aver::verify(close(rotation_eigen.values[i].real_part, 0.0, 1e-8), "np::compat::eig rotation real part");
        imaginary_sum += std::abs(rotation_eigen.values[i].imag_part);
    }
    aver::verify(close(imaginary_sum, 2.0, 1e-8), "np::compat::eig rotation imaginary parts");
    for (std::size_t column = 0; column < 2; ++column) {
        const np::Complex eigenvalue = rotation_eigen.values[column];
        for (std::size_t row = 0; row < 2; ++row) {
            np::Complex residual(0.0, 0.0);
            for (std::size_t k = 0; k < 2; ++k) {
                residual += np::Complex(rotation.dense_data[row * 2 + k], 0.0) *
                    rotation_eigen.vectors.dense_data[k * 2 + column];
            }
            residual -= eigenvalue * rotation_eigen.vectors.dense_data[row * 2 + column];
            aver::verify(np::abs_value(residual) < 1e-6, "np::compat::eig A*v = lambda*v");
        }
    }
}

void test_svd_and_pinv() {
    log_title("SVD / pinv / rank / cond");
    const Mat<double> matrix = { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 } };
    const np::compat::SVDResult<double> decomposition = np::compat::svd(matrix);
    aver::verify(decomposition.s.size() == 2, "np::compat::svd singular value count");
    aver::verify(decomposition.s[0] >= decomposition.s[1], "np::compat::svd singular values sorted");

    Mat<double> sigma = Mat<double>(std::vector<std::size_t>{ 3, 2 }, 0.0);
    sigma.dense_data[0] = decomposition.s[0];
    sigma.dense_data[3] = decomposition.s[1];
    const Mat<double> reconstructed = decomposition.u.matmul(sigma).matmul(decomposition.vt);
    aver::verify(close(reconstructed[0], matrix[0]) && close(reconstructed[4], matrix[4]) &&
        close(reconstructed[5], matrix[5]), "np::compat::svd reconstruction");

    const Mat<double> singular_values = np::compat::svdvals(matrix);
    aver::verify(close(singular_values[0], decomposition.s[0]), "np::compat::svdvals");

    const Mat<double> pseudoinverse = np::compat::pinv(matrix);
    const Mat<double> pinv_product = matrix.matmul(pseudoinverse).matmul(matrix);
    aver::verify(close(pinv_product[0], matrix[0], 1e-7) && close(pinv_product[5], matrix[5], 1e-7),
        "np::compat::pinv A*A+*A = A");
    aver::verify(np::compat::matrix_rank(matrix) == 2, "np::compat::matrix_rank full rank");
    const Mat<double> deficient = { { 1.0, 2.0 }, { 2.0, 4.0 } };
    aver::verify(np::compat::matrix_rank(deficient) == 1, "np::compat::matrix_rank deficient");
    aver::verify(np::compat::cond(matrix) >= 1.0, "np::compat::cond");

    const Mat<double> tall = { { 1.0, 1.0 }, { 1.0, 2.0 }, { 1.0, 3.0 }, { 1.0, 4.0 } };
    const Mat<double> observations = { { 2.0 }, { 3.0 }, { 4.0 }, { 5.0 } };
    const Mat<double> least_squares = np::compat::lstsq(tall, observations);
    aver::verify(least_squares.shape[0] == 2 && std::isfinite(least_squares[0]) && std::isfinite(least_squares[1]),
        "np::compat::lstsq");
}

void test_products_and_norms() {
    log_title("products / norms");
    const Mat<double> lhs = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const Mat<double> rhs = { { 5.0, 6.0 }, { 7.0, 8.0 } };

    const Mat<double> matrix_product = np::compat::matmul(lhs, rhs);
    aver::verify(close(matrix_product[0], 19.0) && close(matrix_product[3], 50.0), "np::compat::matmul");
    const Mat<double> dot_product = np::compat::dot(lhs, rhs);
    aver::verify(close(dot_product[0], 19.0), "np::compat::dot");
    aver::verify(close(np::compat::vdot(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 }), 11.0),
        "np::compat::vdot");
    aver::verify(close(np::compat::inner(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 }), 11.0),
        "np::compat::inner");
    const Mat<double> outer_product = np::compat::outer(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 });
    aver::verify(close(outer_product[0], 3.0) && close(outer_product[3], 8.0), "np::compat::outer");

    const Mat<double> kron_product = np::compat::kron(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } },
        Mat<double>{ { 0.0, 5.0 }, { 6.0, 7.0 } });
    aver::verify(kron_product.shape[0] == 4 && close(kron_product[1], 5.0) && close(kron_product[12], 18.0),
        "np::compat::kron");
    const Mat<double> tensordot_product = np::compat::tensordot(lhs, rhs, 1);
    aver::verify(close(tensordot_product[0], 19.0), "np::compat::tensordot");

    const Mat<double> squared = np::compat::matrix_power(lhs, 2);
    const Mat<double> manual = lhs.matmul(lhs);
    aver::verify(close(squared[0], manual[0]) && close(squared[3], manual[3]), "np::compat::matrix_power");
    const Mat<double> chained = np::compat::multi_dot({ lhs, rhs, lhs });
    const Mat<double> manual_chain = lhs.matmul(rhs).matmul(lhs);
    aver::verify(close(chained[0], manual_chain[0]), "np::compat::multi_dot");

    aver::verify(close(np::compat::norm(Mat<double>{ 3.0, 4.0 }), 5.0), "np::compat::norm 2");
    aver::verify(close(np::compat::norm(Mat<double>{ 3.0, -4.0 }, 1.0), 7.0), "np::compat::norm 1");
    aver::verify(close(np::compat::norm(Mat<double>{ 3.0, -4.0 }, std::numeric_limits<double>::infinity()), 4.0),
        "np::compat::norm inf");
    aver::verify(close(np::compat::norm(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } }), std::sqrt(30.0)),
        "np::compat::norm frobenius");
}

} // namespace

int main() {
    utils::console("===== np::compat linalg tests (batch 3) =====\n").wait();

    test_lu_and_solve();
    test_qr_and_eigen();
    test_svd_and_pinv();
    test_products_and_norms();

    utils::console("\n===== ALL np::compat BATCH 3 TESTS PASSED =====\n").wait();
    return 0;
}