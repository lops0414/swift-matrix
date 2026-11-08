#include <np/compat/view_linalg.hpp>
#include <np/compat/view_algorithms.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>

using np::Mat;
using np::MatView;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_products_and_solve() {
    log_title("matmul / dot / det / solve / inv");
    Mat<double> a = { { 4.0, 2.0 }, { 1.0, 3.0 } };
    Mat<double> b = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    MatView<double> a_view(a);
    MatView<double> b_view(b);

    const Mat<double> product = np::compat::matmul(a_view, b_view);
    aver::verify(product[0] == 10.0 && product[3] == 14.0, "np::compat::matmul(MatView)");
    aver::verify(close(np::compat::dot(MatView<double>(*new Mat<double>{ 1.0, 2.0 }), MatView<double>(*new Mat<double>{ 3.0, 4.0 })), 11.0),
        "np::compat::dot(MatView)");
    aver::verify(close(np::compat::det(a_view), 10.0), "np::compat::det(MatView)");
    Mat<double> rhs = { 1.0, 2.0 };
    const Mat<double> solution = np::compat::solve(a_view, MatView<double>(rhs));
    const Mat<double> residual = a.matmul(solution.reshape<2>({ 2, 1 }));
    aver::verify(close(residual[0], 1.0) && close(residual[1], 2.0), "np::compat::solve(MatView)");
    const Mat<double> inverse = np::compat::inv(a_view);
    aver::verify(close(inverse[0], 0.3) && close(inverse[3], 0.4), "np::compat::inv(MatView)");
}

void test_decompositions() {
    log_title("qr / eigh / svd / pinv / norm");
    Mat<double> matrix = { { 4.0, 1.0 }, { 1.0, 3.0 } };
    MatView<double> view(matrix);
    const np::compat::QRResult<double> qr = np::compat::qr(view);
    aver::verify(qr.q.shape[0] == 2 && qr.r.shape[0] == 2, "np::compat::qr(MatView)");
    const auto eigen = np::compat::eigh(view);
    aver::verify(eigen.values.size() == 2, "np::compat::eigh(MatView)");
    const auto svd = np::compat::svd(view);
    aver::verify(svd.s.size() == 2, "np::compat::svd(MatView)");
    const Mat<double> pinv = np::compat::pinv(view);
    aver::verify(pinv.shape[0] == 2 && pinv.shape[1] == 2, "np::compat::pinv(MatView)");
    aver::verify(close(np::compat::norm(view, "fro"), std::sqrt(27.0)), "np::compat::norm(MatView, fro)");
    aver::verify(np::compat::matrix_rank(view) == 2, "np::compat::matrix_rank(MatView)");
}

} // namespace

int main() {
    utils::console("===== np::compat view_linalg tests =====\n").wait();
    test_products_and_solve();
    test_decompositions();
    utils::console("\n===== ALL view_linalg TESTS PASSED =====\n").wait();
    return 0;
}