#include <np/compat/extras5.hpp>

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

void test_difference_and_gradient() {
    log_title("diff / gradient");
    const Mat<double> differences = np::compat::diff(Mat<double>{ 1.0, 3.0, 6.0, 10.0 });
    aver::verify(differences.size() == 3 && differences[0] == 2.0 && differences[2] == 4.0, "np::compat::diff");
    const Mat<double> second = np::compat::diff(Mat<double>{ 1.0, 3.0, 6.0, 10.0 }, 2);
    aver::verify(second.size() == 2 && second[0] == 1.0 && second[1] == 1.0, "np::compat::diff n=2");

    const std::vector<Mat<double>> gradient = np::compat::gradient(Mat<double>{ 1.0, 4.0, 9.0 });
    aver::verify(gradient.size() == 1 && close(gradient[0][1], 4.0), "np::compat::gradient");
}

void test_integration_and_unwrap() {
    log_title("trapezoid / trapz / unwrap");
    const double area = np::compat::trapezoid(Mat<double>{ 1.0, 2.0, 3.0 });
    const double alias = np::compat::trapz(Mat<double>{ 1.0, 2.0, 3.0 });
    aver::verify(close(area, 4.0) && close(alias, 4.0), "np::compat::trapezoid/trapz");

    const Mat<double> wrapped = { 0.0, 2.0, 4.0 };
    const Mat<double> unwrapped = np::compat::unwrap(wrapped);
    aver::verify(unwrapped.size() == 3 && std::isfinite(unwrapped[2]), "np::compat::unwrap");
}

void test_index_helpers() {
    log_title("diag/tril/triu indices_from / require");
    const Mat<double> matrix = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const auto [diag_rows, diag_cols] = np::compat::diag_indices_from(matrix);
    const auto [tril_rows, tril_cols] = np::compat::tril_indices_from(matrix);
    const auto [triu_rows, triu_cols] = np::compat::triu_indices_from(matrix);
    aver::verify(diag_rows.size() == 2 && diag_cols[1] == 1, "np::compat::diag_indices_from");
    aver::verify(tril_rows.size() == 3 && tril_cols[2] == 1, "np::compat::tril_indices_from");
    aver::verify(triu_rows.size() == 3 && triu_cols[2] == 1, "np::compat::triu_indices_from");
    aver::verify(np::compat::require(matrix)[3] == 4.0, "np::compat::require");
}

void test_where_and_f() {
    log_title("where / f alias");
    const Mat<bool> condition = { { true, false }, { false, true } };
    const Mat<double> x = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const Mat<double> y = { { 10.0, 20.0 }, { 30.0, 40.0 } };
    const Mat<double> selected = np::compat::where(condition, x, y);
    aver::verify(selected[0] == 1.0 && selected[1] == 20.0 && selected[2] == 30.0 && selected[3] == 4.0,
        "np::compat::where");
    const Mat<std::size_t> indices = np::compat::where(condition);
    aver::verify(indices.size() == 2 && indices[0] == 0 && indices[1] == 3, "np::compat::where condition");
    const Mat<double> f_values = np::compat::f<double>(5.0, 10.0, { 64 });
    aver::verify(f_values.size() == 64, "np::compat::f");
}

} // namespace

int main() {
    utils::console("===== np::compat extras5 tests (batch 9) =====\n").wait();

    test_difference_and_gradient();
    test_integration_and_unwrap();
    test_index_helpers();
    test_where_and_f();

    utils::console("\n===== ALL np::compat BATCH 9 TESTS PASSED =====\n").wait();
    return 0;
}