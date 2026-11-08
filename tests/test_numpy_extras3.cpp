#include <np/compat/extras3.hpp>
#include <np/compat/random_extra.hpp>
#include <np/compat/linalg.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

using np::Complex;
using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

bool close(double lhs, double rhs, double tolerance = 1e-9) {
    return std::abs(lhs - rhs) <= tolerance;
}

void test_bits_and_spacing() {
    log_title("packbits / unpackbits / spacing / sort_complex");
    const Mat<int> packed = np::compat::packbits(Mat<int>{ 1, 0, 1, 0, 0, 0, 0, 0 });
    aver::verify(packed.size() == 1 && packed[0] == static_cast<int>(0xA0), "np::compat::packbits");
    const Mat<int> unpacked = np::compat::unpackbits(packed, 8);
    aver::verify(unpacked.size() == 8 && unpacked[0] == 1 && unpacked[1] == 0 && unpacked[2] == 1,
        "np::compat::unpackbits");

    const Mat<double> spacings = np::compat::spacing(Mat<double>{ 1.0, 1000.0 });
    aver::verify(spacings[0] > 0.0 && spacings[1] > spacings[0], "np::compat::spacing");

    const Mat<Complex> sorted = np::compat::sort_complex(Mat<Complex>{
        Complex(2.0, 1.0), Complex(1.0, 2.0), Complex(1.0, 1.0) });
    aver::verify(sorted.size() == 3 && sorted[0].real_part == 1.0 && sorted[0].imag_part == 1.0 &&
        sorted[2].real_part == 2.0, "np::compat::sort_complex");
}

void test_unique_variants() {
    log_title("unique_all / counts / inverse / values");
    const Mat<int> input = { 1, 1, 2 };
    const auto all = np::compat::unique_all(input);
    const auto counts = np::compat::unique_counts(input);
    const auto inverse = np::compat::unique_inverse(input);
    const Mat<int> values = np::compat::unique_values(input);
    aver::verify(all.values.size() == 2 && all.counts[0] == 2 && all.inverse[0] == 0,
        "np::compat::unique_all");
    aver::verify(counts.values.size() == 2 && counts.counts[1] == 1, "np::compat::unique_counts");
    aver::verify(inverse.inverse[2] == 1, "np::compat::unique_inverse");
    aver::verify(values.size() == 2 && values[0] == 1 && values[1] == 2, "np::compat::unique_values");
}

void test_block_and_histogramdd() {
    log_title("block / bmat / apply_over_axes / histogramdd");
    const Mat<double> a = { { 1.0 } };
    const Mat<double> b = { { 2.0 } };
    const Mat<double> c = { { 3.0 } };
    const Mat<double> d = { { 4.0 } };
    const Mat<double> block_matrix = np::compat::block<double>({ { a, b }, { c, d } });
    aver::verify(block_matrix.shape[0] == 2 && block_matrix.shape[1] == 2 && block_matrix[0] == 1.0 &&
        block_matrix[3] == 4.0, "np::compat::block");
    const Mat<double> bmat_matrix = np::compat::bmat<double>({ { a, b }, { c, d } });
    aver::verify(bmat_matrix.shape[0] == 2 && bmat_matrix[2] == 3.0, "np::compat::bmat");

    const Mat<double> matrix = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const Mat<double> reduced = np::compat::apply_over_axes(
        [](const Mat<double>& input, int axis) { return np::compat::sum(input, axis); }, matrix, { 1, 0 });
    aver::verify(reduced.size() == 1 && reduced[0] == 10.0, "np::compat::apply_over_axes");

    const auto dd1 = np::compat::histogramdd(std::vector<Mat<double>>{ Mat<double>{ 0.0, 1.0, 2.0 } }, 2);
    const auto dd2 = np::compat::histogramdd(std::vector<Mat<double>>{ Mat<double>{ 0.0, 1.0 }, Mat<double>{ 0.0, 1.0 } }, 2);
    aver::verify(dd1.counts.size() == 2 && dd1.edges.size() == 1, "np::compat::histogramdd 1-D");
    aver::verify(dd2.counts.shape[0] == 2 && dd2.counts.shape[1] == 2 && dd2.edges.size() == 2,
        "np::compat::histogramdd 2-D");
}

void test_random_extra2() {
    log_title("zipf / vonmises / wald / Generator methods");
    np::compat::seed(555);
    const Mat<int> zipf = np::compat::zipf<int>(1.5, { 512 });
    const Mat<double> vonmises = np::compat::vonmises<double>(0.0, 2.0, { 512 });
    const Mat<double> wald = np::compat::wald<double>(1.0, 2.0, { 512 });
    aver::verify(zipf.size() == 512 && zipf[0] >= 1, "np::compat::zipf");
    aver::verify(vonmises.size() == 512 && std::abs(vonmises[0]) <= 3.14159265358979323846 + 1e-9,
        "np::compat::vonmises");
    aver::verify(wald.size() == 512 && wald[0] > 0.0, "np::compat::wald");

    np::compat::Generator generator(777);
    const Mat<int> population = { 1, 2, 3, 4 };
    const Mat<int> chosen = generator.choice(population, 32);
    const Mat<int> permuted = generator.permutation(8);
    Mat<int> shuffled = population;
    generator.shuffle(shuffled);
    aver::verify(chosen.size() == 32 && chosen[0] >= 1 && chosen[0] <= 4, "np::compat::Generator::choice");
    aver::verify(permuted.size() == 8, "np::compat::Generator::permutation");
    aver::verify(shuffled.size() == 4, "np::compat::Generator::shuffle");
    np::compat::RandomState state(123);
    aver::verify(state.random({ 8 }).size() == 8, "np::compat::RandomState");
}

void test_tensor_helpers() {
    log_title("tensorinv / tensorsolve");
    const Mat<double> matrix = { { 4.0, 2.0 }, { 1.0, 3.0 } };
    const Mat<double> inverse = np::compat::tensorinv(matrix);
    const Mat<double> identity = matrix.matmul(inverse);
    aver::verify(close(identity[0], 1.0) && close(identity[3], 1.0), "np::compat::tensorinv");
    const Mat<double> rhs = { 1.0, 2.0 };
    const Mat<double> solution = np::compat::tensorsolve(matrix, rhs);
    const Mat<double> residual = matrix.matmul(solution.reshape<2>({ 2, 1 }));
    aver::verify(close(residual[0], 1.0) && close(residual[1], 2.0), "np::compat::tensorsolve");
}

} // namespace

int main() {
    utils::console("===== np::compat extras3 tests (batch 7) =====\n").wait();

    test_bits_and_spacing();
    test_unique_variants();
    test_block_and_histogramdd();
    test_random_extra2();
    test_tensor_helpers();

    utils::console("\n===== ALL np::compat BATCH 7 TESTS PASSED =====\n").wait();
    return 0;
}