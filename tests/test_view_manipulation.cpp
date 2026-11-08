#include <np/compat/view_manipulation.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

using np::Mat;
using np::MatView;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

void test_shape_and_order() {
    log_title("reshape / transpose / flip / roll");
    Mat<double> owner = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
    MatView<double> view(owner);

    const Mat<double> reshaped = np::compat::reshape(view, { 3, 2 });
    aver::verify(reshaped.shape[0] == 3 && reshaped[0] == 1.0 && reshaped[5] == 6.0, "MatView reshape");

    const Mat<double> transposed = np::compat::transpose(view, { 1, 0 });
    aver::verify(transposed.shape[0] == 3 && transposed[1] == 4.0, "MatView transpose");

    const Mat<double> flipped = np::compat::flip(view, 1);
    aver::verify(flipped[0] == 3.0 && flipped[3] == 6.0, "MatView flip");

    const Mat<double> rolled = np::compat::roll(view, 1, 1);
    aver::verify(rolled[0] == 3.0 && rolled[1] == 1.0, "MatView roll");

    const Mat<double> repeated = np::compat::repeat(view, 2, 0);
    aver::verify(repeated.shape[0] == 4 && repeated[0] == 1.0 && repeated[3] == 1.0, "MatView repeat");

    const Mat<double> tiled = np::compat::tile(view, { 2, 1 });
    aver::verify(tiled.shape[0] == 4 && tiled[6] == 1.0, "MatView tile");
}

void test_join_and_split() {
    log_title("join / split / editing");
    Mat<double> a = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    Mat<double> b = { { 5.0, 6.0 }, { 7.0, 8.0 } };
    MatView<double> a_view(a);
    MatView<double> b_view(b);

    const Mat<double> concatenated = np::compat::concatenate(std::vector<MatView<double>>{ a_view, b_view }, 0);
    aver::verify(concatenated.shape[0] == 4 && concatenated[4] == 5.0, "MatView concatenate");
    const Mat<double> stacked = np::compat::stack(std::vector<MatView<double>>{ a_view, b_view }, 0);
    aver::verify(stacked.ndim() == 3 && stacked[7] == 8.0, "MatView stack");

    const std::vector<Mat<double>> parts = np::compat::split(a_view, 2, 0);
    aver::verify(parts.size() == 2 && parts[0].shape[0] == 1 && parts[1][0] == 3.0, "MatView split");

    const Mat<double> padded = np::compat::pad(a_view, 1, -1.0);
    aver::verify(padded.shape[0] == 4 && padded[0] == -1.0, "MatView pad");
    Mat<double> trim_owner = { 0.0, 1.0, 0.0 };
    const Mat<double> trimmed = np::compat::trim_zeros(MatView<double>(trim_owner));
    aver::verify(trimmed.size() == 1 && trimmed[0] == 1.0, "MatView trim_zeros");
}

void test_order_and_diagonal() {
    log_title("sort / unique / diag / trace / broadcast");
    Mat<double> owner = { { 3.0, 1.0 }, { 2.0, 4.0 } };
    MatView<double> view(owner);

    const Mat<double> sorted = np::compat::sort(view, 1);
    aver::verify(sorted[0] == 1.0 && sorted[1] == 3.0, "MatView sort");
    const Mat<std::size_t> order = np::compat::argsort(view, 1);
    aver::verify(order[0] == 1 && order[1] == 0, "MatView argsort");

    const auto unique = np::compat::unique(view);
    aver::verify(unique.values.size() == 4, "MatView unique");
    const Mat<double> diagonal = np::compat::diag(view);
    aver::verify(diagonal.size() == 2 && diagonal[0] == 3.0 && diagonal[1] == 4.0, "MatView diag");
    aver::verify(std::abs(np::compat::trace(view) - 7.0) < 1e-12, "MatView trace");

    Mat<double> row = { 1.0, 2.0, 3.0 };
    MatView<double> row_view(row);
    const Mat<double> broadcast = np::compat::broadcast_to(row_view, { 2, 3 });
    aver::verify(broadcast.shape[0] == 2 && broadcast[3] == 1.0, "MatView broadcast_to");
}

} // namespace

int main() {
    utils::console("===== np::compat view_manipulation tests =====\n").wait();
    test_shape_and_order();
    test_join_and_split();
    test_order_and_diagonal();
    utils::console("\n===== ALL view_manipulation TESTS PASSED =====\n").wait();
    return 0;
}