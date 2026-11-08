#include <np/compat/manipulation.hpp>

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

#define CHECK(NAME, CONDITION) aver::verify(static_cast<bool>(CONDITION), "np::compat::" #NAME)

void test_shape_ops() {
    log_title("shape operations");
    const Mat<double> matrix = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };

    const Mat<double> reshaped = np::compat::reshape(matrix, { 3, 2 });
    CHECK(reshape, reshaped.shape[0] == 3 && reshaped.shape[1] == 2 && reshaped[0] == 1.0);

    const Mat<double> flat = np::compat::ravel(matrix);
    CHECK(ravel, flat.ndim() == 1 && flat.size() == 6 && flat[4] == 5.0);

    const Mat<double> transposed = np::compat::transpose(matrix, { 1, 0 });
    CHECK(transpose, transposed.shape[0] == 3 && transposed[0] == 1.0 && transposed[1] == 4.0);

    const Mat<double> permuted = np::compat::permute_dims(matrix, { 1, 0 });
    CHECK(permute_dims, permuted.shape[0] == 3 && permuted[2] == 2.0);

    const Mat<double> swapped = np::compat::swapaxes(matrix, 0, 1);
    CHECK(swapaxes, swapped.shape[0] == 3 && swapped[1] == 4.0);

    const Mat<double> moved = np::compat::moveaxis(matrix, 0, 1);
    CHECK(moveaxis, moved.shape[0] == 3 && moved[1] == 4.0);

    const Mat<double> squeezed = np::compat::squeeze(Mat<double>(std::vector<std::size_t>{ 1, 3, 1 }, 2.0));
    CHECK(squeeze, squeezed.ndim() == 1 && squeezed.size() == 3);

    const Mat<double> expanded = np::compat::expand_dims(Mat<double>{ 1.0, 2.0 }, 0);
    CHECK(expand_dims, expanded.ndim() == 2 && expanded.shape[0] == 1 && expanded[1] == 2.0);

    const Mat<double> at1 = np::compat::atleast_1d(Mat<double>{ 3.0 });
    const Mat<double> at2 = np::compat::atleast_2d(Mat<double>{ 1.0, 2.0 });
    const Mat<double> at3 = np::compat::atleast_3d(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } });
    CHECK(atleast_1d, at1.ndim() == 1 && at1[0] == 3.0);
    CHECK(atleast_2d, at2.ndim() == 2 && at2.shape[0] == 1 && at2[1] == 2.0);
    CHECK(atleast_3d, at3.ndim() == 3 && at3.shape[2] == 1 && at3[3] == 4.0);
}

void test_reordering() {
    log_title("reordering");
    const Mat<double> matrix = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };

    const Mat<double> flipped = np::compat::flip(matrix, 1);
    CHECK(flip, flipped[0] == 3.0 && flipped[1] == 2.0 && flipped[3] == 6.0);
    const Mat<double> flipped_lr = np::compat::fliplr(matrix);
    CHECK(fliplr, flipped_lr[0] == 3.0 && flipped_lr[2] == 1.0);
    const Mat<double> flipped_ud = np::compat::flipud(matrix);
    CHECK(flipud, flipped_ud[0] == 4.0 && flipped_ud[3] == 1.0);

    const Mat<double> rotated = np::compat::rot90(matrix);
    CHECK(rot90, rotated.shape[0] == 3 && rotated.shape[1] == 2 && rotated[0] == 3.0 && rotated[1] == 6.0);

    const Mat<double> rolled = np::compat::roll(matrix, 1, 1);
    CHECK(roll, rolled[0] == 3.0 && rolled[1] == 1.0 && rolled[2] == 2.0);
    const Mat<double> flat_rolled = np::compat::roll(matrix, 1);
    CHECK(roll_flat, flat_rolled[0] == 6.0 && flat_rolled[1] == 1.0);

    const Mat<double> repeated = np::compat::repeat(Mat<double>{ 1.0, 2.0 }, 2);
    CHECK(repeat, repeated.size() == 4 && repeated[0] == 1.0 && repeated[2] == 2.0);
    const Mat<double> repeated_axis = np::compat::repeat(matrix, 2, 0);
    CHECK(repeat_axis, repeated_axis.shape[0] == 4 && repeated_axis[6] == 4.0);

    const Mat<double> tiled = np::compat::tile(Mat<double>{ 1.0, 2.0 }, { 3 });
    CHECK(tile, tiled.size() == 6 && tiled[2] == 1.0 && tiled[5] == 2.0);
    const Mat<double> tiled_2d = np::compat::tile(matrix, { 2, 1 });
    CHECK(tile_2d, tiled_2d.shape[0] == 4 && tiled_2d[3] == 4.0);
}

void test_joining_and_splitting() {
    log_title("joining / splitting");
    const Mat<double> a = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    const Mat<double> b = { { 5.0, 6.0 }, { 7.0, 8.0 } };

    const Mat<double> concatenated = np::compat::concatenate({ a, b }, 0);
    CHECK(concatenate, concatenated.shape[0] == 4 && concatenated[4] == 5.0);
    const Mat<double> concatenated_axis1 = np::compat::concatenate({ a, b }, 1);
    CHECK(concatenate_axis1, concatenated_axis1.shape[1] == 4 && concatenated_axis1[2] == 5.0);

    const Mat<double> stacked = np::compat::stack({ a, b }, 0);
    CHECK(stack, stacked.ndim() == 3 && stacked.shape[0] == 2 && stacked[0] == 1.0 && stacked[7] == 8.0);

    const Mat<double> vstacked = np::compat::vstack({ a, b });
    CHECK(vstack, vstacked.shape[0] == 4 && vstacked[4] == 5.0);
    const Mat<double> hstacked = np::compat::hstack({ a, b });
    CHECK(hstack, hstacked.shape[1] == 4 && hstacked[2] == 5.0);
    const Mat<double> dstacked = np::compat::dstack({ a, b });
    CHECK(dstack, dstacked.ndim() == 3 && dstacked.shape[2] == 2 && dstacked[1] == 5.0);
    const Mat<double> column_stacked = np::compat::column_stack({ Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 } });
    CHECK(column_stack, column_stacked.shape[0] == 2 && column_stacked.shape[1] == 2 && column_stacked[1] == 3.0);

    const std::vector<Mat<double>> split_result = np::compat::split(a, 2, 0);
    CHECK(split, split_result.size() == 2 && split_result[0].shape[0] == 1 && split_result[1][0] == 3.0);
    const std::vector<Mat<double>> array_split_result = np::compat::array_split(a, 2, 1);
    CHECK(array_split, array_split_result.size() == 2 && array_split_result[0].shape[1] == 1);
    const std::vector<Mat<double>> hsplit_result = np::compat::hsplit(a, 2);
    CHECK(hsplit, hsplit_result.size() == 2 && hsplit_result[1][0] == 2.0);
    const std::vector<Mat<double>> vsplit_result = np::compat::vsplit(a, 2);
    CHECK(vsplit, vsplit_result.size() == 2 && vsplit_result[1][0] == 3.0);
    const Mat<double> cube = Mat<double>(std::vector<std::size_t>{ 2, 2, 2 }, 1.0);
    const std::vector<Mat<double>> dsplit_result = np::compat::dsplit(cube, 2);
    CHECK(dsplit, dsplit_result.size() == 2 && dsplit_result[0].shape[2] == 1);
}

void test_editing() {
    log_title("editing");
    const Mat<double> values = { { 1.0, 2.0 }, { 3.0, 4.0 } };

    const Mat<double> appended = np::compat::append(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0 });
    CHECK(append, appended.size() == 3 && appended[2] == 3.0);
    const Mat<double> deleted = np::compat::delete_(Mat<double>{ 1.0, 2.0, 3.0 }, 1);
    CHECK(delete_, deleted.size() == 2 && deleted[1] == 3.0);
    const Mat<double> inserted = np::compat::insert(Mat<double>{ 1.0, 3.0 }, 1, 2.0);
    CHECK(insert, inserted.size() == 3 && inserted[1] == 2.0 && inserted[2] == 3.0);

    const Mat<double> padded = np::compat::pad(values, 1, -1.0);
    CHECK(pad, padded.shape[0] == 4 && padded.shape[1] == 4 && padded[0] == -1.0 && padded[5] == 1.0);
    const Mat<double> trimmed = np::compat::trim_zeros(Mat<double>{ 0.0, 0.0, 1.0, 2.0, 0.0 });
    CHECK(trim_zeros, trimmed.size() == 2 && trimmed[0] == 1.0 && trimmed[1] == 2.0);

    const auto unique_result = np::compat::unique(Mat<int>{ 3, 1, 3, 2, 1 });
    CHECK(unique, unique_result.values.size() == 3 && unique_result.values[0] == 1 && unique_result.values[2] == 3);
    CHECK(unique_counts, unique_result.counts[0] == 2 && unique_result.counts[2] == 2);
    CHECK(unique_inverse, unique_result.inverse[0] == 2 && unique_result.inverse[1] == 0);
    CHECK(unique_indices, unique_result.indices[0] == 1);
}

void test_ordering_and_search() {
    log_title("ordering / search");
    const Mat<double> matrix = { { 3.0, 1.0 }, { 2.0, 4.0 } };
    const Mat<double> sorted = np::compat::sort(matrix, 1);
    CHECK(sort, sorted[0] == 1.0 && sorted[1] == 3.0 && sorted[2] == 2.0);
    const Mat<std::size_t> order = np::compat::argsort(matrix, 1);
    CHECK(argsort, order[0] == 1 && order[1] == 0 && order[2] == 0);

    const Mat<std::size_t> insertion = np::compat::searchsorted(Mat<double>{ 1.0, 3.0, 5.0 }, Mat<double>{ 0.0, 3.0, 6.0 });
    CHECK(searchsorted, insertion[0] == 0 && insertion[1] == 1 && insertion[2] == 3);
    const Mat<std::size_t> insertion_right = np::compat::searchsorted(Mat<double>{ 1.0, 3.0, 5.0 }, Mat<double>{ 3.0 }, true);
    CHECK(searchsorted_right, insertion_right[0] == 2);

    const Mat<double> matrix_for_nonzero = { { 0.0, 1.0 }, { 2.0, 0.0 } };
    const std::vector<Mat<std::size_t>> coords = np::compat::nonzero(matrix_for_nonzero);
    CHECK(nonzero, coords.size() == 2 && coords[0].size() == 2 && coords[0][0] == 0 && coords[1][0] == 1);
    const Mat<std::size_t> flat = np::compat::flatnonzero(matrix_for_nonzero);
    CHECK(flatnonzero, flat.size() == 2 && flat[0] == 1 && flat[1] == 2);
    const Mat<std::size_t> where = np::compat::argwhere(matrix_for_nonzero);
    CHECK(argwhere, where.shape[0] == 2 && where.shape[1] == 2 && where[2] == 1 && where[3] == 0);
}

void test_diagonal_and_triangular() {
    log_title("diagonal / triangular");
    const Mat<double> vector = { 1.0, 2.0, 3.0 };
    const Mat<double> diagonal_matrix = np::compat::diag(vector);
    CHECK(diag, diagonal_matrix.shape[0] == 3 && diagonal_matrix[0] == 1.0 && diagonal_matrix[4] == 2.0);
    const Mat<double> diagonal_values = np::compat::diag(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } });
    CHECK(diag_matrix, diagonal_values.size() == 2 && diagonal_values[0] == 1.0 && diagonal_values[1] == 4.0);
    const Mat<double> diagflat = np::compat::diagflat(Mat<double>{ 1.0, 2.0 });
    CHECK(diagflat, diagflat.shape[0] == 2 && diagflat[0] == 1.0 && diagflat[3] == 2.0);
    const Mat<double> diagonal_view = np::compat::diagonal(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } });
    CHECK(diagonal, diagonal_view.size() == 2 && diagonal_view[1] == 4.0);

    const Mat<double> eye = np::compat::eye<double>(3, 4);
    CHECK(eye, eye.shape[0] == 3 && eye.shape[1] == 4 && eye[0] == 1.0 && eye[5] == 1.0 && eye[10] == 1.0);
    const Mat<double> identity = np::compat::identity<double>(3);
    CHECK(identity, identity.shape[0] == 3 && identity[0] == 1.0 && identity[1] == 0.0);
    const Mat<double> triangle = np::compat::tri<double>(3, 3);
    CHECK(tri, triangle.shape[0] == 3 && triangle[0] == 1.0 && triangle[1] == 0.0 && triangle[4] == 1.0);
    const Mat<double> lower = np::compat::tril(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } });
    CHECK(tril, lower[0] == 1.0 && lower[1] == 0.0 && lower[3] == 4.0);
    const Mat<double> upper = np::compat::triu(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } });
    CHECK(triu, upper[0] == 1.0 && upper[1] == 2.0 && upper[2] == 0.0);
    CHECK(trace, np::compat::trace(Mat<double>{ { 1.0, 2.0 }, { 3.0, 4.0 } }) == 5.0);

    const Mat<double> vandermonde = np::compat::vander(Mat<double>{ 2.0, 3.0 }, 3);
    CHECK(vander, vandermonde.shape[0] == 2 && vandermonde.shape[1] == 3 && vandermonde[0] == 4.0 && vandermonde[2] == 1.0);
}

void test_broadcast_and_grids() {
    log_title("broadcast / grids");
    const std::vector<std::size_t> shape = np::compat::broadcast_shapes({ 2, 3 }, { 1, 3 });
    CHECK(broadcast_shapes, shape.size() == 2 && shape[0] == 2 && shape[1] == 3);

    const Mat<double> broadcasted = np::compat::broadcast_to(Mat<double>{ 1.0, 2.0, 3.0 }, { 2, 3 });
    CHECK(broadcast_to, broadcasted.shape[0] == 2 && broadcasted.shape[1] == 3 && broadcasted[3] == 1.0 && broadcasted[5] == 3.0);
    const auto [lhs_broadcast, rhs_broadcast] = np::compat::broadcast_arrays(Mat<double>{ 1.0, 2.0 }, Mat<double>{ { 3.0 }, { 4.0 } });
    CHECK(broadcast_arrays, lhs_broadcast.shape[0] == 2 && lhs_broadcast.shape[1] == 2 && rhs_broadcast[3] == 4.0);

    const auto [x_grid, y_grid] = np::compat::meshgrid(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 3.0, 4.0 });
    CHECK(meshgrid_x, x_grid.shape[0] == 2 && x_grid.shape[1] == 2 && x_grid[0] == 1.0 && x_grid[3] == 2.0);
    CHECK(meshgrid_y, y_grid.shape[0] == 2 && y_grid[0] == 3.0 && y_grid[3] == 4.0);

    const Mat<double> coordinate_grid = np::compat::indices<double>({ 2, 3 });
    CHECK(indices, coordinate_grid.shape[0] == 2 && coordinate_grid.shape[1] == 2 && coordinate_grid.shape[2] == 3);
    CHECK(indices_values, coordinate_grid[0] == 0.0 && coordinate_grid[5] == 1.0);
}

} // namespace

int main() {
    utils::console("===== np::compat manipulation tests (batch 2) =====\n").wait();

    test_shape_ops();
    test_reordering();
    test_joining_and_splitting();
    test_editing();
    test_ordering_and_search();
    test_diagonal_and_triangular();
    test_broadcast_and_grids();

    utils::console("\n===== ALL np::compat BATCH 2 TESTS PASSED =====\n").wait();
    return 0;
}