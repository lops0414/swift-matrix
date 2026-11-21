import np;

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <numbers>
#include <thread>
#include <vector>

using ndarray = np::Mat<double>;

namespace {

constexpr double kTolerance = 1e-9;

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

void log_value(const char* label, double value) {
    utils::console("  {} = {:.10g}\n", label, value).wait();
}

void test_simd_backend() {
    log_title("SIMD backend");
#if defined(NP_SIMD_ARCH_NAME)
    utils::console("  configured NP_SIMD_ARCH_NAME = {}\n", NP_SIMD_ARCH_NAME).wait();
#endif
#if defined(__AVX512F__)
    utils::console("  compiler predefined macro: __AVX512F__\n").wait();
#elif defined(__AVX2__)
    utils::console("  compiler predefined macro: __AVX2__\n").wait();
#elif defined(__SSE2__)
    utils::console("  compiler predefined macro: __SSE2__\n").wait();
#else
    utils::console("  compiler predefined macro: none (scalar fallback)\n").wait();
#endif
    constexpr std::size_t double_width = np::simd_width_double;
    constexpr std::size_t float_width = np::simd_width_float;
    static_assert(np::SimdTraits<double>::vec_size >= 4, "public np::SimdTraits<double> must be AVX2 width");
    static_assert(np::SimdTraits<float>::vec_size >= 8, "public np::SimdTraits<float> must be AVX2 width");
    static_assert(sizeof(np::MatElementwiseKernel) > 0, "public MatElementwiseKernel must be visible");
    static_assert(sizeof(np::MatmulTuning) > 0 && sizeof(np::TransposeTuning) > 0 &&
        sizeof(np::DotTuning) > 0 && sizeof(np::MatmulWorkspace<double>) > 0,
        "public kernel tuning/workspace types must be visible");
    utils::console("  simd_traits<double>::vec_size = {}\n", double_width).wait();
    utils::console("  simd_traits<float>::vec_size  = {}\n", float_width).wait();
    aver::verify(double_width >= 4, "double SIMD width must be at least AVX2 (4 lanes)");
    aver::verify(float_width >= 8, "float SIMD width must be at least AVX2 (8 lanes)");

    // Exercise the vector kernel with an unaligned length so the scalar tail is
    // covered as well.
    ndarray lhs = ndarray::ones<1>({1003});
    ndarray rhs = ndarray::ones<1>({1003});
    ndarray sum = lhs + rhs;
    aver::verify(sum[0] == 2.0 && sum[1002] == 2.0, "SIMD elementwise add covers head and tail");
    aver::verify(lhs.dot(rhs) == 1003.0, "SIMD dot product covers head and tail");
}

void test_init() {
    log_title("construction / factories");
    ndarray a = { {1.0, 2.0}, {3.0, 4.0} };
    aver::verify(a.ndim() == 2 && a.shape[0] == 2 && a.shape[1] == 2, "2x2 shape");
    aver::verify(a[0] == 1.0 && a[3] == 4.0, "row-major storage");

    auto zeros = ndarray::zeros<2>({2, 3});
    aver::verify(zeros.sum() == 0.0 && zeros.size() == 6, "zeros");

    auto eye = ndarray::eye(3);
    aver::verify(eye.sum() == 3.0 && eye[4] == 1.0 && eye[1] == 0.0, "eye");

    ndarray from_vector(std::vector<size_t>{2, 2}, 7.0);
    aver::verify(from_vector.sum() == 28.0, "shape/value constructor");

    ndarray row = { 1.0, 2.0, 3.0 };
    aver::verify(row.ndim() == 1 && row.size() == 3, "1-D initializer list");
}

void test_elementwise() {
    log_title("elementwise / lazy expressions");
    ndarray a = { {1, 2}, {3, 4} };
    ndarray b = { {2, 2}, {2, 2} };
    ndarray c = a + b;
    aver::verify(c[0] == 3.0 && c[3] == 6.0, "matrix add");

    ndarray large_a = ndarray::ones<1>({1000});
    ndarray large_b = ndarray::ones<1>({1000});
    ndarray large_c = large_a + large_b;
    aver::verify(large_c[500] == 2.0 && large_c.size() == 1000, "large vector add");

    large_a += 5.0;
    aver::verify(large_a[999] == 6.0, "in-place scalar add");

    ndarray fused = (a + b * 2.0) / 5.0;
    aver::verify(std::abs(fused[0] - 1.0) < kTolerance, "lazy fused expression 0");
    aver::verify(std::abs(fused[3] - 1.6) < kTolerance, "lazy fused expression 3");

    ndarray d = a - b;
    ndarray e = a * b;
    ndarray f = a / b;
    aver::verify(d[0] == -1.0 && e[2] == 6.0 && f[3] == 2.0, "sub/mul/div");
}

void test_stats() {
    log_title("statistics / reductions");
    ndarray a = { {1, 2, 3}, {4, 5, 6} };
    aver::verify(a.sum() == 21.0, "sum");
    aver::verify(a.max() == 6.0, "max");
    aver::verify(a.min() == 1.0, "min");
    aver::verify(a.mean() == 3.5, "mean");

    auto sum0 = a.sum(0);
    aver::verify(sum0.shape[0] == 3 && sum0[0] == 5.0 && sum0[2] == 9.0, "axis-0 sum");
    auto mean0 = a.mean(0);
    aver::verify(std::abs(mean0[0] - 2.5) < kTolerance, "axis-0 mean");
    auto var1 = a.var(1);
    aver::verify(std::abs(var1[0] - (2.0 / 3.0)) < kTolerance, "axis-1 variance");
    auto std1 = a.std(1);
    aver::verify(std::abs(std1[1] - std::sqrt(2.0 / 3.0)) < kTolerance, "axis-1 stddev");
    auto argmax0 = a.argmax(0);
    auto argmin1 = a.argmin(1);
    aver::verify(argmax0[0] == 1 && argmax0[2] == 1, "axis-0 argmax");
    aver::verify(argmin1[0] == 0 && argmin1[1] == 0, "axis-1 argmin");

    ndarray p = { 1.0, 3.0, 2.0, 5.0 };
    aver::verify(p.argmax() == 3 && p.argmin() == 0, "flat argmax/argmin");
    aver::verify(std::abs(p.var() - 2.1875) < kTolerance, "flat variance");
    aver::verify(std::abs(p.std() - std::sqrt(2.1875)) < kTolerance, "flat stddev");
}

void test_matrix_ops() {
    log_title("linear algebra / matmul");
    ndarray a = { {1, 2}, {3, 4} };
    ndarray b = { {2, 0}, {1, 2} };
    ndarray c = a.matmul(b);
    aver::verify(c[0] == 4 && c[1] == 4 && c[2] == 10 && c[3] == 8, "matmul");

    ndarray into = ndarray::uninitialized(std::array<size_t, 2>{2, 2});
    a.matmul_into(b, into);
    aver::verify(into[0] == 4 && into[3] == 8, "matmul_into");

    auto prepared_b = b.prepare_matmul_rhs<double>();
    ndarray prepared_into = ndarray::uninitialized(std::array<size_t, 2>{2, 2});
    a.matmul_into(prepared_b, prepared_into);
    aver::verify(prepared_into[0] == 4 && prepared_into[3] == 8, "prepared matmul");

    ndarray t = a.transpose();
    aver::verify(t[1] == 3 && t[2] == 2, "transpose");

    ndarray x = { {4, 7}, {2, 6} };
    auto inverse = x.inv();
    auto identity_approx = x.matmul(inverse);
    aver::verify(std::abs(identity_approx[0] - 1.0) < 1e-5, "inverse diagonal");
    aver::verify(std::abs(identity_approx[1]) < 1e-5, "inverse off-diagonal");

    ndarray large_d1 = ndarray::ones<1>({2000});
    ndarray large_d2 = ndarray::ones<1>({2000});
    aver::verify(large_d1.dot(large_d2) == 2000.0, "dot");

    // New np::linalg helpers used by the CMA-ES port.
    auto eye = np::identity(4);
    aver::verify(eye[0] == 1.0 && eye[5] == 1.0 && eye[1] == 0.0, "identity");
    ndarray diag = { 2.0, 3.0, 4.0 };
    auto diag_matrix = np::diag_mat(diag);
    aver::verify(diag_matrix[0] == 2.0 && diag_matrix[4] == 3.0 && diag_matrix[8] == 4.0, "diag_mat");
    auto diagonal = np::diagonal_of(diag_matrix);
    aver::verify(diagonal.size() == 3 && diagonal[2] == 4.0, "diagonal_of");

    auto outer = np::outer(ndarray{ 1.0, 2.0 }, ndarray{ 3.0, 4.0 });
    aver::verify(outer[0] == 3.0 && outer[1] == 4.0 && outer[2] == 6.0 && outer[3] == 8.0, "outer");

    ndarray symmetric = { {4.0, 1.0}, {1.0, 3.0} };
    auto eigen = np::symmetric_eigen(symmetric);
    aver::verify(eigen.values.size() == 2, "eigen value count");
    aver::verify(eigen.values[0] <= eigen.values[1], "eigen values sorted ascending");
    auto reconstructed = symmetric.matmul(eigen.vectors);
    // A * V = V * diag(lambda)
    for (size_t col = 0; col < 2; ++col) {
        for (size_t row = 0; row < 2; ++row) {
            const double expected = eigen.vectors.dense_data[row * 2 + col] * eigen.values.dense_data[col];
            aver::verify(std::abs(reconstructed.dense_data[row * 2 + col] - expected) < 1e-9, "A*V = V*lambda");
        }
    }
    const auto inverse_sqrt = np::inverse_sqrt_symmetric(symmetric);
    const auto inverse_check = symmetric.matmul(inverse_sqrt).matmul(inverse_sqrt);
    aver::verify(std::abs(inverse_check[0] - 1.0) < 1e-8, "inverse sqrt diagonal");
    aver::verify(std::abs(inverse_check[1]) < 1e-8, "inverse sqrt off-diagonal");
}

void test_sparse() {
    log_title("sparse matrices");
    ndarray a = { {1, 0, 0}, {0, 2, 0}, {0, 0, 3} };
    a.to_sparse();
    aver::verify(a.is_sparse && a.nnz() == 3, "to_sparse");
    ndarray b = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
    b.to_sparse();
    auto c = a.matmul(b);
    aver::verify(c.is_sparse, "sparse matmul result");
    c.to_dense();
    aver::verify(c[0] == 1 && c[4] == 2 && c[8] == 3, "sparse matmul values");
}

void test_utils() {
    log_title("array utilities");
    auto a = ndarray::arange(0.0, 5.0, 1.0);
    aver::verify(a.size() == 5 && a[4] == 4.0, "arange");
    auto b = ndarray::linspace(0.0, 1.0, 5);
    aver::verify(b[4] == 1.0, "linspace");
    auto c = a.reshape<2>({ 1, 5 });
    aver::verify(c.ndim() == 2 && c.shape[1] == 5, "reshape");
    auto z = ndarray::concatenate(c, c, 0);
    aver::verify(z.shape[0] == 2 && z[5] == 0.0, "concatenate");

    ndarray large = ndarray::ones<1>({1000});
    large.map([](double value) { return value * 3.0; });
    aver::verify(large[500] == 3.0, "map");

    auto zeros_like = ndarray::zeros_like(c);
    auto ones_like = ndarray::ones_like(c);
    auto full_like = ndarray::full_like(c, 7.0);
    aver::verify(zeros_like.sum() == 0.0 && ones_like.sum() == 5.0 && full_like[4] == 7.0, "like factories");
}

void test_nan_inf() {
    log_title("nan / inf handling");
    ndarray a = { 1.0, 2.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity() };
    auto nans = a.isnan();
    auto infs = a.isinf();
    aver::verify(!nans[0] && nans[2], "isnan");
    aver::verify(!infs[1] && infs[3], "isinf");
    auto filled = a.fillna(0.0);
    aver::verify(filled[2] == 0.0 && filled[3] == 0.0, "fillna");
}

void test_random_fft() {
    log_title("random / fft");
    auto r1 = ndarray::rand<2>({ 2, 2 });
    aver::verify(r1.size() == 4 && r1[0] >= 0.0 && r1[0] <= 1.0, "rand range");

    ndarray signal = { 1.0, 0.0, -1.0, 0.0 };
    auto spectrum = signal.fft();
    aver::verify(spectrum.ndim() == 1 && spectrum.size() == 4, "fft size");
    auto restored = spectrum.ifft();
    aver::verify(std::abs(restored[0].real() - 1.0) < 1e-5, "ifft value 0");
    aver::verify(std::abs(restored[2].real() + 1.0) < 1e-5, "ifft value 2");
}

void test_numpy_interfaces() {
    log_title("numpy-like interfaces");
    ndarray a = { 1.0, 4.0, 9.0, 16.0 };
    auto sqrt_a = a.sqrt();
    auto log_exp = a.log().exp();
    auto trig = ndarray{ 0.0, std::numbers::pi_v<double> / 2.0 }.sin();
    aver::verify(std::abs(sqrt_a[3] - 4.0) < kTolerance, "sqrt");
    aver::verify(std::abs(log_exp[2] - 9.0) < kTolerance, "log/exp");
    aver::verify(std::abs(trig[1] - 1.0) < kTolerance, "sin");

    ndarray casted = a.astype<int>();
    aver::verify(casted[1] == 4 && casted[3] == 16, "astype");

    ndarray condition_base = { 1.0, 0.0, 1.0, 0.0 };
    auto condition = condition_base.astype<bool>();
    auto picked = ndarray::where(condition, ndarray::full(std::vector<size_t>{4}, 9.0),
        ndarray::full(std::vector<size_t>{4}, -1.0));
    aver::verify(picked[0] == 9.0 && picked[1] == -1.0, "where");

    ndarray left = { {1.0, 2.0}, {3.0, 4.0} };
    ndarray right = { {5.0, 6.0}, {7.0, 8.0} };
    auto stacked_v = ndarray::vstack(left, right);
    auto stacked_h = ndarray::hstack(left, right);
    aver::verify(stacked_v.shape[0] == 4 && stacked_v[6] == 7.0, "vstack");
    aver::verify(stacked_h.shape[0] == 2 && stacked_h[3] == 6.0, "hstack");

    auto flat = left.ravel();
    aver::verify(flat.ndim() == 1 && flat[2] == 3.0, "ravel");
    auto bools = ndarray{ 1.0, 1.0, 0.0 }.astype<bool>();
    aver::verify(bools.any() && !bools.all(), "any/all");
}

void test_broadcast_and_indexing() {
    log_title("broadcast / indexing");
    ndarray col(std::array<size_t, 2>{2, 1});
    col[0] = 1.0;
    col[1] = 2.0;
    ndarray row = { {10.0, 20.0, 30.0} };
    ndarray broadcasted = col + row;
    aver::verify(broadcasted.shape[0] == 2 && broadcasted.shape[1] == 3, "broadcast shape");
    aver::verify(broadcasted[0] == 11.0 && broadcasted[5] == 32.0, "broadcast values");

    ndarray broadcast_assign = { {1.0, 1.0, 1.0}, {2.0, 2.0, 2.0} };
    broadcast_assign += row;
    aver::verify(broadcast_assign[0] == 11.0 && broadcast_assign[5] == 32.0, "broadcast in-place");

    ndarray grid = { {0.0, 1.0, 2.0, 3.0}, {4.0, 5.0, 6.0, 7.0}, {8.0, 9.0, 10.0, 11.0} };
    auto sliced = grid({ np::Slice::from(0, 3, 2), np::Slice::from(1, 4, 2) });
    aver::verify(sliced.shape[0] == 2 && sliced[0] == 1.0 && sliced[3] == 11.0, "slice");

    auto reduced = grid({ 1, np::ellipsis });
    aver::verify(reduced.ndim() == 1 && reduced[0] == 4.0 && reduced[3] == 7.0, "integer indexing");

    auto with_new_axis = grid({ np::new_axis, 1, np::ellipsis });
    aver::verify(with_new_axis.ndim() == 2 && with_new_axis[2] == 6.0, "new axis");

    auto middle_column = grid({ np::ellipsis, 2 });
    aver::verify(middle_column.size() == 3 && middle_column[2] == 10.0, "ellipsis");

    auto taken = grid.take({ 2, 0 }, 0);
    aver::verify(taken.shape[0] == 2 && taken[0] == 8.0 && taken[4] == 0.0, "take");
    auto gathered = grid.flatten().gather({ 5, 1, 11 });
    aver::verify(gathered.size() == 3 && gathered[0] == 5.0 && gathered[2] == 11.0, "gather");

    auto mask = np::compat::logical_and(np::compat::greater(grid, 5.0), np::compat::not_equal(grid, 9.0));
    aver::verify((grid > 5.0)[0] == false && (grid > 5.0)[6] == true, "exported Mat comparison operator");
    auto filtered = grid.boolean_mask(mask);
    aver::verify(filtered.size() == 5 && filtered[0] == 6.0, "boolean mask");
    auto coordinates = ndarray::where(mask);
    aver::verify(coordinates.shape[0] == 5 && coordinates[1] == 2, "where coordinates");
    auto axis_coordinates = ndarray::where(mask, 1);
    aver::verify(axis_coordinates.size() == 5 && axis_coordinates[0] == 2, "where axis");
}

void test_complex() {
    log_title("complex numbers");
    np::Complex z1(3.0, 4.0);
    np::Complex z2(1.0, -2.0);
    auto sum = z1 + z2;
    auto product = z1 * z2;
    auto conjugate = np::conj_value(z1);
    aver::verify(sum.real() == 4.0 && sum.imag() == 2.0, "complex add");
    aver::verify(product.real() == 11.0 && product.imag() == -2.0, "complex multiply");
    aver::verify(std::abs(np::abs_value(z1) - 5.0) < kTolerance, "complex magnitude");
    aver::verify(conjugate.real() == 3.0 && conjugate.imag() == -4.0, "complex conjugate");
}

void test_async_console() {
    log_title("async console");
    std::atomic<int> completed{ 0 };
    std::vector<std::thread> workers;
    for (int worker = 0; worker < 4; ++worker) {
        workers.emplace_back([worker, &completed] {
            for (int line = 0; line < 8; ++line) {
                utils::console("  worker {} line {}: async console is alive\n", worker, line).wait();
            }
            completed.fetch_add(1, std::memory_order_relaxed);
            });
    }
    for (auto& worker : workers) worker.join();
    aver::verify(completed.load() == 4, "all async console workers completed");
}

void test_extended_matrix_api() {
    log_title("extended matrix API");
    ndarray a = { {1.0, -2.0, 3.0}, {4.0, 5.0, -6.0} };

    ndarray copied = a.copy();
    aver::verify(copied.shape == a.shape && copied[0] == 1.0, "copy");
    aver::verify(a.at({ 1, 2 }) == -6.0, "const at(coords)");
    ndarray mutable_copy = a;
    mutable_copy.at({ 0, 1 }) = 7.0;
    aver::verify(mutable_copy[1] == 7.0, "mutable at(coords)");
    std::vector<double> dense_buffer;
    aver::verify(a.get_data_ptr(dense_buffer) != nullptr, "dense data pointer");
    aver::verify(a.dense_data_if_contiguous() != nullptr, "contiguous pointer");

    ndarray clipped = a.clip(-1.0, 2.0);
    aver::verify(clipped[1] == -1.0 && clipped[2] == 2.0 && clipped[3] == 2.0, "clip");
    ndarray powered = a.power(2.0);
    aver::verify(powered[0] == 1.0 && powered[1] == 4.0, "power");
    ndarray squared = a.square();
    aver::verify(squared[3] == 16.0, "square");
    ndarray absolute = a.abs();
    aver::verify(absolute[1] == 2.0 && absolute[5] == 6.0, "abs");

    ndarray with_nan = { 1.0, std::numeric_limits<double>::quiet_NaN(), 3.0 };
    ndarray filled = with_nan.fillna_mean();
    aver::verify(std::abs(filled[1] - 2.0) < kTolerance, "fillna_mean");

    auto max_axis = a.max(1);
    auto min_axis = a.min(0);
    aver::verify(max_axis.size() == 2 && max_axis[0] == 3.0, "axis max");
    aver::verify(min_axis.size() == 3 && min_axis[1] == -2.0, "axis min");

    ndarray left = { {1.0}, {2.0} };
    ndarray right = { {3.0}, {4.0} };
    auto horizontal = ndarray::concatenate(left, right, 1);
    aver::verify(horizontal.shape[0] == 2 && horizontal.shape[1] == 2 && horizontal[1] == 3.0, "concatenate axis 1");

    ndarray reversed = ndarray{ 1.0, 2.0, 3.0, 4.0 }({ np::Slice::from(3, std::nullopt, -1) });
    aver::verify(reversed.size() == 4 && reversed[0] == 4.0 && reversed[3] == 1.0, "negative-step slice");

    auto integer_random = ndarray::randint<2, int>(0, 10, std::array<size_t, 2>{2, 2});
    aver::verify(integer_random.size() == 4 && integer_random[0] >= 0 && integer_random[0] < 10, "randint");
    auto normal_random = ndarray::randn<2>({ 2, 2 });
    aver::verify(normal_random.size() == 4, "randn");

    // Direct CSR construction / multiplication.
    std::vector<double> dense = { 1.0, 0.0, 0.0, 2.0 };
    np::CSRMatrix<double> csr(dense, 2, 2);
    aver::verify(csr.nnz == 2 && csr.row_ptr[2] == 2, "CSR construction");
    auto dense_again = csr.to_dense();
    aver::verify(dense_again[0] == 1.0 && dense_again[3] == 2.0, "CSR to_dense");
    auto csr_product = np::csr_matmul(csr, csr);
    aver::verify(csr_product.nnz == 2 && csr_product.values[0] == 1.0 && csr_product.values[1] == 4.0,
        "csr_matmul");

    np::Mat<double> lhs = { 1.0, 2.0, 3.0, 4.0 };
    np::Mat<double> rhs = { 4.0, 3.0, 2.0, 1.0 };
    aver::verify(lhs.dot(rhs) == 20.0, "Mat::dot public kernel");
    const np::Mat<double> sum = np::compat::add(lhs, rhs);
    aver::verify(sum[0] == 5.0 && sum[3] == 5.0, "Mat operator+ public kernel");
}

void test_performance_smoke() {
    log_title("performance smoke");
    constexpr size_t size = 160;
    ndarray a = ndarray::ones<2>({ size, size });
    ndarray b = ndarray::ones<2>({ size, size });
    const auto start = std::chrono::steady_clock::now();
    ndarray c = a.matmul(b);
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    aver::verify(std::abs(c[0] - static_cast<double>(size)) < kTolerance, "matmul smoke value");
    log_value("160x160 matmul milliseconds", elapsed);
}

} // namespace

int main() {
    utils::console("===== swift-matrix C++20 library test suite =====\n").wait();
    log_value("hardware threads", static_cast<double>(std::thread::hardware_concurrency()));

    test_simd_backend();
    test_init();
    test_elementwise();
    test_stats();
    test_matrix_ops();
    test_sparse();
    test_utils();
    test_nan_inf();
    test_random_fft();
    test_numpy_interfaces();
    test_broadcast_and_indexing();
    test_complex();
    test_async_console();
    test_extended_matrix_api();
    test_performance_smoke();

    utils::console("\n===== ALL MATRIX TESTS PASSED =====\n").wait();
    return 0;
}
