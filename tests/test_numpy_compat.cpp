#include <np/compat/math.hpp>
#include <np/compat/reductions.hpp>

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string_view>
#include <vector>

using np::Mat;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

#define CHECK_UNARY(NAME, ARR, EXPR)                                                                 \
    do {                                                                                             \
        const Mat<double> input = (ARR);                                                             \
        Mat<double> expected = input;                                                                \
        for (std::size_t i = 0; i < input.size(); ++i) {                                             \
            const double x = input.dense_data[i];                                                    \
            expected.dense_data[i] = (EXPR);                                                         \
        }                                                                                            \
        utils::console("  " #NAME "\n").wait();                                                     \
        aver::verify(np::compat::allclose(np::compat::NAME(input), expected, 1e-12, 1e-12),          \
            "np::compat::" #NAME);                                                                   \
    } while (0)

#define CHECK_SCALAR(NAME, VALUE, EXPR)                                                              \
    do {                                                                                             \
        const double value = (VALUE);                                                                \
        const double expected = (EXPR);                                                              \
        aver::verify(std::abs(np::compat::NAME(value) - expected) < 1e-12, "np::compat::" #NAME " scalar"); \
    } while (0)

#define CHECK_BINARY(NAME, LHS, RHS, EXPR)                                                           \
    do {                                                                                             \
        const Mat<double> np_lhs = (LHS);                                                            \
        const Mat<double> np_rhs = (RHS);                                                            \
        const auto np_actual = np::compat::NAME(np_lhs, np_rhs);                                     \
        Mat<double> np_expected = np_lhs;                                                            \
        for (std::size_t i = 0; i < np_lhs.size(); ++i) {                                            \
            const double x = np_lhs.dense_data[i];                                                   \
            const double y = np_rhs.dense_data[i];                                                   \
            np_expected.dense_data[i] = (EXPR);                                                      \
        }                                                                                            \
        utils::console("  " #NAME "\n").wait();                                                     \
        aver::verify(np::compat::allclose(np_actual, np_expected, 1e-12, 1e-12), "np::compat::" #NAME); \
    } while (0)

#define CHECK_VALUE(NAME, ACTUAL, EXPECTED)                                                          \
    aver::verify(std::abs(static_cast<double>(ACTUAL) - static_cast<double>(EXPECTED)) < 1e-12,      \
        "np::compat::" #NAME)

#define CHECK_TRUE(NAME, ACTUAL)                                                                     \
    aver::verify(static_cast<bool>(ACTUAL), "np::compat::" #NAME)

void test_unary_math() {
    log_title("compat unary math");
    const Mat<double> positive = { 0.5, 1.0, 2.0, 4.0 };
    const Mat<double> unit = { -0.5, 0.0, 0.5 };
    const Mat<double> at_least_one = { 1.0, 2.0, 3.0 };
    const Mat<double> mixed = { -2.0, -0.0, 0.0, 3.0 };

    CHECK_UNARY(abs, mixed, std::abs(x));
    CHECK_UNARY(absolute, mixed, std::abs(x));
    CHECK_UNARY(fabs, mixed, std::fabs(x));
    CHECK_UNARY(negative, mixed, -x);
    CHECK_UNARY(positive, mixed, +x);
    CHECK_UNARY(sign, mixed, np::compat::sign(x));
    CHECK_UNARY(sqrt, positive, std::sqrt(x));
    CHECK_UNARY(cbrt, mixed, std::cbrt(x));
    CHECK_UNARY(square, mixed, x * x);
    CHECK_UNARY(exp, mixed, std::exp(x));
    CHECK_UNARY(exp2, mixed, std::exp2(x));
    CHECK_UNARY(expm1, mixed, std::expm1(x));
    CHECK_UNARY(log, positive, std::log(x));
    CHECK_UNARY(log2, positive, std::log2(x));
    CHECK_UNARY(log10, positive, std::log10(x));
    CHECK_UNARY(log1p, positive, std::log1p(x));
    CHECK_UNARY(sin, mixed, std::sin(x));
    CHECK_UNARY(cos, mixed, std::cos(x));
    CHECK_UNARY(tan, mixed, std::tan(x));
    CHECK_UNARY(asin, unit, std::asin(x));
    CHECK_UNARY(arcsin, unit, std::asin(x));
    CHECK_UNARY(acos, unit, std::acos(x));
    CHECK_UNARY(arccos, unit, std::acos(x));
    CHECK_UNARY(atan, mixed, std::atan(x));
    CHECK_UNARY(arctan, mixed, std::atan(x));
    CHECK_UNARY(sinh, mixed, std::sinh(x));
    CHECK_UNARY(cosh, mixed, std::cosh(x));
    CHECK_UNARY(tanh, mixed, std::tanh(x));
    CHECK_UNARY(asinh, mixed, std::asinh(x));
    CHECK_UNARY(arcsinh, mixed, std::asinh(x));
    CHECK_UNARY(acosh, at_least_one, std::acosh(x));
    CHECK_UNARY(arccosh, at_least_one, std::acosh(x));
    CHECK_UNARY(atanh, unit, std::atanh(x));
    CHECK_UNARY(arctanh, unit, std::atanh(x));
    CHECK_UNARY(degrees, mixed, x * 180.0 / std::numbers::pi_v<double>);
    CHECK_UNARY(rad2deg, mixed, x * 180.0 / std::numbers::pi_v<double>);
    CHECK_UNARY(radians, mixed, x * std::numbers::pi_v<double> / 180.0);
    CHECK_UNARY(deg2rad, mixed, x * std::numbers::pi_v<double> / 180.0);
    CHECK_UNARY(floor, mixed, std::floor(x));
    CHECK_UNARY(ceil, mixed, std::ceil(x));
    CHECK_UNARY(trunc, mixed, std::trunc(x));
    CHECK_UNARY(rint, mixed, std::nearbyint(x));
    CHECK_UNARY(fix, mixed, std::trunc(x));
    CHECK_UNARY(reciprocal, positive, 1.0 / x);
    CHECK_UNARY(sinc, unit, x == 0.0 ? 1.0 : std::sin(std::numbers::pi_v<double> * x) / (std::numbers::pi_v<double> * x));

    CHECK_SCALAR(sin, 0.5, std::sin(0.5));
    CHECK_SCALAR(sqrt, 9.0, 3.0);
}

void test_complex_and_predicates() {
    log_title("compat complex / predicates");
    const Mat<np::Complex> complex_values = { np::Complex(3.0, 4.0), np::Complex(1.0, -2.0) };
    const Mat<double> complex_abs = np::compat::abs(complex_values);
    const Mat<double> complex_absolute = np::compat::absolute(complex_values);
    aver::verify(std::abs(complex_abs[0] - 5.0) < 1e-12, "np::compat::abs complex");
    aver::verify(std::abs(complex_absolute[0] - 5.0) < 1e-12, "np::compat::absolute complex");
    const Mat<np::Complex> conjugate = np::compat::conj(complex_values);
    const Mat<np::Complex> conjugate_alias = np::compat::conjugate(complex_values);
    aver::verify(conjugate[0].real_part == 3.0 && conjugate[0].imag_part == -4.0, "np::compat::conj complex");
    aver::verify(conjugate_alias[0].real_part == 3.0 && conjugate_alias[0].imag_part == -4.0, "np::compat::conjugate complex");
    const Mat<double> real_part = np::compat::real(complex_values);
    const Mat<double> imag_part = np::compat::imag(complex_values);
    aver::verify(real_part[0] == 3.0 && imag_part[0] == 4.0, "np::compat::real/imag complex");
    const Mat<double> real_vector = np::compat::real(Mat<double>{ 1.0, 2.0 });
    const Mat<double> imag_vector = np::compat::imag(Mat<double>{ 1.0, 2.0 });
    aver::verify(real_vector[0] == 1.0 && imag_vector[1] == 0.0, "np::compat::real/imag real");
    const Mat<double> angle_real = np::compat::angle(Mat<double>{ -1.0, 1.0 });
    aver::verify(std::abs(angle_real[0] - std::numbers::pi_v<double>) < 1e-12 && angle_real[1] == 0.0,
        "np::compat::angle real");
    const Mat<double> angle = np::compat::angle(complex_values);
    aver::verify(std::abs(angle[0] - std::atan2(4.0, 3.0)) < 1e-12, "np::compat::angle complex");

    const Mat<double> values = { -1.0, 0.0, 1.0, std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN() };
    const Mat<bool> finite = np::compat::isfinite(values);
    const Mat<bool> infinite = np::compat::isinf(values);
    const Mat<bool> nan_values = np::compat::isnan(values);
    const Mat<bool> neg_inf = np::compat::isneginf(values);
    const Mat<bool> pos_inf = np::compat::isposinf(values);
    const Mat<bool> negative_sign = np::compat::signbit(values);
    aver::verify(finite[0] && !finite[3] && !finite[5], "np::compat::isfinite");
    aver::verify(!infinite[0] && infinite[3] && infinite[4], "np::compat::isinf");
    aver::verify(!nan_values[0] && nan_values[5], "np::compat::isnan");
    aver::verify(neg_inf[4] && !neg_inf[3], "np::compat::isneginf");
    aver::verify(pos_inf[3] && !pos_inf[4], "np::compat::isposinf");
    aver::verify(negative_sign[0] && !negative_sign[2], "np::compat::signbit");

    const Mat<double> sanitized = np::compat::nan_to_num(values, 42.0, 100.0, -100.0);
    aver::verify(sanitized[5] == 42.0 && sanitized[3] == 100.0 && sanitized[4] == -100.0,
        "np::compat::nan_to_num");

    const Mat<double> flags = { 0.0, 1.0, 2.0 };
    const Mat<bool> not_flags = np::compat::logical_not(flags);
    aver::verify(not_flags[0] && !not_flags[1], "np::compat::logical_not");
    aver::verify(np::compat::logical_not(false), "np::compat::logical_not scalar");

    const Mat<int> integers = { 1, 2, 3 };
    const Mat<int> inverted = np::compat::invert(integers);
    aver::verify(inverted[0] == ~1, "np::compat::invert");
    aver::verify(np::compat::bitwise_not(integers)[1] == ~2, "np::compat::bitwise_not");
    aver::verify(np::compat::bitwise_invert(integers)[2] == ~3, "np::compat::bitwise_invert");
    aver::verify(np::compat::invert(5) == ~5, "np::compat::invert scalar");
    aver::verify(np::compat::bitwise_not(5) == ~5, "np::compat::bitwise_not scalar");
    aver::verify(np::compat::bitwise_invert(5) == ~5, "np::compat::bitwise_invert scalar");
}

void test_binary_math() {
    log_title("compat binary math");
    const Mat<double> lhs = { 1.0, 2.0, 3.0, 4.0 };
    const Mat<double> rhs = { 4.0, 5.0, 6.0, 8.0 };

    CHECK_BINARY(add, lhs, rhs, x + y);
    CHECK_BINARY(subtract, lhs, rhs, x - y);
    CHECK_BINARY(multiply, lhs, rhs, x * y);
    CHECK_BINARY(divide, lhs, rhs, x / y);
    CHECK_BINARY(true_divide, lhs, rhs, x / y);
    CHECK_BINARY(floor_divide, lhs, rhs, std::floor(x / y));
    CHECK_BINARY(power, lhs, rhs, std::pow(x, y));
    CHECK_BINARY(pow, lhs, rhs, std::pow(x, y));
    CHECK_BINARY(float_power, lhs, rhs, std::pow(x, y));
    CHECK_BINARY(mod, lhs, rhs, x - std::floor(x / y) * y);
    CHECK_BINARY(remainder, lhs, rhs, x - std::floor(x / y) * y);
    CHECK_BINARY(fmod, lhs, rhs, std::fmod(x, y));
    CHECK_BINARY(maximum, lhs, rhs, std::max(x, y));
    CHECK_BINARY(minimum, lhs, rhs, std::min(x, y));
    CHECK_BINARY(fmax, lhs, rhs, std::fmax(x, y));
    CHECK_BINARY(fmin, lhs, rhs, std::fmin(x, y));
    CHECK_BINARY(hypot, lhs, rhs, std::hypot(x, y));
    CHECK_BINARY(atan2, lhs, rhs, std::atan2(x, y));
    CHECK_BINARY(arctan2, lhs, rhs, std::atan2(x, y));
    CHECK_BINARY(copysign, lhs, rhs, std::copysign(x, y));
    CHECK_BINARY(nextafter, lhs, rhs, std::nextafter(x, y));
    CHECK_BINARY(logaddexp, lhs, rhs, std::max(x, y) + std::log1p(std::exp(-std::abs(x - y))));
    CHECK_BINARY(logaddexp2, lhs, rhs, std::max(x, y) + std::log2(1.0 + std::pow(2.0, -std::abs(x - y))));
    CHECK_BINARY(heaviside, lhs, rhs, x < 0.0 ? 0.0 : (x > 0.0 ? 1.0 : y));

    const Mat<double> scalar_result = np::compat::add(lhs, 2.0);
    aver::verify(scalar_result[0] == 3.0 && scalar_result[3] == 6.0, "np::compat::add scalar rhs");
    const Mat<double> scalar_left = np::compat::add(2.0, lhs);
    aver::verify(scalar_left[0] == 3.0 && scalar_left[3] == 6.0, "np::compat::add scalar lhs");

    const Mat<int> ints = { 12, 18, 21 };
    const Mat<int> other_ints = { 8, 12, 14 };
    aver::verify(np::compat::gcd(ints, other_ints)[0] == 4, "np::compat::gcd");
    aver::verify(np::compat::lcm(ints, other_ints)[0] == 24, "np::compat::lcm");
    aver::verify(np::compat::bitwise_and(ints, other_ints)[0] == 8, "np::compat::bitwise_and");
    aver::verify(np::compat::bitwise_or(ints, other_ints)[0] == 12, "np::compat::bitwise_or");
    aver::verify(np::compat::bitwise_xor(ints, other_ints)[0] == 4, "np::compat::bitwise_xor");
    aver::verify(np::compat::left_shift(Mat<int>{ 1, 2, 3 }, Mat<int>{ 1, 2, 1 })[1] == 8,
        "np::compat::left_shift");
    aver::verify(np::compat::right_shift(Mat<int>{ 8, 16, 32 }, Mat<int>{ 1, 2, 3 })[1] == 4,
        "np::compat::right_shift");

    const Mat<bool> logical_and = np::compat::logical_and(Mat<int>{ 0, 1, 2 }, Mat<int>{ 1, 0, 3 });
    const Mat<bool> logical_or = np::compat::logical_or(Mat<int>{ 0, 1, 2 }, Mat<int>{ 0, 0, 3 });
    const Mat<bool> logical_xor = np::compat::logical_xor(Mat<int>{ 0, 1, 2 }, Mat<int>{ 1, 0, 3 });
    aver::verify(!logical_and[0] && logical_and[2], "np::compat::logical_and");
    aver::verify(!logical_or[0] && logical_or[2], "np::compat::logical_or");
    aver::verify(logical_xor[0] && logical_xor[1] && !logical_xor[2], "np::compat::logical_xor");

    const Mat<bool> equal = np::compat::equal(Mat<double>{ 1, 2, 3 }, Mat<double>{ 1, 0, 3 });
    const Mat<bool> not_equal = np::compat::not_equal(Mat<double>{ 1, 2, 3 }, Mat<double>{ 1, 0, 3 });
    const Mat<bool> less = np::compat::less(Mat<double>{ 1, 2, 3 }, Mat<double>{ 2, 2, 2 });
    const Mat<bool> less_equal = np::compat::less_equal(Mat<double>{ 1, 2, 3 }, Mat<double>{ 2, 2, 2 });
    const Mat<bool> greater = np::compat::greater(Mat<double>{ 1, 2, 3 }, Mat<double>{ 2, 2, 2 });
    const Mat<bool> greater_equal = np::compat::greater_equal(Mat<double>{ 1, 2, 3 }, Mat<double>{ 2, 2, 2 });
    aver::verify(equal[0] && !equal[1], "np::compat::equal");
    aver::verify(!not_equal[0] && not_equal[1], "np::compat::not_equal");
    aver::verify(less[0] && !less[1], "np::compat::less");
    aver::verify(less_equal[0] && less_equal[1] && !less_equal[2], "np::compat::less_equal");
    aver::verify(!greater[0] && !greater[1] && greater[2], "np::compat::greater");
    aver::verify(!greater_equal[0] && greater_equal[1] && greater_equal[2], "np::compat::greater_equal");

    aver::verify(np::compat::isclose(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 1.0 + 1e-7, 2.0 })[0],
        "np::compat::isclose");
    aver::verify(np::compat::allclose(Mat<double>{ 1.0, 2.0 }, Mat<double>{ 1.0 + 1e-7, 2.0 }),
        "np::compat::allclose");
    aver::verify(np::compat::array_equal(Mat<int>{ 1, 2 }, Mat<int>{ 1, 2 }), "np::compat::array_equal");

    const auto [quotient, remainder] = np::compat::divmod(Mat<double>{ 7.0, -7.0 }, Mat<double>{ 2.0, 2.0 });
    aver::verify(quotient[0] == 3.0 && remainder[0] == 1.0, "np::compat::divmod");
}

void test_reductions() {
    log_title("compat reductions");
    const Mat<double> values = { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } };
    CHECK_VALUE(sum, np::compat::sum(values), 21.0);
    CHECK_VALUE(prod, np::compat::prod(values), 720.0);
    CHECK_VALUE(mean, np::compat::mean(values), 3.5);
    CHECK_VALUE(var, np::compat::var(values), values.var());
    CHECK_VALUE(stddev, np::compat::stddev(values), values.std());
    CHECK_VALUE(std, np::compat::std(values), values.std());
    CHECK_VALUE(min, np::compat::min(values), 1.0);
    CHECK_VALUE(max, np::compat::max(values), 6.0);
    CHECK_VALUE(amin, np::compat::amin(values), 1.0);
    CHECK_VALUE(amax, np::compat::amax(values), 6.0);
    CHECK_VALUE(argmin, np::compat::argmin(values), 0);
    CHECK_VALUE(argmax, np::compat::argmax(values), 5);
    CHECK_VALUE(ptp, np::compat::ptp(values), 5.0);
    CHECK_VALUE(count_nonzero, np::compat::count_nonzero(values), 6);
    CHECK_VALUE(median, np::compat::median(Mat<double>{ 1.0, 2.0, 3.0, 4.0 }), 2.5);
    CHECK_VALUE(percentile, np::compat::percentile(Mat<double>{ 1.0, 2.0, 3.0, 4.0 }, 50.0), 2.5);
    CHECK_VALUE(quantile, np::compat::quantile(Mat<double>{ 1.0, 2.0, 3.0, 4.0 }, 0.5), 2.5);
    CHECK_TRUE(all, np::compat::all(Mat<bool>{ true, true }));
    CHECK_TRUE(any, np::compat::any(Mat<bool>{ false, true }));
    CHECK_VALUE(cumsum, np::compat::cumsum(Mat<double>{ 1.0, 2.0, 3.0 })[2], 6.0);
    CHECK_VALUE(cumprod, np::compat::cumprod(Mat<double>{ 1.0, 2.0, 3.0 })[2], 6.0);
    CHECK_VALUE(average, np::compat::average(values), 3.5);

    const Mat<double> sum_axis = np::compat::sum(values, 0);
    const Mat<double> prod_axis = np::compat::prod(values, 1);
    const Mat<double> mean_axis = np::compat::mean(values, 1);
    const Mat<double> cumsum_axis = np::compat::cumsum(values, 1);
    const Mat<size_t> argmax_axis = np::compat::argmax(values, 1);
    const Mat<bool> all_axis = np::compat::all(Mat<bool>{ { true, true }, { false, true } }, 1);
    aver::verify(sum_axis[0] == 5.0 && sum_axis[2] == 9.0, "np::compat::sum axis");
    aver::verify(prod_axis[0] == 6.0 && prod_axis[1] == 120.0, "np::compat::prod axis");
    aver::verify(mean_axis[0] == 2.0 && mean_axis[1] == 5.0, "np::compat::mean axis");
    aver::verify(cumsum_axis[2] == 6.0 && cumsum_axis[5] == 15.0, "np::compat::cumsum axis");
    aver::verify(argmax_axis[0] == 2 && argmax_axis[1] == 2, "np::compat::argmax axis");
    aver::verify(all_axis[0] && !all_axis[1], "np::compat::all axis");
    const Mat<size_t> argmin_axis = np::compat::argmin(values, 1);
    aver::verify(argmin_axis[0] == 0 && argmin_axis[1] == 0, "np::compat::argmin axis");
    const Mat<bool> any_axis = np::compat::any(Mat<bool>{ { false, true }, { false, false } }, 1);
    aver::verify(any_axis[0] && !any_axis[1], "np::compat::any axis");

    const Mat<double> with_nan = { 1.0, std::numeric_limits<double>::quiet_NaN(), 3.0 };
    CHECK_VALUE(nansum, np::compat::nansum(with_nan), 4.0);
    CHECK_VALUE(nanmean, np::compat::nanmean(with_nan), 2.0);
    CHECK_VALUE(nanvar, np::compat::nanvar(with_nan), 1.0);
    CHECK_VALUE(nanstd, np::compat::nanstd(with_nan), 1.0);
    CHECK_VALUE(nanmin, np::compat::nanmin(with_nan), 1.0);
    CHECK_VALUE(nanmax, np::compat::nanmax(with_nan), 3.0);
    CHECK_VALUE(nanprod, np::compat::nanprod(with_nan), 3.0);
    CHECK_VALUE(nanmedian, np::compat::nanmedian(with_nan), 2.0);
    CHECK_VALUE(nanpercentile, np::compat::nanpercentile(with_nan, 50.0), 2.0);
    CHECK_VALUE(nanquantile, np::compat::nanquantile(with_nan, 0.5), 2.0);
    CHECK_VALUE(nanargmin, np::compat::nanargmin(with_nan), 0);
    CHECK_VALUE(nanargmax, np::compat::nanargmax(with_nan), 2);

    const Mat<double> lhs = { 1.0, 2.0, 3.0, 4.0 };
    const Mat<double> rhs = { 2.0, 4.0, 6.0, 8.0 };
    CHECK_VALUE(cov, np::compat::cov(lhs, rhs), 3.3333333333333335);
    CHECK_VALUE(corrcoef, np::compat::corrcoef(lhs, rhs), 1.0);
}

} // namespace

int main() {
    utils::console("===== np::compat numeric core tests (batch 1) =====\n").wait();

    test_unary_math();
    test_complex_and_predicates();
    test_binary_math();
    test_reductions();

    utils::console("\n===== ALL np::compat BATCH 1 TESTS PASSED =====\n").wait();
    return 0;
}