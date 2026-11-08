#pragma once
#ifndef NP_COMPAT_MATH_HPP
#define NP_COMPAT_MATH_HPP

// NumPy-compatible element-wise math without code-generation macros.
//
// Every function is an explicit C++20 template constrained by DenseArray, so
// the same implementation accepts np::Mat<T> and the non-owning np::MatView<T>.
#include <np/mat_view.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace np::compat {

using np::Complex;
using np::Mat;
using np::MatView;

template <class T>
inline constexpr bool is_complex_v = std::is_same_v<std::remove_cv_t<T>, Complex>;

template <class A>
inline constexpr bool is_dense_array_v = requires(const A& a) {
    typename A::value_type;
    { a.size() } -> std::convertible_to<std::size_t>;
    { a[std::size_t{ 0 }] } -> std::convertible_to<typename A::value_type>;
};

template <class A>
concept DenseArray = is_dense_array_v<A>;

template <class A>
const auto& shape_of(const A& array) {
    if constexpr (requires { array.shape.size(); }) return array.shape;
    else return array.shape();
}

template <class A, class B>
using promote_t = std::common_type_t<typename A::value_type, typename B::value_type>;

template <DenseArray A, class Fn>
Mat<typename A::value_type> unary_apply(const A& input, Fn function) {
    using T = typename A::value_type;
    Mat<T> out = Mat<T>::uninitialized(shape_of(input), PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = static_cast<T>(function(input[i]));
    return out;
}

template <DenseArray A, class Fn>
Mat<bool> unary_apply_bool(const A& input, Fn function) {
    Mat<bool> out = Mat<bool>::uninitialized(shape_of(input), PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = static_cast<bool>(function(input[i]));
    return out;
}

template <DenseArray A, DenseArray B, class Fn>
Mat<promote_t<A, B>> binary_array_apply(const A& lhs, const B& rhs, Fn function) {
    using R = promote_t<A, B>;
    const std::vector<std::size_t> shape = detail::broadcast_shape(shape_of(lhs), shape_of(rhs));
    const std::vector<std::size_t> out_strides = detail::compute_strides(shape);
    const std::vector<std::size_t> lhs_strides = detail::compute_strides(shape_of(lhs));
    const std::vector<std::size_t> rhs_strides = detail::compute_strides(shape_of(rhs));
    Mat<R> out(shape, R{});
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::size_t lhs_index = detail::broadcast_offset(i, shape, out_strides, shape_of(lhs), lhs_strides);
        const std::size_t rhs_index = detail::broadcast_offset(i, shape, out_strides, shape_of(rhs), rhs_strides);
        out.dense_data[i] = static_cast<R>(function(lhs[lhs_index], rhs[rhs_index]));
    }
    return out;
}

template <DenseArray A, class S, class Fn>
Mat<promote_t<A, Mat<S>>> binary_scalar_apply(const A& lhs, S scalar, Fn function, bool scalar_left) {
    using R = std::common_type_t<typename A::value_type, S>;
    Mat<R> out = Mat<R>::uninitialized(shape_of(lhs), PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        out.dense_data[i] = scalar_left
            ? static_cast<R>(function(scalar, lhs[i]))
            : static_cast<R>(function(lhs[i], scalar));
    }
    return out;
}

template <DenseArray A, DenseArray B>
Mat<bool> compare_array(const A& lhs, const B& rhs, auto function) {
    const std::vector<std::size_t> shape = detail::broadcast_shape(shape_of(lhs), shape_of(rhs));
    const std::vector<std::size_t> out_strides = detail::compute_strides(shape);
    const std::vector<std::size_t> lhs_strides = detail::compute_strides(shape_of(lhs));
    const std::vector<std::size_t> rhs_strides = detail::compute_strides(shape_of(rhs));
    Mat<bool> out(shape, false);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::size_t lhs_index = detail::broadcast_offset(i, shape, out_strides, shape_of(lhs), lhs_strides);
        const std::size_t rhs_index = detail::broadcast_offset(i, shape, out_strides, shape_of(rhs), rhs_strides);
        out.dense_data[i] = function(lhs[lhs_index], rhs[rhs_index]);
    }
    return out;
}

template <DenseArray A, class S>
Mat<bool> compare_scalar(const A& lhs, S scalar, auto function, bool scalar_left) {
    Mat<bool> out = Mat<bool>::uninitialized(shape_of(lhs), PrecisionMode::DOUBLE);
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        out.dense_data[i] = scalar_left ? function(scalar, lhs[i]) : function(lhs[i], scalar);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Unary math: one explicit template per function, no macros.
// -----------------------------------------------------------------------------
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> abs(const A& input) { return unary_apply(input, [](auto x) { return std::abs(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> absolute(const A& input) { return abs(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> fabs(const A& input) { return unary_apply(input, [](auto x) { return std::fabs(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> negative(const A& input) { return unary_apply(input, [](auto x) { return -x; }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> positive(const A& input) { return unary_apply(input, [](auto x) { return +x; }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> sqrt(const A& input) { return unary_apply(input, [](auto x) { return std::sqrt(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> cbrt(const A& input) { return unary_apply(input, [](auto x) { return std::cbrt(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> square(const A& input) { return unary_apply(input, [](auto x) { return x * x; }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> exp(const A& input) { return unary_apply(input, [](auto x) { return std::exp(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> exp2(const A& input) { return unary_apply(input, [](auto x) { return std::exp2(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> expm1(const A& input) { return unary_apply(input, [](auto x) { return std::expm1(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> log(const A& input) { return unary_apply(input, [](auto x) { return std::log(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> log2(const A& input) { return unary_apply(input, [](auto x) { return std::log2(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> log10(const A& input) { return unary_apply(input, [](auto x) { return std::log10(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> log1p(const A& input) { return unary_apply(input, [](auto x) { return std::log1p(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> sin(const A& input) { return unary_apply(input, [](auto x) { return std::sin(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> cos(const A& input) { return unary_apply(input, [](auto x) { return std::cos(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> tan(const A& input) { return unary_apply(input, [](auto x) { return std::tan(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> asin(const A& input) { return unary_apply(input, [](auto x) { return std::asin(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> arcsin(const A& input) { return asin(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> acos(const A& input) { return unary_apply(input, [](auto x) { return std::acos(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> arccos(const A& input) { return acos(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> atan(const A& input) { return unary_apply(input, [](auto x) { return std::atan(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> arctan(const A& input) { return atan(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> sinh(const A& input) { return unary_apply(input, [](auto x) { return std::sinh(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> cosh(const A& input) { return unary_apply(input, [](auto x) { return std::cosh(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> tanh(const A& input) { return unary_apply(input, [](auto x) { return std::tanh(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> asinh(const A& input) { return unary_apply(input, [](auto x) { return std::asinh(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> arcsinh(const A& input) { return asinh(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> acosh(const A& input) { return unary_apply(input, [](auto x) { return std::acosh(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> arccosh(const A& input) { return acosh(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> atanh(const A& input) { return unary_apply(input, [](auto x) { return std::atanh(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> arctanh(const A& input) { return atanh(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> degrees(const A& input) {
    return unary_apply(input, [](auto x) { return x * 180.0 / std::numbers::pi_v<double>; });
}
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> rad2deg(const A& input) { return degrees(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> radians(const A& input) {
    return unary_apply(input, [](auto x) { return x * std::numbers::pi_v<double> / 180.0; });
}
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> deg2rad(const A& input) { return radians(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> floor(const A& input) { return unary_apply(input, [](auto x) { return std::floor(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> ceil(const A& input) { return unary_apply(input, [](auto x) { return std::ceil(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> trunc(const A& input) { return unary_apply(input, [](auto x) { return std::trunc(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> rint(const A& input) { return unary_apply(input, [](auto x) { return std::nearbyint(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> fix(const A& input) { return trunc(input); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> reciprocal(const A& input) { return unary_apply(input, [](auto x) { return 1.0 / x; }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> sinc(const A& input) {
    return unary_apply(input, [](auto x) {
        return x == 0 ? 1.0 : std::sin(std::numbers::pi_v<double> * x) / (std::numbers::pi_v<double> * x);
        });
}

template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> sign(const A& input) {
    return unary_apply(input, [](auto x) {
        if (std::isnan(x)) return x;
        return x > 0 ? static_cast<decltype(x)>(1) : (x < 0 ? static_cast<decltype(x)>(-1) : static_cast<decltype(x)>(0));
        });
}

template <DenseArray A>
Mat<bool> logical_not(const A& input) {
    return unary_apply_bool(input, [](auto x) { return x == 0; });
}

template <DenseArray A> requires std::integral<typename A::value_type>
Mat<typename A::value_type> invert(const A& input) {
    return unary_apply(input, [](auto x) { return static_cast<typename A::value_type>(~x); });
}
template <DenseArray A> requires std::integral<typename A::value_type>
Mat<typename A::value_type> bitwise_not(const A& input) { return invert(input); }
template <DenseArray A> requires std::integral<typename A::value_type>
Mat<typename A::value_type> bitwise_invert(const A& input) { return invert(input); }

template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<bool> isfinite(const A& input) { return unary_apply_bool(input, [](auto x) { return std::isfinite(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<bool> isinf(const A& input) { return unary_apply_bool(input, [](auto x) { return std::isinf(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<bool> isnan(const A& input) { return unary_apply_bool(input, [](auto x) { return std::isnan(x); }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<bool> isneginf(const A& input) { return unary_apply_bool(input, [](auto x) { return std::isinf(x) && x < 0; }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<bool> isposinf(const A& input) { return unary_apply_bool(input, [](auto x) { return std::isinf(x) && x > 0; }); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<bool> signbit(const A& input) { return unary_apply_bool(input, [](auto x) { return std::signbit(x); }); }

template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> nan_to_num(const A& input,
    typename A::value_type nan_value = 0,
    typename A::value_type posinf_value = std::numeric_limits<typename A::value_type>::max(),
    typename A::value_type neginf_value = -std::numeric_limits<typename A::value_type>::max()) {
    return unary_apply(input, [=](auto x) {
        if (std::isnan(x)) return nan_value;
        if (std::isinf(x)) return x > 0 ? posinf_value : neginf_value;
        return static_cast<typename A::value_type>(x);
        });
}

// Scalar overloads.
template <std::floating_point T> T abs(T x) { return std::abs(x); }
template <std::floating_point T> T absolute(T x) { return std::abs(x); }
template <std::floating_point T> T fabs(T x) { return std::fabs(x); }
template <std::floating_point T> T negative(T x) { return -x; }
template <std::floating_point T> T positive(T x) { return +x; }
template <std::floating_point T> T sqrt(T x) { return std::sqrt(x); }
template <std::floating_point T> T cbrt(T x) { return std::cbrt(x); }
template <std::floating_point T> T square(T x) { return x * x; }
template <std::floating_point T> T exp(T x) { return std::exp(x); }
template <std::floating_point T> T exp2(T x) { return std::exp2(x); }
template <std::floating_point T> T expm1(T x) { return std::expm1(x); }
template <std::floating_point T> T log(T x) { return std::log(x); }
template <std::floating_point T> T log2(T x) { return std::log2(x); }
template <std::floating_point T> T log10(T x) { return std::log10(x); }
template <std::floating_point T> T log1p(T x) { return std::log1p(x); }
template <std::floating_point T> T sin(T x) { return std::sin(x); }
template <std::floating_point T> T cos(T x) { return std::cos(x); }
template <std::floating_point T> T tan(T x) { return std::tan(x); }
template <std::floating_point T> T asin(T x) { return std::asin(x); }
template <std::floating_point T> T arcsin(T x) { return std::asin(x); }
template <std::floating_point T> T acos(T x) { return std::acos(x); }
template <std::floating_point T> T arccos(T x) { return std::acos(x); }
template <std::floating_point T> T atan(T x) { return std::atan(x); }
template <std::floating_point T> T arctan(T x) { return std::atan(x); }
template <std::floating_point T> T sinh(T x) { return std::sinh(x); }
template <std::floating_point T> T cosh(T x) { return std::cosh(x); }
template <std::floating_point T> T tanh(T x) { return std::tanh(x); }
template <std::floating_point T> T asinh(T x) { return std::asinh(x); }
template <std::floating_point T> T arcsinh(T x) { return std::asinh(x); }
template <std::floating_point T> T acosh(T x) { return std::acosh(x); }
template <std::floating_point T> T arccosh(T x) { return std::acosh(x); }
template <std::floating_point T> T atanh(T x) { return std::atanh(x); }
template <std::floating_point T> T arctanh(T x) { return std::atanh(x); }
template <std::floating_point T> T degrees(T x) { return x * static_cast<T>(180.0 / std::numbers::pi_v<double>); }
template <std::floating_point T> T rad2deg(T x) { return degrees(x); }
template <std::floating_point T> T radians(T x) { return x * static_cast<T>(std::numbers::pi_v<double> / 180.0); }
template <std::floating_point T> T deg2rad(T x) { return radians(x); }
template <std::floating_point T> T floor(T x) { return std::floor(x); }
template <std::floating_point T> T ceil(T x) { return std::ceil(x); }
template <std::floating_point T> T trunc(T x) { return std::trunc(x); }
template <std::floating_point T> T rint(T x) { return std::nearbyint(x); }
template <std::floating_point T> T fix(T x) { return std::trunc(x); }
template <std::floating_point T> T reciprocal(T x) { return T(1) / x; }
template <std::floating_point T> T sinc(T x) {
    return x == T(0) ? T(1) : std::sin(std::numbers::pi_v<double> * x) / (std::numbers::pi_v<double> * x);
}
template <std::floating_point T> T sign(T x) {
    if (std::isnan(x)) return x;
    return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0));
}
template <std::floating_point T> T nan_to_num(T x) {
    if (std::isnan(x)) return T(0);
    if (std::isinf(x)) return x > 0 ? std::numeric_limits<T>::max() : -std::numeric_limits<T>::max();
    return x;
}
inline bool logical_not(bool x) { return !x; }
template <std::integral T> T invert(T x) { return static_cast<T>(~x); }
template <std::integral T> T bitwise_not(T x) { return invert(x); }
template <std::integral T> T bitwise_invert(T x) { return invert(x); }
template <std::floating_point T> bool isfinite(T x) { return std::isfinite(x); }
template <std::floating_point T> bool isinf(T x) { return std::isinf(x); }
template <std::floating_point T> bool isnan(T x) { return std::isnan(x); }
template <std::floating_point T> bool isneginf(T x) { return std::isinf(x) && x < T(0); }
template <std::floating_point T> bool isposinf(T x) { return std::isinf(x) && x > T(0); }
template <std::floating_point T> bool signbit(T x) { return std::signbit(x); }

// Complex helpers (element type changes).
inline Mat<double> abs(const Mat<Complex>& input) {
    Mat<double> out = Mat<double>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = np::abs_value(input.dense_data[i]);
    return out;
}
inline double abs(const Complex& value) { return np::abs_value(value); }
inline Mat<double> absolute(const Mat<Complex>& input) { return abs(input); }
inline double absolute(const Complex& value) { return abs(value); }
inline Mat<Complex> conjugate(const Mat<Complex>& input) {
    Mat<Complex> out = Mat<Complex>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = np::conj_value(input.dense_data[i]);
    return out;
}
inline Mat<Complex> conj(const Mat<Complex>& input) { return conjugate(input); }
inline Complex conjugate(const Complex& value) { return np::conj_value(value); }
inline Complex conj(const Complex& value) { return np::conj_value(value); }
inline Mat<double> real(const Mat<Complex>& input) {
    Mat<double> out = Mat<double>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = input.dense_data[i].real_part;
    return out;
}
inline double real(const Complex& value) { return value.real_part; }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> real(const A& input) { return unary_apply(input, [](auto x) { return x; }); }
template <std::floating_point T> T real(T value) { return value; }
inline Mat<double> imag(const Mat<Complex>& input) {
    Mat<double> out = Mat<double>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = input.dense_data[i].imag_part;
    return out;
}
inline double imag(const Complex& value) { return value.imag_part; }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> imag(const A& input) { return Mat<typename A::value_type>(shape_of(input), 0); }
template <std::floating_point T> T imag(T) { return T(0); }
inline Mat<double> angle(const Mat<Complex>& input) {
    Mat<double> out = Mat<double>::uninitialized(input.shape, input.precision_mode);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = std::atan2(input.dense_data[i].imag_part, input.dense_data[i].real_part);
    return out;
}
inline double angle(const Complex& value) { return std::atan2(value.imag_part, value.real_part); }
template <DenseArray A> requires std::floating_point<typename A::value_type>
Mat<typename A::value_type> angle(const A& input) {
    return unary_apply(input, [](auto x) { return x < 0 ? std::numbers::pi_v<double> : 0.0; });
}
template <std::floating_point T> T angle(T x) { return x < 0 ? std::numbers::pi_v<T> : T(0); }

// -----------------------------------------------------------------------------
// Binary math: explicit templates, array/array, array/scalar, scalar/array.
// -----------------------------------------------------------------------------
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> add(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x + y; }); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<typename A::value_type, S>> add(const A& lhs, S rhs) {
    return binary_scalar_apply(lhs, rhs, [](auto x, auto y) { return x + y; }, false);
}
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<S, typename B::value_type>> add(S lhs, const B& rhs) {
    return binary_scalar_apply(rhs, lhs, [](auto x, auto y) { return x + y; }, true);
}

template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> subtract(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x - y; }); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<typename A::value_type, S>> subtract(const A& lhs, S rhs) {
    return binary_scalar_apply(lhs, rhs, [](auto x, auto y) { return x - y; }, false);
}
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<S, typename B::value_type>> subtract(S lhs, const B& rhs) {
    return binary_scalar_apply(rhs, lhs, [](auto x, auto y) { return x - y; }, true);
}

template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> multiply(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x * y; }); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<typename A::value_type, S>> multiply(const A& lhs, S rhs) {
    return binary_scalar_apply(lhs, rhs, [](auto x, auto y) { return x * y; }, false);
}
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<S, typename B::value_type>> multiply(S lhs, const B& rhs) {
    return binary_scalar_apply(rhs, lhs, [](auto x, auto y) { return x * y; }, true);
}

template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> divide(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x / y; }); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<typename A::value_type, S>> divide(const A& lhs, S rhs) {
    return binary_scalar_apply(lhs, rhs, [](auto x, auto y) { return x / y; }, false);
}
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<S, typename B::value_type>> divide(S lhs, const B& rhs) {
    return binary_scalar_apply(rhs, lhs, [](auto x, auto y) { return x / y; }, true);
}
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> true_divide(const A& lhs, const B& rhs) { return divide(lhs, rhs); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> floor_divide(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::floor(x / y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> power(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::pow(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> pow(const A& lhs, const B& rhs) { return power(lhs, rhs); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<std::common_type_t<typename A::value_type, S>> power(const A& lhs, S rhs) {
    return binary_scalar_apply(lhs, rhs, [](auto x, auto y) { return std::pow(x, y); }, false);
}
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> float_power(const A& lhs, const B& rhs) { return power(lhs, rhs); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> mod(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x - std::floor(x / y) * y; }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> remainder(const A& lhs, const B& rhs) { return mod(lhs, rhs); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> fmod(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::fmod(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> maximum(const A& lhs, const B& rhs) {
    return binary_array_apply(lhs, rhs, [](auto x, auto y) {
        if constexpr (std::is_floating_point_v<decltype(x)>) {
            if (std::isnan(x) || std::isnan(y)) return std::numeric_limits<decltype(x)>::quiet_NaN();
        }
        return std::max(x, y);
        });
}
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> minimum(const A& lhs, const B& rhs) {
    return binary_array_apply(lhs, rhs, [](auto x, auto y) {
        if constexpr (std::is_floating_point_v<decltype(x)>) {
            if (std::isnan(x) || std::isnan(y)) return std::numeric_limits<decltype(x)>::quiet_NaN();
        }
        return std::min(x, y);
        });
}
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> fmax(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::fmax(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> fmin(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::fmin(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> hypot(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::hypot(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> atan2(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::atan2(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> arctan2(const A& lhs, const B& rhs) { return atan2(lhs, rhs); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> copysign(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::copysign(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> nextafter(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::nextafter(x, y); }); }
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> logaddexp(const A& lhs, const B& rhs) {
    return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::max(x, y) + std::log1p(std::exp(-std::abs(x - y))); });
}
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> logaddexp2(const A& lhs, const B& rhs) {
    return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::max(x, y) + std::log2(1.0 + std::pow(2.0, -std::abs(x - y))); });
}
template <DenseArray A, DenseArray B> requires (!is_complex_v<typename A::value_type> && !is_complex_v<typename B::value_type>)
Mat<promote_t<A, B>> heaviside(const A& lhs, const B& rhs) {
    return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x < 0 ? decltype(x)(0) : (x > 0 ? decltype(x)(1) : y); });
}

template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> gcd(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::gcd(x, y); }); }
template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> lcm(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return std::lcm(x, y); }); }
template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> bitwise_and(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x & y; }); }
template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> bitwise_or(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x | y; }); }
template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> bitwise_xor(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x ^ y; }); }
template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> left_shift(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x << y; }); }
template <DenseArray A, DenseArray B> requires std::integral<typename A::value_type> && std::integral<typename B::value_type>
Mat<promote_t<A, B>> right_shift(const A& lhs, const B& rhs) { return binary_array_apply(lhs, rhs, [](auto x, auto y) { return x >> y; }); }

template <DenseArray A, DenseArray B>
Mat<bool> logical_and(const A& lhs, const B& rhs) {
    return compare_array(lhs, rhs, [](auto x, auto y) { return (x != 0) && (y != 0); });
}
template <DenseArray A, DenseArray B>
Mat<bool> logical_or(const A& lhs, const B& rhs) {
    return compare_array(lhs, rhs, [](auto x, auto y) { return (x != 0) || (y != 0); });
}
template <DenseArray A, DenseArray B>
Mat<bool> logical_xor(const A& lhs, const B& rhs) {
    return compare_array(lhs, rhs, [](auto x, auto y) { return (x != 0) != (y != 0); });
}

template <DenseArray A, DenseArray B>
Mat<bool> equal(const A& lhs, const B& rhs) { return compare_array(lhs, rhs, [](auto x, auto y) { return x == y; }); }
template <DenseArray A, DenseArray B>
Mat<bool> not_equal(const A& lhs, const B& rhs) { return compare_array(lhs, rhs, [](auto x, auto y) { return x != y; }); }
template <DenseArray A, DenseArray B>
Mat<bool> less(const A& lhs, const B& rhs) { return compare_array(lhs, rhs, [](auto x, auto y) { return x < y; }); }
template <DenseArray A, DenseArray B>
Mat<bool> less_equal(const A& lhs, const B& rhs) { return compare_array(lhs, rhs, [](auto x, auto y) { return x <= y; }); }
template <DenseArray A, DenseArray B>
Mat<bool> greater(const A& lhs, const B& rhs) { return compare_array(lhs, rhs, [](auto x, auto y) { return x > y; }); }
template <DenseArray A, DenseArray B>
Mat<bool> greater_equal(const A& lhs, const B& rhs) { return compare_array(lhs, rhs, [](auto x, auto y) { return x >= y; }); }

template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<bool> equal(const A& lhs, S rhs) { return compare_scalar(lhs, rhs, [](auto x, auto y) { return x == y; }, false); }
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<bool> equal(S lhs, const B& rhs) { return compare_scalar(rhs, lhs, [](auto x, auto y) { return x == y; }, true); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<bool> not_equal(const A& lhs, S rhs) { return compare_scalar(lhs, rhs, [](auto x, auto y) { return x != y; }, false); }
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<bool> not_equal(S lhs, const B& rhs) { return compare_scalar(rhs, lhs, [](auto x, auto y) { return x != y; }, true); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<bool> less(const A& lhs, S rhs) { return compare_scalar(lhs, rhs, [](auto x, auto y) { return x < y; }, false); }
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<bool> less(S lhs, const B& rhs) { return compare_scalar(rhs, lhs, [](auto x, auto y) { return x < y; }, true); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<bool> less_equal(const A& lhs, S rhs) { return compare_scalar(lhs, rhs, [](auto x, auto y) { return x <= y; }, false); }
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<bool> less_equal(S lhs, const B& rhs) { return compare_scalar(rhs, lhs, [](auto x, auto y) { return x <= y; }, true); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<bool> greater(const A& lhs, S rhs) { return compare_scalar(lhs, rhs, [](auto x, auto y) { return x > y; }, false); }
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<bool> greater(S lhs, const B& rhs) { return compare_scalar(rhs, lhs, [](auto x, auto y) { return x > y; }, true); }
template <DenseArray A, class S> requires std::is_arithmetic_v<S>
Mat<bool> greater_equal(const A& lhs, S rhs) { return compare_scalar(lhs, rhs, [](auto x, auto y) { return x >= y; }, false); }
template <class S, DenseArray B> requires std::is_arithmetic_v<S>
Mat<bool> greater_equal(S lhs, const B& rhs) { return compare_scalar(rhs, lhs, [](auto x, auto y) { return x >= y; }, true); }

template <DenseArray A, DenseArray B>
Mat<bool> isclose(const A& lhs, const B& rhs, double rtol = 1e-5, double atol = 1e-8) {
    return compare_array(lhs, rhs, [rtol, atol](auto x, auto y) {
        return std::abs(static_cast<double>(x) - static_cast<double>(y)) <=
            atol + rtol * std::abs(static_cast<double>(y));
        });
}
template <DenseArray A, DenseArray B>
bool allclose(const A& lhs, const B& rhs, double rtol = 1e-5, double atol = 1e-8) {
    if (shape_of(lhs) != shape_of(rhs)) return false;
    const Mat<bool> close = isclose(lhs, rhs, rtol, atol);
    return close.all();
}
template <DenseArray A, DenseArray B>
bool array_equal(const A& lhs, const B& rhs) {
    if (shape_of(lhs) != shape_of(rhs)) return false;
    for (std::size_t i = 0; i < lhs.size(); ++i) if (lhs[i] != rhs[i]) return false;
    return true;
}

template <DenseArray A, DenseArray B>
std::pair<Mat<promote_t<A, B>>, Mat<promote_t<A, B>>> divmod(const A& lhs, const B& rhs) {
    using R = promote_t<A, B>;
    const std::vector<std::size_t> shape = detail::broadcast_shape(shape_of(lhs), shape_of(rhs));
    const std::vector<std::size_t> out_strides = detail::compute_strides(shape);
    const std::vector<std::size_t> lhs_strides = detail::compute_strides(shape_of(lhs));
    const std::vector<std::size_t> rhs_strides = detail::compute_strides(shape_of(rhs));
    Mat<R> quotient(shape, R{});
    Mat<R> remainder(shape, R{});
    for (std::size_t i = 0; i < quotient.size(); ++i) {
        const std::size_t lhs_index = detail::broadcast_offset(i, shape, out_strides, shape_of(lhs), lhs_strides);
        const std::size_t rhs_index = detail::broadcast_offset(i, shape, out_strides, shape_of(rhs), rhs_strides);
        const R x = static_cast<R>(lhs[lhs_index]);
        const R y = static_cast<R>(rhs[rhs_index]);
        const R q = std::floor(x / y);
        quotient.dense_data[i] = q;
        remainder.dense_data[i] = x - q * y;
    }
    return { quotient, remainder };
}

} // namespace np::compat

#endif // NP_COMPAT_MATH_HPP