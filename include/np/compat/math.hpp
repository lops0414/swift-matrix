#pragma once
#ifndef NP_COMPAT_MATH_HPP
#define NP_COMPAT_MATH_HPP

#include <np/core/matrix.hpp>

export namespace np::compat {

// ============================================================================
// 1. Unified DenseArray concepts, view/mat adapters & axis layout helpers
// ============================================================================

template <class T> inline constexpr bool is_complex_v = std::is_same_v<std::remove_cvref_t<T>, np::Complex>;

template <class T> struct is_mat_type : std::false_type {};
template <np::NumericType T> struct is_mat_type<np::Mat<T>> : std::true_type {};

template <class T> struct is_mat_view_type : std::false_type {};
template <class T> struct is_mat_view_type<np::MatView<T>> : std::true_type {};

template <class T>
inline constexpr bool is_dense_array_v =
    is_mat_type<std::remove_cvref_t<T>>::value || is_mat_view_type<std::remove_cvref_t<T>>::value;

template <class T>
concept DenseArray = is_dense_array_v<T>;

template <class A, class B>
using promote_t = std::conditional_t<
    is_complex_v<A> || is_complex_v<B>, np::Complex,
    std::common_type_t<std::remove_cvref_t<A>, std::remove_cvref_t<B>>>;

template <DenseArray A>
inline const std::vector<std::size_t>& shape_of(const A& a) noexcept {
    if constexpr (is_mat_type<std::remove_cvref_t<A>>::value) return a.shape;
    else return a.shape();
}

template <DenseArray A>
inline decltype(auto) as_mat(const A& a) {
    if constexpr (is_mat_type<std::remove_cvref_t<A>>::value) return (a);
    else return a.to_owned();
}

template <DenseArray A>
inline std::vector<np::Mat<typename std::remove_cvref_t<A>::value_type>> as_mat_vec(const std::vector<A>& items) {
    using T = typename std::remove_cvref_t<A>::value_type;
    std::vector<np::Mat<T>> out;
    out.reserve(items.size());
    for (const auto& item : items) out.push_back(as_mat(item));
    return out;
}

inline std::size_t shape_product(const std::vector<std::size_t>& s) noexcept {
    if (s.empty()) return 0;
    std::size_t n = 1;
    for (std::size_t d : s) n *= d;
    return n;
}

inline std::size_t normalize_axis(int axis, std::size_t ndim) {
    assert(ndim > 0);
    const int n = static_cast<int>(ndim);
    const int a = axis < 0 ? axis + n : axis;
    assert(a >= 0 && a < n);
    return static_cast<std::size_t>(a);
}

inline std::size_t normalize_axis_index(int axis, std::size_t ndim) {
    return normalize_axis(axis, ndim);
}

struct AxisLayout {
    std::size_t axis = 0, pre = 1, axis_size = 0, post = 1;
    std::vector<std::size_t> out_shape;
};

inline AxisLayout make_axis_layout(const std::vector<std::size_t>& shape, int axis_in) {
    AxisLayout l;
    l.axis = normalize_axis(axis_in, shape.size());
    l.axis_size = shape[l.axis];
    for (std::size_t i = 0; i < l.axis; ++i) l.pre *= shape[i];
    for (std::size_t i = l.axis + 1; i < shape.size(); ++i) l.post *= shape[i];
    for (std::size_t i = 0; i < shape.size(); ++i) if (i != l.axis) l.out_shape.push_back(shape[i]);
    if (l.out_shape.empty()) l.out_shape = {1};
    return l;
}

template <class T>
inline bool nan_less(const T& a, const T& b) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(a)) return false;
        if (std::isnan(b)) return true;
        return a < b;
    } else return a < b;
}

template <class OutT, DenseArray A, class Fn>
inline np::Mat<OutT> unary_apply(const A& input, Fn&& fn) {
    const auto& s = shape_of(input);
    np::Mat<OutT> out = np::Mat<OutT>::uninitialized(s);
    const std::size_t n = input.size();
    if constexpr (std::is_same_v<typename A::value_type, bool> || std::is_same_v<OutT, bool>) {
        for (std::size_t i = 0; i < n; ++i) out.dense_data[i] = static_cast<OutT>(fn(input[i]));
    } else if constexpr (is_mat_type<std::remove_cvref_t<A>>::value) {
        std::vector<typename A::value_type> tmp;
        const auto* ptr = input.get_data_ptr(tmp);
        np::parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) out.dense_data[i] = static_cast<OutT>(fn(ptr[i]));
        }, np::bandwidth_threads);
    } else {
        if (input.is_contiguous()) {
            const auto* ptr = input.data().data();
            np::parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) out.dense_data[i] = static_cast<OutT>(fn(ptr[i]));
            }, np::bandwidth_threads);
        } else {
            for (std::size_t i = 0; i < n; ++i) out.dense_data[i] = static_cast<OutT>(fn(input[i]));
        }
    }
    return out;
}

template <DenseArray A, class Fn>
inline np::Mat<bool> unary_apply_bool(const A& input, Fn&& fn) {
    return unary_apply<bool>(input, std::forward<Fn>(fn));
}

template <class OutT, DenseArray L, DenseArray R, class Fn>
inline np::Mat<OutT> binary_array_apply(const L& lhs, const R& rhs, Fn&& fn) {
    const auto& ls = shape_of(lhs);
    const auto& rs = shape_of(rhs);
    const auto os = np::broadcast_shape(ls, rs);
    np::Mat<OutT> out = np::Mat<OutT>::uninitialized(os);
    const std::size_t n = out.size();
    if (ls == os && rs == os) {
        if constexpr (is_mat_type<std::remove_cvref_t<L>>::value && is_mat_type<std::remove_cvref_t<R>>::value &&
                      !std::is_same_v<typename L::value_type, bool> && !std::is_same_v<typename R::value_type, bool> &&
                      !std::is_same_v<OutT, bool>) {
            std::vector<typename L::value_type> tl; const auto* lp = lhs.get_data_ptr(tl);
            std::vector<typename R::value_type> tr; const auto* rp = rhs.get_data_ptr(tr);
            np::parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) out.dense_data[i] = static_cast<OutT>(fn(lp[i], rp[i]));
            }, np::bandwidth_threads);
            return out;
        }
        for (std::size_t i = 0; i < n; ++i) out.dense_data[i] = static_cast<OutT>(fn(lhs[i], rhs[i]));
        return out;
    }
    const auto ost = np::compute_strides(os), lst = np::compute_strides(ls), rst = np::compute_strides(rs);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t li = np::broadcast_offset(i, os, ost, ls, lst);
        const std::size_t ri = np::broadcast_offset(i, os, ost, rs, rst);
        out.dense_data[i] = static_cast<OutT>(fn(lhs[li], rhs[ri]));
    }
    return out;
}

template <class OutT, DenseArray A, np::NumericType S, class Fn>
inline np::Mat<OutT> binary_scalar_apply(const A& a, const S& s, Fn&& fn, bool left_scalar = false) {
    return unary_apply<OutT>(a, [&](const auto& v) { return left_scalar ? fn(s, v) : fn(v, s); });
}

template <DenseArray L, DenseArray R, class Fn>
inline np::Mat<bool> compare_array(const L& l, const R& r, Fn&& fn) {
    return binary_array_apply<bool>(l, r, std::forward<Fn>(fn));
}

template <DenseArray A, np::NumericType S, class Fn>
inline np::Mat<bool> compare_scalar(const A& a, const S& s, Fn&& fn, bool left = false) {
    return binary_scalar_apply<bool>(a, s, std::forward<Fn>(fn), left);
}

// ============================================================================
// 2. Unary math (array + scalar overloads)
// ============================================================================

#define NP_COMPAT_UNARY_REAL(NAME, EXPR) \
    template <np::NumericType T> requires (!is_complex_v<T>) \
    inline auto NAME(T x) { using R = std::conditional_t<std::is_floating_point_v<T>, T, double>; const R v = static_cast<R>(x); return static_cast<R>(EXPR); } \
    template <DenseArray A> requires (!is_complex_v<typename A::value_type>) \
    inline auto NAME(const A& a) { using T = typename A::value_type; using R = std::conditional_t<std::is_floating_point_v<T>, T, double>; return unary_apply<R>(a, [](T x) { const R v = static_cast<R>(x); return static_cast<R>(EXPR); }); }

NP_COMPAT_UNARY_REAL(fabs, std::fabs(v))
NP_COMPAT_UNARY_REAL(sqrt, std::sqrt(v))
NP_COMPAT_UNARY_REAL(cbrt, std::cbrt(v))
NP_COMPAT_UNARY_REAL(exp, std::exp(v))
NP_COMPAT_UNARY_REAL(exp2, std::exp2(v))
NP_COMPAT_UNARY_REAL(expm1, std::expm1(v))
NP_COMPAT_UNARY_REAL(log, std::log(v))
NP_COMPAT_UNARY_REAL(log2, std::log2(v))
NP_COMPAT_UNARY_REAL(log10, std::log10(v))
NP_COMPAT_UNARY_REAL(log1p, std::log1p(v))
NP_COMPAT_UNARY_REAL(sin, std::sin(v))
NP_COMPAT_UNARY_REAL(cos, std::cos(v))
NP_COMPAT_UNARY_REAL(tan, std::tan(v))
NP_COMPAT_UNARY_REAL(asin, std::asin(v))
NP_COMPAT_UNARY_REAL(arcsin, std::asin(v))
NP_COMPAT_UNARY_REAL(acos, std::acos(v))
NP_COMPAT_UNARY_REAL(arccos, std::acos(v))
NP_COMPAT_UNARY_REAL(atan, std::atan(v))
NP_COMPAT_UNARY_REAL(arctan, std::atan(v))
NP_COMPAT_UNARY_REAL(sinh, std::sinh(v))
NP_COMPAT_UNARY_REAL(cosh, std::cosh(v))
NP_COMPAT_UNARY_REAL(tanh, std::tanh(v))
NP_COMPAT_UNARY_REAL(asinh, std::asinh(v))
NP_COMPAT_UNARY_REAL(arcsinh, std::asinh(v))
NP_COMPAT_UNARY_REAL(acosh, std::acosh(v))
NP_COMPAT_UNARY_REAL(arccosh, std::acosh(v))
NP_COMPAT_UNARY_REAL(atanh, std::atanh(v))
NP_COMPAT_UNARY_REAL(arctanh, std::atanh(v))
NP_COMPAT_UNARY_REAL(degrees, v * (R(180) / std::numbers::pi_v<R>))
NP_COMPAT_UNARY_REAL(rad2deg, v * (R(180) / std::numbers::pi_v<R>))
NP_COMPAT_UNARY_REAL(radians, v * (std::numbers::pi_v<R> / R(180)))
NP_COMPAT_UNARY_REAL(deg2rad, v * (std::numbers::pi_v<R> / R(180)))
NP_COMPAT_UNARY_REAL(floor, std::floor(v))
NP_COMPAT_UNARY_REAL(ceil, std::ceil(v))
NP_COMPAT_UNARY_REAL(trunc, std::trunc(v))
NP_COMPAT_UNARY_REAL(rint, std::nearbyint(v))
NP_COMPAT_UNARY_REAL(fix, std::trunc(v))
NP_COMPAT_UNARY_REAL(reciprocal, R(1) / v)
NP_COMPAT_UNARY_REAL(sinc, v == R(0) ? R(1) : std::sin(std::numbers::pi_v<R> * v) / (std::numbers::pi_v<R> * v))
#undef NP_COMPAT_UNARY_REAL

// Complex-capable unary ops
inline double abs(const np::Complex& z) { return np::abs_value(z); }
template <np::NumericType T> requires (!is_complex_v<T>)
inline T abs(T x) { if constexpr (std::is_unsigned_v<T>) return x; else return static_cast<T>(std::abs(x)); }
template <DenseArray A>
inline auto abs(const A& a) {
    using T = typename A::value_type;
    using R = std::conditional_t<is_complex_v<T>, double, T>;
    return unary_apply<R>(a, [](const T& x) { return abs(x); });
}
template <class X> inline auto absolute(const X& x) { return abs(x); }

template <np::NumericType T> inline T negative(T x) { return -x; }
template <DenseArray A> inline np::Mat<typename A::value_type> negative(const A& a) { return unary_apply<typename A::value_type>(a, [](const auto& x) { return -x; }); }
template <np::NumericType T> inline T positive(T x) { return +x; }
template <DenseArray A> inline np::Mat<typename A::value_type> positive(const A& a) { return unary_apply<typename A::value_type>(a, [](const auto& x) { return +x; }); }
template <np::NumericType T> inline T square(T x) { return x * x; }
template <DenseArray A> inline np::Mat<typename A::value_type> square(const A& a) { return unary_apply<typename A::value_type>(a, [](const auto& x) { return x * x; }); }

template <np::NumericType T> requires (!is_complex_v<T>)
inline T sign(T x) {
    if constexpr (std::is_floating_point_v<T>) { if (std::isnan(x)) return x; }
    return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0));
}
template <DenseArray A>
inline np::Mat<typename A::value_type> sign(const A& a) { return unary_apply<typename A::value_type>(a, [](const auto& x) { return sign(x); }); }

template <np::NumericType T>
inline T nan_to_num(T x, double nan_val = 0.0, double posinf = std::numeric_limits<double>::max(), double neginf = std::numeric_limits<double>::lowest()) {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(x)) return static_cast<T>(nan_val);
        if (std::isinf(x)) return static_cast<T>(x > T(0) ? posinf : neginf);
    }
    return x;
}
template <DenseArray A>
inline np::Mat<typename A::value_type> nan_to_num(const A& a, double nan_val = 0.0,
    double posinf = std::numeric_limits<double>::max(), double neginf = std::numeric_limits<double>::lowest()) {
    return unary_apply<typename A::value_type>(a, [=](const auto& x) { return nan_to_num(x, nan_val, posinf, neginf); });
}

template <DenseArray A>
inline auto spacing(const A& a) {
    using T = typename A::value_type;
    using R = std::conditional_t<std::is_floating_point_v<T>, T, double>;
    return unary_apply<R>(a, [](const T& x) {
        const R v = static_cast<R>(x);
        const R target = v < R(0) ? -std::numeric_limits<R>::infinity() : std::numeric_limits<R>::infinity();
        return std::abs(std::nextafter(v, target) - v);
    });
}

template <DenseArray A>
inline std::pair<np::Mat<double>, np::Mat<int>> frexp(const A& a) {
    const auto& s = shape_of(a);
    np::Mat<double> m = np::Mat<double>::uninitialized(s);
    np::Mat<int> e = np::Mat<int>::uninitialized(s);
    for (std::size_t i = 0; i < a.size(); ++i) {
        int exp_v = 0;
        m.dense_data[i] = std::frexp(static_cast<double>(a[i]), &exp_v);
        e.dense_data[i] = exp_v;
    }
    return {std::move(m), std::move(e)};
}

template <DenseArray A, DenseArray B>
inline np::Mat<double> ldexp(const A& m, const B& e) {
    return binary_array_apply<double>(m, e, [](auto mv, auto ev) { return std::ldexp(static_cast<double>(mv), static_cast<int>(ev)); });
}

template <DenseArray A>
inline std::pair<np::Mat<double>, np::Mat<double>> modf(const A& a) {
    const auto& s = shape_of(a);
    np::Mat<double> frac = np::Mat<double>::uninitialized(s), integ = np::Mat<double>::uninitialized(s);
    for (std::size_t i = 0; i < a.size(); ++i) {
        double ip = 0.0;
        frac.dense_data[i] = std::modf(static_cast<double>(a[i]), &ip);
        integ.dense_data[i] = ip;
    }
    return {std::move(frac), std::move(integ)};
}

// Complex helpers
inline np::Complex conj(const np::Complex& z) { return np::conj_value(z); }
template <np::NumericType T> requires (!is_complex_v<T>) inline T conj(T x) { return x; }
template <DenseArray A> inline np::Mat<typename A::value_type> conj(const A& a) { return unary_apply<typename A::value_type>(a, [](const auto& x) { return conj(x); }); }
template <class X> inline auto conjugate(const X& x) { return conj(x); }

inline double real(const np::Complex& z) { return z.real_part; }
template <np::NumericType T> requires (!is_complex_v<T>) inline T real(T x) { return x; }
template <DenseArray A> inline auto real(const A& a) {
    using T = typename A::value_type;
    using R = std::conditional_t<is_complex_v<T>, double, T>;
    return unary_apply<R>(a, [](const T& x) { return real(x); });
}

inline double imag(const np::Complex& z) { return z.imag_part; }
template <np::NumericType T> requires (!is_complex_v<T>) inline T imag(T) { return T(0); }
template <DenseArray A> inline auto imag(const A& a) {
    using T = typename A::value_type;
    using R = std::conditional_t<is_complex_v<T>, double, T>;
    return unary_apply<R>(a, [](const T& x) { return imag(x); });
}

inline double angle(const np::Complex& z, bool deg = false) {
    const double r = std::atan2(z.imag_part, z.real_part);
    return deg ? r * (180.0 / std::numbers::pi_v<double>) : r;
}
template <np::NumericType T> requires (!is_complex_v<T>)
inline double angle(T x, bool deg = false) {
    const double v = static_cast<double>(x);
    const double r = std::atan2(0.0, v);
    return deg ? r * (180.0 / std::numbers::pi_v<double>) : r;
}
template <DenseArray A>
inline np::Mat<double> angle(const A& a, bool deg = false) { return unary_apply<double>(a, [deg](const auto& x) { return angle(x, deg); }); }

// ============================================================================
// 3. Predicates, logical & bitwise operations
// ============================================================================

template <DenseArray A> inline np::Mat<bool> isfinite(const A& a) { return unary_apply_bool(a, [](const auto& x) { return !np::_isnan(x) && !np::_isinf(x); }); }
template <DenseArray A> inline np::Mat<bool> isinf(const A& a) { return unary_apply_bool(a, [](const auto& x) { return np::_isinf(x); }); }
template <DenseArray A> inline np::Mat<bool> isnan(const A& a) { return unary_apply_bool(a, [](const auto& x) { return np::_isnan(x); }); }
template <DenseArray A> inline np::Mat<bool> isposinf(const A& a) { return unary_apply_bool(a, [](const auto& x) { return np::_isinf(x) && np::real_component(x) > 0.0; }); }
template <DenseArray A> inline np::Mat<bool> isneginf(const A& a) { return unary_apply_bool(a, [](const auto& x) { return np::_isinf(x) && np::real_component(x) < 0.0; }); }
template <DenseArray A> inline np::Mat<bool> signbit(const A& a) { return unary_apply_bool(a, [](const auto& x) { return std::signbit(static_cast<double>(x)); }); }

template <DenseArray A> inline np::Mat<bool> logical_not(const A& a) { return unary_apply_bool(a, [](const auto& x) { return !static_cast<bool>(x); }); }
template <np::NumericType S> inline bool logical_not(S s) { return !static_cast<bool>(s); }
template <DenseArray L, DenseArray R> inline np::Mat<bool> logical_and(const L& l, const R& r) { return compare_array(l, r, [](const auto& a, const auto& b) { return static_cast<bool>(a) && static_cast<bool>(b); }); }
template <DenseArray L, DenseArray R> inline np::Mat<bool> logical_or(const L& l, const R& r) { return compare_array(l, r, [](const auto& a, const auto& b) { return static_cast<bool>(a) || static_cast<bool>(b); }); }
template <DenseArray L, DenseArray R> inline np::Mat<bool> logical_xor(const L& l, const R& r) { return compare_array(l, r, [](const auto& a, const auto& b) { return static_cast<bool>(a) != static_cast<bool>(b); }); }

template <DenseArray A>
inline np::Mat<typename A::value_type> invert(const A& a) {
    using T = typename A::value_type;
    return unary_apply<T>(a, [](T x) { if constexpr (std::is_same_v<T, bool>) return !x; else return static_cast<T>(~x); });
}
template <np::NumericType S>
inline S invert(S x) {
    if constexpr (std::is_same_v<S, bool>) return !x;
    else return static_cast<S>(~x);
}
template <DenseArray A> inline auto bitwise_not(const A& a) { return invert(a); }
template <np::NumericType S> inline S bitwise_not(S x) { return invert(x); }
template <DenseArray A> inline auto bitwise_invert(const A& a) { return invert(a); }
template <np::NumericType S> inline S bitwise_invert(S x) { return invert(x); }

#define NP_COMPAT_BITWISE_BIN(NAME, OP) \
    template <DenseArray L, DenseArray R> inline auto NAME(const L& l, const R& r) { using T = promote_t<typename L::value_type, typename R::value_type>; return binary_array_apply<T>(l, r, [](auto a, auto b) { return static_cast<T>(static_cast<T>(a) OP static_cast<T>(b)); }); } \
    template <DenseArray A, np::NumericType S> inline auto NAME(const A& a, S s) { using T = promote_t<typename A::value_type, S>; return binary_scalar_apply<T>(a, s, [](auto x, auto y) { return static_cast<T>(static_cast<T>(x) OP static_cast<T>(y)); }); }

NP_COMPAT_BITWISE_BIN(bitwise_and, &)
NP_COMPAT_BITWISE_BIN(bitwise_or, |)
NP_COMPAT_BITWISE_BIN(bitwise_xor, ^)
NP_COMPAT_BITWISE_BIN(left_shift, <<)
NP_COMPAT_BITWISE_BIN(right_shift, >>)
#undef NP_COMPAT_BITWISE_BIN

template <DenseArray A>
inline np::Mat<int> bitwise_count(const A& a) {
    using T = typename A::value_type;
    return unary_apply<int>(a, [](T x) {
        if constexpr (std::is_signed_v<T>) {
            using U = std::make_unsigned_t<T>;
            const U mag = x < 0 ? static_cast<U>(0) - static_cast<U>(x) : static_cast<U>(x);
            return std::popcount(mag);
        } else return std::popcount(x);
    });
}

// ============================================================================
// 4. Binary math & comparisons (array-array, array-scalar, scalar-array)
// ============================================================================

#define NP_COMPAT_BIN_OP(NAME, RES_ALIAS, ...) \
    template <DenseArray L, DenseArray R> inline auto NAME(const L& l, const R& r) { using A = typename L::value_type; using B = typename R::value_type; using P = promote_t<A, B>; using TD = std::conditional_t<is_complex_v<P>, np::Complex, double>; using R_t = RES_ALIAS; return binary_array_apply<R_t>(l, r, [](const A& x, const B& y) { return (__VA_ARGS__); }); } \
    template <DenseArray L, np::NumericType S> inline auto NAME(const L& l, const S& s) { using A = typename L::value_type; using B = S; using P = promote_t<A, B>; using TD = std::conditional_t<is_complex_v<P>, np::Complex, double>; using R_t = RES_ALIAS; return binary_scalar_apply<R_t>(l, s, [](const A& x, const B& y) { return (__VA_ARGS__); }, false); } \
    template <np::NumericType S, DenseArray R> inline auto NAME(const S& s, const R& r) { using A = S; using B = typename R::value_type; using P = promote_t<A, B>; using TD = std::conditional_t<is_complex_v<P>, np::Complex, double>; using R_t = RES_ALIAS; return binary_scalar_apply<R_t>(r, s, [](const A& x, const B& y) { return (__VA_ARGS__); }, true); }

NP_COMPAT_BIN_OP(add, P, static_cast<R_t>(x) + static_cast<R_t>(y))
NP_COMPAT_BIN_OP(subtract, P, static_cast<R_t>(x) - static_cast<R_t>(y))
NP_COMPAT_BIN_OP(multiply, P, static_cast<R_t>(x) * static_cast<R_t>(y))
NP_COMPAT_BIN_OP(divide, P, static_cast<R_t>(x) / static_cast<R_t>(y))
NP_COMPAT_BIN_OP(true_divide, TD, static_cast<R_t>(x) / static_cast<R_t>(y))

inline double floor_div_impl(double a, double b) { return std::floor(a / b); }
template <class T> inline T floor_div_typed(T a, T b) {
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
        T q = a / b; T r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) --q;
        return q;
    } else return static_cast<T>(std::floor(static_cast<double>(a) / static_cast<double>(b)));
}
template <class T> inline T mod_typed(T a, T b) {
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
        T r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) r += b;
        return r;
    } else {
        const double q = std::floor(static_cast<double>(a) / static_cast<double>(b));
        return static_cast<T>(static_cast<double>(a) - q * static_cast<double>(b));
    }
}

NP_COMPAT_BIN_OP(floor_divide, P, floor_div_typed(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(power, P, np::pow_value(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(pow, P, np::pow_value(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(float_power, double, std::pow(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(mod, P, mod_typed(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(remainder, P, mod_typed(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(fmod, double, std::fmod(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(maximum, P, (np::_isnan(x) || np::_isnan(y)) ? static_cast<R_t>(std::numeric_limits<double>::quiet_NaN()) : std::max(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(minimum, P, (np::_isnan(x) || np::_isnan(y)) ? static_cast<R_t>(std::numeric_limits<double>::quiet_NaN()) : std::min(static_cast<R_t>(x), static_cast<R_t>(y)))
NP_COMPAT_BIN_OP(fmax, P, np::_isnan(x) ? static_cast<R_t>(y) : (np::_isnan(y) ? static_cast<R_t>(x) : std::max(static_cast<R_t>(x), static_cast<R_t>(y))))
NP_COMPAT_BIN_OP(fmin, P, np::_isnan(x) ? static_cast<R_t>(y) : (np::_isnan(y) ? static_cast<R_t>(x) : std::min(static_cast<R_t>(x), static_cast<R_t>(y))))
NP_COMPAT_BIN_OP(hypot, double, std::hypot(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(atan2, double, std::atan2(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(arctan2, double, std::atan2(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(copysign, double, std::copysign(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(nextafter, double, std::nextafter(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(logaddexp, double, [](double a, double b) { if (a == b && std::isinf(a)) return a; const double m = std::max(a, b); return m + std::log1p(std::exp(-std::abs(a - b))); }(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(logaddexp2, double, [](double a, double b) { if (a == b && std::isinf(a)) return a; const double m = std::max(a, b); return m + std::log2(1.0 + std::exp2(-std::abs(a - b))); }(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(heaviside, double, [](double a, double b) { if (std::isnan(a)) return a; return a < 0.0 ? 0.0 : (a == 0.0 ? b : 1.0); }(static_cast<double>(x), static_cast<double>(y)))
NP_COMPAT_BIN_OP(gcd, P, static_cast<R_t>(std::gcd(static_cast<long long>(x), static_cast<long long>(y))))
NP_COMPAT_BIN_OP(lcm, P, static_cast<R_t>(std::lcm(static_cast<long long>(x), static_cast<long long>(y))))
#undef NP_COMPAT_BIN_OP

template <DenseArray L, DenseArray R>
inline auto divmod(const L& l, const R& r) { return std::pair{floor_divide(l, r), remainder(l, r)}; }

#define NP_COMPAT_CMP_OP(NAME, OP) \
    template <DenseArray L, DenseArray R> inline np::Mat<bool> NAME(const L& l, const R& r) { return compare_array(l, r, [](const auto& a, const auto& b) { return a OP b; }); } \
    template <DenseArray A, np::NumericType S> inline np::Mat<bool> NAME(const A& a, const S& s) { return compare_scalar(a, s, [](const auto& x, const auto& y) { return x OP y; }, false); } \
    template <np::NumericType S, DenseArray A> inline np::Mat<bool> NAME(const S& s, const A& a) { return compare_scalar(a, s, [](const auto& x, const auto& y) { return x OP y; }, true); }

NP_COMPAT_CMP_OP(equal, ==)
NP_COMPAT_CMP_OP(not_equal, !=)
NP_COMPAT_CMP_OP(less, <)
NP_COMPAT_CMP_OP(less_equal, <=)
NP_COMPAT_CMP_OP(greater, >)
NP_COMPAT_CMP_OP(greater_equal, >=)
#undef NP_COMPAT_CMP_OP

template <DenseArray L, DenseArray R>
inline np::Mat<bool> isclose(const L& l, const R& r, double rtol = 1e-5, double atol = 1e-8, bool equal_nan = false) {
    return compare_array(l, r, [=](const auto& a, const auto& b) {
        if (np::_isnan(a) || np::_isnan(b)) return equal_nan && np::_isnan(a) && np::_isnan(b);
        if (a == b) return true;
        return np::abs_value(a - b) <= atol + rtol * np::abs_value(b);
    });
}

template <DenseArray L, DenseArray R>
inline bool allclose(const L& l, const R& r, double rtol = 1e-5, double atol = 1e-8, bool equal_nan = false) {
    return isclose(l, r, rtol, atol, equal_nan).all();
}

template <DenseArray L, DenseArray R>
inline bool array_equal(const L& l, const R& r) {
    if (shape_of(l) != shape_of(r)) return false;
    for (std::size_t i = 0; i < l.size(); ++i) if (!(l[i] == r[i])) return false;
    return true;
}

// ============================================================================
// 5. Reductions, nan-reductions, cumulative ops & statistics (Mat & MatView)
// ============================================================================

template <class OutT, DenseArray A, class LaneFn>
inline np::Mat<OutT> reduce_axis(const A& input, int axis_in, LaneFn&& fn) {
    using T = typename std::remove_cvref_t<A>::value_type;
    const auto& m = as_mat(input);
    const auto l = make_axis_layout(m.shape, axis_in);
    np::Mat<OutT> out = np::Mat<OutT>::uninitialized(l.out_shape);
    if constexpr (std::is_same_v<T, bool>) {
        auto buf = std::make_unique<bool[]>(m.size());
        for (std::size_t i = 0; i < m.size(); ++i) buf[i] = static_cast<bool>(m[i]);
        const bool* ptr = buf.get();
        for (std::size_t idx = 0; idx < l.pre * l.post; ++idx) {
            const std::size_t p = idx / l.post, q = idx % l.post;
            out.dense_data[idx] = fn(ptr + p * l.axis_size * l.post + q, l.axis_size, l.post);
        }
    } else {
        std::vector<T> tmp;
        const auto* ptr = m.get_data_ptr(tmp);
        for (std::size_t idx = 0; idx < l.pre * l.post; ++idx) {
            const std::size_t p = idx / l.post, q = idx % l.post;
            out.dense_data[idx] = fn(ptr + p * l.axis_size * l.post + q, l.axis_size, l.post);
        }
    }
    return out;
}

template <class T>
inline T contiguous_sum(const T* ptr, std::size_t n) {
    return np::parallel_reduce_chunks<T>(n, 1 << 18, T(0), [&](std::size_t b, std::size_t e) {
        using traits = np::SimdTraits<T>;
        if constexpr (traits::vec_size > 1) {
            constexpr std::size_t w = traits::vec_size;
            auto a0 = traits::zero(), a1 = traits::zero();
            std::size_t i = b;
            for (; i + 2 * w <= e; i += 2 * w) { a0 = traits::add(a0, traits::loadu(ptr + i)); a1 = traits::add(a1, traits::loadu(ptr + i + w)); }
            T s = traits::reduce_add(traits::add(a0, a1));
            for (; i < e; ++i) s += ptr[i];
            return s;
        } else {
            T s = T(0);
            for (std::size_t i = b; i < e; ++i) s += ptr[i];
            return s;
        }
    }, np::reduction_threads);
}

template <DenseArray A>
inline typename A::value_type sum(const A& a) {
    using T = typename A::value_type;
    if constexpr (is_mat_type<std::remove_cvref_t<A>>::value) return a.sum();
    else {
        if (a.is_contiguous()) return contiguous_sum(a.data().data(), a.size());
        T acc = T(0);
        for (std::size_t i = 0; i < a.size(); ++i) acc += a[i];
        return acc;
    }
}
template <DenseArray A>
inline np::Mat<typename A::value_type> sum(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<T>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        T acc = T(0); for (std::size_t i = 0; i < n; ++i) acc += base[i * st]; return acc;
    });
}

template <DenseArray A>
inline typename A::value_type prod(const A& a) {
    using T = typename A::value_type;
    T acc = T(1);
    for (std::size_t i = 0; i < a.size(); ++i) acc *= a[i];
    return acc;
}
template <DenseArray A>
inline np::Mat<typename A::value_type> prod(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<T>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        T acc = T(1); for (std::size_t i = 0; i < n; ++i) acc *= base[i * st]; return acc;
    });
}

template <DenseArray A>
inline np::Mat<typename A::value_type> cumsum(const A& a) {
    using T = typename A::value_type;
    np::Mat<T> out = np::Mat<T>::uninitialized(std::vector<std::size_t>{a.size()});
    T acc = T(0);
    for (std::size_t i = 0; i < a.size(); ++i) { acc += a[i]; out.dense_data[i] = acc; }
    return out;
}
template <DenseArray A>
inline np::Mat<typename A::value_type> cumsum(const A& a, int axis) {
    using T = typename A::value_type;
    const auto& m = as_mat(a);
    const auto l = make_axis_layout(m.shape, axis);
    np::Mat<T> out = np::Mat<T>::uninitialized(m.shape);
    for (std::size_t idx = 0; idx < l.pre * l.post; ++idx) {
        const std::size_t p = idx / l.post, q = idx % l.post, base = p * l.axis_size * l.post + q;
        T acc = T(0);
        for (std::size_t k = 0; k < l.axis_size; ++k) { acc += m.dense_data[base + k * l.post]; out.dense_data[base + k * l.post] = acc; }
    }
    return out;
}
template <DenseArray A>
inline np::Mat<typename A::value_type> cumprod(const A& a) {
    using T = typename A::value_type;
    np::Mat<T> out = np::Mat<T>::uninitialized(std::vector<std::size_t>{a.size()});
    T acc = T(1);
    for (std::size_t i = 0; i < a.size(); ++i) { acc *= a[i]; out.dense_data[i] = acc; }
    return out;
}
template <DenseArray A>
inline np::Mat<typename A::value_type> cumprod(const A& a, int axis) {
    using T = typename A::value_type;
    const auto& m = as_mat(a);
    const auto l = make_axis_layout(m.shape, axis);
    np::Mat<T> out = np::Mat<T>::uninitialized(m.shape);
    for (std::size_t idx = 0; idx < l.pre * l.post; ++idx) {
        const std::size_t p = idx / l.post, q = idx % l.post, base = p * l.axis_size * l.post + q;
        T acc = T(1);
        for (std::size_t k = 0; k < l.axis_size; ++k) { acc *= m.dense_data[base + k * l.post]; out.dense_data[base + k * l.post] = acc; }
    }
    return out;
}
template <DenseArray A> inline auto cumulative_sum(const A& a) { return cumsum(a); }
template <DenseArray A> inline auto cumulative_sum(const A& a, int axis) { return cumsum(a, axis); }
template <DenseArray A> inline auto cumulative_prod(const A& a) { return cumprod(a); }
template <DenseArray A> inline auto cumulative_prod(const A& a, int axis) { return cumprod(a, axis); }

template <DenseArray A> inline double mean(const A& a) { assert(a.size() > 0); return static_cast<double>(sum(a)) / static_cast<double>(a.size()); }
template <DenseArray A> inline np::Mat<double> mean(const A& a, int axis) {
    const auto& s = shape_of(a);
    const std::size_t ax = normalize_axis(axis, s.size());
    assert(s[ax] > 0);
    return divide(sum(a, axis).template astype<double>(), static_cast<double>(s[ax]));
}
template <DenseArray A> inline double average(const A& a) { return mean(a); }
template <DenseArray A, DenseArray W>
inline double average(const A& a, const W& w) {
    assert(a.size() == w.size() && a.size() > 0);
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) { num += static_cast<double>(a[i]) * static_cast<double>(w[i]); den += static_cast<double>(w[i]); }
    return num / den;
}

template <DenseArray A> inline double var(const A& a, std::size_t ddof = 0) {
    assert(a.size() > ddof);
    const double avg = mean(a);
    double acc = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) { const double d = static_cast<double>(a[i]) - avg; acc += d * d; }
    return acc / static_cast<double>(a.size() - ddof);
}
template <DenseArray A> inline np::Mat<double> var(const A& a, int axis, std::size_t ddof = 0) {
    using T = typename A::value_type;
    return reduce_axis<double>(a, axis, [ddof](const T* base, std::size_t n, std::size_t st) {
        assert(n > ddof);
        double avg = 0.0; for (std::size_t i = 0; i < n; ++i) avg += static_cast<double>(base[i * st]);
        avg /= static_cast<double>(n);
        double acc = 0.0; for (std::size_t i = 0; i < n; ++i) { const double d = static_cast<double>(base[i * st]) - avg; acc += d * d; }
        return acc / static_cast<double>(n - ddof);
    });
}
template <DenseArray A> inline double stddev(const A& a, std::size_t ddof = 0) { return std::sqrt(var(a, ddof)); }
template <DenseArray A> inline np::Mat<double> stddev(const A& a, int axis, std::size_t ddof = 0) { return sqrt(var(a, axis, ddof)); }
template <DenseArray A> inline double std(const A& a, std::size_t ddof = 0) { return stddev(a, ddof); }
template <DenseArray A> inline np::Mat<double> std(const A& a, int axis, std::size_t ddof = 0) { return stddev(a, axis, ddof); }

template <DenseArray A> inline typename A::value_type min(const A& a) {
    assert(a.size() > 0);
    auto best = a[0];
    for (std::size_t i = 1; i < a.size(); ++i) { const auto v = a[i]; if (v < best || np::_isnan(v)) best = v; }
    return best;
}
template <DenseArray A> inline np::Mat<typename A::value_type> min(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<T>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        assert(n > 0); T best = base[0];
        for (std::size_t i = 1; i < n; ++i) { const T v = base[i * st]; if (v < best || np::_isnan(v)) best = v; }
        return best;
    });
}
template <DenseArray A> inline typename A::value_type max(const A& a) {
    assert(a.size() > 0);
    auto best = a[0];
    for (std::size_t i = 1; i < a.size(); ++i) { const auto v = a[i]; if (v > best || np::_isnan(v)) best = v; }
    return best;
}
template <DenseArray A> inline np::Mat<typename A::value_type> max(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<T>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        assert(n > 0); T best = base[0];
        for (std::size_t i = 1; i < n; ++i) { const T v = base[i * st]; if (v > best || np::_isnan(v)) best = v; }
        return best;
    });
}
template <DenseArray A> inline auto amin(const A& a) { return min(a); }
template <DenseArray A> inline auto amin(const A& a, int axis) { return min(a, axis); }
template <DenseArray A> inline auto amax(const A& a) { return max(a); }
template <DenseArray A> inline auto amax(const A& a, int axis) { return max(a, axis); }

template <DenseArray A> inline std::size_t argmin(const A& a) {
    assert(a.size() > 0);
    std::size_t best = 0; auto bv = a[0];
    for (std::size_t i = 1; i < a.size(); ++i) { const auto v = a[i]; if (v < bv) { bv = v; best = i; } }
    return best;
}
template <DenseArray A> inline np::Mat<std::size_t> argmin(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<std::size_t>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        assert(n > 0); std::size_t best = 0; T bv = base[0];
        for (std::size_t i = 1; i < n; ++i) if (base[i * st] < bv) { bv = base[i * st]; best = i; }
        return best;
    });
}
template <DenseArray A> inline std::size_t argmax(const A& a) {
    assert(a.size() > 0);
    std::size_t best = 0; auto bv = a[0];
    for (std::size_t i = 1; i < a.size(); ++i) { const auto v = a[i]; if (v > bv) { bv = v; best = i; } }
    return best;
}
template <DenseArray A> inline np::Mat<std::size_t> argmax(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<std::size_t>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        assert(n > 0); std::size_t best = 0; T bv = base[0];
        for (std::size_t i = 1; i < n; ++i) if (base[i * st] > bv) { bv = base[i * st]; best = i; }
        return best;
    });
}

template <DenseArray A> inline typename A::value_type ptp(const A& a) { return max(a) - min(a); }
template <DenseArray A> inline np::Mat<typename A::value_type> ptp(const A& a, int axis) { return subtract(max(a, axis), min(a, axis)); }

template <DenseArray A> inline bool all(const A& a) { for (std::size_t i = 0; i < a.size(); ++i) if (!static_cast<bool>(a[i])) return false; return true; }
template <DenseArray A> inline np::Mat<bool> all(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<bool>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        for (std::size_t i = 0; i < n; ++i) if (!static_cast<bool>(base[i * st])) return false;
        return true;
    });
}
template <DenseArray A> inline bool any(const A& a) { for (std::size_t i = 0; i < a.size(); ++i) if (static_cast<bool>(a[i])) return true; return false; }
template <DenseArray A> inline np::Mat<bool> any(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<bool>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        for (std::size_t i = 0; i < n; ++i) if (static_cast<bool>(base[i * st])) return true;
        return false;
    });
}
template <DenseArray A> inline std::size_t count_nonzero(const A& a) {
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < a.size(); ++i) if (static_cast<bool>(a[i])) ++cnt;
    return cnt;
}
template <DenseArray A> inline np::Mat<std::size_t> count_nonzero(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<std::size_t>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        std::size_t cnt = 0; for (std::size_t i = 0; i < n; ++i) if (static_cast<bool>(base[i * st])) ++cnt; return cnt;
    });
}

inline double percentile_from_sorted(const std::vector<double>& vals, double q) {
    if (vals.empty() || std::isnan(q)) return std::numeric_limits<double>::quiet_NaN();
    const double qc = std::clamp(q, 0.0, 100.0);
    const double pos = (qc / 100.0) * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, vals.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

template <DenseArray A> inline double percentile(const A& a, double q) {
    std::vector<double> vals(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        vals[i] = static_cast<double>(a[i]);
        if (std::isnan(vals[i])) return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(vals.begin(), vals.end(), nan_less<double>);
    return percentile_from_sorted(vals, q);
}
template <DenseArray A> inline np::Mat<double> percentile(const A& a, double q, int axis) {
    using T = typename A::value_type;
    return reduce_axis<double>(a, axis, [q](const T* base, std::size_t n, std::size_t st) {
        std::vector<double> vals(n);
        for (std::size_t i = 0; i < n; ++i) {
            vals[i] = static_cast<double>(base[i * st]);
            if (std::isnan(vals[i])) return std::numeric_limits<double>::quiet_NaN();
        }
        std::sort(vals.begin(), vals.end(), nan_less<double>);
        return percentile_from_sorted(vals, q);
    });
}
template <DenseArray A> inline double quantile(const A& a, double q) { return percentile(a, q * 100.0); }
template <DenseArray A> inline np::Mat<double> quantile(const A& a, double q, int axis) { return percentile(a, q * 100.0, axis); }
template <DenseArray A> inline double median(const A& a) { return percentile(a, 50.0); }
template <DenseArray A> inline np::Mat<double> median(const A& a, int axis) { return percentile(a, 50.0, axis); }

// NaN-ignoring reductions
template <DenseArray A> inline double nansum(const A& a) {
    double acc = 0.0; for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v)) acc += v; } return acc;
}
template <DenseArray A> inline np::Mat<double> nansum(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<double>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        double acc = 0.0; for (std::size_t i = 0; i < n; ++i) { const double v = static_cast<double>(base[i * st]); if (!std::isnan(v)) acc += v; } return acc;
    });
}
template <DenseArray A> inline double nanprod(const A& a) {
    double acc = 1.0; for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v)) acc *= v; } return acc;
}
template <DenseArray A> inline np::Mat<double> nanprod(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<double>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        double acc = 1.0; for (std::size_t i = 0; i < n; ++i) { const double v = static_cast<double>(base[i * st]); if (!std::isnan(v)) acc *= v; } return acc;
    });
}
template <DenseArray A> inline double nanmean(const A& a) {
    double acc = 0.0; std::size_t cnt = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v)) { acc += v; ++cnt; } }
    return cnt == 0 ? std::numeric_limits<double>::quiet_NaN() : acc / static_cast<double>(cnt);
}
template <DenseArray A> inline np::Mat<double> nanmean(const A& a, int axis) {
    using T = typename A::value_type;
    return reduce_axis<double>(a, axis, [](const T* base, std::size_t n, std::size_t st) {
        double acc = 0.0; std::size_t cnt = 0;
        for (std::size_t i = 0; i < n; ++i) { const double v = static_cast<double>(base[i * st]); if (!std::isnan(v)) { acc += v; ++cnt; } }
        return cnt == 0 ? std::numeric_limits<double>::quiet_NaN() : acc / static_cast<double>(cnt);
    });
}
template <DenseArray A> inline double nanvar(const A& a, std::size_t ddof = 0) {
    const double avg = nanmean(a);
    double acc = 0.0; std::size_t cnt = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v)) { const double d = v - avg; acc += d * d; ++cnt; } }
    return cnt <= ddof ? std::numeric_limits<double>::quiet_NaN() : acc / static_cast<double>(cnt - ddof);
}
template <DenseArray A> inline double nanstd(const A& a, std::size_t ddof = 0) { return std::sqrt(nanvar(a, ddof)); }
template <DenseArray A> inline double nanmin(const A& a) {
    double best = std::numeric_limits<double>::quiet_NaN(); bool found = false;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v) && (!found || v < best)) { best = v; found = true; } }
    return best;
}
template <DenseArray A> inline double nanmax(const A& a) {
    double best = std::numeric_limits<double>::quiet_NaN(); bool found = false;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v) && (!found || v > best)) { best = v; found = true; } }
    return best;
}
template <DenseArray A> inline std::size_t nanargmin(const A& a) {
    std::size_t best = 0; double bv = 0.0; bool found = false;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v) && (!found || v < bv)) { bv = v; best = i; found = true; } }
    assert(found); return best;
}
template <DenseArray A> inline std::size_t nanargmax(const A& a) {
    std::size_t best = 0; double bv = 0.0; bool found = false;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v) && (!found || v > bv)) { bv = v; best = i; found = true; } }
    assert(found); return best;
}
template <DenseArray A> inline double nanpercentile(const A& a, double q) {
    std::vector<double> vals;
    for (std::size_t i = 0; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (!std::isnan(v)) vals.push_back(v); }
    std::sort(vals.begin(), vals.end());
    return percentile_from_sorted(vals, q);
}
template <DenseArray A> inline double nanquantile(const A& a, double q) { return nanpercentile(a, q * 100.0); }
template <DenseArray A> inline double nanmedian(const A& a) { return nanpercentile(a, 50.0); }

template <DenseArray A>
inline np::Mat<double> cov(const A& input, bool rowvar = true) {
    const auto& m = as_mat(input);
    np::Mat<double> data;
    if (m.ndim() == 1) data = np::Mat<double>(std::vector<std::size_t>{1, m.size()}, 0.0);
    else { assert(m.ndim() == 2); data = rowvar ? m.template astype<double>() : m.transpose().template astype<double>(); }
    if (m.ndim() == 1) for (std::size_t i = 0; i < m.size(); ++i) data.dense_data[i] = static_cast<double>(m[i]);
    const std::size_t vars = data.shape[0], obs = data.shape[1];
    assert(obs > 1);
    std::vector<double> means(vars, 0.0);
    for (std::size_t i = 0; i < vars; ++i) {
        for (std::size_t k = 0; k < obs; ++k) means[i] += data.dense_data[i * obs + k];
        means[i] /= static_cast<double>(obs);
    }
    np::Mat<double> out(std::vector<std::size_t>{vars, vars}, 0.0);
    for (std::size_t i = 0; i < vars; ++i) {
        for (std::size_t j = i; j < vars; ++j) {
            double acc = 0.0;
            for (std::size_t k = 0; k < obs; ++k) acc += (data.dense_data[i * obs + k] - means[i]) * (data.dense_data[j * obs + k] - means[j]);
            const double val = acc / static_cast<double>(obs - 1);
            out.dense_data[i * vars + j] = out.dense_data[j * vars + i] = val;
        }
    }
    return out;
}

template <DenseArray A, DenseArray B>
inline double cov(const A& x, const B& y) {
    assert(x.size() == y.size() && x.size() > 1);
    const std::size_t n = x.size();
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < n; ++i) { mx += static_cast<double>(x[i]); my += static_cast<double>(y[i]); }
    mx /= static_cast<double>(n); my /= static_cast<double>(n);
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) acc += (static_cast<double>(x[i]) - mx) * (static_cast<double>(y[i]) - my);
    return acc / static_cast<double>(n - 1);
}

template <DenseArray A>
inline np::Mat<double> corrcoef(const A& input, bool rowvar = true) {
    np::Mat<double> c = cov(input, rowvar);
    const std::size_t n = c.shape[0];
    std::vector<double> sd(n);
    for (std::size_t i = 0; i < n; ++i) sd[i] = std::sqrt(std::max(0.0, c.dense_data[i * n + i]));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            c.dense_data[i * n + j] = (sd[i] > 0.0 && sd[j] > 0.0) ? c.dense_data[i * n + j] / (sd[i] * sd[j]) : 0.0;
    return c;
}

template <DenseArray A, DenseArray B>
inline double corrcoef(const A& x, const B& y) {
    const double cxy = cov(x, y);
    const double cxx = cov(x, x);
    const double cyy = cov(y, y);
    const double denom = std::sqrt(std::max(0.0, cxx) * std::max(0.0, cyy));
    return denom > 0.0 ? cxy / denom : 0.0;
}

} // namespace np::compat

#endif // NP_COMPAT_MATH_HPP
