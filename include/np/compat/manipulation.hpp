#pragma once
#ifndef NP_COMPAT_MANIPULATION_HPP
#define NP_COMPAT_MANIPULATION_HPP

#include <np/compat/math.hpp>

export namespace np::compat {

// ============================================================================
// 1. Creation, conversion & range helpers
// ============================================================================

template <DenseArray A> inline np::Mat<typename A::value_type> array(const A& a) { return as_mat(a); }
template <np::NumericType T> inline np::Mat<T> array(std::initializer_list<T> v) { return np::Mat<T>(v); }
template <np::NumericType T> inline np::Mat<T> array(std::initializer_list<std::initializer_list<T>> v) { return np::Mat<T>(v); }
template <DenseArray A> inline auto asarray(const A& a) { return as_mat(a); }
template <DenseArray A> inline auto asanyarray(const A& a) { return as_mat(a); }
template <DenseArray A> inline auto ascontiguousarray(const A& a) { return as_mat(a); }
template <DenseArray A> inline auto asfortranarray(const A& a) { return as_mat(a); }
template <DenseArray A> inline auto copy(const A& a) { return as_mat(a); }
template <DenseArray A> inline auto require(const A& a) { return as_mat(a); }

template <np::NumericType T, DenseArray Src>
inline void copyto(np::Mat<T>& dst, const Src& src) {
    assert(dst.shape == shape_of(src));
    if (dst.is_sparse) dst.to_dense();
    for (std::size_t i = 0; i < dst.size(); ++i) dst.dense_data[i] = static_cast<T>(src[i]);
}

template <np::NumericType T> inline np::Mat<T> empty(const std::vector<std::size_t>& s) { return np::Mat<T>::uninitialized(s); }
template <DenseArray A> inline np::Mat<typename A::value_type> empty_like(const A& a) { return np::Mat<typename A::value_type>::uninitialized(shape_of(a)); }
template <np::NumericType T> inline np::Mat<T> zeros(const std::vector<std::size_t>& s) { return np::Mat<T>(s, T(0)); }
template <DenseArray A> inline np::Mat<typename A::value_type> zeros_like(const A& a) { return np::Mat<typename A::value_type>(shape_of(a), typename A::value_type(0)); }
template <np::NumericType T> inline np::Mat<T> ones(const std::vector<std::size_t>& s) { return np::Mat<T>(s, T(1)); }
template <DenseArray A> inline np::Mat<typename A::value_type> ones_like(const A& a) { return np::Mat<typename A::value_type>(shape_of(a), typename A::value_type(1)); }
template <np::NumericType T> inline np::Mat<T> full(const std::vector<std::size_t>& s, T v) { return np::Mat<T>(s, v); }
template <DenseArray A> inline np::Mat<typename A::value_type> full_like(const A& a, typename A::value_type v) { return np::Mat<typename A::value_type>(shape_of(a), v); }

template <np::NumericType T> inline np::Mat<T> arange(T start, T stop, T step = T(1)) { return np::Mat<T>::arange(start, stop, step); }
template <np::NumericType T> inline np::Mat<T> linspace(T start, T stop, std::size_t num = 50) { return np::Mat<T>::linspace(start, stop, num); }
template <np::NumericType T = double>
inline np::Mat<T> logspace(T start, T stop, std::size_t num = 50, double base = 10.0) {
    auto exp_vals = linspace<double>(static_cast<double>(start), static_cast<double>(stop), num);
    np::Mat<T> out = np::Mat<T>::uninitialized({num});
    for (std::size_t i = 0; i < num; ++i) out.dense_data[i] = static_cast<T>(std::pow(base, exp_vals.dense_data[i]));
    return out;
}
template <np::NumericType T = double>
inline np::Mat<T> geomspace(T start, T stop, std::size_t num = 50) {
    const double s0 = static_cast<double>(start), s1 = static_cast<double>(stop);
    assert(s0 != 0.0 && s1 != 0.0 && (s0 > 0.0) == (s1 > 0.0));
    const double sgn = s0 < 0.0 ? -1.0 : 1.0;
    auto logs = linspace<double>(std::log(std::abs(s0)), std::log(std::abs(s1)), num);
    np::Mat<T> out = np::Mat<T>::uninitialized({num});
    for (std::size_t i = 0; i < num; ++i) out.dense_data[i] = static_cast<T>(sgn * std::exp(logs.dense_data[i]));
    return out;
}

template <np::NumericType T = double>
inline np::Mat<T> eye(std::size_t n, std::size_t m = 0, int k = 0) {
    const std::size_t cols = m == 0 ? n : m;
    np::Mat<T> out(std::vector<std::size_t>{n, cols}, T(0));
    for (std::size_t i = 0; i < n; ++i) {
        const long long j = static_cast<long long>(i) + k;
        if (j >= 0 && static_cast<std::size_t>(j) < cols) out.dense_data[i * cols + static_cast<std::size_t>(j)] = T(1);
    }
    return out;
}
template <np::NumericType T = double> inline np::Mat<T> identity(std::size_t n) { return eye<T>(n, n, 0); }

template <np::NumericType T = double>
inline np::Mat<T> tri(std::size_t n, std::size_t m = 0, int k = 0) {
    const std::size_t cols = m == 0 ? n : m;
    np::Mat<T> out(std::vector<std::size_t>{n, cols}, T(0));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            if (static_cast<long long>(j) <= static_cast<long long>(i) + k) out.dense_data[i * cols + j] = T(1);
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> vander(const A& x, std::size_t n = 0, bool increasing = false) {
    using T = typename A::value_type;
    const std::size_t m = x.size(), cols = n == 0 ? m : n;
    np::Mat<T> out(std::vector<std::size_t>{m, cols}, T(1));
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const std::size_t exp = increasing ? j : (cols - 1 - j);
            out.dense_data[i * cols + j] = static_cast<T>(std::pow(static_cast<double>(x[i]), static_cast<double>(exp)));
        }
    }
    return out;
}

template <np::NumericType T, class Fn>
inline np::Mat<T> fromfunction(Fn&& fn, const std::vector<std::size_t>& shape) {
    np::Mat<T> out = np::Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(fn(np::unravel_index(i, shape)));
    return out;
}

template <np::NumericType T, class Container>
inline np::Mat<T> fromiter(const Container& values) {
    std::vector<T> buf;
    for (const auto& v : values) buf.push_back(static_cast<T>(v));
    np::Mat<T> out = np::Mat<T>::uninitialized({buf.size()});
    std::copy(buf.begin(), buf.end(), out.dense_data.begin());
    return out;
}

// ============================================================================
// 2. Shape, axes, broadcast & grids
// ============================================================================

template <DenseArray A>
inline np::Mat<typename A::value_type> reshape(const A& input, const std::vector<std::size_t>& new_shape) {
    auto out = as_mat(input);
    if (out.is_sparse) out.to_dense();
    assert(shape_product(new_shape) == out.size());
    out.shape = new_shape;
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> ravel(const A& input) {
    auto out = as_mat(input);
    if (out.is_sparse) out.to_dense();
    out.shape = {out.size()};
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> resize(const A& input, const std::vector<std::size_t>& new_shape) {
    using T = typename A::value_type;
    np::Mat<T> out = np::Mat<T>::uninitialized(new_shape);
    const std::size_t src_n = input.size();
    if (src_n == 0) { std::fill(out.dense_data.begin(), out.dense_data.end(), T(0)); return out; }
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = input[i % src_n];
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> transpose(const A& input, std::vector<std::size_t> axes = {}) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    const std::size_t d = m.ndim();
    if (axes.empty()) {
        axes.resize(d);
        for (std::size_t i = 0; i < d; ++i) axes[i] = d - 1 - i;
    }
    assert(axes.size() == d);
    if (d == 2 && axes[0] == 1 && axes[1] == 0) return m.transpose();
    std::vector<std::size_t> out_shape(d);
    for (std::size_t i = 0; i < d; ++i) { assert(axes[i] < d); out_shape[i] = m.shape[axes[i]]; }
    np::Mat<T> out = np::Mat<T>::uninitialized(out_shape);
    const auto in_st = np::compute_strides(m.shape), out_st = np::compute_strides(out_shape);
    for (std::size_t idx = 0; idx < out.size(); ++idx) {
        std::size_t rem = idx, src = 0;
        for (std::size_t i = 0; i < d; ++i) {
            const std::size_t c = out_st[i] ? rem / out_st[i] : 0;
            rem %= out_st[i] ? out_st[i] : 1;
            src += c * in_st[axes[i]];
        }
        out.dense_data[idx] = m[src];
    }
    return out;
}
template <DenseArray A> inline auto permute_dims(const A& a, std::vector<std::size_t> axes) { return transpose(a, std::move(axes)); }

template <DenseArray A>
inline auto swapaxes(const A& a, int axis1, int axis2) {
    const std::size_t d = shape_of(a).size();
    std::vector<std::size_t> axes(d);
    std::iota(axes.begin(), axes.end(), std::size_t{0});
    std::swap(axes[normalize_axis(axis1, d)], axes[normalize_axis(axis2, d)]);
    return transpose(a, std::move(axes));
}

template <DenseArray A>
inline auto moveaxis(const A& a, int source, int dest) {
    const std::size_t d = shape_of(a).size();
    const std::size_t s = normalize_axis(source, d), t = normalize_axis(dest, d);
    std::vector<std::size_t> axes;
    for (std::size_t i = 0; i < d; ++i) if (i != s) axes.push_back(i);
    axes.insert(axes.begin() + static_cast<std::ptrdiff_t>(t), s);
    return transpose(a, std::move(axes));
}

template <DenseArray A>
inline auto rollaxis(const A& a, int axis, int start = 0) {
    const std::size_t d = shape_of(a).size();
    const std::size_t ax = normalize_axis(axis, d);
    int st = start < 0 ? start + static_cast<int>(d) : start;
    assert(st >= 0 && st <= static_cast<int>(d));
    if (ax < static_cast<std::size_t>(st)) --st;
    return moveaxis(a, static_cast<int>(ax), st);
}

template <DenseArray A>
inline np::Mat<typename A::value_type> squeeze(const A& input, std::optional<int> axis = std::nullopt) {
    auto out = as_mat(input);
    if (out.is_sparse) out.to_dense();
    std::vector<std::size_t> ns;
    if (axis.has_value()) {
        const std::size_t ax = normalize_axis(*axis, out.ndim());
        assert(out.shape[ax] == 1);
        for (std::size_t i = 0; i < out.ndim(); ++i) if (i != ax) ns.push_back(out.shape[i]);
    } else {
        for (std::size_t dim : out.shape) if (dim != 1) ns.push_back(dim);
    }
    if (ns.empty()) ns = {1};
    out.shape = std::move(ns);
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> expand_dims(const A& input, int axis) {
    auto out = as_mat(input);
    if (out.is_sparse) out.to_dense();
    const std::size_t ax = normalize_axis(axis, out.ndim() + 1);
    out.shape.insert(out.shape.begin() + static_cast<std::ptrdiff_t>(ax), 1);
    return out;
}

template <DenseArray A> inline np::Mat<typename A::value_type> atleast_1d(const A& a) {
    auto out = as_mat(a);
    if (out.ndim() == 0) out.shape = {out.size()};
    return out;
}
template <DenseArray A> inline np::Mat<typename A::value_type> atleast_2d(const A& a) {
    auto out = atleast_1d(a);
    if (out.ndim() == 1) out.shape = {1, out.shape[0]};
    return out;
}
template <DenseArray A> inline np::Mat<typename A::value_type> atleast_3d(const A& a) {
    auto out = atleast_1d(a);
    if (out.ndim() == 1) out.shape = {1, out.shape[0], 1};
    else if (out.ndim() == 2) out.shape = {out.shape[0], out.shape[1], 1};
    return out;
}

inline std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
    return np::broadcast_shape(a, b);
}

template <DenseArray A>
inline np::Mat<typename A::value_type> broadcast_to(const A& input, const std::vector<std::size_t>& target) {
    using T = typename A::value_type;
    const auto& src_shape = shape_of(input);
    assert(np::broadcast_shape(src_shape, target) == target);
    const auto out_st = np::compute_strides(target), in_st = np::compute_strides(src_shape);
    np::Mat<T> out = np::Mat<T>::uninitialized(target);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = input[np::broadcast_offset(i, target, out_st, src_shape, in_st)];
    return out;
}

template <DenseArray L, DenseArray R>
inline auto broadcast_arrays(const L& l, const R& r) {
    const auto target = np::broadcast_shape(shape_of(l), shape_of(r));
    return std::pair{broadcast_to(l, target), broadcast_to(r, target)};
}

template <DenseArray X, DenseArray Y>
inline auto meshgrid(const X& x, const Y& y) {
    using Tx = typename X::value_type; using Ty = typename Y::value_type;
    const std::size_t nx = x.size(), ny = y.size();
    np::Mat<Tx> gx = np::Mat<Tx>::uninitialized({ny, nx});
    np::Mat<Ty> gy = np::Mat<Ty>::uninitialized({ny, nx});
    for (std::size_t r = 0; r < ny; ++r)
        for (std::size_t c = 0; c < nx; ++c) { gx.dense_data[r * nx + c] = x[c]; gy.dense_data[r * nx + c] = y[r]; }
    return std::pair{std::move(gx), std::move(gy)};
}

template <np::NumericType T = double>
inline np::Mat<T> indices(const std::vector<std::size_t>& dims) {
    std::vector<std::size_t> out_shape = {dims.size()};
    out_shape.insert(out_shape.end(), dims.begin(), dims.end());
    np::Mat<T> out = np::Mat<T>::uninitialized(out_shape);
    const std::size_t block = shape_product(dims);
    for (std::size_t i = 0; i < block; ++i) {
        const auto coords = np::unravel_index(i, dims);
        for (std::size_t d = 0; d < dims.size(); ++d) out.dense_data[d * block + i] = static_cast<T>(coords[d]);
    }
    return out;
}

// ============================================================================
// 3. Reordering, joining, splitting & editing
// ============================================================================

template <DenseArray A>
inline np::Mat<typename A::value_type> flip(const A& input, int axis) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    const auto l = make_axis_layout(m.shape, axis);
    np::Mat<T> out = np::Mat<T>::uninitialized(m.shape);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t a = 0; a < l.axis_size; ++a)
            for (std::size_t q = 0; q < l.post; ++q)
                out.dense_data[(p * l.axis_size + a) * l.post + q] = m[(p * l.axis_size + (l.axis_size - 1 - a)) * l.post + q];
    return out;
}
template <DenseArray A> inline auto flip(const A& a) {
    auto out = as_mat(a);
    for (std::size_t ax = 0; ax < out.ndim(); ++ax) out = flip(out, static_cast<int>(ax));
    return out;
}
template <DenseArray A> inline auto flipud(const A& a) { return flip(a, 0); }
template <DenseArray A> inline auto fliplr(const A& a) { return flip(a, 1); }

template <DenseArray A>
inline np::Mat<typename A::value_type> rot90(const A& input, int k = 1) {
    auto out = as_mat(input);
    const int turns = ((k % 4) + 4) % 4;
    for (int t = 0; t < turns; ++t) out = swapaxes(flip(out, 1), 0, 1);
    return out;
}

// Fixed negative-shift signed modulo (works for ALL lengths, not just powers of 2!).
template <DenseArray A>
inline np::Mat<typename A::value_type> roll(const A& input, int shift, std::optional<int> axis = std::nullopt) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    const std::size_t n = m.size();
    if (n == 0) return m;
    if (!axis.has_value()) {
        const long long cnt = static_cast<long long>(n);
        const std::size_t off = static_cast<std::size_t>(((static_cast<long long>(shift) % cnt) + cnt) % cnt);
        np::Mat<T> out = np::Mat<T>::uninitialized(m.shape);
        for (std::size_t i = 0; i < n; ++i) out.dense_data[(i + off) % n] = m[i];
        return out;
    }
    const auto l = make_axis_layout(m.shape, *axis);
    if (l.axis_size == 0) return m;
    const long long cnt = static_cast<long long>(l.axis_size);
    const std::size_t off = static_cast<std::size_t>(((static_cast<long long>(shift) % cnt) + cnt) % cnt);
    np::Mat<T> out = np::Mat<T>::uninitialized(m.shape);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t a = 0; a < l.axis_size; ++a) {
            const std::size_t dst_a = (a + off) % l.axis_size;
            for (std::size_t q = 0; q < l.post; ++q)
                out.dense_data[(p * l.axis_size + dst_a) * l.post + q] = m[(p * l.axis_size + a) * l.post + q];
        }
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> repeat(const A& input, std::size_t reps, std::optional<int> axis = std::nullopt) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    if (!axis.has_value()) {
        np::Mat<T> out = np::Mat<T>::uninitialized({m.size() * reps});
        for (std::size_t i = 0; i < m.size(); ++i)
            for (std::size_t r = 0; r < reps; ++r) out.dense_data[i * reps + r] = m[i];
        return out;
    }
    const auto l = make_axis_layout(m.shape, *axis);
    auto os = m.shape; os[l.axis] *= reps;
    np::Mat<T> out = np::Mat<T>::uninitialized(os);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t a = 0; a < l.axis_size; ++a)
            for (std::size_t r = 0; r < reps; ++r)
                for (std::size_t q = 0; q < l.post; ++q)
                    out.dense_data[(p * os[l.axis] + a * reps + r) * l.post + q] = m[(p * l.axis_size + a) * l.post + q];
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> tile(const A& input, const std::vector<std::size_t>& reps) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    const std::size_t d = std::max(m.ndim(), reps.size());
    std::vector<std::size_t> in_s(d, 1), rep_s(d, 1), out_s(d, 1);
    for (std::size_t i = 0; i < m.ndim(); ++i) in_s[d - m.ndim() + i] = m.shape[i];
    for (std::size_t i = 0; i < reps.size(); ++i) rep_s[d - reps.size() + i] = reps[i];
    for (std::size_t i = 0; i < d; ++i) out_s[i] = in_s[i] * rep_s[i];
    np::Mat<T> out = np::Mat<T>::uninitialized(out_s);
    const auto in_st = np::compute_strides(in_s), out_st = np::compute_strides(out_s);
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::size_t rem = i, src = 0;
        for (std::size_t k = 0; k < d; ++k) {
            const std::size_t c = out_st[k] ? rem / out_st[k] : 0;
            rem %= out_st[k] ? out_st[k] : 1;
            src += (c % in_s[k]) * in_st[k];
        }
        out.dense_data[i] = m[src];
    }
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> concatenate(const std::vector<A>& arrays, int axis = 0) {
    using T = typename A::value_type;
    assert(!arrays.empty());
    const auto mats = as_mat_vec(arrays);
    const std::size_t d = mats[0].ndim();
    const std::size_t ax = normalize_axis(axis, d);
    auto out_shape = mats[0].shape;
    out_shape[ax] = 0;
    for (const auto& m : mats) {
        assert(m.ndim() == d);
        for (std::size_t i = 0; i < d; ++i) if (i != ax) assert(m.shape[i] == out_shape[i]);
        out_shape[ax] += m.shape[ax];
    }
    std::size_t pre = 1, post = 1;
    for (std::size_t i = 0; i < ax; ++i) pre *= out_shape[i];
    for (std::size_t i = ax + 1; i < d; ++i) post *= out_shape[i];
    np::Mat<T> out = np::Mat<T>::uninitialized(out_shape);
    for (std::size_t p = 0; p < pre; ++p) {
        std::size_t offset = 0;
        for (const auto& m : mats) {
            const std::size_t slice_n = m.shape[ax] * post;
            for (std::size_t k = 0; k < slice_n; ++k) out.dense_data[p * out_shape[ax] * post + offset + k] = m[p * slice_n + k];
            offset += slice_n;
        }
    }
    return out;
}
template <np::NumericType T>
inline np::Mat<T> concatenate(std::initializer_list<np::Mat<T>> arrays, int axis = 0) {
    return concatenate(std::vector<np::Mat<T>>(arrays), axis);
}

template <DenseArray A>
inline np::Mat<typename A::value_type> stack(const std::vector<A>& arrays, int axis = 0) {
    std::vector<np::Mat<typename A::value_type>> expanded;
    expanded.reserve(arrays.size());
    for (const auto& a : arrays) expanded.push_back(expand_dims(a, axis));
    return concatenate(expanded, axis);
}
template <np::NumericType T> inline np::Mat<T> stack(std::initializer_list<np::Mat<T>> a, int axis = 0) { return stack(std::vector<np::Mat<T>>(a), axis); }

template <DenseArray A> inline np::Mat<typename A::value_type> vstack(const std::vector<A>& arrays) {
    std::vector<np::Mat<typename A::value_type>> v;
    for (const auto& a : arrays) v.push_back(atleast_2d(a));
    return concatenate(v, 0);
}
template <np::NumericType T> inline np::Mat<T> vstack(std::initializer_list<np::Mat<T>> a) { return vstack(std::vector<np::Mat<T>>(a)); }

template <DenseArray A> inline np::Mat<typename A::value_type> hstack(const std::vector<A>& arrays) {
    std::vector<np::Mat<typename A::value_type>> v;
    for (const auto& a : arrays) v.push_back(atleast_1d(a));
    return concatenate(v, v[0].ndim() == 1 ? 0 : 1);
}
template <np::NumericType T> inline np::Mat<T> hstack(std::initializer_list<np::Mat<T>> a) { return hstack(std::vector<np::Mat<T>>(a)); }

template <DenseArray A> inline np::Mat<typename A::value_type> dstack(const std::vector<A>& arrays) {
    std::vector<np::Mat<typename A::value_type>> v;
    for (const auto& a : arrays) v.push_back(atleast_3d(a));
    return concatenate(v, 2);
}
template <np::NumericType T> inline np::Mat<T> dstack(std::initializer_list<np::Mat<T>> a) { return dstack(std::vector<np::Mat<T>>(a)); }

template <DenseArray A> inline np::Mat<typename A::value_type> column_stack(const std::vector<A>& arrays) {
    std::vector<np::Mat<typename A::value_type>> v;
    for (const auto& a : arrays) {
        auto m = as_mat(a);
        if (m.ndim() == 1) m.shape = {m.shape[0], 1};
        v.push_back(std::move(m));
    }
    return concatenate(v, 1);
}
template <np::NumericType T> inline np::Mat<T> column_stack(std::initializer_list<np::Mat<T>> a) { return column_stack(std::vector<np::Mat<T>>(a)); }

template <np::NumericType T>
inline np::Mat<T> block(const std::vector<std::vector<np::Mat<T>>>& grid) {
    std::vector<np::Mat<T>> rows;
    for (const auto& row : grid) rows.push_back(hstack(row));
    return vstack(rows);
}
template <np::NumericType T>
inline np::Mat<T> block(const std::vector<std::vector<np::MatView<T>>>& grid) {
    std::vector<np::Mat<T>> rows;
    for (const auto& row : grid) rows.push_back(hstack(row));
    return vstack(rows);
}
template <np::NumericType T> inline np::Mat<T> bmat(const std::vector<std::vector<np::Mat<T>>>& g) { return block<T>(g); }
template <np::NumericType T> inline np::Mat<T> bmat(const std::vector<std::vector<np::MatView<T>>>& g) { return block<T>(g); }

// NumPy-exact array_split: first `rem` sections get `base + 1` elements.
template <DenseArray A>
inline std::vector<np::Mat<typename A::value_type>> array_split(const A& input, std::size_t sections, int axis = 0) {
    using T = typename A::value_type;
    assert(sections > 0);
    const auto& m = as_mat(input);
    const auto l = make_axis_layout(m.shape, axis);
    const std::size_t base = l.axis_size / sections, rem = l.axis_size % sections;
    std::vector<np::Mat<T>> out;
    out.reserve(sections);
    std::size_t cursor = 0;
    for (std::size_t s = 0; s < sections; ++s) {
        const std::size_t len = base + (s < rem ? 1 : 0);
        auto os = m.shape; os[l.axis] = len;
        np::Mat<T> part = np::Mat<T>::uninitialized(os);
        for (std::size_t p = 0; p < l.pre; ++p)
            for (std::size_t a = 0; a < len; ++a)
                for (std::size_t q = 0; q < l.post; ++q)
                    part.dense_data[(p * len + a) * l.post + q] = m[(p * l.axis_size + cursor + a) * l.post + q];
        cursor += len;
        out.push_back(std::move(part));
    }
    return out;
}
template <DenseArray A> inline auto split(const A& a, std::size_t sections, int axis = 0) {
    assert(shape_of(a)[normalize_axis(axis, shape_of(a).size())] % sections == 0);
    return array_split(a, sections, axis);
}
template <DenseArray A> inline auto hsplit(const A& a, std::size_t n) { return split(a, n, shape_of(a).size() == 1 ? 0 : 1); }
template <DenseArray A> inline auto vsplit(const A& a, std::size_t n) { return split(a, n, 0); }
template <DenseArray A> inline auto dsplit(const A& a, std::size_t n) { return split(a, n, 2); }

template <DenseArray A, DenseArray B>
inline auto append(const A& a, const B& b) { return concatenate(std::vector{ravel(a), ravel(b)}, 0); }

template <DenseArray A>
inline np::Mat<typename A::value_type> delete_(const A& a, std::size_t index) {
    using T = typename A::value_type;
    const auto flat = ravel(a);
    assert(index < flat.size());
    np::Mat<T> out = np::Mat<T>::uninitialized({flat.size() - 1});
    std::copy_n(flat.dense_data.data(), index, out.dense_data.data());
    std::copy_n(flat.dense_data.data() + index + 1, flat.size() - 1 - index, out.dense_data.data() + index);
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> insert(const A& a, std::size_t index, typename A::value_type value) {
    using T = typename A::value_type;
    const auto flat = ravel(a);
    assert(index <= flat.size());
    np::Mat<T> out = np::Mat<T>::uninitialized({flat.size() + 1});
    std::copy_n(flat.dense_data.data(), index, out.dense_data.data());
    out.dense_data[index] = value;
    std::copy_n(flat.dense_data.data() + index, flat.size() - index, out.dense_data.data() + index + 1);
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> pad(const A& input, std::size_t width, typename A::value_type constant_value = typename A::value_type(0)) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    std::vector<std::size_t> os(m.ndim());
    for (std::size_t i = 0; i < m.ndim(); ++i) os[i] = m.shape[i] + 2 * width;
    np::Mat<T> out(os, constant_value);
    const auto out_st = np::compute_strides(os);
    for (std::size_t i = 0; i < m.size(); ++i) {
        const auto coords = np::unravel_index(i, m.shape);
        std::size_t dst = 0;
        for (std::size_t d = 0; d < m.ndim(); ++d) dst += (coords[d] + width) * out_st[d];
        out.dense_data[dst] = m[i];
    }
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> trim_zeros(const A& input, std::string_view trim = "fb") {
    using T = typename A::value_type;
    const std::size_t n = input.size();
    std::size_t first = 0, last = n;
    if (trim.find('f') != std::string_view::npos) while (first < last && input[first] == T(0)) ++first;
    if (trim.find('b') != std::string_view::npos) while (last > first && input[last - 1] == T(0)) --last;
    np::Mat<T> out = np::Mat<T>::uninitialized({last - first});
    for (std::size_t i = first; i < last; ++i) out.dense_data[i - first] = input[i];
    return out;
}

// ============================================================================
// 4. Diagonal, triangular & index helpers
// ============================================================================

template <DenseArray A>
inline np::Mat<typename A::value_type> diag(const A& input, int k = 0) {
    using T = typename A::value_type;
    const auto& s = shape_of(input);
    if (s.size() == 1) {
        const std::size_t n = s[0] + static_cast<std::size_t>(std::abs(k));
        np::Mat<T> out(std::vector<std::size_t>{n, n}, T(0));
        const std::size_t r0 = k < 0 ? static_cast<std::size_t>(-k) : 0;
        const std::size_t c0 = k > 0 ? static_cast<std::size_t>(k) : 0;
        for (std::size_t i = 0; i < s[0]; ++i) out.dense_data[(r0 + i) * n + (c0 + i)] = input[i];
        return out;
    }
    assert(s.size() == 2);
    std::vector<T> vals;
    for (std::size_t i = 0; i < s[0]; ++i) {
        const long long j = static_cast<long long>(i) + k;
        if (j >= 0 && static_cast<std::size_t>(j) < s[1]) vals.push_back(input[i * s[1] + static_cast<std::size_t>(j)]);
    }
    np::Mat<T> out = np::Mat<T>::uninitialized({vals.size()});
    std::copy(vals.begin(), vals.end(), out.dense_data.begin());
    return out;
}
template <DenseArray A> inline auto diagflat(const A& a, int k = 0) { return diag(ravel(a), k); }
template <DenseArray A> inline auto diagonal(const A& a, int k = 0) { return diag(a, k); }

template <DenseArray A>
inline np::Mat<typename A::value_type> tril(const A& input, int k = 0) {
    using T = typename A::value_type;
    auto out = as_mat(input);
    assert(out.ndim() == 2);
    for (std::size_t i = 0; i < out.shape[0]; ++i)
        for (std::size_t j = 0; j < out.shape[1]; ++j)
            if (static_cast<long long>(j) > static_cast<long long>(i) + k) out.dense_data[i * out.shape[1] + j] = T(0);
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> triu(const A& input, int k = 0) {
    using T = typename A::value_type;
    auto out = as_mat(input);
    assert(out.ndim() == 2);
    for (std::size_t i = 0; i < out.shape[0]; ++i)
        for (std::size_t j = 0; j < out.shape[1]; ++j)
            if (static_cast<long long>(j) < static_cast<long long>(i) + k) out.dense_data[i * out.shape[1] + j] = T(0);
    return out;
}

template <DenseArray A> inline typename A::value_type trace(const A& a, int k = 0) { return sum(diag(a, k)); }

template <np::NumericType T>
inline void fill_diagonal(np::Mat<T>& m, T val) {
    assert(m.ndim() == 2);
    if (m.is_sparse) m.to_dense();
    const std::size_t n = std::min(m.shape[0], m.shape[1]);
    for (std::size_t i = 0; i < n; ++i) m.dense_data[i * m.shape[1] + i] = val;
}
template <class T>
inline void fill_diagonal(np::MatView<T>& v, std::remove_const_t<T> val) {
    assert(v.ndim() == 2);
    const std::size_t n = std::min(v.shape()[0], v.shape()[1]);
    for (std::size_t i = 0; i < n; ++i) v(i, i) = val;
}

template <DenseArray A>
inline np::Mat<std::size_t> unravel_index(const A& indices, const std::vector<std::size_t>& shape) {
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized({indices.size(), shape.size()});
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto c = np::unravel_index(static_cast<std::size_t>(indices[i]), shape);
        for (std::size_t d = 0; d < shape.size(); ++d) out.dense_data[i * shape.size() + d] = c[d];
    }
    return out;
}

template <DenseArray A>
inline np::Mat<std::size_t> ravel_multi_index(const A& coords, const std::vector<std::size_t>& shape) {
    const auto& s = shape_of(coords);
    assert(s.size() == 2 && s[1] == shape.size());
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized({s[0]});
    std::vector<std::size_t> c(shape.size());
    for (std::size_t i = 0; i < s[0]; ++i) {
        for (std::size_t d = 0; d < shape.size(); ++d) c[d] = static_cast<std::size_t>(coords[i * shape.size() + d]);
        out.dense_data[i] = np::ravel_index(c, shape);
    }
    return out;
}

inline std::pair<np::Mat<std::size_t>, np::Mat<std::size_t>> diag_indices(std::size_t n, std::size_t ndim = 2) {
    (void)ndim;
    np::Mat<std::size_t> r = np::Mat<std::size_t>::uninitialized({n}), c = np::Mat<std::size_t>::uninitialized({n});
    for (std::size_t i = 0; i < n; ++i) r.dense_data[i] = c.dense_data[i] = i;
    return {std::move(r), std::move(c)};
}
template <DenseArray A> inline auto diag_indices_from(const A& a) { assert(shape_of(a).size() >= 2); return diag_indices(std::min(shape_of(a)[0], shape_of(a)[1])); }

inline std::pair<np::Mat<std::size_t>, np::Mat<std::size_t>> tri_indices_impl(std::size_t n, int k, std::size_t m, bool upper) {
    const std::size_t cols = m == 0 ? n : m;
    std::vector<std::size_t> rows, cs;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            if (upper ? (static_cast<long long>(j) >= static_cast<long long>(i) + k)
                      : (static_cast<long long>(j) <= static_cast<long long>(i) + k)) { rows.push_back(i); cs.push_back(j); }
    np::Mat<std::size_t> rm = np::Mat<std::size_t>::uninitialized({rows.size()}), cm = np::Mat<std::size_t>::uninitialized({cs.size()});
    std::copy(rows.begin(), rows.end(), rm.dense_data.begin());
    std::copy(cs.begin(), cs.end(), cm.dense_data.begin());
    return {std::move(rm), std::move(cm)};
}
inline auto tril_indices(std::size_t n, int k = 0, std::size_t m = 0) { return tri_indices_impl(n, k, m, false); }
inline auto triu_indices(std::size_t n, int k = 0, std::size_t m = 0) { return tri_indices_impl(n, k, m, true); }
template <DenseArray A> inline auto tril_indices_from(const A& a, int k = 0) { return tril_indices(shape_of(a)[0], k, shape_of(a)[1]); }
template <DenseArray A> inline auto triu_indices_from(const A& a, int k = 0) { return triu_indices(shape_of(a)[0], k, shape_of(a)[1]); }

inline np::Mat<std::size_t> mask_indices(std::size_t n, bool upper = true, int k = 0) {
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (upper ? (static_cast<long long>(j) >= static_cast<long long>(i) + k)
                      : (static_cast<long long>(j) <= static_cast<long long>(i) + k)) idx.push_back(i * n + j);
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized({idx.size()});
    std::copy(idx.begin(), idx.end(), out.dense_data.begin());
    return out;
}

// ============================================================================
// 5. Sorting, searching, selection, unique & set ops
// ============================================================================

template <DenseArray A>
inline np::Mat<typename A::value_type> sort(const A& input, int axis = -1) {
    using T = typename A::value_type;
    auto out = as_mat(input);
    const auto l = make_axis_layout(out.shape, axis);
    std::vector<T> buf(l.axis_size);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t q = 0; q < l.post; ++q) {
            const std::size_t base = p * l.axis_size * l.post + q;
            for (std::size_t a = 0; a < l.axis_size; ++a) buf[a] = out.dense_data[base + a * l.post];
            std::stable_sort(buf.begin(), buf.end(), nan_less<T>);
            for (std::size_t a = 0; a < l.axis_size; ++a) out.dense_data[base + a * l.post] = buf[a];
        }
    return out;
}

template <DenseArray A>
inline np::Mat<std::size_t> argsort(const A& input, int axis = -1) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    const auto l = make_axis_layout(m.shape, axis);
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized(m.shape);
    std::vector<std::size_t> idx(l.axis_size);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t q = 0; q < l.post; ++q) {
            const std::size_t base = p * l.axis_size * l.post + q;
            std::iota(idx.begin(), idx.end(), std::size_t{0});
            std::stable_sort(idx.begin(), idx.end(), [&](std::size_t i, std::size_t j) {
                return nan_less<T>(m.dense_data[base + i * l.post], m.dense_data[base + j * l.post]);
            });
            for (std::size_t a = 0; a < l.axis_size; ++a) out.dense_data[base + a * l.post] = idx[a];
        }
    return out;
}

template <DenseArray A>
inline np::Mat<np::Complex> sort_complex(const A& input) {
    std::vector<np::Complex> vals(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) vals[i] = static_cast<np::Complex>(input[i]);
    std::stable_sort(vals.begin(), vals.end(), [](const np::Complex& a, const np::Complex& b) {
        if (a.real_part != b.real_part) return nan_less(a.real_part, b.real_part);
        return nan_less(a.imag_part, b.imag_part);
    });
    np::Mat<np::Complex> out = np::Mat<np::Complex>::uninitialized(shape_of(input));
    std::copy(vals.begin(), vals.end(), out.dense_data.begin());
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> partition(const A& input, std::size_t kth, int axis = -1) {
    using T = typename A::value_type;
    auto out = as_mat(input);
    const auto l = make_axis_layout(out.shape, axis);
    if (l.axis_size == 0) return out;
    assert(kth < l.axis_size);
    std::vector<T> buf(l.axis_size);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t q = 0; q < l.post; ++q) {
            const std::size_t base = p * l.axis_size * l.post + q;
            for (std::size_t a = 0; a < l.axis_size; ++a) buf[a] = out.dense_data[base + a * l.post];
            std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(kth), buf.end(), nan_less<T>);
            for (std::size_t a = 0; a < l.axis_size; ++a) out.dense_data[base + a * l.post] = buf[a];
        }
    return out;
}

template <DenseArray A>
inline np::Mat<std::size_t> argpartition(const A& input, std::size_t kth, int axis = -1) {
    using T = typename A::value_type;
    const auto& m = as_mat(input);
    const auto l = make_axis_layout(m.shape, axis);
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized(m.shape);
    if (l.axis_size == 0) return out;
    assert(kth < l.axis_size);
    std::vector<std::size_t> idx(l.axis_size);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t q = 0; q < l.post; ++q) {
            const std::size_t base = p * l.axis_size * l.post + q;
            std::iota(idx.begin(), idx.end(), std::size_t{0});
            std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kth), idx.end(),
                [&](std::size_t i, std::size_t j) { return nan_less<T>(m.dense_data[base + i * l.post], m.dense_data[base + j * l.post]); });
            for (std::size_t a = 0; a < l.axis_size; ++a) out.dense_data[base + a * l.post] = idx[a];
        }
    return out;
}

template <DenseArray A, DenseArray V>
inline np::Mat<std::size_t> searchsorted(const A& sorted, const V& values, bool right = false) {
    using T = typename A::value_type;
    std::vector<T> s(sorted.size());
    for (std::size_t i = 0; i < sorted.size(); ++i) s[i] = sorted[i];
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized(shape_of(values));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const T v = static_cast<T>(values[i]);
        auto it = right ? std::upper_bound(s.begin(), s.end(), v, nan_less<T>)
                        : std::lower_bound(s.begin(), s.end(), v, nan_less<T>);
        out.dense_data[i] = static_cast<std::size_t>(it - s.begin());
    }
    return out;
}

template <DenseArray A>
inline std::vector<np::Mat<std::size_t>> nonzero(const A& a) {
    const auto& s = shape_of(a);
    const std::size_t d = s.size();
    std::vector<std::vector<std::size_t>> cols(d);
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!static_cast<bool>(a[i])) continue;
        const auto c = np::unravel_index(i, s);
        for (std::size_t k = 0; k < d; ++k) cols[k].push_back(c[k]);
    }
    std::vector<np::Mat<std::size_t>> out;
    out.reserve(d);
    for (auto& col : cols) {
        np::Mat<std::size_t> m = np::Mat<std::size_t>::uninitialized({col.size()});
        std::copy(col.begin(), col.end(), m.dense_data.begin());
        out.push_back(std::move(m));
    }
    return out;
}

template <DenseArray A>
inline np::Mat<std::size_t> flatnonzero(const A& a) {
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < a.size(); ++i) if (static_cast<bool>(a[i])) idx.push_back(i);
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized({idx.size()});
    std::copy(idx.begin(), idx.end(), out.dense_data.begin());
    return out;
}

template <DenseArray A>
inline np::Mat<std::size_t> argwhere(const A& a) {
    const auto& s = shape_of(a);
    const std::size_t d = s.size();
    std::vector<std::size_t> coords;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!static_cast<bool>(a[i])) continue;
        const auto c = np::unravel_index(i, s);
        coords.insert(coords.end(), c.begin(), c.end());
    }
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized({d == 0 ? 0 : coords.size() / d, d});
    std::copy(coords.begin(), coords.end(), out.dense_data.begin());
    return out;
}

template <DenseArray C> inline np::Mat<std::size_t> where(const C& cond) { return flatnonzero(cond); }
template <DenseArray C, DenseArray X, DenseArray Y>
inline auto where(const C& cond, const X& x, const Y& y) {
    using T = promote_t<typename X::value_type, typename Y::value_type>;
    const auto& cs = shape_of(cond), xs = shape_of(x), ys = shape_of(y);
    const auto os = np::broadcast_shape(cs, np::broadcast_shape(xs, ys));
    const auto ost = np::compute_strides(os), cst = np::compute_strides(cs), xst = np::compute_strides(xs), yst = np::compute_strides(ys);
    np::Mat<T> out = np::Mat<T>::uninitialized(os);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const bool c = static_cast<bool>(cond[np::broadcast_offset(i, os, ost, cs, cst)]);
        out.dense_data[i] = c ? static_cast<T>(x[np::broadcast_offset(i, os, ost, xs, xst)])
                              : static_cast<T>(y[np::broadcast_offset(i, os, ost, ys, yst)]);
    }
    return out;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> piecewise(const A& x, const std::vector<np::Mat<bool>>& conds,
    const std::vector<np::Mat<typename A::value_type>>& funcs) {
    using T = typename A::value_type;
    np::Mat<T> out(shape_of(x), T(0));
    for (std::size_t k = 0; k < std::min(conds.size(), funcs.size()); ++k)
        for (std::size_t i = 0; i < out.size(); ++i) if (conds[k][i]) out.dense_data[i] = funcs[k][i];
    return out;
}

template <np::NumericType T>
inline np::Mat<T> select(const std::vector<np::Mat<bool>>& conds, const std::vector<np::Mat<T>>& choices, T def = T(0)) {
    assert(!conds.empty() && conds.size() == choices.size());
    np::Mat<T> out(conds[0].shape, def);
    for (std::size_t i = 0; i < out.size(); ++i) {
        for (std::size_t k = 0; k < conds.size(); ++k) {
            if (conds[k][i]) { out.dense_data[i] = choices[k][i]; break; }
        }
    }
    return out;
}

template <DenseArray I, np::NumericType T>
inline np::Mat<T> choose(const I& idx, const std::vector<np::Mat<T>>& choices) {
    np::Mat<T> out = np::Mat<T>::uninitialized(shape_of(idx));
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const std::size_t c = static_cast<std::size_t>(idx[i]);
        assert(c < choices.size());
        out.dense_data[i] = choices[c][i % choices[c].size()];
    }
    return out;
}

template <DenseArray I, np::NumericType T>
inline np::Mat<T> choose(const I& idx, std::initializer_list<np::Mat<T>> choices) {
    return choose(idx, std::vector<np::Mat<T>>(choices.begin(), choices.end()));
}

template <DenseArray C, DenseArray A>
inline np::Mat<typename A::value_type> compress(const C& cond, const A& a) {
    using T = typename A::value_type;
    std::vector<T> sel;
    const std::size_t n = std::min(cond.size(), a.size());
    for (std::size_t i = 0; i < n; ++i) if (static_cast<bool>(cond[i])) sel.push_back(a[i]);
    np::Mat<T> out = np::Mat<T>::uninitialized({sel.size()});
    std::copy(sel.begin(), sel.end(), out.dense_data.begin());
    return out;
}
template <DenseArray C, DenseArray A> inline auto extract(const C& cond, const A& a) { return compress(cond, a); }

template <DenseArray A, DenseArray I>
inline np::Mat<typename A::value_type> take(const A& a, const I& indices) {
    using T = typename A::value_type;
    np::Mat<T> out = np::Mat<T>::uninitialized(shape_of(indices));
    for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = a[static_cast<std::size_t>(indices[i])];
    return out;
}

template <DenseArray A, DenseArray I, DenseArray V>
inline np::Mat<typename A::value_type> put(const A& a, const I& indices, const V& vals) {
    auto out = as_mat(a);
    assert(vals.size() > 0);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t pos = static_cast<std::size_t>(indices[i]);
        assert(pos < out.size());
        out.dense_data[pos] = static_cast<typename A::value_type>(vals[i % vals.size()]);
    }
    return out;
}

template <DenseArray A, DenseArray M, DenseArray V>
inline np::Mat<typename A::value_type> putmask(const A& a, const M& mask, const V& vals) {
    auto out = as_mat(a);
    assert(vals.size() > 0);
    for (std::size_t i = 0; i < std::min(out.size(), mask.size()); ++i)
        if (static_cast<bool>(mask[i])) out.dense_data[i] = static_cast<typename A::value_type>(vals[i % vals.size()]);
    return out;
}

template <DenseArray A, DenseArray M, DenseArray V>
inline np::Mat<typename A::value_type> place(const A& a, const M& mask, const V& vals) {
    auto out = as_mat(a);
    assert(vals.size() > 0);
    std::size_t vi = 0;
    for (std::size_t i = 0; i < std::min(out.size(), mask.size()); ++i)
        if (static_cast<bool>(mask[i])) out.dense_data[i] = static_cast<typename A::value_type>(vals[(vi++) % vals.size()]);
    return out;
}

template <DenseArray A, DenseArray I>
inline np::Mat<typename A::value_type> take_along_axis(const A& a, const I& idx, int axis) {
    using T = typename A::value_type;
    const auto& m = as_mat(a);
    const auto l = make_axis_layout(m.shape, axis);
    const auto& is = shape_of(idx);
    np::Mat<T> out = np::Mat<T>::uninitialized(is);
    const std::size_t out_ax = is[l.axis];
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t k = 0; k < out_ax; ++k)
            for (std::size_t q = 0; q < l.post; ++q) {
                const std::size_t oi = (p * out_ax + k) * l.post + q;
                const std::size_t src_a = static_cast<std::size_t>(idx[oi]);
                assert(src_a < l.axis_size);
                out.dense_data[oi] = m[(p * l.axis_size + src_a) * l.post + q];
            }
    return out;
}

template <DenseArray A, DenseArray I, DenseArray V>
inline np::Mat<typename A::value_type> put_along_axis(const A& a, const I& idx, const V& vals, int axis) {
    auto out = as_mat(a);
    const auto l = make_axis_layout(out.shape, axis);
    const std::size_t out_ax = shape_of(idx)[l.axis];
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t k = 0; k < out_ax; ++k)
            for (std::size_t q = 0; q < l.post; ++q) {
                const std::size_t oi = (p * out_ax + k) * l.post + q;
                const std::size_t dst_a = static_cast<std::size_t>(idx[oi]);
                assert(dst_a < l.axis_size);
                out.dense_data[(p * l.axis_size + dst_a) * l.post + q] = static_cast<typename A::value_type>(vals[oi % vals.size()]);
            }
    return out;
}

// Unique & set operations
template <np::NumericType T>
struct UniqueResult {
    np::Mat<T> values;
    np::Mat<std::size_t> indices;
    np::Mat<std::size_t> inverse;
    np::Mat<std::size_t> counts;
};
template <np::NumericType T> using UniqueAllResult = UniqueResult<T>;
template <np::NumericType T> struct UniqueCountsResult { np::Mat<T> values; np::Mat<std::size_t> counts; };
template <np::NumericType T> struct UniqueInverseResult { np::Mat<T> values; np::Mat<std::size_t> inverse; };

template <DenseArray A>
inline UniqueResult<typename A::value_type> unique(const A& input) {
    using T = typename A::value_type;
    const std::size_t n = input.size();
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) { return nan_less<T>(input[i], input[j]); });
    std::vector<T> vals;
    std::vector<std::size_t> first_idx, cnts, inv(n, 0);
    for (std::size_t k = 0; k < n; ++k) {
        const T v = input[order[k]];
        if (vals.empty() || !(v == vals.back())) {
            vals.push_back(v);
            first_idx.push_back(order[k]);
            cnts.push_back(1);
        } else {
            ++cnts.back();
        }
        inv[order[k]] = vals.size() - 1;
    }
    UniqueResult<T> r{np::Mat<T>::uninitialized({vals.size()}), np::Mat<std::size_t>::uninitialized({first_idx.size()}),
                      np::Mat<std::size_t>::uninitialized({n}), np::Mat<std::size_t>::uninitialized({cnts.size()})};
    std::copy(vals.begin(), vals.end(), r.values.dense_data.begin());
    std::copy(first_idx.begin(), first_idx.end(), r.indices.dense_data.begin());
    std::copy(inv.begin(), inv.end(), r.inverse.dense_data.begin());
    std::copy(cnts.begin(), cnts.end(), r.counts.dense_data.begin());
    return r;
}
template <DenseArray A> inline auto unique_all(const A& a) { return unique(a); }
template <DenseArray A> inline UniqueCountsResult<typename A::value_type> unique_counts(const A& a) { auto u = unique(a); return {std::move(u.values), std::move(u.counts)}; }
template <DenseArray A> inline UniqueInverseResult<typename A::value_type> unique_inverse(const A& a) { auto u = unique(a); return {std::move(u.values), std::move(u.inverse)}; }
template <DenseArray A> inline np::Mat<typename A::value_type> unique_values(const A& a) { return unique(a).values; }

template <DenseArray A>
inline np::Mat<typename A::value_type> unique_axis(const A& input, int axis = 0) {
    using T = typename A::value_type;
    auto m = as_mat(input);
    assert(m.ndim() == 2);
    const std::size_t ax = normalize_axis(axis, 2);
    if (ax == 1) return unique_axis(m.transpose(), 0).transpose();
    const std::size_t rows = m.shape[0], cols = m.shape[1];
    std::vector<std::vector<T>> rlist;
    for (std::size_t r = 0; r < rows; ++r) {
        std::vector<T> row(cols);
        for (std::size_t c = 0; c < cols; ++c) row[c] = m.dense_data[r * cols + c];
        rlist.push_back(std::move(row));
    }
    std::sort(rlist.begin(), rlist.end(), [](const auto& a, const auto& b) {
        for (std::size_t i = 0; i < a.size(); ++i) if (!(a[i] == b[i])) return nan_less<T>(a[i], b[i]);
        return false;
    });
    rlist.erase(std::unique(rlist.begin(), rlist.end()), rlist.end());
    np::Mat<T> out = np::Mat<T>::uninitialized({rlist.size(), cols});
    for (std::size_t r = 0; r < rlist.size(); ++r) std::copy_n(rlist[r].data(), cols, out.dense_data.data() + r * cols);
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<bool> isin(const A& elems, const B& test) {
    using T = typename A::value_type;
    std::vector<T> tv(test.size());
    for (std::size_t i = 0; i < test.size(); ++i) tv[i] = static_cast<T>(test[i]);
    std::sort(tv.begin(), tv.end(), nan_less<T>);
    np::Mat<bool> out = np::Mat<bool>::uninitialized(shape_of(elems));
    for (std::size_t i = 0; i < elems.size(); ++i) out.dense_data[i] = std::binary_search(tv.begin(), tv.end(), elems[i], nan_less<T>);
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<typename A::value_type> setdiff1d(const A& a, const B& b) {
    using T = typename A::value_type;
    auto ua = unique_values(a);
    std::vector<T> vb(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) vb[i] = static_cast<T>(b[i]);
    std::sort(vb.begin(), vb.end(), nan_less<T>);
    std::vector<T> res;
    for (std::size_t i = 0; i < ua.size(); ++i) if (!std::binary_search(vb.begin(), vb.end(), ua[i], nan_less<T>)) res.push_back(ua[i]);
    np::Mat<T> out = np::Mat<T>::uninitialized({res.size()});
    std::copy(res.begin(), res.end(), out.dense_data.begin());
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<typename A::value_type> intersect1d(const A& a, const B& b) {
    using T = typename A::value_type;
    auto ua = unique_values(a);
    auto ub = unique_values(b);
    std::vector<T> res;
    std::set_intersection(ua.dense_data.begin(), ua.dense_data.end(), ub.dense_data.begin(), ub.dense_data.end(), std::back_inserter(res), nan_less<T>);
    np::Mat<T> out = np::Mat<T>::uninitialized({res.size()});
    std::copy(res.begin(), res.end(), out.dense_data.begin());
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<typename A::value_type> union1d(const A& a, const B& b) {
    return unique_values(append(a, b));
}

template <DenseArray A, DenseArray B>
inline np::Mat<typename A::value_type> setxor1d(const A& a, const B& b) {
    using T = typename A::value_type;
    auto ua = unique_values(a), ub = unique_values(b);
    std::vector<T> res;
    std::set_symmetric_difference(ua.dense_data.begin(), ua.dense_data.end(), ub.dense_data.begin(), ub.dense_data.end(), std::back_inserter(res), nan_less<T>);
    np::Mat<T> out = np::Mat<T>::uninitialized({res.size()});
    std::copy(res.begin(), res.end(), out.dense_data.begin());
    return out;
}

// ============================================================================
// 6. Diff, gradient, trapezoid, unwrap, convolve, interp, histogram & bitpack
// ============================================================================

template <DenseArray A>
inline np::Mat<typename A::value_type> diff(const A& input, std::size_t n = 1, int axis = -1) {
    using T = typename A::value_type;
    auto cur = as_mat(input);
    for (std::size_t step = 0; step < n; ++step) {
        const auto l = make_axis_layout(cur.shape, axis);
        auto os = cur.shape;
        os[l.axis] = l.axis_size > 0 ? l.axis_size - 1 : 0;
        np::Mat<T> next = np::Mat<T>::uninitialized(os);
        for (std::size_t p = 0; p < l.pre; ++p)
            for (std::size_t a = 0; a < os[l.axis]; ++a)
                for (std::size_t q = 0; q < l.post; ++q)
                    next.dense_data[(p * os[l.axis] + a) * l.post + q] =
                        cur[(p * l.axis_size + a + 1) * l.post + q] - cur[(p * l.axis_size + a) * l.post + q];
        cur = std::move(next);
    }
    return cur;
}
template <DenseArray A> inline auto ediff1d(const A& a) { return diff(ravel(a), 1, 0); }

template <DenseArray A>
inline std::vector<np::Mat<double>> gradient(const A& input, double spacing = 1.0) {
    const auto m = as_mat(input).template astype<double>();
    std::vector<np::Mat<double>> res;
    for (std::size_t ax = 0; ax < m.ndim(); ++ax) {
        const auto l = make_axis_layout(m.shape, static_cast<int>(ax));
        np::Mat<double> g = np::Mat<double>::uninitialized(m.shape);
        for (std::size_t p = 0; p < l.pre; ++p)
            for (std::size_t q = 0; q < l.post; ++q) {
                const std::size_t base = p * l.axis_size * l.post + q;
                if (l.axis_size <= 1) { if (l.axis_size == 1) g.dense_data[base] = 0.0; continue; }
                g.dense_data[base] = (m.dense_data[base + l.post] - m.dense_data[base]) / spacing;
                g.dense_data[base + (l.axis_size - 1) * l.post] =
                    (m.dense_data[base + (l.axis_size - 1) * l.post] - m.dense_data[base + (l.axis_size - 2) * l.post]) / spacing;
                for (std::size_t a = 1; a + 1 < l.axis_size; ++a)
                    g.dense_data[base + a * l.post] = (m.dense_data[base + (a + 1) * l.post] - m.dense_data[base + (a - 1) * l.post]) / (2.0 * spacing);
            }
        res.push_back(std::move(g));
    }
    return res;
}

template <DenseArray A>
inline double trapezoid(const A& y, double dx = 1.0) {
    if (y.size() < 2) return 0.0;
    double area = 0.0;
    for (std::size_t i = 0; i + 1 < y.size(); ++i) area += 0.5 * (static_cast<double>(y[i]) + static_cast<double>(y[i + 1])) * dx;
    return area;
}
template <DenseArray A> inline double trapz(const A& y, double dx = 1.0) { return trapezoid(y, dx); }

template <DenseArray A>
inline np::Mat<double> unwrap(const A& p, double discont = std::numbers::pi_v<double>, double period = 2.0 * std::numbers::pi_v<double>) {
    np::Mat<double> out = np::Mat<double>::uninitialized(shape_of(p));
    if (p.size() == 0) return out;
    out.dense_data[0] = static_cast<double>(p[0]);
    const double half = period * 0.5;
    double offset = 0.0;
    for (std::size_t i = 1; i < p.size(); ++i) {
        const double cur = static_cast<double>(p[i]), prev = static_cast<double>(p[i - 1]);
        const double d = cur - prev;
        if (std::isfinite(d) && period > 0.0 && std::abs(d) > discont) {
            const double dd = std::fmod(d + half, period);
            const double wrapped = (dd < 0.0 ? dd + period : dd) - half;
            offset += wrapped - d;
        }
        out.dense_data[i] = cur + offset;
    }
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<double> convolve(const A& a, const B& b, std::string_view mode = "full") {
    const std::size_t na = a.size(), nb = b.size();
    if (na == 0 || nb == 0) return np::Mat<double>(std::vector<std::size_t>{0}, 0.0);
    const std::size_t full_n = na + nb - 1;
    std::vector<double> full(full_n, 0.0);
    for (std::size_t i = 0; i < na; ++i)
        for (std::size_t j = 0; j < nb; ++j) full[i + j] += static_cast<double>(a[i]) * static_cast<double>(b[j]);
    if (mode == "same") {
        const std::size_t len = std::max(na, nb), start = (full_n - len) / 2;
        np::Mat<double> out = np::Mat<double>::uninitialized({len});
        std::copy_n(full.data() + start, len, out.dense_data.data());
        return out;
    }
    if (mode == "valid") {
        const std::size_t lo = std::min(na, nb), hi = std::max(na, nb);
        const std::size_t len = hi - lo + 1, start = lo - 1;
        np::Mat<double> out = np::Mat<double>::uninitialized({len});
        std::copy_n(full.data() + start, len, out.dense_data.data());
        return out;
    }
    np::Mat<double> out = np::Mat<double>::uninitialized({full_n});
    std::copy(full.begin(), full.end(), out.dense_data.begin());
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<double> correlate(const A& a, const B& b, std::string_view mode = "valid") {
    np::Mat<double> rev = np::Mat<double>::uninitialized({b.size()});
    for (std::size_t i = 0; i < b.size(); ++i) rev.dense_data[i] = static_cast<double>(b[b.size() - 1 - i]);
    return convolve(a, rev, mode);
}

template <DenseArray X, DenseArray XP, DenseArray FP>
inline np::Mat<double> interp(const X& x, const XP& xp, const FP& fp) {
    assert(xp.size() == fp.size() && xp.size() > 0);
    const std::size_t m = xp.size();
    std::vector<double> xs(m), fs(m);
    for (std::size_t i = 0; i < m; ++i) { xs[i] = static_cast<double>(xp[i]); fs[i] = static_cast<double>(fp[i]); }
    np::Mat<double> out = np::Mat<double>::uninitialized(shape_of(x));
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double q = static_cast<double>(x[i]);
        if (std::isnan(q)) { out.dense_data[i] = q; continue; }
        if (q <= xs.front()) { out.dense_data[i] = fs.front(); continue; }
        if (q >= xs.back()) { out.dense_data[i] = fs.back(); continue; }
        auto it = std::upper_bound(xs.begin(), xs.end(), q);
        const std::size_t hi = std::min<std::size_t>(static_cast<std::size_t>(it - xs.begin()), m - 1);
        const std::size_t lo = hi - 1;
        const double t = (q - xs[lo]) / (xs[hi] - xs[lo]);
        out.dense_data[i] = fs[lo] + t * (fs[hi] - fs[lo]);
    }
    return out;
}

template <DenseArray A>
inline np::Mat<std::size_t> bincount(const A& a, std::size_t minlength = 0) {
    std::size_t max_v = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const long long v = static_cast<long long>(a[i]);
        assert(v >= 0);
        max_v = std::max(max_v, static_cast<std::size_t>(v) + 1);
    }
    np::Mat<std::size_t> out(std::vector<std::size_t>{std::max(max_v, minlength)}, std::size_t{0});
    for (std::size_t i = 0; i < a.size(); ++i) ++out.dense_data[static_cast<std::size_t>(a[i])];
    return out;
}

// Fixed inverted `right` semantics: right=false => bins[i-1] <= x < bins[i] (upper_bound).
template <DenseArray X, DenseArray B>
inline np::Mat<std::size_t> digitize(const X& x, const B& bins, bool right = false) {
    std::vector<double> bs(bins.size());
    for (std::size_t i = 0; i < bins.size(); ++i) bs[i] = static_cast<double>(bins[i]);
    np::Mat<std::size_t> out = np::Mat<std::size_t>::uninitialized(shape_of(x));
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        auto it = right ? std::lower_bound(bs.begin(), bs.end(), v) : std::upper_bound(bs.begin(), bs.end(), v);
        out.dense_data[i] = static_cast<std::size_t>(it - bs.begin());
    }
    return out;
}

struct HistogramResult { np::Mat<std::size_t> counts; np::Mat<double> bin_edges; };
struct Histogram2DResult { np::Mat<std::size_t> counts; np::Mat<double> x_edges; np::Mat<double> y_edges; };
struct HistogramDDResult { np::Mat<std::size_t> counts; std::vector<np::Mat<double>> edges; };

template <DenseArray A>
inline np::Mat<double> histogram_bin_edges(const A& a, std::size_t bins = 10) {
    assert(bins > 0);
    double lo = 0.0, hi = 1.0;
    if (a.size() > 0) {
        lo = hi = static_cast<double>(a[0]);
        for (std::size_t i = 1; i < a.size(); ++i) { const double v = static_cast<double>(a[i]); if (v < lo) lo = v; if (v > hi) hi = v; }
        if (lo == hi) { lo -= 0.5; hi += 0.5; }
    }
    return linspace<double>(lo, hi, bins + 1);
}

inline std::size_t bin_index_for(double v, double lo, double hi, std::size_t bins) {
    if (std::isnan(v) || v < lo || v > hi) return bins;
    if (v == hi) return bins - 1;
    return std::min(bins - 1, static_cast<std::size_t>(((v - lo) / (hi - lo)) * static_cast<double>(bins)));
}

template <DenseArray A>
inline HistogramResult histogram(const A& a, std::size_t bins = 10) {
    auto edges = histogram_bin_edges(a, bins);
    np::Mat<std::size_t> counts(std::vector<std::size_t>{bins}, std::size_t{0});
    const double lo = edges[0], hi = edges[bins];
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::size_t b = bin_index_for(static_cast<double>(a[i]), lo, hi, bins);
        if (b < bins) ++counts.dense_data[b];
    }
    return {std::move(counts), std::move(edges)};
}

template <DenseArray X, DenseArray Y>
inline Histogram2DResult histogram2d(const X& x, const Y& y, std::size_t bins = 10) {
    assert(x.size() == y.size() && bins > 0);
    auto xe = histogram_bin_edges(x, bins), ye = histogram_bin_edges(y, bins);
    np::Mat<std::size_t> counts(std::vector<std::size_t>{bins, bins}, std::size_t{0});
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::size_t bx = bin_index_for(static_cast<double>(x[i]), xe[0], xe[bins], bins);
        const std::size_t by = bin_index_for(static_cast<double>(y[i]), ye[0], ye[bins], bins);
        if (bx < bins && by < bins) ++counts.dense_data[bx * bins + by];
    }
    return {std::move(counts), std::move(xe), std::move(ye)};
}

template <DenseArray A>
inline HistogramDDResult histogramdd(const std::vector<A>& samples, std::size_t bins = 10) {
    assert(!samples.empty() && bins > 0);
    const std::size_t dims = samples.size(), n = samples[0].size();
    std::vector<np::Mat<double>> edges;
    std::vector<std::size_t> count_shape(dims, bins);
    for (std::size_t d = 0; d < dims; ++d) { assert(samples[d].size() == n); edges.push_back(histogram_bin_edges(samples[d], bins)); }
    np::Mat<std::size_t> counts(count_shape, std::size_t{0});
    const auto st = np::compute_strides(count_shape);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t flat = 0; bool ok = true;
        for (std::size_t d = 0; d < dims; ++d) {
            const std::size_t b = bin_index_for(static_cast<double>(samples[d][i]), edges[d][0], edges[d][bins], bins);
            if (b >= bins) { ok = false; break; }
            flat += b * st[d];
        }
        if (ok) ++counts.dense_data[flat];
    }
    return {std::move(counts), std::move(edges)};
}

template <class Fn, DenseArray A>
inline auto apply_along_axis(Fn&& fn, int axis, const A& input) {
    const auto& m = as_mat(input);
    const auto l = make_axis_layout(m.shape, axis);
    using T = typename A::value_type;
    using R = decltype(fn(std::declval<const np::Mat<T>&>()));
    np::Mat<R> out = np::Mat<R>::uninitialized(l.out_shape);
    np::Mat<T> slice = np::Mat<T>::uninitialized({l.axis_size});
    for (std::size_t idx = 0; idx < l.pre * l.post; ++idx) {
        const std::size_t p = idx / l.post, q = idx % l.post;
        for (std::size_t a = 0; a < l.axis_size; ++a) slice.dense_data[a] = m[(p * l.axis_size + a) * l.post + q];
        out.dense_data[idx] = fn(slice);
    }
    return out;
}

template <class Fn, DenseArray A>
inline np::Mat<typename A::value_type> apply_over_axes(Fn&& fn, const A& input, const std::vector<int>& axes) {
    auto cur = as_mat(input);
    for (int ax : axes) cur = fn(cur, ax);
    return cur;
}

template <class Fn>
struct vectorized {
    Fn fn;
    template <DenseArray A>
    auto operator()(const A& a) const {
        using R = std::decay_t<decltype(fn(a[0]))>;
        return unary_apply<R>(a, fn);
    }
};
template <class Fn> inline vectorized<std::decay_t<Fn>> vectorize(Fn&& fn) { return {std::forward<Fn>(fn)}; }

template <DenseArray A>
inline np::Mat<int> packbits(const A& a) {
    const std::size_t n = a.size(), bytes = (n + 7) / 8;
    np::Mat<int> out(std::vector<std::size_t>{bytes}, 0);
    for (std::size_t i = 0; i < n; ++i)
        if (static_cast<bool>(a[i])) out.dense_data[i / 8] |= (1 << (7 - (i % 8)));
    return out;
}

template <DenseArray A>
inline np::Mat<int> unpackbits(const A& a, std::size_t count = 0) {
    const std::size_t total = count == 0 ? a.size() * 8 : count;
    np::Mat<int> out(std::vector<std::size_t>{total}, 0);
    for (std::size_t i = 0; i < total; ++i)
        out.dense_data[i] = (static_cast<int>(a[i / 8]) >> (7 - (i % 8))) & 1;
    return out;
}

} // namespace np::compat

#endif // NP_COMPAT_MANIPULATION_HPP
