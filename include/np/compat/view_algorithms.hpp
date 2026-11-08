#pragma once
#ifndef NP_COMPAT_VIEW_ALGORITHMS_HPP
#define NP_COMPAT_VIEW_ALGORITHMS_HPP

// High-performance kernels over non-owning MatView.
//
// The contiguous path reuses the same simd_traits + parallel_reduce_chunks
// design as np::Mat. Strided views fall back to the explicit view indexer.
#include <np/compat/math.hpp>
#include <np/compat/manipulation.hpp>

#include <span>
#include <vector>

namespace np::compat {

using np::MatView;

template <NumericType T>
T contiguous_sum(std::span<const T> data) {
    using traits = detail::simd_traits<T>;
    if constexpr (traits::vec_size > 1) {
        constexpr std::size_t width = traits::vec_size;
        typename traits::vec_t accumulator = traits::zero();
        std::size_t i = 0;
        for (; i + width <= data.size(); i += width) {
            accumulator = traits::add(accumulator, traits::loadu(data.data() + i));
        }
        T result = traits::reduce_add(accumulator);
        for (; i < data.size(); ++i) result += data[i];
        return result;
    }
    else {
        T result = T(0);
        for (const T& value : data) result += value;
        return result;
    }
}

template <NumericType T>
T sum(const MatView<T>& view) {
    if (view.size() == 0) return T(0);
    if (view.is_contiguous()) {
        return detail::parallel_reduce_chunks<T>(view.size(), std::size_t{ 1 } << 18, T(0),
            [&](std::size_t begin, std::size_t end) {
                return contiguous_sum<T>(view.data().subspan(begin, end - begin));
            });
    }
    T result = T(0);
    for (std::size_t i = 0; i < view.size(); ++i) result += view[i];
    return result;
}

template <NumericType T>
T mean(const MatView<T>& view) {
    return view.size() == 0 ? T(0) : sum(view) / static_cast<T>(view.size());
}

template <NumericType T>
T dot(const MatView<T>& lhs, const MatView<T>& rhs) {
    assert(lhs.size() == rhs.size());
    if (lhs.size() == 0) return T(0);
    if (lhs.is_contiguous() && rhs.is_contiguous()) {
        return detail::parallel_reduce_chunks<T>(lhs.size(), std::size_t{ 1 } << 18, T(0),
            [&](std::size_t begin, std::size_t end) {
                return detail::dot_unrolled(lhs.data().data() + begin, rhs.data().data() + begin, end - begin);
            });
    }
    T result = T(0);
    for (std::size_t i = 0; i < lhs.size(); ++i) result += lhs[i] * rhs[i];
    return result;
}

template <class A>
struct is_mat_type : std::false_type {};
template <NumericType T>
struct is_mat_type<Mat<T>> : std::true_type {};

template <DenseArray A, class Init, class Op>
Mat<typename A::value_type> reduce_axis_view(const A& input, int axis, Init init, Op operation) {
    using T = typename A::value_type;
    const int ndim = static_cast<int>(shape_of(input).size());
    axis = normalize_axis_index(axis, ndim);
    const std::size_t axis_size = shape_of(input)[static_cast<std::size_t>(axis)];
    std::size_t pre = 1;
    std::size_t post = 1;
    for (int i = 0; i < axis; ++i) pre *= shape_of(input)[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= shape_of(input)[static_cast<std::size_t>(i)];
    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) if (i != axis) out_shape.push_back(shape_of(input)[static_cast<std::size_t>(i)]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<T> out(out_shape, init);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            T accumulator = init;
            for (std::size_t k = 0; k < axis_size; ++k) {
                accumulator = operation(accumulator, input[p * axis_size * post + k * post + q]);
            }
            out.dense_data[p * post + q] = accumulator;
        }
    }
    return out;
}

template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type prod(const A& input) {
    typename A::value_type result = typename A::value_type(1);
    for (std::size_t i = 0; i < input.size(); ++i) result *= input[i];
    return result;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> prod(const A& input, int axis) {
    return reduce_axis_view(input, axis, typename A::value_type(1), [](auto a, auto b) { return a * b; });
}

template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type min(const A& input) {
    typename A::value_type result = input[0];
    for (std::size_t i = 1; i < input.size(); ++i) result = std::min(result, input[i]);
    return result;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> min(const A& input, int axis) {
    return reduce_axis_view(input, axis, std::numeric_limits<typename A::value_type>::max(),
        [](auto a, auto b) { return std::min(a, b); });
}
template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type max(const A& input) {
    typename A::value_type result = input[0];
    for (std::size_t i = 1; i < input.size(); ++i) result = std::max(result, input[i]);
    return result;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> max(const A& input, int axis) {
    return reduce_axis_view(input, axis, std::numeric_limits<typename A::value_type>::lowest(),
        [](auto a, auto b) { return std::max(a, b); });
}
template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type amin(const A& input) { return min(input); }
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> amin(const A& input, int axis) { return min(input, axis); }
template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type amax(const A& input) { return max(input); }
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> amax(const A& input, int axis) { return max(input, axis); }

template <DenseArray A> requires (!is_mat_type<A>::value)
std::size_t argmin(const A& input) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < input.size(); ++i) if (input[i] < input[best]) best = i;
    return best;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
std::size_t argmax(const A& input) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < input.size(); ++i) if (input[i] > input[best]) best = i;
    return best;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<std::size_t> argmin(const A& input, int axis) {
    const int ndim = static_cast<int>(shape_of(input).size());
    axis = normalize_axis_index(axis, ndim);
    const std::size_t axis_size = shape_of(input)[static_cast<std::size_t>(axis)];
    std::size_t pre = 1, post = 1;
    for (int i = 0; i < axis; ++i) pre *= shape_of(input)[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= shape_of(input)[static_cast<std::size_t>(i)];
    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) if (i != axis) out_shape.push_back(shape_of(input)[static_cast<std::size_t>(i)]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<std::size_t> out(out_shape, 0);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            std::size_t best = 0;
            typename A::value_type best_value = input[p * axis_size * post + q];
            for (std::size_t k = 1; k < axis_size; ++k) {
                const auto value = input[p * axis_size * post + k * post + q];
                if (value < best_value) { best_value = value; best = k; }
            }
            out.dense_data[p * post + q] = best;
        }
    }
    return out;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<std::size_t> argmax(const A& input, int axis) {
    const int ndim = static_cast<int>(shape_of(input).size());
    axis = normalize_axis_index(axis, ndim);
    const std::size_t axis_size = shape_of(input)[static_cast<std::size_t>(axis)];
    std::size_t pre = 1, post = 1;
    for (int i = 0; i < axis; ++i) pre *= shape_of(input)[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= shape_of(input)[static_cast<std::size_t>(i)];
    std::vector<std::size_t> out_shape;
    for (int i = 0; i < ndim; ++i) if (i != axis) out_shape.push_back(shape_of(input)[static_cast<std::size_t>(i)]);
    if (out_shape.empty()) out_shape = { 1 };
    Mat<std::size_t> out(out_shape, 0);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            std::size_t best = 0;
            typename A::value_type best_value = input[p * axis_size * post + q];
            for (std::size_t k = 1; k < axis_size; ++k) {
                const auto value = input[p * axis_size * post + k * post + q];
                if (value > best_value) { best_value = value; best = k; }
            }
            out.dense_data[p * post + q] = best;
        }
    }
    return out;
}

template <DenseArray A> requires (!is_mat_type<A>::value)
bool all(const A& input) {
    for (std::size_t i = 0; i < input.size(); ++i) if (input[i] == 0) return false;
    return true;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
bool any(const A& input) {
    for (std::size_t i = 0; i < input.size(); ++i) if (input[i] != 0) return true;
    return false;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<bool> all(const A& input, int axis) {
    return reduce_axis_view(input, axis, true, [](bool a, auto b) { return a && (b != 0); });
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<bool> any(const A& input, int axis) {
    return reduce_axis_view(input, axis, false, [](bool a, auto b) { return a || (b != 0); });
}
template <DenseArray A> requires (!is_mat_type<A>::value)
std::size_t count_nonzero(const A& input) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < input.size(); ++i) if (input[i] != 0) ++count;
    return count;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type ptp(const A& input) { return max(input) - min(input); }
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> ptp(const A& input, int axis) { return max(input, axis) - min(input, axis); }

template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type var(const A& input) {
    using T = typename A::value_type;
    const T average = sum(input) / static_cast<T>(input.size());
    T accumulator = T(0);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const T difference = input[i] - average;
        accumulator += difference * difference;
    }
    return accumulator / static_cast<T>(input.size());
}
template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type stddev(const A& input) { return static_cast<typename A::value_type>(std::sqrt(static_cast<double>(var(input)))); }
template <DenseArray A> requires (!is_mat_type<A>::value)
typename A::value_type std(const A& input) { return stddev(input); }

template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> cumsum(const A& input) {
    using T = typename A::value_type;
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ input.size() }, PrecisionMode::DOUBLE);
    T accumulator = T(0);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = accumulator += input[i];
    return out;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> cumsum(const A& input, int axis) {
    using T = typename A::value_type;
    const int ndim = static_cast<int>(shape_of(input).size());
    axis = normalize_axis_index(axis, ndim);
    Mat<T> out(shape_of(input), T(0));
    const std::size_t axis_size = shape_of(input)[static_cast<std::size_t>(axis)];
    std::size_t pre = 1, post = 1;
    for (int i = 0; i < axis; ++i) pre *= shape_of(input)[static_cast<std::size_t>(i)];
    for (int i = axis + 1; i < ndim; ++i) post *= shape_of(input)[static_cast<std::size_t>(i)];
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            T accumulator = T(0);
            for (std::size_t k = 0; k < axis_size; ++k) {
                const std::size_t index = p * axis_size * post + k * post + q;
                out.dense_data[index] = accumulator += input[index];
            }
        }
    }
    return out;
}
template <DenseArray A> requires (!is_mat_type<A>::value)
Mat<typename A::value_type> cumprod(const A& input) {
    using T = typename A::value_type;
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ input.size() }, PrecisionMode::DOUBLE);
    T accumulator = T(1);
    for (std::size_t i = 0; i < input.size(); ++i) out.dense_data[i] = accumulator *= input[i];
    return out;
}
} // namespace np::compat

#endif // NP_COMPAT_VIEW_ALGORITHMS_HPP