#pragma once
#ifndef NP_COMPAT_MANIPULATION_HPP
#define NP_COMPAT_MANIPULATION_HPP

#include <np/matrix.hpp>
#include <np/compat/reductions.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace np::compat {

using np::Mat;
using np::Slice;

inline std::size_t shape_product(const std::vector<std::size_t>& shape, std::size_t begin, std::size_t end) {
    std::size_t result = 1;
    for (std::size_t i = begin; i < end; ++i) result *= shape[i];
    return result;
}

inline std::size_t normalize_axis_index(int axis, int ndim) {
    if (axis < 0) axis += ndim;
    assert(axis >= 0 && axis < ndim);
    return static_cast<std::size_t>(axis);
}

template <NumericType T>
Mat<T> reshape(const Mat<T>& input, const std::vector<std::size_t>& shape) {
    Mat<T> out = input;
    if (out.is_sparse) out.to_dense();
    out.shape = shape;
    return out;
}

template <NumericType T>
Mat<T> ravel(const Mat<T>& input) {
    return input.flatten();
}

template <NumericType T>
Mat<T> transpose(const Mat<T>& input, const std::vector<int>& axes = {}) {
    if (input.ndim() <= 1) return input;
    std::vector<std::size_t> normalized;
    if (axes.empty()) {
        for (int i = static_cast<int>(input.ndim()) - 1; i >= 0; --i) normalized.push_back(static_cast<std::size_t>(i));
    }
    else {
        normalized.reserve(axes.size());
        for (int axis : axes) normalized.push_back(normalize_axis_index(axis, static_cast<int>(input.ndim())));
    }
    std::vector<std::size_t> out_shape;
    for (std::size_t axis : normalized) out_shape.push_back(input.shape[axis]);
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    const std::vector<std::size_t> out_strides = detail::compute_strides(out_shape);
    for (std::size_t index = 0; index < out.size(); ++index) {
        const std::vector<std::size_t> out_coords = detail::unravel_index(index, out_shape);
        std::vector<std::size_t> in_coords(input.shape.size(), 0);
        for (std::size_t i = 0; i < normalized.size(); ++i) in_coords[normalized[i]] = out_coords[i];
        out.dense_data[index] = input.dense_data[detail::ravel_index(in_coords, input.shape)];
    }
    (void)out_strides;
    return out;
}

template <NumericType T>
Mat<T> permute_dims(const Mat<T>& input, const std::vector<int>& axes) {
    return transpose(input, axes);
}

template <NumericType T>
Mat<T> swapaxes(const Mat<T>& input, int axis1, int axis2) {
    const int ndim = static_cast<int>(input.ndim());
    axis1 = static_cast<int>(normalize_axis_index(axis1, ndim));
    axis2 = static_cast<int>(normalize_axis_index(axis2, ndim));
    std::vector<int> axes(static_cast<std::size_t>(ndim));
    std::iota(axes.begin(), axes.end(), 0);
    std::swap(axes[static_cast<std::size_t>(axis1)], axes[static_cast<std::size_t>(axis2)]);
    return transpose(input, axes);
}

template <NumericType T>
Mat<T> moveaxis(const Mat<T>& input, int source, int destination) {
    const int ndim = static_cast<int>(input.ndim());
    source = static_cast<int>(normalize_axis_index(source, ndim));
    destination = static_cast<int>(normalize_axis_index(destination, ndim));
    std::vector<int> axes(static_cast<std::size_t>(ndim));
    std::iota(axes.begin(), axes.end(), 0);
    const int moved = axes[static_cast<std::size_t>(source)];
    axes.erase(axes.begin() + source);
    axes.insert(axes.begin() + destination, moved);
    return transpose(input, axes);
}

template <NumericType T>
Mat<T> flip(const Mat<T>& input, int axis = 0) {
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    Mat<T> out = Mat<T>::uninitialized(input.shape, input.precision_mode);
    const std::size_t axis_size = input.shape[normalized];
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t k = 0; k < axis_size; ++k) {
            for (std::size_t q = 0; q < post; ++q) {
                out.dense_data[p * axis_size * post + k * post + q] =
                    input.dense_data[p * axis_size * post + (axis_size - 1 - k) * post + q];
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> flipud(const Mat<T>& input) { return flip(input, 0); }
template <NumericType T>
Mat<T> fliplr(const Mat<T>& input) { return flip(input, 1); }

template <NumericType T>
Mat<T> rot90(const Mat<T>& input, int k = 1, int axis1 = 0, int axis2 = 1) {
    assert(input.ndim() == 2);
    const int turns = ((k % 4) + 4) % 4;
    Mat<T> result = input;
    for (int turn = 0; turn < turns; ++turn) {
        result = flip(transpose(result, { axis2, axis1 }), axis1);
    }
    return result;
}

template <NumericType T>
Mat<T> roll(const Mat<T>& input, int shift, std::optional<int> axis = std::nullopt) {
    if (!axis.has_value()) {
        const std::size_t count = input.size();
        if (count == 0) return input;
        const std::size_t normalized = ((static_cast<std::size_t>(shift) % count) + count) % count;
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{count}, input.precision_mode);
        for (std::size_t i = 0; i < count; ++i) out.dense_data[(i + normalized) % count] = input.dense_data[i];
        return out;
    }
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized_axis = normalize_axis_index(*axis, ndim);
    const std::size_t axis_size = input.shape[normalized_axis];
    if (axis_size == 0) return input;
    const std::size_t normalized_shift = ((static_cast<std::size_t>(shift) % axis_size) + axis_size) % axis_size;
    Mat<T> out = Mat<T>::uninitialized(input.shape, input.precision_mode);
    const std::size_t pre = shape_product(input.shape, 0, normalized_axis);
    const std::size_t post = shape_product(input.shape, normalized_axis + 1, input.shape.size());
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t k = 0; k < axis_size; ++k) {
            for (std::size_t q = 0; q < post; ++q) {
                out.dense_data[p * axis_size * post + ((k + normalized_shift) % axis_size) * post + q] =
                    input.dense_data[p * axis_size * post + k * post + q];
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> repeat(const Mat<T>& input, std::size_t repeats, std::optional<int> axis = std::nullopt) {
    if (!axis.has_value()) {
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{input.size() * repeats}, input.precision_mode);
        for (std::size_t i = 0; i < input.size(); ++i) {
            for (std::size_t r = 0; r < repeats; ++r) out.dense_data[i * repeats + r] = input.dense_data[i];
        }
        return out;
    }
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(*axis, ndim);
    std::vector<std::size_t> out_shape = input.shape;
    out_shape[normalized] *= repeats;
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    const std::size_t axis_size = input.shape[normalized];
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t k = 0; k < axis_size; ++k) {
            for (std::size_t r = 0; r < repeats; ++r) {
                for (std::size_t q = 0; q < post; ++q) {
                    out.dense_data[p * axis_size * repeats * post + (k * repeats + r) * post + q] =
                        input.dense_data[p * axis_size * post + k * post + q];
                }
            }
        }
    }
    return out;
}

template <NumericType T>
Mat<T> tile(const Mat<T>& input, const std::vector<std::size_t>& reps) {
    const std::size_t ndim = std::max(input.ndim(), reps.size());
    std::vector<std::size_t> in_shape(ndim, 1);
    std::vector<std::size_t> tile_reps(ndim, 1);
    for (std::size_t i = 0; i < input.ndim(); ++i) in_shape[ndim - input.ndim() + i] = input.shape[i];
    for (std::size_t i = 0; i < reps.size(); ++i) tile_reps[ndim - reps.size() + i] = reps[i];
    std::vector<std::size_t> out_shape(ndim);
    for (std::size_t i = 0; i < ndim; ++i) out_shape[i] = in_shape[i] * tile_reps[i];
    Mat<T> out = Mat<T>::uninitialized(out_shape, input.precision_mode);
    const std::vector<std::size_t> out_strides = detail::compute_strides(out_shape);
    for (std::size_t index = 0; index < out.size(); ++index) {
        const std::vector<std::size_t> out_coords = detail::unravel_index(index, out_shape);
        std::size_t in_index = 0;
        std::size_t stride = 1;
        for (std::size_t axis = ndim; axis-- > 0;) {
            const std::size_t coord = out_coords[axis] % in_shape[axis];
            in_index += coord * stride;
            stride *= in_shape[axis];
        }
        out.dense_data[index] = input.dense_data[in_index];
    }
    (void)out_strides;
    return out;
}

template <NumericType T>
Mat<T> squeeze(const Mat<T>& input, std::optional<int> axis = std::nullopt) {
    std::vector<std::size_t> out_shape;
    for (std::size_t i = 0; i < input.ndim(); ++i) {
        if (axis.has_value() && static_cast<int>(i) == *axis) {
            assert(input.shape[i] == 1);
            continue;
        }
        if (input.shape[i] != 1) out_shape.push_back(input.shape[i]);
    }
    if (out_shape.empty()) out_shape = { 1 };
    return reshape(input, out_shape);
}

template <NumericType T>
Mat<T> expand_dims(const Mat<T>& input, int axis) {
    const int ndim = static_cast<int>(input.ndim()) + 1;
    if (axis < 0) axis += ndim;
    assert(axis >= 0 && axis < ndim);
    std::vector<std::size_t> out_shape = input.shape;
    out_shape.insert(out_shape.begin() + axis, 1);
    return reshape(input, out_shape);
}

template <NumericType T>
Mat<T> atleast_1d(const Mat<T>& input) {
    if (input.ndim() >= 1) return input;
    return reshape(input, { 1 });
}
template <NumericType T>
Mat<T> atleast_2d(const Mat<T>& input) {
    if (input.ndim() >= 2) return input;
    if (input.ndim() == 1) return reshape(input, { 1, input.size() });
    return reshape(input, { 1, 1 });
}
template <NumericType T>
Mat<T> atleast_3d(const Mat<T>& input) {
    if (input.ndim() >= 3) return input;
    if (input.ndim() == 2) return reshape(input, { input.shape[0], input.shape[1], 1 });
    return reshape(input, { 1, input.size(), 1 });
}

template <NumericType T>
Mat<T> concatenate(const std::vector<Mat<T>>& arrays, int axis = 0) {
    assert(!arrays.empty());
    const int ndim = static_cast<int>(arrays.front().ndim());
    axis = static_cast<int>(normalize_axis_index(axis, ndim));
    std::vector<std::size_t> out_shape = arrays.front().shape;
    out_shape[static_cast<std::size_t>(axis)] = 0;
    for (const auto& array : arrays) {
        assert(static_cast<int>(array.ndim()) == ndim);
        out_shape[static_cast<std::size_t>(axis)] += array.shape[static_cast<std::size_t>(axis)];
    }
    Mat<T> out = Mat<T>::uninitialized(out_shape, arrays.front().precision_mode);
    const std::size_t axis_size = out_shape[static_cast<std::size_t>(axis)];
    const std::size_t pre = shape_product(out_shape, 0, static_cast<std::size_t>(axis));
    const std::size_t post = shape_product(out_shape, static_cast<std::size_t>(axis) + 1, out_shape.size());
    std::size_t offset = 0;
    for (const auto& array : arrays) {
        const std::size_t part = array.shape[static_cast<std::size_t>(axis)];
        for (std::size_t p = 0; p < pre; ++p) {
            for (std::size_t k = 0; k < part; ++k) {
                for (std::size_t q = 0; q < post; ++q) {
                    out.dense_data[p * axis_size * post + (offset + k) * post + q] =
                        array.dense_data[p * part * post + k * post + q];
                }
            }
        }
        offset += part;
    }
    return out;
}

template <NumericType T>
Mat<T> concatenate(std::initializer_list<Mat<T>> arrays, int axis = 0) {
    return concatenate(std::vector<Mat<T>>(arrays), axis);
}

template <NumericType T>
Mat<T> stack(const std::vector<Mat<T>>& arrays, int axis = 0) {
    std::vector<Mat<T>> expanded;
    expanded.reserve(arrays.size());
    for (const auto& array : arrays) expanded.push_back(expand_dims(array, axis));
    return concatenate(expanded, axis);
}

template <NumericType T>
Mat<T> stack(std::initializer_list<Mat<T>> arrays, int axis = 0) {
    return stack(std::vector<Mat<T>>(arrays), axis);
}
template <NumericType T>
Mat<T> vstack(const std::vector<Mat<T>>& arrays) {
    std::vector<Mat<T>> expanded;
    expanded.reserve(arrays.size());
    for (const auto& array : arrays) expanded.push_back(atleast_2d(array));
    return concatenate(expanded, 0);
}
template <NumericType T>
Mat<T> vstack(std::initializer_list<Mat<T>> arrays) { return vstack(std::vector<Mat<T>>(arrays)); }
template <NumericType T>
Mat<T> hstack(const std::vector<Mat<T>>& arrays) {
    std::vector<Mat<T>> expanded;
    expanded.reserve(arrays.size());
    for (const auto& array : arrays) expanded.push_back(atleast_1d(array));
    return concatenate(expanded, expanded.front().ndim() == 1 ? 0 : 1);
}
template <NumericType T>
Mat<T> hstack(std::initializer_list<Mat<T>> arrays) { return hstack(std::vector<Mat<T>>(arrays)); }
template <NumericType T>
Mat<T> dstack(const std::vector<Mat<T>>& arrays) {
    std::vector<Mat<T>> expanded;
    expanded.reserve(arrays.size());
    for (const auto& array : arrays) expanded.push_back(atleast_3d(array));
    return concatenate(expanded, 2);
}
template <NumericType T>
Mat<T> dstack(std::initializer_list<Mat<T>> arrays) { return dstack(std::vector<Mat<T>>(arrays)); }
template <NumericType T>
Mat<T> column_stack(const std::vector<Mat<T>>& arrays) {
    std::vector<Mat<T>> columns;
    columns.reserve(arrays.size());
    for (const auto& array : arrays) {
        if (array.ndim() == 1) columns.push_back(reshape(array, { array.size(), 1 }));
        else columns.push_back(array);
    }
    return concatenate(columns, 1);
}

template <NumericType T>
Mat<T> column_stack(std::initializer_list<Mat<T>> arrays) { return column_stack(std::vector<Mat<T>>(arrays)); }
template <NumericType T>
std::vector<Mat<T>> split(const Mat<T>& input, int sections, int axis = 0) {
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    const std::size_t total = input.shape[normalized];
    assert(sections > 0);
    std::vector<Mat<T>> result;
    std::size_t start = 0;
    for (int section = 0; section < sections; ++section) {
        const std::size_t remaining = total - start;
        const std::size_t take = remaining / static_cast<std::size_t>(sections - section);
        std::vector<Slice> slices(input.ndim(), Slice::all());
        slices[normalized] = Slice::from(static_cast<long long>(start), static_cast<long long>(start + take));
        result.push_back(input.slice(slices));
        start += take;
    }
    return result;
}
template <NumericType T>
std::vector<Mat<T>> array_split(const Mat<T>& input, int sections, int axis = 0) { return split(input, sections, axis); }
template <NumericType T>
std::vector<Mat<T>> hsplit(const Mat<T>& input, int sections) { return split(input, sections, 1); }
template <NumericType T>
std::vector<Mat<T>> vsplit(const Mat<T>& input, int sections) { return split(input, sections, 0); }
template <NumericType T>
std::vector<Mat<T>> dsplit(const Mat<T>& input, int sections) { return split(input, sections, 2); }

template <NumericType T>
Mat<T> append(const Mat<T>& input, const Mat<T>& values, std::optional<int> axis = std::nullopt) {
    if (!axis.has_value()) return concatenate({ ravel(input), ravel(values) }, 0);
    return concatenate({ input, values }, *axis);
}

template <NumericType T>
Mat<T> delete_(const Mat<T>& input, std::size_t index, std::optional<int> axis = std::nullopt) {
    if (!axis.has_value()) {
        Mat<T> flat = ravel(input);
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{flat.size() - 1}, input.precision_mode);
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < flat.size(); ++i) if (i != index) out.dense_data[cursor++] = flat.dense_data[i];
        return out;
    }
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(*axis, ndim);
    std::vector<Slice> slices(input.ndim(), Slice::all());
    slices[normalized] = Slice::from(static_cast<long long>(index), static_cast<long long>(index + 1));
    const Mat<T> removed = input.slice(slices);
    (void)removed;
    std::vector<Mat<T>> parts;
    if (index > 0) {
        slices[normalized] = Slice::from(0, static_cast<long long>(index));
        parts.push_back(input.slice(slices));
    }
    if (index + 1 < input.shape[normalized]) {
        slices[normalized] = Slice::from(static_cast<long long>(index + 1), static_cast<long long>(input.shape[normalized]));
        parts.push_back(input.slice(slices));
    }
    return concatenate(parts, static_cast<int>(normalized));
}

template <NumericType T>
Mat<T> insert(const Mat<T>& input, std::size_t index, T value, std::optional<int> axis = std::nullopt) {
    if (!axis.has_value()) {
        Mat<T> flat = ravel(input);
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{flat.size() + 1}, input.precision_mode);
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < index; ++i) out.dense_data[cursor++] = flat.dense_data[i];
        out.dense_data[cursor++] = value;
        for (std::size_t i = index; i < flat.size(); ++i) out.dense_data[cursor++] = flat.dense_data[i];
        return out;
    }
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(*axis, ndim);
    std::vector<Mat<T>> parts;
    std::vector<Slice> slices(input.ndim(), Slice::all());
    if (index > 0) {
        slices[normalized] = Slice::from(0, static_cast<long long>(index));
        parts.push_back(input.slice(slices));
    }
    std::vector<std::size_t> inserted_shape = input.shape;
    inserted_shape[normalized] = 1;
    Mat<T> inserted(inserted_shape, value);
    parts.push_back(inserted);
    if (index < input.shape[normalized]) {
        slices[normalized] = Slice::from(static_cast<long long>(index), static_cast<long long>(input.shape[normalized]));
        parts.push_back(input.slice(slices));
    }
    return concatenate(parts, static_cast<int>(normalized));
}

template <NumericType T>
Mat<T> pad(const Mat<T>& input, std::size_t width, T constant_value = T(0)) {
    std::vector<std::size_t> out_shape = input.shape;
    for (auto& dimension : out_shape) dimension += 2 * width;
    Mat<T> out(out_shape, constant_value);
    const std::size_t offset = width;
    const std::size_t pre = shape_product(input.shape, 0, 1);
    (void)pre;
    for (std::size_t index = 0; index < input.size(); ++index) {
        const std::vector<std::size_t> coords = detail::unravel_index(index, input.shape);
        std::vector<std::size_t> out_coords(coords.size());
        for (std::size_t i = 0; i < coords.size(); ++i) out_coords[i] = coords[i] + offset;
        out.dense_data[detail::ravel_index(out_coords, out_shape)] = input.dense_data[index];
    }
    return out;
}

template <NumericType T>
Mat<T> trim_zeros(const Mat<T>& input, bool front = true, bool back = true) {
    Mat<T> flat = ravel(input);
    std::size_t begin = 0;
    std::size_t end = flat.size();
    if (front) while (begin < end && flat.dense_data[begin] == T(0)) ++begin;
    if (back) while (end > begin && flat.dense_data[end - 1] == T(0)) --end;
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{end - begin}, input.precision_mode);
    for (std::size_t i = begin; i < end; ++i) out.dense_data[i - begin] = flat.dense_data[i];
    return out;
}

template <NumericType T>
struct UniqueResult {
    Mat<T> values;
    Mat<std::size_t> indices;
    Mat<std::size_t> inverse;
    Mat<std::size_t> counts;
};

template <NumericType T>
UniqueResult<T> unique(const Mat<T>& input, bool return_index = false, bool return_inverse = false, bool return_counts = false) {
    (void)return_index;
    (void)return_inverse;
    (void)return_counts;
    std::vector<T> values(input.dense_data.begin(), input.dense_data.end());
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    UniqueResult<T> result;
    result.values = Mat<T>(std::vector<std::size_t>{values.size()}, T(0));
    result.indices = Mat<std::size_t>(std::vector<std::size_t>{values.size()}, 0);
    result.inverse = Mat<std::size_t>(std::vector<std::size_t>{input.size()}, 0);
    result.counts = Mat<std::size_t>(std::vector<std::size_t>{values.size()}, 0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        result.values.dense_data[i] = values[i];
        for (std::size_t j = 0; j < input.size(); ++j) {
            if (input.dense_data[j] == values[i]) {
                if (result.counts.dense_data[i] == 0) result.indices.dense_data[i] = j;
                result.counts.dense_data[i]++;
                result.inverse.dense_data[j] = i;
            }
        }
    }
    return result;
}

template <NumericType T>
Mat<T> sort(const Mat<T>& input, int axis = -1) {
    if (input.ndim() == 1) {
        Mat<T> out = input;
        std::sort(out.dense_data.begin(), out.dense_data.end());
        return out;
    }
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    Mat<T> out = input;
    const std::size_t axis_size = input.shape[normalized];
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    std::vector<T> buffer(axis_size);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            for (std::size_t k = 0; k < axis_size; ++k) buffer[k] = input.dense_data[p * axis_size * post + k * post + q];
            std::sort(buffer.begin(), buffer.end());
            for (std::size_t k = 0; k < axis_size; ++k) out.dense_data[p * axis_size * post + k * post + q] = buffer[k];
        }
    }
    return out;
}

template <NumericType T>
Mat<std::size_t> argsort(const Mat<T>& input, int axis = -1) {
    if (input.ndim() == 1) {
        std::vector<std::size_t> indices(input.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::stable_sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
            return input.dense_data[a] < input.dense_data[b];
            });
        Mat<std::size_t> out(std::vector<std::size_t>{input.size()}, 0);
        for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = indices[i];
        return out;
    }
    const int ndim = static_cast<int>(input.ndim());
    const std::size_t normalized = normalize_axis_index(axis, ndim);
    Mat<std::size_t> out(input.shape, 0);
    const std::size_t axis_size = input.shape[normalized];
    const std::size_t pre = shape_product(input.shape, 0, normalized);
    const std::size_t post = shape_product(input.shape, normalized + 1, input.shape.size());
    std::vector<std::size_t> indices(axis_size);
    for (std::size_t p = 0; p < pre; ++p) {
        for (std::size_t q = 0; q < post; ++q) {
            std::iota(indices.begin(), indices.end(), 0);
            std::stable_sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
                return input.dense_data[p * axis_size * post + a * post + q] <
                    input.dense_data[p * axis_size * post + b * post + q];
                });
            for (std::size_t k = 0; k < axis_size; ++k) out.dense_data[p * axis_size * post + k * post + q] = indices[k];
        }
    }
    return out;
}

template <NumericType T>
Mat<std::size_t> searchsorted(const Mat<T>& input, const Mat<T>& values, bool right = false) {
    Mat<T> sorted = sort(input);
    Mat<std::size_t> out(std::vector<std::size_t>{values.size()}, 0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (right) {
            out.dense_data[i] = static_cast<std::size_t>(std::upper_bound(sorted.dense_data.begin(), sorted.dense_data.end(), values.dense_data[i]) - sorted.dense_data.begin());
        }
        else {
            out.dense_data[i] = static_cast<std::size_t>(std::lower_bound(sorted.dense_data.begin(), sorted.dense_data.end(), values.dense_data[i]) - sorted.dense_data.begin());
        }
    }
    return out;
}

template <NumericType T>
std::vector<Mat<std::size_t>> nonzero(const Mat<T>& input) {
    std::vector<std::vector<std::size_t>> coordinates(input.ndim());
    for (std::size_t index = 0; index < input.size(); ++index) {
        if (input.dense_data[index] == T(0)) continue;
        const std::vector<std::size_t> coords = detail::unravel_index(index, input.shape);
        for (std::size_t axis = 0; axis < input.ndim(); ++axis) coordinates[axis].push_back(coords[axis]);
    }
    std::vector<Mat<std::size_t>> result;
    result.reserve(coordinates.size());
    for (const auto& axis_coordinates : coordinates) {
        Mat<std::size_t> values(std::vector<std::size_t>{axis_coordinates.size()}, 0);
        for (std::size_t i = 0; i < axis_coordinates.size(); ++i) values.dense_data[i] = axis_coordinates[i];
        result.push_back(values);
    }
    return result;
}

template <NumericType T>
Mat<std::size_t> flatnonzero(const Mat<T>& input) {
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < input.size(); ++i) if (input.dense_data[i] != T(0)) indices.push_back(i);
    Mat<std::size_t> out(std::vector<std::size_t>{indices.size()}, 0);
    for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = indices[i];
    return out;
}

template <NumericType T>
Mat<std::size_t> argwhere(const Mat<T>& input) {
    std::vector<std::vector<std::size_t>> rows;
    for (std::size_t index = 0; index < input.size(); ++index) {
        if (input.dense_data[index] != T(0)) rows.push_back(detail::unravel_index(index, input.shape));
    }
    Mat<std::size_t> out(std::vector<std::size_t>{rows.size(), input.ndim()}, 0);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        for (std::size_t col = 0; col < rows[row].size(); ++col) out.dense_data[row * rows[row].size() + col] = rows[row][col];
    }
    return out;
}

template <NumericType T>
Mat<T> diag(const Mat<T>& input, int k = 0) {
    if (input.ndim() == 1) {
        const std::size_t n = input.size() + static_cast<std::size_t>(std::abs(k));
        Mat<T> out(std::vector<std::size_t>{n, n}, T(0));
        for (std::size_t i = 0; i < input.size(); ++i) {
            if (k >= 0) out.dense_data[i * n + (i + static_cast<std::size_t>(k))] = input.dense_data[i];
            else out.dense_data[(i + static_cast<std::size_t>(-k)) * n + i] = input.dense_data[i];
        }
        return out;
    }
    assert(input.ndim() == 2);
    const int rows = static_cast<int>(input.shape[0]);
    const int cols = static_cast<int>(input.shape[1]);
    const int length = k >= 0 ? std::min(rows, cols - k) : std::min(rows + k, cols);
    Mat<T> out(std::vector<std::size_t>{ static_cast<std::size_t>(std::max(0, length)) }, 0);
    for (int i = 0; i < length; ++i) {
        out.dense_data[static_cast<std::size_t>(i)] = k >= 0
            ? input.dense_data[static_cast<std::size_t>(i) * input.shape[1] + static_cast<std::size_t>(i + k)]
            : input.dense_data[static_cast<std::size_t>(i - k) * input.shape[1] + static_cast<std::size_t>(i)];
    }
    return out;
}
template <NumericType T>
Mat<T> diagflat(const Mat<T>& input, int k = 0) { return diag(ravel(input), k); }

template <NumericType T>
Mat<T> diagonal(const Mat<T>& input, int offset = 0) { return diag(input, offset); }

template <NumericType T>
Mat<T> eye(std::size_t n, std::size_t m, int k = 0) {
    Mat<T> out(std::vector<std::size_t>{n, m}, T(0));
    for (std::size_t i = 0; i < n; ++i) {
        const long long j = static_cast<long long>(i) + k;
        if (j >= 0 && j < static_cast<long long>(m)) out.dense_data[i * m + static_cast<std::size_t>(j)] = T(1);
    }
    return out;
}
template <NumericType T>
Mat<T> identity(std::size_t n) { return eye<T>(n, n, 0); }

template <NumericType T>
Mat<T> tri(std::size_t n, std::size_t m, int k = 0) {
    Mat<T> out(std::vector<std::size_t>{n, m}, T(0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            if (static_cast<long long>(j) <= static_cast<long long>(i) + k) out.dense_data[i * m + j] = T(1);
        }
    }
    return out;
}
template <NumericType T>
Mat<T> tril(const Mat<T>& input, int k = 0) {
    Mat<T> out = input;
    for (std::size_t i = 0; i < input.shape[0]; ++i) {
        for (std::size_t j = 0; j < input.shape[1]; ++j) {
            if (static_cast<long long>(j) > static_cast<long long>(i) + k) out.dense_data[i * input.shape[1] + j] = T(0);
        }
    }
    return out;
}
template <NumericType T>
Mat<T> triu(const Mat<T>& input, int k = 0) {
    Mat<T> out = input;
    for (std::size_t i = 0; i < input.shape[0]; ++i) {
        for (std::size_t j = 0; j < input.shape[1]; ++j) {
            if (static_cast<long long>(j) < static_cast<long long>(i) + k) out.dense_data[i * input.shape[1] + j] = T(0);
        }
    }
    return out;
}
template <NumericType T>
T trace(const Mat<T>& input, int offset = 0) {
    const Mat<T> diagonal_values = diagonal(input, offset);
    return sum(diagonal_values);
}

template <NumericType T>
Mat<T> vander(const Mat<T>& input, int columns = -1, bool increasing = false) {
    Mat<T> flat = ravel(input);
    if (columns < 0) columns = static_cast<int>(flat.size());
    Mat<T> out(std::vector<std::size_t>{flat.size(), static_cast<std::size_t>(columns)}, T(0));
    for (std::size_t row = 0; row < flat.size(); ++row) {
        for (int col = 0; col < columns; ++col) {
            const int exponent = increasing ? col : columns - 1 - col;
            double value = 1.0;
            for (int power = 0; power < exponent; ++power) value *= static_cast<double>(flat.dense_data[row]);
            out.dense_data[row * static_cast<std::size_t>(columns) + static_cast<std::size_t>(col)] = static_cast<T>(value);
        }
    }
    return out;
}

inline std::vector<std::size_t> broadcast_shapes(const std::vector<std::size_t>& lhs, const std::vector<std::size_t>& rhs) {
    return detail::broadcast_shape(lhs, rhs);
}

template <NumericType T>
Mat<T> broadcast_to(const Mat<T>& input, const std::vector<std::size_t>& shape) {
    Mat<T> out = Mat<T>::uninitialized(shape, input.precision_mode);
    const std::vector<std::size_t> out_strides = detail::compute_strides(shape);
    const std::vector<std::size_t> in_strides = detail::compute_strides(input.shape);
    for (std::size_t index = 0; index < out.size(); ++index) {
        out.dense_data[index] = input.dense_data[detail::broadcast_offset(index, shape, out_strides, input.shape, in_strides)];
    }
    return out;
}

template <NumericType T>
std::pair<Mat<T>, Mat<T>> broadcast_arrays(const Mat<T>& lhs, const Mat<T>& rhs) {
    const std::vector<std::size_t> shape = detail::broadcast_shape(lhs.shape, rhs.shape);
    return { broadcast_to(lhs, shape), broadcast_to(rhs, shape) };
}

template <NumericType T>
std::pair<Mat<T>, Mat<T>> meshgrid(const Mat<T>& x, const Mat<T>& y) {
    Mat<T> x_flat = ravel(x);
    Mat<T> y_flat = ravel(y);
    Mat<T> x_grid = Mat<T>::uninitialized(std::vector<std::size_t>{ y_flat.size(), x_flat.size() }, x.precision_mode);
    Mat<T> y_grid = Mat<T>::uninitialized(std::vector<std::size_t>{ y_flat.size(), x_flat.size() }, y.precision_mode);
    for (std::size_t row = 0; row < y_flat.size(); ++row) {
        for (std::size_t col = 0; col < x_flat.size(); ++col) {
            x_grid.dense_data[row * x_flat.size() + col] = x_flat.dense_data[col];
            y_grid.dense_data[row * x_flat.size() + col] = y_flat.dense_data[row];
        }
    }
    return { x_grid, y_grid };
}

template <NumericType T>
Mat<T> indices(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> out_shape = shape;
    out_shape.insert(out_shape.begin(), shape.size());
    Mat<T> out(out_shape, T(0));
    const std::size_t grid_size = shape_product(shape, 0, shape.size());
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        for (std::size_t index = 0; index < grid_size; ++index) {
            const std::vector<std::size_t> coords = detail::unravel_index(index, shape);
            out.dense_data[axis * grid_size + index] = static_cast<T>(coords[axis]);
        }
    }
    return out;
}

} // namespace np::compat

#endif // NP_COMPAT_MANIPULATION_HPP