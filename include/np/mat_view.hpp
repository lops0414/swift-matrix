#pragma once
#ifndef NP_MAT_VIEW_HPP
#define NP_MAT_VIEW_HPP

// Non-owning NumPy-style view over NumPy dense storage.
//
// A MatView stores only std::span<T> plus shape/strides. It never owns memory,
// never allocates a control block, and never extends the owner's lifetime.
// The caller must keep the underlying Mat (or external buffer) alive for as
// long as the view is used. There is intentionally no shared_ptr here.
#include <np/matrix.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <utility>
#include <vector>

namespace np {

template <NumericType T>
class MatView {
public:
    using value_type = T;
    using element_type = T;

    MatView() = default;

    MatView(std::span<T> data, std::vector<std::size_t> shape,
        std::vector<std::ptrdiff_t> strides = {})
        : _data(data), _shape(std::move(shape)), _strides(std::move(strides)) {
        if (_strides.empty()) _strides = row_major_strides(_shape);
        assert(_strides.size() == _shape.size());
        assert(_data.size() >= required_span_size());
    }

    explicit MatView(Mat<T>& owner)
        : _data(owner.data_span()), _shape(owner.shape),
        _strides(row_major_strides(owner.shape)) {
        assert(_data.size() >= required_span_size());
    }

    MatView(const MatView&) = default;
    MatView(MatView&&) noexcept = default;
    MatView& operator=(const MatView&) = default;
    MatView& operator=(MatView&&) noexcept = default;
    ~MatView() = default;

    std::span<T> data() const noexcept { return _data; }
    const std::vector<std::size_t>& shape() const noexcept { return _shape; }
    const std::vector<std::ptrdiff_t>& strides() const noexcept { return _strides; }
    std::size_t ndim() const noexcept { return _shape.size(); }

    std::size_t size() const noexcept {
        std::size_t result = 1;
        for (std::size_t dimension : _shape) result *= dimension;
        return _shape.empty() ? 0 : result;
    }

    bool is_contiguous() const noexcept {
        const std::vector<std::ptrdiff_t> expected = row_major_strides(_shape);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (_strides[i] != expected[i]) return false;
        }
        return true;
    }

    T& operator[](std::size_t flat_index) {
        return _data[flat_offset(flat_index)];
    }
    const T& operator[](std::size_t flat_index) const {
        return _data[flat_offset(flat_index)];
    }

    T& at(const std::vector<std::size_t>& coordinates) {
        return _data[coordinate_offset(coordinates)];
    }
    const T& at(const std::vector<std::size_t>& coordinates) const {
        return _data[coordinate_offset(coordinates)];
    }

    T& operator()(std::size_t row, std::size_t column) {
        assert(ndim() == 2);
        return _data[static_cast<std::ptrdiff_t>(row) * _strides[0] +
            static_cast<std::ptrdiff_t>(column) * _strides[1]];
    }
    const T& operator()(std::size_t row, std::size_t column) const {
        assert(ndim() == 2);
        return _data[static_cast<std::ptrdiff_t>(row) * _strides[0] +
            static_cast<std::ptrdiff_t>(column) * _strides[1]];
    }

    // A subview that starts at `offsets` and keeps the same strides.
    MatView subview(const std::vector<std::size_t>& offsets,
        const std::vector<std::size_t>& new_shape) const {
        assert(offsets.size() == _shape.size());
        assert(new_shape.size() == _shape.size());
        std::ptrdiff_t offset = 0;
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            assert(offsets[i] < _shape[i]);
            offset += static_cast<std::ptrdiff_t>(offsets[i]) * _strides[i];
        }
        return MatView(_data.subspan(static_cast<std::size_t>(offset)), new_shape, _strides);
    }

    // 1-D slice with a step. Positive step only; caller owns the underlying
    // buffer just like every other MatView.
    MatView slice(std::size_t start, std::size_t stop, std::size_t step = 1) const {
        assert(ndim() == 1);
        assert(step > 0);
        assert(start <= stop && stop <= _shape[0]);
        const std::size_t count = (stop - start + step - 1) / step;
        if (count == 0) return MatView(std::span<T>(), { 0 }, { _strides[0] * static_cast<std::ptrdiff_t>(step) });
        const std::size_t offset = start * static_cast<std::size_t>(_strides[0]);
        return MatView(_data.subspan(offset), { count },
            { _strides[0] * static_cast<std::ptrdiff_t>(step) });
    }

    MatView transpose() const {
        assert(ndim() == 2);
        std::vector<std::size_t> shape{ _shape[1], _shape[0] };
        std::vector<std::ptrdiff_t> strides{ _strides[1], _strides[0] };
        return MatView(_data, std::move(shape), std::move(strides));
    }

    Mat<T> to_owned() const {
        Mat<T> out = Mat<T>(_shape, T(0));
        for (std::size_t i = 0; i < size(); ++i) out.dense_data[i] = (*this)[i];
        return out;
    }

private:
    static std::vector<std::ptrdiff_t> row_major_strides(const std::vector<std::size_t>& shape) {
        std::vector<std::ptrdiff_t> strides(shape.size(), 1);
        std::ptrdiff_t stride = 1;
        for (std::size_t i = shape.size(); i-- > 0;) {
            strides[i] = stride;
            stride *= static_cast<std::ptrdiff_t>(shape[i]);
        }
        return strides;
    }

    std::size_t required_span_size() const {
        if (_shape.empty()) return 0;
        std::ptrdiff_t last = 0;
        for (std::size_t i = 0; i < _shape.size(); ++i) {
            last += static_cast<std::ptrdiff_t>(_shape[i] - 1) * std::abs(_strides[i]);
        }
        return static_cast<std::size_t>(last) + 1;
    }

    std::ptrdiff_t coordinate_offset(const std::vector<std::size_t>& coordinates) const {
        assert(coordinates.size() == _shape.size());
        std::ptrdiff_t offset = 0;
        for (std::size_t i = 0; i < coordinates.size(); ++i) {
            assert(coordinates[i] < _shape[i]);
            offset += static_cast<std::ptrdiff_t>(coordinates[i]) * _strides[i];
        }
        return offset;
    }

    std::ptrdiff_t flat_offset(std::size_t flat_index) const {
        assert(flat_index < size());
        if (_shape.size() == 1) {
            return static_cast<std::ptrdiff_t>(flat_index) * _strides[0];
        }
        std::ptrdiff_t offset = 0;
        std::size_t remaining = flat_index;
        for (std::size_t i = _shape.size(); i-- > 0;) {
            const std::size_t coordinate = remaining % _shape[i];
            remaining /= _shape[i];
            offset += static_cast<std::ptrdiff_t>(coordinate) * _strides[i];
        }
        return offset;
    }

    std::span<T> _data;
    std::vector<std::size_t> _shape;
    std::vector<std::ptrdiff_t> _strides;
};

} // namespace np

#endif // NP_MAT_VIEW_HPP