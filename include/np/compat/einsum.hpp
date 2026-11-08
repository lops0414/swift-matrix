#pragma once
#ifndef NP_COMPAT_EINSUM_HPP
#define NP_COMPAT_EINSUM_HPP

// General N-operand einsum (explicit labels, repeated labels allowed inside an
// operand, no ellipsis). Contraction is a direct label-space loop; correctness
// first, with a future path for pairwise contraction optimization.
#include <np/matrix.hpp>

#include <cctype>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T>
Mat<T> einsum(const std::string& equation, const std::vector<Mat<T>>& operands) {
    std::string cleaned;
    for (char character : equation) {
        if (!std::isspace(static_cast<unsigned char>(character))) cleaned.push_back(character);
    }
    const std::size_t arrow = cleaned.find("->");
    const std::string input_part = cleaned.substr(0, arrow);
    const std::string output_part = arrow == std::string::npos ? std::string() : cleaned.substr(arrow + 2);

    std::vector<std::string> operand_labels;
    std::size_t begin = 0;
    while (begin <= input_part.size()) {
        const std::size_t comma = input_part.find(',', begin);
        operand_labels.push_back(input_part.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    if (operand_labels.size() != operands.size()) {
        throw std::invalid_argument("np::compat::einsum: operand count does not match equation");
    }

    std::map<char, std::size_t> dimensions;
    std::map<char, int> occurrences;
    for (std::size_t operand = 0; operand < operands.size(); ++operand) {
        if (operand_labels[operand].size() != operands[operand].ndim()) {
            throw std::invalid_argument("np::compat::einsum: label count does not match operand rank");
        }
        for (std::size_t axis = 0; axis < operand_labels[operand].size(); ++axis) {
            const char label = operand_labels[operand][axis];
            if (label == '.') throw std::invalid_argument("np::compat::einsum: ellipsis is not supported");
            const std::size_t dimension = operands[operand].shape[axis];
            const auto found = dimensions.find(label);
            if (found != dimensions.end() && found->second != dimension) {
                throw std::invalid_argument("np::compat::einsum: dimension mismatch");
            }
            dimensions[label] = dimension;
            ++occurrences[label];
        }
    }

    std::string output_labels = output_part;
    if (arrow == std::string::npos) {
        for (const auto& [label, count] : occurrences) {
            if (count == 1) output_labels.push_back(label);
        }
    }
    for (char label : output_labels) {
        if (dimensions.find(label) == dimensions.end()) {
            throw std::invalid_argument("np::compat::einsum: output label is not present in inputs");
        }
    }

    std::vector<char> labels;
    std::vector<std::size_t> label_dimensions;
    for (const auto& [label, dimension] : dimensions) {
        labels.push_back(label);
        label_dimensions.push_back(dimension);
    }

    std::vector<std::size_t> output_shape;
    for (char label : output_labels) output_shape.push_back(dimensions[label]);
    if (output_shape.empty()) output_shape = { 1 };

    Mat<T> result(output_shape, T(0));
    std::vector<std::size_t> coordinates(labels.size(), 0);
    bool done = labels.empty();
    while (!done) {
        T product = T(1);
        for (std::size_t operand = 0; operand < operands.size(); ++operand) {
            const std::string& operand_label = operand_labels[operand];
            std::size_t index = 0;
            std::size_t stride = 1;
            for (std::size_t axis = operand_label.size(); axis-- > 0;) {
                const std::size_t label_index = static_cast<std::size_t>(
                    std::find(labels.begin(), labels.end(), operand_label[axis]) - labels.begin());
                index += coordinates[label_index] * stride;
                stride *= operands[operand].shape[axis];
            }
            product *= operands[operand].dense_data[index];
        }
        std::size_t output_index = 0;
        std::size_t output_stride = 1;
        for (std::size_t axis = output_labels.size(); axis-- > 0;) {
            const std::size_t label_index = static_cast<std::size_t>(
                std::find(labels.begin(), labels.end(), output_labels[axis]) - labels.begin());
            output_index += coordinates[label_index] * output_stride;
            output_stride *= dimensions[output_labels[axis]];
        }
        result.dense_data[output_index] += product;

        for (std::size_t axis = labels.size(); axis-- > 0;) {
            if (++coordinates[axis] < label_dimensions[axis]) break;
            coordinates[axis] = 0;
            if (axis == 0) done = true;
        }
    }
    return result;
}

template <NumericType T>
Mat<T> einsum(const std::string& equation, const Mat<T>& lhs, const Mat<T>& rhs) {
    return einsum(equation, std::vector<Mat<T>>{ lhs, rhs });
}

template <NumericType T, class... Rest>
Mat<T> einsum(const std::string& equation, const Mat<T>& first, const Mat<T>& second,
    const Mat<T>& third, const Rest&... rest) {
    std::vector<Mat<T>> operands{ first, second, third };
    (operands.push_back(rest), ...);
    return einsum(equation, operands);
}

} // namespace np::compat

#endif // NP_COMPAT_EINSUM_HPP