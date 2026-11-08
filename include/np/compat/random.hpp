#pragma once
#ifndef NP_COMPAT_RANDOM_HPP
#define NP_COMPAT_RANDOM_HPP

#include <np/matrix.hpp>
#include <np/compat/manipulation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace np::compat {

using np::Mat;

inline std::mt19937_64& random_engine() {
    static std::mt19937_64 engine(std::random_device{}());
    return engine;
}

inline void seed(uint64_t value) { random_engine().seed(value); }

inline std::vector<std::size_t> random_shape(const std::vector<std::size_t>& shape) { return shape; }

template <NumericType T = double>
Mat<T> random(const std::vector<std::size_t>& shape) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}
template <NumericType T = double>
T random() {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    return static_cast<T>(distribution(random_engine()));
}

template <NumericType T = double>
Mat<T> rand(const std::vector<std::size_t>& shape) { return random<T>(shape); }

template <NumericType T = double>
Mat<T> randn(const std::vector<std::size_t>& shape) {
    std::normal_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_normal(const std::vector<std::size_t>& shape) { return randn<T>(shape); }

template <std::integral T = int>
Mat<T> randint(T low, T high, const std::vector<std::size_t>& shape) {
    std::uniform_int_distribution<long long> distribution(static_cast<long long>(low), static_cast<long long>(high) - 1);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> normal(double location, double scale, const std::vector<std::size_t>& shape) {
    std::normal_distribution<double> distribution(location, scale);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}
template <NumericType T = double>
T normal(double location = 0.0, double scale = 1.0) {
    std::normal_distribution<double> distribution(location, scale);
    return static_cast<T>(distribution(random_engine()));
}

template <NumericType T = double>
Mat<T> uniform(double low, double high, const std::vector<std::size_t>& shape) {
    std::uniform_real_distribution<double> distribution(low, high);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}
template <NumericType T = double>
T uniform(double low = 0.0, double high = 1.0) {
    std::uniform_real_distribution<double> distribution(low, high);
    return static_cast<T>(distribution(random_engine()));
}

template <std::integral T = int>
Mat<T> choice(const Mat<T>& population, std::size_t size, bool replace = true) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ size });
    if (replace) {
        std::uniform_int_distribution<std::size_t> distribution(0, population.size() - 1);
        for (std::size_t i = 0; i < size; ++i) out.dense_data[i] = population.dense_data[distribution(random_engine())];
    }
    else {
        assert(size <= population.size());
        std::vector<T> pool(population.dense_data.begin(), population.dense_data.end());
        std::shuffle(pool.begin(), pool.end(), random_engine());
        for (std::size_t i = 0; i < size; ++i) out.dense_data[i] = pool[i];
    }
    return out;
}

template <NumericType T>
void shuffle(Mat<T>& input) {
    std::shuffle(input.dense_data.begin(), input.dense_data.end(), random_engine());
}

template <std::integral T = int>
Mat<T> permutation(T n) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ static_cast<std::size_t>(n) });
    for (T i = 0; i < n; ++i) out.dense_data[static_cast<std::size_t>(i)] = i;
    std::shuffle(out.dense_data.begin(), out.dense_data.end(), random_engine());
    return out;
}

template <NumericType T = double>
Mat<T> exponential(double scale, const std::vector<std::size_t>& shape) {
    std::exponential_distribution<double> distribution(1.0 / scale);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> gamma(double shape_parameter, double scale, const std::vector<std::size_t>& shape) {
    std::gamma_distribution<double> distribution(shape_parameter, scale);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> beta(double alpha, double beta_parameter, const std::vector<std::size_t>& shape) {
    std::gamma_distribution<double> alpha_distribution(alpha, 1.0);
    std::gamma_distribution<double> beta_distribution(beta_parameter, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double a = alpha_distribution(random_engine());
        const double b = beta_distribution(random_engine());
        out.dense_data[i] = static_cast<T>(a / (a + b));
    }
    return out;
}

template <std::integral T = int>
Mat<T> binomial(T trials, double probability, const std::vector<std::size_t>& shape) {
    std::binomial_distribution<int> distribution(static_cast<int>(trials), probability);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <std::integral T = int>
Mat<T> poisson(double mean, const std::vector<std::size_t>& shape) {
    std::poisson_distribution<int> distribution(mean);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> chisquare(double degrees_of_freedom, const std::vector<std::size_t>& shape) {
    std::chi_squared_distribution<double> distribution(degrees_of_freedom);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> logistic(double location, double scale, const std::vector<std::size_t>& shape) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(location + scale * std::log(u / (1.0 - u)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> lognormal(double mean, double sigma, const std::vector<std::size_t>& shape) {
    std::lognormal_distribution<double> distribution(mean, sigma);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> rayleigh(double scale, const std::vector<std::size_t>& shape) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(scale * std::sqrt(-2.0 * std::log(1.0 - u)));
    }
    return out;
}

} // namespace np::compat

#endif // NP_COMPAT_RANDOM_HPP