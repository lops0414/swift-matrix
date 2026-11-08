#pragma once
#ifndef NP_COMPAT_RANDOM_EXTRA_HPP
#define NP_COMPAT_RANDOM_EXTRA_HPP

#include <np/matrix.hpp>
#include <np/compat/random.hpp>
#include <np/linalg.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace np::compat {

using np::Mat;

template <NumericType T = double>
Mat<T> weibull(double shape, double scale, const std::vector<std::size_t>& shape_value) {
    std::weibull_distribution<double> distribution(shape, scale);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> pareto(double shape, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(std::pow(1.0 - u, -1.0 / shape));
    }
    return out;
}

template <std::integral T = int>
Mat<T> geometric(double probability, const std::vector<std::size_t>& shape_value) {
    std::geometric_distribution<int> distribution(probability);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> gumbel(double location, double scale, const std::vector<std::size_t>& shape_value) {
    std::extreme_value_distribution<double> distribution(location, scale);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> laplace(double location, double scale, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(-0.5, 0.5);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(location - scale * (u < 0.0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::abs(u)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> cauchy(double location, double scale, const std::vector<std::size_t>& shape_value) {
    std::cauchy_distribution<double> distribution(location, scale);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_cauchy(const std::vector<std::size_t>& shape_value) { return cauchy<T>(0.0, 1.0, shape_value); }

template <NumericType T = double>
Mat<T> standard_exponential(const std::vector<std::size_t>& shape_value) {
    std::exponential_distribution<double> distribution(1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_gamma(double shape, const std::vector<std::size_t>& shape_value) {
    std::gamma_distribution<double> distribution(shape, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> standard_t(double degrees_of_freedom, const std::vector<std::size_t>& shape_value) {
    std::student_t_distribution<double> distribution(degrees_of_freedom);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> triangular(double left, double mode, double right, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    const double split = (mode - left) / (right - left);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        if (u < split) out.dense_data[i] = static_cast<T>(left + std::sqrt(u * (right - left) * (mode - left)));
        else out.dense_data[i] = static_cast<T>(right - std::sqrt((1.0 - u) * (right - left) * (right - mode)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> power(double exponent, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out.dense_data[i] = static_cast<T>(std::pow(distribution(random_engine()), 1.0 / exponent));
    }
    return out;
}

template <std::integral T = int>
Mat<T> hypergeometric(int good, int bad, int samples, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        int remaining_good = good;
        int remaining_bad = bad;
        int drawn_good = 0;
        for (int draw = 0; draw < samples; ++draw) {
            const double probability = static_cast<double>(remaining_good) /
                static_cast<double>(remaining_good + remaining_bad);
            if (distribution(random_engine()) < probability) {
                ++drawn_good;
                --remaining_good;
            }
            else {
                --remaining_bad;
            }
        }
        out.dense_data[i] = static_cast<T>(drawn_good);
    }
    return out;
}

template <std::integral T = int>
Mat<T> negative_binomial(int successes, double probability, const std::vector<std::size_t>& shape_value) {
    std::negative_binomial_distribution<int> distribution(successes, probability);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <std::integral T = int>
Mat<T> multinomial(int trials, const std::vector<double>& probabilities, std::size_t samples) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ samples, probabilities.size() });
    for (std::size_t sample = 0; sample < samples; ++sample) {
        int remaining = trials;
        double remaining_probability = 1.0;
        for (std::size_t category = 0; category < probabilities.size(); ++category) {
            if (category + 1 == probabilities.size()) {
                out.dense_data[sample * probabilities.size() + category] = static_cast<T>(remaining);
                break;
            }
            const double conditional = std::min(1.0, probabilities[category] / remaining_probability);
            std::binomial_distribution<int> distribution(remaining, conditional);
            const int drawn = distribution(random_engine());
            out.dense_data[sample * probabilities.size() + category] = static_cast<T>(drawn);
            remaining -= drawn;
            remaining_probability = std::max(1e-15, remaining_probability - probabilities[category]);
        }
    }
    return out;
}

template <NumericType T = double>
Mat<T> dirichlet(const std::vector<double>& alpha, std::size_t samples) {
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ samples, alpha.size() });
    for (std::size_t sample = 0; sample < samples; ++sample) {
        double sum = 0.0;
        for (std::size_t category = 0; category < alpha.size(); ++category) {
            std::gamma_distribution<double> distribution(alpha[category], 1.0);
            const double value = distribution(random_engine());
            out.dense_data[sample * alpha.size() + category] = static_cast<T>(value);
            sum += value;
        }
        for (std::size_t category = 0; category < alpha.size(); ++category) {
            out.dense_data[sample * alpha.size() + category] /= static_cast<T>(sum);
        }
    }
    return out;
}

template <NumericType T = double>
Mat<T> multivariate_normal(const Mat<T>& mean, const Mat<T>& covariance, std::size_t samples) {
    const np::SymmetricEigen eigen = np::symmetric_eigen(covariance);
    const std::size_t dimension = mean.size();
    Mat<T> transform = Mat<T>(eigen.vectors.shape, T(0));
    for (std::size_t column = 0; column < dimension; ++column) {
        const double scale = std::sqrt(std::max(0.0, eigen.values.dense_data[column]));
        for (std::size_t row = 0; row < dimension; ++row) {
            transform.dense_data[row * dimension + column] = static_cast<T>(eigen.vectors.dense_data[row * dimension + column] * scale);
        }
    }
    std::normal_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ samples, dimension });
    for (std::size_t sample = 0; sample < samples; ++sample) {
        std::vector<double> z(dimension);
        for (std::size_t i = 0; i < dimension; ++i) z[i] = distribution(random_engine());
        for (std::size_t row = 0; row < dimension; ++row) {
            double value = static_cast<double>(mean.dense_data[row]);
            for (std::size_t column = 0; column < dimension; ++column) {
                value += static_cast<double>(transform.dense_data[row * dimension + column]) * z[column];
            }
            out.dense_data[sample * dimension + row] = static_cast<T>(value);
        }
    }
    return out;
}

template <std::integral T = int>
Mat<T> zipf(double exponent, const std::vector<std::size_t>& shape_value, std::size_t support = 1000) {
    std::vector<double> weights(support);
    for (std::size_t i = 0; i < support; ++i) weights[i] = 1.0 / std::pow(static_cast<double>(i + 1), exponent);
    std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()) + 1);
    return out;
}

template <NumericType T = double>
Mat<T> vonmises(double mean, double kappa, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    if (kappa < 1e-9) {
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(mean + (uniform(random_engine()) - 0.5) * 2.0 * 3.14159265358979323846);
        return out;
    }
    const double a = 1.0 + std::sqrt(1.0 + 4.0 * kappa * kappa);
    const double b = (a - std::sqrt(2.0 * a)) / (2.0 * kappa);
    const double r = (1.0 + b * b) / (2.0 * b);
    for (std::size_t i = 0; i < out.size(); ++i) {
        while (true) {
            const double u1 = uniform(random_engine());
            const double u2 = uniform(random_engine());
            const double u3 = uniform(random_engine());
            const double z = std::cos(3.14159265358979323846 * u1);
            const double f = (1.0 + r * z) / (r + z);
            const double c = kappa * (r - f);
            if (c * (2.0 - c) - u2 > 0.0 || std::log(c / u2) + 1.0 - c >= 0.0) {
                const double sign = u3 > 0.5 ? 1.0 : -1.0;
                out.dense_data[i] = static_cast<T>(mean + sign * std::acos(f));
                break;
            }
        }
    }
    return out;
}

template <NumericType T = double>
Mat<T> wald(double mean, double scale, const std::vector<std::size_t>& shape_value) {
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double v = normal(random_engine());
        const double y = v * v;
        const double x = mean + (mean * mean * y) / (2.0 * scale) -
            (mean / (2.0 * scale)) * std::sqrt(4.0 * mean * scale * y + mean * mean * y * y);
        out.dense_data[i] = static_cast<T>(uniform(random_engine()) <= mean / (mean + x) ? x : mean * mean / x);
    }
    return out;
}
template <NumericType T = double>
Mat<T> f_distribution(double dfn, double dfd, const std::vector<std::size_t>& shape_value) {
    std::fisher_f_distribution<double> distribution(dfn, dfd);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> noncentral_chisquare(double degrees_of_freedom, double noncentrality, const std::vector<std::size_t>& shape_value) {
    // Approximation: central chi-square with shifted degrees of freedom.
    std::chi_squared_distribution<double> distribution(degrees_of_freedom + 2.0 * noncentrality);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}

template <NumericType T = double>
Mat<T> noncentral_f(double dfn, double dfd, double noncentrality, const std::vector<std::size_t>& shape_value) {
    const Mat<T> numerator = noncentral_chisquare<T>(dfn, noncentrality, shape_value);
    const Mat<T> denominator = chisquare<T>(dfd, shape_value);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out.dense_data[i] = static_cast<T>((static_cast<double>(numerator.dense_data[i]) / dfn) /
            (static_cast<double>(denominator.dense_data[i]) / dfd));
    }
    return out;
}

template <NumericType T = double>
Mat<T> logseries(double probability, const std::vector<std::size_t>& shape_value) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    Mat<T> out = Mat<T>::uninitialized(shape_value);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double u = distribution(random_engine());
        out.dense_data[i] = static_cast<T>(std::floor(std::log(1.0 - u * (1.0 - probability)) / std::log(1.0 - probability)));
    }
    return out;
}

template <NumericType T = double>
Mat<T> random_sample(const std::vector<std::size_t>& shape_value) { return random<T>(shape_value); }
template <NumericType T = double>
Mat<T> ranf(const std::vector<std::size_t>& shape_value) { return random<T>(shape_value); }
template <NumericType T = double>
Mat<T> sample(const std::vector<std::size_t>& shape_value) { return random<T>(shape_value); }

template <std::integral T = int>
Mat<T> random_bytes(std::size_t length) {
    std::uniform_int_distribution<int> distribution(0, 255);
    Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ length });
    for (std::size_t i = 0; i < length; ++i) out.dense_data[i] = static_cast<T>(distribution(random_engine()));
    return out;
}
class Generator {
public:
    explicit Generator(uint64_t seed_value = std::mt19937_64::default_seed) : _engine(seed_value) {}
    void seed(uint64_t seed_value) { _engine.seed(seed_value); }

    Mat<double> random(const std::vector<std::size_t>& shape) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        Mat<double> out = Mat<double>::uninitialized(shape);
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = distribution(_engine);
        return out;
    }
    Mat<double> normal(double location, double scale, const std::vector<std::size_t>& shape) {
        std::normal_distribution<double> distribution(location, scale);
        Mat<double> out = Mat<double>::uninitialized(shape);
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = distribution(_engine);
        return out;
    }
    Mat<int> integers(int low, int high, const std::vector<std::size_t>& shape) {
        std::uniform_int_distribution<int> distribution(low, high - 1);
        Mat<int> out = Mat<int>::uninitialized(shape);
        for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = distribution(_engine);
        return out;
    }

    template <NumericType T>
    Mat<T> choice(const Mat<T>& population, std::size_t size, bool replace = true) {
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ size });
        if (replace) {
            std::uniform_int_distribution<std::size_t> distribution(0, population.size() - 1);
            for (std::size_t i = 0; i < size; ++i) out.dense_data[i] = population.dense_data[distribution(_engine)];
        }
        else {
            std::vector<T> pool(population.dense_data.begin(), population.dense_data.end());
            std::shuffle(pool.begin(), pool.end(), _engine);
            for (std::size_t i = 0; i < size; ++i) out.dense_data[i] = pool[i];
        }
        return out;
    }
    template <NumericType T>
    void shuffle(Mat<T>& input) { std::shuffle(input.dense_data.begin(), input.dense_data.end(), _engine); }
    template <std::integral T = int>
    Mat<T> permutation(T n) {
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{ static_cast<std::size_t>(n) });
        for (T i = 0; i < n; ++i) out.dense_data[static_cast<std::size_t>(i)] = i;
        std::shuffle(out.dense_data.begin(), out.dense_data.end(), _engine);
        return out;
    }

private:
    std::mt19937_64 _engine;
};

using RandomState = Generator;
template <std::integral T = int>
Mat<T> bytes(std::size_t length) { return random_bytes<T>(length); }

inline Mat<double> random_sample(const std::vector<std::size_t>& shape_value) { return random_sample<double>(shape_value); }
inline Mat<double> ranf(const std::vector<std::size_t>& shape_value) { return ranf<double>(shape_value); }
inline Mat<double> sample(const std::vector<std::size_t>& shape_value) { return sample<double>(shape_value); }

inline Generator default_rng(uint64_t seed_value = std::mt19937_64::default_seed) { return Generator(seed_value); }

} // namespace np::compat

#endif // NP_COMPAT_RANDOM_EXTRA_HPP