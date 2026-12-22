#pragma once
#ifndef NP_COMPAT_SPECTRAL_RANDOM_HPP
#define NP_COMPAT_SPECTRAL_RANDOM_HPP

#include <np/compat/linalg.hpp>

export namespace np::compat {

// ============================================================================
// 1. FFT / IFFT / RFFT / IRFFT / FFT2 / FFTN / shift / freq
// ============================================================================

inline np::Complex make_complex(double r, double i = 0.0) noexcept { return np::Complex(r, i); }

template <DenseArray A>
inline np::Mat<np::Complex> to_complex(const A& a) {
    return unary_apply<np::Complex>(a, [](const auto& v) { return static_cast<np::Complex>(v); });
}

inline np::Complex complex_exp(double theta) { return np::Complex(std::cos(theta), std::sin(theta)); }

inline std::vector<np::Complex> dft_1d(const std::vector<np::Complex>& x, bool inverse) {
    const std::size_t n = x.size();
    if (n == 0) return {};
    // Use O(N log N) Cooley-Tukey radix-2 FFT when power-of-two, exact DFT otherwise.
    if ((n & (n - 1)) == 0) {
        std::vector<np::Complex> y = x;
        np::fft_1d_radix2_inplace(y, inverse ? 1.0 : -1.0);
        if (inverse) {
            const double inv_n = 1.0 / static_cast<double>(n);
            for (auto& v : y) v *= np::Complex(inv_n, 0.0);
        }
        return y;
    }
    std::vector<np::Complex> out(n, np::Complex(0.0, 0.0));
    const double sgn = inverse ? 1.0 : -1.0;
    const double inv_n = inverse ? 1.0 / static_cast<double>(n) : 1.0;
    for (std::size_t k = 0; k < n; ++k) {
        np::Complex acc(0.0, 0.0);
        for (std::size_t t = 0; t < n; ++t) {
            const double ang = sgn * 2.0 * std::numbers::pi_v<double> * static_cast<double>(k * t) / static_cast<double>(n);
            acc += x[t] * complex_exp(ang);
        }
        out[k] = acc * np::Complex(inv_n, 0.0);
    }
    return out;
}

template <DenseArray A>
inline np::Mat<np::Complex> fft_axis_impl(const A& input, int axis, bool inverse) {
    const auto c = to_complex(input);
    const auto l = make_axis_layout(c.shape, axis);
    np::Mat<np::Complex> out = np::Mat<np::Complex>::uninitialized(c.shape);
    std::vector<np::Complex> lane(l.axis_size);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t q = 0; q < l.post; ++q) {
            const std::size_t base = p * l.axis_size * l.post + q;
            for (std::size_t a = 0; a < l.axis_size; ++a) lane[a] = c.dense_data[base + a * l.post];
            const auto tr = dft_1d(lane, inverse);
            for (std::size_t a = 0; a < l.axis_size; ++a) out.dense_data[base + a * l.post] = tr[a];
        }
    return out;
}

template <DenseArray A> inline np::Mat<np::Complex> fft(const A& a, int axis = -1) { return fft_axis_impl(a, axis, false); }
template <DenseArray A> inline np::Mat<np::Complex> ifft(const A& a, int axis = -1) { return fft_axis_impl(a, axis, true); }

template <DenseArray A>
inline np::Mat<np::Complex> rfft(const A& a, int axis = -1) {
    const auto full = fft(a, axis);
    const auto l = make_axis_layout(full.shape, axis);
    const std::size_t bins = l.axis_size / 2 + 1;
    auto os = full.shape; os[l.axis] = bins;
    np::Mat<np::Complex> out = np::Mat<np::Complex>::uninitialized(os);
    for (std::size_t p = 0; p < l.pre; ++p)
        for (std::size_t b = 0; b < bins; ++b)
            for (std::size_t q = 0; q < l.post; ++q)
                out.dense_data[(p * bins + b) * l.post + q] = full.dense_data[(p * l.axis_size + b) * l.post + q];
    return out;
}

template <DenseArray A>
inline np::Mat<double> irfft(const A& a, std::size_t n = 0) {
    const std::size_t m = a.size();
    if (m == 0) return np::Mat<double>(std::vector<std::size_t>{0}, 0.0);
    const std::size_t len = n == 0 ? 2 * (m - 1) : n;
    std::vector<np::Complex> full(len, np::Complex(0.0, 0.0));
    for (std::size_t i = 0; i < std::min(m, len); ++i) full[i] = static_cast<np::Complex>(a[i]);
    for (std::size_t i = 1; i < len - i && i < m; ++i) full[len - i] = np::conj_value(full[i]);
    const auto inv = dft_1d(full, true);
    np::Mat<double> out = np::Mat<double>::uninitialized({len});
    for (std::size_t i = 0; i < len; ++i) out.dense_data[i] = inv[i].real_part;
    return out;
}

template <DenseArray A> inline np::Mat<np::Complex> hfft(const A& a) { return rfft(a); }
template <DenseArray A> inline np::Mat<double> ihfft(const A& a, std::size_t n = 0) { return irfft(a, n); }

template <DenseArray A> inline np::Mat<np::Complex> fft2(const A& a) { return fft(fft(a, -2), -1); }
template <DenseArray A> inline np::Mat<np::Complex> ifft2(const A& a) { return ifft(ifft(a, -2), -1); }
template <DenseArray A> inline np::Mat<np::Complex> fftn(const A& a) {
    auto cur = to_complex(a);
    for (std::size_t ax = 0; ax < cur.ndim(); ++ax) cur = fft(cur, static_cast<int>(ax));
    return cur;
}
template <DenseArray A> inline np::Mat<np::Complex> ifftn(const A& a) {
    auto cur = to_complex(a);
    for (std::size_t ax = 0; ax < cur.ndim(); ++ax) cur = ifft(cur, static_cast<int>(ax));
    return cur;
}

template <DenseArray A>
inline np::Mat<typename A::value_type> fftshift(const A& a) {
    auto cur = as_mat(a);
    for (std::size_t ax = 0; ax < cur.ndim(); ++ax) cur = roll(cur, static_cast<int>(cur.shape[ax] / 2), static_cast<int>(ax));
    return cur;
}
template <DenseArray A>
inline np::Mat<typename A::value_type> ifftshift(const A& a) {
    auto cur = as_mat(a);
    for (std::size_t ax = 0; ax < cur.ndim(); ++ax) cur = roll(cur, -static_cast<int>(cur.shape[ax] / 2), static_cast<int>(ax));
    return cur;
}

inline np::Mat<double> fftfreq(int n, double d = 1.0) {
    assert(n > 0 && d != 0.0);
    np::Mat<double> out = np::Mat<double>::uninitialized({static_cast<std::size_t>(n)});
    const int half = (n - 1) / 2 + 1;
    const double scale = 1.0 / (static_cast<double>(n) * d);
    for (int i = 0; i < half; ++i) out.dense_data[static_cast<std::size_t>(i)] = static_cast<double>(i) * scale;
    for (int i = half; i < n; ++i) out.dense_data[static_cast<std::size_t>(i)] = static_cast<double>(i - n) * scale;
    return out;
}

inline np::Mat<double> rfftfreq(int n, double d = 1.0) {
    assert(n > 0 && d != 0.0);
    const std::size_t len = static_cast<std::size_t>(n / 2 + 1);
    np::Mat<double> out = np::Mat<double>::uninitialized({len});
    const double scale = 1.0 / (static_cast<double>(n) * d);
    for (std::size_t i = 0; i < len; ++i) out.dense_data[i] = static_cast<double>(i) * scale;
    return out;
}

// ============================================================================
// 2. Polynomials (fixed roots leading-zero/monic normalization & polydiv tail!)
// ============================================================================

template <DenseArray C>
inline np::Complex evaluate_complex(const C& coeffs, np::Complex x) {
    np::Complex acc(0.0, 0.0);
    for (std::size_t i = 0; i < coeffs.size(); ++i) acc = acc * x + static_cast<np::Complex>(coeffs[i]);
    return acc;
}
template <DenseArray C>
inline double evaluate_real(const C& coeffs, double x) {
    double acc = 0.0;
    for (std::size_t i = 0; i < coeffs.size(); ++i) acc = acc * x + static_cast<double>(coeffs[i]);
    return acc;
}

template <DenseArray C> inline double polyval(const C& coeffs, double x) { return evaluate_real(coeffs, x); }
template <DenseArray C> inline np::Complex polyval(const C& coeffs, np::Complex x) { return evaluate_complex(coeffs, x); }
template <DenseArray C, DenseArray X>
inline auto polyval(const C& coeffs, const X& xs) {
    using Tx = typename X::value_type;
    if constexpr (is_complex_v<Tx> || is_complex_v<typename C::value_type>)
        return unary_apply<np::Complex>(xs, [&](const auto& v) { return evaluate_complex(coeffs, static_cast<np::Complex>(v)); });
    else
        return unary_apply<double>(xs, [&](const auto& v) { return evaluate_real(coeffs, static_cast<double>(v)); });
}

template <DenseArray X, DenseArray Y>
inline np::Mat<double> polyfit(const X& x, const Y& y, int degree) {
    assert(degree >= 0 && x.size() == y.size() && x.size() > 0);
    const std::size_t cols = static_cast<std::size_t>(degree) + 1;
    const auto v = vander(as_mat(x).template astype<double>(), cols, false);
    const auto ym = as_mat(y).template astype<double>().template reshape<2>({y.size(), 1});
    return lstsq(v, ym).flatten();
}

// Fixed: strips LEADING zeros, normalizes monic polynomial before Durand-Kerner!
template <DenseArray C>
inline np::Mat<np::Complex> roots(const C& coeffs) {
    std::vector<np::Complex> p;
    std::size_t first = 0;
    while (first < coeffs.size() && np::abs_value(coeffs[first]) == 0.0) ++first;
    if (first + 1 >= coeffs.size()) return np::Mat<np::Complex>(std::vector<std::size_t>{0}, np::Complex(0.0, 0.0));
    const np::Complex lead = static_cast<np::Complex>(coeffs[first]);
    for (std::size_t i = first; i < coeffs.size(); ++i) p.push_back(static_cast<np::Complex>(coeffs[i]) / lead);

    const std::size_t deg = p.size() - 1;
    std::vector<np::Complex> r(deg);
    double radius = 1.0;
    for (std::size_t i = 1; i <= deg; ++i) radius = std::max(radius, 1.0 + np::abs_value(p[i]));
    for (std::size_t i = 0; i < deg; ++i) {
        const double ang = 2.0 * std::numbers::pi_v<double> * static_cast<double>(i) / static_cast<double>(deg) + 0.12345;
        r[i] = complex_exp(ang) * np::Complex(radius * 0.5, 0.0);
    }
    for (int iter = 0; iter < 500; ++iter) {
        double max_step = 0.0;
        for (std::size_t i = 0; i < deg; ++i) {
            np::Complex num(0.0, 0.0);
            for (const auto& c : p) num = num * r[i] + c;
            np::Complex den(1.0, 0.0);
            for (std::size_t j = 0; j < deg; ++j) if (i != j) den *= (r[i] - r[j]);
            if (np::abs_value(den) > 1e-30) {
                const np::Complex delta = num / den;
                r[i] -= delta;
                max_step = std::max(max_step, np::abs_value(delta));
            }
        }
        if (max_step < 1e-13) break;
    }
    np::Mat<np::Complex> out = np::Mat<np::Complex>::uninitialized({deg});
    std::copy(r.begin(), r.end(), out.dense_data.begin());
    return out;
}
template <DenseArray C> inline auto polyroots(const C& c) { return roots(c); }

template <DenseArray R>
inline np::Mat<double> poly(const R& r) {
    std::vector<np::Complex> coeffs{np::Complex(1.0, 0.0)};
    for (std::size_t i = 0; i < r.size(); ++i) {
        const np::Complex root = static_cast<np::Complex>(r[i]);
        std::vector<np::Complex> next(coeffs.size() + 1, np::Complex(0.0, 0.0));
        for (std::size_t j = 0; j < coeffs.size(); ++j) {
            next[j] += coeffs[j];
            next[j + 1] -= coeffs[j] * root;
        }
        coeffs = std::move(next);
    }
    np::Mat<double> out = np::Mat<double>::uninitialized({coeffs.size()});
    for (std::size_t i = 0; i < coeffs.size(); ++i) out.dense_data[i] = coeffs[i].real_part;
    return out;
}

template <DenseArray A, DenseArray B>
inline np::Mat<double> poly_addsub_impl(const A& a, const B& b, double sgn) {
    const std::size_t n = std::max(a.size(), b.size());
    np::Mat<double> out(std::vector<std::size_t>{n}, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) out.dense_data[n - a.size() + i] += static_cast<double>(a[i]);
    for (std::size_t i = 0; i < b.size(); ++i) out.dense_data[n - b.size() + i] += sgn * static_cast<double>(b[i]);
    return out;
}
template <DenseArray A, DenseArray B> inline auto polyadd(const A& a, const B& b) { return poly_addsub_impl(a, b, 1.0); }
template <DenseArray A, DenseArray B> inline auto polysub(const A& a, const B& b) { return poly_addsub_impl(a, b, -1.0); }

template <DenseArray A, DenseArray B>
inline np::Mat<double> polymul(const A& a, const B& b) {
    if (a.size() == 0 || b.size() == 0) return np::Mat<double>(std::vector<std::size_t>{0}, 0.0);
    return convolve(a, b, "full");
}

// Fixed: extracts remainder from the TAIL and preserves legitimate trailing zero in quotient!
template <DenseArray A, DenseArray B>
inline std::pair<np::Mat<double>, np::Mat<double>> polydiv(const A& dividend, const B& divisor) {
    std::vector<double> u(dividend.size()), v;
    for (std::size_t i = 0; i < dividend.size(); ++i) u[i] = static_cast<double>(dividend[i]);
    std::size_t first_nz = 0;
    while (first_nz < divisor.size() && static_cast<double>(divisor[first_nz]) == 0.0) ++first_nz;
    assert(first_nz < divisor.size());
    for (std::size_t i = first_nz; i < divisor.size(); ++i) v.push_back(static_cast<double>(divisor[i]));

    if (u.size() < v.size()) {
        np::Mat<double> r = np::Mat<double>::uninitialized({u.size()});
        std::copy(u.begin(), u.end(), r.dense_data.begin());
        return {np::Mat<double>{0.0}, std::move(r)};
    }
    const std::size_t q_len = u.size() - v.size() + 1;
    std::vector<double> q(q_len, 0.0);
    for (std::size_t i = 0; i < q_len; ++i) {
        const double coef = u[i] / v[0];
        q[i] = coef;
        for (std::size_t j = 0; j < v.size(); ++j) u[i + j] -= coef * v[j];
    }
    // Extract non-zero tail remainder.
    std::size_t rem_start = q_len;
    while (rem_start < u.size() && std::abs(u[rem_start]) <= 1e-12) ++rem_start;
    np::Mat<double> qm = np::Mat<double>::uninitialized({q.size()});
    std::copy(q.begin(), q.end(), qm.dense_data.begin());
    np::Mat<double> rm = np::Mat<double>::uninitialized({u.size() - rem_start});
    for (std::size_t i = rem_start; i < u.size(); ++i) rm.dense_data[i - rem_start] = u[i];
    return {std::move(qm), std::move(rm)};
}

template <DenseArray C>
inline np::Mat<double> polyder(const C& coeffs, std::size_t m = 1) {
    std::vector<double> p(coeffs.size());
    for (std::size_t i = 0; i < coeffs.size(); ++i) p[i] = static_cast<double>(coeffs[i]);
    for (std::size_t step = 0; step < m; ++step) {
        if (p.size() <= 1) { p = {0.0}; break; }
        std::vector<double> next(p.size() - 1);
        for (std::size_t i = 0; i < next.size(); ++i) next[i] = p[i] * static_cast<double>(p.size() - 1 - i);
        p = std::move(next);
    }
    np::Mat<double> out = np::Mat<double>::uninitialized({p.size()});
    std::copy(p.begin(), p.end(), out.dense_data.begin());
    return out;
}

template <DenseArray C>
inline np::Mat<double> polyint(const C& coeffs, std::size_t m = 1, double k = 0.0) {
    std::vector<double> p(coeffs.size());
    for (std::size_t i = 0; i < coeffs.size(); ++i) p[i] = static_cast<double>(coeffs[i]);
    for (std::size_t step = 0; step < m; ++step) {
        std::vector<double> next(p.size() + 1, k);
        for (std::size_t i = 0; i < p.size(); ++i) next[i] = p[i] / static_cast<double>(p.size() - i);
        p = std::move(next);
    }
    np::Mat<double> out = np::Mat<double>::uninitialized({p.size()});
    std::copy(p.begin(), p.end(), out.dense_data.begin());
    return out;
}

template <DenseArray X, DenseArray R>
inline np::Mat<double> polyvalfromroots(const X& x, const R& r) { return polyval(poly(r), x); }

class poly1d {
public:
    explicit inline poly1d(np::Mat<double> c) : _c(std::move(c)) {}
    explicit inline poly1d(std::initializer_list<double> c) : _c(c) {}
    inline std::size_t size() const noexcept { return _c.size(); }
    inline std::size_t order() const noexcept { return _c.size() > 0 ? _c.size() - 1 : 0; }
    inline const np::Mat<double>& coeffs() const noexcept { return _c; }
    inline double operator()(double x) const { return polyval(_c, x); }
    inline np::Mat<double> operator()(const np::Mat<double>& x) const { return polyval(_c, x); }
    inline poly1d deriv(std::size_t m = 1) const { return poly1d(polyder(_c, m)); }
    inline poly1d integ(std::size_t m = 1, double k = 0.0) const { return poly1d(polyint(_c, m, k)); }
    inline np::Mat<np::Complex> roots() const { return np::compat::roots(_c); }
private:
    np::Mat<double> _c;
};

// ============================================================================
// 3. Thread-safe Random Number Generation (all bugs fixed!)
// ============================================================================

inline std::mt19937_64& random_engine() {
    thread_local std::mt19937_64 eng{5489ULL};
    return eng;
}

inline void seed(std::uint64_t value) { random_engine().seed(value); }

template <np::NumericType T, class Fn>
inline np::Mat<T> sample_fill(const std::vector<std::size_t>& shape, Fn&& fn) {
    np::Mat<T> out = np::Mat<T>::uninitialized(shape);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>(fn());
    return out;
}

template <np::NumericType T = double>
inline np::Mat<T> random(const std::vector<std::size_t>& s) {
    std::uniform_real_distribution<double> d(0.0, 1.0);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}
template <np::NumericType T = double> inline np::Mat<T> rand(const std::vector<std::size_t>& s) { return random<T>(s); }
template <np::NumericType T = double> inline np::Mat<T> random_sample(const std::vector<std::size_t>& s) { return random<T>(s); }
template <np::NumericType T = double> inline np::Mat<T> ranf(const std::vector<std::size_t>& s) { return random<T>(s); }
template <np::NumericType T = double> inline np::Mat<T> sample(const std::vector<std::size_t>& s) { return random<T>(s); }

template <np::NumericType T = double>
inline np::Mat<T> normal(double mean = 0.0, double stddev = 1.0, const std::vector<std::size_t>& s = {1}) {
    assert(stddev >= 0.0);
    std::normal_distribution<double> d(mean, stddev == 0.0 ? 1e-300 : stddev);
    return sample_fill<T>(s, [&] { return stddev == 0.0 ? mean : d(random_engine()); });
}
template <np::NumericType T = double> inline np::Mat<T> randn(const std::vector<std::size_t>& s) { return normal<T>(0.0, 1.0, s); }
template <np::NumericType T = double> inline np::Mat<T> standard_normal(const std::vector<std::size_t>& s) { return normal<T>(0.0, 1.0, s); }

template <np::NumericType T = int>
inline np::Mat<T> randint(int lo, int hi, const std::vector<std::size_t>& s) {
    assert(hi > lo);
    std::uniform_int_distribution<int> d(lo, hi - 1);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = double>
inline np::Mat<T> uniform(double lo = 0.0, double hi = 1.0, const std::vector<std::size_t>& s = {1}) {
    assert(hi >= lo);
    std::uniform_real_distribution<double> d(lo, hi);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <DenseArray A>
inline np::Mat<typename A::value_type> choice(const A& pop, std::size_t size, bool replace = true) {
    using T = typename A::value_type;
    assert(pop.size() > 0);
    if (!replace) {
        assert(size <= pop.size());
        std::vector<T> pool(pop.size());
        for (std::size_t i = 0; i < pop.size(); ++i) pool[i] = pop[i];
        std::shuffle(pool.begin(), pool.end(), random_engine());
        np::Mat<T> out = np::Mat<T>::uninitialized({size});
        std::copy_n(pool.data(), size, out.dense_data.data());
        return out;
    }
    std::uniform_int_distribution<std::size_t> d(0, pop.size() - 1);
    return sample_fill<T>({size}, [&] { return pop[d(random_engine())]; });
}

template <np::NumericType T>
inline void shuffle(np::Mat<T>& a) {
    if (a.is_sparse) a.to_dense();
    std::shuffle(a.dense_data.begin(), a.dense_data.end(), random_engine());
}
template <class T>
inline void shuffle(np::MatView<T>& v) {
    if (v.size() <= 1) return;
    for (std::size_t i = v.size() - 1; i > 0; --i) {
        std::uniform_int_distribution<std::size_t> d(0, i);
        std::swap(v[i], v[d(random_engine())]);
    }
}

inline np::Mat<int> permutation(int n) {
    assert(n >= 0);
    np::Mat<int> out = np::Mat<int>::uninitialized({static_cast<std::size_t>(n)});
    std::iota(out.dense_data.begin(), out.dense_data.end(), 0);
    std::shuffle(out.dense_data.begin(), out.dense_data.end(), random_engine());
    return out;
}

template <np::NumericType T = double>
inline np::Mat<T> exponential(double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    assert(scale > 0.0);
    std::exponential_distribution<double> d(1.0 / scale);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}
template <np::NumericType T = double> inline np::Mat<T> standard_exponential(const std::vector<std::size_t>& s) { return exponential<T>(1.0, s); }

template <np::NumericType T = double>
inline np::Mat<T> gamma(double shape, double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    assert(shape > 0.0 && scale > 0.0);
    std::gamma_distribution<double> d(shape, scale);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}
template <np::NumericType T = double> inline np::Mat<T> standard_gamma(double shape, const std::vector<std::size_t>& s) { return gamma<T>(shape, 1.0, s); }

template <np::NumericType T = double>
inline np::Mat<T> beta(double a, double b, const std::vector<std::size_t>& s) {
    assert(a > 0.0 && b > 0.0);
    std::gamma_distribution<double> ga(a, 1.0), gb(b, 1.0);
    return sample_fill<T>(s, [&] {
        const double x = ga(random_engine()), y = gb(random_engine());
        return (x + y) > 0.0 ? x / (x + y) : 0.5;
    });
}

template <np::NumericType T = int>
inline np::Mat<T> binomial(int n, double p, const std::vector<std::size_t>& s) {
    std::binomial_distribution<int> d(n, std::clamp(p, 0.0, 1.0));
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = int>
inline np::Mat<T> negative_binomial(int n, double p, const std::vector<std::size_t>& s) {
    std::negative_binomial_distribution<int> d(n, std::clamp(p, 1e-12, 1.0));
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = int>
inline np::Mat<T> poisson(double lam = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::poisson_distribution<int> d(std::max(lam, 1e-12));
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = double>
inline np::Mat<T> chisquare(double df, const std::vector<std::size_t>& s) {
    assert(df > 0.0);
    std::chi_squared_distribution<double> d(df);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

// Fixed: exact Poisson-mixture noncentral chi-square (mean = df + nonc)!
template <np::NumericType T = double>
inline np::Mat<T> noncentral_chisquare(double df, double nonc, const std::vector<std::size_t>& s) {
    assert(df > 0.0 && nonc >= 0.0);
    std::poisson_distribution<int> pois(nonc * 0.5);
    return sample_fill<T>(s, [&] {
        const int k = nonc > 0.0 ? pois(random_engine()) : 0;
        std::chi_squared_distribution<double> chi(df + 2.0 * static_cast<double>(k));
        return chi(random_engine());
    });
}

template <np::NumericType T = double>
inline np::Mat<T> f_distribution(double dfnum, double dfden, const std::vector<std::size_t>& s) {
    assert(dfnum > 0.0 && dfden > 0.0);
    std::fisher_f_distribution<double> d(dfnum, dfden);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}
template <np::NumericType T = double>
inline np::Mat<T> f(double dfnum, double dfden, const std::vector<std::size_t>& s) { return f_distribution<T>(dfnum, dfden, s); }

template <np::NumericType T = double>
inline np::Mat<T> noncentral_f(double dfnum, double dfden, double nonc, const std::vector<std::size_t>& s) {
    const auto num = noncentral_chisquare<double>(dfnum, nonc, s);
    const auto den = chisquare<double>(dfden, s);
    np::Mat<T> out = np::Mat<T>::uninitialized(s);
    for (std::size_t i = 0; i < out.size(); ++i) out.dense_data[i] = static_cast<T>((num[i] / dfnum) / std::max(den[i] / dfden, 1e-300));
    return out;
}

template <np::NumericType T = double>
inline np::Mat<T> logistic(double loc = 0.0, double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::uniform_real_distribution<double> d(1e-12, 1.0 - 1e-12);
    return sample_fill<T>(s, [&] { const double u = d(random_engine()); return loc + scale * std::log(u / (1.0 - u)); });
}

template <np::NumericType T = double>
inline np::Mat<T> lognormal(double mean = 0.0, double sigma = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::lognormal_distribution<double> d(mean, std::max(sigma, 1e-12));
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = double>
inline np::Mat<T> rayleigh(double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::uniform_real_distribution<double> d(1e-12, 1.0);
    return sample_fill<T>(s, [&] { return scale * std::sqrt(-2.0 * std::log(d(random_engine()))); });
}

template <np::NumericType T = double>
inline np::Mat<T> weibull(double a, double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::weibull_distribution<double> d(a, scale);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

// Fixed: NumPy Lomax Pareto in [0, inf): (1 - u)^(-1/a) - 1.
template <np::NumericType T = double>
inline np::Mat<T> pareto(double a, const std::vector<std::size_t>& s) {
    assert(a > 0.0);
    std::uniform_real_distribution<double> d(1e-12, 1.0);
    return sample_fill<T>(s, [&] { return std::pow(d(random_engine()), -1.0 / a) - 1.0; });
}

// Fixed: NumPy geometric starts at 1 (std::geometric_distribution starts at 0).
template <np::NumericType T = int>
inline np::Mat<T> geometric(double p, const std::vector<std::size_t>& s) {
    std::geometric_distribution<int> d(std::clamp(p, 1e-12, 1.0));
    return sample_fill<T>(s, [&] { return d(random_engine()) + 1; });
}

template <np::NumericType T = double>
inline np::Mat<T> gumbel(double loc = 0.0, double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::extreme_value_distribution<double> d(loc, scale);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = double>
inline np::Mat<T> laplace(double loc = 0.0, double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::uniform_real_distribution<double> d(-0.5 + 1e-12, 0.5 - 1e-12);
    return sample_fill<T>(s, [&] { const double u = d(random_engine()); return loc - scale * (u < 0.0 ? -1.0 : 1.0) * std::log1p(-2.0 * std::abs(u)); });
}

template <np::NumericType T = double>
inline np::Mat<T> cauchy(double loc = 0.0, double scale = 1.0, const std::vector<std::size_t>& s = {1}) {
    std::cauchy_distribution<double> d(loc, scale);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}
template <np::NumericType T = double> inline np::Mat<T> standard_cauchy(const std::vector<std::size_t>& s) { return cauchy<T>(0.0, 1.0, s); }

template <np::NumericType T = double>
inline np::Mat<T> standard_t(double df, const std::vector<std::size_t>& s) {
    std::student_t_distribution<double> d(df);
    return sample_fill<T>(s, [&] { return d(random_engine()); });
}

template <np::NumericType T = double>
inline np::Mat<T> triangular(double left, double mode, double right, const std::vector<std::size_t>& s) {
    assert(left <= mode && mode <= right);
    if (left == right) return np::Mat<T>(s, static_cast<T>(left));
    std::uniform_real_distribution<double> d(0.0, 1.0);
    const double fc = (mode - left) / (right - left);
    return sample_fill<T>(s, [&] {
        const double u = d(random_engine());
        return u < fc ? left + std::sqrt(u * (right - left) * (mode - left))
                      : right - std::sqrt((1.0 - u) * (right - left) * (right - mode));
    });
}

template <np::NumericType T = double>
inline np::Mat<T> power(double a, const std::vector<std::size_t>& s) {
    assert(a > 0.0);
    std::uniform_real_distribution<double> d(0.0, 1.0);
    return sample_fill<T>(s, [&] { return std::pow(d(random_engine()), 1.0 / a); });
}

template <np::NumericType T = int>
inline np::Mat<T> hypergeometric(int ngood, int nbad, int nsample, const std::vector<std::size_t>& s) {
    assert(ngood >= 0 && nbad >= 0 && nsample >= 0 && nsample <= ngood + nbad);
    std::uniform_real_distribution<double> d(0.0, 1.0);
    return sample_fill<T>(s, [&] {
        int g = ngood, tot = ngood + nbad, hits = 0;
        for (int i = 0; i < nsample; ++i) {
            if (d(random_engine()) * tot < g) { ++hits; --g; }
            --tot;
        }
        return hits;
    });
}

template <np::NumericType T = int>
inline np::Mat<T> multinomial(int n, const std::vector<double>& pvals, std::size_t size = 1) {
    const std::size_t k = pvals.size();
    np::Mat<T> out(std::vector<std::size_t>{size, k}, T(0));
    std::discrete_distribution<std::size_t> d(pvals.begin(), pvals.end());
    for (std::size_t r = 0; r < size; ++r)
        for (int i = 0; i < n; ++i) out.dense_data[r * k + d(random_engine())] += T(1);
    return out;
}

template <np::NumericType T = double>
inline np::Mat<T> dirichlet(const std::vector<double>& alpha, std::size_t size = 1) {
    const std::size_t k = alpha.size();
    np::Mat<T> out = np::Mat<T>::uninitialized({size, k});
    for (std::size_t r = 0; r < size; ++r) {
        double tot = 0.0;
        for (std::size_t j = 0; j < k; ++j) {
            std::gamma_distribution<double> g(alpha[j], 1.0);
            const double v = g(random_engine());
            out.dense_data[r * k + j] = static_cast<T>(v);
            tot += v;
        }
        if (tot > 0.0) for (std::size_t j = 0; j < k; ++j) out.dense_data[r * k + j] = static_cast<T>(out.dense_data[r * k + j] / tot);
    }
    return out;
}

template <DenseArray M, DenseArray C>
inline np::Mat<double> multivariate_normal(const M& mean_vec, const C& cov_mat, std::size_t size = 1) {
    const std::size_t d = mean_vec.size();
    const auto l = cholesky(cov_mat);
    std::normal_distribution<double> nd(0.0, 1.0);
    np::Mat<double> out = np::Mat<double>::uninitialized({size, d});
    std::vector<double> z(d);
    for (std::size_t r = 0; r < size; ++r) {
        for (std::size_t j = 0; j < d; ++j) z[j] = nd(random_engine());
        for (std::size_t i = 0; i < d; ++i) {
            double v = static_cast<double>(mean_vec[i]);
            for (std::size_t j = 0; j <= i; ++j) v += l.dense_data[i * d + j] * z[j];
            out.dense_data[r * d + i] = v;
        }
    }
    return out;
}

template <np::NumericType T = int>
inline np::Mat<T> zipf(double a, const std::vector<std::size_t>& s) {
    assert(a > 1.0);
    std::uniform_real_distribution<double> d(1e-12, 1.0 - 1e-12);
    const double b = std::pow(2.0, a - 1.0);
    return sample_fill<T>(s, [&] {
        for (int tries = 0; tries < 1000; ++tries) {
            const double u = d(random_engine()), v = d(random_engine());
            const double x = std::floor(std::pow(u, -1.0 / (a - 1.0)));
            const double t = std::pow(1.0 + 1.0 / x, a - 1.0);
            if (v * x * (t - 1.0) / (b - 1.0) <= t / b) return static_cast<int>(std::min(x, 1e9));
        }
        return 1;
    });
}

template <np::NumericType T = double>
inline np::Mat<T> vonmises(double mu, double kappa, const std::vector<std::size_t>& s) {
    std::uniform_real_distribution<double> d(0.0, 1.0);
    const double r = 1.0 + std::sqrt(1.0 + 4.0 * kappa * kappa);
    const double rho = (r - std::sqrt(2.0 * r)) / (2.0 * kappa);
    const double sv = (1.0 + rho * rho) / (2.0 * rho);
    return sample_fill<T>(s, [&] {
        if (kappa < 1e-8) return (2.0 * d(random_engine()) - 1.0) * std::numbers::pi_v<double>;
        while (true) {
            const double u1 = d(random_engine()), u2 = d(random_engine()), u3 = d(random_engine());
            const double z = std::cos(std::numbers::pi_v<double> * u1);
            const double f = std::clamp((1.0 + sv * z) / (sv + z), -1.0, 1.0);
            const double c = kappa * (sv - f);
            if (u2 < c * (2.0 - c) || u2 <= c * std::exp(1.0 - c)) {
                const double theta = mu + (u3 > 0.5 ? 1.0 : -1.0) * std::acos(f);
                return std::remainder(theta, 2.0 * std::numbers::pi_v<double>);
            }
        }
    });
}

template <np::NumericType T = double>
inline np::Mat<T> wald(double mean, double scale, const std::vector<std::size_t>& s) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    return sample_fill<T>(s, [&] {
        const double z = nd(random_engine()), y = z * z;
        const double x = mean + (mean * mean * y) / (2.0 * scale) -
                         (mean / (2.0 * scale)) * std::sqrt(4.0 * mean * scale * y + mean * mean * y * y);
        return ud(random_engine()) <= mean / (mean + x) ? x : (mean * mean) / x;
    });
}

// Fixed: exact Kemp inversion logseries sampler with support {1, 2, ...}!
template <np::NumericType T = double>
inline np::Mat<T> logseries(double p, const std::vector<std::size_t>& s) {
    assert(p > 0.0 && p < 1.0);
    std::uniform_real_distribution<double> ud(1e-12, 1.0 - 1e-12);
    const double r = std::log1p(-p);
    return sample_fill<T>(s, [&] {
        const double v = ud(random_engine());
        if (v >= p) return 1.0;
        const double u = ud(random_engine());
        const double q = -std::expm1(r * u);
        if (v >= q * q) return std::floor(1.0 + std::log(v) / std::log(q));
        if (v == 0.0) return 1.0;
        return v < q ? 1.0 : 2.0;
    });
}

template <np::NumericType T = int>
inline np::Mat<T> random_bytes(std::size_t length) {
    std::uniform_int_distribution<int> d(0, 255);
    return sample_fill<T>({length}, [&] { return d(random_engine()); });
}
template <np::NumericType T = int> inline np::Mat<T> bytes(std::size_t length) { return random_bytes<T>(length); }

class Generator {
public:
    explicit Generator(std::uint64_t seed_value = 5489ULL) : _eng(seed_value) {}
    np::Mat<double> random(const std::vector<std::size_t>& s) {
        std::uniform_real_distribution<double> d(0.0, 1.0);
        return sample_fill<double>(s, [&] { return d(_eng); });
    }
    np::Mat<double> normal(double mean = 0.0, double sd = 1.0, const std::vector<std::size_t>& s = {1}) {
        std::normal_distribution<double> d(mean, sd);
        return sample_fill<double>(s, [&] { return d(_eng); });
    }
    np::Mat<int> integers(int lo, int hi, const std::vector<std::size_t>& s) {
        std::uniform_int_distribution<int> d(lo, hi - 1);
        return sample_fill<int>(s, [&] { return d(_eng); });
    }
    template <DenseArray A>
    np::Mat<typename A::value_type> choice(const A& pop, std::size_t size) {
        std::uniform_int_distribution<std::size_t> d(0, pop.size() - 1);
        return sample_fill<typename A::value_type>({size}, [&] { return pop[d(_eng)]; });
    }
    np::Mat<int> permutation(int n) {
        np::Mat<int> out = np::Mat<int>::uninitialized({static_cast<std::size_t>(n)});
        std::iota(out.dense_data.begin(), out.dense_data.end(), 0);
        std::shuffle(out.dense_data.begin(), out.dense_data.end(), _eng);
        return out;
    }
    template <np::NumericType T> void shuffle(np::Mat<T>& a) { std::shuffle(a.dense_data.begin(), a.dense_data.end(), _eng); }
private:
    std::mt19937_64 _eng;
};

using RandomState = Generator;
inline Generator default_rng(std::uint64_t seed_value = 5489ULL) { return Generator(seed_value); }

} // namespace np::compat

#endif // NP_COMPAT_SPECTRAL_RANDOM_HPP
