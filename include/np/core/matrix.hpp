#pragma once
#ifndef NP_MATRIX_HPP
#define NP_MATRIX_HPP

#include <np/core/execution.hpp>

namespace np {

// ============================================================================
// 1. Config, hardware info, types & math helpers
// ============================================================================

inline constexpr bool enable_par_execution = true;
inline constexpr std::size_t par_threshold = 10000;
inline constexpr std::size_t matmul_par_threshold = 128;
inline constexpr std::size_t strassen_threshold = 2048;
inline constexpr std::size_t strassen_leaf_threshold = 1024;
inline constexpr double sparse_threshold = 1e-9;
inline constexpr double overflow_threshold = 1e15;

inline std::atomic<std::pmr::memory_resource*>& matrix_memory_resource_slot() noexcept {
    static std::atomic<std::pmr::memory_resource*> resource{std::pmr::get_default_resource()};
    return resource;
}

inline std::pmr::memory_resource* matrix_memory_resource() noexcept {
    return matrix_memory_resource_slot().load(std::memory_order_acquire);
}

export inline std::size_t worker_count() noexcept {
    return execution::hardware_threads();
}

export inline const std::size_t bandwidth_threads = [] {
    const std::size_t hw = worker_count();
    return std::clamp(hw / 2, std::min<std::size_t>(6, hw), std::min<std::size_t>(12, hw));
}();

export inline const std::size_t reduction_threads = [] {
    const std::size_t hw = worker_count();
    return std::clamp((hw * 3) / 4, std::min<std::size_t>(10, hw), hw);
}();

export inline const std::size_t dot_threads = [] {
    const std::size_t hw = worker_count();
    return std::clamp((hw * 3) / 4, std::min<std::size_t>(8, hw), hw);
}();

export inline const std::size_t matmul_threads = [] {
    const std::size_t hw = worker_count();
    return std::clamp((hw * 3) / 4, std::min<std::size_t>(8, hw), hw);
}();

export struct HardwareInfo {
    std::size_t logical_cores = worker_count();
    std::size_t l1d_bytes = 48 * 1024;
    std::size_t l2_bytes = 2 * 1024 * 1024;
    std::size_t l3_bytes = 24 * 1024 * 1024;
};

export struct MatmulTuning {
    std::size_t block_m = 96;
    std::size_t block_n = 256;
    std::size_t block_k = 256;
    std::size_t threads = matmul_threads;
};

export struct TransposeTuning {
    std::size_t threads = bandwidth_threads;
};

export struct DotTuning {
    std::size_t threads = dot_threads;
    std::size_t min_chunk = 1 << 18;
};

export enum class PrecisionMode { FLOAT, DOUBLE, LONG_DOUBLE };

export struct Complex {
    double real_part = 0.0;
    double imag_part = 0.0;

    constexpr Complex() = default;
    constexpr Complex(double r, double i = 0.0) : real_part(r), imag_part(i) {}
    template <class U>
        requires std::is_arithmetic_v<U>
    constexpr Complex(U r) : real_part(static_cast<double>(r)), imag_part(0.0) {}

    constexpr double real() const noexcept { return real_part; }
    constexpr double imag() const noexcept { return imag_part; }
    explicit constexpr operator bool() const noexcept { return real_part != 0.0 || imag_part != 0.0; }

    constexpr Complex& operator+=(const Complex& rhs) noexcept { real_part += rhs.real_part; imag_part += rhs.imag_part; return *this; }
    constexpr Complex& operator-=(const Complex& rhs) noexcept { real_part -= rhs.real_part; imag_part -= rhs.imag_part; return *this; }
    constexpr Complex& operator*=(const Complex& rhs) noexcept {
        const double nr = real_part * rhs.real_part - imag_part * rhs.imag_part;
        const double ni = real_part * rhs.imag_part + imag_part * rhs.real_part;
        real_part = nr; imag_part = ni;
        return *this;
    }
    // Smith's algorithm: overflow/underflow-safe complex division.
    constexpr Complex& operator/=(const Complex& rhs) noexcept {
        const double a = real_part, b = imag_part, c = rhs.real_part, d = rhs.imag_part;
        const double ac = c < 0.0 ? -c : c;
        const double ad = d < 0.0 ? -d : d;
        if (ac >= ad) {
            const double r = d / c;
            const double denom = c + d * r;
            real_part = (a + b * r) / denom;
            imag_part = (b - a * r) / denom;
        } else {
            const double r = c / d;
            const double denom = d + c * r;
            real_part = (a * r + b) / denom;
            imag_part = (b * r - a) / denom;
        }
        return *this;
    }

    constexpr Complex operator+() const noexcept { return *this; }
    constexpr Complex operator-() const noexcept { return Complex(-real_part, -imag_part); }
    friend constexpr bool operator==(const Complex&, const Complex&) = default;
    friend constexpr auto operator<=>(const Complex&, const Complex&) = default;
};

export constexpr Complex operator+(Complex l, const Complex& r) noexcept { return l += r; }
export constexpr Complex operator-(Complex l, const Complex& r) noexcept { return l -= r; }
export constexpr Complex operator*(Complex l, const Complex& r) noexcept { return l *= r; }
export constexpr Complex operator/(Complex l, const Complex& r) noexcept { return l /= r; }

export template <class T>
concept NumericType = std::is_arithmetic_v<T> || std::is_same_v<T, Complex>;

export template <class T>
inline double abs_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return std::hypot(v.real_part, v.imag_part);
    else return std::abs(static_cast<double>(v));
}

export template <class T>
inline T conj_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return Complex(v.real_part, -v.imag_part);
    else return v;
}

export template <class T>
inline double real_component(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return v.real_part;
    else return static_cast<double>(v);
}

export template <class T>
inline T exp_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) {
        const double s = std::exp(v.real_part);
        return Complex(s * std::cos(v.imag_part), s * std::sin(v.imag_part));
    } else return static_cast<T>(std::exp(static_cast<double>(v)));
}

export template <class T>
inline T log_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return Complex(std::log(abs_value(v)), std::atan2(v.imag_part, v.real_part));
    else return static_cast<T>(std::log(static_cast<double>(v)));
}

export template <class T>
inline T sqrt_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) {
        const double m = std::sqrt(abs_value(v));
        const double a = std::atan2(v.imag_part, v.real_part) * 0.5;
        return Complex(m * std::cos(a), m * std::sin(a));
    } else return static_cast<T>(std::sqrt(static_cast<double>(v)));
}

export template <class T>
inline T sin_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>)
        return Complex(std::sin(v.real_part) * std::cosh(v.imag_part), std::cos(v.real_part) * std::sinh(v.imag_part));
    else return static_cast<T>(std::sin(static_cast<double>(v)));
}

export template <class T>
inline T cos_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>)
        return Complex(std::cos(v.real_part) * std::cosh(v.imag_part), -std::sin(v.real_part) * std::sinh(v.imag_part));
    else return static_cast<T>(std::cos(static_cast<double>(v)));
}

export template <class T>
inline T tan_value(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return sin_value(v) / cos_value(v);
    else return static_cast<T>(std::tan(static_cast<double>(v)));
}

export template <class T>
inline T pow_value(const T& v, const T& e) {
    if constexpr (std::is_same_v<T, Complex>) {
        if (v.real_part == 0.0 && v.imag_part == 0.0) {
            return (e.real_part == 0.0 && e.imag_part == 0.0) ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
        }
        return exp_value(e * log_value(v));
    } else return static_cast<T>(std::pow(static_cast<double>(v), static_cast<double>(e)));
}

export template <NumericType T>
inline bool _isnan(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return std::isnan(v.real_part) || std::isnan(v.imag_part);
    else if constexpr (std::is_floating_point_v<T>) return std::isnan(v);
    else return false;
}

export template <NumericType T>
inline bool _isinf(const T& v) {
    if constexpr (std::is_same_v<T, Complex>) return std::isinf(v.real_part) || std::isinf(v.imag_part);
    else if constexpr (std::is_floating_point_v<T>) return std::isinf(v);
    else return false;
}

export template <NumericType T>
inline bool is_overflow(const T& v) {
    return abs_value(v) > overflow_threshold;
}

// ============================================================================
// 2. Parallel primitives backed by C++26 np::execution::global_cpu_pool()
// ============================================================================

export template <class Fn>
inline void parallel_for_chunks(std::size_t total, std::size_t min_chunk, Fn&& fn,
    std::size_t max_threads = worker_count()) {
    if constexpr (!enable_par_execution) {
        fn(std::size_t{0}, total);
        return;
    }
    execution::global_cpu_pool().parallel_for_chunks(total, min_chunk, std::forward<Fn>(fn), max_threads);
}

export template <class T, class Fn>
inline T parallel_reduce_chunks(std::size_t total, std::size_t min_chunk, T init, Fn&& fn,
    std::size_t max_threads = worker_count()) {
    if constexpr (!enable_par_execution) {
        return init + fn(std::size_t{0}, total);
    }
    const std::size_t max_t = std::min(max_threads, worker_count());
    if (total <= min_chunk || max_t <= 1) {
        return init + fn(std::size_t{0}, total);
    }
    const std::size_t tasks = std::min(max_t, (total + min_chunk - 1) / min_chunk);
    if (tasks <= 1) {
        return init + fn(std::size_t{0}, total);
    }
    const std::size_t chunk = (total + tasks - 1) / tasks;
    std::vector<T> partials(tasks, T(0));
    execution::global_cpu_pool().parallel_for_chunks(tasks, 1, [&](std::size_t tb, std::size_t te) {
        for (std::size_t t = tb; t < te; ++t) {
            const std::size_t b = t * chunk;
            if (b < total) partials[t] = fn(b, std::min(b + chunk, total));
        }
    }, tasks);
    T result = init;
    for (const auto& p : partials) result += p;
    return result;
}

// ============================================================================
// 3. Shape, stride, broadcast & indexing helpers
// ============================================================================

inline std::size_t shape_product(const std::vector<std::size_t>& s) noexcept {
    if (s.empty()) return 0;
    std::size_t n = 1;
    for (std::size_t d : s) n *= d;
    return n;
}

export inline std::vector<std::size_t> compute_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

export inline std::vector<std::size_t> broadcast_shape(const std::vector<std::size_t>& lhs,
    const std::vector<std::size_t>& rhs) {
    const std::size_t dims = std::max(lhs.size(), rhs.size());
    std::vector<std::size_t> out(dims, 1);
    for (std::size_t i = 0; i < dims; ++i) {
        const std::size_t ld = i < dims - lhs.size() ? 1 : lhs[i - (dims - lhs.size())];
        const std::size_t rd = i < dims - rhs.size() ? 1 : rhs[i - (dims - rhs.size())];
        assert(ld == rd || ld == 1 || rd == 1);
        out[i] = (ld == 0 || rd == 0) ? 0 : std::max(ld, rd);
    }
    return out;
}

export inline std::size_t broadcast_offset(std::size_t flat_index,
    const std::vector<std::size_t>& out_shape,
    const std::vector<std::size_t>& out_strides,
    const std::vector<std::size_t>& op_shape,
    const std::vector<std::size_t>& op_strides) {
    if (op_shape == out_shape) return flat_index;
    const std::size_t dims = out_shape.size();
    const std::size_t odims = op_shape.size();
    std::size_t offset = 0;
    for (std::size_t d = 0; d < dims; ++d) {
        if (out_shape[d] == 0 || out_strides[d] == 0) return 0;
        const std::size_t coord = (flat_index / out_strides[d]) % out_shape[d];
        if (d < dims - odims) continue;
        const std::size_t od = d - (dims - odims);
        if (op_shape[od] != 1) offset += coord * op_strides[od];
    }
    return offset;
}

export inline std::vector<std::size_t> unravel_index(std::size_t flat_index, const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> coords(shape.size(), 0);
    std::size_t rem = flat_index;
    for (std::size_t d = shape.size(); d-- > 0;) {
        if (shape[d] == 0) return coords;
        coords[d] = rem % shape[d];
        rem /= shape[d];
    }
    return coords;
}

export inline std::size_t ravel_index(const std::vector<std::size_t>& coords, const std::vector<std::size_t>& shape) {
    std::size_t flat = 0, stride = 1;
    for (std::size_t d = shape.size(); d-- > 0;) {
        flat += coords[d] * stride;
        stride *= shape[d];
    }
    return flat;
}

struct new_axis_t {};
struct ellipsis_t {};
export inline constexpr new_axis_t new_axis{};
export inline constexpr new_axis_t none{};
export inline constexpr ellipsis_t ellipsis{};

export struct Slice {
    std::optional<long long> start;
    std::optional<long long> stop;
    long long step = 1;

    static Slice all() { return Slice{}; }
    static Slice from(long long s, std::optional<long long> e = std::nullopt, long long st = 1) {
        return Slice{s, e, st};
    }
};

export struct IndexSpec {
    using storage_type = std::variant<Slice, long long, new_axis_t, ellipsis_t>;
    storage_type value;

    IndexSpec(Slice s) : value(s) {}
    IndexSpec(long long i) : value(i) {}
    IndexSpec(int i) : value(static_cast<long long>(i)) {}
    IndexSpec(new_axis_t a) : value(a) {}
    IndexSpec(ellipsis_t e) : value(e) {}
};

struct NormalizedSlice { long long start = 0, step = 1; std::size_t count = 0; };

inline NormalizedSlice normalize_slice(const Slice& spec, std::size_t dim) {
    assert(spec.step != 0);
    const long long n = static_cast<long long>(dim);
    const long long step = spec.step;
    long long start = spec.start.value_or(step > 0 ? 0 : n - 1);
    long long stop = spec.stop.value_or(step > 0 ? n : -1);
    if (start < 0) start += n;
    if (stop < 0 && spec.stop.has_value()) stop += n;
    std::size_t count = 0;
    if (step > 0) {
        start = std::clamp(start, 0LL, n);
        stop = std::clamp(stop, 0LL, n);
        count = stop <= start ? 0 : static_cast<std::size_t>((stop - start + step - 1) / step);
    } else {
        start = std::clamp(start, -1LL, n - 1);
        stop = std::clamp(stop, -1LL, n - 1);
        count = start <= stop ? 0 : static_cast<std::size_t>((start - stop - step - 1) / (-step));
    }
    return {start, step, count};
}

// ============================================================================
// 4. SIMD-aligned NoInitAllocator & thread-safe RNG
// ============================================================================

export template <class T>
struct NoInitAllocator {
    using value_type = T;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;
    static constexpr std::size_t simd_align = std::max<std::size_t>(alignof(T), 64);

    std::pmr::memory_resource* resource = matrix_memory_resource();

    NoInitAllocator() noexcept = default;
    explicit NoInitAllocator(std::pmr::memory_resource* r) noexcept
        : resource(r == nullptr ? std::pmr::get_default_resource() : r) {}
    template <class U>
    NoInitAllocator(const NoInitAllocator<U>& o) noexcept : resource(o.resource) {}
    template <class U>
    struct rebind { using other = NoInitAllocator<U>; };

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(resource->allocate(n * sizeof(T), simd_align));
    }
    void deallocate(T* ptr, std::size_t n) noexcept {
        resource->deallocate(ptr, n * sizeof(T), simd_align);
    }
    template <class U, class... Args>
    void construct(U* ptr, Args&&... args) {
        if constexpr (sizeof...(Args) == 0) ::new (static_cast<void*>(ptr)) U;
        else ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
    }
    template <class U>
    void destroy(U* ptr) { ptr->~U(); }

    template <class U>
    bool operator==(const NoInitAllocator<U>& o) const noexcept { return resource->is_equal(*o.resource); }
};

export struct RNG {
    std::mt19937 gen{std::random_device{}()};

    template <NumericType T>
    T rand() {
        std::uniform_real_distribution<double> d(0.0, 1.0);
        if constexpr (std::is_same_v<T, Complex>) return Complex(d(gen), d(gen));
        else return static_cast<T>(d(gen));
    }
    template <NumericType T>
    T randn() {
        std::normal_distribution<double> d(0.0, 1.0);
        if constexpr (std::is_same_v<T, Complex>) return Complex(d(gen), d(gen));
        else return static_cast<T>(d(gen));
    }
    template <NumericType T>
    T randint(T lo, T hi) {
        const long long a = static_cast<long long>(real_component(lo));
        const long long b = static_cast<long long>(real_component(hi));
        assert(b > a);
        const long long v = std::uniform_int_distribution<long long>(a, b - 1)(gen);
        if constexpr (std::is_same_v<T, Complex>) return Complex(static_cast<double>(v), 0.0);
        else return static_cast<T>(v);
    }
    static RNG& global() {
        thread_local RNG tls_gen;
        return tls_gen;
    }
};

// ============================================================================
// 5. SimdTraits (AVX-512 / AVX2+FMA / SSE2 / NEON / scalar) — register-only reductions
// ============================================================================

export template <NumericType T>
struct SimdTraits {
    using vec_t = T;
    static constexpr std::size_t vec_size = 1;
    static vec_t loadu(const T* p) { return *p; }
    static void storeu(T* p, vec_t v) { *p = v; }
    static vec_t add(vec_t a, vec_t b) { return a + b; }
    static vec_t sub(vec_t a, vec_t b) { return a - b; }
    static vec_t mul(vec_t a, vec_t b) { return a * b; }
    static vec_t div(vec_t a, vec_t b) { return a / b; }
    static vec_t set1(T v) { return v; }
    static vec_t zero() { return T(0); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) { return a * b + c; }
    static T first(vec_t v) { return v; }
    static T reduce_add(vec_t v) { return v; }
};

#if defined(__AVX512F__)
template <> struct SimdTraits<float> {
    using vec_t = __m512; static constexpr std::size_t vec_size = 16;
    static vec_t loadu(const float* p) { return _mm512_loadu_ps(p); }
    static void storeu(float* p, vec_t v) { _mm512_storeu_ps(p, v); }
    static vec_t add(vec_t a, vec_t b) { return _mm512_add_ps(a, b); }
    static vec_t sub(vec_t a, vec_t b) { return _mm512_sub_ps(a, b); }
    static vec_t mul(vec_t a, vec_t b) { return _mm512_mul_ps(a, b); }
    static vec_t div(vec_t a, vec_t b) { return _mm512_div_ps(a, b); }
    static vec_t set1(float v) { return _mm512_set1_ps(v); }
    static vec_t zero() { return _mm512_setzero_ps(); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) { return _mm512_fmadd_ps(a, b, c); }
    static float first(vec_t v) { return _mm_cvtss_f32(_mm512_castps512_ps128(v)); }
    static float reduce_add(vec_t v) { return _mm512_reduce_add_ps(v); }
};
template <> struct SimdTraits<double> {
    using vec_t = __m512d; static constexpr std::size_t vec_size = 8;
    static vec_t loadu(const double* p) { return _mm512_loadu_pd(p); }
    static void storeu(double* p, vec_t v) { _mm512_storeu_pd(p, v); }
    static vec_t add(vec_t a, vec_t b) { return _mm512_add_pd(a, b); }
    static vec_t sub(vec_t a, vec_t b) { return _mm512_sub_pd(a, b); }
    static vec_t mul(vec_t a, vec_t b) { return _mm512_mul_pd(a, b); }
    static vec_t div(vec_t a, vec_t b) { return _mm512_div_pd(a, b); }
    static vec_t set1(double v) { return _mm512_set1_pd(v); }
    static vec_t zero() { return _mm512_setzero_pd(); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) { return _mm512_fmadd_pd(a, b, c); }
    static double first(vec_t v) { return _mm_cvtsd_f64(_mm512_castpd512_pd128(v)); }
    static double reduce_add(vec_t v) { return _mm512_reduce_add_pd(v); }
};
#elif defined(__AVX2__) || defined(__AVX__)
template <> struct SimdTraits<float> {
    using vec_t = __m256; static constexpr std::size_t vec_size = 8;
    static vec_t loadu(const float* p) { return _mm256_loadu_ps(p); }
    static void storeu(float* p, vec_t v) { _mm256_storeu_ps(p, v); }
    static vec_t add(vec_t a, vec_t b) { return _mm256_add_ps(a, b); }
    static vec_t sub(vec_t a, vec_t b) { return _mm256_sub_ps(a, b); }
    static vec_t mul(vec_t a, vec_t b) { return _mm256_mul_ps(a, b); }
    static vec_t div(vec_t a, vec_t b) { return _mm256_div_ps(a, b); }
    static vec_t set1(float v) { return _mm256_set1_ps(v); }
    static vec_t zero() { return _mm256_setzero_ps(); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) {
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
        return _mm256_fmadd_ps(a, b, c);
#else
        return _mm256_add_ps(c, _mm256_mul_ps(a, b));
#endif
    }
    static float first(vec_t v) { return _mm_cvtss_f32(_mm256_castps256_ps128(v)); }
    static float reduce_add(vec_t v) {
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 s = _mm_add_ps(lo, hi);
        const __m128 shuf = _mm_movehdup_ps(s);
        const __m128 sums = _mm_add_ps(s, shuf);
        return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
    }
};
template <> struct SimdTraits<double> {
    using vec_t = __m256d; static constexpr std::size_t vec_size = 4;
    static vec_t loadu(const double* p) { return _mm256_loadu_pd(p); }
    static void storeu(double* p, vec_t v) { _mm256_storeu_pd(p, v); }
    static vec_t add(vec_t a, vec_t b) { return _mm256_add_pd(a, b); }
    static vec_t sub(vec_t a, vec_t b) { return _mm256_sub_pd(a, b); }
    static vec_t mul(vec_t a, vec_t b) { return _mm256_mul_pd(a, b); }
    static vec_t div(vec_t a, vec_t b) { return _mm256_div_pd(a, b); }
    static vec_t set1(double v) { return _mm256_set1_pd(v); }
    static vec_t zero() { return _mm256_setzero_pd(); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) {
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
        return _mm256_fmadd_pd(a, b, c);
#else
        return _mm256_add_pd(c, _mm256_mul_pd(a, b));
#endif
    }
    static double first(vec_t v) { return _mm_cvtsd_f64(_mm256_castpd256_pd128(v)); }
    static double reduce_add(vec_t v) {
        const __m128d hi = _mm256_extractf128_pd(v, 1);
        const __m128d lo = _mm256_castpd256_pd128(v);
        const __m128d s = _mm_add_pd(lo, hi);
        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
    }
};
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
template <> struct SimdTraits<float> {
    using vec_t = __m128; static constexpr std::size_t vec_size = 4;
    static vec_t loadu(const float* p) { return _mm_loadu_ps(p); }
    static void storeu(float* p, vec_t v) { _mm_storeu_ps(p, v); }
    static vec_t add(vec_t a, vec_t b) { return _mm_add_ps(a, b); }
    static vec_t sub(vec_t a, vec_t b) { return _mm_sub_ps(a, b); }
    static vec_t mul(vec_t a, vec_t b) { return _mm_mul_ps(a, b); }
    static vec_t div(vec_t a, vec_t b) { return _mm_div_ps(a, b); }
    static vec_t set1(float v) { return _mm_set1_ps(v); }
    static vec_t zero() { return _mm_setzero_ps(); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) { return _mm_add_ps(c, _mm_mul_ps(a, b)); }
    static float first(vec_t v) { return _mm_cvtss_f32(v); }
    static float reduce_add(vec_t v) {
        __m128 t = _mm_add_ps(v, _mm_movehl_ps(v, v));
        return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
    }
};
template <> struct SimdTraits<double> {
    using vec_t = __m128d; static constexpr std::size_t vec_size = 2;
    static vec_t loadu(const double* p) { return _mm_loadu_pd(p); }
    static void storeu(double* p, vec_t v) { _mm_storeu_pd(p, v); }
    static vec_t add(vec_t a, vec_t b) { return _mm_add_pd(a, b); }
    static vec_t sub(vec_t a, vec_t b) { return _mm_sub_pd(a, b); }
    static vec_t mul(vec_t a, vec_t b) { return _mm_mul_pd(a, b); }
    static vec_t div(vec_t a, vec_t b) { return _mm_div_pd(a, b); }
    static vec_t set1(double v) { return _mm_set1_pd(v); }
    static vec_t zero() { return _mm_setzero_pd(); }
    static vec_t fmadd(vec_t a, vec_t b, vec_t c) { return _mm_add_pd(c, _mm_mul_pd(a, b)); }
    static double first(vec_t v) { return _mm_cvtsd_f64(v); }
    static double reduce_add(vec_t v) { return _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v))); }
};
#endif

export inline constexpr std::size_t simd_width_double = SimdTraits<double>::vec_size;
export inline constexpr std::size_t simd_width_float = SimdTraits<float>::vec_size;

// ============================================================================
// 6. High-performance SIMD + parallel kernels (transpose, dot, elementwise)
// ============================================================================

export template <class T>
inline void transpose_dense_into(const T* src, T* dst, std::size_t rows, std::size_t cols,
    std::size_t max_threads = worker_count()) {
    if (rows == 0 || cols == 0) return;
    std::vector<T> tmp;
    if (src == dst) {
        tmp.assign(src, src + rows * cols);
        src = tmp.data();
    }
    constexpr std::size_t B = 32;
    const std::size_t block_rows = (rows + B - 1) / B;
    const bool par = (rows * cols >= 65536) && (max_threads > 1) && (block_rows >= 2);
    auto run = [&](std::size_t br0, std::size_t br1) {
        for (std::size_t br = br0; br < br1; ++br) {
            const std::size_t i0 = br * B;
            const std::size_t i1 = std::min(i0 + B, rows);
            for (std::size_t j0 = 0; j0 < cols; j0 += B) {
                const std::size_t j1 = std::min(j0 + B, cols);
                for (std::size_t i = i0; i < i1; ++i) {
                    const T* sr = src + i * cols;
                    for (std::size_t j = j0; j < j1; ++j) dst[j * rows + i] = sr[j];
                }
            }
        }
    };
    if (par) parallel_for_chunks(block_rows, 1, run, max_threads);
    else run(0, block_rows);
}

export template <class T>
inline std::vector<T> transpose_dense(const T* src, std::size_t rows, std::size_t cols,
    std::size_t max_threads = worker_count()) {
    std::vector<T> dst(rows * cols);
    transpose_dense_into(src, dst.data(), rows, cols, max_threads);
    return dst;
}

export template <class T>
inline T dot_unrolled(const T* lhs, const T* rhs, std::size_t n) {
    using traits = SimdTraits<T>;
    if constexpr (traits::vec_size > 1) {
        constexpr std::size_t w = traits::vec_size;
        using vec_t = typename traits::vec_t;
        vec_t a0 = traits::zero(), a1 = traits::zero(), a2 = traits::zero(), a3 = traits::zero();
        std::size_t i = 0;
        for (; i + 4 * w <= n; i += 4 * w) {
            a0 = traits::fmadd(traits::loadu(lhs + i), traits::loadu(rhs + i), a0);
            a1 = traits::fmadd(traits::loadu(lhs + i + w), traits::loadu(rhs + i + w), a1);
            a2 = traits::fmadd(traits::loadu(lhs + i + 2 * w), traits::loadu(rhs + i + 2 * w), a2);
            a3 = traits::fmadd(traits::loadu(lhs + i + 3 * w), traits::loadu(rhs + i + 3 * w), a3);
        }
        vec_t acc = traits::add(traits::add(a0, a1), traits::add(a2, a3));
        for (; i + w <= n; i += w) acc = traits::fmadd(traits::loadu(lhs + i), traits::loadu(rhs + i), acc);
        T sum = traits::reduce_add(acc);
        for (; i < n; ++i) sum += lhs[i] * rhs[i];
        return sum;
    } else {
        T a0 = T(0), a1 = T(0), a2 = T(0), a3 = T(0);
        std::size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            a0 += lhs[i] * rhs[i]; a1 += lhs[i + 1] * rhs[i + 1];
            a2 += lhs[i + 2] * rhs[i + 2]; a3 += lhs[i + 3] * rhs[i + 3];
        }
        T sum = (a0 + a1) + (a2 + a3);
        for (; i < n; ++i) sum += lhs[i] * rhs[i];
        return sum;
    }
}

export struct MatElementwiseKernel {
    template <NumericType T, class VecOp, class ScalarOp>
    static void apply(const T* lhs, const T* rhs, T* out, std::size_t n, VecOp vec_op, ScalarOp scalar_op) {
        parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
            using traits = SimdTraits<T>;
            std::size_t i = b;
            if constexpr (traits::vec_size > 1) {
                constexpr std::size_t w = traits::vec_size;
                for (; i + 2 * w <= e; i += 2 * w) {
                    traits::storeu(out + i, vec_op(traits::loadu(lhs + i), traits::loadu(rhs + i)));
                    traits::storeu(out + i + w, vec_op(traits::loadu(lhs + i + w), traits::loadu(rhs + i + w)));
                }
                for (; i + w <= e; i += w) {
                    traits::storeu(out + i, vec_op(traits::loadu(lhs + i), traits::loadu(rhs + i)));
                }
            }
            for (; i < e; ++i) out[i] = scalar_op(lhs[i], rhs[i]);
        }, bandwidth_threads);
    }

    template <NumericType T, class VecOp, class ScalarOp>
    static void apply_scalar(const T* src, T val, T* out, std::size_t n, VecOp vec_op, ScalarOp scalar_op, bool left = false) {
        parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
            using traits = SimdTraits<T>;
            std::size_t i = b;
            if constexpr (traits::vec_size > 1) {
                constexpr std::size_t w = traits::vec_size;
                const auto sv = traits::set1(val);
                for (; i + w <= e; i += w) {
                    const auto v = traits::loadu(src + i);
                    traits::storeu(out + i, left ? vec_op(sv, v) : vec_op(v, sv));
                }
            }
            for (; i < e; ++i) out[i] = left ? scalar_op(val, src[i]) : scalar_op(src[i], val);
        }, bandwidth_threads);
    }

    template <NumericType T> static void add(const T* l, const T* r, T* o, std::size_t n) {
        apply(l, r, o, n, [](auto a, auto b) { return SimdTraits<T>::add(a, b); }, [](const T& a, const T& b) { return a + b; });
    }
    template <NumericType T> static void sub(const T* l, const T* r, T* o, std::size_t n) {
        apply(l, r, o, n, [](auto a, auto b) { return SimdTraits<T>::sub(a, b); }, [](const T& a, const T& b) { return a - b; });
    }
    template <NumericType T> static void mul(const T* l, const T* r, T* o, std::size_t n) {
        apply(l, r, o, n, [](auto a, auto b) { return SimdTraits<T>::mul(a, b); }, [](const T& a, const T& b) { return a * b; });
    }
    template <NumericType T> static void div(const T* l, const T* r, T* o, std::size_t n) {
        apply(l, r, o, n, [](auto a, auto b) { return SimdTraits<T>::div(a, b); }, [](const T& a, const T& b) { return a / b; });
    }
    template <NumericType T> static void add_scalar(const T* s, T v, T* o, std::size_t n) {
        apply_scalar(s, v, o, n, [](auto a, auto b) { return SimdTraits<T>::add(a, b); }, [](const T& a, const T& b) { return a + b; });
    }
    template <NumericType T> static void sub_scalar(const T* s, T v, T* o, std::size_t n) {
        apply_scalar(s, v, o, n, [](auto a, auto b) { return SimdTraits<T>::sub(a, b); }, [](const T& a, const T& b) { return a - b; });
    }
    template <NumericType T> static void mul_scalar(const T* s, T v, T* o, std::size_t n) {
        apply_scalar(s, v, o, n, [](auto a, auto b) { return SimdTraits<T>::mul(a, b); }, [](const T& a, const T& b) { return a * b; });
    }
    template <NumericType T> static void div_scalar(const T* s, T v, T* o, std::size_t n) {
        apply_scalar(s, v, o, n, [](auto a, auto b) { return SimdTraits<T>::div(a, b); }, [](const T& a, const T& b) { return a / b; });
    }
    template <NumericType T> static void left_sub_scalar(T v, const T* s, T* o, std::size_t n) {
        apply_scalar(s, v, o, n, [](auto a, auto b) { return SimdTraits<T>::sub(a, b); }, [](const T& a, const T& b) { return a - b; }, true);
    }
    template <NumericType T> static void left_div_scalar(T v, const T* s, T* o, std::size_t n) {
        apply_scalar(s, v, o, n, [](auto a, auto b) { return SimdTraits<T>::div(a, b); }, [](const T& a, const T& b) { return a / b; }, true);
    }
    template <NumericType T> static void add_scalar_inplace(T* d, T v, std::size_t n) { add_scalar(d, v, d, n); }
    template <NumericType T> static void sub_scalar_inplace(T* d, T v, std::size_t n) { sub_scalar(d, v, d, n); }
    template <NumericType T> static void mul_scalar_inplace(T* d, T v, std::size_t n) { mul_scalar(d, v, d, n); }
    template <NumericType T> static void div_scalar_inplace(T* d, T v, std::size_t n) { div_scalar(d, v, d, n); }
    template <NumericType T, class Op>
    static void scalar_apply(const T* s, T* o, std::size_t n, Op&& op) {
        parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) o[i] = op(s[i]);
        }, bandwidth_threads);
    }
};

// ============================================================================
// 7. Concepts, expression tags & unified lazy expression templates
// ============================================================================

template <NumericType T> class Mat;

export template <class T> struct is_mat : std::false_type {};
template <NumericType T> struct is_mat<Mat<T>> : std::true_type {};
export template <class T> inline constexpr bool is_mat_v = is_mat<std::decay_t<T>>::value;

export template <class T> struct is_initializer_list : std::false_type {};
template <class T> struct is_initializer_list<std::initializer_list<T>> : std::true_type {};

export template <class Shape>
concept ShapeContainer = requires(const std::remove_cvref_t<Shape>& s) {
    typename std::remove_cvref_t<Shape>::value_type;
    s.begin(); s.end();
} && std::is_integral_v<typename std::remove_cvref_t<Shape>::value_type>
  && !is_initializer_list<std::remove_cvref_t<Shape>>::value
  && !is_mat_v<std::remove_cvref_t<Shape>>;

export template <class Operand>
using ExprStorage = std::conditional_t<is_mat_v<Operand>, std::reference_wrapper<const std::decay_t<Operand>>, std::decay_t<Operand>>;

export template <class Operand>
ExprStorage<Operand> make_expr_storage(const Operand& o) {
    if constexpr (is_mat_v<Operand>) return std::cref(o);
    else return o;
}

export template <class Storage>
decltype(auto) access_expr_storage(const Storage& s) {
    if constexpr (requires { s.get(); }) return s.get();
    else return (s);
}

export template <class Expr>
concept LazyArrayExpr = requires(const Expr& e, std::size_t i) {
    typename Expr::value_type;
    { e.size() } -> std::convertible_to<std::size_t>;
    { e.shape_vec() } -> std::same_as<const std::vector<std::size_t>&>;
    { e.eval_at(i) } -> std::convertible_to<typename Expr::value_type>;
};

export enum class CompareKind { greater, less, greater_equal, less_equal, equal, not_equal };

export template <CompareKind Kind>
struct CompareOp {
    template <class L, class R>
    static bool apply(const L& l, const R& r) {
        if constexpr (Kind == CompareKind::greater) return l > r;
        if constexpr (Kind == CompareKind::less) return l < r;
        if constexpr (Kind == CompareKind::greater_equal) return l >= r;
        if constexpr (Kind == CompareKind::less_equal) return l <= r;
        if constexpr (Kind == CompareKind::equal) return l == r;
        return l != r;
    }
};

export struct AddOp { template <class T> static T apply(const T& l, const T& r) { return l + r; } };
export struct SubOp { template <class T> static T apply(const T& l, const T& r) { return l - r; } };
export struct MulOp { template <class T> static T apply(const T& l, const T& r) { return l * r; } };
export struct DivOp { template <class T> static T apply(const T& l, const T& r) { return l / r; } };
export struct LogicalAndOp { template <class T> static bool apply(const T& l, const T& r) { return static_cast<bool>(l) && static_cast<bool>(r); } };
export struct LogicalOrOp { template <class T> static bool apply(const T& l, const T& r) { return static_cast<bool>(l) || static_cast<bool>(r); } };
export struct LogicalXorOp { template <class T> static bool apply(const T& l, const T& r) { return static_cast<bool>(l) != static_cast<bool>(r); } };
export struct LogicalNotOp { template <class T> static bool apply(const T& v) { return !static_cast<bool>(v); } };

export template <NumericType T, class Op>
struct MatExpressionKernel {
    static bool binary(const T*, const T*, T*, std::size_t) { return false; }
    static bool scalar(const T*, T, T*, std::size_t) { return false; }
    static bool left_scalar(const T*, T, T*, std::size_t) { return false; }
};
template <NumericType T> struct MatExpressionKernel<T, AddOp> {
    static bool binary(const T* l, const T* r, T* o, std::size_t n) { MatElementwiseKernel::add(l, r, o, n); return true; }
    static bool scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::add_scalar(s, v, o, n); return true; }
    static bool left_scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::add_scalar(s, v, o, n); return true; }
};
template <NumericType T> struct MatExpressionKernel<T, SubOp> {
    static bool binary(const T* l, const T* r, T* o, std::size_t n) { MatElementwiseKernel::sub(l, r, o, n); return true; }
    static bool scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::sub_scalar(s, v, o, n); return true; }
    static bool left_scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::left_sub_scalar(v, s, o, n); return true; }
};
template <NumericType T> struct MatExpressionKernel<T, MulOp> {
    static bool binary(const T* l, const T* r, T* o, std::size_t n) { MatElementwiseKernel::mul(l, r, o, n); return true; }
    static bool scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::mul_scalar(s, v, o, n); return true; }
    static bool left_scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::mul_scalar(s, v, o, n); return true; }
};
template <NumericType T> struct MatExpressionKernel<T, DivOp> {
    static bool binary(const T* l, const T* r, T* o, std::size_t n) { MatElementwiseKernel::div(l, r, o, n); return true; }
    static bool scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::div_scalar(s, v, o, n); return true; }
    static bool left_scalar(const T* s, T v, T* o, std::size_t n) { MatElementwiseKernel::left_div_scalar(v, s, o, n); return true; }
};

template <class Expr>
auto dense_expr_ptr_or_null(const Expr& e) -> const typename Expr::value_type* {
    if constexpr (is_mat_v<Expr>) return e.dense_data_if_contiguous();
    else return nullptr;
}

template <LazyArrayExpr Lhs, LazyArrayExpr Rhs, class Op, class ResultT>
class GenericBinaryExpr {
public:
    using value_type = ResultT;
    GenericBinaryExpr(const Lhs& l, const Rhs& r)
        : lhs(make_expr_storage(l)), rhs(make_expr_storage(r)),
          shape_cache(broadcast_shape(l.shape_vec(), r.shape_vec())),
          size_cache(shape_product(shape_cache)),
          out_strides(compute_strides(shape_cache)),
          lhs_shape(l.shape_vec()), rhs_shape(r.shape_vec()),
          lhs_strides(compute_strides(lhs_shape)), rhs_strides(compute_strides(rhs_shape)) {}

    std::size_t size() const noexcept { return size_cache; }
    const std::vector<std::size_t>& shape_vec() const noexcept { return shape_cache; }
    ResultT eval_at(std::size_t idx) const {
        const std::size_t li = broadcast_offset(idx, shape_cache, out_strides, lhs_shape, lhs_strides);
        const std::size_t ri = broadcast_offset(idx, shape_cache, out_strides, rhs_shape, rhs_strides);
        if constexpr (std::is_same_v<ResultT, bool>)
            return Op::apply(access_expr_storage(lhs).eval_at(li), access_expr_storage(rhs).eval_at(ri));
        else
            return Op::template apply<ResultT>(access_expr_storage(lhs).eval_at(li), access_expr_storage(rhs).eval_at(ri));
    }
    ResultT operator[](std::size_t idx) const { return eval_at(idx); }
    bool try_eval_dense_into(ResultT* out) const {
        if constexpr (std::is_same_v<ResultT, bool>) {
            (void)out;
            return false;
        } else {
            if (lhs_shape != shape_cache || rhs_shape != shape_cache) return false;
            const auto* lp = dense_expr_ptr_or_null(access_expr_storage(lhs));
            const auto* rp = dense_expr_ptr_or_null(access_expr_storage(rhs));
            if (!lp || !rp) return false;
            return MatExpressionKernel<ResultT, Op>::binary(lp, rp, out, size_cache);
        }
    }
private:
    ExprStorage<Lhs> lhs;
    ExprStorage<Rhs> rhs;
    std::vector<std::size_t> shape_cache;
    std::size_t size_cache = 0;
    std::vector<std::size_t> out_strides, lhs_shape, rhs_shape, lhs_strides, rhs_strides;
};

template <LazyArrayExpr Expr, NumericType Scalar, class Op, class ResultT, bool Left>
class GenericScalarExpr {
public:
    using value_type = ResultT;
    using elem_t = typename std::decay_t<Expr>::value_type;

    GenericScalarExpr(const Expr& e, Scalar s) requires (!Left)
        : expr(make_expr_storage(e)), scalar(static_cast<elem_t>(s)), shape_cache(e.shape_vec()), size_cache(e.size()) {}
    GenericScalarExpr(Scalar s, const Expr& e) requires (Left)
        : expr(make_expr_storage(e)), scalar(static_cast<elem_t>(s)), shape_cache(e.shape_vec()), size_cache(e.size()) {}

    std::size_t size() const noexcept { return size_cache; }
    const std::vector<std::size_t>& shape_vec() const noexcept { return shape_cache; }
    ResultT eval_at(std::size_t idx) const {
        const auto v = access_expr_storage(expr).eval_at(idx);
        if constexpr (std::is_same_v<ResultT, bool>) return Left ? Op::apply(scalar, v) : Op::apply(v, scalar);
        else return Left ? Op::template apply<ResultT>(scalar, v) : Op::template apply<ResultT>(v, scalar);
    }
    ResultT operator[](std::size_t idx) const { return eval_at(idx); }
    bool try_eval_dense_into(ResultT* out) const {
        if constexpr (std::is_same_v<ResultT, bool>) {
            (void)out;
            return false;
        } else {
            const auto* p = dense_expr_ptr_or_null(access_expr_storage(expr));
            if (!p) return false;
            if constexpr (Left) return MatExpressionKernel<ResultT, Op>::left_scalar(p, scalar, out, size_cache);
            else return MatExpressionKernel<ResultT, Op>::scalar(p, scalar, out, size_cache);
        }
    }
private:
    ExprStorage<Expr> expr;
    elem_t scalar;
    std::vector<std::size_t> shape_cache;
    std::size_t size_cache = 0;
};

export template <LazyArrayExpr Lhs, LazyArrayExpr Rhs, class Op>
using BinaryExpr = GenericBinaryExpr<Lhs, Rhs, Op, typename std::decay_t<Lhs>::value_type>;
export template <LazyArrayExpr Lhs, LazyArrayExpr Rhs, class Op>
using BoolBinaryExpr = GenericBinaryExpr<Lhs, Rhs, Op, bool>;
export template <LazyArrayExpr Expr, NumericType Scalar, class Op>
using ScalarExpr = GenericScalarExpr<Expr, Scalar, Op, typename std::decay_t<Expr>::value_type, false>;
export template <LazyArrayExpr Expr, NumericType Scalar, class Op>
using LeftScalarExpr = GenericScalarExpr<Expr, Scalar, Op, typename std::decay_t<Expr>::value_type, true>;
export template <LazyArrayExpr Expr, NumericType Scalar, class Op>
using BoolScalarExpr = GenericScalarExpr<Expr, Scalar, Op, bool, false>;
export template <NumericType Scalar, LazyArrayExpr Expr, class Op>
using BoolLeftScalarExpr = GenericScalarExpr<Expr, Scalar, Op, bool, true>;

export template <LazyArrayExpr Expr, class Op>
class BoolUnaryExpr {
public:
    using value_type = bool;
    explicit BoolUnaryExpr(const Expr& e)
        : expr(make_expr_storage(e)), shape_cache(e.shape_vec()), size_cache(e.size()) {}
    std::size_t size() const noexcept { return size_cache; }
    const std::vector<std::size_t>& shape_vec() const noexcept { return shape_cache; }
    bool eval_at(std::size_t idx) const { return Op::apply(access_expr_storage(expr).eval_at(idx)); }
    bool operator[](std::size_t idx) const { return eval_at(idx); }
private:
    ExprStorage<Expr> expr;
    std::vector<std::size_t> shape_cache;
    std::size_t size_cache = 0;
};

// ============================================================================
// 8. CSRMatrix & PreparedMatmulRhs / MatmulWorkspace
// ============================================================================

export template <class T>
struct PreparedMatmulRhs {
    std::vector<T> dense_rhs;
    std::vector<T> transposed_rhs;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

export template <class T>
struct MatmulWorkspace {
    std::vector<T> rhs_cast;
    std::vector<T> rhs_transposed;
    const void* rhs_identity = nullptr;
    std::size_t rhs_rows = 0;
    std::size_t rhs_cols = 0;
    bool valid = false;
    void invalidate() noexcept { rhs_identity = nullptr; rhs_rows = rhs_cols = 0; valid = false; }
};

export template <NumericType T>
struct CSRMatrix {
    std::size_t rows = 0, cols = 0, nnz = 0;
    std::vector<std::size_t> row_ptr, col_idx;
    std::vector<T> values;

    CSRMatrix() = default;
    CSRMatrix(std::size_t m, std::size_t n) : rows(m), cols(n), row_ptr(m + 1, 0) {}

    template <class DenseLike>
    CSRMatrix(const DenseLike& dense, std::size_t m, std::size_t n, double threshold = sparse_threshold)
        : rows(m), cols(n), row_ptr(m + 1, 0) {
        for (std::size_t i = 0; i < m; ++i) {
            row_ptr[i] = nnz;
            for (std::size_t j = 0; j < n; ++j) {
                const T val = static_cast<T>(dense[i * n + j]);
                if (abs_value(val) > threshold) {
                    values.push_back(val);
                    col_idx.push_back(j);
                    ++nnz;
                }
            }
        }
        row_ptr[m] = nnz;
    }

    std::vector<T> to_dense() const {
        std::vector<T> dense(rows * cols, T(0));
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) dense[i * cols + col_idx[k]] = values[k];
        }
        return dense;
    }
};

export template <NumericType T>
inline CSRMatrix<T> csr_matmul(const CSRMatrix<T>& A, const CSRMatrix<T>& B) {
    assert(A.cols == B.rows);
    CSRMatrix<T> C(A.rows, B.cols);
    std::vector<std::vector<std::pair<std::size_t, T>>> local_rows(A.rows);

    parallel_for_chunks(A.rows, 16, [&](std::size_t b, std::size_t e) {
        std::vector<T> acc(B.cols, T(0));
        std::vector<std::size_t> touched;
        std::vector<std::uint8_t> mark(B.cols, 0);
        for (std::size_t i = b; i < e; ++i) {
            touched.clear();
            for (std::size_t ak = A.row_ptr[i]; ak < A.row_ptr[i + 1]; ++ak) {
                const T av = A.values[ak];
                const std::size_t ac = A.col_idx[ak];
                for (std::size_t bk = B.row_ptr[ac]; bk < B.row_ptr[ac + 1]; ++bk) {
                    const std::size_t bc = B.col_idx[bk];
                    if (!mark[bc]) { mark[bc] = 1; acc[bc] = av * B.values[bk]; touched.push_back(bc); }
                    else acc[bc] += av * B.values[bk];
                }
            }
            std::sort(touched.begin(), touched.end());
            auto& row = local_rows[i];
            row.reserve(touched.size());
            for (std::size_t col : touched) {
                if (abs_value(acc[col]) > sparse_threshold) row.emplace_back(col, acc[col]);
                mark[col] = 0;
            }
        }
    });

    C.row_ptr[0] = 0;
    for (std::size_t i = 0; i < A.rows; ++i) {
        for (const auto& [col, val] : local_rows[i]) {
            C.values.push_back(val);
            C.col_idx.push_back(col);
            ++C.nnz;
        }
        C.row_ptr[i + 1] = C.nnz;
    }
    return C;
}

inline void fft_1d_radix2_inplace(std::vector<Complex>& x, double sign) {
    const std::size_t n = x.size();
    if (n <= 1) return;
    assert((n & (n - 1)) == 0 && "Mat::fft requires power-of-two length");
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * std::numbers::pi_v<double> / static_cast<double>(len);
        const Complex wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            Complex w(1.0, 0.0);
            for (std::size_t j = 0; j < len / 2; ++j) {
                const Complex u = x[i + j];
                const Complex v = x[i + j + len / 2] * w;
                x[i + j] = u + v;
                x[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

// ============================================================================
// 9. Core Mat<T>
// ============================================================================

export template <NumericType T>
class Mat {
public:
    using value_type = T;
    using dtype = T;
    using DenseStorage = std::vector<T, NoInitAllocator<T>>;

    DenseStorage dense_data;
    std::vector<std::size_t> shape;
    bool is_sparse = false;
    CSRMatrix<T> sparse_data;
    PrecisionMode precision_mode = PrecisionMode::DOUBLE;

    Mat() = default;

    static Mat uninitialized(const std::vector<std::size_t>& s, PrecisionMode mode = PrecisionMode::DOUBLE) {
        Mat r;
        r.shape = s;
        r.precision_mode = mode;
        r.dense_data.resize(shape_product(s));
        return r;
    }
    template <std::size_t Rank>
    static Mat uninitialized(const std::array<std::size_t, Rank>& s, PrecisionMode mode = PrecisionMode::DOUBLE) {
        return uninitialized(std::vector<std::size_t>(s.begin(), s.end()), mode);
    }

    template <LazyArrayExpr Expr>
        requires std::is_convertible_v<typename Expr::value_type, T>
    Mat(const Expr& expr) { assign_from_expr(expr); }

    Mat(const std::vector<std::size_t>& s, T val = T(0), PrecisionMode mode = PrecisionMode::DOUBLE)
        : dense_data(shape_product(s), val), shape(s), precision_mode(mode) {}

    template <std::size_t Rank>
    Mat(const std::array<std::size_t, Rank>& s, T val = T(0), PrecisionMode mode = PrecisionMode::DOUBLE)
        : Mat(std::vector<std::size_t>(s.begin(), s.end()), val, mode) {}

    Mat(std::initializer_list<T> list) : dense_data(list.begin(), list.end()), shape{list.size()} {}

    Mat(std::initializer_list<std::initializer_list<T>> list) {
        if (list.size() == 0) { shape = {0, 0}; return; }
        const std::size_t cols = list.begin()->size();
        shape = {list.size(), cols};
        dense_data.reserve(shape[0] * cols);
        for (const auto& row : list) {
            assert(row.size() == cols);
            dense_data.insert(dense_data.end(), row.begin(), row.end());
        }
    }

    template <LazyArrayExpr Expr>
        requires std::is_convertible_v<typename Expr::value_type, T>
    Mat& operator=(const Expr& expr) { assign_from_expr(expr); return *this; }

    std::size_t ndim() const noexcept { return shape.size(); }
    std::size_t size() const noexcept { return is_sparse ? sparse_data.rows * sparse_data.cols : dense_data.size(); }
    std::size_t nnz() const noexcept { return is_sparse ? sparse_data.nnz : dense_data.size(); }
    const std::vector<std::size_t>& shape_vec() const noexcept { return shape; }
    T eval_at(std::size_t idx) const { return (*this)[idx]; }
    const T* dense_data_if_contiguous() const noexcept { return is_sparse ? nullptr : dense_data.data(); }
    T* dense_data_if_contiguous() noexcept { return is_sparse ? nullptr : dense_data.data(); }

    std::span<T> data_span() { assert(!is_sparse); return {dense_data.data(), dense_data.size()}; }
    std::span<const T> data_span() const { assert(!is_sparse); return {dense_data.data(), dense_data.size()}; }

    void to_sparse(double threshold = sparse_threshold) {
        if (is_sparse || ndim() != 2) return;
        sparse_data = CSRMatrix<T>(dense_data, shape[0], shape[1], threshold);
        dense_data.clear();
        is_sparse = true;
    }

    void to_dense() {
        if (!is_sparse) return;
        auto dense = sparse_data.to_dense();
        dense_data.assign(dense.begin(), dense.end());
        sparse_data = CSRMatrix<T>();
        is_sparse = false;
    }

    typename DenseStorage::reference operator[](std::size_t idx) {
        if (is_sparse) to_dense();
        return dense_data[idx];
    }
    T operator[](std::size_t idx) const {
        if (!is_sparse) return dense_data[idx];
        assert(shape.size() == 2 && shape[1] > 0);
        const std::size_t i = idx / shape[1], j = idx % shape[1];
        for (std::size_t k = sparse_data.row_ptr[i]; k < sparse_data.row_ptr[i + 1]; ++k) {
            if (sparse_data.col_idx[k] == j) return sparse_data.values[k];
        }
        return T(0);
    }

    typename DenseStorage::reference at(const std::vector<std::size_t>& coords) {
        assert(coords.size() == shape.size());
        if (is_sparse) to_dense();
        return dense_data[ravel_index(coords, shape)];
    }
    T at(const std::vector<std::size_t>& coords) const {
        assert(coords.size() == shape.size());
        return (*this)[ravel_index(coords, shape)];
    }

    const T* get_data_ptr(std::vector<T>& temp) const {
        if (!is_sparse) return dense_data.data();
        temp = sparse_data.to_dense();
        return temp.data();
    }

    // Proper CSR counting-sort transpose for sparse; cache-blocked transpose for dense.
    Mat<T> transpose() const {
        assert(ndim() == 2);
        const std::size_t m = shape[0], n = shape[1];
        if (is_sparse) {
            Mat<T> res;
            CSRMatrix<T> t(n, m);
            t.nnz = sparse_data.nnz;
            t.col_idx.resize(t.nnz);
            t.values.resize(t.nnz);
            std::vector<std::size_t> counts(n, 0);
            for (std::size_t c : sparse_data.col_idx) ++counts[c];
            for (std::size_t j = 0; j < n; ++j) t.row_ptr[j + 1] = t.row_ptr[j] + counts[j];
            std::vector<std::size_t> next = t.row_ptr;
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t k = sparse_data.row_ptr[i]; k < sparse_data.row_ptr[i + 1]; ++k) {
                    const std::size_t pos = next[sparse_data.col_idx[k]]++;
                    t.col_idx[pos] = i;
                    t.values[pos] = sparse_data.values[k];
                }
            }
            res.shape = {n, m}; res.is_sparse = true; res.sparse_data = std::move(t);
            return res;
        }
        Mat<T> res = Mat<T>::uninitialized(std::array<std::size_t, 2>{n, m}, precision_mode);
        transpose_dense_into(dense_data.data(), res.dense_data.data(), m, n, bandwidth_threads);
        return res;
    }

    template <std::size_t Rank>
    Mat<T> reshape(const std::array<std::size_t, Rank>& ns) const {
        Mat<T> res = *this;
        if (res.is_sparse) res.to_dense();
        std::vector<std::size_t> v(ns.begin(), ns.end());
        assert(shape_product(v) == res.size());
        res.shape = std::move(v);
        return res;
    }

    Mat<T> flatten() const {
        Mat<T> res = *this;
        if (res.is_sparse) res.to_dense();
        res.shape = {res.size()};
        return res;
    }
    Mat<T> ravel() const { return flatten(); }
    Mat<T> copy() const { return *this; }

    Mat<T> slice(const std::vector<Slice>& slices) const {
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        const std::size_t dims = ndim();
        const auto in_strides = compute_strides(shape);
        std::vector<NormalizedSlice> ns(dims);
        std::vector<std::size_t> out_shape(dims);
        for (std::size_t a = 0; a < dims; ++a) {
            ns[a] = normalize_slice(a < slices.size() ? slices[a] : Slice::all(), shape[a]);
            out_shape[a] = ns[a].count;
        }
        Mat<T> out = Mat<T>::uninitialized(out_shape, precision_mode);
        const auto out_strides = compute_strides(out_shape);
        for (std::size_t idx = 0; idx < out.size(); ++idx) {
            std::size_t src = 0, rem = idx;
            for (std::size_t a = 0; a < dims; ++a) {
                const std::size_t c = out_strides[a] ? rem / out_strides[a] : 0;
                rem %= out_strides[a] ? out_strides[a] : 1;
                src += static_cast<std::size_t>(ns[a].start + static_cast<long long>(c) * ns[a].step) * in_strides[a];
            }
            out.dense_data[idx] = ptr[src];
        }
        return out;
    }

    Mat<T> operator()(std::initializer_list<Slice> slices) const { return slice(std::vector<Slice>(slices)); }

    Mat<T> operator()(std::initializer_list<IndexSpec> specs) const {
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        const auto in_strides = compute_strides(shape);
        const std::vector<IndexSpec> list(specs);
        std::vector<IndexSpec> expanded;
        expanded.reserve(list.size() + shape.size());

        std::size_t consumed = 0;
        for (std::size_t i = 0; i < list.size(); ++i) {
            if (std::holds_alternative<ellipsis_t>(list[i].value)) {
                std::size_t rem_c = 0;
                for (std::size_t j = i + 1; j < list.size(); ++j) {
                    assert(!std::holds_alternative<ellipsis_t>(list[j].value));
                    if (std::holds_alternative<Slice>(list[j].value) || std::holds_alternative<long long>(list[j].value)) ++rem_c;
                }
                assert(consumed + rem_c <= shape.size());
                for (std::size_t f = 0; f < shape.size() - consumed - rem_c; ++f) expanded.emplace_back(Slice::all());
            } else {
                if (std::holds_alternative<Slice>(list[i].value) || std::holds_alternative<long long>(list[i].value)) ++consumed;
                expanded.push_back(list[i]);
            }
        }
        std::size_t explicit_axes = 0;
        for (const auto& sp : expanded) {
            if (std::holds_alternative<Slice>(sp.value) || std::holds_alternative<long long>(sp.value)) ++explicit_axes;
        }
        assert(explicit_axes <= shape.size());
        while (explicit_axes++ < shape.size()) expanded.emplace_back(Slice::all());

        struct Item { int kind; long long start, step; std::size_t fixed, src_axis; };
        std::vector<Item> items;
        std::vector<std::size_t> out_shape;
        std::size_t src_axis = 0;
        for (const auto& sp : expanded) {
            if (std::holds_alternative<new_axis_t>(sp.value)) {
                items.push_back({2, 0, 1, 0, src_axis});
                out_shape.push_back(1);
            } else if (std::holds_alternative<long long>(sp.value)) {
                assert(src_axis < shape.size());
                long long idx = std::get<long long>(sp.value);
                if (idx < 0) idx += static_cast<long long>(shape[src_axis]);
                assert(idx >= 0 && static_cast<std::size_t>(idx) < shape[src_axis]);
                items.push_back({1, 0, 1, static_cast<std::size_t>(idx), src_axis++});
            } else {
                assert(src_axis < shape.size());
                const auto ns = normalize_slice(std::get<Slice>(sp.value), shape[src_axis]);
                items.push_back({0, ns.start, ns.step, 0, src_axis++});
                out_shape.push_back(ns.count);
            }
        }

        Mat<T> out = Mat<T>::uninitialized(out_shape.empty() ? std::vector<std::size_t>{1} : out_shape, precision_mode);
        const auto out_strides = compute_strides(out.shape);
        for (std::size_t oi = 0; oi < out.size(); ++oi) {
            std::size_t src = 0, rem = oi, oa = 0;
            for (const auto& it : items) {
                if (it.kind == 2) { ++oa; continue; }
                if (it.kind == 1) { src += it.fixed * in_strides[it.src_axis]; continue; }
                const std::size_t c = out_strides[oa] ? rem / out_strides[oa] : 0;
                rem %= out_strides[oa] ? out_strides[oa] : 1;
                src += static_cast<std::size_t>(it.start + static_cast<long long>(c) * it.step) * in_strides[it.src_axis];
                ++oa;
            }
            out.dense_data[oi] = ptr[src];
        }
        return out;
    }

    Mat<T> gather(const std::vector<std::size_t>& indices) const {
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{indices.size()}, precision_mode);
        for (std::size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = (*this)[indices[i]];
        return out;
    }

    Mat<T> take(const std::vector<std::size_t>& indices, std::size_t axis = 0) const {
        assert(axis < ndim());
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        std::size_t pre = 1, post = 1;
        for (std::size_t i = 0; i < axis; ++i) pre *= shape[i];
        for (std::size_t i = axis + 1; i < ndim(); ++i) post *= shape[i];
        std::vector<std::size_t> out_shape = shape;
        out_shape[axis] = indices.size();
        Mat<T> out = Mat<T>::uninitialized(out_shape, precision_mode);
        const std::size_t dim = shape[axis];
        for (std::size_t p = 0; p < pre; ++p) {
            for (std::size_t k = 0; k < indices.size(); ++k) {
                assert(indices[k] < dim);
                std::copy_n(ptr + (p * dim + indices[k]) * post, post, out.dense_data.data() + (p * indices.size() + k) * post);
            }
        }
        return out;
    }

    Mat<T> boolean_mask(const Mat<bool>& mask) const {
        assert(mask.shape == shape);
        std::vector<T> sel;
        sel.reserve(size());
        for (std::size_t i = 0; i < size(); ++i) if (mask[i]) sel.push_back((*this)[i]);
        Mat<T> out = Mat<T>::uninitialized(std::vector<std::size_t>{sel.size()}, precision_mode);
        std::copy(sel.begin(), sel.end(), out.dense_data.begin());
        return out;
    }

    template <class U>
    Mat<U> astype() const {
        Mat<U> out = Mat<U>::uninitialized(shape, precision_mode);
        if (is_sparse) {
            for (std::size_t i = 0; i < size(); ++i) out.dense_data[i] = static_cast<U>((*this)[i]);
        } else {
            for (std::size_t i = 0; i < size(); ++i) out.dense_data[i] = static_cast<U>(dense_data[i]);
        }
        return out;
    }

    T item() const { assert(size() == 1); return (*this)[0]; }

    // ---- Reductions (SIMD/parallel + unified axis reducer) ----
    T sum() const {
        if (is_sparse) return std::accumulate(sparse_data.values.begin(), sparse_data.values.end(), T(0));
        const T* ptr = dense_data.data();
        return parallel_reduce_chunks<T>(dense_data.size(), 1 << 18, T(0), [&](std::size_t b, std::size_t e) {
            using traits = SimdTraits<T>;
            if constexpr (traits::vec_size > 1) {
                constexpr std::size_t w = traits::vec_size;
                auto a0 = traits::zero(), a1 = traits::zero();
                std::size_t i = b;
                for (; i + 2 * w <= e; i += 2 * w) {
                    a0 = traits::add(a0, traits::loadu(ptr + i));
                    a1 = traits::add(a1, traits::loadu(ptr + i + w));
                }
                T acc = traits::reduce_add(traits::add(a0, a1));
                for (; i < e; ++i) acc += ptr[i];
                return acc;
            } else {
                T acc = T(0);
                for (std::size_t i = b; i < e; ++i) acc += ptr[i];
                return acc;
            }
        }, reduction_threads);
    }

    Mat<T> sum(std::size_t axis) const {
        return reduce_axis<T>(axis, [](const T* base, std::size_t n, std::size_t stride) {
            T acc = T(0);
            for (std::size_t a = 0; a < n; ++a) acc += base[a * stride];
            return acc;
        });
    }

    T mean() const { assert(size() > 0); return sum() / static_cast<T>(size()); }
    Mat<T> mean(std::size_t axis) const {
        assert(axis < ndim() && shape[axis] > 0);
        Mat<T> out = sum(axis);
        out /= static_cast<T>(shape[axis]);
        return out;
    }

    T var() const {
        assert(size() > 0);
        const T avg = mean();
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        T acc = T(0);
        for (std::size_t i = 0; i < size(); ++i) {
            const T d = ptr[i] - avg;
            if constexpr (std::is_same_v<T, Complex>) acc += Complex(d.real_part * d.real_part + d.imag_part * d.imag_part, 0.0);
            else acc += d * d;
        }
        return acc / static_cast<T>(size());
    }
    T std() const { return sqrt_value(var()); }

    Mat<T> var(std::size_t axis) const {
        assert(axis < ndim() && shape[axis] > 0);
        return reduce_axis<T>(axis, [](const T* base, std::size_t n, std::size_t stride) {
            T avg = T(0);
            for (std::size_t a = 0; a < n; ++a) avg += base[a * stride];
            avg /= static_cast<T>(n);
            T acc = T(0);
            for (std::size_t a = 0; a < n; ++a) {
                const T d = base[a * stride] - avg;
                if constexpr (std::is_same_v<T, Complex>) acc += Complex(d.real_part * d.real_part + d.imag_part * d.imag_part, 0.0);
                else acc += d * d;
            }
            return acc / static_cast<T>(n);
        });
    }
    Mat<T> std(std::size_t axis) const { return var(axis).sqrt(); }

    bool all() const {
        for (std::size_t i = 0; i < size(); ++i) if (!static_cast<bool>((*this)[i])) return false;
        return true;
    }
    bool any() const {
        for (std::size_t i = 0; i < size(); ++i) if (static_cast<bool>((*this)[i])) return true;
        return false;
    }

    std::size_t argmax() const {
        assert(size() > 0);
        std::size_t best = 0;
        T bv = (*this)[0];
        for (std::size_t i = 1; i < size(); ++i) { const T v = (*this)[i]; if (v > bv) { bv = v; best = i; } }
        return best;
    }
    std::size_t argmin() const {
        assert(size() > 0);
        std::size_t best = 0;
        T bv = (*this)[0];
        for (std::size_t i = 1; i < size(); ++i) { const T v = (*this)[i]; if (v < bv) { bv = v; best = i; } }
        return best;
    }
    Mat<std::size_t> argmax(std::size_t axis) const {
        assert(axis < ndim() && shape[axis] > 0);
        return reduce_axis<std::size_t>(axis, [](const T* base, std::size_t n, std::size_t stride) {
            std::size_t best = 0; T bv = base[0];
            for (std::size_t a = 1; a < n; ++a) { const T v = base[a * stride]; if (v > bv) { bv = v; best = a; } }
            return best;
        });
    }
    Mat<std::size_t> argmin(std::size_t axis) const {
        assert(axis < ndim() && shape[axis] > 0);
        return reduce_axis<std::size_t>(axis, [](const T* base, std::size_t n, std::size_t stride) {
            std::size_t best = 0; T bv = base[0];
            for (std::size_t a = 1; a < n; ++a) { const T v = base[a * stride]; if (v < bv) { bv = v; best = a; } }
            return best;
        });
    }

    T max() const {
        assert(size() > 0);
        if (is_sparse) {
            if (sparse_data.values.empty()) return T(0);
            T m = *std::max_element(sparse_data.values.begin(), sparse_data.values.end());
            if (sparse_data.nnz < size() && T(0) > m) m = T(0);
            return m;
        }
        return *std::max_element(dense_data.begin(), dense_data.end());
    }
    T min() const {
        assert(size() > 0);
        if (is_sparse) {
            if (sparse_data.values.empty()) return T(0);
            T m = *std::min_element(sparse_data.values.begin(), sparse_data.values.end());
            if (sparse_data.nnz < size() && T(0) < m) m = T(0);
            return m;
        }
        return *std::min_element(dense_data.begin(), dense_data.end());
    }
    Mat<T> max(std::size_t axis) const {
        assert(axis < ndim() && shape[axis] > 0);
        return reduce_axis<T>(axis, [](const T* base, std::size_t n, std::size_t stride) {
            T best = base[0];
            for (std::size_t a = 1; a < n; ++a) { const T v = base[a * stride]; if (v > best || _isnan(v)) best = v; }
            return best;
        });
    }
    Mat<T> min(std::size_t axis) const {
        assert(axis < ndim() && shape[axis] > 0);
        return reduce_axis<T>(axis, [](const T* base, std::size_t n, std::size_t stride) {
            T best = base[0];
            for (std::size_t a = 1; a < n; ++a) { const T v = base[a * stride]; if (v < best || _isnan(v)) best = v; }
            return best;
        });
    }

    // ---- High-performance MatMul via C++26 np::execution (CPU AVX2+FMA / Intel NPU) ----
    template <NumericType Target = T>
    PreparedMatmulRhs<Target> prepare_matmul_rhs() const {
        assert(ndim() == 2);
        PreparedMatmulRhs<Target> p;
        p.rows = shape[0]; p.cols = shape[1];
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        p.dense_rhs.resize(size());
        if constexpr (std::is_same_v<Target, T>) std::copy_n(ptr, size(), p.dense_rhs.data());
        else for (std::size_t i = 0; i < size(); ++i) p.dense_rhs[i] = static_cast<Target>(ptr[i]);
        p.transposed_rhs.resize(size());
        transpose_dense_into(p.dense_rhs.data(), p.transposed_rhs.data(), p.rows, p.cols, bandwidth_threads);
        return p;
    }

    template <NumericType U>
    Mat<T> matmul(const Mat<U>& rhs) const {
        assert(ndim() == 2 && rhs.ndim() == 2 && shape[1] == rhs.shape[0]);
        Mat<T> out = Mat<T>::uninitialized(std::array<std::size_t, 2>{shape[0], rhs.shape[1]}, precision_mode);
        matmul_into(rhs, out);
        return out;
    }

    Mat<T> matmul(const PreparedMatmulRhs<T>& rhs) const {
        assert(ndim() == 2 && shape[1] == rhs.rows);
        Mat<T> out = Mat<T>::uninitialized(std::array<std::size_t, 2>{shape[0], rhs.cols}, precision_mode);
        matmul_into(rhs, out);
        return out;
    }

    // Heterogeneous C++26 execution scheduler dispatch: CPU / Intel NPU / GPU.
    template <execution::scheduler Sch, NumericType U>
    Mat<T> matmul(Sch sch, const Mat<U>& rhs) const {
        assert(ndim() == 2 && rhs.ndim() == 2 && shape[1] == rhs.shape[0]);
        const std::size_t m = shape[0], k = shape[1], n = rhs.shape[1];
        std::vector<T> ta; const T* a = get_data_ptr(ta);
        std::vector<U> tb; const U* b_raw = rhs.get_data_ptr(tb);
        std::vector<T> b_cast;
        const T* b = nullptr;
        if constexpr (std::is_same_v<T, U>) b = b_raw;
        else {
            b_cast.resize(k * n);
            for (std::size_t i = 0; i < k * n; ++i) b_cast[i] = static_cast<T>(b_raw[i]);
            b = b_cast.data();
        }
        Mat<T> out = Mat<T>::uninitialized(std::array<std::size_t, 2>{m, n}, precision_mode);
        execution::execute_matmul(sch, a, b, out.dense_data.data(), m, k, n);
        return out;
    }

    template <NumericType U>
    void matmul_into(const Mat<U>& rhs, Mat<T>& out) const {
        MatmulWorkspace<T> ws;
        matmul_into(rhs, out, ws);
    }

    void matmul_into(const PreparedMatmulRhs<T>& rhs, Mat<T>& out) const {
        assert(ndim() == 2 && shape[1] == rhs.rows);
        const std::size_t m = shape[0], k = shape[1], n = rhs.cols;
        if (&out == this) {
            Mat<T> tmp = matmul(rhs);
            out = std::move(tmp);
            return;
        }
        std::vector<T> ta;
        const T* a = get_data_ptr(ta);
        out.shape = {m, n}; out.is_sparse = false; out.sparse_data = CSRMatrix<T>();
        out.precision_mode = precision_mode;
        out.dense_data.resize(m * n);
        execution::cpu_gemm(a, rhs.dense_rhs.data(), out.dense_data.data(), m, k, n, matmul_threads);
    }

    template <NumericType U>
    void matmul_into(const Mat<U>& rhs, Mat<T>& out, MatmulWorkspace<T>& ws) const {
        assert(ndim() == 2 && rhs.ndim() == 2 && shape[1] == rhs.shape[0]);
        const std::size_t m = shape[0], k = shape[1], n = rhs.shape[1];
        if (static_cast<const void*>(&out) == static_cast<const void*>(this) ||
            static_cast<const void*>(&out) == static_cast<const void*>(&rhs)) {
            Mat<T> tmp;
            matmul_into(rhs, tmp, ws);
            out = std::move(tmp);
            return;
        }
        if (is_sparse && rhs.is_sparse) {
            if constexpr (std::is_same_v<T, U>) {
                out.shape = {m, n}; out.dense_data.clear();
                out.sparse_data = csr_matmul(sparse_data, rhs.sparse_data);
                out.is_sparse = true;
                return;
            }
        }
        std::vector<T> ta; const T* a = get_data_ptr(ta);
        std::vector<U> tb; const U* b_raw = rhs.get_data_ptr(tb);
        out.shape = {m, n}; out.is_sparse = false; out.sparse_data = CSRMatrix<T>();
        out.precision_mode = precision_mode;
        out.dense_data.resize(m * n);

        const T* b_ptr = nullptr;
        if constexpr (std::is_same_v<T, U>) {
            b_ptr = b_raw;
        } else {
            ws.rhs_cast.resize(k * n);
            for (std::size_t i = 0; i < k * n; ++i) ws.rhs_cast[i] = static_cast<T>(b_raw[i]);
            b_ptr = ws.rhs_cast.data();
        }
        execution::cpu_gemm(a, b_ptr, out.dense_data.data(), m, k, n, matmul_threads);
    }

    // ---- SIMD + parallel dot product ----
    template <NumericType U>
    T dot(const Mat<U>& rhs) const {
        assert(ndim() == 1 && rhs.ndim() == 1 && size() == rhs.size());
        std::vector<T> ta; const T* a = get_data_ptr(ta);
        std::vector<U> tb; const U* b = rhs.get_data_ptr(tb);
        const std::size_t n = size();
        if constexpr (std::is_same_v<T, U>) {
            return parallel_reduce_chunks<T>(n, 1 << 18, T(0), [&](std::size_t s, std::size_t e) {
                return dot_unrolled(a + s, b + s, e - s);
            }, dot_threads);
        } else {
            return parallel_reduce_chunks<T>(n, 1 << 18, T(0), [&](std::size_t s, std::size_t e) {
                T acc = T(0);
                for (std::size_t i = s; i < e; ++i) acc += a[i] * static_cast<T>(b[i]);
                return acc;
            }, dot_threads);
        }
    }

    // ---- In-place arithmetic operators ----
#define NP_MAT_ASSIGN(OP, S_FN, D_FN, EXPR_OP) \
    template <NumericType K> Mat& operator OP##=(const K& v) { \
        if (is_sparse) to_dense(); \
        MatElementwiseKernel::S_FN(dense_data.data(), static_cast<T>(v), size()); \
        return *this; \
    } \
    template <LazyArrayExpr Expr> Mat& operator OP##=(const Expr& rhs) { \
        apply_broadcast_inplace(rhs, \
            [](T* l, const T* r, std::size_t n) { MatElementwiseKernel::D_FN(l, r, l, n); }, \
            [](const T& l, const T& r) { return l EXPR_OP r; }); \
        return *this; \
    }
    NP_MAT_ASSIGN(+, add_scalar_inplace, add, +)
    NP_MAT_ASSIGN(-, sub_scalar_inplace, sub, -)
    NP_MAT_ASSIGN(*, mul_scalar_inplace, mul, *)
    NP_MAT_ASSIGN(/, div_scalar_inplace, div, /)
#undef NP_MAT_ASSIGN

    // ---- Unary math (contiguous + parallel) ----
    Mat<T> abs() const {
        return unary_map<T>([](const T& v) {
            if constexpr (std::is_same_v<T, Complex>) return T(abs_value(v));
            else return static_cast<T>(abs_value(v));
        });
    }
    Mat<T> square() const { return unary_map<T>([](const T& v) { return v * v; }); }
    Mat<T> sqrt() const { return unary_map<T>([](const T& v) { return sqrt_value(v); }); }
    Mat<T> exp() const { return unary_map<T>([](const T& v) { return exp_value(v); }); }
    Mat<T> log() const { return unary_map<T>([](const T& v) { return log_value(v); }); }
    Mat<T> sin() const { return unary_map<T>([](const T& v) { return sin_value(v); }); }
    Mat<T> cos() const { return unary_map<T>([](const T& v) { return cos_value(v); }); }
    Mat<T> tan() const { return unary_map<T>([](const T& v) { return tan_value(v); }); }
    Mat<T> power(T e) const { return unary_map<T>([e](const T& v) { return pow_value(v, e); }); }

    // ---- FFT / IFFT / Inverse (with partial pivoting) ----
    Mat<Complex> fft() const {
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        std::vector<Complex> x(ptr, ptr + size());
        fft_1d_radix2_inplace(x, 1.0);
        Mat<Complex> res = Mat<Complex>::uninitialized(std::array<std::size_t, 1>{x.size()});
        std::copy(x.begin(), x.end(), res.dense_data.begin());
        return res;
    }

    Mat<Complex> ifft() const {
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        std::vector<Complex> x(size());
        for (std::size_t i = 0; i < size(); ++i) x[i] = conj_value(static_cast<Complex>(ptr[i]));
        fft_1d_radix2_inplace(x, 1.0);
        Mat<Complex> res = Mat<Complex>::uninitialized(std::array<std::size_t, 1>{x.size()});
        const double inv_n = x.empty() ? 1.0 : 1.0 / static_cast<double>(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) res.dense_data[i] = conj_value(x[i]) * inv_n;
        return res;
    }

    Mat<T> inv() const {
        assert(ndim() == 2 && shape[0] == shape[1]);
        const std::size_t n = shape[0];
        if (n == 0) return Mat<T>::uninitialized(std::array<std::size_t, 2>{0, 0}, precision_mode);
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        std::vector<T> aug(n * 2 * n, T(0));
        for (std::size_t i = 0; i < n; ++i) {
            std::copy_n(ptr + i * n, n, aug.data() + i * 2 * n);
            aug[i * 2 * n + n + i] = T(1);
        }
        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot = k;
            double best = abs_value(aug[k * 2 * n + k]);
            for (std::size_t i = k + 1; i < n; ++i) {
                const double c = abs_value(aug[i * 2 * n + k]);
                if (c > best) { best = c; pivot = i; }
            }
            if (pivot != k) {
                for (std::size_t j = 0; j < 2 * n; ++j) std::swap(aug[k * 2 * n + j], aug[pivot * 2 * n + j]);
            }
            const T div = aug[k * 2 * n + k];
            assert(abs_value(div) > 0.0);
            for (std::size_t j = k; j < 2 * n; ++j) aug[k * 2 * n + j] /= div;
            for (std::size_t i = 0; i < n; ++i) {
                if (i == k) continue;
                const T f = aug[i * 2 * n + k];
                for (std::size_t j = k; j < 2 * n; ++j) aug[i * 2 * n + j] -= f * aug[k * 2 * n + j];
            }
        }
        Mat<T> res = Mat<T>::uninitialized(std::array<std::size_t, 2>{n, n}, precision_mode);
        for (std::size_t i = 0; i < n; ++i) std::copy_n(aug.data() + i * 2 * n + n, n, res.dense_data.data() + i * n);
        return res;
    }

    // ---- Factories & utilities ----
    template <std::size_t Rank> static Mat zeros(const std::array<std::size_t, Rank>& s) { return Mat(s, T(0)); }
    template <std::size_t Rank> static Mat ones(const std::array<std::size_t, Rank>& s) { return Mat(s, T(1)); }
    static Mat eye(std::size_t n) {
        Mat r(std::array<std::size_t, 2>{n, n}, T(0));
        for (std::size_t i = 0; i < n; ++i) r.dense_data[i * n + i] = T(1);
        return r;
    }
    static Mat arange(T start, T stop, T step = T(1)) {
        const double st = real_component(step);
        assert(st != 0.0);
        const double span = (real_component(stop) - real_component(start)) / st;
        const std::size_t count = span <= 0.0 ? 0 : static_cast<std::size_t>(std::ceil(span - 1e-12));
        Mat r = Mat::uninitialized(std::array<std::size_t, 1>{count});
        for (std::size_t i = 0; i < count; ++i) r.dense_data[i] = start + static_cast<T>(i) * step;
        return r;
    }
    static Mat linspace(T start, T stop, std::size_t num = 50) {
        Mat r = Mat::uninitialized(std::array<std::size_t, 1>{num});
        const T step = num <= 1 ? T(0) : (stop - start) / static_cast<T>(num - 1);
        for (std::size_t i = 0; i < num; ++i) r.dense_data[i] = start + static_cast<T>(i) * step;
        return r;
    }
    template <NumericType U>
    static Mat concatenate(const Mat<U>& a, const Mat<U>& b, int axis = 0) {
        assert(a.ndim() == 2 && b.ndim() == 2 && (axis == 0 || axis == 1));
        std::vector<U> ta, tb;
        const U* pa = a.get_data_ptr(ta);
        const U* pb = b.get_data_ptr(tb);
        const std::size_t m = a.shape[0], n = a.shape[1];
        if (axis == 0) {
            assert(n == b.shape[1]);
            Mat r = Mat::uninitialized(std::array<std::size_t, 2>{m + b.shape[0], n});
            for (std::size_t i = 0; i < m * n; ++i) r.dense_data[i] = static_cast<T>(pa[i]);
            for (std::size_t i = 0; i < b.size(); ++i) r.dense_data[m * n + i] = static_cast<T>(pb[i]);
            return r;
        }
        assert(m == b.shape[0]);
        const std::size_t p = b.shape[1];
        Mat r = Mat::uninitialized(std::array<std::size_t, 2>{m, n + p});
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) r.dense_data[i * (n + p) + j] = static_cast<T>(pa[i * n + j]);
            for (std::size_t j = 0; j < p; ++j) r.dense_data[i * (n + p) + n + j] = static_cast<T>(pb[i * p + j]);
        }
        return r;
    }
    static Mat full(const std::vector<std::size_t>& s, T v) { return Mat(s, v); }
    static Mat zeros_like(const Mat& o) { return Mat(o.shape, T(0)); }
    static Mat ones_like(const Mat& o) { return Mat(o.shape, T(1)); }
    static Mat full_like(const Mat& o, T v) { return Mat(o.shape, v); }
    static Mat vstack(const Mat& a, const Mat& b) { return concatenate(a, b, 0); }
    static Mat hstack(const Mat& a, const Mat& b) { return concatenate(a, b, 1); }

    static Mat where(const Mat<bool>& cond, const Mat& x, const Mat& y) {
        const auto os = broadcast_shape(cond.shape, broadcast_shape(x.shape, y.shape));
        const auto ost = compute_strides(os), cst = compute_strides(cond.shape), xst = compute_strides(x.shape), yst = compute_strides(y.shape);
        Mat out = Mat::uninitialized(os);
        for (std::size_t i = 0; i < out.size(); ++i) {
            const std::size_t ci = broadcast_offset(i, os, ost, cond.shape, cst);
            const std::size_t xi = broadcast_offset(i, os, ost, x.shape, xst);
            const std::size_t yi = broadcast_offset(i, os, ost, y.shape, yst);
            out.dense_data[i] = cond[ci] ? x[xi] : y[yi];
        }
        return out;
    }
    static Mat<std::size_t> where(const Mat<bool>& cond) {
        std::vector<std::size_t> coords;
        const std::size_t d = cond.ndim();
        for (std::size_t i = 0; i < cond.size(); ++i) {
            if (!cond[i]) continue;
            const auto u = unravel_index(i, cond.shape);
            coords.insert(coords.end(), u.begin(), u.end());
        }
        Mat<std::size_t> out(std::vector<std::size_t>{d == 0 ? 0 : coords.size() / d, d});
        out.dense_data.assign(coords.begin(), coords.end());
        return out;
    }
    static Mat<std::size_t> where(const Mat<bool>& cond, std::size_t axis) {
        assert(axis < cond.ndim());
        std::vector<std::size_t> coords;
        for (std::size_t i = 0; i < cond.size(); ++i) if (cond[i]) coords.push_back(unravel_index(i, cond.shape)[axis]);
        Mat<std::size_t> out(std::vector<std::size_t>{coords.size()});
        out.dense_data.assign(coords.begin(), coords.end());
        return out;
    }

    template <class Pred>
    Mat<T>& map(Pred&& pred) {
        if (is_sparse) to_dense();
        parallel_for_chunks(size(), 1 << 17, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) dense_data[i] = pred(dense_data[i]);
        }, bandwidth_threads);
        return *this;
    }
    Mat<T> clip(T lo, T hi) const { return unary_map<T>([lo, hi](const T& v) { return std::clamp(v, lo, hi); }); }
    Mat<bool> isnan() const { return unary_map<bool>([](const T& v) { return _isnan(v); }); }
    Mat<bool> isinf() const { return unary_map<bool>([](const T& v) { return _isinf(v); }); }
    Mat<T> fillna(T val) const { return unary_map<T>([val](const T& v) { return (_isnan(v) || _isinf(v)) ? val : v; }); }
    Mat<T> fillna_mean() const {
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        T m = T(0); std::size_t cnt = 0;
        for (std::size_t i = 0; i < size(); ++i) if (!_isnan(ptr[i]) && !_isinf(ptr[i])) { m += ptr[i]; ++cnt; }
        return fillna(cnt > 0 ? (m / static_cast<T>(cnt)) : T(0));
    }

    template <std::size_t Rank> static Mat rand(const std::array<std::size_t, Rank>& s) {
        Mat r = Mat::uninitialized(s); for (auto& v : r.dense_data) v = RNG::global().rand<T>(); return r;
    }
    template <std::size_t Rank> static Mat randn(const std::array<std::size_t, Rank>& s) {
        Mat r = Mat::uninitialized(s); for (auto& v : r.dense_data) v = RNG::global().randn<T>(); return r;
    }
    template <std::size_t Rank, NumericType IntType> static Mat randint(IntType lo, IntType hi, const std::array<std::size_t, Rank>& s) {
        Mat r = Mat::uninitialized(s); for (auto& v : r.dense_data) v = static_cast<T>(RNG::global().randint<IntType>(lo, hi)); return r;
    }

private:
    template <class OutT, class Fn>
    Mat<OutT> unary_map(Fn&& fn) const {
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        Mat<OutT> out = Mat<OutT>::uninitialized(shape, precision_mode);
        parallel_for_chunks(size(), 1 << 17, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) out.dense_data[i] = fn(ptr[i]);
        }, bandwidth_threads);
        return out;
    }

    template <class OutT, class ReduceFn>
    Mat<OutT> reduce_axis(std::size_t axis, ReduceFn&& reducer) const {
        assert(axis < ndim());
        std::vector<T> tmp;
        const T* ptr = get_data_ptr(tmp);
        const std::size_t dim = ndim(), axis_sz = shape[axis];
        std::size_t pre = 1, post = 1;
        for (std::size_t i = 0; i < axis; ++i) pre *= shape[i];
        for (std::size_t i = axis + 1; i < dim; ++i) post *= shape[i];
        std::vector<std::size_t> os;
        for (std::size_t i = 0; i < dim; ++i) if (i != axis) os.push_back(shape[i]);
        if (os.empty()) os = {1};
        Mat<OutT> out = Mat<OutT>::uninitialized(os, precision_mode);
        parallel_for_chunks(pre * post, 1 << 14, [&](std::size_t b, std::size_t e) {
            for (std::size_t idx = b; idx < e; ++idx) {
                const std::size_t p = idx / post, q = idx % post;
                out.dense_data[idx] = reducer(ptr + p * axis_sz * post + q, axis_sz, post);
            }
        }, reduction_threads);
        return out;
    }

    template <LazyArrayExpr Expr, class DenseKernel, class BinaryOp>
    void apply_broadcast_inplace(const Expr& rhs, DenseKernel dk, BinaryOp op) {
        if (is_sparse) to_dense();
        const auto& rs = rhs.shape_vec();
        assert(broadcast_shape(shape, rs) == shape);
        if (rs == shape) {
            if constexpr (is_mat_v<Expr> && std::is_same_v<typename std::decay_t<Expr>::value_type, T>) {
                if (!rhs.is_sparse) { dk(dense_data.data(), rhs.dense_data.data(), size()); return; }
            }
            parallel_for_chunks(size(), 1 << 17, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) dense_data[i] = op(dense_data[i], static_cast<T>(rhs.eval_at(i)));
            }, bandwidth_threads);
            return;
        }
        const auto ost = compute_strides(shape), rst = compute_strides(rs);
        parallel_for_chunks(size(), 1 << 17, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                dense_data[i] = op(dense_data[i], static_cast<T>(rhs.eval_at(broadcast_offset(i, shape, ost, rs, rst))));
            }
        }, bandwidth_threads);
    }

    template <LazyArrayExpr Expr>
    void assign_from_expr(const Expr& expr) {
        const auto new_shape = expr.shape_vec();
        const std::size_t total = expr.size();
        DenseStorage next(total);
        bool done = false;
        if constexpr (requires { expr.try_eval_dense_into(next.data()); }) {
            done = expr.try_eval_dense_into(next.data());
        }
        if (!done) {
            parallel_for_chunks(total, 1 << 17, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) next[i] = static_cast<T>(expr.eval_at(i));
            }, bandwidth_threads);
        }
        shape = new_shape;
        is_sparse = false;
        sparse_data = CSRMatrix<T>();
        dense_data = std::move(next);
    }
};

// ============================================================================
// 10. Non-owning MatView<T> (merged from mat_view.hpp, all view bugs fixed)
// ============================================================================

export template <class T>
    requires NumericType<std::remove_const_t<T>>
class MatView {
public:
    using value_type = std::remove_const_t<T>;
    using element_type = T;

    MatView() = default;

    MatView(std::span<T> data, std::vector<std::size_t> shape, std::vector<std::ptrdiff_t> strides = {})
        : _data(data), _shape(std::move(shape)), _strides(std::move(strides)) {
        if (_strides.empty()) _strides = row_major_strides(_shape);
        assert(_strides.size() == _shape.size());
        for (std::ptrdiff_t s : _strides) assert(s >= 0);
        assert(_data.size() >= required_span_size());
    }

    explicit MatView(Mat<value_type>& owner) requires (!std::is_const_v<T>)
        : _data(owner.data_span()), _shape(owner.shape), _strides(row_major_strides(owner.shape)) {
        assert(_data.size() >= required_span_size());
    }

    explicit MatView(const Mat<value_type>& owner) requires (std::is_const_v<T>)
        : _data(owner.data_span()), _shape(owner.shape), _strides(row_major_strides(owner.shape)) {
        assert(_data.size() >= required_span_size());
    }

    std::span<T> data() const noexcept { return _data; }
    const std::vector<std::size_t>& shape() const noexcept { return _shape; }
    const std::vector<std::ptrdiff_t>& strides() const noexcept { return _strides; }
    std::size_t ndim() const noexcept { return _shape.size(); }
    std::size_t size() const noexcept { return shape_product(_shape); }

    bool is_contiguous() const noexcept {
        if (size() == 0) return true;
        std::ptrdiff_t expected = 1;
        for (std::size_t i = _shape.size(); i-- > 0;) {
            if (_shape[i] != 1) {
                if (_strides[i] != expected) return false;
                expected *= static_cast<std::ptrdiff_t>(_shape[i]);
            }
        }
        return true;
    }

    T& operator[](std::size_t idx) const { return _data[static_cast<std::size_t>(flat_offset(idx))]; }
    T& at(const std::vector<std::size_t>& c) const { return _data[static_cast<std::size_t>(coord_offset(c))]; }
    T& operator()(std::size_t r, std::size_t c) const {
        assert(ndim() == 2 && r < _shape[0] && c < _shape[1]);
        return _data[static_cast<std::size_t>(static_cast<std::ptrdiff_t>(r) * _strides[0] +
            static_cast<std::ptrdiff_t>(c) * _strides[1])];
    }

    MatView subview(const std::vector<std::size_t>& offsets, const std::vector<std::size_t>& new_shape) const {
        assert(offsets.size() == _shape.size() && new_shape.size() == _shape.size());
        std::ptrdiff_t off = 0;
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            assert(offsets[i] <= _shape[i] && offsets[i] + new_shape[i] <= _shape[i]);
            off += static_cast<std::ptrdiff_t>(offsets[i]) * _strides[i];
        }
        if (shape_product(new_shape) == 0) return MatView(std::span<T>{}, new_shape, _strides);
        return MatView(_data.subspan(static_cast<std::size_t>(off)), new_shape, _strides);
    }

    MatView slice(std::size_t start, std::size_t stop, std::size_t step = 1) const {
        assert(ndim() == 1 && step > 0 && start <= stop && stop <= _shape[0]);
        const std::size_t count = (stop - start + step - 1) / step;
        const std::ptrdiff_t new_stride = _strides[0] * static_cast<std::ptrdiff_t>(step);
        if (count == 0) return MatView(std::span<T>{}, {0}, {new_stride});
        const std::size_t off = start * static_cast<std::size_t>(_strides[0]);
        return MatView(_data.subspan(off), {count}, {new_stride});
    }

    MatView transpose() const {
        assert(ndim() == 2);
        return MatView(_data, {_shape[1], _shape[0]}, {_strides[1], _strides[0]});
    }

    Mat<value_type> to_owned() const {
        Mat<value_type> out = Mat<value_type>::uninitialized(_shape);
        const std::size_t n = size();
        if (n == 0) return out;
        if (is_contiguous()) {
            std::copy_n(_data.data(), n, out.dense_data.data());
        } else {
            for (std::size_t i = 0; i < n; ++i) out.dense_data[i] = (*this)[i];
        }
        return out;
    }

private:
    static std::vector<std::ptrdiff_t> row_major_strides(const std::vector<std::size_t>& s) {
        std::vector<std::ptrdiff_t> st(s.size(), 1);
        std::ptrdiff_t cur = 1;
        for (std::size_t i = s.size(); i-- > 0;) { st[i] = cur; cur *= static_cast<std::ptrdiff_t>(s[i]); }
        return st;
    }

    std::size_t required_span_size() const noexcept {
        if (size() == 0) return 0;
        std::ptrdiff_t last = 0;
        for (std::size_t i = 0; i < _shape.size(); ++i) {
            if (_shape[i] > 1) last += static_cast<std::ptrdiff_t>(_shape[i] - 1) * _strides[i];
        }
        return static_cast<std::size_t>(last) + 1;
    }

    std::ptrdiff_t coord_offset(const std::vector<std::size_t>& c) const {
        assert(c.size() == _shape.size());
        std::ptrdiff_t off = 0;
        for (std::size_t i = 0; i < c.size(); ++i) { assert(c[i] < _shape[i]); off += static_cast<std::ptrdiff_t>(c[i]) * _strides[i]; }
        return off;
    }

    std::ptrdiff_t flat_offset(std::size_t idx) const {
        assert(idx < size());
        if (_shape.size() == 1) return static_cast<std::ptrdiff_t>(idx) * _strides[0];
        if (is_contiguous()) return static_cast<std::ptrdiff_t>(idx);
        std::ptrdiff_t off = 0;
        std::size_t rem = idx;
        for (std::size_t i = _shape.size(); i-- > 0;) {
            off += static_cast<std::ptrdiff_t>(rem % _shape[i]) * _strides[i];
            rem /= _shape[i];
        }
        return off;
    }

    std::span<T> _data;
    std::vector<std::size_t> _shape;
    std::vector<std::ptrdiff_t> _strides;
};

// ============================================================================
// 11. Operators
// ============================================================================

export template <LazyArrayExpr L, LazyArrayExpr R> requires std::is_same_v<typename L::value_type, typename R::value_type>
auto operator+(const L& l, const R& r) { return BinaryExpr<L, R, AddOp>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> requires std::is_same_v<typename L::value_type, typename R::value_type>
auto operator-(const L& l, const R& r) { return BinaryExpr<L, R, SubOp>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> requires std::is_same_v<typename L::value_type, typename R::value_type>
auto operator*(const L& l, const R& r) { return BinaryExpr<L, R, MulOp>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> requires std::is_same_v<typename L::value_type, typename R::value_type>
auto operator/(const L& l, const R& r) { return BinaryExpr<L, R, DivOp>(l, r); }

export template <LazyArrayExpr E, NumericType S> requires std::is_convertible_v<S, typename E::value_type>
auto operator+(const E& e, S s) { return ScalarExpr<E, S, AddOp>(e, s); }
export template <LazyArrayExpr E, NumericType S> requires std::is_convertible_v<S, typename E::value_type>
auto operator-(const E& e, S s) { return ScalarExpr<E, S, SubOp>(e, s); }
export template <LazyArrayExpr E, NumericType S> requires std::is_convertible_v<S, typename E::value_type>
auto operator*(const E& e, S s) { return ScalarExpr<E, S, MulOp>(e, s); }
export template <LazyArrayExpr E, NumericType S> requires std::is_convertible_v<S, typename E::value_type>
auto operator/(const E& e, S s) { return ScalarExpr<E, S, DivOp>(e, s); }

export template <NumericType S, LazyArrayExpr E> requires std::is_convertible_v<S, typename E::value_type>
auto operator+(S s, const E& e) { return LeftScalarExpr<E, S, AddOp>(s, e); }
export template <NumericType S, LazyArrayExpr E> requires std::is_convertible_v<S, typename E::value_type>
auto operator-(S s, const E& e) { return LeftScalarExpr<E, S, SubOp>(s, e); }
export template <NumericType S, LazyArrayExpr E> requires std::is_convertible_v<S, typename E::value_type>
auto operator*(S s, const E& e) { return LeftScalarExpr<E, S, MulOp>(s, e); }
export template <NumericType S, LazyArrayExpr E> requires std::is_convertible_v<S, typename E::value_type>
auto operator/(S s, const E& e) { return LeftScalarExpr<E, S, DivOp>(s, e); }

export template <LazyArrayExpr L, LazyArrayExpr R> auto operator>(const L& l, const R& r) { return BoolBinaryExpr<L, R, CompareOp<CompareKind::greater>>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> auto operator<(const L& l, const R& r) { return BoolBinaryExpr<L, R, CompareOp<CompareKind::less>>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> auto operator>=(const L& l, const R& r) { return BoolBinaryExpr<L, R, CompareOp<CompareKind::greater_equal>>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> auto operator<=(const L& l, const R& r) { return BoolBinaryExpr<L, R, CompareOp<CompareKind::less_equal>>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> auto operator==(const L& l, const R& r) { return BoolBinaryExpr<L, R, CompareOp<CompareKind::equal>>(l, r); }
export template <LazyArrayExpr L, LazyArrayExpr R> auto operator!=(const L& l, const R& r) { return BoolBinaryExpr<L, R, CompareOp<CompareKind::not_equal>>(l, r); }

export template <LazyArrayExpr E, NumericType S> auto operator>(const E& e, S s) { return BoolScalarExpr<E, S, CompareOp<CompareKind::greater>>(e, s); }
export template <LazyArrayExpr E, NumericType S> auto operator<(const E& e, S s) { return BoolScalarExpr<E, S, CompareOp<CompareKind::less>>(e, s); }
export template <LazyArrayExpr E, NumericType S> auto operator>=(const E& e, S s) { return BoolScalarExpr<E, S, CompareOp<CompareKind::greater_equal>>(e, s); }
export template <LazyArrayExpr E, NumericType S> auto operator<=(const E& e, S s) { return BoolScalarExpr<E, S, CompareOp<CompareKind::less_equal>>(e, s); }
export template <LazyArrayExpr E, NumericType S> auto operator==(const E& e, S s) { return BoolScalarExpr<E, S, CompareOp<CompareKind::equal>>(e, s); }
export template <LazyArrayExpr E, NumericType S> auto operator!=(const E& e, S s) { return BoolScalarExpr<E, S, CompareOp<CompareKind::not_equal>>(e, s); }

} // namespace np

#if defined(NP_REQUIRE_WIDE_SIMD)
static_assert(np::SimdTraits<double>::vec_size >= 4,
    "np::Mat SIMD backend is narrower than 128-bit AVX: enable NP_SIMD_ARCH=avx2 (or wider) in CMake.");
#endif

#endif // NP_MATRIX_HPP
