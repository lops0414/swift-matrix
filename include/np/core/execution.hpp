#pragma once
#ifndef NP_EXECUTION_HPP
#define NP_EXECUTION_HPP

// Unified C++26 std::execution (P2300) Senders/Receivers/Scheduler abstraction
// with heterogeneous CPU (persistent thread pool + GotoBLAS AVX2/FMA GEMM),
// Intel NPU (Level Zero ZE_extension_graph + in-driver VCL compiler), and
// GPU (forward-extensible placeholder) backends.
//
// Zero external SDK dependencies: Level Zero (ze_loader.dll / libze_loader.so.1)
// is dynamically loaded at runtime on Intel NPU hosts.

export namespace np::execution {

// ============================================================================
// 1. Backend identity & device info
// ============================================================================

enum class backend_kind : std::uint8_t {
    cpu = 0,
    npu = 1,
    gpu = 2
};

enum class npu_precision : std::uint8_t {
    fp32 = 0,
    fp16 = 1
};

enum class elementwise_op : std::uint8_t {
    add = 0,
    sub = 1,
    mul = 2,
    div = 3
};

struct device_info {
    backend_kind kind = backend_kind::cpu;
    bool available = false;
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t clock_mhz = 0;
    std::uint64_t max_alloc_bytes = 0;
    std::uint16_t compiler_major = 0;
    std::uint16_t compiler_minor = 0;
};

// ============================================================================
// 2. P2300 C++26 std::execution core tags, queries, concepts & CPOs
// ============================================================================

struct receiver_t {};
struct sender_t {};
struct scheduler_t {};
struct operation_state_t {};

struct set_value_t {
    template <class Receiver, class... Args>
    constexpr void operator()(Receiver&& r, Args&&... args) const noexcept {
        std::forward<Receiver>(r).set_value(std::forward<Args>(args)...);
    }
};

struct set_error_t {
    template <class Receiver, class Error>
    constexpr void operator()(Receiver&& r, Error&& err) const noexcept {
        std::forward<Receiver>(r).set_error(std::forward<Error>(err));
    }
};

struct set_stopped_t {
    template <class Receiver>
    constexpr void operator()(Receiver&& r) const noexcept {
        std::forward<Receiver>(r).set_stopped();
    }
};

inline constexpr set_value_t set_value{};
inline constexpr set_error_t set_error{};
inline constexpr set_stopped_t set_stopped{};

struct empty_env {};

struct get_env_t {
    template <class T>
    constexpr decltype(auto) operator()(const T& obj) const noexcept {
        if constexpr (requires { obj.get_env(); }) return obj.get_env();
        else return empty_env{};
    }
};
inline constexpr get_env_t get_env{};

struct get_domain_t {
    template <class Env>
    constexpr auto operator()(const Env& e) const noexcept {
        if constexpr (requires { e.query(*this); }) return e.query(*this);
        else return backend_kind::cpu;
    }
};
inline constexpr get_domain_t get_domain{};

struct get_backend_kind_t {
    template <class T>
    constexpr backend_kind operator()(const T& obj) const noexcept {
        if constexpr (requires { obj.backend(); }) return obj.backend();
        else if constexpr (requires { obj.query(*this); }) return obj.query(*this);
        else return backend_kind::cpu;
    }
};
inline constexpr get_backend_kind_t get_backend_kind{};

struct schedule_t {
    template <class Sch>
        requires requires(Sch&& s) { std::forward<Sch>(s).schedule(); }
    constexpr auto operator()(Sch&& s) const noexcept(noexcept(std::forward<Sch>(s).schedule())) {
        return std::forward<Sch>(s).schedule();
    }
};
inline constexpr schedule_t schedule{};

struct connect_t {
    template <class Sndr, class Rcvr>
        requires requires(Sndr&& s, Rcvr&& r) { std::forward<Sndr>(s).connect(std::forward<Rcvr>(r)); }
    constexpr auto operator()(Sndr&& s, Rcvr&& r) const
        noexcept(noexcept(std::forward<Sndr>(s).connect(std::forward<Rcvr>(r)))) {
        return std::forward<Sndr>(s).connect(std::forward<Rcvr>(r));
    }
};
inline constexpr connect_t connect{};

struct start_t {
    template <class Op>
        requires requires(Op& op) { op.start(); }
    constexpr void operator()(Op& op) const noexcept {
        op.start();
    }
};
inline constexpr start_t start{};

template <class R>
concept receiver = std::derived_from<typename std::remove_cvref_t<R>::receiver_concept, receiver_t> &&
    std::move_constructible<std::remove_cvref_t<R>>;

template <class S>
concept sender = std::derived_from<typename std::remove_cvref_t<S>::sender_concept, sender_t> &&
    std::move_constructible<std::remove_cvref_t<S>>;

template <class Op>
concept operation_state = std::is_object_v<Op> && requires(Op& op) { start(op); };

template <class Sch>
concept scheduler = std::derived_from<typename std::remove_cvref_t<Sch>::scheduler_concept, scheduler_t> &&
    std::copy_constructible<std::remove_cvref_t<Sch>> &&
    std::equality_comparable<std::remove_cvref_t<Sch>> &&
    requires(Sch&& s) {
        { schedule(std::forward<Sch>(s)) } -> sender;
    };

// Pipeable adaptor helper: `sender | adaptor`
template <class Closure>
struct sender_adaptor_closure {
    Closure closure;
};

template <sender Sndr, class Closure>
constexpr auto operator|(Sndr&& s, sender_adaptor_closure<Closure>&& c) {
    return std::move(c.closure)(std::forward<Sndr>(s));
}

template <sender Sndr, class Closure>
constexpr auto operator|(Sndr&& s, const sender_adaptor_closure<Closure>& c) {
    return c.closure(std::forward<Sndr>(s));
}

// ============================================================================
// 3. Persistent low-latency CPU thread pool (zero std::async, deadlock-free)
// ============================================================================

inline std::size_t hardware_threads() noexcept {
    static const std::size_t hw = [] {
        const unsigned n = std::thread::hardware_concurrency();
        return n == 0 ? std::size_t{4} : static_cast<std::size_t>(n);
    }();
    return hw;
}

class thread_pool_engine {
public:
    explicit thread_pool_engine(std::size_t num_threads = hardware_threads())
        : _num_workers(num_threads > 1 ? num_threads - 1 : 0) {
        _workers.reserve(_num_workers);
        for (std::size_t i = 0; i < _num_workers; ++i) {
            _workers.emplace_back([this](std::stop_token st) { worker_loop(st); });
        }
    }

    ~thread_pool_engine() {
        {
            std::lock_guard<std::mutex> lock(_mutex);
            _stopping = true;
            ++_epoch;
        }
        _cv.notify_all();
        for (auto& w : _workers) w.request_stop();
        _workers.clear();
    }

    thread_pool_engine(const thread_pool_engine&) = delete;
    thread_pool_engine& operator=(const thread_pool_engine&) = delete;

    std::size_t thread_count() const noexcept { return _num_workers + 1; }

    template <class Fn>
    void parallel_for_chunks(std::size_t total, std::size_t min_chunk, Fn&& fn, std::size_t max_threads) {
        if (total == 0) return;
        const std::size_t max_t = std::min(max_threads, _num_workers + 1);
        if (total <= min_chunk || max_t <= 1 || _in_worker_thread) {
            fn(std::size_t{0}, total);
            return;
        }
        const std::size_t tasks = std::min(max_t, (total + min_chunk - 1) / min_chunk);
        if (tasks <= 1) {
            fn(std::size_t{0}, total);
            return;
        }
        // Only one top-level parallel dispatch runs across the shared pool at a time;
        // nested or concurrent callers execute inline to avoid oversubscription or deadlock.
        if (_busy.exchange(true, std::memory_order_acquire)) {
            fn(std::size_t{0}, total);
            return;
        }

        const std::size_t chunk = (total + tasks - 1) / tasks;
        const std::size_t worker_tasks = tasks - 1;
        auto invoker = +[](void* ctx, std::size_t tid, std::size_t chunk_sz, std::size_t tot) {
            const std::size_t begin = tid * chunk_sz;
            if (begin < tot) {
                const std::size_t end = std::min(begin + chunk_sz, tot);
                (*static_cast<std::remove_reference_t<Fn>*>(ctx))(begin, end);
            }
        };

        std::exception_ptr first_error;
        std::mutex error_mutex;

        {
            std::lock_guard<std::mutex> lock(_mutex);
            _job_fn = invoker;
            _job_ctx = static_cast<void*>(std::addressof(fn));
            _job_chunk = chunk;
            _job_total = total;
            _job_tasks = tasks;
            _job_error = &first_error;
            _job_error_mutex = &error_mutex;
            _next_task.store(1, std::memory_order_relaxed);
            _remaining.store(worker_tasks, std::memory_order_release);
            ++_epoch;
        }
        _cv.notify_all();

        // Calling thread executes chunk 0 immediately and helps drain remaining chunks.
        try {
            fn(std::size_t{0}, std::min(chunk, total));
        } catch (...) {
            std::lock_guard<std::mutex> elock(error_mutex);
            if (!first_error) first_error = std::current_exception();
        }

        // Wait for worker tasks with short adaptive spin before yielding.
        int spins = 0;
        while (_remaining.load(std::memory_order_acquire) != 0) {
            if (++spins < 256) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                _mm_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }

        _busy.store(false, std::memory_order_release);
        if (first_error) std::rethrow_exception(first_error);
    }

    template <class Fn>
    void enqueue_detached(Fn&& fn) {
        // Lightweight single-task execution on worker if available, else inline.
        fn();
    }

private:
    static inline thread_local bool _in_worker_thread = false;

    void worker_loop(std::stop_token st) {
        _in_worker_thread = true;
        std::uint64_t seen_epoch = 0;
        while (!st.stop_requested()) {
            // Brief spin for back-to-back matrix/BLAS calls before sleeping.
            bool woke = false;
            for (int spin = 0; spin < 512; ++spin) {
                if (_epoch.load(std::memory_order_acquire) != seen_epoch) {
                    woke = true;
                    break;
                }
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                _mm_pause();
#endif
            }
            if (!woke) {
                std::unique_lock<std::mutex> lock(_mutex);
                _cv.wait(lock, [&] {
                    return _stopping || st.stop_requested() || _epoch.load(std::memory_order_relaxed) != seen_epoch;
                });
                if (_stopping || st.stop_requested()) break;
            }
            const std::uint64_t cur = _epoch.load(std::memory_order_acquire);
            if (cur == seen_epoch) continue;
            seen_epoch = cur;
            if (_stopping) break;

            const std::size_t tasks = _job_tasks;
            while (true) {
                const std::size_t tid = _next_task.fetch_add(1, std::memory_order_relaxed);
                if (tid >= tasks) break;
                try {
                    _job_fn(_job_ctx, tid, _job_chunk, _job_total);
                } catch (...) {
                    std::lock_guard<std::mutex> elock(*_job_error_mutex);
                    if (!*_job_error) *_job_error = std::current_exception();
                }
                _remaining.fetch_sub(1, std::memory_order_release);
            }
        }
        _in_worker_thread = false;
    }

    std::size_t _num_workers = 0;
    std::vector<std::jthread> _workers;
    std::mutex _mutex;
    std::condition_variable _cv;
    bool _stopping = false;
    std::atomic<bool> _busy{false};
    std::atomic<std::uint64_t> _epoch{0};
    std::atomic<std::size_t> _next_task{0};
    std::atomic<std::size_t> _remaining{0};

    void (*_job_fn)(void*, std::size_t, std::size_t, std::size_t) = nullptr;
    void* _job_ctx = nullptr;
    std::size_t _job_chunk = 0;
    std::size_t _job_total = 0;
    std::size_t _job_tasks = 0;
    std::exception_ptr* _job_error = nullptr;
    std::mutex* _job_error_mutex = nullptr;
};

inline thread_pool_engine& global_cpu_pool() {
    static thread_pool_engine pool(hardware_threads());
    return pool;
}

// ============================================================================
// 4. High-performance CPU AVX2+FMA / AVX-512 GotoBLAS GEMM micro-kernels
// ============================================================================

inline void* aligned_scratch_alloc(std::vector<std::uint8_t>& storage, std::size_t bytes) {
    const std::size_t needed = bytes + 64;
    if (storage.size() < needed) storage.resize(needed);
    std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(storage.data());
    std::uintptr_t aligned = (addr + 63u) & ~std::uintptr_t(63u);
    return reinterpret_cast<void*>(aligned);
}

#if defined(__AVX2__)
// Pack kc x nr panel of B (row-major, ldb) into contiguous nr-wide micro-panel.
inline void pack_b_f64_nr8(const double* B, std::size_t ldb, double* dst, std::size_t kc, std::size_t nc) noexcept {
    constexpr std::size_t NR = 8;
    std::size_t j = 0;
    for (; j + NR <= nc; j += NR) {
        double* p = dst + j * kc;
        for (std::size_t k = 0; k < kc; ++k) {
            const double* b = B + k * ldb + j;
            _mm256_store_pd(p, _mm256_loadu_pd(b));
            _mm256_store_pd(p + 4, _mm256_loadu_pd(b + 4));
            p += NR;
        }
    }
    if (j < nc) {
        const std::size_t rem = nc - j;
        double* p = dst + j * kc;
        for (std::size_t k = 0; k < kc; ++k) {
            const double* b = B + k * ldb + j;
            for (std::size_t jj = 0; jj < rem; ++jj) p[jj] = b[jj];
            for (std::size_t jj = rem; jj < NR; ++jj) p[jj] = 0.0;
            p += NR;
        }
    }
}

// Pack mc x kc panel of A (row-major, lda) into contiguous mr-wide micro-panels (MR = 6).
inline void pack_a_f64_mr6(const double* A, std::size_t lda, double* dst, std::size_t mc, std::size_t kc) noexcept {
    constexpr std::size_t MR = 6;
    std::size_t i = 0;
    for (; i + MR <= mc; i += MR) {
        double* p = dst + i * kc;
        const double* r0 = A + (i + 0) * lda;
        const double* r1 = A + (i + 1) * lda;
        const double* r2 = A + (i + 2) * lda;
        const double* r3 = A + (i + 3) * lda;
        const double* r4 = A + (i + 4) * lda;
        const double* r5 = A + (i + 5) * lda;
        for (std::size_t k = 0; k < kc; ++k) {
            p[0] = r0[k]; p[1] = r1[k]; p[2] = r2[k];
            p[3] = r3[k]; p[4] = r4[k]; p[5] = r5[k];
            p += MR;
        }
    }
    if (i < mc) {
        const std::size_t rem = mc - i;
        double* p = dst + i * kc;
        for (std::size_t k = 0; k < kc; ++k) {
            for (std::size_t ii = 0; ii < rem; ++ii) p[ii] = A[(i + ii) * lda + k];
            for (std::size_t ii = rem; ii < MR; ++ii) p[ii] = 0.0;
            p += MR;
        }
    }
}

// 6x8 AVX2+FMA register-blocked micro-kernel: 12 YMM accumulators, 0 spills, 4x K-unrolled.
inline void ukernel_6x8_f64(std::size_t kc, const double* __restrict ap, const double* __restrict bp,
    double* __restrict C, std::size_t ldc, bool zero_c) noexcept {
    __m256d c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (zero_c) {
        c00 = _mm256_setzero_pd(); c01 = _mm256_setzero_pd();
        c10 = _mm256_setzero_pd(); c11 = _mm256_setzero_pd();
        c20 = _mm256_setzero_pd(); c21 = _mm256_setzero_pd();
        c30 = _mm256_setzero_pd(); c31 = _mm256_setzero_pd();
        c40 = _mm256_setzero_pd(); c41 = _mm256_setzero_pd();
        c50 = _mm256_setzero_pd(); c51 = _mm256_setzero_pd();
    } else {
        c00 = _mm256_loadu_pd(C + 0 * ldc);     c01 = _mm256_loadu_pd(C + 0 * ldc + 4);
        c10 = _mm256_loadu_pd(C + 1 * ldc);     c11 = _mm256_loadu_pd(C + 1 * ldc + 4);
        c20 = _mm256_loadu_pd(C + 2 * ldc);     c21 = _mm256_loadu_pd(C + 2 * ldc + 4);
        c30 = _mm256_loadu_pd(C + 3 * ldc);     c31 = _mm256_loadu_pd(C + 3 * ldc + 4);
        c40 = _mm256_loadu_pd(C + 4 * ldc);     c41 = _mm256_loadu_pd(C + 4 * ldc + 4);
        c50 = _mm256_loadu_pd(C + 5 * ldc);     c51 = _mm256_loadu_pd(C + 5 * ldc + 4);
    }

    auto step = [&]() noexcept {
        const __m256d b0 = _mm256_load_pd(bp);
        const __m256d b1 = _mm256_load_pd(bp + 4);
        __m256d a;
        a = _mm256_broadcast_sd(ap + 0); c00 = _mm256_fmadd_pd(a, b0, c00); c01 = _mm256_fmadd_pd(a, b1, c01);
        a = _mm256_broadcast_sd(ap + 1); c10 = _mm256_fmadd_pd(a, b0, c10); c11 = _mm256_fmadd_pd(a, b1, c11);
        a = _mm256_broadcast_sd(ap + 2); c20 = _mm256_fmadd_pd(a, b0, c20); c21 = _mm256_fmadd_pd(a, b1, c21);
        a = _mm256_broadcast_sd(ap + 3); c30 = _mm256_fmadd_pd(a, b0, c30); c31 = _mm256_fmadd_pd(a, b1, c31);
        a = _mm256_broadcast_sd(ap + 4); c40 = _mm256_fmadd_pd(a, b0, c40); c41 = _mm256_fmadd_pd(a, b1, c41);
        a = _mm256_broadcast_sd(ap + 5); c50 = _mm256_fmadd_pd(a, b0, c50); c51 = _mm256_fmadd_pd(a, b1, c51);
        ap += 6;
        bp += 8;
    };

    std::size_t k = 0;
    for (; k + 4 <= kc; k += 4) {
        _mm_prefetch(reinterpret_cast<const char*>(ap + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(bp + 64), _MM_HINT_T0);
        step(); step(); step(); step();
    }
    for (; k < kc; ++k) step();

    _mm256_storeu_pd(C + 0 * ldc, c00);     _mm256_storeu_pd(C + 0 * ldc + 4, c01);
    _mm256_storeu_pd(C + 1 * ldc, c10);     _mm256_storeu_pd(C + 1 * ldc + 4, c11);
    _mm256_storeu_pd(C + 2 * ldc, c20);     _mm256_storeu_pd(C + 2 * ldc + 4, c21);
    _mm256_storeu_pd(C + 3 * ldc, c30);     _mm256_storeu_pd(C + 3 * ldc + 4, c31);
    _mm256_storeu_pd(C + 4 * ldc, c40);     _mm256_storeu_pd(C + 4 * ldc + 4, c41);
    _mm256_storeu_pd(C + 5 * ldc, c50);     _mm256_storeu_pd(C + 5 * ldc + 4, c51);
}

// Pack kc x nr panel of B (FP32, NR = 16).
inline void pack_b_f32_nr16(const float* B, std::size_t ldb, float* dst, std::size_t kc, std::size_t nc) noexcept {
    constexpr std::size_t NR = 16;
    std::size_t j = 0;
    for (; j + NR <= nc; j += NR) {
        float* p = dst + j * kc;
        for (std::size_t k = 0; k < kc; ++k) {
            const float* b = B + k * ldb + j;
            _mm256_store_ps(p, _mm256_loadu_ps(b));
            _mm256_store_ps(p + 8, _mm256_loadu_ps(b + 8));
            p += NR;
        }
    }
    if (j < nc) {
        const std::size_t rem = nc - j;
        float* p = dst + j * kc;
        for (std::size_t k = 0; k < kc; ++k) {
            const float* b = B + k * ldb + j;
            for (std::size_t jj = 0; jj < rem; ++jj) p[jj] = b[jj];
            for (std::size_t jj = rem; jj < NR; ++jj) p[jj] = 0.0f;
            p += NR;
        }
    }
}

inline void pack_a_f32_mr6(const float* A, std::size_t lda, float* dst, std::size_t mc, std::size_t kc) noexcept {
    constexpr std::size_t MR = 6;
    std::size_t i = 0;
    for (; i + MR <= mc; i += MR) {
        float* p = dst + i * kc;
        const float* r0 = A + (i + 0) * lda;
        const float* r1 = A + (i + 1) * lda;
        const float* r2 = A + (i + 2) * lda;
        const float* r3 = A + (i + 3) * lda;
        const float* r4 = A + (i + 4) * lda;
        const float* r5 = A + (i + 5) * lda;
        for (std::size_t k = 0; k < kc; ++k) {
            p[0] = r0[k]; p[1] = r1[k]; p[2] = r2[k];
            p[3] = r3[k]; p[4] = r4[k]; p[5] = r5[k];
            p += MR;
        }
    }
    if (i < mc) {
        const std::size_t rem = mc - i;
        float* p = dst + i * kc;
        for (std::size_t k = 0; k < kc; ++k) {
            for (std::size_t ii = 0; ii < rem; ++ii) p[ii] = A[(i + ii) * lda + k];
            for (std::size_t ii = rem; ii < MR; ++ii) p[ii] = 0.0f;
            p += MR;
        }
    }
}

// 6x16 AVX2+FMA register-blocked FP32 micro-kernel: 12 YMM accumulators, 16 FMAs/cycle/core.
inline void ukernel_6x16_f32(std::size_t kc, const float* __restrict ap, const float* __restrict bp,
    float* __restrict C, std::size_t ldc, bool zero_c) noexcept {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (zero_c) {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    } else {
        c00 = _mm256_loadu_ps(C + 0 * ldc);     c01 = _mm256_loadu_ps(C + 0 * ldc + 8);
        c10 = _mm256_loadu_ps(C + 1 * ldc);     c11 = _mm256_loadu_ps(C + 1 * ldc + 8);
        c20 = _mm256_loadu_ps(C + 2 * ldc);     c21 = _mm256_loadu_ps(C + 2 * ldc + 8);
        c30 = _mm256_loadu_ps(C + 3 * ldc);     c31 = _mm256_loadu_ps(C + 3 * ldc + 8);
        c40 = _mm256_loadu_ps(C + 4 * ldc);     c41 = _mm256_loadu_ps(C + 4 * ldc + 8);
        c50 = _mm256_loadu_ps(C + 5 * ldc);     c51 = _mm256_loadu_ps(C + 5 * ldc + 8);
    }

    auto step = [&]() noexcept {
        const __m256 b0 = _mm256_load_ps(bp);
        const __m256 b1 = _mm256_load_ps(bp + 8);
        __m256 a;
        a = _mm256_broadcast_ss(ap + 0); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(ap + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(ap + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(ap + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(ap + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(ap + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        ap += 6;
        bp += 16;
    };

    std::size_t k = 0;
    for (; k + 4 <= kc; k += 4) {
        _mm_prefetch(reinterpret_cast<const char*>(ap + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(bp + 128), _MM_HINT_T0);
        step(); step(); step(); step();
    }
    for (; k < kc; ++k) step();

    _mm256_storeu_ps(C + 0 * ldc, c00);     _mm256_storeu_ps(C + 0 * ldc + 8, c01);
    _mm256_storeu_ps(C + 1 * ldc, c10);     _mm256_storeu_ps(C + 1 * ldc + 8, c11);
    _mm256_storeu_ps(C + 2 * ldc, c20);     _mm256_storeu_ps(C + 2 * ldc + 8, c21);
    _mm256_storeu_ps(C + 3 * ldc, c30);     _mm256_storeu_ps(C + 3 * ldc + 8, c31);
    _mm256_storeu_ps(C + 4 * ldc, c40);     _mm256_storeu_ps(C + 4 * ldc + 8, c41);
    _mm256_storeu_ps(C + 5 * ldc, c50);     _mm256_storeu_ps(C + 5 * ldc + 8, c51);
}
#endif

// Generic high-performance CPU GEMM: C[M x N] = A[M x K] * B[K x N] (row-major).
template <class T>
inline void cpu_gemm(const T* A, const T* B, T* C, std::size_t M, std::size_t K, std::size_t N,
    std::size_t max_threads = hardware_threads()) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        std::fill_n(C, M * N, T(0));
        return;
    }

#if defined(__AVX2__)
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        constexpr std::size_t MR = 6;
        constexpr std::size_t NR = std::is_same_v<T, double> ? 8 : 16;
        constexpr std::size_t KC = std::is_same_v<T, double> ? 256 : 384;
        constexpr std::size_t MC = std::is_same_v<T, double> ? 96 : 144;
        constexpr std::size_t NC = std::is_same_v<T, double> ? 256 : 512;

        // Fast small-matrix path avoids packing overhead for tiny matrices (e.g., 2x2..8x8).
        if (M * N * K <= 2048) {
            std::fill_n(C, M * N, T(0));
            for (std::size_t i = 0; i < M; ++i) {
                T* c_row = C + i * N;
                for (std::size_t k = 0; k < K; ++k) {
                    const T a = A[i * K + k];
                    const T* b_row = B + k * N;
                    for (std::size_t j = 0; j < N; ++j) c_row[j] += a * b_row[j];
                }
            }
            return;
        }

        const std::size_t num_m_tiles = (M + MC - 1) / MC;
        const std::size_t num_n_tiles = (N + NC - 1) / NC;
        const std::size_t work = M * N * K;
        // Partition across rows of MR-aligned blocks when work is large enough.
        const std::size_t m_blocks = (M + MR - 1) / MR;
        const bool use_parallel = (work >= 524'288) && (max_threads > 1) && (m_blocks >= 2);
        const std::size_t threads = use_parallel ? std::min(max_threads, m_blocks) : 1;

        auto run_range = [&](std::size_t mb_begin, std::size_t mb_end) {
            const std::size_t row_begin = mb_begin * MR;
            const std::size_t row_end = std::min(mb_end * MR, M);
            if (row_begin >= row_end) return;

            thread_local std::vector<std::uint8_t> tls_a, tls_b;
            const std::size_t mc_cap = std::min(MC, row_end - row_begin);
            const std::size_t mc_pad = ((mc_cap + MR - 1) / MR) * MR;
            const std::size_t nc_cap = std::min(NC, N);
            const std::size_t nc_pad = ((nc_cap + NR - 1) / NR) * NR;
            const std::size_t kc_cap = std::min(KC, K);

            auto* packA = static_cast<T*>(aligned_scratch_alloc(tls_a, mc_pad * kc_cap * sizeof(T)));
            auto* packB = static_cast<T*>(aligned_scratch_alloc(tls_b, kc_cap * nc_pad * sizeof(T)));
            alignas(64) T edge_buf[MR * NR];

            for (std::size_t jc = 0; jc < N; jc += NC) {
                const std::size_t nc = std::min(NC, N - jc);
                for (std::size_t pc = 0; pc < K; pc += KC) {
                    const std::size_t kc = std::min(KC, K - pc);
                    const bool first_k = (pc == 0);
                    if constexpr (std::is_same_v<T, double>) {
                        pack_b_f64_nr8(B + pc * N + jc, N, packB, kc, nc);
                    } else {
                        pack_b_f32_nr16(B + pc * N + jc, N, packB, kc, nc);
                    }

                    for (std::size_t ic = row_begin; ic < row_end; ic += MC) {
                        const std::size_t mc = std::min(MC, row_end - ic);
                        if constexpr (std::is_same_v<T, double>) {
                            pack_a_f64_mr6(A + ic * K + pc, K, packA, mc, kc);
                        } else {
                            pack_a_f32_mr6(A + ic * K + pc, K, packA, mc, kc);
                        }

                        for (std::size_t jr = 0; jr < nc; jr += NR) {
                            const std::size_t nr_cur = std::min(NR, nc - jr);
                            const T* bp = packB + jr * kc;
                            for (std::size_t ir = 0; ir < mc; ir += MR) {
                                const std::size_t mr_cur = std::min(MR, mc - ir);
                                const T* ap = packA + ir * kc;
                                T* c_tile = C + (ic + ir) * N + (jc + jr);

                                if (mr_cur == MR && nr_cur == NR) {
                                    if constexpr (std::is_same_v<T, double>) {
                                        ukernel_6x8_f64(kc, ap, bp, c_tile, N, first_k);
                                    } else {
                                        ukernel_6x16_f32(kc, ap, bp, c_tile, N, first_k);
                                    }
                                } else {
                                    if (!first_k) {
                                        for (std::size_t r = 0; r < mr_cur; ++r) {
                                            std::copy_n(c_tile + r * N, nr_cur, edge_buf + r * NR);
                                        }
                                    }
                                    if constexpr (std::is_same_v<T, double>) {
                                        ukernel_6x8_f64(kc, ap, bp, edge_buf, NR, first_k);
                                    } else {
                                        ukernel_6x16_f32(kc, ap, bp, edge_buf, NR, first_k);
                                    }
                                    for (std::size_t r = 0; r < mr_cur; ++r) {
                                        std::copy_n(edge_buf + r * NR, nr_cur, c_tile + r * N);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        (void)num_m_tiles;
        (void)num_n_tiles;
        if (threads <= 1) {
            run_range(0, m_blocks);
        } else {
            global_cpu_pool().parallel_for_chunks(m_blocks, 1, run_range, threads);
        }
        return;
    }
#endif

    // Generic fallback for integral / Complex types.
    std::fill_n(C, M * N, T(0));
    auto generic_rows = [&](std::size_t r0, std::size_t r1) {
        for (std::size_t i = r0; i < r1; ++i) {
            T* c_row = C + i * N;
            for (std::size_t k = 0; k < K; ++k) {
                const T a = A[i * K + k];
                const T* b_row = B + k * N;
                for (std::size_t j = 0; j < N; ++j) c_row[j] += a * b_row[j];
            }
        }
    };
    if (M * N * K >= 524'288 && max_threads > 1) {
        global_cpu_pool().parallel_for_chunks(M, 8, generic_rows, max_threads);
    } else {
        generic_rows(0, M);
    }
}

// ============================================================================
// 5. Intel NPU Hardware Backend (Level Zero ZE_extension_graph + VCL compiler)
// ============================================================================

inline std::uint16_t f32_to_f16(float value) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128 v = _mm_set_ss(value);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<std::uint16_t>(_mm_extract_epi16(h, 0));
#else
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    std::uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) return static_cast<std::uint16_t>(sign);
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

inline float f16_to_f32(std::uint16_t bits) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    const __m128i h = _mm_cvtsi32_si128(static_cast<int>(bits));
    return _mm_cvtss_f32(_mm_cvtph_ps(h));
#else
    std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000u) << 16;
    std::uint32_t exp = (bits >> 10) & 0x1Fu;
    std::uint32_t mant = bits & 0x03FFu;
    std::uint32_t out = sign;
    if (exp == 0) {
        if (mant != 0) {
            float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        out |= 0x7F800000u | (mant << 13);
    } else {
        out |= ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
#endif
}

inline void convert_f32_to_f16_bulk(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

inline void convert_f16_to_f32_bulk(const std::uint16_t* src, float* dst, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    for (; i < n; ++i) dst[i] = f16_to_f32(src[i]);
}

// ============================================================================
// 5. Intel NPU Hardware Backend — PIMPL Interface (Impl in execution_backend.cpp)
//    无 Win32 / Level Zero 头文件污染；若本机未检测到 Intel NPU 自动无缝回退 CPU。
// ============================================================================

class intel_npu_runtime {
public:
    struct impl;

    struct pinned_matmul_session {
        struct impl;

        pinned_matmul_session() noexcept;
        explicit pinned_matmul_session(std::unique_ptr<impl> p) noexcept;
        ~pinned_matmul_session();
        pinned_matmul_session(pinned_matmul_session&&) noexcept;
        pinned_matmul_session& operator=(pinned_matmul_session&&) noexcept;
        pinned_matmul_session(const pinned_matmul_session&) = delete;
        pinned_matmul_session& operator=(const pinned_matmul_session&) = delete;

        bool valid() const noexcept;
        bool is_fp16() const noexcept;
        void* a_ptr() const noexcept;
        void* b_ptr() const noexcept;
        void* c_ptr() const noexcept;
        const impl* raw() const noexcept { return _p.get(); }

    private:
        std::unique_ptr<impl> _p;
    };

    static intel_npu_runtime& instance();

    bool available() const noexcept;
    const device_info& info() const noexcept;

    bool run_matmul_f32(const float* A, const float* B, float* C,
        std::uint32_t M, std::uint32_t K, std::uint32_t N,
        npu_precision prec = npu_precision::fp32);

    bool run_matmul_f16_raw(const std::uint16_t* A, const std::uint16_t* B, std::uint16_t* C,
        std::uint32_t M, std::uint32_t K, std::uint32_t N);

    pinned_matmul_session prepare_matmul_session(std::uint32_t M, std::uint32_t K, std::uint32_t N,
        npu_precision prec);

    bool execute_session(const pinned_matmul_session& session);

    bool run_elementwise_f32(elementwise_op op, const float* A, const float* B, float* C, std::uint32_t n);

    // 允许测试/运行期模拟“未检测到 NPU”以验证自动回退路径
    void set_force_unavailable_for_test(bool force) noexcept;
    bool is_force_unavailable() const noexcept;

private:
    intel_npu_runtime();
    ~intel_npu_runtime();
    intel_npu_runtime(const intel_npu_runtime&) = delete;
    intel_npu_runtime& operator=(const intel_npu_runtime&) = delete;

    std::unique_ptr<impl> _impl;
};

// ============================================================================
// 6. Schedulers & Execution Contexts: CPU, Intel NPU, GPU (placeholder)
// ============================================================================

template <class Sch>
struct schedule_sender {
    using sender_concept = sender_t;
    using value_types = std::tuple<>;
    Sch sch;

    struct env {
        Sch sch;
        constexpr backend_kind query(get_domain_t) const noexcept { return sch.backend(); }
        constexpr backend_kind query(get_backend_kind_t) const noexcept { return sch.backend(); }
    };
    constexpr env get_env() const noexcept { return {sch}; }

    template <receiver R>
    struct op_state {
        using operation_state_concept = operation_state_t;
        Sch sch;
        R rcvr;
        void start() noexcept {
            try {
                if (sch.backend() == backend_kind::gpu) {
                    throw std::runtime_error("GPU backend scheduler is not implemented yet");
                }
                set_value(std::move(rcvr));
            } catch (...) {
                set_error(std::move(rcvr), std::current_exception());
            }
        }
    };

    template <receiver R>
    auto connect(R r) const { return op_state<R>{sch, std::move(r)}; }
};

class cpu_scheduler {
public:
    using scheduler_concept = scheduler_t;
    explicit constexpr cpu_scheduler(std::size_t threads = 0) noexcept : _threads(threads) {}

    constexpr backend_kind backend() const noexcept { return backend_kind::cpu; }
    std::size_t max_threads() const noexcept { return _threads == 0 ? hardware_threads() : _threads; }
    auto schedule() const noexcept { return schedule_sender<cpu_scheduler>{*this}; }

    friend constexpr bool operator==(const cpu_scheduler&, const cpu_scheduler&) = default;
private:
    std::size_t _threads = 0;
};

class cpu_context {
public:
    explicit cpu_context(std::size_t threads = hardware_threads()) noexcept : _threads(threads) {}
    cpu_scheduler get_scheduler() const noexcept { return cpu_scheduler{_threads}; }
    device_info info() const {
        device_info d;
        d.kind = backend_kind::cpu;
        d.available = true;
        d.name = "CPU SIMD AVX2/FMA";
        return d;
    }
private:
    std::size_t _threads;
};

class npu_scheduler {
public:
    using scheduler_concept = scheduler_t;
    explicit constexpr npu_scheduler(npu_precision prec = npu_precision::fp32, bool fallback_to_cpu = true) noexcept
        : _precision(prec), _fallback_to_cpu(fallback_to_cpu) {}

    constexpr backend_kind backend() const noexcept { return backend_kind::npu; }
    constexpr npu_precision precision() const noexcept { return _precision; }
    constexpr bool allow_cpu_fallback() const noexcept { return _fallback_to_cpu; }
    bool available() const noexcept { return intel_npu_runtime::instance().available(); }
    const device_info& info() const noexcept { return intel_npu_runtime::instance().info(); }
    auto schedule() const noexcept { return schedule_sender<npu_scheduler>{*this}; }

    friend constexpr bool operator==(const npu_scheduler&, const npu_scheduler&) = default;
private:
    npu_precision _precision = npu_precision::fp32;
    bool _fallback_to_cpu = true;
};

class npu_context {
public:
    struct impl;

    explicit npu_context(npu_precision prec = npu_precision::fp32, bool fallback_to_cpu = true);
    ~npu_context();
    npu_context(npu_context&&) noexcept;
    npu_context& operator=(npu_context&&) noexcept;
    npu_context(const npu_context&) = delete;
    npu_context& operator=(const npu_context&) = delete;

    npu_scheduler get_scheduler() const noexcept;
    bool available() const noexcept;
    backend_kind active_backend() const noexcept;
    bool using_fallback() const noexcept;
    const device_info& info() const noexcept;

private:
    std::unique_ptr<impl> _impl;
};

class backend_scheduler {
public:
    using scheduler_concept = scheduler_t;
    explicit constexpr backend_scheduler(backend_kind preferred = backend_kind::npu,
        npu_precision prec = npu_precision::fp16,
        bool fallback_to_cpu = true) noexcept
        : _preferred(preferred), _precision(prec), _fallback_to_cpu(fallback_to_cpu) {}

    constexpr backend_kind preferred_backend() const noexcept { return _preferred; }
    constexpr npu_precision precision() const noexcept { return _precision; }
    constexpr bool allow_cpu_fallback() const noexcept { return _fallback_to_cpu; }

    backend_kind backend() const noexcept {
        if (_preferred == backend_kind::npu) {
            if (intel_npu_runtime::instance().available()) return backend_kind::npu;
            return _fallback_to_cpu ? backend_kind::cpu : backend_kind::npu;
        }
        if (_preferred == backend_kind::gpu) {
            return _fallback_to_cpu ? backend_kind::cpu : backend_kind::gpu;
        }
        return backend_kind::cpu;
    }

    bool available() const noexcept {
        return backend() == backend_kind::cpu || intel_npu_runtime::instance().available();
    }

    auto schedule() const noexcept { return schedule_sender<backend_scheduler>{*this}; }

    friend constexpr bool operator==(const backend_scheduler&, const backend_scheduler&) = default;

private:
    backend_kind _preferred = backend_kind::npu;
    npu_precision _precision = npu_precision::fp16;
    bool _fallback_to_cpu = true;
};

// 统一 PIMPL 异构后端上下文：优先探测并启用目标加速器（默认 Intel NPU），
// 若未检测到硬件或运行期不支持该算子/规模，自动无缝回退到 CPU AVX2+FMA。
class backend_context {
public:
    struct impl;

    explicit backend_context(backend_kind preferred = backend_kind::npu,
        npu_precision prec = npu_precision::fp16,
        bool allow_cpu_fallback = true);
    ~backend_context();
    backend_context(backend_context&&) noexcept;
    backend_context& operator=(backend_context&&) noexcept;
    backend_context(const backend_context&) = delete;
    backend_context& operator=(const backend_context&) = delete;

    backend_kind preferred_backend() const noexcept;
    backend_kind active_backend() const noexcept;
    bool using_fallback() const noexcept;
    bool allow_cpu_fallback() const noexcept;
    npu_precision precision() const noexcept;
    device_info info() const;

    // 返回满足 P2300 scheduler 概念的统一调度器（自动支持 NPU/GPU -> CPU 回退）
    backend_scheduler get_scheduler() const noexcept;

private:
    std::unique_ptr<impl> _impl;
};

// GPU backend placeholder conforming to the exact same P2300 scheduler concept.
class gpu_scheduler {
public:
    using scheduler_concept = scheduler_t;
    constexpr backend_kind backend() const noexcept { return backend_kind::gpu; }
    constexpr bool available() const noexcept { return false; }
    auto schedule() const noexcept { return schedule_sender<gpu_scheduler>{*this}; }
    friend constexpr bool operator==(const gpu_scheduler&, const gpu_scheduler&) = default;
};

class gpu_context {
public:
    gpu_scheduler get_scheduler() const noexcept { return gpu_scheduler{}; }
    bool available() const noexcept { return false; }
    device_info info() const {
        device_info d;
        d.kind = backend_kind::gpu;
        d.available = false;
        d.name = "GPU (not implemented)";
        return d;
    }
};

inline cpu_scheduler default_cpu_scheduler() noexcept { return cpu_scheduler{}; }
inline npu_scheduler default_npu_scheduler(npu_precision prec = npu_precision::fp32, bool fallback_to_cpu = true) noexcept {
    return npu_scheduler{prec, fallback_to_cpu};
}
inline backend_scheduler default_auto_scheduler(npu_precision prec = npu_precision::fp16) noexcept {
    return backend_scheduler{backend_kind::npu, prec, true};
}
inline gpu_scheduler default_gpu_scheduler() noexcept { return gpu_scheduler{}; }
inline bool npu_available() noexcept { return intel_npu_runtime::instance().available(); }
inline const device_info& npu_device_info() noexcept { return intel_npu_runtime::instance().info(); }

// ============================================================================
// 7. P2300 Sender factories, adaptors & consumers
//    just, then, bulk, starts_on/on, when_all, sync_wait
// ============================================================================

template <class... Values>
struct just_sender {
    using sender_concept = sender_t;
    using value_types = std::tuple<Values...>;
    std::tuple<Values...> values;

    template <receiver R>
    struct op_state {
        using operation_state_concept = operation_state_t;
        std::tuple<Values...> values;
        R rcvr;
        void start() noexcept {
            std::apply([this](auto&&... vs) {
                set_value(std::move(rcvr), std::forward<decltype(vs)>(vs)...);
            }, std::move(values));
        }
    };

    template <receiver R>
    auto connect(R r) && { return op_state<R>{std::move(values), std::move(r)}; }
    template <receiver R>
    auto connect(R r) const& { return op_state<R>{values, std::move(r)}; }
};

template <class... Values>
constexpr auto just(Values&&... vs) {
    return just_sender<std::decay_t<Values>...>{std::tuple<std::decay_t<Values>...>(std::forward<Values>(vs)...)};
}

template <class Fn, class Tuple>
struct invoke_result_tuple;
template <class Fn, class... Args>
struct invoke_result_tuple<Fn, std::tuple<Args...>> {
    using raw = std::invoke_result_t<Fn, Args...>;
    using type = std::conditional_t<std::is_void_v<raw>, std::tuple<>, std::tuple<raw>>;
};

template <sender Upstream, class Fn>
struct then_sender {
    using sender_concept = sender_t;
    using value_types = typename invoke_result_tuple<Fn, typename std::remove_cvref_t<Upstream>::value_types>::type;
    Upstream upstream;
    Fn fn;

    constexpr auto get_env() const noexcept { return ::np::execution::get_env(upstream); }

    template <receiver R>
    struct receiver_adaptor {
        using receiver_concept = receiver_t;
        Fn fn;
        R rcvr;

        template <class... Args>
        void set_value(Args&&... args) noexcept {
            try {
                if constexpr (std::is_void_v<std::invoke_result_t<Fn, Args...>>) {
                    std::invoke(std::move(fn), std::forward<Args>(args)...);
                    ::np::execution::set_value(std::move(rcvr));
                } else {
                    ::np::execution::set_value(std::move(rcvr),
                        std::invoke(std::move(fn), std::forward<Args>(args)...));
                }
            } catch (...) {
                ::np::execution::set_error(std::move(rcvr), std::current_exception());
            }
        }
        template <class E>
        void set_error(E&& e) noexcept { ::np::execution::set_error(std::move(rcvr), std::forward<E>(e)); }
        void set_stopped() noexcept { ::np::execution::set_stopped(std::move(rcvr)); }
    };

    template <receiver R>
    auto connect(R r) && {
        return ::np::execution::connect(std::move(upstream), receiver_adaptor<R>{std::move(fn), std::move(r)});
    }
    template <receiver R>
    auto connect(R r) const& {
        return ::np::execution::connect(upstream, receiver_adaptor<R>{fn, std::move(r)});
    }
};

template <sender S, class Fn>
constexpr auto then(S&& s, Fn&& fn) {
    return then_sender<std::decay_t<S>, std::decay_t<Fn>>{std::forward<S>(s), std::forward<Fn>(fn)};
}

template <class Fn>
constexpr auto then(Fn&& fn) {
    auto c = [f = std::forward<Fn>(fn)]<sender S>(S&& s) mutable {
        return then(std::forward<S>(s), std::move(f));
    };
    return sender_adaptor_closure<decltype(c)>{std::move(c)};
}

// P2300 bulk(sndr, shape, fn): parallel execution over [0, shape) on CPU thread pool.
template <sender Upstream, class Fn>
struct bulk_sender {
    using sender_concept = sender_t;
    using value_types = typename std::remove_cvref_t<Upstream>::value_types;
    Upstream upstream;
    std::size_t shape;
    Fn fn;

    constexpr auto get_env() const noexcept { return ::np::execution::get_env(upstream); }

    template <receiver R>
    struct receiver_adaptor {
        using receiver_concept = receiver_t;
        std::size_t shape;
        Fn fn;
        R rcvr;

        template <class... Args>
        void set_value(Args&&... args) noexcept {
            try {
                auto args_tuple = std::tuple<std::decay_t<Args>...>(std::forward<Args>(args)...);
                global_cpu_pool().parallel_for_chunks(shape, 1, [&](std::size_t b, std::size_t e) {
                    for (std::size_t idx = b; idx < e; ++idx) {
                        std::apply([&](auto&... a) { fn(idx, a...); }, args_tuple);
                    }
                }, hardware_threads());
                std::apply([&](auto&&... a) {
                    ::np::execution::set_value(std::move(rcvr), std::forward<decltype(a)>(a)...);
                }, std::move(args_tuple));
            } catch (...) {
                ::np::execution::set_error(std::move(rcvr), std::current_exception());
            }
        }
        template <class E>
        void set_error(E&& e) noexcept { ::np::execution::set_error(std::move(rcvr), std::forward<E>(e)); }
        void set_stopped() noexcept { ::np::execution::set_stopped(std::move(rcvr)); }
    };

    template <receiver R>
    auto connect(R r) && {
        return ::np::execution::connect(std::move(upstream), receiver_adaptor<R>{shape, std::move(fn), std::move(r)});
    }
    template <receiver R>
    auto connect(R r) const& {
        return ::np::execution::connect(upstream, receiver_adaptor<R>{shape, fn, std::move(r)});
    }
};

template <sender S, class Fn>
constexpr auto bulk(S&& s, std::size_t shape, Fn&& fn) {
    return bulk_sender<std::decay_t<S>, std::decay_t<Fn>>{std::forward<S>(s), shape, std::forward<Fn>(fn)};
}

template <class Fn>
constexpr auto bulk(std::size_t shape, Fn&& fn) {
    auto c = [shape, f = std::forward<Fn>(fn)]<sender S>(S&& s) mutable {
        return bulk(std::forward<S>(s), shape, std::move(f));
    };
    return sender_adaptor_closure<decltype(c)>{std::move(c)};
}

// starts_on / on(scheduler, sender)
template <scheduler Sch, sender S>
struct starts_on_sender {
    using sender_concept = sender_t;
    using value_types = typename std::remove_cvref_t<S>::value_types;
    Sch sch;
    S sndr;

    struct env {
        Sch sch;
        constexpr backend_kind query(get_domain_t) const noexcept { return sch.backend(); }
        constexpr backend_kind query(get_backend_kind_t) const noexcept { return sch.backend(); }
    };
    constexpr env get_env() const noexcept { return {sch}; }

    template <receiver R>
    struct op_state {
        using operation_state_concept = operation_state_t;
        Sch sch;
        S sndr;
        R rcvr;
        void start() noexcept {
            if (sch.backend() == backend_kind::gpu) {
                ::np::execution::set_error(std::move(rcvr),
                    std::make_exception_ptr(std::runtime_error("GPU backend scheduler is not implemented yet")));
                return;
            }
            auto inner = ::np::execution::connect(std::move(sndr), std::move(rcvr));
            ::np::execution::start(inner);
        }
    };

    template <receiver R>
    auto connect(R r) && { return op_state<R>{sch, std::move(sndr), std::move(r)}; }
    template <receiver R>
    auto connect(R r) const& { return op_state<R>{sch, sndr, std::move(r)}; }
};

template <scheduler Sch, sender S>
constexpr auto starts_on(Sch sch, S&& s) {
    return starts_on_sender<Sch, std::decay_t<S>>{sch, std::forward<S>(s)};
}

template <scheduler Sch, sender S>
constexpr auto on(Sch sch, S&& s) { return starts_on(sch, std::forward<S>(s)); }

// sync_wait(sender) -> std::optional<value_types>
template <class ResultTuple>
struct sync_wait_state {
    std::optional<ResultTuple> result;
    std::exception_ptr error;
    bool stopped = false;
};

template <class ResultTuple>
struct sync_wait_receiver {
    using receiver_concept = receiver_t;
    sync_wait_state<ResultTuple>* st;
    template <class... Args>
    void set_value(Args&&... args) noexcept {
        try {
            st->result.emplace(std::forward<Args>(args)...);
        } catch (...) {
            st->error = std::current_exception();
        }
    }
    void set_error(std::exception_ptr e) noexcept { st->error = std::move(e); }
    void set_stopped() noexcept { st->stopped = true; }
};

template <sender S>
auto sync_wait(S&& s) {
    using ResultTuple = typename std::remove_cvref_t<S>::value_types;
    sync_wait_state<ResultTuple> state;
    auto op = ::np::execution::connect(std::forward<S>(s), sync_wait_receiver<ResultTuple>{&state});
    ::np::execution::start(op);
    if (state.error) std::rethrow_exception(state.error);
    return state.result;
}

// ============================================================================
// 8. Unified Heterogeneous Tensor Algorithm Senders (CPU / Intel NPU / GPU)
// ============================================================================

// Dispatches C[M x N] = A[M x K] * B[K x N] onto the chosen scheduler's backend.
template <scheduler Sch, class T>
auto matmul_sender(Sch sch, const T* A, const T* B, T* C, std::size_t M, std::size_t K, std::size_t N) {
    return schedule(sch) | then([=]() {
        if constexpr (std::is_same_v<Sch, npu_scheduler> || std::is_same_v<Sch, backend_scheduler>) {
            const bool try_npu = [&]() {
                if constexpr (std::is_same_v<Sch, backend_scheduler>) {
                    return sch.preferred_backend() == backend_kind::npu && intel_npu_runtime::instance().available();
                } else {
                    return sch.available();
                }
            }();
            if (try_npu) {
                if constexpr (std::is_same_v<T, float>) {
                    if (M <= 16384 && K <= 16384 && N <= 16384 &&
                        intel_npu_runtime::instance().run_matmul_f32(A, B, C,
                            static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(K),
                            static_cast<std::uint32_t>(N), sch.precision())) {
                        return backend_kind::npu;
                    }
                } else if constexpr (std::is_same_v<T, double>) {
                    if (M <= 16384 && K <= 16384 && N <= 16384) {
                        std::vector<float> af(M * K), bf(K * N), cf(M * N);
                        for (std::size_t i = 0; i < M * K; ++i) af[i] = static_cast<float>(A[i]);
                        for (std::size_t i = 0; i < K * N; ++i) bf[i] = static_cast<float>(B[i]);
                        if (intel_npu_runtime::instance().run_matmul_f32(af.data(), bf.data(), cf.data(),
                                static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(K),
                                static_cast<std::uint32_t>(N), sch.precision())) {
                            for (std::size_t i = 0; i < M * N; ++i) C[i] = static_cast<double>(cf[i]);
                            return backend_kind::npu;
                        }
                    }
                }
            }
            if constexpr (std::is_same_v<Sch, backend_scheduler>) {
                if (sch.preferred_backend() != backend_kind::cpu && !sch.allow_cpu_fallback()) {
                    throw std::runtime_error("Requested accelerator unavailable and CPU fallback is disabled");
                }
            } else {
                if (!sch.allow_cpu_fallback()) {
                    throw std::runtime_error("Intel NPU execution failed and CPU fallback is disabled");
                }
            }
            cpu_gemm(A, B, C, M, K, N);
            return backend_kind::cpu;
        } else if constexpr (std::is_same_v<Sch, cpu_scheduler>) {
            cpu_gemm(A, B, C, M, K, N, sch.max_threads());
            return backend_kind::cpu;
        } else {
            throw std::runtime_error("Unsupported backend scheduler for matmul");
        }
    });
}

template <scheduler Sch>
auto elementwise_sender(Sch sch, elementwise_op op, const float* A, const float* B, float* C, std::size_t n) {
    return schedule(sch) | then([=]() {
        if constexpr (std::is_same_v<Sch, npu_scheduler> || std::is_same_v<Sch, backend_scheduler>) {
            const bool try_npu = [&]() {
                if constexpr (std::is_same_v<Sch, backend_scheduler>) {
                    return sch.preferred_backend() == backend_kind::npu && intel_npu_runtime::instance().available();
                } else {
                    return sch.available();
                }
            }();
            if (try_npu && n > 0 && n <= 16'777'216u &&
                intel_npu_runtime::instance().run_elementwise_f32(op, A, B, C, static_cast<std::uint32_t>(n))) {
                return backend_kind::npu;
            }
            if constexpr (std::is_same_v<Sch, backend_scheduler>) {
                if (sch.preferred_backend() != backend_kind::cpu && !sch.allow_cpu_fallback()) {
                    throw std::runtime_error("Requested accelerator elementwise failed and CPU fallback is disabled");
                }
            } else {
                if (!sch.allow_cpu_fallback()) {
                    throw std::runtime_error("Intel NPU elementwise failed and CPU fallback is disabled");
                }
            }
        }
        global_cpu_pool().parallel_for_chunks(n, 1 << 17, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                switch (op) {
                case elementwise_op::add: C[i] = A[i] + B[i]; break;
                case elementwise_op::sub: C[i] = A[i] - B[i]; break;
                case elementwise_op::mul: C[i] = A[i] * B[i]; break;
                case elementwise_op::div: C[i] = A[i] / B[i]; break;
                }
            }
        }, hardware_threads());
        return backend_kind::cpu;
    });
}

// Convenience synchronous helpers built on top of P2300 sync_wait.
template <scheduler Sch, class T>
backend_kind execute_matmul(Sch sch, const T* A, const T* B, T* C, std::size_t M, std::size_t K, std::size_t N) {
    auto res = sync_wait(matmul_sender(sch, A, B, C, M, K, N));
    return std::get<0>(*res);
}

template <scheduler Sch>
backend_kind execute_elementwise(Sch sch, elementwise_op op, const float* A, const float* B, float* C, std::size_t n) {
    auto res = sync_wait(elementwise_sender(sch, op, A, B, C, n));
    return std::get<0>(*res);
}

} // namespace np::execution

#endif // NP_EXECUTION_HPP
