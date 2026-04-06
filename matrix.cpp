#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cassert>
#include <concepts>
#include <random>
#include <type_traits>
#include <iomanip>
#include <array>
#include <tuple>
#include <limits>
#include <string>
#include <chrono>
#include <thread>
#include <future>
#include <functional>
#include <utility>
#include <unordered_map>
#include <optional>
#include <variant>
#include <numbers>
#include <compare>
#include <fstream>
#include <mutex>
#include <atomic>
#include <cstdint>
#include <memory_resource>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace np {

    namespace config {
        inline constexpr bool enable_par_execution = true;
        inline constexpr size_t par_threshold = 10000;
        inline constexpr size_t matmul_par_threshold = 128;
        inline constexpr size_t strassen_threshold = 2048;
        inline constexpr size_t strassen_leaf_threshold = 1024;
        inline std::pmr::memory_resource*& matrix_memory_resource_slot() {
            static std::pmr::memory_resource* resource = std::pmr::get_default_resource();
            return resource;
        }
        inline std::pmr::memory_resource* matrix_memory_resource() {
            return matrix_memory_resource_slot();
        }
        inline void set_matrix_memory_resource(std::pmr::memory_resource* resource) {
            matrix_memory_resource_slot() = resource == nullptr ? std::pmr::get_default_resource() : resource;
        }
        inline const size_t bandwidth_threads = [] {
            const size_t hw = std::max<size_t>(std::thread::hardware_concurrency(), 4);
            return std::clamp(hw / 2, size_t(6), size_t(12));
        }();
        inline const size_t reduction_threads = [] {
            const size_t hw = std::max<size_t>(std::thread::hardware_concurrency(), 4);
            return std::clamp((hw * 3) / 4, size_t(10), hw);
        }();
        inline const size_t dot_threads = [] {
            const size_t hw = std::max<size_t>(std::thread::hardware_concurrency(), 4);
            return std::clamp((hw * 3) / 4, size_t(8), hw);
        }();
        inline const size_t matmul_threads = [] {
            const size_t hw = std::max<size_t>(std::thread::hardware_concurrency(), 4);
            return std::clamp((hw * 3) / 4, size_t(8), hw);
        }();
        inline constexpr double sparse_threshold = 1e-9;
        inline constexpr double overflow_threshold = 1e15;
    }

    namespace types {
        struct Complex;

        template<typename T>
        concept NumericType = std::is_arithmetic_v<T> || std::is_same_v<T, Complex>;

        enum class PrecisionMode { FLOAT, DOUBLE, LONG_DOUBLE };

        struct Complex {
            double real_part = 0.0;
            double imag_part = 0.0;

            constexpr Complex() = default;
            constexpr Complex(double real_value, double imag_value = 0.0)
                : real_part(real_value), imag_part(imag_value) {}

            template<typename U>
            requires std::is_arithmetic_v<U>
            constexpr Complex(U real_value) : real_part(static_cast<double>(real_value)), imag_part(0.0) {}

            constexpr double real() const { return real_part; }
            constexpr double imag() const { return imag_part; }

            constexpr Complex& operator+=(const Complex& rhs) {
                real_part += rhs.real_part;
                imag_part += rhs.imag_part;
                return *this;
            }

            constexpr Complex& operator-=(const Complex& rhs) {
                real_part -= rhs.real_part;
                imag_part -= rhs.imag_part;
                return *this;
            }

            constexpr Complex& operator*=(const Complex& rhs) {
                const double new_real = real_part * rhs.real_part - imag_part * rhs.imag_part;
                const double new_imag = real_part * rhs.imag_part + imag_part * rhs.real_part;
                real_part = new_real;
                imag_part = new_imag;
                return *this;
            }

            constexpr Complex& operator/=(const Complex& rhs) {
                const double denom = rhs.real_part * rhs.real_part + rhs.imag_part * rhs.imag_part;
                const double new_real = (real_part * rhs.real_part + imag_part * rhs.imag_part) / denom;
                const double new_imag = (imag_part * rhs.real_part - real_part * rhs.imag_part) / denom;
                real_part = new_real;
                imag_part = new_imag;
                return *this;
            }

            constexpr Complex operator+() const { return *this; }
            constexpr Complex operator-() const { return Complex(-real_part, -imag_part); }

            friend constexpr bool operator==(const Complex&, const Complex&) = default;
            friend constexpr auto operator<=>(const Complex&, const Complex&) = default;
        };

        constexpr Complex operator+(Complex lhs, const Complex& rhs) { return lhs += rhs; }
        constexpr Complex operator-(Complex lhs, const Complex& rhs) { return lhs -= rhs; }
        constexpr Complex operator*(Complex lhs, const Complex& rhs) { return lhs *= rhs; }
        constexpr Complex operator/(Complex lhs, const Complex& rhs) { return lhs /= rhs; }
    }

    using types::Complex;
    using types::PrecisionMode;
    using config::bandwidth_threads;
    using config::dot_threads;
    using config::enable_par_execution;
    using config::matmul_par_threshold;
    using config::matmul_threads;
    using config::overflow_threshold;
    using config::par_threshold;
    using config::reduction_threads;
    using config::strassen_leaf_threshold;
    using config::strassen_threshold;
    using config::sparse_threshold;

    namespace indexing {
        struct new_axis_t {};
        struct ellipsis_t {};

        inline constexpr new_axis_t new_axis{};
        inline constexpr new_axis_t none{};
        inline constexpr ellipsis_t ellipsis{};
    }

    using indexing::ellipsis;
    using indexing::new_axis;
    using indexing::none;

    namespace detail {
        inline size_t parse_cache_size_bytes(const std::string& raw_value) {
            if (raw_value.empty()) return 0;
            size_t numeric = 0;
            size_t index = 0;
            while (index < raw_value.size() && std::isdigit(static_cast<unsigned char>(raw_value[index]))) {
                numeric = numeric * 10 + static_cast<size_t>(raw_value[index] - '0');
                ++index;
            }
            if (index >= raw_value.size()) return numeric;
            switch (raw_value[index]) {
                case 'K': return numeric * 1024ULL;
                case 'M': return numeric * 1024ULL * 1024ULL;
                case 'G': return numeric * 1024ULL * 1024ULL * 1024ULL;
                default: return numeric;
            }
        }

        inline bool read_first_token(const std::string& path, std::string& token) {
            std::ifstream file(path);
            return static_cast<bool>(file >> token);
        }

        inline size_t read_cache_bytes_from_file(const std::string& path, size_t fallback_bytes) {
            std::string raw_value;
            if (!read_first_token(path, raw_value)) return fallback_bytes;
            const size_t parsed = parse_cache_size_bytes(raw_value);
            return parsed == 0 ? fallback_bytes : parsed;
        }

        struct alignas(64) HardwareInfo {
            size_t logical_cores = std::max<size_t>(std::thread::hardware_concurrency(), 4);
            size_t l1d_bytes = 48 * 1024;
            size_t l2_bytes = 2 * 1024 * 1024;
            size_t l3_bytes = 24 * 1024 * 1024;
        };

        inline void detect_linux_hardware_info(HardwareInfo& detected) {
            constexpr size_t max_cache_indices = 8;
            for (size_t cache_index = 0; cache_index < max_cache_indices; ++cache_index) {
                const std::string prefix = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(cache_index) + "/";
                std::string level_token;
                std::string type_token;
                if (!read_first_token(prefix + "level", level_token) || !read_first_token(prefix + "type", type_token)) continue;
                const size_t cache_size = read_cache_bytes_from_file(prefix + "size", 0);
                if (cache_size == 0) continue;

                const size_t level = static_cast<size_t>(std::stoul(level_token));
                const bool data_like = type_token == "Data" || type_token == "Unified";
                if (!data_like) continue;

                if (level == 1) detected.l1d_bytes = std::max(detected.l1d_bytes, cache_size);
                if (level == 2) detected.l2_bytes = std::max(detected.l2_bytes, cache_size);
                if (level == 3) detected.l3_bytes = std::max(detected.l3_bytes, cache_size);
            }
        }

#if defined(__APPLE__)
        inline size_t read_sysctl_size(const char* name, size_t fallback_value) {
            std::uint64_t value = 0;
            size_t size = sizeof(value);
            if (sysctlbyname(name, &value, &size, nullptr, 0) != 0 || value == 0) return fallback_value;
            return static_cast<size_t>(value);
        }

        inline void detect_macos_hardware_info(HardwareInfo& detected) {
            detected.logical_cores = read_sysctl_size("hw.logicalcpu", detected.logical_cores);
            detected.l1d_bytes = read_sysctl_size("hw.l1dcachesize", detected.l1d_bytes);
            detected.l2_bytes = read_sysctl_size("hw.l2cachesize", detected.l2_bytes);
            detected.l3_bytes = read_sysctl_size("hw.l3cachesize", detected.l3_bytes);
        }
#endif

#if defined(_WIN32)
        inline void detect_windows_hardware_info(HardwareInfo& detected) {
            const DWORD logical_processors = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
            if (logical_processors != 0) detected.logical_cores = logical_processors;

            DWORD buffer_size = 0;
            GetLogicalProcessorInformationEx(RelationCache, nullptr, &buffer_size);
            if (buffer_size == 0 || GetLastError() != ERROR_INSUFFICIENT_BUFFER) return;

            std::vector<unsigned char> buffer(buffer_size);
            auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
            if (!GetLogicalProcessorInformationEx(RelationCache, info, &buffer_size)) return;

            DWORD offset = 0;
            while (offset < buffer_size) {
                auto* entry = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
                if (entry->Relationship == RelationCache) {
                    const CACHE_RELATIONSHIP& cache = entry->Cache;
                    if (cache.Type == CacheData || cache.Type == CacheUnified) {
                        const size_t cache_size = static_cast<size_t>(cache.CacheSize);
                        if (cache.Level == 1) detected.l1d_bytes = std::max(detected.l1d_bytes, cache_size);
                        if (cache.Level == 2) detected.l2_bytes = std::max(detected.l2_bytes, cache_size);
                        if (cache.Level == 3) detected.l3_bytes = std::max(detected.l3_bytes, cache_size);
                    }
                }
                offset += entry->Size;
            }
        }
#endif

        inline const HardwareInfo& hardware_info() {
            static const HardwareInfo info = [] {
                HardwareInfo detected;

#if defined(_WIN32)
                detect_windows_hardware_info(detected);
#elif defined(__APPLE__)
                detect_macos_hardware_info(detected);
#elif defined(__linux__)
                detect_linux_hardware_info(detected);
#endif

                return detected;
            }();
            return info;
        }

        inline size_t clamp_multiple(size_t value, size_t low, size_t high, size_t multiple) {
            value = std::clamp(value, low, high);
            value = (value / multiple) * multiple;
            return std::max(low, value);
        }

        struct alignas(64) MatmulTuning {
            size_t block_m = 48;
            size_t block_n = 96;
            size_t block_k = 192;
            size_t threads = matmul_threads;
        };

        struct alignas(64) TransposeTuning {
            size_t threads = bandwidth_threads;
        };

        struct alignas(64) DotTuning {
            size_t threads = dot_threads;
            size_t min_chunk = 1 << 18;
        };

        template<typename T>
        struct PreparedMatmulRhs {
            std::vector<T> dense_rhs;
            std::vector<T> transposed_rhs;
            size_t rows = 0;
            size_t cols = 0;
        };

        template<typename T>
        struct MatmulWorkspace {
            std::vector<T> rhs_cast;
            std::vector<T> rhs_transposed;
            const void* rhs_identity = nullptr;
            size_t rhs_rows = 0;
            size_t rhs_cols = 0;
            bool valid = false;

            void invalidate() {
                rhs_identity = nullptr;
                rhs_rows = 0;
                rhs_cols = 0;
                valid = false;
            }
        };

        template<typename T, int Slot = 0>
        std::vector<T>& thread_local_dense_buffer(size_t size) {
            thread_local std::vector<T> buffer;
            buffer.resize(size);
            return buffer;
        }

        template<typename T>
        MatmulTuning make_cache_aware_matmul_tuning() {
            const auto& hw = hardware_info();
            const size_t value_bytes = sizeof(T);
            const size_t l1_values = std::max<size_t>(hw.l1d_bytes / value_bytes, 1024);
            const size_t l2_values = std::max<size_t>(hw.l2_bytes / value_bytes, 4096);

            MatmulTuning tuning;
            tuning.block_k = clamp_multiple(l1_values / 32, 96, 256, 16);
            tuning.block_m = clamp_multiple(l2_values / std::max<size_t>(tuning.block_k * 24, 1), 32, 96, 16);
            tuning.block_n = clamp_multiple(l2_values / std::max<size_t>(tuning.block_k * 12, 1), 64, 192, 16);
            tuning.threads = std::clamp((hw.logical_cores * 3) / 4, size_t(8), hw.logical_cores);
            return tuning;
        }

        template<typename T>
        MatmulTuning& runtime_matmul_tuning() {
            static MatmulTuning tuning = make_cache_aware_matmul_tuning<T>();
            return tuning;
        }

        template<typename T>
        void set_runtime_matmul_tuning(const MatmulTuning& tuning) {
            runtime_matmul_tuning<T>() = tuning;
        }

        template<typename T>
        TransposeTuning& runtime_transpose_tuning() {
            static TransposeTuning tuning{};
            return tuning;
        }

        template<typename T>
        void set_runtime_transpose_tuning(const TransposeTuning& tuning) {
            runtime_transpose_tuning<T>() = tuning;
        }

        template<typename T>
        DotTuning& runtime_dot_tuning() {
            static DotTuning tuning{};
            return tuning;
        }

        template<typename T>
        void set_runtime_dot_tuning(const DotTuning& tuning) {
            runtime_dot_tuning<T>() = tuning;
        }

        inline double abs_value(const Complex& value) {
            return std::hypot(value.real_part, value.imag_part);
        }

        template<typename T>
        inline double abs_value(T value) {
            return std::abs(static_cast<double>(value));
        }

        inline Complex conj_value(const Complex& value) {
            return Complex(value.real_part, -value.imag_part);
        }

        template<typename T>
        inline T conj_value(T value) {
            return value;
        }

        inline double real_component(const Complex& value) {
            return value.real_part;
        }

        template<typename T>
        inline double real_component(T value) {
            return static_cast<double>(value);
        }

        inline Complex exp_value(const Complex& value) {
            const double scale = std::exp(value.real_part);
            return Complex(scale * std::cos(value.imag_part), scale * std::sin(value.imag_part));
        }

        template<typename T>
        inline T exp_value(T value) {
            return static_cast<T>(std::exp(static_cast<double>(value)));
        }

        inline Complex log_value(const Complex& value) {
            return Complex(std::log(abs_value(value)), std::atan2(value.imag_part, value.real_part));
        }

        template<typename T>
        inline T log_value(T value) {
            return static_cast<T>(std::log(static_cast<double>(value)));
        }

        inline Complex sqrt_value(const Complex& value) {
            const double magnitude = abs_value(value);
            const double angle = std::atan2(value.imag_part, value.real_part) * 0.5;
            return Complex(std::sqrt(magnitude) * std::cos(angle), std::sqrt(magnitude) * std::sin(angle));
        }

        template<typename T>
        inline T sqrt_value(T value) {
            return static_cast<T>(std::sqrt(static_cast<double>(value)));
        }

        inline Complex sin_value(const Complex& value) {
            return Complex(std::sin(value.real_part) * std::cosh(value.imag_part),
                           std::cos(value.real_part) * std::sinh(value.imag_part));
        }

        template<typename T>
        inline T sin_value(T value) {
            return static_cast<T>(std::sin(static_cast<double>(value)));
        }

        inline Complex cos_value(const Complex& value) {
            return Complex(std::cos(value.real_part) * std::cosh(value.imag_part),
                           -std::sin(value.real_part) * std::sinh(value.imag_part));
        }

        template<typename T>
        inline T cos_value(T value) {
            return static_cast<T>(std::cos(static_cast<double>(value)));
        }

        inline Complex tan_value(const Complex& value) {
            return sin_value(value) / cos_value(value);
        }

        template<typename T>
        inline T tan_value(T value) {
            return static_cast<T>(std::tan(static_cast<double>(value)));
        }

        inline Complex pow_value(const Complex& value, const Complex& exponent) {
            return exp_value(exponent * log_value(value));
        }

        template<typename T>
        inline T pow_value(T value, T exponent) {
            return static_cast<T>(std::pow(static_cast<double>(value), static_cast<double>(exponent)));
        }

        template<typename T>
        struct NoInitAllocator {
            using value_type = T;
            using propagate_on_container_move_assignment = std::true_type;
            using is_always_equal = std::false_type;

            std::pmr::memory_resource* resource = np::config::matrix_memory_resource();

            NoInitAllocator() noexcept = default;
            explicit NoInitAllocator(std::pmr::memory_resource* memory_resource) noexcept
                : resource(memory_resource == nullptr ? std::pmr::get_default_resource() : memory_resource) {}

            template<typename U>
            NoInitAllocator(const NoInitAllocator<U>& other) noexcept : resource(other.resource) {}

            template<typename U>
            struct rebind {
                using other = NoInitAllocator<U>;
            };

            [[nodiscard]] T* allocate(std::size_t n) {
                return static_cast<T*>(resource->allocate(n * sizeof(T), alignof(T)));
            }

            void deallocate(T* ptr, std::size_t n) noexcept {
                resource->deallocate(ptr, n * sizeof(T), alignof(T));
            }

            template<typename U, typename... Args>
            void construct(U* ptr, Args&&... args) {
                if constexpr (sizeof...(Args) == 0) {
                    ::new (static_cast<void*>(ptr)) U;
                } else {
                    ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
                }
            }

            template<typename U>
            void destroy(U* ptr) {
                ptr->~U();
            }

            template<typename U>
            bool operator==(const NoInitAllocator<U>& other) const noexcept {
                return resource->is_equal(*other.resource);
            }

            template<typename U>
            bool operator!=(const NoInitAllocator<U>& other) const noexcept {
                return !(*this == other);
            }
        };

        struct Slice {
            std::optional<long long> start;
            std::optional<long long> stop;
            long long step = 1;

            static Slice all() { return Slice{}; }
            static Slice from(long long start_value, std::optional<long long> stop_value = std::nullopt, long long step_value = 1) {
                Slice slice;
                slice.start = start_value;
                slice.stop = stop_value;
                slice.step = step_value;
                return slice;
            }
        };

        struct IndexSpec {
            using storage_type = std::variant<Slice, long long, indexing::new_axis_t, indexing::ellipsis_t>;
            storage_type value;

            IndexSpec(Slice slice) : value(slice) {}
            IndexSpec(long long index) : value(index) {}
            IndexSpec(int index) : value(static_cast<long long>(index)) {}
            IndexSpec(indexing::new_axis_t axis) : value(axis) {}
            IndexSpec(indexing::ellipsis_t dots) : value(dots) {}
        };

        inline std::vector<size_t> compute_strides(const std::vector<size_t>& shape) {
            std::vector<size_t> strides(shape.size(), 1);
            size_t stride = 1;
            for (size_t i = shape.size(); i-- > 0;) {
                strides[i] = stride;
                stride *= shape[i];
            }
            return strides;
        }

        inline std::vector<size_t> broadcast_shape(const std::vector<size_t>& lhs, const std::vector<size_t>& rhs) {
            const size_t dims = std::max(lhs.size(), rhs.size());
            std::vector<size_t> out(dims, 1);
            for (size_t offset = 0; offset < dims; ++offset) {
                const size_t lhs_dim = offset < dims - lhs.size() ? 1 : lhs[offset - (dims - lhs.size())];
                const size_t rhs_dim = offset < dims - rhs.size() ? 1 : rhs[offset - (dims - rhs.size())];
                assert(lhs_dim == rhs_dim || lhs_dim == 1 || rhs_dim == 1);
                out[offset] = std::max(lhs_dim, rhs_dim);
            }
            return out;
        }

        inline size_t broadcast_offset(size_t flat_index,
                                       const std::vector<size_t>& out_shape,
                                       const std::vector<size_t>& out_strides,
                                       const std::vector<size_t>& operand_shape,
                                       const std::vector<size_t>& operand_strides) {
            if (operand_shape == out_shape) return flat_index;
            const size_t dims = out_shape.size();
            const size_t operand_dims = operand_shape.size();
            size_t offset = 0;
            for (size_t dim = 0; dim < dims; ++dim) {
                const size_t coord = (flat_index / out_strides[dim]) % out_shape[dim];
                if (dim < dims - operand_dims) continue;
                const size_t operand_dim = dim - (dims - operand_dims);
                if (operand_shape[operand_dim] != 1) offset += coord * operand_strides[operand_dim];
            }
            return offset;
        }

        inline std::vector<size_t> unravel_index(size_t flat_index, const std::vector<size_t>& shape) {
            const auto strides = compute_strides(shape);
            std::vector<size_t> coords(shape.size(), 0);
            for (size_t dim = 0; dim < shape.size(); ++dim) coords[dim] = (flat_index / strides[dim]) % shape[dim];
            return coords;
        }

        inline size_t ravel_index(const std::vector<size_t>& coords, const std::vector<size_t>& shape) {
            const auto strides = compute_strides(shape);
            size_t flat = 0;
            for (size_t dim = 0; dim < shape.size(); ++dim) flat += coords[dim] * strides[dim];
            return flat;
        }

        inline size_t index_result_dims(const std::vector<IndexSpec>& specs, size_t source_dims) {
            size_t explicit_consumed = 0;
            size_t new_axes = 0;
            bool has_ellipsis = false;
            for (const auto& spec : specs) {
                if (std::holds_alternative<Slice>(spec.value) || std::holds_alternative<long long>(spec.value)) {
                    ++explicit_consumed;
                } else if (std::holds_alternative<indexing::new_axis_t>(spec.value)) {
                    ++new_axes;
                } else {
                    has_ellipsis = true;
                }
            }
            const size_t ellipsis_dims = has_ellipsis && source_dims >= explicit_consumed ? source_dims - explicit_consumed : 0;
            size_t result_dims = new_axes + ellipsis_dims;
            for (const auto& spec : specs) {
                if (std::holds_alternative<Slice>(spec.value)) ++result_dims;
            }
            return result_dims;
        }
    }

    using detail::IndexSpec;
    using detail::NoInitAllocator;
    using detail::Slice;
    using detail::abs_value;
    using detail::conj_value;
    using detail::cos_value;
    using detail::exp_value;
    using detail::log_value;
    using detail::pow_value;
    using detail::real_component;
    using detail::sin_value;
    using detail::sqrt_value;
    using detail::tan_value;
    using types::NumericType;

    template<NumericType T>
    class Mat;

    namespace detail {

    template<typename T, typename U>
    bool operator==(const NoInitAllocator<T>& lhs, const NoInitAllocator<U>& rhs) noexcept { return lhs.resource->is_equal(*rhs.resource); }

    template<typename T, typename U>
    bool operator!=(const NoInitAllocator<T>& lhs, const NoInitAllocator<U>& rhs) noexcept { return !(lhs == rhs); }

    inline size_t worker_count() {
        const unsigned hw = std::thread::hardware_concurrency();
        return hw == 0 ? 4 : static_cast<size_t>(hw);
    }

    // ==================== 4. SIMD 工具与跨平台 Fallback ====================
    template<NumericType T>
    struct simd_traits {
        using vec_t = T;
        static constexpr size_t vec_size = 1;

        static vec_t loadu(const T* ptr) { return *ptr; }
        static void storeu(T* ptr, vec_t value) { *ptr = value; }
        static vec_t add(vec_t lhs, vec_t rhs) { return lhs + rhs; }
        static vec_t sub(vec_t lhs, vec_t rhs) { return lhs - rhs; }
        static vec_t mul(vec_t lhs, vec_t rhs) { return lhs * rhs; }
        static vec_t div(vec_t lhs, vec_t rhs) { return lhs / rhs; }
        static vec_t set1(T value) { return value; }
        static vec_t zero() { return T(0); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) { return add(acc, mul(lhs, rhs)); }
        static T first(vec_t value) { return value; }
        static T reduce_add(vec_t value) { return value; }
    };

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    template<>
    struct simd_traits<float> {
        using vec_t = float32x4_t;
        static constexpr size_t vec_size = 4;

        static vec_t loadu(const float* ptr) { return vld1q_f32(ptr); }
        static void storeu(float* ptr, vec_t value) { vst1q_f32(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return vaddq_f32(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return vsubq_f32(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return vmulq_f32(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) {
#if defined(__aarch64__)
            return vdivq_f32(lhs, rhs);
#else
            alignas(16) float lhs_lanes[vec_size];
            alignas(16) float rhs_lanes[vec_size];
            storeu(lhs_lanes, lhs);
            storeu(rhs_lanes, rhs);
            for (size_t i = 0; i < vec_size; ++i) lhs_lanes[i] /= rhs_lanes[i];
            return loadu(lhs_lanes);
#endif
        }
        static vec_t set1(float value) { return vdupq_n_f32(value); }
        static vec_t zero() { return vdupq_n_f32(0.0f); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) {
#if defined(__aarch64__)
            return vfmaq_f32(acc, lhs, rhs);
#else
            return vaddq_f32(acc, vmulq_f32(lhs, rhs));
#endif
        }
        static float first(vec_t value) {
            alignas(16) float lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static float reduce_add(vec_t value) {
#if defined(__aarch64__)
            return vaddvq_f32(value);
#else
            alignas(16) float lanes[vec_size];
            storeu(lanes, value);
            return lanes[0] + lanes[1] + lanes[2] + lanes[3];
#endif
        }
    };

#if defined(__aarch64__)
    template<>
    struct simd_traits<double> {
        using vec_t = float64x2_t;
        static constexpr size_t vec_size = 2;

        static vec_t loadu(const double* ptr) { return vld1q_f64(ptr); }
        static void storeu(double* ptr, vec_t value) { vst1q_f64(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return vaddq_f64(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return vsubq_f64(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return vmulq_f64(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return vdivq_f64(lhs, rhs); }
        static vec_t set1(double value) { return vdupq_n_f64(value); }
        static vec_t zero() { return vdupq_n_f64(0.0); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) { return vfmaq_f64(acc, lhs, rhs); }
        static double first(vec_t value) {
            alignas(16) double lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static double reduce_add(vec_t value) {
            return vaddvq_f64(value);
        }
    };
#endif
#elif defined(__AVX512F__)
    template<>
    struct simd_traits<float> {
        using vec_t = __m512;
        static constexpr size_t vec_size = 16;

        static vec_t loadu(const float* ptr) { return _mm512_loadu_ps(ptr); }
        static void storeu(float* ptr, vec_t value) { _mm512_storeu_ps(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return _mm512_add_ps(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return _mm512_sub_ps(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return _mm512_mul_ps(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return _mm512_div_ps(lhs, rhs); }
        static vec_t set1(float value) { return _mm512_set1_ps(value); }
        static vec_t zero() { return _mm512_setzero_ps(); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) { return _mm512_fmadd_ps(lhs, rhs, acc); }
        static float first(vec_t value) {
            alignas(64) float lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static float reduce_add(vec_t value) {
            alignas(64) float lanes[vec_size];
            storeu(lanes, value);
            float sum = 0.0f;
            for (float lane : lanes) sum += lane;
            return sum;
        }
    };

    template<>
    struct simd_traits<double> {
        using vec_t = __m512d;
        static constexpr size_t vec_size = 8;

        static vec_t loadu(const double* ptr) { return _mm512_loadu_pd(ptr); }
        static void storeu(double* ptr, vec_t value) { _mm512_storeu_pd(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return _mm512_add_pd(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return _mm512_sub_pd(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return _mm512_mul_pd(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return _mm512_div_pd(lhs, rhs); }
        static vec_t set1(double value) { return _mm512_set1_pd(value); }
        static vec_t zero() { return _mm512_setzero_pd(); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) { return _mm512_fmadd_pd(lhs, rhs, acc); }
        static double first(vec_t value) {
            alignas(64) double lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static double reduce_add(vec_t value) {
            alignas(64) double lanes[vec_size];
            storeu(lanes, value);
            double sum = 0.0;
            for (double lane : lanes) sum += lane;
            return sum;
        }
    };
#elif defined(__AVX2__) || defined(__AVX__)
    template<>
    struct simd_traits<float> {
        using vec_t = __m256;
        static constexpr size_t vec_size = 8;

        static vec_t loadu(const float* ptr) { return _mm256_loadu_ps(ptr); }
        static void storeu(float* ptr, vec_t value) { _mm256_storeu_ps(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return _mm256_add_ps(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return _mm256_sub_ps(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return _mm256_mul_ps(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return _mm256_div_ps(lhs, rhs); }
        static vec_t set1(float value) { return _mm256_set1_ps(value); }
        static vec_t zero() { return _mm256_setzero_ps(); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) {
    #if defined(__FMA__)
            return _mm256_fmadd_ps(lhs, rhs, acc);
    #else
            return add(acc, mul(lhs, rhs));
    #endif
        }
        static float first(vec_t value) {
            alignas(32) float lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static float reduce_add(vec_t value) {
            alignas(32) float lanes[vec_size];
            storeu(lanes, value);
            float sum = 0.0f;
            for (float lane : lanes) sum += lane;
            return sum;
        }
    };

    template<>
    struct simd_traits<double> {
        using vec_t = __m256d;
        static constexpr size_t vec_size = 4;

        static vec_t loadu(const double* ptr) { return _mm256_loadu_pd(ptr); }
        static void storeu(double* ptr, vec_t value) { _mm256_storeu_pd(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return _mm256_add_pd(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return _mm256_sub_pd(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return _mm256_mul_pd(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return _mm256_div_pd(lhs, rhs); }
        static vec_t set1(double value) { return _mm256_set1_pd(value); }
        static vec_t zero() { return _mm256_setzero_pd(); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) {
    #if defined(__FMA__)
            return _mm256_fmadd_pd(lhs, rhs, acc);
    #else
            return add(acc, mul(lhs, rhs));
    #endif
        }
        static double first(vec_t value) {
            alignas(32) double lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static double reduce_add(vec_t value) {
            alignas(32) double lanes[vec_size];
            storeu(lanes, value);
            double sum = 0.0;
            for (double lane : lanes) sum += lane;
            return sum;
        }
    };
#elif defined(__SSE2__)
    template<>
    struct simd_traits<float> {
        using vec_t = __m128;
        static constexpr size_t vec_size = 4;

        static vec_t loadu(const float* ptr) { return _mm_loadu_ps(ptr); }
        static void storeu(float* ptr, vec_t value) { _mm_storeu_ps(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return _mm_add_ps(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return _mm_sub_ps(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return _mm_mul_ps(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return _mm_div_ps(lhs, rhs); }
        static vec_t set1(float value) { return _mm_set1_ps(value); }
        static vec_t zero() { return _mm_setzero_ps(); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) { return add(acc, mul(lhs, rhs)); }
        static float first(vec_t value) {
            alignas(16) float lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static float reduce_add(vec_t value) {
            alignas(16) float lanes[vec_size];
            storeu(lanes, value);
            return lanes[0] + lanes[1] + lanes[2] + lanes[3];
        }
    };

    template<>
    struct simd_traits<double> {
        using vec_t = __m128d;
        static constexpr size_t vec_size = 2;

        static vec_t loadu(const double* ptr) { return _mm_loadu_pd(ptr); }
        static void storeu(double* ptr, vec_t value) { _mm_storeu_pd(ptr, value); }
        static vec_t add(vec_t lhs, vec_t rhs) { return _mm_add_pd(lhs, rhs); }
        static vec_t sub(vec_t lhs, vec_t rhs) { return _mm_sub_pd(lhs, rhs); }
        static vec_t mul(vec_t lhs, vec_t rhs) { return _mm_mul_pd(lhs, rhs); }
        static vec_t div(vec_t lhs, vec_t rhs) { return _mm_div_pd(lhs, rhs); }
        static vec_t set1(double value) { return _mm_set1_pd(value); }
        static vec_t zero() { return _mm_setzero_pd(); }
        static vec_t fmadd(vec_t lhs, vec_t rhs, vec_t acc) { return add(acc, mul(lhs, rhs)); }
        static double first(vec_t value) {
            alignas(16) double lanes[vec_size];
            storeu(lanes, value);
            return lanes[0];
        }
        static double reduce_add(vec_t value) {
            alignas(16) double lanes[vec_size];
            storeu(lanes, value);
            return lanes[0] + lanes[1];
        }
    };
#endif

    template<NumericType T, typename VecOp, typename ScalarOp>
    void dense_binary_apply(const T* lhs, const T* rhs, T* out, size_t n, VecOp vec_op, ScalarOp scalar_op) {
        parallel_for_chunks(n, 1 << 18, [&](size_t begin, size_t end) {
            using traits = simd_traits<T>;
            size_t i = begin;
            if constexpr (traits::vec_size > 1) {
                constexpr size_t width = traits::vec_size;
                const size_t vector_end = begin + ((end - begin) / width) * width;
                for (; i < vector_end; i += width) {
                    const auto lhs_vec = traits::loadu(lhs + i);
                    const auto rhs_vec = traits::loadu(rhs + i);
                    traits::storeu(out + i, vec_op(lhs_vec, rhs_vec));
                }
            }
            for (; i < end; ++i) out[i] = scalar_op(lhs[i], rhs[i]);
        }, bandwidth_threads);
    }

    template<NumericType T, typename VecOp, typename ScalarOp>
    void dense_scalar_apply_inplace(T* data, T scalar, size_t n, VecOp vec_op, ScalarOp scalar_op) {
        parallel_for_chunks(n, 1 << 18, [&](size_t begin, size_t end) {
            using traits = simd_traits<T>;
            size_t i = begin;
            if constexpr (traits::vec_size > 1) {
                constexpr size_t width = traits::vec_size;
                const auto scalar_vec = traits::set1(scalar);
                const size_t vector_end = begin + ((end - begin) / width) * width;
                for (; i < vector_end; i += width) {
                    const auto data_vec = traits::loadu(data + i);
                    traits::storeu(data + i, vec_op(data_vec, scalar_vec));
                }
            }
            for (; i < end; ++i) data[i] = scalar_op(data[i], scalar);
        }, bandwidth_threads);
    }

    template<NumericType T>
    void dense_add_scalar_inplace(T* data, T scalar, size_t n) {
        dense_scalar_apply_inplace(data, scalar, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::add(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs + rhs; });
    }

    template<NumericType T>
    void dense_sub_scalar_inplace(T* data, T scalar, size_t n) {
        dense_scalar_apply_inplace(data, scalar, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::sub(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs - rhs; });
    }

    template<NumericType T>
    void dense_mul_scalar_inplace(T* data, T scalar, size_t n) {
        dense_scalar_apply_inplace(data, scalar, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::mul(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs * rhs; });
    }

    template<NumericType T>
    void dense_div_scalar_inplace(T* data, T scalar, size_t n) {
        dense_scalar_apply_inplace(data, scalar, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::div(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs / rhs; });
    }

    template<NumericType T, typename VecOp, typename ScalarOp>
    void dense_scalar_apply_out(const T* src, T scalar, T* out, size_t n, VecOp vec_op, ScalarOp scalar_op, bool scalar_left = false) {
        parallel_for_chunks(n, 1 << 18, [&](size_t begin, size_t end) {
            using traits = simd_traits<T>;
            size_t i = begin;
            if constexpr (traits::vec_size > 1) {
                constexpr size_t width = traits::vec_size;
                const auto scalar_vec = traits::set1(scalar);
                const size_t vector_end = begin + ((end - begin) / width) * width;
                for (; i < vector_end; i += width) {
                    const auto src_vec = traits::loadu(src + i);
                    const auto result = scalar_left ? vec_op(scalar_vec, src_vec) : vec_op(src_vec, scalar_vec);
                    traits::storeu(out + i, result);
                }
            }
            for (; i < end; ++i) out[i] = scalar_left ? scalar_op(scalar, src[i]) : scalar_op(src[i], scalar);
        }, bandwidth_threads);
    }

    template<NumericType T> void dense_add_scalar(const T* src, T scalar, T* out, size_t n) {
        dense_scalar_apply_out(src, scalar, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::add(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs + rhs; });
    }

    template<NumericType T> void dense_sub_scalar(const T* src, T scalar, T* out, size_t n) {
        dense_scalar_apply_out(src, scalar, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::sub(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs - rhs; });
    }

    template<NumericType T> void dense_mul_scalar(const T* src, T scalar, T* out, size_t n) {
        dense_scalar_apply_out(src, scalar, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::mul(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs * rhs; });
    }

    template<NumericType T> void dense_div_scalar(const T* src, T scalar, T* out, size_t n) {
        dense_scalar_apply_out(src, scalar, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::div(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs / rhs; });
    }

    template<NumericType T> void dense_left_sub_scalar(const T* src, T scalar, T* out, size_t n) {
        dense_scalar_apply_out(src, scalar, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::sub(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs - rhs; }, true);
    }

    template<NumericType T> void dense_left_div_scalar(const T* src, T scalar, T* out, size_t n) {
        dense_scalar_apply_out(src, scalar, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::div(lhs_vec, rhs_vec); },
            [](const T& lhs, const T& rhs) { return lhs / rhs; }, true);
    }

    template<typename Fn>
    void parallel_for_chunks(size_t total, size_t min_chunk, Fn&& fn, size_t max_threads = worker_count()) {
        if constexpr (!enable_par_execution) {
            fn(0, total);
            return;
        }
        if (total <= min_chunk) {
            fn(0, total);
            return;
        }

        const size_t threads = std::min(max_threads, std::min(worker_count(), (total + min_chunk - 1) / min_chunk));
        if (threads <= 1) {
            fn(0, total);
            return;
        }

        const size_t chunk = (total + threads - 1) / threads;
        std::vector<std::future<void>> tasks;
        tasks.reserve(threads - 1);
        for (size_t t = 1; t < threads; ++t) {
            const size_t begin = t * chunk;
            if (begin >= total) break;
            const size_t end = std::min(begin + chunk, total);
            tasks.push_back(std::async(std::launch::async, [&, begin, end]() { fn(begin, end); }));
        }
        fn(0, std::min(chunk, total));
        for (auto& task : tasks) task.get();
    }

    template<typename T, typename Fn>
    T parallel_reduce_chunks(size_t total, size_t min_chunk, T init, Fn&& fn, size_t max_threads = worker_count()) {
        if constexpr (!enable_par_execution) {
            return fn(0, total);
        }
        if (total <= min_chunk) {
            return fn(0, total);
        }

        const size_t threads = std::min(max_threads, std::min(worker_count(), (total + min_chunk - 1) / min_chunk));
        if (threads <= 1) {
            return fn(0, total);
        }

        const size_t chunk = (total + threads - 1) / threads;
        std::vector<std::future<T>> tasks;
        tasks.reserve(threads - 1);
        for (size_t t = 1; t < threads; ++t) {
            const size_t begin = t * chunk;
            if (begin >= total) break;
            const size_t end = std::min(begin + chunk, total);
            tasks.push_back(std::async(std::launch::async, [&, begin, end]() { return fn(begin, end); }));
        }
        T result = fn(0, std::min(chunk, total));
        for (auto& task : tasks) result += task.get();
        return result + init;
    }

    template<typename T>
    inline T dot_unrolled(const T* lhs, const T* rhs, size_t n) {
        using traits = simd_traits<T>;
        if constexpr (traits::vec_size > 1) {
            constexpr size_t width = traits::vec_size;
            using vec_t = typename traits::vec_t;
            vec_t acc0 = traits::zero();
            vec_t acc1 = traits::zero();
            vec_t acc2 = traits::zero();
            vec_t acc3 = traits::zero();
            size_t i = 0;
            for (; i + 4 * width - 1 < n; i += 4 * width) {
                acc0 = traits::fmadd(traits::loadu(lhs + i), traits::loadu(rhs + i), acc0);
                acc1 = traits::fmadd(traits::loadu(lhs + i + width), traits::loadu(rhs + i + width), acc1);
                acc2 = traits::fmadd(traits::loadu(lhs + i + 2 * width), traits::loadu(rhs + i + 2 * width), acc2);
                acc3 = traits::fmadd(traits::loadu(lhs + i + 3 * width), traits::loadu(rhs + i + 3 * width), acc3);
            }
            vec_t acc = traits::add(traits::add(acc0, acc1), traits::add(acc2, acc3));
            for (; i + width - 1 < n; i += width) {
                acc = traits::fmadd(traits::loadu(lhs + i), traits::loadu(rhs + i), acc);
            }
            T sum = traits::reduce_add(acc);
            for (; i < n; ++i) sum += lhs[i] * rhs[i];
            return sum;
        } else {
            T acc0 = T(0), acc1 = T(0), acc2 = T(0), acc3 = T(0);
            size_t i = 0;
            for (; i + 15 < n; i += 16) {
                acc0 += lhs[i] * rhs[i] + lhs[i + 4] * rhs[i + 4] + lhs[i + 8] * rhs[i + 8] + lhs[i + 12] * rhs[i + 12];
                acc1 += lhs[i + 1] * rhs[i + 1] + lhs[i + 5] * rhs[i + 5] + lhs[i + 9] * rhs[i + 9] + lhs[i + 13] * rhs[i + 13];
                acc2 += lhs[i + 2] * rhs[i + 2] + lhs[i + 6] * rhs[i + 6] + lhs[i + 10] * rhs[i + 10] + lhs[i + 14] * rhs[i + 14];
                acc3 += lhs[i + 3] * rhs[i + 3] + lhs[i + 7] * rhs[i + 7] + lhs[i + 11] * rhs[i + 11] + lhs[i + 15] * rhs[i + 15];
            }
            T sum = acc0 + acc1 + acc2 + acc3;
            for (; i < n; ++i) sum += lhs[i] * rhs[i];
            return sum;
        }
    }

    template<typename T>
    void transpose_dense_into(const T* src, T* dst, size_t rows, size_t cols, size_t max_threads = worker_count()) {
        parallel_for_chunks(rows, 16, [&](size_t row_begin, size_t row_end) {
            for (size_t i = row_begin; i < row_end; ++i) {
                const size_t base = i * cols;
                for (size_t j = 0; j < cols; ++j) dst[j * rows + i] = src[base + j];
            }
        }, max_threads);
    }

    template<typename T>
    std::vector<T> transpose_dense(const T* src, size_t rows, size_t cols, size_t max_threads = worker_count()) {
        std::vector<T> dst(rows * cols);
        transpose_dense_into(src, dst.data(), rows, cols, max_threads);
        return dst;
    }

    template<typename T>
    void dense_add(const T* lhs, const T* rhs, T* out, size_t n) {
        dense_binary_apply(lhs, rhs, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::add(lhs_vec, rhs_vec); },
            [](const T& lhs_value, const T& rhs_value) { return lhs_value + rhs_value; });
    }

    template<typename T>
    void dense_sub(const T* lhs, const T* rhs, T* out, size_t n) {
        dense_binary_apply(lhs, rhs, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::sub(lhs_vec, rhs_vec); },
            [](const T& lhs_value, const T& rhs_value) { return lhs_value - rhs_value; });
    }

    template<typename T>
    void dense_mul(const T* lhs, const T* rhs, T* out, size_t n) {
        dense_binary_apply(lhs, rhs, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::mul(lhs_vec, rhs_vec); },
            [](const T& lhs_value, const T& rhs_value) { return lhs_value * rhs_value; });
    }

    template<typename T>
    void dense_div(const T* lhs, const T* rhs, T* out, size_t n) {
        dense_binary_apply(lhs, rhs, out, n,
            [](auto lhs_vec, auto rhs_vec) { return simd_traits<T>::div(lhs_vec, rhs_vec); },
            [](const T& lhs_value, const T& rhs_value) { return lhs_value / rhs_value; });
    }

    template<typename T, typename Op>
    void dense_scalar_apply(const T* src, T* out, size_t n, Op&& op) {
        parallel_for_chunks(n, 1 << 18, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) out[i] = op(src[i]);
        }, bandwidth_threads);
    }

    template<typename T>
    void dense_blocked_matmul(const T* a, const T* b_t, T* c, size_t m, size_t n, size_t p, const detail::MatmulTuning& tuning) {
        std::fill(c, c + m * p, T(0));
        parallel_for_chunks(m, matmul_par_threshold, [&](size_t row_begin, size_t row_end) {
            for (size_t i0 = row_begin; i0 < row_end; i0 += tuning.block_m) {
                const size_t i_max = std::min(i0 + tuning.block_m, row_end);
                for (size_t j0 = 0; j0 < p; j0 += tuning.block_n) {
                    const size_t j_max = std::min(j0 + tuning.block_n, p);
                    for (size_t k0 = 0; k0 < n; k0 += tuning.block_k) {
                        const size_t k_max = std::min(k0 + tuning.block_k, n);
                        for (size_t i = i0; i < i_max; ++i) {
                            const T* a_row = a + i * n;
                            T* c_row = c + i * p;
                            for (size_t j = j0; j < j_max; ++j) {
                                const T* b_row = b_t + j * n;
                                c_row[j] += dot_unrolled(a_row + k0, b_row + k0, k_max - k0);
                            }
                        }
                    }
                }
            }
        }, tuning.threads);
    }

    template<typename T>
    void copy_square_block(const T* src, size_t leading_dim, size_t row_offset, size_t col_offset, T* dst, size_t block_size) {
        for (size_t row = 0; row < block_size; ++row) {
            const T* src_row = src + (row_offset + row) * leading_dim + col_offset;
            std::copy_n(src_row, block_size, dst + row * block_size);
        }
    }

    template<typename T>
    void write_square_block(T* dst, size_t leading_dim, size_t row_offset, size_t col_offset, const T* src, size_t block_size) {
        for (size_t row = 0; row < block_size; ++row) {
            T* dst_row = dst + (row_offset + row) * leading_dim + col_offset;
            std::copy_n(src + row * block_size, block_size, dst_row);
        }
    }

    template<typename T>
    void dense_leaf_matmul_square(const T* a, const T* b, T* c, size_t n, const detail::MatmulTuning& tuning, size_t transpose_threads) {
        auto b_transposed = transpose_dense(b, n, n, transpose_threads);
        dense_blocked_matmul(a, b_transposed.data(), c, n, n, n, tuning);
    }

    inline size_t next_power_of_two(size_t value) {
        size_t power = 1;
        while (power < value) power <<= 1;
        return power;
    }

    template<typename T>
    void dense_strassen_square_recursive(const T* a, const T* b, T* c, size_t n,
                                         const detail::MatmulTuning& tuning, size_t transpose_threads) {
        if (n <= strassen_leaf_threshold) {
            dense_leaf_matmul_square(a, b, c, n, tuning, transpose_threads);
            return;
        }

        const size_t half = n / 2;
        const size_t block_elems = half * half;
        using Buffer = std::vector<T, NoInitAllocator<T>>;

        Buffer a11(block_elems), a12(block_elems), a21(block_elems), a22(block_elems);
        Buffer b11(block_elems), b12(block_elems), b21(block_elems), b22(block_elems);
        copy_square_block(a, n, 0, 0, a11.data(), half);
        copy_square_block(a, n, 0, half, a12.data(), half);
        copy_square_block(a, n, half, 0, a21.data(), half);
        copy_square_block(a, n, half, half, a22.data(), half);
        copy_square_block(b, n, 0, 0, b11.data(), half);
        copy_square_block(b, n, 0, half, b12.data(), half);
        copy_square_block(b, n, half, 0, b21.data(), half);
        copy_square_block(b, n, half, half, b22.data(), half);

        Buffer s_lhs(block_elems), s_rhs(block_elems);
        Buffer m1(block_elems), m2(block_elems), m3(block_elems), m4(block_elems), m5(block_elems), m6(block_elems), m7(block_elems);
        Buffer c11(block_elems), c12(block_elems), c21(block_elems), c22(block_elems);

        dense_add(a11.data(), a22.data(), s_lhs.data(), block_elems);
        dense_add(b11.data(), b22.data(), s_rhs.data(), block_elems);
        dense_strassen_square_recursive(s_lhs.data(), s_rhs.data(), m1.data(), half, tuning, transpose_threads);

        dense_add(a21.data(), a22.data(), s_lhs.data(), block_elems);
        dense_strassen_square_recursive(s_lhs.data(), b11.data(), m2.data(), half, tuning, transpose_threads);

        dense_sub(b12.data(), b22.data(), s_rhs.data(), block_elems);
        dense_strassen_square_recursive(a11.data(), s_rhs.data(), m3.data(), half, tuning, transpose_threads);

        dense_sub(b21.data(), b11.data(), s_rhs.data(), block_elems);
        dense_strassen_square_recursive(a22.data(), s_rhs.data(), m4.data(), half, tuning, transpose_threads);

        dense_add(a11.data(), a12.data(), s_lhs.data(), block_elems);
        dense_strassen_square_recursive(s_lhs.data(), b22.data(), m5.data(), half, tuning, transpose_threads);

        dense_sub(a21.data(), a11.data(), s_lhs.data(), block_elems);
        dense_add(b11.data(), b12.data(), s_rhs.data(), block_elems);
        dense_strassen_square_recursive(s_lhs.data(), s_rhs.data(), m6.data(), half, tuning, transpose_threads);

        dense_sub(a12.data(), a22.data(), s_lhs.data(), block_elems);
        dense_add(b21.data(), b22.data(), s_rhs.data(), block_elems);
        dense_strassen_square_recursive(s_lhs.data(), s_rhs.data(), m7.data(), half, tuning, transpose_threads);

        dense_add(m1.data(), m4.data(), c11.data(), block_elems);
        dense_sub(c11.data(), m5.data(), c11.data(), block_elems);
        dense_add(c11.data(), m7.data(), c11.data(), block_elems);
        dense_add(m3.data(), m5.data(), c12.data(), block_elems);
        dense_add(m2.data(), m4.data(), c21.data(), block_elems);
        dense_sub(m1.data(), m2.data(), c22.data(), block_elems);
        dense_add(c22.data(), m3.data(), c22.data(), block_elems);
        dense_add(c22.data(), m6.data(), c22.data(), block_elems);

        write_square_block(c, n, 0, 0, c11.data(), half);
        write_square_block(c, n, 0, half, c12.data(), half);
        write_square_block(c, n, half, 0, c21.data(), half);
        write_square_block(c, n, half, half, c22.data(), half);
    }

    template<typename T>
    void dense_strassen_square_padded(const T* a, const T* b, T* c, size_t n,
                                      const detail::MatmulTuning& tuning, size_t transpose_threads) {
        if (n <= strassen_leaf_threshold) {
            dense_leaf_matmul_square(a, b, c, n, tuning, transpose_threads);
            return;
        }

        const size_t padded = next_power_of_two(n);
        if (padded == n && (n % 2 == 0)) {
            dense_strassen_square_recursive(a, b, c, n, tuning, transpose_threads);
            return;
        }

        using Buffer = std::vector<T, NoInitAllocator<T>>;
        Buffer a_padded(padded * padded, T(0));
        Buffer b_padded(padded * padded, T(0));
        Buffer c_padded(padded * padded, T(0));
        for (size_t row = 0; row < n; ++row) {
            std::copy_n(a + row * n, n, a_padded.data() + row * padded);
            std::copy_n(b + row * n, n, b_padded.data() + row * padded);
        }
        dense_strassen_square_recursive(a_padded.data(), b_padded.data(), c_padded.data(), padded, tuning, transpose_threads);
        for (size_t row = 0; row < n; ++row) {
            std::copy_n(c_padded.data() + row * padded, n, c + row * n);
        }
    }

    template<typename T>
    void dense_matmul_dispatch(const T* a, const T* b, T* c, size_t m, size_t n, size_t p,
                               const detail::MatmulTuning& tuning, size_t transpose_threads) {
        if constexpr (std::is_floating_point_v<T>) {
            if (m == n && n == p && m >= strassen_threshold) {
                dense_strassen_square_padded(a, b, c, m, tuning, transpose_threads);
                return;
            }
        }

        auto& b_transposed = detail::thread_local_dense_buffer<T, 0>(n * p);
        transpose_dense_into(b, b_transposed.data(), n, p, transpose_threads);
        dense_blocked_matmul(a, b_transposed.data(), c, m, n, p, tuning);
    }
    
    template<NumericType T> bool _isnan(T val) { return std::is_floating_point_v<T> ? std::isnan(static_cast<double>(val)) : false; }
    template<NumericType T> bool _isinf(T val) { return std::is_floating_point_v<T> ? std::isinf(static_cast<double>(val)) : false; }
    template<NumericType T> bool is_overflow(T val) {
        if constexpr (std::is_same_v<T, Complex>) return abs_value(val) > overflow_threshold;
        else if constexpr (std::is_unsigned_v<T>) return val > static_cast<T>(overflow_threshold);
        else return abs_value(val) > overflow_threshold;
    }

    template<typename T>
    struct is_mat : std::false_type {};

    template<NumericType T>
    struct is_mat<Mat<T>> : std::true_type {};

    template<typename T>
    inline constexpr bool is_mat_v = is_mat<std::decay_t<T>>::value;

        template<typename T>
        struct is_initializer_list : std::false_type {};

        template<typename T>
        struct is_initializer_list<std::initializer_list<T>> : std::true_type {};

        template<typename Shape>
        concept ShapeContainer = requires(const std::remove_cvref_t<Shape>& shape_like) {
                typename std::remove_cvref_t<Shape>::value_type;
                shape_like.begin();
                shape_like.end();
        } && std::is_integral_v<typename std::remove_cvref_t<Shape>::value_type>
            && !is_initializer_list<std::remove_cvref_t<Shape>>::value
            && !is_mat_v<std::remove_cvref_t<Shape>>;

    template<typename Operand>
    using ExprStorage = std::conditional_t<is_mat_v<Operand>, std::reference_wrapper<const std::decay_t<Operand>>, std::decay_t<Operand>>;

    template<typename Operand>
    ExprStorage<Operand> make_expr_storage(const Operand& operand) {
        if constexpr (is_mat_v<Operand>) return std::cref(operand);
        else return operand;
    }

    template<typename Storage>
    decltype(auto) access_expr_storage(const Storage& storage) {
        if constexpr (requires { storage.get(); }) return storage.get();
        else return (storage);
    }

    template<typename Expr>
    concept LazyArrayExpr = requires(const Expr& expr, size_t idx) {
        typename Expr::value_type;
        { expr.size() } -> std::convertible_to<size_t>;
        { expr.shape_vec() } -> std::same_as<const std::vector<size_t>&>;
        { expr.eval_at(idx) } -> std::convertible_to<typename Expr::value_type>;
    };

    struct AddOp {
        template<typename T>
        static T apply(const T& lhs, const T& rhs) { return lhs + rhs; }
    };

    struct SubOp {
        template<typename T>
        static T apply(const T& lhs, const T& rhs) { return lhs - rhs; }
    };

    struct MulOp {
        template<typename T>
        static T apply(const T& lhs, const T& rhs) { return lhs * rhs; }
    };

    struct DivOp {
        template<typename T>
        static T apply(const T& lhs, const T& rhs) { return lhs / rhs; }
    };

    template<NumericType T, typename Op>
    struct dense_expr_kernel {
        static bool binary(const T*, const T*, T*, size_t) { return false; }
        static bool scalar(const T*, T, T*, size_t) { return false; }
        static bool left_scalar(const T*, T, T*, size_t) { return false; }
    };

    template<NumericType T>
    struct dense_expr_kernel<T, AddOp> {
        static bool binary(const T* lhs, const T* rhs, T* out, size_t n) { dense_add(lhs, rhs, out, n); return true; }
        static bool scalar(const T* src, T scalar, T* out, size_t n) { dense_add_scalar(src, scalar, out, n); return true; }
        static bool left_scalar(const T* src, T scalar, T* out, size_t n) { dense_add_scalar(src, scalar, out, n); return true; }
    };

    template<NumericType T>
    struct dense_expr_kernel<T, SubOp> {
        static bool binary(const T* lhs, const T* rhs, T* out, size_t n) { dense_sub(lhs, rhs, out, n); return true; }
        static bool scalar(const T* src, T scalar, T* out, size_t n) { dense_sub_scalar(src, scalar, out, n); return true; }
        static bool left_scalar(const T* src, T scalar, T* out, size_t n) { dense_left_sub_scalar(src, scalar, out, n); return true; }
    };

    template<NumericType T>
    struct dense_expr_kernel<T, MulOp> {
        static bool binary(const T* lhs, const T* rhs, T* out, size_t n) { dense_mul(lhs, rhs, out, n); return true; }
        static bool scalar(const T* src, T scalar, T* out, size_t n) { dense_mul_scalar(src, scalar, out, n); return true; }
        static bool left_scalar(const T* src, T scalar, T* out, size_t n) { dense_mul_scalar(src, scalar, out, n); return true; }
    };

    template<NumericType T>
    struct dense_expr_kernel<T, DivOp> {
        static bool binary(const T* lhs, const T* rhs, T* out, size_t n) { dense_div(lhs, rhs, out, n); return true; }
        static bool scalar(const T* src, T scalar, T* out, size_t n) { dense_div_scalar(src, scalar, out, n); return true; }
        static bool left_scalar(const T* src, T scalar, T* out, size_t n) { dense_left_div_scalar(src, scalar, out, n); return true; }
    };

    template<typename Expr>
    auto dense_expr_ptr_or_null(const Expr& expr) -> const typename Expr::value_type* {
        if constexpr (is_mat_v<Expr>) return expr.dense_data_if_contiguous();
        else return nullptr;
    }

    enum class CompareKind { greater, less, greater_equal, less_equal, equal, not_equal };

    template<CompareKind Kind>
    struct CompareOp {
        template<typename Lhs, typename Rhs>
        static bool apply(const Lhs& lhs, const Rhs& rhs) {
            if constexpr (requires { lhs <=> rhs; }) {
                const auto comparison = lhs <=> rhs;
                if constexpr (Kind == CompareKind::greater) return std::is_gt(comparison);
                if constexpr (Kind == CompareKind::less) return std::is_lt(comparison);
                if constexpr (Kind == CompareKind::greater_equal) return std::is_gteq(comparison);
                if constexpr (Kind == CompareKind::less_equal) return std::is_lteq(comparison);
                if constexpr (Kind == CompareKind::equal) return std::is_eq(comparison);
                return std::is_neq(comparison);
            } else {
                if constexpr (Kind == CompareKind::greater) return lhs > rhs;
                if constexpr (Kind == CompareKind::less) return lhs < rhs;
                if constexpr (Kind == CompareKind::greater_equal) return lhs >= rhs;
                if constexpr (Kind == CompareKind::less_equal) return lhs <= rhs;
                if constexpr (Kind == CompareKind::equal) return lhs == rhs;
                return lhs != rhs;
            }
        }
    };

    struct LogicalAndOp {
        template<typename T>
        static bool apply(const T& lhs, const T& rhs) { return static_cast<bool>(lhs) && static_cast<bool>(rhs); }
    };

    struct LogicalOrOp {
        template<typename T>
        static bool apply(const T& lhs, const T& rhs) { return static_cast<bool>(lhs) || static_cast<bool>(rhs); }
    };

    struct LogicalXorOp {
        template<typename T>
        static bool apply(const T& lhs, const T& rhs) { return static_cast<bool>(lhs) != static_cast<bool>(rhs); }
    };

    struct LogicalNotOp {
        template<typename T>
        static bool apply(const T& value) { return !static_cast<bool>(value); }
    };

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs, typename Op>
    class BinaryExpr {
    public:
        using value_type = typename std::decay_t<Lhs>::value_type;

        BinaryExpr(const Lhs& lhs_value, const Rhs& rhs_value)
            : lhs(make_expr_storage(lhs_value)),
              rhs(make_expr_storage(rhs_value)),
              shape_cache(detail::broadcast_shape(lhs_value.shape_vec(), rhs_value.shape_vec())),
              size_cache(std::accumulate(shape_cache.begin(), shape_cache.end(), size_t(1), std::multiplies<>())),
              out_strides(detail::compute_strides(shape_cache)),
              lhs_shape_cache(lhs_value.shape_vec()),
              rhs_shape_cache(rhs_value.shape_vec()),
              lhs_strides(detail::compute_strides(lhs_shape_cache)),
              rhs_strides(detail::compute_strides(rhs_shape_cache)) {
        }

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        value_type eval_at(size_t idx) const {
            const size_t lhs_index = detail::broadcast_offset(idx, shape_cache, out_strides, lhs_shape_cache, lhs_strides);
            const size_t rhs_index = detail::broadcast_offset(idx, shape_cache, out_strides, rhs_shape_cache, rhs_strides);
            return Op::template apply<value_type>(access_expr_storage(lhs).eval_at(lhs_index), access_expr_storage(rhs).eval_at(rhs_index));
        }
        value_type operator[](size_t idx) const { return eval_at(idx); }
        bool try_eval_dense_into(value_type* out) const {
            if (lhs_shape_cache != shape_cache || rhs_shape_cache != shape_cache) return false;
            const auto* lhs_ptr = dense_expr_ptr_or_null(access_expr_storage(lhs));
            const auto* rhs_ptr = dense_expr_ptr_or_null(access_expr_storage(rhs));
            if (lhs_ptr == nullptr || rhs_ptr == nullptr) return false;
            return dense_expr_kernel<value_type, Op>::binary(lhs_ptr, rhs_ptr, out, size_cache);
        }

    private:
        ExprStorage<Lhs> lhs;
        ExprStorage<Rhs> rhs;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
        std::vector<size_t> out_strides;
        std::vector<size_t> lhs_shape_cache;
        std::vector<size_t> rhs_shape_cache;
        std::vector<size_t> lhs_strides;
        std::vector<size_t> rhs_strides;
    };

    template<LazyArrayExpr Expr, NumericType Scalar, typename Op>
    class ScalarExpr {
    public:
        using value_type = typename std::decay_t<Expr>::value_type;

        ScalarExpr(const Expr& expr_value, Scalar scalar_value)
            : expr(make_expr_storage(expr_value)), scalar(static_cast<value_type>(scalar_value)), shape_cache(expr_value.shape_vec()), size_cache(expr_value.size()) {}

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        value_type eval_at(size_t idx) const { return Op::template apply<value_type>(access_expr_storage(expr).eval_at(idx), scalar); }
        value_type operator[](size_t idx) const { return eval_at(idx); }
        bool try_eval_dense_into(value_type* out) const {
            const auto* expr_ptr = dense_expr_ptr_or_null(access_expr_storage(expr));
            if (expr_ptr == nullptr) return false;
            return dense_expr_kernel<value_type, Op>::scalar(expr_ptr, scalar, out, size_cache);
        }

    private:
        ExprStorage<Expr> expr;
        value_type scalar;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
    };

    template<LazyArrayExpr Expr, NumericType Scalar, typename Op>
    class LeftScalarExpr {
    public:
        using value_type = typename std::decay_t<Expr>::value_type;

        LeftScalarExpr(Scalar scalar_value, const Expr& expr_value)
            : scalar(static_cast<value_type>(scalar_value)), expr(make_expr_storage(expr_value)), shape_cache(expr_value.shape_vec()), size_cache(expr_value.size()) {}

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        value_type eval_at(size_t idx) const { return Op::template apply<value_type>(scalar, access_expr_storage(expr).eval_at(idx)); }
        value_type operator[](size_t idx) const { return eval_at(idx); }
        bool try_eval_dense_into(value_type* out) const {
            const auto* expr_ptr = dense_expr_ptr_or_null(access_expr_storage(expr));
            if (expr_ptr == nullptr) return false;
            return dense_expr_kernel<value_type, Op>::left_scalar(expr_ptr, scalar, out, size_cache);
        }

    private:
        value_type scalar;
        ExprStorage<Expr> expr;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
    };

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs, typename Op>
    class BoolBinaryExpr {
    public:
        using value_type = bool;

        BoolBinaryExpr(const Lhs& lhs_value, const Rhs& rhs_value)
            : lhs(make_expr_storage(lhs_value)),
              rhs(make_expr_storage(rhs_value)),
              shape_cache(detail::broadcast_shape(lhs_value.shape_vec(), rhs_value.shape_vec())),
              size_cache(std::accumulate(shape_cache.begin(), shape_cache.end(), size_t(1), std::multiplies<>())),
              out_strides(detail::compute_strides(shape_cache)),
              lhs_shape_cache(lhs_value.shape_vec()),
              rhs_shape_cache(rhs_value.shape_vec()),
              lhs_strides(detail::compute_strides(lhs_shape_cache)),
              rhs_strides(detail::compute_strides(rhs_shape_cache)) {}

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        bool eval_at(size_t idx) const {
            const size_t lhs_index = detail::broadcast_offset(idx, shape_cache, out_strides, lhs_shape_cache, lhs_strides);
            const size_t rhs_index = detail::broadcast_offset(idx, shape_cache, out_strides, rhs_shape_cache, rhs_strides);
            return Op::apply(access_expr_storage(lhs).eval_at(lhs_index), access_expr_storage(rhs).eval_at(rhs_index));
        }
        bool operator[](size_t idx) const { return eval_at(idx); }

    private:
        ExprStorage<Lhs> lhs;
        ExprStorage<Rhs> rhs;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
        std::vector<size_t> out_strides;
        std::vector<size_t> lhs_shape_cache;
        std::vector<size_t> rhs_shape_cache;
        std::vector<size_t> lhs_strides;
        std::vector<size_t> rhs_strides;
    };

    template<LazyArrayExpr Expr, NumericType Scalar, typename Op>
    class BoolScalarExpr {
    public:
        using value_type = bool;

        BoolScalarExpr(const Expr& expr_value, Scalar scalar_value)
            : expr(make_expr_storage(expr_value)), scalar(static_cast<typename std::decay_t<Expr>::value_type>(scalar_value)), shape_cache(expr_value.shape_vec()), size_cache(expr_value.size()) {}

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        bool eval_at(size_t idx) const { return Op::apply(access_expr_storage(expr).eval_at(idx), scalar); }
        bool operator[](size_t idx) const { return eval_at(idx); }

    private:
        ExprStorage<Expr> expr;
        typename std::decay_t<Expr>::value_type scalar;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
    };

    template<NumericType Scalar, LazyArrayExpr Expr, typename Op>
    class BoolLeftScalarExpr {
    public:
        using value_type = bool;

        BoolLeftScalarExpr(Scalar scalar_value, const Expr& expr_value)
            : scalar(static_cast<typename std::decay_t<Expr>::value_type>(scalar_value)), expr(make_expr_storage(expr_value)), shape_cache(expr_value.shape_vec()), size_cache(expr_value.size()) {}

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        bool eval_at(size_t idx) const { return Op::apply(scalar, access_expr_storage(expr).eval_at(idx)); }
        bool operator[](size_t idx) const { return eval_at(idx); }

    private:
        typename std::decay_t<Expr>::value_type scalar;
        ExprStorage<Expr> expr;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
    };

    template<LazyArrayExpr Expr, typename Op>
    class BoolUnaryExpr {
    public:
        using value_type = bool;

        explicit BoolUnaryExpr(const Expr& expr_value)
            : expr(make_expr_storage(expr_value)), shape_cache(expr_value.shape_vec()), size_cache(expr_value.size()) {}

        size_t size() const { return size_cache; }
        const std::vector<size_t>& shape_vec() const { return shape_cache; }
        bool eval_at(size_t idx) const { return Op::apply(access_expr_storage(expr).eval_at(idx)); }
        bool operator[](size_t idx) const { return eval_at(idx); }

    private:
        ExprStorage<Expr> expr;
        std::vector<size_t> shape_cache;
        size_t size_cache = 0;
    };

    struct RNG {
        std::mt19937 gen{std::random_device{}()};
        template<NumericType T> T rand() {
            if constexpr (std::is_same_v<T, Complex>) {
                return Complex(std::uniform_real_distribution<double>(0.0, 1.0)(gen), std::uniform_real_distribution<double>(0.0, 1.0)(gen));
            } else {
                return std::uniform_real_distribution<T>(0, 1)(gen);
            }
        }
        template<NumericType T> T randn() {
            if constexpr (std::is_same_v<T, Complex>) {
                return Complex(std::normal_distribution<double>(0.0, 1.0)(gen), std::normal_distribution<double>(0.0, 1.0)(gen));
            } else {
                return std::normal_distribution<T>(0, 1)(gen);
            }
        }
        template<NumericType T> T randint(T min, T max) {
            if constexpr (std::is_same_v<T, Complex>) {
                return Complex(std::uniform_int_distribution<int>(static_cast<int>(min.real()), static_cast<int>(max.real()) - 1)(gen), 0.0);
            } else {
                return std::uniform_int_distribution<T>(min, max - 1)(gen);
            }
        }
    };
    inline RNG global_rng;

    } // namespace detail

    using detail::AddOp;
    using detail::BinaryExpr;
    using detail::BoolBinaryExpr;
    using detail::BoolLeftScalarExpr;
    using detail::BoolScalarExpr;
    using detail::BoolUnaryExpr;
    using detail::CompareKind;
    using detail::CompareOp;
    using detail::DivOp;
    using detail::ExprStorage;
    using detail::LazyArrayExpr;
    using detail::LeftScalarExpr;
    using detail::LogicalAndOp;
    using detail::LogicalNotOp;
    using detail::LogicalOrOp;
    using detail::LogicalXorOp;
    using detail::MulOp;
    using detail::ScalarExpr;
    using detail::SubOp;
    using detail::access_expr_storage;
    using detail::_isinf;
    using detail::_isnan;
    using detail::dense_add;
    using detail::dense_add_scalar;
    using detail::dense_add_scalar_inplace;
    using detail::dense_blocked_matmul;
    using detail::dense_div;
    using detail::dense_div_scalar;
    using detail::dense_div_scalar_inplace;
    using detail::dense_expr_kernel;
    using detail::dense_left_div_scalar;
    using detail::dense_left_sub_scalar;
    using detail::dense_matmul_dispatch;
    using detail::dense_mul;
    using detail::dense_mul_scalar;
    using detail::dense_mul_scalar_inplace;
    using detail::dense_scalar_apply;
    using detail::dense_sub;
    using detail::dense_sub_scalar;
    using detail::dense_sub_scalar_inplace;
    using detail::dense_expr_ptr_or_null;
    using detail::dot_unrolled;
    using detail::global_rng;
    using detail::is_mat;
    using detail::is_mat_v;
    using detail::is_overflow;
    using detail::make_expr_storage;
    using detail::parallel_for_chunks;
    using detail::parallel_reduce_chunks;
    using detail::simd_traits;
    using detail::transpose_dense;
    using detail::transpose_dense_into;
    using detail::worker_count;

    // ==================== 2. CSR 稀疏矩阵 ====================
    template<NumericType T>
    struct CSRMatrix {
        size_t rows = 0, cols = 0, nnz = 0;
        std::vector<size_t> row_ptr, col_idx;
        std::vector<T> values;

        CSRMatrix() = default;
        CSRMatrix(size_t m, size_t n) : rows(m), cols(n) { row_ptr.resize(m + 1, 0); }

        template<typename DenseLike>
        CSRMatrix(const DenseLike& dense_data, size_t m, size_t n, double threshold = sparse_threshold) {
            rows = m; cols = n;
            row_ptr.resize(m + 1, 0);
            for (size_t i = 0; i < m; ++i) {
                row_ptr[i] = nnz;
                for (size_t j = 0; j < n; ++j) {
                    T val = static_cast<T>(dense_data[i * n + j]);
                    if (std::abs(real_component(val)) > threshold && !is_overflow(val)) {
                        values.push_back(val); col_idx.push_back(j); nnz++;
                    }
                }
            }
            row_ptr[m] = nnz;
        }

        std::vector<T> to_dense() const {
            std::vector<T> dense(rows * cols, T(0));
            for (size_t i = 0; i < rows; ++i) {
                for (size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                    dense[i * cols + col_idx[k]] = values[k];
                }
            }
            return dense;
        }
    };

    template<NumericType T>
    CSRMatrix<T> csr_matmul(const CSRMatrix<T>& A, const CSRMatrix<T>& B) {
        assert(A.cols == B.rows);
        CSRMatrix<T> C(A.rows, B.cols);
        std::vector<std::vector<std::pair<size_t, T>>> local_rows(A.rows);

        auto compute_row = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                std::unordered_map<size_t, T> accum;
            for (size_t a_k = A.row_ptr[i]; a_k < A.row_ptr[i + 1]; ++a_k) {
                T a_val = A.values[a_k];
                size_t a_col = A.col_idx[a_k];
                for (size_t b_k = B.row_ptr[a_col]; b_k < B.row_ptr[a_col + 1]; ++b_k) {
                        accum[B.col_idx[b_k]] += a_val * B.values[b_k];
                    }
                }
                std::vector<std::pair<size_t, T>> row_temp;
                row_temp.reserve(accum.size());
                for (const auto& [col, val] : accum) row_temp.emplace_back(col, val);
                std::sort(row_temp.begin(), row_temp.end(), [](auto& a, auto& b) { return a.first < b.first; });
                local_rows[i] = std::move(row_temp);
            }
        };

        parallel_for_chunks(A.rows, 16, compute_row);

        C.row_ptr[0] = 0;
        for (size_t i = 0; i < A.rows; ++i) {
            for (const auto& [col, val] : local_rows[i]) {
                if (std::abs(real_component(val)) > sparse_threshold) {
                    C.values.push_back(val); C.col_idx.push_back(col); C.nnz++;
                }
            }
            C.row_ptr[i + 1] = C.nnz;
        }
        return C;
    }

    // ==================== 3. 核心：Mat 矩阵类 ====================
    template<NumericType T>
    class Mat {
    public:
        using value_type = T;
        using dtype = T;
        using DenseStorage = std::vector<T, NoInitAllocator<T>>;

        template<std::size_t Rank>
        static Mat uninitialized(const std::array<size_t, Rank>& s, PrecisionMode mode = PrecisionMode::DOUBLE) {
            return uninitialized(std::vector<size_t>(s.begin(), s.end()), mode);
        }

        static Mat uninitialized(const std::vector<size_t>& s, PrecisionMode mode = PrecisionMode::DOUBLE) {
            Mat result;
            result.shape = s;
            result.is_sparse = false;
            result.sparse_data = CSRMatrix<T>();
            result.precision_mode = mode;
            const size_t total = std::accumulate(s.begin(), s.end(), size_t(1), std::multiplies<>());
            result.dense_data.resize(total);
            return result;
        }

        DenseStorage dense_data;
        std::vector<size_t> shape;
        bool is_sparse = false;
        CSRMatrix<T> sparse_data;
        PrecisionMode precision_mode = PrecisionMode::DOUBLE;

        Mat() = default;

        template<LazyArrayExpr Expr>
        requires std::is_convertible_v<typename Expr::value_type, T>
        Mat(const Expr& expr) {
            assign_from_expr(expr);
        }

        // 支持 std::array 构造
        template<std::size_t Rank>
        Mat(const std::array<size_t, Rank>& s, T val = T(0), PrecisionMode mode = PrecisionMode::DOUBLE) {
            shape.assign(s.begin(), s.end());
            size_t total = std::accumulate(s.begin(), s.end(), 1UL, std::multiplies<>());
            dense_data.assign(total, val);
            precision_mode = mode;
        }

        // 支持 std::vector 构造 (修复编译错误的核心)
        Mat(const std::vector<size_t>& s, T val = T(0), PrecisionMode mode = PrecisionMode::DOUBLE) {
            shape = s;
            size_t total = std::accumulate(s.begin(), s.end(), 1UL, std::multiplies<>());
            dense_data.assign(total, val);
            precision_mode = mode;
        }

        Mat(std::initializer_list<T> list) { 
            shape = {list.size()}; 
            dense_data = list; 
        }

        Mat(std::initializer_list<std::initializer_list<T>> list) {
            shape = {list.size(), list.begin()->size()};
            dense_data.reserve(shape[0] * shape[1]);
            for (auto& row : list) { dense_data.insert(dense_data.end(), row.begin(), row.end()); }
        }

        template<LazyArrayExpr Expr>
        requires std::is_convertible_v<typename Expr::value_type, T>
        Mat& operator=(const Expr& expr) {
            assign_from_expr(expr);
            return *this;
        }

        size_t ndim() const { return shape.size(); }
        size_t size() const { return is_sparse ? sparse_data.rows * sparse_data.cols : dense_data.size(); }
        size_t nnz() const { return is_sparse ? sparse_data.nnz : dense_data.size(); }
        const std::vector<size_t>& shape_vec() const { return shape; }
        T eval_at(size_t idx) const { return (*this)[idx]; }
        const T* dense_data_if_contiguous() const { return is_sparse ? nullptr : dense_data.data(); }
        T* dense_data_if_contiguous() { return is_sparse ? nullptr : dense_data.data(); }
        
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

        typename DenseStorage::reference operator[](size_t idx) {
            if (is_sparse) {
                to_dense();
            }
            return dense_data[idx];
        }

        T operator[](size_t idx) const {
            if (is_sparse) {
                size_t i = idx / shape[1], j = idx % shape[1];
                for (size_t k = sparse_data.row_ptr[i]; k < sparse_data.row_ptr[i+1]; ++k) {
                    if (sparse_data.col_idx[k] == j) return sparse_data.values[k];
                }
                return T(0);
            }
            return dense_data[idx];
        }

        typename DenseStorage::reference at(const std::vector<size_t>& coords) {
            assert(coords.size() == shape.size());
            if (is_sparse) to_dense();
            return dense_data[detail::ravel_index(coords, shape)];
        }

        T at(const std::vector<size_t>& coords) const {
            assert(coords.size() == shape.size());
            return (*this)[detail::ravel_index(coords, shape)];
        }

        // --- 取消所有隐式深拷贝的辅助函数 ---
        const T* get_data_ptr(std::vector<T>& temp) const {
            if (!is_sparse) return dense_data.data();
            temp = sparse_data.to_dense();
            return temp.data();
        }

        Mat<T> transpose() const {
            assert(ndim() == 2);
            size_t m = shape[0], n = shape[1];
            Mat<T> res;
            if (is_sparse) {
                CSRMatrix<T> csr_t(n, m);
                csr_t.row_ptr[0] = 0;
                for (size_t i = 0; i < m; ++i) {
                    for (size_t k = sparse_data.row_ptr[i]; k < sparse_data.row_ptr[i+1]; ++k) {
                        csr_t.values.push_back(sparse_data.values[k]);
                        csr_t.col_idx.push_back(i); csr_t.nnz++;
                    }
                }
                for (size_t j = 0; j < n; ++j) csr_t.row_ptr[j+1] = csr_t.nnz;
                res.shape = {n, m}; res.is_sparse = true; res.sparse_data = csr_t;
            } else {
                res = Mat<T>::uninitialized(std::array<size_t, 2>{n, m}, precision_mode);
                const auto tuning = detail::runtime_transpose_tuning<T>();
                transpose_dense_into(dense_data.data(), res.dense_data.data(), m, n, tuning.threads);
            }
            return res;
        }

        template<std::size_t Rank>
        Mat<T> reshape(const std::array<size_t, Rank>& new_shape) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            res.shape.assign(new_shape.begin(), new_shape.end());
            return res;
        }

        Mat<T> flatten() const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            res.shape = {res.size()};
            return res;
        }

        Mat<T> slice(const std::vector<Slice>& slices) const {
            Mat<T> dense = *this;
            dense.to_dense();
            const size_t dims = dense.ndim();
            std::vector<long long> starts(dims, 0), steps(dims, 1);
            std::vector<size_t> out_shape(dims, 0);

            for (size_t axis = 0; axis < dims; ++axis) {
                const Slice slice_spec = axis < slices.size() ? slices[axis] : Slice::all();
                assert(slice_spec.step != 0);
                const long long step = slice_spec.step;
                const long long axis_size = static_cast<long long>(dense.shape[axis]);
                long long start = slice_spec.start.value_or(step > 0 ? 0 : axis_size - 1);
                long long stop = slice_spec.stop.value_or(step > 0 ? axis_size : -1);
                if (start < 0) start += axis_size;
                if (stop < 0 && slice_spec.stop.has_value()) stop += axis_size;
                if (step > 0) {
                    start = std::clamp(start, 0LL, axis_size);
                    stop = std::clamp(stop, 0LL, axis_size);
                    out_shape[axis] = stop <= start ? 0 : static_cast<size_t>((stop - start + step - 1) / step);
                } else {
                    start = std::clamp(start, -1LL, axis_size - 1);
                    stop = std::clamp(stop, -1LL, axis_size - 1);
                    out_shape[axis] = start <= stop ? 0 : static_cast<size_t>((start - stop - step - 1) / (-step));
                }
                starts[axis] = start;
                steps[axis] = step;
            }

            Mat<T> out = Mat<T>::uninitialized(out_shape, precision_mode);
            for (size_t index = 0; index < out.size(); ++index) {
                auto coords = detail::unravel_index(index, out_shape);
                std::vector<size_t> src_coords(dims, 0);
                for (size_t axis = 0; axis < dims; ++axis) {
                    src_coords[axis] = static_cast<size_t>(starts[axis] + static_cast<long long>(coords[axis]) * steps[axis]);
                }
                out.dense_data[index] = dense.at(src_coords);
            }
            return out;
        }

        Mat<T> operator()(std::initializer_list<Slice> slices) const {
            return slice(std::vector<Slice>(slices.begin(), slices.end()));
        }

        Mat<T> operator()(std::initializer_list<IndexSpec> specs) const {
            Mat<T> dense = *this;
            dense.to_dense();

            const std::vector<IndexSpec> spec_list(specs.begin(), specs.end());
            std::vector<IndexSpec> expanded;
            expanded.reserve(spec_list.size() + shape.size());
            size_t consumed_axes = 0;
            for (size_t spec_index = 0; spec_index < spec_list.size(); ++spec_index) {
                const auto& spec = spec_list[spec_index];
                if (std::holds_alternative<Slice>(spec.value) || std::holds_alternative<long long>(spec.value)) {
                    ++consumed_axes;
                } else if (std::holds_alternative<indexing::ellipsis_t>(spec.value)) {
                    assert(!std::any_of(spec_list.begin() + static_cast<std::ptrdiff_t>(spec_index + 1), spec_list.end(), [](const auto& item) {
                        return std::holds_alternative<indexing::ellipsis_t>(item.value);
                    }));
                    size_t remaining_consumers = 0;
                    for (size_t remaining = spec_index + 1; remaining < spec_list.size(); ++remaining) {
                        if (std::holds_alternative<Slice>(spec_list[remaining].value) || std::holds_alternative<long long>(spec_list[remaining].value)) {
                            ++remaining_consumers;
                        }
                    }
                    const size_t fill = shape.size() - consumed_axes - remaining_consumers;
                    for (size_t i = 0; i < fill; ++i) expanded.emplace_back(Slice::all());
                    continue;
                }
                expanded.push_back(spec);
            }
            size_t explicit_axes = 0;
            for (const auto& spec : expanded) {
                if (std::holds_alternative<Slice>(spec.value) || std::holds_alternative<long long>(spec.value)) ++explicit_axes;
            }
            while (explicit_axes < shape.size()) {
                expanded.emplace_back(Slice::all());
                ++explicit_axes;
            }

            struct ResolvedItem {
                enum class Kind { slice, index, new_axis } kind;
                long long start = 0;
                long long step = 1;
                size_t count = 1;
                size_t fixed_index = 0;
                size_t source_axis = 0;
            };

            std::vector<ResolvedItem> resolved;
            resolved.reserve(expanded.size());
            std::vector<size_t> out_shape;
            size_t source_axis = 0;
            for (const auto& spec : expanded) {
                if (std::holds_alternative<indexing::new_axis_t>(spec.value)) {
                    resolved.push_back({ResolvedItem::Kind::new_axis, 0, 1, 1, 0, source_axis});
                    out_shape.push_back(1);
                    continue;
                }
                if (std::holds_alternative<long long>(spec.value)) {
                    const auto index = std::get<long long>(spec.value);
                    const auto normalized = index < 0 ? static_cast<long long>(shape[source_axis]) + index : index;
                    assert(normalized >= 0 && static_cast<size_t>(normalized) < shape[source_axis]);
                    resolved.push_back({ResolvedItem::Kind::index, 0, 1, 0, static_cast<size_t>(normalized), source_axis});
                    ++source_axis;
                    continue;
                }

                const auto slice_spec = std::get<Slice>(spec.value);
                const auto axis_size = static_cast<long long>(shape[source_axis]);
                const auto step = slice_spec.step;
                assert(step != 0);
                long long start = slice_spec.start.value_or(step > 0 ? 0 : axis_size - 1);
                long long stop = slice_spec.stop.value_or(step > 0 ? axis_size : -1);
                if (start < 0) start += axis_size;
                if (stop < 0 && slice_spec.stop.has_value()) stop += axis_size;
                size_t count = 0;
                if (step > 0) {
                    start = std::clamp(start, 0LL, axis_size);
                    stop = std::clamp(stop, 0LL, axis_size);
                    count = stop <= start ? 0 : static_cast<size_t>((stop - start + step - 1) / step);
                } else {
                    start = std::clamp(start, -1LL, axis_size - 1);
                    stop = std::clamp(stop, -1LL, axis_size - 1);
                    count = start <= stop ? 0 : static_cast<size_t>((start - stop - step - 1) / (-step));
                }
                resolved.push_back({ResolvedItem::Kind::slice, start, step, count, 0, source_axis});
                out_shape.push_back(count);
                ++source_axis;
            }

            Mat<T> out = Mat<T>::uninitialized(out_shape.empty() ? std::vector<size_t>{1} : out_shape, precision_mode);
            for (size_t out_index = 0; out_index < out.size(); ++out_index) {
                const auto out_coords = detail::unravel_index(out_index, out.shape);
                std::vector<size_t> src_coords(shape.size(), 0);
                size_t out_axis = 0;
                for (const auto& item : resolved) {
                    if (item.kind == ResolvedItem::Kind::new_axis) {
                        ++out_axis;
                        continue;
                    }
                    if (item.kind == ResolvedItem::Kind::index) {
                        src_coords[item.source_axis] = item.fixed_index;
                        continue;
                    }
                    src_coords[item.source_axis] = static_cast<size_t>(item.start + static_cast<long long>(out_coords[out_axis]) * item.step);
                    ++out_axis;
                }
                out.dense_data[out_index] = dense.at(src_coords);
            }
            return out;
        }

        Mat<T> ravel() const { return flatten(); }

        Mat<T> copy() const { return *this; }

        Mat<T> gather(const std::vector<size_t>& indices) const {
            Mat<T> out(std::vector<size_t>{indices.size()});
            for (size_t i = 0; i < indices.size(); ++i) out.dense_data[i] = (*this)[indices[i]];
            return out;
        }

        Mat<T> take(const std::vector<size_t>& indices, size_t axis = 0) const {
            assert(axis < ndim());
            Mat<T> dense = *this;
            dense.to_dense();
            std::vector<size_t> out_shape = shape;
            out_shape[axis] = indices.size();
            Mat<T> out = Mat<T>::uninitialized(out_shape, precision_mode);
            for (size_t out_index = 0; out_index < out.size(); ++out_index) {
                auto coords = detail::unravel_index(out_index, out_shape);
                assert(indices[coords[axis]] < shape[axis]);
                coords[axis] = indices[coords[axis]];
                out.dense_data[out_index] = dense.at(coords);
            }
            return out;
        }

        Mat<T> boolean_mask(const Mat<bool>& mask) const {
            assert(mask.shape == shape);
            std::vector<T> selected;
            selected.reserve(size());
            for (size_t i = 0; i < size(); ++i) {
                if (mask[i]) selected.push_back((*this)[i]);
            }
            Mat<T> out(std::vector<size_t>{selected.size()});
            out.dense_data.assign(selected.begin(), selected.end());
            return out;
        }

        template<typename U>
        Mat<U> astype() const {
            Mat<U> out = Mat<U>::uninitialized(shape, precision_mode);
            if (is_sparse) {
                for (size_t i = 0; i < size(); ++i) out.dense_data[i] = static_cast<U>((*this)[i]);
            } else {
                for (size_t i = 0; i < size(); ++i) out.dense_data[i] = static_cast<U>(dense_data[i]);
            }
            return out;
        }

        T item() const {
            assert(size() == 1);
            return (*this)[0];
        }

        T sum() const {
            if (is_sparse) return std::accumulate(sparse_data.values.begin(), sparse_data.values.end(), T(0));
            const T* ptr = dense_data.data();
            return parallel_reduce_chunks<T>(dense_data.size(), 1 << 18, T(0), [&](size_t begin, size_t end) {
                T acc = T(0);
                for (size_t i = begin; i < end; ++i) acc += ptr[i];
                return acc;
            }, reduction_threads);
        }

        Mat<T> sum(size_t axis) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            size_t dim = res.ndim();
            assert(axis < dim);
            size_t axis_size = res.shape[axis], pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= res.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= res.shape[i];

            Mat<T> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(res.shape[i]);
            if (out.shape.empty()) out.shape = {1};
            out.dense_data.resize(pre * post);

            parallel_for_chunks(pre * post, 1 << 14, [&](size_t begin, size_t end) {
                for (size_t index = begin; index < end; ++index) {
                    const size_t p_idx = index / post;
                    const size_t q_idx = index % post;
                    T acc = T(0);
                    for (size_t a = 0; a < axis_size; ++a) {
                        acc += res.dense_data[p_idx * axis_size * post + a * post + q_idx];
                    }
                    out.dense_data[index] = acc;
                }
            }, reduction_threads);
            return out;
        }

        T mean() const { return sum() / static_cast<T>(size()); }

        Mat<T> mean(size_t axis) const {
            Mat<T> out = sum(axis);
            out /= static_cast<T>(shape[axis]);
            return out;
        }

        T var() const {
            const T avg = mean();
            T acc = T(0);
            if (is_sparse) {
                for (size_t i = 0; i < size(); ++i) {
                    const T diff = (*this)[i] - avg;
                    acc += diff * diff;
                }
            } else {
                for (const auto& value : dense_data) {
                    const T diff = value - avg;
                    acc += diff * diff;
                }
            }
            return acc / static_cast<T>(size());
        }

        T std() const { return sqrt_value(var()); }

        Mat<T> var(size_t axis) const {
            Mat<T> dense = *this;
            dense.to_dense();
            assert(axis < dense.ndim());
            const size_t dim = dense.ndim();
            const size_t axis_size = dense.shape[axis];
            size_t pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= dense.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= dense.shape[i];
            Mat<T> means = dense.mean(axis);
            Mat<T> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(dense.shape[i]);
            if (out.shape.empty()) out.shape = {1};
            out.dense_data.resize(pre * post);
            for (size_t index = 0; index < pre * post; ++index) {
                const size_t p_idx = index / post;
                const size_t q_idx = index % post;
                T acc = T(0);
                for (size_t a = 0; a < axis_size; ++a) {
                    const T diff = dense.dense_data[p_idx * axis_size * post + a * post + q_idx] - means.dense_data[index];
                    acc += diff * diff;
                }
                out.dense_data[index] = acc / static_cast<T>(axis_size);
            }
            return out;
        }

        Mat<T> std(size_t axis) const {
            Mat<T> out = var(axis);
            for (size_t i = 0; i < out.size(); ++i) out.dense_data[i] = sqrt_value(out.dense_data[i]);
            return out;
        }

        bool all() const {
            if (is_sparse) {
                for (size_t i = 0; i < size(); ++i) if (!static_cast<bool>((*this)[i])) return false;
                return true;
            }
            for (const auto& value : dense_data) if (!static_cast<bool>(value)) return false;
            return true;
        }

        bool any() const {
            if (is_sparse) {
                for (size_t i = 0; i < size(); ++i) if (static_cast<bool>((*this)[i])) return true;
                return false;
            }
            for (const auto& value : dense_data) if (static_cast<bool>(value)) return true;
            return false;
        }

        size_t argmax() const {
            assert(size() > 0);
            size_t best = 0;
            for (size_t i = 1; i < size(); ++i) {
                if ((*this)[i] > (*this)[best]) best = i;
            }
            return best;
        }

        Mat<size_t> argmax(size_t axis) const {
            Mat<T> dense = *this;
            dense.to_dense();
            assert(axis < dense.ndim());
            const size_t dim = dense.ndim();
            const size_t axis_size = dense.shape[axis];
            size_t pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= dense.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= dense.shape[i];
            Mat<size_t> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(dense.shape[i]);
            if (out.shape.empty()) out.shape = {1};
            out.dense_data.resize(pre * post);
            for (size_t index = 0; index < pre * post; ++index) {
                const size_t p_idx = index / post;
                const size_t q_idx = index % post;
                size_t best = 0;
                T best_value = dense.dense_data[p_idx * axis_size * post + q_idx];
                for (size_t a = 1; a < axis_size; ++a) {
                    const T value = dense.dense_data[p_idx * axis_size * post + a * post + q_idx];
                    if (value > best_value) {
                        best_value = value;
                        best = a;
                    }
                }
                out.dense_data[index] = best;
            }
            return out;
        }

        size_t argmin() const {
            assert(size() > 0);
            size_t best = 0;
            for (size_t i = 1; i < size(); ++i) {
                if ((*this)[i] < (*this)[best]) best = i;
            }
            return best;
        }

        Mat<size_t> argmin(size_t axis) const {
            Mat<T> dense = *this;
            dense.to_dense();
            assert(axis < dense.ndim());
            const size_t dim = dense.ndim();
            const size_t axis_size = dense.shape[axis];
            size_t pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= dense.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= dense.shape[i];
            Mat<size_t> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(dense.shape[i]);
            if (out.shape.empty()) out.shape = {1};
            out.dense_data.resize(pre * post);
            for (size_t index = 0; index < pre * post; ++index) {
                const size_t p_idx = index / post;
                const size_t q_idx = index % post;
                size_t best = 0;
                T best_value = dense.dense_data[p_idx * axis_size * post + q_idx];
                for (size_t a = 1; a < axis_size; ++a) {
                    const T value = dense.dense_data[p_idx * axis_size * post + a * post + q_idx];
                    if (value < best_value) {
                        best_value = value;
                        best = a;
                    }
                }
                out.dense_data[index] = best;
            }
            return out;
        }

        T max() const {
            if (is_sparse) return *std::max_element(sparse_data.values.begin(), sparse_data.values.end());
            return *std::max_element(dense_data.begin(), dense_data.end());
        }

        Mat<T> max(size_t axis) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            size_t dim = res.ndim(), axis_size = res.shape[axis], pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= res.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= res.shape[i];

            Mat<T> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(res.shape[i]);
            if (out.shape.empty()) out.shape = {1};
            out.dense_data.resize(pre * post);

            parallel_for_chunks(pre * post, 1 << 14, [&](size_t begin, size_t end) {
                for (size_t index = begin; index < end; ++index) {
                    const size_t p_idx = index / post;
                    const size_t q_idx = index % post;
                    T sub_max = std::numeric_limits<T>::lowest();
                    for (size_t a = 0; a < axis_size; ++a) {
                        sub_max = std::max(sub_max, res.dense_data[p_idx * axis_size * post + a * post + q_idx]);
                    }
                    out.dense_data[index] = sub_max;
                }
            }, bandwidth_threads);
            return out;
        }

        T min() const {
            if (is_sparse) return *std::min_element(sparse_data.values.begin(), sparse_data.values.end());
            return *std::min_element(dense_data.begin(), dense_data.end());
        }

        Mat<T> min(size_t axis) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            size_t dim = res.ndim(), axis_size = res.shape[axis], pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= res.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= res.shape[i];

            Mat<T> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(res.shape[i]);
            if (out.shape.empty()) out.shape = {1};
            out.dense_data.resize(pre * post);

            parallel_for_chunks(pre * post, 1 << 14, [&](size_t begin, size_t end) {
                for (size_t index = begin; index < end; ++index) {
                    const size_t p_idx = index / post;
                    const size_t q_idx = index % post;
                    T sub_min = std::numeric_limits<T>::max();
                    for (size_t a = 0; a < axis_size; ++a) {
                        sub_min = std::min(sub_min, res.dense_data[p_idx * axis_size * post + a * post + q_idx]);
                    }
                    out.dense_data[index] = sub_min;
                }
            }, bandwidth_threads);
            return out;
        }

        // ================= 极速并行矩阵乘法 =================
        template<NumericType Target = T>
        detail::PreparedMatmulRhs<Target> prepare_matmul_rhs() const {
            assert(ndim() == 2);
            detail::PreparedMatmulRhs<Target> prepared;
            prepared.rows = shape[0];
            prepared.cols = shape[1];

            std::vector<T> temp;
            const T* ptr = get_data_ptr(temp);
            prepared.dense_rhs.resize(size());
            if constexpr (std::is_same_v<Target, T>) {
                std::copy_n(ptr, size(), prepared.dense_rhs.data());
            } else {
                for (size_t i = 0; i < size(); ++i) prepared.dense_rhs[i] = static_cast<Target>(ptr[i]);
            }

            prepared.transposed_rhs.resize(size());
            const auto transpose_tuning = detail::runtime_transpose_tuning<Target>();
            transpose_dense_into(prepared.dense_rhs.data(), prepared.transposed_rhs.data(), prepared.rows, prepared.cols, transpose_tuning.threads);
            return prepared;
        }

        template<NumericType U>
        Mat<T> matmul(const Mat<U>& rhs) const {
            Mat<T> out = Mat<T>::uninitialized(std::array<size_t, 2>{shape[0], rhs.shape[1]}, precision_mode);
            matmul_into(rhs, out);
            return out;
        }

        Mat<T> matmul(const detail::PreparedMatmulRhs<T>& prepared_rhs) const {
            Mat<T> out = Mat<T>::uninitialized(std::array<size_t, 2>{shape[0], prepared_rhs.cols}, precision_mode);
            matmul_into(prepared_rhs, out);
            return out;
        }

        template<NumericType U>
        void matmul_into(const Mat<U>& rhs, Mat<T>& out) const {
            detail::MatmulWorkspace<T> workspace;
            matmul_into(rhs, out, workspace);
        }

        void matmul_into(const detail::PreparedMatmulRhs<T>& prepared_rhs, Mat<T>& out) const {
            assert(ndim() == 2 && shape[1] == prepared_rhs.rows);
            const size_t m = shape[0], n = shape[1], p = prepared_rhs.cols;

            if (is_sparse) {
                Mat<T> lhs_dense = *this;
                lhs_dense.to_dense();
                lhs_dense.matmul_into(prepared_rhs, out);
                return;
            }

            out.shape = {m, p};
            out.is_sparse = false;
            out.sparse_data = CSRMatrix<T>();
            out.precision_mode = precision_mode;
            out.dense_data.resize(m * p);

            const T* A_ptr = dense_data.data();
            T* C_ptr = out.dense_data.data();
            const auto tuning = detail::runtime_matmul_tuning<T>();
            const auto transpose_tuning = detail::runtime_transpose_tuning<T>();
            if constexpr (std::is_floating_point_v<T>) {
                if (m == n && n == p && m >= strassen_threshold) {
                    dense_strassen_square_padded(A_ptr, prepared_rhs.dense_rhs.data(), C_ptr, m, tuning, transpose_tuning.threads);
                    return;
                }
            }
            dense_blocked_matmul(A_ptr, prepared_rhs.transposed_rhs.data(), C_ptr, m, n, p, tuning);
        }

        template<NumericType U>
        void matmul_into(const Mat<U>& rhs, Mat<T>& out, detail::MatmulWorkspace<T>& workspace) const {
            assert(ndim() == 2 && rhs.ndim() == 2 && shape[1] == rhs.shape[0]);
            size_t m = shape[0], n = shape[1], p = rhs.shape[1];

            if (is_sparse && rhs.is_sparse) {
                out.shape = {m, p};
                out.dense_data.clear();
                out.sparse_data = csr_matmul(sparse_data, rhs.sparse_data);
                out.is_sparse = true;
                return;
            }

            std::vector<T> temp_a; const T* vec_a = get_data_ptr(temp_a);
            std::vector<U> temp_b; const U* vec_b = rhs.get_data_ptr(temp_b);

            out.shape = {m, p};
            out.is_sparse = false;
            out.sparse_data = CSRMatrix<T>();
            out.precision_mode = precision_mode;
            out.dense_data.resize(m * p);
            const T* A_ptr = vec_a;
            T* C_ptr = out.dense_data.data();
            const auto tuning = detail::runtime_matmul_tuning<T>();
            const auto transpose_tuning = detail::runtime_transpose_tuning<T>();

            if constexpr (std::is_same_v<T, U>) {
                const bool can_reuse_rhs = !rhs.is_sparse &&
                    workspace.valid &&
                    workspace.rhs_identity == static_cast<const void*>(vec_b) &&
                    workspace.rhs_rows == n &&
                    workspace.rhs_cols == p;
                if (!can_reuse_rhs) {
                    workspace.rhs_transposed.resize(rhs.size());
                    transpose_dense_into(vec_b, workspace.rhs_transposed.data(), n, p, transpose_tuning.threads);
                    workspace.rhs_identity = static_cast<const void*>(vec_b);
                    workspace.rhs_rows = n;
                    workspace.rhs_cols = p;
                    workspace.valid = !rhs.is_sparse;
                }
                if constexpr (std::is_floating_point_v<T>) {
                    if (m == n && n == p && m >= strassen_threshold) {
                        dense_strassen_square_padded(A_ptr, vec_b, C_ptr, m, tuning, transpose_tuning.threads);
                        return;
                    }
                }
                dense_blocked_matmul(A_ptr, workspace.rhs_transposed.data(), C_ptr, m, n, p, tuning);
            } else {
                const bool can_reuse_rhs = !rhs.is_sparse &&
                    workspace.valid &&
                    workspace.rhs_identity == static_cast<const void*>(vec_b) &&
                    workspace.rhs_rows == n &&
                    workspace.rhs_cols == p;
                if (!can_reuse_rhs) {
                    workspace.rhs_cast.resize(rhs.size());
                    workspace.rhs_transposed.resize(rhs.size());
                    for (size_t i = 0; i < rhs.size(); ++i) workspace.rhs_cast[i] = static_cast<T>(vec_b[i]);
                    transpose_dense_into(workspace.rhs_cast.data(), workspace.rhs_transposed.data(), n, p, transpose_tuning.threads);
                    workspace.rhs_identity = static_cast<const void*>(vec_b);
                    workspace.rhs_rows = n;
                    workspace.rhs_cols = p;
                    workspace.valid = !rhs.is_sparse;
                }
                if constexpr (std::is_floating_point_v<T>) {
                    if (m == n && n == p && m >= strassen_threshold) {
                        dense_strassen_square_padded(A_ptr, workspace.rhs_cast.data(), C_ptr, m, tuning, transpose_tuning.threads);
                        return;
                    }
                }
                dense_blocked_matmul(A_ptr, workspace.rhs_transposed.data(), C_ptr, m, n, p, tuning);
            }
        }

        // ================= 极速并行内积 =================
        template<NumericType U>
        T dot(const Mat<U>& rhs) const {
            assert(ndim() == 1 && rhs.ndim() == 1 && size() == rhs.size());
            
            std::vector<T> temp_a; const T* vec_a = get_data_ptr(temp_a);
            std::vector<U> temp_b; const U* vec_b = rhs.get_data_ptr(temp_b);

            const T* lhs = vec_a;
            const size_t count = size();
            const auto tuning = detail::runtime_dot_tuning<T>();
            if constexpr (std::is_same_v<T, U>) {
                const T* rhs_ptr = reinterpret_cast<const T*>(vec_b);
                return parallel_reduce_chunks<T>(count, tuning.min_chunk, T(0), [&](size_t begin, size_t end) {
                    return dot_unrolled(lhs + begin, rhs_ptr + begin, end - begin);
                }, tuning.threads);
            } else {
                return parallel_reduce_chunks<T>(count, tuning.min_chunk, T(0), [&](size_t begin, size_t end) {
                    T acc = T(0);
                    for (size_t i = begin; i < end; ++i) acc += lhs[i] * static_cast<T>(vec_b[i]);
                    return acc;
                }, tuning.threads);
            }
        }

        // ================= 基础代数操作 =================
#define MAT_ASSIGN_OP(OP, SCALAR_KERNEL, DENSE_KERNEL, EXPR_OP) \
        template<NumericType K> Mat& operator OP##= (const K& v) { \
            if (is_sparse) to_dense(); \
            SCALAR_KERNEL(dense_data.data(), static_cast<T>(v), size()); \
            return *this; \
        } \
        template<LazyArrayExpr Expr> Mat& operator OP##= (const Expr& rhs) { \
            apply_broadcast_inplace(rhs, \
                [](T* lhs_ptr, const T* rhs_ptr, size_t count) { DENSE_KERNEL(lhs_ptr, rhs_ptr, lhs_ptr, count); }, \
                [](const T& lhs_value, const T& rhs_value) { return lhs_value EXPR_OP rhs_value; }); \
            return *this; \
        }

        MAT_ASSIGN_OP(+, dense_add_scalar_inplace<T>, dense_add<T>, +)
        MAT_ASSIGN_OP(-, dense_sub_scalar_inplace<T>, dense_sub<T>, -)
        MAT_ASSIGN_OP(*, dense_mul_scalar_inplace<T>, dense_mul<T>, *)
        MAT_ASSIGN_OP(/, dense_div_scalar_inplace<T>, dense_div<T>, /)

#undef MAT_ASSIGN_OP

        Mat<T> abs() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            if constexpr (std::is_same_v<T, Complex>) {
                for (size_t i = 0; i < size(); ++i) out.dense_data[i] = T(abs_value((*this)[i]));
            } else {
                for (size_t i = 0; i < size(); ++i) out.dense_data[i] = static_cast<T>(abs_value((*this)[i]));
            }
            return out;
        }

        Mat<T> square() const { return power(T(2)); }

        Mat<T> sqrt() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = sqrt_value((*this)[i]);
            return out;
        }

        Mat<T> exp() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = exp_value((*this)[i]);
            return out;
        }

        Mat<T> log() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = log_value((*this)[i]);
            return out;
        }

        Mat<T> sin() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = sin_value((*this)[i]);
            return out;
        }

        Mat<T> cos() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = cos_value((*this)[i]);
            return out;
        }

        Mat<T> tan() const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = tan_value((*this)[i]);
            return out;
        }

        Mat<T> power(T exponent) const {
            Mat<T> out = Mat<T>::uninitialized(shape, precision_mode);
            for (size_t i = 0; i < size(); ++i) out.dense_data[i] = pow_value((*this)[i], exponent);
            return out;
        }

        // 其他辅助函数
        Mat<Complex> fft() const {
            std::vector<T> temp; const T* vec = get_data_ptr(temp);
            std::vector<Complex> comp_vec(vec, vec + size());
            auto _fft_1d_iter = [](std::vector<Complex>& x) {
                size_t n = x.size();
                for (size_t i = 1, j = 0; i < n; ++i) {
                    size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
                    if (i < j) std::swap(x[i], x[j]);
                }
                for (size_t len = 2; len <= n; len <<= 1) {
                    double ang = 2 * std::numbers::pi_v<double> / len; Complex wlen(std::cos(ang), std::sin(ang));
                    for (size_t i = 0; i < n; i += len) {
                        Complex w(1);
                        for (size_t j = 0; j < len / 2; ++j) {
                            Complex u = x[i + j], v = x[i + j + len / 2] * w;
                            x[i + j] = u + v; x[i + j + len / 2] = u - v; w *= wlen;
                        }
                    }
                }
            };
            _fft_1d_iter(comp_vec);
            Mat<Complex> res = Mat<Complex>::uninitialized(std::array<size_t, 1>{comp_vec.size()}); 
            res.dense_data.assign(comp_vec.begin(), comp_vec.end());
            return res;
        }

        Mat<Complex> ifft() const { 
            Mat<T> a = *this; a.to_dense();
            std::vector<Complex> vec(a.dense_data.size());
            for (size_t i = 0; i < size(); ++i) vec[i] = conj_value(static_cast<Complex>(a.dense_data[i]));
            
            size_t n = vec.size();
            for (size_t i = 1, j = 0; i < n; ++i) {
                size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
                if (i < j) std::swap(vec[i], vec[j]);
            }
            for (size_t len = 2; len <= n; len <<= 1) {
                double ang = 2 * std::numbers::pi_v<double> / len; Complex wlen(std::cos(ang), std::sin(ang));
                for (size_t i = 0; i < n; i += len) {
                    Complex w(1);
                    for (size_t j = 0; j < len / 2; ++j) {
                        Complex u = vec[i + j], v = vec[i + j + len / 2] * w;
                        vec[i + j] = u + v; vec[i + j + len / 2] = u - v; w *= wlen;
                    }
                }
            }
            
            Mat<Complex> res = Mat<Complex>::uninitialized(std::array<size_t, 1>{vec.size()}); 
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = conj_value(vec[i]) / static_cast<double>(size());
            return res;
        }

        Mat<T> inv() const { 
            assert(ndim() == 2 && shape[0] == shape[1]);
            Mat<T> a = *this; a.to_dense();
            size_t n = shape[0];
            std::vector<std::vector<T>> aug(n, std::vector<T>(2 * n, T(0)));
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n; ++j) aug[i][j] = a.dense_data[i * n + j];
                aug[i][n + i] = 1;
            }

            for (size_t k = 0; k < n; ++k) {
                T div = aug[k][k];
                for (size_t j = k; j < 2 * n; ++j) aug[k][j] /= div;
                for (size_t i = 0; i < n; ++i) {
                    if (i != k) {
                        T factor = aug[i][k];
                        for (size_t j = k; j < 2 * n; ++j) aug[i][j] -= factor * aug[k][j];
                    }
                }
            }

            Mat<T> res = Mat<T>::uninitialized(std::array<size_t, 2>{n, n}, precision_mode);
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n; ++j) res.dense_data[i * n + j] = aug[i][n + j];
            }
            return res;
        }
        
        template<std::size_t Rank> static Mat zeros(const std::array<size_t, Rank>& shape) { return Mat(shape, T(0)); }
        template<std::size_t Rank> static Mat ones(const std::array<size_t, Rank>& shape) { return Mat(shape, T(1)); }
        
        static Mat eye(size_t n) {
            Mat<T> res(std::array<size_t, 2>{n, n}, T(0));
            for (size_t i = 0; i < n; ++i) {
                res.dense_data[i * n + i] = T(1); 
            }
            return res;
        }
        
        static Mat arange(T start, T stop, T step = 1) {
            size_t count = std::max<size_t>(0, static_cast<size_t>((stop - start) / step));
            Mat<T> res = Mat<T>::uninitialized(std::array<size_t, 1>{count}, PrecisionMode::DOUBLE);
            for (size_t i = 0; i < count; ++i) {
                res.dense_data[i] = start + static_cast<T>(i) * step; 
            }
            return res;
        }
        
        static Mat linspace(T start, T stop, size_t num = 50) {
            Mat<T> res = Mat<T>::uninitialized(std::array<size_t, 1>{num}, PrecisionMode::DOUBLE);
            T step = (num <= 1) ? T(0) : (stop - start) / static_cast<T>(num - 1);
            for (size_t i = 0; i < num; ++i) {
                res.dense_data[i] = start + static_cast<T>(i) * step; 
            }
            return res;
        }

        template<NumericType U> static Mat concatenate(const Mat<U>& a, const Mat<U>& b, int axis = 0) {
            size_t m = a.shape[0], n = a.shape[1]; Mat<T> res;
            if (axis == 0) {
                res = Mat<T>(std::array<size_t, 2>{m + b.shape[0], n});
                for (size_t i = 0; i < m * n; ++i) res.dense_data[i] = static_cast<T>(a.dense_data[i]);
                for (size_t i = 0; i < b.size(); ++i) res.dense_data[m * n + i] = static_cast<T>(b.dense_data[i]);
            } else {
                res = Mat<T>(std::array<size_t, 2>{m, n + b.shape[1]}); size_t p = b.shape[1];
                for (size_t i = 0; i < m; ++i) {
                    for (size_t j = 0; j < n; ++j) res.dense_data[i * (n + p) + j] = static_cast<T>(a.dense_data[i * n + j]);
                    for (size_t j = 0; j < p; ++j) res.dense_data[i * (n + p) + n + j] = static_cast<T>(b.dense_data[i * p + j]);
                }
            }
            return res;
        }

        static Mat full(const std::vector<size_t>& shape_value, T value) {
            return Mat(shape_value, value);
        }

        static Mat zeros_like(const Mat& other) {
            return Mat(other.shape, T(0));
        }

        static Mat ones_like(const Mat& other) {
            return Mat(other.shape, T(1));
        }

        static Mat full_like(const Mat& other, T value) {
            return Mat(other.shape, value);
        }

        static Mat where(const Mat<bool>& condition, const Mat& x, const Mat& y) {
            const std::vector<size_t> xy_shape = detail::broadcast_shape(x.shape, y.shape);
            const std::vector<size_t> out_shape = detail::broadcast_shape(condition.shape, xy_shape);
            const auto out_strides = detail::compute_strides(out_shape);
            const auto cond_strides = detail::compute_strides(condition.shape);
            const auto x_strides = detail::compute_strides(x.shape);
            const auto y_strides = detail::compute_strides(y.shape);
            Mat out(out_shape);
            for (size_t i = 0; i < out.size(); ++i) {
                const size_t cond_idx = detail::broadcast_offset(i, out_shape, out_strides, condition.shape, cond_strides);
                const size_t x_idx = detail::broadcast_offset(i, out_shape, out_strides, x.shape, x_strides);
                const size_t y_idx = detail::broadcast_offset(i, out_shape, out_strides, y.shape, y_strides);
                out.dense_data[i] = condition[cond_idx] ? x[x_idx] : y[y_idx];
            }
            return out;
        }

        static Mat<size_t> where(const Mat<bool>& condition) {
            std::vector<size_t> coords;
            for (size_t i = 0; i < condition.size(); ++i) {
                if (!condition[i]) continue;
                const auto unravelled = detail::unravel_index(i, condition.shape);
                coords.insert(coords.end(), unravelled.begin(), unravelled.end());
            }
            Mat<size_t> out(std::vector<size_t>{condition.ndim() == 0 ? 0 : coords.size() / std::max<size_t>(condition.ndim(), 1), condition.ndim()});
            out.dense_data.assign(coords.begin(), coords.end());
            return out;
        }

        static Mat<size_t> where(const Mat<bool>& condition, size_t axis) {
            assert(axis < condition.ndim());
            std::vector<size_t> coords;
            for (size_t i = 0; i < condition.size(); ++i) {
                if (!condition[i]) continue;
                coords.push_back(detail::unravel_index(i, condition.shape)[axis]);
            }
            Mat<size_t> out(std::vector<size_t>{coords.size()});
            out.dense_data.assign(coords.begin(), coords.end());
            return out;
        }

        static Mat vstack(const Mat& a, const Mat& b) {
            return concatenate(a, b, 0);
        }

        static Mat hstack(const Mat& a, const Mat& b) {
            return concatenate(a, b, 1);
        }

        template<class Pred> Mat<T>& map(Pred&& pred) {
            if (is_sparse) to_dense();
            parallel_for_chunks(size(), 1 << 18, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) dense_data[i] = pred(dense_data[i]);
            }, bandwidth_threads);
            return *this;
        }

        Mat<T> clip(T a_min, T a_max) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            parallel_for_chunks(res.size(), 1 << 18, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) res.dense_data[i] = std::clamp(res.dense_data[i], a_min, a_max);
            }, bandwidth_threads);
            return res;
        }

        Mat<bool> isnan() const {
            Mat<bool> res = Mat<bool>::uninitialized(std::array<size_t, 1>{size()}); 
            Mat<T> a = *this; a.to_dense();
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = _isnan(a.dense_data[i]);
            return res;
        }

        Mat<bool> isinf() const {
            Mat<bool> res = Mat<bool>::uninitialized(std::array<size_t, 1>{size()}); 
            Mat<T> a = *this; a.to_dense();
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = _isinf(a.dense_data[i]);
            return res;
        }

        Mat<T> fillna(T val) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            std::for_each(res.dense_data.begin(), res.dense_data.end(), [&](T& v) { if (_isnan(v) || _isinf(v)) v = val; });
            return res;
        }

        Mat<T> fillna_mean() const {
            T m = 0; size_t cnt = 0;
            Mat<T> a = *this; a.to_dense();
            for (auto& v : a.dense_data) {
                if (!_isnan(v) && !_isinf(v)) { m += v; cnt++; }
            }
            return fillna(cnt > 0 ? (m / static_cast<T>(cnt)) : T(0));
        }

        template<std::size_t Rank> static Mat rand(const std::array<size_t, Rank>& shape) {
            Mat<T> res = Mat<T>::uninitialized(shape); for (auto& v : res.dense_data) v = global_rng.rand<T>(); return res;
        }
        template<std::size_t Rank> static Mat randn(const std::array<size_t, Rank>& shape) {
            Mat<T> res = Mat<T>::uninitialized(shape); for (auto& v : res.dense_data) v = global_rng.randn<T>(); return res;
        }
        template<std::size_t Rank, NumericType IntType> static Mat randint(IntType low, IntType high, const std::array<size_t, Rank>& shape) {
            Mat<T> res = Mat<T>::uninitialized(shape); for (auto& v : res.dense_data) v = static_cast<T>(global_rng.randint<IntType>(low, high)); return res;
        }

    private:
        template<LazyArrayExpr Expr, typename DenseKernel, typename BinaryOp>
        void apply_broadcast_inplace(const Expr& rhs, DenseKernel dense_kernel, BinaryOp op) {
            if (is_sparse) to_dense();
            const auto rhs_shape = rhs.shape_vec();
            const auto broadcasted = detail::broadcast_shape(shape, rhs_shape);
            assert(broadcasted == shape);
            if (rhs_shape == shape) {
                if constexpr (is_mat_v<Expr> && std::is_same_v<typename std::decay_t<Expr>::value_type, T>) {
                    if (!rhs.is_sparse) {
                        dense_kernel(dense_data.data(), rhs.dense_data.data(), size());
                        return;
                    }
                }
                parallel_for_chunks(size(), 1 << 18, [&](size_t begin, size_t end) {
                    for (size_t i = begin; i < end; ++i) {
                        dense_data[i] = op(dense_data[i], static_cast<T>(rhs.eval_at(i)));
                    }
                }, bandwidth_threads);
                return;
            }
            const auto out_strides = detail::compute_strides(shape);
            const auto rhs_strides = detail::compute_strides(rhs_shape);
            parallel_for_chunks(size(), 1 << 18, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    const size_t rhs_index = detail::broadcast_offset(i, shape, out_strides, rhs_shape, rhs_strides);
                    dense_data[i] = op(dense_data[i], static_cast<T>(rhs.eval_at(rhs_index)));
                }
            }, bandwidth_threads);
        }

        template<LazyArrayExpr Expr>
        void assign_from_expr(const Expr& expr) {
            shape = expr.shape_vec();
            is_sparse = false;
            sparse_data = CSRMatrix<T>();
            dense_data.resize(expr.size());
            if constexpr (requires { expr.try_eval_dense_into(dense_data.data()); }) {
                if (expr.try_eval_dense_into(dense_data.data())) return;
            }
            parallel_for_chunks(expr.size(), 1 << 18, [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) dense_data[i] = static_cast<T>(expr.eval_at(i));
            }, bandwidth_threads);
        }
    };

    template<LazyArrayExpr Expr>
    void materialize_expr_into(const Expr& expr, typename Mat<typename Expr::value_type>::DenseStorage& out) {
        using Value = typename Expr::value_type;
        const size_t total = expr.size();
        out.resize(total);
        if constexpr (requires { expr.try_eval_dense_into(out.data()); }) {
            if (expr.try_eval_dense_into(out.data())) return;
        }
        parallel_for_chunks(total, 1 << 18, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) out[i] = static_cast<Value>(expr.eval_at(i));
        }, bandwidth_threads);
    }

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::is_same_v<typename Lhs::value_type, typename Rhs::value_type>
    auto operator+(const Lhs& lhs, const Rhs& rhs) { return BinaryExpr<Lhs, Rhs, AddOp>(lhs, rhs); }

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::is_same_v<typename Lhs::value_type, typename Rhs::value_type>
    auto operator-(const Lhs& lhs, const Rhs& rhs) { return BinaryExpr<Lhs, Rhs, SubOp>(lhs, rhs); }

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::is_same_v<typename Lhs::value_type, typename Rhs::value_type>
    auto operator*(const Lhs& lhs, const Rhs& rhs) { return BinaryExpr<Lhs, Rhs, MulOp>(lhs, rhs); }

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::is_same_v<typename Lhs::value_type, typename Rhs::value_type>
    auto operator/(const Lhs& lhs, const Rhs& rhs) { return BinaryExpr<Lhs, Rhs, DivOp>(lhs, rhs); }

    template<LazyArrayExpr Expr, NumericType Scalar>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator+(const Expr& expr, Scalar scalar) { return ScalarExpr<Expr, Scalar, AddOp>(expr, scalar); }

    template<LazyArrayExpr Expr, NumericType Scalar>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator-(const Expr& expr, Scalar scalar) { return ScalarExpr<Expr, Scalar, SubOp>(expr, scalar); }

    template<LazyArrayExpr Expr, NumericType Scalar>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator*(const Expr& expr, Scalar scalar) { return ScalarExpr<Expr, Scalar, MulOp>(expr, scalar); }

    template<LazyArrayExpr Expr, NumericType Scalar>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator/(const Expr& expr, Scalar scalar) { return ScalarExpr<Expr, Scalar, DivOp>(expr, scalar); }

    template<NumericType Scalar, LazyArrayExpr Expr>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator+(Scalar scalar, const Expr& expr) { return expr + scalar; }

    template<NumericType Scalar, LazyArrayExpr Expr>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator*(Scalar scalar, const Expr& expr) { return expr * scalar; }

    template<NumericType Scalar, LazyArrayExpr Expr>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator-(Scalar scalar, const Expr& expr) {
        return LeftScalarExpr<Expr, Scalar, SubOp>(scalar, expr);
    }

    template<NumericType Scalar, LazyArrayExpr Expr>
    requires std::is_convertible_v<Scalar, typename Expr::value_type>
    auto operator/(Scalar scalar, const Expr& expr) {
        return LeftScalarExpr<Expr, Scalar, DivOp>(scalar, expr);
    }

    #define DEFINE_COMPARE_OPERATORS(OP_SYMBOL, COMPARE_KIND) \
    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs> \
    auto operator OP_SYMBOL(const Lhs& lhs, const Rhs& rhs) { \
        return BoolBinaryExpr<Lhs, Rhs, CompareOp<CompareKind::COMPARE_KIND>>(lhs, rhs); \
    } \
    template<LazyArrayExpr Expr, NumericType Scalar> \
    auto operator OP_SYMBOL(const Expr& expr, Scalar scalar) { \
        return BoolScalarExpr<Expr, Scalar, CompareOp<CompareKind::COMPARE_KIND>>(expr, scalar); \
    } \
    template<NumericType Scalar, LazyArrayExpr Expr> \
    auto operator OP_SYMBOL(Scalar scalar, const Expr& expr) { \
        return BoolLeftScalarExpr<Scalar, Expr, CompareOp<CompareKind::COMPARE_KIND>>(scalar, expr); \
    }

    DEFINE_COMPARE_OPERATORS(>, greater)
    DEFINE_COMPARE_OPERATORS(<, less)
    DEFINE_COMPARE_OPERATORS(>=, greater_equal)
    DEFINE_COMPARE_OPERATORS(<=, less_equal)
    DEFINE_COMPARE_OPERATORS(==, equal)
    DEFINE_COMPARE_OPERATORS(!=, not_equal)

    #undef DEFINE_COMPARE_OPERATORS

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::same_as<typename Lhs::value_type, bool> && std::same_as<typename Rhs::value_type, bool>
    auto operator&(const Lhs& lhs, const Rhs& rhs) { return BoolBinaryExpr<Lhs, Rhs, LogicalAndOp>(lhs, rhs); }

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::same_as<typename Lhs::value_type, bool> && std::same_as<typename Rhs::value_type, bool>
    auto operator|(const Lhs& lhs, const Rhs& rhs) { return BoolBinaryExpr<Lhs, Rhs, LogicalOrOp>(lhs, rhs); }

    template<LazyArrayExpr Lhs, LazyArrayExpr Rhs>
    requires std::same_as<typename Lhs::value_type, bool> && std::same_as<typename Rhs::value_type, bool>
    auto operator^(const Lhs& lhs, const Rhs& rhs) { return BoolBinaryExpr<Lhs, Rhs, LogicalXorOp>(lhs, rhs); }

    template<LazyArrayExpr Expr>
    requires std::same_as<typename Expr::value_type, bool>
    auto operator!(const Expr& expr) { return BoolUnaryExpr<Expr, LogicalNotOp>(expr); }
}


// ==================== 全面单元测试框架 ====================
using ndarray = np::Mat<double>;
using Complex = np::Complex;

namespace {
#if defined(__GNUC__) && !defined(__clang__)
#define NP_BASELINE_BANDWIDTH __attribute__((noinline, optimize("O1,no-tree-vectorize,no-unroll-loops")))
#define NP_BASELINE_COMPUTE __attribute__((noinline, optimize("O0")))
#else
#define NP_BASELINE_BANDWIDTH
#define NP_BASELINE_COMPUTE
#endif

    alignas(64) volatile double benchmark_sink = 0.0;

    NP_BASELINE_COMPUTE void scalar_inplace_add_baseline(double* lhs, const double* rhs, size_t n) {
        for (size_t i = 0; i < n; ++i) lhs[i] += rhs[i];
    }

    NP_BASELINE_COMPUTE double scalar_dot_baseline(const double* lhs, const double* rhs, size_t n) {
        volatile double result = 0.0;
        for (size_t i = 0; i < n; ++i) result = result + lhs[i] * rhs[i];
        return result;
    }

    NP_BASELINE_COMPUTE void scalar_matmul_baseline(const double* lhs, const double* rhs, double* out, size_t m, size_t n, size_t p) {
        std::fill(out, out + m * p, 0.0);
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < p; ++j) {
                volatile double cell = 0.0;
                for (size_t k = 0; k < n; ++k) cell = cell + lhs[i * n + k] * rhs[k * p + j];
                out[i * p + j] = cell;
            }
        }
    }

    struct MatmulSweepResult {
        np::detail::MatmulTuning tuning;
        double milliseconds = std::numeric_limits<double>::max();
    };

    struct TransposeSweepResult {
        np::detail::TransposeTuning tuning;
        double milliseconds = std::numeric_limits<double>::max();
    };

    struct DotSweepResult {
        np::detail::DotTuning tuning;
        double milliseconds = std::numeric_limits<double>::max();
    };

    std::vector<size_t> candidate_values(size_t base, size_t anchor, size_t low, size_t high, size_t multiple, std::optional<size_t> alternate = std::nullopt) {
        std::vector<size_t> values;
        const auto push_unique = [&](size_t value) {
            value = std::clamp(value, low, high);
            value = (value / multiple) * multiple;
            value = std::max(low, value);
            if (std::find(values.begin(), values.end(), value) == values.end()) values.push_back(value);
        };
        push_unique(anchor);
        push_unique(base);
        if (alternate.has_value()) push_unique(*alternate);
        return values;
    }

    TransposeSweepResult benchmark_transpose_tuning(size_t matrix_size) {
        using clock_type = std::chrono::steady_clock;
        const auto& hw = np::detail::hardware_info();
        std::vector<size_t> thread_candidates;
        for (size_t candidate : {size_t(4), size_t(6), size_t(8), size_t(12), hw.logical_cores / 2}) {
            candidate = std::clamp(candidate, size_t(1), hw.logical_cores);
            if (std::find(thread_candidates.begin(), thread_candidates.end(), candidate) == thread_candidates.end()) {
                thread_candidates.push_back(candidate);
            }
        }

        std::vector<double> rhs(matrix_size * matrix_size, 2.0);
        TransposeSweepResult best;
        std::cout << "\n[transpose microbenchmark] dedicated thread sweep on " << matrix_size << " x " << matrix_size << "\n";
        for (size_t threads : thread_candidates) {
            auto warmup = np::transpose_dense(rhs.data(), matrix_size, matrix_size, threads);
            benchmark_sink += warmup[0] + warmup.back();
            double elapsed = std::numeric_limits<double>::max();
            for (size_t sample = 0; sample < 2; ++sample) {
                auto start = clock_type::now();
                auto transposed = np::transpose_dense(rhs.data(), matrix_size, matrix_size, threads);
                benchmark_sink += transposed[0] + transposed.back();
                elapsed = std::min(elapsed, std::chrono::duration<double, std::milli>(clock_type::now() - start).count());
            }
            if (elapsed < best.milliseconds) {
                best = {np::detail::TransposeTuning{threads}, elapsed};
            }
        }

        std::cout << "    best threads=" << best.tuning.threads
                  << ", time=" << std::fixed << std::setprecision(2) << best.milliseconds << " ms\n\n";
        np::detail::set_runtime_transpose_tuning<double>(best.tuning);
        return best;
    }

    MatmulSweepResult benchmark_matmul_tuning(size_t matrix_size) {
        using clock_type = std::chrono::steady_clock;
        const auto base = np::detail::make_cache_aware_matmul_tuning<double>();
        const auto& hw = np::detail::hardware_info();
        std::vector<size_t> thread_candidates;
        for (size_t candidate : {size_t(6), size_t(8), size_t(10), size_t(12), hw.logical_cores / 2}) {
            candidate = std::clamp(candidate, size_t(1), hw.logical_cores);
            if (std::find(thread_candidates.begin(), thread_candidates.end(), candidate) == thread_candidates.end()) {
                thread_candidates.push_back(candidate);
            }
        }
        const auto block_m_values = candidate_values(base.block_m, 48, 32, 96, 16, 64);
        const auto block_n_values = candidate_values(base.block_n, 96, 64, 192, 16, 128);
        const auto block_k_values = candidate_values(base.block_k, 192, 96, 256, 16, 256);

        std::vector<double> lhs(matrix_size * matrix_size, 1.0);
        std::vector<double> rhs(matrix_size * matrix_size, 2.0);
        const auto transpose_tuning = np::detail::runtime_transpose_tuning<double>();
        auto rhs_transposed = np::transpose_dense(rhs.data(), matrix_size, matrix_size, transpose_tuning.threads);
        std::vector<double> out(matrix_size * matrix_size, 0.0);

        MatmulSweepResult best;
        std::cout << "\n[matmul microbenchmark] dedicated sweep on " << matrix_size << " x " << matrix_size << "\n";
        for (size_t threads : thread_candidates) {
            for (size_t block_m : block_m_values) {
                for (size_t block_n : block_n_values) {
                    for (size_t block_k : block_k_values) {
                        np::detail::MatmulTuning tuning{block_m, block_n, block_k, threads};
                        np::dense_blocked_matmul(lhs.data(), rhs_transposed.data(), out.data(), matrix_size, matrix_size, matrix_size, tuning);
                        benchmark_sink += out[0] + out.back();
                        double elapsed = std::numeric_limits<double>::max();
                        for (size_t sample = 0; sample < 4; ++sample) {
                            auto start = clock_type::now();
                            np::dense_blocked_matmul(lhs.data(), rhs_transposed.data(), out.data(), matrix_size, matrix_size, matrix_size, tuning);
                            benchmark_sink += out[0] + out.back();
                            elapsed = std::min(elapsed, std::chrono::duration<double, std::milli>(clock_type::now() - start).count());
                        }
                        if (elapsed < best.milliseconds) {
                            best = {tuning, elapsed};
                        }
                    }
                }
            }
        }

        std::cout << "    best threads=" << best.tuning.threads
                  << ", block_m=" << best.tuning.block_m
                  << ", block_n=" << best.tuning.block_n
                  << ", block_k=" << best.tuning.block_k
                  << ", time=" << std::fixed << std::setprecision(2) << best.milliseconds << " ms\n\n";
        np::detail::set_runtime_matmul_tuning<double>(best.tuning);
        return best;
    }

    DotSweepResult benchmark_dot_tuning(size_t element_count) {
        using clock_type = std::chrono::steady_clock;
        const auto& hw = np::detail::hardware_info();
        std::vector<size_t> thread_candidates;
        for (size_t candidate : {size_t(8), size_t(10), size_t(12), size_t(16)}) {
            candidate = std::clamp(candidate, size_t(1), hw.logical_cores);
            if (std::find(thread_candidates.begin(), thread_candidates.end(), candidate) == thread_candidates.end()) {
                thread_candidates.push_back(candidate);
            }
        }

        std::vector<double> lhs(element_count, 1.0);
        std::vector<double> rhs(element_count, 2.0);
        DotSweepResult best;
        std::cout << "[dot microbenchmark] dedicated thread sweep on N=" << element_count << "\n";
        for (size_t threads : thread_candidates) {
            const size_t min_chunk = std::max<size_t>(1 << 18, (element_count + threads * 4 - 1) / (threads * 4));
            np::detail::DotTuning tuning{threads, min_chunk};
            auto start = clock_type::now();
            [[maybe_unused]] const double sum = np::parallel_reduce_chunks<double>(element_count, tuning.min_chunk, 0.0, [&](size_t begin, size_t end) {
                return np::dot_unrolled(lhs.data() + begin, rhs.data() + begin, end - begin);
            }, tuning.threads);
            benchmark_sink += sum;
            const double elapsed = std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
            if (elapsed < best.milliseconds) {
                best = {tuning, elapsed};
            }
        }

        std::cout << "    best threads=" << best.tuning.threads
                  << ", min_chunk=" << best.tuning.min_chunk
                  << ", time=" << std::fixed << std::setprecision(2) << best.milliseconds << " ms\n\n";
        np::detail::set_runtime_dot_tuning<double>(best.tuning);
        return best;
    }

#undef NP_BASELINE_BANDWIDTH
#undef NP_BASELINE_COMPUTE
}

namespace np::config {
    inline bool benchmark_matmul_tuning(size_t matrix_size) {
        ::benchmark_transpose_tuning(matrix_size);
        ::benchmark_matmul_tuning(matrix_size);
        return true;
    }

    inline bool benchmark_dot_tuning(size_t element_count) {
        ::benchmark_dot_tuning(element_count);
        return true;
    }

    inline volatile bool autotune_bootstrap = [] {
        const bool matmul_done = benchmark_matmul_tuning(1000);
        const bool dot_done = benchmark_dot_tuning(std::min<size_t>(8'000'000, std::max<size_t>(2'000'000, np::detail::hardware_info().l3_bytes / sizeof(double) * 2)));
        std::atomic_signal_fence(std::memory_order_seq_cst);
        return matmul_done && dot_done;
    }();
}

int passed = 0;
int total = 0;

#define EXPECT_TRUE(cond) \
    do { \
        total++; \
        if (cond) { passed++; } \
        else { std::cout << "  [FAIL] " << #cond << " at line " << __LINE__ << std::endl; } \
    } while(0)

#define RUN_TEST(name) \
    std::cout << "\n===== " << #name << " =====" << std::endl; \
    name();

void test_init() {
    ndarray a = {{1.0, 2.0}, {3.0, 4.0}};
    EXPECT_TRUE(a.ndim() == 2 && a.shape[0] == 2 && a.shape[1] == 2);
    EXPECT_TRUE(a[0] == 1.0 && a[3] == 4.0);

    auto z = ndarray::zeros<2>({2, 3});
    EXPECT_TRUE(z.sum() == 0.0);

    auto e = ndarray::eye(3);
    EXPECT_TRUE(e.sum() == 3.0 && e[4] == 1.0 && e[1] == 0.0);
}

void test_math_simd_par() {
    ndarray a = {{1, 2}, {3, 4}};
    ndarray b = {{2, 2}, {2, 2}};
    auto c = a + b;
    EXPECT_TRUE(c[0] == 3 && c[3] == 6);
    
    ndarray large_a = ndarray::ones<1>({1000});
    ndarray large_b = ndarray::ones<1>({1000});
    auto large_c = large_a + large_b;
    EXPECT_TRUE(large_c[500] == 2.0 && large_c.size() == 1000);

    large_a += 5.0; 
    EXPECT_TRUE(large_a[999] == 6.0);

    ndarray fused = (a + b * 2.0) / 5.0;
    EXPECT_TRUE(std::abs(fused[0] - 1.0) < 1e-9 && std::abs(fused[3] - 1.6) < 1e-9);
}

void test_stats() {
    ndarray a = {{1, 2, 3}, {4, 5, 6}}; 
    EXPECT_TRUE(a.sum() == 21);
    EXPECT_TRUE(a.max() == 6);
    EXPECT_TRUE(a.min() == 1);
    EXPECT_TRUE(a.mean() == 3.5);

    auto s0 = a.sum(0);
    EXPECT_TRUE(s0.shape[0] == 3 && s0[0] == 5 && s0[2] == 9);

    ndarray large = ndarray::ones<1>({5000});
    EXPECT_TRUE(large.sum() == 5000.0);
}

void test_matrix() {
    ndarray a = {{1, 2}, {3, 4}};
    ndarray b = {{2, 0}, {1, 2}};
    auto c = a.matmul(b); 
    EXPECT_TRUE(c[0] == 4 && c[1] == 4 && c[2] == 10 && c[3] == 8);

    ndarray into = ndarray::uninitialized(std::array<size_t, 2>{2, 2});
    a.matmul_into(b, into);
    EXPECT_TRUE(into[0] == 4 && into[1] == 4 && into[2] == 10 && into[3] == 8);

    auto prepared_b = b.prepare_matmul_rhs<double>();
    ndarray prepared_into = ndarray::uninitialized(std::array<size_t, 2>{2, 2});
    a.matmul_into(prepared_b, prepared_into);
    EXPECT_TRUE(prepared_into[0] == 4 && prepared_into[1] == 4 && prepared_into[2] == 10 && prepared_into[3] == 8);

    auto t = a.transpose();
    EXPECT_TRUE(t[1] == 3 && t[2] == 2);

    ndarray x = {{4, 7}, {2, 6}};
    auto inv_x = x.inv();
    auto eye_approx = x.matmul(inv_x);
    EXPECT_TRUE(std::abs(eye_approx[0] - 1.0) < 1e-5 && std::abs(eye_approx[1]) < 1e-5);
    
    ndarray large_d1 = ndarray::ones<1>({2000});
    ndarray large_d2 = ndarray::ones<1>({2000});
    EXPECT_TRUE(large_d1.dot(large_d2) == 2000.0);

    ndarray odd_a = ndarray::ones<2>({3, 3});
    ndarray odd_b = ndarray::ones<2>({3, 3});
    auto odd_prepared = odd_b.prepare_matmul_rhs<double>();
    auto odd_c = odd_a.matmul(odd_prepared);
    EXPECT_TRUE(odd_c.shape[0] == 3 && odd_c.shape[1] == 3 && odd_c[0] == 3.0 && odd_c[8] == 3.0);
}

void test_sparse() {
    ndarray a = {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}};
    a.to_sparse();
    EXPECT_TRUE(a.is_sparse && a.nnz() == 3);
    
    ndarray b = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    b.to_sparse();
    auto c = a.matmul(b); 
    EXPECT_TRUE(c.is_sparse);
    c.to_dense();
    EXPECT_TRUE(c[0] == 1 && c[4] == 2 && c[8] == 3);
}

void test_utils() {
    auto a = ndarray::arange(0.0, 5.0, 1.0);
    EXPECT_TRUE(a.size() == 5 && a[4] == 4.0);

    auto b = ndarray::linspace(0.0, 1.0, 5);
    EXPECT_TRUE(b[4] == 1.0);

    auto c = a.reshape<2>({1, 5});
    EXPECT_TRUE(c.ndim() == 2 && c.shape[1] == 5);

    auto z = ndarray::concatenate(c, c, 0);
    EXPECT_TRUE(z.shape[0] == 2 && z[5] == 0.0);

    ndarray large_a = ndarray::ones<1>({1000});
    large_a.map([](double v) { return v * 3.0; });
    EXPECT_TRUE(large_a[500] == 3.0);

    auto zeros_like = ndarray::zeros_like(c);
    auto ones_like = ndarray::ones_like(c);
    auto full_like = ndarray::full_like(c, 7.0);
    EXPECT_TRUE(zeros_like.sum() == 0.0 && ones_like.sum() == 5.0 && full_like[4] == 7.0);
}

void test_nan_inf() {
    ndarray a = {1.0, 2.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()};
    auto nans = a.isnan();
    EXPECT_TRUE(nans[0] == false && nans[2] == true);
    
    auto infs = a.isinf();
    EXPECT_TRUE(infs[1] == false && infs[3] == true);

    auto b = a.fillna(0.0);
    EXPECT_TRUE(b[2] == 0.0 && b[3] == 0.0);
}

void test_random_fft() {
    auto r1 = ndarray::rand<2>({2, 2});
    EXPECT_TRUE(r1.size() == 4 && r1[0] >= 0.0 && r1[0] <= 1.0);

    np::Mat<double> signal = {1.0, 0.0, -1.0, 0.0};
    auto f = signal.fft();
    EXPECT_TRUE(f.ndim() == 1 && f.size() == 4);
    
    auto inv_f = f.ifft();
    EXPECT_TRUE(std::abs(inv_f[0].real() - 1.0) < 1e-5);
    EXPECT_TRUE(std::abs(inv_f[2].real() - (-1.0)) < 1e-5);
}

void test_numpy_interfaces() {
    ndarray a = {1.0, 4.0, 9.0, 16.0};
    auto sqrt_a = a.sqrt();
    auto log_exp = a.log().exp();
    auto trig = ndarray{0.0, std::numbers::pi_v<double> / 2.0}.sin();
    EXPECT_TRUE(std::abs(sqrt_a[3] - 4.0) < 1e-9);
    EXPECT_TRUE(std::abs(log_exp[2] - 9.0) < 1e-9);
    EXPECT_TRUE(std::abs(trig[1] - 1.0) < 1e-9);

    ndarray p = {1.0, 3.0, 2.0, 5.0};
    EXPECT_TRUE(p.argmax() == 3 && p.argmin() == 0);
    EXPECT_TRUE(std::abs(p.var() - 2.1875) < 1e-9);
    EXPECT_TRUE(std::abs(p.std() - std::sqrt(2.1875)) < 1e-9);

    auto casted = p.astype<int>();
    EXPECT_TRUE(casted[1] == 3 && casted[3] == 5);

    ndarray cond_base = {1.0, 0.0, 1.0, 0.0};
    auto cond = cond_base.astype<bool>();
    auto picked = ndarray::where(cond, ndarray::full(std::vector<size_t>{4}, 9.0), ndarray::full(std::vector<size_t>{4}, -1.0));
    EXPECT_TRUE(picked[0] == 9.0 && picked[1] == -1.0 && picked[2] == 9.0 && picked[3] == -1.0);

    ndarray left = {{1.0, 2.0}, {3.0, 4.0}};
    ndarray right = {{5.0, 6.0}, {7.0, 8.0}};
    auto stacked_v = ndarray::vstack(left, right);
    auto stacked_h = ndarray::hstack(left, right);
    EXPECT_TRUE(stacked_v.shape[0] == 4 && stacked_v.shape[1] == 2 && stacked_v[6] == 7.0);
    EXPECT_TRUE(stacked_h.shape[0] == 2 && stacked_h.shape[1] == 4 && stacked_h[3] == 6.0);

    auto flat = left.ravel();
    EXPECT_TRUE(flat.ndim() == 1 && flat.size() == 4 && flat[2] == 3.0);

    auto bools = ndarray{1.0, 1.0, 0.0}.astype<bool>();
    EXPECT_TRUE(bools.any() == true && bools.all() == false);
}

void test_broadcast_and_indexing() {
    ndarray col(std::array<size_t, 2>{2, 1});
    col[0] = 1.0;
    col[1] = 2.0;
    ndarray row = {{10.0, 20.0, 30.0}};
    ndarray broadcasted = col + row;
    EXPECT_TRUE(broadcasted.shape[0] == 2 && broadcasted.shape[1] == 3);
    EXPECT_TRUE(broadcasted[0] == 11.0 && broadcasted[2] == 31.0 && broadcasted[5] == 32.0);

    ndarray broadcast_assign = {{1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}};
    broadcast_assign += row;
    EXPECT_TRUE(broadcast_assign[0] == 11.0 && broadcast_assign[5] == 32.0);

    ndarray grid = {{0.0, 1.0, 2.0, 3.0}, {4.0, 5.0, 6.0, 7.0}, {8.0, 9.0, 10.0, 11.0}};
    auto sliced = grid({np::Slice::from(0, 3, 2), np::Slice::from(1, 4, 2)});
    EXPECT_TRUE(sliced.shape[0] == 2 && sliced.shape[1] == 2);
    EXPECT_TRUE(sliced[0] == 1.0 && sliced[1] == 3.0 && sliced[2] == 9.0 && sliced[3] == 11.0);

    auto reduced = grid({1, np::ellipsis});
    EXPECT_TRUE(reduced.ndim() == 1 && reduced.size() == 4 && reduced[0] == 4.0 && reduced[3] == 7.0);

    auto with_new_axis = grid({np::new_axis, 1, np::ellipsis});
    EXPECT_TRUE(with_new_axis.ndim() == 2 && with_new_axis.shape[0] == 1 && with_new_axis.shape[1] == 4 && with_new_axis[2] == 6.0);

    auto middle_column = grid({np::ellipsis, 2});
    EXPECT_TRUE(middle_column.ndim() == 1 && middle_column.size() == 3 && middle_column[0] == 2.0 && middle_column[2] == 10.0);

    auto taken = grid.take({2, 0}, 0);
    EXPECT_TRUE(taken.shape[0] == 2 && taken.shape[1] == 4 && taken[0] == 8.0 && taken[4] == 0.0);

    auto gathered = grid.flatten().gather({5, 1, 11});
    EXPECT_TRUE(gathered.size() == 3 && gathered[0] == 5.0 && gathered[2] == 11.0);

    auto mask = (grid > 5.0) & (grid != 9.0);
    auto filtered = grid.boolean_mask(mask);
    EXPECT_TRUE(filtered.size() == 5 && filtered[0] == 6.0 && filtered[4] == 11.0);

    auto coords = ndarray::where(mask);
    EXPECT_TRUE(coords.shape[0] == 5 && coords.shape[1] == 2);
    EXPECT_TRUE(coords[0] == 1 && coords[1] == 2 && coords[8] == 2 && coords[9] == 3);

    auto axis_coords = ndarray::where(mask, 1);
    EXPECT_TRUE(axis_coords.size() == 5 && axis_coords[0] == 2 && axis_coords[4] == 3);

    auto selected = ndarray::where(mask, grid, ndarray::full(std::vector<size_t>{1}, -1.0));
    EXPECT_TRUE(selected.shape == grid.shape && selected[0] == -1.0 && selected[6] == 6.0 && selected[9] == -1.0);
}

void test_axis_reductions() {
    ndarray a = {{1.0, 3.0, 2.0}, {4.0, 0.0, 5.0}};
    auto mean0 = a.mean(0);
    auto var1 = a.var(1);
    auto std1 = a.std(1);
    auto argmax0 = a.argmax(0);
    auto argmin1 = a.argmin(1);

    EXPECT_TRUE(mean0.shape[0] == 3 && std::abs(mean0[0] - 2.5) < 1e-9 && std::abs(mean0[2] - 3.5) < 1e-9);
    EXPECT_TRUE(var1.shape[0] == 2 && std::abs(var1[0] - (2.0 / 3.0)) < 1e-9);
    EXPECT_TRUE(std::abs(std1[1] - std::sqrt(14.0 / 3.0)) < 1e-9);
    EXPECT_TRUE(argmax0.shape[0] == 3 && argmax0[0] == 1 && argmax0[1] == 0 && argmax0[2] == 1);
    EXPECT_TRUE(argmin1.shape[0] == 2 && argmin1[0] == 0 && argmin1[1] == 1);
}

void test_lazy_eval() {
    ndarray a = {1.0, 2.0, 3.0, 4.0};
    ndarray b = {5.0, 6.0, 7.0, 8.0};
    ndarray c = {2.0, 2.0, 2.0, 2.0};

    auto expr = a + b * 2.0 - c / 2.0;
    EXPECT_TRUE(expr.size() == 4);
    EXPECT_TRUE(std::abs(expr[0] - 10.0) < 1e-9 && std::abs(expr[3] - 19.0) < 1e-9);

    ndarray materialized = expr;
    EXPECT_TRUE(std::abs(materialized[1] - 13.0) < 1e-9 && std::abs(materialized[2] - 16.0) < 1e-9);
}

void test_custom_complex() {
    Complex z1(3.0, 4.0);
    Complex z2(1.0, -2.0);
    auto sum = z1 + z2;
    auto product = z1 * z2;
    auto conj = np::conj_value(z1);
    EXPECT_TRUE(sum.real() == 4.0 && sum.imag() == 2.0);
    EXPECT_TRUE(product.real() == 11.0 && product.imag() == -2.0);
    EXPECT_TRUE(std::abs(np::abs_value(z1) - 5.0) < 1e-9);
    EXPECT_TRUE(conj.real() == 3.0 && conj.imag() == -4.0);
}

// ==================== 性能 Benchmark ====================
void benchmark_performance() {
    std::cout << "\n======================================================\n";
    std::cout << "🚀 PERFORMANCE BENCHMARK: std::vector vs np::Mat 🚀\n";
    std::cout << "======================================================\n";
    using clock_type = std::chrono::steady_clock;
    auto best_of = [&](auto&& fn, size_t samples = 3) {
        double best = std::numeric_limits<double>::max();
        for (size_t sample = 0; sample < samples; ++sample) {
            const auto start = clock_type::now();
            fn();
            best = std::min(best, std::chrono::duration<double, std::milli>(clock_type::now() - start).count());
        }
        return best;
    };
    auto best_of_with_setup = [&](auto&& setup, auto&& fn, size_t samples = 3) {
        double best = std::numeric_limits<double>::max();
        for (size_t sample = 0; sample < samples; ++sample) {
            setup();
            const auto start = clock_type::now();
            fn();
            best = std::min(best, std::chrono::duration<double, std::milli>(clock_type::now() - start).count());
        }
        return best;
    };

    // [测试 1: 50,000,000 元素原地逐项加法]
    {
        size_t N = 50'000'000;
        std::vector<double> vec_a(N, 1.0), vec_b(N, 2.0);
        np::Mat<double> mat_a(std::array<size_t, 1>{N}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 1>{N}, 2.0);

        double time_naive = best_of_with_setup([&] {
            std::fill(vec_a.begin(), vec_a.end(), 1.0);
        }, [&] {
            scalar_inplace_add_baseline(vec_a.data(), vec_b.data(), N);
            benchmark_sink += vec_a[0] + vec_a.back();
        });

        mat_a += mat_b;
        benchmark_sink += mat_a[0] + mat_a[mat_a.size() - 1];
        mat_a = np::Mat<double>(std::array<size_t, 1>{N}, 1.0);

        double time_np = best_of_with_setup([&] {
            std::fill(mat_a.dense_data.begin(), mat_a.dense_data.end(), 1.0);
        }, [&] {
            mat_a += mat_b;
            benchmark_sink += mat_a[0] + mat_a[mat_a.size() - 1];
        });

        std::cout << "[1] In-place Element-wise Add (N = 50,000,000)\n";
        std::cout << "    - std::vector (串行)     : " << std::fixed << std::setprecision(2) << time_naive << " ms\n";
        std::cout << "    - np::Mat   (并行+SIMD)  : " << time_np << " ms\n";
        std::cout << "    🔥 Speedup (加速比)      : " << time_naive / time_np << "x\n\n";
    }

    // [测试 2: 大规模矩阵乘法 (1000 x 1000)]
    {
        size_t M = 1000; 
        std::vector<double> vec_a(M * M, 1.0), vec_b(M * M, 2.0), vec_c(M * M, 0.0);
        np::Mat<double> mat_a(std::array<size_t, 2>{M, M}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 2>{M, M}, 2.0);
        auto prepared_rhs = mat_b.prepare_matmul_rhs<double>();
        np::Mat<double> mat_c = np::Mat<double>::uninitialized(std::array<size_t, 2>{M, M});

        auto start = clock_type::now();
        scalar_matmul_baseline(vec_a.data(), vec_b.data(), vec_c.data(), M, M, M);
        benchmark_sink += vec_c[0] + vec_c.back();
        double time_naive = std::chrono::duration<double, std::milli>(clock_type::now() - start).count();

        for (size_t warmup = 0; warmup < 3; ++warmup) {
            mat_a.matmul_into(prepared_rhs, mat_c);
            benchmark_sink += mat_c[0] + mat_c[mat_c.size() - 1];
        }

        double time_np = best_of([&] {
            mat_a.matmul_into(prepared_rhs, mat_c);
            benchmark_sink += mat_c[0] + mat_c[mat_c.size() - 1];
        }, 5);

        std::cout << "[2] Matrix Multiplication (1000 x 1000)\n";
        std::cout << "    - std::vector (单核串行) : " << time_naive << " ms\n";
        std::cout << "    - np::Mat   (多核并行)   : " << time_np << " ms\n";
        std::cout << "    🔥 Speedup (加速比)      : " << time_naive / time_np << "x\n\n";
    }

    // [测试 3: 50,000,000 元素内积]
    {
        size_t N = 50'000'000;
        std::vector<double> vec_a(N, 1.0), vec_b(N, 2.0);
        np::Mat<double> mat_a(std::array<size_t, 1>{N}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 1>{N}, 2.0);

        double res_naive = 0.0;
        double time_naive = best_of([&] {
            res_naive = scalar_dot_baseline(vec_a.data(), vec_b.data(), N);
            benchmark_sink += res_naive;
        });

        benchmark_sink += mat_a.dot(mat_b);

        double res_np = 0.0;
        double time_np = best_of([&] {
            res_np = mat_a.dot(mat_b);
            benchmark_sink += res_np;
        });
        if(res_naive != res_np) std::cerr << "Warn!\n";

        std::cout << "[3] Dot Product / Reduction (N = 50,000,000)\n";
        std::cout << "    - std::vector (单核累加) : " << time_naive << " ms\n";
        std::cout << "    - np::Mat   (多核规约)   : " << time_np << " ms\n";
        std::cout << "    🔥 Speedup (加速比)      : " << time_naive / time_np << "x\n\n";
    }
}

int main() {
    std::cout << "===== C++ 20 Scientific Library Suite (Custom Parallel Backend) =====" << std::endl;
    RUN_TEST(test_init);
    RUN_TEST(test_math_simd_par);
    RUN_TEST(test_stats);
    RUN_TEST(test_matrix);
    RUN_TEST(test_sparse);
    RUN_TEST(test_utils);
    RUN_TEST(test_nan_inf);
    RUN_TEST(test_random_fft);
    RUN_TEST(test_numpy_interfaces);
    RUN_TEST(test_broadcast_and_indexing);
    RUN_TEST(test_axis_reductions);
    RUN_TEST(test_lazy_eval);
    RUN_TEST(test_custom_complex);

    std::cout << "\n===== Test Summary =====" << std::endl;
    std::cout << "Total Assertions: " << total << " | Passed: " << passed << std::endl;
    std::cout << "Pass Rate: " << (passed == total ? "100%" : std::to_string((double)passed / total * 100) + "%") << std::endl;
    if (passed == total) std::cout << "🎉 ALL TESTS PASSED SUCCESSFULLY!" << std::endl;
    else std::cout << "❌ SOME TESTS FAILED!" << std::endl;

    benchmark_performance();

    return passed == total ? 0 : 1;
}