#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <complex>
#include <cassert>
#include <concepts>
#include <random>
#include <type_traits>
#include <iomanip>
#include <array>
#include <tuple>
#include <limits>
#include <string>
#include <execution> // 使用并行加速策略

#if defined(__AVX__)
#include <immintrin.h>
#endif

namespace np {

    // ==================== 1. 编译期核心配置 ====================
    constexpr bool ENABLE_PAR_EXECUTION = true; // 编译期控制是否启用 <execution> 并行策略
    constexpr size_t PAR_THRESHOLD = 64;        // 触发并行的元素数阈值
    
    static constexpr double SPARSE_THRESHOLD = 1e-9;
    static constexpr double OVERFLOW_THRESHOLD = 1e15;

    enum class PrecisionMode { FLOAT, DOUBLE, LONG_DOUBLE };

    // ==================== 2. C++20 Concept 核心约束 ====================
    using Complex = std::complex<double>;
    
    template<typename T>
    concept NumericType = std::is_arithmetic_v<T> || std::is_same_v<T, Complex>;

    // ==================== 3. 完美兼容并行策略的自定义索引器 ====================
    struct IndexIter {
        using iterator_category = std::random_access_iterator_tag;
        using value_type = size_t;
        using difference_type = std::ptrdiff_t;
        using pointer = size_t*;
        using reference = size_t;
        size_t val;
        
        IndexIter() : val(0) {}
        IndexIter(size_t v) : val(v) {}
        reference operator*() const { return val; }
        IndexIter& operator++() { ++val; return *this; }
        IndexIter operator++(int) { IndexIter tmp = *this; ++val; return tmp; }
        IndexIter& operator--() { --val; return *this; }
        IndexIter operator--(int) { IndexIter tmp = *this; --val; return tmp; }
        IndexIter& operator+=(difference_type n) { val += n; return *this; }
        IndexIter& operator-=(difference_type n) { val -= n; return *this; }
        IndexIter operator+(difference_type n) const { return IndexIter(val + n); }
        IndexIter operator-(difference_type n) const { return IndexIter(val - n); }
        difference_type operator-(const IndexIter& other) const { return val - other.val; }
        bool operator==(const IndexIter& other) const { return val == other.val; }
        bool operator!=(const IndexIter& other) const { return val != other.val; }
        bool operator<(const IndexIter& other) const { return val < other.val; }
        bool operator>(const IndexIter& other) const { return val > other.val; }
        bool operator<=(const IndexIter& other) const { return val <= other.val; }
        bool operator>=(const IndexIter& other) const { return val >= other.val; }
        reference operator[](difference_type n) const { return val + n; }
    };

    // ==================== 4. 并行执行包装器 ====================
    template<typename Iter, typename Func>
    void par_for_each(Iter begin, Iter end, Func&& f) {
        if constexpr (ENABLE_PAR_EXECUTION) {
            if (static_cast<size_t>(std::distance(begin, end)) >= PAR_THRESHOLD) {
                std::for_each(std::execution::par_unseq, begin, end, std::forward<Func>(f));
                return;
            }
        }
        std::for_each(std::execution::seq, begin, end, std::forward<Func>(f));
    }

    template<typename Iter, typename T>
    T kahan_sum(Iter begin, Iter end, T init) {
        T sum = init;
        T c = 0;
        for (auto it = begin; it != end; ++it) {
            T y = *it - c;
            T t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        return sum;
    }

    template<typename Iter, typename T>
    T par_reduce(Iter begin, Iter end, T init) {
        if constexpr (ENABLE_PAR_EXECUTION) {
            if (static_cast<size_t>(std::distance(begin, end)) >= PAR_THRESHOLD) {
                return std::reduce(std::execution::par_unseq, begin, end, init);
            }
        }
        return kahan_sum(begin, end, init);
    }

    // ==================== 5. SIMD 工具与跨平台 Fallback ====================
    template<NumericType T>
    struct simd_traits {
        using vec_t = T;
        static constexpr size_t vec_size = 1;
        static vec_t loadu(const T* ptr) { return *ptr; }
        static void storeu(T* ptr, vec_t v) { *ptr = v; }
        static vec_t add(vec_t a, vec_t b) { return a + b; }
        static vec_t sub(vec_t a, vec_t b) { return a - b; }
        static vec_t mul(vec_t a, vec_t b) { return a * b; }
        static vec_t div(vec_t a, vec_t b) { return a / b; }
        static vec_t set1(T val) { return val; }
        static T first(vec_t v) { return v; }
    };

#if defined(__AVX__)
    template<>
    struct simd_traits<float> {
        using vec_t = __m256;
        static constexpr size_t vec_size = 8;
        static vec_t loadu(const float* ptr) { return _mm256_loadu_ps(ptr); }
        static void storeu(float* ptr, vec_t v) { _mm256_storeu_ps(ptr, v); }
        static vec_t add(vec_t a, vec_t b) { return _mm256_add_ps(a, b); }
        static vec_t sub(vec_t a, vec_t b) { return _mm256_sub_ps(a, b); }
        static vec_t mul(vec_t a, vec_t b) { return _mm256_mul_ps(a, b); }
        static vec_t div(vec_t a, vec_t b) { return _mm256_div_ps(a, b); }
        static vec_t set1(float val) { return _mm256_set1_ps(val); }
        static float first(vec_t v) { return _mm_cvtss_f32(_mm256_castps256_ps128(v)); }
    };

    template<>
    struct simd_traits<double> {
        using vec_t = __m256d;
        static constexpr size_t vec_size = 4;
        static vec_t loadu(const double* ptr) { return _mm256_loadu_pd(ptr); }
        static void storeu(double* ptr, vec_t v) { _mm256_storeu_pd(ptr, v); }
        static vec_t add(vec_t a, vec_t b) { return _mm256_add_pd(a, b); }
        static vec_t sub(vec_t a, vec_t b) { return _mm256_sub_pd(a, b); }
        static vec_t mul(vec_t a, vec_t b) { return _mm256_mul_pd(a, b); }
        static vec_t div(vec_t a, vec_t b) { return _mm256_div_pd(a, b); }
        static vec_t set1(double val) { return _mm256_set1_pd(val); }
        static double first(vec_t v) { return _mm_cvtsd_f64(_mm256_castpd256_pd128(v)); }
    };
#endif

    template<NumericType T>
    bool is_overflow(T val) {
        if constexpr (std::is_same_v<T, Complex>) return std::abs(val) > OVERFLOW_THRESHOLD;
        else if constexpr (std::is_unsigned_v<T>) return val > static_cast<T>(OVERFLOW_THRESHOLD);
        else return std::abs(static_cast<double>(val)) > OVERFLOW_THRESHOLD;
    }

    // ==================== 6. CSR 稀疏矩阵及修复后的并行运算 ====================
    template<NumericType T>
    struct CSRMatrix {
        size_t rows = 0, cols = 0, nnz = 0;
        std::vector<size_t> row_ptr, col_idx;
        std::vector<T> values;

        CSRMatrix() = default;
        CSRMatrix(size_t m, size_t n) : rows(m), cols(n) { row_ptr.resize(m + 1, 0); }

        template<NumericType U>
        CSRMatrix(const std::vector<U>& dense_data, size_t m, size_t n, double threshold = SPARSE_THRESHOLD) {
            rows = m; cols = n;
            row_ptr.resize(m + 1, 0);
            for (size_t i = 0; i < m; ++i) {
                row_ptr[i] = nnz;
                for (size_t j = 0; j < n; ++j) {
                    T val = static_cast<T>(dense_data[i * n + j]);
                    if (std::abs(static_cast<double>(std::real(val))) > threshold && !is_overflow(val)) {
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
        IndexIter begin(0), end(A.rows);

        par_for_each(begin, end, [&](size_t i) {
            std::vector<std::pair<size_t, T>> row_temp;
            for (size_t a_k = A.row_ptr[i]; a_k < A.row_ptr[i + 1]; ++a_k) {
                T a_val = A.values[a_k];
                size_t a_col = A.col_idx[a_k];
                for (size_t b_k = B.row_ptr[a_col]; b_k < B.row_ptr[a_col + 1]; ++b_k) {
                    T prod = a_val * B.values[b_k];
                    bool found = false;
                    for (auto& [col, val] : row_temp) {
                        if (col == B.col_idx[b_k]) {
                            val += prod; found = true; break;
                        }
                    }
                    if (!found) row_temp.emplace_back(B.col_idx[b_k], prod);
                }
            }
            std::sort(row_temp.begin(), row_temp.end(), [](auto& a, auto& b) { return a.first < b.first; });
            local_rows[i] = std::move(row_temp);
        });

        C.row_ptr[0] = 0;
        for (size_t i = 0; i < A.rows; ++i) {
            for (const auto& [col, val] : local_rows[i]) {
                if (std::abs(static_cast<double>(std::real(val))) > SPARSE_THRESHOLD) {
                    C.values.push_back(val); C.col_idx.push_back(col); C.nnz++;
                }
            }
            C.row_ptr[i + 1] = C.nnz;
        }
        return C;
    }

    // ==================== 7. SIMD 加速引擎整合 <execution> ====================
    template<NumericType T, typename Simd = simd_traits<T>, typename Op>
    void simd_mat_op(std::vector<T>& dst, const std::vector<T>& a, const std::vector<T>& b, Op op) {
        size_t size = a.size();
        size_t chunks = size / Simd::vec_size;
        
        IndexIter begin(0), end(chunks);
        par_for_each(begin, end, [&](size_t c) {
            size_t i = c * Simd::vec_size;
            auto vec_res = op(Simd::loadu(a.data() + i), Simd::loadu(b.data() + i));
            Simd::storeu(dst.data() + i, vec_res);
        });

        for (size_t i = chunks * Simd::vec_size; i < size; ++i) {
            dst[i] = Simd::first(op(Simd::set1(a[i]), Simd::set1(b[i])));
        }
    }

    template<NumericType T, typename Simd = simd_traits<T>, typename Op>
    void simd_scalar_op_left(std::vector<T>& dst, T scalar, const std::vector<T>& a, Op op) {
        size_t size = a.size();
        size_t chunks = size / Simd::vec_size;
        auto vec_scalar = Simd::set1(scalar);
        
        IndexIter begin(0), end(chunks);
        par_for_each(begin, end, [&](size_t c) {
            size_t i = c * Simd::vec_size;
            auto vec_res = op(vec_scalar, Simd::loadu(a.data() + i));
            Simd::storeu(dst.data() + i, vec_res);
        });

        for (size_t i = chunks * Simd::vec_size; i < size; ++i) {
            dst[i] = Simd::first(op(vec_scalar, Simd::set1(a[i])));
        }
    }

    template<NumericType T, typename Simd = simd_traits<T>, typename Op>
    void simd_scalar_op_right(std::vector<T>& dst, const std::vector<T>& a, T scalar, Op op) {
        size_t size = a.size();
        size_t chunks = size / Simd::vec_size;
        auto vec_scalar = Simd::set1(scalar);
        
        IndexIter begin(0), end(chunks);
        par_for_each(begin, end, [&](size_t c) {
            size_t i = c * Simd::vec_size;
            auto vec_res = op(Simd::loadu(a.data() + i), vec_scalar);
            Simd::storeu(dst.data() + i, vec_res);
        });

        for (size_t i = chunks * Simd::vec_size; i < size; ++i) {
            dst[i] = Simd::first(op(Simd::set1(a[i]), vec_scalar));
        }
    }

    // ==================== 8. 辅助组件 ====================
    struct RNG {
        std::mt19937 gen{std::random_device{}()};
        template<NumericType T> T rand() { return std::uniform_real_distribution<T>(0, 1)(gen); }
        template<NumericType T> T randn() { return std::normal_distribution<T>(0, 1)(gen); }
        template<NumericType T> T randint(T min, T max) { return std::uniform_int_distribution<T>(min, max - 1)(gen); }
    };
    static RNG global_rng;

    template<NumericType T> bool _isnan(T val) { return std::is_floating_point_v<T> ? std::isnan(static_cast<double>(val)) : false; }
    template<NumericType T> bool _isinf(T val) { return std::is_floating_point_v<T> ? std::isinf(static_cast<double>(val)) : false; }

    void _fft_1d_iter(std::vector<Complex>& x) {
        size_t n = x.size();
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(x[i], x[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            double ang = 2 * M_PI / len;
            Complex wlen(cos(ang), sin(ang));
            for (size_t i = 0; i < n; i += len) {
                Complex w(1);
                for (size_t j = 0; j < len / 2; ++j) {
                    Complex u = x[i + j];
                    Complex v = x[i + j + len / 2] * w;
                    x[i + j] = u + v;
                    x[i + j + len / 2] = u - v;
                    w *= wlen;
                }
            }
        }
    }

    // ==================== 9. 核心：Mat 矩阵类 ====================
    template<NumericType T>
    class Mat {
    public:
        using dtype = T;
        using Simd = simd_traits<T>;
        std::vector<T> dense_data;
        std::vector<size_t> shape;
        bool is_sparse = false;
        CSRMatrix<T> sparse_data;
        PrecisionMode precision_mode = PrecisionMode::DOUBLE;

        Mat() = default;

        template<size_t N>
        Mat(const std::array<size_t, N>& s, T val = T(0), PrecisionMode mode = PrecisionMode::DOUBLE) {
            shape.assign(s.begin(), s.end());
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
            for (auto& row : list) {
                assert(row.size() == shape[1]);
                dense_data.insert(dense_data.end(), row.begin(), row.end());
            }
        }

        size_t ndim() const { return shape.size(); }
        size_t size() const { return is_sparse ? sparse_data.rows * sparse_data.cols : dense_data.size(); }
        size_t nnz() const { return is_sparse ? sparse_data.nnz : dense_data.size(); }
        
        void to_sparse(double threshold = SPARSE_THRESHOLD) {
            if (is_sparse || ndim() != 2) return;
            sparse_data = CSRMatrix<T>(dense_data, shape[0], shape[1], threshold);
            dense_data.clear();
            is_sparse = true;
        }

        void to_dense() {
            if (!is_sparse) return;
            dense_data = sparse_data.to_dense();
            sparse_data = CSRMatrix<T>();
            is_sparse = false;
        }

        // 修复 std::vector<bool> 引用代理对象的问题
        typename std::vector<T>::reference operator[](size_t idx) {
            if (is_sparse) to_dense();
            return dense_data[idx];
        }

        T operator[](size_t idx) const {
            if (is_sparse) {
                size_t i = idx / shape[1];
                size_t j = idx % shape[1];
                for (size_t k = sparse_data.row_ptr[i]; k < sparse_data.row_ptr[i+1]; ++k) {
                    if (sparse_data.col_idx[k] == j) return sparse_data.values[k];
                }
                return T(0);
            }
            return dense_data[idx];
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
                        csr_t.col_idx.push_back(i);
                        csr_t.nnz++;
                    }
                }
                for (size_t j = 0; j < n; ++j) csr_t.row_ptr[j+1] = csr_t.nnz;
                res.shape = {n, m};
                res.is_sparse = true;
                res.sparse_data = csr_t;
            } else {
                res = Mat<T>(std::array<size_t, 2>{n, m}, T(0)); // 修复窄化错误
                for (size_t i = 0; i < m; ++i) {
                    for (size_t j = 0; j < n; ++j) res.dense_data[j * m + i] = dense_data[i * n + j];
                }
            }
            return res;
        }

        template<size_t N>
        Mat<T> reshape(const std::array<size_t, N>& new_shape) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            size_t new_total = std::accumulate(new_shape.begin(), new_shape.end(), 1UL, std::multiplies<>());
            assert(res.size() == new_total);
            res.shape.assign(new_shape.begin(), new_shape.end());
            return res;
        }

        Mat<T> flatten() const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            res.shape = {res.size()};
            return res;
        }

        T sum() const {
            return is_sparse ? kahan_sum(sparse_data.values.begin(), sparse_data.values.end(), T(0)) 
                             : par_reduce(dense_data.begin(), dense_data.end(), T(0));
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
            
            for (size_t p = 0; p < pre; ++p) {
                for (size_t q = 0; q < post; ++q) {
                    std::vector<T> slice;
                    for (size_t a = 0; a < axis_size; ++a) slice.push_back(res.dense_data[p * axis_size * post + a * post + q]);
                    out.dense_data.push_back(par_reduce(slice.begin(), slice.end(), T(0)));
                }
            }
            return out;
        }

        T mean() const { return sum() / static_cast<T>(size()); }

        T max() const {
            static_assert(std::is_arithmetic_v<T>, "Requires arithmetic type");
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            return *std::max_element(res.dense_data.begin(), res.dense_data.end());
        }

        Mat<T> max(size_t axis) const {
            static_assert(std::is_arithmetic_v<T>, "Requires arithmetic type");
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            size_t dim = res.ndim(), axis_size = res.shape[axis], pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= res.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= res.shape[i];

            Mat<T> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(res.shape[i]);
            if (out.shape.empty()) out.shape = {1};

            for (size_t p = 0; p < pre; ++p) {
                for (size_t q = 0; q < post; ++q) {
                    T sub_max = std::numeric_limits<T>::lowest();
                    for (size_t a = 0; a < axis_size; ++a) {
                        sub_max = std::max(sub_max, res.dense_data[p * axis_size * post + a * post + q]);
                    }
                    out.dense_data.push_back(sub_max);
                }
            }
            return out;
        }

        T min() const {
            static_assert(std::is_arithmetic_v<T>, "Requires arithmetic type");
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            return *std::min_element(res.dense_data.begin(), res.dense_data.end());
        }

        // 补回报错缺少的 min 方法
        Mat<T> min(size_t axis) const {
            static_assert(std::is_arithmetic_v<T>, "Requires arithmetic type");
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            size_t dim = res.ndim(), axis_size = res.shape[axis], pre = 1, post = 1;
            for (size_t i = 0; i < axis; ++i) pre *= res.shape[i];
            for (size_t i = axis + 1; i < dim; ++i) post *= res.shape[i];

            Mat<T> out;
            for (size_t i = 0; i < dim; ++i) if (i != axis) out.shape.push_back(res.shape[i]);
            if (out.shape.empty()) out.shape = {1};

            for (size_t p = 0; p < pre; ++p) {
                for (size_t q = 0; q < post; ++q) {
                    T sub_min = std::numeric_limits<T>::max();
                    for (size_t a = 0; a < axis_size; ++a) {
                        sub_min = std::min(sub_min, res.dense_data[p * axis_size * post + a * post + q]);
                    }
                    out.dense_data.push_back(sub_min);
                }
            }
            return out;
        }

        template<NumericType U>
        Mat<T> matmul(const Mat<U>& rhs) const {
            assert(ndim() == 2 && rhs.ndim() == 2 && shape[1] == rhs.shape[0]);
            size_t m = shape[0], n = shape[1], p = rhs.shape[1];
            Mat<T> C(std::array<size_t, 2>{m, p}, T(0)); // 修复窄化和构造匹配错误

            if (is_sparse && rhs.is_sparse) {
                C.sparse_data = csr_matmul(sparse_data, rhs.sparse_data);
                C.is_sparse = true;
                C.dense_data.clear();
            } else {
                Mat<T> a = *this, b = rhs;
                a.to_dense(); b.to_dense();

                IndexIter begin(0), end(m);
                par_for_each(begin, end, [&](size_t i) {
                    for (size_t k = 0; k < n; ++k) {
                        T A_ik = a.dense_data[i * n + k];
                        if (A_ik != T(0)) {
                            for (size_t j = 0; j < p; ++j) {
                                C.dense_data[i * p + j] += A_ik * static_cast<T>(b.dense_data[k * p + j]);
                            }
                        }
                    }
                });
            }
            return C;
        }

        template<NumericType U>
        T dot(const Mat<U>& rhs) const {
            assert(ndim() == 1 && rhs.ndim() == 1 && size() == rhs.size());
            Mat<T> a = *this; a.to_dense();
            Mat<T> b = rhs; b.to_dense();
            
            if constexpr (ENABLE_PAR_EXECUTION) {
                if (a.size() >= PAR_THRESHOLD) {
                    return std::transform_reduce(std::execution::par_unseq,
                                                 a.dense_data.begin(), a.dense_data.end(),
                                                 b.dense_data.begin(), T(0),
                                                 std::plus<>(), [](T x, U y) { return x * static_cast<T>(y); });
                }
            }
            T res = 0;
            for (size_t i = 0; i < size(); ++i) res += a.dense_data[i] * static_cast<T>(b.dense_data[i]);
            return res;
        }

        Mat<Complex> fft() const {
            static_assert(std::is_arithmetic_v<T>, "Requires arithmetic type input");
            assert(ndim() == 1);
            Mat<T> a = *this; a.to_dense();
            std::vector<Complex> vec(a.dense_data.begin(), a.dense_data.end());
            _fft_1d_iter(vec);
            Mat<Complex> res(std::array<size_t, 1>{vec.size()}); // 修复窄化错误
            res.dense_data = vec;
            return res;
        }

        Mat<Complex> ifft() const {
            static_assert(std::is_arithmetic_v<T> || std::is_same_v<T, Complex>, "Requires arithmetic/complex");
            assert(ndim() == 1);
            Mat<T> a = *this; a.to_dense();
            std::vector<Complex> vec(a.dense_data.size());
            for (size_t i = 0; i < size(); ++i) vec[i] = std::conj(static_cast<Complex>(a.dense_data[i]));
            _fft_1d_iter(vec);
            Mat<Complex> res(std::array<size_t, 1>{vec.size()}); // 修复窄化错误
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = std::conj(vec[i]) / static_cast<double>(size());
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

            Mat<T> res(std::array<size_t, 2>{n, n}); // 修复窄化错误
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n; ++j) res.dense_data[i * n + j] = aug[i][n + j];
            }
            return res;
        }

        template<size_t N> static Mat zeros(const std::array<size_t, N>& shape) { return Mat(shape, T(0)); }
        template<size_t N> static Mat ones(const std::array<size_t, N>& shape) { return Mat(shape, T(1)); }

        static Mat eye(size_t n) {
            Mat<T> res(std::array<size_t, 2>{n, n}, T(0)); // 修复窄化错误
            for (size_t i = 0; i < n; ++i) res.dense_data[i * n + i] = T(1);
            return res;
        }

        static Mat arange(T start, T stop, T step = 1) {
            size_t count = std::max<size_t>(0, static_cast<size_t>((stop - start) / step));
            Mat<T> res(std::array<size_t, 1>{count}); // 修复窄化错误
            for (size_t i = 0; i < count; ++i) res.dense_data[i] = start + static_cast<T>(i) * step;
            return res;
        }

        static Mat linspace(T start, T stop, size_t num = 50) {
            Mat<T> res(std::array<size_t, 1>{num}); // 修复窄化错误
            T step = (num <= 1) ? T(0) : (stop - start) / static_cast<T>(num - 1);
            for (size_t i = 0; i < num; ++i) res.dense_data[i] = start + static_cast<T>(i) * step;
            return res;
        }

        template<NumericType U>
        static Mat concatenate(const Mat<U>& a, const Mat<U>& b, int axis = 0) {
            assert(a.ndim() == 2 && b.ndim() == 2);
            size_t m = a.shape[0], n = a.shape[1];
            Mat<T> res;
            if (axis == 0) {
                assert(n == b.shape[1]);
                res = Mat<T>(std::array<size_t, 2>{m + b.shape[0], n}); // 修复窄化错误
                for (size_t i = 0; i < m * n; ++i) res.dense_data[i] = static_cast<T>(a.dense_data[i]);
                for (size_t i = 0; i < b.size(); ++i) res.dense_data[m * n + i] = static_cast<T>(b.dense_data[i]);
            } else {
                assert(m == b.shape[0]);
                res = Mat<T>(std::array<size_t, 2>{m, n + b.shape[1]}); // 修复窄化错误
                size_t p = b.shape[1];
                for (size_t i = 0; i < m; ++i) {
                    for (size_t j = 0; j < n; ++j) res.dense_data[i * (n + p) + j] = static_cast<T>(a.dense_data[i * n + j]);
                    for (size_t j = 0; j < p; ++j) res.dense_data[i * (n + p) + n + j] = static_cast<T>(b.dense_data[i * p + j]);
                }
            }
            return res;
        }

        Mat<T> clip(T a_min, T a_max) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            par_for_each(res.dense_data.begin(), res.dense_data.end(), [a_min, a_max](T& v) { v = std::clamp(v, a_min, a_max); });
            return res;
        }

        template<class Pred>
        Mat<T> vectorize(Pred&& pred) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            par_for_each(res.dense_data.begin(), res.dense_data.end(), [&](T& val) { val = pred(val); });
            return res;
        }

        template<class Pred>
        Mat<T>& map(Pred&& pred) {
            if (is_sparse) to_dense();
            par_for_each(dense_data.begin(), dense_data.end(), [&](T& val) { val = pred(val); });
            return *this;
        }

        Mat<bool> isnan() const {
            Mat<bool> res(std::array<size_t, 1>{size()}); // 修复窄化错误
            Mat<T> a = *this; a.to_dense();
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = _isnan(a.dense_data[i]);
            return res;
        }

        Mat<bool> isinf() const {
            Mat<bool> res(std::array<size_t, 1>{size()}); // 修复窄化错误
            Mat<T> a = *this; a.to_dense();
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = _isinf(a.dense_data[i]);
            return res;
        }

        Mat<T> fillna(T val) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            par_for_each(res.dense_data.begin(), res.dense_data.end(), [&](T& v) { if (_isnan(v) || _isinf(v)) v = val; });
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

        template<size_t N> static Mat rand(const std::array<size_t, N>& shape) {
            Mat<T> res(shape);
            for (auto& v : res.dense_data) v = global_rng.rand<T>();
            return res;
        }

        template<size_t N> static Mat randn(const std::array<size_t, N>& shape) {
            Mat<T> res(shape);
            for (auto& v : res.dense_data) v = global_rng.randn<T>();
            return res;
        }

        template<size_t N, NumericType IntType>
        static Mat randint(IntType low, IntType high, const std::array<size_t, N>& shape) {
            Mat<T> res(shape);
            for (auto& v : res.dense_data) v = static_cast<T>(global_rng.randint<IntType>(low, high));
            return res;
        }

#define MAT_OP(OP, SIMD_OP) \
        template<NumericType K> friend Mat operator OP (const K& v, const Mat& mat) { \
            Mat res = mat; if (res.is_sparse) res.to_dense(); \
            simd_scalar_op_left<T, Simd>(res.dense_data, static_cast<T>(v), mat.dense_data, [](auto a, auto b) { return Simd::SIMD_OP(a, b); }); \
            return res; \
        } \
        template<NumericType K> friend Mat operator OP (const Mat& mat, const K& v) { \
            Mat res = mat; if (res.is_sparse) res.to_dense(); \
            simd_scalar_op_right<T, Simd>(res.dense_data, mat.dense_data, static_cast<T>(v), [](auto a, auto b) { return Simd::SIMD_OP(a, b); }); \
            return res; \
        } \
        friend Mat operator OP (const Mat& lhs, const Mat& rhs) { \
            assert(lhs.shape == rhs.shape); \
            Mat res = lhs; if (res.is_sparse) res.to_dense(); \
            Mat rb = rhs; rb.to_dense(); \
            simd_mat_op<T, Simd>(res.dense_data, lhs.dense_data, rb.dense_data, [](auto a, auto b) { return Simd::SIMD_OP(a, b); }); \
            return res; \
        }

#define MAT_ASSIGN_OP(OP, SIMD_OP) \
        template<NumericType K> Mat& operator OP##= (const K& v) { \
            if (is_sparse) to_dense(); \
            simd_scalar_op_right<T, Simd>(dense_data, dense_data, static_cast<T>(v), [](auto a, auto b) { return Simd::SIMD_OP(a, b); }); \
            return *this; \
        } \
        Mat& operator OP##= (const Mat& rhs) { \
            assert(shape == rhs.shape); \
            if (is_sparse) to_dense(); \
            Mat rb = rhs; rb.to_dense(); \
            simd_mat_op<T, Simd>(dense_data, dense_data, rb.dense_data, [](auto a, auto b) { return Simd::SIMD_OP(a, b); }); \
            return *this; \
        }

        MAT_OP(+, add) MAT_OP(-, sub) MAT_OP(*, mul) MAT_OP(/, div)
        MAT_ASSIGN_OP(+, add) MAT_ASSIGN_OP(-, sub) MAT_ASSIGN_OP(*, mul) MAT_ASSIGN_OP(/, div)

#undef MAT_OP
#undef MAT_ASSIGN_OP
    };
}


// ==================== 全面单元测试框架 ====================
using ndarray = np::Mat<double>;
using Complex = np::Complex;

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

    auto t = a.transpose();
    EXPECT_TRUE(t[1] == 3 && t[2] == 2);

    ndarray x = {{4, 7}, {2, 6}};
    auto inv_x = x.inv();
    auto eye_approx = x.matmul(inv_x);
    EXPECT_TRUE(std::abs(eye_approx[0] - 1.0) < 1e-5 && std::abs(eye_approx[1]) < 1e-5);
    
    ndarray large_d1 = ndarray::ones<1>({2000});
    ndarray large_d2 = ndarray::ones<1>({2000});
    EXPECT_TRUE(large_d1.dot(large_d2) == 2000.0);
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

#include <chrono>

void benchmark_performance() {
    std::cout << "\n======================================================\n";
    std::cout << "🚀 PERFORMANCE BENCHMARK: std::vector vs np::Mat 🚀\n";
    std::cout << "======================================================\n";

    using namespace std::chrono;

    // ---------------------------------------------------------
    // 测试 1: 海量元素逐项加法 (50,000,000 个元素, 约占 400MB 内存)
    // ---------------------------------------------------------
    {
        size_t N = 50'000'000;
        std::vector<double> vec_a(N, 1.0), vec_b(N, 2.0), vec_c(N, 0.0);
        np::Mat<double> mat_a(std::array<size_t, 1>{N}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 1>{N}, 2.0);

        // [传统 std::vector]
        auto start = high_resolution_clock::now();
        for (size_t i = 0; i < N; ++i) {
            vec_c[i] = vec_a[i] + vec_b[i];
        }
        auto end = high_resolution_clock::now();
        double time_naive = duration<double, std::milli>(end - start).count();

        // [我们的 np::Mat (SIMD + Par_unseq)]
        start = high_resolution_clock::now();
        auto mat_c = mat_a + mat_b;
        end = high_resolution_clock::now();
        double time_np = duration<double, std::milli>(end - start).count();

        std::cout << "[1] Element-wise Add (N = 50,000,000)\n";
        std::cout << "    - std::vector (串行)     : " << std::fixed << std::setprecision(2) << time_naive << " ms\n";
        std::cout << "    - np::Mat   (并行+SIMD)  : " << time_np << " ms\n";
        std::cout << "    🔥 Speedup (加速比)      : " << time_naive / time_np << "x\n\n";
    }

    // ---------------------------------------------------------
    // 测试 2: 大规模矩阵乘法 (1000 x 1000)
    // ---------------------------------------------------------
    {
        size_t M = 1000; 
        std::vector<double> vec_a(M * M, 1.0), vec_b(M * M, 2.0), vec_c(M * M, 0.0);
        np::Mat<double> mat_a(std::array<size_t, 2>{M, M}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 2>{M, M}, 2.0);

        // [传统 std::vector] - 为了公平，这里也使用缓存友好的 i,k,j 遍历顺序
        auto start = high_resolution_clock::now();
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < M; ++k) {
                double A_ik = vec_a[i * M + k];
                for (size_t j = 0; j < M; ++j) {
                    vec_c[i * M + j] += A_ik * vec_b[k * M + j];
                }
            }
        }
        auto end = high_resolution_clock::now();
        double time_naive = duration<double, std::milli>(end - start).count();

        // [我们的 np::Mat (Par_unseq 多核并发行处理)]
        start = high_resolution_clock::now();
        auto mat_c = mat_a.matmul(mat_b);
        end = high_resolution_clock::now();
        double time_np = duration<double, std::milli>(end - start).count();

        std::cout << "[2] Matrix Multiplication (1000 x 1000)\n";
        std::cout << "    - std::vector (单核串行) : " << time_naive << " ms\n";
        std::cout << "    - np::Mat   (多核并行)   : " << time_np << " ms\n";
        std::cout << "    🔥 Speedup (加速比)      : " << time_naive / time_np << "x\n\n";
    }

    // ---------------------------------------------------------
    // 测试 3: 海量元素内积/规约 (50,000,000 元素)
    // ---------------------------------------------------------
    {
        size_t N = 50'000'000;
        std::vector<double> vec_a(N, 1.0), vec_b(N, 2.0);
        np::Mat<double> mat_a(std::array<size_t, 1>{N}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 1>{N}, 2.0);

        // [传统 std::vector] 
        auto start = high_resolution_clock::now();
        double res_naive = 0;
        for (size_t i = 0; i < N; ++i) {
            res_naive += vec_a[i] * vec_b[i];
        }
        auto end = high_resolution_clock::now();
        double time_naive = duration<double, std::milli>(end - start).count();

        // [我们的 np::Mat (执行策略 transform_reduce)]
        start = high_resolution_clock::now();
        double res_np = mat_a.dot(mat_b);
        end = high_resolution_clock::now();
        double time_np = duration<double, std::milli>(end - start).count();

        // 避免编译器优化掉结果
        if(res_naive != res_np) std::cerr << "Warning: Results mismatch!\n";

        std::cout << "[3] Dot Product / Reduction (N = 50,000,000)\n";
        std::cout << "    - std::vector (单核累加) : " << time_naive << " ms\n";
        std::cout << "    - np::Mat   (多核规约)   : " << time_np << " ms\n";
        std::cout << "    🔥 Speedup (加速比)      : " << time_naive / time_np << "x\n\n";
    }
}

int main() {
    std::cout << "===== C++ 20 Scientific Library Suite (With <execution> Par-Accel) =====" << std::endl;
    RUN_TEST(test_init);
    RUN_TEST(test_math_simd_par);
    RUN_TEST(test_stats);
    RUN_TEST(test_matrix);
    RUN_TEST(test_sparse);
    RUN_TEST(test_utils);
    RUN_TEST(test_nan_inf);
    RUN_TEST(test_random_fft);
    std::cout << "\n===== Test Summary =====" << std::endl;
    std::cout << "Total Assertions: " << total << " | Passed: " << passed << std::endl;
    std::cout << "Pass Rate: " << (passed == total ? "100%" : std::to_string((double)passed / total * 100) + "%") << std::endl;
    if (passed == total) std::cout << "🎉 ALL TESTS PASSED SUCCESSFULLY!" << std::endl;
    else std::cout << "❌ SOME TESTS FAILED!" << std::endl;

    std::cout << "===== C++ 20 Scientific Library Suite (With <execution> Par-Accel) =====" << std::endl;
    // ... 前面的测试
    
    // 👇 新增调用
    benchmark_performance(); 

    return passed == total ? 0 : 1;
}