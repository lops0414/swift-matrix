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
#include <execution> 
#include <chrono>

namespace np {

    // ==================== 1. 编译期核心配置 ====================
    constexpr bool ENABLE_PAR_EXECUTION = true; 
    constexpr size_t PAR_THRESHOLD = 10000; // 降低多线程调度开销的阈值
    
    static constexpr double SPARSE_THRESHOLD = 1e-9;
    static constexpr double OVERFLOW_THRESHOLD = 1e15;

    enum class PrecisionMode { FLOAT, DOUBLE, LONG_DOUBLE };

    using Complex = std::complex<double>;
    
    template<typename T>
    concept NumericType = std::is_arithmetic_v<T> || std::is_same_v<T, Complex>;

    template<NumericType T> bool _isnan(T val) { return std::is_floating_point_v<T> ? std::isnan(static_cast<double>(val)) : false; }
    template<NumericType T> bool _isinf(T val) { return std::is_floating_point_v<T> ? std::isinf(static_cast<double>(val)) : false; }
    template<NumericType T> bool is_overflow(T val) {
        if constexpr (std::is_same_v<T, Complex>) return std::abs(val) > OVERFLOW_THRESHOLD;
        else if constexpr (std::is_unsigned_v<T>) return val > static_cast<T>(OVERFLOW_THRESHOLD);
        else return std::abs(static_cast<double>(val)) > OVERFLOW_THRESHOLD;
    }

    struct RNG {
        std::mt19937 gen{std::random_device{}()};
        template<NumericType T> T rand() { return std::uniform_real_distribution<T>(0, 1)(gen); }
        template<NumericType T> T randn() { return std::normal_distribution<T>(0, 1)(gen); }
        template<NumericType T> T randint(T min, T max) { return std::uniform_int_distribution<T>(min, max - 1)(gen); }
    };
    static RNG global_rng;

    // ==================== 2. CSR 稀疏矩阵 ====================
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
        
        std::vector<size_t> indices(A.rows);
        std::iota(indices.begin(), indices.end(), 0);

        auto compute_row = [&](size_t i) {
            std::vector<std::pair<size_t, T>> row_temp;
            for (size_t a_k = A.row_ptr[i]; a_k < A.row_ptr[i + 1]; ++a_k) {
                T a_val = A.values[a_k];
                size_t a_col = A.col_idx[a_k];
                for (size_t b_k = B.row_ptr[a_col]; b_k < B.row_ptr[a_col + 1]; ++b_k) {
                    T prod = a_val * B.values[b_k];
                    auto it = std::find_if(row_temp.begin(), row_temp.end(), [&](const auto& p){ return p.first == B.col_idx[b_k];});
                    if (it != row_temp.end()) it->second += prod;
                    else row_temp.emplace_back(B.col_idx[b_k], prod);
                }
            }
            std::sort(row_temp.begin(), row_temp.end(), [](auto& a, auto& b) { return a.first < b.first; });
            local_rows[i] = std::move(row_temp);
        };

        if constexpr (ENABLE_PAR_EXECUTION) std::for_each(std::execution::par_unseq, indices.begin(), indices.end(), compute_row);
        else std::for_each(indices.begin(), indices.end(), compute_row);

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

    // ==================== 3. 核心：Mat 矩阵类 ====================
    template<NumericType T>
    class Mat {
    public:
        using dtype = T;
        std::vector<T> dense_data;
        std::vector<size_t> shape;
        bool is_sparse = false;
        CSRMatrix<T> sparse_data;
        PrecisionMode precision_mode = PrecisionMode::DOUBLE;

        Mat() = default;

        // 支持 std::array 构造
        template<size_t N>
        Mat(const std::array<size_t, N>& s, T val = T(0), PrecisionMode mode = PrecisionMode::DOUBLE) {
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

        typename std::vector<T>::reference operator[](size_t idx) {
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

        // --- 取消所有隐式深拷贝的辅助函数 ---
        const std::vector<T>* get_data_ptr(std::vector<T>& temp) const {
            if (!is_sparse) return &dense_data;
            temp = sparse_data.to_dense();
            return &temp;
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
                res = Mat<T>(std::array<size_t, 2>{n, m}); 
                for (size_t i = 0; i < m; ++i) {
                    for (size_t j = 0; j < n; ++j) res.dense_data[j * m + i] = dense_data[i * n + j];
                }
            }
            return res;
        }

        template<size_t N> Mat<T> reshape(const std::array<size_t, N>& new_shape) const {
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

        T sum() const {
            if (is_sparse) return std::accumulate(sparse_data.values.begin(), sparse_data.values.end(), T(0));
            if constexpr (ENABLE_PAR_EXECUTION) {
                if (size() >= PAR_THRESHOLD) 
                    return std::reduce(std::execution::par_unseq, dense_data.begin(), dense_data.end(), T(0));
            }
            return std::accumulate(dense_data.begin(), dense_data.end(), T(0));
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
                    if constexpr (ENABLE_PAR_EXECUTION) {
                        out.dense_data.push_back(std::reduce(std::execution::par_unseq, slice.begin(), slice.end(), T(0)));
                    } else {
                        out.dense_data.push_back(std::accumulate(slice.begin(), slice.end(), T(0)));
                    }
                }
            }
            return out;
        }

        T mean() const { return sum() / static_cast<T>(size()); }

        T max() const {
            if (is_sparse) return *std::max_element(sparse_data.values.begin(), sparse_data.values.end());
            if constexpr (ENABLE_PAR_EXECUTION) {
                if (size() >= PAR_THRESHOLD)
                    return std::reduce(std::execution::par_unseq, dense_data.begin(), dense_data.end(), 
                                       std::numeric_limits<T>::lowest(), [](T a, T b){ return std::max(a, b); });
            }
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
            if (is_sparse) return *std::min_element(sparse_data.values.begin(), sparse_data.values.end());
            if constexpr (ENABLE_PAR_EXECUTION) {
                if (size() >= PAR_THRESHOLD)
                    return std::reduce(std::execution::par_unseq, dense_data.begin(), dense_data.end(), 
                                       std::numeric_limits<T>::max(), [](T a, T b){ return std::min(a, b); });
            }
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

        // ================= 极速并行矩阵乘法 =================
        template<NumericType U>
        Mat<T> matmul(const Mat<U>& rhs) const {
            assert(ndim() == 2 && rhs.ndim() == 2 && shape[1] == rhs.shape[0]);
            size_t m = shape[0], n = shape[1], p = rhs.shape[1];

            if (is_sparse && rhs.is_sparse) {
                Mat<T> C; C.shape = {m, p};
                C.sparse_data = csr_matmul(sparse_data, rhs.sparse_data);
                C.is_sparse = true;
                return C;
            }

            std::vector<T> temp_a; const auto* vec_a = get_data_ptr(temp_a);
            std::vector<U> temp_b; const auto* vec_b = rhs.get_data_ptr(temp_b);

            Mat<T> C(std::array<size_t, 2>{m, p}, T(0)); 
            const T* A_ptr = vec_a->data();
            const U* B_ptr = vec_b->data();
            T* C_ptr = C.dense_data.data();

            std::vector<size_t> rows(m);
            std::iota(rows.begin(), rows.end(), 0);

            auto compute_row = [&](size_t i) {
                size_t i_n = i * n;
                size_t i_p = i * p;
                for (size_t k = 0; k < n; ++k) {
                    T a_ik = A_ptr[i_n + k];
                    size_t k_p = k * p;
                    for (size_t j = 0; j < p; ++j) {
                        C_ptr[i_p + j] += a_ik * static_cast<T>(B_ptr[k_p + j]);
                    }
                }
            };

            if constexpr (ENABLE_PAR_EXECUTION) {
                if (m >= 4) std::for_each(std::execution::par_unseq, rows.begin(), rows.end(), compute_row);
                else std::for_each(rows.begin(), rows.end(), compute_row);
            } else {
                std::for_each(rows.begin(), rows.end(), compute_row);
            }
            return C;
        }

        // ================= 极速并行内积 =================
        template<NumericType U>
        T dot(const Mat<U>& rhs) const {
            assert(ndim() == 1 && rhs.ndim() == 1 && size() == rhs.size());
            
            std::vector<T> temp_a; const auto* vec_a = get_data_ptr(temp_a);
            std::vector<U> temp_b; const auto* vec_b = rhs.get_data_ptr(temp_b);

            if constexpr (ENABLE_PAR_EXECUTION) {
                if (size() >= PAR_THRESHOLD) {
                    return std::transform_reduce(std::execution::par_unseq,
                                                 vec_a->begin(), vec_a->end(), vec_b->begin(), T(0),
                                                 std::plus<>(), [](T x, U y) { return x * static_cast<T>(y); });
                }
            }
            return std::inner_product(vec_a->begin(), vec_a->end(), vec_b->begin(), T(0));
        }

        // ================= 基础代数操作宏 (绝不深拷贝) =================
#define MAT_OP(OP, FUNC_OBJ) \
        friend Mat operator OP (const Mat& lhs, const Mat& rhs) { \
            assert(lhs.shape == rhs.shape); \
            Mat res(lhs.shape); \
            std::vector<T> temp_l; const auto* vec_l = lhs.get_data_ptr(temp_l); \
            std::vector<T> temp_r; const auto* vec_r = rhs.get_data_ptr(temp_r); \
            if constexpr (ENABLE_PAR_EXECUTION) { \
                if (lhs.size() >= PAR_THRESHOLD) { \
                    std::transform(std::execution::par_unseq, vec_l->begin(), vec_l->end(), vec_r->begin(), res.dense_data.begin(), std::FUNC_OBJ<T>()); \
                    return res; \
                } \
            } \
            std::transform(vec_l->begin(), vec_l->end(), vec_r->begin(), res.dense_data.begin(), std::FUNC_OBJ<T>()); \
            return res; \
        } \
        template<NumericType K> friend Mat operator OP (const Mat& lhs, const K& v) { \
            Mat res(lhs.shape); \
            std::vector<T> temp; const auto* vec = lhs.get_data_ptr(temp); \
            T scalar = static_cast<T>(v); \
            auto op = [scalar](T x){ return std::FUNC_OBJ<T>()(x, scalar); }; \
            if constexpr (ENABLE_PAR_EXECUTION) { \
                if (lhs.size() >= PAR_THRESHOLD) { \
                    std::transform(std::execution::par_unseq, vec->begin(), vec->end(), res.dense_data.begin(), op); return res; \
                } \
            } \
            std::transform(vec->begin(), vec->end(), res.dense_data.begin(), op); \
            return res; \
        }

        MAT_OP(+, plus) MAT_OP(-, minus) MAT_OP(*, multiplies) MAT_OP(/, divides)

#define MAT_ASSIGN_OP(OP, FUNC_OBJ) \
        template<NumericType K> Mat& operator OP##= (const K& v) { \
            if (is_sparse) to_dense(); \
            T scalar = static_cast<T>(v); \
            auto op = [scalar](T x){ return std::FUNC_OBJ<T>()(x, scalar); }; \
            if constexpr (ENABLE_PAR_EXECUTION) { \
                if (size() >= PAR_THRESHOLD) std::transform(std::execution::par_unseq, dense_data.begin(), dense_data.end(), dense_data.begin(), op); \
                else std::transform(dense_data.begin(), dense_data.end(), dense_data.begin(), op); \
            } else std::transform(dense_data.begin(), dense_data.end(), dense_data.begin(), op); \
            return *this; \
        } \
        Mat& operator OP##= (const Mat& rhs) { \
            assert(shape == rhs.shape); \
            if (is_sparse) to_dense(); \
            std::vector<T> temp; const auto* vec_r = rhs.get_data_ptr(temp); \
            if constexpr (ENABLE_PAR_EXECUTION) { \
                if (size() >= PAR_THRESHOLD) std::transform(std::execution::par_unseq, dense_data.begin(), dense_data.end(), vec_r->begin(), dense_data.begin(), std::FUNC_OBJ<T>()); \
                else std::transform(dense_data.begin(), dense_data.end(), vec_r->begin(), dense_data.begin(), std::FUNC_OBJ<T>()); \
            } else std::transform(dense_data.begin(), dense_data.end(), vec_r->begin(), dense_data.begin(), std::FUNC_OBJ<T>()); \
            return *this; \
        }

        MAT_ASSIGN_OP(+, plus) MAT_ASSIGN_OP(-, minus) MAT_ASSIGN_OP(*, multiplies) MAT_ASSIGN_OP(/, divides)

#undef MAT_OP
#undef MAT_ASSIGN_OP

        // 其他辅助函数
        Mat<Complex> fft() const {
            std::vector<T> temp; const auto* vec = get_data_ptr(temp);
            std::vector<Complex> comp_vec(vec->begin(), vec->end());
            auto _fft_1d_iter = [](std::vector<Complex>& x) {
                size_t n = x.size();
                for (size_t i = 1, j = 0; i < n; ++i) {
                    size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
                    if (i < j) std::swap(x[i], x[j]);
                }
                for (size_t len = 2; len <= n; len <<= 1) {
                    double ang = 2 * M_PI / len; Complex wlen(cos(ang), sin(ang));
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
            Mat<Complex> res(std::array<size_t, 1>{comp_vec.size()}); 
            res.dense_data = comp_vec;
            return res;
        }

        Mat<Complex> ifft() const { 
            Mat<T> a = *this; a.to_dense();
            std::vector<Complex> vec(a.dense_data.size());
            for (size_t i = 0; i < size(); ++i) vec[i] = std::conj(static_cast<Complex>(a.dense_data[i]));
            
            size_t n = vec.size();
            for (size_t i = 1, j = 0; i < n; ++i) {
                size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
                if (i < j) std::swap(vec[i], vec[j]);
            }
            for (size_t len = 2; len <= n; len <<= 1) {
                double ang = 2 * M_PI / len; Complex wlen(cos(ang), sin(ang));
                for (size_t i = 0; i < n; i += len) {
                    Complex w(1);
                    for (size_t j = 0; j < len / 2; ++j) {
                        Complex u = vec[i + j], v = vec[i + j + len / 2] * w;
                        vec[i + j] = u + v; vec[i + j + len / 2] = u - v; w *= wlen;
                    }
                }
            }
            
            Mat<Complex> res(std::array<size_t, 1>{vec.size()}); 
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

            Mat<T> res(std::array<size_t, 2>{n, n});
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n; ++j) res.dense_data[i * n + j] = aug[i][n + j];
            }
            return res;
        }
        
        template<size_t N> static Mat zeros(const std::array<size_t, N>& shape) { return Mat(shape, T(0)); }
        template<size_t N> static Mat ones(const std::array<size_t, N>& shape) { return Mat(shape, T(1)); }
        
        static Mat eye(size_t n) {
            Mat<T> res(std::array<size_t, 2>{n, n}, T(0));
            for (size_t i = 0; i < n; ++i) {
                res.dense_data[i * n + i] = T(1); 
            }
            return res;
        }
        
        static Mat arange(T start, T stop, T step = 1) {
            size_t count = std::max<size_t>(0, static_cast<size_t>((stop - start) / step));
            Mat<T> res(std::array<size_t, 1>{count});
            for (size_t i = 0; i < count; ++i) {
                res.dense_data[i] = start + static_cast<T>(i) * step; 
            }
            return res;
        }
        
        static Mat linspace(T start, T stop, size_t num = 50) {
            Mat<T> res(std::array<size_t, 1>{num});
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

        template<class Pred> Mat<T>& map(Pred&& pred) {
            if (is_sparse) to_dense();
            if constexpr (ENABLE_PAR_EXECUTION) {
                if (size() >= PAR_THRESHOLD) {
                    std::for_each(std::execution::par_unseq, dense_data.begin(), dense_data.end(), [&](T& val) { val = pred(val); });
                } else {
                    std::for_each(dense_data.begin(), dense_data.end(), [&](T& val) { val = pred(val); });
                }
            } else {
                std::for_each(dense_data.begin(), dense_data.end(), [&](T& val) { val = pred(val); });
            }
            return *this;
        }

        Mat<T> clip(T a_min, T a_max) const {
            Mat<T> res = *this;
            if (res.is_sparse) res.to_dense();
            if constexpr (ENABLE_PAR_EXECUTION) {
                std::for_each(std::execution::par_unseq, res.dense_data.begin(), res.dense_data.end(), [a_min, a_max](T& v) { v = std::clamp(v, a_min, a_max); });
            } else {
                std::for_each(res.dense_data.begin(), res.dense_data.end(), [a_min, a_max](T& v) { v = std::clamp(v, a_min, a_max); });
            }
            return res;
        }

        Mat<bool> isnan() const {
            Mat<bool> res(std::array<size_t, 1>{size()}); 
            Mat<T> a = *this; a.to_dense();
            for (size_t i = 0; i < size(); ++i) res.dense_data[i] = _isnan(a.dense_data[i]);
            return res;
        }

        Mat<bool> isinf() const {
            Mat<bool> res(std::array<size_t, 1>{size()}); 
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

        template<size_t N> static Mat rand(const std::array<size_t, N>& shape) {
            Mat<T> res(shape); for (auto& v : res.dense_data) v = global_rng.rand<T>(); return res;
        }
        template<size_t N> static Mat randn(const std::array<size_t, N>& shape) {
            Mat<T> res(shape); for (auto& v : res.dense_data) v = global_rng.randn<T>(); return res;
        }
        template<size_t N, NumericType IntType> static Mat randint(IntType low, IntType high, const std::array<size_t, N>& shape) {
            Mat<T> res(shape); for (auto& v : res.dense_data) v = static_cast<T>(global_rng.randint<IntType>(low, high)); return res;
        }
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

// ==================== 性能 Benchmark ====================
void benchmark_performance() {
    std::cout << "\n======================================================\n";
    std::cout << "🚀 PERFORMANCE BENCHMARK: std::vector vs np::Mat 🚀\n";
    std::cout << "======================================================\n";
    using namespace std::chrono;

    // [测试 1: 50,000,000 元素逐项加法]
    {
        size_t N = 50'000'000;
        std::vector<double> vec_a(N, 1.0), vec_b(N, 2.0), vec_c(N, 0.0);
        np::Mat<double> mat_a(std::array<size_t, 1>{N}, 1.0);
        np::Mat<double> mat_b(std::array<size_t, 1>{N}, 2.0);

        auto start = high_resolution_clock::now();
        for (size_t i = 0; i < N; ++i) vec_c[i] = vec_a[i] + vec_b[i];
        double time_naive = duration<double, std::milli>(high_resolution_clock::now() - start).count();

        start = high_resolution_clock::now();
        auto mat_c = mat_a + mat_b; // 零拷贝极速版！
        double time_np = duration<double, std::milli>(high_resolution_clock::now() - start).count();

        std::cout << "[1] Element-wise Add (N = 50,000,000)\n";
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

        auto start = high_resolution_clock::now();
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < M; ++k) {
                double A_ik = vec_a[i * M + k];
                for (size_t j = 0; j < M; ++j) vec_c[i * M + j] += A_ik * vec_b[k * M + j];
            }
        }
        double time_naive = duration<double, std::milli>(high_resolution_clock::now() - start).count();

        start = high_resolution_clock::now();
        auto mat_c = mat_a.matmul(mat_b);
        double time_np = duration<double, std::milli>(high_resolution_clock::now() - start).count();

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

        auto start = high_resolution_clock::now();
        double res_naive = 0;
        for (size_t i = 0; i < N; ++i) res_naive += vec_a[i] * vec_b[i];
        double time_naive = duration<double, std::milli>(high_resolution_clock::now() - start).count();

        start = high_resolution_clock::now();
        double res_np = mat_a.dot(mat_b);
        double time_np = duration<double, std::milli>(high_resolution_clock::now() - start).count();
        if(res_naive != res_np) std::cerr << "Warn!\n";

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

    benchmark_performance();

    return passed == total ? 0 : 1;
}