#pragma once
#ifndef LIBCMAES_TYPES_HPP
#define LIBCMAES_TYPES_HPP

// 合并自 opti_err.hpp / eo_matrix.hpp / candidate.hpp / noboundstrategy.hpp /
// pwq_bound_strategy.hpp / scaling.hpp / genopheno.hpp
// 基于 np::Mat<double> 的 1:1 libcmaes 核心类型、边界、缩放与表型变换层。

#include <np/core/matrix.hpp>
#include <np/core/linalg.hpp>

export enum {
    OPTI_SUCCESS = 0,
    OPTI_STOP,
    OPTI_ALREADY_MINIMIZED,
    OPTI_ERR_UNKNOWN = -1024,
    OPTI_ERR_OUTOFMEMORY = -1025,
    OPTI_ERR_INVALID_N = -1026,
    OPTI_ERR_TERMINATION = -1
};

namespace libcmaes {

export using dVec = np::Mat<double>;
export using dMat = np::Mat<double>;
export using eoMatrix = np::Mat<double>;

export inline dMat empty_mat() { return dMat(); }

export inline int rows(const dMat& value) {
    return static_cast<int>(value.shape.empty() ? 0 : value.shape[0]);
}
export inline int cols(const dMat& value) {
    if (value.shape.empty()) return 0;
    return value.ndim() < 2 ? 1 : static_cast<int>(value.shape[1]);
}
export inline int size(const dMat& value) { return static_cast<int>(value.size()); }

export inline double& mat_at(dMat& value, int row, int col) {
    return value.dense_data[static_cast<std::size_t>(row) * value.shape[1] + static_cast<std::size_t>(col)];
}
export inline double mat_at(const dMat& value, int row, int col) {
    return value.dense_data[static_cast<std::size_t>(row) * value.shape[1] + static_cast<std::size_t>(col)];
}

export inline dVec zero_vec(int n) { return np::zero_vec(static_cast<std::size_t>(n)); }
export inline dVec constant_vec(int n, double value) { return np::constant_vec(static_cast<std::size_t>(n), value); }
export inline dMat zero_mat(int r, int c) { return np::zero_mat(static_cast<std::size_t>(r), static_cast<std::size_t>(c)); }
export inline dMat constant_mat(int r, int c, double value) {
    return np::constant_mat(static_cast<std::size_t>(r), static_cast<std::size_t>(c), value);
}
export inline dMat identity_mat(int n) { return np::identity(static_cast<std::size_t>(n)); }

inline dVec cwise_min(const dVec& lhs, const dVec& rhs) {
    dVec result = lhs;
    for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] = std::min(lhs.dense_data[i], rhs.dense_data[i]);
    return result;
}
inline dVec cwise_max(const dVec& lhs, const dVec& rhs) {
    dVec result = lhs;
    for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] = std::max(lhs.dense_data[i], rhs.dense_data[i]);
    return result;
}
inline dVec cwise_min(const dVec& value, double bound) {
    dVec result = value;
    for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] = std::min(result.dense_data[i], bound);
    return result;
}
inline dVec cwise_max(const dVec& value, double bound) {
    dVec result = value;
    for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] = std::max(result.dense_data[i], bound);
    return result;
}
inline dVec& add_inplace(dVec& target, const dVec& value) { target += value; return target; }
inline dVec& sub_inplace(dVec& target, const dVec& value) { target -= value; return target; }
inline dVec& scale_inplace(dVec& target, double factor) { target *= factor; return target; }
inline double sum_coeff(const dVec& value) {
    return std::accumulate(value.dense_data.begin(), value.dense_data.end(), 0.0);
}

inline dVec filter_vector_dimensions(const dVec& source, const std::vector<int>& indices) {
    const int n = rows(source);
    std::set<int> removed;
    for (int idx : indices) {
        if (idx >= 0 && idx < n) removed.insert(idx);
    }
    const int out_n = std::max(0, n - static_cast<int>(removed.size()));
    dVec result = zero_vec(out_n);
    int cursor = 0;
    for (int i = 0; i < n; ++i) {
        if (removed.count(i) == 0) result.dense_data[static_cast<std::size_t>(cursor++)] = source.dense_data[static_cast<std::size_t>(i)];
    }
    return result;
}

// ---------- Candidate / RankedCandidate ----------

export class Candidate {
public:
    Candidate() = default;
    Candidate(const double& fvalue, const dVec& x) : _fvalue(fvalue), _x(x) {}
    ~Candidate() = default;

    void set_fvalue(const double& fvalue) { _fvalue = fvalue; }
    double get_fvalue() const { return _fvalue; }

    void set_x(const dVec& x) { _x = x; }
    dVec get_x_dvec() const { return _x; }
    dVec& get_x_dvec_ref() { return _x; }
    const dVec& get_x_dvec_cref() const { return _x; }
    const double* get_x_ptr() const { return _x.dense_data.data(); }
    std::vector<double> get_x() const { return std::vector<double>(_x.dense_data.begin(), _x.dense_data.end()); }
    unsigned int get_x_size() const { return static_cast<unsigned int>(_x.size()); }

    template <class TGenoPheno>
    dVec get_x_pheno_dvec(const TGenoPheno& gp) const { return gp.pheno(_x); }

    void set_id(const int& id) { _id = id; }
    int get_id() const { return _id; }
    void set_rank(const int& rank) { _rank = rank; }
    int get_rank() const { return _rank; }

protected:
    double _fvalue = std::numeric_limits<double>::quiet_NaN();
    dVec _x;
    int _id = -1;
    int _rank = -1;
};

export class RankedCandidate : public Candidate {
public:
    RankedCandidate(const double& fvalue_mut, const Candidate& candidate, const int& index)
        : Candidate(candidate.get_fvalue(), dVec()), _idx(index), _fvalue_mut(fvalue_mut) {}
    ~RankedCandidate() = default;

    int _idx = -1;
    double _fvalue_mut = 0.0;
    int _r1 = 0;
    int _r2 = 0;
    double _delta = 0.0;
};

// ---------- Bound Strategies ----------

export class NoBoundStrategy {
public:
    NoBoundStrategy(const double* = nullptr, const double* = nullptr, const int = 0) {}
    NoBoundStrategy(const double*, const double*, const double*, const double*, const int = 0) {}
    ~NoBoundStrategy() = default;

    void to_f_representation(const dVec& x, dVec& y) const { y = x; }
    void to_internal_representation(dVec& x, const dVec& y) const { x = y; }
    void shift_into_feasible(const dVec& x, dVec& x_s) const { x_s = x; }
    void remove_dimensions(const std::vector<int>&) {}
    bool is_id() const { return _id; }

    double getLBound(const int&) const { return -std::numeric_limits<double>::max(); }
    double getUBound(const int&) const { return std::numeric_limits<double>::max(); }
    double getPhenoLBound(const int&) const { return -std::numeric_limits<double>::max(); }
    double getPhenoUBound(const int&) const { return std::numeric_limits<double>::max(); }

private:
    bool _id = true;
};

// 二次罚函数边界变换（Hansen boundary_transformation.c）
export class pwqBoundStrategy {
public:
    pwqBoundStrategy() = default;

    pwqBoundStrategy(const double* lbounds, const double* ubounds, const int& dim)
        : _lbounds(zero_vec(dim)), _ubounds(zero_vec(dim)) {
        for (int i = 0; i < dim; ++i) {
            _lbounds.dense_data[static_cast<std::size_t>(i)] = lbounds[i];
            _ubounds.dense_data[static_cast<std::size_t>(i)] = ubounds[i];
        }
        _phenolbounds = _lbounds;
        _phenoubounds = _ubounds;
        initialize_geometry();
    }

    pwqBoundStrategy(const double* lbounds, const double* ubounds,
        const double* plbounds, const double* pubounds, const int& dim)
        : _lbounds(zero_vec(dim)), _ubounds(zero_vec(dim)),
        _phenolbounds(zero_vec(dim)), _phenoubounds(zero_vec(dim)) {
        for (int i = 0; i < dim; ++i) {
            _lbounds.dense_data[static_cast<std::size_t>(i)] = lbounds[i];
            _ubounds.dense_data[static_cast<std::size_t>(i)] = ubounds[i];
            _phenolbounds.dense_data[static_cast<std::size_t>(i)] = plbounds[i];
            _phenoubounds.dense_data[static_cast<std::size_t>(i)] = pubounds[i];
        }
        initialize_geometry();
    }

    ~pwqBoundStrategy() = default;

    void to_f_representation(const dVec& x, dVec& y) const {
        shift_into_feasible(x, y);
        for (int i = 0; i < rows(x); ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const double al = _al.dense_data[idx];
            const double au = _au.dense_data[idx];
            if (al > 0.0 && y.dense_data[idx] < _lbounds.dense_data[idx] + al) {
                const double delta = y.dense_data[idx] - (_lbounds.dense_data[idx] - al);
                y.dense_data[idx] = _lbounds.dense_data[idx] + delta * delta / 4.0 / al;
            }
            else if (au > 0.0 && y.dense_data[idx] > _ubounds.dense_data[idx] - au) {
                const double delta = y.dense_data[idx] - (_ubounds.dense_data[idx] + au);
                y.dense_data[idx] = _ubounds.dense_data[idx] - delta * delta / 4.0 / au;
            }
        }
    }

    void shift_into_feasible(const dVec& x, dVec& x_s) const {
        x_s = x;
        for (int i = 0; i < rows(x); ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const double low = _xlow.dense_data[idx];
            const double up = _xup.dense_data[idx];
            const double r = _r.dense_data[idx];
            if (r <= 0.0) {
                x_s.dense_data[idx] = _lbounds.dense_data[idx];
                continue;
            }
            if (x_s.dense_data[idx] < low) {
                x_s.dense_data[idx] += r * (1.0 + static_cast<int>((low - x_s.dense_data[idx]) / r));
            }
            if (x_s.dense_data[idx] > up) {
                x_s.dense_data[idx] -= r * (1.0 + static_cast<int>((x_s.dense_data[idx] - up) / r));
            }
            if (x_s.dense_data[idx] < _lbounds.dense_data[idx] - _al.dense_data[idx]) {
                x_s.dense_data[idx] += 2.0 * (_lbounds.dense_data[idx] - _al.dense_data[idx] - x_s.dense_data[idx]);
            }
            if (x_s.dense_data[idx] > _ubounds.dense_data[idx] + _au.dense_data[idx]) {
                x_s.dense_data[idx] -= 2.0 * (x_s.dense_data[idx] - _ubounds.dense_data[idx] - _au.dense_data[idx]);
            }
        }
    }

    void to_internal_representation(dVec& x, const dVec& y) const {
        x = y;
        for (int i = 0; i < rows(y); ++i) {
            const auto idx = static_cast<std::size_t>(i);
            if (x.dense_data[idx] < _lbounds.dense_data[idx] + _al.dense_data[idx]) {
                x.dense_data[idx] = (_lbounds.dense_data[idx] - _al.dense_data[idx]) +
                    2.0 * std::sqrt(_al.dense_data[idx] * std::abs(_lbounds.dense_data[idx] - x.dense_data[idx]));
            }
            else if (x.dense_data[idx] > _ubounds.dense_data[idx] - _au.dense_data[idx]) {
                x.dense_data[idx] = (_ubounds.dense_data[idx] + _au.dense_data[idx]) -
                    2.0 * std::sqrt(_au.dense_data[idx] * std::abs(x.dense_data[idx] - _ubounds.dense_data[idx]));
            }
        }
    }

    double getLBound(const int& k) const { return _lbounds.dense_data[static_cast<std::size_t>(k)]; }
    double getUBound(const int& k) const { return _ubounds.dense_data[static_cast<std::size_t>(k)]; }
    double getPhenoLBound(const int& k) const { return _phenolbounds.dense_data[static_cast<std::size_t>(k)]; }
    double getPhenoUBound(const int& k) const { return _phenoubounds.dense_data[static_cast<std::size_t>(k)]; }
    double getAL(const int& k) const { return _al.dense_data[static_cast<std::size_t>(k)]; }
    double getAU(const int& k) const { return _au.dense_data[static_cast<std::size_t>(k)]; }

    void remove_dimensions(const std::vector<int>& indices) {
        _lbounds = filter_vector_dimensions(_lbounds, indices);
        _ubounds = filter_vector_dimensions(_ubounds, indices);
        _al = filter_vector_dimensions(_al, indices);
        _au = filter_vector_dimensions(_au, indices);
        _xlow = filter_vector_dimensions(_xlow, indices);
        _xup = filter_vector_dimensions(_xup, indices);
        _r = filter_vector_dimensions(_r, indices);
        _phenolbounds = filter_vector_dimensions(_phenolbounds, indices);
        _phenoubounds = filter_vector_dimensions(_phenoubounds, indices);
    }

    bool is_id() const { return _id; }

private:
    void initialize_geometry() {
        const int dim = rows(_lbounds);
        _al = zero_vec(dim);
        _au = zero_vec(dim);
        _xlow = zero_vec(dim);
        _xup = zero_vec(dim);
        _r = zero_vec(dim);
        for (int i = 0; i < dim; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            const double diff = _ubounds.dense_data[idx] - _lbounds.dense_data[idx];
            const double half = 0.5 * diff;
            const double al = std::min(half, (1.0 / 20.0) * (1.0 + std::abs(_lbounds.dense_data[idx])));
            const double au = std::min(half, (1.0 / 20.0) * (1.0 + std::abs(_ubounds.dense_data[idx])));
            _al.dense_data[idx] = al;
            _au.dense_data[idx] = au;
            _xlow.dense_data[idx] = _lbounds.dense_data[idx] - 2.0 * al - half;
            _xup.dense_data[idx] = _ubounds.dense_data[idx] + 2.0 * au + half;
            _r.dense_data[idx] = 2.0 * (diff + al + au);
        }
    }

    dVec _lbounds, _ubounds, _al, _au, _xlow, _xup, _r, _phenolbounds, _phenoubounds;
    bool _id = false;
};

// ---------- Scaling Strategies ----------

export class NoScalingStrategy {
public:
    NoScalingStrategy() = default;
    NoScalingStrategy(const double*, const double*, const int&) {}
    ~NoScalingStrategy() = default;

    void scale_to_internal(dVec& x, const dVec& y) const { x = y; }
    void scale_to_f(const dVec& x, dVec& y) const { y = x; }
    void remove_dimensions(const std::vector<int>&) {}
    bool is_id() const { return _id; }

private:
    bool _id = true;

public:
    double _intmin = -std::numeric_limits<double>::max();
    double _intmax = std::numeric_limits<double>::max();
};

export class linScalingStrategy {
public:
    linScalingStrategy() : _scaling(constant_vec(1, 1.0)), _shift(zero_vec(1)), _id(true) {}
    linScalingStrategy(const double* lbounds, const double* ubounds, const int& dim) : _id(false) {
        compute_scaling(lbounds, ubounds, dim);
    }
    linScalingStrategy(const dVec& scaling, const dVec& shift)
        : _scaling(scaling), _shift(shift), _id(false) {}
    ~linScalingStrategy() = default;

    void compute_scaling(const double* lbounds, const double* ubounds, const int& dim) {
        _scaling = zero_vec(dim);
        _shift = zero_vec(dim);
        for (int i = 0; i < dim; ++i) {
            const double lower = lbounds[i];
            const double upper = ubounds[i];
            double denominator = upper - lower;
            denominator = std::min(denominator, std::numeric_limits<double>::max());
            const double scale = (denominator > 0.0) ? ((_intmax - _intmin) / denominator) : 1.0;
            _scaling.dense_data[static_cast<std::size_t>(i)] = scale;
            _shift.dense_data[static_cast<std::size_t>(i)] = _intmax - scale * upper;
        }
    }

    void scale_to_internal(dVec& x, const dVec& y) const { x = dVec(y * _scaling + _shift); }
    void scale_to_f(const dVec& x, dVec& y) const { y = dVec((x - _shift) / _scaling); }
    bool is_id() const { return _id; }

    void remove_dimensions(const std::vector<int>& indices) {
        _scaling = filter_vector_dimensions(_scaling, indices);
        _shift = filter_vector_dimensions(_shift, indices);
    }

public:
    double _intmin = 0.0;
    double _intmax = 10.0;
    dVec _scaling;
    dVec _shift;
    bool _id = true;
};

// ---------- GenoPheno ----------

export using TransFunc = std::function<void(const double*, double*, const int&)>;

export template <class TBoundStrategy = NoBoundStrategy, class TScalingStrategy = NoScalingStrategy>
class GenoPheno {
public:
    GenoPheno() : _id(true) {}

    GenoPheno(TransFunc& genof, TransFunc& phenof) : _genof(genof), _phenof(phenof), _id(false) {}

    GenoPheno(const double* lbounds, const double* ubounds, const int& dim)
        : _boundstrategy(lbounds, ubounds, dim), _id(true), _scalingstrategy(lbounds, ubounds, dim) {
        init_bounds_for_scaling(lbounds, ubounds, dim);
    }

    GenoPheno(TransFunc& genof, TransFunc& phenof,
        const double* lbounds, const double* ubounds, const int& dim)
        : _boundstrategy(lbounds, ubounds, dim), _genof(genof), _phenof(phenof), _id(false),
        _scalingstrategy(lbounds, ubounds, dim) {
        init_bounds_for_scaling(lbounds, ubounds, dim);
    }

    GenoPheno(const dVec& scaling, const dVec& shift,
        const double* lbounds = nullptr, const double* ubounds = nullptr)
        : _id(true) {
        if constexpr (requires { TScalingStrategy(scaling, shift); }) {
            _scalingstrategy = TScalingStrategy(scaling, shift);
        }
        if (lbounds != nullptr && ubounds != nullptr) {
            const int dim = rows(scaling);
            if (_scalingstrategy.is_id()) {
                _boundstrategy = TBoundStrategy(lbounds, ubounds, dim);
            }
            else {
                dVec lb_vec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0);
                dVec ub_vec(std::vector<std::size_t>{static_cast<std::size_t>(dim)}, 0.0);
                for (int i = 0; i < dim; ++i) {
                    lb_vec.dense_data[static_cast<std::size_t>(i)] = lbounds[i];
                    ub_vec.dense_data[static_cast<std::size_t>(i)] = ubounds[i];
                }
                dVec lb_int, ub_int;
                _scalingstrategy.scale_to_internal(lb_int, lb_vec);
                _scalingstrategy.scale_to_internal(ub_int, ub_vec);
                _boundstrategy = TBoundStrategy(lb_int.dense_data.data(), ub_int.dense_data.data(), lbounds, ubounds, dim);
            }
        }
    }

    ~GenoPheno() = default;

    dMat pheno(const dMat& candidates) const {
        if (candidates.ndim() <= 1) return pheno_vector(candidates);
        dMat result = candidates;
        for (int col = 0; col < cols(result); ++col) set_column(result, col, pheno_vector(column(result, col)));
        return result;
    }

    dMat geno(const dMat& candidates) const {
        if (candidates.ndim() <= 1) return geno_vector(candidates);
        dMat result = candidates;
        for (int col = 0; col < cols(result); ++col) set_column(result, col, geno_vector(column(result, col)));
        return result;
    }

    TBoundStrategy get_boundstrategy() const { return _boundstrategy; }
    TBoundStrategy& get_boundstrategy_ref() { return _boundstrategy; }
    TScalingStrategy get_scalingstrategy() const { return _scalingstrategy; }

    void remove_dimensions(const std::vector<int>& indices) {
        if (!_scalingstrategy.is_id()) _scalingstrategy.remove_dimensions(indices);
        if (!_boundstrategy.is_id()) _boundstrategy.remove_dimensions(indices);
    }

private:
    void init_bounds_for_scaling(const double* lbounds, const double* ubounds, const int& dim) {
        if (_scalingstrategy.is_id()) {
            _boundstrategy = TBoundStrategy(lbounds, ubounds, dim);
        }
        else {
            std::vector<double> lb(static_cast<std::size_t>(dim), _scalingstrategy._intmin);
            std::vector<double> ub(static_cast<std::size_t>(dim), _scalingstrategy._intmax);
            _boundstrategy = TBoundStrategy(lb.data(), ub.data(), lbounds, ubounds, dim);
        }
    }

    dVec pheno_vector(const dVec& candidate) const {
        dVec source = candidate;
        if (!_id) {
            dVec transformed = zero_vec(rows(candidate));
            _phenof(candidate.dense_data.data(), transformed.dense_data.data(), rows(candidate));
            source = transformed;
        }
        dVec bounded = zero_vec(rows(source));
        _boundstrategy.to_f_representation(source, bounded);
        if (!_scalingstrategy.is_id()) {
            dVec scaled = zero_vec(rows(bounded));
            _scalingstrategy.scale_to_f(bounded, scaled);
            return scaled;
        }
        return bounded;
    }

    dVec geno_vector(const dVec& candidate) const {
        dVec source = candidate;
        if (!_scalingstrategy.is_id()) {
            dVec unscaled = zero_vec(rows(candidate));
            _scalingstrategy.scale_to_internal(unscaled, candidate);
            source = unscaled;
        }
        dVec bounded = zero_vec(rows(source));
        _boundstrategy.to_internal_representation(bounded, source);
        if (!_id) {
            dVec transformed = zero_vec(rows(bounded));
            _genof(bounded.dense_data.data(), transformed.dense_data.data(), rows(bounded));
            return transformed;
        }
        return bounded;
    }

    TBoundStrategy _boundstrategy;
    TransFunc _genof;
    TransFunc _phenof;
    bool _id = false;
    TScalingStrategy _scalingstrategy;
};

} // namespace libcmaes

#endif // LIBCMAES_TYPES_HPP
