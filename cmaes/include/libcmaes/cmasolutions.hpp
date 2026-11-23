#pragma once
#ifndef LIBCMAES_CMASOLUTIONS_HPP
#define LIBCMAES_CMASOLUTIONS_HPP

#include <libcmaes/candidate.hpp>
#include <libcmaes/cmaparameters.hpp>
#include <libcmaes/eigenmvn.hpp>

#endif

namespace libcmaes {

export class CMASolutions {
public:
    CMASolutions() = default;

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    CMASolutions(CMAParameters<TGenoPheno>& parameters, std::mt19937* rng = nullptr) {
        initialize_from(parameters, rng);
    }

    ~CMASolutions() = default;

    template <class TGenoPheno>
    void initialize_from(CMAParameters<TGenoPheno>& p, std::mt19937* rng) {
        if (!p.is_sep() && !p.is_vd()) _cov = identity_mat(p._dim);
        else _sepcov = constant_vec(p._dim, 1.0);

        bool same_bounds = true;
        for (int i = 0; i < p._dim; ++i) {
            if (p._x0min.dense_data[i] != p._x0max.dense_data[i]) same_bounds = false;
        }

        std::mt19937 local_rng(static_cast<uint32_t>(p._seed == 0 ? 1 : p._seed));
        std::mt19937& generator = rng != nullptr ? *rng : local_rng;
        std::uniform_real_distribution<double> uniform(0.0, 1.0);

        if (same_bounds) {
            bool unbounded = true;
            for (int i = 0; i < p._dim; ++i) {
                if (p._x0min.dense_data[i] != -std::numeric_limits<double>::max()) unbounded = false;
            }
            if (unbounded) {
                _xmean = zero_vec(p._dim);
                for (int i = 0; i < p._dim; ++i) _xmean.dense_data[i] = (2.0 * uniform(generator) - 1.0) * 4.0;
            }
            else {
                _xmean = p._x0min;
            }
        }
        else {
            _xmean = zero_vec(p._dim);
            for (int i = 0; i < p._dim; ++i) {
                const double unit = 0.5 * (uniform(generator) + 1.0);
                _xmean.dense_data[i] = unit * (p._x0max.dense_data[i] - p._x0min.dense_data[i]) + p._x0min.dense_data[i];
            }
        }

        for (const auto& fixed : p._fixed_p) _xmean.dense_data[fixed.first] = fixed.second;

        if (!p.get_gp().get_scalingstrategy().is_id()) {
            dVec internal = zero_vec(p._dim);
            p.get_gp().get_scalingstrategy().scale_to_internal(internal, _xmean);
            _xmean = internal;
        }

        if (p._sigma_init > 0.0) _sigma = p._sigma_init;
        else {
            p._sigma_init = 1.0 / static_cast<double>(p._dim);
            _sigma = p._sigma_init;
        }

        _psigma = zero_vec(p._dim);
        _pc = zero_vec(p._dim);
        _candidates.resize(static_cast<std::size_t>(p._lambda));
        _kcand = std::min(p._lambda - 1, static_cast<int>(1.0 + std::ceil(0.1 + p._lambda / 4.0)));
        _max_hist = (p._max_hist > 0) ? p._max_hist : static_cast<int>(10 + std::ceil(30.0 * p._dim / p._lambda));

        if (p.is_vd()) {
            EigenMultivariateNormal::seed_shared_rng(static_cast<uint64_t>(p._seed));
            _v = zero_vec(p._dim);
            const double scale = 1.0 / std::sqrt(static_cast<double>(p._dim));
            for (int i = 0; i < p._dim; ++i) _v.dense_data[i] = EigenMultivariateNormal::next_normal_public() * scale;
        }
    }

    void sort_candidates() {
        std::stable_sort(_candidates.begin(), _candidates.end(),
            [](const Candidate& lhs, const Candidate& rhs) { return lhs.get_fvalue() < rhs.get_fvalue(); });
    }

    void update_best_candidates() {
        _best_candidates_hist.push_back(_candidates.at(0));
        _k_best_candidates_hist.push_back(_candidates.at(static_cast<std::size_t>(_kcand)));
        if (static_cast<int>(_best_candidates_hist.size()) > _max_hist) {
            _best_candidates_hist.erase(_best_candidates_hist.begin());
            _k_best_candidates_hist.erase(_k_best_candidates_hist.begin());
        }

        _bfvalues.push_back(_candidates.at(0).get_fvalue());
        if (_bfvalues.size() > 20) _bfvalues.erase(_bfvalues.begin());

        double median = 0.0;
        const std::size_t count = _candidates.size();
        if (count % 2 == 0) median = (_candidates[count / 2 - 1].get_fvalue() + _candidates[count / 2].get_fvalue()) / 2.0;
        else median = _candidates[count / 2].get_fvalue();
        _median_fvalues.push_back(median);
        const auto max_median_hist = static_cast<std::size_t>(
            std::ceil(0.2 * _niter + 120 + 30.0 * _xmean.size() / static_cast<double>(_candidates.size())));
        if (_median_fvalues.size() > max_median_hist) _median_fvalues.erase(_median_fvalues.begin());

        if ((_niter == 0 && _best_seen_candidate.get_x_size() == 0) ||
            _candidates.at(0).get_fvalue() < _best_seen_candidate.get_fvalue()) {
            _best_seen_candidate = _candidates.at(0);
            _best_seen_iter = _niter;
        }

        if ((_niter == 0 && _worst_seen_candidate.get_x_size() == 0) ||
            _candidates.back().get_fvalue() > _worst_seen_candidate.get_fvalue()) {
            _worst_seen_candidate = _candidates.back();
        }
    }

    void update_eigenv(const dVec& eigenvalues, const dMat& eigenvectors) {
        _max_eigenv = max_coeff(eigenvalues);
        _min_eigenv = min_coeff(eigenvalues);
        _leigenvalues = eigenvalues;
        _leigenvectors = eigenvectors;
    }

    Candidate best_candidate() const {
        if (_best_candidates_hist.empty()) {
            if (_initial_candidate.get_x_size()) return _initial_candidate;
            return Candidate(std::numeric_limits<double>::quiet_NaN(), _xmean);
        }
        return _best_candidates_hist.back();
    }

    Candidate get_best_seen_candidate() const { return _best_seen_candidate; }
    Candidate get_worst_seen_candidate() const { return _worst_seen_candidate; }

    Candidate& get_candidate(const int& index) { return _candidates.at(static_cast<std::size_t>(index)); }
    Candidate get_candidate(const int& index) const { return _candidates.at(static_cast<std::size_t>(index)); }

    std::vector<Candidate>& candidates() { return _candidates; }
    const std::vector<Candidate>& candidates() const { return _candidates; }

    int size() const { return static_cast<int>(_candidates.size()); }

    void reset() {
        _best_candidates_hist.clear();
        if (!_csqinv.dense_data.empty()) _cov = identity_mat(static_cast<int>(_csqinv.shape[0]));
        _niter = 0;
        _nevals = 0;
        _psigma = zero_vec(_cov.shape.empty() ? 0 : static_cast<int>(_cov.shape[0]));
        _pc = zero_vec(_cov.shape.empty() ? 0 : static_cast<int>(_cov.shape[0]));
        _k_best_candidates_hist.clear();
        _bfvalues.clear();
        _median_fvalues.clear();
        _run_status = 0;
        _elapsed_time = 0;
        _elapsed_last_iter = 0;
    }

    void reset_as_fixed(const int& k) {
        remove_row(_cov, k);
        remove_column(_cov, k);
        remove_element(_xmean, k);
        remove_element(_psigma, k);
        remove_element(_pc, k);
        for (auto& candidate : _candidates) remove_element(candidate.get_x_dvec_ref(), k);
        _best_candidates_hist.clear();
        remove_element(_leigenvalues, k);
        _niter = 0;
        _nevals = 0;
        _k_best_candidates_hist.clear();
        _bfvalues.clear();
        _median_fvalues.clear();
        _run_status = 0;
    }

    int dim() const { return static_cast<int>(_xmean.size()); }
    double edm() const { return _edm; }

    dMat cov() const { return _cov; }
    const dMat& cov_ref() const { return _cov; }
    const double* cov_data() const { return _cov.dense_data.data(); }

    dMat full_cov() const {
        if (_cov.size() > 0) return _cov;
        if (_v.size() > 0) {
            dMat scaling = diag_mat(_sepcov);
            return matmul(matmul(scaling, identity_mat(static_cast<int>(_sepcov.size())) + outer(_v, _v)), scaling);
        }
        return diag_mat(_sepcov);
    }

    dMat sepcov() const { return _sepcov; }
    const dMat& sepcov_ref() const { return _sepcov; }
    const double* sepcov_data() const { return _sepcov.dense_data.data(); }
    dMat csqinv() const { return _csqinv; }
    dMat sepcsqinv() const { return _sepcsqinv; }

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    dVec stds(const CMAParameters<TGenoPheno>& parameters) const {
        const dVec phen_xmean = parameters.get_gp().pheno(_xmean);
        dVec standard_deviations = zero_vec(static_cast<int>(_xmean.size()));
        if (!parameters.is_sep() && !parameters.is_vd()) {
            standard_deviations = diagonal_of(_cov);
            standard_deviations = cwise_sqrt(standard_deviations);
        }
        else if (parameters.is_sep()) {
            standard_deviations = cwise_sqrt(_sepcov);
        }
        else if (parameters.is_vd()) {
            standard_deviations = cwise_sqrt(constant_vec(static_cast<int>(_v.size()), 1.0) + cwise_product(_v, _v));
            standard_deviations = cwise_product(standard_deviations, _sepcov);
        }
        dVec shifted = _xmean + standard_deviations;
        const dVec phen_shifted = parameters.get_gp().pheno(shifted);
        return cwise_abs(phen_shifted - phen_xmean);
    }

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    dVec errors(const CMAParameters<TGenoPheno>& parameters) const {
        dVec result = stds(parameters);
        const double root_sigma = std::sqrt(_sigma);
        for (std::size_t i = 0; i < result.size(); ++i) result.dense_data[i] *= root_sigma;
        return result;
    }

    dMat corr() const {
        dMat source = _cov;
        if (source.size() == 0) {
            if (_v.size() > 0) {
                dMat scaling = diag_mat(_sepcov);
                source = matmul(matmul(scaling, identity_mat(static_cast<int>(_sepcov.size())) + outer(_v, _v)), scaling);
            }
            else return constant_mat(static_cast<int>(_sepcov.size()), 1, 1.0);
        }
        const dVec inverse_std = cwise_inverse(cwise_sqrt(diagonal_of(source)));
        dMat result = zero_mat(static_cast<int>(source.shape[0]), static_cast<int>(source.shape[1]));
        for (int row = 0; row < rows(source); ++row) {
            for (int col = 0; col < cols(source); ++col) {
                mat_at(result, row, col) = mat_at(source, row, col) * inverse_std.dense_data[row] * inverse_std.dense_data[col];
            }
        }
        return result;
    }

    double corr(const int& i, const int& j) const {
        if (i == j) return 1.0;
        if (_cov.size() > 0) {
            const dVec inverse_std = cwise_inverse(cwise_sqrt(diagonal_of(_cov)));
            return mat_at(_cov, i, j) * inverse_std.dense_data[i] * inverse_std.dense_data[j];
        }
        if (_v.size() > 0) {
            const double si = _sepcov.dense_data[i];
            const double sj = _sepcov.dense_data[j];
            const double vi = _v.dense_data[i];
            const double vj = _v.dense_data[j];
            const double cov_ij = si * sj * (vi * vj);
            const double std_i = si * std::sqrt(1.0 + vi * vi);
            const double std_j = sj * std::sqrt(1.0 + vj * vj);
            return cov_ij / (std_i * std_j);
        }
        return 0.0;
    }

    double sigma() const { return _sigma; }
    void set_sigma(const double& sigma) { _sigma = sigma; }
    dVec xmean() const { return _xmean; }
    void set_xmean(const dVec& xmean) { _xmean = xmean; }
    int run_status() const { return _run_status; }
    std::string status_msg() const;
    int elapsed_time() const { return _elapsed_time; }
    int elapsed_last_iter() const { return _elapsed_last_iter; }
    int niter() const { return _niter; }
    int nevals() const { return _nevals; }
    int fevals() const { return _nevals; }
    double min_eigenv() const { return _min_eigenv; }
    double max_eigenv() const { return _max_eigenv; }
    bool updated_eigen() const { return _updated_eigen; }
    dVec eigenvalues() const { return _leigenvalues; }
    dMat eigenvectors() const { return _leigenvectors; }

    template <class TGenoPheno = GenoPheno<NoBoundStrategy>>
    std::ostream& print(std::ostream& out, const int& verb_level = 0,
        const TGenoPheno& gp = TGenoPheno()) const {
        if (_candidates.empty()) return out;
        const dVec best = gp.pheno(best_candidate().get_x_dvec());
        out << "best solution => f-value=" << best_candidate().get_fvalue()
            << " / fevals=" << _nevals << " / sigma=" << _sigma
            << " / iter=" << _niter << " / elaps=" << _elapsed_time << "ms / x=[";
        for (int i = 0; i < rows(best); ++i) {
            if (i) out << ",";
            out << best.dense_data[i];
        }
        out << "]";
        if (verb_level) {
            out << "\ncovdiag=[";
            dVec diagonal = _cov.shape.empty() ? _sepcov : diagonal_of(_cov);
            for (int i = 0; i < rows(diagonal); ++i) {
                if (i) out << ",";
                out << diagonal.dense_data[i];
            }
            out << "]\npsigma=[";
            for (int i = 0; i < rows(_psigma); ++i) {
                if (i) out << ",";
                out << _psigma.dense_data[i];
            }
            out << "]\npc=[";
            for (int i = 0; i < rows(_pc); ++i) {
                if (i) out << ",";
                out << _pc.dense_data[i];
            }
            out << "]";
        }
        return out;
    }

private:
    static void remove_row(dMat& matrix, int index) {
        if (matrix.shape.empty()) return;
        dMat result = zero_mat(rows(matrix) - 1, cols(matrix));
        int cursor = 0;
        for (int row = 0; row < rows(matrix); ++row) {
            if (row == index) continue;
            for (int col = 0; col < cols(matrix); ++col) mat_at(result, cursor, col) = mat_at(matrix, row, col);
            ++cursor;
        }
        matrix = result;
    }

    static void remove_column(dMat& matrix, int index) {
        if (matrix.shape.empty()) return;
        dMat result = zero_mat(rows(matrix), cols(matrix) - 1);
        for (int row = 0; row < rows(matrix); ++row) {
            int cursor = 0;
            for (int col = 0; col < cols(matrix); ++col) {
                if (col == index) continue;
                mat_at(result, row, cursor++) = mat_at(matrix, row, col);
            }
        }
        matrix = result;
    }

public:
    dMat _cov;
    dMat _csqinv;
    dMat _sepcov;
    dMat _sepcsqinv;
    dVec _xmean;
    dVec _psigma;
    dVec _pc;
    short _hsig = 1;
    double _sigma = 1.0;
    std::vector<Candidate> _candidates;
    std::vector<Candidate> _best_candidates_hist;
    int _max_hist = -1;

    double _max_eigenv = 0.0;
    double _min_eigenv = 0.0;
    dVec _leigenvalues;
    dMat _leigenvectors;
    int _niter = 0;
    int _nevals = 0;
    int _kcand = 1;
    std::vector<Candidate> _k_best_candidates_hist;
    std::vector<double> _bfvalues;
    std::vector<double> _median_fvalues;

    int _eigeniter = 0;
    bool _updated_eigen = true;

    int _run_status = 0;
    int _elapsed_time = 0;
    int _elapsed_last_iter = 0;

    double _edm = 0.0;

    Candidate _best_seen_candidate;
    int _best_seen_iter = 0;
    Candidate _worst_seen_candidate;
    Candidate _initial_candidate;

    dVec _v;

    std::vector<RankedCandidate> _candidates_uh;
    int _lambda_reev = 0;
    double _suh = 0.0;

    double _tpa_s = 0.0;
    int _tpa_p1 = 0;
    int _tpa_p2 = 1;
    dVec _tpa_x1;
    dVec _tpa_x2;
    dVec _xmean_prev;
};

inline std::ostream& operator<<(std::ostream& out, const CMASolutions& solutions) {
    solutions.print(out, 0);
    return out;
}

inline std::string CMASolutions::status_msg() const {
    return "status " + std::to_string(_run_status);
}

} // namespace libcmaes


