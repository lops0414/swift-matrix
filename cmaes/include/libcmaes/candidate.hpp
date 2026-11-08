#pragma once
#ifndef LIBCMAES_CANDIDATE_HPP
#define LIBCMAES_CANDIDATE_HPP

#include <libcmaes/eo_matrix.hpp>

#include <limits>
#include <vector>

namespace libcmaes {

class Candidate {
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
    dVec get_x_pheno_dvec(const TGenoPheno& gp) const {
        return gp.pheno(_x);
    }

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

class RankedCandidate : public Candidate {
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

} // namespace libcmaes

#endif // LIBCMAES_CANDIDATE_HPP