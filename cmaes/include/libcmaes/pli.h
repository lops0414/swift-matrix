#pragma once
#ifndef LIBCMAES_PLI_H
#define LIBCMAES_PLI_H

#include <libcmaes/eo_matrix.hpp>

namespace libcmaes {

export class pli {
public:
    pli() = default;

    pli(int k, int samplesize, int dim, const dVec& xm,
        double fvalue, double fup, double delta)
        : _k(k), _samplesize(samplesize),
          _fvaluem(static_cast<std::size_t>(2 * samplesize + 1), 0.0),
          _xm(std::vector<std::size_t>{ static_cast<std::size_t>(2 * samplesize + 1),
                                        static_cast<std::size_t>(dim) }, 0.0),
          _err(static_cast<std::size_t>(2 * samplesize + 1), 0),
          _fup(fup), _delta(delta) {
        _fvaluem[static_cast<std::size_t>(samplesize)] = fvalue;
        for (int column = 0; column < dim; ++column) {
            _xm.dense_data[static_cast<std::size_t>(samplesize) * static_cast<std::size_t>(dim) + static_cast<std::size_t>(column)] = xm[column];
        }
        _err[static_cast<std::size_t>(samplesize)] = 1;
    }

    std::pair<double, double> getMinMax(double fvalue, int& minindex, int& maxindex) const {
        double min_distance = std::numeric_limits<double>::infinity();
        double max_distance = std::numeric_limits<double>::infinity();
        minindex = 0;
        maxindex = 0;
        for (int i = 0; i < _samplesize; ++i) {
            const double distance = std::abs(_fvaluem[static_cast<std::size_t>(i)] - fvalue);
            if (distance < min_distance) { min_distance = distance; minindex = i; }
        }
        for (int i = 0; i < _samplesize; ++i) {
            const std::size_t index = static_cast<std::size_t>(_samplesize + 1 + i);
            const double distance = std::abs(_fvaluem[index] - fvalue);
            if (distance < max_distance) { max_distance = distance; maxindex = i; }
        }
        double lower = _xm.dense_data[static_cast<std::size_t>(minindex) * static_cast<std::size_t>(_xm.shape[1]) + static_cast<std::size_t>(_k)];
        double upper = _xm.dense_data[static_cast<std::size_t>(_samplesize + 1 + maxindex) * static_cast<std::size_t>(_xm.shape[1]) + static_cast<std::size_t>(_k)];
        if (lower > upper) std::swap(lower, upper);
        return { lower, upper };
    }

    void setErrMinMax() {
        int minindex = 0;
        int maxindex = 0;
        const double center = _fvaluem[static_cast<std::size_t>(_samplesize)];
        _minmax = getMinMax(center + _fup, minindex, maxindex);
    }

    std::pair<double, double> minmax() const { return _minmax; }

    std::ostream& print(std::ostream& out) const {
        out << "profile likelihood dimension " << _k << ": [";
        for (std::size_t i = 0; i < _fvaluem.size(); ++i) {
            out << _fvaluem[i];
            if (i + 1 != _fvaluem.size()) out << ",";
        }
        out << "]";
        return out;
    }

    int _k = 0;
    int _samplesize = 0;
    std::vector<double> _fvaluem;
    dMat _xm;
    std::pair<double, double> _minmax{ 0.0, 0.0 };
    std::vector<int> _err;
    double _fup = 0.1;
    double _delta = 0.1;
};

export inline std::ostream& operator<<(std::ostream& out, const pli& value) {
    return value.print(out);
}

} // namespace libcmaes

#endif