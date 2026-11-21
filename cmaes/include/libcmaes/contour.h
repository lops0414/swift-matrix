#pragma once
#ifndef LIBCMAES_CONTOUR_H
#define LIBCMAES_CONTOUR_H

#include <libcmaes/eo_matrix.hpp>

namespace libcmaes {

export class fcross {
public:
    fcross() = default;
    fcross(double fvalue, int nevals, const dVec& x)
        : _fvalue(fvalue), _nevals(nevals), _x(x) {}

    double _fvalue = 0.0;
    int _nevals = 0;
    dVec _x;
};

export class contour {
public:
    contour() = default;

    void add_point(double x, double y) { _points.emplace_back(x, y); }

    void add_point(std::vector<std::pair<double, double>>::iterator position, double x, double y) {
        _points.insert(position, std::pair<double, double>(x, y));
    }

    std::ostream& print(std::ostream& out) const {
        out << "contour points: [";
        for (std::size_t i = 0; i < _points.size(); ++i) {
            out << "[" << _points[i].first << "," << _points[i].second << "]";
            if (i + 1 != _points.size()) out << ",";
        }
        out << "]";
        return out;
    }

    const std::vector<std::pair<double, double>>& points() const { return _points; }

private:
    std::vector<std::pair<double, double>> _points;
};

export inline std::ostream& operator<<(std::ostream& out, const contour& value) {
    return value.print(out);
}

} // namespace libcmaes

#endif