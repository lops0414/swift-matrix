#pragma once
#ifndef LIBCMAES_UPDATES_HPP
#define LIBCMAES_UPDATES_HPP

#include <libcmaes/cmasolutions.hpp>
#include <libcmaes/eigenmvn.hpp>

#include <algorithm>
#include <cmath>

namespace libcmaes {

// Reference CMA-ES covariance update (Hansen 2009), Eqs. (2)-(6).
class CovarianceUpdate {
public:
    template <class TGenoPheno>
    static void update(const CMAParameters<TGenoPheno>& parameters,
        EigenMultivariateNormal& esolver,
        CMASolutions& solutions) {
        (void)esolver;
        dVec xmean = zero_vec(parameters._dim);
        for (int i = 0; i < parameters._mu; ++i) {
            xmean += solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() * parameters._weights.dense_data[i];
        }

        const dVec diffxmean = dVec((xmean - solutions._xmean) / solutions._sigma);

        if (solutions._updated_eigen && !parameters._sep) solutions._csqinv = esolver.inverse_sqrt();
        else if (parameters._sep) solutions._sepcsqinv = cwise_inverse(cwise_sqrt(solutions._sepcov));

        solutions._psigma = dVec(solutions._psigma * (1.0 - parameters._csigma));
        if (!parameters._sep) {
            solutions._psigma += matvec(solutions._csqinv, diffxmean) * parameters._fact_ps;
        }
        else {
            solutions._psigma += cwise_product(solutions._sepcsqinv, diffxmean) * parameters._fact_ps;
        }
        const double norm_ps = norm(solutions._psigma);

        solutions._hsig = 0;
        const double val_for_hsig =
            std::sqrt(1.0 - std::pow(1.0 - parameters._csigma, 2.0 * (solutions._niter + 1))) *
            (1.4 + 2.0 / (parameters._dim + 1.0 - static_cast<double>(parameters._fixed_p.size()))) *
            parameters._chi;
        if (norm_ps < val_for_hsig) solutions._hsig = 1;

        solutions._pc = dVec(solutions._pc * (1.0 - parameters._cc)) + diffxmean * (parameters._fact_pc * solutions._hsig);
        const dMat spc = parameters._sep ? cwise_product(solutions._pc, solutions._pc) : outer(solutions._pc, solutions._pc);

        if (parameters._sep) {
            dVec wdiff = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                wdiff += cwise_product(difference, difference) * parameters._weights.dense_data[i];
            }
            wdiff = dVec(wdiff * (1.0 / (solutions._sigma * solutions._sigma)));

            const double covariance_scale =
                1.0 - parameters._c1 - parameters._cmu +
                (1.0 - solutions._hsig) * parameters._c1 * parameters._cc * (2.0 - parameters._cc);
            solutions._sepcov = dVec(solutions._sepcov * covariance_scale) + spc * parameters._c1 + wdiff * parameters._cmu;
        }
        else {
            dMat wdiff = zero_mat(parameters._dim, parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                wdiff += outer(difference, difference) * parameters._weights.dense_data[i];
            }
            wdiff = dVec(wdiff * (1.0 / (solutions._sigma * solutions._sigma)));

            const double covariance_scale =
                1.0 - parameters._c1 - parameters._cmu +
                (1.0 - solutions._hsig) * parameters._c1 * parameters._cc * (2.0 - parameters._cc);
            solutions._cov = dMat(solutions._cov * covariance_scale) + spc * parameters._c1 + wdiff * parameters._cmu;
        }

        if (parameters._tpa < 2) {
            solutions._sigma *= std::exp((parameters._csigma / parameters._dsigma) * (norm_ps / parameters._chi - 1.0));
        }
        else if (solutions._niter > 0) {
            solutions._sigma *= std::exp(solutions._tpa_s / parameters._dsigma);
        }

        if (parameters._tpa) solutions._xmean_prev = solutions._xmean;
        solutions._xmean = xmean;
    }
};

// Active CMA-ES covariance update, Eqs. (2)-(9) of the reference implementation.
class ACovarianceUpdate {
public:
    template <class TGenoPheno>
    static void update(const CMAParameters<TGenoPheno>& parameters,
        EigenMultivariateNormal& esolver,
        CMASolutions& solutions) {
        dVec xmean = zero_vec(parameters._dim);
        for (int i = 0; i < parameters._mu; ++i) {
            xmean += dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean) *
                parameters._weights.dense_data[i];
        }
        xmean = dVec(solutions._xmean + xmean * parameters._cm);

        const dVec diffxmean = dVec((xmean - solutions._xmean) / (solutions._sigma * parameters._cm));

        if (solutions._updated_eigen && !parameters._sep) solutions._csqinv = esolver.inverse_sqrt();
        else if (parameters._sep) solutions._sepcsqinv = cwise_inverse(cwise_sqrt(solutions._sepcov));

        solutions._psigma = dVec(solutions._psigma * (1.0 - parameters._csigma));
        if (!parameters._sep) solutions._psigma += matvec(solutions._csqinv, diffxmean) * parameters._fact_ps;
        else solutions._psigma += cwise_product(solutions._sepcsqinv, diffxmean) * parameters._fact_ps;
        const double norm_ps = norm(solutions._psigma);

        solutions._hsig = 0;
        const double val_for_hsig =
            std::sqrt(1.0 - std::pow(1.0 - parameters._csigma, 2.0 * (solutions._niter + 1))) *
            (1.4 + 2.0 / (parameters._dim + 1.0 - static_cast<double>(parameters._fixed_p.size()))) *
            parameters._chi;
        if (norm_ps < val_for_hsig) solutions._hsig = 1;

        solutions._pc = dVec(solutions._pc * (1.0 - parameters._cc)) + diffxmean * (parameters._fact_pc * solutions._hsig);
        const dMat spc = parameters._sep ? cwise_product(solutions._pc, solutions._pc) : outer(solutions._pc, solutions._pc);

        dMat cmuplus;
        dMat cmuminus;
        if (parameters._sep) {
            cmuplus = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                cmuplus += cwise_product(difference, difference) * parameters._weights.dense_data[i];
            }
            cmuplus = dVec(cmuplus * (1.0 / (solutions._sigma * solutions._sigma)));

            cmuminus = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(
                    static_cast<std::size_t>(parameters._lambda - i - 1)).get_x_dvec() - solutions._xmean);
                const dVec yl = dVec(difference / solutions._sigma);
                cmuminus += cwise_product(yl, yl) * parameters._weights.dense_data[i];
            }
        }
        else {
            cmuplus = zero_mat(parameters._dim, parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean);
                cmuplus += outer(difference, difference) * parameters._weights.dense_data[i];
            }
            cmuplus = dVec(cmuplus * (1.0 / (solutions._sigma * solutions._sigma)));

            cmuminus = zero_mat(parameters._dim, parameters._dim);
            for (int i = 0; i < parameters._mu; ++i) {
                const dVec difference = dVec(solutions._candidates.at(
                    static_cast<std::size_t>(parameters._lambda - i - 1)).get_x_dvec() - solutions._xmean);
                const dVec yl = dVec(difference / solutions._sigma);
                cmuminus += outer(yl, yl) * parameters._weights.dense_data[i];
            }
        }

        if (parameters._sep) {
            const dVec cminusdenom = cwise_product(solutions._sepcsqinv, cwise_product(cmuminus, solutions._sepcsqinv));
            const double cminustmp = max_coeff(cminusdenom);
            const double cminusmin = parameters._alphaminusmin * (1.0 - parameters._cmu) *
                (1.0 - parameters._lambdamintarget) / cminustmp;
            const double cminus = std::min(cminusmin,
                (1.0 - parameters._cmu) * parameters._alphacov / 8.0 *
                (parameters._muw / (std::pow(parameters._dim + 2.0, 1.5) + 2.0 * parameters._muw)));

            const double scale = 1.0 - parameters._c1 - parameters._cmu + cminus * parameters._alphaminusold;
            solutions._sepcov = dVec(solutions._sepcov * scale) + spc * parameters._c1 +
                cmuplus * (parameters._cmu + cminus * (1.0 - parameters._alphaminusold)) - cmuminus * cminus;
        }
        else {
            const dMat cminusdenom = matmul(matmul(solutions._csqinv, cmuminus), solutions._csqinv);
            const np::SymmetricEigen eigen = np::symmetric_eigen(cminusdenom);
            const double cminustmp = max_coeff(eigen.values);
            const double cminusmin = parameters._alphaminusmin * (1.0 - parameters._cmu) *
                (1.0 - parameters._lambdamintarget) / cminustmp;
            const double cminus = std::min(cminusmin,
                (1.0 - parameters._cmu) * parameters._alphacov / 8.0 *
                (parameters._muw / (std::pow(parameters._dim + 2.0, 1.5) + 2.0 * parameters._muw)));

            const double scale = 1.0 - parameters._c1 - parameters._cmu + cminus * parameters._alphaminusold;
            solutions._cov = dMat(solutions._cov * scale) + spc * parameters._c1 +
                cmuplus * (parameters._cmu + cminus * (1.0 - parameters._alphaminusold)) - cmuminus * cminus;
        }

        if (parameters._tpa < 2) {
            solutions._sigma *= std::min(parameters._deltamaxsigma,
                std::exp((parameters._csigma / parameters._dsigma) * (norm_ps / parameters._chi - 1.0)));
        }
        else if (solutions._niter > 0) {
            solutions._sigma *= std::exp(solutions._tpa_s / parameters._dsigma);
        }

        solutions._xmean_prev = solutions._xmean;
        solutions._xmean = xmean;
    }
};

// Linear-time VD-CMA update (Akimoto, Auger, Hansen, GECCO 2014).
class VDCMAUpdate {
public:
    template <class TGenoPheno>
    static void update(const CMAParameters<TGenoPheno>& parameters,
        EigenMultivariateNormal& esolver,
        CMASolutions& solutions) {
        (void)esolver;
        dVec xmean = zero_vec(parameters._dim);
        for (int i = 0; i < parameters._mu; ++i) {
            xmean += solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() * parameters._weights.dense_data[i];
        }

        const dVec diffxmean = dVec((xmean - solutions._xmean) / solutions._sigma);
        solutions._sepcsqinv = cwise_inverse(solutions._sepcov);

        const dVec scale_vector = cwise_sqrt_inverse(constant_vec(parameters._dim, 1.0) + cwise_product(solutions._v, solutions._v));
        solutions._psigma = dVec(solutions._psigma * (1.0 - parameters._csigma)) +
            cwise_product(cwise_product(scale_vector, solutions._sepcsqinv), diffxmean) * parameters._fact_ps;
        const double norm_ps = norm(solutions._psigma);

        solutions._hsig = 0;
        solutions._pc = dVec(solutions._pc * (1.0 - parameters._cc));
        const double val_for_hsig =
            std::sqrt(1.0 - std::pow(1.0 - parameters._csigma, 2.0 * (solutions._niter + 1))) *
            (1.4 + 2.0 / (parameters._dim + 1.0 - static_cast<double>(parameters._fixed_p.size()))) *
            parameters._chi;
        if (norm_ps < val_for_hsig) solutions._hsig = 1;
        if (solutions._hsig) solutions._pc += diffxmean * parameters._fact_pc;

        const double normv = squared_norm(solutions._v);
        const dVec vbar = dVec(solutions._v / std::sqrt(normv));
        const dVec vbarbar = cwise_product(vbar, vbar);

        const bool test = parameters._cmu + parameters._c1 * solutions._hsig > 0.0;
        if (test) {
            const double gammav = 1.0 + normv;
            double alpha = std::sqrt(normv * normv + (2.0 - 1.0 / std::sqrt(gammav)) * gammav / max_coeff(vbarbar)) / (2.0 + normv);
            alpha = std::min(1.0, alpha);
            const double b = -(1.0 - alpha * alpha) * normv * normv / gammav + 2.0 * alpha * alpha;

            dVec Ainv = zero_vec(parameters._dim);
            for (int i = 0; i < parameters._dim; ++i) {
                Ainv.dense_data[i] = 1.0 / (2.0 - (b + 2.0 * alpha * alpha) * vbarbar.dense_data[i]);
            }
            const dVec Ainvbb = cwise_product(Ainv, vbarbar);

            dMat y = zero_mat(parameters._dim, parameters._mu);
            for (int i = 0; i < parameters._mu; ++i) {
                set_column(y, i, dVec(cwise_product(solutions._sepcsqinv,
                    dVec(solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec() - solutions._xmean)) / solutions._sigma));
            }
            const dVec ym = cwise_product(solutions._sepcsqinv, solutions._pc);
            dVec yvbar = zero_vec(parameters._mu);
            for (int col = 0; col < parameters._mu; ++col) {
                double value = 0.0;
                for (int row = 0; row < parameters._dim; ++row) value += vbar.dense_data[row] * mat_at(y, row, col);
                yvbar.dense_data[col] = value;
            }

            dVec pvec = zero_vec(parameters._dim);
            dVec qvec = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                double p = 0.0;
                double q = 0.0;
                for (int col = 0; col < parameters._mu; ++col) {
                    const double yv = mat_at(y, row, col);
                    p += parameters._weights.dense_data[col] *
                        (yv * yv - (normv / gammav) * vbar.dense_data[row] * yvbar.dense_data[col] * yv - 1.0);
                    q += parameters._weights.dense_data[col] *
                        (yv * yvbar.dense_data[col] -
                            0.5 * vbar.dense_data[row] * (yvbar.dense_data[col] * yvbar.dense_data[col] + gammav));
                }
                pvec.dense_data[row] = p;
                qvec.dense_data[row] = q;
            }

            double yvbar_one = 0.0;
            for (int row = 0; row < parameters._dim; ++row) yvbar_one += vbar.dense_data[row] * ym.dense_data[row];

            dVec pone = zero_vec(parameters._dim);
            dVec qone = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                pone.dense_data[row] = ym.dense_data[row] * ym.dense_data[row] -
                    (normv / gammav) * vbar.dense_data[row] * yvbar_one * ym.dense_data[row] - 1.0;
                qone.dense_data[row] = ym.dense_data[row] * yvbar_one -
                    0.5 * vbar.dense_data[row] * (yvbar_one * yvbar_one + gammav);
            }

            if (solutions._hsig) {
                pvec = dVec(pvec * parameters._cmu + pone * parameters._c1);
                qvec = dVec(qvec * parameters._cmu + qone * parameters._c1);
            }
            else {
                pvec = dVec(pvec * parameters._cmu);
                qvec = dVec(qvec * parameters._cmu);
            }

            double nu = 0.0;
            for (int row = 0; row < parameters._dim; ++row) nu += vbar.dense_data[row] * qvec.dense_data[row];

            dVec rvec = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                rvec.dense_data[row] = pvec.dense_data[row] - (alpha / gammav) *
                    ((2.0 + normv) * vbar.dense_data[row] * qvec.dense_data[row] - normv * nu * vbarbar.dense_data[row]);
            }

            double nu2 = 0.0;
            for (int row = 0; row < parameters._dim; ++row) nu2 += Ainvbb.dense_data[row] * rvec.dense_data[row];
            double nu3 = 0.0;
            for (int row = 0; row < parameters._dim; ++row) nu3 += Ainvbb.dense_data[row] * vbarbar.dense_data[row];

            dVec svec = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                svec.dense_data[row] = rvec.dense_data[row] * Ainv.dense_data[row] -
                    (b * nu2 / (1.0 + b * nu3)) * Ainvbb.dense_data[row];
            }

            double nu4 = 0.0;
            for (int row = 0; row < parameters._dim; ++row) nu4 += svec.dense_data[row] * vbarbar.dense_data[row];

            dVec ngv = zero_vec(parameters._dim);
            for (int row = 0; row < parameters._dim; ++row) {
                ngv.dense_data[row] = (qvec.dense_data[row] - alpha *
                    ((2.0 + normv) * vbar.dense_data[row] * svec.dense_data[row] - nu4 * vbar.dense_data[row])) /
                    std::sqrt(normv);
            }
            const dVec ngd = cwise_product(solutions._sepcov, svec);
            solutions._v += ngv;
            solutions._sepcov += ngd;
        }

        if (parameters._tpa < 2) {
            solutions._sigma *= std::exp((parameters._csigma / parameters._dsigma) * (norm_ps / parameters._chi - 1.0));
        }
        else if (solutions._niter > 0) {
            solutions._sigma *= std::exp(solutions._tpa_s / parameters._dsigma);
        }

        if (parameters._tpa) solutions._xmean_prev = solutions._xmean;
        solutions._xmean = xmean;
    }
};

} // namespace libcmaes

#endif // LIBCMAES_UPDATES_HPP