import np;

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <cmath>
#include <limits>
#include <sstream>
#include <utility>
#include <string>
#include <vector>

namespace {

constexpr double kTolerance = 1e-9;

libcmaes::ProgressFunc<libcmaes::CMAParameters<>, libcmaes::CMASolutions> no_progress = nullptr;
libcmaes::PlotFunc<libcmaes::CMAParameters<>, libcmaes::CMASolutions> no_plot = nullptr;

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

void log_result(const char* name, int algorithm, const libcmaes::CMASolutions& solutions) {
    utils::console("  {} (algo={}): f={:.10g}, iter={}, evals={}, status={}\n",
        std::string_view(name), algorithm, solutions.best_candidate().get_fvalue(),
        solutions.niter(), solutions.fevals(), solutions.run_status()).wait();
}

libcmaes::FitFunc sphere(int dimension) {
    (void)dimension;
    return [](const double* x, const int n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += x[i] * x[i];
        return sum;
    };
}

libcmaes::FitFunc ellipsoid() {
    return [](const double* x, const int n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += (i + 1.0) * x[i] * x[i];
        return sum;
    };
}

libcmaes::FitFunc rosenbrock() {
    return [](const double* x, const int) {
        const double a = 1.0 - x[0];
        const double b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
}

libcmaes::CMASolutions run_algorithm(int algorithm, int dimension, int max_fevals,
    const libcmaes::FitFunc& function, uint64_t seed = 20240917) {
    std::vector<double> x0(static_cast<std::size_t>(dimension), 2.0);
    libcmaes::CMAParameters<> parameters(x0, 0.5, 20, seed);
    parameters.set_algo(algorithm);
    parameters.set_max_fevals(max_fevals);
    parameters.set_quiet(true);
    if (algorithm >= sepCMAES && algorithm <= sepaBIPOP_CMAES) parameters.set_sep();
    if (algorithm >= VD_CMAES) parameters.set_vd();
    return libcmaes::cmaes(function, parameters);
}

void test_simd_and_version() {
    log_title("SIMD / version");
    constexpr std::size_t width = np::simd_width_double;
    utils::console("  np::Mat double SIMD width = {}\n", width).wait();
    aver::verify(width >= 4, "CMA-ES tests require the AVX2-width np::Mat backend");
    utils::console("  libcmaes port version = {}\n", std::string_view(libcmaes::version())).wait();
    aver::verify(std::string_view(libcmaes::version()).find("np-mat") != std::string_view::npos,
        "version marks the np::Mat port");
}

void test_parameters() {
    log_title("CMAParameters formulas");
    const int dimension = 10;
    std::vector<double> x0(static_cast<std::size_t>(dimension), 1.5);
    libcmaes::CMAParameters<> parameters(x0, 0.3, -1, 42);

    const int expected_lambda = 4 + static_cast<int>(std::floor(3.0 * std::log(static_cast<double>(dimension))));
    aver::verify(parameters.lambda() == expected_lambda, "default lambda = 4 + floor(3 ln n)");
    aver::verify(parameters._mu == expected_lambda / 2, "mu = floor(lambda / 2)");

    double weight_sum = 0.0;
    double weight_square_sum = 0.0;
    for (int i = 0; i < parameters._mu; ++i) {
        weight_sum += parameters._weights.dense_data[i];
        weight_square_sum += parameters._weights.dense_data[i] * parameters._weights.dense_data[i];
        aver::verify(parameters._weights.dense_data[i] > 0.0, "weights are positive");
    }
    aver::verify(std::abs(weight_sum - 1.0) < kTolerance, "weights sum to one");
    const double expected_muw = weight_sum * weight_sum / weight_square_sum;
    aver::verify(std::abs(parameters._muw - expected_muw) < 1e-12, "mueff formula");

    const double expected_csigma = (expected_muw + 2.0) / (dimension + expected_muw + 5.0);
    aver::verify(std::abs(parameters._csigma - expected_csigma) < 1e-12, "csigma formula");
    const double expected_c1 = 2.0 / (std::pow(dimension + 1.3, 2) + expected_muw);
    aver::verify(std::abs(parameters._c1 - expected_c1) < 1e-12, "c1 formula");
    const double expected_cmu = std::min(1.0 - expected_c1,
        2.0 * (expected_muw - 2.0 + 1.0 / expected_muw) / (std::pow(dimension + 2.0, 2) + expected_muw));
    aver::verify(std::abs(parameters._cmu - expected_cmu) < 1e-12, "cmu formula");
    const double expected_chi = std::sqrt(static_cast<double>(dimension)) *
        (1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension * dimension));
    aver::verify(std::abs(parameters._chi - expected_chi) < 1e-12, "chi formula");
    aver::verify(std::abs(parameters._fact_ps -
        std::sqrt(parameters._csigma * (2.0 - parameters._csigma) * parameters._muw)) < 1e-12, "fact_ps");

    std::vector<double> noisy_x0(static_cast<std::size_t>(dimension), 0.0);
    libcmaes::CMAParameters<> noisy(noisy_x0, 0.3, 20, 42);
    const int before = noisy.lambda();
    noisy.set_noisy();
    aver::verify(noisy.lambda() == before * 5, "set_noisy multiplies lambda by five");

    libcmaes::CMAParameters<> sep_params(noisy_x0, 0.3, 20, 42);
    const double c1_before = sep_params._c1;
    sep_params.set_sep();
    aver::verify(sep_params.is_sep() && sep_params._c1 > c1_before, "set_sep adjusts learning rate");
}

void test_eigenmvn() {
    log_title("EigenMultivariateNormal");
    constexpr int dimension = 2;
    libcmaes::dMat covariance = libcmaes::zero_mat(dimension, dimension);
    covariance.dense_data[0] = 2.0;
    covariance.dense_data[1] = 0.5;
    covariance.dense_data[2] = 0.5;
    covariance.dense_data[3] = 1.0;

    libcmaes::EigenMultivariateNormal sampler(false, 1234567);
    sampler.setMean(libcmaes::zero_vec(dimension));
    sampler.setCovar(covariance);
    const libcmaes::dMat samples = sampler.samples(40000, 1.0);
    aver::verify(libcmaes::cols(samples) == 40000, "sample count");

    double mean0 = 0.0;
    double mean1 = 0.0;
    double var0 = 0.0;
    double var1 = 0.0;
    double cov01 = 0.0;
    for (int i = 0; i < libcmaes::cols(samples); ++i) {
        const double x = libcmaes::mat_at(samples, 0, i);
        const double y = libcmaes::mat_at(samples, 1, i);
        mean0 += x;
        mean1 += y;
    }
    mean0 /= libcmaes::cols(samples);
    mean1 /= libcmaes::cols(samples);
    for (int i = 0; i < libcmaes::cols(samples); ++i) {
        const double x = libcmaes::mat_at(samples, 0, i) - mean0;
        const double y = libcmaes::mat_at(samples, 1, i) - mean1;
        var0 += x * x;
        var1 += y * y;
        cov01 += x * y;
    }
    var0 /= libcmaes::cols(samples);
    var1 /= libcmaes::cols(samples);
    cov01 /= libcmaes::cols(samples);
    aver::verify(std::abs(mean0) < 0.05 && std::abs(mean1) < 0.05, "sample means near zero");
    aver::verify(std::abs(var0 - 2.0) < 0.1 && std::abs(var1 - 1.0) < 0.1, "sample variances near covariance diagonal");
    aver::verify(std::abs(cov01 - 0.5) < 0.1, "sample covariance near off-diagonal");

    const libcmaes::dMat inverse_sqrt = sampler.inverse_sqrt();
    const libcmaes::dMat check = covariance.matmul(inverse_sqrt).matmul(inverse_sqrt);
    aver::verify(std::abs(libcmaes::mat_at(check, 0, 0) - 1.0) < 1e-9, "inverse sqrt diagonal 0");
    aver::verify(std::abs(libcmaes::mat_at(check, 1, 1) - 1.0) < 1e-9, "inverse sqrt diagonal 1");
    aver::verify(std::abs(libcmaes::mat_at(check, 0, 1)) < 1e-9, "inverse sqrt off-diagonal");

    libcmaes::EigenMultivariateNormal cholesky_sampler(true, 99);
    cholesky_sampler.setMean(libcmaes::zero_vec(dimension));
    cholesky_sampler.setCovar(covariance);
    const libcmaes::dMat cholesky_samples = cholesky_sampler.samples(1000, 1.0);
    aver::verify(libcmaes::cols(cholesky_samples) == 1000, "Cholesky sampler works");

    libcmaes::dMat diagonal = libcmaes::zero_mat(dimension, dimension);
    diagonal.dense_data[0] = 4.0;
    diagonal.dense_data[3] = 9.0;
    libcmaes::EigenMultivariateNormal diagonal_sampler(false, 7);
    diagonal_sampler.setMean(libcmaes::zero_vec(dimension));
    diagonal_sampler.setCovar(diagonal);
    const libcmaes::dMat diagonal_samples = diagonal_sampler.samples_ind(500, 1.0);
    aver::verify(libcmaes::cols(diagonal_samples) == 500, "diagonal sampler works");
}

void test_covariance_updates() {
    log_title("covariance updates");
    constexpr int dimension = 3;
    constexpr int lambda = 6;
    std::vector<double> x0(static_cast<std::size_t>(dimension), 0.0);
    libcmaes::CMAParameters<> parameters(x0, 0.5, lambda, 101);
    libcmaes::CMASolutions solutions(parameters);

    for (int i = 0; i < lambda; ++i) {
        libcmaes::dVec point = libcmaes::zero_vec(dimension);
        for (int j = 0; j < dimension; ++j) point.dense_data[j] = 0.1 * (i + 1) * (j + 1);
        solutions._candidates.at(static_cast<std::size_t>(i)) =
            libcmaes::Candidate(static_cast<double>(i), point);
    }
    solutions.sort_candidates();

    libcmaes::dVec expected_mean = libcmaes::zero_vec(dimension);
    for (int i = 0; i < parameters._mu; ++i) {
        const libcmaes::dVec candidate = solutions._candidates.at(static_cast<std::size_t>(i)).get_x_dvec();
        for (std::size_t j = 0; j < candidate.size(); ++j) {
            expected_mean.dense_data[j] += candidate.dense_data[j] * parameters._weights.dense_data[i];
        }
    }

    libcmaes::EigenMultivariateNormal sampler(false, static_cast<uint64_t>(parameters._seed));
    sampler.setMean(solutions._xmean);
    sampler.setCovar(solutions._cov);
    solutions._updated_eigen = true;
    libcmaes::CovarianceUpdate::update(parameters, sampler, solutions);

    aver::verify(std::abs(solutions._xmean.dense_data[0] - expected_mean.dense_data[0]) < 1e-12,
        "updated mean matches weighted candidates");
    aver::verify(solutions._psigma.size() == dimension, "psigma size");
    aver::verify(solutions._pc.size() == dimension, "pc size");
    aver::verify(solutions._cov.shape[0] == dimension && solutions._cov.shape[1] == dimension, "covariance shape");
    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            aver::verify(std::abs(libcmaes::mat_at(solutions._cov, row, col) -
                libcmaes::mat_at(solutions._cov, col, row)) < 1e-12, "covariance stays symmetric");
        }
        aver::verify(libcmaes::mat_at(solutions._cov, row, row) > 0.0, "covariance diagonal positive");
    }
    aver::verify(solutions._sigma > 0.0, "sigma positive after covariance update");

    // Active update on a fresh state.
    libcmaes::CMASolutions active_solutions(parameters);
    for (int i = 0; i < lambda; ++i) {
        libcmaes::dVec point = libcmaes::zero_vec(dimension);
        for (int j = 0; j < dimension; ++j) point.dense_data[j] = 0.05 * (i + 1) * (j + 1);
        active_solutions._candidates.at(static_cast<std::size_t>(i)) =
            libcmaes::Candidate(static_cast<double>(i), point);
    }
    active_solutions.sort_candidates();
    libcmaes::EigenMultivariateNormal active_sampler(false, static_cast<uint64_t>(parameters._seed));
    active_sampler.setMean(active_solutions._xmean);
    active_sampler.setCovar(active_solutions._cov);
    active_solutions._updated_eigen = true;
    libcmaes::ACovarianceUpdate::update(parameters, active_sampler, active_solutions);
    aver::verify(active_solutions._sigma > 0.0, "active sigma positive");
    for (int row = 0; row < dimension; ++row) {
        aver::verify(libcmaes::mat_at(active_solutions._cov, row, row) > 0.0, "active covariance diagonal positive");
    }

    // Separable update operates on the diagonal vector.
    libcmaes::CMAParameters<> sep_parameters(x0, 0.5, lambda, 101);
    sep_parameters.set_sep();
    libcmaes::CMASolutions sep_solutions(sep_parameters);
    for (int i = 0; i < lambda; ++i) {
        libcmaes::dVec point = libcmaes::zero_vec(dimension);
        for (int j = 0; j < dimension; ++j) point.dense_data[j] = 0.1 * (i + 1) * (j + 1);
        sep_solutions._candidates.at(static_cast<std::size_t>(i)) = libcmaes::Candidate(static_cast<double>(i), point);
    }
    sep_solutions.sort_candidates();
    libcmaes::EigenMultivariateNormal sep_sampler(false, static_cast<uint64_t>(sep_parameters._seed));
    sep_sampler.setMean(sep_solutions._xmean);
    sep_sampler.setCovar(sep_solutions._sepcov);
    sep_solutions._updated_eigen = true;
    libcmaes::CovarianceUpdate::update(sep_parameters, sep_sampler, sep_solutions);
    for (int i = 0; i < dimension; ++i) {
        aver::verify(sep_solutions._sepcov.dense_data[i] > 0.0, "separable covariance diagonal positive");
    }
}

void test_stop_criteria() {
    log_title("stop criteria");
    constexpr int dimension = 2;
    std::vector<double> x0(static_cast<std::size_t>(dimension), 0.0);
    libcmaes::CMAParameters<> parameters(x0, 0.5, 10, 5);
    libcmaes::CMASolutions solutions(parameters);
    solutions._max_eigenv = 1.0;
    solutions._min_eigenv = 1.0;
    solutions._leigenvalues = libcmaes::constant_vec(dimension, 1.0);
    solutions._leigenvectors = libcmaes::identity_mat(dimension);
    libcmaes::CMAStopCriteria<> criteria;

    parameters.set_max_iter(3);
    solutions._niter = 3;
    aver::verify(criteria.stop(parameters, solutions) == libcmaes::MAXITER, "MAXITER triggers");
    parameters.set_max_iter(-1);

    parameters.set_max_fevals(7);
    solutions._nevals = 7;
    aver::verify(criteria.stop(parameters, solutions) == libcmaes::MAXFEVALS, "MAXFEVALS triggers");
    parameters.set_max_fevals(-1);
    solutions._nevals = 0;

    parameters.set_ftarget(10.0);
    solutions._best_candidates_hist.push_back(libcmaes::Candidate(1.0, libcmaes::zero_vec(dimension)));
    aver::verify(criteria.stop(parameters, solutions) == libcmaes::FTARGET, "FTARGET triggers");
    parameters.reset_ftarget();
    solutions._best_candidates_hist.clear();

    solutions._pc = libcmaes::zero_vec(dimension);
    solutions._cov = libcmaes::zero_mat(dimension, dimension);
    solutions._sigma = 1e-15;
    aver::verify(criteria.stop(parameters, solutions) == libcmaes::TOLX, "TOLX triggers");

    int disabled = criteria.set_criteria_active(libcmaes::TOLX, false);
    aver::verify(disabled == 0, "criterion can be disabled");
    aver::verify(criteria.stop(parameters, solutions) != libcmaes::TOLX, "disabled criterion does not trigger");
    criteria.set_criteria_active(libcmaes::TOLX, true);

    aver::verify(libcmaes::CMAStopCriteria<>::scriterias().at(libcmaes::FTARGET).find("target") != std::string::npos,
        "criteria messages are available");
}

void test_all_algorithms() {
    log_title("all CMA-ES algorithms on sphere");
    const int dimension = 5;
    const libcmaes::FitFunc function = sphere(dimension);
    for (int algorithm = 0; algorithm <= 14; ++algorithm) {
        const libcmaes::CMASolutions solutions = run_algorithm(algorithm, dimension, 6000, function);
        log_result("sphere", algorithm, solutions);
        aver::verify(solutions.best_candidate().get_fvalue() < 1e-6, "every algorithm converges on sphere");
        aver::verify(solutions.fevals() > 0, "function evaluations were counted");
        aver::verify(solutions.niter() > 0, "iterations were counted");
    }
}

void test_ellipsoid_and_rosenbrock() {
    log_title("ellipsoid / Rosenbrock");
    const libcmaes::FitFunc ellipsoid_function = ellipsoid();
    for (int algorithm : { CMAES_DEFAULT, aCMAES, sepCMAES, VD_CMAES }) {
        const libcmaes::CMASolutions solutions = run_algorithm(algorithm, 6, 8000, ellipsoid_function, 31415);
        log_result("ellipsoid", algorithm, solutions);
        aver::verify(solutions.best_candidate().get_fvalue() < 1e-5, "ellipsoid converges");
    }

    const libcmaes::FitFunc rosenbrock_function = rosenbrock();
    for (int algorithm : { CMAES_DEFAULT, aCMAES }) {
        std::vector<double> x0 = { -1.2, 1.0 };
        libcmaes::CMAParameters<> parameters(x0, 0.3, 16, 777);
        parameters.set_algo(algorithm);
        parameters.set_max_fevals(20000);
        const libcmaes::CMASolutions solutions = libcmaes::cmaes(rosenbrock_function, parameters);
        log_result("rosenbrock", algorithm, solutions);
        aver::verify(solutions.best_candidate().get_fvalue() < 1e-8, "Rosenbrock converges");
    }
}

void test_bounds_and_scaling() {
    log_title("bounds / linear scaling");
    using bounded_gp = libcmaes::GenoPheno<libcmaes::pwqBoundStrategy>;
    constexpr int dimension = 3;
    std::vector<double> lower(static_cast<std::size_t>(dimension), -1.0);
    std::vector<double> upper(static_cast<std::size_t>(dimension), 1.0);
    std::vector<double> x0(static_cast<std::size_t>(dimension), 0.0);
    bounded_gp gp(lower.data(), upper.data(), dimension);
    libcmaes::CMAParameters<bounded_gp> parameters(x0, 0.4, 20, 99, gp);
    parameters.set_max_fevals(4000);

    const libcmaes::CMASolutions solutions = libcmaes::cmaes(sphere(dimension), parameters);
    log_result("bounded sphere", CMAES_DEFAULT, solutions);
    aver::verify(solutions.best_candidate().get_fvalue() < 1e-5, "bounded sphere converges");
    const libcmaes::dVec phenotype = parameters.get_gp().pheno(solutions.best_candidate().get_x_dvec());
    for (int i = 0; i < dimension; ++i) {
        aver::verify(phenotype.dense_data[i] >= -1.0 - 1e-9 && phenotype.dense_data[i] <= 1.0 + 1e-9,
            "bounded candidate inside phenotype bounds");
    }

    using scaled_gp = libcmaes::GenoPheno<libcmaes::NoBoundStrategy, libcmaes::linScalingStrategy>;
    libcmaes::dVec scaling = { 2.0, 4.0, 8.0 };
    libcmaes::dVec shift = { 1.0, -1.0, 0.5 };
    scaled_gp scaled_gp_instance(scaling, shift);
    libcmaes::dVec original = { 1.0, 2.0, 3.0 };
    const libcmaes::dVec internal = scaled_gp_instance.geno(original);
    const libcmaes::dVec restored = scaled_gp_instance.pheno(internal);
    for (int i = 0; i < dimension; ++i) {
        aver::verify(std::abs(restored.dense_data[i] - original.dense_data[i]) < 1e-12, "geno/pheno round-trip");
    }
}

void test_determinism() {
    log_title("determinism");
    std::vector<double> x0 = { 2.0, -1.0, 0.5 };
    const libcmaes::FitFunc function = ellipsoid();
    libcmaes::CMAParameters<> first_parameters(x0, 0.5, 16, 424242);
    first_parameters.set_max_fevals(3000);
    const libcmaes::CMASolutions first = libcmaes::cmaes(function, first_parameters);

    libcmaes::CMAParameters<> second_parameters(x0, 0.5, 16, 424242);
    second_parameters.set_max_fevals(3000);
    const libcmaes::CMASolutions second = libcmaes::cmaes(function, second_parameters);

    aver::verify(first.best_candidate().get_fvalue() == second.best_candidate().get_fvalue(),
        "same seed yields the same best value");
    for (int i = 0; i < 3; ++i) {
        aver::verify(first.best_candidate().get_x_dvec().dense_data[i] ==
            second.best_candidate().get_x_dvec().dense_data[i], "same seed yields the same best point");
    }
}

void test_gradient_and_tpa() {
    log_title("gradient injection / TPA");
    std::vector<double> x0 = { 4.0, -3.0, 2.0 };
    libcmaes::CMAParameters<> gradient_parameters(x0, 0.5, 16, 9090);
    gradient_parameters.set_gradient(true);
    gradient_parameters.set_max_fevals(3000);
    libcmaes::GradFunc gradient = [](const double* x, const int n) {
        libcmaes::dVec result = libcmaes::zero_vec(n);
        for (int i = 0; i < n; ++i) result.dense_data[i] = 2.0 * (x[i] - 1.0);
        return result;
        };
    libcmaes::FitFunc shifted_sphere = [](const double* x, const int n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double difference = x[i] - 1.0;
            sum += difference * difference;
        }
        return sum;
        };
    const libcmaes::CMASolutions gradient_solutions =
        libcmaes::cmaes(shifted_sphere, gradient_parameters, no_progress, gradient);
    log_result("gradient sphere", CMAES_DEFAULT, gradient_solutions);
    aver::verify(gradient_solutions.best_candidate().get_fvalue() < 1e-8, "gradient injection converges");

    libcmaes::CMAParameters<> tpa_parameters(x0, 0.5, 16, 9091);
    tpa_parameters.set_tpa(2);
    tpa_parameters.set_max_fevals(5000);
    const libcmaes::CMASolutions tpa_solutions = libcmaes::cmaes(shifted_sphere, tpa_parameters);
    log_result("tpa sphere", CMAES_DEFAULT, tpa_solutions);
    aver::verify(tpa_solutions.best_candidate().get_fvalue() < 1e-8, "TPA converges");
}

void test_start_from_solution() {
    log_title("start from solution");
    std::vector<double> x0 = { 3.0, 3.0, 3.0 };
    libcmaes::CMAParameters<> first_parameters(x0, 0.5, 16, 6161);
    first_parameters.set_max_iter(20);
    const libcmaes::CMASolutions first = libcmaes::cmaes(sphere(3), first_parameters);
    aver::verify(first.niter() == 20, "first short run stops on MAXITER");
    const double first_value = first.best_candidate().get_fvalue();

    libcmaes::CMAParameters<> second_parameters(x0, 0.5, 16, 6162);
    second_parameters.set_max_fevals(4000);
    const libcmaes::CMASolutions second = libcmaes::cmaes(sphere(3), second_parameters,
        no_progress, nullptr, first, no_plot);
    log_result("restarted", CMAES_DEFAULT, second);
    aver::verify(second.best_candidate().get_fvalue() <= first_value, "restart does not worsen the best value");

    const libcmaes::CMASolutions full = [&] {
        libcmaes::CMAParameters<> temporary_parameters(std::vector<double>(4, 2.0), 0.5, 20, 123);
        return libcmaes::cmaes(sphere(4), temporary_parameters);
        }();
    aver::verify(full.best_candidate().get_fvalue() < 1e-6, "temporary parameter run converges");
}

void test_progress_function() {
    log_title("progress callback / async console");
    std::vector<double> x0 = { 2.0, 2.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 12, 3030);
    parameters.set_max_iter(12);
    int calls = 0;
    libcmaes::ProgressFunc<libcmaes::CMAParameters<>, libcmaes::CMASolutions> progress =
        [&calls](const libcmaes::CMAParameters<>&, const libcmaes::CMASolutions& solutions) {
        ++calls;
        if (calls % 4 == 0) {
            utils::console("  progress iteration {} f={:.6g}\n", solutions.niter(),
                solutions.best_candidate().get_fvalue()).wait();
        }
        return 0;
        };
    const libcmaes::CMASolutions solutions = libcmaes::cmaes(sphere(2), parameters, progress);
    aver::verify(calls >= 12, "progress function is called each iteration");
    aver::verify(solutions.niter() == 12, "progress callback does not interfere with stopping");
}

void test_parameter_api() {
    log_title("parameter setters");
    std::vector<double> x0 = { 0.0, 0.0, 0.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 10, 1);

    parameters.set_x0(2.0);
    aver::verify(parameters.get_x0min().dense_data[2] == 2.0, "set_x0 scalar");
    parameters.set_x0(-1.0, 1.0);
    aver::verify(parameters.get_x0min().dense_data[0] == -1.0 && parameters.get_x0max().dense_data[0] == 1.0,
        "set_x0 bounds");

    parameters.set_fixed_p(1, 5.0);
    aver::verify(parameters._fixed_p.at(1) == 5.0, "set_fixed_p");
    parameters.unset_fixed_p(1);
    aver::verify(parameters._fixed_p.empty(), "unset_fixed_p");

    parameters.set_max_iter(7);
    parameters.set_max_fevals(77);
    parameters.set_ftarget(1e-9);
    parameters.set_ftolerance(1e-10);
    parameters.set_xtolerance(1e-11);
    parameters.set_quiet(false);
    parameters.set_gradient(true);
    parameters.set_edm(true);
    parameters.set_mt_feval(true);
    parameters.set_max_hist(33);
    parameters.set_maximize(true);
    parameters.set_initial_fvalue(true);
    parameters.set_uh(true);
    parameters.set_tpa(2);
    parameters.set_tpa_dsigma(0.75);
    parameters.set_restarts(3);
    parameters.set_lazy_update(true);
    parameters.set_elitism(3);
    parameters.set_stopping_criteria(libcmaes::MAXITER, false);
    aver::verify(parameters.get_max_iter() == 7 && parameters.get_max_fevals() == 77, "budget setters");
    aver::verify(parameters.get_ftarget() == 1e-9 && parameters.get_ftolerance() == 1e-10, "tolerance setters");
    aver::verify(parameters.get_xtolerance() == 1e-11 && !parameters.quiet(), "xtol/quiet setters");
    aver::verify(parameters.get_gradient() && parameters.get_edm() && parameters.get_mt_feval(), "flags");
    aver::verify(parameters.get_tpa() == 2 && parameters._dsigma == 0.75, "tpa setters");
    aver::verify(parameters.get_restarts() == 3 && parameters.get_lazy_update(), "restart/lazy setters");
    aver::verify(parameters._initial_elitist_on_restart && !parameters._elitist, "elitism 3");
    aver::verify(!parameters._stoppingcrit.at(libcmaes::MAXITER), "stopping criteria override");

    parameters.set_str_algo("vdcma");
    aver::verify(parameters.get_algo() == VD_CMAES && parameters.is_vd(), "string algorithm vdcma");
    parameters.set_str_algo("sepcmaes");
    aver::verify(parameters.get_algo() == sepCMAES && parameters.is_sep(), "string algorithm sepcmaes");

    const int lambda_before = parameters.lambda();
    parameters.set_noisy();
    aver::verify(parameters.lambda() == lambda_before * 5, "noisy lambda");

    const int dimension_before = parameters.dim();
    parameters.reset_as_fixed(0);
    aver::verify(parameters.dim() == dimension_before - 1, "reset_as_fixed shrinks dimension");
}

void test_solutions_api() {
    log_title("solution container API");
    std::vector<double> x0 = { 0.0, 0.0, 0.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 8, 77);
    libcmaes::CMASolutions solutions(parameters);
    aver::verify(solutions.size() == 8 && solutions.dim() == 3, "solution size and dimension");

    for (int i = 0; i < solutions.size(); ++i) {
        libcmaes::dVec point = libcmaes::zero_vec(3);
        for (int j = 0; j < 3; ++j) point.dense_data[j] = i + j;
        solutions.get_candidate(i) = libcmaes::Candidate(static_cast<double>(i), point);
    }
    solutions.sort_candidates();
    solutions.update_best_candidates();
    aver::verify(solutions.best_candidate().get_fvalue() == 0.0, "best candidate after sort");
    aver::verify(solutions.get_worst_seen_candidate().get_fvalue() == 7.0, "worst seen candidate");
    aver::verify(solutions.get_best_seen_candidate().get_fvalue() == 0.0, "best seen candidate");
    aver::verify(solutions.candidates().size() == 8, "candidate vector accessor");

    libcmaes::Candidate candidate = solutions.get_candidate(0);
    candidate.set_id(42);
    candidate.set_rank(7);
    aver::verify(candidate.get_id() == 42 && candidate.get_rank() == 7, "candidate id/rank");
    aver::verify(candidate.get_x_size() == 3 && candidate.get_x().size() == 3, "candidate point accessors");
    aver::verify(candidate.get_x_ptr()[2] == 2.0, "candidate raw pointer");

    const libcmaes::dMat full_covariance = solutions.full_cov();
    aver::verify(full_covariance.shape[0] == 3 && full_covariance.shape[1] == 3, "full covariance shape");
    aver::verify(std::abs(libcmaes::mat_at(full_covariance, 1, 1) - 1.0) < 1e-12, "full covariance diagonal");
    const libcmaes::dMat correlation = solutions.corr();
    aver::verify(std::abs(libcmaes::mat_at(correlation, 0, 1)) < 1e-12, "correlation off-diagonal");
    aver::verify(std::abs(solutions.corr(0, 1)) < 1e-12 && solutions.corr(2, 2) == 1.0, "corr(i,j)");

    const libcmaes::dVec standard_deviations = solutions.stds(parameters);
    const libcmaes::dVec errors = solutions.errors(parameters);
    aver::verify(standard_deviations.size() == 3 && errors.size() == 3, "stds/errors size");
    for (int i = 0; i < 3; ++i) {
        aver::verify(standard_deviations.dense_data[i] > 0.0, "std positive");
        aver::verify(std::abs(errors.dense_data[i] - std::sqrt(solutions.sigma()) * standard_deviations.dense_data[i]) < 1e-12, "error scales by sqrt(sigma)");
    }

    std::ostringstream stream;
    solutions.print(stream, 1);
    aver::verify(stream.str().find("best solution") != std::string::npos, "solution print");
    utils::console("  printed solution: {}\n", stream.str()).wait();

    solutions._csqinv = libcmaes::identity_mat(3);
    solutions.reset();
    aver::verify(solutions.niter() == 0 && solutions.fevals() == 0, "reset counters");

    libcmaes::CMASolutions fixed(parameters);
    for (int i = 0; i < fixed.size(); ++i) {
        libcmaes::dVec point = libcmaes::zero_vec(3);
        point.dense_data[0] = i;
        fixed.get_candidate(i) = libcmaes::Candidate(static_cast<double>(i), point);
    }
    fixed._leigenvalues = libcmaes::constant_vec(3, 1.0);
    fixed._leigenvectors = libcmaes::identity_mat(3);
    fixed.reset_as_fixed(1);
    aver::verify(fixed.dim() == 2, "reset_as_fixed dimension");
    aver::verify(fixed.get_candidate(0).get_x_size() == 2, "reset_as_fixed candidate dimension");
}

void test_stop_criteria_all() {
    log_title("all stop criteria branches");
    constexpr int dimension = 2;
    std::vector<double> x0(static_cast<std::size_t>(dimension), 0.0);

    auto make_state = [&]() {
        libcmaes::CMAParameters<> parameters(x0, 0.5, 10, 5);
        libcmaes::CMASolutions solutions(parameters);
        solutions._max_eigenv = 1.0;
        solutions._min_eigenv = 1.0;
        solutions._leigenvalues = libcmaes::constant_vec(dimension, 1.0);
        solutions._leigenvectors = libcmaes::identity_mat(dimension);
        return std::pair(parameters, solutions);
        };

    {
        auto [parameters, solutions] = make_state();
        solutions._max_eigenv = 1e15;
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::CONDITIONCOV, "CONDITIONCOV triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._sigma = 1e30;
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::TOLUPSIGMA, "TOLUPSIGMA triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        for (int i = 0; i < 20; ++i) {
            solutions._best_candidates_hist.push_back(libcmaes::Candidate(1.0, libcmaes::zero_vec(dimension)));
        }
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::TOLHISTFUN, "TOLHISTFUN triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._max_hist = 2;
        for (int i = 0; i < 5; ++i) {
            solutions._best_candidates_hist.push_back(libcmaes::Candidate(static_cast<double>(i + 1), libcmaes::zero_vec(dimension)));
            solutions._k_best_candidates_hist.push_back(libcmaes::Candidate(static_cast<double>(i + 1), libcmaes::zero_vec(dimension)));
        }
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::EQUALFUNVALS, "EQUALFUNVALS triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._bfvalues.assign(20, 1.0);
        solutions._median_fvalues.assign(20, 1.0);
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::STAGNATION, "STAGNATION triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._niter = 1000;
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::AUTOMAXITER, "AUTOMAXITER triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._xmean = libcmaes::constant_vec(dimension, 1e300);
        solutions._sigma = 1e-15;
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::NOEFFECTAXIS, "NOEFFECTAXIS triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._xmean = libcmaes::constant_vec(dimension, 1.0);
        solutions._sigma = 1e-15;
        solutions._pc = libcmaes::constant_vec(dimension, 1.0);
        solutions._cov = libcmaes::constant_mat(dimension, dimension, 1e-300);
        libcmaes::CMAStopCriteria<> criteria;
        criteria.set_criteria_active(libcmaes::NOEFFECTAXIS, false);
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::NOEFFECTCOOR, "NOEFFECTCOOR triggers");
    }
    {
        auto [parameters, solutions] = make_state();
        solutions._pc = libcmaes::zero_vec(dimension);
        solutions._cov = libcmaes::zero_mat(dimension, dimension);
        solutions._sigma = 1e-15;
        libcmaes::CMAStopCriteria<> criteria;
        aver::verify(criteria.stop(parameters, solutions) == libcmaes::TOLX, "TOLX triggers");
    }
}

void test_genopheno_and_direct_optimizer() {
    log_title("GenoPheno / direct optimizer");
    libcmaes::TransFunc genof = [](const double* input, double* output, const int& n) {
        for (int i = 0; i < n; ++i) output[i] = input[i] * 2.0;
        };
    libcmaes::TransFunc phenof = [](const double* input, double* output, const int& n) {
        for (int i = 0; i < n; ++i) output[i] = input[i] / 2.0;
        };
    libcmaes::GenoPheno<> custom(genof, phenof);
    const libcmaes::dVec phenotype = custom.pheno(libcmaes::dVec{ 2.0, 4.0 });
    const libcmaes::dVec genotype = custom.geno(libcmaes::dVec{ 1.0, 2.0 });
    aver::verify(phenotype.dense_data[0] == 1.0 && phenotype.dense_data[1] == 2.0, "custom pheno transform");
    aver::verify(genotype.dense_data[0] == 2.0 && genotype.dense_data[1] == 4.0, "custom geno transform");

    using bounded_gp = libcmaes::GenoPheno<libcmaes::pwqBoundStrategy>;
    std::vector<double> lower = { -1.0, -1.0 };
    std::vector<double> upper = { 1.0, 1.0 };
    bounded_gp bounded(lower.data(), upper.data(), 2);
    const libcmaes::dVec bounded_phenotype = bounded.pheno(libcmaes::dVec{ 5.0, -5.0 });
    for (int i = 0; i < 2; ++i) {
        aver::verify(bounded_phenotype.dense_data[i] >= -1.0 - 1e-12 &&
            bounded_phenotype.dense_data[i] <= 1.0 + 1e-12, "pwq bounds phenotype");
    }
    const libcmaes::dVec inside = { 0.25, -0.5 };
    const libcmaes::dVec roundtrip = bounded.geno(bounded.pheno(inside));
    for (int i = 0; i < 2; ++i) {
        aver::verify(std::abs(roundtrip.dense_data[i] - inside.dense_data[i]) < 1e-12, "pwq inside round-trip");
    }

    std::vector<double> x0 = { 3.0, -2.0, 1.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.4, 16, 8181);
    parameters.set_max_fevals(3000);
    libcmaes::FitFunc function = sphere(3);
    libcmaes::ESOptimizer<libcmaes::CMAStrategy<libcmaes::CovarianceUpdate>, libcmaes::CMAParameters<>, libcmaes::CMASolutions>
        optimizer(function, parameters);
    const int result = optimizer.optimize();
    aver::verify(result == OPTI_SUCCESS, "direct ESOptimizer success");
    aver::verify(optimizer.get_solutions().best_candidate().get_fvalue() < 1e-6, "direct ESOptimizer converges");
    aver::verify(optimizer.get_solutions().elapsed_time() >= 0, "direct ESOptimizer elapsed time");
}

void test_manual_ask_tell() {
    log_title("manual ask/tell loop");
    std::vector<double> x0 = { 2.0, 2.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 10, 5151);
    parameters.set_max_iter(20);
    libcmaes::FitFunc function = sphere(2);
    libcmaes::CMAStrategy<libcmaes::CovarianceUpdate> strategy(function, parameters);
    while (!strategy.stop()) {
        const libcmaes::dMat candidates = strategy.ask();
        const libcmaes::dMat phenotypes = strategy.get_parameters().get_gp().pheno(candidates);
        strategy.eval(candidates, phenotypes);
        strategy.tell();
        strategy.inc_iter();
    }
    aver::verify(strategy.get_solutions().niter() == 20, "manual loop iteration count");
    aver::verify(strategy.stop(), "manual loop stops on MAXITER");
    aver::verify(strategy.get_solutions().best_candidate().get_fvalue() < 1e-4, "manual loop converges");
    aver::verify(strategy.best_solution().get_fvalue() < 1e-4, "best_solution accessor");
}

} // namespace

void test_contour_and_pli() {
    log_title("contour / profile likelihood");
    libcmaes::contour curve;
    curve.add_point(1.0, 2.0);
    curve.add_point(3.0, 4.0);
    aver::verify(curve.points().size() == 2 && curve.points()[1].second == 4.0,
        "libcmaes::contour points");

    libcmaes::dVec center = { 1.0, 2.0 };
    libcmaes::pli profile(0, 3, 2, center, 1.0, 0.1, 0.1);
    profile._fvaluem[0] = 2.0;
    profile._fvaluem[1] = 1.5;
    profile._fvaluem[5] = 1.5;
    profile._fvaluem[6] = 2.0;
    int lower = 0;
    int upper = 0;
    const std::pair<double, double> bounds = profile.getMinMax(1.5, lower, upper);
    aver::verify(bounds.first <= bounds.second, "libcmaes::pli getMinMax");
    profile.setErrMinMax();
    aver::verify(profile.minmax().first <= profile.minmax().second, "libcmaes::pli setErrMinMax");
}
void test_errstats_and_surrogate() {
    log_title("errstats / surrogate headers");
    libcmaes::FitFunc function = sphere(2);
    std::vector<double> x0 = { 1.0, -1.0 };
    libcmaes::CMAParameters<> parameters(x0, 0.5, 8, 11);
    libcmaes::CMASolutions solutions;
    solutions._best_candidates_hist.push_back(libcmaes::Candidate(2.0, libcmaes::dVec{ 1.0, -1.0 }));
    const libcmaes::pli profile = libcmaes::errstats<>::profile_likelihood(function, parameters, solutions, 0, false, 3);
    aver::verify(profile._fvaluem.size() == 7, "libcmaes::errstats profile_likelihood samples");
    aver::verify(profile._xm.shape[0] == 7 && profile._xm.shape[1] == 2, "libcmaes::errstats profile points");
}
void test_ranking_svm() {
    log_title("wheel-native RankingSVM");
    libcmaes::dMat points(std::vector<std::size_t>{ 2, 4 }, 0.0);
    const double coordinates[4][2] = { {3.0, 3.0}, {2.0, 2.0}, {1.0, 1.0}, {0.0, 0.0} };
    for (std::size_t column = 0; column < 4; ++column) {
        points.dense_data[0 * 4 + column] = coordinates[column][0];
        points.dense_data[1 * 4 + column] = coordinates[column][1];
    }
    libcmaes::dVec mean(std::vector<std::size_t>{ 2 }, 0.0);
    libcmaes::dMat covariance(std::vector<std::size_t>{ 2, 2 }, 0.0);
    covariance.dense_data[0] = 1.0;
    covariance.dense_data[3] = 1.0;

    libcmaes::RankingSVM<libcmaes::RBFKernel> ranker;
    ranker.train(points, 2000, covariance, mean);
    libcmaes::dMat test = points;
    libcmaes::dMat train = points;
    libcmaes::dVec fit;
    ranker.predict(fit, test, train, covariance, mean);
    aver::verify(fit.size() == 4, "RankingSVM predict size");
    libcmaes::dVec reference(std::vector<std::size_t>{ 4 }, 0.0);
    reference.dense_data[0] = 9.0;
    reference.dense_data[1] = 6.0;
    reference.dense_data[2] = 3.0;
    reference.dense_data[3] = 0.0;
    libcmaes::dMat test_error = points;
    libcmaes::dMat train_error = points;
    const double error = ranker.error(test_error, train_error, reference, covariance, mean);
    aver::verify(error >= 0.0 && error <= 0.5, "RankingSVM ranking error");
}
int main() {
    utils::console("===== libcmaes -> np::Mat port test suite =====\n").wait();

    test_simd_and_version();
    test_parameters();
    test_eigenmvn();
    test_covariance_updates();
    test_stop_criteria();
    test_all_algorithms();
    test_ellipsoid_and_rosenbrock();
    test_bounds_and_scaling();
    test_determinism();
    test_gradient_and_tpa();
    test_start_from_solution();
    test_progress_function();
    test_parameter_api();
    test_solutions_api();
    test_stop_criteria_all();
    test_genopheno_and_direct_optimizer();
    test_manual_ask_tell();
    test_contour_and_pli();
    test_ranking_svm();
    test_errstats_and_surrogate();

    utils::console("\n===== ALL CMA-ES TESTS PASSED =====\n").wait();
    return 0;
}
