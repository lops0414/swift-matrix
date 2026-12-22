import np;

#include <utils/aver.hpp>
#include <utils/console.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ex = np::execution;

namespace {

void log_title(const char* title) {
    utils::console("\n===== {} =====\n", std::string_view(title)).wait();
}

void test_p2300_concepts_and_pipelines() {
    log_title("C++26 np::execution (P2300) concepts & sender/receiver pipeline");

    static_assert(ex::scheduler<ex::cpu_scheduler>, "cpu_scheduler 必须满足 scheduler 概念");
    static_assert(ex::scheduler<ex::npu_scheduler>, "npu_scheduler 必须满足 scheduler 概念");
    static_assert(ex::scheduler<ex::gpu_scheduler>, "gpu_scheduler 必须满足 scheduler 概念");
    static_assert(ex::sender<decltype(ex::just(42))>, "just 必须返回 sender");
    static_assert(ex::sender<decltype(ex::schedule(ex::default_cpu_scheduler()))>, "schedule 必须返回 sender");

    aver::verify(np::simd_width_double >= 4, "AVX2 double SIMD 宽度 >= 4");
    aver::verify(np::simd_width_float >= 8, "AVX2 float SIMD 宽度 >= 8");

    // 1. just | then | sync_wait
    auto s1 = ex::just(6, 7)
            | ex::then([](int a, int b) { return a * b; })
            | ex::then([](int v) { return v + 10; });
    auto r1 = ex::sync_wait(std::move(s1));
    aver::verify(r1.has_value() && std::get<0>(*r1) == 52, "just | then | sync_wait 管道求值正确");

    // 2. schedule(cpu) | bulk | sync_wait
    ex::cpu_context cpu_ctx;
    auto cpu_sch = cpu_ctx.get_scheduler();
    aver::verify(cpu_sch.backend() == ex::backend_kind::cpu, "cpu_scheduler 后端类型为 CPU");
    aver::verify(ex::get_backend_kind(ex::get_env(ex::schedule(cpu_sch))) == ex::backend_kind::cpu,
        "schedule(cpu) 环境查询返回 CPU");

    constexpr std::size_t N = 2048;
    std::vector<int> out(N, 0);
    auto s2 = ex::schedule(cpu_sch)
            | ex::bulk(N, [&](std::size_t i) { out[i] = static_cast<int>(i * 3 + 1); });
    ex::sync_wait(std::move(s2));
    bool bulk_ok = true;
    for (std::size_t i = 0; i < N; ++i) {
        if (out[i] != static_cast<int>(i * 3 + 1)) { bulk_ok = false; break; }
    }
    aver::verify(bulk_ok, "schedule(cpu) | bulk 并行执行结果全部正确");

    // 3. 异常沿 sender 管道传播到 sync_wait
    bool caught = false;
    try {
        auto err_sender = ex::just(1) | ex::then([](int) -> int { throw std::runtime_error("boom"); });
        ex::sync_wait(std::move(err_sender));
    } catch (const std::runtime_error& e) {
        caught = (std::string_view(e.what()) == "boom");
    }
    aver::verify(caught, "then 中的异常经 set_error 正确传播到 sync_wait");

    // 4. 嵌套 parallel_for_chunks 无死锁验证
    std::atomic<int> nested_sum{0};
    np::parallel_for_chunks(32, 1, [&](std::size_t b0, std::size_t e0) {
        for (std::size_t i = b0; i < e0; ++i) {
            np::parallel_for_chunks(16, 1, [&](std::size_t b1, std::size_t e1) {
                for (std::size_t j = b1; j < e1; ++j) nested_sum.fetch_add(1, std::memory_order_relaxed);
            });
        }
    });
    aver::verify(nested_sum.load() == 32 * 16, "嵌套 parallel_for_chunks 重入无死锁");

    // 5. GPU 占位调度器符合接口且明确报错
    ex::gpu_context gpu_ctx;
    auto gpu_sch = gpu_ctx.get_scheduler();
    aver::verify(!gpu_ctx.available() && !gpu_sch.available(), "GPU 占位后端报告 unavailable");
    aver::verify(gpu_sch.backend() == ex::backend_kind::gpu, "gpu_scheduler 后端类型为 GPU");
    bool gpu_threw = false;
    try {
        ex::sync_wait(ex::on(gpu_sch, ex::just(1)));
    } catch (const std::runtime_error&) {
        gpu_threw = true;
    }
    aver::verify(gpu_threw, "GPU 占位调度器执行时抛出清晰异常");
}

void test_cpu_gemm_microkernels() {
    log_title("CPU GotoBLAS AVX2+FMA GEMM (FP64 6x8 & FP32 6x16) 非对齐尺寸验证");
    const std::vector<std::array<std::size_t, 3>> shapes = {
        {1, 1, 1}, {5, 7, 9}, {6, 8, 16}, {7, 13, 19}, {31, 33, 35}, {73, 65, 81}, {131, 97, 113}
    };
    auto cpu_sch = ex::default_cpu_scheduler();
    for (const auto [M, K, N] : shapes) {
        // FP64
        np::Mat<double> A(std::array<std::size_t, 2>{M, K}, 0.0);
        np::Mat<double> B(std::array<std::size_t, 2>{K, N}, 0.0);
        for (std::size_t i = 0; i < M * K; ++i) A.dense_data[i] = std::sin(static_cast<double>(i) * 0.3 + 1.0);
        for (std::size_t i = 0; i < K * N; ++i) B.dense_data[i] = std::cos(static_cast<double>(i) * 0.2 + 0.5);
        np::Mat<double> C = A.matmul(cpu_sch, B);
        double max_err = 0.0;
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                double ref = 0.0;
                for (std::size_t k = 0; k < K; ++k) ref += A.dense_data[i * K + k] * B.dense_data[k * N + j];
                max_err = std::max(max_err, std::abs(C.dense_data[i * N + j] - ref));
            }
        }
        aver::verify(max_err < 1e-11, "CPU FP64 GEMM 在非对齐尺寸下与参考逐元素误差 < 1e-11");

        // FP32
        np::Mat<float> Af(std::array<std::size_t, 2>{M, K}, 0.0f);
        np::Mat<float> Bf(std::array<std::size_t, 2>{K, N}, 0.0f);
        for (std::size_t i = 0; i < M * K; ++i) Af.dense_data[i] = static_cast<float>(A.dense_data[i]);
        for (std::size_t i = 0; i < K * N; ++i) Bf.dense_data[i] = static_cast<float>(B.dense_data[i]);
        np::Mat<float> Cf = Af.matmul(cpu_sch, Bf);
        float max_err_f = 0.0f;
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                float ref = 0.0f;
                for (std::size_t k = 0; k < K; ++k) ref += Af.dense_data[i * K + k] * Bf.dense_data[k * N + j];
                max_err_f = std::max(max_err_f, std::abs(Cf.dense_data[i * N + j] - ref));
            }
        }
        aver::verify(max_err_f < 1e-4f, "CPU FP32 GEMM 在非对齐尺寸下与参考逐元素误差 < 1e-4");
    }
    utils::console("  已通过 {} 组非对齐/大尺寸 FP64 & FP32 GEMM 精度校验\n", shapes.size()).wait();
}

void test_intel_npu_hardware() {
    log_title("Intel NPU 硬件后端 (Level Zero ZE_extension_graph)");
    ex::npu_context npu_fp32(ex::npu_precision::fp32, false);
    ex::npu_context npu_fp16(ex::npu_precision::fp16, false);
    const auto& info = npu_fp32.info();
    utils::console("  NPU available = {}, name = {}, vendor = 0x{:x}, dev = 0x{:x}, clock = {} MHz, VCL = {}.{}\n",
        info.available, info.name, info.vendor_id, info.device_id, info.clock_mhz,
        info.compiler_major, info.compiler_minor).wait();

    if (!npu_fp32.available()) {
        utils::console("  [info] 当前进程环境未暴露 Intel NPU 设备，验证 CPU 回退通道\n").wait();
        ex::npu_context fallback_ctx(ex::npu_precision::fp32, true);
        np::Mat<float> A(std::array<std::size_t, 2>{16, 16}, 1.0f);
        np::Mat<float> B(std::array<std::size_t, 2>{16, 16}, 2.0f);
        np::Mat<float> C = A.matmul(fallback_ctx.get_scheduler(), B);
        aver::verify(std::abs(C.dense_data[0] - 32.0f) < 1e-4f, "NPU 不可用时回退 CPU 调度器正确计算");
        return;
    }

    aver::verify(info.vendor_id == 0x8086u, "Intel NPU vendor_id == 0x8086");
    aver::verify(info.compiler_major >= 7, "Intel NPU VCL 编译器版本 >= 7");

    // 1. FP32 MatMul via Mat::matmul(npu_scheduler, rhs) & execute_matmul
    constexpr std::size_t M = 64, K = 64, N = 64;
    np::Mat<float> A(std::array<std::size_t, 2>{M, K}, 0.0f);
    np::Mat<float> B(std::array<std::size_t, 2>{K, N}, 0.0f);
    for (std::size_t i = 0; i < M * K; ++i) A.dense_data[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
    for (std::size_t i = 0; i < K * N; ++i) B.dense_data[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f;

    np::Mat<float> C_ref = A.matmul(ex::default_cpu_scheduler(), B);
    np::Mat<float> C_npu32 = A.matmul(npu_fp32.get_scheduler(), B);
    float max_err32 = 0.0f;
    for (std::size_t i = 0; i < M * N; ++i) max_err32 = std::max(max_err32, std::abs(C_npu32.dense_data[i] - C_ref.dense_data[i]));
    utils::console("  Intel NPU FP32 64x64 MatMul max_err = {:.6g}\n", max_err32).wait();
    aver::verify(max_err32 < 1e-4f, "Intel NPU FP32 MatMul 与 CPU 参考一致 (max_err < 1e-4)");

    // 2. FP16 MatMul on Intel NPU
    np::Mat<float> C_npu16 = A.matmul(npu_fp16.get_scheduler(), B);
    float max_err16 = 0.0f;
    for (std::size_t i = 0; i < M * N; ++i) max_err16 = std::max(max_err16, std::abs(C_npu16.dense_data[i] - C_ref.dense_data[i]));
    utils::console("  Intel NPU FP16 64x64 MatMul max_err = {:.6g}\n", max_err16).wait();
    aver::verify(max_err16 < 5e-2f, "Intel NPU FP16 MatMul 与 CPU 参考在半精度范围内一致");

    // 3. Intel NPU Elementwise (Add / Sub / Mul / Div)
    constexpr std::size_t EN = 1024;
    std::vector<float> ea(EN), eb(EN), ec(EN);
    for (std::size_t i = 0; i < EN; ++i) {
        ea[i] = static_cast<float>(i % 17) + 1.5f;
        eb[i] = static_cast<float>(i % 13) + 2.0f;
    }
    auto check_ew = [&](ex::elementwise_op op, auto ref_fn, const char* msg, float tol = 1e-4f) {
        const auto kind = ex::execute_elementwise(npu_fp32.get_scheduler(), op, ea.data(), eb.data(), ec.data(), EN);
        aver::verify(kind == ex::backend_kind::npu, msg);
        float err = 0.0f;
        for (std::size_t i = 0; i < EN; ++i) err = std::max(err, std::abs(ec[i] - ref_fn(ea[i], eb[i])));
        utils::console("  {} max_err = {:.6g}\n", std::string_view(msg), err).wait();
        aver::verify(err < tol, msg);
    };
    check_ew(ex::elementwise_op::add, [](float a, float b) { return a + b; }, "Intel NPU Add 正确执行", 1e-4f);
    check_ew(ex::elementwise_op::sub, [](float a, float b) { return a - b; }, "Intel NPU Sub 正确执行", 1e-4f);
    check_ew(ex::elementwise_op::mul, [](float a, float b) { return a * b; }, "Intel NPU Mul 正确执行", 1e-4f);
    check_ew(ex::elementwise_op::div, [](float a, float b) { return a / b; }, "Intel NPU Div 正确执行", 5e-3f);
    utils::console("  Intel NPU Elementwise Add/Sub/Mul/Div 全部验证通过\n").wait();

    // 4. PIMPL backend_context 自动检测与无 NPU 回退路径验证
    {
        static_assert(ex::scheduler<ex::backend_scheduler>, "backend_scheduler 必须满足 scheduler 概念");
        ex::backend_context auto_ctx(ex::backend_kind::npu, ex::npu_precision::fp16, true);
        aver::verify(auto_ctx.active_backend() == ex::backend_kind::npu && !auto_ctx.using_fallback(),
            "存在 Intel NPU 时 backend_context 默认启用 NPU");
        std::vector<float> out_npu(M * N, 0.0f);
        const auto used_npu = ex::execute_matmul(auto_ctx.get_scheduler(),
            A.dense_data.data(), B.dense_data.data(), out_npu.data(), M, K, N);
        aver::verify(used_npu == ex::backend_kind::npu, "backend_context 在 NPU 可用时执行于 NPU");

        // 模拟无 NPU 机器：自动回退到 CPU AVX2+FMA
        auto& rt = ex::intel_npu_runtime::instance();
        rt.set_force_unavailable_for_test(true);
        aver::verify(!ex::npu_available(), "模拟模式下 npu_available() 返回 false");
        aver::verify(auto_ctx.active_backend() == ex::backend_kind::cpu && auto_ctx.using_fallback(),
            "未检测到 NPU 时 backend_context 自动回退到 CPU");
        std::vector<float> out_fb(M * N, 0.0f);
        const auto used_fb = ex::execute_matmul(auto_ctx.get_scheduler(),
            A.dense_data.data(), B.dense_data.data(), out_fb.data(), M, K, N);
        aver::verify(used_fb == ex::backend_kind::cpu, "未检测到 NPU 时 MatMul 自动回退至 CPU 执行");
        float fb_err = 0.0f;
        for (std::size_t i = 0; i < M * N; ++i) fb_err = std::max(fb_err, std::abs(out_fb[i] - C_ref.dense_data[i]));
        aver::verify(fb_err < 1e-4f, "无 NPU 自动回退 CPU 的 MatMul 精度与参考一致");

        // 禁用回退时应当显式抛出异常
        ex::backend_context strict_ctx(ex::backend_kind::npu, ex::npu_precision::fp32, false);
        bool threw = false;
        try {
            ex::execute_matmul(strict_ctx.get_scheduler(),
                A.dense_data.data(), B.dense_data.data(), out_fb.data(), M, K, N);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        aver::verify(threw, "禁用回退且无 NPU 时显式抛出异常");

        // 恢复真实 Intel NPU 状态
        rt.set_force_unavailable_for_test(false);
        aver::verify(ex::npu_available(), "恢复后 Intel NPU 重新可用");
        utils::console("  PIMPL backend_context 自动探测与无 NPU 回退 CPU 验证通过\n").wait();
    }
}

void test_bugfix_regressions() {
    log_title("核心库 / 兼容层 / CMA-ES Bug 修复回归测试");

    // 1. parallel_reduce_chunks 串行分支不再重复叠加 init
    const double red = np::parallel_reduce_chunks<double>(16, 1000, 10.0,
        [](std::size_t b, std::size_t e) {
            double s = 0.0;
            for (std::size_t i = b; i < e; ++i) s += 1.0;
            return s;
        });
    aver::verify(std::abs(red - 26.0) < 1e-12, "parallel_reduce_chunks 串行回退正确累加 init 一次");

    // 2. Mat::inv 部分主元消元（零主对角线置换矩阵）
    np::Mat<double> perm = { { 0.0, 1.0 }, { 1.0, 0.0 } };
    np::Mat<double> perm_inv = perm.inv();
    aver::verify(std::abs(perm_inv.dense_data[0]) < 1e-12 && std::abs(perm_inv.dense_data[1] - 1.0) < 1e-12 &&
                 std::abs(perm_inv.dense_data[2] - 1.0) < 1e-12 && std::abs(perm_inv.dense_data[3]) < 1e-12,
        "Mat::inv 支持零主对角线矩阵的部分主元消元");

    // 3. 稀疏矩阵 transpose 正确转置 CSR
    np::Mat<double> sp = { { 1.0, 0.0, 2.0 }, { 0.0, 3.0, 0.0 } };
    sp.to_sparse();
    np::Mat<double> sp_t = sp.transpose();
    sp_t.to_dense();
    aver::verify(sp_t.shape[0] == 3 && sp_t.shape[1] == 2 && sp_t.dense_data[0] == 1.0 &&
                 sp_t.dense_data[3] == 3.0 && sp_t.dense_data[4] == 2.0,
        "稀疏矩阵 transpose 正确生成 3x2 转置矩阵");

    // 4. Mat::arange 空范围与负步长
    auto ar_empty = np::Mat<double>::arange(5.0, 1.0, 1.0);
    aver::verify(ar_empty.size() == 0, "arange(5, 1, +1) 返回空矩阵");
    auto ar_neg = np::Mat<double>::arange(5.0, 1.0, -2.0);
    aver::verify(ar_neg.size() == 2 && ar_neg[0] == 5.0 && ar_neg[1] == 3.0, "arange(5, 1, -2) 正确生成 [5, 3]");

    // 5. Mat::matmul_into 输出别名安全 (A = A * B)
    np::Mat<double> alias_a = { { 1.0, 2.0 }, { 3.0, 4.0 } };
    np::Mat<double> alias_b = { { 2.0, 0.0 }, { 1.0, 2.0 } };
    alias_a.matmul_into(alias_b, alias_a);
    aver::verify(alias_a.dense_data[0] == 4.0 && alias_a.dense_data[1] == 4.0 &&
                 alias_a.dense_data[2] == 10.0 && alias_a.dense_data[3] == 8.0,
        "matmul_into(&A, B, &A) 别名写回不破坏输入");

    // 6. eigen_selfadjoint_exact 无序对角矩阵快速路径排序正确
    np::Mat<double> diag_m = { { 5.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 3.0 } };
    auto eig = np::eigen_selfadjoint_exact(diag_m);
    aver::verify(eig.values[0] == 1.0 && eig.values[1] == 3.0 && eig.values[2] == 5.0,
        "eigen_selfadjoint_exact 对角快路径按升序排列特征值");

    // 7. compat::roll 负偏移 + ifftshift 奇数长度可逆
    np::Mat<double> odd = { 0.0, 1.0, 2.0, 3.0, 4.0 };
    auto rolled = np::compat::roll(odd, -1);
    aver::verify(rolled[0] == 1.0 && rolled[4] == 0.0, "compat::roll 支持负偏移");
    auto shifted = np::compat::ifftshift(np::compat::fftshift(odd));
    aver::verify(shifted[0] == 0.0 && shifted[2] == 2.0 && shifted[4] == 4.0, "ifftshift(fftshift(odd)) == odd");

    // 8. compat::polydiv 余式保留低阶尾项
    np::Mat<double> p_num = { 1.0, 0.0, 1.0 }; // x^2 + 1
    np::Mat<double> p_den = { 1.0, 0.0 };      // x
    auto [q, r] = np::compat::polydiv(p_num, p_den);
    aver::verify(q.size() == 2 && std::abs(q[0] - 1.0) < 1e-12 && std::abs(r[0] - 1.0) < 1e-12,
        "compat::polydiv 正确保留余式常数项");

    // 9. compat::roots 非首一 + 前导零多项式
    np::Mat<double> non_monic = { 0.0, 2.0, -6.0, 4.0 }; // 2x^2 - 6x + 4 = 2(x-1)(x-2)
    auto rts = np::compat::roots(non_monic);
    aver::verify(rts.size() == 2, "compat::roots 正确去除前导零并归一化非首一多项式");

    // 10. compat::digitize right=true/false
    np::Mat<double> vals = { 1.0, 2.0 };
    np::Mat<double> bins = { 1.0, 2.0, 3.0 };
    auto d_left = np::compat::digitize(vals, bins, false);
    auto d_right = np::compat::digitize(vals, bins, true);
    aver::verify(d_left[0] == 1 && d_left[1] == 2 && d_right[0] == 0 && d_right[1] == 1,
        "compat::digitize right=false/true 与 NumPy 一致");

    // 11. compat::norm p-norm & +/-inf
    np::Mat<double> nv = { -3.0, 4.0 };
    aver::verify(std::abs(np::compat::norm(nv, 1.0) - 7.0) < 1e-12, "compat::norm L1 正确");
    aver::verify(std::abs(np::compat::norm(nv, 2.0) - 5.0) < 1e-12, "compat::norm L2 正确");
    aver::verify(std::abs(np::compat::norm(nv, std::numeric_limits<double>::infinity()) - 4.0) < 1e-12,
        "compat::norm +inf 正确");
    aver::verify(std::abs(np::compat::norm(nv, -std::numeric_limits<double>::infinity()) - 3.0) < 1e-12,
        "compat::norm -inf 正确");

    // 12. libcmaes::errstats::optimize_vpk 编译与运行验证
    libcmaes::FitFunc sphere = [](const double* x, const int& n) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += x[i] * x[i];
        return s;
    };
    std::vector<double> x0 = { 1.0, 1.0 };
    libcmaes::CMAParameters<> params(x0, 0.3, 10, 42);
    params.set_max_iter(10);
    auto sol0 = libcmaes::cmaes(sphere, params);
    libcmaes::dVec xvec = sol0.best_candidate().get_x_dvec();
    auto sol_pk = libcmaes::errstats<>::optimize_vpk(sphere, params, sol0, {0}, {0.5}, xvec);
    aver::verify(sol_pk.fevals() > 0, "libcmaes::errstats::optimize_vpk 正常编译并运行");

    utils::console("  全部 12 项 Bug 回归测试通过\n").wait();
}

} // namespace

int main() {
    utils::console("===== C++26 execution / Intel NPU / Bug 回归测试开始 =====\n").wait();
    test_p2300_concepts_and_pipelines();
    test_cpu_gemm_microkernels();
    test_intel_npu_hardware();
    test_bugfix_regressions();
    utils::console("\n===== 全部测试通过 =====\n").wait();
    return 0;
}
