module;

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

module np;
import std;

namespace np::execution {

// ============================================================================
// PIMPL: Intel NPU Level Zero 运行时实现（严格隐藏 Win32 / Level Zero ABI）
// ============================================================================

struct intel_npu_runtime::impl {
    using ze_result_t = std::uint32_t;
    struct ze_driver_t; using ze_driver_handle_t = ze_driver_t*;
    struct ze_device_t; using ze_device_handle_t = ze_device_t*;
    struct ze_context_t; using ze_context_handle_t = ze_context_t*;
    struct ze_cmd_queue_t; using ze_command_queue_handle_t = ze_cmd_queue_t*;
    struct ze_cmd_list_t; using ze_command_list_handle_t = ze_cmd_list_t*;
    struct ze_fence_t; using ze_fence_handle_t = ze_fence_t*;
    struct ze_event_t; using ze_event_handle_t = ze_event_t*;
    struct ze_graph_t; using ze_graph_handle_t = ze_graph_t*;
    struct ze_prof_t; using ze_graph_profiling_query_handle_t = ze_prof_t*;

    struct ze_init_driver_type_desc_t { std::uint32_t stype; const void* pNext; std::uint32_t flags; };
    struct ze_context_desc_t { std::uint32_t stype; const void* pNext; std::uint32_t flags; };
    struct ze_command_queue_desc_t {
        std::uint32_t stype; const void* pNext;
        std::uint32_t ordinal; std::uint32_t index; std::uint32_t flags; std::uint32_t mode; std::uint32_t priority;
    };
    struct ze_command_list_desc_t { std::uint32_t stype; const void* pNext; std::uint32_t ordinal; std::uint32_t flags; };
    struct ze_host_mem_alloc_desc_t { std::uint32_t stype; const void* pNext; std::uint32_t flags; };
    struct ze_device_uuid_t { std::uint8_t id[16]; };
    struct ze_device_properties_t {
        std::uint32_t stype; void* pNext;
        std::uint32_t type; std::uint32_t vendorId; std::uint32_t deviceId;
        std::uint32_t flags; std::uint32_t subdeviceId; std::uint32_t coreClockRate;
        std::uint64_t maxMemAllocSize; std::uint32_t maxHardwareContexts;
        std::uint32_t maxCommandQueuePriority; std::uint32_t numThreadsPerEU;
        std::uint32_t physicalEUSimdWidth; std::uint32_t numEUsPerSubslice;
        std::uint32_t numSubslicesPerSlice; std::uint32_t numSlices;
        std::uint64_t timerResolution; std::uint32_t timestampValidBits;
        std::uint32_t kernelTimestampValidBits; ze_device_uuid_t uuid; char name[256];
    };
    struct ze_graph_compiler_version_info_t { std::uint16_t major; std::uint16_t minor; };
    struct ze_device_graph_properties_t {
        std::uint32_t stype; void* pNext;
        std::uint32_t graphExtensionVersion;
        ze_graph_compiler_version_info_t compilerVersion;
        std::uint32_t graphFormatsSupported;
        std::uint32_t maxOVOpsetVersionSupported;
    };
    struct ze_graph_desc_t {
        std::uint32_t stype; const void* pNext;
        std::uint32_t format; std::size_t inputSize; const std::uint8_t* pInput; const char* pBuildFlags;
    };
    struct ze_graph_dditable_ext_t {
        ze_result_t (*pfnCreate)(ze_context_handle_t, ze_device_handle_t, const ze_graph_desc_t*, ze_graph_handle_t*);
        ze_result_t (*pfnDestroy)(ze_graph_handle_t);
        ze_result_t (*pfnGetProperties)(ze_graph_handle_t, void*);
        ze_result_t (*pfnGetArgumentProperties)(ze_graph_handle_t, std::uint32_t, void*);
        ze_result_t (*pfnSetArgumentValue)(ze_graph_handle_t, std::uint32_t, const void*);
        ze_result_t (*pfnAppendGraphInitialize)(ze_command_list_handle_t, ze_graph_handle_t, ze_event_handle_t, std::uint32_t, ze_event_handle_t*);
        ze_result_t (*pfnAppendGraphExecute)(ze_command_list_handle_t, ze_graph_handle_t, ze_graph_profiling_query_handle_t, ze_event_handle_t, std::uint32_t, ze_event_handle_t*);
        ze_result_t (*pfnGetNativeBinary)(ze_graph_handle_t, std::size_t*, std::uint8_t*);
        ze_result_t (*pfnDeviceGetGraphProperties)(ze_device_handle_t, ze_device_graph_properties_t*);
    };

    struct GraphKey {
        std::uint8_t op = 0;   // 0=matmul, 1=add, 2=sub, 3=mul, 4=div
        std::uint8_t prec = 0; // 0=fp32, 1=fp16
        std::uint32_t d0 = 0, d1 = 0, d2 = 0;
        bool operator==(const GraphKey&) const = default;
    };
    struct GraphKeyHash {
        std::size_t operator()(const GraphKey& k) const noexcept {
            std::size_t h = (static_cast<std::size_t>(k.op) << 8) | k.prec;
            h = h * 1315423911ULL ^ k.d0;
            h = h * 1315423911ULL ^ k.d1;
            h = h * 1315423911ULL ^ k.d2;
            return h;
        }
    };

    struct CachedGraph {
        ze_graph_handle_t graph = nullptr;
        ze_command_list_handle_t cmd_list = nullptr;
        void* buf_a = nullptr;
        void* buf_b = nullptr;
        void* buf_c = nullptr;
        std::size_t bytes_a = 0;
        std::size_t bytes_b = 0;
        std::size_t bytes_c = 0;
    };

    device_info info{};
    std::atomic<bool> force_unavailable{false};
    std::mutex mutex;
    void* lib = nullptr;
    ze_driver_handle_t driver = nullptr;
    ze_device_handle_t device = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t init_cmd_list = nullptr;
    ze_graph_dditable_ext_t* gddi = nullptr;
    std::unordered_map<GraphKey, CachedGraph, GraphKeyHash> cache;

    ze_result_t (*zeInitDrivers)(std::uint32_t*, ze_driver_handle_t*, ze_init_driver_type_desc_t*) = nullptr;
    ze_result_t (*zeDeviceGet)(ze_driver_handle_t, std::uint32_t*, ze_device_handle_t*) = nullptr;
    ze_result_t (*zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t*) = nullptr;
    ze_result_t (*zeDriverGetExtensionFunctionAddress)(ze_driver_handle_t, const char*, void**) = nullptr;
    ze_result_t (*zeContextCreate)(ze_driver_handle_t, const ze_context_desc_t*, ze_context_handle_t*) = nullptr;
    ze_result_t (*zeContextDestroy)(ze_context_handle_t) = nullptr;
    ze_result_t (*zeCommandQueueCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*, ze_command_queue_handle_t*) = nullptr;
    ze_result_t (*zeCommandQueueDestroy)(ze_command_queue_handle_t) = nullptr;
    ze_result_t (*zeCommandListCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t*, ze_command_list_handle_t*) = nullptr;
    ze_result_t (*zeCommandListDestroy)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*zeCommandListClose)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*zeCommandListReset)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*zeCommandQueueExecuteCommandLists)(ze_command_queue_handle_t, std::uint32_t, ze_command_list_handle_t*, ze_fence_handle_t) = nullptr;
    ze_result_t (*zeCommandQueueSynchronize)(ze_command_queue_handle_t, std::uint64_t) = nullptr;
    ze_result_t (*zeMemAllocHost)(ze_context_handle_t, const ze_host_mem_alloc_desc_t*, std::size_t, std::size_t, void**) = nullptr;
    ze_result_t (*zeMemFree)(ze_context_handle_t, void*) = nullptr;

    impl() {
        info.kind = backend_kind::npu;
        info.name = "Intel NPU (unavailable)";
        init_level_zero();
    }

    ~impl() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& [k, g] : cache) destroy_cached_graph(g);
        cache.clear();
        if (init_cmd_list && zeCommandListDestroy) zeCommandListDestroy(init_cmd_list);
        if (queue && zeCommandQueueDestroy) zeCommandQueueDestroy(queue);
        if (ctx && zeContextDestroy) zeContextDestroy(ctx);
#if defined(_WIN32)
        if (lib) FreeLibrary(static_cast<HMODULE>(lib));
#endif
    }

    bool is_available() const noexcept {
        return info.available && !force_unavailable.load(std::memory_order_relaxed);
    }

    void destroy_cached_graph(CachedGraph& g) {
        if (g.buf_a && zeMemFree) zeMemFree(ctx, g.buf_a);
        if (g.buf_b && zeMemFree) zeMemFree(ctx, g.buf_b);
        if (g.buf_c && zeMemFree) zeMemFree(ctx, g.buf_c);
        if (g.cmd_list && zeCommandListDestroy) zeCommandListDestroy(g.cmd_list);
        if (g.graph && gddi && gddi->pfnDestroy) gddi->pfnDestroy(g.graph);
        g = CachedGraph{};
    }

    void init_level_zero() {
#if defined(_WIN32)
        HMODULE ze = LoadLibraryW(L"ze_loader.dll");
        if (!ze) return;
        lib = ze;
        auto load = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(ze, name)); };

        zeInitDrivers = reinterpret_cast<decltype(zeInitDrivers)>(load("zeInitDrivers"));
        zeDeviceGet = reinterpret_cast<decltype(zeDeviceGet)>(load("zeDeviceGet"));
        zeDeviceGetProperties = reinterpret_cast<decltype(zeDeviceGetProperties)>(load("zeDeviceGetProperties"));
        zeDriverGetExtensionFunctionAddress = reinterpret_cast<decltype(zeDriverGetExtensionFunctionAddress)>(load("zeDriverGetExtensionFunctionAddress"));
        zeContextCreate = reinterpret_cast<decltype(zeContextCreate)>(load("zeContextCreate"));
        zeContextDestroy = reinterpret_cast<decltype(zeContextDestroy)>(load("zeContextDestroy"));
        zeCommandQueueCreate = reinterpret_cast<decltype(zeCommandQueueCreate)>(load("zeCommandQueueCreate"));
        zeCommandQueueDestroy = reinterpret_cast<decltype(zeCommandQueueDestroy)>(load("zeCommandQueueDestroy"));
        zeCommandListCreate = reinterpret_cast<decltype(zeCommandListCreate)>(load("zeCommandListCreate"));
        zeCommandListDestroy = reinterpret_cast<decltype(zeCommandListDestroy)>(load("zeCommandListDestroy"));
        zeCommandListClose = reinterpret_cast<decltype(zeCommandListClose)>(load("zeCommandListClose"));
        zeCommandListReset = reinterpret_cast<decltype(zeCommandListReset)>(load("zeCommandListReset"));
        zeCommandQueueExecuteCommandLists = reinterpret_cast<decltype(zeCommandQueueExecuteCommandLists)>(load("zeCommandQueueExecuteCommandLists"));
        zeCommandQueueSynchronize = reinterpret_cast<decltype(zeCommandQueueSynchronize)>(load("zeCommandQueueSynchronize"));
        zeMemAllocHost = reinterpret_cast<decltype(zeMemAllocHost)>(load("zeMemAllocHost"));
        zeMemFree = reinterpret_cast<decltype(zeMemFree)>(load("zeMemFree"));

        if (!zeInitDrivers || !zeDeviceGet || !zeDriverGetExtensionFunctionAddress ||
            !zeContextCreate || !zeCommandQueueCreate || !zeCommandListCreate ||
            !zeCommandListClose || !zeCommandListReset ||
            !zeCommandQueueExecuteCommandLists || !zeCommandQueueSynchronize ||
            !zeMemAllocHost || !zeMemFree) {
            return;
        }

        ze_init_driver_type_desc_t idesc{0x00020021u, nullptr, 1u << 1}; // ZE_INIT_DRIVER_TYPE_FLAG_NPU
        std::uint32_t dcount = 1;
        if (zeInitDrivers(&dcount, &driver, &idesc) != 0 || dcount == 0 || !driver) return;

        std::uint32_t dev_count = 1;
        if (zeDeviceGet(driver, &dev_count, &device) != 0 || dev_count == 0 || !device) return;

        for (const char* ext : {"ZE_extension_graph_1_5", "ZE_extension_graph", "ZE_extension_graph_1_2"}) {
            if (zeDriverGetExtensionFunctionAddress(driver, ext, reinterpret_cast<void**>(&gddi)) == 0 && gddi) break;
        }
        if (!gddi || !gddi->pfnCreate || !gddi->pfnDeviceGetGraphProperties) return;

        ze_device_properties_t props{};
        props.stype = 0x1;
        if (zeDeviceGetProperties && zeDeviceGetProperties(device, &props) == 0) {
            info.name = props.name[0] ? std::string(props.name) : std::string("Intel NPU");
            info.vendor_id = props.vendorId;
            info.device_id = props.deviceId;
            info.clock_mhz = props.coreClockRate > 100000u ? props.coreClockRate / 1000000u : props.coreClockRate;
            info.max_alloc_bytes = props.maxMemAllocSize;
        }

        ze_device_graph_properties_t dgp{};
        dgp.stype = 0x1;
        if (gddi->pfnDeviceGetGraphProperties(device, &dgp) != 0) return;
        info.compiler_major = dgp.compilerVersion.major;
        info.compiler_minor = dgp.compilerVersion.minor;

        ze_context_desc_t cdesc{0x16, nullptr, 0};
        if (zeContextCreate(driver, &cdesc, &ctx) != 0 || !ctx) return;
        ze_command_queue_desc_t qdesc{0x18, nullptr, 0, 0, 0, 0, 0};
        if (zeCommandQueueCreate(ctx, device, &qdesc, &queue) != 0 || !queue) return;
        ze_command_list_desc_t ldesc{0x19, nullptr, 0, 0};
        if (zeCommandListCreate(ctx, device, &ldesc, &init_cmd_list) != 0 || !init_cmd_list) return;

        info.available = true;
#endif
    }

    std::vector<std::uint8_t> pack_ngraph_lite(const std::string& xml) const {
        std::vector<std::uint8_t> buf;
        buf.reserve(24 + xml.size());
        auto push = [&](const void* p, std::size_t sz) {
            const auto* b = static_cast<const std::uint8_t*>(p);
            buf.insert(buf.end(), b, b + sz);
        };
        const std::uint16_t maj = info.compiler_major;
        const std::uint16_t min = info.compiler_minor;
        const std::uint32_t num_data = 2;
        const std::uint64_t xml_size = static_cast<std::uint64_t>(xml.size());
        const std::uint64_t weights_size = 0;
        push(&maj, sizeof(maj));
        push(&min, sizeof(min));
        push(&num_data, sizeof(num_data));
        push(&xml_size, sizeof(xml_size));
        push(xml.data(), xml.size());
        push(&weights_size, sizeof(weights_size));
        return buf;
    }

    CachedGraph* compile_and_cache(const GraphKey& key, const std::string& xml, const char* flags,
        std::size_t bytes_a, std::size_t bytes_b, std::size_t bytes_c) {
        auto ir = pack_ngraph_lite(xml);
        ze_graph_desc_t gd{2, nullptr, 2, ir.size(), ir.data(), flags};
        CachedGraph cg{};
        cg.bytes_a = bytes_a;
        cg.bytes_b = bytes_b;
        cg.bytes_c = bytes_c;

        if (gddi->pfnCreate(ctx, device, &gd, &cg.graph) != 0 || !cg.graph) return nullptr;

        if (zeCommandListReset(init_cmd_list) != 0 ||
            gddi->pfnAppendGraphInitialize(init_cmd_list, cg.graph, nullptr, 0, nullptr) != 0 ||
            zeCommandListClose(init_cmd_list) != 0 ||
            zeCommandQueueExecuteCommandLists(queue, 1, &init_cmd_list, nullptr) != 0 ||
            zeCommandQueueSynchronize(queue, ~std::uint64_t{0}) != 0) {
            destroy_cached_graph(cg);
            return nullptr;
        }

        ze_host_mem_alloc_desc_t md{0x1b, nullptr, 0};
        if (zeMemAllocHost(ctx, &md, bytes_a, 4096, &cg.buf_a) != 0 ||
            zeMemAllocHost(ctx, &md, bytes_b, 4096, &cg.buf_b) != 0 ||
            zeMemAllocHost(ctx, &md, bytes_c, 4096, &cg.buf_c) != 0) {
            destroy_cached_graph(cg);
            return nullptr;
        }

        ze_command_list_desc_t ldesc{0x19, nullptr, 0, 0};
        if (zeCommandListCreate(ctx, device, &ldesc, &cg.cmd_list) != 0 || !cg.cmd_list) {
            destroy_cached_graph(cg);
            return nullptr;
        }
        if (gddi->pfnSetArgumentValue(cg.graph, 0, cg.buf_a) != 0 ||
            gddi->pfnSetArgumentValue(cg.graph, 1, cg.buf_b) != 0 ||
            gddi->pfnSetArgumentValue(cg.graph, 2, cg.buf_c) != 0 ||
            gddi->pfnAppendGraphExecute(cg.cmd_list, cg.graph, nullptr, nullptr, 0, nullptr) != 0 ||
            zeCommandListClose(cg.cmd_list) != 0) {
            destroy_cached_graph(cg);
            return nullptr;
        }

        if (cache.size() >= 32) {
            auto victim = cache.begin();
            destroy_cached_graph(victim->second);
            cache.erase(victim);
        }
        auto [it, _] = cache.emplace(key, cg);
        return &it->second;
    }

    CachedGraph* get_or_compile_matmul(const GraphKey& key, std::uint32_t M, std::uint32_t K, std::uint32_t N, bool fp16) {
        if (auto it = cache.find(key); it != cache.end()) return &it->second;
        const std::string et = fp16 ? "f16" : "f32";
        const std::string pr = fp16 ? "FP16" : "FP32";
        const std::string xml = std::format(
            "<?xml version=\"1.0\"?>\n"
            "<net name=\"np_mm\" version=\"11\">\n"
            "  <layers>\n"
            "    <layer id=\"0\" name=\"A\" type=\"Parameter\" version=\"opset1\">\n"
            "      <data shape=\"{},{}\" element_type=\"{}\"/>\n"
            "      <output><port id=\"0\" precision=\"{}\" names=\"A\"><dim>{}</dim><dim>{}</dim></port></output>\n"
            "    </layer>\n"
            "    <layer id=\"1\" name=\"B\" type=\"Parameter\" version=\"opset1\">\n"
            "      <data shape=\"{},{}\" element_type=\"{}\"/>\n"
            "      <output><port id=\"0\" precision=\"{}\" names=\"B\"><dim>{}</dim><dim>{}</dim></port></output>\n"
            "    </layer>\n"
            "    <layer id=\"2\" name=\"MM\" type=\"MatMul\" version=\"opset1\">\n"
            "      <data transpose_a=\"false\" transpose_b=\"false\"/>\n"
            "      <input>\n"
            "        <port id=\"0\" precision=\"{}\"><dim>{}</dim><dim>{}</dim></port>\n"
            "        <port id=\"1\" precision=\"{}\"><dim>{}</dim><dim>{}</dim></port>\n"
            "      </input>\n"
            "      <output><port id=\"2\" precision=\"{}\" names=\"C\"><dim>{}</dim><dim>{}</dim></port></output>\n"
            "    </layer>\n"
            "    <layer id=\"3\" name=\"C\" type=\"Result\" version=\"opset1\">\n"
            "      <input><port id=\"0\" precision=\"{}\"><dim>{}</dim><dim>{}</dim></port></input>\n"
            "    </layer>\n"
            "  </layers>\n"
            "  <edges>\n"
            "    <edge from-layer=\"0\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/>\n"
            "    <edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"1\"/>\n"
            "    <edge from-layer=\"2\" from-port=\"2\" to-layer=\"3\" to-port=\"0\"/>\n"
            "  </edges>\n"
            "</net>\n",
            M, K, et, pr, M, K,
            K, N, et, pr, K, N,
            pr, M, K, pr, K, N, pr, M, N,
            pr, M, N);

        const char* flags = fp16
            ? "--inputs_precisions=\"A:fp16 B:fp16\" --inputs_layouts=\"A:NC B:NC\" --outputs_precisions=\"C:fp16\" --outputs_layouts=\"C:NC\" --config NPU_COMPILER_TYPE=\"DRIVER\""
            : "--inputs_precisions=\"A:fp32 B:fp32\" --inputs_layouts=\"A:NC B:NC\" --outputs_precisions=\"C:fp32\" --outputs_layouts=\"C:NC\" --config NPU_COMPILER_TYPE=\"DRIVER\"";
        const std::size_t elem_sz = fp16 ? 2u : 4u;
        return compile_and_cache(key, xml, flags,
            static_cast<std::size_t>(M) * K * elem_sz,
            static_cast<std::size_t>(K) * N * elem_sz,
            static_cast<std::size_t>(M) * N * elem_sz);
    }

    CachedGraph* get_or_compile_elementwise(const GraphKey& key, elementwise_op op, std::uint32_t n) {
        if (auto it = cache.find(key); it != cache.end()) return &it->second;
        const char* op_name = "Add";
        switch (op) {
        case elementwise_op::add: op_name = "Add"; break;
        case elementwise_op::sub: op_name = "Subtract"; break;
        case elementwise_op::mul: op_name = "Multiply"; break;
        case elementwise_op::div: op_name = "Divide"; break;
        }
        const std::string xml = std::format(
            "<?xml version=\"1.0\"?>\n"
            "<net name=\"np_ew\" version=\"11\">\n"
            "  <layers>\n"
            "    <layer id=\"0\" name=\"A\" type=\"Parameter\" version=\"opset1\">\n"
            "      <data shape=\"1,{}\" element_type=\"f32\"/>\n"
            "      <output><port id=\"0\" precision=\"FP32\" names=\"A\"><dim>1</dim><dim>{}</dim></port></output>\n"
            "    </layer>\n"
            "    <layer id=\"1\" name=\"B\" type=\"Parameter\" version=\"opset1\">\n"
            "      <data shape=\"1,{}\" element_type=\"f32\"/>\n"
            "      <output><port id=\"0\" precision=\"FP32\" names=\"B\"><dim>1</dim><dim>{}</dim></port></output>\n"
            "    </layer>\n"
            "    <layer id=\"2\" name=\"OP\" type=\"{}\" version=\"opset1\">\n"
            "      <data auto_broadcast=\"numpy\"/>\n"
            "      <input>\n"
            "        <port id=\"0\" precision=\"FP32\"><dim>1</dim><dim>{}</dim></port>\n"
            "        <port id=\"1\" precision=\"FP32\"><dim>1</dim><dim>{}</dim></port>\n"
            "      </input>\n"
            "      <output><port id=\"2\" precision=\"FP32\" names=\"C\"><dim>1</dim><dim>{}</dim></port></output>\n"
            "    </layer>\n"
            "    <layer id=\"3\" name=\"C\" type=\"Result\" version=\"opset1\">\n"
            "      <input><port id=\"0\" precision=\"FP32\"><dim>1</dim><dim>{}</dim></port></input>\n"
            "    </layer>\n"
            "  </layers>\n"
            "  <edges>\n"
            "    <edge from-layer=\"0\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/>\n"
            "    <edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"1\"/>\n"
            "    <edge from-layer=\"2\" from-port=\"2\" to-layer=\"3\" to-port=\"0\"/>\n"
            "  </edges>\n"
            "</net>\n",
            n, n, n, n, op_name, n, n, n, n);

        const char* flags = "--inputs_precisions=\"A:fp32 B:fp32\" --inputs_layouts=\"A:NC B:NC\" --outputs_precisions=\"C:fp32\" --outputs_layouts=\"C:NC\" --config NPU_COMPILER_TYPE=\"DRIVER\"";
        const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
        return compile_and_cache(key, xml, flags, bytes, bytes, bytes);
    }
};

struct intel_npu_runtime::pinned_matmul_session::impl {
    intel_npu_runtime::impl::CachedGraph* entry = nullptr;
    bool fp16 = false;
};

intel_npu_runtime::pinned_matmul_session::pinned_matmul_session() noexcept = default;
intel_npu_runtime::pinned_matmul_session::pinned_matmul_session(std::unique_ptr<impl> p) noexcept : _p(std::move(p)) {}
intel_npu_runtime::pinned_matmul_session::~pinned_matmul_session() = default;
intel_npu_runtime::pinned_matmul_session::pinned_matmul_session(pinned_matmul_session&&) noexcept = default;
intel_npu_runtime::pinned_matmul_session& intel_npu_runtime::pinned_matmul_session::operator=(pinned_matmul_session&&) noexcept = default;

bool intel_npu_runtime::pinned_matmul_session::valid() const noexcept { return _p && _p->entry != nullptr; }
bool intel_npu_runtime::pinned_matmul_session::is_fp16() const noexcept { return _p && _p->fp16; }
void* intel_npu_runtime::pinned_matmul_session::a_ptr() const noexcept { return valid() ? _p->entry->buf_a : nullptr; }
void* intel_npu_runtime::pinned_matmul_session::b_ptr() const noexcept { return valid() ? _p->entry->buf_b : nullptr; }
void* intel_npu_runtime::pinned_matmul_session::c_ptr() const noexcept { return valid() ? _p->entry->buf_c : nullptr; }

intel_npu_runtime::intel_npu_runtime() : _impl(std::make_unique<impl>()) {}
intel_npu_runtime::~intel_npu_runtime() = default;

intel_npu_runtime& intel_npu_runtime::instance() {
    static intel_npu_runtime rt;
    return rt;
}

bool intel_npu_runtime::available() const noexcept { return _impl && _impl->is_available(); }

const device_info& intel_npu_runtime::info() const noexcept {
    static const device_info unavailable_info{backend_kind::npu, false, "Intel NPU (unavailable)", 0, 0, 0, 0, 0, 0};
    if (!_impl || !_impl->is_available()) return unavailable_info;
    return _impl->info;
}

void intel_npu_runtime::set_force_unavailable_for_test(bool force) noexcept {
    if (_impl) _impl->force_unavailable.store(force, std::memory_order_relaxed);
}

bool intel_npu_runtime::is_force_unavailable() const noexcept {
    return _impl && _impl->force_unavailable.load(std::memory_order_relaxed);
}

bool intel_npu_runtime::run_matmul_f32(const float* A, const float* B, float* C,
    std::uint32_t M, std::uint32_t K, std::uint32_t N, npu_precision prec) {
    if (!_impl || !_impl->is_available() || M == 0 || K == 0 || N == 0) return false;
    std::lock_guard<std::mutex> lock(_impl->mutex);
    const bool fp16 = (prec == npu_precision::fp16);
    impl::GraphKey key{0, static_cast<std::uint8_t>(prec), M, K, N};
    auto* entry = _impl->get_or_compile_matmul(key, M, K, N, fp16);
    if (!entry) return false;

    const std::size_t elems_a = static_cast<std::size_t>(M) * K;
    const std::size_t elems_b = static_cast<std::size_t>(K) * N;
    const std::size_t elems_c = static_cast<std::size_t>(M) * N;

    if (fp16) {
        convert_f32_to_f16_bulk(A, static_cast<std::uint16_t*>(entry->buf_a), elems_a);
        convert_f32_to_f16_bulk(B, static_cast<std::uint16_t*>(entry->buf_b), elems_b);
    } else {
        std::memcpy(entry->buf_a, A, elems_a * sizeof(float));
        std::memcpy(entry->buf_b, B, elems_b * sizeof(float));
    }

    if (_impl->zeCommandQueueExecuteCommandLists(_impl->queue, 1, &entry->cmd_list, nullptr) != 0) return false;
    if (_impl->zeCommandQueueSynchronize(_impl->queue, ~std::uint64_t{0}) != 0) return false;

    if (fp16) {
        convert_f16_to_f32_bulk(static_cast<const std::uint16_t*>(entry->buf_c), C, elems_c);
    } else {
        std::memcpy(C, entry->buf_c, elems_c * sizeof(float));
    }
    return true;
}

bool intel_npu_runtime::run_matmul_f16_raw(const std::uint16_t* A, const std::uint16_t* B, std::uint16_t* C,
    std::uint32_t M, std::uint32_t K, std::uint32_t N) {
    if (!_impl || !_impl->is_available() || M == 0 || K == 0 || N == 0) return false;
    std::lock_guard<std::mutex> lock(_impl->mutex);
    impl::GraphKey key{0, static_cast<std::uint8_t>(npu_precision::fp16), M, K, N};
    auto* entry = _impl->get_or_compile_matmul(key, M, K, N, true);
    if (!entry) return false;
    std::memcpy(entry->buf_a, A, entry->bytes_a);
    std::memcpy(entry->buf_b, B, entry->bytes_b);
    if (_impl->zeCommandQueueExecuteCommandLists(_impl->queue, 1, &entry->cmd_list, nullptr) != 0) return false;
    if (_impl->zeCommandQueueSynchronize(_impl->queue, ~std::uint64_t{0}) != 0) return false;
    std::memcpy(C, entry->buf_c, entry->bytes_c);
    return true;
}

intel_npu_runtime::pinned_matmul_session intel_npu_runtime::prepare_matmul_session(
    std::uint32_t M, std::uint32_t K, std::uint32_t N, npu_precision prec) {
    if (!_impl || !_impl->is_available() || M == 0 || K == 0 || N == 0) return {};
    std::lock_guard<std::mutex> lock(_impl->mutex);
    const bool fp16 = (prec == npu_precision::fp16);
    impl::GraphKey key{0, static_cast<std::uint8_t>(prec), M, K, N};
    auto* entry = _impl->get_or_compile_matmul(key, M, K, N, fp16);
    if (!entry) return {};
    auto p = std::make_unique<pinned_matmul_session::impl>();
    p->entry = entry;
    p->fp16 = fp16;
    return pinned_matmul_session{std::move(p)};
}

bool intel_npu_runtime::execute_session(const pinned_matmul_session& session) {
    if (!_impl || !_impl->is_available() || !session.valid()) return false;
    std::lock_guard<std::mutex> lock(_impl->mutex);
    auto* entry = session.raw()->entry;
    if (_impl->zeCommandQueueExecuteCommandLists(_impl->queue, 1, &entry->cmd_list, nullptr) != 0) return false;
    return _impl->zeCommandQueueSynchronize(_impl->queue, ~std::uint64_t{0}) == 0;
}

bool intel_npu_runtime::run_elementwise_f32(elementwise_op op, const float* A, const float* B, float* C, std::uint32_t n) {
    if (!_impl || !_impl->is_available() || n == 0) return false;
    std::lock_guard<std::mutex> lock(_impl->mutex);
    impl::GraphKey key{static_cast<std::uint8_t>(static_cast<std::uint8_t>(op) + 1), 0, n, 1, 1};
    auto* entry = _impl->get_or_compile_elementwise(key, op, n);
    if (!entry) return false;
    std::memcpy(entry->buf_a, A, entry->bytes_a);
    std::memcpy(entry->buf_b, B, entry->bytes_b);
    if (_impl->zeCommandQueueExecuteCommandLists(_impl->queue, 1, &entry->cmd_list, nullptr) != 0) return false;
    if (_impl->zeCommandQueueSynchronize(_impl->queue, ~std::uint64_t{0}) != 0) return false;
    std::memcpy(C, entry->buf_c, entry->bytes_c);
    return true;
}

// ============================================================================
// PIMPL: npu_context & backend_context（自动探测硬件 + 无 NPU 自动回退 CPU）
// ============================================================================

struct npu_context::impl {
    npu_precision precision = npu_precision::fp32;
    bool fallback_to_cpu = true;
};

npu_context::npu_context(npu_precision prec, bool fallback_to_cpu)
    : _impl(std::make_unique<impl>(impl{prec, fallback_to_cpu})) {}
npu_context::~npu_context() = default;
npu_context::npu_context(npu_context&&) noexcept = default;
npu_context& npu_context::operator=(npu_context&&) noexcept = default;

npu_scheduler npu_context::get_scheduler() const noexcept {
    return npu_scheduler{_impl->precision, _impl->fallback_to_cpu};
}
bool npu_context::available() const noexcept { return intel_npu_runtime::instance().available(); }
backend_kind npu_context::active_backend() const noexcept {
    if (available()) return backend_kind::npu;
    return _impl->fallback_to_cpu ? backend_kind::cpu : backend_kind::npu;
}
bool npu_context::using_fallback() const noexcept { return !available() && _impl->fallback_to_cpu; }
const device_info& npu_context::info() const noexcept { return intel_npu_runtime::instance().info(); }

struct backend_context::impl {
    backend_kind preferred = backend_kind::npu;
    npu_precision precision = npu_precision::fp16;
    bool fallback_to_cpu = true;
};

backend_context::backend_context(backend_kind preferred, npu_precision prec, bool allow_cpu_fallback)
    : _impl(std::make_unique<impl>(impl{preferred, prec, allow_cpu_fallback})) {}
backend_context::~backend_context() = default;
backend_context::backend_context(backend_context&&) noexcept = default;
backend_context& backend_context::operator=(backend_context&&) noexcept = default;

backend_kind backend_context::preferred_backend() const noexcept { return _impl->preferred; }
bool backend_context::allow_cpu_fallback() const noexcept { return _impl->fallback_to_cpu; }
npu_precision backend_context::precision() const noexcept { return _impl->precision; }

backend_kind backend_context::active_backend() const noexcept {
    if (_impl->preferred == backend_kind::npu) {
        if (intel_npu_runtime::instance().available()) return backend_kind::npu;
        return _impl->fallback_to_cpu ? backend_kind::cpu : backend_kind::npu;
    }
    if (_impl->preferred == backend_kind::gpu) {
        return _impl->fallback_to_cpu ? backend_kind::cpu : backend_kind::gpu;
    }
    return backend_kind::cpu;
}

bool backend_context::using_fallback() const noexcept {
    return active_backend() != _impl->preferred;
}

device_info backend_context::info() const {
    const auto active = active_backend();
    if (active == backend_kind::npu) return intel_npu_runtime::instance().info();
    if (active == backend_kind::gpu) return gpu_context{}.info();
    return cpu_context{}.info();
}

backend_scheduler backend_context::get_scheduler() const noexcept {
    return backend_scheduler{_impl->preferred, _impl->precision, _impl->fallback_to_cpu};
}

} // namespace np::execution
