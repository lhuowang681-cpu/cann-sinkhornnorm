// Independent validation host. Candidate computation is sinkhornnorm::Launch.
// One persistent process handles cases; all input/reference work is outside events.
#include <acl/acl.h>
#include "tiling/platform/platform_ascendc.h"
#include "sinkhornnorm.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void Check(aclError code, const char* operation) {
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": aclError=" + std::to_string(code));
    }
}
#define ACL(call) Check((call), #call)

struct Buffer {
    static constexpr size_t guard = 64;
    size_t bytes;
    uint8_t* base = nullptr;
    std::vector<uint8_t> host;
    explicit Buffer(size_t count) : bytes(count), host(count + 2 * guard, 0xa5) {
        ACL(aclrtMalloc(reinterpret_cast<void**>(&base), host.size(), ACL_MEM_MALLOC_HUGE_FIRST));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (base) aclrtFree(base); }
    float* data() { return reinterpret_cast<float*>(base + guard); }
    void put() { ACL(aclrtMemcpy(base, host.size(), host.data(), host.size(), ACL_MEMCPY_HOST_TO_DEVICE)); }
    void get() { ACL(aclrtMemcpy(host.data(), host.size(), base, host.size(), ACL_MEMCPY_DEVICE_TO_HOST)); }
    void poison() {
        std::fill(host.begin(), host.end(), 0xa5);
        const uint32_t nan = 0x7fc0a5a5;
        for (size_t offset = guard; offset < guard + bytes; offset += 4) {
            std::memcpy(host.data() + offset, &nan, 4);
        }
        put();
    }
    bool guards() const {
        for (size_t i = 0; i < guard; ++i) {
            if (host[i] != 0xa5 || host[guard + bytes + i] != 0xa5) return false;
        }
        return true;
    }
    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f || static_cast<size_t>(f.tellg()) != bytes) throw std::runtime_error("input byte length: " + path);
        f.seekg(0);
        std::fill(host.begin(), host.end(), 0xa5);
        f.read(reinterpret_cast<char*>(host.data() + guard), bytes);
        if (!f) throw std::runtime_error("input read failed");
        put();
    }
    void save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(host.data() + guard), bytes);
        if (!f) throw std::runtime_error("output write failed");
    }
};

struct Runtime {
    int logical = -1;
    uint32_t physical;
    aclrtStream stream = nullptr;
    sinkhornnorm::DeviceResources resources{};
    uint64_t launches = 0;
    explicit Runtime(uint32_t expected) : physical(expected) {
        const char* lock = std::getenv("CANN_NPU_LOCK_DEVICE");
        if (!lock || std::stoul(lock) != physical) throw std::runtime_error("physical device lock is required");
        ACL(aclInit(nullptr));
        uint32_t count = 0;
        ACL(aclrtGetDeviceCount(&count));
        for (uint32_t i = 0; i < count; ++i) {
            int32_t id = -1;
            if (aclrtGetPhyDevIdByLogicDevId(static_cast<int32_t>(i), &id) == ACL_SUCCESS
                    && id == static_cast<int32_t>(physical)) logical = static_cast<int>(i);
        }
        if (logical < 0) throw std::runtime_error("requested physical device is not visible");
        ACL(aclrtSetDevice(logical));
        int32_t confirmed = -1;
        ACL(aclrtGetPhyDevIdByLogicDevId(logical, &confirmed));
        if (confirmed != static_cast<int32_t>(physical)) throw std::runtime_error("physical device mapping changed");
        int64_t cores = 0, ub = 0;
        ACL(aclrtGetDeviceInfo(logical, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores));
        ACL(aclrtGetDeviceInfo(logical, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ub));
        const int64_t runtimeUb = ub;
        // Some driver/ACL combinations return success but zero for the newer
        // UBUF attribute. Query the installed SDK for the ACTUAL runtime SoC.
        // Core count remains the runtime's available count (not the SKU total).
        if (ub == 0) {
            auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
            if (!platform) throw std::runtime_error("SDK platform lookup failed");
            uint64_t bytes = 0;
            platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, bytes);
            ub = static_cast<int64_t>(bytes);
        }
        if (cores <= 0 || ub <= 0) throw std::runtime_error("invalid device resources");
        const int64_t physicalCores = cores;
        // Optional laboratory resource constraint. It affects only this host
        // runner, never the exported kernel or the official platform source.
        if (const char* requested = std::getenv("CANN_TEST_AVAILABLE_CORES")) {
            const uint64_t constrained = std::stoull(requested);
            if (constrained == 0 || constrained > static_cast<uint64_t>(physicalCores))
                throw std::runtime_error("test core constraint exceeds actual resources");
            cores = static_cast<int64_t>(constrained);
        }
        resources = {static_cast<uint32_t>(cores), static_cast<uint64_t>(ub)};
        ACL(aclrtCreateStream(&stream));
        size_t freeBytes = 0, totalBytes = 0;
        ACL(aclrtGetMemInfo(ACL_HBM_MEM, &freeBytes, &totalBytes));
        std::cout << "{\"ready\":true,\"protocol\":2,\"logical_device\":" << logical
                  << ",\"physical_device\":" << physical << ",\"vector_cores\":" << cores
                  << ",\"physical_vector_cores\":" << physicalCores
                  << ",\"test_core_constraint\":" << (cores != physicalCores ? "true" : "false")
                  << ",\"ub_bytes\":" << ub << ",\"free_hbm_bytes\":" << freeBytes
                  << ",\"runtime_ub_bytes\":" << runtimeUb
                  << ",\"ub_source\":\"" << (runtimeUb > 0 ? "ACL" : "installed SDK queried by runtime SoC") << "\""
                  << ",\"total_hbm_bytes\":" << totalBytes << ",\"soc\":\"" << aclrtGetSocName()
                  << "\"}" << std::endl;
    }
    ~Runtime() {
        if (stream) aclrtDestroyStream(stream);
        if (logical >= 0) aclrtResetDevice(logical);
        aclFinalize();
    }
    void sync() { ACL(aclrtSynchronizeStreamWithTimeout(stream, 60000)); }
};

static void RunCase(Runtime& runtime, const std::string& line) {
    // Paths are std::quoted, and the caller writes one complete line per request.
    std::istringstream fields(line);
    std::string dir;
    int64_t b, s, h, iters;
    float eps;
    int warmup, calls;
    if (!(fields >> std::quoted(dir) >> b >> s >> h >> iters >> eps >> warmup >> calls)
            || warmup < 0 || calls < 0 || calls > 10000 || warmup > 10000) {
        throw std::runtime_error("invalid runner request");
    }
    std::string mode = "check";
    fields >> mode;
    if (mode != "check" && mode != "time") throw std::runtime_error("invalid runner mode");
    sinkhornnorm::InputSpec spec{b, s, h * (h + 2), true};
    sinkhornnorm::Attributes attrs{h, iters, eps};
    sinkhornnorm::LaunchPlan plan{};
    if (sinkhornnorm::MakePlan(spec, attrs, runtime.resources, plan) != sinkhornnorm::Status::kSuccess) {
        throw std::runtime_error("MakePlan rejected request");
    }
    Buffer input(plan.inputElements * 4), pre(plan.gateElements * 4), post(plan.gateElements * 4), comb(plan.combElements * 4);
    auto launch = [&]() {
        if (sinkhornnorm::Launch(spec, attrs, runtime.resources, runtime.stream, input.data(),
                                pre.data(), post.data(), comb.data()) != sinkhornnorm::Status::kSuccess) {
            throw std::runtime_error("Launch rejected request");
        }
        ++runtime.launches;
    };
    bool guardsOk = true, inputOk = true, repeatOk = true, restoreOk = true;
    auto checkInput = [&](const std::vector<uint8_t>& expected) {
        input.get();
        inputOk = inputOk && (input.host == expected);
    };
    auto fetch = [&]() {
        for (Buffer* out : {&pre, &post, &comb}) {
            out->get();
            guardsOk = guardsOk && out->guards();
        }
    };
    auto poison = [&]() { for (Buffer* out : {&pre, &post, &comb}) out->poison(); };
    auto save = [&](const std::string& prefix) {
        pre.save(dir + "/" + prefix + "pre.bin");
        post.save(dir + "/" + prefix + "post.bin");
        comb.save(dir + "/" + prefix + "comb.bin");
    };
    input.load(dir + "/input.bin");
    const auto originalInput = input.host;
    poison(); launch(); runtime.sync(); fetch(); checkInput(originalInput);
    if (mode == "check") save("");
    const auto preFirst = pre.host, postFirst = post.host, combFirst = comb.host;
    auto equalFirst = [&]() { return pre.host == preFirst && post.host == postFirst && comb.host == combFirst; };
    if (mode == "check") {
        poison(); launch(); runtime.sync(); fetch(); checkInput(originalInput);
        repeatOk = equalFirst();
        // Reuse the SAME device addresses for different contents, then restore input.
        input.load(dir + "/changed.bin");
        const auto changedInput = input.host;
        poison(); launch(); runtime.sync(); fetch(); checkInput(changedInput); save("changed_");
        input.load(dir + "/input.bin");
        poison(); launch(); runtime.sync(); fetch(); checkInput(originalInput);
        restoreOk = equalFirst();
    }
    // Event handles are reused within a sampling block, outside all timed regions.
    aclrtEvent begin = nullptr, end = nullptr;
    if (calls) { ACL(aclrtCreateEvent(&begin)); ACL(aclrtCreateEvent(&end)); }
    for (int i = 0; i < warmup; ++i) launch();
    runtime.sync();
    const uint64_t timedStart = runtime.launches;
    std::vector<float> times;
    for (int i = 0; i < calls; ++i) {
        ACL(aclrtRecordEvent(begin, runtime.stream));
        launch();
        ACL(aclrtRecordEvent(end, runtime.stream));
        runtime.sync();
        float ms = 0;
        ACL(aclrtEventElapsedTime(&ms, begin, end));
        times.push_back(ms * 1000.0F);
    }
    if (calls) { ACL(aclrtDestroyEvent(begin)); ACL(aclrtDestroyEvent(end)); }
    fetch(); checkInput(originalInput);
    restoreOk = restoreOk && equalFirst();
    if (mode == "time") save("");
    std::cout << std::boolalpha << std::setprecision(9)
              << "{\"ok\":true,\"mode\":\"" << mode << "\",\"guards_ok\":" << guardsOk << ",\"input_unchanged\":" << inputOk
              << ",\"repeat_bitwise\":" << repeatOk << ",\"restore_bitwise\":" << restoreOk
              << ",\"launches\":" << runtime.launches << ",\"timed_start\":" << timedStart
              << ",\"block_dim\":" << plan.blockDim << ",\"ub_bytes\":" << plan.ubBytes << ",\"event_us\":[";
    for (size_t i = 0; i < times.size(); ++i) { if (i) std::cout << ','; std::cout << times[i]; }
    std::cout << "]}" << std::endl;
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: sinkhorn_runner PHYSICAL_DEVICE");
        Runtime runtime(static_cast<uint32_t>(std::stoul(argv[1])));
        std::string line;
        while (std::getline(std::cin, line) && line != "quit") RunCase(runtime, line);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sinkhorn_runner: " << error.what() << std::endl;
        return 1;
    }
}

