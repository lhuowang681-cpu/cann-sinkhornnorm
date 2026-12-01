#ifndef CANN_NEXT_SINKHORNNORM_H
#define CANN_NEXT_SINKHORNNORM_H

#include <cstdint>

namespace sinkhornnorm {

// This is the development library interface, not the unreceived contest ABI.
// All tensor arguments are FP32. Outputs are contiguous and must not overlap
// each other or the input. Strided input needs a separate template adapter.
struct InputSpec {
    int64_t batch;
    int64_t sequence;
    int64_t width;
    bool isContiguous;
};

struct Attributes {
    int64_t hcMult = 4;
    int64_t sinkhornIters = 20;
    float eps = 1.0e-6F;
};

struct DeviceResources {
    uint32_t availableVectorCores;
    // Bytes available to this kernel's InitBuffer allocations, after any
    // framework reservations. Supply actual platform resources, not a SKU guess.
    uint64_t usableUbBytes;
};

enum class Status {
    kSuccess,
    kInvalidShape,
    kInvalidAttributes,
    kUnsupportedLayout,
    kInvalidResources,
    kInsufficientUb,
    kNullTensor,
};

constexpr uint32_t kFloatBytes = 4;
constexpr uint32_t kUbAlignElements = 8;  // A2 UB data block: 32 bytes.
constexpr uint32_t kReduceScratchBytes = 256;
constexpr uint32_t kReduceResultBytes = 32;

// By-value parameters for the standalone ASC entry. All counts/offsets are
// element counts, except explicitly named byte fields in LaunchPlan.
struct KernelParams {
    uint64_t taskCount;
    uint64_t tasksPerCore;
    uint32_t extraTaskCores;
    uint32_t h;
    uint32_t paddedH;
    uint32_t iters;
    float eps;
    uint32_t algorithmFamily;  // private Device tiling: 0 resident, 1 element-major, 2 row-interleaved
};

struct LaunchPlan {
    KernelParams kernel;
    uint32_t blockDim;
    uint32_t ubBytes;
    uint64_t inputElements;
    uint64_t gateElements;  // Elements in EACH of pre and post.
    uint64_t combElements;
};

// Metadata only: no tensor reads, allocations, device queries or launches.
// Failure clears plan. eps is forwarded unchanged: its allowed range has not
// been specified by the contest, so no extra numeric restriction is imposed.
Status MakePlan(const InputSpec& input, const Attributes& attrs,
                const DeviceResources& resources, LaunchPlan& plan);

// Makes a plan and enqueues exactly one kernel on the caller's stream.
// Does not create a device/context, allocate/copy tensors or synchronize.
// kSuccess means host validation completed and the launch was issued; the
// caller must observe asynchronous runtime errors through the real runtime.
Status Launch(const InputSpec& input, const Attributes& attrs,
              const DeviceResources& resources, void* stream,
              const float* mixes, float* pre, float* post, float* comb);

}  // namespace sinkhornnorm

#endif

