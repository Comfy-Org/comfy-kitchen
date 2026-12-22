#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// L2 prefetch ring for decode weight sweeps.
//
// The host records the byte ranges one decode step reads, in the order the
// consumer kernels read them (a scatter-gather work list; for the streamed W4A8
// GEMM that is chunk order, not address order). Consumers report `consumed`,
// the bytes of that stream whose loads have completed. An issuer kernel on a
// side stream walks the list and requests [consumed, consumed + lookahead)
// into L2 with cp.async.bulk.prefetch.L2 (no data return), so the L2 footprint
// of prefetched-but-unread weights never exceeds `lookahead` and DRAM stays
// busy while the consumer stream runs kernels that do not read weights. It
// exits when the step is consumed or when `generation` advances.
//
// Lifecycle calls (configure/start/disable/retire) are strictly eager-only and
// reject stream capture. Callers must retire the ring (or swap immutable
// descriptor buffers via configure()) before mutating descriptor entries.
// Ranges must be 16-byte aligned in base and size.

enum : uint32_t {
    PREFETCH_RING_CREDIT_KV = 1u,      // flash decode credits the K/V rows it attends
    PREFETCH_RING_CREDIT_DELTA = 2u,   // gated delta decode credits its recurrent state tile
};

enum : uint64_t {
    PREFETCH_REGION_SELF_CREDIT = 1ull,   // no consumer credits it: the issuer does when its walk passes the region
};

struct PrefetchRegion {
    const unsigned char* base;
    uint64_t bytes;
    uint64_t flags;   // PREFETCH_REGION_* mask
};

struct PrefetchRingState {
    const PrefetchRegion* regions;
    int count;
    int enabled;
    uint64_t total;       // sum of region bytes (one step)
    uint64_t lookahead;   // bytes kept in flight ahead of `consumed`
    uint64_t min_lead;    // chunks closer than this to `consumed` are left to demand
    uint32_t chunk;       // bytes per prefetch request
    uint32_t credits;     // PREFETCH_RING_CREDIT_* mask: non-weight consumers that credit their reads
    uint32_t stalled;     // issuer CTAs that gave up waiting for consumption
    uint32_t _pad;
    uint64_t consumed;    // bytes whose demand loads completed this step
    uint64_t generation;       // monotonic step/lifecycle generation boundary
    uint64_t launches;         // non-empty ring issuer launches since configure()
    uint64_t oneshot_launches; // non-empty finite prefetch_once launches since init
};

static_assert(offsetof(PrefetchRingState, enabled) == 12, "PrefetchRingState::enabled offset");
static_assert(offsetof(PrefetchRingState, credits) == 44, "PrefetchRingState::credits offset");
static_assert(offsetof(PrefetchRingState, consumed) == 56, "PrefetchRingState::consumed offset");

#ifdef __CUDACC__
static __device__ __forceinline__ void prefetch_ring_consume_device(
    PrefetchRingState* ring, uint64_t bytes) {
    if (ring != nullptr) {
        asm volatile(
            "{\n\t"
            ".reg .s32 %%en;\n\t"
            ".reg .pred %%p;\n\t"
            "ld.volatile.global.s32 %%en, [%0+12];\n\t"
            "setp.ne.s32 %%p, %%en, 0;\n\t"
            "@%%p red.global.add.u64 [%0+56], %1;\n\t"
            "}\n\t"
            :: "l"(ring), "l"(bytes)
            : "memory");
    }
}
#endif

// Allocates the target device's ring state on first call (false before sm_89,
// or on sm_89 when disabled via COMFY_KITCHEN_PREFETCH_RING_SM89=0).
// device < 0 resolves to the current CUDA device.
bool prefetch_ring_is_available(int device = -1);
bool prefetch_ring_sm89_enabled();
int prefetch_ring_sm89_ctas();
double prefetch_ring_pace_fraction(bool is_sm89);

// Lookup-only (lock-free & capture-safe): device's ring state for kernel-argument
// consumers; nullptr until prefetch_ring_is_available has run on this device.
// device < 0 resolves to the current CUDA device.
PrefetchRingState* prefetch_ring_consumer_state(int device = -1);

void launch_prefetch_ring_configure(
    int device, const uint64_t* regions, int count, uint64_t lookahead, uint64_t min_lead,
    uint32_t chunk, uint32_t credits, cudaStream_t stream);
void launch_prefetch_ring_disable(int device, cudaStream_t stream, bool sync);
void launch_prefetch_ring_retire(int device, cudaStream_t stream, bool sync);
void launch_prefetch_ring_start(int device, cudaStream_t stream);
void launch_prefetch_ring_once(
    int device, const uint64_t* regions, int count, uint64_t max_bytes,
    uint32_t chunk, cudaStream_t stream);
void prefetch_ring_read_counters(int device, PrefetchRingState* host);

extern "C" cudaError_t set_w4a8_prefetch_ring_state(PrefetchRingState* state);
extern "C" cudaError_t set_flash_prefetch_ring_state(PrefetchRingState* state);
extern "C" cudaError_t set_gated_delta_prefetch_ring_state(PrefetchRingState* state);
