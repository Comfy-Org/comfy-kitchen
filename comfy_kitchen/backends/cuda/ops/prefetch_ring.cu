#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "../prefetch_ring.h"

namespace {

// Issuer geometry:
// - sm_90+ (RTX 5090 / CUDA 13.0): 10 single-thread CTAs issuing cp.async.bulk.prefetch.L2
//   reach the DRAM ceiling (1.64-1.71 TB/s) with zero dropped requests; paced at 90% of DRAM
//   rate to avoid drop bursts on lower-BW parts.
// - sm_89 (RTX 4090, 72 MiB L2, default-ON; set COMFY_KITCHEN_PREFETCH_RING_SM89=0 to disable):
//   lacks cp.async.bulk.prefetch.L2; uses warp-coalesced prefetch.global.L2 (128 B/lane =
//   4 KiB/warp wave across all 32 threads, zero data return to SM — never ld-based loads),
//   default 6 CTAs (COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS in 1..12) paced at 85% of DRAM BW
//   (COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC).
constexpr int kMaxDevices = 16;
constexpr int kIssuersSm90 = 10;
constexpr int kDefaultIssuersSm89 = 6;
constexpr int kMinIssuersSm89 = 1;
constexpr int kMaxIssuersSm89 = 12;
constexpr double kDefaultPaceFracSm90 = 0.90;
constexpr double kDefaultPaceFracSm89 = 0.85;
constexpr double kMinPaceFrac = 0.05;
constexpr uint64_t kMaxPaceNs = 100000000ull;   // 100 ms watchdog cap
constexpr int kIssuerThreads = 32;
constexpr int kIssueBatch = 8;          // chunks issued per consumed-snapshot
constexpr int kPaceCreditChunks = 2;    // paced issuer may owe at most this many chunks after an oversleep
// Leave headroom for static __shared__ header fields within the 48 KiB default smem limit.
constexpr size_t kMaxStagedRegionBytes = 48 * 1024 - 256;

bool read_env_var(const char* name, char* buf, size_t buf_size) {
    if (buf_size == 0) return false;
#ifdef _WIN32
    const DWORD len = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(buf_size));
    if (len == 0 || len >= buf_size) return false;
    return true;
#else
    const char* val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') return false;
    const size_t n = std::strlen(val);
    if (n >= buf_size) return false;
    std::memcpy(buf, val, n + 1);
    return true;
#endif
}

bool parse_env_bool(const char* name, bool default_val = false) {
    char buf[32];
    if (!read_env_var(name, buf, sizeof(buf))) return default_val;
    if (std::strcmp(buf, "1") == 0
            || std::strcmp(buf, "true") == 0 || std::strcmp(buf, "TRUE") == 0
            || std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "YES") == 0
            || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "ON") == 0) {
        return true;
    }
    if (std::strcmp(buf, "0") == 0
            || std::strcmp(buf, "false") == 0 || std::strcmp(buf, "FALSE") == 0
            || std::strcmp(buf, "no") == 0 || std::strcmp(buf, "NO") == 0
            || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "OFF") == 0) {
        return false;
    }
    return default_val;
}

std::atomic<PrefetchRingState*> g_states[kMaxDevices] = {};
bool g_unsupported[kMaxDevices] = {};   // pre-sm_89: never supported
int g_cc_major[kMaxDevices] = {};
int g_cc_minor[kMaxDevices] = {};
bool g_arch_probed[kMaxDevices] = {};
cudaStream_t g_issue_streams[kMaxDevices] = {};
cudaStream_t g_control_streams[kMaxDevices] = {};
cudaEvent_t g_start_events[kMaxDevices] = {};
cudaEvent_t g_retire_events[kMaxDevices] = {};
cudaEvent_t g_config_events[kMaxDevices] = {};
cudaEvent_t g_control_events[kMaxDevices] = {};
cudaEvent_t g_caller_disable_events[kMaxDevices] = {};
int g_region_counts[kMaxDevices] = {};
int g_issuer_ctas[kMaxDevices] = {};
double g_dram_bytes_per_ns[kMaxDevices] = {};    // raw device DRAM BW (bytes/ns)
uint64_t g_pace_ns[kMaxDevices] = {};            // per-issuer nanoseconds per chunk at paced rate
uint64_t g_host_generation[kMaxDevices] = {};

// Completion tracking for EVERY lifecycle operation:
// - Pending flags are set IMMEDIATELY after kernel launch (BEFORE cudaEventRecord), so an
//   event-record failure can never leave launched GPU work untracked.
// - Event-valid flags record whether the corresponding cudaEvent_t actually captured the
//   latest launch; if false (e.g. after a cudaEventRecord error), subsequent synchronization
//   falls back to stream/device synchronize before allowing reuse or reclamation.
// - Pending flags are NEVER cleared by async stream waits (`sync=false`) — only after proven
//   GPU completion via `cudaEventQuery == cudaSuccess` or stream/event/device synchronization.
bool g_issuer_unfinished[kMaxDevices] = {};
bool g_retire_event_valid[kMaxDevices] = {};
bool g_config_pending[kMaxDevices] = {};
bool g_config_event_valid[kMaxDevices] = {};
bool g_control_pending[kMaxDevices] = {};
bool g_control_event_valid[kMaxDevices] = {};
bool g_caller_disable_pending[kMaxDevices] = {};
bool g_caller_disable_event_valid[kMaxDevices] = {};
std::mutex g_device_mutex[kMaxDevices];

void check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
}

void check_not_capturing(cudaStream_t stream, const char* op) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    check_cuda(cudaStreamIsCapturing(stream, &status), op);
    if (status != cudaStreamCaptureStatusNone) {
        throw std::runtime_error(
            std::string(op) + ": prefetch ring lifecycle calls are eager-only and cannot run during CUDA graph capture");
    }
}

struct CudaDeviceGuard {
    int device = -1;
    int prev_device = -1;
    bool switched = false;
    bool ok = false;

    explicit CudaDeviceGuard(int requested_device, bool throw_on_error = true) {
        cudaError_t err = cudaGetDevice(&prev_device);
        if (err != cudaSuccess) {
            if (throw_on_error) check_cuda(err, "prefetch_ring cudaGetDevice");
            return;
        }
        device = requested_device < 0 ? prev_device : requested_device;
        if (device < 0 || device >= kMaxDevices) {
            if (throw_on_error) {
                throw std::runtime_error("prefetch_ring: invalid CUDA device index " + std::to_string(device));
            }
            return;
        }
        if (device != prev_device) {
            err = cudaSetDevice(device);
            if (err != cudaSuccess) {
                if (throw_on_error) check_cuda(err, "prefetch_ring cudaSetDevice");
                return;
            }
            switched = true;
        }
        ok = true;
    }

    ~CudaDeviceGuard() {
        if (switched && prev_device >= 0) {
            cudaSetDevice(prev_device);
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;
};

__device__ uint64_t region_total(const PrefetchRegion* regions, int count) {
    if (regions == nullptr || count <= 0) return 0ull;
    uint64_t total = 0;
    for (int i = 0; i < count; ++i) total += regions[i].bytes;
    return total;
}

__device__ __forceinline__ unsigned long long atomic_load_u64(const uint64_t* p) {
    return *reinterpret_cast<const volatile unsigned long long*>(p);
}

// Monotonic generation-guarded configure: if a newer retire/disable/configure/start
// has already advanced ring->generation >= generation, this older configure does NOT
// overwrite state or re-enable the ring.
__global__ void configure_prefetch_ring_kernel(
    PrefetchRingState* ring, const PrefetchRegion* regions, int count,
    uint64_t lookahead, uint64_t min_lead, uint32_t chunk, uint32_t credits, uint64_t generation) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned long long prev = atomicMax(
        reinterpret_cast<unsigned long long*>(&ring->generation),
        static_cast<unsigned long long>(generation));
    if (prev >= generation) return;
    const uint64_t total = (count > 0 && regions != nullptr) ? region_total(regions, count) : 0ull;
    ring->regions = (count > 0) ? regions : nullptr;
    ring->count = count > 0 ? count : 0;
    ring->total = total;
    ring->lookahead = lookahead;
    ring->min_lead = min_lead;
    ring->chunk = chunk;
    ring->credits = credits;
    ring->stalled = 0;
    ring->consumed = 0;
    ring->launches = 0;
    __threadfence();
    const bool active = (count > 0 && total > 0)
        && (atomic_load_u64(&ring->generation) == generation);
    ring->enabled = active ? 1 : 0;
    __threadfence();
}

// Monotonic generation-guarded disable: never clears `enabled` if a newer step has
// already advanced ring->generation > generation.
__global__ void disable_prefetch_ring_kernel(PrefetchRingState* ring, uint64_t generation) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned long long prev = atomicMax(
        reinterpret_cast<unsigned long long*>(&ring->generation),
        static_cast<unsigned long long>(generation));
    if (prev < generation) {
        if (atomic_load_u64(&ring->generation) == generation) {
            ring->enabled = 0;
        }
        __threadfence();
    }
}

// Runs on the consumer stream at step start AFTER all previous lifecycle writes have
// been ordered before it. Uses monotonic atomicMax on generation so an out-of-band
// disable/retire with a higher generation is never clobbered, and a superseded reset
// never clears a newer generation's `enabled` state.
__global__ void reset_prefetch_ring_kernel(PrefetchRingState* ring, uint64_t step_generation) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned long long prev = atomicMax(
        reinterpret_cast<unsigned long long*>(&ring->generation),
        static_cast<unsigned long long>(step_generation));
    if (prev < step_generation) {
        const int count = ring->count;
        const uint64_t total = (count > 0 && ring->regions != nullptr)
            ? region_total(ring->regions, count) : 0ull;
        ring->total = total;
        ring->consumed = 0;
        __threadfence();
        const bool active = (count > 0 && total > 0)
            && (atomic_load_u64(&ring->generation) == step_generation);
        ring->enabled = active ? 1 : 0;
        if (active) {
            ring->launches += 1;
        }
        __threadfence();
    }
}

__device__ __forceinline__ uint64_t global_timer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template <bool kWarpL2>
__device__ __forceinline__ uint64_t bcast_u64(uint64_t v) {
    if constexpr (kWarpL2) {
        return __shfl_sync(0xffffffffu, v, 0);
    } else {
        return v;
    }
}

template <bool kWarpL2>
__device__ __forceinline__ int bcast_i32(int v) {
    if constexpr (kWarpL2) {
        return __shfl_sync(0xffffffffu, v, 0);
    } else {
        return v;
    }
}

// Cursor into the concatenated region list; advancing by n bytes walks regions.
// The current region is cached in registers: the issue loop must not take a
// dependent global load per chunk.
//
// When kWarpL2 == true (sm_89), all 32 lanes walk the exact same warp-uniform
// cursor in lockstep, lane 0 performs self-credit atomics and generation checks
// (broadcast across the warp), and all 32 lanes emit coalesced 128-byte
// `prefetch.global.L2` instructions (4 KiB per warp wave, zero data return).
// When kWarpL2 == false (sm_90+), only thread 0 runs and issues
// `cp.async.bulk.prefetch.L2.global`.
template <bool kWarpL2>
struct RingCursor {
    const PrefetchRegion* regions;
    int count;
    int index;
    uint64_t offset;
    uint64_t position;   // walked bytes of the step's stream
    uint64_t total;
    uint64_t* consumed;  // non-null only on CTA 0, lane 0
    const volatile uint64_t* generation;
    const volatile int* enabled_p;
    uint64_t expected_gen;
    const unsigned char* base;
    uint64_t bytes;
    uint64_t flags;

    __device__ void load() {
        if constexpr (kWarpL2) {
            uint64_t b_ptr = 0, sz = 0, fl = 0;
            if (threadIdx.x == 0) {
                const PrefetchRegion r = regions[index];
                b_ptr = reinterpret_cast<uint64_t>(r.base);
                sz = r.bytes;
                fl = r.flags;
            }
            base = reinterpret_cast<const unsigned char*>(bcast_u64<true>(b_ptr));
            bytes = bcast_u64<true>(sz);
            flags = bcast_u64<true>(fl);
        } else {
            const PrefetchRegion r = regions[index];
            base = r.base;
            bytes = r.bytes;
            flags = r.flags;
        }
    }
    __device__ bool next_region(int& zero_streak) {
        if ((!kWarpL2 || threadIdx.x == 0)
                && consumed != nullptr && (flags & PREFETCH_REGION_SELF_CREDIT) && bytes > 0
                && position <= total && *generation == expected_gen) {
            atomicAdd(reinterpret_cast<unsigned long long*>(consumed),
                      static_cast<unsigned long long>(bytes));
        }
        offset = 0;
        if (++index == count) index = 0;
        load();
        if (bytes == 0) {
            if (++zero_streak >= count) return false;
            int alive = 1;
            if (!kWarpL2 || threadIdx.x == 0) {
                alive = (*generation == expected_gen
                    && (enabled_p == nullptr || *enabled_p != 0)) ? 1 : 0;
            }
            if (!bcast_i32<kWarpL2>(alive)) return false;
        } else {
            zero_streak = 0;
        }
        return true;
    }
    __device__ bool advance(uint64_t n) {
        int zero_streak = (bytes == 0) ? 1 : 0;
        while (n != 0) {
            const uint64_t avail = bytes - offset;
            const uint64_t step = n < avail ? n : avail;
            n -= step;
            offset += step;
            position += step;
            if (offset == bytes) {
                if (!next_region(zero_streak)) return false;
            }
        }
        return true;
    }
    // Request [cursor, cursor + n) into L2, one bulk or warp-L2 sweep per region piece.
    __device__ bool prefetch(uint64_t n) {
        int zero_streak = (bytes == 0) ? 1 : 0;
        while (n != 0) {
            const uint64_t avail = bytes - offset;
            const uint64_t step = n < avail ? n : avail;
            if (step != 0) {
                if constexpr (kWarpL2) {
                    const uintptr_t start_ptr = reinterpret_cast<uintptr_t>(base + offset);
                    const uintptr_t aligned_start = start_ptr & ~static_cast<uintptr_t>(127);
                    const uintptr_t end_ptr = start_ptr + static_cast<uintptr_t>(step);
                    for (uintptr_t addr = aligned_start + static_cast<uintptr_t>(threadIdx.x) * 128u;
                         addr < end_ptr;
                         addr += static_cast<uintptr_t>(kIssuerThreads) * 128u) {
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr) : "memory");
                    }
                } else {
#if __CUDA_ARCH__ >= 900
                    const uintptr_t start_ptr = reinterpret_cast<uintptr_t>(base + offset);
                    const uintptr_t aligned_start = (start_ptr + 15u) & ~static_cast<uintptr_t>(15u);
                    const uintptr_t end_ptr = start_ptr + static_cast<uintptr_t>(step);
                    const uintptr_t aligned_end = end_ptr & ~static_cast<uintptr_t>(15u);
                    if (aligned_end > aligned_start) {
                        const unsigned bulk_bytes = static_cast<unsigned>(aligned_end - aligned_start);
                        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                                     :: "l"(aligned_start), "r"(bulk_bytes) : "memory");
                    }
#endif
                }
                n -= step;
                offset += step;
                position += step;
            }
            if (offset == bytes) {
                if (!next_region(zero_streak)) return false;
            }
        }
        return true;
    }
};

template <bool kWarpL2>
__global__ void __launch_bounds__(kIssuerThreads) prefetch_ring_issuer_kernel(
    PrefetchRingState* ring, uint64_t expected_gen, bool staged, uint64_t pace_ns) {
    struct Header {
        const PrefetchRegion* regions;
        uint64_t generation;
        uint64_t total;
        int count;
        int enabled;
    };
    __shared__ Header hdr;
    extern __shared__ PrefetchRegion staged_regions[];

    // Uniformly validate lifecycle generation, enabled state, and non-empty total
    // BEFORE staging descriptors or initializing RingCursor (avoids OOB load on
    // count == 0 and infinite advance() spin on all-zero regions).
    if (threadIdx.x == 0) {
        hdr.generation = *reinterpret_cast<const volatile uint64_t*>(&ring->generation);
        hdr.enabled = *reinterpret_cast<const volatile int*>(&ring->enabled);
        hdr.count = ring->count;
        hdr.total = ring->total;
        hdr.regions = ring->regions;
    }
    __syncthreads();
    if (hdr.generation != expected_gen || hdr.enabled == 0 || hdr.count <= 0
            || hdr.total == 0 || hdr.regions == nullptr) {
        return;
    }

    const PrefetchRegion* regions = hdr.regions;
    if (staged) {
        for (int i = threadIdx.x; i < hdr.count; i += blockDim.x) staged_regions[i] = regions[i];
        __syncthreads();
        regions = staged_regions;
    }
    if constexpr (!kWarpL2) {
        if (threadIdx.x != 0) return;
    }

    const uint64_t end = hdr.total;
    const uint64_t lookahead = ring->lookahead;
    const uint64_t min_lead = ring->min_lead;
    const uint64_t chunk = ring->chunk;
    if (chunk == 0) return;
    const uint64_t stride = chunk * gridDim.x;
    volatile uint64_t* consumed_p = &ring->consumed;
    volatile int* enabled_p = &ring->enabled;
    volatile uint64_t* gen_p = &ring->generation;

    auto read_consumed = [&]() -> uint64_t {
        uint64_t v = 0;
        if (!kWarpL2 || threadIdx.x == 0) v = *consumed_p;
        return bcast_u64<kWarpL2>(v);
    };
    auto read_enabled = [&]() -> int {
        int v = 0;
        if (!kWarpL2 || threadIdx.x == 0) v = (*enabled_p != 0 && *gen_p == expected_gen) ? 1 : 0;
        return bcast_i32<kWarpL2>(v);
    };
    auto read_timer = [&]() -> uint64_t {
        uint64_t v = 0;
        if (!kWarpL2 || threadIdx.x == 0) v = global_timer();
        return bcast_u64<kWarpL2>(v);
    };

    uint64_t cursor = chunk * blockIdx.x;
    RingCursor<kWarpL2> pos{
        regions, hdr.count, 0, 0, 0, end,
        (blockIdx.x == 0 && threadIdx.x == 0) ? &ring->consumed : nullptr,
        gen_p, enabled_p, expected_gen, nullptr, 0, 0
    };
    pos.load();
    if (!pos.advance(cursor)) return;

    uint64_t next_issue = 0;
    uint64_t consumed = read_consumed();
    int enabled = read_enabled();
    while (cursor < end + lookahead && enabled) {
        if (cursor + chunk <= consumed + min_lead) {
            const uint64_t floor = consumed + min_lead;
            const uint64_t skip = ((floor / chunk) * chunk - cursor + stride - 1) / stride * stride;
            cursor += skip;
            if (!pos.advance(skip)) return;
            consumed = read_consumed();
            enabled = read_enabled();
            continue;
        }
        if (cursor >= consumed + lookahead) {
            const uint64_t t0 = read_timer();
            do {
                __nanosleep(256);
                consumed = read_consumed();
                enabled = read_enabled();
                if (!enabled) break;
                if (read_timer() - t0 > 100000000ull) {   // 100 ms without consumption
                    if (!kWarpL2 || threadIdx.x == 0) atomicAdd(&ring->stalled, 1u);
                    enabled = 0;
                    break;
                }
            } while (cursor >= consumed + lookahead);
            continue;   // re-evaluate against the fresh snapshot
        }
        // Issue a batch of chunks against the current snapshot. The refreshed
        // snapshot is loaded first and only checked after the batch, so its L2
        // round trip overlaps the issues instead of gating each one.
        const uint64_t next_consumed = read_consumed();
        const int next_enabled = read_enabled();
        const uint64_t cap = consumed + lookahead < end + lookahead ? consumed + lookahead : end + lookahead;
        for (int k = 0; k < kIssueBatch && cursor < cap; ++k) {
            if (pace_ns != 0) {
                uint64_t now = read_timer();
                const uint64_t max_credit = static_cast<uint64_t>(kPaceCreditChunks) * pace_ns;
                if (now > max_credit && next_issue < now - max_credit) {
                    next_issue = now - max_credit;
                }
                while (now < next_issue) {
                    if (!read_enabled()) return;
                    const uint64_t rem = next_issue - now;
                    const unsigned sleep_ns = rem < 1000ull ? static_cast<unsigned>(rem) : 1000u;
                    __nanosleep(sleep_ns);
                    now = read_timer();
                }
                next_issue += pace_ns;
            }
            if (!pos.prefetch(chunk)) return;
            if (!pos.advance(stride - chunk)) return;
            cursor += stride;
        }
        enabled = next_enabled;
        consumed = next_consumed;
    }
}

// Finite, event-ordered side-stream L2 prefetch (e.g. MoE expert tail -> next layer spine):
// Walks [0, min(total, max_bytes)) strided across CTAs and exits cleanly with zero
// consumer-credit polling or watchdog wait. Polls ring->generation == expected_gen so
// retire() aborts in-flight prefetches promptly before VBAR eviction or slab repacking.
template <bool kWarpL2>
__global__ void __launch_bounds__(kIssuerThreads) prefetch_ring_oneshot_kernel(
    PrefetchRingState* ring,
    const PrefetchRegion* regions_in,
    int count,
    uint64_t max_bytes,
    uint32_t chunk,
    uint64_t expected_gen,
    bool staged,
    uint64_t pace_ns) {
    struct Header {
        uint64_t generation;
        uint64_t total;
    };
    __shared__ Header hdr;
    extern __shared__ PrefetchRegion staged_regions[];

    if (count <= 0 || regions_in == nullptr || chunk == 0) return;

    // Validate monotonic generation BEFORE touching regions_in so a retired
    // oneshot never reads a descriptor buffer that is already being reclaimed.
    if (threadIdx.x == 0) {
        hdr.generation = *reinterpret_cast<const volatile uint64_t*>(&ring->generation);
    }
    __syncthreads();
    if (hdr.generation != expected_gen) return;

    const PrefetchRegion* regions = regions_in;
    if (staged) {
        for (int i = threadIdx.x; i < count; i += blockDim.x) staged_regions[i] = regions_in[i];
        __syncthreads();
        regions = staged_regions;
    }

    if (threadIdx.x == 0) {
        hdr.generation = *reinterpret_cast<const volatile uint64_t*>(&ring->generation);
        hdr.total = (hdr.generation == expected_gen) ? region_total(regions, count) : 0ull;
    }
    __syncthreads();
    if (hdr.generation != expected_gen || hdr.total == 0) return;

    const uint64_t limit = (max_bytes > 0 && max_bytes < hdr.total) ? max_bytes : hdr.total;
    if (limit == 0) return;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&ring->oneshot_launches), 1ull);
    }

    if constexpr (!kWarpL2) {
        if (threadIdx.x != 0) return;
    }

    volatile uint64_t* gen_p = &ring->generation;
    auto read_alive = [&]() -> int {
        int v = 0;
        if (!kWarpL2 || threadIdx.x == 0) v = (*gen_p == expected_gen) ? 1 : 0;
        return bcast_i32<kWarpL2>(v);
    };
    auto read_timer = [&]() -> uint64_t {
        uint64_t v = 0;
        if (!kWarpL2 || threadIdx.x == 0) v = global_timer();
        return bcast_u64<kWarpL2>(v);
    };

    const uint64_t stride = static_cast<uint64_t>(chunk) * gridDim.x;
    uint64_t cursor = static_cast<uint64_t>(chunk) * blockIdx.x;
    if (cursor >= limit) return;

    RingCursor<kWarpL2> pos{
        regions, count, 0, 0, 0, limit,
        nullptr, gen_p, nullptr, expected_gen, nullptr, 0, 0
    };
    pos.load();
    if (!pos.advance(cursor)) return;

    uint64_t next_issue = 0;
    while (cursor < limit && read_alive()) {
        if (pace_ns != 0) {
            uint64_t now = read_timer();
            const uint64_t max_credit = static_cast<uint64_t>(kPaceCreditChunks) * pace_ns;
            if (now > max_credit && next_issue < now - max_credit) {
                next_issue = now - max_credit;
            }
            while (now < next_issue) {
                if (!read_alive()) return;
                const uint64_t rem = next_issue - now;
                const unsigned sleep_ns = rem < 1000ull ? static_cast<unsigned>(rem) : 1000u;
                __nanosleep(sleep_ns);
                now = read_timer();
            }
            next_issue += pace_ns;
        }
        const uint64_t rem = limit - cursor;
        const uint64_t req = rem < chunk ? rem : static_cast<uint64_t>(chunk);
        if (!pos.prefetch(req)) return;
        cursor += stride;
        if (cursor >= limit) break;
        if (!pos.advance(stride - req)) return;
    }
}

bool probe_device_arch_locked(int device, bool throw_on_error) {
    if (g_arch_probed[device]) return true;
    int major = 0, minor = 0;
    cudaError_t err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) {
        if (throw_on_error) check_cuda(err, "prefetch_ring cudaDeviceGetAttribute(CC major)");
        return false;
    }
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (err != cudaSuccess) {
        if (throw_on_error) check_cuda(err, "prefetch_ring cudaDeviceGetAttribute(CC minor)");
        return false;
    }
    g_cc_major[device] = major;
    g_cc_minor[device] = minor;
    g_arch_probed[device] = true;
    if (major < 8 || (major == 8 && minor != 9)) {
        g_unsupported[device] = true;
    }
    return true;
}

bool is_device_sm89_locked(int device) {
    return g_arch_probed[device] && g_cc_major[device] == 8 && g_cc_minor[device] == 9;
}

bool is_device_eligible_locked(int device, bool throw_on_error) {
    if (device < 0 || device >= kMaxDevices || g_unsupported[device]) return false;
    if (!probe_device_arch_locked(device, throw_on_error)) return false;
    if (g_cc_major[device] >= 9) return true;
    if (is_device_sm89_locked(device)) return prefetch_ring_sm89_enabled();
    return false;
}

// Transactional per-device ring state initialization:
// - Distinguishes unsupported hardware (or sm_89 with COMFY_KITCHEN_PREFETCH_RING_SM89=0)
//   from runtime CUDA allocation/stream/event/symbol errors (cleans up all partial handles
//   without leaking and propagates the actual CUDA error when throw_on_error is true).
// Caller must hold g_device_mutex[device] and an active CudaDeviceGuard for `device`.
PrefetchRingState* ensure_state_locked(int device, bool throw_on_error) {
    if (!is_device_eligible_locked(device, throw_on_error))
        return nullptr;
    PrefetchRingState* existing = g_states[device].load(std::memory_order_acquire);
    if (existing != nullptr)
        return existing;

    PrefetchRingState* state = nullptr;
    cudaStream_t issue_stream = nullptr;
    cudaStream_t control_stream = nullptr;
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t retire_ev = nullptr;
    cudaEvent_t config_ev = nullptr;
    cudaEvent_t control_ev = nullptr;
    cudaEvent_t caller_disable_ev = nullptr;

    auto cleanup = [&]() {
        set_w4a8_prefetch_ring_state(nullptr);
        set_flash_prefetch_ring_state(nullptr);
        set_gated_delta_prefetch_ring_state(nullptr);
        if (caller_disable_ev) cudaEventDestroy(caller_disable_ev);
        if (control_ev) cudaEventDestroy(control_ev);
        if (config_ev) cudaEventDestroy(config_ev);
        if (retire_ev) cudaEventDestroy(retire_ev);
        if (start_ev) cudaEventDestroy(start_ev);
        if (control_stream) cudaStreamDestroy(control_stream);
        if (issue_stream) cudaStreamDestroy(issue_stream);
        if (state) cudaFree(state);
    };

    auto step = [&](cudaError_t e, const char* what) -> bool {
        if (e == cudaSuccess) return true;
        cleanup();
        if (throw_on_error) check_cuda(e, what);
        return false;
    };

    if (!step(cudaMalloc(&state, sizeof(PrefetchRingState)), "prefetch_ring cudaMalloc")) return nullptr;
    if (!step(cudaMemset(state, 0, sizeof(PrefetchRingState)), "prefetch_ring cudaMemset")) return nullptr;
    if (!step(cudaStreamCreateWithFlags(&issue_stream, cudaStreamNonBlocking), "prefetch_ring issue stream")) return nullptr;
    if (!step(cudaStreamCreateWithFlags(&control_stream, cudaStreamNonBlocking), "prefetch_ring control stream")) return nullptr;
    if (!step(cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming), "prefetch_ring start event")) return nullptr;
    if (!step(cudaEventCreateWithFlags(&retire_ev, cudaEventDisableTiming), "prefetch_ring retire event")) return nullptr;
    if (!step(cudaEventCreateWithFlags(&config_ev, cudaEventDisableTiming), "prefetch_ring config event")) return nullptr;
    if (!step(cudaEventCreateWithFlags(&control_ev, cudaEventDisableTiming), "prefetch_ring control event")) return nullptr;
    if (!step(cudaEventCreateWithFlags(&caller_disable_ev, cudaEventDisableTiming), "prefetch_ring disable event")) return nullptr;

    // Ask for max-shared carveout so issuer CTAs coexist with streamed W4A8 MMA CTAs.
    if (is_device_sm89_locked(device)) {
        cudaFuncSetAttribute(prefetch_ring_issuer_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(prefetch_ring_oneshot_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
    } else {
        cudaFuncSetAttribute(prefetch_ring_issuer_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(prefetch_ring_oneshot_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
    }
    int clock_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device);
    g_dram_bytes_per_ns[device] = clock_khz * 1e3 * 2.0 * bus_bits / 8.0 / 1e9;

    // Publish device-symbol pointers and check all cudaMemcpyToSymbol results.
    if (!step(set_w4a8_prefetch_ring_state(state), "prefetch_ring set_w4a8_state")) return nullptr;
    if (!step(set_flash_prefetch_ring_state(state), "prefetch_ring set_flash_state")) return nullptr;
    if (!step(set_gated_delta_prefetch_ring_state(state), "prefetch_ring set_gated_delta_state")) return nullptr;

    g_issue_streams[device] = issue_stream;
    g_control_streams[device] = control_stream;
    g_start_events[device] = start_ev;
    g_retire_events[device] = retire_ev;
    g_config_events[device] = config_ev;
    g_control_events[device] = control_ev;
    g_caller_disable_events[device] = caller_disable_ev;
    g_issuer_unfinished[device] = false;
    g_retire_event_valid[device] = false;
    g_config_pending[device] = false;
    g_config_event_valid[device] = false;
    g_control_pending[device] = false;
    g_control_event_valid[device] = false;
    g_caller_disable_pending[device] = false;
    g_caller_disable_event_valid[device] = false;

    g_states[device].store(state, std::memory_order_release);
    return state;
}

void query_completion_flag(bool& pending, bool& event_valid, cudaEvent_t ev, const char* context) {
    if (!pending || !event_valid) return;
    cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) {
        pending = false;
        event_valid = false;
    } else if (q != cudaErrorNotReady) {
        check_cuda(q, context);
    }
}

void refresh_completion_flags_locked(int device) {
    query_completion_flag(g_issuer_unfinished[device], g_retire_event_valid[device],
                          g_retire_events[device], "prefetch_ring cudaEventQuery(retire)");
    query_completion_flag(g_config_pending[device], g_config_event_valid[device],
                          g_config_events[device], "prefetch_ring cudaEventQuery(config)");
    query_completion_flag(g_control_pending[device], g_control_event_valid[device],
                          g_control_events[device], "prefetch_ring cudaEventQuery(control)");
    query_completion_flag(g_caller_disable_pending[device], g_caller_disable_event_valid[device],
                          g_caller_disable_events[device], "prefetch_ring cudaEventQuery(caller_disable)");
}

// Order `stream` strictly after ALL pending lifecycle operations (issuer, configure/reset,
// control-stream disable, caller-stream disable). If any pending op lost its event due to
// an earlier cudaEventRecord failure, fall back to synchronizing the owning stream or
// device before clearing that flag.
void wait_all_lifecycle_ops_on_stream_locked(int device, cudaStream_t stream) {
    refresh_completion_flags_locked(device);
    if (g_issuer_unfinished[device]) {
        if (g_retire_event_valid[device]) {
            check_cuda(cudaStreamWaitEvent(stream, g_retire_events[device], 0),
                       "prefetch_ring cudaStreamWaitEvent(retire)");
        } else {
            check_cuda(cudaStreamSynchronize(g_issue_streams[device]),
                       "prefetch_ring cudaStreamSynchronize(issue fallback)");
            g_issuer_unfinished[device] = false;
        }
    }
    if (g_config_pending[device]) {
        if (g_config_event_valid[device]) {
            check_cuda(cudaStreamWaitEvent(stream, g_config_events[device], 0),
                       "prefetch_ring cudaStreamWaitEvent(config)");
        } else {
            check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(config fallback)");
            g_config_pending[device] = false;
        }
    }
    if (g_control_pending[device]) {
        if (g_control_event_valid[device]) {
            check_cuda(cudaStreamWaitEvent(stream, g_control_events[device], 0),
                       "prefetch_ring cudaStreamWaitEvent(control)");
        } else {
            check_cuda(cudaStreamSynchronize(g_control_streams[device]),
                       "prefetch_ring cudaStreamSynchronize(control fallback)");
            g_control_pending[device] = false;
        }
    }
    if (g_caller_disable_pending[device]) {
        if (g_caller_disable_event_valid[device]) {
            check_cuda(cudaStreamWaitEvent(stream, g_caller_disable_events[device], 0),
                       "prefetch_ring cudaStreamWaitEvent(caller_disable)");
        } else {
            check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(caller_disable fallback)");
            g_caller_disable_pending[device] = false;
        }
    }
}

bool has_any_pending_lifecycle_op_locked(int device) {
    return g_issuer_unfinished[device]
        || g_config_pending[device]
        || g_control_pending[device]
        || g_caller_disable_pending[device];
}

// Retire any in-flight issuer and order all pending lifecycle writes.
// Caller must hold g_device_mutex[device] and CudaDeviceGuard(device).
void retire_issuer_locked(
    int device, PrefetchRingState* state, cudaStream_t stream, bool sync, bool immediate_disable) {
    refresh_completion_flags_locked(device);
    const uint64_t retire_gen = ++g_host_generation[device];
    if (sync) {
        // 1. Immediate cancellation on control stream so any polling issuer exits promptly.
        disable_prefetch_ring_kernel<<<1, 1, 0, g_control_streams[device]>>>(state, retire_gen);
        check_cuda(cudaGetLastError(), "prefetch_ring disable_prefetch_ring_kernel(sync)");
        g_control_pending[device] = true;
        g_control_event_valid[device] = false;

        // 2. Drain issuer, pending configure/empty-reset, pending caller disables, and control stream.
        const bool had_pending_config = g_config_pending[device];
        if (g_issuer_unfinished[device]) {
            check_cuda(cudaStreamSynchronize(g_issue_streams[device]),
                       "prefetch_ring cudaStreamSynchronize(issue)");
            g_issuer_unfinished[device] = false;
            g_retire_event_valid[device] = false;
        }
        if (g_config_pending[device]) {
            if (g_config_event_valid[device]) {
                check_cuda(cudaEventSynchronize(g_config_events[device]),
                           "prefetch_ring cudaEventSynchronize(config)");
            } else {
                check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(config)");
            }
            g_config_pending[device] = false;
            g_config_event_valid[device] = false;
        }
        if (g_caller_disable_pending[device]) {
            if (g_caller_disable_event_valid[device]) {
                check_cuda(cudaEventSynchronize(g_caller_disable_events[device]),
                           "prefetch_ring cudaEventSynchronize(caller_disable)");
            } else {
                check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(caller_disable)");
            }
            g_caller_disable_pending[device] = false;
            g_caller_disable_event_valid[device] = false;
        }
        if (had_pending_config) {
            // Re-assert disabled state strictly after all pending configure/reset kernels
            // have finished, eliminating even a 1-cycle concurrent write window.
            const uint64_t final_gen = ++g_host_generation[device];
            disable_prefetch_ring_kernel<<<1, 1, 0, g_control_streams[device]>>>(state, final_gen);
            check_cuda(cudaGetLastError(), "prefetch_ring disable_prefetch_ring_kernel(final)");
            g_control_pending[device] = true;
            g_control_event_valid[device] = false;
        }
        if (g_control_pending[device]) {
            check_cuda(cudaStreamSynchronize(g_control_streams[device]),
                       "prefetch_ring cudaStreamSynchronize(control)");
            g_control_pending[device] = false;
            g_control_event_valid[device] = false;
        }
        return;
    }

    if (immediate_disable) {
        // 1. Immediate cancellation on control stream so any polling issuer exits promptly.
        disable_prefetch_ring_kernel<<<1, 1, 0, g_control_streams[device]>>>(state, retire_gen);
        check_cuda(cudaGetLastError(), "prefetch_ring disable_prefetch_ring_kernel(control)");
        // Mark pending BEFORE cudaEventRecord so a recording failure never leaves launched work untracked.
        g_control_pending[device] = true;
        g_control_event_valid[device] = false;
        // 2. If any configure/reset or prior caller disable is pending on another stream,
        //    chain g_control_streams after them and emit a final ordered disable so the
        //    asynchronous retire establishes enabled==0 strictly after all prior writes.
        if (g_config_pending[device] || g_caller_disable_pending[device]) {
            if (g_config_pending[device]) {
                if (g_config_event_valid[device]) {
                    check_cuda(cudaStreamWaitEvent(g_control_streams[device], g_config_events[device], 0),
                               "prefetch_ring cudaStreamWaitEvent(control<-config)");
                } else {
                    check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(control<-config)");
                    g_config_pending[device] = false;
                }
            }
            if (g_caller_disable_pending[device]) {
                if (g_caller_disable_event_valid[device]) {
                    check_cuda(cudaStreamWaitEvent(g_control_streams[device], g_caller_disable_events[device], 0),
                               "prefetch_ring cudaStreamWaitEvent(control<-caller_disable)");
                } else {
                    check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(control<-caller_disable)");
                    g_caller_disable_pending[device] = false;
                }
            }
            const uint64_t final_gen = ++g_host_generation[device];
            disable_prefetch_ring_kernel<<<1, 1, 0, g_control_streams[device]>>>(state, final_gen);
            check_cuda(cudaGetLastError(), "prefetch_ring disable_prefetch_ring_kernel(control_final)");
        }
        check_cuda(cudaEventRecord(g_control_events[device], g_control_streams[device]),
                   "prefetch_ring cudaEventRecord(control)");
        g_control_event_valid[device] = true;
    } else {
        // Chain `stream` after any prior caller disable / configure / control disable
        // BEFORE launching a new caller disable and re-recording g_caller_disable_events, so
        // an older delayed disable on another stream is never dropped or left unordered.
        if (g_caller_disable_pending[device]) {
            if (g_caller_disable_event_valid[device]) {
                check_cuda(cudaStreamWaitEvent(stream, g_caller_disable_events[device], 0),
                           "prefetch_ring cudaStreamWaitEvent(caller_disable chain)");
            } else {
                check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(caller_disable chain)");
                g_caller_disable_pending[device] = false;
            }
        }
        if (g_config_pending[device]) {
            if (g_config_event_valid[device]) {
                check_cuda(cudaStreamWaitEvent(stream, g_config_events[device], 0),
                           "prefetch_ring cudaStreamWaitEvent(caller_disable<-config)");
            } else {
                check_cuda(cudaDeviceSynchronize(), "prefetch_ring cudaDeviceSynchronize(caller_disable<-config)");
                g_config_pending[device] = false;
            }
        }
        if (g_control_pending[device]) {
            if (g_control_event_valid[device]) {
                check_cuda(cudaStreamWaitEvent(stream, g_control_events[device], 0),
                           "prefetch_ring cudaStreamWaitEvent(caller_disable<-control)");
            } else {
                check_cuda(cudaStreamSynchronize(g_control_streams[device]),
                           "prefetch_ring cudaStreamSynchronize(caller_disable<-control)");
                g_control_pending[device] = false;
            }
        }
        disable_prefetch_ring_kernel<<<1, 1, 0, stream>>>(state, retire_gen);
        check_cuda(cudaGetLastError(), "prefetch_ring disable_prefetch_ring_kernel(caller)");
        g_caller_disable_pending[device] = true;
        g_caller_disable_event_valid[device] = false;
        check_cuda(cudaEventRecord(g_caller_disable_events[device], stream),
                   "prefetch_ring cudaEventRecord(caller_disable)");
        g_caller_disable_event_valid[device] = true;
    }

    // Order `stream` strictly after issuer, pending configure, and control disable without
    // clearing pending flags (other streams will also wait until GPU completion is proven).
    wait_all_lifecycle_ops_on_stream_locked(device, stream);
}

} // namespace

bool prefetch_ring_sm89_enabled() {
    // Enabled by default on sm_89; set COMFY_KITCHEN_PREFETCH_RING_SM89=0 to disable for A/B testing.
    return parse_env_bool("COMFY_KITCHEN_PREFETCH_RING_SM89", /*default_val=*/true);
}

int prefetch_ring_sm89_ctas() {
    char buf[32];
    if (!read_env_var("COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS", buf, sizeof(buf))) {
        return kDefaultIssuersSm89;
    }
    char* end = nullptr;
    const long val = std::strtol(buf, &end, 10);
    if (end == buf || *end != '\0') return kDefaultIssuersSm89;
    return static_cast<int>(std::clamp<long>(val, kMinIssuersSm89, kMaxIssuersSm89));
}

double prefetch_ring_pace_fraction(bool is_sm89) {
    const double fallback = is_sm89 ? kDefaultPaceFracSm89 : kDefaultPaceFracSm90;
    char buf[64];
    if (!read_env_var("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", buf, sizeof(buf))) {
        return fallback;
    }
    char* end = nullptr;
    const double val = std::strtod(buf, &end);
    if (end == buf || *end != '\0' || !std::isfinite(val) || val < 0.0 || val > 1.0) {
        return fallback;
    }
    if (val == 0.0) return 0.0;
    return std::max(kMinPaceFrac, val);
}

// Allocates the target device's state on first call, so consumer kernels captured
// into a CUDA graph after this call bake the live pointer even when the ring is
// configured later.
bool prefetch_ring_is_available(int device) {
    CudaDeviceGuard guard(device, /*throw_on_error=*/false);
    if (!guard.ok) return false;
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    return ensure_state_locked(guard.device, /*throw_on_error=*/false) != nullptr;
}

// Lookup only (lock-free & capture-safe): consumer launches may be under stream
// capture, where allocation is illegal.
PrefetchRingState* prefetch_ring_consumer_state(int device) {
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
    }
    if (device < 0 || device >= kMaxDevices) return nullptr;
    return g_states[device].load(std::memory_order_acquire);
}

void launch_prefetch_ring_configure(
    int device, const uint64_t* regions, int count, uint64_t lookahead, uint64_t min_lead,
    uint32_t chunk, uint32_t credits, cudaStream_t stream) {
    CudaDeviceGuard guard(device);
    // Check capture BEFORE locking or initializing/allocating state.
    check_not_capturing(stream, "prefetch_ring_configure");
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    PrefetchRingState* state = ensure_state_locked(guard.device, /*throw_on_error=*/true);
    if (state == nullptr) {
        throw std::runtime_error(
            "prefetch ring requires SM90+ (or COMFY_KITCHEN_PREFETCH_RING_SM89=1 on sm_89)");
    }

    refresh_completion_flags_locked(guard.device);
    if (g_issuer_unfinished[guard.device]) {
        retire_issuer_locked(guard.device, state, stream, /*sync=*/false, /*immediate_disable=*/false);
    } else if (has_any_pending_lifecycle_op_locked(guard.device)) {
        wait_all_lifecycle_ops_on_stream_locked(guard.device, stream);
    }

    if (count > 0 && (chunk == 0 || (chunk & 15u) != 0 || chunk > (1u << 30))) {
        throw std::invalid_argument(
            "prefetch_ring: chunk must be a positive multiple of 16 bytes (<= 1 GiB)");
    }

    const bool is_sm89 = is_device_sm89_locked(guard.device);
    const int ctas = is_sm89 ? prefetch_ring_sm89_ctas() : kIssuersSm90;
    const double pace_frac = prefetch_ring_pace_fraction(is_sm89);
    const double paced_bw = pace_frac * g_dram_bytes_per_ns[guard.device];

    const uint64_t config_gen = ++g_host_generation[guard.device];
    g_region_counts[guard.device] = count > 0 ? count : 0;
    g_issuer_ctas[guard.device] = ctas;
    uint64_t pace_ns = 0ull;
    if (count > 0 && chunk > 0 && paced_bw > 0.0) {
        const double pace_d = static_cast<double>(chunk) * static_cast<double>(ctas) / paced_bw;
        if (std::isfinite(pace_d) && pace_d > 0.0) {
            pace_ns = pace_d >= static_cast<double>(kMaxPaceNs)
                ? kMaxPaceNs
                : static_cast<uint64_t>(pace_d);
        }
    }
    g_pace_ns[guard.device] = pace_ns;
    configure_prefetch_ring_kernel<<<1, 1, 0, stream>>>(
        state,
        count > 0 ? reinterpret_cast<const PrefetchRegion*>(regions) : nullptr,
        count > 0 ? count : 0,
        lookahead, min_lead, chunk, credits, config_gen);
    check_cuda(cudaGetLastError(), "prefetch_ring configure_prefetch_ring_kernel");
    // Mark pending BEFORE cudaEventRecord.
    g_config_pending[guard.device] = true;
    g_config_event_valid[guard.device] = false;
    check_cuda(cudaEventRecord(g_config_events[guard.device], stream),
               "prefetch_ring cudaEventRecord(config)");
    g_config_event_valid[guard.device] = true;
}

void launch_prefetch_ring_disable(int device, cudaStream_t stream, bool sync) {
    CudaDeviceGuard guard(device);
    check_not_capturing(stream, "prefetch_ring_disable");
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    PrefetchRingState* state = g_states[guard.device].load(std::memory_order_acquire);
    if (state == nullptr) return;
    retire_issuer_locked(guard.device, state, stream, sync, /*immediate_disable=*/sync);
}

void launch_prefetch_ring_retire(int device, cudaStream_t stream, bool sync) {
    CudaDeviceGuard guard(device);
    check_not_capturing(stream, "prefetch_ring_retire");
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    PrefetchRingState* state = g_states[guard.device].load(std::memory_order_acquire);
    if (state == nullptr) return;
    retire_issuer_locked(guard.device, state, stream, sync, /*immediate_disable=*/true);
}

// Start the issuer for one step on the ring's side stream, strictly retiring any
// prior step's issuer and ordering all pending lifecycle writes before resetting
// `consumed` and re-summing region bytes. Eager-only: rejects CUDA graph capture
// cleanly before mutating any state or allocating resources.
void launch_prefetch_ring_start(int device, cudaStream_t stream) {
    CudaDeviceGuard guard(device);
    check_not_capturing(stream, "prefetch_ring_start");
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    PrefetchRingState* state = ensure_state_locked(guard.device, /*throw_on_error=*/true);
    if (state == nullptr) return;

    refresh_completion_flags_locked(guard.device);
    if (g_issuer_unfinished[guard.device]) {
        retire_issuer_locked(guard.device, state, stream, /*sync=*/false, /*immediate_disable=*/false);
    } else if (has_any_pending_lifecycle_op_locked(guard.device)) {
        wait_all_lifecycle_ops_on_stream_locked(guard.device, stream);
    }

    const uint64_t step_gen = ++g_host_generation[guard.device];
    reset_prefetch_ring_kernel<<<1, 1, 0, stream>>>(state, step_gen);
    check_cuda(cudaGetLastError(), "prefetch_ring reset_prefetch_ring_kernel");
    // Track reset completion on caller stream (covers empty-ring starts too).
    g_config_pending[guard.device] = true;
    g_config_event_valid[guard.device] = false;
    check_cuda(cudaEventRecord(g_config_events[guard.device], stream),
               "prefetch_ring cudaEventRecord(reset)");
    g_config_event_valid[guard.device] = true;

    // Short-circuit empty rings on the host too (zero-byte regions are additionally
    // short-circuited inside prefetch_ring_issuer_kernel before cursor init).
    if (g_region_counts[guard.device] <= 0) {
        return;
    }

    check_cuda(cudaEventRecord(g_start_events[guard.device], stream),
               "prefetch_ring cudaEventRecord(start)");
    check_cuda(cudaStreamWaitEvent(g_issue_streams[guard.device], g_start_events[guard.device], 0),
               "prefetch_ring cudaStreamWaitEvent(start)");
    const size_t staged = static_cast<size_t>(g_region_counts[guard.device]) * sizeof(PrefetchRegion);
    const bool use_staged = staged <= kMaxStagedRegionBytes;
    const size_t smem = use_staged ? staged : 0;
    const bool is_sm89 = is_device_sm89_locked(guard.device);
    const int ctas = g_issuer_ctas[guard.device] > 0
        ? g_issuer_ctas[guard.device]
        : (is_sm89 ? prefetch_ring_sm89_ctas() : kIssuersSm90);
    if (is_sm89) {
        prefetch_ring_issuer_kernel<true><<<ctas, kIssuerThreads, smem, g_issue_streams[guard.device]>>>(
            state, step_gen, use_staged, g_pace_ns[guard.device]);
    } else {
        prefetch_ring_issuer_kernel<false><<<ctas, kIssuerThreads, smem, g_issue_streams[guard.device]>>>(
            state, step_gen, use_staged, g_pace_ns[guard.device]);
    }
    check_cuda(cudaGetLastError(), "prefetch_ring prefetch_ring_issuer_kernel");
    // Mark issuer unfinished BEFORE cudaEventRecord.
    g_issuer_unfinished[guard.device] = true;
    g_retire_event_valid[guard.device] = false;
    check_cuda(cudaEventRecord(g_retire_events[guard.device], g_issue_streams[guard.device]),
               "prefetch_ring cudaEventRecord(retire)");
    g_retire_event_valid[guard.device] = true;
}

void launch_prefetch_ring_once(
    int device, const uint64_t* regions, int count, uint64_t max_bytes,
    uint32_t chunk, cudaStream_t stream) {
    CudaDeviceGuard guard(device);
    // Check capture BEFORE locking or initializing/allocating state.
    check_not_capturing(stream, "prefetch_ring_once");
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    PrefetchRingState* state = ensure_state_locked(guard.device, /*throw_on_error=*/true);
    if (state == nullptr) {
        throw std::runtime_error(
            "prefetch_once requires SM90+ (or COMFY_KITCHEN_PREFETCH_RING_SM89=1 on sm_89)");
    }
    if (count <= 0) {
        return;
    }
    if (regions == nullptr || chunk == 0 || (chunk & 15u) != 0 || chunk > (1u << 30)) {
        throw std::invalid_argument(
            "prefetch_once: chunk must be a positive multiple of 16 bytes (<= 1 GiB)");
    }

    refresh_completion_flags_locked(guard.device);
    if (g_issuer_unfinished[guard.device]) {
        retire_issuer_locked(guard.device, state, stream, /*sync=*/false, /*immediate_disable=*/false);
    } else if (has_any_pending_lifecycle_op_locked(guard.device)) {
        wait_all_lifecycle_ops_on_stream_locked(guard.device, stream);
    }

    // Advance monotonic generation on caller stream (disabling any lingering ring credits)
    // so retire() can cancel this oneshot cleanly without disturbing consumer accounting.
    const uint64_t oneshot_gen = ++g_host_generation[guard.device];
    disable_prefetch_ring_kernel<<<1, 1, 0, stream>>>(state, oneshot_gen);
    check_cuda(cudaGetLastError(), "prefetch_once disable_prefetch_ring_kernel");
    g_config_pending[guard.device] = true;
    g_config_event_valid[guard.device] = false;
    check_cuda(cudaEventRecord(g_config_events[guard.device], stream),
               "prefetch_once cudaEventRecord(gen)");
    g_config_event_valid[guard.device] = true;

    check_cuda(cudaEventRecord(g_start_events[guard.device], stream),
               "prefetch_once cudaEventRecord(start)");
    check_cuda(cudaStreamWaitEvent(g_issue_streams[guard.device], g_start_events[guard.device], 0),
               "prefetch_once cudaStreamWaitEvent(start)");

    const bool is_sm89 = is_device_sm89_locked(guard.device);
    const int ctas = is_sm89 ? prefetch_ring_sm89_ctas() : kIssuersSm90;
    const double pace_frac = prefetch_ring_pace_fraction(is_sm89);
    const double paced_bw = pace_frac * g_dram_bytes_per_ns[guard.device];
    uint64_t pace_ns = 0ull;
    if (paced_bw > 0.0) {
        const double pace_d = static_cast<double>(chunk) * static_cast<double>(ctas) / paced_bw;
        if (std::isfinite(pace_d) && pace_d > 0.0) {
            pace_ns = pace_d >= static_cast<double>(kMaxPaceNs)
                ? kMaxPaceNs
                : static_cast<uint64_t>(pace_d);
        }
    }

    const size_t staged = static_cast<size_t>(count) * sizeof(PrefetchRegion);
    const bool use_staged = staged <= kMaxStagedRegionBytes;
    const size_t smem = use_staged ? staged : 0;
    if (is_sm89) {
        prefetch_ring_oneshot_kernel<true><<<ctas, kIssuerThreads, smem, g_issue_streams[guard.device]>>>(
            state, reinterpret_cast<const PrefetchRegion*>(regions), count,
            max_bytes, chunk, oneshot_gen, use_staged, pace_ns);
    } else {
        prefetch_ring_oneshot_kernel<false><<<ctas, kIssuerThreads, smem, g_issue_streams[guard.device]>>>(
            state, reinterpret_cast<const PrefetchRegion*>(regions), count,
            max_bytes, chunk, oneshot_gen, use_staged, pace_ns);
    }
    check_cuda(cudaGetLastError(), "prefetch_once prefetch_ring_oneshot_kernel");
    // Mark issuer unfinished BEFORE cudaEventRecord so retire() drains this oneshot.
    g_issuer_unfinished[guard.device] = true;
    g_retire_event_valid[guard.device] = false;
    check_cuda(cudaEventRecord(g_retire_events[guard.device], g_issue_streams[guard.device]),
               "prefetch_once cudaEventRecord(retire)");
    g_retire_event_valid[guard.device] = true;
}

// Synchronous copy of the target device's state counters.
void prefetch_ring_read_counters(int device, PrefetchRingState* host) {
    *host = PrefetchRingState{};
    CudaDeviceGuard guard(device, /*throw_on_error=*/false);
    if (!guard.ok) return;
    std::lock_guard<std::mutex> lock(g_device_mutex[guard.device]);
    PrefetchRingState* state = g_states[guard.device].load(std::memory_order_acquire);
    if (state != nullptr) {
        check_cuda(cudaMemcpy(host, state, sizeof(*host), cudaMemcpyDeviceToHost),
                   "prefetch_ring cudaMemcpy(counters)");
    }
}
