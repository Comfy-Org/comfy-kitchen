// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Per-device hardware queries shared by the launchers that pick a schedule.
#pragma once

#include <atomic>
#include <cstring>

#include <hip/hip_runtime.h>

namespace comfy::hip_backend {

// Evaluates Select(device) once per device ordinal and caches the result.
template <bool (*Select)(int)>
inline bool cached_device_query() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    if (device < 0 || device >= kMaxDevices) return Select(device);

    int selected = cache[device].load(std::memory_order_relaxed);
    if (selected == 0) {
        selected = Select(device) ? 2 : 1;
        cache[device].store(selected, std::memory_order_relaxed);
    }
    return selected == 2;
}

inline bool select_nonduplicated_wmma(int device) {
    hipDeviceProp_t properties{};
    return hipGetDeviceProperties(&properties, device) == hipSuccess &&
        (std::strncmp(properties.gcnArchName, "gfx117", 6) == 0 ||
         std::strncmp(properties.gcnArchName, "gfx12", 5) == 0);
}

enum class DeviceArchKind : int {
    kUnknown = 0,      // HIP query failed; never cached so subsequent calls retry
    kRdna2Dot = 1,     // gfx1030-gfx1036 (sdot4/sdot8/udot4, no WMMA)
    kWmma = 2,         // gfx11/gfx12 (WMMA matrix cores)
    kUnsupported = 3,  // Recognized non-supported gfx target
};

inline DeviceArchKind query_device_arch(int device) {
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, device) != hipSuccess) {
        return DeviceArchKind::kUnknown;
    }
    const char* arch = properties.gcnArchName;
    if (std::strncmp(arch, "gfx103", 6) == 0 &&
        arch[6] >= '0' && arch[6] <= '6' &&
        (arch[7] == '\0' || arch[7] == ':')) {
        return DeviceArchKind::kRdna2Dot;
    }
    if (std::strncmp(arch, "gfx11", 5) == 0 || std::strncmp(arch, "gfx12", 5) == 0) {
        return DeviceArchKind::kWmma;
    }
    return DeviceArchKind::kUnsupported;
}

inline DeviceArchKind cached_device_arch(int device) {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return query_device_arch(device);

    int stored = cache[device].load(std::memory_order_relaxed);
    if (stored == static_cast<int>(DeviceArchKind::kUnknown)) {
        const DeviceArchKind kind = query_device_arch(device);
        if (kind != DeviceArchKind::kUnknown) {
            cache[device].store(static_cast<int>(kind), std::memory_order_relaxed);
        }
        return kind;
    }
    return static_cast<DeviceArchKind>(stored);
}

inline DeviceArchKind device_arch_for_current_device() {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return DeviceArchKind::kUnknown;
    return cached_device_arch(device);
}

inline DeviceArchKind device_arch_for_pointer(const void* ptr) {
    if (ptr != nullptr) {
        hipPointerAttribute_t attr{};
        if (hipPointerGetAttributes(&attr, ptr) == hipSuccess && attr.device >= 0) {
            return cached_device_arch(attr.device);
        }
    }
    return device_arch_for_current_device();
}

// gfx12 and gfx117 use the non-duplicated WMMA operand layout. The tuned
// INT8 GEMM and 512-thread ConvRot schedules were tuned on these targets;
// other WMMA targets keep the generic schedules.
inline bool use_nonduplicated_wmma_schedule() {
    return cached_device_query<select_nonduplicated_wmma>();
}

// RDNA2 (gfx1030-gfx1036) has no WMMA matrix cores but has native v_dot4c_i32_i8
// (sdot4) and v_dot8_i32_i4 (sdot8) instructions.
inline bool is_rdna2_dot_device() {
    return device_arch_for_current_device() == DeviceArchKind::kRdna2Dot;
}

}  // namespace comfy::hip_backend
