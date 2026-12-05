// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <climits>
#include <cstddef>

namespace comfy_deco::detail {

// Q4 is token-major packed FP4. The output is token-major BF16.
// Each split pair owns layout::split_pair_bytes and one uint32 counter.
struct CoreArguments {
    const void* q4;
    const void* q_sf;
    const void* score_scale;
    const void* v4_scale;
    const void* image;
    void* out;
    void* scratch;
};

cudaError_t launch(const CoreArguments& args, int sequence, int heads, int sms,
                   bool single_writer, cudaStream_t stream);

// Route short calls to SDPA. Keep row indices safe when rounding up a
// 256-thread tag block, and reserve room for two records or CTAs per head-tile.
inline constexpr int min_sequence = 4096;
inline constexpr int max_sequence = INT_MAX - 255;
inline constexpr int max_head_tiles = INT_MAX / 2;

inline bool shape_supported(std::size_t sequence, std::size_t heads) {
    return sequence >= min_sequence && sequence <= max_sequence && heads > 0 &&
           heads <= max_head_tiles / ((sequence + 127) / 128);
}

} // namespace comfy_deco::detail

#ifdef COMFY_DECO_CCS
namespace comfy_deco {

inline constexpr int compiled_architectures[] = {COMFY_DECO_CCS};

inline bool arch_supported(int cc) {
    for (int image : compiled_architectures)
        if (image == cc) return true;
    return false;
}

} // namespace comfy_deco
#endif
