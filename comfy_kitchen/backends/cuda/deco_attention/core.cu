// SPDX-License-Identifier: Apache-2.0
#include "core.cuh"

namespace comfy_deco::detail {

template <int TailStage>
cudaError_t launch_tail(const CoreArguments& args, int sequence, int heads, int sms,
                        bool single_writer, cudaStream_t stream) {
    return single_writer ? launch_policy<TailStage, true>(args, sequence, heads, sms, stream)
                         : launch_policy<TailStage, false>(args, sequence, heads, sms, stream);
}

cudaError_t launch(const CoreArguments& args, int sequence, int heads, int sms,
                   bool single_writer, cudaStream_t stream) {
    switch (((sequence - 1) / 128) % 4) {
    case 0: return launch_tail<0>(args, sequence, heads, sms, single_writer, stream);
    case 1: return launch_tail<1>(args, sequence, heads, sms, single_writer, stream);
    case 2: return launch_tail<2>(args, sequence, heads, sms, single_writer, stream);
    default: return launch_tail<3>(args, sequence, heads, sms, single_writer, stream);
    }
}

} // namespace comfy_deco::detail
