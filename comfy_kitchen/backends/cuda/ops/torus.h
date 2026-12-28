// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace torus {

struct Shape {
    int batch, heads, height, width, text;
    int blocks_y, blocks_x, phase_y, phase_x, dim;
};

size_t workspace_size(Shape shape);

void launch(const void* q, const void* k, const void* v, const float* rope_y, const float* rope_x,
            void* out, void* workspace, Shape shape, cudaStream_t stream);

}  // namespace torus
