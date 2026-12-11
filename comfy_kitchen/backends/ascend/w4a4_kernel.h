// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>

int ck_w4_pack(void* x, void* out, uint32_t count, aclDataType dtype, aclrtStream stream);
size_t ck_w4_plan_size();
bool ck_w4_plan(int m, int n, int k, void* bytes, uint64_t* workspace);
int ck_w4_launch(void* a, void* w, void* out, void* workspace, aclrtStream stream, const void* plan);
