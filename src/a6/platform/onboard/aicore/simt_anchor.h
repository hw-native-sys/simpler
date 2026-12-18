/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

/**
 * @file simt_anchor.h
 * @brief VF classification for the A6 dispatcher.
 *
 * The dispatcher calls separately compiled vector kernels. The anchor exposes
 * both SIMD and SIMT operations to bisheng so the dispatcher ELF carries the
 * mixed VF type. The anchor uses the builtins provided by dav-920r1-vec.
 */

#ifndef PLATFORM_A6_AICORE_SIMT_ANCHOR_H_
#define PLATFORM_A6_AICORE_SIMT_ANCHOR_H_

#ifdef __DAV_VEC__

#include <cstdint>

// `__simt_vf__` (cce_simt_entry + noinline) marks this as the SIMT VF kernel
// bisheng's meta-section pass keys on; the threadIdx read keeps it a genuine
// vector-thread body so the kernel is not folded away.
// Internal linkage keeps the anchor out of the launchable kernel list.
static __simt_vf__ LAUNCH_BOUND(1024) __aicore__ void simt_meta_anchor_kernel(__gm__ uint32_t *sink) {
    sink[threadIdx.x] = threadIdx.x;
}

// SIMD VF companion: marks the entry as also using the SIMD vector unit so
// bisheng classifies it SIMD_SIMT_MIX_VF(4) rather than SIMT_VF_ONLY(3). The
// shared SU dispatcher routes both SIMD and SIMT task .o files, so the entry
// must advertise MIX or runtime rejects SIMD launches (107000 param-invalid).
__simd_vf__ __aicore__ void simd_meta_anchor_kernel(__ubuf__ uint32_t *ub) { ub[0] = ub[0] + 1; }

// always_inline so the async_invoke lands inside KERNEL_ENTRY's own body — the
// final link is `ld -r` (relocatable, not LTO), so cross-TU inlining requires
// the definition to be visible at the call site. Inlining is what attaches the
// SIMT tag to the *entry* function's `.ascend.meta` section, which is the one
// runtime reads at register time.
__attribute__((always_inline)) inline __aicore__ void simt_meta_anchor(__gm__ uint32_t *sink) {
    cce::async_invoke<simt_meta_anchor_kernel>(cce::dim3{1, 1, 1}, sink);
    simd_meta_anchor_kernel((__ubuf__ uint32_t *)0);
}

#endif  // __DAV_VEC__

#endif  // PLATFORM_A6_AICORE_SIMT_ANCHOR_H_
