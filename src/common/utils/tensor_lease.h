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

#pragma once

#include <cstddef>

/**
 * A run's transfer record for one nonempty HOST/H2D argument. The caller
 * owns the host bytes and the platform owns the device staging block.
 * Copy-in and copy-back borrow the slice at different points in the run.
 * Retiring the binding only clears the record.
 */
struct TensorLease {
    void *host_ptr;
    void *dev_ptr;
    size_t size;
    // false for pure OUTPUT tensors: the kernel defines every byte it writes and
    // the host content means nothing, so the start-of-execution H2D is skipped.
    // IN / INOUT / unknown keep the safe default of copying in.
    bool needs_copy_in = true;
    // false for read-only INPUT tensors: they are never written by the kernel,
    // so the end-of-run D2H copy-back is skipped. OUTPUT/INOUT/unknown
    // keep the safe default of copying back.
    bool needs_copy_back = true;
};
