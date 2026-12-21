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
#include <cstdint>

// Capture-only kernel ABI. The client checks this symbol on the invoked ELF,
// including kernels which contain no PTO instructions.
extern "C" {
[[gnu::used, gnu::visibility("default")]] inline unsigned char wse_pto_memory_probe = 1;

[[gnu::noipa, gnu::used, gnu::visibility("default")]] inline void wse_pto_begin(
    const char *opcode, const void *address, int64_t rows, int64_t columns, int64_t row_stride, unsigned element_bytes
) {
    asm volatile(""
                 :
                 : "r"(opcode), "r"(address), "r"(rows), "r"(columns), "r"(row_stride), "r"(element_bytes)
                 : "memory");
}
[[gnu::noipa, gnu::used, gnu::visibility("default")]] inline void wse_pto_end() { asm volatile("" ::: "memory"); }
}
