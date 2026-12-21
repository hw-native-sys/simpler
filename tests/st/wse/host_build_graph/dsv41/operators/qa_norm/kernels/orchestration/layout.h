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
#include <stdint.h>
namespace qa_norm_layout {
inline constexpr uint64_t gamma = 0, gamma_bytes = 256;
inline constexpr uint64_t qr = 448, qr_bytes = 256;
inline constexpr uint64_t qr_codes = 256, qr_codes_bytes = 128;
inline constexpr uint64_t qr_scales = 384, qr_scales_bytes = 4;
static_assert(qr_codes + qr_codes_bytes == qr_scales);
}  // namespace qa_norm_layout
