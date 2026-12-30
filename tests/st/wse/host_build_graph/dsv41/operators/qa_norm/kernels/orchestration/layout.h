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
inline constexpr unsigned gamma_bytes = 256;
inline constexpr unsigned qr_bytes = 256;
inline constexpr unsigned qr_codes_bytes = 128;
inline constexpr unsigned qr_scales_bytes = 4;
inline constexpr unsigned packet_bytes = qr_codes_bytes + qr_scales_bytes;
constexpr unsigned result_bytes(bool publish) { return packet_bytes + (publish ? qr_bytes : 0); }
}  // namespace qa_norm_layout
