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
namespace wo_layout {
constexpr uint64_t Codes = 0;
constexpr uint64_t CodesBytes = 32768;
constexpr uint64_t Scales = 32768;
constexpr uint64_t ScalesBytes = 1024;
constexpr uint64_t Wa = 33792;
constexpr uint64_t WaBytes = 524288;
constexpr uint64_t Sa = 558080;
constexpr uint64_t SaBytes = 16384;
constexpr uint64_t Wb = 574464;
constexpr uint64_t WbBytes = 655360;
constexpr uint64_t Sb = 1229824;
constexpr uint64_t SbBytes = 20480;
constexpr uint64_t Partial = 1250304;
constexpr uint64_t PartialBytes = 163840;
constexpr uint64_t Out = 1414144;
constexpr uint64_t OutBytes = 1024;
constexpr uint64_t ArenaBytes = 1415168;
constexpr uint64_t PublishedBytes = 10485760;
constexpr uint64_t GmOffset = 4096;
}  // namespace wo_layout
