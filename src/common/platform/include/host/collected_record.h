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
 * @file collected_record.h
 * @brief A host-collected diagnostic record together with the run that produced it.
 *
 * Streams belonging to a device execution are kept together under their
 * execution sequence. Other streams carry the buffer's run epoch on each
 * row, since the buffer may already have been reused by the time of export.
 */

#pragma once

#include <cstdint>

template <typename Record>
struct CollectedRecord {
    Record record;
    uint64_t run_epoch;  // Zero for streams owned by an execution.
    uint32_t local_seq;  // Buffer generation within the producing run.
};
