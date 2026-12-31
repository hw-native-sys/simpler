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
#include "orchestration.h"

// ── Entry Contracts ───────────────────
namespace {
using namespace dsv41;
using namespace dsv41::engram;
void decode(const ChipTaskArgs &, Fields &);
}  // namespace

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    Fields f;
    decode(args, f);
    orchestrate(f);
}

// ── Argument Decoding ─────────────────

namespace {
void decode(const ChipTaskArgs &args, Fields &f) {
    if (args.tensor_count() != 424 || args.scalar_count() != 11) throw std::invalid_argument("invalid Engram entry");
    f.observe = args.scalar<unsigned>(0);
    for (unsigned r = 0; r < 80; ++r) {
        f.cores[r] = (args.scalar<uint64_t>(1 + r / 8) >> (8 * (r % 8))) & 255;
        f.x[r] = args.tensor(r).ref();
        f.y[r] = args.tensor(80 + r).ref();
        f.models[r] = args.tensor(160 + r).ref();
        f.workspace[r] = args.tensor(240 + r).ref();
    }
    decode_fields(f, args, 320);
}
}  // namespace
