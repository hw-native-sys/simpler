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
#include "k_path.hpp"
#include "../../../../common/linx_core_context.h"
#include "tensor.h"
#include "intrinsic.h"
using namespace dsv41_li_frontend;
template <class T>
static T *ptr(int64_t value) {
    auto *t = reinterpret_cast<Tensor *>(value);
    return reinterpret_cast<T *>(t->buffer.addr) + t->start_offset;
}
extern "C" void k_post_entry4threads(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const unsigned pe = get_pe_id();
        auto block = wse::init_block_group(args);
        block.sync();
        KPostArgs post{
            ptr<float>(args[0]),
            ptr<__bf16>(args[1]),
            ptr<float>(args[2]),
            ptr<float>(args[3]),
            ptr<__bf16>(args[4]),
            ptr<__bf16>(args[5]),
            ptr<__bf16>(args[6]),
            ptr<__bf16>(args[7]),
            ptr<float>(args[8]),
            0,
            3
        };
        if (args[12] == 0) k_postprocess<true>(post, pe, block, ptr<uint8_t>(args[9]));
        else k_postprocess<false>(post, pe, block, ptr<uint8_t>(args[9]));
        block.sync();
        for (unsigned row = pe; row < 3; row += 4) {
            using Payload = pto::VecTileM32<uint8_t, 32, 4, 32, 2>;
            using Scale = pto::VecTileM32<uint8_t, 32, 4, 1, 4>;
            Payload payload;
            Scale scale;
            pto::global_tensor<uint8_t, pto::RowMajor<32, 2>> src_payload(ptr<uint8_t>(args[9]) + row * 68),
                dst_payload(ptr<uint8_t>(args[10]) + row * 64);
            pto::global_tensor<uint8_t, pto::RowMajor<32, 4>> src_scale(ptr<uint8_t>(args[9]) + row * 68 + 64),
                dst_scale(ptr<uint8_t>(args[11]) + row * 4);
            pto::TLOAD(payload, src_payload);
            pto::TSTORE(dst_payload, payload);
            pto::TLOAD(scale, src_scale);
            pto::TSTORE(dst_scale, scale);
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { k_post_entry4threads(args); }
