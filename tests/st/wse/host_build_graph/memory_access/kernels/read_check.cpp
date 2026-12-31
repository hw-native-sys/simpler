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
#include <pto/pto-inst.hpp>
#include <cstring>
#include "tensor.h"
#include "wse/sa.h"
#include "wse/tensor_store.h"
#include "wse/tstore_with_notify.h"

extern "C" void kernel_entry(int64_t *args) {
    auto address = [](int64_t desc) {
        return reinterpret_cast<int32_t *>(reinterpret_cast<const Tensor *>(desc)->buffer.addr);
    };
    auto *peer = address(args[0]), *local = address(args[1]);
    using Row = pto::global_tensor<int32_t, pto::RowMajor<1, 8>>;
    using Tile = pto::VecTileM16<int32_t, 1, 8>;
    Row source(peer), result(local);
    Tile values, indices;
    switch (args[2]) {
    case 0:
        pto::TLOAD(values, source);
        pto::TSTORE(result, values);
        break;
    case 1:
        *local = *static_cast<volatile int32_t *>(peer);
        break;
    case 2:
        std::memcpy(local, peer, 32);
        break;
    case 3:
        pto::TLOAD(indices, result);
        pto::MGATHER(values, source, indices);
        pto::TSTORE(result, values);
        break;
    case 5:
    case 6:
    case 7:
    case 9:
    case 10: {
        // A failure at kernel return is too late if this operation already published data.
        const auto key = get_kernel_sync_region(args).at(0, 8, 8);
        // A publication that reaches the counter would overflow instead of reporting the read fault.
        if (args[2] == 6 || args[2] == 9) wse::bind_sa(args).init(key, UINT32_MAX);
        (void)*static_cast<volatile int32_t *>(peer);
        if (args[2] == 5) {
            auto event = wse::dma_copy_async(
                args, {reinterpret_cast<uintptr_t>(peer), reinterpret_cast<uintptr_t>(local), 1, 4, 0, 0,
                       reinterpret_cast<uintptr_t>(peer + 1)}
            );
            wse::dma_wait_source(args, event);
        } else if (args[2] == 6) {
            wse::bind_sa(args).publish(key, 4);
        } else if (args[2] == 10) {
            wse::bind_sa(args).init(key);
        } else {
            pto::TLOAD(values, result);
            if (args[2] == 9) wse::tstore_publish(args, source, values, key);
            else wse::tstore_with_notify(args, *reinterpret_cast<const Tensor *>(args[0]), values);
        }
        throw std::runtime_error("publication returned after a remote read");
    }
    case 8: {
        using Packed = __fp4_e2m1x2;
        pto::Tile<pto::Location::Vec, Packed, 1, 32, pto::BLayout::CubeM16> packed;
        pto::global_tensor<Packed, pto::RowMajor<1, 32>> input(reinterpret_cast<Packed *>(local));
        pto::TLOAD(packed, input);
        wse::tstore_with_notify(args, *reinterpret_cast<const Tensor *>(args[0]), packed);
        break;
    }
    case 11: {
        struct __attribute__((packed, may_alias)) Record {
            uint8_t tag;
            int32_t value;
        };
        *local = reinterpret_cast<volatile Record *>(peer)->value;
        break;
    }
    case 12:
        *local = __atomic_load_n(peer, __ATOMIC_ACQUIRE);
        break;
    case 13:
        std::memcpy(local, peer, reinterpret_cast<const Tensor *>(args[0])->nbytes());
        break;
    case 14:
        std::memmove(local, peer, reinterpret_cast<const Tensor *>(args[0])->nbytes());
        break;
    case 15:
        std::memmove(peer, local, reinterpret_cast<const Tensor *>(args[1])->nbytes());
        break;
    default:
        pto::TLOAD(values, result);
        pto::TSTORE(source, values);
    }
}
