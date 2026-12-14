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

#include "common/sidecar_device.h"

namespace simpler {

class A5SidecarMemory {
public:
    __aicore__ explicit A5SidecarMemory(__gm__ uint64_t *base) :
        base_(base) {}

    __aicore__ uint64_t now() const { return get_sys_cnt(); }
    __aicore__ uint64_t read(uint64_t offset) const { return ld_dev(base_ + offset, 0); }
    __aicore__ void write(uint64_t offset, uint64_t word) const { base_[offset] = word; }

    __aicore__ void flush_request(uint64_t offset, uint64_t bytes) const {
        constexpr uint64_t kCacheLineBytes = 64;
        dsb(DSB_DDR);
        for (uint64_t i = 0; i < bytes; i += kCacheLineBytes) {
            dcci(base_ + offset + i / sizeof(uint64_t), SINGLE_CACHE_LINE, CACHELINE_OUT);
        }
    }

    __aicore__ uint64_t observe(uint64_t offset) const {
        const auto sequence = read(offset);
        dsb(DSB_DDR);
        return sequence;
    }

    __aicore__ void publish(uint64_t offset, uint64_t sequence) const {
        // Complete request writeback before publishing the doorbell.
        // A second drain completes the doorbell before slot reuse or exit.
        dsb(DSB_DDR);
        st_dev(sequence, base_ + offset, 0);
        dsb(DSB_DDR);
    }

private:
    __gm__ uint64_t *base_;
};

using A5SidecarDevice = SidecarDevice<A5SidecarMemory>;

}  // namespace simpler
