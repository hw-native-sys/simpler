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

#include "common/hscb_group.h"

namespace simpler::hscb {

// The CANN 9.3 toolchain exposes the instructions but lacks the dav_9201 GroupSync header.
inline __aicore__ void send(uint64_t payload, uint64_t offset) {
#if defined(__DAV_VEC__)
    constexpr bool vector = true;
#else
    constexpr bool vector = false;
#endif
    const auto port = wait_port(get_only_coreid(), vector) + offset;
    __st_hscb(payload, port, 0, static_cast<bisheng::cce::HscbReqType>(true));
}

inline __aicore__ void record(uint32_t group) { send(record_command(get_acsqid(), group), 8); }

inline __aicore__ void await_reply() {
    __wait_ast_scb(0, 1, PIPE_S);
    set_ipc_scb_0(0);
}

// Only the owner clears a group. WaitClr needs a subsequent Record to complete.
inline __aicore__ void reset(uint32_t group) {
    set_ipc_scb_0(0);
    send(wait_command(get_acsqid(), group, 1) | CLEAR, 0);
    record(group);
    await_reply();
}

// Ordinary Wait preserves the cumulative count for late and concurrent consumers.
inline __aicore__ void wait(uint32_t group, uint32_t target) {
    set_ipc_scb_0(0);
    send(wait_command(get_acsqid(), group, target), 0);
    await_reply();
}

}  // namespace simpler::hscb
