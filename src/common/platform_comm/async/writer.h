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

#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async {

// Opaque to the common layer. Runtimes stash a reservation serial or a slab index here.
struct CompletionReservation {
    uint64_t opaque0{0};
    uint64_t opaque1{0};
    uint32_t capacity{0};
    bool valid{false};
};

template <typename Writer>
inline __aicore__ bool reserve(Writer &writer, uint32_t upper_bound, CompletionReservation &reservation) {
    return writer.reserve(upper_bound, reservation);
}

template <typename Writer>
inline __aicore__ bool commit(Writer &writer, CompletionReservation &reservation, const CompletionToken &token) {
    return writer.commit(reservation, token);
}

template <typename Writer>
inline __aicore__ bool finish(Writer &writer, CompletionReservation &reservation, uint32_t actual_count) {
    return writer.finish(reservation, actual_count);
}

template <typename Writer>
inline __aicore__ void fail(Writer &writer, int32_t error_code) {
    writer.fail(error_code);
}

template <typename Writer>
inline __aicore__ void publish(Writer &writer) {
    writer.publish();
}

}  // namespace simpler::comm::async
