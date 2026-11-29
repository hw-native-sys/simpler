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
#include "calendar_sync.h"
#include <ostream>

namespace wse {
inline const char *sync_role_name(WseSyncRole role) {
    switch (role) {
    case WseSyncRole::COMPLETION:
        return "completion";
    case WseSyncRole::BLOCK_JOIN:
        return "block_join";
    case WseSyncRole::GROUP_ARRIVAL:
        return "group_arrival";
    case WseSyncRole::PREDECESSOR:
        return "predecessor";
    }
    return "unknown";
}
inline void write_sync_word(std::ostream &out, const WseSyncWord &w) {
    out << "{\"role\":\"" << sync_role_name(w.role) << "\",\"task_id\":" << w.task;
    if (w.block != UINT32_MAX) out << ",\"block_idx\":" << w.block;
    out << ",\"offset\":" << w.offset << ",\"bytes\":" << sizeof(uint32_t) << ",\"initial\":" << w.initial
        << ",\"target\":" << w.target << '}';
}
inline void write_sync_words(std::ostream &out, const WseSyncWord *words, uint64_t count) {
    out << '[';
    for (uint64_t i = 0; i < count; ++i) {
        if (i) out << ',';
        write_sync_word(out, words[i]);
    }
    out << ']';
}
}  // namespace wse
