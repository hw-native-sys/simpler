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
 * @file acl_hal_device.h
 * @brief ACL-logical to driver-visible device-id translation for direct HAL calls.
 */
#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>

#include "common/unified_log.h"

namespace pto {

/**
 * Translate an ACL/rt *logical* device id into the *driver-visible* id that the
 * raw driver HAL indexes. The strict lookup reports an unresolved mapping
 * as std::nullopt. Only the HAL wrapper falls back to a logical id.
 *
 * Contract — every device id crossing into the driver must pick the right space:
 *   - Direct `hal*` / `dlsym`'d driver calls (`halMemCtl`, `halGetDeviceInfo*`,
 *     ...) index the driver-visible space and MUST translate through this
 *     wrapper: `hal_fn(acl_to_hal_device_id(device_id))`.
 *   - ACL/rt entry points (`aclrtSetDevice`, `rtMalloc`, `rtMemcpy`, stream
 *     APIs, ...) take the logical id and MUST NOT.
 *   - `aclrtMemAccessDesc::location.id` is Runtime-dependent on A2/A3:
 *     CANN 9.0.0 was measured to consume driver-visible ids, 9.3.0 ACL-logical
 *     ids; the version where the interpretation changed is unknown (issue #2884).
 *     A5 consumes logical ids. The A2/A3 communication-window, region VMM and
 *     A5 communication-window paths rely on MapMem's automatic read/write grant
 *     to the allocating/importing device. Direct Host access to an imported
 *     counter uses a separate HOST grant with location.id = 0.
 *     `aclrtPhysicalMemProp::location.id` stays logical.
 *
 * `ASCEND_RT_VISIBLE_DEVICES` renumbers the logical space to `0..N-1` while the
 * HAL keeps indexing the driver-visible space. A direct HAL call made with the
 * logical id then targets the wrong device (`rc=42`). The lookup returns the identity
 * when the variable is unset (legacy / no isolation).
 *
 * The whole list is validated before any entry is trusted: one malformed token
 * invalidates all entries. A pre-fork placement query passes report=false to
 * avoid starting a logger and discards the hint on failure. HAL calls log a
 * warning when they have to use the original logical id.
 *
 * Note: the returned value is the *driver-visible* id, which need not equal the
 * absolute physical (`npu-smi`) id — a container-level `ASCEND_VISIBLE_DEVICES`
 * remaps the driver's own numbering, and `ASCEND_RT_VISIBLE_DEVICES` indexes
 * into that already-remapped set. Indexing the driver-visible set is exactly
 * what the HAL needs.
 */
inline std::optional<int64_t> try_acl_to_hal_device_id(int64_t logical_id, bool report) {
    if (logical_id < 0) return std::nullopt;
    const char *vis = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
    if (vis == nullptr || vis[0] == '\0') {
        return logical_id;
    }
    const std::string_view list(vis);
    int64_t idx = 0;
    int64_t driver_id = -1;  // driver-visible id at logical_id, once seen
    std::size_t pos = 0;
    while (pos < list.size()) {
        while (pos < list.size() && (list[pos] == ' ' || list[pos] == ',')) {
            ++pos;
        }
        if (pos >= list.size()) {
            break;
        }
        int value = 0;
        const auto [ptr, ec] = std::from_chars(list.data() + pos, list.data() + list.size(), value);
        // from_chars reports the token end via ptr and overflow via ec; a token
        // must also be terminated by a list delimiter or end-of-string ("6x" is
        // malformed), and negative ids are invalid.
        const bool terminated = ptr == list.data() + list.size() || *ptr == ' ' || *ptr == ',';
        if (ptr == list.data() + pos || ec != std::errc() || value < 0 || !terminated) {
            if (report) {
                LOG_WARN(
                    "ASCEND_RT_VISIBLE_DEVICES=\"%s\" is malformed; using logical device id %lld unremapped", vis,
                    static_cast<long long>(logical_id)
                );
            }
            return std::nullopt;
        }
        if (idx == logical_id) {
            driver_id = value;
        }
        ++idx;
        pos = static_cast<std::size_t>(ptr - list.data());
    }
    if (driver_id < 0) {
        if (report) {
            LOG_WARN(
                "logical device id %lld is out of range of ASCEND_RT_VISIBLE_DEVICES=\"%s\" (%lld visible); "
                "using it unremapped",
                static_cast<long long>(logical_id), vis, static_cast<long long>(idx)
            );
        }
        return std::nullopt;
    }
    if (report) {
        LOG_DEBUG(
            "device id: acl %lld -> hal %lld", static_cast<long long>(logical_id), static_cast<long long>(driver_id)
        );
    }
    return driver_id;
}

inline int64_t acl_to_hal_device_id(int64_t logical_id) {
    return try_acl_to_hal_device_id(logical_id, /*report=*/true).value_or(logical_id);
}

}  // namespace pto
