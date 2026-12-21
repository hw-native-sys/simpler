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

#include "aicpu/platform_entry_args.h"
#include "common/kernel_args.h"
#include "entry_args_codec.h"
#include "runtime.h"

namespace simpler::tmr {

inline bool admit_launch_entry(
    const Runtime &runtime, const PlatformEntryArgs &view, const EntryCallableIdentity &registered,
    EntryArgsStorage *output
) {
    if (!registered_entry_counts_match(registered, view.tensor_count, view.scalar_count) || view.args_base == nullptr ||
        view.source != static_cast<uint32_t>(EntryArgsSource::RuntimeLaunch) ||
        runtime.get_entry_args_source() != EntryArgsSource::RuntimeLaunch ||
        view.runtime_descriptor_offset != LAUNCH_ENVELOPE_HEADER_BYTES ||
        view.runtime_descriptor_bytes != RUNTIME_LAUNCH_DESCRIPTOR_BYTES ||
        view.offset != runtime_launch_payload_offset(view.runtime_descriptor_bytes) ||
        view.tensor_count != runtime.get_entry_tensor_count() ||
        view.scalar_count != runtime.get_entry_scalar_count() ||
        registered.callable_id != runtime.get_active_callable_id() ||
        registered.generation != runtime.dev.callable_generation_)
        return false;
    const auto &header = *static_cast<const KernelArgs *>(view.args_base);
    const EntryCallableIdentity actual{
        registered.callable_id, registered.generation, view.tensor_count, view.scalar_count
    };
    const size_t bytes = entry_payload_bytes(actual.tensor_count, actual.scalar_count);
    if (header.runtime_descriptor_bytes != view.runtime_descriptor_bytes ||
        header.runtime_section.descriptor_offset != view.runtime_descriptor_offset ||
        header.runtime_section.packet_bytes < view.offset || header.runtime_section.packet_bytes - view.offset != bytes)
        return false;
    const auto *payload = static_cast<const unsigned char *>(view.args_base) + view.offset;
    return consume_entry_payload(payload, bytes, actual, output);
}

}  // namespace simpler::tmr
