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

#include <cstddef>

#include "aicpu/platform_aicpu_affinity.h"

// Shared invocation protocol; platform gates still decide which callbacks work.
struct NativeInvocationEntry {
    int32_t callbacks;
    uint64_t result_base;
    uint64_t result_epoch;
    int32_t (*begin)(int32_t, uint64_t, uint64_t);
    void (*reset)();
    int32_t (*finish)(int32_t, int32_t, void (*)(int32_t));
    const void *execution_image{nullptr};
    int32_t (*restore_execution_image)(const void *, size_t){nullptr};
    size_t execution_image_bytes{0};
    int32_t preflight_status{0};
    uint64_t dfx_execution_control{0};
    uint64_t dfx_recording_key{0};
    uint32_t dfx_enabled_features{0};
    int32_t (*configure_dfx)(uint64_t, uint64_t, uint32_t){nullptr};
    void (*finish_dfx)(int32_t){nullptr};
    bool restored_image{false};

    static int32_t initialize(void *opaque) {
        auto &entry = *static_cast<NativeInvocationEntry *>(opaque);
        if (entry.begin == nullptr || entry.reset == nullptr || entry.finish == nullptr) return -1;
        const int32_t rc = entry.begin(entry.callbacks, entry.result_base, entry.result_epoch);
        entry.reset();
        const int32_t dfx_rc =
            entry.configure_dfx != nullptr ?
                entry.configure_dfx(entry.dfx_execution_control, entry.dfx_recording_key, entry.dfx_enabled_features) :
                0;
        if (rc != 0) return rc;
        if (entry.preflight_status != 0) return entry.preflight_status;
        if (dfx_rc != 0) return dfx_rc;
        if (entry.execution_image != nullptr) {
            if (entry.restore_execution_image == nullptr) return -1;
            const int32_t status = entry.restore_execution_image(entry.execution_image, entry.execution_image_bytes);
            entry.restored_image = status == 0;
            return status;
        }
        return rc;
    }
    AicpuEntryGateInitializer initializer() { return {initialize, this}; }

    template <typename Work, typename Reject, typename Release>
    int32_t complete(AicpuEntryGateResult gate, Work work, Reject reject, Release release) const {
        if (gate.callback_index < 0) {
            const int error = release();
            return gate.status != 0 ? gate.status : (error != 0 ? -1 : 0);
        }
        // A cohort-wide rejection has no execution owner. Callback 0 owns
        // cancellation independently of TLS and holds its finish contribution
        // until cleanup ends, so the final result cannot overtake retirement.
        if (gate.callback_index == 0 && gate.status != 0) reject();
        int32_t rc = gate.execute ? work() : gate.status;
        // Work and rejection cleanup no longer use the thread identity.
        // Release failures contribute before native completion is published.
        const int release_error = release();
        if (rc == 0 && release_error != 0) rc = -1;
        return finish != nullptr ? finish(gate.callback_index, rc, finish_dfx) : -1;
    }
    // Callers that hold an affinity binding must use the release overload; the
    // defaults below are for callers that never bound a record.
    template <typename Work, typename Reject>
    int32_t complete(AicpuEntryGateResult gate, Work work, Reject reject) const {
        return complete(gate, work, reject, [] {
            return 0;
        });
    }
    template <typename Work>
    int32_t complete(AicpuEntryGateResult gate, Work work) const {
        return complete(gate, work, [] {});
    }
};

// Dynamic loaders share the same required symbol set and refusal rule.
struct NativeInvocationFunctions {
    int32_t (*begin)(int32_t, uint64_t, uint64_t){nullptr};
    void (*reset)(){nullptr};
    int32_t (*finish)(int32_t, int32_t, void (*)(int32_t)){nullptr};
    int32_t (*configure_dfx)(uint64_t, uint64_t, uint32_t){nullptr};
    void (*finish_dfx)(int32_t){nullptr};
    int32_t (*abort_sim_startup)(void *, uint64_t, uint64_t){nullptr};

    bool ready() const {
        return begin != nullptr && reset != nullptr && finish != nullptr && configure_dfx != nullptr &&
               finish_dfx != nullptr && abort_sim_startup != nullptr;
    }
    template <typename Load>
    bool load(Load load_symbol) {
        *this = {};
        return load_symbol("aicpu_begin_native_invocation", reinterpret_cast<void **>(&begin)) &&
               load_symbol("aicpu_reset_execution_entry", reinterpret_cast<void **>(&reset)) &&
               load_symbol("aicpu_finish_native_invocation", reinterpret_cast<void **>(&finish)) &&
               load_symbol("configure_dfx_execution_aicpu", reinterpret_cast<void **>(&configure_dfx)) &&
               load_symbol("aicpu_finish_dfx_execution", reinterpret_cast<void **>(&finish_dfx)) &&
               load_symbol("aicpu_abort_sim_native_startup", reinterpret_cast<void **>(&abort_sim_startup)) && ready();
    }
    NativeInvocationEntry bind(
        int32_t callbacks, uint64_t base, uint64_t epoch, uint64_t dfx_execution_control, uint64_t dfx_recording_key,
        uint32_t dfx_enabled_features
    ) const {
        NativeInvocationEntry entry{callbacks, base, epoch, begin, reset, finish};
        entry.dfx_execution_control = dfx_execution_control;
        entry.dfx_recording_key = dfx_recording_key;
        entry.dfx_enabled_features = dfx_enabled_features;
        entry.configure_dfx = configure_dfx;
        entry.finish_dfx = finish_dfx;
        return entry;
    }
};
