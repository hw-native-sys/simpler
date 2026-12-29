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

#include "capture_submit_fault.h"

#include <acl/acl.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include "runtime/mem.h"
#include "common/aicore_runtime_packet.h"
#include "capture_inline_packet.h"
#include "capture_recovery.h"
#include "host_build_graph/tensor.h"
#include "runtime/kernel.h"
#include "runtime/rts/rts_kernel.h"

namespace capture_test = simpler::capture_test;

static_assert(sizeof(simpler::hbg::Tensor) == capture_test::hbg_tensor_bytes);
static_assert(alignof(simpler::hbg::Tensor) == HBG_IMAGE_ALIGNMENT);

namespace {
thread_local bool armed = false;
thread_local bool observe_publications = false;
thread_local capture_test::CapturedSubmission captured_submission;
thread_local void *caller_stream = nullptr;
thread_local void *conflict_event = nullptr;
thread_local CaptureSubmitFaultResult result;

template <typename Function>
Function next_symbol(const char *name) {
    auto symbol = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (symbol == nullptr) {
        std::fprintf(stderr, "missing RTS symbol: %s\n", name);
        std::abort();
    }
    return symbol;
}

void note_submission() {
    if (armed && result.fired) ++result.submissions_after_failure;
}

}  // namespace

namespace simpler::capture_test {

void begin_capture_publication_probe() {
    captured_submission = {};
    observe_publications = true;
}

CapturedSubmission finish_capture_publication_probe() {
    observe_publications = false;
    return std::move(captured_submission);
}

}  // namespace simpler::capture_test

void arm_capture_submit_fault(void *caller, void *event) {
    result = {};
    caller_stream = caller;
    conflict_event = event;
    armed = true;
}

CaptureSubmitFaultResult finish_capture_submit_fault() {
    armed = false;
    return result;
}

extern "C" rtError_t rtKernelLaunchWithHandleV2(
    void *handle, uint64_t key, uint32_t blocks, rtArgsEx_t *args, rtSmDesc_t *sm, rtStream_t stream,
    const rtTaskCfgInfo_t *config
) {
    static auto real = next_symbol<decltype(&rtKernelLaunchWithHandleV2)>("rtKernelLaunchWithHandleV2");
    note_submission();
    const int rc = real(handle, key, blocks, args, sm, stream, config);
    if (armed && rc == 0) ++result.accepted_core;
    if (observe_publications && rc == 0 && args != nullptr && args->args != nullptr &&
        args->argsSize == sizeof(AicoreRuntimePacket)) {
        AicoreRuntimePacket launch{};
        std::memcpy(&launch, args->args, sizeof(launch));
        DeviceRuntimeLaunchDesc descriptor{};
        std::memcpy(&descriptor, launch.descriptor, sizeof(launch.descriptor));
        captured_submission.launches.push_back(
            {descriptor.shared_state_addr, descriptor.scheduler_bootstrap.worker_context_base,
             descriptor.scheduler_bootstrap.packet_calendar_offset, descriptor.scheduler_bootstrap.runtime_mode,
             descriptor.worker_count, captured_submission.publications.size()}
        );
    }
    return rc;
}

extern "C" rtError_t rtsLaunchCpuKernel(
    const rtFuncHandle function, uint32_t blocks, rtStream_t stream, const rtKernelLaunchCfg_t *config,
    rtCpuKernelArgs_t *args
) {
    static auto real = next_symbol<decltype(&rtsLaunchCpuKernel)>("rtsLaunchCpuKernel");
    note_submission();
    if (armed) ++result.cpu_calls;
    if (observe_publications) {
        auto &cpu = captured_submission.cpu_launches.emplace_back();
        cpu.device_packet = args && args->baseArgs.isNoNeedH2DCopy;
        const auto packet = capture_test::observe_inline_cpu_packet(args);
        cpu.inline_runtime = packet.valid;
        cpu.graph_bytes = packet.graph_bytes;
        cpu.image_bytes = packet.image.bytes;
        cpu.working_address = packet.image.working_address;
        cpu.references = packet.image.reference_count;
        cpu.prefix_bytes = packet.image.mutable_prefix_bytes;
        if (packet.valid && cpu.references == 1) {
            // The SDK argument pointer is borrowed only during submission.
            const auto *image = packet.image_section + sizeof(packet.image);
            std::memcpy(&cpu.reference, image + cpu.image_bytes, sizeof(cpu.reference));
            cpu.argument_words.resize((cpu.image_bytes - cpu.prefix_bytes) / sizeof(uint64_t));
            if (!cpu.argument_words.empty())
                std::memcpy(
                    cpu.argument_words.data(), image + cpu.prefix_bytes, cpu.argument_words.size() * sizeof(uint64_t)
                );
            const auto *base = static_cast<const unsigned char *>(args->baseArgs.args);
            const size_t first_word = image + cpu.prefix_bytes - base;
            for (size_t i = 0; i < args->baseArgs.hostInputInfoNum; ++i) {
                const auto offset = args->baseArgs.hostInputInfoPtr[i].addrOffset;
                cpu.relocated_words.push_back((offset - first_word) / sizeof(uint64_t));
            }
        }
        if (!cpu.device_packet && packet.valid && packet.image_section &&
            capture_test::record_boot_fault_prefix(packet.image_section, stream)) {
            const auto *start = static_cast<const unsigned char *>(args->baseArgs.args);
            std::vector<unsigned char> copy(start, start + args->baseArgs.argsSize);
            auto image = packet.image;
            image.mutable_prefix_bytes = 0;
            std::memcpy(copy.data() + (packet.image_section - start), &image, sizeof(image));
            auto injected = *args;
            injected.baseArgs.args = copy.data();
            return real(function, blocks, stream, config, &injected);
        }
    }
    return real(function, blocks, stream, config, args);
}

extern "C" aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream) {
    static auto real = next_symbol<decltype(&aclrtRecordEvent)>("aclrtRecordEvent");
    note_submission();
    const int rc = real(event, stream);
    if (armed && result.accepted_core > 0 && !result.fired) {
        result.boundary_rc = rc;
        if (rc != 0) return rc;
        static auto wait = next_symbol<decltype(&aclrtStreamWaitEvent)>("aclrtStreamWaitEvent");
        // The record and core launch above reached RTS. Force a real model
        // conflict here, before Simpler can enter its AICPU submission stage.
        result.conflict_rc = wait(caller_stream, conflict_event);
        result.fired = true;
        return result.conflict_rc;
    }
    return rc;
}

extern "C" aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event) {
    static auto real = next_symbol<decltype(&aclrtStreamWaitEvent)>("aclrtStreamWaitEvent");
    note_submission();
    return real(stream, event);
}

extern "C" aclError aclrtMemcpyAsync(
    void *destination, size_t capacity, const void *source, size_t bytes, aclrtMemcpyKind kind, aclrtStream stream
) {
    static auto real = next_symbol<decltype(&aclrtMemcpyAsync)>("aclrtMemcpyAsync");
    note_submission();
    if (!observe_publications || (kind != ACL_MEMCPY_HOST_TO_DEVICE && kind != ACL_MEMCPY_DEVICE_TO_DEVICE))
        return real(destination, capacity, source, bytes, kind, stream);
    // Some ACL versions call the interposed rtMemcpyAsync below. Record the copy once.
    const auto before = captured_submission.publications.size();
    const int rc = real(destination, capacity, source, bytes, kind, stream);
    if (rc == 0 && captured_submission.publications.size() == before) {
        using capture_test::PublicationSource;
        const auto source_kind =
            kind == ACL_MEMCPY_DEVICE_TO_DEVICE ? PublicationSource::Device : PublicationSource::Host;
        captured_submission.publications.push_back({destination, source, bytes, source_kind});
    }
    return rc;
}

extern "C" rtError_t rtMemcpyAsync(
    void *destination, uint64_t capacity, const void *source, uint64_t bytes, rtMemcpyKind_t kind, rtStream_t stream
) {
    static auto real = next_symbol<decltype(&rtMemcpyAsync)>("rtMemcpyAsync");
    const int rc = real(destination, capacity, source, bytes, kind, stream);
    if (observe_publications && rc == 0 && (kind == RT_MEMCPY_HOST_TO_DEVICE || kind == RT_MEMCPY_DEVICE_TO_DEVICE)) {
        using capture_test::PublicationSource;
        const auto source_kind =
            kind == RT_MEMCPY_DEVICE_TO_DEVICE ? PublicationSource::Device : PublicationSource::Host;
        captured_submission.publications.push_back({destination, source, bytes, source_kind});
    }
    return rc;
}
