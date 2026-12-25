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

#include <stdint.h>

#include "aicpu/worker_chip_orch_endpoint.h"
#include "orchestration_api.h"  // NOLINT(build/include_subdir)

namespace {

constexpr uint32_t kChannelData = 1;
constexpr uint32_t kChannelStop = 2;
constexpr uint32_t kTransformFuncId = 0;
constexpr uint64_t kWaitTimeoutNs = 5'000'000'000ULL;

// The region descriptor occupies the first contiguous block of scalar arguments.
enum class ChannelSlot : uint32_t {
    InputOffset = WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT,
    OutputOffset,
    Numel,
    Dtype,
    TensorBytes,
    Scalar,
    DataReadyOffset,
    CompletionOffset,
    FirstSequence,
    ArmedOffset,
    Count
};

struct Transform {
    uint64_t input_offset;
    uint64_t output_offset;
    uint32_t numel;
    DataType dtype;
    uint64_t tensor_bytes;
    float scalar;
};

uint64_t channel_arg(const ChipTaskArgs &args, ChannelSlot slot) { return args.scalar(static_cast<uint32_t>(slot)); }

Transform read_transform(const ChipTaskArgs &args) {
    return {
        channel_arg(args, ChannelSlot::InputOffset),
        channel_arg(args, ChannelSlot::OutputOffset),
        static_cast<uint32_t>(channel_arg(args, ChannelSlot::Numel)),
        static_cast<DataType>(channel_arg(args, ChannelSlot::Dtype)),
        channel_arg(args, ChannelSlot::TensorBytes),
        from_u64<float>(channel_arg(args, ChannelSlot::Scalar))
    };
}

struct ChannelHeader {
    uint64_t seq;
    uint32_t opcode;
    uint32_t reserved;
};

void report_endpoint_error(const WorkerChipOrchEndpoint &endpoint) {
    const WorkerChipEndpointError &err = endpoint.error();
    rt_report_endpoint_identity(err.region_id, static_cast<uint32_t>(err.kind), static_cast<uint32_t>(err.op));
    rt_report_fatal(
        SIMPLER_ERROR_EXPLICIT_ORCH_FATAL,
        "L3-L2 endpoint error op=%s kind=%u region=%llu counter_addr=%llu counter_operand=%d observed_counter=%d "
        "msg=%s",
        worker_chip_endpoint_op_to_string(err.op), static_cast<unsigned>(err.kind),
        static_cast<unsigned long long>(err.region_id), static_cast<unsigned long long>(err.counter_addr),
        err.counter_operand, err.observed_counter, err.message
    );
}

bool has_endpoint_error(const WorkerChipOrchEndpoint &endpoint) {
    return endpoint.error().kind != WorkerChipEndpointErrorKind::NONE;
}

bool read_payload_or_fail(
    WorkerChipOrchEndpoint &endpoint, uint64_t offset, uint64_t nbytes, WorkerChipOrchPayloadView *out
) {
    if (out != nullptr && endpoint.payload_read(offset, nbytes, *out)) {
        return true;
    }
    report_endpoint_error(endpoint);
    return false;
}

bool read_data_header(WorkerChipOrchEndpoint &endpoint, uint64_t seq) {
    WorkerChipOrchPayloadView header_view{};
    if (!read_payload_or_fail(endpoint, 0, sizeof(ChannelHeader), &header_view)) {
        return false;
    }
    const ChannelHeader *header = reinterpret_cast<const ChannelHeader *>(static_cast<uintptr_t>(header_view.gm_addr));
    if (header->seq != seq) {
        rt_report_fatal(
            SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, "channel header seq mismatch expected=%llu got=%llu",
            static_cast<unsigned long long>(seq), static_cast<unsigned long long>(header->seq)
        );
        return false;
    }
    if (header->opcode == kChannelStop) {
        return false;
    }
    if (header->opcode != kChannelData) {
        rt_report_fatal(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, "channel unknown opcode=%u", header->opcode);
        return false;
    }
    return true;
}

bool run_transform(WorkerChipOrchEndpoint &endpoint, const Transform &transform) {
    WorkerChipOrchPayloadView input_view{};
    WorkerChipOrchPayloadView output_view{};
    if (!read_payload_or_fail(endpoint, transform.input_offset, transform.tensor_bytes, &input_view)) {
        return false;
    }
    if (!read_payload_or_fail(endpoint, transform.output_offset, transform.tensor_bytes, &output_view)) {
        return false;
    }

    uint32_t shape[1] = {transform.numel};
    simpler::tmr::Tensor input = simpler::tmr::make_tensor_external(
        reinterpret_cast<void *>(static_cast<uintptr_t>(input_view.gm_addr)), shape, 1, transform.dtype
    );
    simpler::tmr::Tensor output = simpler::tmr::make_tensor_external(
        reinterpret_cast<void *>(static_cast<uintptr_t>(output_view.gm_addr)), shape, 1, transform.dtype
    );
    CoreTaskArgs params;
    params.add_input(input);
    params.add_output(output);
    params.add_scalar(transform.scalar);
    params.add_scalar(transform.numel);
    rt_submit_aiv_task(kTransformFuncId, params);

    uint32_t first_index[1] = {0};
    // The blocking output read orders AIV completion before the host-visible completion signal.
    (void)get_tensor_data<float>(output, 1, first_index);
    return true;
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &orch_args) {
    (void)orch_args;  // NOLINT(readability/casting)
    return OrchestrationConfig{.expected_arg_count = static_cast<int>(ChannelSlot::Count)};
}

__attribute__((visibility("default"))) void worker_owned_cross_run_orchestration(const ChipTaskArgs &orch_args) {
    uint64_t desc_scalars[WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT];
    for (uint32_t i = 0; i < WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT; ++i) {
        desc_scalars[i] = orch_args.scalar(i);
    }
    WorkerChipOrchEndpoint endpoint(desc_scalars, WORKER_CHIP_ORCH_REGION_DESC_SCALAR_COUNT);
    if (has_endpoint_error(endpoint)) {
        report_endpoint_error(endpoint);
        return;
    }

    const Transform transform = read_transform(orch_args);
    const uint64_t start_seq = channel_arg(orch_args, ChannelSlot::FirstSequence);
    uint64_t data_ready_counter_addr = 0;
    uint64_t completion_counter_addr = 0;
    uint64_t armed_counter_addr = 0;
    if (!endpoint.counter_addr(channel_arg(orch_args, ChannelSlot::DataReadyOffset), data_ready_counter_addr) ||
        !endpoint.counter_addr(channel_arg(orch_args, ChannelSlot::CompletionOffset), completion_counter_addr) ||
        !endpoint.counter_addr(channel_arg(orch_args, ChannelSlot::ArmedOffset), armed_counter_addr)) {
        report_endpoint_error(endpoint);
        return;
    }
    if (start_seq == 0) {
        rt_report_fatal(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, "channel start sequence must be positive");
        return;
    }

    for (uint64_t seq = start_seq; seq <= INT32_MAX; ++seq) {
        const int32_t signal_value = static_cast<int32_t>(seq);
        int32_t observed = 0;
        if (!endpoint.signal_notify(armed_counter_addr, signal_value, WorkerChipOrchNotifyOp::Set)) {
            report_endpoint_error(endpoint);
            return;
        }
        if (!endpoint.signal_wait(
                data_ready_counter_addr, signal_value, WorkerChipOrchWaitCmp::GE, kWaitTimeoutNs, observed
            )) {
            report_endpoint_error(endpoint);
            return;
        }

        if (!read_data_header(endpoint, seq) || !run_transform(endpoint, transform)) {
            return;
        }
        if (!endpoint.signal_notify(completion_counter_addr, signal_value, WorkerChipOrchNotifyOp::Set)) {
            report_endpoint_error(endpoint);
            return;
        }
    }
    rt_report_fatal(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, "channel sequence exceeds the signal range");
}

}  // extern "C"
