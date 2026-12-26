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

#include "capture_capacity_fixture.h"
using namespace simpler::capture_test;

struct ProgramRun {
    std::vector<uint8_t> storage;
    RuntimeHandle run = nullptr;
    std::array<int32_t, elements> input{}, output{};
    ChipStorageTaskArgs args;
    int32_t increment = 0;

    void prepare(
        DeviceContextHandle ctx, int callable, const CallConfig &config, uint64_t sequence, uint32_t slot,
        int32_t addend
    ) {
        storage.resize(get_runtime_size() + get_runtime_alignment());
        const auto aligned = (reinterpret_cast<uintptr_t>(storage.data()) + get_runtime_alignment() - 1) &
                             ~(get_runtime_alignment() - 1);
        run = reinterpret_cast<void *>(aligned);
        std::memset(run, 0, get_runtime_size());
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = static_cast<int32_t>(sequence * 100 + i);
        output.fill(-123);
        increment = 3 + addend;
        const uint32_t shape[]{elements};
        args.clear();
        args.add_tensor(
            make_tensor_external(input.data(), shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::H2D)
        );
        args.add_tensor(
            make_tensor_external(output.data(), shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::H2D)
        );
        args.tensor(1).tag = TensorArgType::OUTPUT_EXISTING;
        args.add_scalar(uint64_t{elements});
        args.add_scalar(static_cast<uint64_t>(addend));
        NativeRunDescriptor desc{};
        desc.generation = desc.dispatch_id = sequence;
        desc.pipeline_slot = desc.arena_bank = slot;
        check(simpler_prepare_run(ctx, run, callable, &args, &config, &desc), "program-prepare");
    }
    void launch(DeviceContextHandle ctx) {
        check(simpler_launch_run(ctx, run), "program-launch");
        require(last_launch_has_inline_runtime(), "program-inline-descriptor-and-compact-args");
    }
    void finish(DeviceContextHandle ctx) {
        check(simpler_wait_run(ctx, run), "program-wait");
        check(simpler_finalize_run(ctx, run), "program-finalize-run");
        run = nullptr;
        for (size_t i = 0; i < input.size(); ++i)
            require(output[i] == input[i] + increment, "program-output");
    }
};

int main(int argc, char **argv) {
    require(argc == 8, "usage-device-callable-cpu-core-dispatcher-runtime-unspecified-callable");
    require(std::strcmp(argv[6], "tensormap_and_ringbuffer") == 0, "tmr-runtime");
    auto callable = read(argv[2]), cpu = read(argv[3]), core = read(argv[4]), dispatcher = read(argv[5]);
    auto unspecified = read(argv[7]);
    const int device = std::atoi(argv[1]);
    auto ctx = create_device_context();
    require(ctx != nullptr, "program-context");
    check(simpler_set_run_resource_grant_ctx(ctx, 2), "program-grant-two");
    CallConfig config{};
    RuntimeEnv capacity{};
    for (int ring = 0; ring < RUNTIME_ENV_RING_COUNT; ++ring) {
        capacity.ring_task_window[ring] = 64;
        capacity.ring_heap[ring] = 1ULL << 20;
        capacity.ring_dep_pool[ring] = 256;
    }
    check(
        simpler_init(
            ctx, device, cpu.data(), cpu.size(), core.data(), core.size(), dispatcher.data(), dispatcher.size(),
            &capacity, nullptr, 0
        ),
        "program-init"
    );
    check(simpler_register_callable(ctx, 0, callable.data()), "program-register-exact");
    check(simpler_register_callable(ctx, 1, unspecified.data()), "program-register-unspecified");
    for (uint64_t i = 1; i <= 3; ++i) {
        ProgramRun run;
        run.prepare(ctx, i == 1 ? 0 : 1, config, i, 0, static_cast<int32_t>(i + 6));
        run.launch(ctx);
        run.finish(ctx);
    }

    ProgramRun preceding, successor;
    preceding.prepare(ctx, 1, config, 4, 0, 17);
    aclrtNotify gate = nullptr;
    aclrtStream release_stream = nullptr;
    check(aclrtCreateNotify(&gate, 0), "program-create-overlap-gate");
    check(aclrtCreateStream(&release_stream), "program-create-release-stream");
    gate_next_inline_cpu_launch(gate);
    preceding.launch(ctx);
    require(inline_cpu_launch_gate_queued(), "program-overlap-gate-queued");
    require(simpler_poll_run(ctx, preceding.run) == SIMPLER_NATIVE_RUN_POLL_NOT_READY, "program-active-predecessor");
    successor.prepare(ctx, 1, config, 5, 1, 27);
    require(simpler_poll_run(ctx, preceding.run) == SIMPLER_NATIVE_RUN_POLL_NOT_READY, "program-still-active");
    check(aclrtRecordNotify(gate, release_stream), "program-release-overlap-gate");
    preceding.finish(ctx);
    check(aclrtSynchronizeStreamWithTimeout(release_stream, 30000), "program-release-complete");
    check(aclrtDestroyNotify(gate), "program-destroy-overlap-gate");
    check(aclrtDestroyStream(release_stream), "program-destroy-release-stream");
    successor.launch(ctx);
    successor.finish(ctx);
    std::printf("TMR_PROGRAM_OVERLAP_PASS\n");

    check(simpler_unregister_callable(ctx, 1), "program-unregister-unspecified");
    check(simpler_unregister_callable(ctx, 0), "program-unregister-exact");
    check(finalize_device(ctx), "program-finalize");
    destroy_device_context(ctx);
    std::printf("TMR_PROGRAM_PACKET_PASS runs=5\n");
}
