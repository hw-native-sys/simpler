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
// Host-only HBG heap probing and pre-commit heap-capacity sizing unit tests.

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "arg_direction.h"
#include "call_config.h"
#include "common/host_api.h"
#include "host/host_phase_records.h"
#include "host/kernel_pipeline_contract.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/heap_probe_args.h"
#include "host_build_graph/host/host_phase_trace.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/host/orch_profiling.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/worker_capacity.h"
#include "host/host_dependency_capture_scope.h"
#include "host/host_graph_runs.h"
#include "host/raii_scope_guard.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/runtime_types.h"
#include "host_build_graph/shared_memory.h"
#include "runtime.h"
#include "runtime_core.h"
#include "support/shared_memory_fixture.h"
#include "task_args.h"
#include "utils/device_arena.h"
#include "worker/runtime_c_api.h"

int set_worker_heap_capacity_impl(const WorkerLayout *current, uint64_t heap_bytes, WorkerLayoutPtr &updated);
extern "C" int probe_callable_heap_impl(
    int32_t worker_count, uint64_t callable_content_hash, const ChipStorageTaskArgs *orch_args,
    void *host_orch_func_ptr, const ArgDirection *signature, int sig_count, const WorkerLayout *worker_layout,
    SimplerHeapProbeReport *out
);

namespace {

using TestOrchEntryFunc = void (*)(const ChipTaskArgs &);
using TestOrchBindFunc = void (*)(OrchContext *);
using TestOrchFinishFunc = void (*)();
struct TestHostOrchEntryPoints {
    TestOrchEntryFunc entry{nullptr};
    TestOrchBindFunc bind{nullptr};
    TestOrchFinishFunc finish{+[]() {}};
};

thread_local OrchContext *g_probe_ctx = nullptr;
void probe_bind(OrchContext *ctx) { g_probe_ctx = ctx; }

ChipTensor with_tag(ChipTensor t, TensorArgType tag) {
    t.tag = tag;
    return t;
}

void empty_orch_entry(const ChipTaskArgs & /*args*/) {}

// Emit a sequential chain of N intermediate buffers of 64 KiB each, driven by
// a HOST/NONE int32 metadata tensor at arg 0, writing the final output to the
// DEVICE placeholder at arg 1.
void chain_orch_entry(const ChipTaskArgs &args) {
    ASSERT_NE(g_probe_ctx, nullptr);
    ASSERT_EQ(args.tensor_count(), 2);
    const uint32_t idx0[] = {0};
    const int32_t steps = static_cast<int32_t>(get_tensor_data(g_probe_ctx, args.tensor(0).ref(), 1, idx0));
    const uint32_t elem_shape[] = {16384};  // 16384 * 4B = 64 KiB
    simpler::hbg::Tensor prev = args.tensor(1).ref();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    for (int32_t s = 0; s < steps; ++s) {
        CoreTaskArgs task_args;
        task_args.add_input(prev);
        if (s + 1 < steps) {
            TensorCreateInfo out_info(elem_shape, 1, DataType::FLOAT32);
            task_args.add_output(out_info);
            const TaskOutputTensors outs = g_probe_ctx->orchestrator->submit_task(kernels, task_args);
            ASSERT_EQ(outs.size(), 1u);
            prev = outs.get_ref(0);
        } else {
            task_args.add_output(args.tensor(1).ref());
            (void)g_probe_ctx->orchestrator->submit_task(kernels, task_args);
        }
    }
}

// Read and overwrite HOST/NONE INOUT (arg 0) and write HOST/NONE OUT (arg 1)
// during orchestration, then read back the updated INOUT value to drive the
// number of submitted tasks. Caller buffers must remain untouched.
void host_none_mutating_orch_entry(const ChipTaskArgs &args) {
    ASSERT_NE(g_probe_ctx, nullptr);
    ASSERT_EQ(args.tensor_count(), 3);
    const uint32_t idx0[] = {0};
    const uint64_t initial = get_tensor_data(g_probe_ctx, args.tensor(0).ref(), 1, idx0);
    set_tensor_data(g_probe_ctx, args.tensor(0).ref(), 1, idx0, initial + 3);
    const uint64_t updated = get_tensor_data(g_probe_ctx, args.tensor(0).ref(), 1, idx0);
    set_tensor_data(g_probe_ctx, args.tensor(1).ref(), 1, idx0, 999);
    ASSERT_EQ(updated, initial + 3);

    const uint32_t elem_shape[] = {4096};  // 16 KiB
    simpler::hbg::Tensor prev = args.tensor(2).ref();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    for (uint64_t s = 0; s < updated; ++s) {
        CoreTaskArgs task_args;
        task_args.add_input(prev);
        if (s + 1 < updated) {
            TensorCreateInfo out_info(elem_shape, 1, DataType::FLOAT32);
            task_args.add_output(out_info);
            const TaskOutputTensors outs = g_probe_ctx->orchestrator->submit_task(kernels, task_args);
            ASSERT_EQ(outs.size(), 1u);
            prev = outs.get_ref(0);
        } else {
            task_args.add_output(args.tensor(2).ref());
            (void)g_probe_ctx->orchestrator->submit_task(kernels, task_args);
        }
    }
}

// Record a sub-Graph with internal intermediate buffers and replay it twice so
// both inline (A2/A3) and separate-storage deferred-output (A5) probe paths
// are exercised.
void recorded_graph_orch_entry(const ChipTaskArgs &args) {
    ASSERT_NE(g_probe_ctx, nullptr);
    ASSERT_EQ(args.tensor_count(), 1);
    auto &orch = *g_probe_ctx->orchestrator;
    const uint32_t elem_shape[] = {16384};  // 64 KiB
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;

    for (int iter = 0; iter < 2; ++iter) {
        GraphTaskArgs boundary;
        boundary.add_input(args.tensor(0).ref());
        boundary.add_output(args.tensor(0).ref());
        const auto graph = orch.graph_begin(0x40310001ULL, boundary);
        if (graph.recording) {
            ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
            simpler::hbg::Tensor cur = graph.params->tensor(0).ref();
            for (int step = 0; step < 3; ++step) {
                CoreTaskArgs sub_args;
                sub_args.add_input(cur);
                if (step < 2) {
                    TensorCreateInfo mid(elem_shape, 1, DataType::FLOAT32);
                    sub_args.add_output(mid);
                    const TaskOutputTensors outs = orch.submit_task(kernels, sub_args);
                    ASSERT_EQ(outs.size(), 1u);
                    cur = outs.get_ref(0);
                } else {
                    sub_args.add_output(graph.params->tensor(1).ref());
                    (void)orch.submit_task(kernels, sub_args);
                }
            }
            ASSERT_TRUE(orch.graph_end());
        }
    }
}

void fatal_orch_entry(const ChipTaskArgs & /*args*/) {
    ASSERT_NE(g_probe_ctx, nullptr);
    g_probe_ctx->orchestrator->report_fatal(SIMPLER_ERROR_SCOPE_TASKS_OVERFLOW, "fatal_orch_entry", "injected fatal");
}

void custom_fatal_orch_entry(const ChipTaskArgs &args) {
    ASSERT_NE(g_probe_ctx, nullptr);
    ASSERT_EQ(args.scalar_count(), 1);
    const auto code = static_cast<int32_t>(args.scalar(0));
    g_probe_ctx->orchestrator->report_fatal(code, "custom_fatal_orch_entry", "injected application fatal");
}

WorkerLayoutPtr make_default_layout(uint64_t heap_bytes = 256ULL * 1024ULL * 1024ULL, int32_t task_window = 64) {
    WorkerLayoutPtr layout;
    RuntimeEnv env{};
    env.ring_task_window[0] = task_window;
    env.ring_heap[0] = heap_bytes;
    EXPECT_EQ(resolve_worker_layout_impl(env, layout, nullptr), 0);
    return layout;
}

TEST(HbgHeapProbeTest, PrepareProbeArgsSyntheticAndAliasing) {
    ChipStorageTaskArgs in_args;
    int32_t meta[4] = {10, 20, 30, 40};
    const uint32_t meta_shape[] = {4};
    in_args.add_tensor(
        make_tensor_external(meta, meta_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE)
    );
    const uint32_t dev_shape[] = {1024};
    // Zero-address shape-only DEVICE placeholder.
    in_args.add_tensor(with_tag(
        make_tensor_external(nullptr, dev_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
        TensorArgType::OUTPUT
    ));
    // Two caller-supplied aliased DEVICE tensors.
    in_args.add_tensor(make_tensor_external(
        reinterpret_cast<void *>(0x100000000ULL), dev_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
        TensorTransfer::NONE
    ));
    in_args.add_tensor(with_tag(
        make_tensor_external(
            reinterpret_cast<void *>(0x100000000ULL), dev_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        ),
        TensorArgType::INOUT
    ));
    // HOST/H2D tensor that must receive a synthetic address without touching its host pointer.
    in_args.add_tensor(make_tensor_external(
        reinterpret_cast<void *>(0x1234ULL), dev_shape, 1, DataType::FLOAT32, AddressSpace::HOST, TensorTransfer::H2D
    ));
    in_args.add_scalar(42ULL);

    const ArgDirection sig[] = {
        ArgDirection::IN, ArgDirection::OUT, ArgDirection::IN, ArgDirection::INOUT, ArgDirection::IN,
    };
    ChipStorageTaskArgs dev_args;
    HostTensorAccessor accessor;
    simpler::hbg::ProbeScratchStorage scratch;
    ASSERT_EQ(simpler::hbg::prepare_probe_device_args(in_args, sig, 5, dev_args, accessor, scratch), 0);
    ASSERT_EQ(dev_args.tensor_count(), 5);
    ASSERT_EQ(dev_args.scalar_count(), 1);
    EXPECT_EQ(dev_args.scalar(0), 42ULL);

    // Arg 0 remains HOST/NONE and is readable via HostTensorAccessor.
    EXPECT_EQ(dev_args.tensor(0).address_space, AddressSpace::HOST);
    EXPECT_EQ(dev_args.tensor(0).transfer, TensorTransfer::NONE);

    // Arg 1 received a valid synthetic DEVICE address below HEAP_VIRTUAL_BASE, not colliding with 0x100000000.
    const uint64_t synth1 = dev_args.tensor(1).buffer.addr;
    EXPECT_NE(synth1, 0ULL);
    EXPECT_EQ(synth1 % 4096ULL, 0ULL);
    EXPECT_LT(synth1, HEAP_VIRTUAL_BASE);
    EXPECT_GE(synth1, 0x100000000ULL + 4096ULL);

    // Args 2 & 3 preserve exact caller aliasing.
    EXPECT_EQ(dev_args.tensor(2).buffer.addr, 0x100000000ULL);
    EXPECT_EQ(dev_args.tensor(3).buffer.addr, 0x100000000ULL);

    // Arg 4 (HOST/H2D) became synthetic DEVICE/NONE distinct from arg 1 and args 2/3.
    EXPECT_EQ(dev_args.tensor(4).address_space, AddressSpace::DEVICE);
    EXPECT_EQ(dev_args.tensor(4).transfer, TensorTransfer::NONE);
    const uint64_t synth4 = dev_args.tensor(4).buffer.addr;
    EXPECT_NE(synth4, 0ULL);
    EXPECT_NE(synth4, synth1);
    EXPECT_LT(synth4, HEAP_VIRTUAL_BASE);
}

TEST(HbgHeapProbeTest, PrepareProbeArgsRejectsInvalidInputsAndEdgeCases) {
    const uint32_t shape[] = {16};
    const ArgDirection sig[] = {ArgDirection::IN};

    // Non-empty DEVICE tensor with zero stride must be rejected.
    {
        ChipStorageTaskArgs bad;
        ChipTensor t =
            make_tensor_external(nullptr, shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE);
        t.strides[0] = 0;
        bad.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // Caller DEVICE pointer inside virtual heap window.
    {
        ChipStorageTaskArgs bad;
        bad.add_tensor(make_tensor_external(
            reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        ));
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // Caller DEVICE range crossing HEAP_VIRTUAL_BASE.
    {
        ChipStorageTaskArgs bad;
        bad.add_tensor(make_tensor_external(
            reinterpret_cast<void *>(HEAP_VIRTUAL_BASE - 32ULL), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        ));
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // Strided/offset DEVICE tensor whose full extent crosses HEAP_VIRTUAL_BASE is rejected.
    {
        ChipStorageTaskArgs bad;
        ChipTensor t = make_tensor_external(
            reinterpret_cast<void *>(HEAP_VIRTUAL_BASE - 256ULL), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        );
        t.start_offset = 16;
        t.strides[0] = 4;  // (16 + 15*4 + 1) * 4 = 308 > 256
        bad.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // MAP transfer, strided HOST/H2D, and overlapping HOST/H2D writers return INVALID_ARGUMENT (not UNSUPPORTED).
    {
        ChipStorageTaskArgs bad;
        int32_t buf[16]{};
        bad.add_tensor(make_tensor_external(buf, shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::MAP));
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    {
        ChipStorageTaskArgs bad;
        float buf[32]{};
        ChipTensor t = make_tensor_external(buf, shape, 1, DataType::FLOAT32, AddressSpace::HOST, TensorTransfer::H2D);
        t.strides[0] = 2;
        bad.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    {
        ChipStorageTaskArgs bad;
        float buf[32]{};
        bad.add_tensor(make_tensor_external(buf, shape, 1, DataType::FLOAT32, AddressSpace::HOST, TensorTransfer::H2D));
        bad.add_tensor(with_tag(
            make_tensor_external(buf + 4, shape, 1, DataType::FLOAT32, AddressSpace::HOST, TensorTransfer::H2D),
            TensorArgType::OUTPUT
        ));
        const ArgDirection sig2[] = {ArgDirection::IN, ArgDirection::OUT};
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig2, 2, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // Overlapping HOST/NONE IN + OUT tensors on caller memory are rejected.
    {
        ChipStorageTaskArgs bad;
        int32_t buf[16]{};
        bad.add_tensor(make_tensor_external(buf, shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE));
        bad.add_tensor(with_tag(
            make_tensor_external(buf, shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE),
            TensorArgType::OUTPUT
        ));
        const ArgDirection sig2[] = {ArgDirection::IN, ArgDirection::OUT};
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig2, 2, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // Empty HOST/H2D tensor with non-zero backing buffer size gets addr=0 (matching real bind).
    {
        ChipStorageTaskArgs args;
        const uint32_t empty_shape[] = {0};
        ChipTensor t = make_tensor_external(
            reinterpret_cast<void *>(0x2000ULL), empty_shape, 1, DataType::FLOAT32, AddressSpace::HOST,
            TensorTransfer::H2D
        );
        t.buffer.size = 4096;
        args.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        ASSERT_EQ(simpler::hbg::prepare_probe_device_args(args, sig, 1, out, accessor, scratch), 0);
        EXPECT_EQ(out.tensor(0).address_space, AddressSpace::DEVICE);
        EXPECT_EQ(out.tensor(0).transfer, TensorTransfer::NONE);
        EXPECT_EQ(out.tensor(0).buffer.addr, 0ULL);
    }

    // Caller non-zero DEVICE tensor whose view exceeds buffer.size must be rejected.
    {
        ChipStorageTaskArgs bad;
        ChipTensor t = make_tensor_external(
            reinterpret_cast<void *>(0x200000ULL), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        );
        t.buffer.size = 16;  // view needs 16 * 4 = 64 bytes
        bad.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    {
        ChipStorageTaskArgs bad;
        ChipTensor t = make_tensor_external(
            reinterpret_cast<void *>(0x200000ULL), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        );
        t.buffer.size = 0;
        bad.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    {
        ChipStorageTaskArgs bad;
        const uint32_t empty_shape[] = {0};
        ChipTensor t = make_tensor_external(
            reinterpret_cast<void *>(0x200000ULL), empty_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
            TensorTransfer::NONE
        );
        t.start_offset = 4;  // requires 16 bytes
        t.buffer.size = 8;
        bad.add_tensor(t);
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(bad, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }

    // Gap-search fallback places synthetic address below a high caller DEVICE range touching HEAP_VIRTUAL_BASE.
    {
        ChipStorageTaskArgs args;
        const uint32_t dev_shape[] = {1024};
        args.add_tensor(make_tensor_external(
            reinterpret_cast<void *>(HEAP_VIRTUAL_BASE - 4096ULL), dev_shape, 1, DataType::FLOAT32,
            AddressSpace::DEVICE, TensorTransfer::NONE
        ));
        args.add_tensor(with_tag(
            make_tensor_external(nullptr, dev_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
            TensorArgType::OUTPUT
        ));
        const ArgDirection sig2[] = {ArgDirection::IN, ArgDirection::OUT};
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        ASSERT_EQ(simpler::hbg::prepare_probe_device_args(args, sig2, 2, out, accessor, scratch), 0);
        const uint64_t synth = out.tensor(1).buffer.addr;
        EXPECT_NE(synth, 0ULL);
        EXPECT_EQ(synth % 4096ULL, 0ULL);
        EXPECT_LE(synth + 4096ULL, HEAP_VIRTUAL_BASE - 4096ULL);
    }

    // Conflicting tensor tag vs callable signature and NO_DEP tensor tags are rejected.
    {
        ChipStorageTaskArgs args;
        args.add_tensor(with_tag(
            make_tensor_external(
                reinterpret_cast<void *>(0x100000000ULL), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
                TensorTransfer::NONE
            ),
            TensorArgType::OUTPUT
        ));
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(args, sig, 1, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
    {
        ChipStorageTaskArgs args;
        args.add_tensor(with_tag(
            make_tensor_external(
                reinterpret_cast<void *>(0x100000000ULL), shape, 1, DataType::FLOAT32, AddressSpace::DEVICE,
                TensorTransfer::NONE
            ),
            TensorArgType::NO_DEP
        ));
        ChipStorageTaskArgs out;
        HostTensorAccessor accessor;
        simpler::hbg::ProbeScratchStorage scratch;
        EXPECT_EQ(
            simpler::hbg::prepare_probe_device_args(args, nullptr, 0, out, accessor, scratch),
            PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
    }
}

TEST(HbgHeapProbeTest, ProbeDoesNotMutateWritableHostNoneBuffers) {
    const WorkerLayoutPtr layout = make_default_layout();
    ASSERT_NE(layout, nullptr);

    std::array<int32_t, 4> inout_backing = {77, 2, 88, 99};
    std::array<int32_t, 2> out_backing = {1234, 5678};
    const uint32_t scalar_shape[] = {1};
    const uint32_t dev_shape[] = {4096};

    ChipTensor inout_view = make_tensor_external(
        inout_backing.data(), scalar_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE
    );
    inout_view.buffer.size = sizeof(inout_backing);
    inout_view.start_offset = 1;  // Points at inout_backing[1] == 2

    ChipTensor out_view = make_tensor_external(
        out_backing.data(), scalar_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE
    );
    out_view.buffer.size = sizeof(out_backing);
    out_view.start_offset = 1;  // Points at out_backing[1] == 5678

    ChipStorageTaskArgs args;
    args.add_tensor(with_tag(inout_view, TensorArgType::INOUT));
    args.add_tensor(with_tag(out_view, TensorArgType::OUTPUT));
    args.add_tensor(with_tag(
        make_tensor_external(nullptr, dev_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
        TensorArgType::OUTPUT
    ));
    const ArgDirection sig[] = {ArgDirection::INOUT, ArgDirection::OUT, ArgDirection::OUT};
    TestHostOrchEntryPoints eps{host_none_mutating_orch_entry, probe_bind};
    SimplerHeapProbeReport report{};
    ASSERT_EQ(
        probe_callable_heap_impl(PLATFORM_CORES_PER_BLOCKDIM, 0x2468ULL, &args, &eps, sig, 3, layout.get(), &report), 0
    );
    // Orchestration saw initial=2, updated it to 5 in probe scratch, and emitted 5 tasks.
    EXPECT_EQ(report.total_tasks, 5);
    EXPECT_EQ(report.committed_heap_bytes, 0ULL);
    // Caller host buffers must be completely unchanged.
    EXPECT_EQ(inout_backing, (std::array<int32_t, 4>{77, 2, 88, 99}));
    EXPECT_EQ(out_backing, (std::array<int32_t, 2>{1234, 5678}));
}

TEST(HbgHeapProbeTest, ProbeRecordedGraphIncludesDeferredOutputsAndReplays) {
    const WorkerLayoutPtr layout = make_default_layout();
    ASSERT_NE(layout, nullptr);

    const uint32_t shape[] = {16384};
    ChipStorageTaskArgs args;
    args.add_tensor(with_tag(
        make_tensor_external(nullptr, shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
        TensorArgType::INOUT
    ));
    const ArgDirection sig[] = {ArgDirection::INOUT};
    TestHostOrchEntryPoints eps{recorded_graph_orch_entry, probe_bind};
    SimplerHeapProbeReport report{};
    ASSERT_EQ(
        probe_callable_heap_impl(PLATFORM_CORES_PER_BLOCKDIM, 0x3579ULL, &args, &eps, sig, 1, layout.get(), &report), 0
    );
    EXPECT_EQ(report.total_tasks, 2);
    EXPECT_GT(report.raw_heap_bytes, 0ULL);
    EXPECT_GE(report.planned_heap_bytes, 65536ULL);
    EXPECT_GE(report.required_heap_bytes, report.planned_heap_bytes);
    EXPECT_EQ(report.committed_heap_bytes, 0ULL);
}

TEST(HbgHeapProbeTest, ProbeDoesNotPolluteGlobalPlacementCache) {
    // Use >= 256 intermediate buffers so both the real plan and probes exceed
    // HeapPlacementCache's minimum snapshot threshold (256 buffers).
    constexpr int32_t kBaselineTasks = 270;
    const WorkerLayoutPtr layout = make_default_layout(256ULL * 1024ULL * 1024ULL, 512);
    ASSERT_NE(layout, nullptr);

    auto run_real_plan = [&]() -> simpler::hbg::HeapPlanStats {
        DeviceArena sm_arena;
        SharedMemoryHandle *sm = simpler::ut::make_shared_memory(sm_arena, 512);
        EXPECT_NE(sm, nullptr);
        OrchestratorState orch{};
        EXPECT_TRUE(orch.init(sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, 512));
        orch.begin_scope();
        const uint32_t shape[] = {256};  // 1 KiB
        simpler::hbg::Tensor ext =
            simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x100000000ULL), shape, 1, DataType::FLOAT32);
        simpler::hbg::Tensor prev = ext;
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        for (int32_t s = 0; s < kBaselineTasks; ++s) {
            CoreTaskArgs ta;
            ta.add_input(prev);
            if (s + 1 < kBaselineTasks) {
                TensorCreateInfo info(shape, 1, DataType::FLOAT32);
                ta.add_output(info);
                const TaskOutputTensors outs = orch.submit_task(kernels, ta);
                prev = outs.get_ref(0);
            } else {
                ta.add_output(ext);
                (void)orch.submit_task(kernels, ta);
            }
        }
        orch.end_scope();
        simpler::hbg::HeapPlanStats stats{};
        EXPECT_TRUE(simpler::hbg::plan_and_rewrite_host_heap(orch, kBaselineTasks, {}, &stats));
        sm_arena.release();
        return stats;
    };

    (void)run_real_plan();
    const simpler::hbg::HeapPlanStats warmed = run_real_plan();
    ASSERT_TRUE(warmed.placement_cache_hit);

    // Run more distinct >256-buffer probe shapes than the placement cache's LRU capacity.
    TestHostOrchEntryPoints eps{chain_orch_entry, probe_bind};
    const uint32_t meta_shape[] = {1};
    const uint32_t out_shape[] = {16384};
    const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::OUT};
    for (int32_t steps = 260; steps < 285; ++steps) {
        int32_t meta[1] = {steps};
        ChipStorageTaskArgs args;
        args.add_tensor(
            make_tensor_external(meta, meta_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE)
        );
        args.add_tensor(with_tag(
            make_tensor_external(nullptr, out_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
            TensorArgType::OUTPUT
        ));
        SimplerHeapProbeReport report{};
        ASSERT_EQ(
            probe_callable_heap_impl(
                PLATFORM_CORES_PER_BLOCKDIM, 0x7000ULL + static_cast<uint64_t>(steps), &args, &eps, sig, 2,
                layout.get(), &report
            ),
            0
        );
    }

    // The warmed entry must not have been evicted by the probes.
    const simpler::hbg::HeapPlanStats after_probes = run_real_plan();
    EXPECT_TRUE(after_probes.placement_cache_hit);
}

TEST(HbgHeapProbeTest, SetWorkerHeapCapacityValidation) {
    const WorkerLayoutPtr base = make_default_layout();
    ASSERT_NE(base, nullptr);
    WorkerLayoutPtr updated;

    // Reject null layout and out-of-range capacities.
    EXPECT_EQ(set_worker_heap_capacity_impl(nullptr, 4096, updated), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(set_worker_heap_capacity_impl(base.get(), 0, updated), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(set_worker_heap_capacity_impl(base.get(), 512, updated), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(
        set_worker_heap_capacity_impl(base.get(), MAX_HEAP_CAPACITY + 1024ULL, updated),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );

    // Accept minimum, non-power-of-two, and maximum sizes; verify via probe report configured_heap_bytes.
    TestHostOrchEntryPoints eps{empty_orch_entry, probe_bind};
    ChipStorageTaskArgs empty_args;
    for (uint64_t cap : {uint64_t{1024}, uint64_t{3} * 1024, uint64_t{50} * 1024 * 1024, uint64_t{MAX_HEAP_CAPACITY}}) {
        updated.reset();
        ASSERT_EQ(set_worker_heap_capacity_impl(base.get(), cap, updated), 0);
        ASSERT_NE(updated, nullptr);
        SimplerHeapProbeReport report{};
        ASSERT_EQ(
            probe_callable_heap_impl(
                PLATFORM_CORES_PER_BLOCKDIM, 0x1111ULL, &empty_args, &eps, nullptr, 0, updated.get(), &report
            ),
            0
        );
        EXPECT_EQ(report.configured_heap_bytes, cap);
    }
}

TEST(HbgHeapProbeTest, ProbeEmptyAndReuseChainAndMetadataSensitivity) {
    const uint64_t initial_heap = 256ULL * 1024ULL * 1024ULL;
    const WorkerLayoutPtr layout = make_default_layout(initial_heap);
    ASSERT_NE(layout, nullptr);

    // Empty graph reports minimum aligned arena floor and zero raw bytes.
    {
        TestHostOrchEntryPoints eps{empty_orch_entry, probe_bind};
        ChipStorageTaskArgs empty_args;
        SimplerHeapProbeReport report{};
        ASSERT_EQ(
            probe_callable_heap_impl(
                PLATFORM_CORES_PER_BLOCKDIM, 0x1234ULL, &empty_args, &eps, nullptr, 0, layout.get(), &report
            ),
            0
        );
        EXPECT_EQ(report.schema, HEAP_PROBE_REPORT_SCHEMA);
        EXPECT_EQ(report.total_tasks, 0);
        EXPECT_EQ(report.raw_heap_bytes, 0ULL);
        EXPECT_EQ(report.planned_heap_bytes, 0ULL);
        EXPECT_EQ(report.required_heap_bytes, static_cast<uint64_t>(DeviceArena::kDefaultBaseAlign));
        EXPECT_EQ(report.configured_heap_bytes, initial_heap);
        EXPECT_EQ(report.committed_heap_bytes, 0ULL);
        EXPECT_EQ(report.fell_back_to_raw, 0u);
    }

    // Chain driven by HOST/NONE metadata tensor compresses intermediate reuse.
    auto run_chain = [&](int32_t steps) {
        TestHostOrchEntryPoints eps{chain_orch_entry, probe_bind};
        int32_t meta[1] = {steps};
        const uint32_t meta_shape[] = {1};
        const uint32_t out_shape[] = {16384};
        ChipStorageTaskArgs args;
        args.add_tensor(
            make_tensor_external(meta, meta_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE)
        );
        args.add_tensor(with_tag(
            make_tensor_external(nullptr, out_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
            TensorArgType::OUTPUT
        ));
        const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::OUT};
        SimplerHeapProbeReport report{};
        EXPECT_EQ(
            probe_callable_heap_impl(
                PLATFORM_CORES_PER_BLOCKDIM, 0x5678ULL, &args, &eps, sig, 2, layout.get(), &report
            ),
            0
        );
        return report;
    };

    const SimplerHeapProbeReport short_report = run_chain(2);
    const SimplerHeapProbeReport long_report = run_chain(12);

    EXPECT_EQ(short_report.total_tasks, 2);
    EXPECT_EQ(long_report.total_tasks, 12);
    EXPECT_EQ(long_report.committed_heap_bytes, 0ULL);
    EXPECT_GT(long_report.raw_heap_bytes, short_report.raw_heap_bytes);
    // 11 sequential 64 KiB intermediates = 704 KiB raw, reused down to ~128 KiB planned.
    EXPECT_EQ(long_report.raw_heap_bytes, 11ULL * 65536ULL);
    EXPECT_LT(long_report.planned_heap_bytes, long_report.raw_heap_bytes);
    EXPECT_GE(long_report.required_heap_bytes, long_report.planned_heap_bytes);
    EXPECT_EQ(long_report.fell_back_to_raw, 0u);
}

TEST(HbgHeapProbeTest, ProbePropagatesOrchestrationFatalError) {
    const WorkerLayoutPtr layout = make_default_layout();
    ASSERT_NE(layout, nullptr);
    TestHostOrchEntryPoints eps{fatal_orch_entry, probe_bind};
    ChipStorageTaskArgs empty_args;
    SimplerHeapProbeReport report{};
    const int rc = probe_callable_heap_impl(
        PLATFORM_CORES_PER_BLOCKDIM, 0x9abcULL, &empty_args, &eps, nullptr, 0, layout.get(), &report
    );
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCOPE_TASKS_OVERFLOW);

    // Application fatal codes that collide with the reserved host-ABI error
    // band must normalize to PTO_RUNTIME_ERR_INTERNAL instead of UNSUPPORTED,
    // INVALID_STATE, or INVALID_ARGUMENT.
    TestHostOrchEntryPoints custom_eps{custom_fatal_orch_entry, probe_bind};
    for (const int32_t colliding : {1001, -1001, 1003, -1003, 1004, -1004, 1013}) {
        ChipStorageTaskArgs code_args;
        code_args.add_scalar(static_cast<uint64_t>(static_cast<int64_t>(colliding)));
        SimplerHeapProbeReport custom_report{};
        EXPECT_EQ(
            probe_callable_heap_impl(
                PLATFORM_CORES_PER_BLOCKDIM, 0x9abdULL, &code_args, &custom_eps, nullptr, 0, layout.get(),
                &custom_report
            ),
            PTO_RUNTIME_ERR_INTERNAL
        );
    }
    ChipStorageTaskArgs app_args;
    app_args.add_scalar(2042ULL);
    SimplerHeapProbeReport app_report{};
    EXPECT_EQ(
        probe_callable_heap_impl(
            PLATFORM_CORES_PER_BLOCKDIM, 0x9abeULL, &app_args, &custom_eps, nullptr, 0, layout.get(), &app_report
        ),
        -2042
    );
}

TEST(HbgHeapProbeTest, ProbeIsolatesGlobalProfilingPhaseTraceAndDepGenCapture) {
    const WorkerLayoutPtr layout = make_default_layout();
    ASSERT_NE(layout, nullptr);

    // Arm process-global host phase trace store and per-thread host dep_gen capture.
    const char *prev_phase_env = std::getenv("SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE");
    const std::string saved_phase_env = prev_phase_env != nullptr ? prev_phase_env : "";
    const bool had_phase_env = prev_phase_env != nullptr;
    auto restore_phase_env = RAIIScopeGuard([&]() {
        if (had_phase_env) {
            setenv("SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE", saved_phase_env.c_str(), 1);
        } else {
            unsetenv("SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE");
        }
    });
    setenv("SIMPLER_HBG_HOST_PHASE_RECORDS_ENABLE", "1", 1);
    simpler::dfx::HostPhaseRecordStore store;
    HostApiOps ops{};
    ops.host_phase_pool_arm = [](void *ctx, uint32_t, int enabled) -> void * {
        return static_cast<simpler::dfx::HostPhaseRecordStore *>(ctx)->arm(enabled);
    };
    ops.host_phase_pool_finish = [](void *ctx, uint32_t, uint64_t tasks, uint64_t inv) {
        static_cast<simpler::dfx::HostPhaseRecordStore *>(ctx)->finish(tasks, inv);
    };
    HostApi api(&store, 0, 0, &ops);
    host_phase_trace_begin(&api);
    bool phase_trace_ended = false;
    auto end_phase_trace = RAIIScopeGuard([&]() {
        if (!phase_trace_ended) {
            host_phase_trace_end(&api);
            phase_trace_ended = true;
        }
    });

    void *capture_session = dep_gen_host_graph_create_capture_session();
    ASSERT_NE(capture_session, nullptr);
    auto destroy_capture = RAIIScopeGuard([&]() {
        if (capture_session != nullptr) {
            dep_gen_host_graph_destroy_capture_session(capture_session);
            capture_session = nullptr;
        }
    });
    dep_gen_host_graph_begin_capture();

#if SIMPLER_ORCH_PROFILING || SIMPLER_DFX
    const uint32_t saved_idx = g_orch_submit_idx;
    g_orch_submit_idx = 42u;
    auto restore_submit_idx = RAIIScopeGuard([&]() {
        g_orch_submit_idx = saved_idx;
    });
#endif
#if SIMPLER_ORCH_PROFILING
    const int64_t saved_count = g_orch_submit_count;
    g_orch_submit_count = 7;
    auto restore_submit_count = RAIIScopeGuard([&]() {
        g_orch_submit_count = saved_count;
    });
#endif

    // Run concurrent probes (ordinary chain + recorded Graph) while tracing is active.
    std::atomic<int> rc_a{-1};
    std::atomic<int> rc_b{-1};
    SimplerHeapProbeReport rep_a{};
    SimplerHeapProbeReport rep_b{};
    auto run_chain_probe = [&](std::atomic<int> &rc_out, SimplerHeapProbeReport &rep_out, uint64_t hash) {
        TestHostOrchEntryPoints eps{chain_orch_entry, probe_bind};
        int32_t meta[1] = {6};
        const uint32_t meta_shape[] = {1};
        const uint32_t out_shape[] = {4096};
        ChipStorageTaskArgs args;
        args.add_tensor(
            make_tensor_external(meta, meta_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE)
        );
        args.add_tensor(with_tag(
            make_tensor_external(nullptr, out_shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
            TensorArgType::OUTPUT
        ));
        const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::OUT};
        rc_out.store(
            probe_callable_heap_impl(PLATFORM_CORES_PER_BLOCKDIM, hash, &args, &eps, sig, 2, layout.get(), &rep_out),
            std::memory_order_release
        );
    };
    auto run_graph_probe = [&](std::atomic<int> &rc_out, SimplerHeapProbeReport &rep_out) {
        TestHostOrchEntryPoints eps{recorded_graph_orch_entry, probe_bind};
        const uint32_t shape[] = {4096};
        ChipStorageTaskArgs args;
        args.add_tensor(with_tag(
            make_tensor_external(nullptr, shape, 1, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE),
            TensorArgType::INOUT
        ));
        const ArgDirection sig[] = {ArgDirection::INOUT};
        rc_out.store(
            probe_callable_heap_impl(
                PLATFORM_CORES_PER_BLOCKDIM, 0xfeedULL, &args, &eps, sig, 1, layout.get(), &rep_out
            ),
            std::memory_order_release
        );
    };

    std::thread peer([&]() {
        run_graph_probe(rc_b, rep_b);
    });
    auto join_peer = RAIIScopeGuard([&]() {
        if (peer.joinable()) peer.join();
    });
    run_chain_probe(rc_a, rep_a, 0xbeefULL);
    peer.join();

    host_phase_trace_end(&api);
    phase_trace_ended = true;

    simpler::dfx::host_graph::HostGraphExport exported{};
    const int take_outcome = dep_gen_host_graph_take(&exported);
    dep_gen_host_graph_destroy_capture_session(capture_session);
    capture_session = nullptr;

    EXPECT_EQ(rc_a.load(std::memory_order_acquire), 0);
    EXPECT_EQ(rc_b.load(std::memory_order_acquire), 0);
    EXPECT_EQ(rep_a.total_tasks, 6);
    EXPECT_GT(rep_b.total_tasks, 0);
    EXPECT_EQ(store.records().size(), 0u);
    EXPECT_EQ(store.dropped_records(), 0u);
    EXPECT_EQ(take_outcome, static_cast<int>(simpler::dfx::host_graph::TakeOutcome::Complete));
    EXPECT_TRUE(exported.tasks.empty());
#if SIMPLER_ORCH_PROFILING || SIMPLER_DFX
    EXPECT_EQ(g_orch_submit_idx, 42u);
#endif
#if SIMPLER_ORCH_PROFILING
    EXPECT_EQ(g_orch_submit_count, 7);
#endif
}

TEST(HbgHeapProbeTest, ProbeAcceptsEmptyTensorWithLargeNonZeroLeadingDims) {
    const WorkerLayoutPtr layout = make_default_layout();
    ASSERT_NE(layout, nullptr);
    TestHostOrchEntryPoints eps{chain_orch_entry, probe_bind};
    const uint32_t trailing_zero_shape[] = {1u << 24, 1u << 24, 1u << 24, 0u};
    const uint32_t leading_zero_shape[] = {0u, 1u << 24, 1u << 24, 1u << 24};
    const uint32_t huge_strides[] = {1u << 30, 1u << 30, 1u << 30, 1u};
    const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::OUT};
    int32_t meta[1] = {2};
    const uint32_t meta_shape[] = {1};

    auto expect_probe_ok = [&](const ChipTensor &tensor, uint64_t hash) {
        ChipStorageTaskArgs args;
        args.add_tensor(
            make_tensor_external(meta, meta_shape, 1, DataType::INT32, AddressSpace::HOST, TensorTransfer::NONE)
        );
        args.add_tensor(with_tag(tensor, TensorArgType::OUTPUT));
        SimplerHeapProbeReport report{};
        ASSERT_EQ(
            probe_callable_heap_impl(PLATFORM_CORES_PER_BLOCKDIM, hash, &args, &eps, sig, 2, layout.get(), &report), 0
        );
        EXPECT_EQ(report.total_tasks, 2);
    };

    expect_probe_ok(
        make_tensor_external(
            nullptr, trailing_zero_shape, 4, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE
        ),
        0x7701ULL
    );
    expect_probe_ok(
        make_tensor_external(
            nullptr, trailing_zero_shape, 4, DataType::FLOAT32, AddressSpace::HOST, TensorTransfer::H2D
        ),
        0x7702ULL
    );
    expect_probe_ok(
        make_tensor_strided(
            nullptr, trailing_zero_shape, huge_strides, 4, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE
        ),
        0x7703ULL
    );
    expect_probe_ok(
        make_tensor_external(
            nullptr, leading_zero_shape, 4, DataType::FLOAT32, AddressSpace::DEVICE, TensorTransfer::NONE
        ),
        0x7704ULL
    );
}

}  // namespace
