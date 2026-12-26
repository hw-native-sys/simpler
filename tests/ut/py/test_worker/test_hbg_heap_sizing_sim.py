# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""End-to-end sim tests for HBG host-only heap probing and pre-commit heap sizing."""

from __future__ import annotations

import ctypes
import threading
import time

import pytest
from simpler import HeapProbeReport, RuntimeEnv, Worker, WorkerSpec
from simpler.buffer import (
    AccessMode,
    AddressSpace,
    ImportContext,
    ImportRegistry,
    TensorTransfer,
    create_host_shared_buffer,
    mint_owner_instance_id,
)
from simpler.comm_endpoints import DEVICE_AICPU
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    ChipStorageTaskArgs,
    ChipTensor,
    ChipWorker,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
    _materialize_chip_task_args,
)

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root
from simpler_setup.runtime_builder import RuntimeBuilder

_INCORE_SRC = r"""
#include <cstdint>
extern "C" void kernel_entry(void * /*in*/, void * /*out*/) {}
"""

_ORCH_SRC = r"""
#include "orchestration_api.h"

extern "C" void heap_probe_chain_orch(const ChipTaskArgs &args) {
    const uint32_t idx0[] = {0};
    const int32_t steps = get_tensor_data<int32_t>(args.tensor(0).ref(), 1, idx0);
    rt_set_outer_calendar_hash(static_cast<uint64_t>(steps));
    const uint32_t elems = args.tensor(1).ref().shapes[0];
    const uint32_t shape[] = {elems};
    simpler::hbg::Tensor prev = args.tensor(1).ref();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    for (int32_t s = 0; s < steps; ++s) {
        CoreTaskArgs task_args;
        task_args.add_input(prev);
        if (s + 1 < steps) {
            TensorCreateInfo out_info(shape, 1, DataType::FLOAT32);
            task_args.add_output(out_info);
            TaskOutputTensors outs = rt_submit_task(kernels, task_args);
            prev = outs.get_ref(0);
        } else {
            task_args.add_output(args.tensor(1).ref());
            rt_submit_task(kernels, task_args);
        }
    }
}
"""

_MUTATING_HOST_ORCH_SRC = r"""
#include "orchestration_api.h"

extern "C" void heap_probe_host_mutate_orch(const ChipTaskArgs &args) {
    const uint32_t idx0[] = {0};
    const int32_t initial = get_tensor_data<int32_t>(args.tensor(0).ref(), 1, idx0);
    set_tensor_data<int32_t>(args.tensor(0).ref(), 1, idx0, initial + 2);
    const int32_t updated = get_tensor_data<int32_t>(args.tensor(0).ref(), 1, idx0);
    set_tensor_data<int32_t>(args.tensor(1).ref(), 1, idx0, 777);
    rt_set_outer_calendar_hash(static_cast<uint64_t>(updated));
    const uint32_t elems = args.tensor(2).ref().shapes[0];
    const uint32_t shape[] = {elems};
    simpler::hbg::Tensor prev = args.tensor(2).ref();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    for (int32_t s = 0; s < updated; ++s) {
        CoreTaskArgs task_args;
        task_args.add_input(prev);
        if (s + 1 < updated) {
            TensorCreateInfo out_info(shape, 1, DataType::FLOAT32);
            task_args.add_output(out_info);
            TaskOutputTensors outs = rt_submit_task(kernels, task_args);
            prev = outs.get_ref(0);
        } else {
            task_args.add_output(args.tensor(2).ref());
            rt_submit_task(kernels, task_args);
        }
    }
}
"""

_TMR_ORCH_SRC = r"""
#include "orchestration_api.h"
extern "C" void noop_tmr_orch() {}
"""

_ZERO_ARG_HBG_ORCH_SRC = r"""
#include "orchestration_api.h"
extern "C" void noop_zero_arg_hbg_orch(const ChipTaskArgs & /*args*/) {}
"""


def _ensure_sim_binaries(platform: str, runtime: str) -> None:
    try:
        RuntimeBuilder(platform=platform).get_binaries(runtime)
    except FileNotFoundError as exc:
        pytest.skip(f"{platform}/{runtime} runtime binaries unavailable: {exc}")


@pytest.fixture(scope="module")
def hbg_chain_callables(tmp_path_factory):
    base = tmp_path_factory.mktemp("hbg-heap-sizing")
    incore_cpp = base / "noop_aiv.cpp"
    orch_cpp = base / "chain_orch.cpp"
    mutate_orch_cpp = base / "mutate_orch.cpp"
    tmr_orch_cpp = base / "tmr_orch.cpp"
    zero_arg_cpp = base / "zero_arg_hbg_orch.cpp"
    incore_cpp.write_text(_INCORE_SRC, encoding="utf-8")
    orch_cpp.write_text(_ORCH_SRC, encoding="utf-8")
    mutate_orch_cpp.write_text(_MUTATING_HOST_ORCH_SRC, encoding="utf-8")
    tmr_orch_cpp.write_text(_TMR_ORCH_SRC, encoding="utf-8")
    zero_arg_cpp.write_text(_ZERO_ARG_HBG_ORCH_SRC, encoding="utf-8")
    isa_root = ensure_pto_isa_root()

    built: dict[tuple[str, str], ChipCallable] = {}
    for platform in ("a5sim", "a2a3sim"):
        compiler = KernelCompiler(platform)
        kernel_so = compiler.compile_incore(str(incore_cpp), core_type="aiv", pto_isa_root=isa_root)
        orch_so = compiler.compile_orchestration("host_build_graph", str(orch_cpp))
        child = CoreCallable.build(signature=[ArgDirection.IN, ArgDirection.OUT], binary=kernel_so)
        built[(platform, "host_build_graph")] = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.OUT],
            func_name="heap_probe_chain_orch",
            binary=orch_so,
            children=[(0, child)],
        )
        mutate_so = compiler.compile_orchestration("host_build_graph", str(mutate_orch_cpp))
        built[(platform, "host_build_graph_mutate")] = ChipCallable.build(
            signature=[ArgDirection.INOUT, ArgDirection.OUT, ArgDirection.OUT],
            func_name="heap_probe_host_mutate_orch",
            binary=mutate_so,
            children=[(0, child)],
        )
        zero_arg_so = compiler.compile_orchestration("host_build_graph", str(zero_arg_cpp))
        built[(platform, "host_build_graph_zero_arg")] = ChipCallable.build(
            signature=[],
            func_name="noop_zero_arg_hbg_orch",
            binary=zero_arg_so,
            children=[],
        )
        built[(platform, "host_build_graph_one_in")] = ChipCallable.build(
            signature=[ArgDirection.IN],
            func_name="noop_zero_arg_hbg_orch",
            binary=zero_arg_so,
            children=[],
        )
        tmr_so = compiler.compile_orchestration("tensormap_and_ringbuffer", str(tmr_orch_cpp))
        built[(platform, "tensormap_and_ringbuffer")] = ChipCallable.build(
            signature=[],
            func_name="noop_tmr_orch",
            binary=tmr_so,
            children=[],
        )
    return built


def _make_placeholder_chip_args(steps: int, elems: int) -> tuple[ChipStorageTaskArgs, ctypes.Array[ctypes.c_int32]]:
    meta = (ctypes.c_int32 * 1)(steps)
    chip_args = ChipStorageTaskArgs()
    chip_args.add_tensor(
        ChipTensor.make(ctypes.addressof(meta), (1,), DataType.INT32, address_space=AddressSpace.HOST),
        transfer=TensorTransfer.NONE,
    )
    chip_args.add_tensor(
        ChipTensor.make(0, (elems,), DataType.FLOAT32, address_space=AddressSpace.DEVICE),
        TensorArgType.OUTPUT,
        transfer=TensorTransfer.NONE,
    )
    return chip_args, meta


@pytest.mark.parametrize("platform", ["a5sim", "a2a3sim"])
def test_l2_hbg_probe_and_precommit_sizing(platform, hbg_chain_callables):
    _ensure_sim_binaries(platform, "host_build_graph")
    callable_obj = hbg_chain_callables[(platform, "host_build_graph")]
    initial_heap = 256 * 1024 * 1024  # 256 MiB startup default
    elems = 16384  # 64 KiB per intermediate

    with Worker(WorkerSpec(2, device_id=0), platform=platform, runtime="host_build_graph") as worker:
        worker.init(runtime_env=RuntimeEnv(ring_heap=initial_heap))
        handle = worker.register(callable_obj)
        baseline_mem = worker.committed_device_memory()

        # 1. Zero-allocation probe with addr=0 DEVICE placeholder and HOST/NONE metadata.
        placeholder_args, _keep_meta = _make_placeholder_chip_args(steps=12, elems=elems)
        report = worker.probe_heap(handle, placeholder_args)
        assert isinstance(report, HeapProbeReport)
        assert report.total_tasks == 12
        assert report.raw_heap_bytes == 11 * elems * 4
        assert 0 < report.planned_heap_bytes < report.raw_heap_bytes
        assert report.required_heap_bytes >= report.planned_heap_bytes
        assert report.configured_heap_bytes == initial_heap
        assert report.committed_heap_bytes == 0
        assert not report.fell_back_to_raw
        assert worker.committed_device_memory() == baseline_mem

        # 2. Probe is sensitive to HOST/NONE metadata values and accepts normal TaskArgs too.
        meta_buf = worker.create_buffer(4)
        with meta_buf.host_view() as mv:
            ctypes.c_int32.from_buffer(mv).value = 12
        dev_buf = worker.device_memory().malloc(elems * 4)
        task_args = TaskArgs()
        task_args.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        task_args.add_tensor(
            dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
        )
        task_report = worker.probe_heap(handle, task_args)
        assert task_report == report

        short_args, _keep_short = _make_placeholder_chip_args(steps=3, elems=elems)
        short_report = worker.probe_heap(handle, short_args)
        assert short_report.total_tasks == 3
        assert short_report.raw_heap_bytes < report.raw_heap_bytes

        # 3. Validate bad inputs before sizing.
        for bad_val, exc_type in ((0, ValueError), (-1, ValueError), (512, ValueError), (True, TypeError)):
            with pytest.raises(exc_type):
                worker.set_heap_capacity(bad_val)  # type: ignore[arg-type]

        # 4. Exact boundary test: required_heap_bytes - 1024 fails at run() without
        #    committing/locking the pool, and exact required_heap_bytes succeeds.
        assert report.required_heap_bytes > 1024
        worker.set_heap_capacity(report.required_heap_bytes - 1024)
        with pytest.raises(RuntimeError):
            worker.run(handle, task_args)
        assert worker.probe_heap(handle, placeholder_args).committed_heap_bytes == 0

        # 5. Now size to the exact non-power-of-two (or tight) required_heap_bytes.
        sized_heap = report.required_heap_bytes
        assert sized_heap < 4 * 1024 * 1024
        worker.set_heap_capacity(sized_heap)

        after_size = worker.probe_heap(handle, placeholder_args)
        assert after_size.configured_heap_bytes == sized_heap
        assert after_size.committed_heap_bytes == 0

        # 6. First run commits the sized heap rather than 256 MiB, locking further resizes.
        mem_before_run = worker.committed_device_memory()
        worker.run(handle, task_args)
        mem_after_run = worker.committed_device_memory()
        assert mem_after_run - mem_before_run >= sized_heap
        assert mem_after_run - mem_before_run < 64 * 1024 * 1024

        post_run = worker.probe_heap(handle, placeholder_args)
        assert post_run.committed_heap_bytes == sized_heap
        assert post_run.configured_heap_bytes == sized_heap

        # Post-commit: out-of-range capacities still raise ValueError, valid ones raise RuntimeError.
        for bad_post in (0, 512, 1 << 62, 1 << 64):
            with pytest.raises(ValueError):
                worker.set_heap_capacity(bad_post)
        with pytest.raises(RuntimeError, match="already locked|before the first run"):
            worker.set_heap_capacity(sized_heap * 2)

        worker.device_memory().free(dev_buf)
        worker.release_buffer(meta_buf)


@pytest.mark.parametrize("platform", ["a5sim", "a2a3sim"])
@pytest.mark.parametrize("level", [2, 3])
def test_probe_preserves_writable_host_none_buffers(platform, level, hbg_chain_callables):
    _ensure_sim_binaries(platform, "host_build_graph")
    callable_obj = hbg_chain_callables[(platform, "host_build_graph_mutate")]
    spec = WorkerSpec(2, device_id=0) if level == 2 else WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    kwargs = {"platform": platform, "runtime": "host_build_graph"}
    if level == 3:
        kwargs["transport"] = "mailbox"
    elems = 4096

    with Worker(spec, **kwargs) as worker:
        worker.init()
        handle = worker.register(callable_obj)

        # 1. ChipStorageTaskArgs path: caller HOST/NONE INOUT and OUT must remain untouched.
        inout_arr = (ctypes.c_int32 * 1)(3)
        out_arr = (ctypes.c_int32 * 1)(111)
        chip_args = ChipStorageTaskArgs()
        chip_args.add_tensor(
            ChipTensor.make(ctypes.addressof(inout_arr), (1,), DataType.INT32, address_space=AddressSpace.HOST),
            TensorArgType.INOUT,
            transfer=TensorTransfer.NONE,
        )
        chip_args.add_tensor(
            ChipTensor.make(ctypes.addressof(out_arr), (1,), DataType.INT32, address_space=AddressSpace.HOST),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.NONE,
        )
        chip_args.add_tensor(
            ChipTensor.make(0, (elems,), DataType.FLOAT32, address_space=AddressSpace.DEVICE),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.NONE,
        )
        rep = worker.probe_heap(handle, chip_args)
        assert rep.total_tasks == 5  # initial=3 + 2 inside probe scratch
        assert inout_arr[0] == 3
        assert out_arr[0] == 111

        # 2. TaskArgs path: shared-memory HOST/NONE INOUT and OUT must also remain untouched.
        inout_buf = worker.create_buffer(4)
        out_buf = worker.create_buffer(4)
        with inout_buf.host_view() as mv:
            ctypes.c_int32.from_buffer(mv).value = 4
        with out_buf.host_view() as mv:
            ctypes.c_int32.from_buffer(mv).value = 222
        dev_buf = (
            worker.device_memory(worker_id=0).malloc(elems * 4)
            if level == 3
            else worker.device_memory().malloc(elems * 4)
        )
        targs = TaskArgs()
        targs.add_tensor(inout_buf.tensor((1,), DataType.INT32), TensorArgType.INOUT, transfer=TensorTransfer.NONE)
        targs.add_tensor(out_buf.tensor((1,), DataType.INT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE)
        targs.add_tensor(dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE)
        rep_task = worker.probe_heap(handle, targs)
        assert rep_task.total_tasks == 6  # initial=4 + 2 inside probe scratch
        with inout_buf.host_view() as mv:
            assert ctypes.c_int32.from_buffer(mv).value == 4
        with out_buf.host_view() as mv:
            assert ctypes.c_int32.from_buffer(mv).value == 222

        # 3. Overlapping HOST/NONE INOUT + OUT must raise ValueError on both L2 and L3.
        overlap_args = ChipStorageTaskArgs()
        overlap_args.add_tensor(
            ChipTensor.make(ctypes.addressof(inout_arr), (1,), DataType.INT32, address_space=AddressSpace.HOST),
            TensorArgType.INOUT,
            transfer=TensorTransfer.NONE,
        )
        overlap_args.add_tensor(
            ChipTensor.make(ctypes.addressof(inout_arr), (1,), DataType.INT32, address_space=AddressSpace.HOST),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.NONE,
        )
        overlap_args.add_tensor(
            ChipTensor.make(0, (elems,), DataType.FLOAT32, address_space=AddressSpace.DEVICE),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.NONE,
        )
        with pytest.raises(ValueError):
            worker.probe_heap(handle, overlap_args)

        if level == 3:
            worker.device_memory(worker_id=0).free(dev_buf)
        else:
            worker.device_memory().free(dev_buf)
        worker.release_buffer(out_buf)
        worker.release_buffer(inout_buf)


@pytest.mark.parametrize("platform", ["a5sim", "a2a3sim"])
def test_l3_hbg_probe_and_precommit_sizing(platform, hbg_chain_callables):
    _ensure_sim_binaries(platform, "host_build_graph")
    callable_obj = hbg_chain_callables[(platform, "host_build_graph")]
    initial_heap = 256 * 1024 * 1024
    elems = 16384

    spec = WorkerSpec(
        3,
        children=[
            WorkerSpec(2, name="c0", worker_id=10, device_id=0),
            WorkerSpec(2, name="c1", worker_id=20, device_id=1),
        ],
    )
    with Worker(spec, transport="mailbox", platform=platform, runtime="host_build_graph") as worker:
        worker.init(runtime_env=RuntimeEnv(ring_heap=initial_heap))
        handle = worker.register(callable_obj)

        # 1. Zero-allocation ChipStorageTaskArgs probe with inline HOST/NONE metadata over L3 IPC.
        placeholder_args, _keep_meta = _make_placeholder_chip_args(steps=10, elems=elems)
        rep0 = worker.probe_heap(handle, placeholder_args, worker_id=10)
        rep1 = worker.probe_heap(handle, placeholder_args, worker_id=worker.topology["c1"])
        assert rep0 == rep1
        assert rep0.total_tasks == 10
        assert rep0.committed_heap_bytes == 0
        assert rep0.configured_heap_bytes == initial_heap
        assert 0 < rep0.planned_heap_bytes < rep0.raw_heap_bytes

        # Overlapping HOST/H2D writers via ChipStorageTaskArgs on L3 must raise ValueError (not NotImplementedError).
        host_buf = (ctypes.c_float * 32)()
        h2d_overlap = ChipStorageTaskArgs()
        h2d_overlap.add_tensor(
            ChipTensor.make(ctypes.addressof(host_buf), (16,), DataType.FLOAT32, address_space=AddressSpace.HOST),
            transfer=TensorTransfer.H2D,
        )
        h2d_overlap.add_tensor(
            ChipTensor.make(ctypes.addressof(host_buf) + 16, (16,), DataType.FLOAT32, address_space=AddressSpace.HOST),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.H2D,
        )
        with pytest.raises(ValueError):
            worker.probe_heap(handle, h2d_overlap, worker_id=10)

        # 2. TaskArgs probe over L3 IPC matches placeholder probe.
        meta_buf = worker.create_buffer(4)
        with meta_buf.host_view() as mv:
            ctypes.c_int32.from_buffer(mv).value = 10
        dev0 = worker.device_memory(worker_id=10).malloc(elems * 4)
        dev1 = worker.device_memory(worker_id=20).malloc(elems * 4)
        targs0 = TaskArgs()
        targs0.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        targs0.add_tensor(dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE)
        targs1 = TaskArgs()
        targs1.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        targs1.add_tensor(dev1.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE)
        assert worker.probe_heap(handle, targs0, worker_id=10) == rep0

        # 3. Broadcast sizing across all chip children, then override a single chip child.
        sized_all = ((rep0.required_heap_bytes + 4095) // 4096) * 4096 + 5 * 1024
        sized_c1 = sized_all + 7 * 1024
        worker.set_heap_capacity(sized_all)
        worker.set_heap_capacity(sized_c1, worker_id=20)
        assert worker.probe_heap(handle, placeholder_args, worker_id=10).configured_heap_bytes == sized_all
        assert worker.probe_heap(handle, placeholder_args, worker_id=20).configured_heap_bytes == sized_c1

        # 4. Graph callbacks must refuse probe_heap and set_heap_capacity.
        def run_both(orch, _args, _cfg):
            with pytest.raises(RuntimeError, match="graph callback"):
                worker.probe_heap(handle, placeholder_args, worker_id=10)
            with pytest.raises(RuntimeError, match="graph callback"):
                worker.set_heap_capacity(sized_all)
            orch.submit_next_level(handle, targs0, worker=10)
            orch.submit_next_level(handle, targs1, worker=20)

        orch_handle = worker.register(run_both, kind="orch")
        worker.run(orch_handle)

        assert worker.probe_heap(handle, placeholder_args, worker_id=10).committed_heap_bytes == sized_all
        assert worker.probe_heap(handle, placeholder_args, worker_id=20).committed_heap_bytes == sized_c1

        with pytest.raises(RuntimeError, match="already locked|before the first run"):
            worker.set_heap_capacity(sized_all * 2, worker_id=10)
        with pytest.raises(ValueError, match="unknown NEXT_LEVEL"):
            worker.set_heap_capacity(sized_all, worker_id=999)

        worker.device_memory(worker_id=10).free(dev0)
        worker.device_memory(worker_id=20).free(dev1)
        worker.release_buffer(meta_buf)


def test_direct_chip_worker_probe_and_validation(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    bins = RuntimeBuilder(platform="a5sim").get_binaries("host_build_graph")
    callable_obj = hbg_chain_callables[("a5sim", "host_build_graph")]
    cw = ChipWorker()
    # Uninitialized ChipWorker must fail with RuntimeError before handle or heap_bytes validation.
    with pytest.raises(RuntimeError, match="not initialized"):
        cw.probe_heap(True)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not initialized"):
        cw.set_heap_capacity(0)
    cw.init(0, bins)
    try:
        handle = cw.register_callable(callable_obj)
        placeholder_args, _keep_meta = _make_placeholder_chip_args(steps=6, elems=4096)

        # Bad handle / heap_bytes types and ranges.
        with pytest.raises(TypeError):
            cw.probe_heap(True, placeholder_args)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cw.set_heap_capacity(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cw.set_heap_capacity(1 << 70)

        assert cw.supports_heap_sizing is True
        # MAP / D2H tensors on HBG must raise ValueError naming the transfer, NOT NotImplementedError.
        map_buf = (ctypes.c_int32 * 4)()
        map_args = ChipStorageTaskArgs()
        map_args.add_tensor(
            ChipTensor.make(ctypes.addressof(map_buf), (4,), DataType.INT32, address_space=AddressSpace.HOST),
            transfer=TensorTransfer.MAP,
        )
        with pytest.raises(ValueError):
            cw.probe_heap(handle, map_args)

        host_buf = create_host_shared_buffer(16, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
        try:
            map_targs = TaskArgs()
            map_targs.add_tensor(host_buf.tensor((4,), DataType.INT32), transfer=TensorTransfer.MAP)
            with pytest.raises(ValueError, match="MAP is not supported"):
                cw.probe_heap(handle, map_targs)
        finally:
            host_buf.close()

        report = cw.probe_heap(handle, placeholder_args)
        assert report.total_tasks == 6
        assert report.committed_heap_bytes == 0
        cw.set_heap_capacity(report.required_heap_bytes + 3 * 1024)
        after = cw.probe_heap(handle, placeholder_args)
        assert after.configured_heap_bytes == report.required_heap_bytes + 3 * 1024
    finally:
        cw.finalize()


@pytest.mark.parametrize("platform", ["a5sim", "a2a3sim"])
@pytest.mark.parametrize("level", [2, 3])
def test_tmr_rejects_heap_probe_and_sizing_as_not_implemented(platform, level, hbg_chain_callables):
    _ensure_sim_binaries(platform, "tensormap_and_ringbuffer")
    tmr_callable = hbg_chain_callables[(platform, "tensormap_and_ringbuffer")]
    spec = WorkerSpec(2, device_id=0) if level == 2 else WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    kwargs = {"platform": platform, "runtime": "tensormap_and_ringbuffer"}
    if level == 3:
        kwargs["transport"] = "mailbox"
    with Worker(spec, **kwargs) as worker:
        assert worker.supports_heap_sizing is False
        worker.init()
        assert worker.supports_heap_sizing is False
        handle = worker.register(tmr_callable)
        with pytest.raises(NotImplementedError):
            worker.probe_heap(handle)
        # MAP TaskArgs and HOST/NONE ChipStorageTaskArgs must also raise NotImplementedError
        # on TMR (not ValueError from HBG-only argument checks).
        host_buf = worker.create_buffer(16)
        try:
            map_targs = TaskArgs()
            map_targs.add_tensor(host_buf.tensor((4,), DataType.INT32), transfer=TensorTransfer.MAP)
            with pytest.raises(NotImplementedError):
                worker.probe_heap(handle, map_targs)
        finally:
            worker.release_buffer(host_buf)
        raw_meta = (ctypes.c_int32 * 1)(4)
        host_none_args = ChipStorageTaskArgs()
        host_none_args.add_tensor(
            ChipTensor.make(ctypes.addressof(raw_meta), (1,), DataType.INT32, address_space=AddressSpace.HOST),
            transfer=TensorTransfer.NONE,
        )
        with pytest.raises(NotImplementedError):
            worker.probe_heap(handle, host_none_args)
        for bad_or_valid in (0, 512, 4 * 1024 * 1024):
            with pytest.raises(NotImplementedError):
                worker.set_heap_capacity(bad_or_valid)


def test_wsesim_rejects_heap_probe_and_sizing_as_not_implemented():
    _ensure_sim_binaries("wsesim", "host_build_graph")
    bins = RuntimeBuilder(platform="wsesim").get_binaries("host_build_graph")
    cw = ChipWorker()
    cw.init(0, bins)
    try:
        with pytest.raises(NotImplementedError):
            cw._impl.probe_heap(0, ChipStorageTaskArgs())
        for bad_or_valid in (0, 512, 4 * 1024 * 1024):
            with pytest.raises(NotImplementedError):
                cw.set_heap_capacity(bad_or_valid)
    finally:
        cw.finalize()

    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        assert worker.supports_heap_sizing is False
        worker.init()
        assert worker.supports_heap_sizing is False
        for bad_or_valid in (0, 512, 4 * 1024 * 1024):
            with pytest.raises(NotImplementedError):
                worker.set_heap_capacity(bad_or_valid)
        with pytest.raises(NotImplementedError):
            worker.probe_heap(None)  # type: ignore[arg-type]


def test_l4_worker_rejects_probe_and_sizing_before_handle_check():
    _ensure_sim_binaries("a5sim", "host_build_graph")
    spec = WorkerSpec(
        4,
        children=[WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])],
    )
    with Worker(spec, transport="mailbox", platform="a5sim", runtime="host_build_graph") as worker:
        assert worker.supports_heap_sizing is False
        worker.init()
        assert worker.supports_heap_sizing is False

        def noop_orch(_orch, _args, _cfg):
            return None

        orch_handle = worker.register(noop_orch, kind="orch")
        with pytest.raises(NotImplementedError):
            worker.probe_heap(orch_handle)
        for bad_or_valid in (0, 512, 4 * 1024 * 1024):
            with pytest.raises(NotImplementedError):
                worker.set_heap_capacity(bad_or_valid)


def test_l3_probe_enforces_per_handle_registration_scope(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    callable_obj = hbg_chain_callables[("a5sim", "host_build_graph")]
    spec = WorkerSpec(
        3,
        children=[
            WorkerSpec(2, name="c0", worker_id=10, device_id=0),
            WorkerSpec(2, name="c1", worker_id=20, device_id=1),
        ],
    )
    with Worker(spec, transport="mailbox", platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        h0 = worker.register(callable_obj, children=[worker.topology["c0"]])
        placeholder_args, _keep = _make_placeholder_chip_args(steps=4, elems=4096)

        assert worker.probe_heap(h0, placeholder_args, worker_id=10).total_tasks == 4
        with pytest.raises(ValueError, match=r"not registered on worker_id 20\b"):
            worker.probe_heap(h0, placeholder_args, worker_id=worker.topology["c1"])

        # Registering the same callable separately on c1 must not widen h0's grant.
        h1 = worker.register(callable_obj, children=[worker.topology["c1"]])
        assert worker.probe_heap(h1, placeholder_args, worker_id=20).total_tasks == 4
        with pytest.raises(ValueError, match="not registered on worker_id"):
            worker.probe_heap(h0, placeholder_args, worker_id=20)
        with pytest.raises(ValueError, match="not registered on worker_id"):
            worker.probe_heap(h1, placeholder_args, worker_id=10)


@pytest.mark.parametrize("level", [2, 3])
def test_probe_task_args_validates_provenance_liveness_and_access(level, hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    mutate_callable = hbg_chain_callables[("a5sim", "host_build_graph_mutate")]
    elems = 4096
    spec = (
        WorkerSpec(2, device_id=0)
        if level == 2
        else WorkerSpec(
            3,
            children=[
                WorkerSpec(2, name="c0", worker_id=10, device_id=0),
                WorkerSpec(2, name="c1", worker_id=20, device_id=1),
            ],
        )
    )
    kwargs = {"platform": "a5sim", "runtime": "host_build_graph"}
    if level == 3:
        kwargs["transport"] = "mailbox"
    wid0 = 0 if level == 2 else 10

    with Worker(spec, **kwargs) as worker:
        worker.init()
        handle = worker.register(chain_callable)
        mut_handle = worker.register(mutate_callable)

        meta_buf = worker.create_buffer(4)
        with meta_buf.host_view() as mv:
            ctypes.c_int32.from_buffer(mv).value = 4
        dev0 = worker.device_memory(worker_id=wid0).malloc(elems * 4)

        # Baseline valid probe succeeds and does not pollute L2's persistent import cache.
        valid_args = TaskArgs()
        valid_args.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        valid_args.add_tensor(
            dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
        )
        assert worker.probe_heap(handle, valid_args, worker_id=wid0).total_tasks == 4
        if level == 2:
            assert worker._chip_import_registry is None

        # 1. Wrong-chip DeviceBuffer on L3 must raise ValueError.
        if level == 3:
            dev1 = worker.device_memory(worker_id=20).malloc(elems * 4)
            wrong_chip_args = TaskArgs()
            wrong_chip_args.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            wrong_chip_args.add_tensor(
                dev1.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )
            with pytest.raises(ValueError, match="not a live allocation"):
                worker.probe_heap(handle, wrong_chip_args, worker_id=10)
            worker.device_memory(worker_id=20).free(dev1)

        # 2. Freed DeviceBuffer must raise ValueError.
        freed_dev = worker.device_memory(worker_id=wid0).malloc(elems * 4)
        freed_dev_args = TaskArgs()
        freed_dev_args.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        freed_dev_args.add_tensor(
            freed_dev.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
        )
        worker.device_memory(worker_id=wid0).free(freed_dev)
        with pytest.raises(ValueError, match="not a live allocation"):
            worker.probe_heap(handle, freed_dev_args, worker_id=wid0)

        # 3. Released Host Buffer owned by this Worker must raise ValueError.
        stale_host = worker.create_buffer(4)
        stale_host_args = TaskArgs()
        stale_host_args.add_tensor(stale_host.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        stale_host_args.add_tensor(
            dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
        )
        worker.release_buffer(stale_host)
        with pytest.raises(ValueError, match="released or changed Host buffer"):
            worker.probe_heap(handle, stale_host_args, worker_id=wid0)

        # 4. Read-only buffers on writable tags, direction conflicts (TaskArgs & ChipStorageTaskArgs),
        #    and write-overlapping tensors must raise ValueError.
        ro_buf = create_host_shared_buffer(
            4, owner_instance_id=mint_owner_instance_id(), buffer_id=1, access=AccessMode.READ
        )
        try:
            ro_args = TaskArgs()
            ro_args.add_tensor(ro_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            ro_args.set_tag(0, TensorArgType.OUTPUT_EXISTING)
            ro_args.add_tensor(
                dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )
            with pytest.raises(ValueError, match="does not grant"):
                worker.probe_heap(handle, ro_args, worker_id=wid0)

            ro_inout_args = TaskArgs()
            ro_inout_args.add_tensor(ro_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            ro_inout_args.set_tag(0, TensorArgType.INOUT)
            ro_inout_args.add_tensor(
                meta_buf.tensor((1,), DataType.INT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )
            ro_inout_args.add_tensor(
                dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )
            with pytest.raises(ValueError, match="does not grant|access grant"):
                worker.probe_heap(mut_handle, ro_inout_args, worker_id=wid0)
        finally:
            ro_buf.close()

        bad_dir_targs = TaskArgs()
        bad_dir_targs.add_tensor(
            meta_buf.tensor((1,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE
        )
        bad_dir_targs.add_tensor(
            dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE
        )
        with pytest.raises(ValueError, match="conflicts with callable direction"):
            worker.probe_heap(handle, bad_dir_targs, worker_id=wid0)

        raw_meta = (ctypes.c_int32 * 1)(4)
        bad_dir_cargs = ChipStorageTaskArgs()
        bad_dir_cargs.add_tensor(
            ChipTensor.make(ctypes.addressof(raw_meta), (1,), DataType.INT32, address_space=AddressSpace.HOST),
            TensorArgType.INPUT,
            transfer=TensorTransfer.NONE,
        )
        bad_dir_cargs.add_tensor(
            ChipTensor.make(0, (elems,), DataType.FLOAT32, address_space=AddressSpace.DEVICE),
            TensorArgType.INPUT,
            transfer=TensorTransfer.NONE,
        )
        with pytest.raises(ValueError, match="conflicts with callable direction"):
            worker.probe_heap(handle, bad_dir_cargs, worker_id=wid0)

        overlap_args = TaskArgs()
        overlap_args.add_tensor(
            meta_buf.tensor((1,), DataType.INT32),
            TensorArgType.INOUT,
            transfer=TensorTransfer.NONE,
        )
        overlap_args.add_tensor(
            meta_buf.tensor((1,), DataType.INT32),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.NONE,
        )
        overlap_args.add_tensor(
            dev0.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
        )
        with pytest.raises(ValueError):
            worker.probe_heap(mut_handle, overlap_args, worker_id=wid0)

        # 5. CallableHandle inside TaskArgs must raise ValueError.
        bad_handle_args = TaskArgs()
        bad_handle_args.add_handle(handle)
        with pytest.raises(ValueError):
            worker.probe_heap(handle, bad_handle_args, worker_id=wid0)

        worker.device_memory(worker_id=wid0).free(dev0)
        worker.release_buffer(meta_buf)


def test_l3_set_heap_capacity_broadcast_partial_update_failure(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    callable_obj = hbg_chain_callables[("a5sim", "host_build_graph")]
    initial_heap = 256 * 1024 * 1024
    elems = 4096
    spec = WorkerSpec(
        3,
        children=[
            WorkerSpec(2, name="c0", worker_id=10, device_id=0),
            WorkerSpec(2, name="c1", worker_id=20, device_id=1),
        ],
    )
    with Worker(spec, transport="mailbox", platform="a5sim", runtime="host_build_graph") as worker:
        worker.init(runtime_env=RuntimeEnv(ring_heap=initial_heap))
        handle = worker.register(callable_obj)
        placeholder_args, _keep = _make_placeholder_chip_args(steps=6, elems=elems)

        meta_buf = worker.create_buffer(4)
        with meta_buf.host_view() as mv:
            ctypes.c_int32.from_buffer(mv).value = 6
        dev1 = worker.device_memory(worker_id=20).malloc(elems * 4)
        targs1 = TaskArgs()
        targs1.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
        targs1.add_tensor(dev1.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE)

        # Commit only chip 20 while chip 10 remains uncommitted.
        def run_only_c1(orch, _args, _cfg):
            orch.submit_next_level(handle, targs1, worker=20)

        orch_handle = worker.register(run_only_c1, kind="orch")
        worker.run(orch_handle)

        assert worker.probe_heap(handle, placeholder_args, worker_id=10).committed_heap_bytes == 0
        assert worker.probe_heap(handle, placeholder_args, worker_id=20).committed_heap_bytes == initial_heap

        # Broadcast set_heap_capacity(worker_id=None) updates c0 before failing on committed c1.
        new_cap = 16 * 1024 * 1024
        with pytest.raises(RuntimeError, match=r"worker_id=20.*(already locked|before the first run)"):
            worker.set_heap_capacity(new_cap)

        rep0 = worker.probe_heap(handle, placeholder_args, worker_id=10)
        rep1 = worker.probe_heap(handle, placeholder_args, worker_id=20)
        assert rep0.configured_heap_bytes == new_cap
        assert rep0.committed_heap_bytes == 0
        assert rep1.configured_heap_bytes == initial_heap
        assert rep1.committed_heap_bytes == initial_heap

        worker.device_memory(worker_id=20).free(dev1)
        worker.release_buffer(meta_buf)


def test_probe_and_sizing_lifecycle_in_flight_and_unregister_pinning(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    callable_obj = hbg_chain_callables[("a5sim", "host_build_graph")]
    placeholder_args, _keep = _make_placeholder_chip_args(steps=4, elems=4096)

    # 1. Pre-init and post-close must reject probe_heap and set_heap_capacity.
    spec_l3 = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    worker = Worker(spec_l3, transport="mailbox", platform="a5sim", runtime="host_build_graph")
    try:
        assert worker.supports_heap_sizing is False
        handle = worker.register(callable_obj)
        with pytest.raises(RuntimeError):
            worker.probe_heap(handle, placeholder_args)
        for bad_or_valid in (0, 512, 4 * 1024 * 1024):
            with pytest.raises(RuntimeError):
                worker.set_heap_capacity(bad_or_valid)

        worker.init()
        assert worker.supports_heap_sizing is True

        # 2. While an async submit() is in flight, both probe_heap and set_heap_capacity are refused.
        def noop_orch(_orch, _args, _cfg):
            return None

        orch_handle = worker.register(noop_orch, kind="orch")
        run_handle = worker.submit(orch_handle)
        try:
            with pytest.raises(RuntimeError, match="in flight"):
                worker.probe_heap(handle, placeholder_args)
            with pytest.raises(RuntimeError, match="in flight"):
                worker.set_heap_capacity(4 * 1024 * 1024)
        finally:
            run_handle.wait()

        # 3. Unregister must be refused while a probe is actively executing.
        in_probe = threading.Event()
        resume_probe = threading.Event()
        orig_worker = worker._worker

        class _GatedWorkerProxy:
            def __getattr__(self, name):
                return getattr(orig_worker, name)

            def control_payload(self, *c_args, **c_kwargs):
                in_probe.set()
                assert resume_probe.wait(timeout=10.0)
                return orig_worker.control_payload(*c_args, **c_kwargs)

        worker._worker = _GatedWorkerProxy()  # type: ignore[assignment]
        probe_result: list[HeapProbeReport] = []
        probe_errors: list[BaseException] = []

        def run_probe():
            try:
                probe_result.append(worker.probe_heap(handle, placeholder_args))
            except BaseException as exc:  # noqa: BLE001
                probe_errors.append(exc)

        t = threading.Thread(target=run_probe)
        t.start()
        assert in_probe.wait(timeout=10.0)
        try:
            with pytest.raises(RuntimeError, match="active probe"):
                worker.unregister(handle)
        finally:
            resume_probe.set()
            t.join(timeout=10.0)
            worker._worker = orig_worker

        assert not probe_errors
        assert len(probe_result) == 1
        assert probe_result[0].total_tasks == 4
        worker.unregister(handle)
    finally:
        worker.close()

    assert worker.supports_heap_sizing is False
    with pytest.raises(RuntimeError):
        worker.probe_heap(handle, placeholder_args)
    for bad_or_valid in (0, 512, 4 * 1024 * 1024):
        with pytest.raises(RuntimeError):
            worker.set_heap_capacity(bad_or_valid)


@pytest.mark.parametrize("level", [2, 3])
def test_probe_chip_args_strided_offset_view_and_large_backing_slice(level, hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    mutate_callable = hbg_chain_callables[("a5sim", "host_build_graph_mutate")]
    spec = WorkerSpec(2, device_id=0) if level == 2 else WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    kwargs = {"platform": "a5sim", "runtime": "host_build_graph"}
    if level == 3:
        kwargs["transport"] = "mailbox"
    # Backing buffers exceed _PROBE_INLINE_MAX_BYTES (16 MiB), while each active view
    # is only a few elements at a non-zero offset (and non-unit stride for INOUT).
    backing_elems = 5 * 1024 * 1024  # 20 MiB > 16 MiB
    backing_bytes = backing_elems * 4
    inout_offset_elems = 1000
    out_offset_elems = 2000

    with Worker(spec, **kwargs) as worker:
        worker.init()
        handle = worker.register(mutate_callable)

        big_inout = (ctypes.c_int32 * backing_elems)()
        big_inout[0] = 99999  # Must NOT be read; view starts at inout_offset_elems.
        big_inout[inout_offset_elems] = 5
        big_out = (ctypes.c_int32 * backing_elems)()
        big_out[out_offset_elems] = 321

        # Build a strided ChipTensor via TaskArgs materialization, then point its backing
        # at the 20 MiB caller array with a non-zero start_offset to exercise active-view slicing.
        template_buf = worker.create_buffer(16)
        try:
            host_targs = TaskArgs()
            host_targs.add_tensor(
                template_buf.tensor((2,), DataType.INT32, strides=(3,)),
                transfer=TensorTransfer.NONE,
            )
            reg = ImportRegistry(ImportContext(deployment=DEVICE_AICPU))
            try:
                mat = _materialize_chip_task_args(host_targs, reg)
                chip_args = ChipStorageTaskArgs()
                chip_args.add_tensor(mat.tensor(0), TensorArgType.INOUT, transfer=TensorTransfer.NONE)
                chip_args.add_tensor(
                    ChipTensor.make(0, (1,), DataType.INT32, address_space=AddressSpace.HOST),
                    TensorArgType.OUTPUT,
                    transfer=TensorTransfer.NONE,
                )
                chip_args.add_tensor(
                    ChipTensor.make(0, (4096,), DataType.FLOAT32, address_space=AddressSpace.DEVICE),
                    TensorArgType.OUTPUT,
                    transfer=TensorTransfer.NONE,
                )
            finally:
                reg.close()
        finally:
            worker.release_buffer(template_buf)

        chip_args._set_tensor_view_backing(0, ctypes.addressof(big_inout), backing_bytes, inout_offset_elems)
        chip_args._set_tensor_view_backing(1, ctypes.addressof(big_out), backing_bytes, out_offset_elems)
        assert chip_args.tensor(0)._buffer_size == backing_bytes
        assert chip_args.tensor(0).start_offset == inout_offset_elems
        assert chip_args.tensor(0).strides == (3,)
        assert chip_args.tensor(1)._buffer_size == backing_bytes
        assert chip_args.tensor(1).start_offset == out_offset_elems

        rep = worker.probe_heap(handle, chip_args)
        assert rep.total_tasks == 7  # initial=5 at offset 1000 + 2 inside probe scratch
        assert big_inout[0] == 99999
        assert big_inout[inout_offset_elems] == 5
        assert big_out[out_offset_elems] == 321

        # Empty (shape=(0,)) HOST/NONE tensor in ChipStorageTaskArgs must serialize/unpack cleanly across L2 and L3.
        zero_handle = worker.register(hbg_chain_callables[("a5sim", "host_build_graph_one_in")])
        empty_host_backing = (ctypes.c_int32 * 1)(42)
        empty_chip_args = ChipStorageTaskArgs()
        empty_chip_args.add_tensor(
            ChipTensor.make(
                ctypes.addressof(empty_host_backing), (0,), DataType.INT32, address_space=AddressSpace.HOST
            ),
            transfer=TensorTransfer.NONE,
        )
        empty_rep = worker.probe_heap(zero_handle, empty_chip_args)
        assert empty_rep.total_tasks == 0
        assert empty_rep.committed_heap_bytes == 0


def test_direct_tmr_chip_worker_rejects_probe_and_sizing_before_arg_validation(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "tensormap_and_ringbuffer")
    bins = RuntimeBuilder(platform="a5sim").get_binaries("tensormap_and_ringbuffer")
    tmr_callable = hbg_chain_callables[("a5sim", "tensormap_and_ringbuffer")]
    cw = ChipWorker()
    cw.init(0, bins)
    try:
        handle = cw.register_callable(tmr_callable)
        host_buf = create_host_shared_buffer(16, owner_instance_id=mint_owner_instance_id(), buffer_id=1)
        try:
            map_args = TaskArgs()
            map_args.add_tensor(host_buf.tensor((4,), DataType.INT32), transfer=TensorTransfer.MAP)
            with pytest.raises(NotImplementedError):
                cw.probe_heap(handle, map_args)
        finally:
            host_buf.close()
        with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="tensormap_and_ringbuffer") as tmr_w:
            tmr_w.init()
            dev_buf = tmr_w.device_memory().malloc(16)
            try:
                dev_args = TaskArgs()
                dev_args.add_tensor(dev_buf.tensor((4,), DataType.INT32), transfer=TensorTransfer.NONE)
                with pytest.raises(NotImplementedError):
                    cw.probe_heap(handle, dev_args)
            finally:
                tmr_w.device_memory().free(dev_buf)
        for bad_or_valid in (0, 512, 4 * 1024 * 1024):
            with pytest.raises(NotImplementedError):
                cw.set_heap_capacity(bad_or_valid)
    finally:
        cw.finalize()


@pytest.mark.parametrize("level", [2, 3])
def test_probe_accepts_h2d_task_args_and_zero_arg_none(level, hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    zero_arg_callable = hbg_chain_callables[("a5sim", "host_build_graph_zero_arg")]
    spec = WorkerSpec(2, device_id=0) if level == 2 else WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    kwargs = {"platform": "a5sim", "runtime": "host_build_graph"}
    if level == 3:
        kwargs["transport"] = "mailbox"
    elems = 4096

    with Worker(spec, **kwargs) as worker:
        worker.init()
        chain_handle = worker.register(chain_callable)
        zero_handle = worker.register(zero_arg_callable)

        # 1. args=None on a 0-arg callable succeeds without committing the heap.
        zero_rep = worker.probe_heap(zero_handle, None)
        assert zero_rep.total_tasks == 0
        assert zero_rep.raw_heap_bytes == 0
        assert zero_rep.planned_heap_bytes == 0
        assert zero_rep.required_heap_bytes == 1024
        assert zero_rep.committed_heap_bytes == 0

        # 2. TaskArgs with TensorTransfer.H2D succeeds without staging device copies.
        meta_buf = worker.create_buffer(4)
        h2d_buf = worker.create_buffer(elems * 4)
        try:
            with meta_buf.host_view() as mv:
                ctypes.c_int32.from_buffer(mv).value = 5
            targs = TaskArgs()
            targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            targs.add_tensor(
                h2d_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.H2D
            )
            rep = worker.probe_heap(chain_handle, targs)
            assert rep.total_tasks == 5
            assert rep.required_heap_bytes > 0
            assert rep.committed_heap_bytes == 0
        finally:
            worker.release_buffer(h2d_buf)
            worker.release_buffer(meta_buf)


def test_unpack_probe_chip_args_rejects_malformed_inline_entries():
    from simpler.worker import _PROBE_INLINE_ENTRY, _PROBE_INLINE_FLAG_ZERO_FILL, _unpack_probe_chip_args

    args = ChipStorageTaskArgs()
    args.add_tensor(
        ChipTensor.make(0, (1,), DataType.INT32, address_space=AddressSpace.HOST), transfer=TensorTransfer.NONE
    )
    args.add_tensor(
        ChipTensor.make(0, (4,), DataType.FLOAT32, address_space=AddressSpace.DEVICE), transfer=TensorTransfer.NONE
    )
    body = args._to_bytes()

    # Duplicate HOST/NONE index rejected.
    dup_inline = _PROBE_INLINE_ENTRY.pack(0, 4, _PROBE_INLINE_FLAG_ZERO_FILL) * 2
    with pytest.raises(ValueError, match="duplicate"):
        _unpack_probe_chip_args(body, dup_inline)

    # Targeting a DEVICE tensor rejected.
    dev_inline = _PROBE_INLINE_ENTRY.pack(1, 16, _PROBE_INLINE_FLAG_ZERO_FILL)
    with pytest.raises(ValueError, match="not HOST/NONE"):
        _unpack_probe_chip_args(body, dev_inline)

    # Mismatched byte size rejected.
    bad_size_inline = _PROBE_INLINE_ENTRY.pack(0, 8, _PROBE_INLINE_FLAG_ZERO_FILL)
    with pytest.raises(ValueError, match="size mismatch"):
        _unpack_probe_chip_args(body, bad_size_inline)

    # Inline entry targeting an empty HOST/NONE tensor (even with non-zero backing size) rejected.
    empty_args = ChipStorageTaskArgs()
    empty_args.add_tensor(
        ChipTensor.make(0, (0,), DataType.INT32, address_space=AddressSpace.HOST), transfer=TensorTransfer.NONE
    )
    empty_args._set_tensor_view_backing(0, 0, 16, 0)
    empty_inline = _PROBE_INLINE_ENTRY.pack(0, 16, _PROBE_INLINE_FLAG_ZERO_FILL)
    with pytest.raises(ValueError, match="empty HOST/NONE"):
        _unpack_probe_chip_args(empty_args._to_bytes(), empty_inline)


def test_chip_storage_task_args_from_bytes_rejects_malformed_tensors():
    import struct

    base = ChipStorageTaskArgs()
    base.add_tensor(
        ChipTensor.make(0, (7,), DataType.FLOAT32, address_space=AddressSpace.DEVICE), transfer=TensorTransfer.NONE
    )
    raw = bytearray(base._to_bytes())
    # ChipStorageTaskArgs._to_bytes header is <ii (tc, sc) followed by raw ChipTensor bytes.
    # Verify round-trip succeeds on valid bytes first.
    rt = ChipStorageTaskArgs._from_bytes(bytes(raw))
    assert rt.tensor_count() == 1

    # Use shape (7,) vs (7, 9) so ndims (1 -> 2) is the unique uint32 field with (v1=1, v2=2)
    # across the entire ChipTensor layout (shapes=[7,0]/[7,9], strides=[1,0]/[9,1], size=28/252).
    base2 = ChipStorageTaskArgs()
    base2.add_tensor(
        ChipTensor.make(0, (7, 9), DataType.INT32, address_space=AddressSpace.HOST),
        TensorArgType.OUTPUT,
        transfer=TensorTransfer.H2D,
    )
    raw2 = bytearray(base2._to_bytes())
    assert len(raw) == len(raw2)

    t1 = raw[8:]
    t2 = raw2[8:]
    ndims_matches = [
        off
        for off in range(0, len(t1) - 3, 4)
        if struct.unpack_from("<I", t1, off)[0] == 1 and struct.unpack_from("<I", t2, off)[0] == 2
    ]
    assert len(ndims_matches) == 1
    ndims_off = ndims_matches[0]

    for bad_ndims in (0, 99):
        bad = bytearray(raw)
        struct.pack_into("<I", bad, 8 + ndims_off, bad_ndims)
        with pytest.raises(ValueError, match="ndims"):
            ChipStorageTaskArgs._from_bytes(bytes(bad))

    # Locate single-byte enum fields (dtype, address_space, transfer, tag) where t1 and t2 differ after ndims_off.
    byte_diffs = [off for off in range(ndims_off + 4, len(t1)) if t1[off] != t2[off]]
    assert len(byte_diffs) >= 4
    for off in byte_diffs:
        bad = bytearray(raw)
        bad[8 + off] = 0xFE
        with pytest.raises(ValueError):
            ChipStorageTaskArgs._from_bytes(bytes(bad))


def test_unpack_probe_chip_args_rejects_unzeroed_addr_and_missing_inline():
    from simpler.worker import _unpack_probe_chip_args

    # 1. Non-zero HOST/NONE pointer in body_bytes must be rejected before patching.
    args_nz = ChipStorageTaskArgs()
    args_nz.add_tensor(
        ChipTensor.make(0x12345678, (1,), DataType.INT32, address_space=AddressSpace.HOST),
        transfer=TensorTransfer.NONE,
    )
    with pytest.raises(ValueError, match="addr=0"):
        _unpack_probe_chip_args(args_nz._to_bytes(), b"")

    # 2. Non-empty HOST/NONE tensor with addr=0 but omitted inline payload must be rejected.
    args_missing = ChipStorageTaskArgs()
    args_missing.add_tensor(
        ChipTensor.make(0, (1,), DataType.INT32, address_space=AddressSpace.HOST),
        transfer=TensorTransfer.NONE,
    )
    with pytest.raises(ValueError, match="missing inline"):
        _unpack_probe_chip_args(args_missing._to_bytes(), b"")


def test_l2_borrowed_context_checks_context_and_rejects_h2d_probe(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    elems = 1024

    with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(chain_callable)

        # Simulate a borrowed execution environment on L2 and a context-checking device buffer source.
        checks: list[str] = []

        class _FakeSource:
            def _check_context(self) -> None:
                checks.append("checked")

        orig_source = worker._device_buffer_source
        orig_cw = worker._chip_worker

        class _BorrowedChipWorkerProxy:
            _execution_environment = (0, 0, 0, 0, True)

            def __getattr__(self, name):
                return getattr(orig_cw, name)

        worker._device_buffer_source = _FakeSource()  # type: ignore[assignment]
        worker._chip_worker = _BorrowedChipWorkerProxy()  # type: ignore[assignment]
        try:
            worker.set_heap_capacity(4 * 1024 * 1024)
            assert checks == ["checked"]

            # Borrowed L2 must reject HOST/H2D for both TaskArgs and ChipStorageTaskArgs.
            meta_buf = worker.create_buffer(4)
            h2d_buf = worker.create_buffer(elems * 4)
            try:
                with meta_buf.host_view() as mv:
                    ctypes.c_int32.from_buffer(mv).value = 2
                targs = TaskArgs()
                targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
                targs.add_tensor(
                    h2d_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.H2D
                )
                with pytest.raises(ValueError, match="borrowed submission does not copy HOST tensors"):
                    worker.probe_heap(handle, targs)
                assert len(checks) == 2

                raw_meta = (ctypes.c_int32 * 1)(2)
                raw_h2d = (ctypes.c_float * elems)()
                cargs = ChipStorageTaskArgs()
                cargs.add_tensor(
                    ChipTensor.make(ctypes.addressof(raw_meta), (1,), DataType.INT32, address_space=AddressSpace.HOST),
                    transfer=TensorTransfer.NONE,
                )
                cargs.add_tensor(
                    ChipTensor.make(
                        ctypes.addressof(raw_h2d), (elems,), DataType.FLOAT32, address_space=AddressSpace.HOST
                    ),
                    TensorArgType.OUTPUT,
                    transfer=TensorTransfer.H2D,
                )
                with pytest.raises(ValueError, match="borrowed submission does not copy HOST tensors"):
                    worker.probe_heap(handle, cargs)
                assert len(checks) == 3
            finally:
                worker.release_buffer(h2d_buf)
                worker.release_buffer(meta_buf)
        finally:
            worker._chip_worker = orig_cw
            worker._device_buffer_source = orig_source  # type: ignore[assignment]


def test_l2_concurrent_submit_serializes_with_probe_and_set_heap_capacity(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    elems = 1024

    with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(chain_callable)
        placeholder_args, _keep = _make_placeholder_chip_args(steps=3, elems=elems)
        meta_buf = worker.create_buffer(4)
        dev_buf = worker.device_memory().malloc(elems * 4)
        try:
            with meta_buf.host_view() as mv:
                ctypes.c_int32.from_buffer(mv).value = 3
            targs = TaskArgs()
            targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            targs.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )

            # Hold _submit_mu exclusively (as probe_heap / set_heap_capacity do) and verify
            # L2 submit() reaches _submit_mu.shared() and cannot acquire it until exclusive() exits.
            import contextlib

            shared_requested = threading.Event()
            shared_acquired = threading.Event()
            submit_done = threading.Event()
            handles: list[object] = []
            errors: list[BaseException] = []
            orig_shared = worker._submit_mu.shared

            @contextlib.contextmanager
            def _observed_shared():
                shared_requested.set()
                with orig_shared():
                    shared_acquired.set()
                    yield

            def do_submit():
                try:
                    handles.append(worker.submit(handle, targs))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    submit_done.set()

            worker._submit_mu.shared = _observed_shared  # type: ignore[method-assign]
            try:
                with worker._submit_mu.exclusive():
                    t = threading.Thread(target=do_submit)
                    t.start()
                    assert shared_requested.wait(timeout=5.0)
                    assert not shared_acquired.is_set()
                    assert not submit_done.is_set()
                    # While exclusive control holds _submit_mu, no L2 run could slip in.
                    assert not worker._chip_run_touched_identities
                    slot_id = worker._resolve_handle(handle).slot_id
                    assert worker._chip_worker.probe_heap(slot_id, placeholder_args).committed_heap_bytes == 0
                t.join(timeout=10.0)
            finally:
                worker._submit_mu.shared = orig_shared  # type: ignore[method-assign]
            assert shared_acquired.is_set()
            assert not errors
            assert len(handles) == 1
            handles[0].wait()  # type: ignore[attr-defined]
        finally:
            worker.device_memory().free(dev_buf)
            worker.release_buffer(meta_buf)


def test_l2_prepare_submission_serializes_with_probe_and_set_heap_capacity(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    elems = 1024

    worker = Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph")
    try:
        assert worker.supports_heap_sizing is False
        worker.init()
        assert worker.supports_heap_sizing is True
        handle = worker.register(chain_callable)
        placeholder_args, _keep = _make_placeholder_chip_args(steps=3, elems=elems)
        meta_buf = worker.create_buffer(4)
        dev_buf = worker.device_memory().malloc(elems * 4)
        try:
            with meta_buf.host_view() as mv:
                ctypes.c_int32.from_buffer(mv).value = 3
            targs = TaskArgs()
            targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            targs.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )

            # 1. While _submit_mu.exclusive() is held (by probe_heap / set_heap_capacity),
            #    prepare_submission() must block at _submit_mu.shared() rather than inserting into _chip_runs.
            import contextlib

            shared_requested = threading.Event()
            shared_acquired = threading.Event()
            prep_done = threading.Event()
            prepared: list[object] = []
            errors: list[BaseException] = []
            orig_shared = worker._submit_mu.shared

            @contextlib.contextmanager
            def _observed_shared():
                shared_requested.set()
                with orig_shared():
                    shared_acquired.set()
                    yield

            def do_prepare():
                try:
                    prepared.append(worker.prepare_submission(handle, targs, caller_stream=123))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    prep_done.set()

            worker._submit_mu.shared = _observed_shared  # type: ignore[method-assign]
            try:
                with worker._submit_mu.exclusive():
                    t = threading.Thread(target=do_prepare)
                    t.start()
                    assert shared_requested.wait(timeout=5.0)
                    assert not shared_acquired.is_set()
                    assert not prep_done.is_set()
                    assert not worker._chip_run_touched_identities
                    assert not worker._chip_runs
                    slot_id = worker._resolve_handle(handle).slot_id
                    assert worker._chip_worker.probe_heap(slot_id, placeholder_args).committed_heap_bytes == 0
                t.join(timeout=10.0)
            finally:
                worker._submit_mu.shared = orig_shared  # type: ignore[method-assign]
            assert shared_acquired.is_set()
            assert not errors
            assert len(prepared) == 1
            sub = prepared[0]
            try:
                # 2. While the PreparedSubmission is outstanding, both probe_heap and set_heap_capacity refuse.
                with pytest.raises(RuntimeError, match="in flight"):
                    worker.probe_heap(handle, placeholder_args)
                with pytest.raises(RuntimeError, match="in flight"):
                    worker.set_heap_capacity(4 * 1024 * 1024)
            finally:
                assert sub.cancel()  # type: ignore[attr-defined]

            # 3. Once cancelled and retired, both probe_heap and set_heap_capacity succeed again.
            rep = worker.probe_heap(handle, placeholder_args)
            assert rep.total_tasks == 3
            assert rep.committed_heap_bytes == 0
            worker.set_heap_capacity(rep.required_heap_bytes + 4096)
        finally:
            worker.device_memory().free(dev_buf)
            worker.release_buffer(meta_buf)
    finally:
        worker.close()
    assert worker.supports_heap_sizing is False


def test_l2_submit_releases_submit_mu_before_launch_hook_and_native_backpressure(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    elems = 1024

    with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(chain_callable)
        placeholder_args, _keep = _make_placeholder_chip_args(steps=3, elems=elems)
        meta_buf = worker.create_buffer(4)
        dev_buf = worker.device_memory().malloc(elems * 4)
        unrelated_host_a = worker.create_buffer(16)
        unrelated_dev_a = worker.device_memory().malloc(64)
        unrelated_host_b = worker.create_buffer(16)
        try:
            with meta_buf.host_view() as mv:
                ctypes.c_int32.from_buffer(mv).value = 3
            targs = TaskArgs()
            targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            targs.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )

            # 1. before_l2_launch hook invoking exclusive-lock APIs (release_buffer / free)
            #    must not self-deadlock on _submit_mu.
            hook_ran = False

            def hook(_touched, _ranges):
                nonlocal hook_ran
                worker.release_buffer(unrelated_host_a)
                worker.device_memory().free(unrelated_dev_a)
                hook_ran = True

            with worker._operation_lease("submit"):
                run1 = worker._submit_locked(handle, targs, None, before_l2_launch=hook)
            assert hook_ran
            run1.wait()

            # 2. While _submit_chip_run_direct is blocked (simulating lane backpressure),
            #    unrelated release_buffer succeeds without deadlocking, and probe_heap /
            #    set_heap_capacity fail fast with "in flight" instead of hanging.
            in_native = threading.Event()
            release_native = threading.Event()
            orig_cw = worker._chip_worker

            class _BlockedSubmitChipWorkerProxy:
                def __getattr__(self, name):
                    return getattr(orig_cw, name)

                def _submit_chip_run_direct(self, *s_args, **s_kwargs):
                    in_native.set()
                    assert release_native.wait(timeout=10.0)
                    return orig_cw._submit_chip_run_direct(*s_args, **s_kwargs)

            runs: list[object] = []
            errs: list[BaseException] = []

            def install_proxy(_touched, _ranges):
                # Install after _prepare_l2_args so _submit_chip_run_direct hits the proxy
                # without perturbing native ImportRegistry validation during argument binding.
                worker._chip_worker = _BlockedSubmitChipWorkerProxy()  # type: ignore[assignment]

            def bg_submit():
                try:
                    with worker._operation_lease("submit"):
                        runs.append(worker._submit_locked(handle, targs, None, before_l2_launch=install_proxy))
                except BaseException as exc:  # noqa: BLE001
                    errs.append(exc)

            t = threading.Thread(target=bg_submit)
            t.start()
            assert in_native.wait(timeout=5.0), f"bg_submit failed before _submit_chip_run_direct: {errs!r}"
            try:
                worker.release_buffer(unrelated_host_b)
                with pytest.raises(RuntimeError, match="in flight"):
                    worker.probe_heap(handle, placeholder_args)
                with pytest.raises(RuntimeError, match="in flight"):
                    worker.set_heap_capacity(4 * 1024 * 1024)
            finally:
                release_native.set()
                t.join(timeout=10.0)
                worker._chip_worker = orig_cw

            assert not errs
            assert len(runs) == 1
            runs[0].wait()  # type: ignore[attr-defined]
        finally:
            worker.device_memory().free(dev_buf)
            worker.release_buffer(meta_buf)


def test_l2_probe_cleanup_failure_still_releases_sources_and_unpins_callable(hbg_chain_callables, monkeypatch):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    elems = 1024

    with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(chain_callable)
        meta_buf = worker.create_buffer(4)
        dev_buf = worker.device_memory().malloc(elems * 4)
        try:
            with meta_buf.host_view() as mv:
                ctypes.c_int32.from_buffer(mv).value = 2
            targs = TaskArgs()
            targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            targs.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )

            # 1. Failure in ImportRegistry.close() must still release attached sources and
            #    decrement _active_probe_callable_ids so unregister(handle) succeeds.
            released: list[tuple[object, ...]] = []
            orig_source = worker._device_buffer_source
            orig_attach = worker._attach_source_buffers_locked

            class _RecordingSource:
                def _check_context(self) -> None:
                    return None

                def release(self, sources) -> None:
                    released.append(tuple(sources))

            worker._device_buffer_source = _RecordingSource()  # type: ignore[assignment]
            monkeypatch.setattr(worker, "_attach_source_buffers_locked", lambda _args, api="": ("src-token",))
            orig_close = ImportRegistry.close

            def failing_close(self):
                orig_close(self)
                raise OSError("injected probe registry close failure")

            monkeypatch.setattr(ImportRegistry, "close", failing_close)
            try:
                with pytest.raises(OSError, match="injected probe registry close failure"):
                    worker.probe_heap(handle, targs)
            finally:
                monkeypatch.setattr(ImportRegistry, "close", orig_close)
                monkeypatch.setattr(worker, "_attach_source_buffers_locked", orig_attach)
                worker._device_buffer_source = orig_source  # type: ignore[assignment]

            assert released == [("src-token",)]
            assert not worker._active_probe_callable_ids

            # 2. Failure in _device_buffer_source.release() must also unpin _active_probe_callable_ids.
            class _FailingReleaseSource:
                def _check_context(self) -> None:
                    return None

                def release(self, _sources) -> None:
                    raise RuntimeError("injected source release failure")

            worker._device_buffer_source = _FailingReleaseSource()  # type: ignore[assignment]
            monkeypatch.setattr(worker, "_attach_source_buffers_locked", lambda _args, api="": ("src-token-2",))
            try:
                with pytest.raises(RuntimeError, match="injected source release failure"):
                    worker.probe_heap(handle, targs)
            finally:
                monkeypatch.setattr(worker, "_attach_source_buffers_locked", orig_attach)
                worker._device_buffer_source = orig_source  # type: ignore[assignment]

            assert not worker._active_probe_callable_ids
            worker.unregister(handle)
        finally:
            worker.device_memory().free(dev_buf)
            worker.release_buffer(meta_buf)


def test_l2_local_program_bind_does_not_deadlock_with_waiting_exclusive_control(hbg_chain_callables, monkeypatch):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    elems = 1024

    with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(chain_callable)
        meta_buf = worker.create_buffer(4)
        dev_buf = worker.device_memory().malloc(elems * 4)
        try:
            with meta_buf.host_view() as mv:
                ctypes.c_int32.from_buffer(mv).value = 2
            targs = TaskArgs()
            targs.add_tensor(meta_buf.tensor((1,), DataType.INT32), transfer=TensorTransfer.NONE)
            targs.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32), TensorArgType.OUTPUT, transfer=TensorTransfer.NONE
            )

            # Hold a separate shared lease on a peer thread so an exclusive waiter is deterministically
            # queued on the writer-preferring _SharedExclusiveLock while _LocalProgram.bind() enters
            # _control_reservation() (which acquires _submit_mu.shared() on L2). Because submit() only
            # acquires _submit_mu.shared() around reservation publication, bind() holds no outer shared
            # lease and completes cleanly after the exclusive waiter runs.
            in_bind = threading.Event()
            exclusive_queued = threading.Event()
            release_holder = threading.Event()
            bind_finished = threading.Event()
            peer_errors: list[BaseException] = []
            lock_order: list[str] = []

            class _FakeLocalProgram:
                def bind(self, _local, bound_args, _config):
                    in_bind.set()
                    assert exclusive_queued.wait(timeout=5.0)
                    # Wait until the exclusive waiter is registered in _submit_mu._waiting_exclusive,
                    # then release the unrelated shared holder so exclusive() runs before bind()'s
                    # _control_reservation() acquires _submit_mu.shared().
                    deadline = time.monotonic() + 5.0
                    while worker._submit_mu._waiting_exclusive == 0 and not peer_errors and time.monotonic() < deadline:
                        threading.Event().wait(0.005)
                    assert not peer_errors and worker._submit_mu._waiting_exclusive > 0
                    release_holder.set()
                    with worker._control_reservation("alloc_local"):
                        lock_order.append("bind_shared")
                    bind_finished.set()
                    return bound_args

            holder_ready = threading.Event()

            def shared_holder():
                with worker._submit_mu.shared():
                    holder_ready.set()
                    assert release_holder.wait(timeout=10.0)

            def exclusive_waiter():
                try:
                    assert holder_ready.wait(timeout=5.0)
                    assert in_bind.wait(timeout=5.0)
                    exclusive_queued.set()
                    with worker._submit_mu.exclusive():
                        lock_order.append("exclusive")
                except BaseException as exc:  # noqa: BLE001
                    peer_errors.append(exc)

            with monkeypatch.context() as mp:
                mp.setattr(worker, "_local_program_for", lambda _h: _FakeLocalProgram())
                mp.setattr(worker, "_has_fixed_memory_windows", lambda _slot=0: True)
                mp.setattr(worker, "_require_fixed_memory_live", lambda: None)
                t_holder = threading.Thread(target=shared_holder)
                t_excl = threading.Thread(target=exclusive_waiter)
                t_holder.start()
                t_excl.start()
                try:
                    assert holder_ready.wait(timeout=5.0)
                    run_handle = worker.submit(handle, targs)
                    assert bind_finished.is_set()
                    run_handle.wait()
                finally:
                    release_holder.set()
                    t_holder.join(timeout=10.0)
                    t_excl.join(timeout=10.0)
            assert not peer_errors
            assert lock_order == ["exclusive", "bind_shared"]
        finally:
            worker.device_memory().free(dev_buf)
            worker.release_buffer(meta_buf)


def test_probe_and_sizing_reject_run_finalization_and_nested_control_reservation(hbg_chain_callables):
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    placeholder_args, _keep = _make_placeholder_chip_args(steps=2, elems=1024)

    with Worker(WorkerSpec(2, device_id=0), platform="a5sim", runtime="host_build_graph") as worker:
        worker.init()
        handle = worker.register(chain_callable)

        # 1. Run-finalization guard refuses probe_heap and set_heap_capacity.
        tid = threading.get_ident()
        worker._run_finalization_depth[tid] = worker._run_finalization_depth.get(tid, 0) + 1
        try:
            with pytest.raises(RuntimeError, match="run finalization"):
                worker.probe_heap(handle, placeholder_args)
            with pytest.raises(RuntimeError, match="run finalization"):
                worker.set_heap_capacity(4 * 1024 * 1024)
        finally:
            rem = worker._run_finalization_depth.get(tid, 0) - 1
            if rem > 0:
                worker._run_finalization_depth[tid] = rem
            else:
                worker._run_finalization_depth.pop(tid, None)

        # 2. Nested exclusive _control_reservation on the same thread refuses cleanly instead of deadlocking.
        with worker._control_reservation("outer_control"):
            with pytest.raises(RuntimeError, match="control reservation"):
                worker.probe_heap(handle, placeholder_args)
            with pytest.raises(RuntimeError, match="control reservation"):
                worker.set_heap_capacity(4 * 1024 * 1024)


@pytest.mark.parametrize("level", [2, 3])
def test_probe_accepts_make_tensor_arg_and_rejects_expired_backing(level, hbg_chain_callables):
    import gc

    torch = pytest.importorskip("torch")
    _ensure_sim_binaries("a5sim", "host_build_graph")
    chain_callable = hbg_chain_callables[("a5sim", "host_build_graph")]
    mutate_callable = hbg_chain_callables[("a5sim", "host_build_graph_mutate")]
    elems = 4096
    spec = WorkerSpec(2, device_id=0) if level == 2 else WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    kwargs = {"platform": "a5sim", "runtime": "host_build_graph"}
    if level == 3:
        kwargs["transport"] = "mailbox"

    # Allocate before init() so local L3 mailbox children inherit FORK_COW / FORK_SHM mappings.
    meta_t = torch.tensor([5], dtype=torch.int32)
    h2d_t = torch.zeros((elems,), dtype=torch.float32)
    inout_t = torch.tensor([3], dtype=torch.int32)
    out_t = torch.tensor([111], dtype=torch.int32)
    stale_t = torch.tensor([4], dtype=torch.int32)
    if level == 3:
        h2d_t.share_memory_()
        inout_t.share_memory_()
        out_t.share_memory_()
        stale_t.share_memory_()

    with Worker(spec, **kwargs) as worker:
        worker.init()
        chain_handle = worker.register(chain_callable)
        mutate_handle = worker.register(mutate_callable)

        # 1. make_tensor_arg HOST/NONE metadata + HOST/H2D output succeeds on both L2 and local L3.
        chain_args = TaskArgs()
        chain_args.add_tensor(
            worker.make_tensor_arg(meta_t, (1,), DataType.INT32),
            TensorArgType.INPUT,
            transfer=TensorTransfer.NONE,
        )
        chain_args.add_tensor(
            worker.make_tensor_arg(h2d_t, (elems,), DataType.FLOAT32),
            TensorArgType.OUTPUT,
            transfer=TensorTransfer.H2D,
        )
        rep = worker.probe_heap(chain_handle, chain_args)
        assert rep.total_tasks == 5
        assert rep.required_heap_bytes > 0
        assert rep.committed_heap_bytes == 0

        # 2. Writable HOST/NONE make_tensor_arg buffers (INOUT + OUT) succeed without mutating caller tensors.
        dev_buf = worker.device_memory(worker_id=0).malloc(elems * 4)
        try:
            mut_args = TaskArgs()
            mut_args.add_tensor(
                worker.make_tensor_arg(inout_t, (1,), DataType.INT32),
                TensorArgType.INOUT,
                transfer=TensorTransfer.NONE,
            )
            mut_args.add_tensor(
                worker.make_tensor_arg(out_t, (1,), DataType.INT32),
                TensorArgType.OUTPUT,
                transfer=TensorTransfer.NONE,
            )
            mut_args.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32),
                TensorArgType.OUTPUT,
                transfer=TensorTransfer.NONE,
            )
            mut_rep = worker.probe_heap(mutate_handle, mut_args)
            assert mut_rep.total_tasks == 5  # initial=3 + 2 inside probe scratch
            assert int(inout_t[0].item()) == 3
            assert int(out_t[0].item()) == 111

            # 3. Once a make_tensor_arg backing tensor is garbage-collected, probe_heap must reject it.
            stale_args = TaskArgs()
            stale_args.add_tensor(
                worker.make_tensor_arg(stale_t, (1,), DataType.INT32),
                TensorArgType.INPUT,
                transfer=TensorTransfer.NONE,
            )
            stale_args.add_tensor(
                dev_buf.tensor((elems,), DataType.FLOAT32),
                TensorArgType.OUTPUT,
                transfer=TensorTransfer.NONE,
            )
            del stale_t
            gc.collect()
            with pytest.raises(ValueError, match="released or changed Host buffer"):
                worker.probe_heap(chain_handle, stale_args)
        finally:
            worker.device_memory(worker_id=0).free(dev_buf)


def test_chip_worker_heap_control_preserves_quiesced_and_forked_errors(hbg_chain_callables):
    import subprocess
    import sys

    _ensure_sim_binaries("a5sim", "host_build_graph")
    bins = RuntimeBuilder(platform="a5sim").get_binaries("host_build_graph")
    callable_obj = hbg_chain_callables[("a5sim", "host_build_graph")]

    # 1. After _quiesce_host_uses(), initialized remains True while native_runs_closing_ is True:
    #    probe_heap and set_heap_capacity must raise RuntimeError (not NotImplementedError).
    cw = ChipWorker()
    cw.init(0, bins)
    try:
        handle = cw.register_callable(callable_obj)
        placeholder_args, _keep = _make_placeholder_chip_args(steps=2, elems=1024)
        assert cw.supports_heap_sizing is True
        cw._impl._quiesce_host_uses()
        assert cw.initialized is True
        assert cw.supports_heap_sizing is False
        for fn in (lambda: cw.probe_heap(handle, placeholder_args), lambda: cw.set_heap_capacity(4 * 1024 * 1024)):
            try:
                fn()
            except NotImplementedError as exc:
                pytest.fail(f"quiesced ChipWorker misclassified as NotImplementedError: {exc}")
            except RuntimeError as exc:
                assert "closing or detached" in str(exc)
            else:
                pytest.fail("expected RuntimeError on quiesced ChipWorker")
    finally:
        cw.finalize()

    # 2. In a forked child process, ChipWorker.probe_heap and set_heap_capacity must raise
    #    ExecutionContextRefused (not NotImplementedError). Run in an isolated single-threaded
    #    subprocess so os.fork() is always safe under pytest.
    script = (
        "import os, sys\n"
        "from simpler.task_interface import ChipWorker, ExecutionContextRefused\n"
        "from simpler_setup.runtime_builder import RuntimeBuilder\n"
        "bins = RuntimeBuilder(platform='a5sim').get_binaries('host_build_graph')\n"
        "cw = ChipWorker()\n"
        "cw.init(0, bins)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    try:\n"
        "        assert cw.initialized is True\n"
        "        assert cw.supports_heap_sizing is False\n"
        "        for fn in (lambda: cw.probe_heap(0), lambda: cw.set_heap_capacity(4 * 1024 * 1024)):\n"
        "            try:\n"
        "                fn()\n"
        "            except ExecutionContextRefused:\n"
        "                pass\n"
        "            else:\n"
        "                os._exit(2)\n"
        "        os._exit(0)\n"
        "    except BaseException as exc:\n"
        "        sys.stderr.write(f'child failed: {exc!r}\\n')\n"
        "        os._exit(3)\n"
        "_, status = os.waitpid(pid, 0)\n"
        "cw.finalize()\n"
        "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f'child status={status}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, f"fork probe check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
