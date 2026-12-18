# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed SRAM ownership, protected runtime windows and cross-Core access."""

import json
from pathlib import Path

import pytest
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.scene_test import _bound_host_logs
from tests.st.wse.host_build_graph.counter import test_counter as counter
from tests.st.wse.host_build_graph.fixed_sram_layout import copy_from, copy_to, layout_view, release_view
from tests.st.wse.host_build_graph.scene_helpers import (
    DEFAULT_CORES,
    DEFAULT_PES_PER_CORE,
    DEFAULT_TOTAL_PES,
    build_callable,
)
from tests.st.wse.host_build_graph.test_fixed_sram import fixed_layout

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph"), pytest.mark.device_count(1)]


@pytest.mark.manual(["wsesim"])
def test_fixed_sram_bounds_and_backing_lifetime(st_platform):
    capacities, sizes, global_bytes = fixed_layout()
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    worker.init()
    try:
        memory = worker.device_memory()
        local = memory.get_base_addr(coreid=2)
        assert memory.get_base_addr(memory="local", coreid=2).base == local.base
        assert memory.get_base_addr(coreid=3).base == local.base + capacities[2]
        global_mem = memory.get_base_addr(memory="global")
        assert global_mem.nbytes == global_bytes
        windows = (local, memory.get_base_addr(coreid=6), global_mem)
        for value, window in enumerate(windows, 1):
            worker.copy_to(window + 128, bytearray([value]))
        for value, window in enumerate(windows, 1):
            out = bytearray(1)
            worker.copy_from(out, window + 128)
            assert out == bytes([value])
        value = torch.tensor([123], dtype=torch.uint8)
        out = torch.zeros_like(value)
        for window in windows:
            assert (window + 128).identity == window.identity
            worker.copy_to(window + (window.nbytes - 1), value)
            worker.copy_from(out, window + (window.nbytes - 1))
            assert out.item() == 123
            with pytest.raises(ValueError):
                worker.copy_to(window + (window.nbytes - 1), bytearray(2))
            with pytest.raises(ValueError):
                worker.copy_from(bytearray(2), window + (window.nbytes - 1))
        # The native path must also reject accesses extending into the Core's reserved SRAM.
        last_byte = local.base + sizes[2] - 1
        host_pair = torch.zeros(2, dtype=torch.uint8)
        with pytest.raises(RuntimeError):
            worker._chip_worker.copy_to(last_byte, host_pair.data_ptr(), 2)
        with pytest.raises(RuntimeError):
            worker._chip_worker.copy_from(host_pair.data_ptr(), last_byte, 2)
        with pytest.raises(ValueError):
            memory.get_base_addr(memory="local")
        with pytest.raises(ValueError):
            memory.get_base_addr(memory="global", coreid=0)
        with pytest.raises(ValueError):
            memory.get_base_addr(memory="unknown")
        with pytest.raises((ValueError, IndexError)):
            memory.get_base_addr(coreid=len(capacities))
    finally:
        worker.close()
    with pytest.raises((ValueError, RuntimeError)):
        worker.copy_from(out, local)


@pytest.mark.manual(["wsesim"])
def test_sram_counter_replay_and_residency(tmp_path, st_platform):
    counter.test_counter_graph_rebind_and_reuse(tmp_path, st_platform, True)
    records = list(tmp_path.rglob("wse_sram.json"))
    assert len(records) == 4
    for path in records:
        record = json.loads(path.read_text())
        assert record["configuration"][:2] == [DEFAULT_CORES, DEFAULT_PES_PER_CORE]
        names = {s["name"] for s in record["sections"]}
        assert names == {
            "local_task",
            "region_map",
            "tensors",
            "scalars",
            "dependencies",
            "core_control",
            "dma_descriptors",
            "block_queue",
            "pe_calendar",
            "allocations",
        }
        for owner, core in enumerate(record["cores"]):
            sections = sorted((v for v in record["sections"] if v["owner"] == owner), key=lambda v: v["address"])
            end = core["runtime_base"]
            for section in sections:
                assert section["address"] >= end
                end = section["address"] + section["bytes"]
                assert end <= core["runtime_base"] + core["reserve"]
            assert sum(v["bytes"] for v in sections) <= core["runtime_used"] <= core["reserve"]
            assert core["runtime_base"] <= core["control_address"] < core["runtime_base"] + core["reserve"]


def build_memory_probe(platform):
    signature = [D.INOUT] * 3 + [D.IN]
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        signature,
        [("probe.cpp", signature)],
    )


def memory_args(worker, blocks, owner, stride=1, *, native=True, skew=False):
    args = TaskArgs()
    buffers = []
    tensors = []
    for index, size in enumerate((blocks * stride + 2, blocks * stride + 2, blocks * 8)):
        host = torch.full((size,), 999, dtype=torch.uint64)
        buffer = layout_view(worker, host.nbytes, core=owner if index == 0 else 0)
        copy_to(worker, buffer, host)
        args.add_tensor(
            buffer.tensor(
                shapes=(blocks,) if index < 2 else (size,),
                dtype=DataType.UINT64,
                strides=(stride,) if index < 2 else (1,),
                byte_offset=8 if index < 2 else 0,
            ),
            TensorArgType.INOUT,
        )
        buffers.append(buffer)
        tensors.append(host)
    args.add_scalar(int(native) | (int(skew) << 1))
    return args, buffers, tensors


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize("blocks", [5, DEFAULT_CORES, DEFAULT_TOTAL_PES, DEFAULT_TOTAL_PES + 3])
def test_sram_remote_owner_and_cross_kernel(tmp_path, st_platform, blocks):
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    worker.init()
    try:
        handle = worker.register(build_memory_probe(st_platform))
        owner = DEFAULT_CORES - 1
        stride = 2 if blocks == DEFAULT_TOTAL_PES else 1
        args, windows, tensors = memory_args(worker, blocks, owner, stride)
        worker.run(handle, args, counter.config_for(tmp_path))
        for window, tensor in zip(windows, tensors, strict=True):
            copy_from(worker, tensor, window)
        for index in range(2):
            expected = [999] * (blocks * stride + 2)
            for block in range(blocks):
                expected[1 + block * stride] = 100 + index + block
            assert tensors[index].tolist() == expected
        rows = tensors[2].reshape(blocks, 2, 4).tolist()
        assert rows == [[[owner, 0, block % DEFAULT_CORES, 0]] * 2 for block in range(blocks)]
        for window in windows:
            release_view(worker, window)
        worker.unregister(handle)
    finally:
        worker.close()


@pytest.mark.manual(["wsesim"])
def test_sram_runtime_capacity_rejects_before_go_and_recovers(tmp_path, st_platform):
    worker = Worker(
        WorkerSpec(2, device_id=0),
        platform=st_platform,
        runtime="host_build_graph",
    )
    worker.init()
    try:
        handle = worker.register(build_memory_probe(st_platform))
        args, windows, _ = memory_args(worker, 4096, 1, native=False, skew=True)
        rejected = tmp_path / "rejected"
        with pytest.raises(RuntimeError):
            worker.run(handle, args, counter.config_for(rejected))
        report = rejected / "wse_prepare_error.txt"
        assert report.is_file(), "\n".join(log.read_text() for log in _bound_host_logs())
        error = report.read_text()
        assert "WSE Runtime SRAM capacity exhausted" in error and "core=1 " in error
        assert "section=" in error and "required=" in error and "available=" in error and "reserve=" in error
        assert not (rejected / "wse_events.jsonl").exists()
        for window in windows:
            release_view(worker, window)
        args, windows, tensors = memory_args(worker, 1, 1)
        worker.run(handle, args, counter.config_for(tmp_path / "valid"))
        copy_from(worker, tensors[1], windows[1])
        assert tensors[1].tolist() == [999, 101, 999]
        for window in windows:
            release_view(worker, window)
    finally:
        worker.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_direct_l2_rejects_fixed_window_allocation_aliases(tmp_path, st_platform, st_device_ids, reverse):
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    signature = [D.INOUT, D.INOUT]
    compiled = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "alias_outputs_orch.cpp",
        signature,
        [("alias_outputs.cpp", signature)],
    )
    entry = worker.register(compiled)
    try:
        worker.init()
        memory = worker.device_memory()
        allocation = memory.alloc_local([2], shape=(128,), dtype=DataType.UINT32)
        raw = memory.get_base_addr(coreid=2)
        assert allocation[0].base == raw.base
        endpoints = [allocation[0], raw]
        if reverse:
            endpoints.reverse()
        arguments = TaskArgs()
        for address in endpoints:
            arguments.add_tensor(address.tensor(shapes=(128,), dtype=DataType.UINT32), TensorArgType.INOUT)
        config = CallConfig()
        config.enable_chip_swimlane = 1
        config.output_prefix = str(tmp_path / "rejected")
        with pytest.raises(ValueError, match="overlapping bytes"):
            worker.run(entry, arguments, config)
        assert not list(tmp_path.rglob("wse_events.jsonl"))
        valid = TaskArgs()
        for address in (raw, raw + 4096):
            valid.add_tensor(address.tensor(shapes=(128,), dtype=DataType.UINT32), TensorArgType.INOUT)
        worker.run(entry, valid)
        observed = bytearray(512)
        worker.copy_from(observed, raw)
        assert observed == (17).to_bytes(4, "little") * 128
        memory.free_local(allocation)
    finally:
        worker.close()
