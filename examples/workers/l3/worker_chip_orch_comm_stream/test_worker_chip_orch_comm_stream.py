#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Closed-loop L3-L2 in-flight orchestration communication stream demo.

This file is both a runnable example and a pytest scene-test entry.
"""

from __future__ import annotations

import ctypes
import os
import struct

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs
from simpler.worker import Worker
from simpler.worker_chip_orch_comm import NotifyOp, WaitCmp

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

_RUNTIME = "tensormap_and_ringbuffer"
_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH_SRC = os.path.join(_HERE, "kernels", "orchestration", "worker_chip_orch_comm_orch.cpp")
_AIV_SRC = os.path.join(_HERE, "kernels", "aiv", "kernel_worker_chip_transform.cpp")
_HEADER = struct.Struct("<QII")
_HEADER_BYTES = 64
_NUMEL = 128 * 128
_NBYTES = _NUMEL * 4
_INPUT_OFFSET = _HEADER_BYTES
_OUTPUT_OFFSET = _INPUT_OFFSET + _NBYTES
_PAYLOAD_BYTES = _OUTPUT_OFFSET + _NBYTES
_DATA_READY_COUNTER = 0
_COMPLETION_COUNTER = 64
_COUNTER_BYTES = 128
_ROUNDS = 3
_SCALAR = ctypes.c_float(7.0)


def _build_chip_callable(platform: str) -> ChipCallable:
    kc = KernelCompiler(platform=platform)
    pto_isa_root = ensure_pto_isa_root()
    inc_dirs = kc.get_orchestration_include_dirs(_RUNTIME)
    extra_common = [str(kc.project_root / "src" / "common")]

    aiv = kc.compile_incore(
        _AIV_SRC,
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=inc_dirs,
    )
    if not platform.endswith("sim"):
        aiv = extract_text_section(aiv)

    orch = kc.compile_orchestration(
        runtime_name=_RUNTIME,
        source_path=_ORCH_SRC,
        extra_include_dirs=extra_common,
    )
    return ChipCallable.build(
        signature=[],
        func_name="worker_chip_orch_comm_orchestration",
        binary=orch,
        children=[(0, CoreCallable.build(signature=[D.IN, D.OUT], binary=aiv))],
    )


def _float_view(handle):
    return (ctypes.c_float * _NUMEL).from_address(int(handle.base))


def _byte_view(handle):
    return (ctypes.c_uint8 * int(handle.nbytes)).from_address(int(handle.base))


def _write_header(header_tensor, seq: int, opcode: int) -> None:
    buf = _byte_view(header_tensor)
    for i in range(_HEADER_BYTES):
        buf[i] = 0
    _HEADER.pack_into(buf, 0, seq, opcode, 0)


def _fill_input(input_tensor, round_idx: int) -> list[float]:
    values = _float_view(input_tensor)
    expected = []
    for i in range(_NUMEL):
        value = float(round_idx * 1000 + (i % 251)) / 16.0
        values[i] = value
        expected.append(value + float(_SCALAR.value))
    return expected


def _assert_output_matches(output_tensor, expected: list[float]) -> None:
    values = _float_view(output_tensor)
    for i, want in enumerate(expected):
        got = float(values[i])
        assert abs(got - want) <= 1e-5, f"output[{i}] expected {want}, got {got}"


def _stream_task_args(region, first_seq: int, *, input_offset: int = _INPUT_OFFSET) -> TaskArgs:
    """Bind a stream session to its input window and initial sequence."""
    task_args = TaskArgs()
    for scalar in region.descriptor_scalars():
        task_args.add_scalar(int(scalar))
    task_args.add_scalar(input_offset)
    task_args.add_scalar(_OUTPUT_OFFSET)
    task_args.add_scalar(_NUMEL)
    task_args.add_scalar(DataType.FLOAT32.value)
    task_args.add_scalar(_NBYTES)
    task_args.add_scalar(_SCALAR)
    task_args.add_scalar(_DATA_READY_COUNTER)
    task_args.add_scalar(_COMPLETION_COUNTER)
    task_args.add_scalar(first_seq)
    return task_args


def _exchange(orch_handle, handle, region, cfg, first_seq: int, *, worker_id: int = 0) -> None:
    data_ready = region.counter(_DATA_READY_COUNTER)
    completion = region.counter(_COMPLETION_COUNTER)
    header = orch_handle.alloc([_HEADER_BYTES], DataType.UINT8)
    host_input = orch_handle.alloc([_NUMEL], DataType.FLOAT32)
    host_output = orch_handle.alloc([_NUMEL], DataType.FLOAT32)

    task_args = _stream_task_args(region, first_seq)
    orch_handle.submit_next_level(handle, task_args, cfg, worker=worker_id)

    for seq in range(first_seq, first_seq + _ROUNDS):
        expected = _fill_input(host_input, seq)
        region.payload_write(_INPUT_OFFSET, host_input, nbytes=_NBYTES)
        _write_header(header, seq, 1)
        region.payload_write(0, header, nbytes=_HEADER.size)
        data_ready.notify(seq, NotifyOp.Set)
        snapshot = completion.test(seq, WaitCmp.GE)
        if not snapshot.matched:
            assert snapshot.observed < seq
            completion.wait(seq, WaitCmp.GE, timeout=5.0)
        region.payload_read(_OUTPUT_OFFSET, host_output, nbytes=_NBYTES)
        _assert_output_matches(host_output, expected)

    stop_seq = first_seq + _ROUNDS
    _write_header(header, stop_seq, 2)
    region.payload_write(0, header, nbytes=_HEADER.size)
    data_ready.notify(stop_seq, NotifyOp.Set)


def run_batch(worker: Worker, handle, *, worker_owned: bool, runs: int) -> None:
    """Exchange three records per chip task. STOP also consumes one sequence number."""
    shared = None
    if worker_owned:
        shared = worker._create_owned_worker_chip_region(
            worker_id=0, payload_bytes=_PAYLOAD_BYTES, counter_bytes=_COUNTER_BYTES
        )

    def orch(orch_handle, _args, cfg):
        region = shared
        if region is None:
            region = orch_handle.create_worker_chip_region(
                worker_id=0, payload_bytes=_PAYLOAD_BYTES, counter_bytes=_COUNTER_BYTES
            )
        _exchange(orch_handle, handle, region, cfg, first_seq)
        if shared is None:
            region.free()

    first_seq = 1
    root = worker.register(orch, kind="orch")
    for _ in range(runs):
        worker.run(root)
        first_seq += _ROUNDS + 1
    worker.unregister(root)
    if shared is not None:
        worker._release_owned_worker_chip_region(shared)


def run_closed_loop_stream(
    platform: str, device_id: int, *, transport: str = "mailbox", worker_owned: bool = False, runs: int = 1
) -> None:
    chip_callable = _build_chip_callable(platform)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=int(device_id))]),
        transport=transport,
        platform=platform,
        runtime=_RUNTIME,
    )
    try:
        handle = worker.register(chip_callable)
        worker.init()
        if transport == "mpi" or (transport == "auto" and platform in ("a2a3", "a2a3sim")):
            assert worker._mpi_direct_worker_ids == [0]

        run_batch(worker, handle, worker_owned=worker_owned, runs=runs)
    finally:
        worker.close()


@pytest.mark.platforms(["a2a3sim", "a2a3", "a5sim", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a5"])
def test_worker_chip_orch_comm_stream(st_platform, st_device_ids):
    run_closed_loop_stream(st_platform, int(st_device_ids[0]))


@pytest.mark.platforms(["a2a3sim", "a2a3", "a5sim", "a5"])
@pytest.mark.direct_mpi
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a5"])
def test_worker_chip_orch_comm_stream_mpi(st_platform, st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    transport = "mpi" if st_platform.startswith("a5") else "auto"
    run_closed_loop_stream(st_platform, int(st_device_ids[0]), transport=transport)


@pytest.mark.platforms(["a2a3sim", "a5sim", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a5"])
def test_worker_owned_stream(st_platform, st_device_ids):
    run_closed_loop_stream(st_platform, int(st_device_ids[0]), worker_owned=True, runs=2)
