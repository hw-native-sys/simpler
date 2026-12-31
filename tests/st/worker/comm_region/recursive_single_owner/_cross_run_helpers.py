# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host fixtures for one worker-owned region shared by two orchestration runs.

Host buffers are ctypes arrays. Payload checks compare raw bytes.
"""

from __future__ import annotations

import ctypes
import os
import struct
from typing import Any

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs
from simpler.worker import Worker

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root
from tests.st.worker.comm_region.recursive_single_owner._helpers import (
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _LifecycleEventKind,
    _stream_config,
    close_owned_workers,
    install_lifecycle_recorder,
)

# Explicit orchestration fatal (short or classified), or ACL device exception.
DEVICE_FATAL = r"finalize_native_run failed with code (?:-9|-101001|507018)\b"

__all__ = [
    "DEVICE_FATAL",
    "SUCCESS_PLATFORMS",
    "_ARMED_COUNTER",
    "_CHANNEL_DATA",
    "_CHANNEL_STOP",
    "_COMPLETION_COUNTER",
    "_COUNTER_BYTES",
    "_DATA_READY_COUNTER",
    "_HEADER_BYTES",
    "_INPUT_OFFSET",
    "_LifecycleEventKind",
    "_NBYTES",
    "_NUMEL",
    "_OUTPUT_OFFSET",
    "_PAYLOAD_BYTES",
    "_RUNTIME",
    "_SCALAR",
    "_stream_config",
    "assert_payload_bytes_equal",
    "build_cross_run_chip_callable",
    "close_owned_workers",
    "cross_run_task_args",
    "expected_output_bytes",
    "host_bytes",
    "host_floats",
    "input_bytes",
    "install_allocate_probe",
    "install_lifecycle_recorder",
    "write_header",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH_SRC = os.path.join(_HERE, "kernels", "orchestration", "worker_owned_cross_run_orch.cpp")
_AIV_SRC = os.path.join(_HERE, "kernels", "aiv", "kernel_transform.cpp")
_HEADER = struct.Struct("<QII")
_HEADER_BYTES = 64
_NUMEL = 128 * 128
_NBYTES = _NUMEL * 4
_INPUT_OFFSET = _HEADER_BYTES
_OUTPUT_OFFSET = _INPUT_OFFSET + _NBYTES
_PAYLOAD_BYTES = _OUTPUT_OFFSET + _NBYTES
# Each counter owns one 64-byte line, and that line has a single writer.
_DATA_READY_COUNTER = 0
_COMPLETION_COUNTER = 64
_ARMED_COUNTER = 128
_COUNTER_BYTES = 192
_SCALAR = ctypes.c_float(7.0)
_CHANNEL_DATA = 1
_CHANNEL_STOP = 2


def host_bytes(nbytes: int) -> ctypes.Array:
    """Zeroed host byte buffer. Valid with or without an orchestration callback."""
    return (ctypes.c_uint8 * int(nbytes))()


def host_floats(count: int) -> ctypes.Array:
    """Zeroed host float buffer. Valid with or without an orchestration callback."""
    return (ctypes.c_float * int(count))()


def build_cross_run_chip_callable(platform: str) -> ChipCallable:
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
        func_name="worker_owned_cross_run_orchestration",
        binary=orch,
        children=[(0, CoreCallable.build(signature=[D.IN, D.OUT], binary=aiv))],
    )


def _element_value(round_idx: int, index: int) -> float:
    # Multiples of 1/16 and below 256, so adding the AIV addend is exact in fp32.
    return (round_idx * 1000 + index % 251) / 16.0


def input_bytes(round_idx: int) -> bytes:
    return b"".join(struct.pack("<f", _element_value(round_idx, index)) for index in range(_NUMEL))


def expected_output_bytes(round_idx: int) -> bytes:
    addend = float(_SCALAR.value)
    return b"".join(struct.pack("<f", _element_value(round_idx, index) + addend) for index in range(_NUMEL))


def assert_payload_bytes_equal(got_buffer: Any, want_bytes: bytes) -> None:
    got = bytes(got_buffer)
    shared = min(len(got), len(want_bytes))
    mismatch = shared
    for index in range(shared):
        if got[index] != want_bytes[index]:
            mismatch = index
            break
    got_byte = got[mismatch] if mismatch < len(got) else None
    want_byte = want_bytes[mismatch] if mismatch < len(want_bytes) else None
    assert got == want_bytes, f"payload byte {mismatch} expected {want_byte}, got {got_byte}"


def write_header(buf: Any, seq: int, opcode: int) -> None:
    for index in range(_HEADER_BYTES):
        buf[index] = 0
    packed = _HEADER.pack(int(seq), int(opcode), 0)
    for index, value in enumerate(packed):
        buf[index] = value


def cross_run_task_args(
    region: Any,
    *,
    input_offset: int,
    output_offset: int,
    start_seq: int,
) -> TaskArgs:
    task_args = TaskArgs()
    for scalar in region.descriptor_scalars():
        task_args.add_scalar(int(scalar))
    task_args.add_scalar(int(input_offset))
    task_args.add_scalar(int(output_offset))
    task_args.add_scalar(_NUMEL)
    task_args.add_scalar(DataType.FLOAT32.value)
    task_args.add_scalar(_NBYTES)
    task_args.add_scalar(_SCALAR)
    task_args.add_scalar(_DATA_READY_COUNTER)
    task_args.add_scalar(_COMPLETION_COUNTER)
    task_args.add_scalar(int(start_seq))
    task_args.add_scalar(_ARMED_COUNTER)
    return task_args


def install_allocate_probe(worker: Worker) -> list[dict[str, object]]:
    allocations: list[dict[str, object]] = []
    original = worker._dispatch_delegated_allocate

    def _probe(staged: Any) -> bytes:
        view = staged if isinstance(staged, memoryview) else memoryview(staged)
        allocations.append({"staged": view.tobytes()})
        return original(staged)

    worker._dispatch_delegated_allocate = _probe
    return allocations
