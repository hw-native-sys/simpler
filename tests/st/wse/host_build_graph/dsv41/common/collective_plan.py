# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Query the Host C++ layout before allocation and bind physical frames once per deployment."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from simpler_setup.kernel_compiler import KernelCompiler


class _Frame(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("device", "core", "window_base", "window_bytes", "base", "size")]


@lru_cache(maxsize=1)
def _planner():
    source = Path(__file__).with_name("orchestration") / "collective_plan.cpp"
    with TemporaryDirectory() as directory:
        binary = KernelCompiler("wsesim").compile_orchestration("host_build_graph", str(source), build_dir=directory)
        path = Path(directory) / "collective_plan.so"
        path.write_bytes(binary)
        library = ct.CDLL(str(path))
    library.query_workspace.argtypes = [ct.c_bool, ct.POINTER(ct.c_uint32)]
    library.query_workspace.restype = None
    library.prepare_workspace.argtypes = [
        ct.c_bool,
        ct.POINTER(_Frame),
        ct.c_size_t,
        ct.POINTER(ct.c_uint8),
        ct.c_size_t,
    ]
    library.prepare_workspace.restype = ct.c_char_p
    return library


@dataclass(frozen=True)
class Workspace:
    hc_ffn: bool
    frame_bytes: int
    alignment: int
    table_offset: int
    table_bytes: int
    mutable_begin: int
    state_offset: int
    group_count: int

    def prepare(self, memories, devices, slots, addresses):
        """Pass each frame in logical order, with its Core's application window."""
        frames = (_Frame * len(slots))()
        for frame, (child, core), address in zip(frames, slots, addresses, strict=True):
            window = memories[child].get_base_addr(coreid=core)
            frame.device, frame.core = devices[child], core
            frame.window_base, frame.window_bytes = window.base, window.nbytes
            frame.base, frame.size = address.base, address.nbytes
        data = (ct.c_uint8 * (self.table_bytes * self.group_count))()
        error = _planner().prepare_workspace(self.hc_ffn, frames, len(slots), data, len(data))
        if error:
            raise ValueError(error.decode())
        # Contiguous logical groups share one immutable image across all their frames.
        images = [bytes(data[i : i + self.table_bytes]) for i in range(0, len(data), self.table_bytes)]
        return tuple(image for image in images for _ in range(len(slots) // self.group_count))


def query_workspace(operator):
    if operator not in ("wo_input", "hc_ffn"):
        raise ValueError("Unknown collective operator")
    fields = (ct.c_uint32 * 7)()
    hc_ffn = operator == "hc_ffn"
    _planner().query_workspace(hc_ffn, fields)
    return Workspace(hc_ffn, *fields)
