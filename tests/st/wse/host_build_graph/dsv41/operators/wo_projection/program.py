# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation, registration and resident deployment interface."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import require_die
from ...common.exchange.native import upload
from ...common.host_binding import resident_dependencies
from ...common.peer_binding import prepare_peers
from ...common.tensor_transfer import Endpoint
from .kernels.orchestration import deploy, layout

__all__ = ["Program", "build", "prepare"]


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 20 + [D.IN] * (1 + 16 * len(deploy.SHAPES)) + [D.SCALAR] * 6,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=[(101, self.core)],
            )
        )


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    root = Path(__file__).parent
    core = CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 7 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(root / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return Program(
        core,
        compiler.compile_orchestration(
            "host_build_graph", str(root / "kernels/orchestration/orchestration.cpp"), build_dir=build_dir
        ),
    )


def _encode(name, value):
    """Encode entire operands without producing per-Core or per-Device shards."""
    data = np.asarray(value, dtype="u1")
    if name in ("codes", "scales"):
        data = data.reshape(8, 8, -1).transpose(1, 0, 2)
    elif name == "wa":
        data = data.reshape(8, 8, 4, 4096, 32).transpose(0, 1, 3, 2, 4)
    elif name == "sa":
        data = data.transpose(0, 2, 1, 3)
    elif name == "wb":
        data = data.transpose(1, 0, 2)
    else:
        data = data.reshape(64, 2, 5120, 2).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(data).reshape(deploy.SHAPES[name])


def prepare(
    worker, inputs, *, device_ids=deploy.DEVICE_IDS, arena_offset=0, global_offset=0, build_dir=None, pto_isa_root=None
):
    """Prepare the existing public standalone/layer ABI before its single submission."""
    dependencies = resident_dependencies(inputs)
    memories = require_die(worker, device_ids)
    if global_offset < 0 or global_offset % 64:
        raise ValueError("WO shared GM offset must be nonnegative and 64-byte aligned")
    gm = memories[0].get_base_addr(memory="global")
    cursor = global_offset
    fields, uploads = {}, []
    for name in deploy.SHAPES:
        value = inputs[name]
        if isinstance(value, dict):
            value = value["endpoints"]
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], Endpoint):
            fields[name] = tuple(value)
            continue
        data = _encode(name, value)
        if cursor + data.nbytes > gm.nbytes:
            raise ValueError(f"{name}: insufficient shared GM")
        address = gm + cursor
        fields[name] = address.tensor(data.shape, DataType.UINT8)
        uploads.append((address, data))
        cursor += data.nbytes

    result = deploy.prepare(
        worker, fields, memories=memories, device_ids=device_ids, arena_offset=arena_offset, dependencies=dependencies
    )
    sources = [
        Endpoint(result.addresses[r] + layout.PARTIAL, layout.OUT - layout.PARTIAL, child, core, device_ids[child])
        for r, (child, core) in enumerate(result.placement[:64])
    ]
    peers = prepare_peers(
        worker, sources, memories, consumer_devices=device_ids, global_offset=cursor, device_ids=device_ids
    )
    if any(page is not None for page in peers.publications):
        raise ValueError("WO requires direct visibility of all 64 source SRAM regions")
    result.bindings = (peers,)
    result.next_global_offset = peers.next_global_offset
    for address, data in uploads:
        upload(worker, address, data.tobytes())
    return result
