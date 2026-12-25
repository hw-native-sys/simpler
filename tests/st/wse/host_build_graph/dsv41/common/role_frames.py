# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Per-role byte frames with a local uint32 field-offset header."""

import struct

from simpler.task_interface import DataType, TaskArgs, TensorArgType

from . import host_binding
from .deployment import FrameInputs, allocate_frames
from .peer_binding import prepare_sram_peers
from .tensor_transfer import Endpoint
from .topology import device_id


class Frame:
    def __init__(self, fields):
        self.fields = fields
        self.sizes = {"header": 4 * len(fields)}
        self.payloads = {}
        self.tables = {}
        self.initial = {}
        self.outputs = set()

    def output(self, name, size):
        """Reserve a published field whose initialized ranges remain static inputs."""
        self.sizes[name] = size
        self.outputs.add(name)

    def put(self, name, data):
        self.payloads[name] = data
        self.sizes[name] = len(data)

    def initialize_range(self, name, start, data):
        if data:
            self.initial.setdefault(name, []).append((start, data))

    def table(self, name, count):
        self.tables[name] = count
        self.sizes[name] = count * 40

    def layout(self):
        self.offsets = {}
        cursor = 0
        for name, size in self.sizes.items():
            cursor = (cursor + 63) // 64 * 64
            self.offsets[name] = cursor
            cursor += size
        self.payloads["header"] = struct.pack(f"<{len(self.fields)}I", *(self.offsets.get(k, 0) for k in self.fields))
        return cursor

    def endpoint(self, name):
        return self.arena.slice(self.offsets[name], self.sizes[name])

    def view(self, name, start=0, size=None):
        ep = self.endpoint(name)
        if size is not None:
            ep = ep.slice(start, size)
        return self.batch.view(ep.tensor(), child=ep.child, core=ep.core, address=ep.address)

    def peers(self, name, sources):
        if len(sources) != self.tables[name]:
            raise ValueError("source count differs from local table capacity")
        table = self.view(name)
        prepare_sram_peers(self.batch, name=name, sources=sources, targets=[table])
        self.inputs.views.append(table)

    def initialize(self, inputs, address, size, child, core, device):
        self.inputs = inputs
        self.batch = batch = inputs.batch
        self.arena = Endpoint(address, size, child, core, device)
        for name in self.sizes:
            if name in self.payloads:
                inputs.write(self.view(name), self.payloads[name])
            elif name not in self.tables:
                register = batch.output if name in self.outputs else batch.workspace
                cursor = 0
                for start, data in self.initial.get(name, ()):
                    if start > cursor:
                        register(self.view(name, cursor, start - cursor))
                    inputs.write(self.view(name, start, len(data)), data)
                    cursor = start + len(data)
                if cursor < self.sizes[name]:
                    register(self.view(name, cursor, self.sizes[name] - cursor))
        self.initial.clear()
        self.payloads.clear()
        return address.tensor((size,), DataType.UINT8)


def reserve(batch, device_ids, owners, plans):
    device = device_id(batch.worker, device_ids)
    inputs = FrameInputs(batch)
    sizes = tuple(plan.layout() for plan in plans)
    windows, cleanup = allocate_frames(batch, owners, sizes)
    frames = [
        plan.initialize(inputs, address, size, 0, core, device)
        for plan, address, size, core in zip(plans, windows, sizes, owners, strict=True)
    ]
    binding = dict(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        device_ids=(device,),
        owners=owners,
        plans=plans,
        frames=tuple(frames),
    )
    return binding, inputs


def root_arguments(binding, header, sources):
    """Pack one rank-ordered Root and retain only SRAM windows used by indirect sources."""
    root = TaskArgs()
    windows = {}
    for source in sources:
        previous = windows.get(source.core)
        if previous is not None and (
            previous.identity != source.window.identity or previous.base != source.window.base
        ):
            raise ValueError("one logical Core cannot use multiple SRAM root windows")
        windows[source.core] = source.window
    for core, frame, plan in zip(binding["owners"], binding["frames"], binding["plans"], strict=True):
        window = windows.pop(core, None)
        if window is not None:
            offset = plan.arena.address.base - window.base
            frame = (window + offset).tensor(frame.shapes, DataType.UINT8)
        root.add_tensor(frame, TensorArgType.INOUT)
    for window in windows.values():
        root.add_tensor(window.tensor((window.nbytes,), DataType.UINT8), TensorArgType.INPUT)
    for scalar in header:
        root.add_scalar(scalar)
    words = binding["words"]
    if len(words) != 120 or any(type(word) is not int or not 0 <= word < 1 << 32 for word in words):
        raise ValueError("rank words must use the single 32-bit Root encoding")
    for lo, hi in zip(words[::2], words[1::2], strict=True):
        root.add_scalar((lo & 0xFFFFFFFF) | ((hi & 0xFFFFFFFF) << 32))
    host_binding.validate_root_budget(root, physical_windows=binding["owners"], check_direction_order=True)
    return root
