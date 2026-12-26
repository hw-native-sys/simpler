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

from simpler.task_interface import DataType

from .deployment import FrameInputs, allocate_frames, require_die
from .peer_binding import prepare_sram_peers
from .tensor_transfer import Endpoint


class Frame:
    def __init__(self, fields):
        self.fields = fields
        self.sizes = {"header": 4 * len(fields)}
        self.payloads = {}
        self.tables = {}
        self.initial = {}
        self.outputs = set()
        self.deferred = set()
        self.notifications = set()

    def notification(self, name, size=64):
        """Reserve mutable arrival and target words, initialized only at deployment."""
        self.notifications.add(name)
        self.sizes[name] = size

    def output(self, name, size):
        """Reserve a published field whose initialized ranges remain static inputs."""
        self.sizes[name] = size
        self.outputs.add(name)

    def deferred_input(self, name, size):
        """Reserve a static input field populated after frame addresses are allocated."""
        self.sizes[name] = size
        self.deferred.add(name)

    def write_input(self, name, data):
        if len(data) != self.sizes[name]:
            raise ValueError(f"deferred input size mismatch for {name}: {len(data)} != {self.sizes[name]}")
        self.inputs.write(self.view(name), data)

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
            elif name in self.notifications:
                batch.workspace(self.view(name, 0, self.sizes[name]), data=0)
            elif name not in self.tables and name not in self.deferred:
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
    memories = require_die(batch.worker, device_ids)
    sizes = [0] * 120
    for owner, plan in zip(owners, plans, strict=True):
        sizes[owner] = plan.layout()
    windows, cleanup = allocate_frames(batch, memories, [range(30)] * 4, [sizes[i : i + 30] for i in range(0, 120, 30)])
    inputs = FrameInputs(batch)
    frames = [None] * 120
    for owner, plan in zip(owners, plans, strict=True):
        child, core = divmod(owner, 30)
        frames[owner] = plan.initialize(inputs, windows[child][core], sizes[owner], child, core, device_ids[child])
    binding = dict(
        worker=batch.worker,
        batch=batch,
        cleanup=cleanup,
        device_ids=tuple(device_ids),
        owners=owners,
        plans=plans,
        frames=tuple(frames),
    )
    return binding, inputs
