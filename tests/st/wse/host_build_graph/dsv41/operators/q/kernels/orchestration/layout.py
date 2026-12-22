# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Checked physical half-head offsets and per-query postprocessing inputs."""

import struct

from simpler.task_interface import TaskArgs, TensorArgType

from .....common.deployment import pack_core_list

PROJECTION = struct.Struct("<16I")
POST = struct.Struct("<9If24x")
ABSENT = 0xFFFFFFFF
FIELDS = 3
SCALARS = 6


def projection(count, width, channel, weight, scales, sine, cosine, rows):
    if len(rows) != 8 or channel % 64 or width not in (128, 1280):
        raise ValueError("invalid Q projection half-head or input panel")
    return PROJECTION.pack(count, width, channel, weight, scales, sine, cosine, 0, *rows)


def post(count, heads, profile, rope, record, hadamard, weight, missing, factor):
    if not 1 <= heads <= 32 or profile not in (0, 1, 2) or not 0 <= missing < 1 << (2 * heads):
        raise ValueError("invalid Q postprocessing head table")
    return POST.pack(count, heads, profile, rope, record, hadamard, weight, missing & 0xFFFFFFFF, missing >> 32, factor)


def arguments(stages, kernel):
    """Four child-local ordered Block lists, each naming three real Tensor descriptors."""
    if type(kernel) is not int or not 0 <= kernel <= 0xFFFFFFFF:
        raise ValueError("invalid Q kernel ID")
    prepared = []
    for stage, blocks in enumerate(stages, 1):
        if len(blocks) != 4 or stage > 2:
            raise ValueError("Q requires one ordered row per Device")
        tasks = []
        for row in blocks:
            task = TaskArgs()
            for _core, output, first, second in row:
                task.add_tensor(output, TensorArgType.INOUT)
                task.add_tensor(first, TensorArgType.INPUT)
                task.add_tensor(second, TensorArgType.INPUT)
            for word in (len(row), stage, kernel, *pack_core_list(r[0] for r in row)):
                task.add_scalar(word)
            tasks.append(task)
        prepared.append(tuple(tasks))
    return tuple(prepared)


class Frame:
    """One projection and/or one postprocessing role at an actual Core."""

    def __init__(self, rank, query, tokens, *, local_weight, transform):
        self.rank = rank
        self.query = query
        self.offsets = {}
        self.sizes = {}
        self.extent = 0
        self.outputs = {}

        def reserve(name, n):
            if n:
                self.offsets[name] = self.extent
                self.sizes[name] = n
                self.extent += n

        if rank is not None:
            reserve("qb_ctl", PROJECTION.size)
            reserve("weight", 81920)
            reserve("scales", 2560)
            if rank % 2:
                reserve("sine", 4096)
                reserve("cosine", 4096)
            others = [t for t in tokens if query is None or t != query[0]]
            for i, t in enumerate(others):
                self.outputs[t] = self.extent + 128 * i
            reserve("other", 128 * len(others))
        self.qb_extent = self.extent
        if query is not None:
            self.payload_start = self.extent
            if rank is not None:
                self.outputs[query[0]] = self.extent + 128 * rank
                self.qb_extent += 8192
            reserve("rope", 8192)
            if transform:
                reserve("rope_tail", 8192)
            reserve("record", 2176)
            if not local_weight:
                reserve("weight_row", 64)
            self.payload_size = self.extent - self.payload_start
            reserve("post_ctl", POST.size)
            if transform:
                reserve("hadamard", 32768)
            reserve("inputs", 40 * (64 - int(rank is not None) + int(not local_weight)))

    def endpoint(self, name):
        return self.arena.slice(self.offsets[name], self.sizes[name])

    def half(self, t):
        return self.arena.slice(self.outputs[t], 128)

    def projection_control(self):
        offsets = self.offsets
        return projection(
            1,
            1280,
            64 * self.rank,
            offsets["weight"],
            offsets["scales"],
            offsets.get("sine", 0),
            offsets.get("cosine", 0),
            [self.outputs.get(t, ABSENT) for t in range(8)],
        )

    def post_control(self, mode, factor):
        weight = self.offsets["weight_row"] - self.payload_start if "weight_row" in self.offsets else ABSENT
        missing = (1 << 64) - 1
        if self.rank is not None:
            missing ^= 1 << self.rank
        return post(1, 32, mode, 0, self.offsets["record"] - self.payload_start, POST.size, weight, missing, factor)
