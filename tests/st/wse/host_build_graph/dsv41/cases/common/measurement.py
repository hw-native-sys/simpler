# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Observe one synchronous WSE test scope, including all replays in that scope."""

import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from simpler.buffer import FixedMemoryAddress
from simpler.orchestrator import Orchestrator
from simpler.task_interface import get_element_size
from simpler.worker import RunHandle, Worker


@contextmanager
def collect(work):
    """Write Host operations and per-Core reserved address high-water marks.

    A window lookup alone reserves no storage. Count allocator alignment,
    bounded Tensor spans and H2D destinations, including offsets and holes.
    A whole-window address carrier exposes available capacity only.
    Runtime reads and writes inside a kernel are outside this observation.
    """
    path = Path(work) / "measurement.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    events, windows, cores = [], {}, {}
    allocations = []
    gm = Counter()
    unknown = Counter()
    get_window = Worker._get_fixed_memory_address
    allocate = Worker._alloc_fixed_local
    tensor = FixedMemoryAddress.tensor
    upload = Worker.copy_to

    @wraps(get_window)
    def observe_window(self, worker_id, memory, coreid, deviceid=None):
        address = get_window(self, worker_id, memory, coreid, deviceid)
        key = None
        if coreid is not None:
            device = self._fixed_memory_source_device(worker_id, -1 if deviceid is None else deviceid)
            key = f"{device}/{coreid}"
            cores.setdefault(key, dict(capacity=address.nbytes, high_water=0))
        windows[address.identity] = key, address.base
        return address

    def record(address, extent, kind):
        if address.identity not in windows:
            unknown[kind] += 1
            return "unknown"
        key, base = windows[address.identity]
        if key is None:
            gm[kind] += 1
            return "gm"
        row = cores[key]
        if kind == "tensor" and address.base == base and extent == row["capacity"]:
            return "sram"
        row["high_water"] = max(row["high_water"], address.base - base + int(extent))
        return "sram"

    @wraps(allocate)
    def observe_allocation(self, *args, **kwargs):
        addresses = allocate(self, *args, **kwargs)
        for address in addresses:
            _, origin, offset, reserved = self._fixed_allocations[address.identity]
            windows[address.identity] = windows[origin]
            record(address, reserved, "allocation")
            allocations.append(dict(core=windows[origin][0], offset=offset, reserved=reserved))
        return addresses

    @wraps(tensor)
    def observe_tensor(self, *args, **kwargs):
        value = tensor(self, *args, **kwargs)
        span = 1 + sum((n - 1) * s for n, s in zip(value.shapes, value.strides, strict=True))
        offset = value.byte_offset - self._offset
        record(self, offset + span * get_element_size(value.dtype), "tensor")
        return value

    @wraps(upload)
    def observe_upload(self, dst, src, **kwargs):
        start = perf_counter_ns()
        result = upload(self, dst, src, **kwargs)
        elapsed = perf_counter_ns() - start
        size = kwargs.get("nbytes")
        if size is None:
            size = src.nbytes - kwargs.get("src_offset", 0)
        memory = record(dst, kwargs.get("dst_offset", 0) + size, "h2d")
        core, base = windows.get(dst.identity, (None, None))
        offset = None if base is None else dst.base - base + kwargs.get("dst_offset", 0)
        events.append(dict(op="h2d", memory=memory, core=core, offset=offset, nbytes=int(size), elapsed_ns=elapsed))
        return result

    def observe(method):
        @wraps(method)
        def call(*args, **kwargs):
            result = method(*args, **kwargs)
            events.append(dict(op=method.__name__))
            return result

        return call

    with ExitStack() as stack:
        for cls, method in (
            (Worker, observe_window),
            (Worker, observe_allocation),
            (Worker, observe_upload),
            (FixedMemoryAddress, observe_tensor),
            (Worker, observe(Worker.submit)),
            (RunHandle, observe(RunHandle.wait)),
            (Orchestrator, observe(Orchestrator.submit_next_level_group)),
            (Orchestrator, observe(Orchestrator.submit_next_level)),
        ):
            stack.enter_context(patch.object(cls, method.__name__, method))
        try:
            yield events
        finally:
            report = dict(allocations=allocations, events=events, sram=cores, gm=gm, unknown=unknown)
            path.write_text(json.dumps(report, indent=2) + "\n")


def classify_uploads(events, regions):
    """Partition successful transfers against named disjoint physical intervals.

    Use one layout per preparation. Offsets are relative to a physical window.
    Every transferred byte needs a category. Mixed calls count once as packed.
    """
    calls, sizes = Counter(), Counter()
    for event in events:
        if event["op"] != "h2d":
            continue
        start, length = event["offset"], event["nbytes"]
        if event["memory"] != "sram" or start is None or length <= 0:
            raise ValueError(f"unresolved SRAM transfer: {event}")
        end = start + length
        cursor, labels = start, set()
        for offset, nbytes, category in sorted(regions[event["core"]]):
            left, right = max(offset, start), min(offset + nbytes, end)
            if left >= right:
                continue
            if left != cursor or not category:
                raise ValueError(f"overlap or gap at {event['core']} byte {cursor}")
            labels.add(category)
            sizes[category] += right - left
            cursor = right
        if cursor != end:
            raise ValueError(f"missing coverage at {event['core']} byte {cursor}")
        calls[next(iter(labels)) if len(labels) == 1 else "packed"] += 1
    return dict(calls=dict(calls), nbytes=dict(sizes))
