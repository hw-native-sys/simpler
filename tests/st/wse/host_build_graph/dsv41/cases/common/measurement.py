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
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from simpler.buffer import FixedMemoryAddress
from simpler.orchestrator import Orchestrator
from simpler.task_interface import get_element_size
from simpler.worker import RunHandle, Worker
from simpler.wse import SramBinding

from ...common.fixed_global_regions import native_span


def grouped_arguments(device, task):
    """Preserve the actual grouped invocation, independently of the planner's task objects."""
    tensors = []
    for i in range(task.tensor_count()):
        value = task.tensor(i)
        address, size = native_span(value)
        tensors.append(
            dict(
                index=i,
                direction=str(task.tag(i)),
                transfer=str(task.transfer(i)),
                address=address,
                nbytes=size,
                dtype=str(value.dtype),
                shapes=tuple(value.shapes),
                strides=tuple(value.strides),
                offset=value.byte_offset,
                owner=repr(value.buffer.identity),
            )
        )
    return dict(device=device, tensors=tensors, scalars=[int(task.scalar(i)) for i in range(task.scalar_count())])


class Segment(dict):
    """Keep the original bytes beside a JSON-compatible measurement until reconciliation."""

    def __init__(self, data, **row):
        super().__init__(row, sha256=sha256(data).hexdigest())
        self.data = data


class Observations(list):
    """Keep declarations separate from completed Host operations."""

    def __init__(self):
        super().__init__()
        self.runtime_writes = []
        self.initializers = []
        self.failed = []
        self.fail_after = None
        self.capture_inputs = False
        self.capture_edge = False
        self.edge_owners = set()
        self.attempts = []
        self.handles = []


def _observe(method, events, edge, *, op=None):
    @wraps(method)
    def call(*args, **kwargs):
        item = dict(op=op or method.__name__)
        if (
            edge
            and item["op"] == "submit_next_level_group"
            and len(args) > 3
            and getattr(args[3], "output_prefix", "").endswith(("-layer", "-replay"))
        ):
            item["callable_digest"] = args[1].digest.hex()
            item["workers"] = list(kwargs["workers"])
            item["arguments"] = [
                sha256(json.dumps(grouped_arguments(child, task)).encode()).hexdigest()
                for child, task in enumerate(args[2])
            ]
        if edge:
            item.update(attempt=len(events.attempts), start_ns=perf_counter_ns())
            events.attempts.append(item)
            if item["op"] == "wait":
                events.handles.append(args[0])
                item.update(handle=id(args[0]), timeout=kwargs.get("timeout", args[1] if len(args) > 1 else None))
            elif item["op"] == "submit":
                item["worker"] = id(args[0])
                item["owner_instance_id"] = args[0]._owner_instance_id.hex()
        try:
            result = method(*args, **kwargs)
        except BaseException as error:
            if edge:
                item.update(error=repr(error), timed_out=isinstance(error, TimeoutError))
                events.failed.append(item)
            raise
        finally:
            if edge:
                item["end_ns"] = perf_counter_ns()
                if item["op"] == "wait":
                    item["finalized"] = args[0].finalized
        if edge and item["op"] == "submit":
            events.handles.append(result)
            item.update(handle=id(result), run_id=result._run_id)
        events.append(item)
        return result

    return call


def _existing_allocations(worker, address, key, windows):
    """Resolve page slots allocated by a caller before collection started."""
    if address.identity in windows:
        return
    with worker._fixed_memory_lock:
        for buffer, origin, offset, reserved in worker._fixed_allocations.values():
            if origin == address.identity:
                assert buffer.base == address.base + offset
                assert 0 <= offset and buffer.nbytes <= reserved <= address.nbytes - offset
                windows[buffer.identity] = key, address.base


def _observe_role(method, events):
    @wraps(method)
    def observe(batch, *args, **kwargs):
        view = method(batch, *args, **kwargs)
        data = kwargs.get("data")
        role = method.__name__
        if data is None and role == "input":
            return view
        row = dict(
            core=f"{view.device}/{view.core}",
            offset=view.offset,
            nbytes=view.span,
            owner=repr(view.tensor.buffer.identity),
            worker=id(batch.worker),
            batch=id(batch),
            role=role,
        )
        if data is None:
            events.runtime_writes.append(row)
            return view
        row["zero_fill"] = data == 0
        if row["zero_fill"]:
            data = bytes(view.nbytes)
        if events.capture_edge:
            events.edge_owners.add(row["owner"])
            row = Segment(data, **row)
        else:
            row["sha256"] = sha256(data).hexdigest()
        events.initializers.append(row)
        return view

    return observe


@contextmanager
def collect(work, *, edge=False):
    """Write Host operations and per-Core reserved address high-water marks.

    A window lookup alone reserves no storage. Count allocator alignment,
    bounded Tensor spans and H2D destinations, including offsets and holes.
    A whole-window address carrier exposes available capacity only.
    Runtime reads and writes inside a kernel are outside this observation.
    """
    path = Path(work) / "measurement.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    events, windows, cores = Observations(), {}, {}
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
            _existing_allocations(self, address, key, windows)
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
        size = kwargs.get("nbytes")
        begin = kwargs.get("src_offset", 0)
        size = int(src.nbytes - begin if size is None else size)
        core, base = windows.get(dst.identity, (None, None))
        offset = None if base is None else dst.base - base + kwargs.get("dst_offset", 0)
        row = dict(op="h2d", core=core, offset=offset, nbytes=size)
        if edge:
            data = memoryview(src.host_view()).cast("B")[begin : begin + size]
            row.update(worker=id(self), owner=repr(dst.identity))
            if events.capture_inputs or row["owner"] in events.edge_owners:
                row = Segment(bytes(data), **row)
            else:
                row["sha256"] = sha256(data).hexdigest()
            del data
        start = perf_counter_ns()
        try:
            if events.fail_after == 0:
                raise OSError("injected SRAM initialization failure")
            result = upload(self, dst, src, **kwargs)
        except BaseException as error:
            end = perf_counter_ns()
            events.failed.append(dict(row, error=repr(error), start_ns=start, end_ns=end, elapsed_ns=end - start))
            raise
        end = perf_counter_ns()
        row["elapsed_ns"] = end - start
        if edge:
            row.update(start_ns=start, end_ns=end)
        if events.fail_after is not None:
            events.fail_after -= 1
        row["memory"] = record(dst, kwargs.get("dst_offset", 0) + size, "h2d")
        events.append(row)
        return result

    with ExitStack() as stack:
        if edge:
            for api in ("input", "output", "workspace"):
                stack.enter_context(patch.object(SramBinding, api, _observe_role(getattr(SramBinding, api), events)))
        for cls, method in (
            (Worker, observe_window),
            (Worker, observe_allocation),
            (Worker, observe_upload),
            (FixedMemoryAddress, observe_tensor),
            (Worker, _observe(Worker._submit_locked, events, edge, op="submit")),
            (RunHandle, _observe(RunHandle.wait, events, edge)),
            (Orchestrator, _observe(Orchestrator.submit_next_level_group, events, edge)),
            (Orchestrator, _observe(Orchestrator.submit_next_level, events, edge)),
        ):
            stack.enter_context(patch.object(cls, method.__name__, method))
        try:
            yield events
        finally:
            report = dict(allocations=allocations, events=events, sram=cores, gm=gm, unknown=unknown)
            if edge:
                report.update(
                    failed=events.failed,
                    attempts=events.attempts,
                    runtime_writes=events.runtime_writes,
                    initializers=events.initializers,
                )
            path.write_text(json.dumps(report, indent=2) + "\n")


def classify_uploads(events, regions):
    """Partition successful transfers against named disjoint physical intervals.

    Use one layout per preparation. Offsets are relative to a physical window.
    Every transferred byte needs a category. Mixed calls count once as packed.
    """
    calls, sizes = Counter(), Counter()
    consumed = {key: [] for key in regions}
    for event in events:
        if event["op"] != "h2d":
            continue
        start, length = event["offset"], event["nbytes"]
        if event["memory"] != "sram" or start is None or length <= 0:
            raise ValueError(f"unresolved SRAM transfer: {event}")
        end = start + length
        if event["core"] not in regions:
            raise ValueError("upload has no physical destination")
        prior = consumed[event["core"]]
        if any(first < end and start < last for first, last in prior):
            raise ValueError(f"duplicate upload at {event['core']} byte {start}")
        prior.append((start, end))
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


def _piece(row, start, end):
    offset = start - row["offset"]
    if isinstance(row, Segment) and (len(row.data) != row["nbytes"] or sha256(row.data).hexdigest() != row["sha256"]):
        raise ValueError("changed or unavailable bytes at a split transfer boundary")
    if not offset and end - start == row["nbytes"]:
        return row["sha256"]
    if not isinstance(row, Segment):
        raise ValueError("changed or unavailable bytes at a split transfer boundary")
    return sha256(row.data[offset : offset + end - start]).hexdigest()


def _key(row):
    return row["core"], row["offset"], row["nbytes"]


def _destination(row):
    return _key(row), row["worker"], row["batch"], row["owner"]


def _disjoint(rows):
    ordered = sorted(rows, key=_key)
    last = {}
    for row in ordered:
        core, start, n = _key(row)
        if n <= 0 or start < last.get(core, 0):
            raise ValueError(f"duplicate, empty or overlapping target at {core} byte {start}")
        last[core] = start + n
    return ordered


def reconcile(events, regions, stable, writes, *, expected_writes):
    """Consume physical intervals once, independently of packing into Host calls."""
    totals = classify_uploads(events, regions)
    required = sorted((site, start, n) for site, spans in regions.items() for start, n, _ in spans)
    final = _disjoint(stable)
    if [_key(row) for row in final] != required:
        raise ValueError("incomplete static SRAM ledger")
    for write in writes:
        start = write["offset"]
        end = start + write["nbytes"]
        for lo, size, _ in regions.get(write["core"], ()):
            if lo < end and start < lo + size:
                raise ValueError("runtime write overlaps static SRAM")
    actual = Counter(map(_destination, writes))
    expected = Counter(map(_destination, _disjoint(expected_writes)))
    if actual != expected:
        raise ValueError(f"runtime write declaration differs: missing={expected - actual}, extra={actual - expected}")

    uploads = _disjoint(row for row in events if row["op"] == "h2d")
    match_uploads(uploads, final, edge_owners={row["owner"] for row in final})
    if sum(totals["nbytes"].values()) != sum(n for _, _, n in required):
        raise ValueError("incomplete static SRAM coverage")
    return totals


def match_uploads(uploads, expected, *, edge_owners):
    """Consume both streams in the given order. Only contiguous edge bytes may share a transfer."""
    index = consumed = 0
    for event in uploads:
        start = event["offset"]
        end = start + event["nbytes"]
        if start >= end:
            raise ValueError("empty SRAM upload")
        while start < end:
            if index == len(expected):
                raise ValueError("unexpected upload after complete static coverage")
            row = expected[index]
            if row["core"] != event["core"] or row["offset"] + consumed != start:
                raise ValueError(f"incomplete static SRAM coverage at {_key(row)}")
            if (event["worker"], event["owner"]) != (row["worker"], row["owner"]):
                raise ValueError("upload does not belong to this allocation generation")
            if row["owner"] not in edge_owners and row["nbytes"] != event["nbytes"]:
                raise ValueError(f"changed ordinary SRAM initializer at {_key(row)}")
            stop = min(end, row["offset"] + row["nbytes"])
            if stop <= start:
                raise ValueError("empty SRAM initializer")
            if _piece(event, start, stop) != _piece(row, start, stop):
                raise ValueError(f"static bytes changed at {_key(row)}")
            consumed += stop - start
            start = stop
            if consumed == row["nbytes"]:
                index += 1
                consumed = 0
    if index != len(expected) or consumed:
        raise ValueError("incomplete static SRAM coverage")
