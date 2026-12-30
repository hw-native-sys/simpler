# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve WSE operands at submission and compare active accesses with the handoff plan."""

import ast
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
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

from simpler_setup.tools.wse.barrier_records import associate, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span

Core = tuple[int, int]


@dataclass(frozen=True)
class Address:
    owner: Core
    allocation: object
    offset: int
    nbytes: int
    dtype: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]


class SramLedger:
    """Snapshot the Worker's physical windows and unpadded allocation extents before launch."""

    def __init__(self, worker):
        self.windows = {}
        self.allocations = defaultdict(list)
        with worker._fixed_memory_lock:
            for (worker_id, core), window in worker._fixed_windows.items():
                if core >= 0:
                    self.windows[window.identity] = (worker._fixed_memory_source_device(worker_id), core)
            for buffer, origin, offset, _ in worker._fixed_allocations.values():
                if origin in self.windows and not buffer.closed:
                    self.allocations[origin].append((offset, buffer.nbytes, buffer.identity))
                    self.allocations[buffer.identity].append((0, buffer.nbytes, buffer.identity))
                    self.windows[buffer.identity] = self.windows[origin]

    def include_borrowed(self, worker, tensor, width):
        """Admit an exact live fixed range after ruling out overlapping reservations."""
        identity = tensor.buffer.identity
        start = tensor.byte_offset
        with worker._fixed_memory_lock:
            if identity in worker._fixed_allocations:
                return
            if (
                identity not in self.windows
                or width <= 0
                or start < 0
                or start + width > tensor.buffer.nbytes
                or (identity, start, width) not in worker._fixed_input_ranges
            ):
                raise ValueError("unknown or unprotected fixed input")
            for _, origin, offset, reserved in worker._fixed_allocations.values():
                if origin == identity and start < offset + reserved and offset < start + width:
                    raise ValueError("fixed input overlaps a reserved frame")
        interval = (start, width, (identity, start, width))
        if interval not in self.allocations[identity]:
            self.allocations[identity].append(interval)

    def resolve_native(self, arguments, record):
        """Select the window from the submitted TaskArgs in actual ABI order."""
        slot = record["window"]
        if not 0 <= slot < arguments.tensor_count():
            raise ValueError(f"invalid root window slot {slot}")
        return self.resolve(arguments.tensor(slot), record)

    def resolve(self, tensor, record=None):
        """Decode a TaskArgs Tensor or a native field relative to its actual root Tensor."""
        identity = tensor.buffer.identity
        if record is None:
            offset, dtype = tensor.byte_offset, tensor.dtype
            shape, strides = tuple(tensor.shapes), tuple(tensor.strides)
        else:
            offset, dtype = tensor.byte_offset + record["offset"], record["dtype"]
            shape, strides = tuple(record["shapes"]), tuple(record["strides"])
        if not shape or min(shape) <= 0 or len(strides) != len(shape) or min(strides) < 0:
            raise ValueError("invalid SRAM descriptor")
        size = get_element_size(dtype)
        span = size * (1 + sum((n - 1) * s for n, s in zip(shape, strides, strict=True)))
        if offset < tensor.byte_offset or offset % size or offset + span > tensor.buffer.nbytes:
            raise ValueError("misaligned or out-of-window SRAM operand")
        matches = [
            (allocation, offset - start)
            for start, length, allocation in self.allocations.get(identity, ())
            if start <= offset and offset + span <= start + length
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one live SRAM allocation for [{offset}, {offset + span}), got {len(matches)}")
        allocation, relative = matches[0]
        return Address(self.windows[identity], allocation, relative, span, int(dtype), shape, strides)


@dataclass(frozen=True)
class Transfer:
    primitive: str
    members: tuple[Core, ...]
    directory: tuple[int, ...]
    nbytes: int
    # Only populate these from an independent event ledger. Descriptors carry no clock.
    ready: int | None = None
    drain: int | None = None
    complete: int | None = None


@dataclass(frozen=True)
class Access:
    field: str
    rank: int
    executing: Core
    address: Address
    instruction: str
    direction: str
    transfer: Transfer | None = None

    def diagnostic(self, cause):
        return (
            f"{self.field} rank={self.rank} owner={self.address.owner} executing={self.executing} "
            f"{self.instruction} {self.direction}: {cause}"
        )


def physical_counts(accesses):
    """Count distinct compute Cores per field as local, same-Device peer and other Device."""
    counts = defaultdict(lambda: [set(), set(), set()])
    for access in accesses:
        if access.transfer is None:
            owner, core = access.address.owner, access.executing
            category = 0 if owner == core else 1 if owner[0] == core[0] else 2
            counts[access.field][category].add(core)
    return {name: tuple(map(len, groups)) for name, groups in counts.items()}


def check_physical(access):
    if access.direction not in ("read", "write") or not access.instruction:
        raise AssertionError(access.diagnostic("unclassified access"))
    if access.transfer is None and access.address.owner != access.executing:
        raise AssertionError(access.diagnostic("remote computation"))
    transfer = access.transfer
    if transfer is not None and (
        not transfer.primitive
        or not transfer.directory
        or access.executing not in transfer.members
        or access.address.owner not in transfer.members
        or not 0 < transfer.nbytes <= access.address.nbytes
    ):
        raise AssertionError(access.diagnostic("invalid communication"))


@dataclass(frozen=True)
class Payload:
    shard: int
    version: int
    encoding: str


@dataclass(frozen=True)
class Handoff:
    executing: Core
    payload: Payload
    first_use: int
    last_use: int
    transfer: Transfer | None = None


@dataclass(frozen=True)
class Replica:
    payload: Payload
    ready: int
    reuse: int


def validate_handoffs(accesses, plan, replicas):
    """Compare launch accesses with an independent role plan and producer ledger keyed by Address.

    Keys identify one active role. Use stage-qualified fields for distinct instructions or operands.
    Event ordinals describe happens-before order, with reuse exclusive.
    """
    remaining = dict(plan)
    if not remaining:
        raise AssertionError("empty handoff plan")
    for access in accesses:
        expected = remaining.pop((access.field, access.rank, access.direction), None)
        if expected is None:
            raise AssertionError(access.diagnostic("unexpected or duplicate role"))
        if (expected.transfer is None) != (access.transfer is None):
            raise AssertionError(access.diagnostic("wrong access class"))
        check_physical(access)
        if access.executing != expected.executing:
            raise AssertionError(access.diagnostic("wrong execution placement"))
        replica = replicas.get(access.address)
        if replica is None:
            raise AssertionError(access.diagnostic("unknown allocation, range or layout"))
        for field in ("shard", "version", "encoding"):
            if getattr(replica.payload, field) != getattr(expected.payload, field):
                raise AssertionError(access.diagnostic(f"wrong {field}"))
        if not replica.ready <= expected.first_use <= expected.last_use < replica.reuse:
            raise AssertionError(access.diagnostic("outside replica lifetime"))
        transfer = access.transfer
        if transfer is not None:
            if transfer.directory != expected.transfer.directory:
                raise AssertionError(access.diagnostic("wrong directory order"))
            if (
                transfer != expected.transfer
                or not transfer.primitive
                or access.executing not in transfer.members
                or access.address.owner not in transfer.members
                or not 0 < transfer.nbytes <= access.address.nbytes
                or transfer.ready is None
                or transfer.drain is None
                or transfer.complete is None
                or not replica.ready <= transfer.ready <= expected.first_use
                or not expected.last_use <= transfer.drain <= transfer.complete < replica.reuse
            ):
                raise AssertionError(access.diagnostic("invalid communication"))
    if remaining:
        raise AssertionError(f"missing active roles: {list(remaining)}")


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
    def observe_window(self, worker_id, memory, coreid):
        address = get_window(self, worker_id, memory, coreid)
        key = None
        if coreid is not None:
            device = self._fixed_memory_source_device(worker_id)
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


def remapped_rows(count):
    return tuple(tuple((29 - 7 * block + child) % 30 for block in range(count)) for child in range(4))


def check_endpoint(worker, endpoint, devices, child, core):
    assert (endpoint.child, endpoint.core, endpoint.device_id) == (child, core, devices[child])
    window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
    assert endpoint.address.identity == window.identity
    assert 0 <= endpoint.address.base - window.base <= window.nbytes - endpoint.nbytes


def _check_groups(path, folders, rows, devices, *, die_group):
    records, _, issues = read_records(path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    _, rounds = associate(records, issues)
    assert not issues, issues
    if die_group:
        expected = {
            (devices[c], core, pe, b) for c, row in enumerate(rows) for b, core in enumerate(row) for pe in range(4)
        }
        barriers = [item for item in rounds if item["arrivals"][0]["kind"] == "group"]
        assert len(barriers) == 4
        for item in barriers:
            assert item["complete"] and len(item["arrivals"]) == len(expected)
            assert {
                (a["device_id"], a["core_id"], a["pe_id"], a["block_idx"]) for a in item["arrivals"].values()
            } == expected
        return
    children = set()
    for barrier in rounds:
        first = barrier["arrivals"][0]
        if first["kind"] != "group":
            continue
        child = first["chip_rank"]
        children.add(child)
        assert barrier["complete"] and len(barrier["arrivals"]) == len(rows[child])
        for rank, core in enumerate(rows[child]):
            member = barrier["arrivals"][rank]
            assert (member["device_id"], member["core_id"], member["pe_id"], member["block_idx"]) == (
                devices[child],
                core,
                first["group_id"],
                rank,
            )
    assert children == set(range(4))


def check_launches(config, entry, rows, phases, *, group_devices=None, die_group=False):
    """Match each block and all four PEs to the requested row, including repeated phases."""
    sync = group_devices is not None and os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if config.enable_chip_swimlane != 2 and not sync:
        return
    path = Path(config.output_prefix)
    folders = {}
    for file in dispatch_files(path, "dispatch_identity.json"):
        identity = json.loads(file.read_bytes())
        if identity["callable_digest"] == entry.digest.hex():
            folders[file.parent] = identity["chip_rank"]
    if sync:
        _check_groups(path, list(folders), rows, group_devices, die_group=die_group)
    if config.enable_chip_swimlane != 2:
        return
    observed = Counter()
    for folder, child in folders.items():
        records = json.loads((folder / "chip_swimlane_records.json").read_bytes())
        for task in records["tasks"]:
            count = task["block_num"]
            assert task["sync_start"] == (group_devices is not None)
            actual = sorted(
                (e["block_idx"], e["core_id"], e["pe_id"])
                for e in records["pe_records"]
                if e["task_id"] == task["task_id"] and e["kind"] == "KERNEL_BEGIN"
            )
            assert actual == [(b, rows[child][b], pe) for b in range(count) for pe in range(4)]
            observed[child, count] += 1
    assert observed == Counter((child, count) for child in range(4) for count in phases)


@dataclass(frozen=True)
class Frame:
    """Byte offsets and sizes from the allocator, including its rounded reservation."""

    device: int
    core: int
    role: str
    offset: int
    nbytes: int
    reserved: int
    peak: int
    capacity: int

    def check(self, fields, required, *, alignment=64, granularity=128):
        """Compare frame-relative layout fields with independently required byte counts.

        Each mapping uses field names. The layout gives (offset, size), while required
        describes the active role's reads, writes and necessary ABI storage. Count a
        shared backing region once and check its aliases separately with check_view.
        """
        if alignment <= 0 or granularity <= 0 or self.offset < 0 or self.offset % granularity:
            raise ValueError(f"{self}: invalid alignment")
        if self.nbytes <= 0 or self.reserved != _align(self.nbytes, granularity):
            raise ValueError(f"{self}: invalid reservation")
        if not self.offset + self.reserved <= self.peak <= self.capacity:
            raise ValueError(f"{self}: invalid high water mark")
        extra = fields.keys() - required.keys()
        missing = required.keys() - fields.keys()
        if extra or missing:
            raise ValueError(f"{self}: unused={sorted(extra)}, missing={sorted(missing)}")
        cursor = 0
        for name, (offset, size) in sorted(fields.items(), key=lambda item: item[1][0]):
            if offset != _align(cursor, alignment) or (self.offset + offset) % alignment:
                raise ValueError(f"{self}: gap, overlap or misalignment at {name} offset {offset}")
            if size <= 0 or size != required[name]:
                raise ValueError(f"{self}: {name} reserves {size}, expected {required[name]}")
            cursor = offset + size
        if cursor != self.nbytes:
            raise ValueError(f"{self}: fields end at {cursor}, requested {self.nbytes}")

    def check_view(self, fields, name, offset, size, *, bases=()):
        """Check an actual address range and intermediate bases in Core coordinates."""
        relative, extent = fields[name]
        start = self.offset + relative
        if any(not self.offset <= base < self.offset + self.nbytes for base in bases):
            raise ValueError(f"{self}: intermediate base outside allocation for {name}")
        if size <= 0 or not start <= offset < offset + size <= start + extent:
            raise ValueError(f"{self}: {name} view outside field at {offset} size {size}")


def check_lifetimes(regions):
    """Check distinct backing regions on one Core from first write through last drain, inclusive."""
    active = []
    for name, offset, size, first, last in sorted(regions, key=lambda region: region[3]):
        if offset < 0 or size <= 0 or first > last:
            raise ValueError(f"invalid range or lifetime for {name}")
        active = [entry for entry in active if entry[3] >= first]
        for owner, start, end, drain in active:
            if start < offset + size and offset < end:
                raise ValueError(f"{name} overlaps {owner} at {first}, last reader drains at {drain}")
        active.append((name, offset, offset + size, last))


def _align(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def gm_cursor_lines(source, *, scopes=None):
    """Find GM cursor references in a module or selected top-level SRAM-only scopes."""
    tree = ast.parse(source)
    roots: list[ast.AST] = [tree]
    if scopes is not None:
        roots = [node for node in tree.body if getattr(node, "name", None) in scopes]
        missing = set(scopes) - {getattr(node, "name") for node in roots}
        if missing or not roots:
            raise ValueError(f"missing SRAM scopes: {sorted(missing)}")
    names = {"global_offset", "next_global_offset", "gm_offset", "next_gm_offset", "gm_cursor", "global_cursor"}
    lines = set()
    for root in roots:
        for node in ast.walk(root):
            # Include keyword names, attributes, mapping keys, aliases and property definitions.
            for _, value in ast.iter_fields(node):
                if isinstance(value, str) and value in names:
                    lines.add(node.lineno)
    return sorted(lines)
