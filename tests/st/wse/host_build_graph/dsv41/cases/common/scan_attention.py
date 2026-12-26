# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Audit the submitted L2 edge, SRAM bytes and actual ownership after its last reader."""

import json
import struct
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from simpler.buffer import FixedMemoryAddress
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TensorArgType, get_element_size

from ...common.deployment import FA_GROUPS, LI_GROUPS
from ...common.fixed_global_regions import native_span
from ...common.tensor_transfer import Endpoint
from ...operators.sparse_attn.kernels.orchestration.layout import (
    ALL_STATS,
    COMM_NOTIFY,
    GATHERED_O,
    MAX_NOTIFY,
    OUTPUT,
    PARTIAL_O,
    STAT_SRC,
    STATS_TABLE,
    WORKSPACE_BYTES,
)
from .dispatch_counts import capture_counts, single_dispatch
from .edge_placement import Domain
from .graph_dependencies import assert_front_branch_independence, assert_layer_graph
from .measurement import Segment, grouped_arguments, reconcile
from .native_validation import read, verify_scan_sources
from .resource_audit import check_lifetimes
from .task_barrier import _layer_orders

ABSENT = (1 << 32) - 1
CAPACITY = {128: 31232, 1024: 40448, 8192: 112128, 16384: 194048}


def check_registration(chip):
    children = {chip.child_func_id(i): chip.child(i) for i in range(chip.child_count)}
    assert len(children) == chip.child_count
    for entry, expected in (
        (chip, [D.INOUT] * 30 + [D.IN] * 90 + [D.INOUT]),
        (children[61], [D.INOUT, D.IN] + [D.SCALAR] * 8),
        (children[132], [D.INOUT, D.IN] + [D.SCALAR] * 11),
        (children[130], [D.INOUT, D.IN, D.IN, D.SCALAR]),
        (children[131], [D.INOUT, D.IN, D.SCALAR, D.SCALAR]),
        (children[138], [D.INOUT] + [D.IN] * 5 + [D.SCALAR]),
        (children[134], [D.INOUT] + [D.IN] * 10 + [D.SCALAR] * 2),
    ):
        assert entry.sig_count == len(expected)
        assert [entry.sig(i) for i in range(entry.sig_count)] == expected


def _check_abi(binding, roots, name, calls, tags, scalars):
    """Join the generated decoder to the actual submitted root and original typed fields."""
    for child, (root, task, row) in enumerate(zip(roots, calls, binding.bindings.records[name], strict=True)):
        assert task.tensor_count() == len(row["tensors"]) == len(tags[child]), name
        assert task.scalar_count() == len(row["scalars"]) == scalars[child], name
        assert [int(task.scalar(i)) for i in range(task.scalar_count())] == row["scalars"], name
        for i, field in enumerate(row["tensors"]):
            value = task.tensor(i)
            assert tags[child][i] == task.tag(i) and field["tag"] == task.tag(i).value, (name, i)
            assert tuple(field["shapes"]) == tuple(value.shapes)
            assert tuple(field["strides"]) == tuple(value.strides) and field["dtype"] == int(value.dtype)
            slot = field["window"]
            assert 0 <= slot <= 120 and not field.get("carrier")
            carrier = root.tensor(slot)
            address, size = native_span(carrier)
            start, length = native_span(value)
            assert field["offset"] >= 0 and start == address + field["offset"] and start + length <= address + size
            assert (slot == 120) == bool(field.get("passthrough"))
            if slot == 120:
                assert value == carrier and (tags[child][i] == TensorArgType.INPUT or child == 0)
            elif slot >= 30:
                assert tags[child][i] == TensorArgType.INPUT


def check_root(binding, roots):
    check_registration(binding.layer_program)
    tag = TensorArgType
    pair = [tag.INOUT, tag.INPUT]
    triple = [tag.INOUT, tag.INPUT, tag.INPUT]
    calls = binding.stages["scan_attention"]
    index = calls.producer.index
    for child, task in enumerate(index.arguments["idx_post"]):
        receivers = sum(
            1 << k for (c, k), frame in index.projection.frames.items() if c == child and frame.query is not None
        )
        assert int(task.scalar(11)) == receivers
    for c, root in enumerate(roots):
        assert root.tensor_count() == 121 and root.scalar_count() == 0
        assert [root.tag(i) for i in range(121)] == (
            [tag.INOUT] * 30 + [tag.INPUT] * 90 + [tag.INOUT if c == 0 else tag.INPUT]
        )
        order = [c] + [other for other in range(4) if other != c]
        memory = binding.worker.device_memory(worker_id=c)
        for i in range(120):
            device = binding.device_ids[order[i // 30]]
            window = memory.get_base_addr(deviceid=device, coreid=i % 30)
            _tensor(root.tensor(i), DataType.UINT8, (window.nbytes,), same=window.tensor((1,), DataType.UINT8))
        pool = binding.outputs["main_cache"]["pool"]
        home = memory.get_base_addr(memory="global")
        _tensor(
            root.tensor(120),
            DataType.UINT8,
            pool["shape"],
            same=(home + pool["global_offset"]).tensor(pool["shape"], DataType.UINT8),
        )
    for name, stage, tags, counts in (
        (
            "c2_compress",
            calls.producer.cache.arguments["c2_compress"],
            [pair * 20 + [tag.INOUT] * 9] + [pair * 20] * 3,
            [23] * 4,
        ),
        (
            "k_project",
            calls.producer.cache.arguments["k_project"],
            [pair * 8 + [tag.INOUT] * 24, [], [], []],
            [12, 0, 0, 0],
        ),
        ("idx_weights", index.arguments["idx_weights"], [pair * 20] * 4, [20] * 4),
        ("idx_qb", index.arguments["idx_qb"], [triple * 16] * 4, [6] * 4),
        ("idx_post", index.arguments["idx_post"], [triple * 30] * 4, [12] * 4),
        ("scan", calls.scan.task_args, [([tag.INOUT] + [tag.INPUT] * 5) * 30] * 4, [7] * 4),
        (
            "attention",
            calls.attention.task_args_by_device,
            [([tag.INOUT] + [tag.INPUT] * 3) * 20 + [tag.INPUT]] * 4,
            [19] * 4,
        ),
    ):
        _check_abi(binding, roots, name, stage, tags, counts)


def unpack(words, count):
    assert len(words) == 3
    result = []
    for i, word in enumerate(words):
        live = min(12, max(0, count - 12 * i))
        assert int(word) >> (5 * live) == 0
        result.extend((int(word) >> (5 * j)) & 31 for j in range(live))
    assert len(result) == len(set(result)) == count and max(result) < 30
    return tuple(result)


def _tensor(value, dtype, shape, *, same=None):
    assert tuple(value.shapes) == shape and value.dtype == dtype.value
    step = 1
    for dim, stride in zip(reversed(shape), reversed(value.strides), strict=True):
        assert stride == step
        step *= dim
    size = step * get_element_size(dtype)
    assert value.byte_offset >= 0 and value.byte_offset + size <= value.buffer.nbytes
    assert native_span(value)[1] == size
    if same is not None:
        assert value.buffer == same.buffer and value.byte_offset == same.byte_offset
    return value


def _desc(ep, start=0, count=None):
    assert start >= 0
    count = ep.nbytes - start if count is None else count
    assert count > 0 and start + count <= ep.nbytes
    return (ep.address.base + start, 0, count, ep.device_id, ep.core, 1, 0)


def _bytes(worker, ep, offset, n):
    return read(worker, ep.slice(offset, n), "u1", (n,)).tobytes()


def _packet(worker, ep, offset):
    assert offset % 8 == 0
    return struct.unpack("<QQQIIII", _bytes(worker, ep, offset, 40))


class Ledger:
    def __init__(self, binding):
        self.worker = binding.worker
        self.devices = binding.device_ids
        self.ranges = defaultdict(list)
        self.reserved = defaultdict(int)
        self.allocations = set()
        self.stable = []
        self.initialized = []
        self.batch = id(binding.stages["retrieval"].batch)
        self.writes = []
        self.attention = []
        self.cache_plans = {}
        self.cache_sends = defaultdict(list)

    def window(self, ep):
        assert ep.device_id == self.devices[ep.child]
        window = self.worker.device_memory(worker_id=ep.child).get_base_addr(coreid=ep.core)
        assert 0 <= ep.address.base - window.base <= window.nbytes - ep.nbytes
        return window

    def frame(self, tensor, ep):
        _tensor(tensor, DataType.UINT8, (ep.nbytes,), same=ep.tensor())
        window = self.window(ep)
        identity = tensor.buffer.identity
        assert identity not in self.allocations
        self.allocations.add(identity)
        with self.worker._fixed_memory_lock:
            buffer, origin, offset, reserved = self.worker._fixed_allocations[identity]
            assert not buffer.closed and buffer.nbytes == ep.nbytes
            assert window.identity == origin and ep.address.base == window.base + offset
            assert (
                offset % 128 == 0 and reserved == (ep.nbytes + 127) // 128 * 128 and offset + reserved <= window.nbytes
            )
        self.reserved[f"{ep.device_id}/{ep.core}"] += reserved

    def plan_frame(self, tensor, child, core):
        # The Tensor carries a descriptor. Resolve its live backing allocation
        # before deriving a readable address or checking ownership.
        with self.worker._fixed_memory_lock:
            buffer = self.worker._fixed_allocations[tensor.buffer.identity][0]
            ep = Endpoint(FixedMemoryAddress(buffer), buffer.nbytes, child, core, self.devices[child])
        self.frame(tensor, ep)
        return ep

    def runtime(self, ep, offset, n):
        if n:
            assert 0 <= offset < offset + n <= ep.nbytes
            self.writes.append(
                dict(
                    core=f"{ep.device_id}/{ep.core}",
                    offset=ep.address.base - self.window(ep).base + offset,
                    nbytes=n,
                    owner=repr(ep.address.identity),
                    worker=id(self.worker),
                    batch=self.batch,
                )
            )

    def counters(self, ep, offset, n):
        """Check zero initialization separately from immutable post-run contents."""
        assert 0 <= offset < offset + n <= ep.nbytes
        start = ep.address.base - self.window(ep).base + offset
        site = f"{ep.device_id}/{ep.core}"
        self.ranges[site].append((start, n, "notify"))
        self.initialized.append(
            Segment(
                bytes(n), core=site, offset=start, nbytes=n, owner=repr(ep.address.identity), worker=id(self.worker)
            )
        )

    def static(self, ep, offset, n, label, *, owner=None):
        if n:
            assert offset >= 0 and offset + n <= ep.nbytes
            start = ep.address.base - self.window(ep).base + offset
            site = f"{ep.device_id}/{ep.core}"
            self.ranges[site].append((start, n, label))
            actual = _bytes(self.worker, ep, offset, n)
            self.stable.append(
                Segment(
                    actual,
                    core=site,
                    offset=start,
                    nbytes=n,
                    owner=repr(ep.address.identity if owner is None else owner),
                    worker=id(self.worker),
                )
            )
            return actual
        return b""

    def pages(self, tensor, ep, values, source):
        n = len(values)
        _tensor(tensor, DataType.UINT32, (n,))
        if source is not None:
            assert (source.child, source.core) == (ep.child, ep.core)
            assert tensor.buffer == source.tensor().buffer and native_span(tensor) == (source.address.base, 4 * n)
        else:
            with self.worker._fixed_memory_lock:
                buffer, origin, offset, reserved = self.worker._fixed_allocations[tensor.buffer.identity]
                assert not buffer.closed and buffer.nbytes == 4 * n
            assert origin == self.window(ep).identity and native_span(tensor) == (self.window(ep).base + offset, 4 * n)
            assert tensor.buffer.identity not in self.allocations and reserved == (4 * n + 127) // 128 * 128
            self.allocations.add(tensor.buffer.identity)
            self.reserved[f"{ep.device_id}/{ep.core}"] += reserved
        window = self.window(ep)
        endpoint = Endpoint(window + (native_span(tensor)[0] - window.base), 4 * n, ep.child, ep.core, ep.device_id)
        if source is None:
            assert (
                self.static(endpoint, 0, 4 * n, "metadata", owner=tensor.buffer.identity)
                == np.asarray(values, "<u4").tobytes()
            )
        else:
            np.testing.assert_array_equal(read(self.worker, endpoint, "<u4", (n,)), values)


def _alignment(n, step):
    return ((n + step - 1) // step) * step


def _scratch(ledger, arena, base, capacity, local, merged):
    # Walk the physical C++ fields. Only the local unsorted pass retains raw scores.
    cursor = base
    count = max(local, merged)
    for size, live in (
        (2 * (capacity + 32), 2 * count),
        (4 * (capacity + 32), 4 * count),
        (4 * (capacity + 32), 4 * local),
        (4 * 2080, 4 * min(count, 512)),
        (4 * 2080, 4 * min(local, 512)),
        (4 * 2080, 0),
    ):
        cursor = base + _alignment(cursor - base, 512)
        assert live <= size
        ledger.runtime(arena, cursor, live)
        cursor += size
    ledger.runtime(arena, cursor, 4)
    bins = base + _alignment(cursor + 4 - base, 512)
    ledger.runtime(arena, bins, 2048)
    ledger.runtime(arena, bins + 2048, 4)
    assert bins + 2048 + 512 == base + CAPACITY[capacity]


def _scan_layout(ledger, arena, control, parts, table):
    _, stripe, flags, _, a, b, n, k, N, first, words, _, _ = control[:13]
    merge, root = control[28:30]
    assert merge < 15 and root < 15
    assert (a, b, n, k) == parts[stripe]
    assert bool(flags & 2) == (stripe == merge) and bool(flags & 4) == (stripe == root)
    assert words == ((b + 15) // 16 - a // 16 if n else 0) and first == a // 16
    total = sum(p[3] for p in parts)
    assert control[27] == total and control[30:] == (ABSENT, 0)
    cursor = 128

    def slot(i, size, align=1, label=None):
        nonlocal cursor
        if not size:
            assert control[i] == ABSENT
            return
        cursor = _alignment(cursor, align)
        assert control[i] == cursor
        if label:
            ledger.static(arena, cursor, size, label)
        else:
            live = size
            if i == 26:
                live = 4 * (N + 1)
            elif i in (17, 18) and flags & 256:
                live = (n % 128) * (64 if i == 17 else 4)
            ledger.runtime(arena, cursor, live)
        cursor += size

    header = 2052 if stripe == root else 4 * (N + 1) if stripe == merge else 0
    slot(26, header, 4)
    if stripe == root:
        ledger.static(arena, 128 + 4 * (N + 1), 4 * (512 - N), "padding")
    slot(13, 80 if n else 0, 8, "directory")
    if n and not flags & 128:
        pages = sorted(set(map(int, table[first : first + words])))
        assert control[11] == 128 * len(pages)
        for i, width in enumerate((8192, 512)):
            cursor = _alignment(cursor, 64)
            size = len(pages) * width
            assert _packet(ledger.worker, arena, control[13] + 40 * i) == _desc(arena, cursor, size)
            ledger.runtime(arena, cursor, size)
            cursor += size
    slot(14, 2 * n, 2)
    if stripe != merge:
        slot(15, 4 * k, 4)
        slot(16, 2 * k, 2)
    staged = []
    for j in range(0, n, 128):
        pos = 8 * a + j
        if (
            not flags & 128
            or n - j < 128
            or int(table[(pos + 127) // 128]) * 128 + (pos + 127) % 128
            != int(table[pos // 128]) * 128 + pos % 128 + 127
        ):
            staged.append(j)
    slot(17, 8192 if staged else 0, 64)
    slot(18, 512 if staged else 0, 1)
    assert bool(flags & 256) == (len(staged) == 1 and n % 128 != 0)
    if flags & 256:
        for i, size in ((17, 64), (18, 4)):
            ledger.static(arena, control[i] + (n % 128) * size, (128 - n % 128) * size, "padding")
            assert _bytes(ledger.worker, arena, control[i] + (n % 128) * size, (128 - n % 128) * size) == (
                bytes([0 if i == 17 else 127]) * ((128 - n % 128) * size)
            )
    remote = sum(p[2] > 0 and i != merge for i, p in enumerate(parts))
    assert control[20] == (remote if stripe == merge else 0)
    slot(19, 40 * control[20], 8, "directory")
    slot(21, 40 if stripe == merge and root != merge else 0, 8, "directory")
    slot(22, 4 * total if stripe == merge else 0, 4)
    slot(23, 2 * total if stripe == merge else 0, 2)
    if stripe == merge:
        prefix = sum(p[3] for p in parts[:stripe])
        assert control[15:17] == ((control[22] + 4 * prefix, control[23] + 2 * prefix) if n else (ABSENT, ABSENT))
    need = max(n, total if stripe == merge else 0)
    if need:
        cap = next(c for c in CAPACITY if c >= need)
        assert cap == control[25]
        start = _alignment(cursor, 128)
        assert control[24] == _alignment(arena.address.base + start, 512) - arena.address.base
        cursor = start + CAPACITY[cap] + 384
        _scratch(ledger, arena, control[24], cap, n, total if stripe == merge else 0)
        if stripe == merge and N % 32:
            sentinel = control[24] + _alignment(2 * (cap + 32), 512) + 2 * _alignment(4 * (cap + 32), 512) + 4 * N
            size = 4 * (32 - N % 32)
            ledger.static(arena, sentinel, size, "padding")
            assert _bytes(ledger.worker, arena, sentinel, size) == struct.pack("<I", 0x7FFFFFFF) * (size // 4)
    else:
        assert control[24:26] == (ABSENT, 0)
    assert cursor == arena.nbytes


def _cache_plan(ledger, tensor, arena, control, pages, sources):
    site = arena.child, arena.core
    ep = ledger.plan_frame(tensor, *site)
    head = _bytes(ledger.worker, ep, 0, 16)
    n, notify, threshold, c1_off = struct.unpack_from("<4I", head)
    length = (c1_off - 64) if c1_off else (ep.nbytes - 64)
    raw = ledger.static(ep, 0, length, "directory")
    ledger.counters(ep, length, 64)
    counter = ep.address.base - ledger.window(ep).base + length
    assert length == _alignment(16 + 20 * n, 64)
    assert not any(raw[16 + 20 * n :])
    assert (notify, threshold) == ((counter, len(pages) * 8704) if pages else (0, 0))
    ledger.cache_plans[site] = list(struct.iter_unpack("<5I", raw[16 : 16 + 20 * n]))
    if not pages:
        return
    rank = sorted(ledger.devices).index(arena.device_id) * 30 + arena.core
    start = 0
    while start < len(pages):
        stop = start + 1
        while stop < len(pages) and pages[stop] == pages[stop - 1] + 1:
            stop += 1
        for i, width in enumerate((8192, 512)):
            source = sources[i]
            window = ledger.worker.device_memory(worker_id=source.child).get_base_addr(coreid=source.core)
            src = source.base - window.base + pages[start] * width
            dst = _packet(ledger.worker, arena, control[13] + 40 * i)[0] - ledger.window(arena).base + start * width
            ledger.cache_sends[source.child, source.core].append((rank, src, dst, (stop - start) * width, counter))
        start = stop


def _scan_pages(ledger, task, base, arena, c, cache, replicas, sources):
    table = cache["split_table"]
    core, flags = arena.core, c[2]
    pages = []
    if flags & 1:
        start, n = c[9:11]
        source = None
        if (arena.child, core) in replicas:
            ep = cache["split_pages"]["endpoints"][replicas[arena.child, core]]
            source = ep.slice(4 * start, 4 * n)
        values = table[start : start + n]
        if source is None:
            pages = sorted(set(map(int, values)))
            values = [pages.index(int(value)) for value in values]
        ledger.pages(task.tensor(base + 3), arena, values, source)
    _cache_plan(ledger, task.tensor(base + 5), arena, c, pages, sources)


def _scan(binding, ledger, task, token, v, sites):
    worker = ledger.worker
    stage = binding.stages["retrieval"]
    projected = binding.scan_producer.index.scan_inputs
    cache = binding.outputs["index_cache"]
    table = cache["split_table"]
    replicas = {(ep.child, ep.core): rank for rank, ep in cache["split_pages"]["endpoints"].items()}
    blocks = (v + 7) // 8
    bounds = [blocks * s // 15 for s in range(16)]
    parts = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        n = min(v, 8 * b) - 8 * a
        parts.append((a, b, n, min(512, n)))
    controls = []
    arenas = []
    for s, core in enumerate(sites):
        arena = stage.arenas[token, s]
        arenas.append(arena)
        assert (arena.child, arena.core) == (token // 2, core)
        base = 6 * (15 * (token % 2) + s)
        ledger.frame(task.tensor(base), arena)
        if parts[s][2]:
            q = projected["scan_q"][token, s]
            weight = projected["scan_weights"][token, s]
            for ep in (q, weight):
                assert (ep.device_id, ep.child, ep.core) == (arena.device_id, arena.child, core)
            _tensor(task.tensor(base + 1), DataType.UINT8, (1, 2176), same=q.tensor())
            _tensor(task.tensor(base + 2), DataType.BFLOAT16, (1, 32), same=weight.tensor())
            _tensor(task.tensor(base + 4), DataType.INT32, (1,), same=weight.tensor())
        else:
            assert all((token, s) not in projected[name] for name in ("scan_q", "scan_weights"))
            empty_types = (DataType.UINT8, DataType.BFLOAT16, DataType.UINT32, DataType.INT32)
            for i, dtype in enumerate(empty_types, 1):
                _tensor(task.tensor(base + i), dtype, (1,), same=arena.tensor())
        size = 16 if arena.nbytes == 16 else 128
        ledger.static(arena, 0, size, "control")
        c = struct.unpack("<4I" if size == 16 else "<32I", _bytes(worker, arena, 0, size))
        controls.append(c)
        flags = c[2]
        assert (c[0], c[1], c[3]) == (token, s, v)
        assert flags & ~487 == 0 and bool(flags & 1) == bool(parts[s][2])
        assert bool(flags & 128) == ((arena.child, core) in replicas)
        assert (size == 128) == bool(flags & 7)
        if size == 128:
            assert c[8] == min(v, 512) and c[12] == 0
            if not flags & 1 or flags & 128:
                assert c[11] == cache["split_k"]["shape"][0]
            _scan_layout(ledger, arena, c, parts, table)
        _scan_pages(ledger, task, base, arena, c, cache, replicas, stage.cache_sources.get((token, s)))
    (merge,) = [s for s, c in enumerate(controls) if c[2] & 2]
    (root,) = [s for s, c in enumerate(controls) if c[2] & 4]
    assert sites[root] == binding.scan_producer.layout.slots[token][0][1]
    merger, terminal = arenas[merge], arenas[root]
    address = terminal.address.base + 128
    selected = binding.outputs["selected_positions"][LI_GROUPS[token][0]]
    assert (
        selected.address.base == address
        and selected.nbytes == 2052
        and selected.address.identity == terminal.address.identity
    )
    header = read(worker, selected, "<i4", (513,))
    count = min(v, 512)
    assert header[0] == count and np.all(header[1 + count :] == -1)
    ids = header[1 : 1 + count]
    assert len(set(ids)) == count and np.all((ids >= 0) & (ids < v))
    if count < 512:
        np.testing.assert_array_equal(ids, np.arange(count))
    remote = [s for s, p in enumerate(parts) if p[2] and s != merge]
    for c in controls:
        assert bool(c[2] & 32) == bool(remote) and bool(c[2] & 64) == (merge != root)
        if len(c) > 4:
            assert c[28:30] == (merge, root)
    for i, s in enumerate(remote):
        packet = _packet(worker, merger, controls[merge][19] + 40 * i)
        assert packet == _desc(arenas[s], controls[s][15], 6 * parts[s][3])
    size = 4 * (count + 1)
    if merge != root:
        assert _packet(worker, merger, controls[merge][21]) == _desc(terminal, 128, size)
        assert _bytes(worker, merger, 128, size) == header.tobytes()[:size]
    return dict(
        root=terminal,
        merge=merger,
        parts=parts,
        count=count,
        v=v,
        rounds=2 * bool(remote) + 2 * (merge != root),
        digest=sha256(header.tobytes()).hexdigest(),
    )


def _placement_cost(scan, sites, attention, requested, primary, *, pinned):
    """Enumerate each merger and its local stripe. The largest remaining stripes get the free K/S slots."""
    widths = [max(0, min(128, scan["count"] - 128 * i)) for i in range(4)]
    local = set(range(8)) if scan["root"].child == 0 else set()
    root = scan["root"].core
    rows = [p[2] for p in scan["parts"]]
    takes = [p[3] for p in scan["parts"]]

    def ids(m):
        sources = {root, m}
        if requested is None:
            return sum(sorted(widths, reverse=True)[len(sources.intersection(attention)) :])
        return sum(n for i, n in enumerate(widths, 1) if not sources.intersection((attention[i], attention[i + 5])))

    def fixed(m, s):
        return 6 * (sum(takes) - takes[s]) + 4 * (scan["count"] + 1) * (m != root)

    best = []
    for m in sites:
        room = len(local.intersection(sites) - {m})
        for s, n in enumerate(rows):
            if pinned:
                if sites[s] == m:
                    charged = sum(n for x, n in zip(sites, rows, strict=True) if x not in local)
                    best.append(fixed(m, s) + 68 * charged + 4 * ids(m))
                continue
            other = sorted(rows[:s] + rows[s + 1 :], reverse=True)
            remote = n * (m not in local) + sum(other[room:])
            best.append(fixed(m, s) + 68 * remote + 4 * ids(m))
    m = scan["merge"].core
    moved = sum(n for x, n in zip(sites, rows, strict=True) if x not in local)
    actual = sum(widths[i - 1] for i, x in primary.items() if x not in {root, m})
    cost = fixed(m, sites.index(m)) + 68 * moved + 4 * actual
    assert cost == min(best)
    return cost


def _padding(ledger, ep):
    ledger.runtime(ep, ALL_STATS, COMM_NOTIFY - 64 - ALL_STATS)
    ledger.counters(ep, COMM_NOTIFY - 64, STATS_TABLE - (COMM_NOTIFY - 64))
    ledger.runtime(ep, PARTIAL_O, GATHERED_O - PARTIAL_O)
    for pe in range(4):
        ledger.runtime(ep, 64 + pe * 16384, 8192)
        assert ledger.static(ep, 64 + pe * 16384 + 8192, 8192, "padding") == bytes(8192)


def _verify_input_plans(ledger, task, child, cores, compact, visible):
    """Account for exchange plan allocations in the ledger; omit communication send-list payload audits."""
    row = cores[child]
    helpers = iter(sorted(set(range(30)) - set(row)))
    tensors = {}
    for local, core in enumerate(row):
        tensors[core] = task.tensor(4 * local + 1)
        if local % 5 and (helper := next(helpers, None)) is not None:
            tensors[helper] = task.tensor(4 * local + 2)
    for core, tensor in tensors.items():
        ep = ledger.plan_frame(tensor, child, core)
        size = ep.nbytes - 64
        assert size >= 64 and size % 64 == 0
        ledger.static(ep, 0, size, "directory")
        ledger.counters(ep, size, 64)


def _window_binding(ledger, task, start, arena, lane, reader, extra, window_inputs, unique, original):
    compact, default, remote, exchange = window_inputs
    worker = ledger.worker
    core, child = arena.core, arena.child
    workspace = task.tensor(start)
    if lane:
        if not exchange or start // 4 >= 13:
            _tensor(task.tensor(start + 2), DataType.UINT8, (1,), same=workspace)
        assert arena.nbytes == extra + 40 * reader
    else:
        window = compact["window"]["windows"][child][default[0] if remote else core]
        _tensor(task.tensor(start + 2), DataType.UINT8, (256, 544), same=window)
        assert arena.nbytes == extra + 512 + 4 * len(unique)
        expected = original if not remote else np.array([unique.index(x) if x >= 0 else -1 for x in original], "<i4")
        assert _bytes(worker, arena, extra, 512) == expected.tobytes()
        ledger.static(arena, extra, 512, "input")
        if unique:
            assert _bytes(worker, arena, extra + 512, 4 * len(unique)) == np.asarray(unique, "<i4").tobytes()
            ledger.static(arena, extra + 512, 4 * len(unique), "metadata")
    return workspace


def _attention_members(task, devices, exchange):
    return sorted(
        (device, k)
        for c, device in enumerate(devices)
        for k in (range(30) if exchange else unpack([int(task.scalar(6 + c * 3 + j)) for j in range(3)], 20))
    )


def _attention_table(ledger, endpoints, arena, members, h, lane):
    cohort = endpoints[h * 5 : h * 5 + 5]
    ranks = [4 * members.index((ep.device_id, ep.core)) for ep in cohort]
    records = []
    for ep in cohort:
        base = ep.address.base - ledger.window(ep).base
        records.extend((base + STAT_SRC, 128, base + ALL_STATS, 640, 0, 0, base + MAX_NOTIFY, 3))
    peer = endpoints[(1 - h) * 5 + lane]
    peer_rank = 4 * members.index((peer.device_id, peer.core))
    expected = (*ranks, *records, peer_rank, peer.address.base - ledger.window(peer).base, 0)
    assert ledger.static(arena, STATS_TABLE, PARTIAL_O - STATS_TABLE, "directory") == struct.pack("<48I", *expected)


def _attention_endpoints(ledger, task, allocations, sites, child, t):
    endpoints = []
    for block, core in enumerate(sites):
        i = t * 10 + block
        tensor = task.tensor(4 * i)
        address = allocations[child][i]
        ep = Endpoint(address, address.nbytes, child, core, ledger.devices[child])
        ledger.frame(tensor, ep)
        endpoints.append(ep)
    return endpoints


def _attention(binding, ledger, task, token, scan, sites, roles, inputs, requested):
    worker = ledger.worker
    t = token % 2
    child = token // 2
    compact = binding.stages["front"]["outputs"]
    allocations = binding.stages["attention"]["allocations"]
    exchange = binding.stages["attention"]["exchange"]
    members = _attention_members(task, ledger.devices, exchange)
    main = binding.outputs["main_cache"]
    table = main["table"]
    owners = {(ep.child, ep.core): rank for rank, ep in main["pages"]["endpoints"].items()}
    reader_sites = {scan["merge"].core, scan["root"].core}
    endpoints = _attention_endpoints(ledger, task, allocations, sites, child, t)
    primary = {}
    paired = []
    digests = []
    for block, arena in enumerate(endpoints):
        h, lane = divmod(block, 5)
        i = t * 10 + block
        start = 4 * i
        core = arena.core
        group = FA_GROUPS[2 * token + h]
        default = tuple(owner % 30 for owner in group)
        external = default if requested is None else requested[child][10 * t + 5 * h : 10 * t + 5 * h + 5]
        if requested is not None:
            assert core == external[lane]
        else:
            assert set(sites[5 * h : 5 * h + 5]) == set(default)
        reader = core if core in default else default[0]
        q = compact["query"]["windows"][child][reader]
        if not exchange:
            _tensor(task.tensor(start + 1), DataType.BFLOAT16, (32, 512), same=q)
        root = roles >> (20 + 3 * (2 * t + h)) & 7
        assert root < 5 and sites[5 * h + root] == external[0]
        end = WORKSPACE_BYTES if lane == root else GATHERED_O
        extra = end + 640
        count = min(128, max(0, scan["count"] - 128 * (lane - 1))) if lane else 128
        active = bool(lane and count)
        assert bool((roles >> i) & 1) == active
        half = (roles >> (32 + 4 * t + lane - 1)) & 1 if lane else 0
        if lane and not active:
            assert not half
        reader = active and half == h
        if active:
            paired.append(core)
            choices = sites[lane], sites[lane + 5]
            elected = min((0, 1), key=lambda j: (choices[j] not in reader_sites, (child, choices[j]) not in owners, j))
            assert half == elected
        if reader:
            assert lane not in primary
            primary[lane] = core
        remote = not lane and core not in compact["window"]["windows"][child]
        original = np.asarray(inputs["visible"][token], "<i4")
        unique = list(dict.fromkeys(int(x) for x in original if x >= 0)) if remote else []
        first = 128 * (lane - 1) if lane else 0
        local_id = reader and core in reader_sites
        flags = t + 2 * h + 4 * reader + 8 * root + 64 * remote + 128 * local_id + 256 * first + (scan["v"] << 18)
        pages = (scan["v"] + 127) // 128 if reader else 0
        meta = struct.unpack("<8Q", _bytes(worker, arena, 0, 64))
        assert meta == (1, 1, 2, pages, main["pool"]["shape"][0], count, flags, len(unique))
        ledger.static(arena, 0, 64, "control")
        ledger.static(arena, end, 128, "input")
        ledger.static(arena, end + 128, 512, "metadata")
        assert _bytes(worker, arena, end, 128) == np.asarray(inputs["sink"][32 * h : 32 * h + 32], "<f4").tobytes()
        valid = np.arange(128) < count if lane else original >= 0
        assert _bytes(worker, arena, end + 128, 512) == np.where(valid, 0.0, -np.inf).astype("<f4").tobytes()
        _padding(ledger, arena)
        _attention_table(ledger, endpoints, arena, members, h, lane)
        workspace = _window_binding(
            ledger, task, start, arena, lane, reader, extra, (compact, default, remote, exchange), unique, original
        )
        aliases = [("partial", PARTIAL_O, 131072, 2, 3)]
        if reader:
            source = scan["merge"] if core == scan["merge"].core else scan["root"]
            target = endpoints[5 * (1 - h) + lane]
            assert target.core != core
            assert _packet(worker, arena, extra) == _desc(source, 128, 4 * (scan["count"] + 1))
            ledger.static(arena, extra, 40, "directory")
            site = child, core
            page_source = main["pages"]["endpoints"][owners[site]].slice(0, 4 * pages) if site in owners else None
            ledger.pages(task.tensor(start + 3), arena, table[:pages], page_source)
            if not local_id:
                aliases.append(("ids", PARTIAL_O + 40960, 4 * count, 0, 0))
        else:
            _tensor(task.tensor(start + 3), DataType.UINT32, (1,), same=workspace)
        if active:
            aliases.append(("records", PARTIAL_O, 320 * count, 0, 1))
        if unique:
            aliases.append(("window", PARTIAL_O, 544 * len(unique), 0, 1))
        check_lifetimes(aliases)
        ledger.attention.append(
            dict(
                token=token,
                half=h,
                lane=lane,
                core=core,
                device=arena.device_id,
                window=not lane,
                primary=reader,
                partner=active and not reader,
                peer=sites[5 * (1 - h) + lane] if active else None,
                empty=bool(lane and not active),
                reduction_root=root == lane,
                reduction_member=root != lane,
                wo_source=root == lane,
                rows=count if lane else int(valid.sum()),
            )
        )
        if root == lane:
            ledger.runtime(arena, GATHERED_O, WORKSPACE_BYTES - GATHERED_O)
            output = binding.stages["attention"].output_endpoints[2 * token + h]
            assert _desc(output) == _desc(arena, OUTPUT, 32768)
            assert output.address.identity == arena.address.identity
            packed = binding.stages["wo_input"]["attention"][2 * token + h]
            _tensor(packed.tensor, DataType.BFLOAT16, (32, 512), same=output.tensor())
            digests.append(sha256(_bytes(worker, output, 0, 32768)).hexdigest())
    assert len(digests) == 2 and len(primary) == (scan["count"] + 127) // 128
    return primary, paired, digests


def audit(binding, arguments, inputs, *, placement=None):
    raw = inputs if isinstance(inputs, dict) else vars(inputs)
    ledger = Ledger(binding)
    domain = Domain(binding, raw, placement)
    devices = binding.device_ids
    assert len(arguments) == 4 and tuple(chip.device_id for chip in binding.worker.topology.workers) == devices
    scans, cores, words = [], [], []
    check_root(binding, arguments)
    stage = binding.stages["scan_attention"]
    scan_calls = stage.scan.task_args
    attention_calls = stage.attention.task_args_by_device
    for child, (scan_task, task) in enumerate(zip(scan_calls, attention_calls, strict=True)):
        s = [int(task.scalar(i)) for i in range(19)]
        assert s[:6] == [child, 2, *devices] and 0 <= s[-1] < 1 << 40
        scans.append(unpack([int(scan_task.scalar(i)) for i in range(3)], 30))
        submitted = tuple(unpack(s[6 + 3 * i : 9 + 3 * i], 20) for i in range(4))
        if cores:
            assert cores == submitted
        cores = submitted
        words.append(s[-1])
        if stage.attention["exchange"]:
            _verify_input_plans(
                ledger, task, child, cores, binding.stages["front"]["outputs"], raw["attention"]["visible"]
            )
        assert task.tensor(80) == arguments[child].tensor(120)
    requested = domain.attention_request
    pinned = domain.scan_request is not None
    if pinned:
        assert tuple(scans) == domain.scan_request, "submitted Scan rows differ from the Q or Scan request"
    rounds, pairs, cost, selection, outputs = [], [], [], [], []
    for token in range(8):
        child, index = divmod(token, 2)
        scan_row = scans[child][15 * index : 15 * index + 15]
        attn_row = cores[child][10 * index : 10 * index + 10]
        v = (raw["options"]["index_start"] + token + 1) // 2
        scan = _scan(binding, ledger, scan_calls[child], token, v, scan_row)
        primary, paired, digests = _attention(
            binding, ledger, attention_calls[child], token, scan, attn_row, words[child], raw["attention"], requested
        )
        domain.add(token, scan, scan_row, attn_row, primary)
        cost.append(_placement_cost(scan, scan_row, attn_row, requested, primary, pinned=pinned))
        rounds.append(scan["rounds"])
        pairs.append(paired)
        selection.append(scan["digest"])
        outputs.extend(digests)
    assert len(ledger.cache_plans) == 120
    for site, sends in ledger.cache_plans.items():
        assert sends == ledger.cache_sends[site]
    verify_scan_sources(binding.worker, binding.stages["retrieval"], binding.outputs["index_cache"])
    assert len(ledger.reserved) == 120
    captures = [grouped_arguments(device, task) for device, task in zip(devices, arguments, strict=True)]
    if binding.capture_prefix:
        path = Path(binding.capture_prefix + "-layer")
        path.mkdir(parents=True, exist_ok=True)
        (path / "submitted.json").write_text(json.dumps(captures, indent=2) + "\n")
    return dict(
        physical_costs=domain.finish(),
        scan_rows=scans,
        attention_rows=tuple(tuple(row) + tuple(sorted(set(range(30)) - set(row))) for row in cores)
        if stage.attention["exchange"]
        else cores,
        scan_rounds=rounds,
        paired_cores=pairs,
        placement_bytes=cost,
        selection_sha256=selection,
        attention_sha256=outputs,
        static=ledger.ranges,
        stable=ledger.stable,
        initialized=ledger.initialized,
        expected_writes=ledger.writes,
        attention_roles=ledger.attention,
        argument_hashes=[
            sha256(json.dumps(grouped_arguments(child, task)).encode()).hexdigest()
            for child, task in enumerate(arguments)
        ],
        allocations=len(ledger.allocations),
        allocation_ids=sorted(map(repr, ledger.allocations)),
        reserved=ledger.reserved,
    )


def invocation(binding, path, events):
    """Join the actual submission to all four hardware-local dependency graphs."""
    (submit,) = [row for row in events if row["op"] == "submit"]
    (group,) = [row for row in events if row["op"] == "submit_next_level_group"]
    (wait,) = [row for row in events if row["op"] == "wait"]
    assert wait["handle"] == submit["handle"] and wait["finalized"]
    assert submit["worker"] == id(binding.worker) and any(id(h) == submit["handle"] for h in binding.calls.completed)
    assert submit["start_ns"] <= group["start_ns"] <= group["end_ns"] <= submit["end_ns"] <= wait["start_ns"]
    assert group["workers"] == list(range(4)) and group["arguments"] == binding.scan_audit["argument_hashes"]
    result = []
    for sidecar in sorted(path.rglob("dispatch_identity.json")):
        identity = json.loads(sidecar.read_bytes())
        device = json.loads(sidecar.with_name("wse_sram.json").read_bytes())["device_id"]
        child = binding.device_ids.index(device)
        assert identity["owner_instance_id"] == submit["owner_instance_id"]
        assert identity["run_id"] == submit["run_id"] and identity["callable_digest"] == group["callable_digest"]
        assert identity["group_size"] == 4 and identity["chip_rank"] == identity["group_index"] == child
        assert identity["endpoint_dispatch_id"] > 0 and identity["local_capture_index"] >= 0
        orders = _layer_orders(binding, child)
        tasks = assert_layer_graph(
            json.loads(sidecar.with_name("deps.json").read_bytes()), child, len(orders["post"]), orders=orders
        )
        result.append(dict(device=device, identity=identity, tasks=tasks, arguments=group["arguments"][child]))
    assert len(result) == 4 and len({r["device"] for r in result}) == 4
    for field in ("task_slot", "pipeline_slot", "pipeline_generation"):
        assert len({r["identity"][field] for r in result}) == 1
    return result


def check_capture(binding, events):
    """Count Host calls over the entire native layer. Check real depgen tasks independently on all four Devices."""
    path = Path(binding.capture_prefix + "-layer")
    counts = capture_counts(path)
    ops = Counter(e["op"] for e in events)
    counts.update(host_submissions=ops["submit"], completion_waits=ops["wait"])
    assert ops["submit_next_level_group"] == 1 and ops["submit_next_level"] == 0
    assert single_dispatch(counts, binding.device_ids), counts
    eng = int("engram" in binding.bindings.records)
    expanded = int(binding.stages["attention"]["exchange"])
    expected_blocks = sum(len(row) for child in range(4) for row in _layer_orders(binding, child).values())
    assert counts["tasks"] == 85 + 4 * eng and counts["blocks"] == expected_blocks
    if eng:
        assert counts["by_kernel"]["104"] == dict(role="compute", tasks=4, blocks=80)
    assert counts["unclassified"] == 0
    for kernel, n in (("138", 120), ("134", 80 + 40 * expanded)):
        assert counts["by_kernel"][kernel] == dict(role="compute", tasks=4, blocks=n)
    dispatches = invocation(binding, path, events)
    graphs = [r["tasks"] for r in dispatches]
    front = [assert_front_branch_independence(p) for p in path.rglob("deps.json")]
    assert len(front) == len(graphs) == 4
    submitted = [e["handle"] for e in events if e["op"] == "submit"]
    waited = [e["handle"] for e in events if e["op"] == "wait"]
    assert len(submitted) == 1 and submitted == waited
    (runtime_writes,) = [e["runtime_writes"] for e in events if e["op"] == "submit"]
    assert runtime_writes
    owners = set(binding.scan_audit["allocation_ids"])
    uploads = [e for e in events if e["op"] == "h2d" and e["owner"] in owners]
    static = reconcile(
        uploads,
        binding.scan_audit["static"],
        binding.scan_audit["stable"] + binding.scan_audit["initialized"],
        [w for w in runtime_writes if w["owner"] in owners],
        expected_writes=binding.scan_audit["expected_writes"],
    )
    assert sum(static["nbytes"].values()) == sum(
        size for group in binding.scan_audit["static"].values() for _, size, _ in group
    )
    return dict(
        counts=counts,
        graphs=graphs,
        dispatches=dispatches,
        front=front,
        h2d=static,
        h2d_ns=sum(e["elapsed_ns"] for e in uploads),
        **binding.scan_audit,
    )
