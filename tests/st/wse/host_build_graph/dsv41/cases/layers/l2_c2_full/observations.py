# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Preserve the actual logical inputs and the original physical output storage."""

import json
import struct
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from hashlib import sha256
from inspect import getsourcefile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from simpler.task_interface import DataType, TensorArgType, get_element_size

from ....common.fixed_global_regions import native_span
from ....common.host_binding import same_span
from ....operators.hc_qa.kernels.orchestration.layout import ARENA_BYTES as HC_BYTES
from ....operators.hc_qa.kernels.orchestration.layout import FIELDS as HC_FIELDS
from ...common.golden.numerics import bf16, bf16_bytes
from ...common.measurement import Segment, match_uploads
from ...common.native_validation import read
from ...common.scan_attention import CAPACITY, unpack


def _file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def _records(path, value):
    if isinstance(value, (np.ndarray, np.generic)):
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"{path}: input must have concrete storage")
        yield dict(
            path=path,
            shape=list(array.shape),
            dtype=array.dtype.str,
            bytes=array.nbytes,
            sha256=sha256(array.tobytes()).hexdigest(),
        )
    elif is_dataclass(value):
        for field in fields(value):
            yield from _records(f"{path}.{field.name}", getattr(value, field.name))
    elif isinstance(value, (dict, SimpleNamespace)):
        items = value if isinstance(value, dict) else vars(value)
        for name, item in items.items():
            yield from _records(f"{path}.{name}", item)
    elif isinstance(value, (list, tuple)):
        yield dict(path=path, kind=type(value).__name__, count=len(value))
        for i, item in enumerate(value):
            yield from _records(f"{path}[{i}]", item)
    elif isinstance(value, (str, Path)) and Path(value).is_absolute() and Path(value).exists():
        source = Path(value)
        files = (source,) if source.is_file() else sorted(x for x in source.rglob("*") if x.is_file())
        for entry in files:
            relative = entry.name if entry == source else str(entry.relative_to(source))
            yield dict(path=path, file=relative, **_file(entry))
    elif callable(value):
        # The expert matrix generator is an operand alongside its seeds.
        source = getsourcefile(value)
        assert source is not None
        yield dict(path=path, generator=f"{value.__module__}.{value.__qualname__}", **_file(Path(source)))
    elif isinstance(value, bytes):
        yield dict(path=path, bytes=len(value), sha256=sha256(value).hexdigest())
    else:
        yield dict(path=path, kind=type(value).__name__, value=value)


def input_contract(inputs):
    return list(_records("inputs", inputs))


def owner_storage(work, specs, expected, raw):
    """Write storage in original logical owner order, before any BF16 expansion."""
    records = []
    with (work / "storage.bin").open("wb") as stream:
        for name, ref in expected.items():
            spec = specs[name]
            for i, (owner, ep) in enumerate(zip(spec["owners"], spec["endpoints"], strict=True)):
                payload = raw[name, owner]
                assert ep.nbytes == len(payload)
                records.append(
                    dict(
                        field=name,
                        index=i,
                        owner=owner,
                        shape=list(ref.shape[1:]),
                        storage_dtype=spec["storage_dtype"],
                        offset=stream.tell(),
                        bytes=len(payload),
                        sha256=sha256(payload).hexdigest(),
                        child=ep.child,
                        core=ep.core,
                        device_id=ep.device_id,
                        address=ep.address.base,
                        backing=repr(ep.address.identity),
                    )
                )
                stream.write(payload)
    assert len(raw) == len(records)
    return records


def compare_storage(work, changed, repeated):
    for first, second in zip(changed["owner_storage"], repeated["owner_storage"], strict=True):
        for key in ("field", "index", "owner", "shape", "storage_dtype", "offset", "bytes", "sha256"):
            assert first[key] == second[key], (first["field"], first["owner"], key)
    assert (work / "changed/storage.bin").read_bytes() == (work / "fresh/storage.bin").read_bytes()


def _windows(worker, devices):
    origins = {}
    for child, device in enumerate(devices):
        memory = worker.device_memory(worker_id=child)
        for core in range(30):
            window = memory.get_base_addr(coreid=core)
            origins[window.identity] = f"{device}/{core}", window.nbytes
    assert len(origins) == len(set(origins.values())) == 120
    return origins


def _frame(identity, allocation):
    buf, origin, start, reserved = allocation
    assert identity == buf.identity and not buf.closed and 0 <= start < start + reserved
    assert start % 128 == 0 and reserved == (buf.nbytes + 127) // 128 * 128
    return origin, start, start + buf.nbytes, reserved


def _inventory(worker):
    with worker._fixed_memory_lock:
        return {repr(identity): _frame(identity, record) for identity, record in worker._fixed_allocations.items()}


def _locate(frames, origins):
    resolved = {}
    for owner, (origin, start, end, reserved) in frames.items():
        site, capacity = origins[origin]
        assert start + reserved <= capacity
        resolved[owner] = site, start, end, reserved
    return resolved


def check_initialization(binding, inputs, events, planned, writes, *, scope, edge_owners):
    """Account for the complete layer batch, including static fields outside Scan and FA."""
    worker = binding.worker
    sram, gm = [], []
    for event in events:
        if event["op"] == "h2d":
            assert event["worker"] == id(worker) and event["memory"] in ("sram", "gm")
            (sram if event["memory"] == "sram" else gm).append(event)
    (pool,) = gm
    data = np.ascontiguousarray(inputs.attention["pool"])
    actual = binding.outputs["main_cache"]["pool"]
    assert pool["offset"] == actual["global_offset"]
    assert pool["nbytes"] == data.nbytes == actual["nbytes"]
    assert pool["owner"] == repr(actual["home_tensors"][0].buffer.identity)
    assert pool["sha256"] == sha256(data).hexdigest()
    assert sram and events[len(sram)] is pool and pool["start_ns"] >= sram[-1]["end_ns"]
    assert all(a["end_ns"] <= b["start_ns"] for a, b in zip(sram[:-1], sram[1:], strict=True))
    assert planned
    assert writes
    intervals = defaultdict(list)
    origins = _windows(worker, binding.device_ids)
    for item in (*planned, *writes):
        assert item["worker"] == id(worker) and item["batch"] == id(binding.batch)
        assert item["nbytes"] > 0 and item["offset"] >= 0
        intervals[item["core"]].append((item["offset"], item["offset"] + item["nbytes"], item["owner"]))
    assert len(intervals) == 120
    match_uploads(sram, planned, edge_owners=edge_owners)
    retained = _locate(_inventory(worker), origins)
    roots = {repr(key): value for key, value in origins.items()}
    dynamic, fixed = Counter(), Counter()
    allocations = defaultdict(list)
    for identity, (site, start, _, reserved) in retained.items():
        allocations[site].append((start, start + reserved))
        dynamic[site] += reserved
    touched = set()
    for site, ranges in intervals.items():
        previous = 0
        for start, end, identity in sorted(ranges):
            assert start >= previous, f"overlapping declarations at {site} byte {start}"
            previous = end
            if identity in roots:
                assert site == roots[identity][0] and end <= roots[identity][1]
                assert all(b <= start or end <= a for a, b in allocations[site]), "fixed field overlaps allocation"
                fixed[site] += end - start
            else:
                core, low, high, _ = retained[identity]
                assert core == site and low <= start < end <= high, (identity, site, start, end)
                touched.add(identity)
        previous = 0
        for start, end in sorted(allocations[site]):
            assert start >= previous, "overlapping layer allocations"
            previous = end
    declared = {repr(t.buffer.identity) for t in binding.bindings.allocation_tensors}
    if scope is not None:
        scope.check_frames(binding, origins, retained, intervals, declared)
    assert declared <= retained.keys()
    assert touched == declared, ("undeclared or unused allocation", touched - declared, declared - touched)
    return dict(
        allocations=len(touched),
        reserved=dict(dynamic),
        fixed_bytes=dict(fixed),
        sram_initializers=len(planned),
        edge_owners=sorted(edge_owners),
        edge_initializers=sum(r["owner"] in edge_owners for r in planned),
        edge_h2d=sum(r["owner"] in edge_owners for r in sram),
        sram_h2d=len(sram),
        sram_bytes=sum(r["nbytes"] for r in sram),
        gm_h2d=1,
        gm_bytes=pool["nbytes"],
        runtime_intervals=len(writes),
        runtime_bytes=sum(r["nbytes"] for r in writes),
        zero_calls=sum(r["zero_fill"] for r in planned),
        peak=max(dynamic[k] + fixed[k] for k in intervals),
    )


def _bytes(worker, ep):
    return read(worker, ep, "u1", (ep.nbytes,)).tobytes()


def _table(worker, target, sources):
    raw = _bytes(worker, target)
    assert len(raw) == 40 * len(sources)
    expected = [(ep.address.base, 0, ep.nbytes, ep.device_id, ep.core, 1, 0) for ep in sources]
    assert list(struct.iter_unpack("<QQQIIII", raw)) == expected, "incorrect physical peer table"


def _rank_words(words, ranks, writers):
    assert len(words) == 3 and len(ranks) == 20
    expected = [0, 0, writers << 16]
    for block, rank in enumerate(ranks):
        expected[block // 9] |= rank << (7 * (block % 9))
    assert list(words) == expected, "C2 ranks or writer mask differ from physical roles"


def _projections(binding):
    front = binding.stages["front"]
    producer = binding.scan_producer
    weights = producer.index.delivery
    compression = producer.cache.compressor
    norm = front["hc"]
    ranks = set()
    writers = set()
    for child, tasks in enumerate(compression.arguments):
        order = compression.ranks[child]
        assert tuple(order) == tuple(range(child, 80, 4))
        mask = 0
        for i, rank in enumerate(order):
            core = norm["cores"][child][i]
            assert compression.placement[rank] == weights.placement[rank] == (child, core)
            expected = norm["allocations"][child][core] + 182720
            for task in (tasks, weights.arguments[child]):
                tensor = task.tensor(2 * i + 1)
                assert tensor.buffer.identity == expected.identity and native_span(tensor) == (expected.base, 1024)
                assert tuple(tensor.shapes) == (8, 64) and tuple(tensor.strides) == (64, 1)
            job = compression.roles[rank]
            if 0 <= job.reducer < 64:
                assert job.reducer not in ranks
                ranks.add(job.reducer)
            if 0 <= job.pool < 4:
                assert child == 0 and job.pool not in writers
                writers.add(job.pool)
                mask |= 1 << i
                assert core == (2, 3, 4, 5 if producer.layout.start % 2 else 0)[job.pool]
        _rank_words([int(tasks.scalar(i)) for i in range(20, 23)], order, mask)
        assert mask == compression.writer_masks[child]
    assert writers == set(range(4)) and ranks == set(range(64))
    assert len(weights.partials) == 80 and len(weights.reduced) == 8 and len(weights.tables) == 9
    for name, rank, target, sources in weights.tables:
        if name == "reduction":
            row = (rank - weights.owner) % 80
            assert row < 8
            expected = [ep.slice(128 * row, 128) for ep in weights.partials]
            assert same_span(weights.reduced[row], expected[rank])
        else:
            assert name == "gather" and rank == weights.owner
            expected = weights.reduced[1:]
        assert all(same_span(a, b) for a, b in zip(expected, sources, strict=True))
        _table(binding.worker, target, expected)


def _queries(binding):
    front = binding.stages["front"]["qkv"]
    index = binding.scan_producer.index
    q, w = index.projection, index.delivery
    qr = []
    for rank in range(64):
        child, block = rank % 4, rank // 4
        core = front["query_cores"][child][block]
        raw = front["allocations"][child][core]
        frame = q.frames[child, core]
        assert frame.rank == rank
        qr.append(frame)
        for offset, size, field in ((0, 10240, 1), (10240, 320, 2)):
            actual = index.arguments["idx_qb"][child].tensor(3 * block + field)
            assert actual.buffer.identity == raw.identity and native_span(actual) == (raw.base + offset, size)
    active = {k for k, frame in binding.stages["retrieval"].frames.items() if frame.fragment.rows}
    assert q.tables.keys() == active
    qr_remote = weight_remote = 0
    locations = set()
    for key in sorted(active):
        token, _ = key
        ep = index.scan_inputs["scan_q"][key]
        local = q.frames[ep.child, ep.core]
        assert local.query == key and same_span(ep, local.endpoint("record"))
        locations.add((ep.child, ep.core))
        target, peers = q.tables[key]
        expected = [half.half(token) for half in qr if half is not local]
        assert all(ep.nbytes == 256 for ep in expected)
        qr_remote += 256 * len(expected)
        if local.rank is not None:
            assert same_span(local.half(token), local.endpoint("rope").slice(256 * local.rank, 256))
        weight = w.weight.slice(64 * token, 64)
        dst = index.scan_inputs["scan_weights"][key]
        if (weight.child, weight.core) == (ep.child, ep.core):
            assert same_span(dst, weight)
        else:
            expected.append(weight)
            weight_remote += 64
            assert same_span(dst, local.endpoint("weight_row"))
            assert _bytes(binding.worker, dst) == _bytes(binding.worker, weight)
        assert all(same_span(a, b) for a, b in zip(expected, peers, strict=True))
        _table(binding.worker, target, expected)
    assert len(locations) == len(active)
    assert qr_remote == 256 * (
        64 * len(active) - len(locations.intersection((x.arena.child, x.arena.core) for x in qr))
    )
    assert weight_remote == 64 * (len(active) - bool(locations.intersection(w.placement)))
    return dict(
        qb=64,
        active_post=len(active),
        ordered_q_bytes=qr_remote,
        delivered_weight_bytes=weight_remote,
        reduced_rows=8,
        qr_replicas=64,
    )


def _key_records(binding):
    key = binding.stages["key"]
    comp = binding.stages["compressor"]
    pages = binding.stages["index_cache"]
    assert tuple(key.cores) == tuple(range(8)) and key.rows == 4
    for rank in range(8):
        x = key.fields[rank, "x"]
        part = comp.fields[rank, "latent"]
        assert same_span(x.slice(0, 512), part)
        assert x.address.identity == part.address.identity and x.nbytes == 16384
        assert _bytes(binding.worker, x.slice(512, 15872)) == bytes(15872)
    record = _bytes(binding.worker, key.outputs["records"])
    assert len(record) == 272
    targets = 0
    for row in range(4):
        pos = binding.scan_producer.layout.start // 2 + row
        bank, off = divmod(pos, 128)
        split = 128 * int(pages["split_table"][bank]) + off
        combined = 128 * int(pages["combined_table"][bank]) + off
        block, within = divmod(combined, 8)
        for replica in range(8):
            for n, (name, start, source, width) in enumerate(
                (
                    ("split_k", 64 * split, 0, 64),
                    ("split_s", 4 * split, 64, 4),
                    ("combined_k", 544 * block + 64 * within, 0, 64),
                    ("combined_k", 544 * block + 512 + 4 * within, 64, 4),
                )
            ):
                ep = pages[name]["endpoints"][replica].slice(start, width)
                assert (ep.child, ep.core) == (0, replica)
                assert same_span(ep, key.targets[row][4 * replica + n])
                assert _bytes(binding.worker, ep) == record[68 * row + source : 68 * row + source + width]
                targets += 1
    assert targets == 128
    return targets


def verify_indexer(binding):
    """Validate actual same-graph inputs, ordered pointer tables and every K target."""
    _projections(binding)
    result = _queries(binding)
    return dict(result, k_targets=_key_records(binding), k_rows=4, cache_writers=4)


def submitted_run(worker, handle, events):
    """Use the ID captured by measurement before RunHandle.wait retires it."""
    (submit,) = [event for event in events if event["op"] == "submit"]
    assert submit["worker"] == id(worker) and submit["owner_instance_id"] == worker._owner_instance_id.hex()
    assert submit["handle"] == id(handle) and handle.finalized
    assert type(submit["run_id"]) is int and submit["run_id"] >= 0
    return {field: submit[field] for field in ("worker", "owner_instance_id", "run_id", "handle")}


def distinct_run(layer, control):
    assert type(control) is int and control >= 0 and control != layer["run_id"], "invalid control run ID"


@contextmanager
def capture_x(worker, events, targets):
    """Capture the 80 HC input payloads independently of the Scan and attention transfers."""
    if targets is None:
        yield
        return
    transfer = worker.copy_to

    def record(dst, src, **kwargs):
        previous = events.capture_inputs
        events.capture_inputs = (dst.identity, dst.base + kwargs.get("dst_offset", 0)) in targets
        try:
            return transfer(dst, src, **kwargs)
        finally:
            events.capture_inputs = previous

    with patch.object(worker, "copy_to", record):
        yield


def _x_sites(binding, prepared):
    front = binding.stages["front"]
    hc = front["hc"]
    assert hc["worker"] is front["worker"] is binding.worker
    assert prepared.batch is binding.batch is hc["batch"] is front["batch"]
    assert tuple(hc["device_ids"]) == tuple(binding.device_ids)
    sites = {}
    for child, device in enumerate(binding.device_ids):
        stage = front["bindings"].records["hc"][child]
        root = prepared.tasks[child]
        nested = binding.bindings.records["front"][child]["tensors"]
        words = stage["scalars"]
        assert words[0] == child and (words[2] & 1) == 0 and words[3 + child] == device
        cores = unpack(words[7 + 3 * child : 10 + 3 * child], 20)
        assert cores == tuple(hc["cores"][child])
        for local, core in enumerate(cores):
            rank = child + 4 * local
            allocation = hc["allocations"][child][core]
            arena = stage["tensors"][local]
            field = stage["tensors"][40 + 2 * local]
            assert field["window"] == arena["window"] == child * 30 + core
            assert field["offset"] == arena["offset"] and field["tag"] == TensorArgType.INPUT.value
            assert field["shapes"] == [4096] and field["strides"] == [1] and field["dtype"] == DataType.UINT8.value
            carrier = nested[field["window"]]
            assert carrier["carrier"] and carrier["offset"] == 0 and carrier["window"] == core
            window = binding.worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            tensor = root.tensor(core)
            assert tensor.buffer.identity == window.identity and native_span(tensor) == (window.base, window.nbytes)
            assert allocation.base == window.base + field["offset"] and 0 <= field["offset"] <= window.nbytes - 4096
            raw = hc["operands"][rank][0]
            typed = front["outputs"]["x"]["windows"][child][core]
            assert tuple(typed.shapes) == (8, 4, 64) and tuple(typed.strides) == (256, 64, 1)
            assert DataType(typed.dtype) == DataType.BFLOAT16
            assert raw.buffer.identity == typed.buffer.identity == allocation.identity
            assert native_span(raw) == native_span(typed) == (allocation.base, 4096)
            sites[rank] = dict(
                rank=rank,
                column=64 * rank,
                child=child,
                device_id=device,
                core=core,
                window_base=window.base,
                offset=field["offset"],
                address=allocation.base,
                owner=repr(allocation.identity),
                nbytes=4096,
            )
    assert set(sites) == set(range(80)) and len({r["owner"] for r in sites.values()}) == 80
    return [sites[r] for r in range(80)]


def _check_x_upload(worker, site, event, source):
    rank = site["rank"]
    assert event["op"] == "h2d" and event["worker"] == id(worker) and event["memory"] == "sram"
    assert event["owner"] == site["owner"], f"X rank {rank} allocation"
    assert event["core"] == f"{site['device_id']}/{site['core']}" and event["offset"] == site["offset"], (
        f"X rank {rank} destination"
    )
    assert site["column"] == 64 * rank and site["child"] == rank % 4, f"X rank {rank} column"
    assert event["nbytes"] == site["nbytes"] == len(event.data)
    assert event["sha256"] == sha256(event.data).hexdigest()
    shard = source[:, :, 64 * rank : 64 * (rank + 1)]
    assert event.data == bf16_bytes(shard), f"X rank {rank} payload"
    return dict(site, host_sha256=sha256(shard.tobytes()).hexdigest(), sha256=event["sha256"])


def _reject_changed_x(worker, site, event, source, previous):
    """Use a real last-rank upload and change just one field or input on each copy."""
    meta = dict(event)
    del meta["sha256"]
    bad_bit = event.data[:-1] + bytes([event.data[-1] ^ 1])
    for bad in (bad_bit, previous.data):
        with pytest.raises(AssertionError, match="X rank 79 payload"):
            _check_x_upload(worker, site, Segment(bad, **meta), source)
    for key, error, value in (
        ("offset", "destination", event["offset"] + 128),
        ("core", "destination", f"{site['device_id']}/{(site['core'] + 1) % 30}"),
        ("owner", "allocation", previous["owner"]),
    ):
        with pytest.raises(AssertionError, match="X rank 79 " + error):
            _check_x_upload(worker, site, Segment(event.data, **dict(meta, **{key: value})), source)
    with pytest.raises(AssertionError, match="X rank 79 column"):
        _check_x_upload(worker, dict(site, column=0), event, source)


class XInputs:
    """Follow a single original X through replay, replacement and a fresh Worker."""

    def __init__(self, inputs):
        self.original = inputs.front[0][0].copy()
        assert self.original.shape == (8, 4, 5120) and self.original.dtype == np.dtype("<f4")
        self.changed = bf16(self.original * np.float32(0.875) + np.float32(0.0625))
        self.runs = {}
        self.last_original = None
        self.first_end = None

    def observe(self, name, binding, prepared, inputs, events, begin):
        assert name not in self.runs
        worker = binding.worker
        current = events[begin:]
        source = self.original if name in ("first", "replay") else self.changed
        x = inputs.front[0][0]
        assert (x.shape, x.dtype) == (source.shape, source.dtype) and x.tobytes() == source.tobytes()
        record = submitted_run(worker, prepared.submitted, current)
        record.update(batch=id(binding.batch), input_sha256=sha256(source.tobytes()).hexdigest())
        sites = _x_sites(binding, prepared)
        if name == "replay":
            first = self.runs["first"]
            assert all(event["op"] != "h2d" for event in current)
            # The intervening writer controls can initialize unrelated cache regions.
            protected = {f"{r['device_id']}/{r['core']}": r["offset"] for r in first["shards"]}
            for event in events[self.first_end : begin]:
                if event["op"] == "h2d" and event["core"] in protected:
                    offset = protected[event["core"]]
                    assert event["offset"] + event["nbytes"] <= offset or offset + 4096 <= event["offset"]
            assert all(record[key] == first[key] for key in ("worker", "owner_instance_id", "batch", "input_sha256"))
            assert record["run_id"] != first["run_id"] and record["handle"] != first["handle"]
            for site, old in zip(sites, first["shards"], strict=True):
                assert site.items() <= old.items(), f"replay changed X rank {site['rank']}"
            record.update(reuse="first", h2d_calls=0, h2d_bytes=0)
        else:
            captured = [
                (i, e)
                for i, e in enumerate(current, begin)
                if isinstance(e, Segment) and e["owner"] not in events.edge_owners
            ]
            submit = next(e for e in current if e["op"] == "submit")
            assert all(e["end_ns"] <= submit["start_ns"] for _, e in captured)
            by_owner = {e["owner"]: (i, e) for i, e in captured}
            assert len(captured) == len(by_owner) == 80
            shards = []
            for site in sites:
                index, event = by_owner[site["owner"]]
                shards.append(dict(_check_x_upload(worker, site, event, source), event=index))
            if name == "first":
                self.first_end = len(events)
                self.last_original = by_owner[sites[-1]["owner"]][1]
            if name == "changed":
                actual = by_owner[sites[-1]["owner"]][1]
                _reject_changed_x(worker, sites[-1], actual, source, self.last_original)
            record.update(shards=shards, h2d_calls=len(shards), h2d_bytes=sum(r["nbytes"] for r in shards))
        self.runs[name] = record

    def check(self, old, changed, fresh):
        first, replay, new, other = (self.runs[k] for k in ("first", "replay", "changed", "fresh"))
        assert old.worker is changed.worker and changed.worker is not fresh.worker
        assert old.batch is not changed.batch
        assert first["owner_instance_id"] == new["owner_instance_id"] != other["owner_instance_id"]
        assert len({row["run_id"] for row in (first, replay, new)}) == 3
        assert new["input_sha256"] == other["input_sha256"] != first["input_sha256"]
        for a, b, c in zip(first["shards"], new["shards"], other["shards"], strict=True):
            for key in ("rank", "column", "child", "device_id", "core", "nbytes"):
                assert a[key] == b[key] == c[key], (a["rank"], key)
            for key in ("window_base", "offset", "address"):
                assert a[key] == b[key], (a["rank"], key)
            assert len({a["owner"], b["owner"], c["owner"]}) == 3
            for key in ("host_sha256", "sha256"):
                assert a[key] != b[key] == c[key], (a["rank"], key)


def _root_fields(binding, roots):
    """Resolve concrete fields of the sealed layer and its nested MLA window list."""
    layer = binding.bindings.records
    front = binding.stages["front"]["bindings"].records
    required = {"engram"} if "engram" in binding.stages and not binding.stages["engram"].all_masked else set()
    assert set(layer) == required | {
        "front",
        "c2_compress",
        "k_project",
        "idx_weights",
        "idx_qb",
        "idx_post",
        "scan",
        "attention",
        "wo_input",
        "wo",
        "hc_ffn",
        "gate",
        "ffn",
    }
    assert set(front) == {"hc", "qa", "qkv", "cache", "hidden", "qr", "query"}
    for stages, nested in ((layer, False), (front, True)):
        for name, rows in stages.items():
            for child, row in enumerate(rows):
                for field in row["tensors"]:
                    if field.get("carrier") or field.get("passthrough"):
                        continue
                    slot = field["window"]
                    if nested:
                        carrier = layer["front"][child]["tensors"][slot]
                        assert carrier["carrier"] and carrier["offset"] == 0
                        slot = carrier["window"]
                    tensor = roots[child].tensor(slot)
                    elements = 1 + sum(
                        (dim - 1) * stride for dim, stride in zip(field["shapes"], field["strides"], strict=True)
                    )
                    start = field["offset"]
                    end = start + elements * int(get_element_size(DataType(field["dtype"])))
                    assert 0 <= start < end <= native_span(tensor)[1]
                    yield tensor.buffer.identity, start, end, name


def _frame_roles(binding, origins, frames):
    """A whole window in the root does not establish use of an allocation."""
    sites = defaultdict(list)
    for owner, (site, low, high, _) in frames.items():
        sites[site].append((low, high, owner))
    roles = defaultdict(set)
    tasks = binding.stages["scan_attention"].tasks
    for window, start, end, role in _root_fields(binding, tasks):
        site, _ = origins[window]
        for low, high, owner in sites[site]:
            if start < high and low < end:
                assert low <= start < end <= high, (role, site, start, end, owner)
                roles[owner].add(role)
    # Indirect cache replicas are published through the layer outputs. They do not
    # all appear as direct tensor arguments in the root task.
    for cache, names in (
        (binding.outputs["main_cache"], ("pages",)),
        (binding.outputs["index_cache"], ("split_k", "split_s", "combined_k", "split_pages", "combined_pages")),
    ):
        for name in names:
            field = cache[name]
            field["image"].verify(binding.worker, binding.device_ids, field)
            for ep in field["endpoints"].values():
                owner = repr(ep.address.identity)
                window = binding.worker.device_memory(worker_id=ep.child).get_base_addr(coreid=ep.core)
                start = ep.address.base - window.base
                assert frames[owner][:3] == (f"{ep.device_id}/{ep.core}", start, start + ep.nbytes)
                roles[owner].add(name)
    return roles


def _runs(ranges):
    """Merge adjacent fields only. Overlap was already rejected by the allocation audit."""
    out = []
    for lo, hi in sorted(ranges):
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def _check_frame_payloads(binding, spans, frames):
    # The device HC collective touches exactly 26 FP32 values at a 32-element pitch.
    hc = [(a, a + n) for key, (a, n) in HC_FIELDS.items() if key != "statistics"]
    stats = HC_FIELDS["statistics"][0]
    hc.extend((a, a + 26 * 4) for a in range(stats, stats + 1024, 128))
    hc.append((HC_BYTES, HC_BYTES + 80 * 40))
    for arena in binding.stages["front"]["hc"].arenas:
        owner = repr(arena.identity)
        base = frames[owner][1]
        actual = _runs((a - base, b - base) for a, b in spans[owner])
        assert actual == _runs(hc), f"unplanned HC bytes in {owner}"
    # The existing Gate/FFN audit independently checks each role's required
    # fields and the actual table contents. Also match the declared byte union.
    for name in ("gate", "ffn"):
        for plan in binding.stages[name]["plans"]:
            owner = repr(plan.arena.address.identity)
            base = frames[owner][1]
            actual = _runs((a - base, b - base) for a, b in spans[owner])
            expected = _runs((plan.offsets[k], plan.offsets[k] + n) for k, n in plan.sizes.items() if n)
            assert actual == expected, f"unexpected {name} role payload in {owner}"


def _frame_needs(binding, frames, intervals):
    """Reconstruct rounded live ends, including the aligned Scan Scratch object."""
    spans = defaultdict(list)
    for ranges in intervals.values():
        for start, stop, owner in ranges:
            if owner in frames:
                spans[owner].append((start, stop))
    _check_frame_payloads(binding, spans, frames)
    scan = binding.stages["retrieval"]
    scan_owners = {repr(ep.address.identity) for ep in scan.arenas.values()}
    needs = {}
    for owner, ranges in spans.items():
        base = frames[owner][1]
        last = max(end for _, end in ranges)
        if owner not in scan_owners:
            # Scan has its own control, stripe and Scratch alignment checks.
            merged = _runs(ranges)
            for (_, end), (start, _) in zip(merged, merged[1:]):
                assert start == (end + 63) // 64 * 64, f"unused internal allocation in {owner}"
            assert last == frames[owner][2], f"unused requested tail in {owner}"
        needs[owner] = min(start for start, _ in ranges), last, (last - base + 127) // 128 * 128
    for key, frame in scan.frames.items():
        if not frame.capacity:
            continue
        arena = scan.arenas[key]
        owner = repr(arena.address.identity)
        base = frames[owner][1]
        first, last, _ = needs[owner]
        scratch = frame.offset("scratch")
        # The C++ counter occupies the first four bytes of the final 512-byte block.
        size = CAPACITY[frame.capacity]
        assert last == base + scratch + size - 508
        prefix = max(stop for _, stop in spans[owner] if stop <= base + scratch) - base
        aligned = (prefix + 127) // 128 * 128
        assert arena.address.base + scratch == (arena.address.base + aligned + 511) // 512 * 512
        needs[owner] = first, last, aligned + size + 384
    return needs


def _require_frames(frames, declared, needs, roles):
    for owner, (site, start, end, reserved) in frames.items():
        note = f"{site} offset {start} requested {end - start} reserved {reserved} B {owner}"
        assert owner in declared, "unregistered layer allocation " + note
        assert owner in needs, "unused layer allocation " + note
        assert roles.get(owner), "no submitted layer role " + note
        first, last, required = needs[owner]
        assert start == first and start < last <= end, "uncovered allocation " + note
        assert reserved == required, f"unexpected allocation tail {note} required {required} B"
    assert frames.keys() == declared == needs.keys() == roles.keys(), "layer allocation identities differ"


def _reject_surplus(frames, declared, needs, roles):
    """Change one physical fact on copies of the successful layer inventory."""
    owner = max(frames, key=lambda k: frames[k][1] + frames[k][3])
    site, start, end, reserved = frames[owner]
    extra = site, start + reserved, start + reserved + 128, 128
    larger = {**frames, "extra": extra}
    with pytest.raises(AssertionError, match="unregistered layer allocation .*reserved 128 B"):
        _require_frames(larger, declared, needs, roles)
    with pytest.raises(AssertionError, match="unused layer allocation .*reserved 128 B"):
        _require_frames(larger, declared | {"extra"}, needs, roles)
    with pytest.raises(AssertionError, match="unexpected allocation tail"):
        _require_frames({**frames, owner: (site, start, end + 128, reserved + 128)}, declared, needs, roles)
    with pytest.raises(AssertionError, match="no submitted layer role"):
        _require_frames(frames, declared, needs, {**roles, owner: set()})


def _require_events(events, spans):
    """Each measured success must belong to exactly one independently identified action."""
    covered = {}
    index = 0
    for label, expected in spans.items():
        first = index
        for event in expected:
            if index >= len(events) or events[index] is not event:
                op = events[index]["op"] if index < len(events) else "missing"
                raise AssertionError(f"unaccounted Host action at {index} in {label}: {op}")
            index += 1
        covered[label] = dict(begin=first, end=index, operations=dict(Counter(e["op"] for e in expected)))
    if index != len(events):
        raise AssertionError(f"unaccounted Host action at {index} after layer: {events[index]['op']}")
    return covered


def _reject_extra_events(events, spans):
    """Insert unrelated actions on both sides of the original public layer on detached traces."""
    upload = spans["layer"][0]
    submit, wait = spans["layer"][-2:]
    for boundary in (len(spans["failed_prefix"]), len(events)):
        for extra in ([dict(submit), dict(wait)], [dict(upload)], [dict(wait)]):
            with pytest.raises(AssertionError, match="unaccounted Host action"):
                _require_events([*events[:boundary], *extra, *events[boundary:]], spans)


def _require_submissions(binding, spans, failed):
    layer = spans["layer"]
    assert all(e["op"] == "h2d" for e in layer[:-3]) and layer[-4]["memory"] == "gm"
    assert [e["op"] for e in layer[-3:]] == ["submit_next_level_group", "submit", "wait"]
    calls = [layer]
    if spans["replay"]:
        calls.append(spans["replay"])
        assert [e["op"] for e in calls[1]] == ["submit_next_level_group", "submit", "wait"]
        assert layer[-1]["end_ns"] <= calls[1][-2]["start_ns"]
    assert len(binding.runs) == len(binding.calls.completed) == len(calls)
    assert all(a is b for a, b in zip(binding.runs, binding.calls.completed, strict=True))
    runs = []
    for handle, trace in zip(binding.runs, calls, strict=True):
        group, submit, wait = trace[-3:]
        assert group["workers"] == list(range(4)) and len(group["arguments"]) == 4
        assert group["callable_digest"] == binding.stages["scan_attention"].handle.digest.hex()
        assert submit["start_ns"] <= group["start_ns"] <= group["end_ns"] <= submit["end_ns"] <= wait["start_ns"]
        assert wait["finalized"] and wait["handle"] == submit["handle"]
        runs.append(submitted_run(binding.worker, handle, trace))
    assert len({r["run_id"] for r in runs}) == len(runs)
    for event in failed:
        assert event["op"] == "wait" and event["timed_out"] and not event["finalized"]
        assert any(event["handle"] == row["handle"] for row in runs)
    return runs


class LayerScope:
    """Watch allocations and successful Host actions for one complete public L2 deployment."""

    def __init__(self, worker, events):
        self.worker = worker
        self.prior = _inventory(worker)
        self.issued = {}
        self.events = events
        self.public_begin = len(events)
        self.failed_begin = len(events.failed)
        self.plan_begin = len(events.initializers), len(events.runtime_writes)
        self.controls = []

    @contextmanager
    def observe(self, deploy):
        allocate = self.worker._alloc_fixed_local
        download = self.worker.copy_from
        self.application_reads = 0

        def readback(*args, **kwargs):
            value = download(*args, **kwargs)
            self.application_reads += 1
            return value

        def measured(*args, **kwargs):
            # deploy_checked verifies physical fields after deploy returns.
            # Keep its diagnostic reads outside the application interval.
            with patch.object(self.worker, "copy_from", readback):
                result = deploy(*args, **kwargs)
            assert self.application_reads == 0, "unaccounted layer D2H during deploy"
            return result

        def record(*args, **kwargs):
            addresses = allocate(*args, **kwargs)
            with self.worker._fixed_memory_lock:
                for address in addresses:
                    owner = repr(address.identity)
                    assert owner not in self.issued and owner not in self.prior
                    allocation = self.worker._fixed_allocations[address.identity]
                    self.issued[owner] = _frame(address.identity, allocation)
            return addresses

        with patch.object(self.worker, "_alloc_fixed_local", record):
            yield measured

    def check_frames(self, binding, origins, retained, intervals, declared):
        assert binding.worker is self.worker
        self.binding = binding
        self.origins = origins
        self.live = retained
        self.declared = declared
        self.plan_end = len(self.events.initializers), len(self.events.runtime_writes)
        prior = _locate(self.prior, origins)
        self.previous = prior.keys() & retained.keys()
        assert all(retained[key] == prior[key] for key in self.previous)
        created = _locate(self.issued, origins)
        self.roles = _frame_roles(binding, origins, created)
        self.needs = _frame_needs(binding, created, intervals)
        _require_frames(created, declared, self.needs, self.roles)
        assert retained.keys() - self.previous == created.keys(), "new or prematurely freed layer allocation"
        assert all(retained[key] == value for key, value in created.items())
        _reject_surplus(created, declared, self.needs, self.roles)

    def writer_control(self, cache, initial, events):
        """Recognize the successful disjoint cache write in reject_replay_writes."""
        assert not self.controls
        expected = []
        for name, mib in (
            ("split_k", 64),
            ("split_s", 72),
            ("combined_k", 80),
            ("split_pages", 88),
            ("combined_pages", 89),
        ):
            source = cache[name.replace("_pages", "_table")] if name.endswith("_pages") else initial[name]
            payload = np.ascontiguousarray(source).tobytes()
            for rank in range(8):
                target = cache[name]["endpoints"][rank]
                assert (target.child, target.core) == (1, 20 + rank)
                window = self.worker.device_memory(worker_id=1).get_base_addr(coreid=target.core)
                assert target.address.base == window.base + mib * 1024**2 and target.address.identity == window.identity
                expected.append(
                    dict(
                        op="h2d",
                        worker=id(self.worker),
                        memory="sram",
                        core=f"{target.device_id}/{target.core}",
                        offset=mib * 1024**2,
                        owner=repr(window.identity),
                        nbytes=len(payload),
                        sha256=sha256(payload).hexdigest(),
                    )
                )
        for event, row in zip(events, expected, strict=True):
            assert row.items() <= event.items(), "unexpected control upload"
        self.controls = events

    def finish(self, work, observed):
        created = _locate(self.issued, self.origins)
        _require_frames(created, self.declared, self.needs, self.roles)
        assert self.live == _locate(_inventory(self.worker), self.origins), "allocation inventory changed outside layer"
        spans = dict(
            failed_prefix=observed.get("failed_prefix", []),
            layer=observed["events"],
            writer_control=self.controls,
            replay=observed.get("replay", []),
        )
        assert self.public_begin == len(spans["failed_prefix"])
        assert self.plan_begin == (observed["planned_begin"], observed["runtime_begin"])
        assert self.plan_end == (len(self.events.initializers), len(self.events.runtime_writes))
        assert bool(self.controls) == bool(spans["replay"]) == bool(spans["failed_prefix"])
        assert self.failed_begin == int(bool(spans["failed_prefix"]))
        if self.failed_begin:
            injected = self.events.failed[0]
            assert injected["op"] == "h2d" and "injected SRAM" in injected["error"]
        covered = _require_events(self.events, spans)
        timeouts = self.events.failed[self.failed_begin :]
        runs = _require_submissions(self.binding, spans, timeouts)
        _reject_extra_events(self.events, spans)
        sites = {site: dict(allocations=0, reserved=0) for site, _ in self.origins.values()}
        frames = []
        for owner, (site, start, end, reserved) in created.items():
            sites[site]["allocations"] += 1
            sites[site]["reserved"] += reserved
            first, last, required = self.needs[owner]
            frames.append(
                dict(
                    owner=owner,
                    core=site,
                    offset=start,
                    nbytes=end - start,
                    reserved=reserved,
                    required=required,
                    first=first,
                    end=last,
                    roles=sorted(self.roles[owner]),
                )
            )
        report = dict(
            application_d2h=self.application_reads,
            public_begin=self.public_begin,
            public_end=len(self.events),
            covered=covered,
            runs=runs,
            timeouts=len(timeouts),
            preflight=dict(
                failed_uploads=self.failed_begin, initializers=self.plan_begin[0], runtime_writes=self.plan_begin[1]
            ),
            prior=len(self.prior),
            released=len(self.prior) - len(self.previous),
            retained=len(self.previous),
            sites=sites,
            frames=frames,
        )
        (work / "l2-scope.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
