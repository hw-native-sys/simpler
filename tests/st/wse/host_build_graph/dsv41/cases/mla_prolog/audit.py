# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check submitted MLA and standalone front operands against live SRAM allocations."""

import struct
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

from simpler.orchestrator import Orchestrator
from simpler.task_interface import DataType

from ...operators.hc_qa.kernels.orchestration.layout import FIELDS as HC
from ...operators.qa_norm.kernels.orchestration.layout import FIELDS as QA
from ...operators.window_qkv.kernels.orchestration.layout import FIELDS as QKV
from ..common.locality import Access, SramLedger, Transfer, check_physical, physical_counts
from ..common.resource_audit import Frame, check_lifetimes


def _core(scalars, start, local):
    return scalars[start + local // 12] >> (5 * (local % 12)) & 31


def _fields(stage, scalars, child):
    base = 7 + 3 * child
    if stage == "hc":
        for i in range(20):
            core = _core(scalars, base, i)
            yield i, core, "hc", 265536
            yield 20 + i, core, "hc_table", 3200
            for j in range(2):
                if scalars[2] & (1 << j):
                    yield 40 + 2 * i + j, core, ("resident_x", "resident_pre_mix")[j], (4096, 128)[j]
    elif stage == "qa":
        for i in range(len(range(child, 10 * scalars[2], 4))):
            core = _core(scalars, 3, i)
            yield i, core, "qa", 704 if scalars[1] else 388
            yield 20 + i, core, "qa_replica", 20480
    elif stage == "qkv":
        for i in range(16):
            yield i, _core(scalars, base, i), "query_projection", 696640
        for i in range(10):
            core = _core(scalars, base + 12, i)
            yield 16 + i, core, "kv_projection", 89152 if i < 8 else 87104
            yield 26 + i, core, "kv_table", 1600
    elif stage == "cache":
        for i in range(8):
            core = _core(scalars, base, i)
            for slot, name, size in ((0, "shard", 136), (28, "sum", 16384), (36, "rotation", 2048), (44, "gamma", 256)):
                yield slot + i, core, name, size
        for i in range(20):
            core = 3 * (i // 2) + i % 2
            yield 8 + i, core, "window", 139264
            yield 52 + i, core, "slots", 32
            yield 72 + i, core, "cache_table", 1280
    else:
        count, size, table = {"hidden": (10, 2048, 80), "qr": (16, 10560, 3200), "query": (20, 32768, 1280)}[stage]
        assert len(scalars) == {"hidden": 12, "qr": 18, "query": 6}[stage]
        for i in range(count):
            core = (
                3 * (i // 2) + i % 2
                if stage == "query"
                else _core(scalars, 9 if stage == "hidden" else 6 + 3 * child, i)
            )
            yield i, core, stage, size
            yield count + i, core, stage + "_table", table


def _validate_allocations(worker):
    regions = defaultdict(list)
    with worker._fixed_memory_lock:
        for buffer, window, offset, reserved in worker._fixed_allocations.values():
            if not buffer.closed:
                regions[window].append((str(buffer.identity), offset, reserved, 0, 1))
    for group in regions.values():
        check_lifetimes(group)


def _check_frame(worker, fields, name, slot):
    arena = fields[slot]
    if name not in (
        "hc",
        "qa",
        "query_projection",
        "kv_projection",
        "window",
        "shard",
        "query",
        "query_table",
        "hidden_table",
        "qr_table",
    ):
        return
    with worker._fixed_memory_lock:
        buffer, origin, offset, reserved = worker._fixed_allocations[arena.allocation]
        end = max(start + size for _, window, start, size in worker._fixed_allocations.values() if window == origin)
        capacity = worker._fixed_sram_windows[arena.owner].nbytes
    frame = Frame(*arena.owner, name, offset, buffer.nbytes, reserved, end, capacity)
    layout = {name: (arena.offset, arena.nbytes)}
    extra = {}
    if name == "hc":
        extra["table"] = fields[20 + slot]
    elif name == "qa":
        source = fields[20 + slot]
        if source.allocation == arena.allocation:
            extra["host_qa"] = source
    elif name == "kv_projection":
        extra["table"] = fields[10 + slot]
    elif name == "window":
        extra["slots"] = fields[44 + slot]
        extra["table"] = fields[64 + slot]
    elif name == "shard":
        extra["gamma"] = fields[44 + slot]
        for key, base in (("kv", 28), ("rotation", 36)):
            source = fields[base + slot]
            if source.allocation == arena.allocation:
                extra[key] = source
    for key, field in extra.items():
        assert field.allocation == arena.allocation
        layout[key] = (field.offset, field.nbytes)
    # The U32 slot array is followed immediately by its 8-byte aligned table.
    frame.check(layout, {k: size for k, (_, size) in layout.items()}, alignment=32 if name == "window" else 64)


def _accesses(worker, ledger, stage, calls, records, devices):
    for child, args in enumerate(calls):
        if records is None:
            scalars = [int(args.scalar(i)) for i in range(args.scalar_count())]
            fields = [ledger.resolve(args.tensor(i)) for i in range(args.tensor_count())]
        else:
            scalars = records[child]["scalars"]
            fields = [ledger.resolve_native(args, t) for t in records[child]["tensors"]]
        assert scalars[0] == child
        for slot, core, name, size in _fields(stage, scalars, child):
            owner = (devices[child], core)
            value = fields[slot]
            assert value.nbytes == size, (name, value, size)
            _check_frame(worker, fields, name, slot)
            if name.startswith("resident"):
                transfer = Transfer("exchange::gather_rows", (value.owner, owner), (slot,), size)
                yield Access(name, slot, owner, value, "TLOAD", "read", transfer)
                continue
            write = name in ("shard", "window", "hidden", "query", "qr")
            yield Access(name, slot, owner, value, "TSTORE" if write else "TLOAD", "write" if write else "read")
            layout = {"hc": HC, "qa": QA, "query_projection": QKV, "kv_projection": QKV}.get(name, {})
            for field, (offset, length) in layout.items():
                kv = field in ("hidden", "kv_codes", "kv_scales", "kv_sum", "kv_rotation", "wkv", "skv")
                if layout is QKV and (kv != (slot >= 16) or (field == "kv_rotation" and slot >= 24)):
                    continue
                if name == "qa" and field == "qr" and not scalars[1]:
                    continue
                assert 0 <= offset < offset + length <= size
                if layout is HC and field == "statistics":
                    assert length == 8 * 128
                    for token in range(8):
                        row = replace(
                            value,
                            offset=value.offset + offset + token * 128,
                            nbytes=26 * 4,
                            dtype=DataType.FLOAT32.value,
                            shape=(26,),
                            strides=(1,),
                        )
                        yield Access("hc.statistics", slot, owner, row, "TSTORE", "write")
                    continue
                part = replace(value, offset=value.offset + offset, nbytes=length)
                write = field in (
                    "y",
                    "norm",
                    "packed",
                    "q",
                    "qscale",
                    "coefficients",
                    "qa",
                    "qr",
                    "qr_codes",
                    "qr_scales",
                    "kv_codes",
                    "kv_scales",
                    "kv_sum",
                    "query",
                    "scratch",
                    "cube_a",
                    "cube_as",
                )
                yield Access(
                    name + "." + field, slot, owner, part, "TSTORE" if write else "TLOAD", "write" if write else "read"
                )


def audit_stage(stage, binding, calls, records=None):
    worker = binding["worker"]
    _validate_allocations(worker)
    ledger = SramLedger(worker)
    if stage == "hc":
        hc = binding.get("hc", binding)
        for rank, pair in enumerate(hc["operands"]):
            child = rank % 4
            for i, source in enumerate(pair):
                if hc["mask"] & (1 << i):
                    ledger.include_borrowed(worker, source, (4096, 128)[i])
                    slot = 40 + 2 * (rank // 4) + i
                    args = calls[child]
                    actual = (
                        ledger.resolve_native(args, records[child]["tensors"][slot])
                        if records
                        else ledger.resolve(args.tensor(slot))
                    )
                    assert actual == ledger.resolve(source), (rank, slot, actual)
    accesses = list(_accesses(worker, ledger, stage, calls, records, binding["device_ids"]))
    assert accesses
    for access in accesses:
        check_physical(access)
    return physical_counts(accesses)


def audit(front, arguments, records=None):
    """Resolve nested window slots before applying each inner argument manifest."""
    nested = front["bindings"]
    manifests = nested.records
    if records is not None:
        assert len(records) == len(arguments) == len(nested.windows)
        for child, record in enumerate(records):
            fields = record["tensors"]
            assert len(fields) == len(nested.windows[child]) == len({f["window"] for f in fields})
            for slot, field in enumerate(fields):
                window = nested.windows[child][slot]
                actual = arguments[child].tensor(field["window"])
                assert field["carrier"] and field["offset"] == 0
                assert actual.buffer.identity == window.identity and actual.byte_offset == 0
                assert actual.shapes == (window.nbytes,) and actual.strides == (1,)
                assert tuple(field["shapes"]) == actual.shapes and tuple(field["strides"]) == actual.strides
                assert field["dtype"] == actual.dtype and field["tag"] == arguments[child].tag(field["window"]).value
        manifests = {
            name: [
                dict(
                    stage,
                    tensors=[dict(t, window=records[c]["tensors"][t["window"]]["window"]) for t in stage["tensors"]],
                )
                for c, stage in enumerate(stages)
            ]
            for name, stages in manifests.items()
        }
    return {name: audit_stage(name, front, arguments, manifest) for name, manifest in manifests.items()}


def verify_tables(front):
    """Read every resident endpoint after execution, including the replay."""
    worker = front["worker"]
    ledger = SramLedger(worker)
    hc, qa, qkv, cache = (front[k] for k in ("hc", "qa", "qkv", "cache"))

    def expected(stage, rows, offset, width, count):
        data = bytearray()
        for rank in range(count):
            child = rank % 4
            core = rows[child][rank // 4]
            address = stage["allocations"][child][core].base + offset
            data += struct.pack("<QQQIIII", address, 0, width, front["device_ids"][child], core, 1, 0)
        return data

    def verify(tables, payload, *, width=None, first=None):
        size = len(payload) if width is None else width
        host = worker.create_buffer(size)
        try:
            for rank, table in enumerate(tables):
                field = ledger.resolve(table)
                assert field.nbytes == size
                device, core = field.owner
                child = front["device_ids"].index(device)
                window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
                start = next(
                    offset
                    for offset, _, identity in ledger.allocations[window.identity]
                    if identity == field.allocation
                )
                worker.copy_from(host, window + (start + field.offset))
                begin = 0 if first is None else first(rank, core)
                assert bytes(host.host_view()) == payload[begin : begin + size], (device, core)
        finally:
            worker.release_buffer(host)

    verify(hc["tables"], expected(hc, hc["cores"], 0, 265536, 80))
    verify(qkv["tables"], expected(qkv, qkv["kv_cores"], QKV["kv_sum"][0], 16384, 40))
    verify(cache["tables"], expected(cache, cache["cores"], 0, 136, 32))
    assert len(front["delivery"]["hidden"][1]) == 40 and len(front["delivery"]["query"][1]) == 80
    verify(
        front["delivery"]["hidden"][1],
        expected(hc, hc["cores"], HC["norm"][0], 1024, 80),
        width=80,
        first=lambda rank, core: 80 * rank,
    )
    verify(front["delivery"]["qr"][1], expected(qa, qa["cores"], QA["qr_codes"][0], 132, 80))
    verify(
        front["delivery"]["query"][1],
        expected(qkv, qkv["query_cores"], QKV["query"][0], 8192, 64),
        width=1280,
        first=lambda rank, core: 1280 * (core % 3),
    )


@contextmanager
def submitted(stage, binding):
    """Inspect the actual four TaskArgs passed to the only grouped submission."""
    submit = Orchestrator.submit_next_level_group
    groups = []

    def observe(orch, handle, args, config, *, workers, **kwargs):
        groups.append((tuple(workers), tuple(args)))
        return submit(orch, handle, args, config, workers=workers, **kwargs)

    with patch.object(Orchestrator, "submit_next_level_group", observe):
        yield
    [(workers, args)] = groups
    assert workers == tuple(range(4)) and len(args) == 4
    if stage == "mla":
        audit(binding, args)
    else:
        audit_stage(stage, binding, args)
