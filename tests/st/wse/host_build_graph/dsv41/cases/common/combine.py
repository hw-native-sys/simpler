# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify the layer's submitted Combine arguments, retained operands and publication order."""

import struct
from collections import Counter
from dataclasses import replace

import numpy as np
from simpler.task_interface import DataType, TensorArgType

from ...common.tensor_transfer import Endpoint
from .golden.numerics import bf16_bytes
from .locality import Access, SramLedger, Transfer, check_physical, physical_counts
from .native_validation import read
from .role_frames import _frame


def check_directory(rank, payload, expected):
    """Check each physical source in the kernel's actual operand order."""
    assert len(payload) == 600 and len(expected) == 15, f"Combine rank {rank} directory extent"
    for record, (name, address, length, owner) in zip(struct.iter_unpack("<QQQIIII", payload), expected, strict=True):
        base, published, size, device, core, visible, reserved = record
        field = f"Combine rank {rank} {name}"
        assert (device, core) == owner, f"{field} wrong physical source {(device, core)}, expected {owner}"
        assert base == address, f"{field} wrong shard or offset"
        assert size == length, f"{field} wrong extent"
        assert (published, visible, reserved) == (0, 1, 0), f"{field} invalid SRAM endpoint"


def check_reservation(actual, output_bytes, table, *, host):
    """Account independently for each field and the allocator's final rounding."""
    required = {"x": 4096, "pre_mix": 128, "table": 600}
    fields = {"x": (0, 4096), "pre_mix": (4096, 128), "table": table}
    if output_bytes > 4224:
        required["landing"] = output_bytes - 4224
        fields["landing"] = (4224, output_bytes - 4224)
    if host:
        required["remote"] = 3072
        fields["remote"] = (output_bytes, 3072)
    actual.check(fields, required)


def _bytes(worker, ep):
    return read(worker, ep, "u1", (ep.nbytes,)).tobytes()


def _packed(worker, stages):
    """Recover packed origin order from the actual dispatch records and complete Down rows."""
    gate, ffn = stages["gate"], stages["ffn"]
    capacity = gate["capacity"]
    assert ffn["capacity"] == capacity and ffn["keep_down_shards"]
    packed = []
    for slot, root in enumerate((0, 30, 60, 90)):
        origins = gate["plans"][root].endpoint("dispatch").slice(capacity * 5280, 8 + capacity * 8)
        raw = _bytes(worker, origins)
        count = int.from_bytes(raw[:8], "little")
        assert count <= capacity, f"Combine slot {slot} dispatch count"
        indices = np.frombuffer(raw, "<u4", count=2 * count, offset=8).reshape(count, 2)
        rows = np.flatnonzero(indices[:, 0] == 0)
        tokens = indices[rows, 1]
        np.testing.assert_array_equal(np.sort(tokens), np.arange(8), err_msg=f"Combine slot {slot} local origins")
        ordered = rows[np.argsort(tokens)]
        members = range(80, 120) if slot == 3 else range(80)
        shards = []
        for rank in members:
            plan = ffn["plans"][rank]
            source = plan.endpoint(f"{slot}_local")
            result = plan.endpoint(f"{slot}_packed")
            width = 128 if slot == 3 else 64
            values = read(worker, source, "<u2", (capacity, width))
            np.testing.assert_array_equal(
                read(worker, result, "<u2", (8, width)), values[ordered], err_msg=f"Combine slot {slot} rank {rank}"
            )
            shards.append(result)
        packed.append(shards)
    return packed


def _replicas(worker, stages):
    gate = stages["gate"]
    selection = tuple(gate["plans"][r].endpoint("selection") for r in gate["scores"][:8])
    expected = b"".join(_bytes(worker, ep) for ep in selection)
    selected = {}
    for root in (0, 30, 60):
        ep = gate["plans"][root].endpoint("selected")
        assert _bytes(worker, ep) == expected, f"Combine stale Gate replica at root {root}"
        selected[ep.device_id, ep.core] = ep
    hc = stages["hc_ffn"]["outputs"]
    coefficients = hc["ffn_coeff"]
    reference = _bytes(worker, coefficients[0])
    by_site = {}
    for rank, ep in enumerate(coefficients):
        assert _bytes(worker, ep) == reference, f"Combine stale coefficient replica at rank {rank}"
        by_site[ep.device_id, ep.core] = ep
    assert len(selected) == 3 and len(by_site) == 80
    mix = np.frombuffer(reference, "<u4").reshape(8, 24)[:, :4].tobytes()
    return selection, selected, by_site, mix


def _receiver(layer, ledger, root, child, core, *, host):
    rank = core * 4 + child
    call = layer.stages["combine"].arguments[child]
    record = layer.bindings.records["combine"][child]
    assert record["scalars"] == [child, *layer.device_ids, 4]
    assert len(record["tensors"]) == call.tensor_count() == 70
    assert [call.scalar(i) for i in range(call.scalar_count())] == record["scalars"]
    views = []
    for index, tag in enumerate((TensorArgType.INOUT, TensorArgType.INPUT), start=2 * core):
        desc = record["tensors"][index]
        assert desc["tag"] == tag.value and call.tag(index) == tag
        view = ledger.resolve_native(root, desc)
        assert view == ledger.resolve(call.tensor(index)), f"Combine rank {rank} actual argument differs"
        assert view.owner == (layer.device_ids[child], core), f"Combine rank {rank} executes on another Core"
        assert view.dtype == DataType.UINT8.value and view.strides == (1,) and view.shape == (view.nbytes,)
        views.append(view)
    frame, table = views
    assert frame.offset == 0 and frame.allocation == table.allocation
    actual = _frame(layer.worker, frame, f"Combine {rank}")
    check_reservation(actual, frame.nbytes, (table.offset, table.nbytes), host=host)
    for name, offset, length in (("x", 0, 4096), ("pre_mix", 4096, 128)):
        ep = layer.outputs[name][rank]
        assert (ep.child, ep.core, ep.device_id) == (child, core, layer.device_ids[child])
        assert ledger.resolve(ep.tensor()) == replace(frame, offset=offset, nbytes=length, shape=(length,))
        assert ep == layer.stages["combine"].outputs[name][rank]
    return frame, table, actual.reserved


def _audit_sources(ledger, frame, base, rank, raw, sources, sel_root, traffic, accesses):
    expected = []
    cursor = (4224 + 63) & ~63
    sel_cursor = None
    sel_src = ledger.resolve(sel_root.tensor())
    assert sel_src.owner == (sel_root.device_id, sel_root.core), "Combine selection root unexpected physical source"
    for index, (name, ep) in enumerate(sources):
        if name.startswith("selection"):
            token = int(name.removeprefix("selection"))
            if sel_cursor is None:
                sel_cursor = cursor
                cursor = (cursor + 8 * 48 + 63) & ~63
            if sel_src.owner != frame.owner:
                traffic[name] += 48
                transfer = Transfer("wse::broadcast", (sel_src.owner, frame.owner), (index,), 48)
                accesses.append(Access(name, rank, frame.owner, sel_src, "DMA", "read", transfer))
            expected.append((name, base + sel_cursor + 48 * token, 48, frame.owner))
            accesses.append(Access(name, rank, frame.owner, frame, "local operand", "read"))
            continue
        source = ledger.resolve(ep.tensor())
        assert source.owner == (ep.device_id, ep.core), f"Combine {name} unexpected physical source"
        if source.owner != frame.owner:
            size = 1024 if name == "packed3" else ep.nbytes
            traffic[name] += size
            transfer = Transfer("wse::alltoallv", (source.owner, frame.owner), (index,), size)
            accesses.append(Access(name, rank, frame.owner, source, "DMA", "read", transfer))
            expected.append((name, base + cursor, size, frame.owner))
            cursor = (cursor + size + 63) & ~63
            source = frame
        else:
            expected.append((name, ep.address.base, ep.nbytes, source.owner))
        accesses.append(Access(name, rank, frame.owner, source, "local operand", "read"))
    assert cursor == frame.nbytes, f"Combine rank {rank} landing extent"
    check_directory(rank, raw, expected)
    return expected


def verify_combine(layer, remote, roots=None):
    """Use the saved grouped call for retired predecessors of a resident chain."""
    worker, stages = layer.worker, layer.stages
    ledger = SramLedger(worker)
    if roots is None:
        roots = layer.bindings.arguments()
    assert len(roots) == len(layer.device_ids) == len(layer.bindings.records["combine"]) == 4
    assert all(len(layer.outputs[name]) == 80 for name in ("x", "pre_mix"))
    packed = _packed(worker, stages)
    selection, selected, coefficients, mix = _replicas(worker, stages)
    hc = stages["hc_ffn"]["outputs"]
    host = isinstance(remote, np.ndarray)
    if not host:
        for ep in remote:
            ledger.include_borrowed(worker, ep.tensor(), ep.nbytes)
    sel_root = stages["gate"]["plans"][0].endpoint("selected")
    accesses, traffic, reserved = [], Counter(), 0
    for rank in range(80):
        core, child = divmod(rank, 4)
        site = layer.device_ids[child], core
        frame, table, size = _receiver(layer, ledger, roots[child], child, core, host=host)
        reserved += size
        x = layer.outputs["x"][rank]
        directory = Endpoint(x.address + table.offset, 600, child, core, site[0])
        assert ledger.resolve(directory.tensor()) == table
        assert _bytes(worker, layer.outputs["pre_mix"][rank]) == mix, f"Combine pre_mix rank {rank}"
        sources = [(f"packed{i}", packed[i][rank if i < 3 else rank // 2]) for i in range(4)]
        for token, ep in enumerate(selection):
            if site in selected and (ep.device_id, ep.core) != site:
                ep = selected[site].slice(48 * token, 48)
            sources.append((f"selection{token}", ep))
        sources.append(("post_z", hc["post_z"][rank]))
        sources.append(("ffn_coeff", coefficients.get(site, hc["ffn_coeff"][rank])))
        if host:
            expert = Endpoint(x.address + frame.nbytes, 3072, child, core, site[0])
            values = remote[:, :, rank * 64 : rank * 64 + 64]
            expected = values.astype("<u2").tobytes() if values.dtype.str.endswith("u2") else bf16_bytes(values)
            assert _bytes(worker, expert) == expected, f"Combine EP return rank {rank}"
        else:
            expert = remote[rank]
        sources.append(("remote", expert))
        expected = _audit_sources(
            ledger, frame, x.address.base, rank, _bytes(worker, directory), sources, sel_root, traffic, accesses
        )
        _, shared_addr, shared_size, _ = expected[3]
        if shared_size == 1024:
            shared = Endpoint(x.address + (shared_addr - x.address.base), 1024, child, core, site[0])
            column = rank % 2 * 64
            np.testing.assert_array_equal(
                read(worker, shared, "<u2", (8, 64)),
                read(worker, packed[3][rank // 2], "<u2", (8, 128))[:, column : column + 64],
                err_msg=f"Combine shared shard rank {rank}",
            )
        accesses.append(Access("directory", rank, site, table, "metadata", "read"))
        accesses.append(Access("output", rank, site, frame, "TSTORE", "write"))
    for access in accesses:
        check_physical(access)
    counts = physical_counts(accesses)
    assert all(count == (80, 0, 0) for count in counts.values())
    return dict(physical_counts=counts, shared_payload_bytes=dict(traffic), reserved=reserved)
