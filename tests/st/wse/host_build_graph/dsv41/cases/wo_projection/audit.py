# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Recover WO role placement and field extents from submitted arguments."""

import struct
from dataclasses import replace

from simpler.task_interface import TensorArgType

from ...common.tensor_transfer import Endpoint
from ..common.locality import Access, SramLedger, Transfer, check_physical, physical_counts
from ..common.native_validation import read
from ..common.resource_audit import Frame

SHAPES = dict(codes=(8, 4096), scales=(8, 128), wa=(4096, 128), sa=(128, 128), wb=(128, 5120), sb=(5120, 4))


def _frame(worker, arena, role):
    with worker._fixed_memory_lock:
        buffer, origin, offset, reserved = worker._fixed_allocations[arena.allocation]
        peak = max(start + size for _, window, start, size in worker._fixed_allocations.values() if window == origin)
        capacity = worker._fixed_sram_windows[arena.owner].nbytes
    return Frame(*arena.owner, role, offset, buffer.nbytes, reserved, peak, capacity)


def verify_tables(worker, deployment):
    """Check all active table bytes against the ordered producer allocations."""
    expected = [None] * 64
    assert len(deployment["projections"]) == 80
    for slot, rank in enumerate(deployment["projections"]):
        if rank is None:
            continue
        child, core = deployment["placement"][slot]
        base = deployment["windows"][child][slot // 4] + 1024
        expected[rank] = (base.base, 0, 163840, deployment["device_ids"][child], core, 1, 0)
    assert len(deployment["arenas"]) == 80 and None not in expected
    for slot, arena in enumerate(deployment["arenas"]):
        child, core = deployment["placement"][slot]
        base = deployment["windows"][child][slot // 4] + int(arena.shapes[0])
        endpoint = Endpoint(base, 2560, child, core, deployment["device_ids"][child])
        actual = list(struct.iter_unpack("<QQQIIII", read(worker, endpoint, "u1", (2560,))))
        assert actual == expected, f"WO partial directory order or owner at receiver {slot}"


def check(worker, deployment, arguments, *, producer=None, records=None):
    verify_tables(worker, deployment)
    ledger = SramLedger(worker)
    accesses = []
    transfers = 0
    projections = []
    devices = deployment["device_ids"]
    for child, args in enumerate(arguments):
        if records is None:
            fields = [ledger.resolve(args.tensor(i)) for i in range(args.tensor_count())]
            scalars = [int(args.scalar(i)) for i in range(args.scalar_count())]
            tags = [args.tag(i).value for i in range(args.tensor_count())]
        else:
            record = records[child]
            fields = [ledger.resolve_native(args, t) for t in record["tensors"]]
            scalars = record["scalars"]
            tags = [t["tag"] for t in record["tensors"]]
        assert tags == [TensorArgType.INOUT.value] * 20 + [TensorArgType.INPUT.value] * 116
        mask = scalars[8] >> 1
        assert scalars[8] & 1 == int(deployment["exchange"])
        assert not mask >> 20 and mask.bit_count() == 16
        assert not (scalars[6] | scalars[7]) >> 48
        assert scalars[:5] == [child, *devices] and len(scalars) == 21
        for block in range(20):
            slot = 4 * block + child
            core = (scalars[9 + child * 3 + block // 12] >> (5 * (block % 12))) & 31
            executing = (devices[child], core)
            assert deployment["placement"][slot] == (child, core)
            arena, table = fields[block], fields[20 + block]
            assert arena.offset == 0 and arena.allocation == table.allocation and table.offset == arena.nbytes
            assert ledger.resolve(deployment["outputs"][slot].tensor).allocation == arena.allocation
            accesses.append(Access("out", slot, executing, arena, "TSTORE", "write"))
            accesses.append(Access("table", slot, executing, table, "scalar", "read"))
            layout = dict(out=(0, 1024), table=(table.offset, table.nbytes))
            required = dict(out=1024, table=2560)
            if not mask & (1 << block):
                assert deployment["projections"][slot] is None and deployment["operands"][slot] is None
                _frame(worker, arena, "reduction").check(layout, required)
                continue
            selected = (mask & ((1 << block) - 1)).bit_count()
            rank = (scalars[6 + selected // 8] >> (6 * (selected % 8))) & 63
            assert rank == deployment["projections"][slot]
            projections.append(rank)
            layout["partial"] = (1024, 163840)
            required["partial"] = 163840
            accesses.append(Access("partial", rank, executing, arena, "TSTORE", "write"))
            for index, (name, shape) in enumerate(SHAPES.items()):
                source = fields[40 + 6 * selected + index]
                assert source.shape == shape and source.strides == (shape[1], 1)
                size = shape[0] * shape[1]
                assert source.nbytes == size
                if index < 2 and producer is not None:
                    assert source == ledger.resolve(producer["operands"][name][rank].tensor), (
                        name,
                        rank,
                        "wrong shard",
                    )
                    if arena.nbytes > 164864:
                        assert source.owner != executing
                        transfer = Transfer("exchange::gather_input", (source.owner, executing), (rank,), size)
                        accesses.append(Access(name, rank, executing, source, "TLOAD", "read", transfer))
                        transfers += size
                        source = replace(
                            source, owner=executing, allocation=arena.allocation, offset=164864 + index * 32768
                        )
                        accesses.append(Access(name, rank, executing, source, "TSTORE", "write"))
                else:
                    assert source.allocation == arena.allocation
                if source.allocation == arena.allocation:
                    layout[name] = (source.offset, size)
                    required[name] = size
                accesses.append(Access(name, rank, executing, source, "TLOAD", "read"))
            _frame(worker, arena, "projection").check(layout, required)
    assert sorted(projections) == list(range(64))
    if producer is not None:
        sources = {(v.child, v.core) for v in producer["operands"]["codes"]}
        overlap = sources.intersection(deployment["placement"])
        assert len(sources) == 64
        assert transfers == (64 - len(overlap)) * 33792, "WO projection skipped a legal local activation"
    for access in accesses:
        check_physical(access)
    counts = physical_counts(accesses)
    for field, count in counts.items():
        assert count == (80 if field in ("out", "table") else 64, 0, 0)
    return dict(physical_counts=counts, activation_transfer_bytes=transfers, reduce_scatter_bytes=64 * 8 * 5120 * 4)
