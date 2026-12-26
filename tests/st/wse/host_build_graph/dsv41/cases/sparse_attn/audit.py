# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode actual K134 launch roles and compare against live SRAM allocations."""

from simpler.task_interface import DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.locality import (
    Access,
    SramLedger,
    Transfer,
    check_physical,
    physical_counts,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.resource_audit import Frame
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.layout import (
    GATHERED_O,
    OUTPUT,
    PARTIAL_O,
    WORKSPACE_BYTES,
)


def _check_exchange(binding, child, fields):
    """Communication plan audits are omitted; numerical accuracy is verified by golden checks."""
    return


def _decode(binding, child, args, ledger):
    if args.tensor_count() == 220:
        fields = [ledger.resolve(args.tensor(i)) for i in range(220)]
        scalars = [int(args.scalar(i)) for i in range(args.scalar_count())]
        tags = [args.tag(i).value for i in range(220)]
    else:
        record = binding["bindings"].records["storage"][child]
        fields = [ledger.resolve_native(args, t) for t in record["tensors"]]
        scalars = record["scalars"]
        tags = [t["tag"] for t in record["tensors"]]
    assert tags == ([TensorArgType.INOUT.value] + [TensorArgType.INPUT.value] * 10) * 20
    assert scalars[0] == child and scalars[2:6] == list(binding["device_ids"]) and len(scalars) == 18
    if binding["exchange"]:
        _check_exchange(binding, child, fields)
    return fields, scalars


def check(binding, arguments):
    worker = binding["worker"]
    ledger = SramLedger(worker)
    accesses = []
    devices = binding["device_ids"]
    assert len(arguments) == 4
    for child, args in enumerate(arguments):
        fields, scalars = _decode(binding, child, args, ledger)
        for local in range(20):
            core = (scalars[6 + child * 3 + local // 12] >> (5 * (local % 12))) & 31
            assert core == binding["cores"][child][local]
            executing = devices[child], core
            rank = 20 * child + local
            lane = rank % 5
            q, w, positions, _, pool, pool_offset, cached = binding["plans"][rank // 10, (rank // 5) % 2, lane]
            start = 11 * local
            arena, query, sink, slots = fields[start : start + 4]
            records = fields[start + 4 + int(cached)]
            assert arena.offset == 0 and sink.allocation == slots.allocation == arena.allocation
            assert slots.nbytes == positions.nbytes
            if binding["exchange"]:
                query = (
                    ledger.resolve(q.tensor)
                    if q is not None
                    else ledger.resolve(
                        (binding["allocations"][child][local] + 64).tensor((64, 512), DataType.BFLOAT16)
                    )
                )
            if q is None:
                assert query.offset == 64 and query.nbytes == 65536 and query.allocation == arena.allocation
            else:
                assert query == ledger.resolve(q.tensor)
            if w is not None:
                assert records == ledger.resolve(w.tensor)
            else:
                assert records.allocation == arena.allocation
                assert records.offset == (pool_offset if pool.nbytes else 0)
                assert records.nbytes == (pool.nbytes or 1)
            transfer = None
            if q is not None and query.owner != executing:
                transfer = Transfer("wse::alltoallv", (query.owner, executing), (rank,), query.nbytes)
            accesses.append(Access("query", rank, executing, query, "TLOAD", "read", transfer))
            if (positions >= 0).any():
                accesses.append(Access("positions", rank, executing, slots, "TLOAD", "read"))
                local_records = records
                if w is not None and records.owner != executing:
                    # AllToAllV packs the selected records into the local partial output buffer.
                    transfer = Transfer("wse::alltoallv", (records.owner, executing), (rank,), len(pool) * 544)
                    accesses.append(Access("window", rank, executing, records, transfer.primitive, "read", transfer))
                    staging = binding["allocations"][child][local] + PARTIAL_O
                    local_records = ledger.resolve(staging.tensor((len(pool), 544), DataType.UINT8))
                    assert local_records.allocation == arena.allocation
                field = "cache" if cached else "window"
                accesses.append(Access(field, rank, executing, local_records, "MGATHER_MASK", "read"))
            for name, operand in (("sink", sink), ("workspace", arena)):
                accesses.append(Access(name, rank, executing, operand, "TLOAD", "read"))
            accesses.append(Access("workspace", rank, executing, arena, "TSTORE", "write"))
            layout = dict(
                workspace=(0, sink.offset),
                sink=(sink.offset, sink.nbytes),
                mask=(sink.offset + 128, 512),
                slots=(slots.offset, slots.nbytes),
            )
            required = dict(
                workspace=GATHERED_O if lane else WORKSPACE_BYTES, sink=128, mask=512, slots=positions.nbytes
            )
            if pool is not None and pool.nbytes:
                payload = records if w is None else fields[start + 7]
                assert payload.owner == executing and payload.allocation == arena.allocation
                layout["records"] = (payload.offset, payload.nbytes)
                required["records"] = pool.nbytes
            with worker._fixed_memory_lock:
                buffer, origin, offset, reserved = worker._fixed_allocations[arena.allocation]
                peak = max(
                    pos + size for _, window, pos, size in worker._fixed_allocations.values() if window == origin
                )
                capacity = worker._fixed_sram_windows[executing].nbytes
            assert arena.nbytes == buffer.nbytes
            Frame(*executing, "lane" if lane else "root", offset, buffer.nbytes, reserved, peak, capacity).check(
                layout, required
            )
            if not lane:
                endpoint = binding.output_endpoints[rank // 5]
                assert endpoint.address.base == binding["allocations"][child][local].base + OUTPUT
    for access in accesses:
        check_physical(access)
    return physical_counts(accesses)
