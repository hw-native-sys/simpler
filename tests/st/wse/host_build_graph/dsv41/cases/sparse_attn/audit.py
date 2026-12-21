# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode actual K134 launch roles and compare against live SRAM allocations."""

from simpler.task_interface import TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.locality import (
    Access,
    SramLedger,
    Transfer,
    check_physical,
    physical_counts,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.resource_audit import Frame


def check(binding, arguments):
    worker = binding["worker"]
    ledger = SramLedger(worker)
    accesses = []
    devices = binding["device_ids"]
    assert len(arguments) == 4
    for child, args in enumerate(arguments):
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
        assert scalars[0] == child and scalars[2:6] == list(devices) and len(scalars) == 18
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
            if q is None:
                assert query.offset == 64 and query.nbytes == 65536 and query.allocation == arena.allocation
            else:
                assert query == ledger.resolve(q.tensor)
            if w is not None:
                assert records == ledger.resolve(w.tensor)
            elif pool.nbytes:
                assert records.allocation == arena.allocation and records.offset == pool_offset
            else:
                assert records.allocation == arena.allocation and records.offset == 0 and records.nbytes == 1
            for name, operand in (
                ("query", query),
                ("cache" if cached else "window", records),
                ("sink", sink),
                ("positions", slots),
                ("workspace", arena),
            ):
                if name in ("window", "cache") and pool is not None and not pool.nbytes:
                    continue
                transfer = None
                if operand.owner != executing and (
                    (name == "query" and q is not None) or (name == "window" and w is not None)
                ):
                    nbytes = len(pool) * 544 if name == "window" else operand.nbytes
                    transfer = Transfer("exchange::gather_rows", (operand.owner, executing), (rank,), nbytes)
                accesses.append(
                    Access(
                        name, rank, executing, operand, "TLOAD" if name != "positions" else "scalar", "read", transfer
                    )
                )
            accesses.append(Access("workspace", rank, executing, arena, "TSTORE", "write"))
            layout = dict(
                workspace=(0, sink.offset),
                sink=(sink.offset, sink.nbytes),
                mask=(sink.offset + 128, 512),
                slots=(slots.offset, slots.nbytes),
            )
            required = dict(workspace=328384 if lane else 393920, sink=128, mask=512, slots=positions.nbytes)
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
                assert endpoint.address.base == binding["allocations"][child][local].base + 361152
    for access in accesses:
        check_physical(access)
    return physical_counts(accesses)
