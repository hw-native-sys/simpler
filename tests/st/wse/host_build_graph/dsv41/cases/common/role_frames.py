# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Decode actual launch frames and retained SRAM tables after the final wait."""

import struct
from collections import Counter
from dataclasses import replace

from simpler.task_interface import DataType, TensorArgType

from .locality import Access, SramLedger, Transfer, check_physical, physical_counts
from .native_validation import read
from .resource_audit import Frame


def _frame(worker, arena, role):
    with worker._fixed_memory_lock:
        buffer, origin, offset, reserved = worker._fixed_allocations[arena.allocation]
        peak = max(start + size for _, window, start, size in worker._fixed_allocations.values() if window == origin)
        capacity = worker._fixed_sram_windows[arena.owner].nbytes
    return Frame(*arena.owner, role, offset, buffer.nbytes, reserved, peak, capacity)


class Audit:
    def __init__(self, binding):
        self.binding = binding
        self.worker = binding["worker"]
        self.ledger = SramLedger(self.worker)
        self.accesses = []
        self.traffic = Counter()
        self.reserved = 0

    def blocks(self, calls, records):
        devices = self.binding["device_ids"]
        assert len(calls) == 4
        seen = set()
        for child, args in enumerate(calls):
            if records is None:
                fields = [self.ledger.resolve(args.tensor(i)) for i in range(args.tensor_count())]
                tags = [args.tag(i).value for i in range(args.tensor_count())]
                scalars = [int(args.scalar(i)) for i in range(args.scalar_count())]
            else:
                record = records[child]
                fields = [self.ledger.resolve_native(args, t) for t in record["tensors"]]
                tags = [t["tag"] for t in record["tensors"]]
                scalars = record["scalars"]
            assert tags == [TensorArgType.INOUT.value] * 30
            assert len(scalars) == 128 and scalars[:5] == [child, *devices]
            assert scalars[6] == self.binding["capacity"]
            for rank, word in enumerate(scalars[8:]):
                owner, core = divmod(word & 255, 30)
                if owner != child:
                    continue
                assert rank not in seen
                seen.add(rank)
                self.rank = rank
                self.plan = self.binding["plans"][rank]
                self.executing = (devices[child], core)
                self.arena = fields[core]
                assert self.arena.owner == self.executing and self.arena == self.ledger.resolve(
                    self.plan.arena.tensor()
                )
                assert self.arena.dtype == DataType.UINT8.value and self.arena.strides == (1,)
                self.checked = set()
                yield rank, word
                assert self.checked == set(self.plan.tables)
        assert len(seen) == 120

    def check(self, required, writes):
        p = self.plan
        offsets = read(self.worker, p.endpoint("header"), "<u4", (len(p.fields),))
        assert offsets.tolist() == [p.offsets.get(k, 0) for k in p.fields]
        fields = {k: (p.offsets[k], n) for k, n in p.sizes.items()}
        frame = _frame(self.worker, self.arena, str(self.rank))
        frame.check(fields, required)
        self.reserved += frame.reserved
        for key, (start, n) in fields.items():
            address = replace(self.arena, offset=start, nbytes=n, shape=(n,))
            assert address == self.ledger.resolve(p.endpoint(key).tensor())
            if key in writes:
                self.accesses.append(Access(key, self.rank, self.executing, address, "destination", "write"))
            else:
                self.accesses.append(
                    Access(
                        key,
                        self.rank,
                        self.executing,
                        address,
                        "metadata" if key in p.tables or key == "header" else "operand",
                        "read",
                    )
                )

    def table(self, name, sources):
        ep = self.plan.endpoint(name)
        raw = read(self.worker, ep, "u1", (ep.nbytes,))
        rows = list(struct.iter_unpack("<QQQIIII", raw))
        assert len(rows) == len(sources)
        for row, source in zip(rows, sources, strict=True):
            if callable(source.tensor):
                base = source.address.base
                address = self.ledger.resolve(source.tensor())
            else:
                base = source.base
                address = self.ledger.resolve(source.tensor)
            assert row == (base, 0, address.nbytes, *address.owner, 1, 0)
        self.checked.add(name)

    def input(self, name, source, landing):
        address = self.ledger.resolve(source.tensor)
        transfer = None
        if address.owner != self.executing:
            self.traffic[name] += address.nbytes
            transfer = Transfer("platform::alltoallv", (address.owner, self.executing), (self.rank,), address.nbytes)
            self.accesses.append(Access(name, self.rank, self.executing, address, "DMA", "read", transfer))
            address = self.ledger.resolve(self.plan.endpoint(landing).tensor())
            assert address.nbytes == source.nbytes
        self.accesses.append(Access(name, self.rank, self.executing, address, "local operand", "read"))
        return transfer is not None

    def result(self):
        for access in self.accesses:
            check_physical(access)
        return dict(
            physical_counts=physical_counts(self.accesses),
            shared_payload_bytes=dict(self.traffic),
            reserved=self.reserved,
        )
