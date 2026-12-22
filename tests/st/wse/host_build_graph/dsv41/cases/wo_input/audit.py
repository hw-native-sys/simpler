# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Decode K26 operands from the submitted Chip arguments or native layer window manifest."""

from collections import Counter
from dataclasses import replace

from simpler.task_interface import DataType, TensorArgType

from ..common.locality import Access, SramLedger, Transfer, check_physical, physical_counts


def _field(address, start, size, dtype, shape, strides):
    assert 0 <= start < start + size <= address.nbytes
    return replace(address, offset=address.offset + start, nbytes=size, dtype=dtype.value, shape=shape, strides=strides)


def audit(binding, calls, records=None):
    """Check local pack loads/stores and the separate shared transfers for all heads."""
    ledger = SramLedger(binding["worker"])
    for source in binding["attention"]:
        ledger.include_borrowed(binding["worker"], source.tensor, source.span)
    accesses, traffic = [], Counter()
    devices = binding["device_ids"]
    assert len(calls) == 4
    for child, args in enumerate(calls):
        if records is None:
            fields = [ledger.resolve(args.tensor(i)) for i in range(args.tensor_count())]
            scalars = [int(args.scalar(i)) for i in range(args.scalar_count())]
            tags = [args.tag(i).value for i in range(args.tensor_count())]
        else:
            record = records[child]
            fields = [ledger.resolve_native(args, t) for t in record["tensors"]]
            scalars = record["scalars"]
            tags = [t["tag"] for t in record["tensors"]]
        assert fields[-30:] == [ledger.resolve(t) for t in binding["plans"][child]]
        assert tags[-30:] == [TensorArgType.INPUT.value] * 30
        fields = fields[:-30]
        tags = tags[:-30]
        assert scalars[:5] == [child, *devices] and len(scalars) == 20
        roots = scalars[6]
        assert scalars[7] == binding["remote"][child]
        assert roots == len(binding["attention"]) and len(fields) == 32 + roots
        assert tags == [TensorArgType.INOUT.value] * 16 + [TensorArgType.INPUT.value] * (16 + roots)
        assert fields[32:] == [ledger.resolve(v.tensor) for v in binding["attention"]]
        for block in range(16):
            rank = block // 8 * 32 + child * 8 + block % 8
            word = scalars[8 + 3 * child + block // 12]
            core = (word >> (5 * (block % 12))) & 31
            executing = (devices[child], core)
            assert (child, core) == binding["placement"][rank]
            arena = fields[block]
            assert (arena.nbytes, arena.offset, arena.dtype) == (80128, 0, DataType.UINT8.value)
            assert arena.allocation == binding["windows"][child][block].identity
            heads = _field(arena, 0, 8192, DataType.BFLOAT16, (8, 512), (512, 1))
            accesses.append(Access("heads", rank, executing, heads, "TLOAD", "read"))
            packet = _field(arena, 8192, 4224, DataType.UINT8, (4224,), (1,))
            accesses.append(Access("packet", rank, executing, packet, "TSTORE", "write"))

            def transfer(name, source, size, order, primitive="wse::alltoallv"):
                sync = Transfer(primitive, (source.owner, executing), order, size)
                assert source.nbytes == size
                accesses.append(Access(name, rank, executing, source, "TLOAD", "read", sync))
                traffic[name] += size

            rotation = fields[16 + block]
            assert rotation == ledger.resolve(binding["rotation"][child][block].tensor)
            assert rotation.shape == (8, 32, 2) and rotation.dtype == DataType.FLOAT32.value
            if scalars[7] & (1 << block):
                transfer("rotation", rotation, 2048, (rank,))
                rotation = _field(arena, 12416, 2048, DataType.FLOAT32, (8, 32, 2), (64, 2, 1))
            accesses.append(Access("rotation", rank, executing, rotation, "TLOAD", "read"))
            if roots:
                order = tuple(range(rank // 32, 16, 2))
                for root in order:
                    source = fields[32 + (root if roots == 16 else 0)]
                    start = (0 if roots == 16 else root * 32768) + (rank % 32) * 1024
                    transfer(
                        "attention", _field(source, start, 1024, DataType.BFLOAT16, (1, 512), (512, 1)), 1024, order
                    )
            order = tuple(range(block // 8 * 8, block // 8 * 8 + 8))
            for index in order:
                transfer(
                    "packet",
                    _field(fields[index], 8192, 4224, DataType.UINT8, (4224,), (1,)),
                    4224,
                    order,
                    "wse::allgather",
                )
            for name, offset, width in (("codes", 12416, 4096), ("scales", 45184, 128)):
                destination = _field(arena, offset, 8 * width, DataType.UINT8, (8, width), (width, 1))
                assert destination == ledger.resolve(binding["operands"][name][rank].tensor)
                accesses.append(Access(name, rank, executing, destination, "TSTORE", "write"))
    for access in accesses:
        check_physical(access)
    counts = physical_counts(accesses)
    assert all(row == (64, 0, 0) for row in counts.values())
    return dict(physical_counts=counts, shared_payload_bytes=dict(traffic))
