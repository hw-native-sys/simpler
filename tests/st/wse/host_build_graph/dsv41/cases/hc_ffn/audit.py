# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Decode K234 launch ownership and local operands from submitted arguments."""

from collections import Counter
from dataclasses import replace

from simpler.task_interface import DataType as DT
from simpler.task_interface import TensorArgType as T

from ...operators.hc_ffn.kernels.orchestration import layout as L
from ..common.locality import Access, SramLedger, Transfer, check_physical, physical_counts


def audit(binding, calls, records=None, *, ledger=None):
    if ledger is None:
        ledger = SramLedger(binding["worker"])
    accesses, traffic = [], Counter()
    devices = binding["device_ids"]
    assert len(calls) == 4
    seen = set()
    for child, args in enumerate(calls):
        if records is None:
            fields = [ledger.resolve(args.tensor(i)) for i in range(args.tensor_count())]
            tags = [args.tag(i).value for i in range(args.tensor_count())]
            scalars = [int(args.scalar(i)) for i in range(args.scalar_count())]
        else:
            record = records[child]
            fields = [ledger.resolve_native(args, t) for t in record["tensors"]]
            tags = [t["tag"] for t in record["tensors"]]
            scalars = record["scalars"]
        assert scalars[:5] == [child, *devices] and len(scalars) == 86
        assert tags == [T.INOUT.value] * 40 + [T.INPUT.value] * 60
        block = 0
        for rank, word in enumerate(scalars[6:]):
            assert word >> 32 == binding["workspace"][binding["placement"][rank]].offset
            owner, core = divmod(word & 255, 30)
            assert (owner, core) == binding["placement"][rank]
            if owner != child:
                continue
            executing = (devices[owner], core)
            assert executing not in seen
            seen.add(executing)
            frame = fields[block]
            reserved = ledger.resolve(binding["rank_frames"][rank])
            assert frame.allocation == reserved.allocation and frame.offset == 0 and frame.owner == executing
            assert frame.dtype == DT.UINT8.value and frame.strides == (1,)
            assert frame.nbytes == binding["frame_bytes"]
            workspace = fields[20 + block]
            assert workspace == ledger.resolve(binding["workspace"][owner, core].tensor)
            landing = workspace.offset + 64 + 1024  # Statistics precede the three activation slots.
            host = frame.nbytes
            for i, (name, size, shape, strides, dtype) in enumerate(
                (
                    ("residual", 4096, (8, 4, 64), (256, 64, 1), DT.BFLOAT16),
                    ("attention", 1024, (8, 64), (64, 1), DT.BFLOAT16),
                    ("coeff", 768, (8, 24), (24, 1), DT.FLOAT32),
                )
            ):
                source = fields[40 + 3 * block + i]
                assert (source.nbytes, source.shape, source.strides, source.dtype) == (
                    size,
                    shape,
                    strides,
                    dtype.value,
                )
                if name in binding["resident"]:
                    assert source == ledger.resolve(binding["resident"][name][rank].tensor)
                else:
                    assert source.allocation == reserved.allocation and source.offset == host
                    host += size
                if word & (256 << i):
                    assert source.owner != executing
                    sync = Transfer("exchange::gather_input", (source.owner, executing), (rank,), size)
                    accesses.append(Access(name, rank, executing, source, "TLOAD", "read", sync))
                    traffic[name] += size
                    source = replace(source, owner=executing, allocation=workspace.allocation, offset=landing)
                landing += size
                accesses.append(Access(name, rank, executing, source, "scalar" if i == 2 else "TLOAD", "read"))
            assert landing <= workspace.offset + workspace.nbytes and host == reserved.nbytes
            stats = replace(workspace, offset=workspace.offset + 64, nbytes=1024, shape=(1024,))
            accesses.append(Access("statistics", rank, executing, stats, "TSTORE", "write"))
            for name, offset, size, instruction, direction in (
                ("fn", L.FN, 32768, "TLOAD", "read"),
                ("scale", L.SCALE, 12, "scalar", "read"),
                ("bias", L.BIAS, 96, "scalar", "read"),
                ("gamma", L.GAMMA, 128, "TLOAD", "read"),
                ("post_z", L.Z, 4096, "TSTORE", "write"),
                ("xffn", L.NORM, 1024, "TSTORE", "write"),
                ("ffn_coeff", L.FFN_COEFF, 768, "TSTORE", "write"),
            ):
                assert offset + size <= frame.nbytes
                field = replace(frame, offset=offset, nbytes=size, shape=(size,))
                if name in binding["outputs"]:
                    assert field == ledger.resolve(binding["outputs"][name][rank].tensor())
                accesses.append(Access(name, rank, executing, field, instruction, direction))
            block += 1
        assert block == 20
    for access in accesses:
        check_physical(access)
    counts = physical_counts(accesses)
    assert all(row == (80, 0, 0) for row in counts.values())
    return dict(physical_counts=counts, shared_payload_bytes=dict(traffic))
