# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check submitted rank words, actual C1 field locations and ordered SRAM tables."""

import struct

import numpy as np
from simpler.task_interface import DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.c2_compressor.placement import check_table
from tests.st.wse.host_build_graph.dsv41.cases.common.placement import check_endpoint
from tests.st.wse.host_build_graph.dsv41.common.host_binding import encode_bf16


def check_placement(binding, inputs, read, *, placement=None, sources=()):
    devices, worker = binding.device_ids, binding.worker
    members = tuple(inputs["members"])
    ranks = tuple(tuple(i for i, owner in enumerate(members) if owner % 4 == child) for child in range(4))
    assert ranks == binding.ranks
    count = len(sources) if sources else len(inputs["batches"])
    assert binding.batches == count
    assert binding.roots == tuple(range(8))
    for child, row in enumerate(ranks):
        args = binding.arguments[child]
        assert args.tensor_count() == 20 * (1 + count) and args.scalar_count() == 23
        assert tuple(args.scalar(i) for i in range(8)) == (child, 3, int(not sources), count, *devices)
        assert not args.scalar(20) >> 63 and not args.scalar(21) >> 63 and not args.scalar(22) >> 14
        for i, r in enumerate(row):
            core = members[r] // 4 if placement is None else placement[child][i]
            assert binding.placement[r] == (child, core)
            assert ((args.scalar(8 + 3 * child + i // 12) >> (5 * (i % 12))) & 31) == core
            assert ((args.scalar(20 + i // 9) >> (7 * (i % 9))) & 127) == r
            frame = binding.frames[r]
            check_endpoint(worker, frame, devices, child, core)
            window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
            assert frame.address == window + 16 * 1024**2
            assert args.tensor(2 * i) == frame.slice(0, binding.layouts[r].workspace).tensor()
            assert args.tag(2 * i) == TensorArgType.INOUT
            header = struct.unpack("<16I", read(worker, frame.address, 64))
            assert header[0] == (r if r < 8 else 0xFFFFFFFF)
            assert not any(header[11:15])
            wk = binding.fields[r, "wk"]
            assert wk.address == frame.address + 64 and wk.nbytes == 65536
            assert read(worker, wk.address, wk.nbytes) == encode_bf16(inputs["wk"][:, r * 64 : (r + 1) * 64].T)
            if not sources and r < 8:
                assert frame.address + header[6] == binding.fields[r, "gamma"].address
                assert read(worker, frame.address + header[6], 2048) == np.asarray(inputs["gamma"], "<f4").tobytes()
            else:
                assert not header[6] and (r, "gamma") not in binding.fields
            assert bool(header[15]) == bool(header[1])
            for n in range(count):
                key = (r, f"partial{n}")
                partial = binding.fields.get(key, binding.fields[r, "partial0"])
                assert partial.address == frame.address + header[2 + n]
                assert (key in binding.fields) == (n == 0 or r < 8)
                if r < 8:
                    table = binding.fields[r, f"table{n}"]
                    assert table.address == frame.address + header[4 + n]
                    parts = [binding.fields.get((j, f"partial{n}"), binding.fields[j, "partial0"]) for j in range(80)]
                    check_table(worker, table, parts, read)
                else:
                    assert not header[4 + n] and (r, f"table{n}") not in binding.fields
                slot = 2 * i + 1 if n == 0 else 40 + i
                assert args.tag(slot) == TensorArgType.INPUT
                if sources:
                    assert not header[7 + n] and not header[9 + n]
                    src = sources[n]["shards"][r]["endpoint"]
                    assert binding.source_bindings[n][r][0] is src
                    remote = (src.child, src.core) != (child, core)
                    assert bool(header[1] & (1 << n)) == remote
                    if remote:
                        source = binding.fields[r, f"source{n}"]
                        assert args.tensor(slot) == source.tensor()
                        check_table(worker, source, (src,), read)
                        continue
                else:
                    src = binding.fields[r, f"x{n}"]
                    assert read(worker, src.address, 1024) == encode_bf16(
                        inputs["batches"][n][0][:, r * 64 : (r + 1) * 64]
                    )
                    latent = binding.fields[r, f"latent{n}"]
                    assert latent.address == frame.address + header[7 + n]
                    assert not header[1]
                    rows = [binding.fields[t, f"latent{n}"].slice(1024 * t, 1024) for t in range(8) if r != t]
                    table = binding.fields[r, f"peers{n}"]
                    assert table.address == frame.address + header[9 + n]
                    check_table(worker, table, rows, read)
                assert args.tensor(slot) == src.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16)
