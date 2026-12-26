# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify the L2 C2 key records and their cache destinations."""

from ....common.host_binding import same_span
from ...common.native_validation import read


def _bytes(worker, ep):
    return read(worker, ep, "u1", (ep.nbytes,)).tobytes()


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
