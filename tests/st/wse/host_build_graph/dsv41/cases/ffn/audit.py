# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check active Up/Down consumers and real publication order for K244."""

from ...common.deployment import EXPERT_UP
from ...operators.ffn.kernels.orchestration.deploy import DOWN_GROUPS
from ..common.role_frames import Audit


def audit(binding, calls, records=None):
    check = Audit(binding)
    plans = binding["plans"]
    cap = binding["capacity"]
    keep = binding["keep_down_shards"]
    for rank, word in check.blocks(calls, records):
        required = dict(header=196)
        writes = {"hidden"}
        for slot, up in enumerate(EXPERT_UP):
            group = DOWN_GROUPS[slot]
            down = sorted(group) if keep else group
            if rank not in up and rank not in down:
                continue
            size = (cap * 5280 if rank in up else 0) + 8 + (cap * 8 if keep and rank in down else 0)
            source = binding["sources"][rank].get(slot)
            if source:
                assert source.nbytes == size
                required[f"{slot}_source"] = 40
                check.table(f"{slot}_source", [source])
                if check.input(f"{slot}_activation", source, f"{slot}_input"):
                    required[f"{slot}_input"] = size
                    writes.add(f"{slot}_input")
            else:
                required[f"{slot}_input"] = size
            pack = 1 if slot == 3 else 2
            if rank in up:
                assert word >> 8 == slot + 1
                width = 64 if slot == 3 else 96
                required.update(
                    gate_w=5120 * width // pack,
                    gate_s=160 * width,
                    up_w=5120 * width // pack,
                    up_s=160 * width,
                    hidden=cap * (width + width // 32),
                )
            if rank in down:
                width = 128 if slot == 3 else 64
                required[f"{slot}_w"] = 2304 * width // pack
                required[f"{slot}_ws"] = 72 * width
                required[f"{slot}_hidden_peers"] = len(up) * 40
                check.table(f"{slot}_hidden_peers", [plans[r].endpoint("hidden") for r in up])
                for key, n in (
                    ("q", 2304 * cap),
                    ("s", 72 * cap),
                    ("local", 2 * width * cap),
                    ("packed", 16 * width if keep else 0),
                ):
                    if n:
                        required[f"{slot}_{key}"] = n
                        writes.add(f"{slot}_{key}")
            if rank == group[0]:
                required[f"{slot}_output"] = cap * 10240
                writes.add(f"{slot}_output")
                required[f"{slot}_published"] = len(down) * 40
                check.table(f"{slot}_published", [plans[r].endpoint(f"{slot}_local") for r in down])
        check.check(required, writes)
    result = check.result()
    assert result["physical_counts"]["up_w"] == (108, 0, 0)
    for slot, count in enumerate((80, 80, 80, 40)):
        assert result["physical_counts"][f"{slot}_w"] == (count, 0, 0)
    return result
