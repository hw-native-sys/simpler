# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-layer peer and per-rank workspace for one grouped EP2 invocation."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ep2Config:
    peer: int
    layer: int
    workspace: dict = field(repr=False, compare=False)
    rank: int

    @property
    def peer_rank(self):
        return 1 - self.rank

    def __post_init__(self):
        if type(self.rank) is not int or self.rank not in (0, 1):
            raise ValueError("expected EP2 launch rank 0 or 1")
        if type(self.peer) is not int or not 0 <= self.peer < 2**16:
            raise ValueError("expected a physical EP2 peer device")
        if type(self.layer) is not int or self.layer not in range(40):
            raise ValueError("expected EP2 backbone layer 0..39")

    def endpoints(self, stage):
        """TX-first spans: TX, RX, ready, then ACK for reusable Combine only."""
        if stage == "gate":
            spans = self.workspace["gate", self.layer]
            count, size = 3, 84612
        elif stage == "combine":
            spans = tuple(ep.slice(1024, 6152) for ep in self.workspace["combine"][3])
            count, size = 80, 6152
        else:
            raise ValueError("unknown EP2 stage")
        if len(spans) != count or any(ep.nbytes != size or ep.address.l2_addr % 4 for ep in spans):
            raise ValueError("invalid EP2 communication layout")
        return spans


def paired_records(layer, peer):
    """Finish both sides' addresses only after allocation, before signing the compiled table."""
    local, remote = (item.stages["gate"]["ep2_config"] for item in (layer, peer))
    if local.peer_rank != remote.rank or local.layer != remote.layer:
        raise ValueError("EP2 launch order or layer mismatch")
    records = dict(layer.bindings.records)
    for name in ("gate", "combine"):
        words = list(records[name]["scalars"])
        for src, dst in zip(local.endpoints(name), remote.endpoints(name)):
            if src.device_id != remote.peer or dst.device_id != local.peer:
                raise ValueError("EP2 endpoint belongs to the wrong device")
            words.extend((src.address.l2_addr, dst.address.l2_addr))
        records[name] = dict(records[name], scalars=words)
    return records
