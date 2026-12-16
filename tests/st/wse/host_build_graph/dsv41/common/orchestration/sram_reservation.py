# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Permanent SRAM reservations on actual physical Core windows, without lifetime reuse."""

from dataclasses import dataclass, field

from .prepared import Prepared


@dataclass
class Reservations:
    memories: list
    device_ids: tuple
    global_offset: int = 0
    omissions: dict = field(default_factory=dict)
    cursors: dict = field(default_factory=dict)
    intervals: list = field(default_factory=list)

    def reserve(self, name, size, placements, *, unused_prefix=0, reason="fixed native frame"):
        placements = tuple(placements)
        if not placements or len(set(placements)) != len(placements) or not 0 <= unused_prefix < size:
            raise ValueError("invalid native SRAM reservation")
        base = max(0, *(self.cursors.get(place, 0) - unused_prefix for place in placements))
        base = (base + 511) // 512 * 512
        for child, core in placements:
            start, end = base + unused_prefix, base + size
            window = self.memories[child].get_base_addr(coreid=core)
            if start < self.cursors.get((child, core), 0) or end > window.nbytes:
                raise ValueError("native SRAM reservation overlaps or exceeds actual window")
            self.intervals.append(
                dict(
                    stage=name,
                    device_id=self.device_ids[child],
                    core=core,
                    logical_base=base,
                    start=start,
                    end=end,
                    omitted_prefix=unused_prefix,
                    reason=reason,
                )
            )
            self.cursors[child, core] = end
        return base

    def check_devices(self, device_ids):
        if tuple(device_ids) != self.device_ids:
            raise ValueError("preparation and reservations use different Device order")

    def finish(self, native, outputs):
        cursor = getattr(native, "next_global_offset", self.global_offset)
        if cursor < self.global_offset or any(cursor > m.get_base_addr(memory="global").nbytes for m in self.memories):
            raise ValueError("native preparation returned an invalid GM cursor")
        self.global_offset = cursor
        return Prepared(native, outputs)

    def report(self):
        return dict(
            intervals=self.intervals,
            high_water=[
                dict(device_id=self.device_ids[child], core=core, end=end)
                for (child, core), end in sorted(self.cursors.items())
            ],
            lifetime_reuse=False,
            aliases=dict(self.omissions),
            gm_end=self.global_offset,
        )
