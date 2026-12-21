# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C2 role placement and compact per-Core workspace offsets."""

import struct
from dataclasses import dataclass

MISSING = 0xFFFFFFFF
WK, WG, PARTIAL = 64, 65600, 131136
FIELDS = ("table", "routes", "gamma", "carry", "next_carry", "rotation", "rotated", "normalized", "latent_table")


@dataclass(frozen=True)
class Role:
    reducer: int
    pool: int
    state: int
    latent: int
    routes: bytes

    def state_offset(self, odd):
        token = 6 + odd
        first = 4 * token + 2 * (self.state % 2)
        gate = self.reducer in (first + 32, first + 33)
        return PARTIAL + token * 2048 + 256 * self.state + (16384 - 256) * gate


def _positions(placement, targets, odd):
    # The same eight receivers own the live column prefixes in every batch.
    if targets:
        latent = tuple(placement.index((v.child, v.core)) for v in targets)
        pool = tuple(latent[i] for i in (2, 3, 4, 5 if odd else 0))
    else:
        latent = tuple(range(8))
        pool = latent[:4]
    if len(set(latent)) != 8:
        raise ValueError("C2 requires eight distinct K64 destinations")
    # One resident N32 per PE is kept by each pool. The even final pool also consumes state row six.
    jobs = (0, 4, 12, 20) if odd else (0, 8, 16, 28)
    chosen = dict(zip(jobs, pool, strict=True))
    # For each state keep a compatible K or G chunk at the output's physical address.
    if odd:
        state_jobs = (29, 62, 61, 63, 60, 31, 28, 30) if targets else (60, 62, 61, 63, 29, 31, 28, 30)
    else:
        state_jobs = (57, 27, 56, 59, 24, 58, 25, 26) if targets else (56, 58, 57, 59, 24, 27, 25, 26)
    for state, j in enumerate(state_jobs):
        if state not in pool:
            chosen[j] = state
    # Retain the certified matching's tie order for jobs with equally distant consumers.
    if targets:
        displaced = (62, 29, 61, 63, 60, 31, 28, 30) if odd else (27, 24, 56, 59, 28, 58, 25, 26)
    else:
        displaced = (29, 12, 20, 31, 28, 30) if odd else (8, 16, 24, 28, 27, 25, 26)
    occupied = set(chosen.values())
    free = (x for x in dict.fromkeys((*displaced, *range(80))) if x not in occupied)
    receivers = tuple(chosen[j] if j in chosen else next(free) for j in range(64))
    if len(set(receivers)) != 64 or not set((*pool, *range(8))) <= set(receivers):
        raise ValueError("invalid C2 reduction coverage")
    return latent, pool, receivers


def roles(placement, targets, *, odd, batches):
    latent, pool, receivers = _positions(placement, targets, odd)

    def role(owners, r):
        return owners.index(r) if r in owners else MISSING

    result = []
    for r in range(80):
        b = role(pool, r)
        jobs = []
        if b != MISSING:
            for kind in range(2):
                for t in range(max(0, 2 * b - odd), 2 * b + 2 - odd):
                    jobs.extend(4 * (8 * kind + t) + chunk for chunk in range(4))
        if odd and batches > 1 and b == 0:
            jobs.extend(4 * (8 * kind + 7) + chunk for kind in range(2) for chunk in range(4))
        if r < 8 and (odd or b != 3):
            first = 4 * (6 + odd) + 2 * (r % 2)
            jobs.extend((first, first + 1, first + 32, first + 33))
        routes = bytes(receivers[j] for j in jobs if receivers[j] != r)
        result.append(Role(role(receivers, r), b, r if r < 8 else MISSING, role(latent, r), routes))
    return tuple(result)


class Frame:
    def __init__(self, role):
        self.role = role
        self.fields = {"header": (0, 64), "wk": (WK, 65536), "wg": (WG, 65536), "kg": (PARTIAL, 32768)}
        self.size = PARTIAL + 32768

    def reserve(self, name, size):
        if size:
            start = (self.size + 63) // 64 * 64
            self.fields[name] = (start, size)
            self.size = start + size

    def offset(self, name):
        return self.fields.get(name, (0, 0))[0]

    def header(self, slots, gathers, *, paired):
        r = self.role
        destination = self.offset("latent") or self.offset("next_prefix")
        flags = int(paired) << 31 | (destination // 64) << 16 | (self.offset("scratch") // 64) << 2 | gathers
        return struct.pack(
            "<16I", r.reducer, r.pool, r.state, r.latent, *(self.offset(f) for f in FIELDS), *slots, flags
        )
