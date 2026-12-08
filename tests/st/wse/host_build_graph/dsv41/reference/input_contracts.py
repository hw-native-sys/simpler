# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original input checks and byte packing without deployment APIs."""

import hashlib
import json
from pathlib import Path

import numpy as np


def checked(root, meta, name):
    raw = (root / (name + ".bin")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"][name]:
        raise ValueError("capture hash mismatch " + name)
    return raw


def capture(path):
    root = Path(path)
    meta = json.loads((root / "source.json").read_text())

    def read(name, dtype, shape):
        return np.frombuffer(checked(root, meta, name), dtype).reshape(shape)

    return read


def capture_rotation(opts):
    rot = capture(opts["rotation"])
    rotation = np.stack([rot(n, "<f4", (8, 64))[:, ::2] for n in ("cos", "sin")], axis=2)
    return rotation


def route_capacity(options):
    """Return padded capacity for the original three-routed/one-shared protocol."""
    routes = options["slot_rows"]
    if len(routes) != 4 or sorted(map(tuple, routes[3])) != [(0, t) for t in range(8)]:
        raise ValueError("expected three routed slots and the shared slot with all eight tokens")
    return 8 * ((max(8, *(len(route) + 8 for route in routes[:3])) + 7) // 8)
