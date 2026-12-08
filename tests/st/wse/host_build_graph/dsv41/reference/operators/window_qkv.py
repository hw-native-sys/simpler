# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import hashlib
import json
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.attention import window_projection
from tests.st.wse.host_build_graph.dsv41.reference.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize


def _write_capture(directory, tensors):
    """Write one capture with the checksum manifest read by deploy.py."""
    directory.mkdir()
    checksums = {}
    for name, tensor in tensors.items():
        payload = tensor.tobytes()
        (directory / f"{name}.bin").write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest()
    (directory / "source.json").write_text(json.dumps({"sha256": checksums}), encoding="utf-8")


def _synthetic_captures(root):
    rng = np.random.default_rng(4101)
    codes = np.array([0, 48, 56, 64, 176, 184, 192], dtype="u1")
    for name, n, k in (("projection", 32768, 1280), ("kv_projection", 512, 5120)):
        # The capture groups N in blocks of 32 and stores pairs of K32 scales.
        weight = codes[rng.integers(codes.size, size=(n // 32, k, 32), dtype="u1")]
        scales = rng.integers(126, 129, (k // 64, n, 2), dtype="u1")
        _write_capture(root / name, {"w_nz": weight, "w_scale": scales})
    angle = rng.uniform(-3, 3, (8, 32)).astype("<f4")
    _write_capture(
        root / "rotation",
        {
            "cos": np.repeat(np.cos(angle), 2, axis=1),
            "sin": np.repeat(np.sin(angle), 2, axis=1),
        },
    )
    return {name: str(root / name) for name in ("projection", "kv_projection", "rotation")}


def make_inputs(case, *, fixture_dir=None):
    if case == "synthetic":
        options = _synthetic_captures(Path(fixture_dir))
    elif case == "fixed_batch":
        options = dict(
            projection=str(generated("projection")),
            rotation=str(generated("rotation")),
            kv_projection=str(generated("kv_projection")),
        )
    else:
        raise ValueError(f"unknown window_qkv case: {case}")
    rng = np.random.default_rng(4188)
    qr = bf16(rng.normal(size=(8, 1280)))
    hidden = bf16(rng.normal(size=(8, 5120)))
    inputs = dict(qr=qr, hidden=hidden, options=options)
    q, qs = quantize(inputs["qr"], "ocp_e4m3")
    packet = bytearray()
    for r in range(80):
        t, lane = divmod(r, 10)
        # KV must consume BF16 hidden shards even when the Q-A payload is zero.
        packet.extend(bytes(5648 + 256))
        packet.extend(q[t, 128 * lane : 128 * lane + 128].tobytes() + qs[t, 4 * lane : 4 * lane + 4].tobytes())
        if r == 0:
            packet.extend(bytes(768))
    inputs["packet"] = bytes(packet)
    return inputs


def reference(inputs):
    q, kv, _, _ = window_projection(inputs["options"], inputs["qr"], inputs["hidden"])
    codes, scales = quantize(inputs["hidden"], "ocp_e4m3")
    return dict(
        kv_codes=codes.reshape(8, 40, 128).transpose(1, 0, 2),
        kv_scales=scales.reshape(8, 40, 4).transpose(1, 0, 2),
        query=q.transpose(1, 0, 2),
        kv_sum=np.broadcast_to(kv, (40, 8, 512)),
    )
