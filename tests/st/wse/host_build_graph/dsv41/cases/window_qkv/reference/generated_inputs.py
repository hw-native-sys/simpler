# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Seeded DSv4.1 window QKV captures.

The files are a transport for the existing NumPy/mmap readers. They contain
only inputs. A cold build regenerates them from the shapes and seeds below.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np


def _binary(directory, **arrays):
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, array in arrays.items():
        path = directory / (name + ".bin")
        np.ascontiguousarray(array).tofile(path)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "source.json").write_text(json.dumps({"sha256": hashes}) + "\n")


def _mx(rng, shape):
    # Finite signed E4M3 numbers across three adjacent exponent bins.
    magnitude = rng.integers(32, 56, shape, dtype="u1")
    return magnitude | (rng.integers(0, 2, shape, dtype="u1") << 7)


def _weights(rng, directory, shape, scales, exp):
    _binary(
        directory,
        w_nz=_mx(rng, shape),
        w_scale=rng.integers(exp - 1, exp + 2, scales, dtype="u1"),
    )


def _rope(directory, inverse=False):
    # WO applies the inverse of exactly the frequencies used to rotate Q/KV.
    rng = np.random.default_rng(41089)
    angle = rng.uniform(-np.pi, np.pi, (8, 32)).astype("<f4")
    _binary(
        directory,
        cos=np.repeat(np.cos(angle), 2, axis=1),
        sin=np.repeat(np.sin(-angle if inverse else angle), 2, axis=1),
    )


def _generate(directory, name):
    # Named streams keep an operator's inputs independent of case launch order.
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    if name == "rotation":
        _rope(directory)
    elif name in ("projection", "kv_projection"):
        n, k = (32768, 1280) if name == "projection" else (512, 5120)
        _weights(rng, directory, (n // 32, k, 32), (k // 64, n, 2), 123)
    else:
        raise ValueError(f"unknown generated operand {name}")


def generated(name, fixture_root):
    """Publish a complete operand group, also for concurrent first builds."""
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cache = fixture_root / version
    destination = cache / name
    if not destination.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            group = Path(stage) / "group"
            group.mkdir()
            _generate(group, name)
            try:
                group.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    return destination
