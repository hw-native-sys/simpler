# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Seeded DSv4.1 window-cache operands.

The files are a transport for the existing NumPy/mmap readers. They contain
only inputs. A cold build regenerates them from the shapes and seeds below.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from ..fixtures import current_workspace


def _bits(value):
    word = np.asarray(value, dtype="<f4").view("<u4")
    return ((word + 0x7FFF + ((word >> 16) & 1)) >> 16).astype("<u2")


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


def _window(rng):
    scales = _bits(rng.uniform(0.125, 0.5, (256, 16))).view("u1")
    return np.concatenate((_mx(rng, (256, 512)), scales), axis=1)


def _generate(directory, name):
    # Named streams keep an operator's inputs independent of case launch order.
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    if name.startswith("window-"):
        # Physical slots agree with the position range in the layer's visibility table.
        layer = int(name.removeprefix("window-"))
        start = 1 if 2 <= layer <= 7 else 8
        _binary(
            directory,
            initial=_window(rng),
            slots=np.arange(start, start + 8, dtype="<u4"),
        )
    elif name == "kv_norm":
        _binary(directory, gamma=_bits(rng.uniform(0.75, 1.25, 512)))
    else:
        raise ValueError(f"unknown generated operand {name}")


def generated(name):
    """Publish a complete operand group, also for concurrent first builds."""

    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cache = current_workspace().fixtures / version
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
