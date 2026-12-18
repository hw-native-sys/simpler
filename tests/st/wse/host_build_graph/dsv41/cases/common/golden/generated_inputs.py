# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Seeded DSv4.1 operands shared by both deployment topologies.

The files are a transport for the existing NumPy/mmap readers. They contain
only inputs. A cold build regenerates them from the shapes and seeds below.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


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


def _window(rng):
    scales = _bits(rng.uniform(0.125, 0.5, (256, 16))).view("u1")
    return np.concatenate((_mx(rng, (256, 512)), scales), axis=1)


def _paged(rng, directory, ratio, history):
    positions = np.arange(128, dtype="<i4")[None, :]
    lengths = np.arange(history + 1, history + 9, dtype="<i4")
    data = dict(
        q=_bits(rng.normal(size=(8, 64, 512))),
        sinks=rng.uniform(-0.5, 0.5, 64).astype("<f4"),
        ori_kv=_window(rng).reshape(2, 128, 1, 544),
        ori_block_table=np.array([[0, 1]], "<i4"),
        ori_sparse_indices=np.where(positions < lengths[:, None], positions, -1)[:, None, :],
        ori_topk_length=lengths[:, None],
    )
    if ratio:
        counts = lengths // ratio
        ids = np.full((8, 1, 512), -1, "<i4")
        for token, n in enumerate(counts):
            ids[token, 0, :n] = rng.permutation(n)
        packed = rng.integers(0, 256, (256, 256), dtype="u1")
        scales = _bits(rng.uniform(0.125, 0.5, (256, 32))).view("u1")
        data.update(
            cmp_block_table=np.array([[1, 0]], "<i4"),
            cmp_kv=np.concatenate((packed, scales), axis=1).reshape(2, 128, 1, 320),
            cmp_sparse_indices=ids,
            cmp_topk_length=counts[:, None],
        )
    hashes = {}
    for name, array in data.items():
        path = directory / (name + ".npy")
        np.save(path, array, allow_pickle=False)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "sample.json").write_text(json.dumps({"hashes": hashes}) + "\n")


def _generate(directory, name):
    if name == "window-20-duplicate":
        initial = np.fromfile(generated("window-20") / "initial.bin", "u1").reshape(256, 544)
        _binary(
            directory,
            initial=np.roll(initial, 1, axis=0),
            slots=np.array([17, 21, 0, 255, 15, 2, 8, 17], dtype="<u4"),
        )
        return

    # Named streams keep an operator's inputs independent of case launch order.
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    if name in ("swa", "c1", "c2"):
        ratio, history = {"swa": (0, 0), "c1": (1, 8), "c2": (2, 1)}[name]
        _paged(rng, directory, ratio, history)
    elif name.startswith("window-"):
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
    elif name == "rotation":
        _rope(directory)
    elif name in ("projection", "kv_projection"):
        n, k = (32768, 1280) if name == "projection" else (512, 5120)
        _weights(rng, directory, (n // 32, k, 32), (k // 64, n, 2), 123)
    elif name == "wo":
        _rope(directory / "D96", inverse=True)
        _weights(rng, directory / "D99", (8, 32, 4096, 32), (8, 64, 1024, 2), 123)
        _weights(rng, directory / "D102", (160, 8192, 32), (128, 5120, 2), 123)
        # External MX32 operand, with alternating peaks across each owner boundary.
        x = _mx(rng, (8, 64, 512))
        x[::2, :, 31::32] = 0x7E
        x[1::2, :, ::32] = 0xFE
        x.tofile(directory / "D99/x.bin")
        rng.integers(122, 126, (8, 64, 16), dtype="u1").tofile(directory / "D99/x_scale.bin")
    elif name == "hc":
        coeff = rng.uniform(0.125, 0.875, (8, 4, 4)).astype("<f4")
        coeff /= coeff.sum(axis=1, keepdims=True)
        fn = rng.uniform(-0.015625, 0.015625, (24, 4, 5120)).astype("<f4")
        # Explicit rounding ties of both signs, beside ordinary FP32 weights.
        fn.ravel()[:4] = np.array([0x3C001000, 0xBC001000, 0x3C000FFF, 0xBC001001], "<u4").view("<f4")
        _binary(
            directory / "ffn-hc-950",
            fn=fn,
            scales=np.array([0.8, 1.2, 1], "<f4"),
            base=rng.uniform(-0.25, 0.25, 24).astype("<f4"),
            pre_mix=rng.uniform(0.125, 0.875, (8, 4)).astype("<f4"),
        )
        _binary(
            directory / "mhc-post-a3",
            x=_bits(rng.normal(size=(8, 4, 5120))),
            att=_bits(rng.normal(size=(8, 5120))),
            comb=coeff,
            post=rng.uniform(0.1, 1.7, (8, 4)).astype("<f4"),
        )
        _binary(directory / "norm-a3-D105", gamma=_bits(rng.uniform(0.75, 1.25, 5120)))
    elif name == "shared_expert":
        _binary(
            directory,
            w_nd=_mx(rng, (5120, 4608)),
            w_scale=rng.integers(122, 125, (80, 4608, 2), dtype="u1"),
            x=_mx(rng, (8, 5120)),
            x_scale=rng.integers(124, 128, (8, 160), dtype="u1"),
        )
    else:
        raise ValueError(f"unknown generated operand {name}")


def generated(name):
    """Publish a complete operand group, also for concurrent first builds."""
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cache = Path(os.environ["DSV41_FIXTURES"]) / version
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
