# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical layer inputs and the full expert projection for the fixed external EP rows."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import cann_hc as mhc
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import activations, weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, mx_quantize


@dataclass
class LayerSample:
    options: dict
    tensors: dict
    incoming: dict
    front: tuple
    gate: tuple
    expert_weights: object
    ep_mx: tuple
    index: dict
    sliding: tuple
    attention: dict
    resident: dict = None
    remote_expert_outputs: object = None
    engram: dict | None = None


def slot_rows():
    return [
        [[1, 0], [0, 3]],
        [[1, 1], [1, 2]],
        [[0, 2]],
        [[0, 3], [0, 6], [0, 1], [0, 4], [0, 7], [0, 2], [0, 5], [0, 0]],
    ]


def sample(options):
    common = {
        "projection": str(generated("projection")),
        "rotation": str(generated("rotation")),
        "capture": False,
        "stage": "hc_qr",
        "input_layout": "sharded",
        "kv_projection": str(generated("kv_projection")),
        "kv_norm": str(generated("kv_norm")),
        "output_chain": True,
        "capture_root": str(generated("wo")),
        "post_chain": True,
        "native_root": str(generated("hc")),
        "gate": True,
        "tie_case": True,
        "slot_rows": slot_rows(),
        "delivery_rows": (9, 10, 8, 8),
        "compact_expert_weights": True,
    }
    options = dict(common, **options)
    source = activations(options.get("expert_seed", 41112))
    incoming = {}
    seed = options.get("seed", 41080)

    attention = read_inputs(options["fa_sample"]) if options.get("fa_sample") else None
    index = None
    sliding = None
    if options.get("connected_index"):
        import numpy as np  # noqa: PLC0415

        index = stage_inputs(options["index_seed"], options["index_ratio"], options["index_start"])
        sample_root = Path(options["fa_sample"])
        index["main_page_table"] = np.load(sample_root / "cmp_block_table.npy", allow_pickle=False).ravel().tolist()
        index["external_pool_slots"] = int(
            np.load(sample_root / "cmp_kv.npy", mmap_mode="r", allow_pickle=False).nbytes // 320
        )
    if options.get("swa_sample"):
        sliding = chained_slots(options), window_sample(options)[-1].ravel()
    operands = mhc.fixture(seed, options.get("input_pattern", "normal"))
    layer = options.get("layer")
    engram_case = {1: "fixed_batch", 14: "masked"}.get(layer)
    engram = None
    if engram_case is not None:
        from tests.st.wse.host_build_graph.dsv41.cases.operators.engram.golden import make_inputs  # noqa: PLC0415

        engram = make_inputs(engram_case, seed=4191 + layer)
        engram.pop("x")
        operands[0][engram["image_mask"], 0, 0] = -0.0
    return LayerSample(
        options,
        dict(ep=SimpleNamespace(data=source)),
        incoming,
        (operands, mhc.qr_fixture(seed)[0]),
        mhc.ffn_inputs(seed, options.get("tie_case", False))[-2:],
        weights,
        mx_quantize(source),
        index,
        sliding,
        attention,
        engram=engram,
    )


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


def fixture(seed, ratio, start):
    rng = np.random.default_rng([seed, 20, ratio])
    rows = (start + 8) // ratio
    pages = max(1, (rows + 127) // 128)
    split = rng.permutation(pages).astype("<u4")
    combined = rng.permutation(pages).astype("<u4")
    wk = bf16(rng.uniform(-0.035, 0.035, (128, 512)))
    gamma = bf16(rng.uniform(0.75, 1.25, 128))
    angle = rng.uniform(-2, 2, (8, 32))
    cs = bf16(np.stack((np.cos(angle), np.sin(angle)), axis=-1))
    hist = rng.integers(0, 256, (start // ratio, 64), dtype="u1")
    hs = rng.integers(122, 128, (len(hist), 4), dtype="u1")
    return split, combined, wk, gamma, cs, hist, hs


def index_keys(seed, rows, options):
    """Synthetic history starting from pre-Hadamard post-RoPE BF16 keys."""
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (  # noqa: PLC0415
        decode,
        fp4_pack,
        quantize_k,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (  # noqa: PLC0415
        k_sylvester as sylvester,
    )

    if rows == 0:
        return np.empty((0, 64), "u1"), np.empty((0, 4), "u1")
    rng = np.random.default_rng([seed, 128, rows])
    raw = bf16(rng.uniform(-1, 1, (rows, 128)))
    ht = options.get("li_hadamard_transpose")
    if ht is not None or options.get("index_transform") == "hadamard":
        h = sylvester() if ht is None else decode(ht).T
        transformed = (raw.astype("f8") @ h.astype("f8")).astype("f4")
        records = quantize_k(bf16(transformed * np.float32(1 / np.sqrt(128))))
    else:
        records = fp4_pack(raw, "k" if options.get("index_ratio") == 2 else None)
    return records[:, :64].copy(), records[:, 64:].copy()


def with_index_history(sample):
    """Replace synthetic packed history before deployment, never relabel captured bytes."""
    from tests.st.wse.host_build_graph.dsv41.operators.indexer_qw.program import index_cache_basis  # noqa: PLC0415

    opts = sample.options
    history = sample.index["history"]
    codes, scales = index_keys(opts["index_seed"], len(history[-2]), opts)
    sample.index = dict(sample.index, history=(*history[:-2], codes, scales))
    opts["index_history_basis"] = index_cache_basis(opts)
    return sample


def midpoint_row():
    """All seven BF16 ties, then each immediate BF16 neighbor on both sides.

    A 6.0 anchor in every 32-value group fixes its MX scale to one.
    """
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)
    bits = ties.view(np.uint32)
    below = (bits - np.uint32(1 << 16)).view(np.float32)
    above = (bits + np.uint32(1 << 16)).view(np.float32)
    return np.r_[ties, below, above, np.float32(6), np.zeros(10, np.float32)]


def operands(seed):
    rng = np.random.default_rng(seed)
    x = bf16(rng.normal(size=(8, 5120)))
    qr = bf16(rng.normal(size=(8, 1280)))
    ww = bf16(rng.uniform(-0.02, 0.02, (32, 5120)))
    wk = bf16(rng.uniform(-0.02, 0.02, (512, 5120)))
    wg = bf16(rng.uniform(-0.02, 0.02, (512, 5120)))
    gamma = bf16(rng.uniform(0.75, 1.25, 512))
    old = rng.normal(size=(2, 512)).astype("<f4")
    angle = rng.uniform(-2, 2, (8, 32))
    cs = bf16(np.stack((np.cos(angle), np.sin(angle)), axis=-1))
    return x, qr, ww, wk, wg, gamma, old, cs


def qweights(seed, rank):
    rng = np.random.default_rng([seed, 12, rank])
    w = rng.integers(20, 105, (128, 1280), dtype="u1")
    w |= rng.integers(0, 2, w.shape, dtype="u1") << 7
    return w, rng.integers(116, 121, (128, 40), dtype="u1")


def stage_inputs(seed, ratio, start):
    """One logical projection and paged history shared by the deployment and oracle."""
    from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import (  # noqa: PLC0415
        quantize,
    )

    data = operands(seed)
    qr, qs = quantize(data[1], "ocp_e4m3")
    return dict(
        operands=data,
        qr=qr,
        qs=qs,
        qweights=[qweights(seed, h) for h in range(32)],
        history=fixture(seed, ratio, start),
    )


def _array(root, meta, name):
    file = root / (name + ".npy")
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["hashes"][file.name]:
        raise ValueError("changed " + name)
    return np.load(file, allow_pickle=False)


def read_inputs(path):
    root = Path(path)
    meta = json.loads((root / "sample.json").read_text())
    return dict(
        table=_array(root, meta, "cmp_block_table").ravel().astype("<u4"),
        pool=_array(root, meta, "cmp_kv").reshape(-1, 320),
        visible=_array(root, meta, "ori_sparse_indices").reshape(8, 128),
        sink=_array(root, meta, "sinks").reshape(64),
    )


def window_sample(cfg):
    d = Path(cfg["swa_sample"])
    m = json.loads((d / "sample.json").read_text())

    def load(n):
        p = d / (n + ".npy")
        if hashlib.sha256(p.read_bytes()).hexdigest() != m["hashes"][p.name]:
            raise ValueError("changed " + n)
        return np.load(p, allow_pickle=False)

    slots = load("ori_sparse_indices").reshape(8, 128)
    table = load("ori_block_table").ravel()
    if not np.array_equal((slots >= 0).sum(1), load("ori_topk_length").ravel()):
        raise ValueError("visible window count")
    physical = slots.copy()
    mask = slots >= 0
    physical[mask] = 128 * table[slots[mask] // 128] + slots[mask] % 128
    return load("q").reshape(8, 64, 512), load("ori_kv").reshape(-1, 544), physical, load("sinks")


def chained_slots(cfg):
    # Use the page table and visibility paired with the incoming window-cache state.
    source = Path(cfg["swa_window_source"])
    _, _, slots, _ = window_sample(dict(swa_sample=source))
    write_slots = np.fromfile(Path(cfg["cache_capture"]) / "slots.bin", "<u4")
    for token, row in enumerate(slots):
        visible = row[row >= 0]
        if not np.array_equal(visible[-(token + 1) :], write_slots[: token + 1]):
            raise ValueError("SWA visibility and D94 physical write slots disagree")
    return slots
