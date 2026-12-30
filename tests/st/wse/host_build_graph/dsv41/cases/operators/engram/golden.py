# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent NumPy inputs and reference shared by the Engram operator and layers."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ...common.golden import tolerances
from ...common.golden.cann_hc import RMS_NORM_EPS
from ...common.golden.index_projection import from_bf16
from ...common.golden.numerics import bf16, bf16_bytes, mx_decode

TOKENS, STREAMS, HIDDEN = 8, 4, 5120
HASH_COLS, ROW_WIDTH, MX_GROUP = 24, 256, 32
OWNERS = 80
INPUT_WIDTH = HASH_COLS * ROW_WIDTH
OUTPUT_WIDTH = (STREAMS + 1) * HIDDEN
LOCAL_OUTPUT = OUTPUT_WIDTH // OWNERS
SHARD = HIDDEN // OWNERS


def hash_rows(windows, multipliers, buckets):
    rows = np.empty((TOKENS, HASH_COLS), dtype=np.int32)
    for t, window in enumerate(windows):
        prefix = int(window[0]) * int(multipliers[0])
        offset = 0
        for i, sizes in enumerate(buckets, start=1):
            prefix ^= int(window[i]) * int(multipliers[i])
            for b, size in enumerate(sizes):
                rows[t, 8 * (i - 1) + b] = prefix % int(size) + offset
                offset += int(size)
    return rows


def make_inputs(case, *, seed=4191):
    if case not in ("fixed_batch", "masked"):
        raise ValueError(f"Unknown Engram case {case}")
    rng = np.random.default_rng(seed)
    windows = rng.integers(2, 99092, (TOKENS, 4), dtype=np.int32)
    windows[:2, 2:] = 2
    windows[7] = windows[0]
    multipliers = np.array([51720377482583, 12960447905597, 8019139071343, 39077621413921], dtype=np.int64)
    buckets = np.array(
        [
            16000057,
            16000061,
            16000067,
            16000087,
            16000103,
            16000117,
            16000121,
            16000133,
            16000141,
            16000159,
            16000177,
            16000187,
            16000217,
            16000219,
            16000223,
            16000231,
            16000241,
            16000243,
            16000247,
            16000259,
            16000261,
            16000267,
            16000279,
            16000291,
        ],
        dtype=np.int32,
    ).reshape(3, 8)
    rows = hash_rows(windows, multipliers, buckets)
    table_ids = np.unique(rows)
    table_codes = rng.integers(32, 65, (table_ids.size, ROW_WIDTH), dtype=np.uint8)
    table_codes |= rng.integers(0, 2, table_codes.shape, dtype=np.uint8) << 7
    table_scales = rng.integers(124, 128, (table_ids.size, ROW_WIDTH // MX_GROUP), dtype=np.uint8)
    wkv_codes = rng.integers(32, 65, (OUTPUT_WIDTH, INPUT_WIDTH), dtype=np.uint8)
    for start in range(0, OUTPUT_WIDTH, 512):
        shard = wkv_codes[start : start + 512]
        shard |= rng.integers(0, 2, shard.shape, dtype=np.uint8) << 7
    wkv_scales = rng.integers(120, 124, (OUTPUT_WIDTH, INPUT_WIDTH // MX_GROUP), dtype=np.uint8)
    image_mask = np.zeros(TOKENS, dtype=np.bool_)
    x = bf16(rng.standard_normal((TOKENS, STREAMS, HIDDEN), dtype=np.float32))
    if case == "masked":
        image_mask[[1, 5]] = True
        x[2].fill(0)
        x[1, 0, 0] = -0.0
    gate_weight = rng.uniform(0.5, 1.5, (STREAMS, HIDDEN)).astype(np.float32)
    return dict(
        windows=windows,
        multipliers=multipliers,
        buckets=buckets,
        table_ids=table_ids,
        table_codes=table_codes,
        table_scales=table_scales,
        wkv_codes=wkv_codes,
        wkv_scales=wkv_scales,
        gate_weight=gate_weight,
        image_mask=image_mask,
        x=x,
    )


def gate_sum(values):
    # Sum two N32 halves on each owner, then sum owners in ascending rank order.
    halves = values.reshape(TOKENS, STREAMS, OWNERS, 2, SHARD // 2)
    partials = np.add.accumulate(halves, axis=-1)[..., -1]
    return np.add.accumulate(partials[..., 0] + partials[..., 1], axis=-1)[..., -1]


def residual_shards(x):
    return np.stack(np.split(x, OWNERS, axis=-1)).reshape(OWNERS, TOKENS, STREAMS * SHARD)


def reference(inputs):
    rows = hash_rows(inputs["windows"], inputs["multipliers"], inputs["buckets"])
    selected = np.searchsorted(inputs["table_ids"], rows)
    codes = inputs["table_codes"][selected].reshape(TOKENS, INPUT_WIDTH)
    scales = inputs["table_scales"][selected].reshape(TOKENS, INPUT_WIDTH // MX_GROUP)
    activation = mx_decode(codes, scales)
    kv = np.empty((TOKENS, OUTPUT_WIDTH), dtype=np.float32)
    for start in range(0, OUTPUT_WIDTH, 512):
        tile = slice(start, start + 512)
        weight = mx_decode(inputs["wkv_codes"][tile], inputs["wkv_scales"][tile])
        kv[:, tile] = bf16(activation @ weight.T)

    x = bf16(inputs["x"])
    key = kv[:, : STREAMS * HIDDEN].reshape(TOKENS, STREAMS, HIDDEN)
    value = kv[:, STREAMS * HIDDEN :]
    rms_eps = np.float32(RMS_NORM_EPS)
    gate_clamp = np.float32(1e-6)
    inv_hidden = np.float32(1 / HIDDEN)
    score = gate_sum(x * inputs["gate_weight"] * key)
    score /= np.sqrt(gate_sum(x * x) * inv_hidden + rms_eps)
    score /= np.sqrt(gate_sum(key * key) * inv_hidden + rms_eps)
    score *= np.float32(HIDDEN**-0.5)
    magnitude = np.sqrt(np.maximum(np.abs(score), gate_clamp))
    gate = 1 / (1 + np.exp(np.where(score >= 0, -magnitude, magnitude)))
    gate[inputs["image_mask"]] = 0
    y = bf16(x + gate[..., None] * value[:, None, :])
    y[inputs["image_mask"]] = x[inputs["image_mask"]]
    return dict(
        rows=rows.astype("<i4").view(np.uint8)[None],
        codes=codes[None],
        scales=scales[None],
        kv=np.stack(np.split(kv.reshape(TOKENS, STREAMS + 1, HIDDEN), OWNERS, axis=-1)).reshape(
            OWNERS, TOKENS, LOCAL_OUTPUT
        ),
        y=residual_shards(y),
    )


def apply_to_layer(inputs):
    """Feed the Engram output to mHC and retain its owner shards for validation."""
    if getattr(inputs, "engram", None) is None:
        return inputs, None

    operands, qr_gamma = inputs.front
    x = operands[0]
    x = np.asarray(x if isinstance(x, np.ndarray) else getattr(x, "data", x))
    if x.dtype.kind == "u" and x.dtype.itemsize == 2:
        x = from_bf16(x)
    mask = np.asarray(inputs.engram["image_mask"])
    if mask.shape != (TOKENS,) or mask.dtype != np.bool_:
        raise ValueError("Expected boolean image mask [8]")
    if mask.all():
        residual = bf16(x)
        engram_y = residual_shards(residual)
    else:
        engram_y = reference(dict(inputs.engram, x=x))["y"]
        shards = engram_y.reshape(OWNERS, *x.shape[:2], SHARD)
        residual = shards.transpose(1, 2, 0, 3).reshape(x.shape)
    with_engram = replace(inputs, front=((residual, *operands[1:]), qr_gamma))
    return with_engram, engram_y


LOW_AMPLITUDE_CASES = ("masked", "remapped")
LOW_AMPLITUDE_TOKEN = 3
LOW_AMPLITUDE = 2.0**-16


def low_amplitude_reference(inputs):
    """Recipes reference for the unmasked token with known K and V."""
    x = inputs["x"][LOW_AMPLITUDE_TOKEN].astype(np.float64)
    key = np.full_like(x, LOW_AMPLITUDE)
    rms_eps = 1e-20
    gate_clamp = 1e-6
    rstd_x = 1 / np.sqrt(np.mean(x**2, axis=-1) + rms_eps)
    rstd_k = 1 / np.sqrt(np.mean(key**2, axis=-1) + rms_eps)
    score = np.sum(x * inputs["gate_weight"] * key, axis=-1) * rstd_x * rstd_k / np.sqrt(HIDDEN)
    magnitude = np.sqrt(np.maximum(np.abs(score), gate_clamp))
    gate = 1 / (1 + np.exp(np.where(score < 0, magnitude, -magnitude)))
    residual = bf16(x + gate[:, None])  # V is 1 in every channel.
    return np.stack(np.split(residual, OWNERS, axis=-1)).reshape(OWNERS, 1, STREAMS * SHARD)


def masked_rows(inputs):
    """Compare the raw BF16 bits of each masked output row to its input row."""
    expected = {}
    for token in np.flatnonzero(inputs["image_mask"]):
        shards = np.stack(np.split(inputs["x"][token], OWNERS, axis=-1))
        expected[f"masked_y_{token}"] = np.frombuffer(bf16_bytes(shards), dtype=np.uint8).reshape(
            OWNERS, 1, STREAMS * SHARD * 2
        )
    return expected


def _forward(engine, inputs):
    from models.deepseek_v4_1.models.modules.engram import Engram, NgramHashState  # noqa: PLC0415

    torch = engine.torch
    windows = inputs["windows"]
    sizes = inputs["buckets"]
    offsets = np.cumsum(sizes, dtype=np.int64) - sizes.ravel()
    context = SimpleNamespace(
        max_ngram_size=windows.shape[1],
        layout=SimpleNamespace(max_ngram_size=windows.shape[1]),
        DEAD=-1,
        pad_id=2,
        multipliers=engine.tensor(inputs["multipliers"][None]),
        primes=engine.tensor(sizes[None], torch.int64),
        offsets=engine.tensor(offsets[None]),
    )
    ids = NgramHashState._get_ngram_hashes(
        context, engine.tensor(windows[:, :1], torch.int64), engine.tensor(windows[:, :0:-1], torch.int64)
    )
    rows = ids.cpu().numpy().reshape(len(windows), -1).astype("<i4")
    # The fixture only materializes touched table rows, keyed by global hash ID.
    selected = np.searchsorted(inputs["table_ids"], rows)
    if np.any(selected >= len(inputs["table_ids"])) or not np.array_equal(inputs["table_ids"][selected], rows):
        raise ValueError("missing production hash in the sparse Engram table")
    codes = inputs["table_codes"][selected].reshape(len(rows), -1)
    scales = inputs["table_scales"][selected].reshape(len(rows), -1)
    embedding = engine.tensor(codes).view(torch.float8_e4m3fn)
    dynamic_scale = engine.tensor(scales.reshape(len(rows), -1, 2)).view(torch.float8_e8m0fnu)

    def project(values):
        return engine.linear(values, inputs["wkv_codes"], inputs["wkv_scales"], dynamic_scale)

    # The fixture stores the product of the two per-stream weights.
    weight = engine.tensor(inputs["gate_weight"])
    gate = SimpleNamespace(
        eps=RMS_NORM_EPS,
        clamp_value=1e-6,
        hidden_size=HIDDEN,
        hc_mult=STREAMS,
        wkv=project,
        q_weight=weight,
        k_weight=torch.ones_like(weight),
    )
    precomputed = Engram.precompute_kv(gate, embedding)
    y = Engram.forward(
        gate,
        engine.tensor(inputs["x"], torch.bfloat16),
        image_mask=engine.tensor(inputs["image_mask"]),
        precomputed=precomputed,
    )
    return residual_shards(engine.host(y)), precomputed, rows, codes, scales


def residual(engine, inputs):
    """Return the layer residual without exporting standalone KV observations."""
    return _forward(engine, inputs)[0]


def prepare(case):
    from .inputs import make_inputs as make_sample  # noqa: PLC0415

    inputs = make_sample(case)
    expected = reference(inputs)
    if case in LOW_AMPLITUDE_CASES:
        expected["low_amplitude_y"] = low_amplitude_reference(inputs)
    return inputs, expected


def execute(engine, inputs):
    y, (key, value, _), rows, codes, scales = _forward(engine, inputs)
    torch = engine.torch
    features = torch.cat((key, value.float().unsqueeze(1)), dim=1)
    return dict(
        rows=rows.view("u1")[None],
        codes=codes[None],
        scales=scales[None],
        kv=np.stack(np.split(engine.host(features), OWNERS, axis=-1)).reshape(OWNERS, len(rows), LOCAL_OUTPUT),
        y=y,
    )


def measure(inputs, actual, expected):
    from ...common.golden.recipes import measure_tensor  # noqa: PLC0415

    results = {k: tolerances.measure(actual[k], expected[k], tolerances.EXACT) for k in ("rows", "codes", "scales")}
    for name in ("kv", "y"):
        results[name] = measure_tensor(actual[name], expected[name])
    if "low_amplitude_y" in expected:
        token = LOW_AMPLITUDE_TOKEN
        results["low_amplitude_y"] = tolerances.measure(
            actual["y"][:, token : token + 1], expected["low_amplitude_y"], tolerances.EXACT
        )
    mask = inputs["image_mask"]
    if mask.any():
        results["masked_rows"] = tolerances.measure(
            actual["y"][:, mask].view("u4"), expected["y"][:, mask].view("u4"), tolerances.EXACT
        )
    return results


if __name__ == "__main__":
    from ...common.golden.recipes import c2_main  # noqa: PLC0415

    cases = ("fixed_batch", "masked", "remapped", "all_masked")
    raise SystemExit(c2_main("engram", cases, prepare, execute, measure))
