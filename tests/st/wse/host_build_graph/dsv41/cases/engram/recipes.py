# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check DSv4.1 Engram hashing, MX projection and native gate on A5."""

from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import engram, tolerances
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import RMS_NORM_EPS
from tests.st.wse.host_build_graph.dsv41.cases.engram import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers import c2_recipes


def prepare(case):
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    if case in golden.LOW_AMPLITUDE_CASES:
        expected["low_amplitude_y"] = golden.low_amplitude_reference(inputs)
    return inputs, expected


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
        hidden_size=engram.HIDDEN,
        hc_mult=engram.STREAMS,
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
    return engram.residual_shards(engine.host(y)), precomputed, rows, codes, scales


def residual(engine, inputs):
    """Return the layer residual without exporting standalone KV observations."""
    return _forward(engine, inputs)[0]


def execute(engine, inputs):
    y, (key, value, _), rows, codes, scales = _forward(engine, inputs)
    torch = engine.torch
    features = torch.cat((key, value.float().unsqueeze(1)), dim=1)
    return dict(
        rows=rows.view("u1")[None],
        codes=codes[None],
        scales=scales[None],
        kv=np.stack(np.split(engine.host(features), engram.OWNERS, axis=-1)).reshape(
            engram.OWNERS, len(rows), engram.LOCAL_OUTPUT
        ),
        y=y,
    )


def measure(inputs, actual, expected):
    results = {k: tolerances.measure(actual[k], expected[k], tolerances.EXACT) for k in ("rows", "codes", "scales")}
    for name in ("kv", "y"):
        results[name] = c2_recipes.measure_tensor(actual[name], expected[name])
    if "low_amplitude_y" in expected:
        token = golden.LOW_AMPLITUDE_TOKEN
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
    cases = ("fixed_batch", "masked", "remapped", "all_masked")
    raise SystemExit(c2_recipes.main("engram", cases, prepare, execute, measure))
