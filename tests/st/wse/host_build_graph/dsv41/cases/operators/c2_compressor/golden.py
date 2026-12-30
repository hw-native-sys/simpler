# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


from functools import partial
from types import SimpleNamespace

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import recipes as c2_recipes
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.index_projection import (
    compressor_outputs,
)

from .inputs import CASES, make_inputs


def reference(inputs):
    return compressor_outputs(inputs)


def prepare(case):
    inputs = make_inputs(case)
    expected = reference(inputs)
    if "following" in inputs:
        first = reference({k: v for k, v in inputs.items() if k != "following"})
        expected.update({"first_" + k: v for k, v in first.items()})
    return inputs, expected


def _decomposed_pool(engine, start, *, x, wkv, wgate, state_cache, cmp_ratio, **metadata):
    # Single-sequence BS8 fallback for the Recipes TH prologue on older CANN.
    torch = engine.torch
    if cmp_ratio != 2 or len(x) != 8 or state_cache.shape != (1, 2, 1024):
        raise ValueError("decomposed pooling requires C2, eight tokens and one two-slot ring")
    kv, gate = (engine.npu.npu_fused_matmul(x, w.T, fused_op_type="16cast32") for w in (wkv, wgate))
    projected = torch.cat((kv, gate), dim=-1)
    if start % 2:
        pairs = torch.cat((state_cache[0, :1], projected[:-1]))
    else:
        pairs = projected
    values, logits = pairs.reshape(4, 2, 1024).chunk(2, dim=-1)
    pooled = (values * torch.softmax(logits, dim=1)).sum(dim=1)
    state_cache[0, start % 2].copy_(projected[-2])
    state_cache[0, 1 - start % 2].copy_(projected[-1])
    return torch.cat((pooled, torch.zeros_like(pooled[:1]))).to(x.dtype)


def compress(engine, inputs, hidden, angles, state=None, *, rms_norm_eps=1e-6):
    from models.deepseek_v4_1.models.modules.compressor import Compressor  # noqa: PLC0415

    torch = engine.torch
    if state is None:
        # Slot 0 holds the even token forming a pair with the next odd token.
        state = engine.tensor(np.stack((inputs["state"], np.zeros_like(inputs["state"])))[None])
    tokens, width = hidden.shape
    count = tokens // 2
    # The TH compressor reserves an extra row per sequence. The layer
    # consumes only complete pairs, even when the operator returns padding.
    capacity = count + 1
    cs = np.zeros((capacity, 32, 2), dtype=np.float32)
    cs[:count] = angles[:count]
    cs[count:, :, 0] = 1
    rope = tuple(engine.tensor(np.repeat(cs[:, :, lane], 2, axis=1), torch.bfloat16) for lane in (0, 1))
    if getattr(engine, "decompose_compressor", False):
        compressor = partial(_decomposed_pool, engine, inputs["start"])
    else:
        from cann_ops_transformer.ops.ds41 import compressor  # noqa: PLC0415
    context = SimpleNamespace(
        dim=width,
        head_dim=512,
        rope_head_dim=64,
        partial_slice=[448, 512],
        compress_ratio=2,
        wkv=SimpleNamespace(weight=engine.tensor(inputs["wk"], torch.bfloat16)),
        wgate=SimpleNamespace(weight=engine.tensor(inputs["wg"], torch.bfloat16)),
        norm=SimpleNamespace(weight=engine.tensor(inputs["gamma"], torch.bfloat16), variance_epsilon=rms_norm_eps),
        compressor_ops=compressor,
    )
    meta = dict(
        cos_sin={"c2a": rope},
        cu_seq_lens_q=engine.tensor([0, tokens], torch.int32),
        seq_used_q=engine.tensor([tokens], torch.int32),
        start_pos=engine.tensor([inputs["start"]], torch.int32),
        block_table={"c2a_cmp_state": engine.tensor([[0]], torch.int32)},
    )
    kv, latent = Compressor.compressor_prolog(context, hidden, meta, SimpleNamespace(state_cache=state))
    return kv[:count], latent[:count], state


def execute(engine, inputs):
    state = None
    actual = {}
    for batch, key in enumerate(("x", "following") if "following" in inputs else ("x",)):
        data = dict(inputs, start=inputs["start"] + batch * 8)
        _, latent, state = compress(engine, data, engine.tensor(data[key], engine.torch.bfloat16), data["cs"], state)
        prefix = "first_" if batch == 0 and "following" in inputs else ""
        actual[prefix + "c2_state"] = engine.host(state[0, 0]).reshape(2, 8, 64).transpose(1, 0, 2)
        actual[prefix + "latent_k64"] = engine.host(latent).reshape(4, 8, 64).transpose(1, 0, 2)
    return actual


def measure(inputs, actual, expected):
    return {
        key: c2_recipes.measure_tensor(actual[key], value, state=key.endswith("c2_state"))
        for key, value in expected.items()
    }


if __name__ == "__main__":
    raise SystemExit(c2_recipes.c2_main("c2_compressor", CASES, prepare, execute, measure))
