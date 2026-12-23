# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Logical operands of the C1 layer fixtures, shared by the layer Goldens and the whole-layer replays.

Users are the L24 and L25 Goldens, the MoE reference in ``production_moe.py``
and the replay driver in ``c1_decoder_replay.py``. Each operand is read here
once, so the reference and the production layer receive the same values.
"""

from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import read_bf16


def expert_inputs(inputs):
    """Expert operands of the fixture: the seed and the expert weights."""
    return dict(options=dict(seed=inputs.options.get("expert_seed", 41112)), expert_weights=inputs.expert_weights)


def read_mx_weights(root, n, k, *, groups=()):
    """Read one MX projection as [N, K] codes and [N, K/32] scales."""
    codes = np.fromfile(root / "w_nz.bin", "u1").reshape(*groups, n // 32, k, 32)
    scales = np.fromfile(root / "w_scale.bin", "u1").reshape(*groups, k // 64, n, 2)
    return (
        codes.swapaxes(-1, -2).reshape(*groups, n, k),
        scales.swapaxes(-2, -3).reshape(*groups, n, k // 32),
    )


def front_inputs(sample):
    """Read the operands of the attention and FFN front that L24 and L25 share.

    The selection of the compressed cache is specific to each layer and is
    added by the caller.
    """
    opts, incoming = sample.options, sample.incoming
    (hidden, pre, fn, gamma, scale, base, wqa, wqa_scale), qr_gamma = sample.front
    window = Path(opts.get("rotated_cache_by_layer", {}).get(str(opts["layer"]), opts["cache_capture"]))
    native = Path(opts["native_root"])
    ffn = native / "ffn-hc-950"
    wo = Path(opts["capture_root"])

    operands = dict(
        hidden_states=hidden,
        pre_mix=pre,
        hc_attn_fn=fn,
        attn_gamma=gamma,
        hc_attn_scale=scale,
        hc_attn_base=base,
        wqa=wqa,
        wqa_scale=wqa_scale,
        qr_gamma=qr_gamma,
        kv_gamma=read_bf16(Path(opts["kv_norm"]) / "gamma.bin", 512),
        hc_ffn_fn=np.fromfile(ffn / "fn.bin", "<f4").reshape(24, 4, 5120),
        hc_ffn_scale=np.fromfile(ffn / "scales.bin", "<f4"),
        hc_ffn_base=np.fromfile(ffn / "base.bin", "<f4"),
        ffn_gamma=read_bf16(native / "norm-a3-D105/gamma.bin", 5120),
        gate_weight=sample.gate[0],
        gate_bias=sample.gate[1],
        window=np.fromfile(window / "initial.bin", "u1").reshape(256, 544),
        window_slots=np.fromfile(window / "slots.bin", "<u4"),
        window_visible=sample.attention["visible"],
        sink=sample.attention["sink"],
        compressed_pool=incoming["pool"],
        compressed_pages=incoming["table"],
    )
    for name in ("cos", "sin"):
        angles = Path(opts["rotation"]) / f"{name}.bin"
        operands[f"rope_{name}"] = np.fromfile(angles, "<f4").reshape(8, 64)[:, ::2]
    for name, directory, n, k, groups in (
        ("wqb", Path(opts["projection"]), 32768, 1280, ()),
        ("wkv", Path(opts["kv_projection"]), 512, 5120, ()),
        ("wo_a", wo / "D99", 1024, 4096, (8,)),
        ("wo_b", wo / "D102", 5120, 8192, ()),
    ):
        operands[name], operands[f"{name}_scale"] = read_mx_weights(directory, n, k, groups=groups)
    return operands
