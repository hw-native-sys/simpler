# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU reference for the two sliding-window layers."""

from pathlib import Path

import numpy as np

from ...common.golden import attention, cann_hc, engram, layer_math
from ...common.golden.backbone import sample
from ...common.golden.cann_hc import RMS_NORM_EPS
from ...common.golden.gate import gate_reference
from ...common.golden.generated_inputs import generated
from ...common.golden.numerics import bf16, mx_decode, rms_norm
from ...common.golden.projection import recipes_mx_dot, recipes_wo
from ...common.golden.quant import quantize
from ..production_moe import moe_outputs

__all__ = ["make_inputs", "reference"]


HC_EPS = 1e-6
CASE_LAYERS = {"l0_swa": 0, "with_engram": 1}


def make_inputs(case):
    if case not in CASE_LAYERS:
        raise ValueError(case)
    layer = CASE_LAYERS[case]
    return sample(
        dict(
            cache_capture=str(generated("window-20")),
            swa_sample=str(generated("swa")),
            swa_window_source=str(generated("c1")),
            layer=layer,
            step_budget=16000000000,
            input_pattern="embedding",
            full_backbone_image=True,
            stable_task_roster=True,
            attn_coeff_cube=True,
            ffn_coeff_cube=True,
            gate_cube=True,
            index_bf16_cube=True,
            c2_compressor_cube=True,
            index_key_cube=True,
        ),
        round_up_ep=True,
    )


def reference(inputs, *, stages=None):
    """Compute L0/L1 outputs and optionally record the intermediate tensors for replay."""
    inputs, engram_y = engram.apply_to_layer(inputs)
    cfg = inputs.options
    x, pre, fn, gamma, scale, bias, w, ws = inputs.front[0]
    mixing = cann_hc.hc_pre_rms(x, pre, fn, gamma, scale, bias, norm_eps=RMS_NORM_EPS, hc_eps=HC_EPS)
    encoded = mx_decode(*quantize(mixing["norm"], "ocp_e4m3"))
    qa = bf16(recipes_mx_dot(encoded, mx_decode(w, ws)))
    qr = rms_norm(qa, inputs.front[1], eps=RMS_NORM_EPS)
    q, kv, cos, sin = attention.window_projection(cfg, qr, mixing["norm"], bf16_angles=True)
    cache_dir = Path(cfg.get("rotated_cache_by_layer", {}).get(str(cfg["layer"]), cfg["cache_capture"]))
    initial = np.fromfile(cache_dir / "initial.bin", "u1").reshape(256, 544)
    slots = np.fromfile(cache_dir / "slots.bin", "<u4")
    gamma = attention.read_bf16(Path(cfg["kv_norm"]) / "gamma.bin", 512)
    window = attention.update_window(kv, gamma, cos, sin, initial, slots, norm_eps=RMS_NORM_EPS)
    visible, sink = inputs.sliding
    swa = attention.attend(q, window, visible, sink)
    projected = recipes_wo(*attention.wo_inputs(cfg, swa, cos, sin))
    coeff = mixing["coefficients"]
    residual, ffn = cann_hc.ffn_reference(x, projected, coeff, cfg["native_root"], norm_eps=RMS_NORM_EPS, hc_eps=HC_EPS)
    hidden = ffn["norm"]
    choices, weights = gate_reference(hidden, *inputs.gate)
    front = dict(dispatch_input=hidden, choices=choices, weights=weights)
    experts = moe_outputs(inputs, front)
    expected = layer_math.layer_outputs(inputs, dict(front, window=window, **experts))
    if engram_y is not None:
        expected["engram_y"] = engram_y
    if stages is not None:
        for slot in range(4):
            for field in ("rows", "codes", "scales"):
                key = f"slot{slot}_{field}"
                stages[key] = experts[key]
        stages.update(
            attn_coefficients=coeff,
            attn_norm=mixing["norm"],
            qa=qa,
            qr=qr,
            query=q,
            kv_projection=bf16(kv),
            window=window,
            swa=swa,
            wo=projected,
            attn_residual=residual,
            ffn_coefficients=ffn["coefficients"],
            ffn_norm=hidden,
            selected=choices,
            weights=weights[:, None, :],
        )
    return expected
