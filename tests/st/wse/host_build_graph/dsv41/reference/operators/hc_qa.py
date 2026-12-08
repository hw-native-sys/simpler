# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np

from tests.st.wse.host_build_graph.dsv41.reference.mhc import fixture
from tests.st.wse.host_build_graph.dsv41.reference.mix import hc_results
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16, mx_decode
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize


def make_inputs(case):
    operands = fixture(41080)
    if case == "boundary":
        x, pre, _, gamma, *_ = operands
        x[:3] = 0
        pre[:3] = [1, 0, 0, 0]
        # Unit Y exposes the Gamma values at the MX rounding and scale boundaries.
        x[1, 0] = 1
        groups = gamma.reshape(-1, 32)
        groups[0, :] = 0
        groups[0, :2] = [2.0**-122, -(2.0**-122)]
        groups[1, :6] = [1, 1.0625, 1.1875, -1.0625, -1.1875, -0.0]
        groups[2, :5] = [1.9921875, 0.5, -0.5, 0.00048828125, -0.00048828125]
        groups[3, :3] = [2, 1.9921875, -2]
        # Different magnitudes in the first and last shard test the global denominator.
        x[2, 0, 4] = 1
        x[2, 0, -1] = 128
    return operands, case


def reference(inputs):
    inputs, _ = inputs
    values = hc_results(*inputs[:6])
    codes, scales = quantize(values["norm"], "ocp_e4m3")
    weight = mx_decode(inputs[6], inputs[7])
    qa = bf16(mx_decode(codes, scales) @ weight.T)

    def shards(tensor):
        return tensor.reshape(8, 80, -1).transpose(1, 0, 2)

    return dict(
        y=shards(values["y"]),
        norm=shards(values["norm"]),
        coefficients=np.broadcast_to(values["coefficients"], (80, 8, 24)),
        qa=np.broadcast_to(qa, (80, 8, 1280)),
    )


def check_mx_panels(case, views):
    errors = []
    checked = 0
    for owner, norm in views["norm"].items():
        if not np.isfinite(norm).all():
            errors.append(f"core {owner}: nonfinite BF16 norm")
            continue
        codes, scales = quantize(norm, "ocp_e4m3")
        if case == "boundary" and np.any(norm[0]):
            errors.append(f"core {owner}: the zero input row produced a nonzero norm")
        checks = {
            "q": (views["q"][owner], codes),
            "qscale": (views["qscale"][owner], scales),
        }
        # Combined buffers hold the eight shared A rows followed by four private B panels.
        panel_codes = views["cube_a"][owner].ravel()
        panel_scales = views["cube_as"][owner].ravel()
        activation = panel_codes[: 8 * 128].reshape(8, 128)
        activation_scales = panel_scales[: 8 * 4].reshape(8, 4)
        checks["activation codes"] = (activation[:, :64], codes)
        checks["activation scales"] = (activation_scales[:, :2], scales)
        weight_padding = panel_codes[8 * 128 :].reshape(4, 128, 32)[:, 64:]
        weight_scale_padding = panel_scales[8 * 4 :].reshape(4, 32, 4)[:, :, 2:]
        for name, padding, expected in (
            ("activation code padding", activation[:, 64:], 0),
            ("activation scale padding", activation_scales[:, 2:], 127),
            ("weight code padding", weight_padding, 0),
            ("weight scale padding", weight_scale_padding, 127),
        ):
            checks[name] = (padding, expected)
        for name, (actual, expected) in checks.items():
            checked += actual.size
            if np.any(actual != expected):
                errors.append(f"core {owner}: incorrect {name}")
    return errors, checked
