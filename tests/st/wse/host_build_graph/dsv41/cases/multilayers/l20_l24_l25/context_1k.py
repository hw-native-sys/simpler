# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resident execution with full candidate records over 1,017–1,024 visible positions."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from ...common.golden import layer_math
from ...layers.context_inputs import START_1K, source_inputs, window
from ...layers.context_selection import c1_full, reindex_sample
from ...layers.l25_c1_reuse import golden as l25
from . import golden
from .golden import decode_window, nrms


def make_inputs(case):
    if case != "l20_l24_l25":
        raise ValueError(case)
    source = source_inputs(20, START_1K)
    inputs = {20: source}
    for layer in (24, 25):
        opts = dict(source.options, layer=layer, cache_capture=window(layer, START_1K))
        inputs[layer] = replace(source, options=opts)
    inputs[24].index = reindex_sample(source.index, source.options["index_seed"] + 4)
    return inputs


def evaluate_chain(inputs):
    """Carry the CPU activation and full L20 block list through the original layer functions."""
    expected, remote = {}, {}
    x = pre_mix = incoming = None
    for layer in (20, 24, 25):
        sample = inputs[layer]
        if layer == 20:
            result = c1_full(sample, wse_mhc=True)
            records = layer_math.headers(result["candidates"], 2048).view("<i4")[:, 0]
            incoming = dict(
                pool=result["pool"],
                candidates=records[:, 1:],
                lengths=records[:, 0],
                combined=[result["combined_k"]],
                combined_pages=sample.index["history"][1],
            )
        else:
            sample = golden.with_boundary(sample, x, pre_mix, incoming)
            if layer == 24:
                result = layer_math.evaluate_recipes(sample, wse_mhc=True)
                incoming = dict(pool=incoming["pool"], table=sample.attention["table"], ids=result["ids"])
            else:
                result = l25.evaluate(sample)
        outputs = layer_math.layer_outputs(sample, result)
        for slot, width in enumerate((64, 64, 64, 128)):
            name = f"slot{slot}_result"
            rows = outputs[name][0]
            outputs[name] = rows.reshape(len(rows), -1, width).transpose(1, 0, 2)
        remote[layer] = golden.remote_expert_outputs(sample, result)
        x, pre_mix = golden.combine(result, remote[layer])
        outputs["x"] = golden.x_shards(x)
        outputs["pre_mix"] = np.broadcast_to(pre_mix, (80, 8, 4))
        expected.update({f"l{layer}_{name}": value for name, value in outputs.items()})
    return expected, remote


# The original check_precision constructs the short fixture internally.
# Keep its comparison body unchanged for the independently generated 1K reference.
def check_precision(case, tensors):  # noqa: PLR0912 -- retain the original whole-chain precision categories.
    """Check downstream tensors against the independently propagated CPU state."""
    actual = {name: np.stack([shards[b] for b in sorted(shards)]) for name, shards in tensors.items()}
    inputs = make_inputs(case)
    independent, _ = evaluate_chain(inputs)
    activation_limits = {20: 0.008, 24: 0.01, 25: 0.03}
    # Quantized windows and expert inputs amplify rounding across layer boundaries.
    window_limits = {24: 0.01, 25: 0.055}
    expert_limits = {24: 0.025, 25: 0.065}
    weight_tolerance = {24: (2e-5, 0.0008), 25: (1e-4, 0.006)}
    errors = []
    for name, value in actual.items():
        layer = int(name[1:3])
        expected = independent[name]
        if name.endswith("_window"):
            if not np.array_equal(value, np.broadcast_to(value[0], value.shape)):
                errors.append(f"{name}: window replicas differ")
            opts = inputs[layer].options
            window_dir = opts.get("rotated_cache_by_layer", {}).get(str(layer), opts["cache_capture"])
            updated = np.fromfile(Path(window_dir) / "slots.bin", "<u4")
            untouched = np.setdiff1d(np.arange(value.shape[1]), updated)
            if not np.array_equal(value[:, untouched], expected[:, untouched]):
                errors.append(f"{name}: historical window records differ")
            actual_rows = decode_window(value[0, updated])
            expected_rows = decode_window(expected[0, updated])
            for slot, row, ref in zip(updated, actual_rows, expected_rows, strict=True):
                error = nrms(row, ref)
                if not error <= window_limits[layer]:
                    errors.append(f"{name}: slot {slot} NRMS {error:.6g} exceeds {window_limits[layer]}")
        elif name.endswith("_x"):
            error = nrms(value, expected)
            if not error <= activation_limits[layer]:
                errors.append(f"{name}: end-to-end activation NRMS {error:.6g} exceeds {activation_limits[layer]}")
        elif name.endswith("_result"):
            # Axis 1 is the expert row. Compare each row across all hidden shards.
            for row in range(value.shape[1]):
                error = nrms(value[:, row], expected[:, row])
                if not error <= expert_limits[layer]:
                    errors.append(f"{name}: row {row} NRMS {error:.6g} exceeds {expert_limits[layer]}")
        else:
            if name.endswith("_pre_mix"):
                atol, rtol = 0.002, 0.012
                if not np.array_equal(value, np.broadcast_to(value[0], value.shape)):
                    errors.append(f"{name}: pre_mix replicas differ")
            else:
                atol, rtol = weight_tolerance[layer]
            if not (np.allclose(value, expected, atol=atol, rtol=rtol) and nrms(value, expected) <= 0.008):
                errors.append(f"{name}: output disagrees with the sequential CPU reference")
    return errors, sum(value.size for value in actual.values())
