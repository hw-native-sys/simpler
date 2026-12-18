# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent sequential reference for the three-layer resident case."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import indexer, layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.expert_projection import down_rows, hidden_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import weights as fixture_weights
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.generated_inputs import generated
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16, decode_fp8, mx_decode
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.quant import quantize
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.golden import make_inputs as source_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.golden import evaluate as evaluate_l25


def make_inputs(case):
    l20 = source_inputs(case)
    l24 = replace(l20, options=dict(l20.options, layer=24, cache_capture=str(generated("window-24"))))
    l25 = replace(l20, options=dict(l20.options, layer=25, cache_capture=str(generated("window-25"))))
    seed = l20.options["index_seed"] + 4
    l24.index = dict(
        l20.index, operands=indexer.operands(seed), qweights=[indexer.qweights(seed, head) for head in range(32)]
    )
    return {20: l20, 24: l24, 25: l25}


def remote_expert_outputs(sample, result):
    """Return unweighted BF16 rows in [token, expert 3–5, hidden] order."""
    seed = sample.options.get("expert_seed", 41112)
    hidden = mx_decode(*quantize(result["dispatch_input"], "ocp_e4m3"))

    def remote_weights(seed, slot, rank, part, n, k):
        return fixture_weights(seed, slot + 3, rank, part, n, k, routed=True)

    rows = []
    for slot in range(3):
        codes, scales = hidden_rows(seed, slot, hidden, remote_weights, projection_bf16=False)
        rows.append(down_rows(seed, slot, codes, scales, remote_weights))
    return np.stack(rows, axis=1)


def combine(result, remote):
    """Combine the six routed rows and shared output in the local token order."""
    local = [
        {token: row for (rank, token), row in zip(mapping, rows, strict=True) if rank == 0}
        for mapping, rows in zip(result["mapping"], result["expert"], strict=True)
    ]
    weights = result["weights"]
    routed = np.zeros((8, 5120), "f4")
    for token, selected in enumerate(result["choices"]):
        if set(selected) != set(range(6)) or np.any(weights[token] == 0):
            raise ValueError("expected six distinct nonzero routes per token for the EP fixture")
        experts = [local[slot][token] for slot in range(3)] + list(remote[token])
        for choice, expert in enumerate(selected):
            routed[token] += weights[token, choice] * experts[expert]
    shared = np.stack([local[3][token] for token in range(len(weights))])
    moe = bf16(bf16(routed) + shared)
    coefficients = result["ffn_coeff"]
    combination = coefficients[:, 8:].reshape(8, 4, 4)
    z = result["post_z"]
    mixed = z[:, 0, None, :] * combination[:, 0, :, None]
    for stream in range(1, 4):
        mixed += z[:, stream, None, :] * combination[:, stream, :, None]
    return bf16(mixed + moe[:, None, :] * coefficients[:, 4:8, None]), coefficients[:, :4]


def with_boundary(sample, x, pre_mix, incoming):
    operands, qr_gamma = sample.front
    return replace(sample, front=((x, pre_mix, *operands[2:]), qr_gamma), incoming=incoming)


def x_shards(x):
    return x.reshape(8, 4, 80, 64).transpose(2, 0, 1, 3).reshape(80, 32, 64)


def evaluate_chain(inputs, *, actual_boundary=None):
    """Evaluate the CPU chain and produce the sample's unweighted EP returns."""
    expected = {}
    remote_outputs = {}
    for layer in (20, 24, 25):
        sample = inputs[layer]
        if layer != 20:
            if actual_boundary is not None:
                previous = 20 if layer == 24 else 24
                x = actual_boundary[f"l{previous}_x"].reshape(80, 8, 4, 64)
                x = x.transpose(1, 2, 0, 3).reshape(8, 4, 5120)
                pre_mix = actual_boundary[f"l{previous}_pre_mix"][0]
            sample = with_boundary(sample, x, pre_mix, incoming)  # noqa: F821 -- previous source loop iteration publishes incoming.
        result = evaluate_l25(sample) if layer == 25 else layer_math.evaluate_recipes(sample, wse_mhc=True)
        outputs = layer_math.tail_outputs(sample, result)
        for slot, width in enumerate((64, 64, 64, 128)):
            name = f"slot{slot}_result"
            rows = outputs[name][0]
            outputs[name] = rows.reshape(len(rows), -1, width).transpose(1, 0, 2)
        if layer != 25:
            outputs["selected_positions"] = layer_math.headers(result["ids"], 512)
        if layer == 20:
            candidates = [np.arange((len(row) + 7) // 8, dtype="<i4") for row in result["ids"]]
            if any(len(row) > 512 for row in result["ids"]):
                raise ValueError("sequential golden expects the short-history fixture")
            headers = layer_math.headers(candidates, 2048)
            incoming = dict(
                pool=result["pool"],
                candidates=headers.view("<i4")[:, 0, 1:],
                lengths=np.array([len(row) for row in candidates]),
                combined=[result["combined_k"]],
                combined_pages=sample.index["history"][1],
            )
            outputs.update(
                compressed_pool=result["pool"][None],
                candidate_blocks=headers,
                compressed_pages=sample.attention["table"].view("u1").reshape(1, 1, -1),
                combined_pages=sample.index["history"][1].view("u1").reshape(1, 1, -1),
            )
            for name in ("split_k", "split_s", "combined_k"):
                outputs[name] = np.broadcast_to(result[name], (8, *result[name].shape))
        elif layer == 24:
            incoming = dict(pool=incoming["pool"], table=sample.attention["table"], ids=result["ids"])
        remote = remote_expert_outputs(sample, result)
        remote_outputs[layer] = remote
        x, pre_mix = combine(result, remote)
        outputs["x"] = x_shards(x)
        outputs["pre_mix"] = np.broadcast_to(pre_mix, (80, 8, 4))
        expected.update({f"l{layer}_{name}": value for name, value in outputs.items()})
    return expected, remote_outputs


def reference(inputs, *, actual_boundary=None):
    """Recurse from logical inputs. Use actual_boundary only to diagnose a saved run."""
    expected, _ = evaluate_chain(inputs, actual_boundary=actual_boundary)
    return expected


def needs_precision_check(name):
    return name.endswith(("_x", "_pre_mix")) or (
        name.startswith(("l24_", "l25_")) and (name.endswith(("_window", "_result", "_weights")) or "_weight_" in name)
    )


def nrms(actual, expected):
    delta = actual.astype("f8") - expected
    return np.linalg.norm(delta) / max(np.linalg.norm(expected.astype("f8")), 1e-12)


def decode_window(rows):
    codes = decode_fp8(rows[:, :512]).reshape(-1, 16, 32)
    scales = (rows[:, 512:].copy().view("<u2").astype("<u4") << 16).view("<f4")
    return codes * scales[:, :, None]


def check_precision(case, tensors):
    inputs = make_inputs(case)
    return compare_precision(tensors, inputs, reference(inputs))


def compare_precision(tensors, inputs, independent):  # noqa: PLR0912 -- whole-chain precision categories.
    """Check downstream tensors against the independently propagated CPU state."""
    actual = {name: np.stack([shards[b] for b in sorted(shards)]) for name, shards in tensors.items()}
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
