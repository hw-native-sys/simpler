# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side acceptance checks for the SWA layer replay."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.golden import layer_math
from tests.st.wse.host_build_graph.dsv41.cases.common.golden import tolerances as layer_precision
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import logical_wo_weights, recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.cann_hc import hc_pre
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l0_swa.golden import measure_output, report_stages
from tests.st.wse.host_build_graph.dsv41.cases.operators.engram import golden as engram
from tests.st.wse.host_build_graph.dsv41.cases.operators.gate.golden import gate


def test_hc_pre_rounds_exponential_before_fp32_sigmoid():
    # Zero projection isolates the bias. exp(-0.4947720766067505) rounds to 0.6097098588943481 in FP32.
    x = np.ones((8, 4, 1), dtype=np.float32)
    bias = np.zeros(24, dtype=np.float32)
    bias[1] = np.float32(0.4947720766067505)
    result = hc_pre(x, np.ones((8, 4), "f4"), np.zeros((24, 4, 1), "f4"), np.ones(3, "f4"), bias)
    expected = np.float32(1) / (np.float32(1) + np.float32(0.6097098588943481)) + np.float32(1e-6)
    np.testing.assert_array_equal(result["coefficients"][:, 1], expected)


def test_swa_layer_reference_contract():
    assert {"make_inputs", "reference", "measure", "check"} <= set(golden.__all__)
    assert golden.reference is layer_math.layer_reference
    assert golden.measure is layer_precision.layer_measure
    assert golden.check is layer_precision.check


@pytest.mark.parametrize("layer", [0, 1])
def test_swa_comparisons_share_one_reference(monkeypatch, layer):
    sample = SimpleNamespace(options={"layer": layer})
    residual = object()
    engram_y = np.array([7], dtype=np.float32) if layer == 1 else None

    def apply(inputs):
        assert inputs is sample
        return residual, engram_y

    def evaluate(inputs, *, observations=None):
        assert inputs is residual
        if observations is not None:
            observations["attn_coefficients"] = 42
        return {"window": 3}

    monkeypatch.setattr(engram, "apply_to_layer", apply)
    monkeypatch.setattr(layer_math, "evaluate_swa", evaluate)
    monkeypatch.setattr(layer_math, "layer_outputs", lambda _inputs, result: result)
    stages = {}
    expected = {"window": 3}
    if engram_y is not None:
        expected["engram_y"] = engram_y
    assert context.reference(sample) == expected
    assert golden.reference(sample, observations=stages) == expected
    assert layer_math.layer_reference(sample, a5_mla=True, a5_mhc=True, wse_mhc=True) == expected
    assert stages == {"attn_coefficients": 42}


def test_swa_layer_checks_require_all_outputs():
    expected = {"selected": np.array([[1, 2]], dtype=np.int32)}
    actual = {"selected": np.array([[2, 1]], dtype=np.int32)}
    assert not golden.check(actual, expected)["selected"]["passed"]
    with pytest.raises(ValueError, match="missing=.*selected"):
        golden.check({}, expected)


@pytest.mark.parametrize("prefix", [[], [1.0]])
def test_engram_zero_owner_requires_exact_match(prefix):
    expected = np.array([*prefix, 0.0], dtype=np.float32)[:, None]
    outputs = {"engram_y": expected}
    actual = expected.copy()
    assert measure_output("engram_y", actual, outputs)["passed"]

    actual[-1, 0] = 0.001
    result = measure_output("engram_y", actual, outputs)
    assert not result["passed"]
    assert result["first_owner"] == len(prefix)


@pytest.mark.parametrize("error, passed", [(0.0079, True), (0.0081, False), (np.nan, False)])
def test_engram_checks_each_owner_independently(error, passed):
    expected = np.array([[100.0], [1.0]], dtype=np.float32)
    actual = expected.copy()
    actual[1, 0] += error
    result = measure_output("engram_y", actual, {"engram_y": expected})
    assert result["passed"] is passed
    if not passed:
        assert result["first_owner"] == 1


def test_wo_logical_weights_map_nz_blocks_and_scale_pairs():
    capture = {
        "wa": np.zeros((8, 32, 4096, 32), dtype=np.uint8),
        "sa": np.zeros((8, 64, 1024, 2), dtype=np.uint8),
        "wb": np.zeros((160, 8192, 32), dtype=np.uint8),
        "sb": np.zeros((128, 5120, 2), dtype=np.uint8),
    }
    capture["wa"][3, 2, 99, 7] = 11
    capture["sa"][3, 1, 71, 1] = 12
    capture["wb"][4, 3171, 9] = 13
    capture["sb"][49, 137, 1] = 14

    logical = logical_wo_weights(capture)
    assert logical["wa"][3, 71, 99] == 11
    assert logical["sa"][3, 71, 3] == 12
    assert logical["wb"][137, 3171] == 13
    assert logical["sb"][137, 99] == 14


def test_empty_compressed_selection_preserves_single_key_rounding():
    """An empty second pool must preserve the single-key BF16 midpoint result."""
    query = np.zeros((1, 512), dtype=np.float32)
    sink = np.array([3.511698007583618], dtype=np.float32)
    output = recipes_attention_rows(query, [np.ones_like(query), query[:0]], sink)
    np.testing.assert_array_equal(output, np.full_like(query, 0.0289306640625))


def test_gate_cutoff_tie_after_fp32_softplus_rounding():
    """Experts 5 and 6 round to zero in FP32, so stable Top-6 keeps expert 5."""
    hidden = np.ones((1, 1), dtype=np.float32)
    weights = np.zeros((384, 1), dtype=np.float32)
    weights[:7, 0] = [5, 4, 3, 2, 1, -20, -19]
    bias = np.zeros(384, dtype=np.float32)
    bias[7:] = -1  # Keep the remaining experts strictly below the cutoff.
    ids, scores = gate(hidden, weights, bias)
    np.testing.assert_array_equal(ids, [[0, 1, 2, 3, 4, 5]])
    assert scores[0, 5] == 0


@pytest.mark.parametrize("name", ["weights", "slot0_weight_3"])
def test_replay_gate_weight_budget(name):
    expected = {name: np.array([[[0.1]]], dtype=np.float32)}
    actual = expected[name].copy()
    actual += 0.0019
    assert measure_output(name, actual, expected)["passed"]
    actual += 0.0002
    assert not measure_output(name, actual, expected)["passed"]


def test_replay_reports_gate_weight_error():
    expected = {"weights": np.ones((8, 1, 6), dtype=np.float32)}
    actual = {"weights": expected["weights"].copy()}
    actual["weights"][3, 0, 1] += 0.02
    result = report_stages(actual, expected)["weights"]
    assert not result["passed"]
    assert result["first"] == [3, 0, 1]


def test_replay_requires_exactly_the_active_expert_rows():
    name = "slot0_result"
    expected = {name: np.zeros((1, 16, 5120), "f4"), "slot0_count": np.array([[[2]]], "<u8").view("u1")}
    assert measure_output(name, expected[name][:, :2], expected)["passed"]
    for rows in (1, 3, 16):
        assert not measure_output(name, expected[name][:, :rows], expected)["passed"]
