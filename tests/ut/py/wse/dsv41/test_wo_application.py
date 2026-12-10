# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host checks for native output collection through the original WO final checks."""

from unittest.mock import patch

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import application, golden, program
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection.cases.wo_mx32_boundary import application as boundary


def owner_views(value):
    return {owner: value[:, 64 * owner : 64 * (owner + 1)].copy() for owner in range(80)}


@pytest.mark.parametrize("case", application.cases)
def test_example_runs_the_original_final_check(case):
    inputs = {"fixture": object()}
    expected = np.arange(8 * 5120, dtype="f4").reshape(8, 5120)
    results = []

    def execute(actual_inputs):
        assert actual_inputs is inputs
        return {"attention_out": owner_views(expected)}

    def compare(actual, *, final_check):
        results.append(program.check_outputs(case, actual, final_check=final_check))

    with (
        patch.object(golden, "make_inputs", return_value=inputs),
        patch.object(golden, "compute", return_value=expected),
        patch.object(golden, "logical_inputs", return_value={}),
    ):
        application.example(case, execute, compare)
    assert results == [dict(passed=True, elements=40960, final_check="operator_precision")]


def test_boundary_alias_keeps_the_original_operator_case():
    expected = np.ones((8, 5120), dtype="f4")
    inputs = {"fixture": object()}
    results = []

    def execute(actual_inputs):
        assert actual_inputs is inputs
        return {"attention_out": owner_views(expected)}

    def compare(actual, *, final_check):
        results.append(
            program.check_outputs("cross_core_peaks", actual, final_check=final_check, application_module=boundary)
        )

    with (
        patch.object(golden, "make_inputs", return_value=inputs) as make_inputs,
        patch.object(golden, "compute", return_value=expected),
        patch.object(golden, "logical_inputs", return_value={}),
    ):
        boundary.example("cross_core_peaks", execute, compare)
    assert results[0]["passed"]
    assert [call.args for call in make_inputs.call_args_list] == [("native_grouped_projection",)] * 2


@pytest.mark.parametrize("damage", ["missing_owner", "wrong_shape", "nonfinite", "last_owner"])
def test_original_final_check_rejects_invalid_native_outputs(damage):
    expected = np.ones((8, 5120), dtype="f4")
    shards = owner_views(expected)
    if damage == "missing_owner":
        del shards[79]
    elif damage == "wrong_shape":
        shards[79] = shards[79][:7]
    elif damage == "nonfinite":
        shards[79][0, 0] = np.nan
    else:
        shards[79][:] = 2
    with (
        patch.object(golden, "make_inputs", return_value={}),
        patch.object(golden, "logical_inputs", return_value={}),
        patch.object(golden, "compute", return_value=expected),
        pytest.raises(AssertionError),
    ):
        program.check_outputs("fixed_batch", shards, final_check="operator_precision")


@pytest.mark.parametrize("bad,passed", [(205, True), (206, False)])
def test_original_error_budget_applies_to_the_whole_output(bad, passed):
    expected = np.ones((8, 5120), dtype="f4")
    actual = expected.copy()
    actual.flat[:bad] = 2
    with (
        patch.object(golden, "make_inputs", return_value={}),
        patch.object(golden, "logical_inputs", return_value={}),
        patch.object(golden, "compute", return_value=expected),
    ):
        if passed:
            assert program.check_outputs("fixed_batch", owner_views(actual), final_check="operator_precision")["passed"]
        else:
            with pytest.raises(AssertionError):
                program.check_outputs("fixed_batch", owner_views(actual), final_check="operator_precision")


def test_native_build_spec_points_to_the_delivered_sources(tmp_path):
    spec = application.build_spec(dict(build_root=tmp_path, pto_isa_root=tmp_path / "pto"))
    assert spec["incore"].is_file() and spec["orchestration"].is_file()
    assert spec["build_root"] == tmp_path and spec["pto_isa_root"] == tmp_path / "pto"
