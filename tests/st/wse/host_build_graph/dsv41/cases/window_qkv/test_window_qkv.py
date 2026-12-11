# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.deploy import LAYOUT, owner_location
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.program import deploy_window_qkv

from . import application, golden


@pytest.mark.platforms(["wsesim"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(4)
@pytest.mark.parametrize("case", application.cases)
def test_window_qkv(case, st_device_ids, tmp_path, window_qkv_fixture_root):
    fixture_root = window_qkv_fixture_root

    def run(inputs):
        return deploy_window_qkv(inputs, device_ids=st_device_ids, build_dir=tmp_path / "build")

    def compare(output, expected=None, *, final_check=None, atol=0.0, rtol=0.0, max_nrms=None):
        if final_check:
            errors, elements = application.final_checks[final_check](case, output, fixture_root=fixture_root)
            assert elements > 0
            assert not errors, "\n".join(errors)
            return
        assert set(output) == set(range(len(expected)))
        for owner, reference in enumerate(expected):
            tolerance = golden.Tolerance(atol, rtol, 0, "window_qkv application") if max_nrms is not None else None
            result = golden.measure(output[owner], reference, tolerance)
            assert result["passed"], f"owner {owner}: {result}"
            if max_nrms is not None:
                assert result["nrms"] is not None and result["nrms"] <= max_nrms, f"owner {owner}: {result}"

    application.example(case, run, compare, fixture_root=fixture_root)


def test_qkv_owner_layout():
    for field, cores in (("QueryOwners", 16), ("KvOwners", 10), ("ReduceOwners", 8)):
        locations = [owner_location(rank) for rank in range(LAYOUT[field])]
        assert len(set(locations)) == len(locations)
        for device in range(4):
            assert [core for target, core in locations if target == device] == list(range(cores))
    assert LAYOUT["ReduceOffset"] == LAYOUT["KvOwners"] * 8 * 512 * np.dtype("<f4").itemsize
