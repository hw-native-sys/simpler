# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The original full-size l2_c2_full layer case."""

import os
import uuid

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.application import (
    cases,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.runner import run_case, run_pair, run_rebind
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_layer(request, case, tmp_path, st_device_ids):
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


def test_delayed_index_writer(request, tmp_path, st_device_ids, monkeypatch):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    evidence = run_case(
        "l2_c2_full",
        tmp_path / "delayed_index_writer",
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
        publish_delay_iters=8_388_608,
    )
    assert evidence["sync_checked"] and evidence["functional"]["indexer"]["k_targets"] == 128


class RebindPrecisionMismatch(AssertionError):
    """Only the measured sink and visibility deviations after byte-equivalent rebinds."""


@pytest.mark.xfail(strict=True, raises=RebindPrecisionMismatch, reason="#3866 changed sink and visibility precision")
def test_scan_attention_replay_and_rebind(request, tmp_path, st_device_ids):
    checks = run_rebind(tmp_path / "rebind", st_device_ids, requested_chip_level(request))
    failures = {
        name: [(row["owner"], row["bad"]) for row in check["owners"] if not row["passed"]]
        for name, check in checks.items()
        if not check["passed"]
    }
    if failures:
        assert failures == {
            "weights": [(5, 2)],
            "slot0_result": [(0, 1189)],
            "slot1_result": [(0, 1337)],
            "slot2_result": [(0, 1794)],
            "slot3_result": [(0, 1439)],
        }
        raise RebindPrecisionMismatch(failures)


def test_l2_selection_resident_l3(request, tmp_path, st_device_ids):
    run_pair(tmp_path / "resident", st_device_ids, requested_chip_level(request))


def test_l2_cross_batch_selection_lease(request, tmp_path, st_device_ids):
    run_case(
        "l2_c2_full",
        tmp_path / "resident",
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
        cross_batch=True,
    )


def test_scan_attention_replay_changed_input_fresh(request, tmp_path, st_device_ids):
    run_rebind(tmp_path / "changed_input", st_device_ids, requested_chip_level(request), change_x=True)
