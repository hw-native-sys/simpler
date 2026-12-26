# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the single-Device L2 layer and its resident consumers."""

import os
import uuid

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.conftest import dsv41_compilation_cache  # noqa: F401
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.application import cases
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.runner import (
    run_case,
    run_cross_batch,
    run_pair,
    run_rebind,
)
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
    pytest.mark.usefixtures("dsv41_compilation_cache"),
]


@pytest.mark.parametrize(
    "case,remap",
    [
        *(pytest.param(case, False, id=case) for case in cases),
        pytest.param("l2_c2_full", True, id="remapped"),
    ],
)
def test_whole_layer(case, remap, tmp_path, st_platform, st_device_ids, monkeypatch, request):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    if remap or os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    run_case(
        case,
        tmp_path,
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
        remap=remap,
    )


def test_delayed_index_writer(request, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(tmp_path / "delayed_index_writer" / "native"))
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    evidence = run_case(
        "l2_c2_full",
        tmp_path / "delayed_index_writer",
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
        publish_delay_iters=8_388_608,
    )
    assert evidence["sync_checked"] and evidence["functional"]["indexer"]["cache_targets"] == 128


def test_l2_selection_resident_l3(request, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_pair(
        tmp_path / "resident",
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
    )


def test_scan_attention_replay_and_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_rebind(
        tmp_path, platform=st_platform, device_id=st_device_ids[0], change="sink-and-visible", monkeypatch=monkeypatch
    )


def test_scan_attention_replay_changed_input_fresh(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_rebind(tmp_path, platform=st_platform, device_id=st_device_ids[0], change="x", monkeypatch=monkeypatch)


def test_l2_cross_batch_selection_lease(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    run_cross_batch(tmp_path, platform=st_platform, device_id=st_device_ids[0])
