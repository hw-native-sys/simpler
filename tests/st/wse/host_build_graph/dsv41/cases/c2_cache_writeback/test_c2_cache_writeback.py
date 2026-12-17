# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unchanged source whole-case precision with real native producer consumers."""

import os
import uuid

import pytest

from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from .application import cases
from .runner import run_case

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_case(request, case, tmp_path, st_device_ids, monkeypatch):
    if case == "delayed_index_writer":
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
            monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    run_case(case, tmp_path / case, chip_level=requested_chip_level(request), device_ids=st_device_ids)


@pytest.mark.parametrize("placement", ("swap", "scatter"))
def test_scan_writeback_placement(request, tmp_path, st_device_ids, monkeypatch, placement):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    devices = tuple(st_device_ids[i] for i in (2, 0, 3, 1))
    if placement == "swap":
        owners = [1, 0, *range(2, 120)]
    else:
        owners = [30 * child + (29 - 7 * core + child) % 30 for child in range(4) for core in range(30)]
    verdict = run_case(
        "scan_top512",
        tmp_path / placement,
        chip_level=requested_chip_level(request),
        device_ids=devices,
        scope_owners=owners,
    )
    update, scan = verdict["records"]
    assert update["replicas"] == owners[:8]
    assert update["writeback"]["kernel"] == (132 if placement == "swap" else 62)
    assert update["writeback"]["record_tables"] == (7 if placement == "swap" else 8)
    assert update["writeback"]["destination_bytes"] == 8 * 4 * 136
    assert scan["retrieval"]["actual_cache_endpoints"] == 2 * 120
    assert verdict["sync"]["status"] == "complete"


def test_c2_writeback_probe_targets_remapped_physical_owner(request, tmp_path, st_device_ids):
    owners = list(range(120))
    for left, right in ((114, 115), (0, 1), (2, 34)):
        owners[left], owners[right] = owners[right], owners[left]
    verdict = run_case(
        "single_page",
        tmp_path / "remapped",
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
        scope_owners=owners,
    )
    first = verdict["records"][0]
    assert first["probe"] == dict(owner=115, device=st_device_ids[3], core=25)
    assert first["replicas"] == [34, 5, 18, 26, 44, 65, 89, 110]
    writeback = first["writeback"]
    assert writeback["remote_replicas"] == [34, 44, 65, 89, 110]
    # Each local writer multicasts its 68-byte source to both cache layouts.
    assert writeback["record_tables"] == len(first["replicas"])
    assert writeback["destination_segments"] == 4 * len(first["replicas"]) * 4
    assert writeback["destination_bytes"] == 4 * len(first["replicas"]) * 136
    assert writeback["probe_reads"] == 4 * len(first["replicas"])
    assert writeback["probe_bytes"] == 16 * 68
