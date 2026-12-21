# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A direct SRAM reader and a foreign GM reader release different storage."""

import json

import pytest

from tests.st.wse.host_build_graph.shared_sync import reuse_program

pytestmark = [
    pytest.mark.usefixtures("shared_domain_profile"),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(8, aligned=True),
]


def test_direct_and_granted_readers_have_distinct_reuse_fences(tmp_path, st_platform, st_device_ids):
    devices = [st_device_ids[3], st_device_ids[0], st_device_ids[4]]
    reuse_program.run(tmp_path, st_platform, devices)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["status"] == "PASS" and len(result["events"]) == 2
    observed = set()
    for path in tmp_path.rglob("wse_sram.json"):
        layout = json.loads(path.read_text())
        device = layout["device_id"]
        observed.add(device)
        peers = {member for member in devices if member // 4 == device // 4}
        windows = layout["sram_domain_windows"]
        expected = {(peer, core) for peer in peers for core in range(len(layout["cores"]))}
        assert len(windows) == len(expected)
        assert {(row["device_id"], row["core"]) for row in windows} == expected
    assert observed == set(devices)
