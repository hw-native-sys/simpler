# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases; execution belongs to the validation owner."""

import json
import uuid

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.application import cases
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.resident_chain import run_resident_chain
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection.runner import run_case
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


@pytest.mark.parametrize("case", cases)
def test_whole_operator(request, case, tmp_path, st_device_ids, monkeypatch):
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    devices = tuple(st_device_ids)
    if case == "native_grouped_projection":
        devices = devices[::-1]
    work = tmp_path / case
    run_case(case, work, chip_level=requested_chip_level(request), device_ids=devices)
    for repetition in range(2):
        _check_group(work / f"capture-{repetition}", devices)


def _check_group(root, devices):
    """One task per Device, then ready and consumed across the full owner set."""
    events = [json.loads(line) for path in root.rglob("wse_barriers.*.jsonl") for line in path.read_text().splitlines()]
    expected = [(device, core, pe) for device in sorted(devices) for core in range(20) for pe in range(4)]
    starts = [r for r in events if r.get("kind") == "kernel" and r["phase"] == "begin"]
    assert sorted((r["device_id"], r["core_id"], r["pe_id"]) for r in starts) == expected
    assert len({(r["device_id"], r["task_id"]) for r in starts}) == 4
    barriers = [r for r in events if r.get("kind") == "group"]
    assert len(barriers) == 4 * len(expected)
    assert {(r["group_id"], r["group_device_count"], r["member_count"]) for r in barriers} == {(2, 4, 320)}
    assert len({r["group_generation"] for r in barriers}) == 1
    for epoch in (1, 2):
        for phase in ("arrive", "release"):
            participants = sorted(
                (r["rank"], (r["device_id"], r["core_id"], r["pe_id"]))
                for r in barriers
                if r["epoch"] == epoch and r["phase"] == phase
            )
            assert participants == list(enumerate(expected))


def test_whole_operator_finite_resident_chain(request, tmp_path, st_device_ids):
    run_resident_chain(
        tmp_path / "finite-resident-chain", chip_level=requested_chip_level(request), device_ids=st_device_ids
    )
