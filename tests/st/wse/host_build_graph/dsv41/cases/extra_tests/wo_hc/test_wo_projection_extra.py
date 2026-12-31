# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check WO Projection on one Device."""

import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.wo_hc.resident_chain import (
    check_completed_chain,
    run_resident_chain,
)
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("remapped", [False, True], ids=["default", "remapped"])
def test_whole_operator_finite_resident_chain(tmp_path, st_platform, st_device_ids, monkeypatch, remapped, request):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_resident_chain(
        tmp_path,
        platform=st_platform,
        device_ids=st_device_ids,
        remapped=remapped,
        chip_level=requested_chip_level(request),
    )


@pytest.mark.parametrize("different_cores", [False, True], ids=["reordered", "distinct-core-sets"])
def test_completed_chain(tmp_path, st_platform, st_device_ids, monkeypatch, different_cores):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        check_completed_chain(worker, st_device_ids, tmp_path, platform=st_platform, different_cores=different_cores)
