# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check single-layer invocations against completed predecessor archives."""

import pytest
from simpler import Worker

from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex.runner import run_with_worker
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def test_l24_c1_reindex(tmp_path, st_platform, st_device_ids, monkeypatch, request, dsv41_predecessors):
    case = "l24_c1_reindex"
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    if (dsv41_predecessors / "layers" / case / "run").exists():
        monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(tmp_path / "native"))
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as worker:
        worker.init()
        binding, *_ = run_with_worker(
            worker, case, tmp_path / "work", chip_level=requested_chip_level(request), device_ids=st_device_ids
        )
        binding.batch.close()
