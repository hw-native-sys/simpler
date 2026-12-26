# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare verified predecessor archives for the file-backed layer cases."""

import os
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec

from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import runner as l2
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import runner as l20
from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import runner as l24
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level


@pytest.fixture
def dsv41_predecessors(request, tmp_path, st_platform, st_device_ids, monkeypatch, dsv41_compilation_cache):
    selected = os.environ.get("DSV41_RUN_ROOT")
    if selected:
        return Path(selected)
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = request.node.path.parent.name
    chip_level = requested_chip_level(request)
    (device,) = st_device_ids
    options = dict(platform=st_platform, device_id=device, chip_level=chip_level)
    work = tmp_path / "predecessors"
    if case == "l3_c2_reuse":
        l2.run_case("l2_c2_full", work / "l2_c2_full", **options)
    else:
        l20.run_case("l20_c1_full", work / "l20_c1_full", **options)
        if case == "l25_c1_reuse":
            with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
                worker.init()
                binding, *_ = l24.run_with_worker(
                    worker, "l24_c1_reindex", work / "l24_c1_reindex", chip_level=chip_level
                )
                binding.batch.close()
    return root
