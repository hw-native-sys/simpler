# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit external work/fixture roots and an isolated 30-Core WSE model."""

import json
import os
from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile, probe
from tests.st.wse.host_build_graph.dsv41.cases.window_qkv.fixtures import workspace


@pytest.fixture(scope="session")
def dsv41_profile(tmp_path_factory):
    root = tmp_path_factory.mktemp("dsv41-runtime")
    return build_profile(L25_CONFIG, root)


@pytest.fixture
def dsv41_workspace(request, tmp_path, st_platform, st_device_ids, dsv41_profile):
    if st_platform != "wsesim":
        pytest.skip("The native DSv41 fixture targets wsesim")
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(dsv41_profile["lib_dir"])
    try:
        topology = probe(L25_CONFIG, dsv41_profile["lib_dir"], device_id=st_device_ids[0])
        topology["device_ids"] = list(st_device_ids)
        (tmp_path / "topology.json").write_text(json.dumps(topology, indent=2))
        with workspace(
            tmp_path,
            st_device_ids,
            fixtures=os.environ.get("DSV41_FIXTURES"),
            predecessors=os.environ.get("DSV41_RUN_ROOT"),
        ) as context:
            yield context
    finally:
        RuntimeBuilder._LIB_DIR = previous
