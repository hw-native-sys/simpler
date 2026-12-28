# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the resident chain on the standard single-Device simulator."""

import json
import os
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L0_L39_CONFIG, build_profile, digest
from tests.st.wse.host_build_graph.dsv41.cases.conftest import dsv41_compilation_cache

__all__ = ["dsv41_compilation_cache", "wse_chain_worker"]


@pytest.fixture(autouse=True)
def chain_fixtures(tmp_path, monkeypatch, dsv41_compilation_cache):
    """Keep the chain inputs under the test workspace."""
    if "DSV41_FIXTURES" not in os.environ:
        monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))


@pytest.fixture
def wse_chain_work(tmp_path):
    return Path(os.environ.get("DSV41_MULTI_WORK", tmp_path))


@pytest.fixture
def wse_chain_worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        assert worker.device_memory().get_base_addr(coreid=143).nbytes > 0
        yield worker


@pytest.fixture(scope="module")
def wse_backbone_profile(tmp_path_factory):
    selected = os.environ.get("DSV41_PROFILE")
    if selected:
        profile = json.loads(Path(selected).read_text())
        if profile.get("config_sha256") == digest(L0_L39_CONFIG):
            for path, sha in profile["binaries"].items():
                if digest(path) != sha:
                    raise ValueError("selected runtime binary differs from its recorded SHA256: " + path)
            return profile
    root = tmp_path_factory.mktemp("dsv41-l0-l39-144core")
    return build_profile(L0_L39_CONFIG, root)


@pytest.fixture
def wse_backbone_worker(st_platform, st_device_ids, wse_backbone_profile):
    previous = RuntimeBuilder._LIB_DIR
    worker = None
    try:
        RuntimeBuilder._LIB_DIR = Path(wse_backbone_profile["lib_dir"])
        worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
        worker.init()
        assert worker.device_memory().get_base_addr(coreid=143).nbytes == (160 << 20) - (2 << 20)
        yield worker
    finally:
        try:
            if worker is not None:
                worker.close()
        finally:
            RuntimeBuilder._LIB_DIR = previous
