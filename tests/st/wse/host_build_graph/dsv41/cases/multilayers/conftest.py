# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the resident chain on the standard single-Device simulator."""

import os
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec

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
        memory = worker.device_memory()
        assert memory.get_base_addr(coreid=119).nbytes == 158 << 20
        with pytest.raises((ValueError, IndexError, RuntimeError)):
            memory.get_base_addr(coreid=120)
        yield worker
