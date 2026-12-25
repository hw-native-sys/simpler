# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The L4 SDMA scene propagates allocation failures after hardware qualification."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def scene():
    path = Path(__file__).resolve().parents[2] / "st/a2a3/tensormap_and_ringbuffer/sdma_l4_local/test_sdma_l4_local.py"
    spec = importlib.util.spec_from_file_location("sdma_l4_local_scene", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("error", ["comm_global_domain_prepare failed with code -1", "dispatch failed"])
def test_fabric_execution_failure_cannot_skip(scene, error):
    def fail(**kwargs):
        assert kwargs["members"] == [(0, 0), (1, 0)]
        raise RuntimeError(error)

    orch = SimpleNamespace(allocate_domain=fail)
    worker = SimpleNamespace(run=lambda graph: graph(orch, None, None), register=lambda graph, *, kind: graph)
    with pytest.raises(RuntimeError, match=error):
        scene._run_peer_fetch(worker, [0, 1], forward=object(), chip=object())
