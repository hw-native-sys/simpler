# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The L4 SDMA scene distinguishes absent Fabric support from real failures."""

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


@pytest.mark.parametrize(
    "case",
    [
        ("", "[global domain rank 0] export Fabric handle -> 207000\n", "prepare", True),
        ("", "[global domain rank 0] export Fabric handle -> 207001\n", "prepare", False),
        ("", "[global domain rank 0] export Fabric handle -> 2070001\n", "prepare", False),
        ("", "[global domain rank 0] create local Fabric window -> 207000\n", "prepare", False),
        ("", "[global domain rank 0] export Fabric handle -> 207000\n", "dispatch failed", False),
        ("[global domain rank 0] export Fabric handle -> 207000\n", "new failure\n", "prepare", False),
    ],
)
def test_only_current_fabric_export_unsupported_can_skip(scene, tmp_path, monkeypatch, case):
    previous, diagnostic, error, unsupported = case
    monkeypatch.setattr(scene, "_host_log_directory", lambda: str(tmp_path), raising=False)
    log = tmp_path / "host.123.log"
    log.write_text(previous)
    message = "comm_global_domain_prepare failed with code -1" if error == "prepare" else error

    def fail(_allocate):
        with log.open("a") as stream:
            stream.write(diagnostic)
        raise RuntimeError(message)

    expected = pytest.skip.Exception if unsupported else RuntimeError
    with pytest.raises(expected):
        scene._run_peer_fetch(
            SimpleNamespace(run=fail, register=lambda graph, *, kind: graph),
            [0, 1],
            [],
            SimpleNamespace(close=lambda: None),
        )
