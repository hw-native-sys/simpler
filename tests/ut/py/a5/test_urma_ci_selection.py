# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 URMA request limits in pytest and standalone discovery."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from simpler_setup.scene_test import SceneTestCase, _discover_module_test_classes, _select_cases
from tests.st.a5.host_build_graph.urma_queues import test_urma_queues as hbg
from tests.st.a5.tensormap_and_ringbuffer.urma_concurrent_senders import test_urma_concurrent_senders as senders
from tests.st.a5.tensormap_and_ringbuffer.urma_deferred_completion import test_urma_deferred_completion as deferred
from tests.st.a5.tensormap_and_ringbuffer.urma_multi_jetty import test_urma_multi_jetty as tmr

ROOT = Path(__file__).resolve().parents[4]
_LIMIT_BYTES = 256 * 1024 * 1024


def _request_bytes(case):
    # Concurrent senders default to a single tile per request.
    return case["params"].get("elems", senders.TILE_ELEMS) * 4


@pytest.mark.parametrize("module", [tmr, hbg, deferred], ids=["tmr", "hbg", "deferred"])
def test_urma_only_skips_oversized_requests(module):
    for cls in _discover_module_test_classes(module):
        marks = {mark.name for mark in getattr(cls, "pytestmark", [])}
        for case in cls.CASES:
            oversized = _request_bytes(case) > _LIMIT_BYTES
            assert ("skip" in marks) == oversized, case["name"]
            assert ("coverage_skip" in marks) == oversized, case["name"]


@pytest.mark.parametrize("module", [tmr, hbg, deferred], ids=["tmr", "hbg", "deferred"])
def test_urma_standalone_omits_oversized_requests(module, monkeypatch):
    selected = []

    def collect(module_name):
        classes = _discover_module_test_classes(sys.modules[module_name])
        selected.extend(_select_cases(classes, "a5", [], "include"))

    monkeypatch.setattr(SceneTestCase, "run_module", staticmethod(collect))
    runpy.run_path(module.__file__, run_name="__main__")
    assert selected
    for _, case in selected:
        assert _request_bytes(case) <= _LIMIT_BYTES, case["name"]


def test_urma_pr_keeps_exact_get_boundary_and_small_puts():
    cases = _select_cases([tmr.TestUrmaMultiJettyBoundaries, hbg.TestHbgUrmaQueues], "a5", [], "exclude")
    sizes = {case["name"]: _request_bytes(case) for _, case in cases}
    assert sizes["get_exact_j2"] == sizes["exact"] == _LIMIT_BYTES
    assert sizes["reused_small"] == 32 * 1024
    assert sizes["put_32mib"] == 32 * 1024 * 1024


def test_urma_pr_preserves_domain_recreation_before_put():
    cases = [case for _, case in _select_cases([hbg.TestHbgUrmaQueues], "a5", [], "exclude")]
    assert [case["name"] for case in cases] == [
        "reused_small",
        "below",
        "exact",
        "exact_after_recreate",
        "put_32mib",
        "full_64_conditions",
    ]
    assert cases[2]["params"] == cases[3]["params"]
    assert cases[3]["params"]["put"] == 0


def test_urma_large_get_cases_remain_discoverable_for_skip_audit():
    assert {case["name"] for case in tmr.TestUrmaMultiJettyLargeGets.CASES} == {
        f"get_{size}_j{jetties}" for size in ("above", "tail") for jetties in (1, 2)
    }
    assert len(tmr.TestUrmaMultiJettyTiming.CASES) == 4
    assert [case["name"] for case in hbg.TestHbgUrmaLargeGets.CASES] == ["above"]
    assert [case["name"] for case in deferred.TestUrmaChunkedFetch.CASES] == ["chunked_fetch"]


def test_a5_hbg_urma_collection_only_allows_pcie_host_gather_and_large_transfer_skips(tmp_path):
    scene_dir = ROOT / "tests/st/a5/host_build_graph"
    inventory = tmp_path / "inventory.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *sorted(scene_dir.glob("urma_*")),
            "--collect-only",
            "--platform=a5",
            "--runtime=host_build_graph",
            "--level=3",
            "--manual=include",
            "--environment-receipts",
            "--verify-feature-coverage",
            "-p",
            "simpler_setup.tools.collection_inventory",
            "--collection-inventory",
            str(inventory),
        ],
        cwd=ROOT,
        env={
            **{key: value for key, value in os.environ.items() if not key.startswith("PYTEST_XDIST_")},
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "PYTHONPATH": os.pathsep.join((str(ROOT), str(ROOT / "python"))),
        },
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(inventory.read_text())
    assert not content["classification_errors"] and not content["collection_errors"] and not content["duplicates"]
    cases = {case["nodeid"]: case["feature"]["allowed_skip"] for case in content["cases"]}
    host_gather = "tests/st/a5/host_build_graph/urma_host/test_urma_host.py::TestHbgHostGather::test_run"
    pcie_reason = "Cross-rank URMA reads of Host memory hit an ACK timeout with a PCIe Host-Device link"
    expected_skips = {
        f"{host_gather}[{blocks}-{mode}]": pcie_reason
        for blocks in ("single_aiv", "multi_aiv")
        for mode in ("serial", "staged")
    }
    queues = "tests/st/a5/host_build_graph/urma_queues/test_urma_queues.py"
    expected_skips[f"{queues}::TestHbgUrmaLargeGets::test_run"] = (
        "A5 URMA GETs over 256 MiB are isolated pending investigation (#3085)"
    )
    expected_skips[f"{queues}::TestHbgUrmaLargePuts::test_run"] = (
        "A5 URMA PUTs over 256 MiB can stall a device pair (#3085)"
    )
    assert {nodeid: reason for nodeid, reason in cases.items() if reason is not None} == expected_skips
    retained = "tests/st/a5/host_build_graph/urma_queues/test_urma_subdomains.py::test_retained_domains"
    assert {f"{retained}[subset]", f"{retained}[reordered]"} <= cases.keys()
    assert content["policy"]["required_groups"] == ["program/host_build_graph"]
    assert f"{queues}::TestHbgUrmaQueues::test_run" in content["policy"]["required_nodeids"]
    assert set(content["policy"]["required_nodeids"]) == cases.keys() - expected_skips.keys()
