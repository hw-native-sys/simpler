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

from examples.a5.tensormap_and_ringbuffer.urma_deferred_completion_demo import (
    test_urma_deferred_completion_demo as demo,
)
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
def test_urma_standalone_selects_only_active_manual_cases(module, monkeypatch):
    selected = []

    def collect(module_name):
        classes = _discover_module_test_classes(sys.modules[module_name])
        with pytest.raises(ValueError, match="No cases matched"):
            _select_cases(classes, "a5", [], "exclude")
        selected.extend(_select_cases(classes, "a5", [], "include"))
        assert _select_cases(classes, "a5", [], "only") == selected

    monkeypatch.setattr(SceneTestCase, "run_module", staticmethod(collect))
    runpy.run_path(module.__file__, run_name="__main__")
    assert selected
    for _, case in selected:
        assert _request_bytes(case) <= _LIMIT_BYTES, case["name"]


def test_urma_standalone_keeps_exact_get_boundary_and_small_puts():
    cases = _select_cases([tmr.TestUrmaMultiJettyBoundaries, hbg.TestHbgUrmaQueues], "a5", [], "only")
    sizes = {case["name"]: _request_bytes(case) for _, case in cases}
    assert sizes["get_exact_j2"] == sizes["exact"] == _LIMIT_BYTES
    assert sizes["reused_small"] == 32 * 1024
    assert sizes["put_32mib"] == 32 * 1024 * 1024


def test_urma_standalone_preserves_domain_recreation_before_put():
    sequence = [
        "reused_small",
        "below",
        "exact",
        "exact_after_recreate",
        "put_32mib",
        "full_64_conditions",
    ]
    selectors = [("TestHbgUrmaQueues", name) for name in sequence]
    cases = [case for _, case in _select_cases([hbg.TestHbgUrmaQueues], "a5", selectors, "only")]
    assert [case["name"] for case in cases] == sequence
    assert cases[2]["params"] == cases[3]["params"]
    assert cases[3]["params"]["put"] == 0


def test_urma_large_get_cases_remain_discoverable_for_skip_audit():
    assert {case["name"] for case in tmr.TestUrmaMultiJettyLargeGets.CASES} == {
        f"get_{size}_j{jetties}" for size in ("above", "tail") for jetties in (1, 2)
    }
    assert len(tmr.TestUrmaMultiJettyTiming.CASES) == 4
    assert [case["name"] for case in hbg.TestHbgUrmaLargeGets.CASES] == ["above"]
    assert [case["name"] for case in deferred.TestUrmaChunkedFetch.CASES] == ["chunked_fetch"]


def test_a5_per_pr_keeps_only_the_basic_urma_get(tmp_path):
    suites = [
        path
        for root in ("tests/st/a5", "examples/a5")
        for path in sorted((ROOT / root).glob("*/urma_*"))
        if path.is_dir()
    ]
    # Explicitly skipped oversized transfers remain visible in both CI inventories.
    inventory = tmp_path / "inventory.json"
    result = _collect_a5(
        *suites,
        "examples/a5/tensormap_and_ringbuffer/host_comm_domain",
        "--manual=exclude",
        "-m",
        "not skip",
        "-p",
        "simpler_setup.tools.collection_inventory",
        "--collection-inventory",
        str(inventory),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cases = json.loads(inventory.read_text())["cases"]
    assert [case["nodeid"] for case in cases] == [
        "examples/a5/tensormap_and_ringbuffer/urma_deferred_completion_demo/"
        "test_urma_deferred_completion_demo.py::TestUrmaDeferredCompletionDemo::test_run"
    ]
    selected = _select_cases([demo.TestUrmaDeferredCompletionDemo], "a5", [], "exclude")
    assert [case["name"] for _, case in selected] == ["peer_fetch"]


def _collect_a5(*args):
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--platform=a5", *args],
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


def _host_urma_inventory(tmp_path, runtime, *suites):
    inventory = tmp_path / "inventory.json"
    result = _collect_a5(
        *suites,
        "examples/a5/host_mte_domain",
        f"--runtime={runtime}",
        "--level=3",
        "--manual=include",
        "--environment-receipts",
        "--verify-feature-coverage",
        "-p",
        "simpler_setup.tools.collection_inventory",
        "--collection-inventory",
        str(inventory),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    content = json.loads(inventory.read_text())
    assert not content["classification_errors"] and not content["collection_errors"] and not content["duplicates"]
    return content


def _host_urma_skips(host, scene):
    pcie_reason = "Cross-rank URMA reads of Host memory hit an ACK timeout with a PCIe Host-Device link"
    skips = {
        f"{host}::{scene}::test_run[{blocks}-{mode}]": pcie_reason
        for blocks in ("single_aiv", "multi_aiv")
        for mode in ("serial", "staged", "borrowed")
    }
    for mode in ("allocated", "borrowed"):
        skips[f"{host}::test_mpi_host_urma[{mode}]"] = pcie_reason
    return skips


def test_a5_tmr_urma_collection_only_allows_pcie_host_gather_skips(tmp_path):
    host = "examples/a5/tensormap_and_ringbuffer/host_comm_domain/test_host_comm_domain.py"
    content = _host_urma_inventory(tmp_path, "tensormap_and_ringbuffer", host)
    cases = {case["nodeid"]: case["feature"]["allowed_skip"] for case in content["cases"]}
    expected_skips = _host_urma_skips(host, "TestHostCommDomain")
    assert {nodeid: reason for nodeid, reason in cases.items() if reason is not None} == expected_skips
    assert set(content["policy"]["required_nodeids"]) == {
        "examples/a5/host_mte_domain/test_host_mte_domain.py::TestHostMteTmr::test_run"
    }


def test_a5_hbg_urma_collection_only_allows_pcie_host_gather_and_large_transfer_skips(tmp_path):
    scene_dir = ROOT / "tests/st/a5/host_build_graph"
    content = _host_urma_inventory(tmp_path, "host_build_graph", *sorted(scene_dir.glob("urma_*")))
    cases = {case["nodeid"]: case["feature"]["allowed_skip"] for case in content["cases"]}
    host = "tests/st/a5/host_build_graph/urma_host/test_urma_host.py"
    expected_skips = _host_urma_skips(host, "TestHbgHostGather")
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
    assert (
        "examples/a5/host_mte_domain/test_host_mte_domain.py::TestHostMteHbg::test_run"
        in content["policy"]["required_nodeids"]
    )
    assert content["policy"]["required_groups"] == ["program/host_build_graph"]
    assert f"{queues}::TestHbgUrmaQueues::test_run" in content["policy"]["required_nodeids"]
    assert set(content["policy"]["required_nodeids"]) == cases.keys() - expected_skips.keys()
