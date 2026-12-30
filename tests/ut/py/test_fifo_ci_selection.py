# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cloudpickle
import pytest

from tests.st.a2a3.host_build_graph.worker_async_fifo import test_worker_async_fifo as fifo

_ROOT = Path(__file__).resolve().parents[3]
_FIFO = "tests/st/a2a3/host_build_graph/worker_async_fifo"


def _collect_fifo_nodes(*selection, platform="a2a3"):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", _FIFO, "--collect-only", "--platform", platform, "-q", *selection],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return sorted(line for line in result.stdout.splitlines() if line.startswith("tests/st/") and "::" in line)


def test_default_ci_sweep_collects_all_fifo_cases():
    nodes = _collect_fifo_nodes("--level", "3")
    forms = ("single", "explicit", "template")
    network1 = sorted(
        f"{_FIFO}/test_mpi_retained_peer.py::test_mpi_same_domain_peer_network1[{first}-{second}]"
        for first in forms
        for second in forms
    )
    assert _collect_fifo_nodes("--level", "4", "-m", "not coverage_skip") == network1
    assert _collect_fifo_nodes() == sorted(nodes + network1)
    assert len(nodes) == 19
    assert sum("independent-input" in node for node in nodes) == 2
    assert sum("shared-read-only-input" in node for node in nodes) == 2
    for multi_rank in (
        fifo.TestWorkerAsyncWholeRunFifoTmrMultiRank,
        fifo.TestWorkerAsyncWholeRunFifoHbgMultiRank,
        fifo.TestWorkerAsyncRetainedDomainFifoHbgMultiRank,
        fifo.TestWorkerAsyncRetainedDomainFifoTmrMultiRank,
    ):
        assert sum(f"::{multi_rank.__name__}::test_run" in node for node in nodes) == 1
    assert sum("::test_a_run_whose_cleanup_touches_the_device_degrades_to_depth_one" in node for node in nodes) == 2
    for name in (
        "TestWorkerAsyncIndependentDomainsHbg",
        "TestWorkerAsyncIndependentDomainsTmr",
        "TestWorkerAsyncRetainedDomainFifoHbgMultiRank",
        "TestWorkerAsyncRetainedDomainFifoTmrMultiRank",
        "TestWorkerAsyncRetainedDomainJoinedHbgSingleRank",
        "TestWorkerAsyncRetainedDomainJoinedTmrSingleRank",
        "TestWorkerAsyncRetainedDomainJoinedReleaseHbgSingleRank",
        "TestWorkerAsyncRetainedDomainJoinedReleaseTmrSingleRank",
        "TestWorkerAsyncRetainedDomainPeerFenceHbg",
        "TestWorkerAsyncRetainedDomainPeerFenceTmr",
        "TestWorkerAsyncWholeRunFifoHbgMultiRank",
    ):
        assert any(f"::{name}::test_run" in node for node in nodes)


def test_manual_fifo_subtree_requires_fabric():
    case = "test_mpi_two_root_requests_one_subtree"
    nodes = _collect_fifo_nodes("--manual", "only", "-m", "direct_mpi and requires_capability", "-k", case)
    forms = ("explicit", "single", "template")
    assert nodes == [f"{_FIFO}/test_mpi_retained_peer.py::{case}[{form}]" for form in forms]


@pytest.mark.parametrize("cls", [fifo.TestWorkerAsyncWholeRunFifo, fifo.TestWorkerAsyncWholeRunFifoTmr])
def test_standalone_runs_fifo_checks(cls):
    scene = cls()
    calls = []
    scene.test_a_run_whose_cleanup_touches_the_device_degrades_to_depth_one = lambda *_args: calls.append("cleanup")
    scene.test_run = lambda _platform, _worker, shared: calls.append(shared)
    scene._run_and_validate_l3(SimpleNamespace(_config={"platform": "a2a3"}), {}, {}, cls.CASES[0])
    assert calls == ["cleanup", False, True]


def test_default_subtask_callable_preserves_signals_in_fresh_process(tmp_path):
    payload = tmp_path / "subtask.pkl"
    payload.write_bytes(cloudpickle.dumps(fifo._wait_for_release))
    fifo._SUB_ENTERED.clear()
    fifo._SUB_RELEASE.set()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import cloudpickle, sys; from pathlib import Path; "
                "cloudpickle.loads(Path(sys.argv[1]).read_bytes())(None)",
                str(payload),
            ],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert fifo._SUB_ENTERED.wait(0), "the child did not signal the parent's fence"
    finally:
        fifo._SUB_ENTERED.clear()
        fifo._SUB_RELEASE.clear()


def test_a5_peer_reads_require_local_fabric_only_for_local_allocations():
    forms = ("explicit", "single", "template")
    prefix = f"{_FIFO}/test_mpi_retained_peer.py"
    local = _collect_fifo_nodes("--manual", "only", "-m", "direct_mpi and requires_capability", platform="a5")
    assert local == [f"{prefix}::test_mpi_prepare_failure_during_peer_read"] + [
        f"{prefix}::{name}[a5-{form}]"
        for name in ("test_mpi_same_domain_peer_enqueue_and_result", "test_mpi_two_root_requests_one_subtree")
        for form in forms
    ]
    remote = _collect_fifo_nodes("--manual", "only", "--level", "4", "-m", "not requires_capability", platform="a5")
    assert remote == [
        f"{prefix}::test_mpi_same_domain_peer_network1[{first}-{second}]" for first in forms for second in forms
    ]
