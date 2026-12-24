# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Selection and expected rank data for the two-card RDMA scenes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from simpler.workspace_config import RdmaConfig, normalize_workspace_configs

from examples.a2a3.tensormap_and_ringbuffer.rdma_async_completion_demo import test_rdma_async_completion_demo as demo
from examples.a5.tensormap_and_ringbuffer.rdma_deferred_completion_demo import test_rdma_deferred_completion_demo as a5

_ROOT = Path(__file__).resolve().parents[3]


def test_manual_mpi_rdma_and_mailbox_controls_remain_required(tmp_path):
    examples = ("allreduce", "domain_rank_map", "dual_domain_overlap", "ep_dispatch_combine", "ffn_tp_parallel")
    inventory = tmp_path / "inventory.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            demo.__file__,
            *(f"examples/workers/l3/{name}" for name in examples),
            "--collect-only",
            "--platform=a2a3",
            "--manual=only",
            "--environment-receipts",
            "--verify-feature-coverage",
            "-p",
            "simpler_setup.tools.collection_inventory",
            "--collection-inventory",
            str(inventory),
        ],
        cwd=_ROOT,
        env={key: value for key, value in os.environ.items() if not key.startswith("PYTEST_XDIST_")},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(inventory.read_text())
    required = data["policy"]["required_nodeids"]
    assert any(node.endswith("::test_mpi_rdma") for node in required)
    for name in examples:
        assert any(node.endswith(f"::test_{name}[mailbox]") for node in required)
        fabric = [
            case
            for case in data["cases"]
            if f"::test_{name}[" in case["nodeid"] and not case["nodeid"].endswith("[mailbox]")
        ]
        assert len(fabric) == 1 and fabric[0]["nodeid"] not in required
        assert (
            fabric[0]["feature"]["allowed_skip"]
            == "Direct MPI device domains require A3 Fabric on all allocated devices"
        )


@pytest.mark.parametrize("module,platform", [(demo, "a2a3"), (a5, "a5")])
@pytest.mark.parametrize(
    "options,expected", [([], pytest.ExitCode.NO_TESTS_COLLECTED), (["--manual", "only"], pytest.ExitCode.OK)]
)
def test_demo_requires_manual_selection(module, platform, options, expected):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", module.__file__, "--collect-only", "--platform", platform, "-q", *options],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == expected, result.stdout + result.stderr


@pytest.mark.parametrize(
    "scene_type,case",
    [
        (scene, case)
        for scene in (demo.TestRdmaAsyncCompletionDemo, a5.TestRdmaDeferredCompletionDemo)
        for case in scene.CASES
    ],
)
def test_both_destinations_receive_the_corresponding_peer_source(scene_type, case):
    scene = scene_type()
    assert case["config"]["device_count"] == 2
    params = case.get("params", {})
    args = scene.generate_args(params)
    if scene_type is demo.TestRdmaAsyncCompletionDemo:
        assert int(args.reuse_session) == int(case["name"] == "put_get_256b_reuse")
    sources = [args.put_src_0, args.put_src_1, args.get_src_0, args.get_src_1]
    for i, source in enumerate(sources):
        assert source.nbytes == 256 and torch.all(source != 0)
        assert all(torch.all(source != other) for other in sources[:i])
    for dest in (args.put_dst_0, args.put_dst_1, args.get_dst_0, args.get_dst_1):
        assert torch.count_nonzero(dest) == 0
    scene.compute_golden(args, params)
    assert torch.equal(args.put_dst_0, args.put_src_1)
    assert torch.equal(args.get_dst_0, args.get_src_1)
    assert torch.equal(args.put_dst_1, args.put_src_0)
    assert torch.equal(args.get_dst_1, args.get_src_0)


def test_a3_demo_requests_default_rdma_config_even_with_ip_environment(monkeypatch):
    monkeypatch.setenv("PTO_ROCE_IPS", "192.0.2.1,192.0.2.2")

    class StopAtDomainAllocationError(Exception):
        pass

    def check_domain_config(*, workspace_engines, **_):
        assert normalize_workspace_configs(workspace_engines) == (("rdma", RdmaConfig()),)
        raise StopAtDomainAllocationError

    orch = SimpleNamespace(get_or_allocate_domain=check_domain_config)
    with pytest.raises(StopAtDomainAllocationError):
        demo.rdma_host_orchestration(orch, None, None, None)
