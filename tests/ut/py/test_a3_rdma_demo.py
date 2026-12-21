# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Selection and expected rank data for the two-card RDMA scenes."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from simpler.workspace_config import RdmaConfig, normalize_workspace_configs

from examples.a2a3.tensormap_and_ringbuffer.rdma_async_completion_demo import test_rdma_async_completion_demo as demo
from examples.a5.tensormap_and_ringbuffer.rdma_deferred_completion_demo import test_rdma_deferred_completion_demo as a5
from tools.ci import hcomm_rdma

_ROOT = Path(__file__).resolve().parents[3]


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


@pytest.mark.parametrize("cached", [False, True])
def test_watch_prepare_requires_a_readable_disk_callable(tmp_path, monkeypatch, cached):
    monkeypatch.setattr(hcomm_rdma, "DATA", tmp_path / "put_get.pt")
    compiled = []
    loads = []

    def compile_spec(spec, platform, runtime, key, *, cache_only):
        assert compiled == ["a2a3"] and cache_only
        loads.append((spec["name"], platform, runtime, key))
        if not cached:
            raise RuntimeError("Missing prepared callable")
        return object()

    monkeypatch.setattr(hcomm_rdma.Demo, "build_callable", lambda self, platform: compiled.append(platform))
    monkeypatch.setattr(hcomm_rdma, "compile_chip_callable_spec", compile_spec)
    if cached:
        hcomm_rdma.prepare()
        assert hcomm_rdma.DATA.is_file()
        params = hcomm_rdma.CASE["params"]
        prepared = hcomm_rdma.PreparedDemo()
        inputs = prepared.generate_args(params)
        assert inputs.reuse_session == 0
        golden = inputs.clone()
        prepared.compute_golden(golden, params)
        assert torch.equal(golden.put_dst_0, inputs.put_src_1)
        assert torch.equal(golden.get_dst_1, inputs.get_src_0)
    else:
        with pytest.raises(RuntimeError, match="Missing prepared callable"):
            hcomm_rdma.prepare()
        assert not hcomm_rdma.DATA.exists()
    scene = demo.TestRdmaAsyncCompletionDemo
    key = hcomm_rdma.l3_compile_cache_key(scene.__module__, scene.__qualname__, "rdma", "a2a3", scene._st_runtime)
    assert loads == [("rdma", "a2a3", scene._st_runtime, key)]


@pytest.mark.parametrize("case", hcomm_rdma.Demo.CASES, ids=lambda case: case["name"])
def test_watch_preserves_rdma_session_mode(tmp_path, monkeypatch, case):
    monkeypatch.setattr(hcomm_rdma, "CASE", case)
    monkeypatch.setattr(hcomm_rdma, "DATA", tmp_path / "put_get.pt")
    monkeypatch.setattr(hcomm_rdma.Demo, "build_callable", lambda self, platform: None)
    monkeypatch.setattr(hcomm_rdma, "load_prepared_callable", lambda: ("rdma", object()))

    hcomm_rdma.prepare()
    params = case["params"]
    args = hcomm_rdma.PreparedDemo().generate_args(params)
    assert args.reuse_session == int(params["reuse_session"])
