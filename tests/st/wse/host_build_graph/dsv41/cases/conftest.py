# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select isolated test libraries and fixture directories only during execution."""

import functools
import importlib
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

import pytest

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile, digest
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level


@pytest.fixture(autouse=True)
def check_layer_dispatch(request, monkeypatch):
    """Count the real layer invocation independently of predecessor generation."""
    layer = Path(request.node.path).parent.name
    if layer not in {"l20_c1_full", "l3_c2_reuse"}:
        return
    from simpler.orchestrator import Orchestrator  # noqa: PLC0415
    from simpler.worker import RunHandle, Worker  # noqa: PLC0415

    program = importlib.import_module(f"tests.st.wse.host_build_graph.dsv41.layers.{layer}.program")
    deploy = program.deploy

    @functools.wraps(deploy)
    def measured(*args, **kwargs):
        counts = {}

        def observe(cls, name):
            original = getattr(cls, name)
            counts[name] = 0

            @functools.wraps(original)
            def counted(*args, **kwargs):
                counts[name] += 1
                if name == "submit_next_level_group":
                    assert tuple(kwargs["workers"]) == (0, 1, 2, 3)
                return original(*args, **kwargs)

            patch.setattr(cls, name, counted)

        with monkeypatch.context() as patch:
            observe(Worker, "submit")
            observe(Orchestrator, "submit_next_level")
            observe(Orchestrator, "submit_next_level_group")
            observe(RunHandle, "wait")
            result = deploy(*args, **kwargs)
        assert counts == dict(submit=1, submit_next_level=0, submit_next_level_group=1, wait=1)
        return result

    monkeypatch.setattr(program, "deploy", measured)


def _expected_fences(operator, binding):
    # In the layer-capable operators the initial gather feeds local work.
    # Only a subsequent peer read needs a domain round.
    if operator == "k":
        return int(bool(binding.writeback and binding.writeback.counts))
    if operator == "q":
        return len(binding.gathers) - 1
    if operator == "ffn":
        return 1 + int(not binding.keep_down_shards)
    return {"gate": 4, "weights": 2, "lm_head": 0, "wo_input": 0}.get(operator)


@pytest.fixture(autouse=True)
def check_operator_dispatch(request, monkeypatch):
    """Count actual NEXT_LEVEL calls inside one operator, excluding standalone fixture producers."""
    operator = Path(request.node.path).parent.name
    fetch = operator in {"c1_reindex_fa", "c1_reuse_fa", "c2_reuse_fa"}
    if not fetch and operator not in {
        "q",
        "k",
        "weights",
        "ffn",
        "gate",
        "lm_head",
        "wo_input",
        "c1_compressor",
        "wo_projection",
        "hc_ffn",
        "mla_prolog",
    }:
        yield
        return
    module = importlib.import_module(
        "tests.st.wse.host_build_graph.dsv41.common.sparse_attn.fetch"
        if fetch
        else f"tests.st.wse.host_build_graph.dsv41.operators.{operator}.kernels.orchestration.deploy"
    )
    if fetch:
        binding, method = module.Deployment, "launch"
    elif operator == "c1_compressor":
        binding, method = module.Deployment, "_submit_batch"
    elif operator in {"weights", "wo_input", "wo_projection", "hc_ffn"}:
        binding, method = module.Deployment, "launch_into"
    else:
        binding, method = module.Binding, "launch"
    original = getattr(binding, method)
    captures = Counter()

    @functools.wraps(original)
    def checked(self, orch, *args, **kwargs):
        calls = []

        class Counted:
            def __getattr__(self, name):
                target = getattr(orch, name)
                if name not in {"submit_next_level", "submit_next_level_group"}:
                    return target

                def record(*args, **kwargs):
                    calls.append(name)
                    return target(*args, **kwargs)

                return record

        result = original(self, Counted(), *args, **kwargs)
        assert calls == ["submit_next_level_group"], (operator, calls)
        if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
            expected = _expected_fences(operator, self)
            if expected is not None:
                submission, config = args[:2]
                captures[Path(config.output_prefix), submission.handle.digest.hex(), expected] += 1
        return result

    monkeypatch.setattr(binding, method, checked)
    yield
    if captures:
        from .common.task_barrier import check_operator_trace  # noqa: PLC0415

        for (path, digest, expected), count in captures.items():
            check_operator_trace(path, digest, expected, count)


@pytest.fixture
def dsv41_compilation_cache(monkeypatch):
    from simpler_setup import scene_test_cache  # noqa: PLC0415
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415
    from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

    original = KernelCompiler.compile_incore

    @functools.wraps(original)
    def cached(compiler, source_path, core_type="aiv", pto_isa_root=None, extra_include_dirs=None, build_dir=None):
        def compile_binary():
            return original(compiler, source_path, core_type, pto_isa_root, extra_include_dirs, build_dir)

        if compiler.platform != "wsesim":
            return compile_binary()
        token = compiler.incore_compile_cache_token(core_type)
        if "wse_tile_probe" in token:
            return compile_binary()
        root = Path(pto_isa_root or ensure_pto_isa_root())
        include_dirs = [root / "include", root / "include/pto", *compiler.get_incore_include_dirs()]
        include_dirs.extend(extra_include_dirs or ())
        key = scene_test_cache.compile_artifact_key(
            dict(
                kind="dsv41_wse_incore",
                platform=compiler.platform,
                host_platform=sys.platform,
                host_machine=platform.machine(),
                compiler=token,
            ),
            [(source_path, include_dirs), (compiler.platform_dir / "include/wse/linx_kernel_entry.h", include_dirs)],
        )
        return scene_test_cache.get_or_compile_incore(key, compile_binary)

    monkeypatch.setattr(KernelCompiler, "compile_incore", cached)


def _prepare_predecessors(names, run_root, work, device_ids, monkeypatch, chip_level):
    from simpler.worker import Worker  # noqa: PLC0415

    for name in names:
        runner = importlib.import_module(f"tests.st.wse.host_build_graph.dsv41.cases.layers.{name}.runner")
        with monkeypatch.context() as environment:
            environment.setenv("DSV41_NATIVE_EXPORT_ROOT", str(run_root / "layers" / name / "run"))
            if name == "l2_c2_full":
                runner.run_case(name, work / name, device_ids=device_ids, chip_level=chip_level)
                continue
            worker = Worker(
                level=3,
                platform="wsesim",
                runtime="host_build_graph",
                transport="local",
                device_ids=device_ids,
                num_sub_workers=0,
            )
            try:
                worker.init()
                runner.run_with_worker(worker, name, work / name, device_ids=device_ids, chip_level=chip_level)
            finally:
                worker.close()


@pytest.fixture(scope="session")
def dsv41_profiles(tmp_path_factory):
    profiles = {}

    def select(config):
        config = Path(config).resolve(strict=True)
        if config not in profiles:
            root = tmp_path_factory.mktemp("dsv41_" + config.stem)
            profiles[config] = root / "profile.json"
            build_profile(config, root)
        return profiles[config]

    return select


@pytest.fixture(autouse=True)
def dsv41_profile(request, tmp_path, monkeypatch, dsv41_profiles, dsv41_compilation_cache):
    relative = Path(request.node.path).relative_to(Path(__file__).parent)
    config = L25_CONFIG
    selected = os.environ.get("DSV41_PROFILE")
    path = Path(selected) if selected else dsv41_profiles(config)
    if path.is_dir():
        path /= "profile.json"
    profile = json.loads(path.read_text())
    if profile["config_sha256"] != digest(config):
        raise ValueError("DSV41_PROFILE does not match the selected case's explicit test configuration")
    hardware = profile["hardware"]
    expected = json.loads(config.read_text())["hardware"]
    if hardware != expected:
        raise ValueError("DSV41_PROFILE hardware differs from the selected test configuration")
    for filename, expected_digest in profile["binaries"].items():
        if digest(filename) != expected_digest:
            raise ValueError("DSV41_PROFILE runtime binary differs from its recorded SHA256: " + filename)
    monkeypatch.setenv("DSV41_PROFILE", str(path))
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    for name, destination in (
        ("DSV41_FIXTURES", "fixtures"),
        ("DSV41_LAYER_WORK", "layers"),
        ("DSV41_MULTI_WORK", "multilayers"),
    ):
        if name not in os.environ:
            monkeypatch.setenv(name, str(tmp_path / destination))
    if "DSV41_RUN_ROOT" not in os.environ:
        run_root = tmp_path / "runs"
        run_root.mkdir()
        monkeypatch.setenv("DSV41_RUN_ROOT", str(run_root))
        predecessors = {
            "l3_c2_reuse": ("l2_c2_full",),
            "l24_c1_reindex": ("l20_c1_full",),
            "l25_c1_reuse": ("l20_c1_full", "l24_c1_reindex"),
        }
        names = predecessors.get(relative.parts[1], ()) if relative.parts[0] == "layers" else ()
        if names:
            _prepare_predecessors(
                names,
                run_root,
                tmp_path / "predecessors",
                request.getfixturevalue("st_device_ids"),
                monkeypatch,
                requested_chip_level(request),
            )
    return profile
