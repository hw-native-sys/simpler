# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tests for KernelCompiler host toolchain selection."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import sleep
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5", "a5sim"])
@pytest.mark.parametrize(("sanitizers", "expected_cxx"), [("", "g++"), ("address", "g++-15")])
def test_host_orchestration_matches_runtime_sanitizer_toolchain(monkeypatch, platform, sanitizers, expected_cxx):
    from simpler_setup import kernel_compiler, toolchain  # noqa: PLC0415

    class FakeDeviceToolchain:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(kernel_compiler.KernelCompiler, "_sanitizers", sanitizers)
    monkeypatch.setattr(kernel_compiler.env_manager, "ensure", lambda name: None)
    monkeypatch.setattr(kernel_compiler, "CCECToolchain", FakeDeviceToolchain)
    monkeypatch.setattr(kernel_compiler, "Aarch64GxxToolchain", FakeDeviceToolchain)
    monkeypatch.setattr(toolchain, "_is_gcc", lambda path: True)

    compiler = kernel_compiler.KernelCompiler(platform)

    assert compiler.host_gxx.cxx_path == expected_cxx


@pytest.mark.parametrize(
    ("target_platform", "target_runtime", "expects_host_logger"),
    [
        ("a2a3sim", "host_build_graph", True),
        ("a2a3sim", "tensormap_and_ringbuffer", True),
        ("a2a3", "host_build_graph", True),
        ("a2a3", "tensormap_and_ringbuffer", False),
        ("a5sim", "host_build_graph", True),
        ("a5sim", "tensormap_and_ringbuffer", True),
        ("a5", "host_build_graph", True),
        ("a5", "tensormap_and_ringbuffer", False),
    ],
)
def test_host_orchestration_is_a_self_contained_log_consumer(
    monkeypatch, target_platform, target_runtime, expects_host_logger
):
    from simpler_setup import kernel_compiler, toolchain  # noqa: PLC0415

    class FakeDeviceToolchain:
        is_host = False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(kernel_compiler.env_manager, "ensure", lambda name: None)
    monkeypatch.setattr(kernel_compiler, "CCECToolchain", FakeDeviceToolchain)
    monkeypatch.setattr(kernel_compiler, "Aarch64GxxToolchain", FakeDeviceToolchain)
    monkeypatch.setattr(toolchain, "_is_gcc", lambda path: True)

    compiler = kernel_compiler.KernelCompiler(target_platform)
    include_dirs, sources = compiler.get_orchestration_cache_inputs(target_runtime)
    source_names = {source.rsplit("/", 1)[-1] for source in sources}

    cache_sources = [Path(source) for source in sources if Path(source).name == "cache_ops.cpp"]
    cache_root = "common" if target_platform.endswith("sim") else target_platform
    cache_variant = "sim" if target_platform.endswith("sim") else "onboard"
    assert cache_sources == [
        compiler.project_root / "src" / cache_root / "platform" / cache_variant / "aicpu" / "cache_ops.cpp"
    ]
    assert cache_sources[0].is_file()

    if expects_host_logger:
        assert {"host_log.cpp", "unified_log_host.cpp"} <= source_names
        assert any(include_dir.endswith("src/common/log/include") for include_dir in include_dirs)
        assert "-pthread" in compiler._orchestration_link_flags(compiler._orchestration_toolchain(target_runtime))
    else:
        assert "host_log.cpp" not in source_names
        assert "unified_log_host.cpp" not in source_names
        assert "-pthread" not in compiler._orchestration_link_flags(compiler._orchestration_toolchain(target_runtime))

    # The Graph recorder pool belongs to the runtime, not to the .so, which reaches it
    # through the ops table. For tensormap_and_ringbuffer the orchestration sources are
    # compiled into the aicore and aicpu targets as well, so nothing there may create a
    # host thread at all -- see the note on "orchestration" in each runtime's
    # build_config.py. The pool used to live here behind a framework_* entry point.
    assert "graph_recorder_pool.cpp" not in source_names

    if target_runtime == "host_build_graph":
        # assert_impl is a C++ symbol, so the .so carries its own copy rather than
        # leaving it for dlopen to resolve. The orchestration target needs only
        # that shared helper; it does not compile the arena implementation.
        assert "assert_support.cpp" in source_names
        assert "runtime_init.cpp" not in source_names


def test_direct_compiler_command_uses_checkout_relative_paths(monkeypatch, tmp_path):
    from simpler_setup import kernel_compiler  # noqa: PLC0415
    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler("a2a3sim")
    source = PROJECT_ROOT / "simpler_setup" / "incore" / "pipe_sync.h"
    captured = {}
    monkeypatch.setattr(compiler, "_make_temp_path", lambda **_kwargs: str(tmp_path / "kernel.so"))

    def capture_compile(cmd, *_args, **_kwargs):
        captured["cmd"] = cmd
        return b"compiled"

    monkeypatch.setattr(compiler, "_compile_to_bytes", capture_compile)

    assert compiler._compile_incore_sim(str(source), core_type="aiv") == b"compiled"
    assert captured["cmd"][-1] == str(Path("simpler_setup") / "incore" / "pipe_sync.h")
    assert f"-I{Path('simpler_setup') / 'incore'}" in captured["cmd"]


def test_ascend_incore_include_search_runs_once_per_install(monkeypatch, tmp_path):
    from simpler_setup import kernel_compiler  # noqa: PLC0415

    ascend_home = tmp_path / "cann"
    (ascend_home / "include").mkdir(parents=True)
    header_dir = ascend_home / "custom"
    header_dir.mkdir()
    (header_dir / "kernel_operator_sys_var_intf.h").write_text("// header\n")
    monkeypatch.setattr(kernel_compiler.env_manager, "get", lambda _name: str(ascend_home))

    original_rglob = Path.rglob
    searches = []

    def count_searches(path, pattern):
        if path == ascend_home:
            searches.append(pattern)
            sleep(0.01)
        return original_rglob(path, pattern)

    monkeypatch.setattr(Path, "rglob", count_searches)
    compiler = kernel_compiler.KernelCompiler.__new__(kernel_compiler.KernelCompiler)

    start = Barrier(8)

    def search(_index):
        start.wait(timeout=2)
        return compiler.get_ascend_incore_include_dirs()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(search, range(8)))

    first = results[0]
    second = compiler.get_ascend_incore_include_dirs()

    assert first == second
    assert all(result == first for result in results)
    assert str(ascend_home / "include") in first
    assert str(header_dir) in first
    assert searches == ["kernel_operator_sys_var_intf.h", "kernel_operator_sys_var_intf_impl.h"]


@pytest.mark.parametrize("host_platform", ["linux", "darwin"])
@pytest.mark.parametrize("core_type", ["aic", "aiv"])
@pytest.mark.parametrize(
    ("platform", "expected_target", "other_target"),
    [
        ("a2a3sim", "-DPTO_CPU_SIM_TARGET_A2A3", "-DPTO_CPU_SIM_TARGET_A5"),
        ("a5sim", "-DPTO_CPU_SIM_TARGET_A5", "-DPTO_CPU_SIM_TARGET_A2A3"),
    ],
)
def test_sim_target_flag_matches_platform_in_command_and_cache(
    monkeypatch, tmp_path, core_type, platform, expected_target, other_target, host_platform
):
    from simpler_setup import kernel_compiler  # noqa: PLC0415
    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler(platform)
    source = PROJECT_ROOT / "simpler_setup" / "incore" / "pipe_sync.h"
    captured = {}
    monkeypatch.setattr(compiler, "_make_temp_path", lambda **_kwargs: str(tmp_path / "kernel.so"))
    monkeypatch.setattr(kernel_compiler, "_executable_cache_identity", lambda path: {"name": path})

    def capture_compile(cmd, *_args, **_kwargs):
        captured["cmd"] = cmd
        return b"compiled"

    monkeypatch.setattr(compiler, "_compile_to_bytes", capture_compile)

    monkeypatch.setattr(kernel_compiler.sys, "platform", host_platform)
    assert compiler.compile_incore(str(source), core_type=core_type, pto_isa_root=str(tmp_path)) == b"compiled"
    token = compiler.incore_compile_cache_token(core_type)
    assert token["linker"] is None
    cache_flags = token["flags"]
    assert isinstance(cache_flags, list)
    command_flags = captured["cmd"][1 : 1 + len(cache_flags)]

    assert command_flags == cache_flags
    assert "-ffunction-sections" not in cache_flags
    assert cache_flags.count(expected_target) == 1
    assert other_target not in cache_flags
    assert ("-Wl,-U,_pto_cpu_sim_cancel_requested" in cache_flags) == (
        host_platform == "darwin" and platform == "a2a3sim"
    )
    forced_include = cache_flags.index("-include")
    assert cache_flags[forced_include + 1] == "pto/cpu/target_config.hpp"
    assert cache_flags[forced_include + 2 : forced_include + 4] == ["-include", "cpu_sim_target.h"]


def test_sim_incore_cache_tracks_isa_pin(monkeypatch):
    from simpler_setup import kernel_compiler  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler("a5sim")
    monkeypatch.setattr(kernel_compiler, "_executable_cache_identity", lambda path: {"name": path})
    monkeypatch.setattr(kernel_compiler, "read_pto_isa_pin", lambda: "a" * 40)
    first = compiler.incore_compile_cache_token("aiv")
    monkeypatch.setattr(kernel_compiler, "read_pto_isa_pin", lambda: "b" * 40)
    second = compiler.incore_compile_cache_token("aiv")

    assert first != second


@pytest.mark.parametrize(("platform", "backend"), [("a2a3", "IN_DIE"), ("a5", "HNS_1825")])
def test_incore_cache_includes_rdma_backend_by_architecture(monkeypatch, platform, backend):
    from simpler_setup import kernel_compiler  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler.__new__(kernel_compiler.KernelCompiler)
    compiler.platform = platform
    compiler.ccec = SimpleNamespace(
        cxx_path="ccec", linker_path="ld.lld", get_compile_flags=lambda **_kwargs: ["-device"]
    )
    monkeypatch.setattr(kernel_compiler, "_executable_cache_identity", lambda path: {"name": path})
    monkeypatch.setattr(kernel_compiler, "read_pto_isa_pin", lambda: "a" * 40)
    default = compiler.incore_compile_cache_token("aiv")

    assert "-DPTO_RDMA_SUPPORTED" in default["flags"]
    assert f"-DPTO_RDMA_BACKEND_{backend}_SUPPORTED" in default["flags"]
    other_backend = "HNS_1825" if backend == "IN_DIE" else "IN_DIE"
    assert f"-DPTO_RDMA_BACKEND_{other_backend}_SUPPORTED" not in default["flags"]
    monkeypatch.setattr(kernel_compiler, "read_pto_isa_pin", lambda: "b" * 40)
    assert compiler.incore_compile_cache_token("aiv") != default


@pytest.fixture
def stub_hardware_toolchains(monkeypatch, tmp_path):
    from simpler_setup import kernel_compiler, toolchain  # noqa: PLC0415

    (tmp_path / "bin").mkdir()
    for name in ("ccec", "ld.lld"):
        (tmp_path / "bin" / name).touch()
    monkeypatch.setattr(toolchain.env_manager, "get", lambda name: str(tmp_path))
    monkeypatch.setattr(toolchain.env_manager, "ensure", lambda name: None)
    monkeypatch.setattr(toolchain, "_is_gcc", lambda path: True)
    monkeypatch.setattr(kernel_compiler, "Aarch64GxxToolchain", object)
    monkeypatch.setattr(kernel_compiler, "_executable_cache_identity", lambda path: path)


@pytest.mark.usefixtures("stub_hardware_toolchains")
@pytest.mark.parametrize("core_type", ["aivv", ""])
def test_invalid_hardware_core_type_rejected_before_creating_object(tmp_path, core_type):
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    source = tmp_path / "kernel.cpp"
    source.touch()
    for platform in ("a2a3", "a5", "a6"):
        compiler = KernelCompiler(platform)
        with pytest.raises(ValueError, match="core_type"):
            compiler.incore_compile_cache_token(core_type)
        with pytest.raises(ValueError, match="core_type"):
            compiler.compile_incore(str(source), core_type, pto_isa_root=str(tmp_path), build_dir=str(tmp_path))
        assert not list(tmp_path.glob("*.o"))


def test_wsesim_accepts_empty_incore_core_type(monkeypatch, tmp_path):
    from simpler_setup.kernel_compiler import KernelCompiler  # noqa: PLC0415

    compiler = KernelCompiler("wsesim")
    source = tmp_path / "kernel.cpp"
    source.touch()
    monkeypatch.setattr(compiler, "_compile_to_bytes", lambda *args, **kwargs: b"sim")
    assert compiler.incore_compile_cache_token("")["core_type"] == ""
    assert compiler.compile_incore(str(source), "", pto_isa_root=str(tmp_path), build_dir=str(tmp_path)) == b"sim"


@pytest.mark.usefixtures("stub_hardware_toolchains")
def test_incore_artifact_keys_separate_hardware_targets(monkeypatch, tmp_path):
    from simpler_setup import kernel_compiler, scene_test_cache  # noqa: PLC0415

    source = tmp_path / "kernel.cpp"
    source.write_text('extern "C" void kernel_entry() {}\n')
    monkeypatch.setattr(scene_test_cache, "KERNEL_CACHE_DIR", tmp_path / "cache")
    for platform, arch in (("a2a3", "dav-c220"), ("a5", "dav-c310"), ("a6", "dav-920r1")):
        compiler = kernel_compiler.KernelCompiler(platform)
        for core, suffix in (("aic", "cube"), ("aiv", "vec")):
            token = compiler.incore_compile_cache_token(core)
            flags = token["flags"]
            assert isinstance(flags, list)
            target = f"{arch}-{suffix}"
            assert f"--cce-aicore-arch={target}" in flags
            if platform == "a6":
                assert not any(flag.startswith("-DPTO_RDMA") for flag in flags)
            metadata = {"platform": platform, "compiler": token}
            key = scene_test_cache.compile_incore_artifact_key(metadata, source, [])
            assert scene_test_cache.get_or_compile_incore(key, target.encode) == target.encode()
            cached = scene_test_cache.get_or_compile_incore(key, lambda: pytest.fail("unexpected rebuild"))
            assert cached == target.encode()


@pytest.mark.parametrize("platform", ["a5", "a2a3", "a6"])
@pytest.mark.parametrize("link_fails", [False, True])
def test_incore_linker_orders_entry_and_cleans_up(monkeypatch, tmp_path, platform, link_fails):
    from simpler_setup import kernel_compiler  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler.__new__(kernel_compiler.KernelCompiler)
    compiler.platform = platform
    compiler.project_root = tmp_path
    compiler.ccec = SimpleNamespace(cxx_path="ccec", linker_path="ld.lld", get_compile_flags=lambda **_: [])
    monkeypatch.setattr(kernel_compiler, "_executable_cache_identity", lambda path: path)
    token = compiler.incore_compile_cache_token("aiv")
    flags = token["flags"]
    assert isinstance(flags, list)
    assert "-ffunction-sections" in flags
    linker = token["linker"]
    assert isinstance(linker, dict)
    scripts = []

    def run(cmd, *args, **kwargs):
        output = Path(cmd[cmd.index("-o") + 1])
        if cmd[0] == "ccec":
            assert cmd[1 : 1 + len(flags)] == flags
            output.write_bytes(b"object")
            return
        assert cmd[:3] == ["ld.lld", "-e", "kernel_entry"]
        script = Path(cmd[cmd.index("-T") + 1])
        scripts.append(script)
        assert script.read_text() == linker["script"]
        if link_fails:
            raise RuntimeError("link failed")
        output.write_bytes(b"linked")

    monkeypatch.setattr(compiler, "_run_subprocess", run)
    source = tmp_path / "kernel.cpp"
    source.touch()
    if link_fails:
        with pytest.raises(RuntimeError, match="link failed"):
            compiler.compile_incore(str(source), pto_isa_root=str(tmp_path))
    else:
        assert compiler.compile_incore(str(source), pto_isa_root=str(tmp_path), build_dir=str(tmp_path)) == b"linked"
    (script,) = scripts
    assert not script.exists()
    assert compiler.incore_compile_cache_token("aiv") == token


def test_compiler_subprocess_runs_from_checkout_root(monkeypatch):
    from simpler_setup import kernel_compiler  # noqa: PLC0415
    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler("a2a3sim")
    captured = {}

    def fake_run(*_args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(kernel_compiler.subprocess, "run", fake_run)
    compiler._run_subprocess(["compiler"], "test")

    assert captured["cwd"] == PROJECT_ROOT


def test_compile_cache_token_preserves_every_incore_toolchain_token(monkeypatch):
    from simpler_setup import kernel_compiler  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler.__new__(kernel_compiler.KernelCompiler)
    compiler._orchestration_toolchain = lambda _runtime: SimpleNamespace(cxx_path="orch-cxx")
    compiler._orchestration_compile_flags = lambda _toolchain: ["-orch"]
    compiler._orchestration_link_flags = lambda _toolchain: ["-link"]
    tokens = {
        "aic": {"core_type": "aic", "identity": {"name": "ccec"}, "flags": ["-aic"], "linker": "ld-aic"},
        "aiv": {"core_type": "aiv", "identity": {"name": "aicore-cc"}, "flags": ["-aiv"], "linker": "ld-aiv"},
    }
    compiler.incore_compile_cache_token = lambda core_type: tokens[core_type]
    monkeypatch.setattr(kernel_compiler, "_executable_cache_identity", lambda _path: {"name": "orch-cxx"})

    token = compiler.compile_cache_token("host_build_graph", ["aiv", "aic"])

    assert token["incore"] == {"variants": [tokens["aic"], tokens["aiv"]]}


def test_hbg_orchestration_flags_keep_assertions_enabled_without_ndebug():
    from simpler_setup import kernel_compiler  # noqa: PLC0415

    compiler = kernel_compiler.KernelCompiler("a5sim")
    toolchain = compiler._orchestration_toolchain("host_build_graph")
    flags = compiler._orchestration_runtime_compile_flags(toolchain, "host_build_graph")

    assert "-Os" in flags
    assert "-fvisibility-inlines-hidden" in flags
    assert "-O3" not in flags
    assert "-DNDEBUG" not in flags

    tmr_toolchain = compiler._orchestration_toolchain("tensormap_and_ringbuffer")
    tmr_flags = compiler._orchestration_runtime_compile_flags(tmr_toolchain, "tensormap_and_ringbuffer")
    assert "-O3" in tmr_flags
    assert "-Os" not in tmr_flags
    assert "-fvisibility-inlines-hidden" not in tmr_flags


def test_hbg_orchestration_so_enforces_tensor_debug_asserts(tmp_path, monkeypatch):
    import os  # noqa: PLC0415

    from simpler_setup import kernel_compiler  # noqa: PLC0415

    monkeypatch.setattr(kernel_compiler.KernelCompiler, "_sanitizers", "")

    src = tmp_path / "tensor_assert_probe.cpp"
    src.write_text(
        """
#include <cstdint>
#include <cstdio>
#include "host_build_graph/tensor.h"

extern "C" int trigger_invalid_slice() {
    uint32_t buf[8] = {};
    const uint32_t shape[] = {8};
    auto t = simpler::hbg::make_tensor_external(buf, shape, 1, DataType::FLOAT32);
    try {
        volatile auto bad = t.slice(0, 0, 4, 0).extent_elem_cache;
        (void)bad;
    } catch (const AssertionError &e) {
        std::fputs(e.condition(), stderr); std::fputc(10, stderr);
        std::fflush(stderr);
        return 1;
    }
    return 0;
}

extern "C" int trigger_oob_view() {
    uint32_t buf[8] = {};
    const uint32_t shape[] = {8};
    const uint32_t vshape[] = {4};
    const uint32_t voff[] = {6};
    auto t = simpler::hbg::make_tensor_external(buf, shape, 1, DataType::FLOAT32);
    try {
        volatile auto bad = t.view(vshape, voff).extent_elem_cache;
        (void)bad;
    } catch (const AssertionError &e) {
        std::fputs(e.condition(), stderr); std::fputc(10, stderr);
        std::fflush(stderr);
        return 1;
    }
    return 0;
}
"""
    )

    compiler = kernel_compiler.KernelCompiler("a5sim")
    so_bytes = compiler.compile_orchestration("host_build_graph", str(src))
    so_path = tmp_path / "tensor_assert_probe.so"
    so_path.write_bytes(so_bytes)

    child_env = {**os.environ, "PATH": ""}
    for symbol, expected_cond in [
        ("trigger_invalid_slice", "step >= 1"),
        ("trigger_oob_view", "view_offsets"),
    ]:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import ctypes, sys; lib = ctypes.CDLL({str(so_path)!r}); "
                    f"lib.{symbol}.restype = ctypes.c_int; sys.exit(lib.{symbol}())"
                ),
            ],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 1, f"{symbol} exited {proc.returncode} (expected 1):\n{proc.stderr}"
        assert expected_cond in proc.stderr, f"{symbol} failed without expected assertion diagnostic:\n{proc.stderr}"
