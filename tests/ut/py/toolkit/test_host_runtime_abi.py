# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Uniform host-runtime pipeline-symbol contract tests."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_NEWLY_REQUIRED_PIPELINE_SYMBOLS = {
    "get_arena_bank_gm_heap_base_ctx",
    "get_pipeline_contract",
    "get_retained_temp_addr_ctx",
    "simpler_heap_sizing_supported",
    "simpler_probe_heap_bytes_ctx",
    "simpler_set_heap_capacity_ctx",
    "supports_concurrent_native_prepare_ctx",
}
# Every host runtime exports both Kernel lifecycle entries, including simulators.
_KERNEL_MODE_SYMBOLS = {
    "simpler_kernel_mode_init",
    "simpler_kernel_mode_prepare_callable",
}
_REMOVED_RUNTIME_SYMBOLS = {
    "simpler_kernel_mode_launch",
    "simpler_kernel_mode_supported",
    "select_arena_bank_ctx",
    "select_pipeline_slot_ctx",
    "set_native_run_identity_ctx",
    "set_task_accepted_state_ctx",
}

_SIM_CASES = [
    pytest.param(arch, "sim", runtime, id=f"{arch}-sim-{runtime}")
    for arch in ("a2a3", "a5")
    for runtime in ("host_build_graph", "tensormap_and_ringbuffer")
] + [pytest.param("wse", "sim", "host_build_graph", id="wse-sim-host_build_graph")]
_ONBOARD_CASES = [
    pytest.param(
        arch,
        "onboard",
        runtime,
        id=f"{arch}-onboard-{runtime}",
        marks=[pytest.mark.requires_toolkit, pytest.mark.platforms([arch])],
    )
    for arch in ("a2a3", "a5")
    for runtime in ("host_build_graph", "tensormap_and_ringbuffer")
]


@pytest.mark.parametrize(("arch", "variant", "runtime"), _ONBOARD_CASES)
@pytest.mark.parametrize("token", [1, (1 << 63) + 1])
def test_adopted_buffer_failed_release_keeps_borrow_guard(arch, variant, runtime, token):
    lib = ctypes.CDLL(str(_PROJECT_ROOT / "build" / "lib" / arch / variant / runtime / "libhost_runtime.so"))
    lib.create_device_context.restype = ctypes.c_void_p
    lib.destroy_device_context.argtypes = [ctypes.c_void_p]
    lib.finalize_device.argtypes = [ctypes.c_void_p]
    lib.committed_device_memory_ctx.argtypes = [ctypes.c_void_p]
    lib.committed_device_memory_ctx.restype = ctypes.c_size_t
    release_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    lib.device_adopt_caller_buffer_ctx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        release_type,
        ctypes.c_void_p,
    ]
    lib.device_borrow_caller_buffers_ctx.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
    lib.device_release_caller_buffers_ctx.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    lib.device_free_caller_buffer_ctx.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    failed = [True]
    releases = []

    @release_type
    def release(storage, base):
        releases.append(base)
        return -1000 if failed[0] else 0

    ctx = lib.create_device_context()
    span = (ctypes.c_uint64 * 2)(0x10000, 64)
    try:
        before = lib.committed_device_memory_ctx(ctx)
        assert lib.device_adopt_caller_buffer_ctx(ctx, span[0], 64, 4096, release, None) == 0
        assert lib.committed_device_memory_ctx(ctx) == before + 4096
        assert lib.device_free_caller_buffer_ctx(ctx, span[0]) != 0
        assert lib.device_borrow_caller_buffers_ctx(ctx, span, 1, token) == 0
        assert lib.finalize_device(ctx) != 0
        assert releases == [span[0]]
        assert lib.committed_device_memory_ctx(ctx) == before + 4096
        lib.destroy_device_context(ctx)
    finally:
        failed[0] = False
        lib.device_release_caller_buffers_ctx(ctx, token, 0)
        assert lib.finalize_device(ctx) == 0
        assert lib.committed_device_memory_ctx(ctx) == before
        lib.destroy_device_context(ctx)
    assert releases == [span[0], span[0]]


def _defined_external_symbols(path: Path) -> set[str]:
    if sys.platform == "darwin":
        command = ["nm", "-gU", str(path)]
    else:
        command = ["nm", "-D", "--defined-only", str(path)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    symbols = {line.split()[-1] for line in result.stdout.splitlines() if line.split()}
    if sys.platform == "darwin":
        return {symbol.removeprefix("_") for symbol in symbols}
    return symbols


@pytest.mark.parametrize(
    ("arch", "variant", "runtime"),
    _SIM_CASES + _ONBOARD_CASES,
)
def test_host_runtime_exports_required_pipeline_symbols(arch: str, variant: str, runtime: str):
    runtime_dir = _PROJECT_ROOT / "build" / "lib" / arch / variant / runtime
    runtime_libraries = tuple(runtime_dir.glob("libhost_runtime.*"))
    assert len(runtime_libraries) == 1, runtime_dir

    runtime_path = runtime_libraries[0]
    symbols = _defined_external_symbols(runtime_path)

    assert _NEWLY_REQUIRED_PIPELINE_SYMBOLS <= symbols, sorted(_NEWLY_REQUIRED_PIPELINE_SYMBOLS - symbols)
    assert _KERNEL_MODE_SYMBOLS <= symbols, sorted(_KERNEL_MODE_SYMBOLS - symbols)
    assert ("bind_worker_comm_ctx" in symbols) == (variant == "onboard")
    assert ("device_borrow_kernel_buffers_ctx" in symbols) == (variant == "onboard")
    domain_binding_symbols = {
        "acquire_hbg_urma_run",
        "comm_defer_domain_release_vote",
        "comm_defer_destroy_vote",
    }
    if arch == "a5" and variant == "onboard":
        assert domain_binding_symbols <= symbols, sorted(domain_binding_symbols - symbols)
        ctypes.CDLL(str(runtime_path))
    else:
        assert symbols.isdisjoint(domain_binding_symbols)
    if arch == "a5" and runtime == "host_build_graph":
        assert "simpler_a5_calendar_host_contract_version" in symbols
        if variant == "onboard":
            lib = ctypes.CDLL(str(runtime_path))
            lib.simpler_a5_calendar_host_contract_version.restype = ctypes.c_uint32
            assert lib.simpler_a5_calendar_host_contract_version() == 2
        else:
            sim_context = next((_PROJECT_ROOT / "build" / "lib").glob("libcpu_sim_context.*"), None)
            if sim_context is not None and sim_context.is_file():
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import ctypes, sys; "
                        "ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL); "
                        "lib = ctypes.CDLL(sys.argv[2]); "
                        "lib.simpler_a5_calendar_host_contract_version.restype = ctypes.c_uint32; "
                        "assert lib.simpler_a5_calendar_host_contract_version() == 2",
                        str(sim_context),
                        str(runtime_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert "simpler_a5_calendar_host_contract_version" not in symbols
    assert symbols.isdisjoint(_REMOVED_RUNTIME_SYMBOLS), sorted(symbols & _REMOVED_RUNTIME_SYMBOLS)


@pytest.mark.parametrize(("language", "standard", "compiler_name"), [("c", "c11", "cc"), ("c++", "c++17", "c++")])
@pytest.mark.parametrize(
    "headers",
    [
        ("execution_mode.h",),
    ],
)
def test_execution_mode_headers_are_self_contained(language: str, standard: str, compiler_name: str, headers: tuple):
    compiler = shutil.which(compiler_name)
    assert compiler is not None, f"Header ABI tests require {compiler_name}"
    includes = "\n".join(f'#include "{header}"' for header in headers)
    source = includes + "\nSimplerExecutionMode mode = SIMPLER_MODE_KERNEL;\n"
    assertion = "_Static_assert" if language == "c" else "static_assert"
    source += f'{assertion}(SIMPLER_MODE_PROGRAM == 0 && SIMPLER_MODE_KERNEL == 1, "mode values");\n'
    result = subprocess.run(
        [
            compiler,
            "-x",
            language,
            f"-std={standard}",
            "-I",
            str(_PROJECT_ROOT / "src/common/task_interface"),
            "-fsyntax-only",
            "-",
        ],
        input=source,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pipeline_contract_has_no_kernel_lifecycle_or_invocation_dependency():
    compiler = shutil.which("c++")
    assert compiler is not None, "Header dependency test requires c++"
    command = [compiler, "-x", "c++", "-std=c++17"]
    for directory in ("src/common", "src/common/task_interface", "src/common/platform/include"):
        command.extend(["-I", str(_PROJECT_ROOT / directory)])
    source = '#include "worker/pipeline_contract.h"\n'
    result = subprocess.run(command + ["-fsyntax-only", "-"], input=source, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    dependencies = subprocess.run(command + ["-M", "-"], input=source, capture_output=True, text=True, check=False)
    assert dependencies.returncode == 0, dependencies.stderr
    assert "execution_mode.h" in dependencies.stdout
    for header in ("kernel_invocation_header.h", "kernel_execution_state.h", "execution_mode_latch.h"):
        assert header not in dependencies.stdout
