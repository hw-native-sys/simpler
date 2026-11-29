# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prebuilt CPU kernels are admitted only by a matching simulator family."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root
from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.scene_helpers import convert_swimlane

_ROOT = Path(__file__).resolve().parents[4]
pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]
_RUN = r"""
import ctypes
import json
import sys
from pathlib import Path
from simpler.task_interface import ChipCallable, CoreCallable

root, arch, orch, marker, *kernels = map(Path, sys.argv[1:])
ctypes.CDLL(str(root / "build/lib/libcpu_sim_context.so"), mode=ctypes.RTLD_GLOBAL)
lib = ctypes.CDLL(str(root / "build/lib" / arch / "sim/host_build_graph/libhost_runtime.so"))
lib.create_device_context.restype = ctypes.c_void_p
lib.simpler_register_callable.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
lib.simpler_register_callable.restype = ctypes.c_int
lib.finalize_device.argtypes = [ctypes.c_void_p]
lib.finalize_device.restype = ctypes.c_int
lib.destroy_device_context.argtypes = [ctypes.c_void_p]
ctx = lib.create_device_context()
assert ctx
results = []
try:
    for index, kernel in enumerate(kernels):
        child = CoreCallable.build(signature=[], binary=kernel.read_bytes())
        chip = ChipCallable.build(signature=[], func_name="admission_orchestration",
                                  binary=orch.read_bytes(), children=[(0, child)])
        status = lib.simpler_register_callable(ctx, index, chip.buffer_ptr())
        results.append([status, marker.read_text() if marker.exists() else ""])
finally:
    assert lib.finalize_device(ctx) == 0
    lib.destroy_device_context(ctx)
print(json.dumps(results))
"""


@pytest.fixture(scope="module")
def admission_artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("cpu-sim-admission")
    marker = path / "executed"
    source = path / "kernel.cpp"
    # Rejected artifacts must never register hooks or execute their kernel entry.
    source.write_text(
        "#include <cstdio>\n"
        f'static void record() {{ if (auto *f = std::fopen({json.dumps(str(marker))}, "a")) '
        '{ std::fputs("called", f); std::fclose(f); } }\n'
        'extern "C" void kernel_entry() { record(); }\n'
        'extern "C" void pto_sim_register_hooks(void*, void*) { record(); }\n'
    )
    isa_root = ensure_pto_isa_root()
    for arch in ("wse", "a5"):
        compiler = KernelCompiler(arch + "sim")
        (path / f"{arch}.so").write_bytes(
            compiler.compile_incore(str(source), core_type="" if arch == "wse" else "aiv", pto_isa_root=isa_root)
        )
        orch = path / "orch.cpp"
        orch.write_text('#include "orchestration_api.h"\nextern "C" void admission_orchestration() {}\n')
        (path / f"orch-{arch}.so").write_bytes(compiler.compile_orchestration("host_build_graph", str(orch)))
    # A legacy artifact is valid ELF with a kernel entry but has no family declaration.
    subprocess.run(["c++", "-shared", "-fPIC", str(source), "-o", str(path / "legacy.so")], check=True)
    for name, target in (("previous-wse", "wsesim"), ("unknown", "unknown")):
        metadata = path / f"{name}.cpp"
        metadata.write_text(f'extern "C" const char *simpler_cpu_sim_target() {{ return "{target}"; }}\n')
        subprocess.run(
            ["c++", "-shared", "-fPIC", str(source), str(metadata), "-o", str(path / f"{name}.so")], check=True
        )
    for arch, target in (("wse", "wsesim-v2"), ("a5", "a5sim")):
        missing = path / f"missing-{arch}.cpp"
        missing.write_text(f'extern "C" const char *simpler_cpu_sim_target() {{ return "{target}"; }}\n')
        subprocess.run(["c++", "-shared", "-fPIC", str(missing), "-o", str(path / f"missing-{arch}.so")], check=True)
    return path, marker


@pytest.mark.parametrize(
    "arch",
    [
        pytest.param("wse", marks=pytest.mark.platforms(["wsesim"])),
        pytest.param("a5", marks=pytest.mark.platforms(["a5sim"])),
    ],
)
def test_prebuilt_target_admission(arch, admission_artifacts):
    path, marker = admission_artifacts
    runtime = _ROOT / "build/lib" / arch / "sim/host_build_graph/libhost_runtime.so"
    assert runtime.exists(), f"required runtime not built: {runtime}"
    opposite = "a5" if arch == "wse" else "wse"
    marker.unlink(missing_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _RUN,
            str(_ROOT),
            arch,
            str(path / f"orch-{arch}.so"),
            str(marker),
            *(
                str(path / f"{kind}.so")
                for kind in (opposite, "previous-wse", "legacy", "unknown", f"missing-{arch}", arch, arch)
            ),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    # Rejections precede hooks; a subsequent good image registers once and deduplicates.
    assert json.loads(result.stdout.splitlines()[-1]) == [
        [-1000, ""],
        [-1000, ""],
        [-1000, ""],
        [-1000, ""],
        [-1000, ""],
        [0, "called"],
        [0, "called"],
    ]


@pytest.mark.device_count(1)
@pytest.mark.parametrize(
    "create_name",
    [
        "wse_create_run_v9",
        "wse_create_run_v8",
        "wse_create_run_v7",
        "wse_create_run_v6",
        "wse_create_run_v5",
        "wse_create_run_v4",
        "wse_create_run_v3",
        "wse_create_run_v2",
        "wse_create_run",
    ],
    ids=[
        "missing_memory_sections",
        "boolean_capture_flag",
        "core_coordinated_arrivals",
        "untimed_physical_calendar",
        "two_word_pe_rows",
        "timestamp_executor",
        "core_calendar",
        "centralized_task_state",
        "legacy_descriptor",
    ],
)
def test_executor_rejects_incompatible_abi_before_create(tmp_path, st_platform, monkeypatch, create_name):
    from simpler.task_interface import ChipCallable, TaskArgs  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415

    marker = tmp_path / "create-called"
    source = tmp_path / "incomplete_executor.cpp"
    # Supply every ancillary method for older PEs and omit one required method for the current ABI.
    sections = "const void *wse_memory_sections(const void *, uint64_t *) { return nullptr; }\n"
    if create_name == "wse_create_run_v9":
        sections = ""
    timing_param = (
        "uint32_t, "
        if create_name in ("wse_create_run_v4", "wse_create_run_v7", "wse_create_run_v8", "wse_create_run_v9")
        else ""
    )
    source.write_text(
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        'extern "C" {\n'
        f"void *{create_name}(const void *, uint32_t, uint64_t, const void *, uint32_t, "
        f"const void *, uint32_t, {timing_param}char *, size_t) {{\n"
        f'  if (auto *f = std::fopen({json.dumps(str(marker))}, "w")) std::fclose(f);\n'
        "  return nullptr;\n}\n"
        "void wse_destroy_run(void *) {}\n"
        "int wse_execute_pe(void *, uint32_t) { return 0; }\n"
        "const void *wse_run_events_v9(const void *, uint32_t, uint64_t *count) { *count=0; return nullptr; }\n"
        "uint64_t wse_completed_tasks(const void *) { return 0; }\n"
        "uint64_t wse_runtime_used(const void *, uint32_t) { return 0; }\n"
        "uint64_t wse_control_address(const void *, uint32_t) { return 0; }\n"
        f"{sections}}}\n"
    )
    compiler = KernelCompiler(st_platform)
    library = tmp_path / "incomplete_executor.so"
    subprocess.run(
        [compiler.gxx15.cxx_path, "-shared", "-fPIC", str(source), "-o", str(library)],
        check=True,
        timeout=60,
    )
    binaries = RuntimeBuilder(st_platform).get_binaries("host_build_graph")
    incomplete = replace(binaries, aicore_path=library)
    monkeypatch.setattr(RuntimeBuilder, "get_binaries", lambda *_args, **_kwargs: incomplete)
    orchestration = Path(__file__).parent / "direct_launch/kernels/empty_orch.cpp"
    callable_ = ChipCallable.build(
        signature=[],
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration("host_build_graph", str(orchestration)),
        children=[],
    )
    worker = Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=0)
    try:
        worker.init()
        handle = worker.register(callable_)
        with pytest.raises(RuntimeError):
            worker.run(handle, TaskArgs())
        assert not marker.exists(), "an incompatible PE executor reached run creation"
    finally:
        worker.close()


def build_pe_probe(tmp_path, st_platform, source, extra_includes, *, with_swimlane=False):
    compiler = KernelCompiler(st_platform)
    binaries = RuntimeBuilder(st_platform).get_binaries("host_build_graph")
    assert binaries.sim_context_path is not None
    libraries = [binaries.aicore_path, binaries.sim_context_path]
    if with_swimlane:
        libraries.append(binaries.host_path)
    probe = tmp_path / source.removesuffix(".cpp")
    subprocess.run(
        [
            compiler.host_gxx.cxx_path,
            "-std=c++17",
            "-D__CPU_SIM",
            *(f"-I{path}" for path in compiler.get_orchestration_include_dirs("host_build_graph")),
            *(f"-I{_ROOT / path}" for path in extra_includes),
            str(Path(__file__).parent / "calendar" / source),
            *(str(path) for path in libraries),
            *(f"-Wl,-rpath,{path.parent}" for path in libraries),
            "-o",
            str(probe),
        ],
        check=True,
        timeout=60,
    )
    return probe


def test_pe_requires_explicit_core_matching_calendar_row(tmp_path, st_platform):
    probe = build_pe_probe(tmp_path, st_platform, "pe_admission.cpp", ["src/wse/runtime/host_build_graph/host"])
    result = subprocess.run([str(probe)], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "explicit_core_0 accepted",
        "old_descriptor rejected",
        "old_pe_calendar_version rejected",
        "wrong_calendar_pe rejected",
        "invalid_block_row_index rejected",
        "truncated_pe_rows rejected",
        "wrong_calendar_core rejected",
        "idle_core_0_at_limit accepted",
        "active_core_0_over_limit rejected",
        "missing_placement rejected",
        "synchronous_pair accepted",
        "wrong_block_row rejected",
        "split_sync_ticks rejected",
    ], result.stderr
    assert "core=0 section=block_queue" in result.stderr


def test_started_peer_waits_for_busy_core_completion_or_failure(tmp_path, st_platform):
    probe = build_pe_probe(
        tmp_path,
        st_platform,
        "pe_sync_wait.cpp",
        ["src/wse/runtime/host_build_graph/pe", "src/common/platform/sim/sim_context", "src/wse/platform/sim/host"],
        with_swimlane=True,
    )
    for mode in ("independent", "sync_start", "fail"):
        output = tmp_path / mode
        output.mkdir()
        subprocess.run([str(probe), mode, str(output)], check=True, timeout=20)
        if mode == "fail":
            assert not (output / "chip_swimlane_records.json").exists()
            continue
        trace = convert_swimlane(output)["traceEvents"]
        (busy,) = [event for event in trace if event.get("name") == "SS · T0" and event["ph"] == "X"]
        assert (busy["args"]["core_id"], busy["args"]["pe_id"]) == (2, 3)
        starts = [event for event in trace if event["ph"] == "X" and event["name"] == "Group · T1"]
        assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in starts) == [(2, 2), (2, 3), (6, 2), (6, 3)]
        group_waits = [
            e for e in trace if e.get("cat") == "wse.scheduler.detail" and e["name"] == "Wait for Group start"
        ]
        if mode == "sync_start":
            assert {(e["args"]["core_id"], e["args"]["pe_id"]) for e in group_waits} == {(2, 2), (6, 2), (6, 3)}
            assert all(e["dur"] > 0 for e in group_waits)
            arrivals = sorted(
                (e for e in trace if e["ph"] == "i" and e["name"] == "Inputs satisfied" and e["args"]["task"] == 1),
                key=lambda e: e["args"]["seq"],
            )
            assert len(arrivals) == 4
            assert arrivals[-2]["args"]["seq"] < busy["args"]["end_seq"] < arrivals[-1]["args"]["seq"]
            (release,) = [e for e in trace if e["ph"] == "i" and e["name"] == "Group start condition satisfied"]
            assert (release["args"]["core_id"], release["args"]["pe_id"]) == (2, 3)
            assert arrivals[-1]["args"]["seq"] < release["args"]["seq"] < min(e["args"]["seq"] for e in starts)
        else:
            assert not group_waits
            early = [e for e in starts if e["args"]["end_seq"] < busy["args"]["end_seq"]]
            assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in early) == [(2, 2), (6, 2), (6, 3)]

    output = tmp_path / "predecessor"
    output.mkdir()
    subprocess.run([str(probe), "predecessor", str(output)], check=True, timeout=20)
    records = json.loads((output / "chip_swimlane_records.json").read_text())["pe_records"]
    (published,) = [r["monotonic_ns"] for r in records if r["kind"] == "TASK_DONE" and r["task_id"] == 0]
    waits = [r for r in records if r["kind"] == "WAIT_PREDECESSORS"]
    assert {(r["core_id"], r["pe_id"]) for r in waits} == {(2, 2), (6, 2), (6, 3)}
    for core, pe in ((2, 2), (6, 2), (6, 3)):
        assert any(
            r["core_id"] == core
            and r["pe_id"] == pe
            and r["monotonic_ns"] <= published <= r["monotonic_ns"] + r["duration_ns"]
            for r in waits
        )
    assert all(r["monotonic_ns"] >= published for r in records if r["kind"] == "READY" and r["task_id"] == 1)
