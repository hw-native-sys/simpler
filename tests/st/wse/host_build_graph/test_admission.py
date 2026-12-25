# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prebuilt CPU kernels are admitted only by a matching simulator family."""

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ChipCallable

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root
from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.host_build_graph.scene_helpers import build_callable, convert_swimlane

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
        "#include <cstdio>\n#include <cstdint>\n"
        f'static void record() {{ if (auto *f = std::fopen({json.dumps(str(marker))}, "a")) '
        '{ std::fputs("called", f); std::fclose(f); } }\n'
        'extern "C" void kernel_entry(int64_t*) { record(); }\n'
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
    # Exercise a valid ELF with no family declaration, and one with an unknown family.
    subprocess.run(["c++", "-shared", "-fPIC", str(source), "-o", str(path / "untagged.so")], check=True)
    metadata = path / "unknown.cpp"
    metadata.write_text('extern "C" const char *simpler_cpu_sim_target() { return "unknown"; }\n')
    subprocess.run(["c++", "-shared", "-fPIC", str(source), str(metadata), "-o", str(path / "unknown.so")], check=True)
    for arch, target in (("wse", "wsesim"), ("a5", "a5sim")):
        missing = path / f"missing-{arch}.cpp"
        missing.write_text(f'extern "C" const char *simpler_cpu_sim_target() {{ return "{target}"; }}\n')
        subprocess.run(["c++", "-shared", "-fPIC", str(missing), "-o", str(path / f"missing-{arch}.so")], check=True)
    subprocess.run(
        ["c++", "-shared", "-fPIC", str(source), str(path / "missing-wse.cpp"), "-o", str(path / "legacy-wse.so")],
        check=True,
    )
    # An older image can have both the target metadata and the old LINX binder.
    legacy = path / "legacy-binder.cpp"
    legacy.write_text(
        'extern "C" void *wse_linx_bind_kernel(void *entry) { return entry; }\n'
        'extern "C" void *wse_linx_bind_kernel_v2(void *entry) { return entry; }\n'
    )
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            str(source),
            str(path / "missing-wse.cpp"),
            str(legacy),
            "-o",
            str(path / "old-port.so"),
        ],
        check=True,
    )
    return path, marker


@pytest.mark.manual(["wsesim"])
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
    invalid = [opposite, "untagged", "unknown", f"missing-{arch}", "legacy-wse", "old-port"]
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
            *(str(path / f"{kind}.so") for kind in (*invalid, arch, arch)),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    marker_after_registration = "called" if arch == "a5" else ""
    assert json.loads(result.stdout.splitlines()[-1]) == [
        *([[-1000, ""]] * len(invalid)),
        [0, marker_after_registration],
        [0, marker_after_registration],
    ]


@pytest.mark.device_count(1)
def test_wse_orchestration_abi(st_platform, st_device_ids, tmp_path, capfd, drain_host_log):
    compiler = KernelCompiler(st_platform)
    source = tmp_path / "probe.cpp"
    source.write_text(
        '#include "orchestration_api.h"\n'
        'extern "C" unsigned common_version() { return ORCH_ABI_VERSION; }\n'
        'extern "C" unsigned common_size() { return sizeof(OrchOps); }\n'
        'extern "C" unsigned wse_size() { return sizeof(WseOrchOps); }\n'
        'extern "C" void probe(const ChipTaskArgs &) {}\n'
    )
    binary = compiler.compile_orchestration("host_build_graph", str(source))
    shared = tmp_path / "probe.so"
    shared.write_bytes(binary)
    library = ctypes.CDLL(str(shared))
    check = library.framework_check_wse_orch_abi
    check.argtypes = [ctypes.c_uint32] * 2
    check.restype = ctypes.c_bool
    size = library.wse_size()
    assert check(5, size)
    assert not any(check(version, size) for version in range(1, 5))
    assert not check(5, size - 1)

    # A library can implement the common table exactly and still lack WSE callbacks.
    source.write_text(
        'extern "C" void probe(const void *) {}\n'
        'extern "C" void framework_bind_orch_context(void *) {}\n'
        'extern "C" void framework_finish_orch() {}\n'
        'extern "C" int simpler_host_log_bind_state(void *) { return 0; }\n'
        'extern "C" bool framework_check_orch_abi(unsigned v, unsigned n, unsigned caps) {\n'
        f"    return v == {library.common_version()} && n == {library.common_size()} && caps == 0;\n"
        "}\n"
    )
    stale = tmp_path / "common_only.so"
    subprocess.run([compiler.host_gxx.cxx_path, "-shared", "-fPIC", str(source), "-o", str(stale)], check=True)

    def chip(image):
        return ChipCallable.build(signature=[], func_name="probe", binary=image, children=[])

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with pytest.raises(RuntimeError):
            worker.register(chip(stale.read_bytes()))
        assert "incompatible WSE orchestration ABI" in drain_host_log(capfd)
        worker.register(chip(binary))


def build_pe_probe(tmp_path, st_platform, source, extra_includes, *, with_host=False):
    compiler = KernelCompiler(st_platform)
    binaries = RuntimeBuilder(st_platform).get_binaries("host_build_graph")
    assert binaries.sim_context_path is not None
    libraries = [binaries.aicore_path]
    if with_host:
        libraries.append(binaries.host_path)
    # With --as-needed, the context library must follow the libraries that reference it.
    libraries.append(binaries.sim_context_path)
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


@pytest.mark.device_count(1)
def test_retired_executions_keep_context_open_until_finalization(tmp_path, st_platform):
    chip = build_callable(st_platform, Path(__file__).parent, "direct_launch/kernels/empty_orch.cpp", [], [])
    image = tmp_path / "empty.bin"
    image.write_bytes(ctypes.string_at(chip.buffer_ptr(), chip.buffer_size()))
    binaries = RuntimeBuilder(st_platform).get_binaries("host_build_graph")
    probe = build_pe_probe(tmp_path, st_platform, "retired_execution.cpp", ["src/common/worker"], with_host=True)
    subprocess.run([str(probe), str(image), str(binaries.aicore_path)], check=True, timeout=60)


def test_pe_requires_explicit_core_matching_calendar_row(tmp_path, st_platform):
    probe = build_pe_probe(tmp_path, st_platform, "pe_admission.cpp", ["src/wse/runtime/host_build_graph/host"])
    result = subprocess.run([str(probe)], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "explicit_core_0 accepted",
        "truncated_descriptor rejected",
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
    busy_pe = (2, 3)
    peers = [(2, 2), (114, 2), (114, 3)]
    probe = build_pe_probe(
        tmp_path,
        st_platform,
        "pe_sync_wait.cpp",
        ["src/wse/runtime/host_build_graph/pe", "src/common/platform/sim/sim_context", "src/wse/platform/sim/host"],
        with_host=True,
    )
    for mode in ("independent", "sync_start", "fail", "cancel"):
        output = tmp_path / mode
        output.mkdir()
        subprocess.run([str(probe), mode, str(output)], check=True, timeout=20)
        if mode in ("fail", "cancel"):
            assert not (output / "chip_swimlane_records.json").exists()
            continue
        trace = convert_swimlane(output)["traceEvents"]
        (busy,) = [event for event in trace if event.get("name") == "SS · T0" and event["ph"] == "X"]
        assert (busy["args"]["core_id"], busy["args"]["pe_id"]) == busy_pe
        starts = [event for event in trace if event["ph"] == "X" and event["name"] == "Group · T1"]
        assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in starts) == sorted([busy_pe, *peers])
        group_waits = [
            e for e in trace if e.get("cat") == "wse.scheduler.detail" and e["name"] == "Wait for Group start"
        ]
        if mode == "sync_start":
            assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in group_waits) == peers
            assert all(e["dur"] > 0 for e in group_waits)
            arrivals = sorted(
                (e for e in trace if e["ph"] == "i" and e["name"] == "Inputs satisfied" and e["args"]["task"] == 1),
                key=lambda e: e["args"]["seq"],
            )
            assert len(arrivals) == 4
            assert arrivals[-2]["args"]["seq"] < busy["args"]["end_seq"] < arrivals[-1]["args"]["seq"]
            (release,) = [e for e in trace if e["ph"] == "i" and e["name"] == "Group start condition satisfied"]
            assert (release["args"]["core_id"], release["args"]["pe_id"]) == busy_pe
            assert arrivals[-1]["args"]["seq"] < release["args"]["seq"] < min(e["args"]["seq"] for e in starts)
        else:
            assert not group_waits
            early = [e for e in starts if e["args"]["end_seq"] < busy["args"]["end_seq"]]
            assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in early) == peers

    output = tmp_path / "predecessor"
    output.mkdir()
    subprocess.run([str(probe), "predecessor", str(output)], check=True, timeout=20)
    records = json.loads((output / "chip_swimlane_records.json").read_text())["pe_records"]
    (published,) = [r["monotonic_ns"] for r in records if r["kind"] == "TASK_DONE" and r["task_id"] == 0]
    group = [r for r in records if r["task_id"] == 1]
    waits = [r for r in group if r["kind"] == "WAIT_PREDECESSORS"]
    assert {(r["core_id"], r["pe_id"]) for r in waits} == set(peers)
    # Timed waits alternate with unlocked acquire checks. The producer
    # can finish during either phase, before the consumer becomes ready.
    blocked = {
        (r["core_id"], r["pe_id"])
        for r in group
        if r["kind"] in ("WAIT_PREDECESSORS", "CHECK_PREDECESSORS")
        and r["monotonic_ns"] <= published <= r["monotonic_ns"] + r["duration_ns"]
    }
    assert blocked == set(peers)
    assert all(r["monotonic_ns"] <= published for r in waits)
    ready = [r for r in group if r["kind"] == "READY"]
    assert sorted((r["core_id"], r["pe_id"]) for r in ready) == sorted([busy_pe, *peers])
    assert all(r["monotonic_ns"] >= published for r in ready)
