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
        ["c++", "-shared", "-fPIC", str(source), str(path / "missing-wse.cpp"), "-o", str(path / "missing-binder.so")],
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
    invalid = [opposite, "untagged", "unknown", f"missing-{arch}", "missing-binder"]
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
@pytest.mark.parametrize("missing", ["framework_bind_orch_context", "framework_finish_orch"])
def test_wse_orchestration_entry_points(st_platform, st_device_ids, tmp_path, capfd, drain_host_log, missing):
    compiler = KernelCompiler(st_platform)
    source = tmp_path / "probe.cpp"
    exports = {
        "framework_bind_orch_context": 'extern "C" void framework_bind_orch_context(void *) {}',
        "framework_finish_orch": 'extern "C" void framework_finish_orch() {}',
    }
    source.write_text(
        'extern "C" void probe(const void *) {}\n'
        'extern "C" int simpler_host_log_bind_state(void *) { return 0; }\n'
        + "\n".join(body for name, body in exports.items() if name != missing)
    )
    incomplete = tmp_path / "incomplete.so"
    subprocess.run([compiler.host_gxx.cxx_path, "-shared", "-fPIC", str(source), "-o", str(incomplete)], check=True)

    def chip(image):
        return ChipCallable.build(signature=[], func_name="probe", binary=image, children=[])

    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with pytest.raises(RuntimeError):
            worker.register(chip(incomplete.read_bytes()))
        assert f"does not export {missing}" in drain_host_log(capfd)
        source.write_text('#include "orchestration_api.h"\nextern "C" void probe(const ChipTaskArgs &) {}\n')
        worker.register(chip(compiler.compile_orchestration("host_build_graph", str(source))))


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
        "truncated_boundary_table rejected",
        "boundary_without_urma_port accepted",
        "incomplete_urma_port rejected",
        "truncated_descriptor rejected",
        "truncated_calendar_rows rejected",
        "wrong_calendar_core rejected",
        "invalid_block_row_index rejected",
        "overflow_tick rejected",
        "missing_calendar_row rejected",
        "calendar_index_overrun rejected",
        "idle_core_0_at_limit accepted",
        "active_core_0_over_limit rejected",
        "missing_placement rejected",
        "invalid_mode rejected",
        "single_thread_with_pe_threads rejected",
        "single_thread_zero_pe accepted",
        "single_thread_named_pe rejected",
        "single_thread_group rejected",
        "multi_thread_zero_participants rejected",
        "duplicate_pe rejected",
        "pe_out_of_range rejected",
        "synchronous_pair accepted",
        "duplicate_block_row rejected",
        "sync_start_same_core rejected",
        "split_sync_ticks rejected",
        "single_thread_sync_start rejected",
        "premature_after_control rejected",
    ], result.stderr
    assert "invalid WSE descriptor table" in result.stderr
    # Ordinary callable boundaries do not imply that URMA must be enabled.
    assert "missing WSE URMA port" not in result.stderr
    assert "incomplete WSE URMA port" in result.stderr
    assert "core=0 section=block_queue" in result.stderr
    assert "invalid WSE calendar Block task=0 block=1 core=0 tick=0" in result.stderr
    assert "duplicate WSE calendar Block task=0 block=0 core=0 tick=1" in result.stderr


def test_started_peer_waits_for_busy_core_completion_or_failure(tmp_path, st_platform):
    busy_pe = (2, 3)
    peers = [(114, 2), (114, 3)]
    participants = [(2, 2), busy_pe, *peers]
    probe = build_pe_probe(
        tmp_path,
        st_platform,
        "pe_sync_wait.cpp",
        ["src/wse/runtime/host_build_graph/pe", "src/common/platform/sim/sim_context", "src/wse/platform/sim/host"],
        with_host=True,
    )
    for mode in ("independent", "deferred", "sync_start", "fail", "core_fail", "cancel"):
        output = tmp_path / mode
        output.mkdir()
        subprocess.run([str(probe), mode, str(output)], check=True, timeout=20)
        if mode in ("deferred", "fail", "core_fail", "cancel"):
            assert not (output / "chip_swimlane_records.json").exists()
            continue
        trace = convert_swimlane(output)["traceEvents"]
        (busy,) = [event for event in trace if event.get("name") == "SS · T0" and event["ph"] == "X"]
        assert (busy["args"]["core_id"], busy["args"]["pe_id"]) == busy_pe
        starts = [event for event in trace if event["ph"] == "X" and event["name"] == "Group · T1"]
        assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in starts) == participants
        group_waits = [
            e for e in trace if e.get("cat") == "wse.scheduler.detail" and e["name"] == "Wait for Group start"
        ]
        if mode == "sync_start":
            records = json.loads((output / "chip_swimlane_records.json").read_text())["pe_records"]
            dispatches = {r["core_id"]: r for r in records if r["kind"] == "DISPATCH" and r["task_id"] == 1}
            for row in records:
                if row["kind"] not in {"INPUTS_READY", "GROUP_START_READY", "WAIT_GROUP_START"}:
                    continue
                dispatch = dispatches[row["core_id"]]
                assert row["generation"] == dispatch["generation"] > 0
                assert row["tick"] == dispatch["tick"] == 1
                assert row["participants"] == dispatch["participants"] == 2
                assert row["rank"] == row["pe_id"] - 2
            waiting = {(e["args"]["core_id"], e["args"]["pe_id"]) for e in group_waits}
            assert len(waiting) == 3 and set(peers) <= waiting
            assert all(e["dur"] > 0 for e in group_waits)
            arrivals = sorted(
                (e for e in trace if e["ph"] == "i" and e["name"] == "Inputs satisfied" and e["args"]["task"] == 1),
                key=lambda e: e["args"]["seq"],
            )
            assert len(arrivals) == 4
            assert arrivals[1]["args"]["seq"] < busy["args"]["end_seq"] < arrivals[2]["args"]["seq"]
            (release,) = [e for e in trace if e["ph"] == "i" and e["name"] == "Group start condition satisfied"]
            assert release["args"]["core_id"] == 2
            assert release["args"]["pe_id"] == arrivals[-1]["args"]["pe_id"]
            assert arrivals[-1]["args"]["seq"] < release["args"]["seq"] < min(e["args"]["seq"] for e in starts)
        else:
            assert not group_waits
            early = [e for e in starts if e["args"]["end_seq"] < busy["args"]["end_seq"]]
            assert sorted((e["args"]["core_id"], e["args"]["pe_id"]) for e in early) == peers

    for slow_pe in range(4):
        output = tmp_path / f"slow{slow_pe}"
        output.mkdir()
        subprocess.run([str(probe), output.name, str(output)], check=True, timeout=20)
        records = json.loads((output / "chip_swimlane_records.json").read_text())["pe_records"]
        first = [r for r in records if r["task_id"] == 0]
        returns = [r for r in first if r["kind"] == "WORKER_RETURN"]
        assert sorted(r["pe_id"] for r in returns) == list(range(4))
        last = max(returns, key=lambda r: r["seq"])
        assert last["pe_id"] == slow_pe
        (done,) = [r["seq"] for r in first if r["kind"] == "TASK_DONE"]
        (dispatch,) = [r["seq"] for r in records if r["task_id"] == 1 and r["core_id"] == 2 and r["kind"] == "DISPATCH"]
        assert last["seq"] < done < dispatch

    output = tmp_path / "predecessor"
    output.mkdir()
    subprocess.run([str(probe), "predecessor", str(output)], check=True, timeout=20)
    records = json.loads((output / "chip_swimlane_records.json").read_text())["pe_records"]
    (published,) = [r["monotonic_ns"] for r in records if r["kind"] == "TASK_DONE" and r["task_id"] == 0]
    group = [r for r in records if r["task_id"] == 1]
    waits = [r for r in group if r["kind"] == "WAIT_PREDECESSORS"]
    assert {(r["core_id"], r["pe_id"]) for r in waits} == {(114, None)}
    # The probe holds the producer until a second check without a scheduler notification.
    assert sum(r["kind"] == "CHECK_PREDECESSORS" and r["core_id"] == 114 for r in group) >= 2
    blocked = {
        (r["core_id"], r["pe_id"])
        for r in group
        if r["kind"] in ("WAIT_PREDECESSORS", "CHECK_PREDECESSORS")
        and r["monotonic_ns"] <= published <= r["monotonic_ns"] + r["duration_ns"]
    }
    assert blocked == {(114, None)}
    assert all(r["monotonic_ns"] <= published for r in waits)
    ready = [r for r in group if r["kind"] == "READY"]
    assert sorted((r["core_id"], r["pe_id"]) for r in ready) == [(2, None), (114, None)]
    assert all(r["monotonic_ns"] >= published for r in ready)
