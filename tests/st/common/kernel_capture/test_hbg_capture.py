# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Actual HBG native prepare/capture/replay with no warmup user execution."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import struct
import subprocess
import tempfile
from collections import Counter
from itertools import chain
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root
from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.tools.dfx_output import execution_directories, single_execution_directory

if __name__ != "__main__":
    # Pytest uses prepared inputs. The standalone CLI calls build_probe directly.
    from tests.st.common.kernel_capture.prepare_probes import probe_inputs

_ROOT = Path(__file__).resolve().parents[4]
_NATIVE = Path(__file__).with_name("native")
pytestmark = [
    pytest.mark.device_count(1),
    pytest.mark.runtime_product("kernel"),
    pytest.mark.execution_mode("capture_replay"),
    pytest.mark.requires_hardware,
    pytest.mark.platforms(["a2a3", "a5"]),
    pytest.mark.runtime("host_build_graph"),
]


def build_probe(
    build: Path,
    *,
    retained_models: bool = False,
    shared_heap: bool = False,
    args_dump: bool = False,
    direct_image: bool = False,
    runtime_name: str = "host_build_graph",
    platform: str = "a2a3",
):
    build.mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform)
    platform_native = _ROOT / "tests/st" / platform / "kernel_capture/native"
    kernel = compiler.compile_incore(
        str(_NATIVE / ("hbg_inout_step.cpp" if retained_models and not shared_heap else "hbg_step.cpp")),
        core_type="aiv",
        pto_isa_root=ensure_pto_isa_root(),
        extra_include_dirs=compiler.get_orchestration_include_dirs(runtime_name),
        build_dir=str(build),
    )
    child = CoreCallable.build(
        signature=[D.INOUT, D.SCALAR] if retained_models and not shared_heap else [D.IN, D.OUT, D.SCALAR],
        binary=extract_text_section(kernel),
    )
    children = [(0, child)]
    signature = [D.INOUT, D.SCALAR] if retained_models else [D.IN, D.OUT, D.IN, D.SCALAR]
    source = _NATIVE / ("args_dump_orchestration.cpp" if args_dump else "hbg_orchestration.cpp")
    if direct_image:
        source = platform_native / "direct_image_orchestration.cpp"
        signature.append(D.SCALAR)
        indirect = compiler.compile_incore(
            str(platform_native / "indirect_step.cpp"),
            core_type="aiv",
            pto_isa_root=ensure_pto_isa_root(),
            extra_include_dirs=compiler.get_orchestration_include_dirs(runtime_name),
            build_dir=str(build),
        )
        children.append((1, CoreCallable.build(signature=[D.OUT, D.SCALAR], binary=extract_text_section(indirect))))
    orch = compiler.compile_orchestration(
        runtime_name, str(source), extra_include_dirs=[str(platform_native)], build_dir=str(build)
    )
    chip = ChipCallable.build(
        signature=signature,
        func_name=(
            "args_dump_capture_orchestration"
            if args_dump
            else "hbg_shared_heap_orchestration"
            if shared_heap
            else "hbg_inout_orchestration"
            if retained_models
            else "hbg_capture_orchestration"
        ),
        binary=orch,
        children=children,
    )

    (build / "callable.bin").write_bytes(ctypes.string_at(int(chip.buffer_ptr()), int(chip.buffer_size())))
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    runtime = RuntimeBuilder(platform).get_binaries(runtime_name, build=False)
    runtime_dir = runtime.host_path.parent
    assert runtime.dispatcher_path is not None
    command = [
        "c++",
        "-std=c++17",
        "-O2",
        str(_NATIVE / ("hbg_retained_models.cpp" if retained_models else "hbg_driver.cpp")),
        *(
            []
            if retained_models
            else [
                str(_NATIVE / "capture_submit_fault.cpp"),
                str(platform_native / "capture_recovery.cpp"),
            ]
        ),
        f"-I{_NATIVE}",
        f"-I{_ROOT / 'src/common/worker'}",
        f"-I{_ROOT / 'src/common/task_interface'}",
        f"-I{_ROOT / 'src/common'}",
        *[f"-I{path}" for path in compiler.get_orchestration_include_dirs(runtime_name)],
        f"-I{cann / 'include'}",
        f"-I{cann / 'pkg_inc'}",
        f"-I{cann / 'pkg_inc/runtime'}",
        f"-I{cann / 'pkg_inc/profiling'}",
        f"-I{cann / 'pkg_inc/runtime/runtime'}",
        f"-L{runtime_dir}",
        f"-Wl,-rpath,{runtime_dir}",
        "-lhost_runtime",
        f"-L{cann / 'lib64'}",
        f"-Wl,-rpath,{cann / 'lib64'}",
        "-lascendcl",
        "-lruntime",
        "-ldl",
        "-o",
        str(build / "hbg_driver"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    (build / "driver-build.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    return [
        str(build / "hbg_driver"),
        str(build / "callable.bin"),
        str(runtime.aicpu_path),
        str(runtime.aicore_path),
        str(runtime.dispatcher_path),
    ]


@pytest.fixture(scope="module")
def hbg_capture_probe(tmp_path_factory, request):
    build = tmp_path_factory.mktemp("hbg-capture")
    binaries, _ = probe_inputs(build, request.config.getoption("--platform"), "hbg")
    return build, binaries


@pytest.mark.manual(["a2a3", "a5"])
def test_hbg_retained_models_keep_persistent_inout(tmp_path, request):
    binaries, _ = probe_inputs(tmp_path, request.config.getoption("--platform"), "retained")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend-retained-models"
    logs.mkdir()
    result = subprocess.run(
        [binaries[0], device, *binaries[1:]],
        env=dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs)),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    (tmp_path / "retained-models.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}\nDevice logs: {logs}"
    assert "hbg_retained_models PASS models=2 original_runs=2 replays=6 eager=1 elements=16" in result.stdout
    for stage in ("a-recorded", "b-prepared", "b-recorded", "b1", "a1", "b2", "a2", "b3", "b-after-a-release", "eager"):
        assert f"state={stage} verified=48" in result.stdout
    for stage in ("a-retains-callable", "a-retains-context", "b-retains-callable", "b-retains-context"):
        assert f"stage={stage} rc=0" in result.stdout
    assert "stage=same-pipeline-slot rc=0" in result.stdout


def test_hbg_retained_models_replay_fixed_heap_after_oversize_refusal(tmp_path, request):
    binaries, _ = probe_inputs(tmp_path, request.config.getoption("--platform"), "heap")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend-shared-heap"
    logs.mkdir()
    result = subprocess.run(
        [binaries[0], device, *binaries[1:], "heap"],
        env=dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs)),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    (tmp_path / "shared-heap.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}\nDevice logs: {logs}"
    assert "hbg_retained_models PASS models=2 original_runs=2 replays=6 eager=1 elements=16" in result.stdout
    for stage in ("a-recorded", "b-prepared", "b-recorded", "b1", "a1", "b2", "a2", "b3", "eager", "b-after-a-release"):
        assert f"state={stage} verified=48" in result.stdout
    assert "state=heap-capacity-refused verified=48" in result.stdout
    assert result.stdout.index("state=eager verified=48") < result.stdout.index("state=b-after-a-release verified=48")


def _run_capture_probe(command, run, env, *, timeout=180):
    # Streams reach disk before subprocess.run returns or raises TimeoutExpired.
    try:
        with (run / "stdout.log").open("w") as stdout, (run / "stderr.log").open("w") as stderr:
            result = subprocess.run(
                command,
                env=env,
                stdout=stdout,
                stderr=stderr,
                text=True,
                timeout=timeout,
                check=False,
            )
    finally:
        # task-submit can run as root; the artifact uploader runs as the runner user.
        try:
            for path in chain((run,), run.rglob("*")):
                try:
                    if not path.is_symlink():
                        path.chmod(0o755 if path.is_dir() else 0o644)
                except OSError as error:
                    logging.warning("Capture log permission normalization failed for %s: %s", path, error)
        except OSError as error:
            logging.warning("Capture log permission normalization traversal failed for %s: %s", run, error)
    result.stdout = (run / "stdout.log").read_text(errors="replace")
    result.stderr = (run / "stderr.log").read_text(errors="replace")
    return result


def _check_fault_recovery(scenario: int, platform: str, stdout: str, logs: Path) -> None:
    if scenario == 12:
        for round_id in (1, 2):
            assert f"fault-replay={round_id} sync=507011" in stdout
            assert f"fault-replay={round_id} executed=16" in stdout
        if platform == "a5":
            assert "stage=observed-packet-calendar rc=0" in stdout
            assert stdout.count("stage=calendar-progress-timeout rc=0") == 2
        else:
            device_log = "\n".join(p.read_text(errors="replace") for p in logs.glob("debug/device-*/*.log"))
            assert device_log.count("TIMEOUT_EXIT after_idle_iterations=") == 2, device_log
    if scenario == 13:
        for round_id in (1, 2):
            assert f"boot-failure={round_id} sync=507011" in stdout
        assert stdout.count("stage=boot-failure-no-user-task rc=0") == 2
        assert stdout.count("stage=boot-failure-retains-callable rc=0") == 2
        assert stdout.count("stage=boot-failure-execution-ended rc=0") == 2
        if platform == "a5":
            assert "stage=observed-calendar-publication rc=0" in stdout
            assert "stage=inject-sync-width rc=0" in stdout
            assert stdout.count("stage=calendar-bootstrap-failed rc=0") == 2
            assert "stage=restore-injected-sync-width rc=0" in stdout
        else:
            assert "stage=restore-injected-task-capacity rc=0" in stdout
            device_log = "\n".join(p.read_text(errors="replace") for p in logs.glob("debug/device-*/*.log"))
            assert device_log.count("host-orch: sm_handle->attach_populated failed") == 2, device_log
    assert stdout.count("verified=16") == 3
    assert "stage=finalize-after-destroy rc=0" in stdout


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(0, id="dependency", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(1, id="early-dispatch", marks=pytest.mark.manual(["a2a3"])),
        pytest.param(2, id="nested-graph", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(3, id="destroy-unexecuted", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(4, id="reject-duplicate", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(5, id="reject-predecessor", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(6, id="readonly-host-snapshot", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(7, id="cancel-active-capture-and-recover", marks=pytest.mark.manual(["a5"])),
        pytest.param(8, id="capture-end-rejection-and-recover", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(9, id="unjoined-capture-end-and-recover", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(10, id="invalidated-capture-and-recover", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(11, id="injected-partial-capture-and-recover"),
        # A5 second-replay stream timeouts in these two fault scenarios are tracked in #3254.
        pytest.param(12, id="two-device-timeouts-and-same-model-recovery", marks=pytest.mark.manual(["a2a3", "a5"])),
        pytest.param(
            13, id="post-handshake-boot-failure-and-same-model-recovery", marks=pytest.mark.manual(["a2a3", "a5"])
        ),
    ],
)
def test_hbg_model_replays_with_original_run(hbg_capture_probe, request, scenario):
    _check_model_lifecycle(hbg_capture_probe, request, scenario)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(14, id="larger-eager-run-between-replays"),
        pytest.param(15, id="zero-replays", marks=pytest.mark.manual(["a5"])),
    ],
)
@pytest.mark.manual(["a2a3", "a5"])
def test_hbg_model_with_caller_owned_run(hbg_capture_probe, request, scenario):
    _check_model_lifecycle(hbg_capture_probe, request, scenario)


def _check_model_lifecycle(hbg_capture_probe, request, scenario):
    _, binaries = hbg_capture_probe
    platform = request.config.getoption("--platform")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    output = _ROOT / "outputs/hbg-capture"
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"scenario-{scenario}-device-{device}-", dir=output))
    logs = run / "ascend"
    logs.mkdir()
    env = dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs))
    if scenario == 12:
        env.update(
            SIMPLER_SCHEDULER_TIMEOUT_MS="200",
            SIMPLER_OP_EXECUTE_TIMEOUT_US="3000000",
            SIMPLER_STREAM_SYNC_TIMEOUT_MS="6000",
        )
    result = _run_capture_probe([binaries[0], device, str(scenario), *binaries[1:]], run, env)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}\nDevice logs: {logs}"
    if scenario == 2:
        assert "stage=kernel-graph-section rc=0" in result.stdout
    if scenario == 4:
        assert "stage=reject-duplicate-capture-launch rc=0" in result.stdout
    if scenario == 5:
        assert "stage=reject-capture-predecessor rc=0" in result.stdout
    if 7 <= scenario <= 11:
        assert "stage=original-run-retains-callable rc=0" in result.stdout
        assert "cancelled-capture-cleaned cycle=0" in result.stdout
        assert result.stdout.count("stage=capture-did-not-execute rc=0") == 2
        assert result.stdout.count("stage=destroy-model rc=0") == (1 if scenario >= 9 else 2)
        assert result.stdout.count("stage=finalize-after-destroy rc=0") == 2
        assert result.stdout.count("verified=16") == 3
    if scenario == 8:
        assert "stage=capture-end-invalid-argument rc=0" in result.stdout
    if 9 <= scenario <= 11:
        assert "stage=failed-end-no-model rc=0" in result.stdout
        assert "stage=other-capture-ended rc=0" in result.stdout
    if scenario == 9:
        assert "failed-capture-end rc=107025 expected=107025" in result.stdout
    if scenario in (10, 11):
        assert "failed-capture-end rc=507903 expected=507903" in result.stdout
        assert "stage=failed-other-end-no-model rc=0" in result.stdout
    if scenario == 11:
        assert "partial-capture core=1 cpu=0 after=0 boundary=0 conflict=107032 launch=107032" in result.stdout
        assert "stage=partial-capture-stops-submission rc=0" in result.stdout
        assert "finalize-after-last-use rc=107032 expected=107032" in result.stdout
        assert result.stdout.count("stage=kernel-inline-packet rc=0") == 1
    if scenario in (12, 13):
        _check_fault_recovery(scenario, platform, result.stdout, logs)
    captures = 2 if 7 <= scenario <= 11 else 1
    if scenario in (14, 15):
        assert "stage=finalize-after-destroy rc=0" in result.stdout
    if scenario == 14:
        assert "stage=shared-runtime-workspace rc=0" in result.stdout
        assert "stage=larger-image rc=0" in result.stdout
        if platform == "a5":
            assert "stage=shared-scheduler-workspace rc=0" in result.stdout
        assert result.stdout.index("stage=shared-runtime-workspace rc=0") < result.stdout.index("replay=2 verified=16")
        assert result.stdout.index("stage=larger-image rc=0") < result.stdout.index("replay=3 verified=16")
    replays = 0 if scenario in (3, 15) else (5 if scenario in (12, 13) else 3)
    assert (
        f"hbg_capture PASS scenario={scenario} replays={replays} prepare={captures} launch={captures}" in result.stdout
    )
    return result.stdout


if __name__ == "__main__":
    import sys

    print("\n".join(build_probe(Path(sys.argv[1]))))


@pytest.mark.manual(["a2a3"])
@pytest.mark.parametrize(
    "replay", [pytest.param(0, marks=pytest.mark.manual(["a5"])), 1], ids=["zero", "interleaved-models"]
)
def test_hbg_retained_models_publish_pmu_samples(tmp_path, request, replay):
    from simpler_setup.tools.pmu_samples import read_pmu_samples  # noqa: PLC0415

    binaries, _ = probe_inputs(tmp_path, request.config.getoption("--platform"), "retained")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend-pmu"
    logs.mkdir()
    output = tmp_path / "pmu"
    result = _run_capture_probe(
        [binaries[0], device, *binaries[1:], str(output), str(replay)],
        tmp_path,
        dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs)),
        timeout=240,
    )
    (tmp_path / "pmu-native.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "stage=pmu-flush rc=0" in result.stdout
    ordinary = read_pmu_samples(single_execution_directory(output / "eager") / "pmu.csv")
    assert ordinary["records"] and all(int(row["pmu_total_cycles"]) > 0 for row in ordinary["records"])
    assert all(int(row["event_type"]) == 7 for row in ordinary["records"])
    [ordinary_sequence] = {int(row["execution_sequence"]) for row in ordinary["records"]}
    assert ordinary_sequence > 0
    executions = []
    recording_keys = set()
    for leaf, event, rounds in (("a", 2, 2), ("b", 4, 4)):
        paths = [execution / "pmu.csv" for execution in execution_directories(output / leaf)]
        assert len(paths) == replay * rounds
        keys = set()
        for path in paths:
            captured = read_pmu_samples(path, recorded=True)
            collection = captured["collection"]
            end = collection["execution_end"]
            assert path.parent.name == f"execution_{end['sequence']}"
            assert collection["event_type"] == event
            assert len(captured["records"]) == len(ordinary["records"])
            assert all(int(row["pmu_total_cycles"]) > 0 for row in captured["records"])
            keys.add(collection["recording_key"])
            executions.append((end["sequence"], leaf))
        if replay:
            [key] = keys
            assert key not in recording_keys
            recording_keys.add(key)
    assert [leaf for _, leaf in sorted(executions)] == (["b", "a", "b", "a", "b", "b"] if replay else [])
    assert all(sequence < ordinary_sequence for sequence, _ in executions)


@pytest.mark.manual(["a2a3"])
@pytest.mark.parametrize(
    "replay", [pytest.param(0, marks=pytest.mark.manual(["a5"])), 1], ids=["zero", "interleaved-models"]
)
def test_hbg_retained_models_publish_swimlane_observations(tmp_path, request, replay):
    check_retained_swimlane(tmp_path, request, replay, level=4)


def check_retained_swimlane(tmp_path, request, replay, level):
    platform = request.config.getoption("--platform")
    binaries, _ = probe_inputs(tmp_path, platform, "retained")
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend-swimlane"
    logs.mkdir()
    output = tmp_path / "swimlane"
    result = _run_capture_probe(
        [binaries[0], device, *binaries[1:], str(output), str(replay), "swimlane-l2" if level == 2 else "swimlane"],
        tmp_path,
        dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs)),
        timeout=240,
    )
    (tmp_path / "swimlane-native.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "stage=swimlane-flush rc=0" in result.stdout
    eager = result.stdout.index("state=eager verified=48")
    replay_after_eager = "state=b-after-a-release verified=48"
    if replay:
        assert eager < result.stdout.index(replay_after_eager)
    else:
        assert replay_after_eager not in result.stdout
    ordinary = json.loads((single_execution_directory(output / "eager") / "chip_swimlane_records.json").read_text())
    ordinary_collection = ordinary["metadata"]["collection"]
    ordinary_end = ordinary_collection["execution_end"]
    assert ordinary["aicore_tasks"] and not ordinary_collection.get("recorded_window")
    assert ordinary_collection["processing_complete"] and ordinary_collection["metadata_complete"]
    assert 0 < ordinary_end["start_cycle"] < ordinary_end["end_cycle"]
    assert (ordinary_end["status"], ordinary_end["dropped_records"]) == (0, 0)
    assert not (output / "unused").exists()
    _check_swimlane_executions(output, replay, level, ordinary_end, require_frequency=platform == "a5")


def _check_swimlane_executions(output, replay, level, ordinary_end, *, require_frequency):
    executions = [(ordinary_end["sequence"], ordinary_end["start_cycle"], ordinary_end["end_cycle"], "eager")]
    recording_keys = {ordinary_end["recording_key"]}
    for leaf, rounds in (("a", 2), ("b", 4)):
        directory = output / leaf
        paths = [execution / "chip_swimlane_records.json" for execution in execution_directories(directory)]
        assert len(paths) == replay * rounds, (leaf, paths)
        if paths:
            assert len({path.parent.parent for path in paths}) == 1
        companions = list(directory.glob("recording_*/host_preparation.json"))
        assert len(companions) <= 1
        preparation = companions[0] if companions else None
        tasks_per_replay = 129 if level == 2 and leaf == "b" else 1
        if level == 4:
            assert preparation is not None
        if preparation is not None:
            host_raw, host_trace = _convert_retained_swimlane(preparation)
            assert not host_raw["aicore_tasks"]
            assert "execution_end" not in host_raw["metadata"]["collection"]
            assert sum(len(stream) for stream in host_raw["host_orchestrator_phases"]) == tasks_per_replay
            _check_swimlane_preparation(preparation, host_raw, host_trace)

        keys = set()
        for path in paths:
            raw, _ = _convert_retained_swimlane(path)
            metadata = raw["metadata"]
            collection = metadata["collection"]
            end = collection["execution_end"]
            if require_frequency and end["sequence"] > ordinary_end["sequence"]:
                # Only the final replay has a deliberate idle interval. A short run can have no samples.
                samples = raw["soc_frequency"]["aicore_mhz"]
                assert samples and ordinary_end["end_cycle"] <= samples[0][0] < end["start_cycle"]
                assert samples[-1][0] < end["end_cycle"]
            assert raw["chip_swimlane_level"] == level
            assert "host_invocation" not in collection
            assert collection["recorded_window"] is True and collection["counts_unknown"] is True
            assert collection["processing_complete"] and collection["metadata_complete"], collection
            assert (collection["transport_retired"], collection["transport_retired_records"]) == (0, 0)
            assert 0 < end["start_cycle"] < end["end_cycle"]
            assert (end["status"], end["dropped_records"]) == (0, 0)
            assert path.parent.name == f"execution_{end['sequence']}"
            assert end["recording_key"] > 0
            keys.add(end["recording_key"])
            receipts = collection["host_receipts"]
            assert end["published_buffers"] == sum(row["received_buffers"] for row in receipts.values()) > 0

            rows = raw["aicore_tasks"]
            assert len(rows) == tasks_per_replay
            core_receipt = receipts["aicore_tasks"]
            assert core_receipt["received_records"] == core_receipt["retained_records"] == len(rows)
            assert all(end["start_cycle"] <= row[3] <= row[4] <= end["end_cycle"] for row in rows)
            assert len({row[1] for row in rows}) == tasks_per_replay
            if tasks_per_replay > 1:
                assert max(Counter(row[0] for row in rows).values()) >= 2
            assert not raw.get("host_orchestrator_phases") and not raw.get("host_device_uploads")
            if preparation is None:
                assert "host_preparation_file" not in metadata
            else:
                assert metadata["host_preparation_file"] == "../host_preparation.json"
                assert (path.parent / metadata["host_preparation_file"]).resolve() == preparation.resolve()
            executions.append((end["sequence"], end["start_cycle"], end["end_cycle"], leaf))
        if replay:
            [key] = keys
            assert key not in recording_keys
            recording_keys.add(key)

    executions.sort()
    sequence, starts, finishes, leaves = zip(*executions, strict=True)
    assert sequence == tuple(range(sequence[0], sequence[0] + len(sequence)))
    assert leaves == (("b", "a", "b", "a", "b", "eager", "b") if replay else ("eager",))
    assert all(finish <= start for finish, start in zip(finishes[:-1], starts[1:], strict=True))


def _convert_retained_swimlane(path):
    import sys  # noqa: PLC0415

    before = path.read_bytes()
    raw = json.loads(before)
    trace_path = path.with_name(f"observations_{path.stem}.json")
    converted = subprocess.run(
        [sys.executable, "-m", "simpler_setup.tools.swimlane_converter", str(path), "-o", str(trace_path)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    path.with_name(f"converter_{path.stem}.log").write_text(converted.stdout + converted.stderr)
    assert converted.returncode == 0, converted.stdout + converted.stderr
    assert path.read_bytes() == before
    trace = json.loads(trace_path.read_text())
    metadata = trace["metadata"]
    assert metadata["clock_domain"] == "device_syscnt_cycles"
    assert metadata["clock_alignment"]["status"] == "unavailable"
    assert metadata["collection"] == raw["metadata"]["collection"]
    events = trace["traceEvents"]
    assert all(event["ph"] in ("M", "X", "C") for event in events)
    counters = [event for event in events if event["ph"] == "C"]
    origin = metadata["device_origin_cycles"]
    hz = raw["metadata"]["clock_freq_hz"]
    samples = raw.get("soc_frequency", {}).get("aicore_mhz", [])
    assert all(cycle >= origin and mhz > 0 for cycle, mhz in samples)
    assert all(first[0] < second[0] for first, second in zip(samples[:-1], samples[1:], strict=True))
    expected = [("AI Core", (cycle - origin) * 1_000_000 / hz, {"MHz": mhz}) for cycle, mhz in samples]
    assert all(event["cat"] == "frequency" for event in counters)
    assert [(event["name"], event["ts"], event["args"]) for event in counters] == expected
    observed = [event for event in events if event["ph"] == "X" and event["args"]["population"] == "aicore_tasks"]
    assert [event["args"]["record_index"] for event in observed] == list(range(len(raw["aicore_tasks"])))
    return raw, trace


def _check_swimlane_preparation(path, raw, trace):
    host = json.loads((path.parent / trace["metadata"]["host_preparation_file"]).read_text())
    assert host["metadata"]["clock_domain"] == "host_monotonic_ns" and host["metadata"]["preparation_only"] is True
    assert all(event["ph"] in ("M", "X") for event in host["traceEvents"])
    preparation_count = sum(len(stream) for stream in raw.get("host_orchestrator_phases", [])) + len(
        raw.get("host_device_uploads", [])
    )
    assert preparation_count > 0
    assert len([event for event in host["traceEvents"] if event["ph"] == "X"]) == preparation_count


def check_args_dump_output(output: Path, replays: int):
    from simpler_setup.tools import dump_viewer  # noqa: PLC0415

    for leaf, initial, increment, rounds, recorded in (
        ("a", 10, -3, replays, True),
        ("b", 1000, 5, replays, True),
        ("eager", -24680, 17, 1, False),
    ):
        manifests = [execution / "args_dump/args_dump.json" for execution in execution_directories(output / leaf)]
        assert len(manifests) == rounds, (leaf, manifests)
        sequences = []
        for round_index, path in enumerate(manifests):
            directory = path.parent
            manifest = json.loads(path.read_text())
            entries = manifest["args"]
            assert bool(manifest.get("recorded_window")) is recorded, manifest
            sequence = manifest["execution_sequence"]
            assert sequence > 0 and manifest["execution_status"] == 0, manifest
            sequences.append(sequence)
            assert directory.parent.name == f"execution_{sequence}", path
            if recorded:
                assert not manifest["counts_unknown"], manifest
                assert manifest["collection_verdict"] == "published", manifest
            assert manifest["dropped_records"] == 0, manifest
            assert manifest.get("host_discarded_args", 0) == 0, manifest
            assert manifest.get("metadata_discarded_records", 0) == 0, manifest
            assert manifest["dump_args_level"] == (3 if recorded else 1), manifest
            assert manifest["total_args"] == len(entries), manifest
            assert entries, manifest
            assert all("run_epoch" not in entry for entry in entries), entries
            assert manifest["bin_file"] == "args.bin"
            binary = directory / manifest["bin_file"]
            scalar_by_task = {}
            scalar_occurrences = Counter()
            for entry in entries:
                if entry["kind"] == "scalar":
                    assert entry["arg_index"] == 1 and entry["dtype"] == "INT32", entry
                    assert entry["stage"] == "before_dispatch", entry
                    value = entry["value"]
                    # Signed INT32 JSON values preserve the complete inline scalar bit pattern.
                    assert struct.pack("<i", value) in (struct.pack("<i", increment), struct.pack("<i", 7)), entry
                    identity = (entry["task_id"], tuple(entry["func_id"]))
                    assert scalar_by_task.setdefault(identity, value) == value, entry
                    scalar_occurrences[identity] += 1
            assert len(scalar_by_task) == 2 and set(scalar_by_task.values()) == {increment, 7}, scalar_by_task
            assert scalar_occurrences == Counter({identity: 1 for identity in scalar_by_task}), scalar_occurrences
            expected = Counter()
            seed = initial + 100 * round_index
            for scalar, before, after in (
                (increment, seed, seed + increment),
                (7, seed + increment, seed + increment + 7),
            ):
                for stage, base in (("before_dispatch", before), ("after_completion", after)):
                    expected[(stage, scalar, tuple(base + 7 * i for i in range(16)))] += 1
            observed = Counter()
            ranges = set()
            for index, entry in enumerate(entries):
                exported = dump_viewer.export_arg(entry, binary, directory, entry_index=index if recorded else None)
                assert exported.exists()
                if entry["kind"] == "scalar":
                    assert f"# value: {entry['value']}" in exported.read_text()
                    continue
                assert entry["role"] == "inout" and entry["arg_index"] == 0, entry
                assert entry["dtype"] == "INT32" and entry["shape"] == [16], entry
                assert not entry["truncated"] and not entry.get("host_discarded"), entry
                payload = dump_viewer.read_arg_data(binary, entry["bin_offset"], entry["bin_size"])
                values = struct.unpack("<16i", payload)
                scalar = scalar_by_task[(entry["task_id"], tuple(entry["func_id"]))]
                observed[(entry["stage"], scalar, values)] += 1
                assert f"[0] {values[0]}\n" in exported.read_text()
                assert f"[15] {values[-1]}\n" in exported.read_text()
                ranges.add((entry["bin_offset"], entry["bin_size"]))
            assert observed == expected, (leaf, observed, expected)
            tensors = [entry for entry in entries if entry["kind"] != "scalar"]
            assert len(ranges) == len(tensors), "separate samples alias exported payload offsets"
            if recorded:
                assert len(list((directory / "txt").glob("*.txt"))) == len(entries)

        assert sequences == sorted(set(sequences)), (leaf, sequences)


def run_args_dump_probe(binaries, device, output: Path, replays: int):
    logs = output.parent / "ascend-argsdump"
    logs.mkdir()
    result = _run_capture_probe(
        [binaries[0], str(device), *binaries[1:], str(output), str(replays), "argsdump"],
        output.parent,
        dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs)),
        timeout=240,
    )
    (output.parent / "argsdump-native.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "stage=argsdump-flush rc=0" in result.stdout
    assert f"argsdump_retained_models PASS models=2 replays={2 * replays}" in result.stdout
    check_args_dump_output(output, replays)


@pytest.fixture(scope="module")
def hbg_args_dump_probe(tmp_path_factory, request):
    return probe_inputs(
        tmp_path_factory.mktemp("hbg-argsdump-capture"), request.config.getoption("--platform"), "args_dump"
    )[0]


@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.parametrize("replays", [0, 3])
def test_hbg_args_dump_capture_exports_task_time_values(hbg_args_dump_probe, tmp_path, request, replays):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    run_args_dump_probe(hbg_args_dump_probe, device, tmp_path / "dump", replays)


def check_mixed_capture_artifacts(output: Path, replay: bool) -> None:
    from simpler_setup.tools.pmu_samples import read_pmu_samples  # noqa: PLC0415

    eager_prefix = single_execution_directory(output / "eager")
    eager_chip = json.loads((eager_prefix / "chip_swimlane_records.json").read_text())
    eager_end = eager_chip["metadata"]["collection"]["execution_end"]
    eager_sequence = 12 if replay else 1
    assert eager_end["sequence"] == eager_sequence
    assert eager_end["status"] == 0
    eager_dump = json.loads((eager_prefix / "args_dump/args_dump.json").read_text())
    assert eager_dump["execution_sequence"] == eager_sequence
    eager_pmu = read_pmu_samples(eager_prefix / "pmu.csv")["records"]
    assert len(eager_pmu) == 2
    assert {(int(row["recording_key"]), int(row["execution_sequence"])) for row in eager_pmu} == {
        (eager_end["recording_key"], eager_sequence)
    }

    models = (("a", list(range(1, 11))), ("b", [11, 13]))
    for leaf, sequences in models:
        executions = execution_directories(output / leaf)
        expected = sequences if replay else []
        assert len(executions) == len(expected), (leaf, executions)
        assert len({execution.parent for execution in executions}) == int(replay)
        for directory, sequence in zip(executions, expected, strict=True):
            assert directory.name == f"execution_{sequence}"
            raw = json.loads((directory / "chip_swimlane_records.json").read_text())
            end = raw["metadata"]["collection"]["execution_end"]
            assert end["sequence"] == sequence and end["status"] == 0
            assert len(raw["aicore_tasks"]) == 2
            assert "host_invocation" not in raw["metadata"]["collection"]

            dump = directory / "args_dump"
            manifest = json.loads((dump / "args_dump.json").read_text())
            assert manifest["execution_sequence"] == sequence and manifest["execution_status"] == 0
            assert manifest["total_args"] == eager_dump["total_args"]
            assert manifest["bin_file"] == "args.bin" and (dump / "args.bin").is_file()

            counted = read_pmu_samples(directory / "pmu.csv", recorded=True)
            assert len(counted["records"]) == len(eager_pmu)
            pmu_end = counted["collection"]["execution_end"]
            assert pmu_end["sequence"] == sequence
            assert counted["collection"]["recording_key"] == end["recording_key"]
            assert pmu_end["start_cycle"] == end["start_cycle"]
            assert pmu_end["end_cycle"] == end["end_cycle"]

    # Both model graphs are generated once by Host preparation, including in
    # the zero-replay case. There is no Device DepGen artifact per replay.
    for leaf in ("a", "b", "eager"):
        assert list((output / leaf).rglob("deps.json")) == [output / leaf / "deps.json"]


@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.parametrize("replay", [False, True], ids=["zero-replays", "eager-and-replayed"])
def test_hbg_mixed_dfx_tracks_device_executions(hbg_args_dump_probe, tmp_path, request, replay):
    device = str(request.config.getoption("--device")).split("-")[0].split(",")[0]
    logs = tmp_path / "ascend-mixed-dfx"
    logs.mkdir()
    output = tmp_path / "mixed-dfx"
    binary, *inputs = hbg_args_dump_probe
    result = _run_capture_probe(
        [binary, device, *inputs, str(output), str(int(replay)), "mixed"],
        tmp_path,
        dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(logs)),
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    replays = 12 if replay else 0
    assert f"mixed_dfx PASS models=2 replays={replays} eager=1 elements=16" in result.stdout
    check_mixed_capture_artifacts(output, replay)
