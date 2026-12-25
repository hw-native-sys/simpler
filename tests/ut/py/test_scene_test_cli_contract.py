#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CLI contracts shared by pytest and standalone SceneTest execution."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simpler_setup import parallel_scheduler
from simpler_setup.scene_test import (
    SceneTestCase,
    _dispatch_test_phases_standalone,
    effective_diagnostic_options,
    run_class_cases,
    standalone_pytest_options,
)
from simpler_setup.tools.dfx_output import execution_directories, single_execution_directory


def _root_conftest():
    path = Path(__file__).resolve().parents[3] / "conftest.py"
    spec = importlib.util.spec_from_file_location("_cli_root_conftest", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("required", [True, False])
def test_a5_session_never_fetches_isa_during_allocation(monkeypatch, tmp_path, required):
    conftest = _root_conftest()
    options = {"--platform": "a5", "--require-pto-isa": required}
    config = SimpleNamespace(getoption=options.__getitem__)
    monkeypatch.setenv("TASK_DEVICE", "2,3")
    monkeypatch.setattr("simpler_setup.pto_isa.get_pto_isa_clone_path", lambda: tmp_path / "missing")
    monkeypatch.setattr("simpler_setup.pto_isa._clone", lambda *args, **kwargs: pytest.fail("unexpected clone"))
    if required:
        with pytest.raises(pytest.exit.Exception, match="PTO-ISA required"):
            conftest._prepare_session_pto_isa(config)
    else:
        conftest._prepare_session_pto_isa(config)
    assert not (tmp_path / ".pto-isa.lock").exists()


def _recording_converter(calls, merged=True):
    """Stand in for the converter subprocess, reporting the success it models.

    The return value is the contract `_convert_rank_swimlanes` reads to decide
    whether a merge needs its per-Rank fallback, so a stub that dropped it
    would exercise the fallback in every test.
    """

    def run(**kwargs):
        calls.append(kwargs)
        return merged

    return run


def _write_execution(capture, *, nonce="0f1e2d3c4b5a6978", run_id=17, sequence=4, task_slot=5, group_size=1, level=4):
    """One Device execution, its dispatch identity and its Host prefix."""
    rank = int(capture.parent.name.removeprefix("rank"))
    capture_index = int(capture.name.removeprefix("d"))
    artifact = capture / "recording_0" / f"execution_{sequence}" / "chip_swimlane_records.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps(
            {
                "chip_swimlane_level": level,
                "metadata": {
                    "collection": {
                        "execution_end": {"sequence": sequence},
                        "dispatch": {
                            "status": "identified",
                            "owner_instance_id": nonce,
                            "chip_rank": rank,
                            "run_id": run_id,
                            "endpoint_dispatch_id": capture_index + 1,
                        },
                    }
                },
            }
        )
    )
    (capture / "dispatch_identity.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": run_id,
                "task_slot": task_slot,
                "group_index": rank if group_size > 1 else 0,
                "group_size": group_size,
                "owner_instance_id": nonce,
                "chip_rank": rank,
                "local_capture_index": capture_index,
                "endpoint_dispatch_id": capture_index + 1,
                "pipeline_slot": 0,
                "pipeline_generation": 1,
                "callable_digest": "ab" * 32,
            }
        )
    )
    return artifact


def test_l3_swimlane_postprocess_converts_each_dispatch(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    artifacts = []
    for dispatch, run_id in (("d0", 17), ("d1", 18)):
        capture = tmp_path / "rank0" / dispatch
        capture.mkdir(parents=True)
        artifacts.append(_write_execution(capture, run_id=run_id, sequence=4 + len(artifacts)))

    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert [call["dispatch"] for call in calls] == ["d0", "d1"]


def test_l3_swimlane_postprocess_falls_back_to_the_execution_file(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    capture = tmp_path / "rank0" / "d0"
    capture.mkdir(parents=True)
    artifact = _write_execution(capture)

    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls, merged=False))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert [call["input_path"] for call in calls] == [tmp_path, artifact]


def test_l3_auto_postprocess_publishes_only_when_session_logs_exist(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    capture = tmp_path / "rank0" / "d0"
    _write_execution(capture)
    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls))
    monkeypatch.setattr(scene_test_module, "_bound_host_logs", lambda: [tmp_path / "session" / "host.1.log"])

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert calls[0]["publish_derived_host_logs"] is True
    assert calls[0]["host_logs"] == [tmp_path / "session" / "host.1.log"]


def test_l3_swimlane_postprocess_fallback_keeps_only_the_matching_execution(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    capture = tmp_path / "rank0" / "d0"
    _write_execution(capture, sequence=3, run_id=16)
    selected = _write_execution(capture, sequence=4, run_id=17)
    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls, merged=False))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert [call.get("dispatch") for call in calls] == ["d0", None]
    assert [call["input_path"] for call in calls] == [tmp_path, selected]


def test_single_execution_requires_an_explicit_selection_for_replays(tmp_path) -> None:
    for name in ("recording_1/execution_0", "recording_bad/execution_5", "recording_1/execution_5.tmp"):
        (tmp_path / name).mkdir(parents=True)
    assert not execution_directories(tmp_path)
    with pytest.raises(FileNotFoundError):
        single_execution_directory(tmp_path)
    first = tmp_path / "recording_1/execution_5"
    first.mkdir()
    assert single_execution_directory(tmp_path) == first
    (tmp_path / "recording_1/execution_6").mkdir()
    with pytest.raises(ValueError, match="specify an execution"):
        single_execution_directory(tmp_path)
    assert single_execution_directory(first) == first


def test_local_postprocessing_handles_every_execution_in_numeric_order(tmp_path, monkeypatch) -> None:
    scene = importlib.import_module("simpler_setup.scene_test")
    executions = [
        tmp_path / "recording_2" / "execution_2",
        tmp_path / "recording_2" / "execution_10",
        tmp_path / "recording_10" / "execution_2",
    ]
    for directory in reversed(executions):
        (directory / "scope_stats").mkdir(parents=True)
        (directory / "chip_swimlane_records.json").write_text("{}")
        (directory / "deps.json").write_text("{}")
        (directory / "scope_stats" / "scope_stats.jsonl").write_text("")
    (tmp_path / "recording_11").mkdir()
    (tmp_path / "recording_11" / "host_preparation.json").write_text("{}")

    calls = []
    deps = []
    scopes = []
    monkeypatch.setattr(scene, "_run_swimlane_converter", _recording_converter(calls))
    monkeypatch.setattr(scene, "_run_deps_viewer", lambda input_path, **_kwargs: deps.append(input_path))
    monkeypatch.setattr(scene, "_plot_case_scope_stats", lambda _label, path: scopes.append(path))
    scene.finalize_diagnostic_outputs(
        "case",
        tmp_path,
        chip_swimlane=4,
        dep_gen=True,
        scope_stats=True,
        callable_spec={"incores": [{"name": "only_latest", "func_id": 0}]},
    )

    assert all(call["func_names_path"] is None for call in calls)
    assert not (tmp_path / "name_map_case.json").exists()
    assert [call["input_path"] for call in calls] == [path / "chip_swimlane_records.json" for path in executions]
    assert deps == [path / "deps.json" for path in executions]
    assert scopes == executions


def test_l3_swimlane_postprocess_merges_dispatches_present_on_every_rank(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    for rank in (0, 1):
        for dispatch in ("d0", "d1"):
            _write_execution(tmp_path / f"rank{rank}" / dispatch)

    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert [call["dispatch"] for call in calls] == ["d0", "d1"]
    assert [call["output_path"] for call in calls] == [
        Path(tmp_path) / "l3_swimlane_d0.json",
        Path(tmp_path) / "l3_swimlane_d1.json",
    ]


def test_l3_swimlane_postprocess_merges_below_level_four(tmp_path, monkeypatch, caplog) -> None:
    """Placement comes from the Host log, so no capture level gates the merge.

    A level-3 capture has fewer device streams to draw and a looser join, both of
    which the converter reports; neither is a reason to fall back to one trace
    per Rank, which is what a reader of a collective cannot use.
    """
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    for rank in (0, 1):
        _write_execution(tmp_path / f"rank{rank}" / "d0", level=3)

    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert [call["input_path"] for call in calls] == [tmp_path]
    assert calls[0]["dispatch"] == "d0"


def test_l3_swimlane_postprocess_refuses_asymmetric_local_capture_indexes(tmp_path, monkeypatch, caplog) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    for rank, dispatches in ((0, ("d0", "d1")), (1, ("d0",))):
        for dispatch in dispatches:
            _write_execution(tmp_path / f"rank{rank}" / dispatch)

    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert calls == []
    assert "refusing to pair asymmetric local capture indexes" in caplog.text


def test_l3_swimlane_postprocess_uses_parent_identity_when_rank_d_paths_are_reordered(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    captures = {(0, "d0"): 5, (0, "d1"): 6, (1, "d0"): 6, (1, "d1"): 5}
    for (rank, dispatch), task_slot in captures.items():
        _write_execution(tmp_path / f"rank{rank}" / dispatch, task_slot=task_slot, group_size=2)

    calls = []
    monkeypatch.setattr(scene_test_module, "_run_swimlane_converter", _recording_converter(calls))

    scene_test_module._convert_case_swimlane("case", tmp_path)

    assert [(call["dispatch"], call["dispatch_id"]) for call in calls] == [(None, "17:5"), (None, "17:6")]
    assert [call["output_path"].name for call in calls] == [
        "l3_swimlane_run17_task5.json",
        "l3_swimlane_run17_task6.json",
    ]


def test_rank_local_dep_and_scope_postprocessors_follow_swimlane_output_prefix(tmp_path, monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    captures = [tmp_path / f"rank{rank}" / "d0" / "recording_0" / "execution_5" for rank in (0, 1)]
    for capture in captures:
        (capture / "scope_stats").mkdir(parents=True)
        (capture / "deps.json").write_text("{}")
        (capture / "scope_stats" / "scope_stats.jsonl").write_text("")

    dep_calls = []
    scope_calls = []
    monkeypatch.setattr(
        scene_test_module, "_graph_case_dep_gen", lambda _label, path, **_kwargs: dep_calls.append(path)
    )
    monkeypatch.setattr(scene_test_module, "_plot_case_scope_stats", lambda _label, path: scope_calls.append(path))

    scene_test_module.finalize_diagnostic_outputs("case", tmp_path, dep_gen=True, scope_stats=True)

    assert dep_calls == captures
    assert scope_calls == captures


def test_multi_rounds_disable_every_diagnostic() -> None:
    options = effective_diagnostic_options(
        2,
        chip_swimlane=4,
        core_swimlane=True,
        dump_args=3,
        pmu=5,
        dep_gen=True,
        scope_stats=True,
        swimlane_overhead=True,
    )

    assert options == (0, False, 0, 0, False, False, False)


def test_swimlane_overhead_requires_chip_swimlane() -> None:
    with pytest.raises(ValueError, match="requires --enable-chip-swimlane"):
        effective_diagnostic_options(
            1,
            chip_swimlane=0,
            core_swimlane=False,
            dump_args=0,
            pmu=0,
            dep_gen=False,
            scope_stats=False,
            swimlane_overhead=True,
        )


def test_pytest_front_end_reports_a_usage_error_not_a_test_failure() -> None:
    conftest = _root_conftest()
    options = {"--enable-swimlane-overhead": True, "--enable-chip-swimlane": 0}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))

    with pytest.raises(pytest.UsageError, match="requires --enable-chip-swimlane"):
        conftest._validate_diagnostic_flags(config)


def test_dep_gen_extension_hook_uses_the_shared_multi_round_gate() -> None:
    options = {"--rounds": 2, "--enable-dep-gen": True}
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)))

    assert not SceneTestCase._effective_enable_dep_gen(request)


def test_thin_pytest_wrapper_forwards_the_shared_cli_contract() -> None:
    options = {
        "--rounds": 7,
        "--enable-core-swimlane": True,
        "--core-swimlane-ring-size-mib": 96,
        "--skip-golden": True,
        "--enable-chip-swimlane": 3,
        "--dump-args": 2,
        "--enable-pmu": 4,
        "--enable-dep-gen": True,
        "--enable-scope-stats": True,
        "--enable-swimlane-overhead": True,
    }
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)))

    assert standalone_pytest_options(request) == {
        "rounds": 7,
        "skip_golden": True,
        "enable_chip_swimlane": 3,
        "enable_core_swimlane": True,
        "core_swimlane_ring_size_mib": 96,
        "dump_args": 2,
        "enable_pmu": 4,
        "enable_dep_gen": True,
        "enable_scope_stats": True,
        "enable_swimlane_overhead": True,
    }


@pytest.mark.parametrize(("rounds", "expected"), [(1, 3), (2, 0)])
def test_chip_swimlane_extension_hook_uses_the_shared_multi_round_gate(rounds, expected) -> None:
    options = {"--rounds": rounds, "--enable-chip-swimlane": 3}
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)))

    assert SceneTestCase._effective_enable_chip_swimlane(request) == expected


def test_swimlane_overhead_allocates_a_diagnostic_output_prefix(monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    output_prefix = scene_test_module.Path("diagnostic-output")
    captured = {}

    class FakeScene:
        def _run_and_validate(self, *_args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(scene_test_module, "build_output_prefix", lambda _case_label: output_prefix)

    run_class_cases(
        object(),
        FakeScene(),
        [{"name": "overhead"}],
        callable_obj=object(),
        sub_handles={},
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_core_swimlane=False,
        enable_dump_args=0,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        enable_swimlane_overhead=True,
    )

    assert captured["output_prefix"] == str(output_prefix)


@pytest.mark.parametrize(
    ("runtime", "class_name"),
    [("tensormap_and_ringbuffer", "TestPreparedCallable"), ("host_build_graph", "TestPreparedCallableHbgA5")],
)
def test_a5_prepared_callable_passes_core_swimlane_to_each_run(tmp_path, monkeypatch, runtime, class_name) -> None:
    prepared = importlib.import_module(f"tests.st.a5.{runtime}.prepared_callable.test_prepared_callable")
    scene = getattr(prepared, class_name)()
    chip = Mock()
    monkeypatch.setattr(prepared, "_compare_outputs", lambda *_: None)
    scene._run_and_validate(
        SimpleNamespace(_chip_worker=chip),
        object(),
        scene.CASES[0],
        enable_core_swimlane=True,
        core_swimlane_ring_size_mib=96,
        output_prefix=str(tmp_path),
    )

    configs = [call.kwargs["config"] for call in chip.run.call_args_list]
    assert [(cfg.enable_core_swimlane, cfg.core_swimlane_ring_size_mib, cfg.output_prefix) for cfg in configs] == [
        (True, 96, str(tmp_path))
    ] * 3


def test_run_class_cases_reports_the_failing_case_name() -> None:
    class FailingScene:
        def _run_and_validate(self, *_args, **_kwargs):
            raise ValueError("device run failed")

    case = {"name": "large_bf16", "params": {"batch": 64, "dtype": "bfloat16"}}

    # The scene's own exception type reaches the caller: a negative scene test
    # asserts on it, so a fixed-type wrapper would make such a test unable to pass.
    with pytest.raises(
        ValueError,
        match=r"SceneTest case failed: FailingScene::large_bf16: device run failed$",
    ) as failure:
        run_class_cases(
            object(),
            FailingScene(),
            [case],
            callable_obj=object(),
            sub_handles={},
            rounds=1,
            skip_golden=False,
            enable_chip_swimlane=0,
            enable_dump_args=0,
            enable_pmu=0,
            enable_dep_gen=False,
            enable_scope_stats=False,
        )

    # Annotated in place, so there is no wrapper to unwrap and the traceback still
    # points at the scene that raised.
    assert failure.value.__cause__ is None
    assert failure.value.args[0] == "SceneTest case failed: FailingScene::large_bf16: device run failed"


def test_run_class_cases_names_the_case_without_args() -> None:
    """An exception carrying no message still gets the case name, not `'…: '`."""

    class FailingScene:
        def _run_and_validate(self, *_args, **_kwargs):
            raise ValueError

    with pytest.raises(ValueError) as failure:
        run_class_cases(
            object(),
            FailingScene(),
            [{"name": "empty_args"}],
            callable_obj=object(),
            sub_handles={},
            rounds=1,
            skip_golden=False,
            enable_chip_swimlane=0,
            enable_dump_args=0,
            enable_pmu=0,
            enable_dep_gen=False,
            enable_scope_stats=False,
        )

    assert str(failure.value) == "SceneTest case failed: FailingScene::empty_args"


def test_run_class_cases_keeps_device_error_visible_to_poison_classifier() -> None:
    conftest = _root_conftest()

    class FailingScene:
        def _run_and_validate(self, *_args, **_kwargs):
            raise RuntimeError("prepare_native_run failed with code 507018")

    with pytest.raises(RuntimeError) as failure:
        run_class_cases(
            object(),
            FailingScene(),
            [{"name": "device_error"}],
            callable_obj=object(),
            sub_handles={},
            rounds=1,
            skip_golden=False,
            enable_chip_swimlane=0,
            enable_dump_args=0,
            enable_pmu=0,
            enable_dep_gen=False,
            enable_scope_stats=False,
        )

    excinfo = SimpleNamespace(type=type(failure.value), value=failure.value)
    assert conftest._requires_l2_worker_retirement(excinfo)


def test_standalone_dispatch_forwards_every_diagnostic_flag(monkeypatch) -> None:
    scene_class = type("StandaloneDiagnosticScene", (), {"_st_level": 2, "_st_runtime": "tensormap_and_ringbuffer"})
    args = SimpleNamespace(
        platform="a2a3sim",
        manual="exclude",
        log_level="timing",
        sanitizer="none",
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=4,
        enable_core_swimlane=True,
        core_swimlane_ring_size_mib=96,
        dump_args=3,
        enable_pmu=5,
        enable_dep_gen=True,
        enable_scope_stats=True,
        enable_swimlane_overhead=True,
        device_ids=[0, 1],
        max_parallel=1,
        exitfirst=False,
        case=None,
    )
    commands = []

    def fake_run_jobs(jobs, *_args, **_kwargs):
        commands.extend(job.build_cmd([0]) for job in jobs)
        return [SimpleNamespace(returncode=0) for _ in jobs]

    monkeypatch.setattr(parallel_scheduler, "run_jobs", fake_run_jobs)

    assert _dispatch_test_phases_standalone(__name__, {scene_class: [{}]}, args)
    assert len(commands) == 1
    command = commands[0]
    assert command[command.index("--enable-chip-swimlane") + 1] == "4"
    assert "--enable-core-swimlane" in command
    assert command[command.index("--core-swimlane-ring-size-mib") + 1] == "96"
    assert command[command.index("--dump-args") + 1] == "3"
    assert command[command.index("--enable-pmu") + 1] == "5"
    assert "--enable-dep-gen" in command
    assert "--enable-scope-stats" in command
    assert "--enable-swimlane-overhead" in command
    assert "--resource-child" in command
    assert command[0] == sys.executable


@pytest.mark.parametrize("fabric, backend", [(False, "mailbox"), (True, "direct_mpi")])
def test_standalone_dispatch_reports_verified_transport(monkeypatch, capsys, fabric, backend):
    from contextlib import redirect_stdout  # noqa: PLC0415
    from io import StringIO  # noqa: PLC0415

    module = importlib.import_module("simpler_setup.scene_test")

    class Scene:
        _st_level = 3
        _st_runtime = "tensormap_and_ringbuffer"
        _st_mpi_platforms = ("a3",)
        CASES = [{"name": "peer_fetch", "platforms": ["a2a3"], "config": {"device_count": 2}}]
        CALLABLE = {}

        def build_callable(self, platform):
            return {}

    def dispatch(jobs, devices, *, on_job_done, **kwargs):
        (job,) = jobs
        output = StringIO()
        with monkeypatch.context() as child, redirect_stdout(output), pytest.raises(SystemExit) as status:
            child.setattr(sys, "argv", job.build_cmd(devices)[1:])
            SceneTestCase.run_module(__name__)
        returncode = status.value.code
        assert isinstance(returncode, int)
        result = parallel_scheduler.JobResult(job.label, returncode, devices, output.getvalue())
        on_job_done(result)
        return [result]

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "argv", ["test_scene.py", "-p", "a2a3", "-d", "4-5"])
    monkeypatch.setattr(module, "ensure_pto_isa_root", Mock())
    monkeypatch.setattr(module, "_discover_module_test_classes", lambda _: [Scene])
    monkeypatch.setattr(module, "run_class_cases", Mock())
    monkeypatch.setattr("simpler_setup.a3_fabric.supports_a3_fabric", lambda _: fabric)
    monkeypatch.setattr(
        "simpler.worker.Worker", Mock(return_value=Mock(_mpi_direct_worker_ids=[0, 1] if fabric else []))
    )
    monkeypatch.setattr(parallel_scheduler, "run_jobs", dispatch)
    with pytest.raises(SystemExit) as status:
        SceneTestCase.run_module(__name__)
    assert status.value.code == 0
    assert any(
        "Scene::peer_fetch" in line and "[4, 5]" in line and f"l2_transport={backend}" in line
        for line in capsys.readouterr().out.splitlines()
    )


def test_standalone_l3_child_preserves_selected_cases(monkeypatch) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")

    class Scene:
        _st_level = 3
        _st_runtime = "host_build_graph"
        CASES = [{"name": name, "platforms": ["a5"], "manual": True} for name in ("first", "other", "last")]

    commands = []

    def capture(jobs, *_args, **_kwargs):
        commands.extend(job.build_cmd([0, 1]) for job in jobs)
        return [SimpleNamespace(returncode=0) for _ in jobs]

    monkeypatch.setattr(scene_test_module, "ensure_pto_isa_root", lambda **_kwargs: None)
    monkeypatch.setattr(scene_test_module, "_discover_module_test_classes", lambda _module: [Scene])
    monkeypatch.setattr(parallel_scheduler, "run_jobs", capture)
    argv = ["test_scene.py", "-p", "a5", "-d", "0-1", "--manual", "only", "--case", "first", "--case", "Scene::last"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as result:
        SceneTestCase.run_module(__name__)
    assert result.value.code == 0
    (command,) = commands
    assert [command[i + 1] for i, arg in enumerate(command) if arg == "--case"] == ["Scene::first", "Scene::last"]


@pytest.mark.parametrize("child", [False, True])
def test_standalone_runtime_and_level_filter_without_marking_a_child(monkeypatch, child) -> None:
    scene_test_module = importlib.import_module("simpler_setup.scene_test")
    scene_class = type("FilteredScene", (), {"_st_level": 2, "_st_runtime": "host_build_graph"})
    dispatched = []

    monkeypatch.setattr(scene_test_module, "ensure_pto_isa_root", lambda **_kwargs: None)
    monkeypatch.setattr(scene_test_module, "_discover_module_test_classes", lambda _module: [scene_class])
    monkeypatch.setattr(
        scene_test_module,
        "_select_cases",
        lambda _classes, _platform, _selectors, _manual: [(scene_class, {"name": "selected"})],
    )
    monkeypatch.setattr(
        scene_test_module,
        "_dispatch_test_phases_standalone",
        lambda *_args: dispatched.append(True) or True,
    )
    monkeypatch.setattr(scene_test_module, "_standalone_worker_groups", lambda _selected, _platform: {})
    argv = ["test_scene.py", "-p", "a2a3sim", "-d", "0-1", "--runtime", "host_build_graph", "--level", "2"]
    if child:
        argv.append("--resource-child")
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as result:
        SceneTestCase.run_module(__name__)

    assert result.value.code == 0
    assert dispatched == ([] if child else [True])
