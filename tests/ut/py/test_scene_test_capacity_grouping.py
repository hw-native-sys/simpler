#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker sharing, cold starts and admission policy in the scene-test factories."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from simpler_setup.scene_test import (
    _create_standalone_worker,
    _selected_by_capacity,
    _standalone_worker_groups,
    scene_test,
)


def _case(name, **config):
    return {"name": name, "platforms": ["a2a3"], "config": config}


def _cls(name, runtime="host_build_graph", level=3, collect_across_runs=False):
    made = type(name, (), {})
    made._st_runtime = runtime
    made._st_level = level
    made._st_collect_across_runs = collect_across_runs
    return made


def test_shared_classes_use_one_worker():
    first = _cls("First")
    second = _cls("Second")
    selected = {first: [_case("a")], second: [_case("b")]}

    assert _standalone_worker_groups(selected) == {("host_build_graph", 3, False, None, "mailbox"): [first, second]}


def test_mpi_scenes_share_only_with_the_same_transport_on_selected_platform(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    mpi = _cls("MPI")
    mpi._st_mpi_platforms = ("a2a3sim",)
    legacy = _cls("Legacy")
    selected = {mpi: [_case("a")], legacy: [_case("b")]}
    assert list(_standalone_worker_groups(selected, "a2a3sim").values()) == [[mpi], [legacy]]
    assert list(_standalone_worker_groups(selected, "a2a3").values()) == [[mpi, legacy]]
    monkeypatch.setattr("sys.platform", "darwin")
    assert list(_standalone_worker_groups(selected, "a2a3sim").values()) == [[mpi, legacy]]


def test_a3_fabric_route_is_resolved_only_after_device_allocation(monkeypatch):
    from simpler_setup.scene_test import _resolve_scene_transport, _scene_l2_transport  # noqa: PLC0415

    monkeypatch.setattr("sys.platform", "linux")
    scene = scene_test(level=3, runtime="tensormap_and_ringbuffer", mpi_platforms=("a3", "a2a3sim"))(_cls("Domain"))
    ordinary = _cls("Ordinary")
    ordinary._st_mpi_platforms = ("a2a3",)
    selected = {scene: [_case("domain")], ordinary: [_case("ordinary")]}
    assert list(_standalone_worker_groups(selected, "a2a3").values()) == [[scene], [ordinary]]
    policy = _scene_l2_transport(scene, "a2a3")
    monkeypatch.setattr("simpler_setup.a3_fabric.supports_a3_fabric", lambda device: device in (4, 6))
    assert _resolve_scene_transport(policy, [4, 6]) is None
    assert _resolve_scene_transport(policy, [5, 7]) == "mailbox"
    assert _resolve_scene_transport(policy, [4, 7]) == "mailbox"
    assert _resolve_scene_transport("mailbox", []) == "mailbox"
    assert _scene_l2_transport(scene, "a2a3sim") is None
    assert _scene_l2_transport(scene, "a5") == "mailbox"
    monkeypatch.setattr("sys.platform", "darwin")
    assert _scene_l2_transport(scene, "a2a3") == "mailbox"


def test_registered_requirement_uses_its_own_probe(monkeypatch):
    from simpler_setup import hardware  # noqa: PLC0415

    requirement = hardware.Requirement("a5", "test-only link", lambda devices: (["absent"] * len(devices), False))
    monkeypatch.setitem(hardware.REQUIREMENTS, "test_link", requirement)
    assert hardware.unsupported_reason("test_link", "a5", [4, 7]) == "test-only link"


def test_fabric_cli_uses_mailbox_on_a2_unless_mpi_is_required(monkeypatch):
    from unittest.mock import Mock  # noqa: PLC0415

    from examples.workers.l3.allreduce import main  # noqa: PLC0415
    from simpler_setup import a3_fabric  # noqa: PLC0415

    probe = Mock(return_value=False)
    monkeypatch.setattr(a3_fabric, "supports_a3_fabric", probe)
    monkeypatch.setattr(main, "run", Mock(return_value=0))
    args = ["allreduce", "--device", "4-5", "--platform", "a2a3"]
    monkeypatch.setattr("sys.argv", args)
    assert main.main() == 0
    main.run.assert_called_once_with([4, 5], platform="a2a3", l2_transport="mailbox")
    monkeypatch.setattr("sys.argv", [*args, "--l2-transport", "mpi"])
    with pytest.raises(RuntimeError, match="A3 Fabric"):
        main.main()
    main.run.assert_called_once()
    probe.reset_mock()
    monkeypatch.setattr("sys.argv", [*args, "--l2-transport", "mailbox"])
    assert main.main() == 0
    probe.assert_not_called()


@pytest.mark.parametrize(
    "placement, endpoints, backend",
    [
        ({}, [], "mailbox"),
        ({"device_ips": [None, None]}, [0, 1], "direct_mpi"),
        ({"device_ips": [None, None]}, [0], None),
        ({"device_ips": [None, None]}, [], None),
    ],
)
def test_allreduce_checks_a5_placement_before_reporting_transport(monkeypatch, capsys, placement, endpoints, backend):
    from unittest.mock import Mock  # noqa: PLC0415

    from examples.workers.l3.allreduce import main  # noqa: PLC0415

    class Verified(Exception):
        pass

    def initialize(worker):
        worker._mpi_direct_worker_ids = endpoints

    monkeypatch.setattr(main, "build_chip_callable", Mock())
    monkeypatch.setattr(main.Worker, "register", Mock())
    monkeypatch.setattr(main.Worker, "init", initialize)
    monkeypatch.setattr(main.Worker, "run", Mock(side_effect=Verified))
    with pytest.raises(Verified if backend else RuntimeError, match=None if backend else "Direct MPI"):
        main.run([0, 1], platform="a5sim", **placement)
    output = capsys.readouterr().out
    if backend:
        assert f"l2_transport={backend}" in output
    else:
        assert "l2_transport=" not in output


def test_standalone_rejects_partial_mpi_route_and_closes_worker(monkeypatch):
    from unittest.mock import Mock  # noqa: PLC0415

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("simpler_setup.a3_fabric.supports_a3_fabric", lambda _: True)
    worker = Mock(_mpi_direct_worker_ids=[0])
    monkeypatch.setattr("simpler.worker.Worker", Mock(return_value=worker))
    cls = _cls("Domain")
    cls._st_mpi_platforms = ("a3",)
    cls.CALLABLE = {}
    args = SimpleNamespace(platform="a2a3", device_ids=[2, 7])
    with pytest.raises(RuntimeError, match="Direct MPI"):
        _create_standalone_worker([cls], 3, args, {cls: [_case("domain", device_count=2)]})
    worker.close.assert_called_once_with()


def test_runtime_and_level_still_separate_groups():
    hbg = _cls("Hbg", runtime="host_build_graph")
    tmr = _cls("Tmr", runtime="tensormap_and_ringbuffer")
    level_two = _cls("LevelTwo", level=2)
    selected = {hbg: [_case("a")], tmr: [_case("b")], level_two: [_case("c")]}

    assert _standalone_worker_groups(selected) == {
        ("host_build_graph", 3, False, None, "mailbox"): [hbg],
        ("tensormap_and_ringbuffer", 3, False, None, "mailbox"): [tmr],
        ("host_build_graph", 2, False, None, "mailbox"): [level_two],
    }


def test_classes_disagreeing_on_cross_run_retention_do_not_share_a_worker():
    """Otherwise identical classes, one retaining diagnostics across runs and one not.

    Everything else about them matches, so runtime and level alone put them in one
    group — and the setting decides whether a returned `run()` has already written the class's
    diagnostic artifact. Neither answer is safe for the class that chose the other.
    """
    retaining = _cls("TestDepGenAcrossRuns", collect_across_runs=True)
    plain = _cls("TestDepGenSingleRun")
    selected = {retaining: [_case("across")], plain: [_case("single")]}

    assert _standalone_worker_groups(selected) == {
        ("host_build_graph", 3, True, None, "mailbox"): [retaining],
        ("host_build_graph", 3, False, None, "mailbox"): [plain],
    }


def test_a_class_that_never_declared_retention_groups_as_not_retaining():
    # Every class the decorator built carries the attribute; one assembled by hand does not, and
    # the absent case is the conservative one.
    bare = type("Bare", (), {})
    bare._st_runtime = "host_build_graph"
    bare._st_level = 3

    assert _standalone_worker_groups({bare: [_case("a")]}) == {("host_build_graph", 3, False, None, "mailbox"): [bare]}


def test_building_a_worker_for_a_retention_mixed_group_is_refused_the_same_way():
    retaining = _cls("Retaining", collect_across_runs=True)
    plain = _cls("Plain")
    selected = {retaining: [_case("a")], plain: [_case("b")]}

    with pytest.raises(SystemExit, match="one Worker cannot serve both cross-run retention settings"):
        _create_standalone_worker([retaining, plain], 3, None, selected)


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("control", ["pipeline_depth", "launch_depth", "pending_run_depth"])
@pytest.mark.parametrize("value", [None, 0, 1])
def test_scene_rejects_depth_controls_before_worker_startup(automatic, control, value):
    cls = _cls("BadCase")
    cls.CASES = [_case("valid"), _case("invalid", **{control: value})]
    with pytest.raises(ValueError, match=f"BadCase.*invalid.*must omit {control}"):
        scene_test(level=3, runtime="host_build_graph", automatic_admission=automatic)(cls)


def test_cold_start_does_not_enable_a_scene_workspace_budget():
    cls = _cls("Automatic")
    cls.CASES = [_case("invalid", workspace_budget_bytes=1024)]
    with pytest.raises(ValueError, match="unknown keys.*workspace_budget_bytes"):
        scene_test(level=3, runtime="host_build_graph", automatic_admission=True)(cls)


def test_automatic_metadata_requires_a_root_capable_level():
    cls = _cls("LevelTwo", level=2)
    cls.CASES = [_case("a")]
    with pytest.raises(ValueError, match="requires level 3"):
        scene_test(level=2, runtime="host_build_graph", automatic_admission=True)(cls)


def test_cold_start_and_ordinary_classes_never_share_a_standalone_worker():
    automatic = _cls("Automatic")
    automatic._st_automatic_admission = True
    ordinary = _cls("Ordinary")
    selected = {automatic: [_case("a")], ordinary: [_case("b")]}
    assert list(_standalone_worker_groups(selected).values()) == [[automatic], [ordinary]]
    with pytest.raises(SystemExit, match="requires a fresh Worker"):
        _create_standalone_worker([automatic, ordinary], 3, None, selected)


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("factory", ["pytest", "standalone"])
def test_both_worker_factories_leave_admission_to_the_runtime(monkeypatch, automatic, factory):
    import simpler.worker as worker_mod  # noqa: PLC0415

    cls = _cls("FactoryScene")
    cls._st_automatic_admission = automatic
    cls.CALLABLE = {}
    cls.CASES = [_case("a", runtime_env={"ring_task_window": 32768, "ring_heap": 8 << 20})]
    captured = []
    initialized = []

    class FakeWorker:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        def init(self, *, runtime_env):
            initialized.append(runtime_env)

        def close(self):
            pass

    monkeypatch.setattr(worker_mod, "Worker", FakeWorker)
    if factory == "standalone":
        _create_standalone_worker(
            [cls], 3, SimpleNamespace(platform="a2a3", device=0, device_ids=[0]), {cls: cls.CASES}
        )
    else:
        path = Path(__file__).resolve().parents[3] / "conftest.py"
        spec = importlib.util.spec_from_file_location("_automatic_scene_conftest", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pool = SimpleNamespace(allocate=lambda count: [0], release=lambda ids: None)
        request = SimpleNamespace(node=SimpleNamespace(cls=cls, get_closest_marker=lambda name: None))
        check = module._check_allocated_capability.__wrapped__(request, "a2a3")
        fixture = module.st_worker.__wrapped__(request, "a2a3", pool, module._L2WorkerPool(), set(), check)
        next(fixture)
        with pytest.raises(StopIteration):
            next(fixture)
    controls = {"pipeline_depth", "launch_depth", "pending_run_depth", "workspace_budget_bytes"}
    assert len(captured) == 1
    assert captured[0]["l2_transport"] == "mailbox"
    assert controls.isdisjoint(captured[0])
    assert len(initialized) == 1
    assert initialized[0].ring_task_window == [32768, 0, 0, 0]
    assert initialized[0].ring_heap == [8 << 20, 0, 0, 0]


def test_each_automatic_class_owns_its_cold_start():
    first, second = _cls("First"), _cls("Second")
    first._st_automatic_admission = second._st_automatic_admission = True
    selected = {first: [_case("one")], second: [_case("two")]}
    assert list(_standalone_worker_groups(selected).values()) == [[first], [second]]
    with pytest.raises(SystemExit, match="requires a fresh Worker"):
        _create_standalone_worker([first, second], 3, None, selected)


def test_standalone_groups_different_capacities_inside_one_class():
    tmr = _cls("Tmr", runtime="tensormap_and_ringbuffer")
    scalar = _case("scalar", runtime_env={"ring_task_window": 64})
    broadcast = _case("broadcast", runtime_env={"ring_task_window": [64] * 4, "ring_heap": 0})
    nested = _case("nested", runtime_env={"ring_task_window": [64, 64, 64, 16]})
    selected = {tmr: [scalar, nested, broadcast]}
    assert list(_selected_by_capacity(selected, "a2a3")) == [{tmr: [scalar, broadcast]}, {tmr: [nested]}]
    with pytest.raises(ValueError, match="one runtime capacity"):
        _create_standalone_worker([tmr], 3, SimpleNamespace(platform="a2a3"), selected)


def test_cmo_request_separates_workers_from_default_sdma():
    hbg = _cls("Hbg")
    default = _case("default")
    off = _case("off", runtime_env={"sdma_cmo": False})
    cmo = _case("cmo", runtime_env={"sdma_cmo": True})
    groups = list(_selected_by_capacity({hbg: [default, cmo, off]}, "a5"))
    assert groups == [{hbg: [default, off]}, {hbg: [cmo]}]


def test_hbg_grouping_only_considers_consumed_capacities():
    hbg = _cls("Hbg")
    first = _case("scalar", runtime_env={"ring_task_window": 128, "ring_heap": 1024})
    second = _case(
        "tail", runtime_env={"ring_task_window": [128, 0, 0, 0], "ring_heap": [1024, 2048, 0, 0], "ring_dep_pool": 4}
    )
    third = _case("heap", runtime_env={"ring_task_window": 128, "ring_heap": 2048})
    selected = {hbg: [first, second, third]}
    assert list(_selected_by_capacity(selected, "a5")) == [{hbg: [first, second]}, {hbg: [third]}]
    assert list(_selected_by_capacity(selected, "wsesim")) == [selected]


@pytest.mark.parametrize(
    ("platform", "invalid"),
    [
        ("a2a3", {"ring_task_window": [128, 3, 0, 0]}),
        ("a5", {"ring_dep_pool": 1}),
        ("wsesim", {"ring_heap": 1023}),
    ],
)
def test_hbg_grouping_validates_capacity_before_omitting_unused_rings(platform, invalid):
    hbg = _cls("Hbg")
    with pytest.raises(ValueError, match=next(iter(invalid))):
        _selected_by_capacity({hbg: [_case("invalid", runtime_env=invalid)]}, platform)
