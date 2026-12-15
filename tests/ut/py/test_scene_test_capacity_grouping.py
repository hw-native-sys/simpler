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

    assert _standalone_worker_groups(selected) == {("host_build_graph", 3, False, None): [first, second]}


def test_runtime_and_level_still_separate_groups():
    hbg = _cls("Hbg", runtime="host_build_graph")
    tmr = _cls("Tmr", runtime="tensormap_and_ringbuffer")
    level_two = _cls("LevelTwo", level=2)
    selected = {hbg: [_case("a")], tmr: [_case("b")], level_two: [_case("c")]}

    assert _standalone_worker_groups(selected) == {
        ("host_build_graph", 3, False, None): [hbg],
        ("tensormap_and_ringbuffer", 3, False, None): [tmr],
        ("host_build_graph", 2, False, None): [level_two],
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
        ("host_build_graph", 3, True, None): [retaining],
        ("host_build_graph", 3, False, None): [plain],
    }


def test_a_class_that_never_declared_retention_groups_as_not_retaining():
    # Every class the decorator built carries the attribute; one assembled by hand does not, and
    # the absent case is the conservative one.
    bare = type("Bare", (), {})
    bare._st_runtime = "host_build_graph"
    bare._st_level = 3

    assert _standalone_worker_groups({bare: [_case("a")]}) == {("host_build_graph", 3, False, None): [bare]}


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
    cls.CASES = [_case("a")]
    captured = []

    class FakeWorker:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        def init(self):
            pass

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
        fixture = module.st_worker.__wrapped__(
            SimpleNamespace(node=SimpleNamespace(cls=cls)), "a2a3", pool, module._L2WorkerPool(), set()
        )
        next(fixture)
        with pytest.raises(StopIteration):
            next(fixture)
    controls = {"pipeline_depth", "launch_depth", "pending_run_depth", "workspace_budget_bytes"}
    assert len(captured) == 1
    assert controls.isdisjoint(captured[0])


def test_each_automatic_class_owns_its_cold_start():
    first, second = _cls("First"), _cls("Second")
    first._st_automatic_admission = second._st_automatic_admission = True
    selected = {first: [_case("one")], second: [_case("two")]}
    assert list(_standalone_worker_groups(selected).values()) == [[first], [second]]
    with pytest.raises(SystemExit, match="requires a fresh Worker"):
        _create_standalone_worker([first, second], 3, None, selected)
