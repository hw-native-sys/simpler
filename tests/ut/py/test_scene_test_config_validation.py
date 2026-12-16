#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validation contracts for framework-owned scene-test configuration."""

import pytest

from simpler_setup import SceneTestCase, scene_test


def _decorate(cases):
    class ConfigScene:
        CASES = cases

    return scene_test(level=2, runtime="host_build_graph")(ConfigScene)


def test_scene_test_accepts_all_config_keys_and_custom_case_keys() -> None:
    decorated = _decorate(
        [
            {
                "name": "valid",
                "platforms": ["a2a3sim"],
                "config": {
                    "runtime_env": {
                        "ring_task_window": 64,
                        "ring_heap": 1024,
                        "ring_dep_pool": 32,
                    },
                    "device_count": 2,
                    "num_sub_workers": 1,
                    "calendar_pgo_mode": "default",
                    "outer_calendar_hash": 0,
                },
                "required_sched_phases": ("release",),
            },
            {"name": "no_config", "platforms": ["a2a3sim"]},
        ]
    )

    assert decorated.CASES[0]["required_sched_phases"] == ("release",)


def test_scene_calendar_config_passes_explicit_values_and_isolates_named_cases():
    scene = SceneTestCase()
    configured = scene._build_config({"calendar_pgo_mode": "graph_only", "outer_calendar_hash": 0}, case_name="named")
    assert configured.calendar_pgo_mode == 1
    assert configured.outer_calendar_hash == 0
    assert scene._build_config({}, case_name="").outer_calendar_hash == 0
    bucket = scene._build_config({}, case_name="first").outer_calendar_hash
    assert bucket == scene._build_config({}, case_name="first").outer_calendar_hash
    assert bucket != scene._build_config({}, case_name="second").outer_calendar_hash


@pytest.mark.parametrize(("key", "value"), [("block_dim", 24), ("aicpu_thread_num", 0)])
def test_scene_test_rejects_unknown_config_key(key, value) -> None:
    with pytest.raises(ValueError, match=rf"ConfigScene\.CASES\[0\].*{key}.*allowed keys"):
        _decorate([{"name": "bad", "config": {key: value}}])


def test_scene_test_rejects_unknown_runtime_env_key() -> None:
    with pytest.raises(ValueError, match=r"ConfigScene\.CASES\[0\].*runtime_env.*ring_heep.*allowed keys"):
        _decorate([{"name": "bad", "config": {"runtime_env": {"ring_heep": 1024}}}])


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (None, "config must be a mapping"),
        ({"runtime_env": None}, "config.runtime_env must be a mapping"),
    ],
)
def test_scene_test_rejects_non_mapping_config_layers(config, match) -> None:
    with pytest.raises(TypeError, match=match):
        _decorate([{"name": "bad", "config": config}])
