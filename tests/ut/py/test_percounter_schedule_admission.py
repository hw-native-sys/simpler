# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A schedule supplies role IDs, while source, IR and rank checks still govern admission."""

import json

import pytest

from tools.benchmarks.percounter_admission import analyze, kernel_catalog, main, ordinary_submissions, schedule_shapes


def test_table_and_direct_submit_require_the_same_evidence(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"incores": [{"func_id": 7, "name": "vec", "core_type": "aiv"}]}))
    catalog = kernel_catalog(config)
    schedule = tmp_path / "calls.csv"
    schedule.write_text("kind,aic,aiv,blocks,sync_start,early_dispatch\nV,-1,7,2,0,0\n")
    task = {"task_id": 0, "block_num": 2, "kernel_ids": [-1, 7, -1], "early_dispatch": False, "args": []}
    graphs = [{"tasks": [task], "edges": [], "tensors": []}]
    shapes = schedule_shapes(schedule, graphs, catalog)
    direct = ordinary_submissions("CoreTaskArgs args; rt_submit_aiv_task(7, args);")
    source = "CoreTaskArgs args; MixedKernels k; k.aiv0_kernel_id = row.vector; rt_submit_task(k, args);"
    parsed = ordinary_submissions(source, table_shapes=shapes)
    assert parsed == direct
    ir = {"ptoas/vec.pto": "func.func @vec(%n: i32) {\nreturn\n}"}
    wrappers = {
        ("aiv", "vec"): "void kernel_entry(__gm__ int64_t* args) {\nint32_t n = get_block_idx(args);\nvec(n);\n}"
    }
    assert analyze(graphs, catalog, parsed, ir, wrappers)[0][0]["reason"] is None
    assert analyze(graphs, catalog, parsed, {}, wrappers)[0][0]["reason"] == "missing-implementation-ir"
    unsafe = source.replace("rt_submit_task", "args.launch_spec.set_phase_anchor(true); rt_submit_task")
    sites = ordinary_submissions(unsafe, table_shapes=shapes)
    assert analyze(graphs, catalog, sites, ir, wrappers)[0][0]["reason"] == "nonplain-or-unknown-submit"
    with pytest.raises(ValueError, match="single generic"):
        ordinary_submissions(source + "rt_submit_task(k, args);", table_shapes=shapes)


@pytest.mark.parametrize(
    "change",
    [
        {"kernel_ids": [1, 2, -1]},
        {"block_num": 1},
        {"early_dispatch": True},
        {"sync_start": False},
    ],
)
def test_schedule_must_match_each_rank(tmp_path, change):
    path = tmp_path / "schedule.csv"
    path.write_text("kind,aic,aiv,blocks,sync_start,early_dispatch\nMIX,1,2,3,1,0\n")
    catalog = {1: ("cube", "aic"), 2: ("vec", "aiv")}
    task = {"task_id": 8, "block_num": 3, "kernel_ids": [1, 2, 2], "early_dispatch": False, "sync_start": True}
    graphs = [{"tasks": [task]}, {"tasks": [dict(task, **change)]}]
    with pytest.raises(ValueError, match="rank 1 task 8"):
        schedule_shapes(path, graphs, catalog)
    with pytest.raises(ValueError, match="wrong role"):
        schedule_shapes(path, graphs, {1: ("cube", "aiv"), 2: ("vec", "aiv")})


def test_table_cli_without_ir_writes_a_fixed_contract(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"incores": [{"func_id": 3, "name": "cube", "core_type": "aic"}]}))
    schedule = tmp_path / "calls.csv"
    schedule.write_text("kind,aic,aiv,blocks,sync_start,early_dispatch\nC,3,-1,2,0,0\n")
    source = tmp_path / "orch.cpp"
    source.write_text("CoreTaskArgs args; MixedKernels k; k.aic_kernel_id = row.cube; rt_submit_task(k, args);")
    capture = tmp_path / "deps.json"
    task = {"task_id": 0, "block_num": 2, "kernel_ids": [3, -1, -1], "early_dispatch": False, "args": []}
    capture.write_text(json.dumps({"tasks": [task], "edges": [], "tensors": []}))
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "admission",
            "--config",
            str(config),
            "--schedule",
            str(schedule),
            "--orchestration",
            str(source),
            "--graphs",
            str(capture),
            "--fingerprint",
            "ab",
            "--wrappers",
            str(tmp_path),
            "--out",
            str(out),
        ],
    )
    main()
    assert json.loads((out / "decisions.json").read_text())[0][0]["reason"] == "missing-implementation-ir"
    assert (out / "contract.txt").read_text().splitlines()[1].split()[1] == "0"
