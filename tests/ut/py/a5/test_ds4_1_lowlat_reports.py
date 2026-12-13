# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU coverage for the two-card low-latency replay and its offline reports."""

import json
from types import SimpleNamespace

import pytest

from tests.st.a5.host_build_graph.deepseek_v41_full_model import main as full_model
from tests.st.a5.host_build_graph.ds4_1_lowlat_2card import measure
from tests.st.a5.host_build_graph.ds4_1_lowlat_2card import test_ds4_1_lowlat_2card as lowlat


@pytest.mark.parametrize("rounds, level, deps", [(1, 2, True), (2, 0, False)])
def test_replay_diagnostics_follow_round_count(rounds, level, deps):
    flags = {"--rounds": rounds, "--enable-chip-swimlane": 2, "--enable-dep-gen": True}
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name, default: flags.get(name, default)))
    options = lowlat.replay_options(request)
    assert options == {"rounds": rounds, "enable_chip_swimlane": level, "enable_dep_gen": deps}


def test_requested_graph_must_exist_and_match_on_both_ranks(tmp_path):
    _, _, edges = lowlat.schedule()
    paths = [tmp_path / "round0" / f"rank{i}" / "d0" / "deps.json" for i in range(2)]
    for path in paths:
        path.parent.mkdir(parents=True)
    graph = json.dumps({"edges": [{"pred": str(a), "succ": str(b)} for a, b in edges]})
    paths[0].write_text(graph)
    with pytest.raises(FileNotFoundError, match="rank1/d0/deps.json"):
        lowlat.audit(tmp_path, chip_swimlane=2, dep_gen=True)
    assert not list(tmp_path.rglob("handoffs.json"))
    paths[1].write_text('{"edges": []}')
    with pytest.raises(AssertionError, match="rank1/d0/deps.json"):
        lowlat.audit(tmp_path, chip_swimlane=0, dep_gen=True)
    paths[1].write_text(graph)
    lowlat.audit(tmp_path, chip_swimlane=0, dep_gen=True)


def test_failed_report_removes_stale_rank_outputs_before_gate_checks(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"devices": [6, 3], "gated_invocations": 1, "level": 2}))
    (tmp_path / "runtime.log").write_text("")
    (tmp_path / "results.json").write_text("{}")
    for rank in range(2):
        directory = tmp_path / "round0" / f"rank{rank}" / "d0"
        directory.mkdir(parents=True)
        (directory / "handoffs.json").write_text("{}")
    with pytest.raises(RuntimeError, match="start gates"):
        measure.report(tmp_path)
    assert not (tmp_path / "results.json").exists()
    assert not list(tmp_path.rglob("handoffs.json"))


def test_l2_publishes_both_ranks_only_after_validation(tmp_path, monkeypatch):
    directories = [tmp_path / "round0" / f"rank{i}" / "d0" for i in range(2)]
    for directory in directories:
        directory.mkdir(parents=True)

    def read_summary(directory, records, edges):
        assert not list(tmp_path.rglob("handoffs.json"))
        return json.loads((directory / "summary.json").read_text())

    monkeypatch.setattr(lowlat, "check_l2", read_summary)
    (directories[0] / "summary.json").write_text('{"projection_first_start_mean_us": 1}')
    with pytest.raises(FileNotFoundError, match="rank1/d0/summary.json"):
        lowlat.audit(tmp_path, chip_swimlane=2, dep_gen=False)
    assert not list(tmp_path.rglob("handoffs.json"))
    (directories[1] / "summary.json").write_text('{"projection_first_start_mean_us": 2}')
    lowlat.audit(tmp_path, chip_swimlane=2, dep_gen=False)
    for directory in directories:
        expected = json.loads((directory / "summary.json").read_text())
        assert json.loads((directory / "handoffs.json").read_text()) == expected


def test_offline_report_verifies_gates_and_excludes_warmup(tmp_path, monkeypatch):
    def zip39(*iterables):
        return zip(*iterables)

    monkeypatch.setattr(full_model, "zip", zip39, raising=False)
    (tmp_path / "run.json").write_text(json.dumps({"devices": [6, 3], "gated_invocations": 3, "level": 0}))
    markers, spans = [], []
    for rank, device in enumerate((6, 3)):
        for i, duration in enumerate(([999, 12, 31], [888, 16, 20])[rank], 1):
            markers.append(f"[CALENDAR_START_GATE] rank={rank} device={device} epoch={i} peer_epoch={i}")
            base = f"[STRACE] v=1 pid={rank + 1} tid=1 inv={i} hid=0"
            spans += [
                f"{base} depth=0 name=chip.run ts=1 dur=2000000",
                f"{base} depth=2 name=chip.run.runner_run.device_wall ts=1 dur=1000000 dev_id={device}",
                f"{base} depth=2 name=chip.run.runner_run.aicore_wall ts=1 dur={duration * 1000}",
            ]
    log = tmp_path / "runtime.log"
    log.write_text("\n".join(markers[:-1]))
    (tmp_path / "host.1.log").write_text("\n".join(spans))
    with pytest.raises(RuntimeError, match="start gates"):
        measure.report(tmp_path)
    assert not (tmp_path / "results.json").exists()
    log.write_text("\n".join(markers))
    measure.report(tmp_path)
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["devices"] == [6, 3]
    assert result["aicore_wall_us"] == {
        "per_rank": [[12, 31], [16, 20]],
        "slowest_rank_each_round": [16, 31],
        "mean_slowest_rank": 23.5,
    }
