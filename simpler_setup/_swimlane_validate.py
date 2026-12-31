# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate TMR chip swimlane captures and cross-check the analysis tools.

The vector and chained MIX workloads share the same capture format. MIX
emits multiple perf rows per task, so the independent edge counts must
deduplicate task IDs before comparing the tool's fanout and fanin totals.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from simpler_setup.scene_test import _outputs_dir, _sanitize_for_filename
from simpler_setup.tools._runtime_dispatch import normalize_task_id_int
from simpler_setup.tools.dfx_output import single_execution_directory
from simpler_setup.tools.swimlane_converter import read_perf_data

_REQUIRED_TASK_FIELDS = (
    "task_id",
    "func_id",
    "core_id",
    "core_type",
    "start_time_us",
    "end_time_us",
    # receive_time_us / local_setup_us are populated unconditionally by the
    # AICore-side capture (v3 schema). propagation_us requires Scheduler dispatch_ts
    # and is therefore only present at level≥2 — not in this required-set.
    "receive_time_us",
    "local_setup_us",
)


def validate_perf_artifact(
    case_label: str,
    *,
    since: float,
    expected_level: int,
    expect_deps: bool,
    expected_task_count: int | None = None,
    require_core_owners: bool = False,
    expected_complete_finishes: int | None = None,
    required_sched_phases: tuple[str, ...] = (),
) -> None:
    """Validate the capture and run the tools supported by its effective options.

    Args:
        case_label: full SceneTest case label (``f"{cls_name}_{case_name}"``)
            used to glob the per-case ``outputs/<label>_<ts>/`` directory.
        since: ``time.time()`` marker captured before the run. Only directories
            created past it belong to this invocation; globbing by label alone
            would also match stale dirs from prior runs/sessions with the same
            label, letting their artifacts stand in for a missing current-run
            output and mask a capture regression.
        expected_level: requested capture level, checked before selecting level-specific assertions.
        expect_deps: require the DAG when dependency capture was enabled.
        expected_task_count: when provided, assert ``len(tasks) == N``.
            Workloads whose task count varies with sim/onboard timing should
            leave this ``None`` and rely on the differential gate.
        require_core_owners: check scheduler ownership of every active core
            when the capture includes the core-to-thread map (level 3 or higher).
        expected_complete_finishes: when provided, assert the sum of
            Complete-phase ``tasks_processed`` values. This is a FIN/retire
            count, so an SPMD workload can exceed its logical task count.
        required_sched_phases: scheduler phases that must each carry positive
            ``tasks_processed`` work in this capture.
    """
    safe_label = _sanitize_for_filename(case_label)
    matches = [p for p in _outputs_dir().glob(f"{safe_label}_*") if p.stat().st_mtime >= since]
    assert matches, f"no output dir for {safe_label!r} created this run — swimlane capture failed?"
    out_dir = single_execution_directory(max(matches, key=lambda p: p.stat().st_mtime))
    perf = out_dir / "chip_swimlane_records.json"
    assert perf.exists(), f"chip_swimlane_records.json missing under {out_dir} — swimlane capture failed?"
    raw = json.loads(perf.read_text())

    # Read via the swimlane_converter loader so v2 host JSON gets joined into
    # the v1-shaped dict the rest of this validator (and the differential
    # oracle below) expects. Direct json.load(perf) would see only raw
    # aicore_tasks / scheduler_tasks raw streams.
    data = read_perf_data(perf)
    level = data.get("chip_swimlane_level")
    assert level in (1, 2, 3, 4), f"unexpected chip_swimlane_level: {level}"
    assert level == expected_level, f"expected chip_swimlane_level {expected_level}, got {level} under {perf}"
    collection = raw["metadata"]["collection"]
    end = collection["execution_end"]
    assert "run_epoch" not in collection and end["sequence"] > 0, collection
    assert 0 < end["start_cycle"] < end["end_cycle"] and end["published_buffers"] > 0, end
    assert (end["status"], end["dropped_records"]) == (0, 0), end
    aicore_rows = raw["aicore_tasks"]
    assert aicore_rows and all(len(row) == 6 for row in aicore_rows)
    assert all(end["start_cycle"] <= row[3] <= row[4] <= end["end_cycle"] for row in aicore_rows), end
    if level >= 2:
        assert data.get("scheduler_task_producer") == "aicpu"
        assert raw["scheduler_tasks"]["producer"] == "aicpu"
        scheduler_rows = raw["scheduler_tasks"]["records"]
        assert scheduler_rows and all(len(row) == 4 for row in scheduler_rows)
        assert all(end["start_cycle"] <= row[2] <= row[3] <= end["end_cycle"] for row in scheduler_rows), end
    if require_core_owners and level >= 3:
        # The exported table can include unused platform slots past the active cores.
        num_cores = raw["metadata"]["num_cores"]
        owners = data["core_to_thread"]
        assert 0 < num_cores <= len(owners)
        for core in range(num_cores):
            assert owners[core] >= 0, f"active core {core} has no scheduler in {perf}"
    tasks = data.get("tasks")
    assert isinstance(tasks, list), "tasks field missing or not a list"
    assert len(tasks) > 0, f"perf records empty under {perf}"
    if expected_task_count is not None:
        assert len(tasks) == expected_task_count, (
            f"got {len(tasks)} perf records, expected {expected_task_count} under {perf}"
        )
    # Scheduler phases (including Complete and Release) are only recorded at level 3 and above.
    if level < 3:
        expected_complete_finishes = None
        required_sched_phases = ()
    if expected_complete_finishes is not None:
        complete_finishes = sum(
            int(record.get("tasks_processed", 0))
            for thread_records in data.get("scheduler_records", [])
            for record in thread_records
            if record.get("phase") == "complete"
        )
        assert complete_finishes == expected_complete_finishes, (
            f"got {complete_finishes} Complete FINs, expected {expected_complete_finishes} under {perf}"
        )
    for phase in required_sched_phases:
        phase_work = sum(
            int(record.get("tasks_processed", 0))
            for thread_records in data.get("scheduler_records", [])
            for record in thread_records
            if record.get("phase") == phase
        )
        assert phase_work > 0, f"scheduler phase {phase!r} carried no work under {perf}"
    # Spot-check a single record's required fields — guards against drift in
    # the swimlane schema that swimlane_converter.py / deps_viewer.py rely on.
    first = tasks[0]
    for key in _REQUIRED_TASK_FIELDS:
        assert key in first, f"perf record missing required field '{key}': {first}"

    # ---- Tool smoke: swimlane_converter ----
    # Exit-code-only check; we don't validate the Perfetto JSON content. A
    # schema change that breaks the converter fires here in the same CI
    # step that produced the artifact.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "simpler_setup.tools.swimlane_converter",
            str(perf),
            "-o",
            str(out_dir / "_smoke_swimlane.json"),
        ],
        check=True,
        timeout=60,
    )

    if not expect_deps:
        return

    # ---- Tool smoke: sched_overhead_analysis ----
    # pop_hit / pop_miss come from the dispatch-phase extras the runtime writes
    # (chip_swimlane_collector.cpp). The differential block below cross-validates
    # the script's printed numbers against an independent oracle computed
    # straight from the raw artifacts — any regression in either the runtime
    # capture path or the parser arithmetic fails here in the same CI step
    # that produced the data.
    # sched_overhead_analysis now REQUIRES the DAG (deps.json). The chip_swimlane
    # CI smoke captures it alongside the perf JSON (--enable-dep-gen), so pass it
    # explicitly. (For accurate user-facing timing, deps must be a SEPARATE
    # capture — dep_gen perturbs timing — but the count-based differential below
    # is timing-independent, so the co-run smoke is fine here.)
    sched_cmd = [
        sys.executable,
        "-m",
        "simpler_setup.tools.sched_overhead_analysis",
        "--chip-swimlane-records-json",
        str(perf),
    ]
    deps_sibling = Path(perf).parent / "deps.json"
    assert deps_sibling.exists(), (
        f"deps.json absent beside {perf.name} under {out_dir}. This smoke runs with --enable-dep-gen, so the "
        f"DAG is expected; its absence means dep_gen collected nothing the completeness gate would emit, not "
        f"that the tool was invoked wrongly. Grep the step's output for 'count mismatch' / 'silent_loss' to "
        f"see what the collector lost."
    )
    if level < 2:  # No dispatch timings for scheduler analysis.
        return
    sched_cmd += ["--deps-json", str(deps_sibling)]
    result = subprocess.run(sched_cmd, check=True, timeout=120, capture_output=True, text=True)
    for header in ("Part 1:", "Part 2:", "Part 5:", "Part 6:"):
        assert header in result.stdout, f"sched_overhead missing section header '{header}'\nstdout:\n{result.stdout}"
    if level < 3:  # Level 2 has task timings but no scheduler loop or phase counters.
        return
    # Bad pattern: AICPU didn't capture real cycle counters → tool "succeeds"
    # but every metric is 0. Match the loop-iteration line printed unconditionally
    # in Part 6 and assert its value is non-zero (reported in ns now).
    m = re.search(r"Avg scheduler loop iteration:\s+([\d.]+)\s+ns", result.stdout)
    assert m, f"sched_overhead stdout missing 'Avg scheduler loop iteration'\nstdout:\n{result.stdout}"
    assert float(m.group(1)) > 0.0, (
        f"sched_overhead reports zero loop iteration (avg_loop_us={m.group(1)}). "
        f"AICPU likely didn't capture dispatch_time/finish_time cycle counters — "
        f"the L2 perf collector path may have regressed.\nstdout:\n{result.stdout}"
    )
    verify_sched_overhead_differential(result.stdout, data, out_dir)


def verify_sched_overhead_differential(stdout: str, perf: dict, artifact_dir: Path) -> None:
    """Cross-check the script's printed Pop / Fanout / Fanin totals against
    an oracle computed independently from the raw artifacts. The script and
    the oracle should agree exactly — if they don't, either the runtime
    capture regressed or the parser arithmetic drifted, and the bug is
    caught in the same CI step that produced the data.

    Args:
        stdout: captured ``sched_overhead_analysis`` stdout.
        perf: parsed ``chip_swimlane_records.json`` dict — passed in by the caller
            so we don't re-read multi-MB profiling artifacts here.
        artifact_dir: Device execution directory. ``deps.json`` is looked up
            beside the perf JSON; absent → fanout / fanin half is skipped.

    The per-task dedup branch is exercised on mixed AIC+AIV workloads where
    the perf JSON emits one row per subtask/core for a single ``task_id``.
    """
    # Oracle: pop_hit / pop_miss are the sum across all dispatch records.
    # Compares against the "Pop: hit=N, miss=M" line the script prints.
    phases = perf.get("scheduler_records", [])
    oracle_pop_hit = sum(r.get("pop_hit", 0) for thr_recs in phases for r in thr_recs if r.get("phase") == "dispatch")
    oracle_pop_miss = sum(r.get("pop_miss", 0) for thr_recs in phases for r in thr_recs if r.get("phase") == "dispatch")
    pop_match = re.search(r"Pop:\s*hit=(\d+),\s*miss=(\d+)", stdout)
    assert pop_match, f"sched_overhead stdout missing 'Pop: hit=N, miss=M' line\nstdout:\n{stdout}"
    printed_pop_hit, printed_pop_miss = int(pop_match.group(1)), int(pop_match.group(2))
    assert printed_pop_hit == oracle_pop_hit, (
        f"Pop hit mismatch: printed={printed_pop_hit}, oracle={oracle_pop_hit} "
        f"(summed from dispatch-record extras)\nstdout:\n{stdout}"
    )
    assert printed_pop_miss == oracle_pop_miss, (
        f"Pop miss mismatch: printed={printed_pop_miss}, oracle={oracle_pop_miss}\nstdout:\n{stdout}"
    )

    # Fanout / fanin differential — only meaningful when deps.json is
    # colocated (i.e. --enable-dep-gen was also on). When absent, skip.
    deps_path = artifact_dir / "deps.json"
    if not deps_path.exists():
        return
    with deps_path.open() as f:
        deps = json.load(f)
    unique_edges = set()
    for e in deps.get("edges", []):
        pred = normalize_task_id_int(e.get("pred"))
        succ = normalize_task_id_int(e.get("succ"))
        if pred is None or succ is None:
            continue
        unique_edges.add((pred, succ))

    # Per-thread oracle: a task's fanout is billed to the thread that
    # retired it (core_to_thread[task.core_id]). Sum across threads ==
    # total edges (modulo unattributed tasks, e.g. alloc-only with no
    # core_id). The script prints the sum-across-threads total.
    core_to_thread = perf.get("core_to_thread") or []
    edges_by_pred: dict[int, set[int]] = {}
    edges_by_succ: dict[int, set[int]] = {}
    for pred, succ in unique_edges:
        edges_by_pred.setdefault(pred, set()).add(succ)
        edges_by_succ.setdefault(succ, set()).add(pred)
    # Dedup by task_id: mixed tasks emit one perf row per subtask/core.
    oracle_fanout = 0
    oracle_fanin = 0
    seen_tids: set[int] = set()
    for task in perf.get("tasks", []):
        cid = task.get("core_id")
        if not isinstance(cid, int) or not (0 <= cid < len(core_to_thread)):
            continue
        if core_to_thread[cid] < 0:
            continue
        tid = normalize_task_id_int(task.get("task_id"))
        if tid is None:
            continue
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        oracle_fanout += len(edges_by_pred.get(tid, ()))
        oracle_fanin += len(edges_by_succ.get(tid, ()))

    fanout_match = re.search(r"Fanout \(.*?\):\s*total edges=(\d+),\s*max_degree=(\d+)", stdout)
    fanin_match = re.search(r"Fanin\s+\(.*?\):\s*total edges=(\d+),\s*max_degree=(\d+)", stdout)
    assert fanout_match, f"sched_overhead stdout missing 'Fanout' line\nstdout:\n{stdout}"
    assert fanin_match, f"sched_overhead stdout missing 'Fanin' line\nstdout:\n{stdout}"
    printed_fanout = int(fanout_match.group(1))
    printed_fanin = int(fanin_match.group(1))
    assert printed_fanout == oracle_fanout, (
        f"Fanout edges mismatch: printed={printed_fanout}, oracle={oracle_fanout} "
        f"(derived from {len(unique_edges)} unique deps.json edges + core_to_thread)\n"
        f"stdout:\n{stdout}"
    )
    assert printed_fanin == oracle_fanin, (
        f"Fanin edges mismatch: printed={printed_fanin}, oracle={oracle_fanin}\nstdout:\n{stdout}"
    )
