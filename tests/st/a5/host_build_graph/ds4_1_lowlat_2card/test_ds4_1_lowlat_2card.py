# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DS4.1 low-latency two-card scheduling ST on A5."""

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType, TensorTransfer
from simpler.worker import Worker

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.scene_test import (
    build_output_prefix,
    compile_chip_callable_spec,
    effective_diagnostic_options,
    l3_compile_cache_key,
    standalone_pytest_options,
)

HERE = Path(__file__).resolve().parent
CASE = HERE.name
EXECUTIONS = 37410
MESH, ENGRAM, HEAD = 88, 2, 2
EXCHANGES = MESH + ENGRAM + HEAD
SNAPSHOT = 9 * 32
PACKETS = SNAPSHOT + 32
WORDS = PACKETS + EXCHANGES * 8 * 2 * 32
# Operation numbers in vector.cpp. Each publish and its gather share an epoch.
OPERATIONS = {
    "mesh_reduce": 1,
    "engram_publish": 2,
    "engram_allgather": 3,
    "lm_head_publish": 4,
    "lm_head_gather": 5,
    "clear_mesh_signals": 6,
    "clear_mesh_signals_0": 7,
    "clear_lm_head_signals": 8,
}
COMM_BLOCKS = ((), (40, 60), (7,), (8,), (8,), (64,), (1,), (1,), (1,))
RUNTIME = "host_build_graph"


def replay_options(request):
    options = standalone_pytest_options(request)
    diagnostics = effective_diagnostic_options(
        options["rounds"],
        chip_swimlane=options["enable_chip_swimlane"],
        core_swimlane=options["enable_core_swimlane"],
        dump_args=options["dump_args"],
        pmu=options["enable_pmu"],
        dep_gen=options["enable_dep_gen"],
        scope_stats=options["enable_scope_stats"],
        swimlane_overhead=options["enable_swimlane_overhead"],
    )
    return {
        "rounds": options["rounds"],
        "enable_chip_swimlane": diagnostics.chip_swimlane,
        "enable_dep_gen": diagnostics.dep_gen,
    }


@scene_test(level=3, runtime=RUNTIME, automatic_admission=True)
class TestDS41Lowlat(SceneTestCase):
    CALLABLE = {
        "callables": [
            {
                "name": CASE,
                "orchestration": {
                    "source": "kernels/schedule.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR],
                },
                "incores": [
                    {"func_id": i, "source": f"kernels/{file}", "core_type": core, "signature": [D.INOUT, D.INOUT]}
                    for i, (file, core) in enumerate((("cube.cpp", "aic"), ("vector.cpp", "aiv")))
                ],
            }
        ]
    }
    CASES = [{"name": CASE, "platforms": ["a5"], "manual": True, "config": {"device_count": 2}}]

    @classmethod
    def _compile_l3_chip_callable(cls, platform, entry, *, cache_only=False):
        # pytest and python -m import the same file with different package prefixes.
        key = l3_compile_cache_key(str(HERE), cls.__qualname__, entry["name"], platform, RUNTIME)
        return compile_chip_callable_spec(entry, platform, RUNTIME, key, cache_only=cache_only)

    @classmethod
    def load_callable(cls):
        return cls._compile_l3_chip_callable("a5", cls.CALLABLE["callables"][0], cache_only=True)

    @pytest.mark.device_count(2)
    def test_run(self, st_device_ids, st_platform, request):
        if not self._matching_cases(st_platform, request):
            pytest.skip("No matching low-latency replay")
        options = replay_options(request)
        output = replay(list(map(int, st_device_ids)), options)
        if output is not None:
            audit(output, chip_swimlane=options["enable_chip_swimlane"], dep_gen=options["enable_dep_gen"])


def schedule():
    with (HERE / "schedule.csv").open() as source:
        records = list(csv.DictReader(source))
    indices = {}
    edges = set()
    rows = []
    epochs = [0] * 9
    base = 0
    for entry in records:
        deps = [indices[pred] for pred in entry["predecessors"].split()]
        assert len(deps) <= 8 and entry["task"] not in indices
        indices[entry["task"]] = len(rows)
        edges.update((pred, len(rows)) for pred in deps)
        name = entry["name"]
        kind = ("C", "V", "MIX").index(entry["kind"])
        op = OPERATIONS.get("mesh_reduce" if name.startswith("mesh_reduce") else name, 0)
        epochs[op] += 1
        blocks = int(entry["blocks"])
        if op:
            assert kind == 1 and blocks in COMM_BLOCKS[op]
            if op in (3, 5):
                assert epochs[op] == epochs[op - 1]
        times = [int(entry[field]) for field in ("aic_ns", "aiv0_ns", "aiv1_ns")]
        rows.append(
            [
                kind,
                blocks,
                int(entry["sync_start"]),
                int(entry["early_dispatch"]),
                *times,
                base,
                epochs[op],
                op,
                len(deps),
                *deps,
                *([0] * (8 - len(deps))),
            ]
        )
        base += blocks * (3 if kind == 2 else 1)
    assert len(rows) == 1159 and len(edges) == 2233
    assert epochs[1:] == [MESH, ENGRAM, ENGRAM, HEAD, HEAD, 1, 1, 1] and base == EXECUTIONS
    return np.asarray(rows, dtype=np.int32), records, edges


def packets(window):
    return window[PACKETS:].reshape(EXCHANGES, 8, 2, 32)


def window(rank, tag):
    values = np.zeros(WORDS, dtype=np.int32)
    packets(values)[:, :, 0] = (
        np.arange(EXCHANGES * 8 * 32, dtype=np.int32).reshape(EXCHANGES, 8, 32) + tag + rank * 100000
    )
    return values


def check_window(received, initial, rank):
    # The final three clear kernels snapshot the actual counters before
    # resetting them. The remaining words include guard padding.
    expected = initial[rank].copy()
    snapshot = expected[SNAPSHOT:PACKETS].reshape(4, 8)
    snapshot[0].fill(MESH)
    snapshot[1].fill(ENGRAM)
    snapshot[:2, rank] = 0
    snapshot[2:].fill(1)
    dst = packets(expected)[:, :, 1]
    peer = rank if len(initial) == 1 else 1 - rank
    dst[:] = packets(initial[peer])[:, :, 0]
    dst[:-HEAD, rank] = 0
    dst[-HEAD:, rank] = packets(initial[rank])[-HEAD:, rank, 0]
    np.testing.assert_array_equal(received, expected)


def rank_directories(output):
    return [output / "round0" / f"rank{rank}" / "d0" for rank in range(2)]


def audit(output, *, chip_swimlane, dep_gen):
    """Only single-round replays have diagnostic output."""
    audit_directories(rank_directories(output), chip_swimlane=chip_swimlane, dep_gen=dep_gen)


def audit_directories(directories, *, chip_swimlane, dep_gen):
    _, records, edges = schedule()
    if dep_gen:
        for directory in directories:
            path = directory / "deps.json"
            graph = json.loads(path.read_text())
            assert {(int(e["pred"]), int(e["succ"])) for e in graph["edges"]} == edges, f"Edge mismatch in {path}"
    if chip_swimlane == 2:
        summaries = {directory: check_l2(directory, records, edges) for directory in directories}
        for directory, summary in summaries.items():
            (directory / "handoffs.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"{directory} O-A to O-B first-start mean {summary['projection_first_start_mean_us']:.3f} us")


def check_l2(directory, records, edges):
    """Audit observed scheduling without prescribing a particular wait optimization."""
    from simpler_setup.tools.dfx_output import single_execution_directory  # noqa: PLC0415
    from simpler_setup.tools.hbg.calendar.scheduler_view import parse_capture  # noqa: PLC0415

    execution = single_execution_directory(directory)
    raw = json.loads((execution / "chip_swimlane_records.json").read_text())
    capture = parse_capture(raw["calendar_task_events"])
    assert not capture["dropped"] and not capture["unmatched_deferred_updates"]
    groups = defaultdict(list)
    for event in capture["records"]:
        if event["kind"] == "kernel_end":
            groups[event["task_id"]].append(event)
    assert set(groups) == set(range(len(records)))
    for i, row in enumerate(records):
        roles = 3 if row["kind"] == "MIX" else 1
        blocks = int(row["blocks"])
        assert Counter(e["block_index"] for e in groups[i]) == dict.fromkeys(range(blocks), roles)
        if int(row["sync_start"]):
            assert len({e["worker_id"] for e in groups[i]}) == roles * blocks
    starts = {i: min(e["kernel_start_cycles"] for e in rows) for i, rows in groups.items()}
    ends = {i: max(e["cycles"] for e in rows) for i, rows in groups.items()}
    assert all(ends[a] <= starts[b] for a, b in edges), "consumer started before producer completion"
    links = [
        (a, b) for a, b in sorted(edges) if records[a]["name"] == "proj_o_a_quant" and records[b]["name"] == "proj_o_b"
    ]
    assert len(links) == 43 and all(len(groups[a]) == 48 and len(groups[b]) == 20 for a, b in links)
    us = 1e6 / raw["metadata"]["clock_freq_hz"]
    gaps = [(starts[b] - ends[a]) * us for a, b in links]
    return {
        "wait_sources": Counter(e.get("wait_source", "none") for rows in groups.values() for e in rows),
        "projection_wait_sources": Counter(e.get("wait_source", "none") for _, b in links for e in groups[b]),
        "projection_first_start_mean_us": statistics.mean(gaps),
        "projection_links": [{"producer": a, "consumer": b, "gap_us": gap} for (a, b), gap in zip(links, gaps)],
    }


def run(worker, handle, devices, options, output):
    table, _, _ = schedule()
    print(f"DS4.1 low-latency two-card ST devices={devices} PGO=off")
    if output is not None:
        print(f"Artifacts at {output}")
    ranks = range(2)
    spec = CommBufferSpec(name="packets", dtype="int32", count=WORDS, nbytes=WORDS * 4)
    worker.init()
    schedule_buffer = worker.create_buffer(table.nbytes)
    np.frombuffer(schedule_buffer.shm.buf, dtype=np.int32)[:] = table.ravel()
    schedule_arg = schedule_buffer.tensor((table.size,), DataType.INT32)
    stamps = [worker.create_buffer(EXECUTIONS * 4) for _ in ranks]
    staging = [worker.create_buffer(WORDS * 4) for _ in ranks]
    slots = np.arange(EXECUTIONS, dtype=np.int32)

    def initialize(orch, _args, _config):
        domain = orch.get_or_allocate_domain(
            name="lowlat", members=[0, 1], window_size=WORDS * 4, buffers=[spec], retain_after_run=True
        )
        for rank in ranks:
            orch.copy_to(domain[rank].buffers["packets"], staging[rank])

    def launch(orch, _args, _config):
        domain = worker.live_domains["lowlat"]
        for rank in ranks:
            args = TaskArgs()
            args.add_tensor(schedule_arg, TensorArgType.INPUT, transfer=TensorTransfer.NONE)
            args.add_tensor(stamps[rank].tensor((EXECUTIONS,), DataType.INT32), TensorArgType.INOUT)
            args.add_tensor(domain[rank].buffers["packets"].tensor((WORDS,), DataType.INT32), TensorArgType.INOUT)
            context = domain.device_context(rank)
            if not context:
                raise RuntimeError("Two-card replay requires a communication context")
            for value in (len(table), context, tag + rank * 100000):
                args.add_scalar(int(value))
            cfg = CallConfig()
            cfg.enable_chip_swimlane = options["enable_chip_swimlane"]
            cfg.enable_dep_gen = options["enable_dep_gen"]
            if output is not None:
                cfg.output_prefix = str(path)
            orch.submit_next_level(handle, args, cfg, worker=rank)

    for iteration in range(options["rounds"]):
        if output is not None:
            path = output / f"round{iteration}"
            path.mkdir()
        tag = (iteration % 1000 + 1) * 1000000
        initial = [window(rank, tag) for rank in ranks]
        for rank in ranks:
            np.frombuffer(stamps[rank].shm.buf, dtype=np.int32).fill(0)
            np.frombuffer(staging[rank].shm.buf, dtype=np.int32)[:] = initial[rank]
        # Complete BOTH resets before either rank can publish a fresh signal.
        worker.submit(initialize, config=CallConfig()).wait(timeout=30)
        worker.submit(launch, config=CallConfig()).wait(timeout=30)
        for rank in ranks:
            np.testing.assert_array_equal(
                np.frombuffer(stamps[rank].shm.buf, dtype=np.int32), slots + tag + rank * 100000
            )
            worker.copy_from(staging[rank], worker.live_domains["lowlat"][rank].buffers["packets"])
            check_window(np.frombuffer(staging[rank].shm.buf, dtype=np.int32), initial, rank)
        print(f"Round {iteration} OK, {EXECUTIONS} executions and {EXCHANGES * 7 + HEAD} publications per rank")
    if options["enable_chip_swimlane"] or options["enable_dep_gen"]:
        worker.flush_diagnostics(timeout=30)
    return output


def replay(devices, options, output=None):
    assert len(devices) == len(set(devices)) == 2
    assert options["rounds"] > 0
    if output is None and (options["enable_chip_swimlane"] or options["enable_dep_gen"]):
        output = build_output_prefix(CASE)
    chip = TestDS41Lowlat.load_callable()
    worker = Worker(level=3, platform="a5", runtime=RUNTIME, device_ids=devices, num_sub_workers=0, disable_pgo=True)
    try:
        handle = worker.register(chip)
        return run(worker, handle, devices, options, output)
    finally:
        worker.close()
