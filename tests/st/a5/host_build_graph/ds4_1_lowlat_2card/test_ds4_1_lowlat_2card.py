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
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType, TensorTransfer
from simpler.worker import Worker

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.scene_test import (
    build_output_prefix,
    effective_diagnostic_options,
    standalone_pytest_options,
)
from tests.st.a5.host_build_graph.ds4_1_lowlat_2card import model

HERE = Path(__file__).resolve().parent
CASE = HERE.name
EXECUTIONS = 37410
MESH, ENGRAM, HEAD = 88, 2, 2
EXCHANGES = MESH + ENGRAM + HEAD
SNAPSHOT = 9 * 32
PACKETS = SNAPSHOT + 32
CONTROL_WORDS = PACKETS + EXCHANGES * 8 * 2 * 32
WORDS = model.WINDOW_BYTES // 4
BF16_WINDOWS = ("engram_kv_window", "sampling_logits_window", "markov_logits_window")
# Operation numbers in kernels/operation.h. Each publish and its gather share an epoch.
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
    ORCHESTRATION = json.loads((HERE / "kernel_config.json").read_text())["orchestration"]
    CALLABLE = {
        "callables": [
            {
                "name": CASE,
                "orchestration": {
                    **ORCHESTRATION,
                    "signature": [D[name] for name in ORCHESTRATION["signature"]],
                },
            }
        ]
    }
    CASES = [{"name": CASE, "platforms": ["a5"], "manual": True, "config": {"device_count": 2}}]

    @classmethod
    def _compile_l3_chip_callable(cls, platform, entry, *, cache_only=False):
        assert platform == "a5" and entry["name"] == CASE
        return model.callable_for_replay(cache_only=cache_only)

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
    executions = 0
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
        count, arguments = model.arguments(entry)
        rows.append(
            [
                kind,
                blocks,
                int(entry["sync_start"]),
                int(entry["early_dispatch"]),
                int(entry["aic"]),
                int(entry["aiv"]),
                count,
                epochs[op],
                op,
                len(deps),
                *deps,
                *([0] * (8 - len(deps))),
                *arguments,
            ]
        )
        executions += blocks * (3 if kind == 2 else 1)
    assert len(rows) == 1159 and len(edges) == 2233
    assert epochs[1:] == [MESH, ENGRAM, ENGRAM, HEAD, HEAD, 1, 1, 1] and executions == EXECUTIONS
    return np.asarray(rows, dtype=np.int64).astype(np.int32), records, edges


def packets(window):
    return window[PACKETS:CONTROL_WORDS].reshape(EXCHANGES, 8, 2, 32)


def window(rank, tag):
    values = np.zeros(WORDS, dtype=np.int32)
    packets(values)[:, :, 0] = (
        np.arange(EXCHANGES * 8 * 32, dtype=np.int32).reshape(EXCHANGES, 8, 32) + tag + rank * 100000
    )
    # All three projections have zero weights. A missing TPUT must leave a
    # distinguishable value even if its separate packet and signal arrive.
    for name in BF16_WINDOWS:
        payload = model.tensor(values.view(np.uint8), name)
        payload.fill(0x3F80)  # BF16 1.0
        if name == "engram_kv_window":
            # Both epochs read this rank's own shard directly from the projection.
            payload.reshape(ENGRAM, 8, 16, 3200)[:, rank] = 0
    return values


def expected_control(initial, rank):
    # The final three clear kernels snapshot the actual counters before
    # resetting them. The remaining words include guard padding.
    expected = initial[rank][:CONTROL_WORDS].copy()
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
    return expected


def check_window(received, initial, rank):
    np.testing.assert_array_equal(received[:CONTROL_WORDS], expected_control(initial, rank))
    for name in BF16_WINDOWS:
        payload = model.tensor(received.view(np.uint8), name)
        # Ignore the sign of BF16 zero.
        unexpected = np.count_nonzero(payload & 0x7FFF)
        assert unexpected == 0, f"{name} on rank {rank} has {unexpected} nonzero BF16 values"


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


def check_block_roles(row, events):
    """A standalone Vector block can run on either Vector lane."""
    blocks = range(int(row["blocks"]))
    if row["kind"] == "MIX":
        expected = {(block, lane): 1 for block in blocks for lane in (0, 1, 2)}
        assert Counter((event["block_index"], event["cluster_lane"]) for event in events) == expected
    else:
        lanes = (0,) if row["kind"] == "C" else (1, 2)
        assert all(event["cluster_lane"] in lanes for event in events)
        assert Counter(event["block_index"] for event in events) == dict.fromkeys(blocks, 1)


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
        check_block_roles(row, groups[i])
        if int(row["sync_start"]):
            assert len({e["worker_id"] for e in groups[i]}) == len(groups[i])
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


def run(worker, handle, devices, options, output, models):
    table, _, _ = schedule()
    print(f"DS4.1 low-latency two-card ST devices={devices} PGO=off")
    if output is not None:
        print(f"Artifacts at {output}")
    ranks = range(2)
    spec = CommBufferSpec(name="packets", dtype="int32", count=WORDS, nbytes=WORDS * 4)
    states = [worker.create_buffer(model.STATE_BYTES) for _ in ranks]
    initial_state = model.initial_state()
    schedule_buffer = worker.create_buffer(table.nbytes)
    np.frombuffer(schedule_buffer.shm.buf, dtype=np.int32)[:] = table.ravel()
    schedule_arg = schedule_buffer.tensor((table.size,), DataType.INT32)
    staging = [worker.create_buffer(WORDS * 4) for _ in ranks]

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
            args.add_tensor(domain[rank].buffers["packets"].tensor((WORDS,), DataType.INT32), TensorArgType.INOUT)
            args.add_tensor(models[rank], TensorArgType.INOUT, transfer=TensorTransfer.NONE)
            args.add_tensor(states[rank].tensor((model.STATE_BYTES // 4,), DataType.INT32), TensorArgType.INOUT)
            context = domain.device_context(rank)
            if not context:
                raise RuntimeError("Two-card replay requires a communication context")
            for value in (len(table), context, rank):
                args.add_scalar(int(value))
            cfg = CallConfig()
            cfg.enable_chip_swimlane = options["enable_chip_swimlane"]
            cfg.enable_dep_gen = options["enable_dep_gen"]
            if output is not None:
                cfg.output_prefix = str(path)
            orch.submit_next_level(handle, args, cfg, worker=rank)

    initialize_entry = worker.register(initialize, kind="orch")
    launch_entry = worker.register(launch, kind="orch")
    for iteration in range(options["rounds"]):
        if output is not None:
            path = output / f"round{iteration}"
            path.mkdir()
        tag = (iteration % 1000 + 1) * 1000000
        initial = [window(rank, tag) for rank in ranks]
        for rank in ranks:
            np.frombuffer(states[rank].shm.buf, dtype=np.uint8)[:] = initial_state
            np.frombuffer(staging[rank].shm.buf, dtype=np.int32)[:] = initial[rank]
        # Complete BOTH resets before either rank can publish a fresh signal.
        worker.submit(initialize_entry, config=CallConfig()).wait(timeout=30)
        submission = worker.submit(launch_entry, config=CallConfig())
        submission.wait(timeout=30)
        for rank in ranks:
            # A failed assertion keeps its arguments alive during Worker.close().
            state = np.frombuffer(states[rank].shm.buf, dtype=np.uint8).copy()
            model.check_state(state, rank=rank, ranks=2)
            worker.copy_from(staging[rank], worker.live_domains["lowlat"][rank].buffers["packets"])
            received = np.frombuffer(staging[rank].shm.buf, dtype=np.int32).copy()
            check_window(received, initial, rank)
        print(f"Round {iteration} OK, {EXCHANGES * 7 + HEAD} publications per rank")
    if options["enable_chip_swimlane"] or options["enable_dep_gen"]:
        worker.flush_diagnostics(timeout=30)
    return output


def _close_worker(worker):
    """Retry a timed-out drain once on the thread that initialized the Worker."""
    try:
        worker.close()
    except TimeoutError:
        try:
            worker.close()
        except TimeoutError as error:
            raise TimeoutError("Lowlat Worker cleanup unconfirmed after two close attempts") from error


def replay(devices, options, output=None):
    assert len(devices) == len(set(devices)) == 2
    assert options["rounds"] > 0
    if output is None and (options["enable_chip_swimlane"] or options["enable_dep_gen"]):
        output = build_output_prefix(CASE)
    chip = TestDS41Lowlat.load_callable()
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="a5",
        runtime=RUNTIME,
        disable_pgo=True,
    )
    try:
        handle = worker.register(chip)
        worker.init()
        with model.stage_model(worker, len(devices), release_on_close=True) as models:
            result = run(worker, handle, devices, options, output, models)
    except BaseException as error:
        try:
            _close_worker(worker)
        except BaseException as cleanup_error:
            raise error from cleanup_error
        raise
    _close_worker(worker)
    return result
