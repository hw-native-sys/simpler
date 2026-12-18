#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Exercise Graph Calendar cache modes inside the frozen DSpark EP2 full decode."""

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dspark_benchmark as dspark

ORCH = Path("next_levels/l2_decode_fwd_dspark/orchestration/l2_decode_fwd_dspark.cpp")
MARKOV_SELECT = re.compile(
    r"(?P<indent> +)// Spmd lm_head_select_rows_spmd: lm_head_select_rows\n"
    r"(?P=indent)CoreTaskArgs (?P<params>params_t\d+);\n"
    r"(?P=indent)(?P=params)\.add_output\((?P<output>selected_hidden_inline\d+)\);\n"
    r"(?P=indent)(?P=params)\.add_input\(proposal_row_indices\);\n"
    r"(?P=indent)(?P=params)\.add_input\(markov_normalized\);\n"
    r"(?P=indent)(?P=params)\.add_scalar\((?P<storage>storage_rows_inline\d+)\);\n"
    r"(?P=indent)(?P=params)\.add_scalar\((?P<rows>rows_inline\d+)\);\n"
    r"(?P=indent)(?P=params)\.add_scalar\((?P<hidden_rows>hidden_rows_inline\d+)\);\n"
    r"(?P=indent)(?P=params)\.launch_spec\.set_block_num\((?P<workers>workers_inline\d+)\);\n"
    r"(?P=indent)TaskOutputTensors (?P<result>task_\d+_outs) = rt_submit_aiv_task\("
    r"(?P<kernel>\d+), (?P=params)\);\n"
)
OUTPUTS = (
    "state_tokens",
    "state_meta",
    "active_widths",
    "accepted_ids",
    "accepted_counts",
    "draft_ids",
    "target_sampled_ids",
    "confidences",
    "committed",
)
ACTIVE_REQUESTS = (1, 3, 7, 8)
TARGET_ROWS_PER_REQUEST = dspark.TARGET_ROWS // dspark.BATCH
MARKOV_ROWS_PER_REQUEST = dspark.ROWS_PER_REQUEST - 1
MARKOV_SELECT_ROWS = 32
WALL_METRICS = ("p50_aicore_wall_us", "p95_aicore_wall_us")
REGRESSION_LIMITS: dict[str, float] = dict(zip(WALL_METRICS, (5.0, 10.0)))


def wrap_orchestration(source: str, mode: str) -> str:
    """Record the fixed 32-row storage branch of TP1 Markov row selection."""
    matches = list(MARKOV_SELECT.finditer(source))
    if (
        len(matches) != 1
        or source.count('extern "C" {') != 1
        or "int64_t markov_batch = std::max<int64_t>(submitted_requests, 1);" not in source
        or f"int64_t markov_rows = (markov_batch * {MARKOV_ROWS_PER_REQUEST});" not in source
    ):
        raise ValueError("prepared artifact does not contain the expected DSpark B8/TP1 Markov row selection")
    match = matches[0]
    if re.search(rf"\b{match['result']}\b", source[match.end() :]) or not re.search(
        rf"if \(\(selected_rows_inline\d+ <= 32\)\) \{{\n"
        rf" +int64_t {match['rows']} = .*;\n"
        rf" +int64_t row_blocks_inline\d+ = .*;\n"
        rf" +int64_t {match['storage']} = \(row_blocks_inline\d+ \* 32\);",
        source[: match.start()],
    ):
        raise ValueError("prepared Markov row selection has a different launch or dependency contract")
    helper = (
        "namespace {\n"
        "struct MarkovSelectConfig : simpler::hbg::ConfigBase {\n"
        "    explicit MarkovSelectConfig(int64_t workers) : workers(workers) {}\n"
        "    int64_t workers;\n"
        "    uint64_t hash() const { return simpler::hbg::config_hash(workers); }\n"
        "    bool operator==(const MarkovSelectConfig &other) const { return workers == other.workers; }\n"
        "};\n"
        "void submit_markov_row_select(const GraphTaskArgs &graph, const MarkovSelectConfig &config) {\n"
        "    CoreTaskArgs params;\n"
        "    params.add_output(graph.tensor(2).ref());\n"
        "    params.add_input(graph.tensor(0).ref());\n"
        "    params.add_input(graph.tensor(1).ref());\n"
        "    params.add_scalar(graph.scalar(0));\n"
        "    params.add_scalar(graph.scalar(1));\n"
        "    params.add_scalar(graph.scalar(2));\n"
        "    params.launch_spec.set_block_num(config.workers);\n"
        f"    rt_submit_aiv_task({match['kernel']}, params);\n"
        '}\n}  // namespace\n\nextern "C" {'
    )
    # Scalar values and tensor views can vary across requests. The bucket mode
    # aliases submissions that share storage width and launch size, whereas exact
    # mode separates each request row count into its own explicit calendar_hash.
    geometry = f"((static_cast<uint64_t>({match['storage']}) << 32) | static_cast<uint64_t>({match['workers']}))"
    calendar_hash = (
        f"({geometry} ^ (static_cast<uint64_t>({match['rows']}) * 1099511628211ULL))" if mode == "exact" else geometry
    )
    options = f", simpler::hbg::GraphSubmitOptions{{{calendar_hash}}}"
    config = f"MarkovSelectConfig{{{match['workers']}}}"
    statements = (
        "GraphTaskArgs markov_select;",
        "markov_select.add_input(proposal_row_indices, markov_normalized);",
        f"markov_select.add_output({match['output']});",
        f"markov_select.add_scalar({match['storage']}, {match['rows']}, {match['hidden_rows']});",
        f"rt_submit_graph(&submit_markov_row_select, markov_select, {config}{options});",
    )
    submit = "".join(f"{match['indent']}{stmt}\n" for stmt in statements)
    modified = source[: match.start()] + submit + source[match.end() :]
    return modified.replace('extern "C" {', helper, 1)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kernel_hashes(runtime_dir):
    cache = runtime_dir / ORCH.parents[1] / "cache"
    hashes = sorted(file_hash(path) for path in cache.glob("incore_*.bin"))
    if not hashes:
        raise ValueError(f"no cached business kernels in {cache}")
    return hashes


def prepare(args, daily):
    frozen = read_json(args.fixture / "prepared.json")
    if frozen["case"] != dspark.make_case(2) or set(frozen["artifact_runtimes"].values()) != {"host_build_graph"}:
        raise ValueError("expected the frozen DSpark B8 S4 128K EP2 HBG calendar fixture")
    if args.lib_commit != frozen["lib_commit"]:
        raise ValueError("use the Lib revision that produced the frozen fixture")
    if frozen.get("fixture", {}).get("initial_draft_count") != 0:
        raise ValueError("Calendar hash replay needs an empty-draft fixture; rerun DSpark prepare on CPU")
    original_build = Path(frozen["runtime_dir"])
    source = (original_build / ORCH).read_text(encoding="utf-8")
    wrapped = wrap_orchestration(source, args.mode)
    args.output.mkdir(parents=True, exist_ok=False)
    work_dir = args.scratch / args.output.name
    shutil.copytree(original_build, work_dir)
    (work_dir / ORCH).write_text(wrapped, encoding="utf-8")
    for name in ("frozen", "inputs.pkl"):
        (args.output / name).symlink_to((args.fixture / name).resolve(strict=True))
    meta = {
        **frozen,
        "runtime_dir": str(work_dir),
        "sampling": {"warmup": args.warmup, "rounds": args.rounds},
        "calendar_mode": args.mode,
        "fixture_source_sha256": file_hash(original_build / ORCH),
        "orchestration_sha256": file_hash(work_dir / ORCH),
        "fixture_inputs_sha256": file_hash(args.output / "inputs.pkl"),
    }
    dspark.prime(args, daily, meta)
    meta["business_kernel_sha256"] = kernel_hashes(work_dir)
    write_json(args.output / "prepared.json", meta)


@contextmanager
def gate_runtime_scope(runtime):
    from simpler_setup.runtime_builder import RuntimeBuilder

    original = RuntimeBuilder("a5").get_binaries("host_build_graph")
    identity = {
        "runtime_sha256": {
            name: file_hash(path.resolve(strict=True))
            for name, path in vars(original).items()
            if isinstance(path, Path)
        },
        "a5_calendar_host_contract_version": original.a5_calendar_host_contract_version,
        "gate_sha256": None,
    }
    if runtime is None:
        yield identity
        return

    from device_start_gate import file_stamp, validate_runtime_gate
    from golden import runner
    from simpler.comm_generation import CommGeneration

    manifest = validate_runtime_gate(runtime, "host_build_graph")
    if any(file_stamp(item["source"]) != item["stamp"] for item in manifest["original_binaries"].values()):
        raise ValueError("the original runtime changed after preparation of the device-start gate")
    expected = Path(manifest["wrappers"]["host_build_graph"]["original"]).resolve()
    variant = runtime / "host_build_graph"
    if original.host_path.resolve() != expected:
        raise ValueError(f"device-start gate wraps {expected}, but the worker selected {original.host_path}")
    snapshot = runtime.parents[1]
    identity["gate_sha256"] = {
        path: file_hash(snapshot / path)
        for path in manifest["snapshot_files"]
        if path.startswith("a5/onboard/host_build_graph/")
        or path in ("a5/dispatcher/libsimpler_aicpu_dispatcher.so", "pto_isa_build.json")
    }
    get_binaries = RuntimeBuilder.get_binaries

    def gated_binaries(builder, name, build=False, **kwargs):
        if builder.platform != "a5" or name != "host_build_graph":
            return get_binaries(builder, name, build=build, **kwargs)
        if build:
            raise ValueError("prepare the runtime and the device-start gate before allocating devices")
        binaries = get_binaries(builder, name, **kwargs)
        if binaries.host_path.resolve() != expected:
            raise ValueError(f"device-start gate wraps {expected}, but the worker selected {binaries.host_path}")
        return replace(
            binaries,
            host_path=variant / "libhost_runtime.so",
            aicpu_path=variant / "libaicpu_kernel.so",
            aicore_path=variant / "aicore_kernel.o",
            dispatcher_path=runtime.parent / "dispatcher/libsimpler_aicpu_dispatcher.so",
        )

    def use_prepared_gate(host, _directory, *, device_gate):
        # A second Golden shim would intercept prepare before this wrapper sees it.
        if not device_gate or Path(host).resolve() != variant / "libhost_runtime.so":
            raise ValueError("Golden selected a different device-start gate")
        return host

    with ExitStack() as stack:
        generation = CommGeneration()
        stack.callback(generation.close)
        stack.enter_context(patch.dict(os.environ, {"DSPARK_GATE_ROOTINFO": generation.rootinfo_path}))
        stack.enter_context(patch.object(RuntimeBuilder, "get_binaries", gated_binaries))
        stack.enter_context(patch.object(runner, "_build_rank_start_adapter", use_prepared_gate, create=True))
        yield identity


def request_order(first):
    offset = ACTIVE_REQUESTS.index(first)
    return ACTIVE_REQUESTS[offset:] + ACTIVE_REQUESTS[:offset]


def run(args, daily, meta):
    import cloudpickle
    import golden
    import torch
    from golden import runner
    from pypto.ir import DistributedConfig
    from pypto.runtime import bench

    devices = [int(value) for value in os.environ["TASK_DEVICE"].split(",")]
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("TASK_DEVICE must contain two distinct devices")
    sampling = meta["sampling"]
    requests = request_order(args.first_active_requests)
    gate_runtime = args.gate_runtime.resolve() if args.gate_runtime is not None else None
    attempt = args.output / f"first-{args.first_active_requests}"
    attempt.mkdir()
    write_json(attempt / "prepared.json", meta)
    os.environ.update(
        PYPTO_BENCH="1",
        PYPTO_BENCH_WARMUP=str(sampling["warmup"]),
        PYPTO_BENCH_ROUNDS=str(sampling["rounds"]),
        SIMPLER_DEVICE_STRACE_ENABLE="1",
    )
    os.chdir(args.output)
    entry = dspark.run_entry(args.lib, daily, meta["case"], devices, "dspark_calendar_entry")
    dspark.validate_replay_topology(entry, meta)
    if entry["ENGRAM_STORAGE"] != "device":
        raise ValueError("Calendar hash replay requires the prepared device Engram fixture")
    with (args.output / "inputs.pkl").open("rb") as stream:
        specs, config = cloudpickle.load(stream)
    config = dict(config, distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0))
    data = args.output / "frozen/data"
    frozen = dspark.load_frozen_inouts(args.lib / dspark.ENTRY, specs, data)
    # The rotation restores inputs and inspects these outputs on the host at each step.
    for spec in specs:
        if spec.name in frozen or spec.name in OUTPUTS:
            spec.resident = None
    ordered_args = runner._ordered_args
    original_resident = runner._run_l3_resident
    rounds = []
    outputs = {}
    slots = torch.arange(dspark.BATCH, dtype=torch.int32)

    class CaptureComplete(Exception):
        """Stop after raw collection and leave timing reduction outside the allocation."""

    def record_outputs(tensors):
        count = rounds[-1]
        result = {name: tensors[name].detach().clone() for name in OUTPUTS}
        reference = outputs.setdefault(count, result)
        if any(not torch.equal(value, reference[name]) for name, value in result.items()):
            raise ValueError(f"DSpark output changed between replays with {count} active requests")

    def restore(ordered_specs, tensors, *args, **kwargs):
        if kwargs.get("benchmark_dispatch_index") != len(rounds):
            raise ValueError("unexpected DSpark benchmark dispatch index")
        if rounds:
            record_outputs(tensors)
        elif not torch.equal(tensors["slot_ids"], slots.expand(len(devices), -1)):
            raise ValueError("expected the B8 fixture with all slots active")
        for name, value in frozen.items():
            tensors[name].view(torch.uint8).copy_(value)
        for name in OUTPUTS:
            if name not in frozen:
                tensors[name].zero_()
        count = requests[len(rounds) % len(requests)]
        tensors["slot_ids"][:, :count].copy_(slots[:count])
        tensors["slot_ids"][:, count:].fill_(-1)
        for name in ("attention_num_tokens", "moe_num_tokens"):
            tensors[name].fill_(count * TARGET_ROWS_PER_REQUEST)
        rounds.append(count)
        return ordered_args(ordered_specs, tensors, *args, **kwargs)

    def capture(log, **kwargs):
        (attempt / "benchmark.strace.log").write_text(log, encoding="utf-8")
        raise CaptureComplete

    def snapshot(compiled, specs, tensors, *call_args, **kwargs):
        try:
            return original_resident(compiled, specs, tensors, *call_args, **kwargs)
        except CaptureComplete:
            record_outputs(tensors)
            torch.save(outputs, attempt / "decode-outputs.pt")
            return None

    with (
        gate_runtime_scope(gate_runtime) as runtime_identity,
        dspark.cached_native_only(daily),
        entry["engram_projection_codegen"](),
        patch.object(runner, "_ordered_args", restore),
        patch.object(runner, "_run_l3_resident", snapshot),
        patch.object(bench, "_parse_stats_from_strace", capture),
        patch.object(bench, "_STRACE_LOG_LEVEL", "info"),
    ):
        started_at_ns = time.time_ns()
        result = golden.run(
            a5_default_runtime="host_build_graph",
            fn=entry["l3_decode_fwd_dspark"],
            specs=specs,
            config=config,
            golden_fn=None,
            golden_data=str(data),
            runtime_dir=meta["runtime_dir"],
            window_memory_source="device",
            persistent=True,
            reset_persistent_windows=False,
        )
    write_json(
        attempt / "device-status.json",
        {
            "devices": devices,
            "inout_resets": len(rounds),
            "passed": result.passed,
            "error": result.error,
            "active_requests_order": rounds,
            "runtime_identity": runtime_identity,
            "started_at_ns": started_at_ns,
            "command": sys.argv,
        },
    )
    if not result.passed or len(rounds) != sum(sampling.values()) or set(outputs) != set(requests):
        raise RuntimeError(result.error or "DSpark replay did not complete every frozen dispatch and collect outputs")


def wall_summary(samples):
    return {
        "p50_aicore_wall_us": statistics.median(samples),
        "p95_aicore_wall_us": statistics.quantiles(samples, n=20, method="inclusive")[-1],
    }


def record_rank_value(records, fields, value):
    invocation = int(fields["inv"])
    pid = int(fields["pid"])
    if pid in records[invocation]:
        raise ValueError(f"duplicate {fields['name']} record for invocation {invocation}, pid {pid}")
    records[invocation][pid] = value


def read_arm_trace(stream, kind):
    trace = SimpleNamespace(
        device_ids=defaultdict(dict),
        gates=defaultdict(dict),
        calendar_gates=defaultdict(dict),
        launch_ts=defaultdict(dict),
        aicore=defaultdict(dict),
        cache_events=defaultdict(Counter),
        training_us=defaultdict(dict),
        lookup_keys=defaultdict(list),
        miss_invocations=defaultdict(list),
        lookups_per_launch=defaultdict(dict),
        calendar_kinds=set(),
    )
    pending_lookups = Counter()
    for line in stream:
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        name = fields.get("name")
        if name in {"chip.run.bind.calendar.exchange", "chip.run.bind.calendar.election"}:
            raise ValueError("unexpected cross-rank calendar placement in independent replay")
        if "[DEVICE_START_GATE]" in line or "[CALENDAR_START_GATE]" in line:
            gates = trace.calendar_gates if "[CALENDAR_START_GATE]" in line else trace.gates
            epoch, device, peer = (int(fields[key]) for key in ("epoch", "device", "peer_epoch"))
            start, end = (int(fields[f"gate_{boundary}_cycles"]) for boundary in ("begin", "end"))
            if peer != epoch or start <= 0 or end < start or device in gates[epoch]:
                raise ValueError(f"invalid gate rendezvous: {line.rstrip()}")
            gates[epoch][device] = (int(fields["rank"]), end)
        elif "[STRACE]" in line:
            if name == "chip.run.runner_run.aicpu_launch":
                record_rank_value(trace.launch_ts, fields, int(fields["ts"]))
                record_rank_value(trace.lookups_per_launch, fields, pending_lookups.pop(int(fields["pid"]), 0))
            elif name == "chip.run.runner_run.device_wall":
                record_rank_value(trace.device_ids, fields, int(fields["dev_id"]))
            elif name == "chip.run.runner_run.aicore_wall":
                values = tuple(int(fields[key]) for key in ("dur", "aicore_start_cycle", "aicore_cnt_hz"))
                record_rank_value(trace.aicore, fields, values)
        elif "A5 calendar: " in line and "kind" in fields:
            trace.calendar_kinds.add(fields["kind"])
            if fields["kind"] != kind or fields.get("rows") != str(MARKOV_SELECT_ROWS):
                continue
            event = line.split("A5 calendar: ", 1)[1].split()[0]
            pid, key = int(fields["pid"]), fields["key"]
            if event == "STORE":
                trace.training_us[pid][key] = int(fields["training_us"])
            elif event in {"MISS", "HIT"}:
                if event == "HIT" and key not in trace.training_us[pid]:
                    raise ValueError(f"hit before successful PGO publication for pid {pid}, key {key}")
                trace.lookup_keys[pid].append(key)
                pending_lookups[pid] += 1
                if event == "MISS":
                    trace.miss_invocations[pid].append(len(trace.lookup_keys[pid]))
            else:
                raise ValueError(f"unexpected graph cache event: {line.rstrip()}")
            trace.cache_events[pid][event] += 1
    return trace


def start_timing(trace, invocations):
    enqueue_skew = []
    for invocation in invocations:
        launch = trace.launch_ts[invocation].values()
        enqueue_skew.append((max(launch) - min(launch)) / 1000.0)

    def distribution(values):
        return {
            "p50_us": statistics.median(values),
            "p95_us": statistics.quantiles(values, n=20, method="inclusive")[-1],
        }

    def gate_spread(gates):
        if not gates:
            return None
        spreads = []
        for invocation in invocations:
            offsets = []
            for pid, (_, start_tick, frequency) in trace.aicore[invocation].items():
                _, gate_end = gates[invocation][trace.device_ids[invocation][pid]]
                if start_tick < gate_end or frequency <= 0:
                    raise ValueError(f"business AICore started before its gate at invocation {invocation}, pid {pid}")
                offsets.append((start_tick - gate_end) * 1e6 / frequency)
            spreads.append(max(offsets) - min(offsets))
        return distribution(spreads)

    return {
        "gate_epochs_per_rank": len(trace.gates),
        "host_aicpu_enqueue_skew": distribution(enqueue_skew),
        "gate_end_to_aicore_start_offset_spread": gate_spread(trace.gates),
        "calendar_gate_epochs_per_rank": len(trace.calendar_gates),
        "verified_start_gate_epochs_per_rank": {
            gate: len(epochs)
            for gate, epochs in (("device", trace.gates), ("calendar", trace.calendar_gates))
            if epochs
        },
        "calendar_gate_end_to_aicore_start_offset_spread": gate_spread(trace.calendar_gates),
    }


def parse_arm(output, *, require_start_gate=False):
    meta = read_json(output / "prepared.json")
    status = read_json(output / "device-status.json")
    warmup, rounds = (meta["sampling"][phase] for phase in ("warmup", "rounds"))
    total = rounds + warmup
    devices = set(status["devices"])
    if not status["passed"] or status["inout_resets"] != total or len(devices) != 2:
        raise ValueError(f"{output} did not run all rounds on two devices")
    observed_order = status["active_requests_order"]
    if len(observed_order) != total:
        raise ValueError(f"{output} has an incomplete active-request sequence")
    requests = request_order(observed_order[0])
    if observed_order != [requests[i % len(requests)] for i in range(total)]:
        raise ValueError(f"{output} did not restore the expected active-request sequence")
    kind = "graph_bucket"
    with (output / "benchmark.strace.log").open(encoding="utf-8") as stream:
        trace = read_arm_trace(stream, kind)
    if kind not in trace.calendar_kinds and "unified_graph" in trace.calendar_kinds:
        raise ValueError(f"{output} used a unified Graph calendar; this comparison requires per-Graph cache keys")
    ranks = set(trace.cache_events)
    expected_invocations = set(range(1, total + 1))
    if (
        set(trace.device_ids) != expected_invocations
        or any(row != trace.device_ids[1] for row in trace.device_ids.values())
        or set(trace.device_ids[1].values()) != devices
        or set(trace.device_ids[1]) != ranks
        or len(ranks) != 2
        or any(
            set(table) != expected_invocations or any(set(row) != ranks for row in table.values())
            for table in (trace.aicore, trace.launch_ts)
        )
    ):
        raise ValueError(f"{output} is missing timing, physical device or Graph cache evidence for either rank")
    if set(trace.lookups_per_launch) != expected_invocations or any(
        set(row) != ranks or any(count != 1 for count in row.values()) for row in trace.lookups_per_launch.values()
    ):
        raise ValueError(f"{output} did not identify one 32-row Markov Graph lookup per dispatch and rank")
    for gates, required, label in (
        (trace.gates, require_start_gate and not trace.calendar_gates, "device start"),
        (
            trace.calendar_gates,
            status["runtime_identity"]["gate_sha256"] is not None or (require_start_gate and not trace.gates),
            "calendar start",
        ),
    ):
        if (required or gates) and (
            set(gates) != expected_invocations
            or any(set(row) != devices or {event[0] for event in row.values()} != {0, 1} for row in gates.values())
        ):
            raise ValueError(f"{output} is missing matching {label} gate peer epochs")
    plans = len(requests) if meta["calendar_mode"] == "exact" else 1
    steady_keys = {}
    for pid, events in trace.cache_events.items():
        keys = trace.lookup_keys[pid]
        recurring = keys
        trained = len(set(keys))
        expected = Counter(MISS=trained, STORE=trained, HIT=total - trained)
        if (
            events != expected
            or len(keys) != total
            or len(set(recurring)) != plans
            or any(key != recurring[index % plans] for index, key in enumerate(recurring))
        ):
            raise ValueError(f"unexpected {kind} cache activity on pid {pid}: {events}, keys={keys}")
        steady_keys[pid] = recurring[:plans]
    samples = {i: max(event[0] for event in trace.aicore[i].values()) / 1000.0 for i in range(warmup + 1, total + 1)}
    by_variant = {count: [] for count in ACTIVE_REQUESTS}
    for invocation, wall in samples.items():
        by_variant[observed_order[invocation - 1]].append(wall)
    return {
        "devices": status["devices"],
        "sampling": meta["sampling"],
        "runtime_identity": status["runtime_identity"],
        "started_at_ns": status["started_at_ns"],
        "command": status["command"],
        "active_requests_order": observed_order,
        "first_active_requests": requests[0],
        "device_by_pid": trace.device_ids[1],
        **start_timing(trace, samples),
        "training_us_by_key_and_pid": trace.training_us,
        "training_us_by_pid": {pid: sum(costs.values()) for pid, costs in trace.training_us.items()},
        "graph_events_by_pid": trace.cache_events,
        "keys_by_pid": steady_keys,
        "measured_graph_misses": {pid: [inv for inv in trace.miss_invocations[pid] if inv > warmup] for pid in ranks},
        **wall_summary(list(samples.values())),
        "active_request_variants": {
            count: {"normalized_rows": count * MARKOV_ROWS_PER_REQUEST, "rounds": len(values), **wall_summary(values)}
            for count, values in by_variant.items()
        },
        "slowest_rank_aicore_wall_us": list(samples.values()),
    }


def compare(args):
    import torch

    exact = read_json(args.exact / "prepared.json")
    bucket = read_json(args.bucket / "prepared.json")
    if (exact["calendar_mode"], bucket["calendar_mode"]) != ("exact", "bucket"):
        raise ValueError("select one exact arm and one explicit bucket arm")
    matched = (
        "case",
        "fixture",
        "sampling",
        "lib_commit",
        "fixture_source_sha256",
        "fixture_inputs_sha256",
        "business_kernel_sha256",
    )
    if any(exact[key] != bucket[key] for key in matched):
        raise ValueError("EP2 arms differ in input, sampling, workload source, or business kernels")
    records = {
        arm: parse_arm(path, require_start_gate=args.require_start_gate)
        for arm, path in (("exact", args.exact), ("bucket", args.bucket))
    }
    for key in (
        "verified_start_gate_epochs_per_rank",
        "devices",
        "runtime_identity",
        "active_requests_order",
    ):
        if records["exact"][key] != records["bucket"][key]:
            raise ValueError(f"EP2 arms differ in {key}")
    exact_outputs = torch.load(args.exact / "decode-outputs.pt", map_location="cpu", weights_only=True)
    bucket_outputs = torch.load(args.bucket / "decode-outputs.pt", map_location="cpu", weights_only=True)
    if set(exact_outputs) != set(ACTIVE_REQUESTS) or set(bucket_outputs) != set(ACTIVE_REQUESTS):
        raise ValueError("EP2 arms must report outputs for every active-request input")
    for count in ACTIVE_REQUESTS:
        for name in OUTPUTS:
            if not torch.equal(exact_outputs[count][name], bucket_outputs[count][name]):
                raise ValueError(f"DSpark output differs for {name} at {count} active requests")
    if args.reference_outputs is not None:
        reference = torch.load(args.reference_outputs, map_location="cpu", weights_only=True)
        for name in OUTPUTS:
            if not torch.equal(exact_outputs[dspark.BATCH][name], reference[name]):
                raise ValueError(f"Full-B8 DSpark output differs from the unwrapped reference for {name}")

    def deltas(exact_stats, bucket_stats):
        return {name: 100 * (bucket_stats[name] / exact_stats[name] - 1) for name in WALL_METRICS}

    variant_deltas = {
        count: deltas(
            records["exact"]["active_request_variants"][count], records["bucket"]["active_request_variants"][count]
        )
        for count in ACTIVE_REQUESTS
    }
    trained_before_sampling = all(not any(record["measured_graph_misses"].values()) for record in records.values())
    gates = records["exact"]["verified_start_gate_epochs_per_rank"]
    start_gate_verified = bool(gates)
    result = {
        **records,
        "run_order": sorted(records, key=lambda arm: records[arm]["started_at_ns"]),
        "kernel_count": len(exact["business_kernel_sha256"]),
        "output_elements_equal_by_active_requests": {
            count: sum(exact_outputs[count][name].numel() for name in OUTPUTS) for count in ACTIVE_REQUESTS
        },
        "unwrapped_reference_active_requests": dspark.BATCH if args.reference_outputs is not None else None,
        "unwrapped_reference_sha256": file_hash(args.reference_outputs) if args.reference_outputs else None,
        "percentage_delta": deltas(records["exact"], records["bucket"]),
        "active_request_variant_percentage_deltas": variant_deltas,
        "performance_limits_pct": REGRESSION_LIMITS,
        "trained_before_sampling": trained_before_sampling,
        "start_gate_verified": start_gate_verified,
        "verified_start_gate_epochs_per_rank": gates,
        "within_performance_limits": trained_before_sampling
        and start_gate_verified
        and all(
            delta <= REGRESSION_LIMITS[name] for variant in variant_deltas.values() for name, delta in variant.items()
        ),
    }
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True, dest="stage")
    for stage in ("prepare", "run"):
        command = stages.add_parser(stage)
        command.add_argument("--lib", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if stage == "prepare":
            command.add_argument("--fixture", required=True, type=Path)
            command.add_argument("--scratch", required=True, type=Path)
            command.add_argument("--mode", required=True, choices=("exact", "bucket"))
            command.add_argument("--warmup", default=10, type=int)
            command.add_argument("--rounds", default=100, type=int)
        else:
            command.add_argument("--gate-runtime", type=Path, help="validated test wrapper runtime/a5/onboard")
            command.add_argument("--first-active-requests", type=int, choices=ACTIVE_REQUESTS, default=1)
    command = stages.add_parser("compare")
    for flag in ("exact", "bucket", "output"):
        command.add_argument(f"--{flag}", required=True, type=Path)
    command.add_argument("--reference-outputs", type=Path)
    command.add_argument("--require-start-gate", action="store_true")
    args = parser.parse_args()
    if args.stage == "compare":
        compare(args)
        return
    args.lib, args.output = args.lib.resolve(), args.output.resolve()
    args.lib_commit = subprocess.check_output(["git", "-C", str(args.lib), "rev-parse", "HEAD"], text=True).strip()
    sys.path[:0] = [str(args.lib), str((args.lib / dspark.ENTRY).parent)]
    daily = dspark.daily_runner(args.lib)
    if args.stage == "prepare":
        args.fixture, args.scratch = args.fixture.resolve(), args.scratch.resolve()
        if min(args.warmup, args.rounds) < 2 * len(ACTIVE_REQUESTS):
            parser.error("each variant needs at least two warmup and two measured rounds")
        prepare(args, daily)
    else:
        meta = read_json(args.output / "prepared.json")
        if meta["lib_commit"] != args.lib_commit:
            raise ValueError("use the Lib revision that produced the frozen fixture")
        run(args, daily, meta)


if __name__ == "__main__":
    main()
