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
# Resolve Lib before importing its harness. Keep report-only commands independent of Torch.
"""Benchmark A5 DSpark S4 128K Lib cases and export their HBG calendar swimlanes."""

import argparse
import ast
import copy
import importlib.util
import json
import math
import os
import pickle
import runpy
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ENTRY = Path("models/deepseek_v4_1_flash/decode_fwd_dspark.py")
BATCH = 8
ROWS_PER_REQUEST = 4
START_POSITION = 131072
TARGET_ROWS = BATCH * ROWS_PER_REQUEST
ARTIFACT_RUNTIME = {"host_build_graph": "host_build_graph", "tensormap_and_ringbuffer": "tensormap_and_ringbuffer"}
RESIDENT_INOUT_CACHE_POOLS = frozenset(
    {
        "window_cache_pool",
        "window_cache_scale_pool",
        "compressed_cache_pool",
        "compressed_cache_scale_pool",
        "index_cache_pool",
        "index_cache_scale_pool",
        "draft_window_cache",
        "draft_window_cache_scale",
    }
)
RESIDENT_INOUT_CACHE_PAIRS = (
    ("window_cache_pool", "window_cache_scale_pool"),
    ("compressed_cache_pool", "compressed_cache_scale_pool"),
    ("index_cache_pool", "index_cache_scale_pool"),
    ("draft_window_cache", "draft_window_cache_scale"),
)


def daily_runner(lib):
    spec = importlib.util.spec_from_file_location("lib_ci_perf", lib / ".github/scripts/ci_perf.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the Lib performance runner from {lib}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_case(ep, batch=BATCH):
    return {
        "case_id": f"dsv4.1-flash-decode-fwd-dspark-ep{ep}-tp1-b{batch}-s4-128k",
        "entrypoint": str(ENTRY),
        "platform": "a5",
        "device_count": ep,
        "arguments": [
            "--ep",
            str(ep),
            "--dp",
            str(ep),
            "--lm-head-tp",
            "1",
            "--decode-batch",
            str(batch),
            "--active-requests",
            str(batch),
            "--start-pos",
            str(START_POSITION),
            "--experts-per-rank",
            "6",
            "--draft-experts-per-rank",
            "2",
            "--balanced-routing",
            "--weight-bank-size",
            "1",
            "--draft-weight-bank-size",
            "1",
            "--packed-routed-weights",
            "--engram-storage",
            "device",
            "--engram-parallel-size",
            str(min(ep, 4)),
            "--engram-table-rows",
            "16000000",
        ],
    }


def apply_fixture(specs, ep, batch):
    import torch
    from golden import TensorSpec

    config = importlib.import_module("config")
    state = importlib.import_module("decode_metadata")
    actual = (config.DECODE_BATCH, config.DECODE_SEQ, config.EP_SIZE)
    target_rows = batch * ROWS_PER_REQUEST
    expected = (batch, ROWS_PER_REQUEST, ep)
    if actual != expected:
        raise ValueError(f"Expected B{batch} S4 capacity and EP{ep}, got (batch, width, EP) {actual}")
    named = {spec.name: spec for spec in specs if isinstance(spec, TensorSpec)}
    metadata = named["state_meta"].init_value
    if not torch.all(metadata[..., state.STATE_COMMITTED] == START_POSITION):
        raise ValueError("The native fixture must start every request at 131072")
    if not torch.all(named["attention_num_tokens"].create_tensor() == target_rows):
        raise ValueError(f"Expected {target_rows} target verification rows per card")
    if torch.any(metadata[..., state.STATE_DRAFT_COUNT] != 0):
        raise ValueError("The native DSpark fixture must begin with an empty draft pool")
    return {
        "batch_per_card": batch,
        "start_position": START_POSITION,
        "target_rows_per_card": target_rows,
        "initial_draft_count": 0,
        "lm_head_tp": 1,
        "logical_experts_per_card": {"target": 6, "drafter": 2},
        "expert_mapping": "no-redundancy approximation",
        "engram": {"storage": "device", "group_size": min(ep, 4), "table_rows": 16000000},
        "weights": {"target_banks": 1, "draft_banks": 1, "packed_routed": True},
    }


def run_entry(lib, daily, case, devices, name, extra=()):
    sys.argv = [*daily.model_argv({"platform": "a5"}, case, devices), *extra]
    return runpy.run_path(str(lib / ENTRY), run_name=name)


def validate_replay_topology(entry, meta):
    fixture = meta["fixture"]
    batch = fixture["batch_per_card"]
    expected = (batch, fixture["target_rows_per_card"] // batch, meta["case"]["device_count"])
    actual = (entry["DECODE_BATCH"], entry["ROWS"], entry["EP_SIZE"])
    if actual != expected:
        raise ValueError(f"DSpark (batch, width, EP) mismatch: prepared {expected}, Lib imports {actual}")


def compile_cached(build, runner):
    from pypto.runtime.device_runner import _compile_and_assemble

    children = sorted((build / "next_levels").glob("*/kernel_config.py"))
    if not children:
        raise ValueError("no compiled DSpark chip callables")
    runner._setup_runtime_dir(str(build), compile_label="DSpark benchmark", platform="a5")
    for child in children:
        _compile_and_assemble(child.parent, "a5")
    return {child.parent.name: runner._artifact_runtime(child) for child in children}


def prepare_rank_start(runner, build, case, runtime):
    """Warm the gate selected by Golden for the generated multi-rank schedule."""
    build_adapter = getattr(runner, "_build_rank_start_adapter", None)
    if build_adapter is None or not runner._is_collective_schedule(
        build / "orchestration/host_orch.py", case["device_count"]
    ):
        return

    from simpler_setup.runtime_builder import RuntimeBuilder

    host = RuntimeBuilder("a5").get_binaries(runtime).host_path
    adapter = build_adapter(host, build.resolve(), device_gate=runtime == "host_build_graph")
    if not adapter.is_file():
        raise RuntimeError(f"Golden rank start adapter missing after preparation: {adapter}")


@contextmanager
def cached_native_only(daily):
    """Golden links its rank start adapter outside the PyPTO compiler cache."""
    from golden import runner

    build_adapter = getattr(runner, "_build_rank_start_adapter", None)

    def reject_build(*args, **kwargs):
        raise RuntimeError("Golden rank start adapter cache miss; run prime on CPU before replay")

    with daily.cached_native_only():
        if build_adapter is None:
            yield
            return

        def cached_adapter(host, work_dir, *, device_gate):
            # Golden owns the cache key. Restrict the compiler guard to this
            # lookup so worker subprocesses can still start normally.
            with patch.object(runner, "subprocess", SimpleNamespace(run=reject_build), create=True):
                return build_adapter(host, work_dir, device_gate=device_gate)

        with patch.object(runner, "_build_rank_start_adapter", cached_adapter):
            yield


def prime(args, daily, meta):
    """Populate and verify CPU-side caches for an existing prepared fixture."""
    from golden import runner

    os.chdir(args.output)
    build = Path(meta["runtime_dir"])
    expected = meta["artifact_runtimes"]
    if compile_cached(build, runner) != expected:
        raise ValueError("prepared chip callable runtime changed")
    prepare_rank_start(runner, build, meta["case"], meta["runtime"])
    with cached_native_only(daily):
        if compile_cached(build, runner) != expected:
            raise ValueError("prepared chip callable runtime changed")
        prepare_rank_start(runner, build, meta["case"], meta["runtime"])
    print("CPU-only replay cache check passed.", flush=True)


def prepare(args, daily, case):
    import cloudpickle
    import golden
    import torch
    from golden import ScalarSpec, TensorSpec, runner

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "prepared.json").exists():
        raise ValueError("use a new output directory")
    original = golden.run
    sampling = dict(daily.load_manifest("a5")["sampling"])
    if args.rounds is not None:
        sampling["rounds"] = args.rounds
    # Lib uses the full loop length to size page tables and choose resident tensors.
    sampling["warmup"] = max(1, sampling["warmup"])
    os.environ.update(
        PYPTO_BENCH="1",
        PYPTO_BENCH_WARMUP=str(sampling["warmup"]),
        PYPTO_BENCH_ROUNDS=str(sampling["rounds"]),
        PYPTO_LIB_A5_RUNTIME=args.runtime,
    )
    prepared = None

    def capture(**kwargs):
        nonlocal prepared
        if prepared is not None:
            raise ValueError("DSpark must call golden.run once")
        fixture = apply_fixture(kwargs["specs"], args.ep, args.batch)
        fixture["decode_steps"] = sampling["warmup"] + sampling["rounds"]
        prepared = {
            "case": case,
            "fixture": fixture,
            "sampling": sampling,
            "lib_commit": args.lib_commit,
            "runtime": args.runtime,
        }
        print(json.dumps(prepared), flush=True)
        if args.stage == "inspect":
            return SimpleNamespace(passed=True)
        result = original(**{**kwargs, "compile_only": True})
        if not result.passed:
            raise RuntimeError(result.error or "DSpark compilation failed")
        build = Path(result.work_dir).resolve()
        runtimes = compile_cached(build, runner)
        if set(runtimes.values()) != {ARTIFACT_RUNTIME[args.runtime]}:
            raise ValueError(f"expected {ARTIFACT_RUNTIME[args.runtime]} callables, got {runtimes}")
        prepare_rank_start(runner, build, case, args.runtime)
        specs = kwargs["specs"]
        tensors = [spec for spec in specs if isinstance(spec, TensorSpec)]
        scalars = [spec for spec in specs if isinstance(spec, ScalarSpec)]
        torch.manual_seed(0)
        runner._prepare_inputs(specs, tensors, scalars, None, output / "frozen", True)
        cleaned = [copy.copy(spec) for spec in specs]
        for spec in cleaned:
            if isinstance(spec, TensorSpec):
                spec.init_value = None
        with (output / "inputs.pkl").open("wb") as f:
            cloudpickle.dump((cleaned, kwargs["config"]), f)
        prepared.update(runtime_dir=str(build), artifact_runtimes=runtimes)
        return result

    os.chdir(output)
    golden.run = capture
    try:
        entry = run_entry(args.lib, daily, case, list(range(args.ep)), "__main__", ("--compile-only",))
    finally:
        golden.run = original
    if prepared is None:
        raise ValueError("entry did not provide a DSpark fixture")
    if entry["decode_steps"] != prepared["fixture"]["decode_steps"]:
        raise ValueError("Lib prepared a different number of decode steps than requested")
    if args.stage == "prepare":
        torch.save(entry["_draft_hc_head_reference"](), output / "draft-head-reference.pt")
        daily.write_json(output / "prepared.json", prepared)


def load_frozen_inouts(entry, specs, data, *, exclude=()):
    import torch

    module = ast.parse(entry.read_bytes(), filename=str(entry))
    fn = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "l3_decode_fwd_dspark")
    names = {
        arg.arg
        for arg in fn.args.args
        if isinstance(arg.annotation, ast.Subscript)
        and isinstance(arg.annotation.value, ast.Attribute)
        and arg.annotation.value.attr == "InOut"
    }
    if not {"state_meta", "state_tokens"} <= names <= {spec.name for spec in specs}:
        raise ValueError("DSpark InOut signature changed")
    excluded = set(exclude)
    if not excluded <= names or excluded & {"state_meta", "state_tokens"}:
        raise ValueError("Invalid resident DSpark InOut exclusion set")
    for data_name, scale_name in RESIDENT_INOUT_CACHE_PAIRS:
        if data_name in names and scale_name in names and ((data_name in excluded) != (scale_name in excluded)):
            raise ValueError(f"Resident DSpark cache pair ({data_name}, {scale_name}) must not be split")
    return {
        name: torch.load(data / "in" / f"{name}.pt", weights_only=True, mmap=True).view(torch.uint8)
        for name in sorted(names - excluded)
    }


@contextmanager
def restore_inouts_between_trace_passes(entry, specs, data):
    """Restore recurrent host InOut tensors before PyPTO's graph and timing dispatches."""
    import torch
    from golden import runner
    from golden.runner import _strip_ssa_suffix
    from pypto.runtime import distributed_runner as runtime

    resident_caches = RESIDENT_INOUT_CACHE_POOLS & {spec.name for spec in specs}
    frozen = load_frozen_inouts(entry, specs, data, exclude=resident_caches)
    resets = SimpleNamespace(count=0)
    for spec in specs:
        if spec.name in resident_caches:
            spec.resident = "stacked"
        elif spec.name in frozen:
            spec.resident = None

    def with_restore(dispatch):
        # Both one-shot and prepared dispatch receive the live host tensors by name.
        def run(owner, scope, tensors, *args, **kwargs):
            inouts = {}
            for param, tensor in tensors.items():
                name = _strip_ssa_suffix(param)
                if name in frozen:
                    if name in inouts:
                        raise ValueError(f"Ambiguous host InOut tensor {name} for DSpark trace replay")
                    inouts[name] = tensor
            for name, reference in frozen.items():
                tensor = inouts.get(name)
                if tensor is None or not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"Expected host InOut tensor {name} for DSpark trace replay")
                tensor.view(torch.uint8).copy_(reference)
            resets.count += 1
            return dispatch(owner, scope, tensors, *args, **kwargs)

        return run

    readback = runner._readback_resident_outputs

    def skip_cache_pool_readback(rt, resident_specs, handles, tensors):
        kept = [spec for spec in resident_specs if spec.name not in resident_caches]
        return readback(rt, kept, handles, tensors)

    prepared = runtime.DistributedWorker
    with (
        patch.object(runner, "_readback_resident_outputs", skip_cache_pool_readback),
        patch.object(runtime, "_dispatch", with_restore(runtime._dispatch)),
        patch.object(prepared, "_submit_prepared_native", with_restore(prepared._submit_prepared_native)),
    ):
        yield resets


def validate_decode_steps(meta):
    sampling = meta["sampling"]
    steps = sampling["warmup"] + sampling["rounds"]
    if meta["fixture"].get("decode_steps") != steps:
        raise ValueError("DSpark needs a matching multi-step fixture; rerun prepare on CPU")
    return steps


def validate_committed(meta, committed):
    """Each active request commits at least one token and at most its verification width per step."""
    steps = validate_decode_steps(meta)
    fixture = meta["fixture"]
    start = fixture["start_position"]
    if (
        not isinstance(committed, list)
        or len(committed) != meta["case"]["device_count"]
        or any(not isinstance(row, list) or len(row) != fixture["batch_per_card"] for row in committed)
        or any(
            type(pos) is not int or not steps <= pos - start <= steps * ROWS_PER_REQUEST
            for row in committed
            for pos in row
        )
    ):
        raise ValueError(f"Invalid final committed positions for {steps} DSpark decode steps")


def validate_outputs(entry, tensors, expected_draft):
    import torch

    submitted_rows = tensors["attention_num_tokens"].clamp(min=0, max=entry["TARGET_ROWS"])
    active_requests = ((submitted_rows + entry["ROWS"] - 1) // entry["ROWS"]).tolist()
    entry["_validate_compact_metadata"](tensors, active_requests)
    if active_requests != [entry["DECODE_BATCH"]] * entry["EP_SIZE"]:
        raise ValueError("DSpark submitted fewer requests than the prepared fixture")
    for rank, count in enumerate(active_requests):
        if not torch.all(tensors["active_widths"][rank, :count] == entry["ROWS"]):
            raise ValueError(f"Rank {rank} did not verify {entry['ROWS']} rows per active request")
        draft_hidden = tensors["draft_head_hidden"][rank, :count]
        torch.testing.assert_close(draft_hidden, expected_draft.expand_as(draft_hidden), rtol=0, atol=2**-8)
    entry["_validate_published_metadata"](tensors, active_requests)


def replay(args, daily, meta):
    import cloudpickle
    import golden
    import torch
    from pypto.ir import DistributedConfig

    case = meta["case"]
    selected = [int(value) for value in os.environ["TASK_DEVICE"].split(",")]
    if len(selected) != case["device_count"] or len(set(selected)) != len(selected):
        raise ValueError("TASK_DEVICE does not match the prepared topology")
    sampling = meta["sampling"]
    trace_level = args.trace_level if args.stage == "trace" else 0
    os.environ.update(
        PYPTO_BENCH="0" if trace_level else "1",
        PYPTO_BENCH_WARMUP=str(sampling["warmup"]),
        PYPTO_BENCH_ROUNDS=str(sampling["rounds"]),
        SIMPLER_DEVICE_STRACE_ENABLE="1",
    )
    os.chdir(args.output)
    data = args.output / "frozen/data"
    record = {"passed": False, "devices": selected, "verification": "native entry validation pending"}
    try:
        if meta.get("fixture", {}).get("initial_draft_count") != 0:
            raise ValueError("DSpark replay needs an empty-draft fixture; rerun prepare on CPU")
        validate_decode_steps(meta)
        entry = run_entry(args.lib, daily, case, selected, "dspark_replay_entry")
        validate_replay_topology(entry, meta)
        if entry["ENGRAM_STORAGE"] != "device":
            raise ValueError("DSpark replay requires the prepared device Engram fixture")
        reference = args.output / "draft-head-reference.pt"
        try:
            expected_draft = torch.load(reference, weights_only=True, map_location="cpu")
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
            raise ValueError(f"Cannot load {reference}; rerun DSpark prepare on CPU") from error
        if not torch.is_tensor(expected_draft) or tuple(expected_draft.shape) != (entry["D"],):
            raise ValueError(f"Invalid draft-head reference in {reference}; rerun DSpark prepare on CPU")
        if expected_draft.dtype != torch.bfloat16:
            raise ValueError(f"Invalid draft-head reference dtype in {reference}; rerun DSpark prepare on CPU")
        with (args.output / "inputs.pkl").open("rb") as f:
            specs, cfg = cloudpickle.load(f)
        cfg = dict(
            cfg,
            distributed_config=DistributedConfig(device_ids=selected, num_sub_workers=0),
            enable_chip_swimlane=trace_level,
        )
        # Only the paired dependency and timing captures replay the same step.
        restore = restore_inouts_between_trace_passes(args.lib / ENTRY, specs, data) if trace_level else nullcontext()
        with (
            entry["engram_projection_codegen"](),
            cached_native_only(daily),
            restore as resets,
        ):
            result = golden.run(
                a5_default_runtime="host_build_graph",
                fn=entry["l3_decode_fwd_dspark"],
                specs=specs,
                config=cfg,
                golden_fn=None,
                golden_data=str(data),
                runtime_dir=meta["runtime_dir"],
                window_memory_source="device",
                persistent=True,
                reset_persistent_windows=False,
                return_tensors=True,
            )
        if resets is not None:
            record["inout_resets"] = resets.count
        record["error"] = str(result.error)
        if result.bench is not None:
            record["benchmark"] = daily.benchmark_payload(result.bench)
            record["device_wall_samples"] = record["benchmark"]["device_wall_samples"]
        if not result.passed:
            raise RuntimeError(result.error or "DSpark execution failed")
        if not trace_level and result.bench is None:
            raise RuntimeError("DSpark benchmark collected no timing samples; check device STRACE and replay")
        if resets is not None and resets.count != 2:
            raise ValueError(f"Expected two frozen-state restores for trace capture, got {resets.count}")
        validate_outputs(entry, result.tensors, expected_draft)
        if not trace_level:
            committed = result.tensors["state_meta"][..., entry["state_ops"].STATE_COMMITTED].tolist()
            record["final_committed"] = committed
            validate_committed(meta, committed)
        record.update(passed=True, verification="native DSpark output checks passed")
    except Exception as error:
        record.update(error=str(error), verification="native DSpark validation failed")
        raise
    finally:
        daily.write_json(args.output / ("trace-result.json" if trace_level else "raw-result.json"), record)


def dispatch_captures(root):
    """Pair each rank's Host graph with the matching Device execution."""
    from simpler_setup.tools.swimlane_converter import _capture_records_path

    for dispatch in sorted(root.rglob("rank*/d[0-9]*")):
        if dispatch.is_dir():
            records = _capture_records_path(dispatch)
            if records is not None:
                yield dispatch, records


def capture_trace(args, daily, meta):
    import fcntl

    from pypto.runtime import runner

    if set(meta["artifact_runtimes"].values()) != {"host_build_graph"}:
        raise ValueError("DSpark trace replay requires a prepared A5 HBG calendar artifact")
    build = Path(meta["runtime_dir"])
    raw = build / "dfx_outputs"
    captures = args.output / "traces"
    captures.mkdir(exist_ok=True)
    with (build / ".dspark-trace.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if raw.is_dir() and any(raw.iterdir()):
            raise FileExistsError(f"Archive the existing capture before replay: {raw}")
        # Keep PyPTO's two-pass pairing and name maps. Render only after release.
        with patch.object(runner, "_generate_swimlane", return_value=None):
            replay(args, daily, meta)
        ranks = {dispatch.parent.name for dispatch, _ in dispatch_captures(raw)}
        if len(ranks) != meta["case"]["device_count"]:
            raise ValueError(f"Missing rank captures under {raw}: {sorted(ranks)}")
        capture = Path(tempfile.mkdtemp(prefix=f"l{args.trace_level}-", dir=captures))
        raw.rename(capture / "dfx_outputs")
    print(capture)


def worker_span_us(records, deps):
    blocks = records["aicore_tasks"]
    clock = records["metadata"]["clock_freq_hz"]
    if not blocks or clock <= 0 or any(not 0 < block[3] <= block[4] for block in blocks):
        raise ValueError("Missing or invalid AICore block timing")
    if records.get("calendar_task_events", {}).get("dropped", 0):
        raise ValueError("HBG calendar scheduler records were dropped")
    expected = Counter()
    for task in deps["tasks"]:
        slots = sum(kernel >= 0 for kernel in task["kernel_ids"])
        if slots:
            task_id = int(task["task_id"])
            expected.update({(task_id, block): slots for block in range(task["block_num"])})
    actual = Counter((block[1], block[6]) for block in blocks)
    if actual != expected:
        missing = sum((expected - actual).values())
        extra = sum((actual - expected).values())
        raise ValueError(f"AICore block coverage differs from dep-gen ({missing} missing, {extra} extra)")
    return (max(block[4] for block in blocks) - min(block[3] for block in blocks)) * 1e6 / clock


def convert_trace(raw, perfetto, level, span):
    with tempfile.TemporaryDirectory(dir=perfetto.parent) as directory:
        converted = Path(directory) / perfetto.name
        subprocess.run(
            [sys.executable, "-m", "simpler_setup.tools.swimlane_converter", str(raw), "-o", str(converted)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        events = json.loads(converted.read_text(encoding="utf-8"))["traceEvents"]
        tracks = {event["args"]["name"]: event["pid"] for event in events if event.get("name") == "process_name"}
        if level == 2 and not {"Scheduler View", "AICPU Lifecycle"} <= tracks.keys():
            raise ValueError(f"Missing A5 calendar scheduler tracks in the export of {raw}")
        worker_pid = tracks.get("Worker View")
        blocks = [event for event in events if event.get("pid") == worker_pid and event.get("ph") == "X"]
        if worker_pid is None or not blocks:
            raise ValueError(f"No Worker View intervals in the export of {raw}")
        exported_span = max(block["ts"] + block["dur"] for block in blocks) - min(block["ts"] for block in blocks)
        if not math.isclose(span, exported_span, abs_tol=0.01):
            raise ValueError(f"Worker View span mismatch: raw {span:.3f} us, Perfetto {exported_span:.3f} us")
        converted.replace(perfetto)


def export_trace(args):
    source = args.trace_root or args.output / "traces"
    level = args.trace_level
    candidates = []
    skipped = []
    capture_errors = (OSError, ValueError, KeyError, IndexError, TypeError)
    for dispatch, raw in dispatch_captures(source):
        try:
            records = json.loads(raw.read_text(encoding="utf-8"))
            if records["chip_swimlane_level"] != level:
                continue
            deps = json.loads((dispatch / "deps.json").read_text(encoding="utf-8"))
            candidates.append((worker_span_us(records, deps), raw, dispatch))
        except capture_errors as error:
            skipped.append({"raw": str(raw), "reason": str(error)})
    out = args.output / "swimlanes"
    out.mkdir(parents=True, exist_ok=True)
    perfetto = out / f"fastest-l{level}.perfetto.json"
    for span, raw, dispatch in sorted(candidates):
        try:
            convert_trace(raw, perfetto, level, span)
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() if error.stderr else str(error)
            skipped.append({"raw": str(raw), "reason": detail.splitlines()[-1] if detail else str(error)})
        except capture_errors as error:
            skipped.append({"raw": str(raw), "reason": str(error)})
        else:
            break
    else:
        if skipped:
            print(json.dumps({"skipped": skipped}, indent=2), file=sys.stderr)
        raise ValueError(f"No complete, convertible L{level} worker captures under {source}")
    report = {
        "level": level,
        "rank": dispatch.parent.name,
        "dispatch": dispatch.name,
        "worker_span_us": span,
        "candidate_count": len(candidates),
        "raw": str(raw),
        "perfetto": str(perfetto),
        "skipped": skipped,
    }
    (out / f"fastest-l{level}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def rank_medians(rows, case, sampling, *, paired_to=None):
    if len(rows) != sampling["rounds"] or not rows or len(rows[0]) != case["device_count"]:
        return None
    ranks = set(rows[0])
    if paired_to is not None and len(paired_to) != len(rows):
        return None
    for index, row in enumerate(rows):
        if set(row) != ranks:
            return None
        if paired_to is not None:
            reference = paired_to[index]
            if set(reference) != ranks or any(len(row[rank]) != len(reference[rank]) for rank in ranks):
                return None
        if any(
            not dispatches or any(value is None or not math.isfinite(value) or value <= 0 for value in dispatches)
            for dispatches in row.values()
        ):
            return None
    return {rank: statistics.median(sum(row[rank]) for row in rows) for rank in rows[0]}


def summarize(args, daily, meta):
    payload = daily.read_json(args.output / "raw-result.json")
    case, sampling = meta["case"], meta["sampling"]
    if not payload.get("passed"):
        raise ValueError(f"DSpark validation failed: {payload.get('error')}")
    validate_committed(meta, payload.get("final_committed"))
    # Lib validates its sampling and chooses the metric. DSpark reports
    # a fixed rank across all measured rounds for either metric.
    metric, _ = daily.median_timing(payload, case, sampling, "a5")
    bench = payload["benchmark"]
    effective_ranks = rank_medians(bench["samples"], case, sampling)
    aicore = bench.get("aicore_wall_samples", [])
    aicore_ranks = rank_medians(aicore, case, sampling, paired_to=bench["samples"])
    primary = aicore_ranks if metric == "AICore wall" else effective_ranks
    if not primary:
        raise ValueError(f"DSpark {metric} samples lack complete rank and dispatch pairing")
    timing_rank = min(primary, key=primary.__getitem__)
    aicore_rank = min(aicore_ranks, key=lambda rank: aicore_ranks[rank]) if aicore_ranks else None
    wall = payload.get("device_wall_samples", [])
    wall_ranks = rank_medians(wall, case, sampling, paired_to=bench["samples"])
    wall_fastest = wall_critical = None
    if wall_ranks is not None:
        wall_fastest = min(wall_ranks.values())
        wall_critical = statistics.median(max(map(sum, row.values())) for row in wall)

    report = {
        **meta,
        "devices": payload["devices"],
        "final_committed": payload["final_committed"],
        "timing_metric": metric,
        "timing_aggregation": "min_rank_median",
        "timing_rank": timing_rank,
        "timing_median_us": primary[timing_rank],
        "effective_median_us": primary[timing_rank] if metric == "Effective" else None,
        "aicore_wall_rank_medians_us": aicore_ranks,
        "aicore_fastest_rank": aicore_rank,
        "aicore_wall_fastest_rank_median_us": aicore_ranks[aicore_rank] if aicore_ranks else None,
        "paired_device_wall_median_us": wall_ranks[aicore_rank] if wall_ranks and aicore_rank is not None else None,
        "effective_rank_medians_us": effective_ranks,
        "device_wall_fastest_rank_median_us": wall_fastest,
        "device_wall_slowest_rank_per_round_median_us": wall_critical,
        "device_wall_rank_medians_us": wall_ranks,
        "verification": payload["verification"],
    }
    daily.write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "prepare", "prime", "run", "summarize", "trace", "export-trace"))
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ep", type=int, choices=(2, 8))
    parser.add_argument(
        "--batch", type=int, choices=(8, 64), help="Requests per card for inspect or prepare (default: 8)"
    )
    parser.add_argument("--rounds", type=int, help="Measured rounds to freeze at prepare time (default: Lib manifest)")
    parser.add_argument("--runtime", choices=tuple(ARTIFACT_RUNTIME), default="host_build_graph")
    parser.add_argument("--trace-level", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--trace-root", type=Path, help="Existing capture tree to scan with export-trace")
    args = parser.parse_args()
    if args.batch is not None and args.stage not in ("inspect", "prepare"):
        parser.error("--batch applies to inspect and prepare. Replay uses the batch in the prepared bundle.")
    if args.rounds is not None and (args.stage != "prepare" or args.rounds < 1):
        parser.error("--rounds requires prepare and a positive measured round count")
    args.output = args.output.resolve()
    if args.stage == "export-trace":
        if args.trace_root is not None:
            args.trace_root = args.trace_root.resolve()
        export_trace(args)
        return
    if args.lib is None:
        parser.error("--lib is required for this stage")
    args.lib = args.lib.resolve()
    args.lib_commit = subprocess.check_output(["git", "-C", str(args.lib), "rev-parse", "HEAD"], text=True).strip()
    sys.path[:0] = [str(args.lib), str((args.lib / ENTRY).parent)]
    daily = daily_runner(args.lib)
    if args.stage in ("prepare", "inspect"):
        if args.ep is None:
            parser.error("--ep is required for preparation")
        args.batch = BATCH if args.batch is None else args.batch
        prepare(args, daily, make_case(args.ep, args.batch))
        return
    meta = daily.read_json(args.output / "prepared.json")
    if args.lib_commit != meta["lib_commit"]:
        raise ValueError("use the same Lib revision for preparation and replay")
    if args.stage == "prime":
        prime(args, daily, meta)
    elif args.stage == "run":
        replay(args, daily, meta)
    elif args.stage == "trace":
        capture_trace(args, daily, meta)
    else:
        summarize(args, daily, meta)


if __name__ == "__main__":
    main()
