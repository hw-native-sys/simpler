#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare, replay and reduce one pypto-lib A5 B8 S4 daily case."""

# ruff: noqa: PLC0415
import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import os
import runpy
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch


def chip_callables(runtime, expected_runtime):
    from pypto.runtime.device_runner import _compile_and_assemble
    from simpler.callable_identity import build_chip_callable_descriptor, compute_callable_hashid

    identities = {}
    for config in sorted(runtime.rglob("kernel_config.py")):
        target, runtime_name, *_ = _compile_and_assemble(config.parent, "a5")
        if expected_runtime is not None and runtime_name != expected_runtime:
            raise ValueError(f"{config} selects {runtime_name}, expected {expected_runtime}")
        descriptor = build_chip_callable_descriptor(target=target, platform="a5", runtime=runtime_name)
        identities[str(config.parent.relative_to(runtime))] = {
            "runtime": runtime_name,
            "id": compute_callable_hashid(descriptor),
        }
    if not identities:
        raise ValueError(f"no chip kernel configs in compiled artifact: {runtime}")
    return identities


def prepare(perf, manifest, case, bundle, expected_runtime=None):
    import cloudpickle
    import golden
    from golden import ScalarSpec, TensorSpec, runner

    os.environ["PYPTO_BENCH"] = "0"
    metadata_path = bundle / "prepared.json"
    original_run = golden.run

    def freeze(**kwargs):
        if metadata_path.exists():
            raise ValueError("a replay case must call golden.run exactly once")
        if kwargs.get("golden_fn") is None or kwargs.get("golden_data") is not None:
            raise ValueError("CPU preparation requires the model's original golden")
        config = {**kwargs["config"], **perf.ring_config(case)}
        compiled = original_run(**{**kwargs, "config": config, "compile_only": True})
        if not compiled.passed:
            raise ValueError(compiled.error or "CPU compilation failed")
        runtime = Path(compiled.work_dir).resolve()
        runner._setup_runtime_dir(str(runtime), compile_label="prepared B8 case", platform="a5")
        identities = chip_callables(runtime, expected_runtime)
        with perf.cached_native_only():
            runner._setup_runtime_dir(str(runtime), compile_label="prepared B8 case", platform="a5")
            if chip_callables(runtime, expected_runtime) != identities:
                raise ValueError("cached chip callables differ from the selected build")

        specs = kwargs["specs"]
        tensors = [spec for spec in specs if isinstance(spec, TensorSpec)]
        scalars = [spec for spec in specs if isinstance(spec, ScalarSpec)]
        if any(spec.has_benchmark_step for spec in scalars):
            raise ValueError("runtime-dir benchmarking cannot replay stepped scalars")
        buffers, effective_scalars = runner._prepare_inputs(specs, tensors, scalars, None, bundle)
        outputs = runner._compute_golden(specs, tensors, effective_scalars, buffers, bundle, None, kwargs["golden_fn"])
        if not outputs:
            raise ValueError("CPU preparation produced no golden outputs")

        # Preserve the original comparison callbacks and specs without retaining the input tensors twice.
        clean_specs = [copy.copy(spec) for spec in specs]
        for spec in clean_specs:
            if isinstance(spec, TensorSpec):
                spec.init_value = None
        payload = {
            key: value
            for key, value in kwargs.items()
            if key not in ("fn", "golden_fn", "compile_only", "runtime_dir", "golden_data", "save_data")
        }
        payload.update(specs=clean_specs, config=config)
        with (bundle / "prepared-payload.pkl").open("wb") as stream:
            cloudpickle.dump(payload, stream)
        perf.write_json(
            metadata_path,
            {
                "case": case,
                "runtime_dir": str(runtime),
                "function": kwargs["fn"].__name__,
                "chip_callables": identities,
            },
        )
        return compiled

    entry = perf.ROOT / case["entrypoint"]
    sys.argv = perf.model_argv(manifest, case, list(range(case["device_count"])))
    sys.path.insert(0, str(entry.parent))
    golden.run = freeze
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        golden.run = original_run
        sys.path.pop(0)
    if not metadata_path.is_file():
        raise ValueError("model produced no prepared case")


def read_prepared_case(perf, case, bundle):
    prepared = perf.read_json(bundle / "prepared.json")
    if prepared["case"] != case:
        raise ValueError("the prepared case differs from the selected manifest entry")
    return prepared


@contextmanager
def bound_capture(bundle, prepared):
    from pypto.runtime import runner

    runtime = Path(prepared["runtime_dir"])
    raw = runtime / "dfx_outputs"
    receipt = bundle / "bound-validation.json"
    with (runtime / ".bound-capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists() or (raw.exists() and any(raw.iterdir())):
            raise FileExistsError("Archive the previous validation receipt and dfx_outputs before capture")
        with patch.object(runner, "_generate_swimlane", return_value=None):
            yield
        captured = {
            str(p.relative_to(raw)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(raw.rglob("chip_swimlane_records.json"))
        }
        if not captured:
            raise ValueError(f"No chip swimlane records produced under {raw}")
        with receipt.open("x") as stream:
            json.dump(
                {
                    "passed": True,
                    "device_count": 1,
                    "case": prepared["case"]["case_id"],
                    "chip_callables": prepared["chip_callables"],
                    "captures": captured,
                },
                stream,
                indent=2,
            )
            stream.write("\n")


def replay(perf, manifest, case, bundle, expected_runtime=None, *, placement=False):
    import cloudpickle
    import golden
    from pypto.ir import DistributedConfig

    if placement:
        if case["device_count"] != 1 or expected_runtime not in (None, "percounter"):
            raise ValueError("Placement capture requires a single-rank PerCounter case")
        if os.environ.get("SIMPLER_CALENDAR_CLAIM_CONTRACT"):
            raise ValueError("Placement capture requires a static PerCounter run")
        expected_runtime = "percounter"
    prepared = read_prepared_case(perf, case, bundle)
    devices = [int(device) for device in os.environ["TASK_DEVICE"].split(",")]
    if len(devices) != case["device_count"] or len(set(devices)) != len(devices):
        raise ValueError("the allocation must contain the manifest's number of distinct devices")
    with perf.cached_native_only():
        if chip_callables(Path(prepared["runtime_dir"]), expected_runtime) != prepared["chip_callables"]:
            raise ValueError("replay chip callables differ from the selected build")
    data = bundle / "data"
    if not any((data / "out").glob("*.pt")):
        raise ValueError("prepared data is missing its golden outputs")
    output = bundle / "raw-result.json"
    if not placement and output.exists():
        raise ValueError(f"archive the previous result before replaying: {output}")
    sampling = manifest["sampling"]
    os.environ.update(
        PYPTO_BENCH="0" if placement else "1",
        PYPTO_BENCH_WARMUP=str(sampling["warmup"]),
        PYPTO_BENCH_ROUNDS=str(sampling["rounds"]),
        PYPTO_LOG_LEVEL="error",
        PYPTO_RUNTIME_LOG="error",
        SIMPLER_DEVICE_STRACE_ENABLE="1",
    )
    # Import the compiled function with the same arguments that select MoE's EP and routing.
    # Calling the model CLI here would regenerate attention inputs in some cases.
    entry = perf.ROOT / case["entrypoint"]
    sys.argv = perf.model_argv(manifest, case, devices)
    sys.path.insert(0, str(entry.parent))
    try:
        module = importlib.import_module(entry.stem)
        fn = getattr(module, prepared["function"])
        with (bundle / "prepared-payload.pkl").open("rb") as stream:
            payload = cloudpickle.load(stream)
        payload["config"].update(
            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
            enable_chip_swimlane=2 if placement else 0,
        )
        with perf.cached_native_only(), bound_capture(bundle, prepared) if placement else nullcontext():
            run = golden.run if placement else perf.make_capture(golden.run, output, devices, case)
            result = run(fn=fn, runtime_dir=prepared["runtime_dir"], golden_data=str(data), **payload)
            if not result.passed:
                raise ValueError(f"correctness failed: {result.error}")
    finally:
        sys.path.pop(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "replay", "report", "capture-bound"))
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--expect-runtime", help="Require this runtime name on every prepared chip callable")
    args = parser.parse_args()
    lib = args.lib.resolve()
    bundle = args.bundle.resolve()
    sys.path.insert(0, str(lib / ".github/scripts"))
    import ci_perf as perf

    manifest = perf.load_manifest("a5")
    cases = {
        case["case_id"]: case
        for case in manifest["cases"]
        if case["case_id"].startswith("dsv4.1-flash-decode-") and "-b8-s4-" in case["case_id"]
    }
    if args.case not in cases:
        parser.error(f"{args.case} is not an A5 DSV4.1 Flash B8 S4 daily case in {lib}")
    case = cases[args.case]

    if args.command == "report":
        prepared = read_prepared_case(perf, case, bundle)
        if args.expect_runtime is not None and {entry["runtime"] for entry in prepared["chip_callables"].values()} != {
            args.expect_runtime
        }:
            raise ValueError(f"prepared chip callables do not select {args.expect_runtime}")
        payload = perf.read_json(bundle / "raw-result.json")
        metric, median = perf.median_timing(payload, case, manifest["sampling"], "a5")
        print(f"{args.case}: {metric}, lowest fixed-rank median {median:.2f} us")
        return
    if args.command == "prepare":
        bundle.mkdir(parents=True)
    os.chdir(bundle)
    if args.command == "prepare":
        prepare(perf, manifest, case, bundle, args.expect_runtime)
    else:
        replay(perf, manifest, case, bundle, args.expect_runtime, placement=args.command == "capture-bound")


if __name__ == "__main__":
    main()
