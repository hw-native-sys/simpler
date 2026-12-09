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
import importlib
import os
import runpy
import sys
from pathlib import Path


def prepare(perf, manifest, case, bundle):
    import cloudpickle
    import golden
    from golden import ScalarSpec, TensorSpec, runner
    from pypto.runtime.device_runner import _compile_and_assemble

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
        chip_configs = sorted(runtime.rglob("kernel_config.py"))
        if not chip_configs:
            raise ValueError(f"no chip kernel configs in compiled artifact: {runtime}")
        runner._setup_runtime_dir(str(runtime), compile_label="prepared B8 case", platform="a5")
        for chip_config in chip_configs:
            _compile_and_assemble(chip_config.parent, "a5")
        with perf.cached_native_only():
            runner._setup_runtime_dir(str(runtime), compile_label="prepared B8 case", platform="a5")
            for chip_config in chip_configs:
                _compile_and_assemble(chip_config.parent, "a5")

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
        perf.write_json(metadata_path, {"case": case, "runtime_dir": str(runtime), "function": kwargs["fn"].__name__})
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


def replay(perf, manifest, case, bundle):
    import cloudpickle
    import golden
    from pypto.ir import DistributedConfig

    prepared = read_prepared_case(perf, case, bundle)
    devices = [int(device) for device in os.environ["TASK_DEVICE"].split(",")]
    if len(devices) != case["device_count"] or len(set(devices)) != len(devices):
        raise ValueError("the allocation must contain the manifest's number of distinct devices")
    data = bundle / "data"
    if not any((data / "out").glob("*.pt")):
        raise ValueError("prepared data is missing its golden outputs")
    output = bundle / "raw-result.json"
    if output.exists():
        raise ValueError(f"archive the previous result before replaying: {output}")
    sampling = manifest["sampling"]
    os.environ.update(
        PYPTO_BENCH="1",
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
            enable_chip_swimlane=0,
        )
        with perf.cached_native_only():
            result = perf.make_capture(golden.run, output, devices, case)(
                fn=fn, runtime_dir=prepared["runtime_dir"], golden_data=str(data), **payload
            )
        if not result.passed:
            raise ValueError(f"correctness failed: {result.error}")
    finally:
        sys.path.pop(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "replay", "report"))
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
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
        read_prepared_case(perf, case, bundle)
        payload = perf.read_json(bundle / "raw-result.json")
        metric, median = perf.median_timing(payload, case, manifest["sampling"], "a5")
        print(f"{args.case}: {metric}, lowest fixed-rank median {median:.2f} us")
        return
    if args.command == "prepare":
        bundle.mkdir(parents=True)
    os.chdir(bundle)
    action = prepare if args.command == "prepare" else replay
    action(perf, manifest, case, bundle)


if __name__ == "__main__":
    main()
