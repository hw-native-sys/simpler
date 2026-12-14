# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe the resident three-layer image and apply its original final checks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig

from ....common.deployment import LI_GROUPS
from ....multilayers.l20_l24_l25 import program
from ...common.layer_outputs import collect, tail_fields
from ...layers.l20_c1_full.runner import fields as l20_fields
from . import golden


def fields(binding, expected):
    """Map original layer-prefixed output names to their retained real storage."""
    specs = {}
    for layer in (20, 24, 25):
        child = binding.layers[layer]
        values = {name[4:]: value for name, value in expected.items() if name.startswith(f"l{layer}_")}
        ordinary = {name: value for name, value in values.items() if not name.endswith("_result")}
        mapped = l20_fields(child, ordinary) if layer == 20 else tail_fields(child, ordinary)
        for name in ("x", "pre_mix"):
            mapped[name] = dict(
                owners=list(range(80)),
                endpoints=tuple(child.outputs[name]),
                storage_dtype="bf16" if name == "x" else "<f4",
            )
        if layer == 24:
            mapped["selected_positions"] = dict(
                owners=[group[0] for group in LI_GROUPS],
                endpoints=tuple(child.outputs["selected_records"]),
                storage_dtype=values["selected_positions"].dtype.str,
            )
        for slot in range(4):
            name = f"slot{slot}_result"
            endpoints = tuple(child.stages["ffn"].resident_outputs()[name])
            mapped[name] = dict(
                owners=list(range(80, 120)) if slot == 3 else list(range(80)), endpoints=endpoints, storage_dtype="bf16"
            )
        specs.update({f"l{layer}_{name}": value for name, value in mapped.items()})
    if set(specs) != set(expected):
        raise ValueError(
            f"original output mapping differs: missing={set(expected) - set(specs)}, extra={set(specs) - set(expected)}"
        )
    return specs


def check(case, actual, expected):
    """Keep the original multi-layer floating and exact comparison categories."""
    if set(actual) != set(expected):
        raise ValueError("actual and independent reference output names differ")
    results, precise = {}, {}
    for name, reference in expected.items():
        value = actual[name]
        if value.shape != reference.shape or value.dtype != reference.dtype:
            results[name] = dict(passed=False, reason="shape/dtype mismatch")
            continue
        if golden.needs_precision_check(name):
            precise[name] = dict(enumerate(value))
            continue
        if name.endswith("_result"):
            atol, rtol = 0.002, 0.016
        elif name.endswith("_weights") or "_weight_" in name:
            atol, rtol = 1e-5, 1e-4
        else:
            results[name] = dict(passed=bool(np.array_equal(value, reference)), exact=True, elements=int(value.size))
            continue
        owners = []
        for observed, wanted in zip(value, reference, strict=True):
            error = golden.nrms(observed, wanted)
            owners.append(
                dict(
                    passed=bool(np.allclose(observed, wanted, atol=atol, rtol=rtol) and error <= 0.008),
                    nrms=float(error),
                )
            )
        results[name] = dict(
            passed=all(row["passed"] for row in owners), owners=owners, atol=atol, rtol=rtol, max_nrms=0.008
        )
    errors, elements = golden.check_precision(case, precise)
    results["layer_precision"] = dict(passed=not errors, errors=errors, elements=int(elements), fields=sorted(precise))
    return results


def run_with_worker(worker, case, work, *, built=None, config=None, pto_isa_root=None, device_ids=(0, 1, 2, 3)):
    """Execute one original case using the caller's exclusive four-Device Worker."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = golden.make_inputs(case)
    expected, remote = golden.evaluate_chain(inputs)
    inputs = {layer: replace(sample, remote_expert_outputs=remote[layer]) for layer, sample in inputs.items()}
    built = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root) if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = 1
        config.output_prefix = str(work / "capture")
    binding = program.deploy(
        worker,
        inputs,
        built=built,
        build_dir=work / "build",
        config=config,
        pto_isa_root=pto_isa_root,
        device_ids=device_ids,
    )
    specs = fields(binding, expected)
    actual = collect(worker, binding, expected, specs=specs)
    checks = check(case, actual, expected)
    routes = {}
    for layer, child in binding.layers.items():
        routes[str(layer)] = dict(
            front=child.stages["front"].verify_routes(worker),
            gate=child.stages["gate"].verify(worker),
            ffn=child.stages["ffn"].verify(worker),
        )
        for name in ("retrieve", "reindex", "c1_reuse_fa", "distribute_scan_inputs", "index_qr_inputs"):
            if name in child.stages:
                routes[str(layer)][name] = child.stages[name].verify(worker)
    evidence = dict(
        case=case,
        source_outputs=sorted(actual),
        checks=checks,
        routes=routes,
        runs={str(layer): len(child.runs) for layer, child in binding.layers.items()},
        handoffs=binding.handoffs,
        initializers=binding.initializers,
        allocations=binding.allocation_ledger,
        gm_allocations=binding.gm_ledger,
        next_global_offset=binding.next_global_offset,
    )
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    failed = {name: result for name, result in checks.items() if not result["passed"]}
    if failed:
        raise AssertionError(json.dumps(failed, indent=2))
    return binding, inputs, expected, actual, specs, evidence
