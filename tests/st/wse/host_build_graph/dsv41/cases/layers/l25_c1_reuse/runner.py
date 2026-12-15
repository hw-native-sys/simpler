# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-layer invocation with native actual observations."""

import json
import os
from pathlib import Path

from simpler.task_interface import CallConfig

from ....common.host_binding import same_span
from ....common.tensor_transfer import Endpoint
from ...common.layer_outputs import collect, tail_fields, verify_c1_fetch
from ...common.native_predecessor import export_layer, target_fingerprint
from ...common.task_barrier import check_layer
from . import application, golden


def fields(binding, expected):
    owners = application.output_owners(binding.stages["gate"].capacity)
    if binding.outputs.keys() - {"provenance"} != owners.keys() or expected.keys() != owners.keys():
        raise ValueError("L25 deployment and reference must include all dispatch and result views")
    for name, ranks in owners.items():
        endpoints = binding.outputs[name]
        if len(endpoints) != len(ranks) or any(not isinstance(endpoint, Endpoint) for endpoint in endpoints):
            raise ValueError(f"{name}: expected one native Endpoint per logical owner")
    placement = application.output_placement(owners, binding.device_ids)
    specs = tail_fields(binding, expected)
    windows = binding.stages["front"].outputs["window"]
    specs["window"]["endpoints"] = tuple(windows[rank] for rank in owners["window"])
    memories = [binding.worker.device_memory(worker_id=child) for child in range(len(binding.device_ids))]
    for name, spec in specs.items():
        if spec["owners"] != owners[name]:
            raise ValueError(f"{name}: L25 producer owners differ")
        layout = []
        for rank, location, source, actual in zip(
            owners[name], placement[name], spec["endpoints"], binding.outputs[name], strict=True
        ):
            child, core, _ = location
            window = memories[child].get_base_addr(coreid=core)
            value = expected[name]
            nbytes = value[0].size * (2 if spec["storage_dtype"] == "bf16" else value.itemsize)
            offset = actual.address.base - window.base
            if (
                (actual.child, actual.core, actual.device_id) != location
                or not same_span(source, actual)
                or actual.address.identity != window.identity
                or source.address.identity != window.identity
                or actual.nbytes != nbytes
                or offset < 0
                or nbytes > window.nbytes - offset
            ):
                raise ValueError(f"{name}[{rank}]: L25 output differs from its producer SRAM binding")
            layout.append(
                dict(address=source.address.base, base=window.base, size=window.nbytes, identity=repr(window.identity))
            )
        spec.update(endpoints=binding.outputs[name], layout=layout)
    for name, reference in binding.layer_contract["final_references"].items():
        specs[name]["final_reference"] = reference
    return specs


def run_with_worker(worker, case, work, *, built=None, config=None, pto_isa_root=None, device_ids=(0, 1, 2, 3)):
    """Run exactly one original case on the caller's exclusively owned Worker."""
    work = Path(work)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    run_root = Path(os.environ["DSV41_RUN_ROOT"]).resolve()
    export_root = Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", run_root / "layers" / case / "run")).resolve()
    if export_root.exists():
        raise ValueError("native predecessor output directory must be fresh")
    if work.resolve().is_relative_to(export_root):
        raise ValueError("layer work files must stay outside the fresh native predecessor output directory")
    work.mkdir(parents=True, exist_ok=True)
    inputs = golden.make_inputs(case)
    built = application.build(build_dir=work / "build", pto_isa_root=pto_isa_root) if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = 1
        config.output_prefix = str(work / "capture")
    binding = application.deploy(
        worker,
        inputs,
        reference_dir=work,
        built=built,
        build_dir=work / "build",
        config=config,
        pto_isa_root=pto_isa_root,
        device_ids=device_ids,
    )
    check_layer(binding, 25)
    references = binding.layer_contract["final_references"]
    expected = golden.load_device_reference(references["window"])
    specs = fields(binding, expected)
    actual = collect(worker, binding, expected, specs=specs)
    checks = application.compare_outputs(
        case, actual, expected, {name: spec["owners"] for name, spec in specs.items()}, references
    )
    routes = dict(
        front=binding.stages["front"].verify_routes(worker),
        gate=binding.stages["gate"].verify(worker),
        ffn=binding.stages["ffn"].verify(worker),
    )
    routes["c1_reuse_fa"] = binding.stages["c1_reuse_fa"].verify(worker)
    verify_c1_fetch(binding, 25, None, inputs.incoming["pool"], inputs.incoming["table"])
    evidence = dict(
        case=case,
        routes=routes,
        checks=checks,
        final_references=references,
        source_outputs=sorted(actual),
        runs=len(binding.runs),
        next_global_offset=binding.next_global_offset,
    )
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    failed = {name: result for name, result in checks.items() if not result["passed"]}
    if failed:
        raise AssertionError(json.dumps(failed, indent=2))
    binding.completion.wait()
    topology = []
    for child, device in enumerate(binding.device_ids):
        memory = worker.device_memory(worker_id=child)
        if memory.get_base_addr(coreid=29).nbytes <= 0:
            raise ValueError("Core29 has no application SRAM")
        try:
            memory.get_base_addr(coreid=30)
        except (ValueError, RuntimeError, IndexError):
            pass
        else:
            raise ValueError("native predecessor output requires the 30-Core runtime")
        topology.append(
            dict(device_id=device, core_count=30, pe_per_core=4, core29_accessible=True, core30_rejected=True)
        )
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / "CLAUDE.md").is_file())
    manifest = export_layer(
        binding,
        export_root,
        layer=inputs.options["layer"],
        case=case,
        fields=specs,
        expected=expected,
        profile=profile,
        topology=topology,
        target=target_fingerprint(checkout),
        provenance=inputs.incoming.get("provenance", ()),
    )
    evidence.update(native_export_root=str(export_root), native_run_id=manifest["run_id"], topology=topology)
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return binding, inputs, expected, actual, specs, evidence
