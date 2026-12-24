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
from ....common.fixed_global_regions import native_span
from ....common.host_binding import same_span, tensor_endpoint
from ....multilayers.l20_l24_l25 import program
from ....operators.ffn import program as ffn_program
from ...common.combine import verify_combine
from ...common.layer_outputs import (
    collect,
    deploy_checked,
    measure_owner,
    tail_fields,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from ...common.native_validation import read, scan_roles, verify_full_scan, verify_scan_sources
from ...common.task_barrier import check_layer
from ...layers.l20_c1_full.application import candidate_pool
from ...layers.l20_c1_full.runner import fields as l20_fields
from . import context_1k, golden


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
        shards = ffn_program.resident_outputs(child.stages["ffn"])
        for slot in range(4):
            name = f"slot{slot}_result"
            endpoints = shards[name]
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
        owners = [
            measure_owner(observed, wanted, atol=atol, rtol=rtol, max_nrms=0.008)
            for observed, wanted in zip(value, reference, strict=True)
        ]
        results[name] = dict(
            passed=all(row["passed"] for row in owners), owners=owners, atol=atol, rtol=rtol, max_nrms=0.008
        )
    errors, elements = context_1k.check_precision(case, precise)
    results["layer_precision"] = dict(
        passed=not errors,
        errors=errors,
        elements=int(elements),
        fields=sorted(precise),
        activation_nrms={
            name: float(golden.nrms(actual[name], expected[name])) for name in precise if name.endswith("_x")
        },
    )
    return results


def selection_source(worker, arena):
    """Locate the second Endpoint in a receiving Scan Block's header directory."""
    control = read(worker, arena.slice(0, 128), "<u4", (32,))
    assert control[2] & 2048
    return arena.slice(int(control[26]) + 40, 8)


def verify_selection(binding, token, stripe):
    l20, l24 = binding.layers[20], binding.layers[24]
    root = l24.outputs["selection_fa"][token, 0, 0]
    assert not same_span(root, l20.outputs["selection_fa"][token, 0, 0])
    arena = l24.stages["reindex"].arenas[token, stripe]
    peer = selection_source(binding.worker, arena)
    source = read(binding.worker, peer, "<u8", (1,))
    assert source[0] == root.address.base, f"token {token} stripe {stripe}: wrong L24 selection source"


def verify_resident(binding, inputs):
    """Check the exact views wired between the three native programs."""
    l20, l24, l25 = (binding.layers[layer] for layer in (20, 24, 25))
    assert l20.batch is l24.batch is l25.batch
    assert len(binding.runs) == 3 and all(run.finalized for run in binding.runs)
    for number, layer in binding.layers.items():
        verify_combine(layer, inputs[number].remote_expert_outputs, layer.actual_roots)
    for source, target in ((l20, l24), (l24, l25)):
        operands = target.stages["front"]["hc"]["operands"]
        for name in ("x", "pre_mix"):
            for rank, endpoint in enumerate(source.outputs[name]):
                tensor = operands[rank][0 if name == "x" else 1]
                assert native_span(tensor) == (endpoint.address.base, endpoint.nbytes)
    scan = l24.stages["reindex"]
    assert not scan.output_addresses["candidate_blocks"]
    assert verify_scan_sources(binding.worker, scan, l20.outputs["index_cache"]) > 0
    pages = inputs[20].index["history"][0]
    for token, group in enumerate(LI_GROUPS):
        child = token // 2
        memory = binding.worker.device_memory(worker_id=child)
        for stripe, owner in enumerate(group):
            if 0 < stripe < 10:
                verify_selection(binding, token, stripe)
            args = scan.task_args[child]
            first = 5 * (15 * (token % 2) + stripe)
            location = dict(child=child, core=owner % 30, device_id=binding.device_ids[child])
            local = tensor_endpoint(args.tensor(first + 4), memory, **location)
            assert same_span(local, l20.outputs["cand_pool"][owner])
            if (token, stripe) in scan.cache_sources:
                table = tensor_endpoint(args.tensor(first + 3), memory, **location)
                np.testing.assert_array_equal(read(binding.worker, table, "<u4", pages.shape), pages)
            else:
                control = tensor_endpoint(args.tensor(first), memory, **location)
                for index in (1, 2, 3):
                    alias = tensor_endpoint(args.tensor(first + index), memory, **location)
                    assert alias.address.base == control.address.base and alias.nbytes == 1 << (index - 1)
    pool = l20.outputs["main_cache"]["pool"]
    for layer in (l20, l24, l25):
        fa = layer.stages["attention"]
        for child, args in enumerate(fa["tasks"]):
            native = pool["home_tensors"][child]
            actual = args.tensor(80)
            assert actual.buffer == native.buffer and actual.byte_offset == native.byte_offset == pool["global_offset"]
            assert tuple(actual.shapes) == tuple(pool["shape"])
        readers = {key: row["pages"] for key, row in fa["endpoints"].items() if "pages" in row}
        assert set(readers) == set(l24.resident_inputs["page_bindings"])
        for key, ep in readers.items():
            assert same_span(ep, l24.resident_inputs["page_bindings"][key])
        producer = l20 if layer is l20 else l24
        for key, row in fa["endpoints"].items():
            assert same_span(row["selection"], producer.outputs["selection_fa"][key])


def run_with_worker(
    worker,
    case,
    work,
    *,
    chip_level=0,
    stage_placements=None,
    built=None,
    config=None,
    pto_isa_root=None,
    device_ids=(0, 1, 2, 3),
):
    """Execute one original case using the caller's exclusive four-Device Worker."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = context_1k.make_inputs(case)
    expected, remote = context_1k.evaluate_chain(inputs)
    expected["l20_cand_pool"] = candidate_pool(expected["l20_candidate_blocks"])
    inputs = {layer: replace(sample, remote_expert_outputs=remote[layer]) for layer, sample in inputs.items()}
    built = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root) if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(work / "capture")
    config.enable_dep_gen = True
    binding = deploy_checked(
        program.deploy,
        worker,
        inputs,
        built=built,
        stage_placements=stage_placements,
        build_dir=work / "build",
        config=config,
        pto_isa_root=pto_isa_root,
        device_ids=device_ids,
    )
    specs = fields(binding, expected)
    actual = collect(worker, binding, expected, specs=specs)
    checks = check(case, actual, expected)
    functional = {}
    for layer, child in binding.layers.items():
        check_layer(child, layer, combine=True)
        stage = {}
        if layer in (20, 24):
            stage["indexer"] = verify_indexer(child)
        if layer == 20:
            stage["candidate_replicas"] = verify_candidate_pool(child)
            stage["retrieve"] = verify_full_scan(worker, child.stages["retrieve"])
        if layer == 24:
            stage["rescan_roles"] = scan_roles(worker, child.stages["reindex"])
        if stage:
            functional[str(layer)] = stage
        verify_c1_fetch(
            child,
            layer,
            actual["l20_selected_positions" if layer == 20 else "l24_selected_positions"],
            actual["l20_compressed_pool"][0],
            inputs[20].attention["table"],
        )
    verify_resident(binding, inputs)
    evidence = dict(
        case=case,
        source_outputs=sorted(actual),
        checks=checks,
        functional=functional,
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
