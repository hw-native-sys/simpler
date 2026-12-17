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
import os
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig

from ....common.deployment import LI_GROUPS
from ....common.host_binding import same_span, tensor_endpoint
from ....common.sparse_attn.fetch import FIELDS
from ....multilayers.l20_l24_l25 import program
from ...common.layer_outputs import (
    collect,
    measure_owner,
    tail_fields,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from ...common.native_validation import read, verify_full_scan
from ...common.task_barrier import _bounds, _covers, _groups, _members, _ordered, check_layer
from ...layers.l20_c1_full.application import candidate_pool
from ...layers.l20_c1_full.runner import fields as l20_fields
from . import golden


def _check_combine_trace(binding):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1" or not binding.capture_prefix:
        return
    path = Path(f"{binding.capture_prefix}-ffn")
    publications = _groups(path, entry=binding.combine_entries["publish"])
    combines = _groups(path, entry=binding.combine_entries["combine"])
    assert len(publications) == len(combines) == 1, "expected one grouped launch per stage"
    published = next(iter(publications.values()))
    combined = next(iter(combines.values()))
    full = _members(binding.device_ids, range(30))
    dense = _members(binding.device_ids, range(20))
    assert _covers(published, full) and len(published) == len(full), "expected all 120 publication Cores"
    assert _covers(combined, dense) and len(combined) == len(dense), "expected all 80 Combine Cores"
    ffn = [
        pair
        for key, group in _groups(path).items()
        if key not in publications and key not in combines
        for pair in group
    ]
    assert ffn, "missing FFN producer tasks"
    _ordered([("FFN", _bounds(ffn)), ("GM publication", _bounds(published)), ("Combine", _bounds(combined))])
    for name in ("x", "pre_mix"):
        assert [(ep.child, ep.core) for ep in binding.outputs[name]] == [(r % 4, r // 4) for r in range(80)]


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
        owners = [
            measure_owner(observed, wanted, atol=atol, rtol=rtol, max_nrms=0.008)
            for observed, wanted in zip(value, reference, strict=True)
        ]
        results[name] = dict(
            passed=all(row["passed"] for row in owners), owners=owners, atol=atol, rtol=rtol, max_nrms=0.008
        )
    errors, elements = golden.check_precision(case, precise)
    results["layer_precision"] = dict(passed=not errors, errors=errors, elements=int(elements), fields=sorted(precise))
    return results


def verify_resident(binding, inputs):
    """Check the exact views wired between the three native programs."""
    l20, l24, l25 = (binding.layers[layer] for layer in (20, 24, 25))
    for source, target in ((l20, l24), (l24, l25)):
        front = target.stages["front"].front
        assert front.resident_transfer is None
        for name in ("x", "pre_mix"):
            for rank, endpoint in enumerate(source.outputs[name]):
                assert same_span(endpoint, front.input_endpoints[name][rank])
    scan = l24.stages["reindex"]
    assert not scan.output_addresses["candidate_blocks"]
    pages = inputs[20].index["history"][0]
    for token, group in enumerate(LI_GROUPS):
        child = token // 2
        memory = binding.worker.device_memory(worker_id=child)
        for name, peer in zip(("split_k", "split_s"), scan.peer_bindings, strict=True):
            source = l20.outputs["index_cache"][name]["endpoints"][token]
            sram, published, size, device, core = struct.unpack_from("<QQQII", peer.payloads[child], 32 * token)
            assert (sram, size, device, core) == (source.address.base, source.nbytes, source.device_id, source.core)
            assert bool(published) == (source.child != child)
        for stripe, owner in enumerate(group):
            args = scan.task_args[child]
            first = 5 * (15 * (token % 2) + stripe)
            location = dict(child=child, core=owner % 30, device_id=binding.device_ids[child])
            local = tensor_endpoint(args.tensor(first + 4), memory, **location)
            assert same_span(local, l20.outputs["cand_pool"][owner])
            table = tensor_endpoint(args.tensor(first + 3), memory, **location)
            np.testing.assert_array_equal(read(binding.worker, table, "<u4", pages.shape), pages)
    pool = l20.outputs["main_cache"]["pool"]
    for layer, fetch in (
        (20, l20.stages["indexed_attention"]),
        (24, l24.stages["indexed_attention"]),
        (25, l25.stages["c1_reuse_fa"]),
    ):
        for key, fields in fetch.endpoints.items():
            token, half, lane = key
            child = token // 2
            native = pool["home_tensors"][child]
            offset = (10 * (token % 2) + 5 * half + lane) * len(FIELDS)
            actual = fetch.fetch_args[child].tensor(offset + FIELDS.index("pool"))
            assert actual.buffer == native.buffer and actual.byte_offset == native.byte_offset == pool["global_offset"]
            assert tuple(actual.shapes) == tuple(pool["shape"])
            if layer in (24, 25):
                assert same_span(fields["pages"], l24.resident_inputs["page_bindings"][key])
                assert same_span(fields["selection"], l24.outputs["selection_fa"][key])


def run_with_worker(
    worker, case, work, *, chip_level=0, built=None, config=None, pto_isa_root=None, device_ids=(0, 1, 2, 3)
):
    """Execute one original case using the caller's exclusive four-Device Worker."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = golden.make_inputs(case)
    expected, remote = golden.evaluate_chain(inputs)
    expected["l20_cand_pool"] = candidate_pool(expected["l20_candidate_blocks"])
    inputs = {layer: replace(sample, remote_expert_outputs=remote[layer]) for layer, sample in inputs.items()}
    built = program.build(build_dir=work / "build", pto_isa_root=pto_isa_root) if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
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
    functional = {}
    for layer, child in binding.layers.items():
        check_layer(child, layer)
        _check_combine_trace(child)
        stage = {}
        if layer in (20, 24):
            stage["indexer"] = verify_indexer(child)
        if layer == 20:
            stage["gen_cand_pool"] = verify_candidate_pool(child)
            stage["retrieve"] = verify_full_scan(worker, child.stages["retrieve"])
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
