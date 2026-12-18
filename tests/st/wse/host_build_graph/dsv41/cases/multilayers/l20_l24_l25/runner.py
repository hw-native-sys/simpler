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
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.common.peer_binding import ENDPOINT_BYTES

from ....common.deployment import LI_GROUPS
from ....common.host_binding import same_span, tensor_endpoint
from ....common.sparse_attn.fetch import FIELDS, HEADER_BYTES
from ....multilayers.l20_l24_l25 import program
from ....operators.retrieval.kernels.orchestration import layout
from ...common.layer_outputs import (
    collect,
    measure_owner,
    tail_fields,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from ...common.native_validation import read, verify_full_scan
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


def verify_selection(binding, token, stripe, arena):
    """Resolve the local header and its peer source as the scan kernel does."""
    l24 = binding.layers[24]
    owner = LI_GROUPS[token][stripe]
    meta = read(binding.worker, arena.slice(0, 17 * 8), "<u8", (17,)).tolist()
    padded, k, blocks, capacity = meta[3], meta[4], meta[5], meta[9]
    assert meta[6:8] == [token, stripe] and meta[10:13] == [arena.device_id, 1, 1]
    selected = layout.selected_offset(padded, capacity, k, blocks)
    source = meta[16] + selected - layout.summary_offset(padded, capacity)
    root = l24.outputs["selected_records"][token]
    if stripe == 0:
        assert same_span(root, arena.slice(selected, HEADER_BYTES))
        assert not same_span(root, binding.layers[20].outputs["selected_records"][token])
    assert source == root.address.base and root.device_id == arena.device_id, (
        f"token {token} owner {owner}: wrong L24 selection source"
    )
    output = layout.received_offset if stripe else layout.workspace_bytes
    destination = arena.slice(output(padded, capacity, k, blocks), HEADER_BYTES)
    key = token, stripe // 5, stripe % 5
    assert same_span(destination, l24.outputs["selection_fa"][key])
    return destination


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
    destinations = {}
    for token, group in enumerate(LI_GROUPS):
        child = token // 2
        memory = binding.worker.device_memory(worker_id=child)
        for name, peer in zip(("split_k", "split_s"), scan.peer_bindings, strict=True):
            source = l20.outputs["index_cache"][name]["endpoints"][token]
            sram, published, size, device, core, direct, _reserved = struct.unpack_from(
                "<QQQIIII", peer.payloads[child], ENDPOINT_BYTES * token
            )
            assert (sram, size, device, core) == (source.address.base, source.nbytes, source.device_id, source.core)
            assert direct and not published
        for stripe, owner in enumerate(group):
            args = scan.task_args[child]
            first = 5 * (15 * (token % 2) + stripe)
            location = dict(child=child, core=owner % 30, device_id=binding.device_ids[child])
            if stripe < 10:
                arena = tensor_endpoint(args.tensor(first), memory, **location)
                key = token, stripe // 5, stripe % 5
                destinations[key] = verify_selection(binding, token, stripe, arena)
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
        assert fetch.selection is None and fetch.endpoints.keys() == destinations.keys()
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
                destination = destinations[key]
                actual = fetch.fetch_args[child].tensor(offset + FIELDS.index("selection"))
                selection = tensor_endpoint(
                    actual,
                    binding.worker.device_memory(worker_id=child),
                    child=child,
                    core=destination.core,
                    device_id=binding.device_ids[child],
                )
                assert same_span(selection, destination), f"L{layer} fetch {key} must use the L24 local header"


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
    binding = program.deploy(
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
