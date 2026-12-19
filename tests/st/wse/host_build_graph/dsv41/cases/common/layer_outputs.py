# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe original named layer outputs and apply the original layer comparison.

The comparison is extracted unchanged from the native L0 case's original
application comparison adapter; no device payload is calculated here.
"""

from collections import defaultdict
from unittest.mock import patch

import numpy as np
from simpler.orchestrator import Orchestrator

from ...common.deployment import EXPERT_UP, FA_GROUPS, LI_GROUPS
from ...common.fixed_global_regions import native_span
from ...common.host_binding import same_span, tensor_endpoint
from ...operators.ffn import program as ffn_program
from ...operators.gate import program as gate_program
from ...operators.sparse_attn.kernels.orchestration.layout import FIELDS
from ..ffn import audit as ffn_audit
from ..gate import audit as gate_audit
from ..hc_ffn import audit as hc_audit
from ..mla_prolog import audit as mla_audit
from ..wo_input import audit as input_audit
from ..wo_projection import audit as projection_audit
from .native_validation import read
from .resource_audit import check_lifetimes


def deploy_checked(deploy, worker, inputs, **kwargs):
    """Check the actual grouped front and tail calls after their final reader."""
    submit = Orchestrator.submit_next_level_group
    calls = []

    def observe(orch, handle, args, config, *, workers, **options):
        if config.output_prefix.endswith(("-front", "-output_ffn")):
            assert list(workers) == list(range(4)) and len(args) == 4
            calls.append((config.output_prefix, tuple(args)))
        return submit(orch, handle, args, config, workers=workers, **options)

    with patch.object(Orchestrator, "submit_next_level_group", observe):
        binding = deploy(worker, inputs, **kwargs)
    layers = list(binding.layers.values()) if hasattr(binding, "layers") else [binding]
    assert len(calls) == 2 * len(layers)
    for index, layer in enumerate(layers):
        (first, front), (last, tail) = calls[2 * index : 2 * index + 2]
        assert first == layer.capture_prefix + "-front"
        assert last == layer.capture_prefix + "-output_ffn"
        _audit_layer(layer, front, tail)
    return binding


def _audit_layer(binding, front_calls, tail_calls):
    stages = binding.stages
    front = stages["front"]
    mla_audit.audit(front, front_calls)
    mla_audit.verify_tables(front)
    if "attention" in stages:
        attention = stages["attention"]
    else:
        fetch = next(stages[key] for key in ("reuse", "indexed_attention", "c1_reuse_fa") if key in stages)
        attention = fetch.attention
    for child, task in enumerate(attention.task_args_by_device):
        for local in range(20):
            core = FA_GROUPS[4 * child + local // 5][local % 5] % 30
            for name in ("query", "window"):
                source = front.outputs[name][30 * child + core]
                tensor = task.tensor(local * len(FIELDS) + FIELDS.index(name))
                assert (source.child, source.core, source.device_id) == (child, core, binding.device_ids[child])
                assert native_span(tensor) == (source.address.base, source.nbytes)
    packed = stages["wo_input"]
    for ep, operand in zip(attention.output_endpoints, packed["attention"], strict=True):
        assert native_span(operand.tensor) == (ep.address.base, ep.nbytes)
        assert (operand.child, operand.core, operand.device) == (ep.child, ep.core, ep.device_id)
    records = binding.bindings.records
    input_audit.audit(packed, tail_calls, records["wo_input"])
    projection_audit.check(binding.worker, stages["wo_projection"], tail_calls, producer=packed, records=records["wo"])
    for name, audit in (("hc_ffn", hc_audit), ("gate", gate_audit), ("ffn", ffn_audit)):
        audit.audit(stages[name], tail_calls, records[name])


def verify_retained(specs):
    """All exported shards remain live together until the final observation."""
    regions = defaultdict(list)
    for name, spec in specs.items():
        if name.endswith("compressed_pool"):
            continue
        for rank, endpoint in enumerate(spec["endpoints"]):
            key = endpoint.device_id, endpoint.core
            regions[key].append((f"{name}[{rank}]", endpoint.address.base, endpoint.nbytes, 0, 1))
    for group in regions.values():
        check_lifetimes(group)


class ReferencedShards(dict):
    """Logical block views with the reference bound at scene preparation."""

    def __init__(self, shards, reference):
        super().__init__(shards)
        self.reference = reference


def assemble(actual, owners, final_references):
    """Restore the logical block axis without discarding any replicas."""
    if actual.keys() != owners.keys() or not final_references.keys() <= actual.keys():
        raise ValueError("missing or unexpected layer output")
    logical = {}
    for name, values in actual.items():
        blocks = dict(zip(owners[name], values, strict=True))
        if len(blocks) != len(values):
            raise ValueError(f"duplicate logical block for {name}")
        ordered = {owner: blocks[owner] for owner in sorted(blocks)}
        logical[name] = ReferencedShards(ordered, final_references[name]) if name in final_references else ordered
    return logical


def validate_c1_layout(name, record, value, dtype, physical):
    size = value[0].size * (2 if dtype == "bf16" else value.itemsize)
    if len(record.get("layout", [])) != len(value):
        raise ValueError(f"native predecessor {name} physical layout missing")
    for source, entry in zip(record["layout"], record["owners"], strict=True):
        offset = entry["address"] - source["base"]
        start = entry["address"]
        identity = entry["backing_identity"]
        owner = entry["address_space"], entry["child"], entry["core"]
        window = owner, source["base"], source["size"]
        bound, spans = physical.setdefault(identity, (window, []))
        if (
            not identity
            or window != bound
            or physical.setdefault(owner, identity) != identity
            or any(start < right and left < start + size for left, right in spans)
            or entry["bytes"] != size
            or entry["backing_identity"] != source["identity"]
            or entry["address"] != source["address"]
            or source["base"] <= 0
            or offset < 0
            or size > source["size"] - offset
        ):
            raise ValueError(f"native predecessor {name} physical endpoint differs")
        spans.append((start, start + size))


def tail_fields(binding, expected):
    """Enumerate actual terminal SRAM views in original logical output order."""
    gate = gate_program.output_bindings(binding.worker, binding.stages["gate"], observe_dispatch=True)
    ffn = ffn_program.resident_outputs(binding.stages["ffn"])
    specs = {}
    for name, value in expected.items():
        dtype = value.dtype.str
        if name == "engram_y":
            endpoints = tuple(binding.outputs[name])
            owners = list(range(80))
            dtype = "bf16"
        elif name == "window":
            endpoints = tuple(binding.outputs["window"])
            owners = sorted(binding.stages["front"].outputs["window"])
        elif name in ("selected", "weights"):
            endpoints = gate[name]
            owners = list(range(8))
            routed = binding.stages["gate"]
            for score, ep in enumerate(endpoints):
                rank = routed["scores"][score]
                assert (ep.child, ep.core) == divmod(routed["owners"][rank], 30)
                selection = routed["plans"][rank].endpoint("selection")
                assert same_span(ep, selection.slice(0 if name == "selected" else 24, 24))
        elif name.startswith("slot"):
            slot = int(name[4])
            suffix = name[6:]
            if suffix == "result":
                endpoints = ffn[name]
                owners = [EXPERT_UP[slot][0]]
                dtype = "bf16"
            else:
                endpoints = gate[name]
                members = EXPERT_UP[slot]
                owners = list(members) if suffix in ("count", "expert_input_q", "expert_input_s") else [members[0]]
        else:
            continue
        if len(owners) != len(endpoints) or len(owners) != len(value):
            raise ValueError(f"source terminal owner count differs for {name}")
        # Export the verified Core window identity for independently allocated role frames.
        if name.startswith("slot") or name in ("selected", "weights"):
            endpoints = tuple(
                tensor_endpoint(
                    ep.tensor(),
                    binding.worker.device_memory(worker_id=ep.child),
                    child=ep.child,
                    core=ep.core,
                    device_id=ep.device_id,
                )
                for ep in endpoints
            )
        specs[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return specs


def fields(binding, expected):
    return tail_fields(binding, expected)


def collect(worker, binding, expected, *, specs=None):
    """Read actual owner payloads; retain exact bytes and original owner order."""
    specs = fields(binding, expected) if specs is None else specs
    if set(specs) != set(expected):
        raise ValueError(
            f"source output mapping differs: missing={set(expected) - set(specs)}, extra={set(specs) - set(expected)}"
        )
    verify_retained(specs)
    actual = {}
    for name, value in expected.items():
        spec = specs[name]
        endpoints = spec["endpoints"]
        if len(endpoints) != len(value) or len(spec["owners"]) != len(endpoints):
            raise ValueError(f"source owner count differs for {name}")
        actual[name] = np.stack(
            [read(worker, endpoint, spec["storage_dtype"], value.shape[1:]) for endpoint in endpoints]
        )
    return actual


def measure_owner(value, ref, *, atol, rtol, max_nrms):
    """Use the original reference dtype for pointwise limits and FP64 for the difference and norms."""
    delta = value.astype("f8") - ref
    norm = float(np.linalg.norm(ref.astype("f8")))
    distance = float(np.linalg.norm(delta))
    bad = int(np.count_nonzero(np.abs(delta) > atol + rtol * np.abs(ref)))
    return dict(
        passed=bool(np.isfinite(delta).all() and not bad and distance <= max_nrms * norm),
        bad=bad,
        nrms=distance / norm if norm else (float("inf") if distance else 0.0),
        max_abs=float(np.max(np.abs(delta), initial=0)),
    )


def measure(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(
            passed=False,
            reason="shape/dtype mismatch",
            actual=(actual.shape, actual.dtype.str),
            expected=(expected.shape, expected.dtype.str),
        )
    if name in ("weights", "c2_state") or "_weight_" in name:
        atol, rtol, max_nrms = 1e-5, 1e-4, 0.008
    elif name == "engram_y" or name.endswith("_result"):
        atol, rtol, max_nrms = 0.002, 0.016, 0.008
    else:
        return dict(passed=bool(np.array_equal(actual, expected)), elements=int(expected.size), exact=True)
    owners = [
        dict(owner=owner, **measure_owner(value, ref, atol=atol, rtol=rtol, max_nrms=max_nrms))
        for owner, (value, ref) in enumerate(zip(actual, expected, strict=True))
    ]
    return dict(
        passed=all(owner["passed"] for owner in owners),
        elements=int(expected.size),
        owners=owners,
        atol=atol,
        rtol=rtol,
        max_nrms=max_nrms,
    )


def check(actual, expected):
    if set(actual) != set(expected):
        raise ValueError(
            f"source output names differ: missing={set(expected) - set(actual)}, extra={set(actual) - set(expected)}"
        )
    return {name: measure(name, actual[name], value) for name, value in expected.items()}


def check_c1(application, case, actual, expected, owners, *, provenance=None):
    """Keep both comparisons when one output is also an exact handoff."""
    if case not in application.cases or actual.keys() != expected.keys():
        raise ValueError("C1 source case or output set differs")
    views = assemble(actual, owners, {})
    checks = {name: {} for name in expected}
    for name in application.HANDOFF_EXACT:
        checks[name]["exact"] = measure(name, actual[name], expected[name])

    precision = dict(expected)
    if case == "l20_c1_full":
        pool = application.candidate_pool(expected["candidate_blocks"])
        if not measure("cand_pool", precision.pop("cand_pool"), pool)["passed"]:
            raise ValueError("native predecessor candidate pool reference differs from the token roots")
        checks["cand_pool"]["exact"] = measure("cand_pool", actual["cand_pool"], pool)
        del views["cand_pool"]
    observations = {}
    errors, _ = application.final_checks["layer_precision"](
        case,
        views,
        observations=observations,
        provenance=provenance,
        exported=precision if provenance is not None else None,
    )
    if not precision.keys() <= observations.keys():
        raise ValueError("native predecessor layer precision omitted outputs")
    for name in precision:
        tests = checks[name]
        tests["layer_precision"] = observations.pop(name)
        if name in ("split_k", "combined_k"):
            for field in ("unchanged", "replicas", "dequant"):
                key = f"{name}_{field}"
                if key not in observations:
                    raise ValueError(f"native predecessor layer precision omitted {key}")
                tests[key] = observations.pop(key)
    if observations:
        raise ValueError(f"unassigned layer precision checks: {sorted(observations)}")
    results = {
        name: dict(passed=all(test["passed"] for test in tests.values()), checks=tests)
        for name, tests in checks.items()
    }
    if errors and all(result["passed"] for result in results.values()):
        raise ValueError("C1 per-output verdict differs from the final check")
    return results


def verify_indexer(binding):
    """Check planned bindings. Use native Memory Trace to measure executed accesses."""
    index = binding.stages["index_project"]
    assert len(index.q_binding.gathers) >= 2
    for plan in index.q_binding.gathers[:2]:
        assert plan.gathers
    scan = binding.stages["scan_inputs"]
    assert scan.members == len(scan.receivers) == 120
    assert index.weight_binding.transfers.counts
    described = dict(planned_query_gathers=2, planned_scan_members=scan.members)
    key = binding.stages["key"] if "key" in binding.stages else getattr(index, "k_binding", None)
    if key is not None:
        if key.delivery is None or key.writeback is None:
            raise AssertionError("bound K stage requires delivery and writeback")
        described["planned_key_rows"] = key.rows
        described["planned_key_delivery_members"] = key.delivery.members
    return described


def verify_candidate_pool(binding):
    """Check the eight actual source regions and the one segment per destination."""
    plan = binding.stages["gen_cand_pool"]
    assert plan.members == len(plan.receivers) == 120
    assert len(plan.region_binding.regions) == 8
    headers = binding.stages["retrieve"].output_addresses["candidate_blocks"]
    spans = {rank: (destination.child, data) for rank, _reference, destination, data in plan.receivers}
    assert not plan.publications and len(plan.gathers) == 1
    for group, region in zip(LI_GROUPS, plan.region_binding.regions, strict=True):
        root = group[0]
        assert region.member == root and same_span(region.endpoint, headers[root])
        base = binding.worker.device_memory(worker_id=root // 30).get_base_addr(coreid=root % 30)
        assert region.offset == headers[root].address.base - base.base
        for owner in group:
            child, core = divmod(owner, 30)
            assert spans[owner] == (child, ((root, region.offset, 0, 8196),))
            destination = binding.outputs["cand_pool"][owner]
            assert (destination.child, destination.core, destination.device_id) == (
                child,
                core,
                binding.device_ids[child],
            )
            _reference, tensor, _endpoints, _config, placed = plan.gathers[0][child][core]
            assert placed == core and destination.nbytes == 8196
            assert (
                tensor.buffer == destination.tensor().buffer and tensor.byte_offset == destination.tensor().byte_offset
            )
    return dict(members=plan.members, regions=len(plan.region_binding.regions), receivers=len(plan.receivers))


def verify_c1_fetch(binding, layer, positions, pool, table):
    """Check the full local headers and identify actual readers separately."""
    fetch = binding.stages["c1_reuse_fa" if layer == 25 else "indexed_attention"]
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group[:10]):
            half, lane = divmod(stripe, 5)
            key = token, half, lane
            fields = fetch.endpoints[key]
            endpoint = fields["selection"]
            assert (endpoint.child, endpoint.core) == divmod(owner, 30)
            assert endpoint.device_id == binding.device_ids[endpoint.child] and endpoint.nbytes == 2052
            if layer in (20, 24):
                assert same_span(endpoint, binding.outputs["selection_fa"][key])
            header = read(binding.worker, endpoint, "<i4", (513,))
            if positions is None:
                ids = binding.resident_inputs["ids"][token]
                assert header[0] == len(ids) and np.all(header[1 + len(ids) :] == -1)
                np.testing.assert_array_equal(header[1 : 1 + len(ids)], ids)
            else:
                np.testing.assert_array_equal(header.view("u1"), positions[token].ravel())
            np.testing.assert_array_equal(read(binding.worker, fields["pages"], "<u4", table.shape), table)
            assert ("records" in fields) == ("count" in fields) == bool(lane)
            if lane:
                first = (lane - 1) * 128
                ids = header[1 + first : 1 + min(first + 128, int(header[0]))]
                count = read(binding.worker, fields["count"], "<u4", (1,))
                assert count[0] == len(ids)
                slots = table[ids // 128] * 128 + ids % 128
                records = read(binding.worker, fields["records"], "u1", (128, 320))
                np.testing.assert_array_equal(records[: len(ids)], pool[slots])
    assert len(fetch.endpoints) == 80
