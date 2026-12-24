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

from collections import Counter, defaultdict
from functools import wraps
from unittest.mock import patch

import numpy as np
from simpler.orchestrator import Orchestrator
from simpler.task_interface import TensorArgType

from ...common.deployment import EXPERT_UP, FA_GROUPS, LI_GROUPS
from ...common.fixed_global_regions import native_span
from ...common.host_binding import same_span, tensor_endpoint
from ...operators.ffn import program as ffn_program
from ...operators.gate import program as gate_program
from ..ffn import audit as ffn_audit
from ..gate import audit as gate_audit
from ..hc_ffn import audit as hc_audit
from ..mla_prolog import audit as mla_audit
from ..wo_input import audit as input_audit
from ..wo_projection import audit as projection_audit
from .locality import SramLedger
from .native_validation import read
from .resource_audit import check_lifetimes


def deploy_checked(deploy, worker, inputs, *, edge_placement=None, shared_root=False, **kwargs):
    """Check each actual root submission against all its bound stages."""
    submit = Orchestrator.submit_next_level_group
    calls = []

    @wraps(submit)
    def observe(orch, handle, args, config, *, workers, **options):
        if config.output_prefix.endswith("-layer"):
            assert list(workers) == list(range(4)) and len(args) == 4
            # Scratch is batch-local and may be reused before the chain returns.
            calls.append((config.output_prefix, tuple(args), SramLedger(worker)))
        return submit(orch, handle, args, config, workers=workers, **options)

    with patch.object(Orchestrator, "submit_next_level_group", observe):
        binding = deploy(worker, inputs, **kwargs)
    layers = list(binding.layers.values()) if hasattr(binding, "layers") else [binding]
    if shared_root:
        assert len(calls) == 1, f"expected one grouped submission, observed {len(calls)}"
        binding.actual_prefix = calls[0][0]
        calls *= len(layers)
    for layer, (prefix, args, ledger) in zip(layers, calls, strict=True):
        assert prefix == layer.capture_prefix + "-layer"
        values = inputs[layer.layer_contract["dsv41_layer"]] if hasattr(binding, "layers") else inputs
        layer.actual_roots = args
        # The shared root carries the producer's write permission through both read-only consumers.
        writes_pool = "c1_compress" in (layers[0] if shared_root else layer).bindings.records
        _audit_layer(layer, args, ledger, inputs=values, edge_placement=edge_placement, writes_pool=writes_pool)
    return binding


def _audit_paged(binding, roots, writes_pool):
    """Compare all 80 real Q inputs and every window reader with its local MLA producer."""
    from .scan_attention import _check_abi  # noqa: PLC0415

    stages = binding.stages
    front, fa = stages["front"], stages["attention"]
    calls = fa["tasks"]
    tag = TensorArgType
    tags = [[tag.INOUT, tag.INPUT, tag.INPUT, tag.INPUT] * 20 + [tag.INPUT] for _ in range(4)]
    _check_abi(binding, roots, "attention", calls, tags, [19] * 4)
    for child, (task, root) in enumerate(zip(calls, roots, strict=True)):
        assert root.tensor_count() == 121 and not root.scalar_count()
        writable = child == 0 and writes_pool
        assert root.tensor(120) == task.tensor(80)
        assert root.tag(120) == (tag.INOUT if writable else tag.INPUT)
        assert [root.tag(i) for i in range(120)] == [tag.INOUT] * 30 + [tag.INPUT] * 90
        assert task.scalar(0) == child and task.scalar(1) == 2
        assert [task.scalar(i) for i in range(2, 6)] == list(binding.device_ids)
        for local in range(20):
            core = (task.scalar(6 + child * 3 + local // 12) >> (5 * (local % 12))) & 31
            assert core == fa["cores"][child][local]
            owner = child * 30 + core
            group = FA_GROUPS[4 * child + local // 5]
            assert owner in group
            for n, name in enumerate(("query", "window"), 1):
                if n == 2 and local % 5:
                    continue
                source = front.outputs[name][owner]
                assert (source.child, source.core, source.device_id) == (child, core, binding.device_ids[child])
                assert native_span(task.tensor(4 * local + n)) == (source.address.base, source.nbytes)
    return fa


def _audit_layer(binding, roots, ledger, *, inputs, edge_placement, writes_pool):
    stages = binding.stages
    front = stages["front"]
    mla_audit.audit(front, roots, records=binding.bindings.records.get("front"))
    mla_audit.verify_tables(front)
    if "scan_attention" in stages:
        from .scan_attention import audit  # noqa: PLC0415

        attention = stages["attention"]
        binding.scan_audit = audit(binding, roots, inputs, placement=edge_placement)
    else:
        attention = _audit_paged(binding, roots, writes_pool)
    packed = stages["wo_input"]
    for ep, operand in zip(attention.output_endpoints, packed["attention"], strict=True):
        assert native_span(operand.tensor) == (ep.address.base, ep.nbytes)
        assert (operand.child, operand.core, operand.device) == (ep.child, ep.core, ep.device_id)
    records = binding.bindings.records
    input_audit.audit(packed, roots, records["wo_input"], ledger=ledger)
    projection_audit.check(binding.worker, stages["wo_projection"], roots, producer=packed, records=records["wo"])
    hc_audit.audit(stages["hc_ffn"], roots, records["hc_ffn"], ledger=ledger)
    for name, audit in (("gate", gate_audit), ("ffn", ffn_audit)):
        audit.audit(stages[name], roots, records[name])


def verify_retained(specs):
    """All exported shards remain live together until the final observation."""
    regions = defaultdict(list)
    # A C1 root publishes the complete block list in its own cand_pool slot.
    # Keep both observable names, but require one exact backing object.
    roots = {}
    for prefix in ("", "l20_"):
        blocks, pool = prefix + "candidate_blocks", prefix + "cand_pool"
        if blocks in specs and pool in specs:
            receivers = specs[pool]
            sources = specs[blocks]
            assert list(receivers["owners"]) == list(range(120))
            assert list(sources["owners"]) == [g[0] for g in LI_GROUPS]
            for rank, endpoint in zip(sources["owners"], sources["endpoints"], strict=True):
                assert endpoint is receivers["endpoints"][rank] and endpoint.nbytes == 8196
                assert (endpoint.child, endpoint.core) == divmod(rank, 30)
                roots[pool, rank] = endpoint
    for name, spec in specs.items():
        if name.endswith("compressed_pool"):
            continue
        for rank, endpoint in enumerate(spec["endpoints"]):
            if roots.get((name, rank)) is endpoint:
                continue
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
        root = source.get("window_identity", source["identity"])
        bound, spans = physical.setdefault(root, (window, []))
        alias = name in ("cand_pool", "candidate_blocks") and entry["owner"] in {g[0] for g in LI_GROUPS}
        signature = (entry["owner"], entry.get("sha256"), identity) if alias and size == 8196 else None
        if (
            not identity
            or window != bound
            or not root
            or physical.setdefault(owner, root) != root
            or physical.setdefault(("allocation", identity), root) != root
            or any(
                start < right
                and left < start + size
                and not (
                    signature is not None
                    and signature[1]
                    and signature == previous
                    and left == start
                    and right == start + size
                    and {field, name} == {"candidate_blocks", "cand_pool"}
                )
                for left, right, field, previous in spans
            )
            or entry["bytes"] != size
            or entry["backing_identity"] != source["identity"]
            or entry["address"] != source["address"]
            or source["base"] <= 0
            or offset < 0
            or size > source["size"] - offset
        ):
            raise ValueError(f"native predecessor {name} physical endpoint differs")
        spans.append((start, start + size, name, signature))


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


def checked_fields(worker, binding, expected, specs):
    """Resolve this entire observation before its first copy_from."""
    if worker is not binding.worker:
        raise ValueError("terminal observation requires its producing Worker")
    edge = getattr(binding, "stages", {}).get("scan_attention")
    if edge is None:
        if hasattr(binding, "scan_producer") or ("c2_state" in expected and "selected_positions" in expected):
            raise ValueError("missing completed L2 producer")
        return specs
    terms = edge.terminals
    if terms is not None and not terms.fields and "engram_y" in binding.outputs:
        return specs
    if terms is None or not terms.fields:
        raise ValueError("missing completed L2 terminal sources")
    terms.verify_all(binding, edge)
    if specs.keys() != expected.keys() or expected.keys() != terms.fields.keys():
        raise ValueError("L2 terminal set differs from the completed layer")
    result = {}
    for name, value in expected.items():
        source = terms.fields[name]
        spec = specs[name]
        dtype = "bf16" if name.endswith("_result") else value.dtype.str
        if (
            len(value) != len(source.owners)
            or dtype != spec["storage_dtype"]
            or dtype == "bf16"
            and value.dtype.str != "<f4"
        ):
            raise ValueError(f"{name}: reference owner axis or storage type changed")
        source.verify(name, spec["owners"], spec["endpoints"], value.shape[1:], dtype)
        result[name] = dict(spec, owners=source.owners, endpoints=source.endpoints)
    return result


def collect(worker, binding, expected, *, specs=None, raw_owners=None):
    """Read actual owner payloads; retain exact bytes and original owner order."""
    specs = fields(binding, expected) if specs is None else specs
    if set(specs) != set(expected):
        raise ValueError(
            f"source output mapping differs: missing={set(expected) - set(specs)}, extra={set(specs) - set(expected)}"
        )
    specs = checked_fields(worker, binding, expected, specs)
    verify_retained(specs)
    actual = {}
    for name, value in expected.items():
        spec = specs[name]
        endpoints = spec["endpoints"]
        if len(endpoints) != len(value) or len(spec["owners"]) != len(endpoints):
            raise ValueError(f"source owner count differs for {name}")
        observed = []
        for owner, endpoint in zip(spec["owners"], endpoints, strict=True):
            dtype = spec["storage_dtype"]
            if raw_owners is None:
                observed.append(read(worker, endpoint, dtype, value.shape[1:]))
            else:
                captured = []
                observed.append(read(worker, endpoint, dtype, value.shape[1:], capture=captured))
                (raw,) = captured
                if (name, owner) in raw_owners:
                    raise ValueError(f"{name}[{owner}]: duplicate raw owner")
                raw_owners[name, owner] = raw
        actual[name] = np.stack(observed)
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
    if case in ("l20_c1_full", "l20_c1_full_128k"):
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
    """Reconcile every active Post, QR field, weight row and cache source with its producer."""
    from .indexer_checks import check_qw_tables  # noqa: PLC0415
    from .native_validation import verify_scan_sources  # noqa: PLC0415

    index, scan = binding.indexed.index, binding.indexed.scan
    q, weights = index.projection, index.delivery
    assert len(scan.arenas) == 120
    active = {key for key, frame in scan.frames.items() if frame.fragment.rows}
    for name, size in (("scan_q", 2176), ("scan_weights", 64)):
        assert active == index.scan_inputs[name].keys()
        for key, ep in index.scan_inputs[name].items():
            assert ep.nbytes == size and (ep.child, ep.core) == scan.frames[key].site
    assert q.tables.keys() == active
    counts = Counter()
    check_qw_tables(binding.worker, index, counts)
    assert len(weights.inputs) == len(weights.placement) == len(weights.partials) == 80
    assert len(weights.reduced) == 8 and len(weights.tables) == 9
    for rank, (ep, site) in enumerate(zip(weights.inputs, weights.placement, strict=True)):
        assert (ep.child, ep.core) == site and ep.nbytes == 1024
        assert same_span(ep, binding.stages["front"].outputs["norm"][rank])
    for rank in range(64):
        child, local = rank % 4, rank // 4
        front = binding.stages["front"]["qkv"]
        core = front["query_cores"][child][local]
        assert index.projection.frames[child, core].rank == rank
        base = front["allocations"][child][core].base
        task = index.arguments["idx_qb"][child]
        assert native_span(task.tensor(3 * local + 1)) == (base, 10240)
        assert native_span(task.tensor(3 * local + 2)) == (base + 10240, 320)
    cache = binding.indexed.cache
    source = binding.resident_inputs.get("index_cache") if cache is None else cache.index_cache
    counts["split_sources"] = verify_scan_sources(binding.worker, scan, source)
    if cache is not None:
        key, compression = cache.key, cache.compressor
        assert key.rows == len(key.prefix) == len(compression.roots) == 8
        for rank, prefix in enumerate(key.prefix):
            latent = compression.fields[rank, "k_prefix0"]
            # L20's private K allocation can retire before the chain is observed.
            # FixedMemoryAddress records the original window and exact byte offset.
            assert latent.address.identity == prefix.address.identity and latent.address == prefix.address
            assert (prefix.child, prefix.device, prefix.core) == (0, binding.device_ids[0], rank)
            assert latent.nbytes == prefix.nbytes == 1024
            assert (latent.child, latent.core) == (0, rank)
        assert len(key.targets) == 8 and all(len(destinations) == 32 for destinations in key.targets)
        counts["cache_targets"] = sum(map(len, key.targets))
    return dict(counts, planned_scan_members=120, active_post=len(active), weight_reductions=len(weights.reduced))


def verify_candidate_pool(binding):
    """Read each complete header from its real output and confirm aliasing at all eight roots."""
    plan = binding.stages["retrieve"]
    pool = binding.outputs["cand_pool"]
    headers = plan.output_addresses["candidate_blocks"]
    assert len(pool) == 120 and len(headers) == 8
    for t, group in enumerate(LI_GROUPS):
        root = group[0]
        assert pool[root] is headers[root]
        data = read(binding.worker, headers[root], "u1", (8196,))
        for stripe, owner in enumerate(group):
            ep = pool[owner]
            child, core = divmod(owner, 30)
            assert ep is plan.outputs["cand_pool"][owner]
            assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (child, core, binding.device_ids[child], 8196)
            assert plan.frames[t, stripe].site == (child, core)
            np.testing.assert_array_equal(read(binding.worker, ep, "u1", (8196,)), data)
    return dict(members=len(pool), regions=len(headers), receivers=len(pool), root_aliases=8)


def verify_c1_fetch(binding, layer, positions, pool, table):
    """Inspect the actual paged selection, page prefix and each pair of record readers."""
    from ..sparse_attn.reuse_audit import _directory  # noqa: PLC0415

    fa = binding.stages["attention"]
    table = np.asarray(table, dtype="<u4").reshape(-1)
    values = np.asarray(pool, dtype="u1").reshape(-1, 320)
    assert len(fa["endpoints"]) == 80
    for token, group in enumerate(LI_GROUPS):
        if positions is None:
            ids = np.asarray(binding.resident_inputs["ids"][token], dtype="<i4").reshape(-1)
        else:
            header = np.asarray(positions[token]).view("<i4").reshape(-1)
            assert len(header) == 513 and 0 <= header[0] <= 512
            ids = header[1 : 1 + int(header[0])]
        seen = Counter()
        for stripe, owner in enumerate(group[:10]):
            half, lane = divmod(stripe, 5)
            key = token, half, lane
            fields = fa["endpoints"][key]
            child, core = divmod(owner, 30)
            assert fa["cores"][child][10 * (token % 2) + stripe] == core
            if positions is not None:
                source = fields["selection"]
                assert source.nbytes == 2052 and (source.child, source.core) == (child, core)
                assert source.device_id == binding.device_ids[child]
                selected = binding.resident_inputs if layer == 25 else binding.outputs
                assert same_span(source, selected["selection_fa"][key])
                np.testing.assert_array_equal(read(binding.worker, source, "<i4", (513,)), header)
            chunk = ids[(lane - 1) * 128 : lane * 128] if lane else ids[:0]
            receiver = "pages" in fields
            active = "records" in fields
            assert receiver == ("directory" in fields)
            assert active == ("count" in fields)
            assert active or not len(chunk)
            if not active:
                assert not receiver
                continue
            assert 1 <= lane <= 4
            assert fields["records"].nbytes % 320 == 0
            cap = fields["records"].nbytes // 320
            assert len(chunk) <= cap <= 128
            assert read(binding.worker, fields["count"], "<u4", (1,))[0] == len(chunk)
            if receiver:
                seen[lane] += 1
                pages = fields["pages"]
                n = pages.nbytes // 4
                assert pages.nbytes == 4 * n and 0 < n <= len(table)
                np.testing.assert_array_equal(read(binding.worker, pages, "<u4", (n,)), table[:n])
                assert not len(chunk) or int(chunk.max()) // 128 < n
                if positions is None:
                    np.testing.assert_array_equal(read(binding.worker, fields["selection"], "<i4", (cap,)), chunk)
                paired = fa["endpoints"][token, 1 - half, lane]["records"]
                _directory(binding.worker, fields["directory"], (fields["selection"], paired))
            rows = read(binding.worker, fields["records"], "u1", (cap, 320))
            assert np.all(chunk >= 0)
            slots = table[chunk // 128].astype("i8") * 128 + chunk % 128
            np.testing.assert_array_equal(rows[: len(chunk)], values[slots])
        assert seen == Counter(lane for lane in range(1, 5) if "records" in fa["endpoints"][token, 0, lane])
    return len(fa["endpoints"])
