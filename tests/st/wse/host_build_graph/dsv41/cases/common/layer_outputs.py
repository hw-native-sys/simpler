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

import numpy as np
from simpler.task_interface import TensorArgType

from ...common.deployment import EXPERT_UP, LI_GROUPS
from ...common.fixed_global_regions import native_span
from ...common.host_binding import same_span, tensor_endpoint
from ...common.topology import physical_core_id
from ...operators.ffn import program as ffn_program
from ...operators.gate import program as gate_program
from .layer_precision import check, measure, measure_owner  # noqa: F401  Keep the multilayer comparison API.
from .native_validation import read
from .resource_audit import check_lifetimes


def _check_stage_arguments(abi, root):
    for name, (calls, _, _) in abi._plans.items():
        args = calls
        record = abi.records[name]
        assert record["scalars"] == [args.scalar(i) for i in range(args.scalar_count())], name
        assert len(record["tensors"]) == args.tensor_count(), name
        for i, field in enumerate(record["tensors"]):
            assert 0 <= field["window"] < root.tensor_count(), (name, i)
            actual = root.tensor(field["window"])
            expected = args.tensor(i)
            if field.get("passthrough"):
                assert actual == expected, (name, i)
            else:
                base, span = native_span(actual)
                address, width = native_span(expected)
                assert base + field["offset"] == address and address + width <= base + span, (name, i)
                assert (field["dtype"], field["shapes"], field["strides"]) == (
                    expected.dtype,
                    list(expected.shapes),
                    list(expected.strides),
                ), (name, i)
            assert field["tag"] == args.tag(i).value, (name, i)
        if name in abi._nested:
            _check_stage_arguments(abi._nested[name], args)


def audit_layer_arguments(binding, arguments, *, writes_pool=None):
    """Verify the real L2 SRAM and GM descriptors used to reconstruct stage operands."""
    abi = binding.bindings
    (device,) = binding.device_ids
    memory = binding.worker.device_memory()
    cores = abi._core_ids
    assert arguments.scalar_count() == 0
    assert arguments.tensor_count() == len(cores) + int(abi.home is not None)
    for index, core in enumerate(cores):
        window = memory.get_base_addr(deviceid=device, coreid=core)
        actual = arguments.tensor(index)
        assert actual.buffer.identity == window.identity
        assert native_span(actual) == (window.base, window.nbytes)
        assert arguments.tag(index) == TensorArgType.INOUT
    if abi.home is not None:
        assert arguments.tensor(len(cores)) == abi.home
        expected = (
            TensorArgType.INOUT if (abi.writes_home if writes_pool is None else writes_pool) else TensorArgType.INPUT
        )
        assert arguments.tag(len(cores)) == expected
    _check_stage_arguments(abi, arguments)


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
                assert (endpoint.child, endpoint.core) == (0, physical_core_id(rank))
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
    direct = binding.worker.level == 2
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
                assert (ep.child, ep.core) == (
                    (0, routed["owners"][rank]) if direct else divmod(routed["owners"][rank], 30)
                )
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

    c2 = hasattr(binding, "scan_producer")
    producer = binding.scan_producer if c2 else binding.indexed
    index = producer.index
    scan = binding.stages["retrieval"] if c2 else producer.scan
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
    assert len(weights.reduced) == 8 and all(ep.core == weights.weight.core for ep in weights.reduced)
    for rank, (ep, site) in enumerate(zip(weights.inputs, weights.placement, strict=True)):
        assert (ep.child, ep.core) == site and ep.nbytes == 1024
        assert same_span(ep, binding.stages["front"].outputs["norm"][rank])
    front = binding.stages["front"]["qkv"]
    # Qb's native stage views follow QR rank order on the single Device.
    qb_stage = index.arguments["idx_qblock"]
    projection_inputs = ((qb_stage.tensor(i + 1), qb_stage.tensor(i + 2)) for i in range(0, qb_stage.tensor_count(), 3))
    for rank, (payload, scale) in zip(range(64), projection_inputs, strict=True):
        core = front["query_cores"][rank]
        assert index.projection.frames[0, core].rank == rank
        address = front["allocations"][core]
        for tensor, offset, size in ((payload, 0, 10240), (scale, 10240, 320)):
            assert tensor.buffer.identity == address.identity
            assert native_span(tensor) == (address.base + offset, size)
    cache = producer.cache
    source = binding.resident_inputs.get("index_cache") if cache is None else cache.index_cache
    counts["split_sources"] = verify_scan_sources(binding.worker, scan, source)
    if c2:
        from ..layers.l2_c2_full.observations import _key_records  # noqa: PLC0415

        counts["cache_targets"] = _key_records(binding)
    elif cache is not None:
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
            core = physical_core_id(owner)
            assert ep is plan.outputs["cand_pool"][owner]
            assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (0, core, binding.device_ids[0], 8196)
            assert plan.frames[t, stripe].site == (0, core)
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
            core = physical_core_id(owner)
            assert fa["cores"][token // 2][10 * (token % 2) + stripe] == core
            if positions is not None:
                source = fields["selection"]
                assert source.nbytes == 2052 and (source.child, source.core) == (0, core)
                assert source.device_id == binding.device_ids[0]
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
