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

import numpy as np
from simpler.task_interface import TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import (
    check,  # noqa: F401  Keep the multilayer comparison API.
    measure_owner,  # noqa: F401  Keep the multilayer comparison API.
)
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import (
    layer_measure as measure,  # noqa: F401  Keep the multilayer comparison API.
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    EXPERT_UP,
    FA_GROUPS,
    LI_GROUPS,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    read,
    same_span,
    tensor_endpoint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.resource_audit import check_lifetimes
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate_program


def audit_layer_arguments(binding, arguments, *, writes_pool=None):
    """Compare the actual submission with the prepared fields, including shape, stride and access."""
    expected = binding.tasks[0] if "scan_attention" in binding.stages else binding.args
    assert arguments.scalar_count() == expected.scalar_count() == 0
    assert arguments.tensor_count() == expected.tensor_count()
    memory = binding.worker.device_memory()
    gm = memory.get_base_addr(memory="global")
    pools = []
    for slot in range(expected.tensor_count()):
        value = arguments.tensor(slot)
        assert value == expected.tensor(slot), slot
        assert arguments.tag(slot) == expected.tag(slot), slot
        address, size = native_span(value)
        if gm.base <= address < gm.base + gm.nbytes:
            assert address + size <= gm.base + gm.nbytes
            pools.append(slot)
    if writes_pool is not None:
        assert len(pools) == 1
        assert arguments.tag(pools[0]) == (TensorArgType.INOUT if writes_pool else TensorArgType.INPUT)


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
    gate = gate_program.gate_outputs(binding.stages["experts"], observe_dispatch=True)
    ffn = binding.outputs
    specs = {}
    for name, value in expected.items():
        dtype = value.dtype.str
        if name == "engram_y":
            endpoints = tuple(binding.outputs[name])
            owners = list(range(80))
            dtype = "bf16"
        elif name == "window":
            endpoints = tuple(binding.outputs["window"])
            owners = sorted(rank for group in FA_GROUPS for rank in group)
        elif name in ("selected", "weights"):
            endpoints = gate[name]
            owners = list(range(8))
            for score, ep in enumerate(endpoints):
                selection = binding.stages["experts"]["selection"][score]
                placements = binding.stages.get("placements", {})
                placement = placements.get("hc_ffn", placements.get("gate"))
                assert (ep.child, ep.core) == (0, physical_core_id(30 * (score % 4) + score // 4, placement))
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
    """Match the live Post records to W, QR and the ordered Scan recipients."""
    stages = binding.stages
    index = stages["index"]
    front = stages["mla"]
    if "hc_work" in front:
        assert len(front["hc_work"]) == 80
    packets = front["roots"]["QANorm.packet"]
    assert len(packets) == 80
    for rank, ep in enumerate(packets):
        assert (ep.child, ep.core, ep.nbytes) == (0, 30 * (rank % 4) + rank // 4, 132)
    qr = front["roots"]["MLA.qr"]
    assert len(qr) == 64
    assert {ep.core for ep in qr} == set(front["pack_cores"])
    assert all(ep.nbytes == 10560 and ep.child == 0 for ep in qr)

    rows = index["scan_w"]
    assert len(rows) == len({ep.core for ep in rows.values()})
    if "scan_q" in index:
        assert index["scan_q"].keys() == rows.keys()
        assert len(rows) == len(index["record"])
    else:
        assert len(rows) == 120
    (result,) = index["result"]
    assert result.nbytes == 8 * 64
    for (token, stripe), weight in rows.items():
        if "scan_q" in index:
            record = index["scan_q"][token, stripe]
            assert (record.child, record.core, record.nbytes) == (0, weight.core, 2176)
            assert record in index["record"]
        assert (weight.child, weight.nbytes) == (0, 64)
        if weight.core == result.core:
            assert same_span(weight, result.slice(token * 64, 64))
        else:
            assert weight in index["wrow"]
        if "C1.fa" in stages["scan"]["roots"]:
            assert weight.core == physical_core_id(LI_GROUPS[token][stripe])
        np.testing.assert_array_equal(
            read(binding.worker, weight, "u1", (64,)), read(binding.worker, result.slice(token * 64, 64), "u1", (64,))
        )

    headers = stages["scan"]["headers"]
    assert len(headers) == 80
    assert all(header.nbytes == 2052 for header in headers)
    return dict(planned_scan_members=120, active_post=len(rows), weight_reductions=result.nbytes // 64)


def verify_candidate_pool(binding):
    """Read each complete header from its real output and confirm aliasing at all eight roots."""
    pool = binding.outputs["cand_pool"]
    headers = binding.outputs["candidate_blocks"]
    assert len(pool) == 120 and len(headers) == 8
    for token, group in enumerate(LI_GROUPS):
        root = group[0]
        assert pool[root] is headers[token]
        data = read(binding.worker, headers[token], "u1", (8196,))
        for owner in group:
            ep = pool[owner]
            core = physical_core_id(owner)
            assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (0, core, binding.device_ids[0], 8196)
            np.testing.assert_array_equal(read(binding.worker, ep, "u1", (8196,)), data)
    return dict(members=len(pool), regions=len(headers), receivers=len(pool), root_aliases=8)


def verify_c1_fetch(binding, layer, positions, pool, table):
    """Check both FA halves against live page prefixes, lengths, selected IDs and actual cache rows."""
    fields = binding.stages["fa"]["endpoints"]
    table = np.asarray(table, dtype="<u4").reshape(-1)
    values = np.asarray(pool, dtype="u1").reshape(-1, 320)
    dynamic = positions is not None
    owners = set()
    for token, group in enumerate(LI_GROUPS):
        if dynamic:
            header = np.asarray(positions[token]).view("<i4").reshape(-1)
            assert len(header) == 513 and 0 <= header[0] <= 512
            ids = header[1 : 1 + int(header[0])]
        else:
            ids = np.asarray(binding.resident_inputs["ids"][token], dtype="<i4").reshape(-1)
        for stripe, owner in enumerate(group[:10]):
            half, lane = divmod(stripe, 5)
            core = physical_core_id(owner)
            owners.add(core)
            if "fa_meta" in fields:
                meta = fields["fa_meta"][core]
                assert (meta.child, meta.core, meta.nbytes) == (0, core, 64)
            if dynamic:
                source = binding.headers[10 * token + stripe]
                assert (source.child, source.core, source.nbytes) == (0, core, 2052)
                np.testing.assert_array_equal(read(binding.worker, source, "<i4", (513,)), header)
            chunk = ids[(lane - 1) * 128 : lane * 128] if lane else ids[:0]
            if core not in fields["fa_records"]:
                assert not len(chunk)
                continue
            records = fields["fa_records"][core]
            cap = records.nbytes // 320
            assert 1 <= lane <= 4 and records.nbytes == cap * 320 and len(chunk) <= cap <= 128
            assert records.core == core
            if dynamic:
                count = fields["fa_length"][core]
                assert count.nbytes == 4 and read(binding.worker, count, "<u4", (1,))[0] == len(chunk)
            if not half:
                if dynamic and core == 6 and layer == 20:
                    page = binding.stages["cache"]["main_pages"][6]
                else:
                    page = fields["FA.pages.C1" if dynamic else "FA.pages.CPU"][core]
                n = page.nbytes // 4
                assert page.core == core and 0 < n <= len(table) and page.nbytes == 4 * n
                np.testing.assert_array_equal(read(binding.worker, page, "<u4", (n,)), table[:n])
                assert not len(chunk) or int(chunk.max()) // 128 < n
                if not dynamic:
                    np.testing.assert_array_equal(read(binding.worker, fields["Reuse.ids"][core], "<i4", (cap,)), chunk)
            assert np.all(chunk >= 0)
            slots = table[chunk // 128].astype("i8") * 128 + chunk % 128
            rows = read(binding.worker, records, "u1", (cap, 320))
            np.testing.assert_array_equal(rows[: len(chunk)], values[slots])
    assert len(owners) == 80
    if "fa_meta" in fields:
        assert set(fields["fa_meta"]) == owners
    return len(owners)
