# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit native full-layer numerical handoffs, separate from raw run files."""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.backbone import slot_rows
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.experts import route_capacity
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    COLUMNS,
    DEVICE_CORES,
    EXPERT_UP,
    FA_GROUPS,
    LI_GROUPS,
    SOURCE_REVISION,
    coordinate,
    expert_owners,
    physical_core_id,
    region_owner,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    check,
    check_c1,
    checked_fields,
    validate_c1_layout,
    verify_retained,
)

BACKEND = "simpler-native-wsesim-layer-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def target_fingerprint(checkout):
    checkout = Path(checkout)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    source = checkout / "tests/st/wse/host_build_graph/dsv41"
    files = {
        str(p.relative_to(checkout)): sha(p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".cpp", ".h", ".hpp")
    }
    dirty = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=checkout, text=True).strip()
    return dict(head=head, branch=branch, dirty_source_sha256=dirty, files=files)


def _decode(raw, dtype, shape):
    if dtype == "bf16":
        values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(raw, dtype)
    return values.reshape(shape)


def _compare(layer, case, actual, expected, records, references, provenance):
    owners = {name: [entry["owner"] for entry in record["owners"]] for name, record in records.items()}
    if layer == 25:
        from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.inputs import (  # noqa: PLC0415
            compare_outputs,
        )

        return compare_outputs(case, actual, expected, owners, references)
    if references:
        raise ValueError("unexpected bound references for layer")
    if layer in (20, 24):
        from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import inputs as full  # noqa: PLC0415
        from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import inputs as reindex  # noqa: PLC0415

        return check_c1(full if layer == 20 else reindex, case, actual, expected, owners, provenance=provenance)
    return check(actual, expected)


def layer_output_owners(layer, case):
    """Reconstruct the full source observation set without reading an archive."""
    cases = {
        "l2_c2_full": 2,
        "with_engram": 14,
        "cross_page_top512": 2,
        "l20_c1_full": 20,
        "l24_c1_reindex": 24,
    }
    cases.update(
        l2_c2_full_128k=2,
        l20_c1_full_128k=20,
        l24_c1_reindex_128k=24,
        l24_c1_reindex_standalone=24,
        l24_c1_reindex_standalone_128k=24,
    )
    for name, number in (("l0_swa", 0), ("l3_c2_reuse", 3), ("l25_c1_reuse", 25)):
        cases[name] = cases[name + "_128k"] = number
        if number in (3, 25):
            cases[name + "_standalone"] = cases[name + "_standalone_128k"] = number
    if cases.get(case) != layer:
        raise ValueError("native predecessor case and source layer differ")
    if layer == 25:
        from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.inputs import output_owners  # noqa: PLC0415

        return output_owners(route_capacity(slot_rows()))
    tokens = list(range(8))
    owners = dict(
        window=sorted(owner for group in FA_GROUPS for owner in group),
        selected=tokens,
        weights=tokens,
    )
    if layer in (2, 14, 20, 24):
        owners["selected_positions"] = [members[0] for members in LI_GROUPS]
    if layer in (2, 14, 20):
        owners.update(
            compressed_pool=[2**32 - 1],
            compressed_pages=[0],
            combined_pages=[0],
            split_k=tokens,
            split_s=tokens,
            combined_k=tokens,
        )
        if layer == 20:
            owners["candidate_blocks"] = [members[0] for members in LI_GROUPS]
            owners["cand_pool"] = list(range(120))
        else:
            owners["c2_state"] = tokens
    if case == "with_engram":
        owners["engram_y"] = list(range(80))
    capacity = route_capacity(slot_rows())
    for slot, members in enumerate(EXPERT_UP):
        root = [members[0]]
        owners[f"slot{slot}_count"] = list(members)
        owners[f"slot{slot}_result"] = root
        if slot == 3:
            continue
        owners[f"slot{slot}_map"] = root
        for row in range(capacity):
            owners[f"slot{slot}_index_{row}"] = root
            owners[f"slot{slot}_weight_{row}"] = root
    return owners


def _logical_location(name, rank, experts):
    if name.startswith("slot"):
        return (0, experts[rank]) if isinstance(experts[rank], int) else experts[rank][:2]
    if name in ("window", "selected_positions", "candidate_blocks", "cand_pool"):
        child, row, column = coordinate(rank)
        return child, row * COLUMNS + column
    if name in ("c2_state", "engram_y", "selected", "weights"):
        return rank % 4, rank // 4
    if name == "compressed_pool":
        return 0, 0
    # Split/combined cache records and their page tables reside on child zero.
    return 0, rank


def _location(name, rank, experts):
    region, local = _logical_location(name, rank, experts)
    return 0, local if name.startswith("slot") else physical_core_id(region_owner(region, local))


def _c1_layout(worker, name, endpoints):
    layout = []
    for endpoint in endpoints:
        memory = worker.device_memory(worker_id=endpoint.child)
        window = (
            memory.get_base_addr(memory="global")
            if name == "compressed_pool"
            else memory.get_base_addr(coreid=endpoint.core)
        )
        identity = endpoint.address.identity
        if identity != window.identity:
            with worker._fixed_memory_lock:
                allocation = worker._fixed_allocations.get(identity)
                if allocation is None or allocation[1] != window.identity:
                    raise ValueError(f"{name}: C1 output has the wrong backing window")
                buffer, _, start, _ = allocation
                relative = endpoint.address.base - window.base - start
                if buffer.closed or relative < 0 or relative + endpoint.nbytes > buffer.nbytes:
                    raise ValueError(f"{name}: C1 output exceeds its allocation")
        layout.append(
            dict(
                address=endpoint.address.base,
                base=window.base,
                size=window.nbytes,
                identity=repr(identity),
                window_identity=repr(window.identity),
            )
        )
    return layout


def _validate_index_records(layer, case, records, expected, topology):
    owners = layer_output_owners(layer, case)
    if records.keys() != owners.keys() or expected.keys() != owners.keys():
        raise ValueError("native predecessor requires every original Indexer layer observation")
    physical = {}
    experts = expert_owners()
    for name, ranks in owners.items():
        record = records[name]
        value = expected[name]
        dtype = "bf16" if name.endswith("_result") or name == "engram_y" else value.dtype.str
        if (
            record["reference"] != f"reference/{name}.npy"
            or len(value) != len(ranks)
            or len(record["owners"]) != len(ranks)
        ):
            raise ValueError(f"native predecessor {name} replica count or reference differs")
        if layer in (20, 24):
            validate_c1_layout(name, record, value, dtype, physical)
        for rank, entry in zip(ranks, record["owners"], strict=True):
            child, core = _location(name, rank, experts)
            if (
                entry["owner"] != rank
                or (entry["child"], entry["core"], entry["device_id"]) != (child, core, topology[child]["device_id"])
                or entry["address_space"] != ("global" if name == "compressed_pool" else "sram")
                or entry["file"] != f"actual/{name}-{rank}.bin"
                or entry["shape"] != list(value.shape[1:])
                or entry["storage_dtype"] != dtype
            ):
                raise ValueError(f"native predecessor {name} shard differs from the Indexer layer output contract")


def _validate_records(layer, case, records, expected, topology):
    if layer in (2, 14, 20, 24):
        _validate_index_records(layer, case, records, expected, topology)
    if layer == 25:
        from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse.inputs import (  # noqa: PLC0415
            validate_records,
        )

        validate_records(records, expected, tuple(device["device_id"] for device in topology))


def _archive_references(final_references, payloads):
    references = {}
    for name, reference in final_references.items():
        contents = Path(reference["file"]).read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if digest != reference["sha256"]:
            raise ValueError(f"{name} reference digest mismatch")
        filename = f"reference/{name}-{digest}.npz"
        references[name] = dict(file=filename, sha256=digest)
        payloads[filename] = contents
    return references


def _cache_metadata(layer, source):
    if layer not in (2, 14, 20, 24):
        return {}
    basis = source.get("index_cache_basis")
    if not isinstance(basis, str) or not basis:
        raise ValueError("native predecessor requires the producer index cache basis")
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.inputs import (  # noqa: PLC0415
        input_options as c2_options,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.inputs import (  # noqa: PLC0415
        input_options as c1_options,
    )
    from tests.st.wse.host_build_graph.dsv41.operators.indexer_qw.program import index_cache_basis  # noqa: PLC0415

    if layer in (20, 24):
        options = c1_options("l20_c1_full")
    else:
        options = c2_options("l2_c2_full" if layer == 2 else "with_engram")
    if basis != index_cache_basis(options):
        raise ValueError("native predecessor index cache basis differs from the producer fixture")
    return dict(index_cache_basis=basis)


def direct_profile(worker, device_id):
    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    config = PROJECT_ROOT / "src/wse/platform/config/default_simulation.json"
    builder = RuntimeBuilder("wsesim")
    binaries = builder.get_binaries("host_build_graph")
    profile = {
        "config": str(config),
        "config_sha256": sha(config),
        "hardware": json.loads(config.read_text())["hardware"],
        "lib_dir": str(builder._LIB_DIR),
        "binaries": {str(p): sha(p) for p in (binaries.host_path, binaries.aicore_path, binaries.sim_context_path)},
    }
    memory = worker.device_memory()
    accessible = memory.get_base_addr(coreid=DEVICE_CORES - 1).nbytes > 0
    try:
        memory.get_base_addr(coreid=DEVICE_CORES)
    except (ValueError, RuntimeError, IndexError):
        rejected = True
    else:
        raise ValueError("native handoff Device exceeds the configured Core count")
    topology = [
        dict(
            device_id=device_id,
            core_count=DEVICE_CORES,
            pe_per_core=4,
            core119_accessible=accessible,
            core120_rejected=rejected,
        )
    ]
    return profile, topology


def _check_export_profile(profile, topology):
    count = DEVICE_CORES
    if profile["hardware"]["core_count"] != count or profile["hardware"]["pe_per_core"] != 4:
        raise ValueError("native handoff profile does not match the selected WSE model")
    if len(topology) != 1 or len({v["device_id"] for v in topology}) != 1:
        raise ValueError("native handoff requires one physical Device window")
    last = f"core{count - 1}_accessible"
    first_invalid = f"core{count}_rejected"
    if any(v["core_count"] != count or v["pe_per_core"] != 4 or not v[last] or not v[first_invalid] for v in topology):
        raise ValueError("native handoff requires the probed WSE Device windows")
    if sha(profile["config"]) != profile["config_sha256"]:
        raise ValueError("native handoff configuration changed")
    if any(sha(path) != digest for path, digest in profile["binaries"].items()):
        raise ValueError("native handoff runtime binary changed")


def _preflight_l2(case, binding, fields, expected, profile, topology, target, provenance):
    edge = binding.stages["scan_attention"]
    if edge.receipt is not None or edge.remapped or edge.terminals is None or not edge.terminals.fields:
        raise ValueError("L2 export requires the complete unused original deployment")
    fields = checked_fields(binding.worker, binding, expected, fields)
    verify_retained(fields)
    owners = layer_output_owners(2, case)
    devices = tuple(item["device_id"] for item in topology)
    if devices != tuple(binding.device_ids) or owners.keys() != fields.keys():
        raise ValueError("L2 terminal roster or topology differs")
    experts = expert_owners()
    for name, ranks in owners.items():
        if tuple(ranks) != tuple(fields[name]["owners"]):
            raise ValueError(f"{name}: terminal owner order differs")
        for rank, ep in zip(ranks, fields[name]["endpoints"], strict=True):
            child, core = _location(name, rank, experts)
            if (ep.child, ep.core, ep.device_id) != (child, core, devices[child]):
                raise ValueError(f"{name}[{rank}]: terminal physical placement differs")
    checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
    active_profile = direct_profile(binding.worker, devices[0])[0]
    active_target = target_fingerprint(checkout)
    if target != active_target or profile != active_profile:
        before, after = target["files"], active_target["files"]
        changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        keys = sorted(
            name for name in profile.keys() | active_profile.keys() if profile.get(name) != active_profile.get(name)
        )
        raise ValueError(
            f"L2 source or native profile differs from the executing case: files={changed}, profile={keys}"
        )
    if list(provenance) != json.loads(edge.terminals.provenance):
        raise ValueError("L2 input provenance differs from the executing layer")
    return fields


def export_layer(
    binding,
    root,
    *,
    layer,
    case,
    fields,
    expected,
    profile,
    topology,
    target,
    provenance=(),
):
    """Read all actual device outputs and publish only after original checks pass.

    fields maps each source output name to {owners,endpoints,storage_dtype}.
    Its ordered owner axis must match the independent golden reference.
    This function never uploads a reference or an intermediate tensor.
    """
    worker = binding.worker
    publish_l2 = layer == 2 and case in ("l2_c2_full", "l2_c2_full_128k", "cross_page_top512")
    if publish_l2 != (hasattr(binding, "scan_producer") and "engram_y" not in binding.outputs):
        raise ValueError("L2 source binding, case and layer differ")
    metadata = _cache_metadata(
        layer, binding.resident_inputs if layer == 24 else getattr(binding, "layer_contract", {})
    )
    root = Path(root)
    if root.exists() or root.is_symlink():
        raise ValueError("native predecessor output directory must be fresh")
    _check_export_profile(profile, topology)
    if set(fields) != set(expected):
        raise ValueError("native handoff must observe the complete original output set")
    if publish_l2:
        fields = _preflight_l2(case, binding, fields, expected, profile, topology, target, provenance)
    actual, records = {}, {}
    payloads = {}
    for name, field in fields.items():
        ref = expected[name]
        if len(field["endpoints"]) != ref.shape[0] or len(field["owners"]) != ref.shape[0]:
            raise ValueError(f"{name}: original owner axis differs")
        observed, entries = [], []
        for owner, endpoint in zip(field["owners"], field["endpoints"], strict=True):
            size = int(np.prod(ref.shape[1:])) * (
                2 if field["storage_dtype"] == "bf16" else np.dtype(field["storage_dtype"]).itemsize
            )
            if endpoint.nbytes != size:
                raise ValueError(f"{name}[{owner}]: actual byte extent differs")
            host = worker.create_buffer(size)
            try:
                worker.copy_from(host, endpoint.address)
                raw = bytes(host.host_view())
            finally:
                worker.release_buffer(host)
            observed.append(_decode(raw, field["storage_dtype"], ref.shape[1:]))
            filename = f"actual/{name}-{owner}.bin"
            payloads[filename] = raw
            entries.append(
                dict(
                    owner=int(owner),
                    file=filename,
                    bytes=size,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    shape=list(ref.shape[1:]),
                    storage_dtype=field["storage_dtype"],
                    device_id=endpoint.device_id,
                    child=endpoint.child,
                    core=endpoint.core,
                    address=endpoint.address.base,
                    backing_identity=repr(endpoint.address.identity),
                    address_space="global" if name == "compressed_pool" else "sram",
                )
            )
        actual[name] = np.stack(observed)
        layout = {"layout": field["layout"]} if "layout" in field else {}
        if layer in (20, 24):
            layout["layout"] = _c1_layout(worker, name, field["endpoints"])
        records[name] = dict(owners=entries, reference=f"reference/{name}.npy", **layout)
    _validate_records(layer, case, records, expected, topology)
    final_references = {name: field["final_reference"] for name, field in fields.items() if "final_reference" in field}
    checks = _compare(layer, case, actual, expected, records, final_references, provenance)
    if checks.keys() != records.keys() or any(not result["passed"] for result in checks.values()):
        raise ValueError("native predecessor requires every complete original golden check to PASS")
    references = _archive_references(final_references, payloads)
    manifest = dict(
        backend=BACKEND,
        status="PASS",
        source_revision=SOURCE_REVISION,
        target=target,
        layer=layer,
        case=case,
        run_id=uuid.uuid4().hex,
        topology=topology,
        profile=profile,
        outputs=records,
        comparisons=checks,
        final_references=references,
        provenance=list(provenance),
        **metadata,
    )
    _publish_archive(binding, root, manifest, payloads, expected, publish_l2)
    return manifest


def _publish_archive(binding, root, manifest, payloads, expected, publish_l2):
    records = manifest["outputs"]
    edge = binding.stages["scan_attention"] if publish_l2 else None
    acceptance = None
    root.parent.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent))
    try:
        (private / "actual").mkdir()
        (private / "reference").mkdir()
        for path, raw in payloads.items():
            (private / path).write_bytes(raw)
        for name, values in expected.items():
            path = private / records[name]["reference"]
            np.save(path, values, allow_pickle=False)
            if publish_l2:
                saved = np.load(path, allow_pickle=False)
                if saved.dtype != values.dtype or saved.shape != values.shape or saved.tobytes() != values.tobytes():
                    raise ValueError(f"{name}: archived reference changed")
            records[name]["reference_sha256"] = sha(path)
        if publish_l2:
            from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full.program import (  # noqa: PLC0415
                prepare_acceptance,
            )

            _check_index_archive(private, records)
            for path, raw in payloads.items():
                if (private / path).read_bytes() != raw:
                    raise ValueError("L2 archived bytes differ from the original terminal read")
            # The cross-page archive has its own history and cannot supply the L3 baseline.
            if manifest["case"] != "cross_page_top512":
                acceptance = prepare_acceptance(binding, manifest)
        encoded = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        (private / "native-layer.json").write_text(encoded)
        if (private / "native-layer.json").read_text() != encoded:
            raise ValueError("native predecessor manifest was not written completely")
        if root.exists() or root.is_symlink():
            raise ValueError("native predecessor output directory must be fresh")
        private.rename(root)
    except BaseException:
        try:
            (private / "native-layer.json").unlink(missing_ok=True)
            shutil.rmtree(private)
        except OSError:
            logging.getLogger(__name__).exception("Failed to remove incomplete private archive %s", private)
        raise
    if edge is not None:
        edge.receipt = acceptance


def _check_index_archive(root, outputs):
    # A relabelled L14 manifest must not hide its Engram observation.
    required = {entry["file"] for output in outputs.values() for entry in output["owners"]}
    required.update(output["reference"] for output in outputs.values())
    archived = {
        path.relative_to(root).as_posix()
        for folder in ("actual", "reference")
        for path in (root / folder).rglob("*")
        if path.is_file()
    }
    if required != archived:
        raise ValueError("native predecessor Indexer archive differs from the full observation set")


class NativeProducer:
    """Strict file-backed numerical handoff reader; it does not create a Worker."""

    def __init__(self, root, layer):
        self.root = Path(root)
        raw = (self.root / "native-layer.json").read_bytes()
        meta = json.loads(raw)
        if (
            meta["backend"] != BACKEND
            or meta["status"] != "PASS"
            or meta["source_revision"] != SOURCE_REVISION
            or meta["layer"] != layer
            or not meta["run_id"]
            or not meta["target"]["head"]
            or len(meta["target"]["dirty_source_sha256"]) != 64
        ):
            raise ValueError("wrong native predecessor identity or acceptance")
        if (
            not meta["outputs"]
            or set(meta["comparisons"]) != set(meta["outputs"])
            or any(not result["passed"] for result in meta["comparisons"].values())
        ):
            raise ValueError("native predecessor requires complete PASS comparisons")
        metadata = _cache_metadata(layer, meta)
        topology = meta["topology"]
        profile = meta["profile"]
        _check_export_profile(profile, topology)
        actual, expected = {}, {}
        for name, output in meta["outputs"].items():
            ref = self._file(output["reference"])
            if sha(ref) != output["reference_sha256"]:
                raise ValueError("native predecessor reference changed")
            expected[name] = np.load(ref, allow_pickle=False)
        _validate_records(layer, meta.get("case"), meta["outputs"], expected, topology)
        if layer in (2, 14, 20, 24):
            _check_index_archive(self.root, meta["outputs"])
        files = set()
        for name, output in meta["outputs"].items():
            values = []
            for entry in output["owners"]:
                path = self._file(entry["file"])
                if layer in (2, 14, 20, 24, 25):
                    stat = path.stat()
                    identity = stat.st_dev, stat.st_ino
                    if identity in files:
                        raise ValueError("native predecessor reuses an output file")
                    files.add(identity)
                payload = path.read_bytes()
                if len(payload) != entry["bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                    raise ValueError("native predecessor actual output changed")
                if (
                    entry["device_id"] != topology[entry["child"]]["device_id"]
                    or not 0 <= entry["core"] < topology[entry["child"]]["core_count"]
                ):
                    raise ValueError("native predecessor output physical owner differs")
                values.append(_decode(payload, entry["storage_dtype"], entry["shape"]))
            actual[name] = np.stack(values)
        references = {
            name: dict(ref, file=str(self._file(ref["file"]))) for name, ref in meta["final_references"].items()
        }
        checks = _compare(layer, meta["case"], actual, expected, meta["outputs"], references, meta["provenance"])
        if checks != meta["comparisons"] or any(not v["passed"] for v in checks.values()):
            raise ValueError("native predecessor numerical evidence differs")
        self.meta = dict(dsv41_layer=layer, predecessor_outputs=meta["provenance"], **metadata)
        self.case = meta["case"]
        self.layer, self.run_id = layer, meta["run_id"]
        self.digest, self.reads = hashlib.sha256(raw).hexdigest(), []
        self.outputs = meta["outputs"]
        # The source FP4 check above covers all eight combined owners together.
        self.checked_combined = actual["combined_k"] if layer == 20 else None
        if (
            hashlib.sha256(json.dumps(meta["target"]["files"], sort_keys=True).encode()).hexdigest()
            != meta["target"]["dirty_source_sha256"]
        ):
            raise ValueError("native predecessor source file ledger differs")

    def _file(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("native predecessor file escapes its run")
        return path

    def read(self, name, owner, dtype, shape):
        entries = self.outputs[name]["owners"]
        entries = entries if owner != 2**32 - 1 else entries[:1]
        entry = next(v for v in entries if v["owner"] == owner or owner == 2**32 - 1)
        raw = self._file(entry["file"]).read_bytes()
        if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("native predecessor actual output changed before read")
        if name == "combined_k" and self.checked_combined is not None:
            if self.checked_combined[owner].tobytes() != raw:
                raise ValueError("native predecessor combined K differs from its checked replica")
        reference = self.outputs[name]
        if sha(self._file(reference["reference"])) != reference["reference_sha256"]:
            raise ValueError("native predecessor reference changed before read")
        # Consumer dtype describes a raw byte view, including page tables and BF16 bits.
        value = np.frombuffer(raw, dtype).copy().reshape(shape)
        self.reads.append(
            dict(
                layer=self.layer,
                tensor=name,
                block=owner,
                owner=entry["owner"],
                address=entry["address"],
                bytes=entry["bytes"],
                path=str(self._file(entry["file"])),
                sha256=entry["sha256"],
                execution_sha256=self.digest,
                backend=BACKEND,
                run_id=self.run_id,
            )
        )
        return value

    def rows(self, name, cap):
        entries = self.outputs[name]["owners"]
        rows = np.stack([self.read(name, e["owner"], "<i4", (cap + 1,)) for e in entries])
        counts = rows[:, 0]
        if len(rows) != 8:
            raise ValueError("native selection needs eight original token roots")
        for row, count in zip(rows[:, 1:], counts, strict=True):
            if (
                not 0 <= count <= cap
                or np.any(row[:count] < 0)
                or len(np.unique(row[:count])) != count
                or np.any(row[count:] != -1)
            ):
                raise ValueError("native selection count, IDs or padding differ")
        return rows[:, 1:], counts


EXTERNAL = 2**32 - 1
NAMES = {
    0: "l0_swa",
    2: "l2_c2_full",
    3: "l3_c2_reuse",
    20: "l20_c1_full",
    24: "l24_c1_reindex",
    25: "l25_c1_reuse",
}


class Producer(NativeProducer):
    def __init__(self, base, layer):
        root = Path(base) / "layers" / NAMES[layer] / "run"
        for candidate in (root, root / NAMES[layer]):
            if (candidate / "native-layer.json").is_file():
                super().__init__(candidate, layer)
                return
        raise ValueError(f"native predecessor manifest is required: {root}")


def private_window_and_cache(inp, layer, cache_layer):
    from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.context import window  # noqa: PLC0415

    opts = inp.options
    opts["rotated_cache_by_layer"] = {str(layer): window(layer, opts["index_start"])}
    selected = os.environ.get("DSV41_RUN_ROOT")
    if not selected:
        raise ValueError("DSV41_RUN_ROOT must identify completed, verified predecessor runs")
    base = Path(selected).resolve(strict=True)
    cache = Producer(base, cache_layer)
    require_source(inp, cache)
    pool = cache.read("compressed_pool", EXTERNAL, "u1", (-1, 320))
    table = cache.read("compressed_pages", 0, "<u4", (-1,))
    if not np.array_equal(table, inp.attention["table"]):
        raise ValueError("predecessor and consumer compressed page mappings differ")
    incoming = dict(pool=pool, table=table)
    return base, cache, incoming


def bind_selection(inp, base, cache, incoming, id_layer):
    ids = cache if id_layer == cache.layer else Producer(base, id_layer)
    require_source(inp, ids)
    if ids is not cache:
        provenance = ids.meta.get("predecessor_outputs", [])
        if not any(v["tensor"] == "compressed_pool" and v["execution_sha256"] == cache.digest for v in provenance):
            raise ValueError("selection and cache belong to different L20 executions")
    positions, counts = ids.rows("selected_positions", 512)
    incoming["ids"] = [row[:n] for row, n in zip(positions, counts)]
    if ids is not cache:
        cache.reads.extend(ids.reads)
    incoming["provenance"] = cache.reads
    inp.incoming = incoming


def require_source(inp, producer):
    from .context import START_128K  # noqa: PLC0415

    suffix = "_128k" if inp.options["index_start"] == START_128K else ""
    if producer.case != NAMES[producer.layer] + suffix:
        raise ValueError("native predecessor requires the matching strict context and source case")
