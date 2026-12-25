# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent and file-backed acceptance at the end of an eight-query batch."""

import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import layer_output_owners
from tests.st.wse.host_build_graph.dsv41.cases.layers.context import make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.context import reference as layer_reference
from tests.st.wse.host_build_graph.dsv41.cases.layers.context_selection import cpu_inputs
from tests.st.wse.host_build_graph.dsv41.cases.layers.predecessors import EXTERNAL, NAMES
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]

ROOTS = tuple(group[0] for group in LI_GROUPS)
CONTEXTS = ("short", "128k")


def _case(layer, context, standalone):
    assert context in CONTEXTS and (standalone or layer != 0)
    suffix = "_standalone" if standalone and layer in (3, 24, 25) else ""
    return NAMES[layer] + suffix + ("_128k" if context == "128k" else "")


def _read_manifest(root, layer):
    path = root / "layers" / NAMES[layer] / "run" / "native-layer.json"
    raw = path.read_bytes()
    manifest = json.loads(raw)
    assert manifest["status"] == "PASS" and manifest["layer"] == layer
    assert manifest["case"] == _case(layer, root.name, root.parent.name == "standalone")
    return manifest, hashlib.sha256(raw).hexdigest()


def _check_payload(item, payload):
    assert len(payload) == item["bytes"]
    assert hashlib.sha256(payload).hexdigest() == item["sha256"], "predecessor payload changed"


def check_handoff(root, layer):
    """Require exactly the producer files needed by this consumer."""
    full = 2 if layer == 3 else 20
    required = {
        (full, "compressed_pool"): (EXTERNAL,),
        (full, "compressed_pages"): (0,),
    }
    if layer == 24:
        required.update(
            {
                (20, "candidate_blocks"): ROOTS,
                (20, "split_k"): (0,),
                (20, "split_s"): (0,),
                (20, "combined_k"): tuple(range(8)),
                (20, "combined_pages"): (0,),
            }
        )
    else:
        required[2 if layer == 3 else 24, "selected_positions"] = ROOTS

    manifest, _ = _read_manifest(root, layer)
    reads = manifest["provenance"]
    expected = {(source, name, owner) for (source, name), owners in required.items() for owner in owners}
    assert len(reads) == len(expected)
    assert {(item["layer"], item["tensor"], item["owner"]) for item in reads} == expected
    sources = {source: _read_manifest(root, source) for source in {key[0] for key in required}}
    for item in reads:
        source, name, owner = item["layer"], item["tensor"], item["owner"]
        producer, digest = sources[source]
        assert item["execution_sha256"] == digest and item["run_id"] == producer["run_id"]
        entries = producer["outputs"][name]["owners"]
        entry = next(e for e in entries if e["owner"] == owner)
        path = (root / "layers" / NAMES[source] / "run" / "actual" / f"{name}-{owner}.bin").resolve()
        assert item["path"] == str(path) and item["address"] == entry["address"]
        assert item["bytes"] == entry["bytes"] == path.stat().st_size
        assert item["sha256"] == entry["sha256"]
        _check_payload(item, path.read_bytes())
    return reads


def _check_independent_reference(root, layer, context):
    """Corrupt private copies of native handoffs and replay the CPU reference."""
    name = NAMES[layer]
    golden = importlib.import_module(f"tests.st.wse.host_build_graph.dsv41.cases.layers.{name}.golden")
    sample = make_inputs(layer, _case(layer, context, False))
    incoming = sample.incoming
    pool = incoming["pool"]
    record = next(item for item in incoming["provenance"] if item["tensor"] == "compressed_pool")
    _check_payload(record, memoryview(pool).cast("B"))
    pool.fill(0)
    with pytest.raises(AssertionError, match="predecessor payload changed"):
        _check_payload(record, memoryview(pool).cast("B"))
    if layer == 24:
        incoming["candidates"].fill(0)
        for replica in incoming["combined"]:
            replica.fill(0)
    else:
        for ids in incoming["ids"]:
            ids.fill(0)
    if layer == 25:
        sample = cpu_inputs(sample)
        prefix, experts, dispatch = golden.evaluate_device(sample)
        expected = golden.device_reference(sample, prefix, experts, dispatch)
    else:
        expected = layer_reference(sample)
    manifest, _ = _read_manifest(root, layer)
    assert manifest["outputs"].keys() == expected.keys()
    for field, value in expected.items():
        path = root / "layers" / name / "run" / manifest["outputs"][field]["reference"]
        reference = np.load(path, allow_pickle=False)
        assert (value.dtype, value.shape) == (reference.dtype, reference.shape), field
        assert value.tobytes() == reference.tobytes(), field


def check_context(inputs):
    opts = inputs.options
    layer = opts["layer"]
    rows = inputs.sliding[0] if layer == 0 else inputs.attention["visible"]
    lengths = np.arange(131065, 131073)
    np.testing.assert_array_equal(rows, (lengths[:, None] - 128 + np.arange(128)) % 256)
    if layer == 0:
        return
    ratio = 2 if layer in (2, 3) else 1
    assert opts["index_start"] == 131064 and opts["index_ratio"] == ratio
    assert inputs.attention["pool"].shape == (131072 // ratio, 320)
    np.testing.assert_array_equal(np.sort(inputs.attention["table"]), np.arange(1024 // ratio))
    if layer in (2, 20):
        assert len(inputs.index["history"][-2]) == 131064 // ratio
        return
    assert inputs.incoming["cpu_fixture"] and not inputs.incoming.get("provenance")
    if layer == 24:
        assert np.all(inputs.incoming["lengths"] == 2048)
        assert inputs.incoming["combined"][0].shape == (16384, 544)
        np.testing.assert_array_equal(np.sort(inputs.incoming["combined_pages"]), np.arange(1024))
        indices, cap, limits = inputs.incoming["candidates"], 2048, (lengths + 7) // 8
    else:
        indices, cap, limits = inputs.incoming["ids"], 512, lengths // ratio
    for row, limit in zip(indices, limits, strict=True):
        assert len(row) == len(np.unique(row)) == cap and np.all((0 <= row) & (row < limit))


def _run(root, layer, context, standalone, devices, monkeypatch, chip_level):
    from simpler import WorkerSpec  # noqa: PLC0415
    from simpler.worker import Worker  # noqa: PLC0415
    from simpler.wse import SramBinding  # noqa: PLC0415

    name = NAMES[layer]
    case = _case(layer, context, standalone)
    runner = importlib.import_module(f"tests.st.wse.host_build_graph.dsv41.cases.layers.{name}.runner")
    work = root / name
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(root / "layers" / name / "run"))
    if standalone and context == "128k":
        check_context(make_inputs(layer, case))
    if layer < 20:
        evidence = runner.run_case(case, work, device_ids=devices, chip_level=chip_level)
    else:
        with Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
            platform="wsesim",
            runtime="host_build_graph",
        ) as worker:
            worker.init()
            baseline = set(worker._fixed_allocations)
            binding, inputs, *_, evidence = runner.run_with_worker(
                worker, case, work, device_ids=devices, chip_level=chip_level
            )
            if standalone and layer == 24:
                headers = {ep.address.identity for ep in binding.outputs["selection_fa"].values()}
                assert len(headers) == 80 and headers <= worker._fixed_allocations.keys()
                with SramBinding(worker) as replacement:
                    assert headers.isdisjoint(worker._fixed_allocations)
                replacement.close()
                assert set(worker._fixed_allocations) == baseline
                if context == "short":
                    for _ in range(2):
                        repeat = runner.program.deploy(
                            worker, inputs, built=binding.built, build_dir=binding.build_dir, device_ids=devices
                        )
                        assert len(repeat.outputs["selection_fa"]) == 80
                        repeat.batch.close()
                        assert set(worker._fixed_allocations) == baseline
    verify_run(root, layer, context, standalone, evidence, chip_level)


def _dispatch_times(path):
    """Require matching start/end records for every PE in the dispatched blocks."""
    capture = json.loads(path.read_bytes())
    begins, ends = {}, {}
    for event in capture["pe_records"]:
        if event["kind"] not in ("KERNEL_BEGIN", "KERNEL_END"):
            continue
        key = (event["task_id"], event["block_idx"], event["pe_id"])
        records = begins if event["kind"] == "KERNEL_BEGIN" else ends
        assert key not in records, (path, key)
        records[key] = (event["core_id"], event["monotonic_ns"])
    expected = {
        (task["task_id"], block, pe)
        for task in capture["tasks"]
        for block in range(task["block_num"])
        for pe in range(4)
    }
    assert expected and begins.keys() == ends.keys() == expected, path
    for key, (core, stamp) in begins.items():
        assert ends[key][0] == core and ends[key][1] >= stamp, (path, key)
    return min(t for _, t in begins.values()), max(t for _, t in ends.values()), len(expected)


def record_execution(work, layer, chip_level, handoffs):
    """Summarize native PE timing and verified file transfers separately."""
    starts, stops = [], []
    kernels = 0
    stages = {}
    required = {"capture" if layer == 0 else "layer"}
    if chip_level:
        dispatches = {p.parent for p in work.glob("capture*/rank*/d*/dispatch_identity.json")}
        captures = list(work.glob("capture*/rank*/d*/chip_swimlane_records.json"))
        assert dispatches and dispatches == {p.parent for p in captures}, "incomplete PE captures"
        for path in captures:
            stage = path.parents[2].name.removeprefix("capture-")
            stages.setdefault(stage, set()).add(path.parents[1].name)
            first, last, calls = _dispatch_times(path)
            starts.append(first)
            stops.append(last)
            kernels += calls
        assert stages.keys() == required
        assert all(ranks == {"rank0", "rank1", "rank2", "rank3"} for ranks in stages.values())
    timing = dict(
        runs=len(required),
        chip_swimlane_level=chip_level,
        stages=sorted(stages),
        chip_dispatches=len(starts),
        pe_kernel_calls=kernels,
        kernel_span_seconds=(max(stops) - min(starts)) / 1e9 if starts else None,
    )
    (work / "execution.json").write_text(json.dumps(timing, indent=2) + "\n")
    transfers = {}
    for entry in handoffs:
        name = f"L{entry['layer']}.{entry['tensor']}"
        transfers[name] = transfers.get(name, 0) + entry["bytes"]
    traffic = dict(scope="verified predecessor files only", handoff_bytes=transfers)
    (work / "memory-summary.json").write_text(json.dumps(traffic, indent=2) + "\n")
    return kernels


def _check_evidence(root, layer, context, standalone, evidence, chip_level):
    case = _case(layer, context, standalone)
    assert (root.parent.name, root.name) == ("standalone" if standalone else "strict", context)
    assert evidence["case"] == case and evidence["layer"] == layer
    assert evidence["chip_swimlane_level"] == chip_level and 0 <= chip_level <= 4
    assert evidence["runs"] == 1
    outputs = layer_output_owners(layer, case)
    names = evidence["source_outputs" if layer >= 20 else "output_names"]
    assert names == sorted(outputs) and evidence["checks"].keys() == outputs.keys()
    for name, check in evidence["checks"].items():
        assert check["passed"] is True
        if layer in (20, 24):
            details = check["checks"]
            assert ("exact" if name == "cand_pool" else "layer_precision") in details
            assert all(item["passed"] is True and item["elements"] > 0 for item in details.values())
        else:
            assert check["elements"] > 0
    stored = json.loads((root / NAMES[layer] / "evidence.json").read_bytes())
    assert stored == json.loads(json.dumps(evidence))

    functional = {
        0: ("attention_sources", "gate_ffn_devices"),
        2: ("indexer", "retrieval"),
        20: ("indexer", "retrieve", "candidate_replicas"),
        24: ("indexer",),
    }
    for name in functional.get(layer, ()):
        assert evidence["functional"][name], name
    if layer >= 20:
        assert evidence["verified_fetches"] == 80
    if layer != 0:
        manifest, _ = _read_manifest(root, layer)
        assert manifest["run_id"] and manifest["run_id"] == evidence["native_run_id"]
        assert manifest["topology"] == evidence["topology"]
        assert manifest["comparisons"] == evidence["checks"]
        assert manifest["outputs"].keys() == outputs.keys()
        for name, owners in outputs.items():
            assert [e["owner"] for e in manifest["outputs"][name]["owners"]] == owners
        assert bool(manifest["provenance"]) == (not standalone and layer in (3, 24, 25))


def verify_run(root, layer, context, standalone, evidence, chip_level):
    """Publish the native runner verdict only after the handoff checks."""
    work = root / NAMES[layer]
    (work / "verification.json").unlink(missing_ok=True)
    _check_evidence(root, layer, context, standalone, evidence, chip_level)
    sync_status = "NOT_APPLICABLE"
    if layer in (2, 20, 24, 25):
        assert evidence["sync_checked"] is (os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1")
        sync_status = "PASS" if evidence["sync_checked"] else "NOT_RUN"
    handoffs = check_handoff(root, layer) if not standalone and layer in (3, 24, 25) else []
    if layer in (2, 20, 24) and context == "128k":
        manifest, _ = _read_manifest(root, layer)
        outputs = {"selected_positions": 512}
        if layer == 20:
            outputs["candidate_blocks"] = 2048
        for name, cap in outputs.items():
            entries = manifest["outputs"][name]["owners"]
            assert tuple(entry["owner"] for entry in entries) == ROOTS
            for token, entry in enumerate(entries):
                path = root / "layers" / NAMES[layer] / "run" / entry["file"]
                row = np.fromfile(path, "<i4")
                visible = (131065 + token) // (2 if layer == 2 else 1)
                limit = (visible + 7) // 8 if name == "candidate_blocks" else visible
                assert len(row) == cap + 1 and row[0] == cap and len(np.unique(row[1:])) == cap
                assert np.all((0 <= row[1:]) & (row[1:] < limit))

    calls = record_execution(work, layer, chip_level, handoffs)
    protocol = {
        "output_contract": "PASS",
        "pe_records": "PASS" if calls else "NOT_RUN",
        "task_sync": sync_status,
        "handoff": "PASS" if handoffs else "NOT_APPLICABLE",
    }
    # Sync tracing is optional. A no-capture smoke run cannot certify the PE protocol.
    required = {"output_contract", "pe_records"}
    if not standalone and layer in (3, 24, 25):
        required.add("handoff")
    if sync_status == "PASS":
        required.add("task_sync")
    protocol_status = "PASS" if all(protocol[key] == "PASS" for key in required) else "NOT_RUN"
    verdict = dict(
        case=evidence["case"],
        mode="standalone" if standalone else "strict",
        context=context,
        status="PASS" if protocol_status == "PASS" else "INCOMPLETE",
        execution_status="PASS",
        protocol_status=protocol_status,
        protocol_checks=protocol,
        application_status="PASS",
        runs=evidence["runs"],
        chip_swimlane_level=chip_level,
        verified_handoffs=len(handoffs),
        checks=evidence["checks"],
    )
    (work / "verification.json").write_text(json.dumps(verdict, indent=2) + "\n")


@pytest.mark.parametrize("context", CONTEXTS)
@pytest.mark.parametrize("layer", NAMES, ids=NAMES.values())
def test_standalone(request, layer, context, st_device_ids, monkeypatch):
    root = Path(os.environ["DSV41_LAYER_WORK"]) / "standalone" / context
    _run(root, layer, context, True, st_device_ids, monkeypatch, requested_chip_level(request))


@pytest.mark.parametrize("context", CONTEXTS)
@pytest.mark.parametrize("chain", [(2, 3), (20, 24, 25)], ids=["c2", "c1"])
def test_strict_chain(request, chain, context, st_device_ids, monkeypatch):
    root = Path(os.environ["DSV41_LAYER_WORK"]) / "strict" / context
    for layer in chain:
        _run(root, layer, context, False, st_device_ids, monkeypatch, requested_chip_level(request))
    for layer in chain[1:]:
        _check_independent_reference(root, layer, context)
