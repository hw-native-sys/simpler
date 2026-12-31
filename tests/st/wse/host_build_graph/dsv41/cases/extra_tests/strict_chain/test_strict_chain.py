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
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.context import cpu_inputs, make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.context import reference as layer_reference
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import WO_KERNELS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    EXTERNAL,
    NAMES,
    NativeProducer,
    layer_output_owners,
)
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]

ROOTS = tuple(group[0] for group in LI_GROUPS)
CONTEXTS = ("short", "128k")


@pytest.fixture
def dsv41_predecessors(request, tmp_path, st_platform, st_device_ids, monkeypatch):
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import test_l2_c2_full as l2  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full import test_l20_c1_full as l20  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l24_c1_reindex import (  # noqa: PLC0415
        test_l24_c1_reindex as l24,
    )

    selected = os.environ.get("DSV41_RUN_ROOT")
    if selected:
        return Path(selected)
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    case = request.param
    chip_level = requested_chip_level(request)
    (device,) = st_device_ids
    options = dict(platform=st_platform, device_id=device, chip_level=chip_level)
    work = tmp_path / "predecessors"
    if case == "l3_c2_reuse":
        l2.run_case("l2_c2_full", work / "l2_c2_full", **options)
    else:
        l20.run_case("l20_c1_full", work / "l20_c1_full", **options)
        if case == "l25_c1_reuse":
            with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
                worker.init()
                binding, *_ = l24.run_with_worker(
                    worker, "l24_c1_reindex", work / "l24_c1_reindex", chip_level=chip_level
                )
                binding.batch.close()
    return root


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


def _check_sources(reads, layer):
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

    expected = {(source, name, owner) for (source, name), owners in required.items() for owner in owners}
    assert len(reads) == len(expected)
    assert {(item["layer"], item["tensor"], item["owner"]) for item in reads} == expected


def check_handoff(root, layer):
    manifest, _ = _read_manifest(root, layer)
    reads = manifest["provenance"]
    _check_sources(reads, layer)
    sources = {source: _read_manifest(root, source) for source in {item["layer"] for item in reads}}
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


def _run(root, layer, context, standalone, device, monkeypatch, chip_level):
    from simpler.worker import Worker  # noqa: PLC0415
    from simpler.wse import SramBinding  # noqa: PLC0415

    name = NAMES[layer]
    case = _case(layer, context, standalone)
    runner = importlib.import_module(f"tests.st.wse.host_build_graph.dsv41.cases.layers.{name}.test_{name}")
    work = root / name
    monkeypatch.setenv("DSV41_FIXTURES", str(root / "fixtures"))
    monkeypatch.setenv("DSV41_RUN_ROOT", str(root))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(root / "layers" / name / "run"))
    if standalone and context == "128k":
        check_context(make_inputs(layer, case))
    if layer <= 20:
        evidence = runner.run_case(case, work, platform="wsesim", device_id=device, chip_level=chip_level)
    else:
        with Worker(WorkerSpec(2, device_id=device), platform="wsesim", runtime="host_build_graph") as worker:
            worker.init()
            baseline = set(worker._fixed_allocations)
            binding, inputs, *_, evidence = runner.run_with_worker(
                worker, case, work, device_ids=(device,), chip_level=chip_level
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
                        repeat = runner.program.deploy(worker, inputs, built=binding.built, device_ids=(device,))
                        assert len(repeat.outputs["selection_fa"]) == 80
                        repeat.batch.close()
                        assert set(worker._fixed_allocations) == baseline
            else:
                binding.batch.close()
    verify_run(root, layer, context, standalone, evidence, chip_level)


def _dispatch_times(path):
    """Require matching start/end records for every dispatched execution context."""
    capture = json.loads(path.read_bytes())
    graph = json.loads(path.with_name("deps.json").read_bytes())
    wo = {int(t["task_id"]) for t in graph["tasks"] if set(t["kernel_ids"]).intersection(WO_KERNELS)}
    calendar = json.loads(path.with_name("calendar.json").read_bytes())
    jobs = [(j["task"], j["block"], core) for core, row in enumerate(calendar["cores"]) for j in row if j["task"] in wo]
    assert sorted((tid, block) for tid, block, _ in jobs) == sorted(
        (t["task_id"], block) for t in capture["tasks"] if t["task_id"] in wo for block in range(t["block_num"])
    )

    def identity(event):
        if event["task_id"] in wo:
            return event["task_id"], event["block_idx"], event["core_id"]
        return event["task_id"], event["block_idx"], event["pe_id"]

    begins, ends = {}, {}
    for event in capture["pe_records"]:
        if event["kind"] not in ("KERNEL_BEGIN", "KERNEL_END"):
            continue
        key = identity(event)
        records = begins if event["kind"] == "KERNEL_BEGIN" else ends
        assert key not in records, (path, key)
        records[key] = (event["core_id"], event["monotonic_ns"])
    expected = {
        (task["task_id"], block, pe)
        for task in capture["tasks"]
        if task["task_id"] not in wo
        for block in range(task["block_num"])
        for pe in range(4)
    }
    expected.update(jobs)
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
        (stage,) = required
        path = work / ("capture" if layer == 0 else "capture-layer") / "chip_swimlane_records.json"
        assert path.is_file(), "incomplete PE captures"
        first, last, calls = _dispatch_times(path)
        starts.append(first)
        stops.append(last)
        kernels += calls
        stages[stage] = path.name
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
def test_standalone(request, layer, context, st_device_ids, monkeypatch, tmp_path):
    root = Path(os.environ.get("DSV41_LAYER_WORK", tmp_path)) / "standalone" / context
    _run(root, layer, context, True, st_device_ids[0], monkeypatch, requested_chip_level(request))


@pytest.mark.parametrize("context", CONTEXTS)
@pytest.mark.parametrize("chain", [(2, 3), (20, 24, 25)], ids=["c2", "c1"])
def test_strict_chain(request, chain, context, st_device_ids, monkeypatch, tmp_path):
    root = Path(os.environ.get("DSV41_LAYER_WORK", tmp_path)) / "strict" / context
    for layer in chain:
        _run(root, layer, context, False, st_device_ids[0], monkeypatch, requested_chip_level(request))
    for layer in chain[1:]:
        _check_independent_reference(root, layer, context)


def test_reject_l20_selection_for_l25():
    # L20 owns the compressed pool and pages. L24 publishes the replacement selection.
    reads = [
        dict(layer=20, tensor="compressed_pool", owner=EXTERNAL),
        dict(layer=20, tensor="compressed_pages", owner=0),
        *(dict(layer=24, tensor="selected_positions", owner=root) for root in ROOTS),
    ]
    _check_sources(reads, 25)
    for read in reads[2:]:
        read["layer"] = 20
    with pytest.raises(AssertionError):
        _check_sources(reads, 25)


@pytest.mark.parametrize("dsv41_predecessors", ["l3_c2_reuse"], indirect=True)
def test_whole_layer(request, tmp_path, st_platform, st_device_ids, monkeypatch, dsv41_predecessors):
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse.inputs import (  # noqa: PLC0415
        make_inputs as make_l3_inputs,
    )
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse.test_l3_c2_reuse import (  # noqa: PLC0415
        _run as run_l3,
    )
    from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as l3  # noqa: PLC0415

    case = "l3_c2_reuse"
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = make_l3_inputs(case)
    run_l3(inputs, tmp_path, st_platform, st_device_ids, requested_chip_level(request))
    incoming = inputs.incoming
    reads = incoming["provenance"]
    with pytest.raises(ValueError, match="generation"):
        l3.predecessor(
            None, dict(incoming=dict(incoming, provenance=[*reads[:-1], dict(reads[-1], run_id="other")])), ()
        )
    pages = incoming["table"].copy()
    pages[0] ^= np.uint32(1)
    with pytest.raises(ValueError, match="payload"):
        l3.predecessor(None, dict(incoming=dict(incoming, table=pages)), ())

    original = Path(os.environ["DSV41_RUN_ROOT"]) / "layers/l2_c2_full/run"
    if not (original / "native-layer.json").is_file():
        original /= "l2_c2_full"
    manifest = json.loads((original / "native-layer.json").read_text())
    for fault in (
        "missing-native",
        "failed-precision",
        "empty-evidence",
        "missing-field",
        "missing-index-basis",
        "wrong-index-basis",
        "wrong-case",
        "wrong-layer",
        "wrong-root",
        "extra-observation",
    ):
        root = tmp_path / fault
        predecessor = root / "layers/l2_c2_full/run"
        shutil.copytree(original, predecessor, copy_function=os.link)
        path = predecessor / "native-layer.json"
        path.unlink()
        invalid = json.loads(json.dumps(manifest))
        if fault == "failed-precision":
            next(iter(invalid["comparisons"].values()))["passed"] = False
        elif fault == "empty-evidence":
            invalid["outputs"], invalid["comparisons"] = {}, {}
        elif fault == "missing-index-basis":
            del invalid["index_cache_basis"]
        elif fault == "wrong-index-basis":
            invalid["index_cache_basis"] = "different"
        elif fault == "missing-field":
            for field in ("slot1_result", "slot0_weight_0"):
                del invalid["outputs"][field], invalid["comparisons"][field]
        elif fault == "wrong-case":
            invalid["case"] = "with_engram"
        elif fault == "wrong-layer":
            invalid["layer"] = 14
            invalid["case"] = "with_engram"
        elif fault == "wrong-root":
            root_owner = invalid["outputs"]["selected_positions"]["owners"][0]
            root_owner["core"] = (root_owner["core"] + 1) % 144
        elif fault == "extra-observation":
            (predecessor / "actual/engram_y-0.bin").write_bytes(bytes(4096))
        if fault != "missing-native":
            path.write_text(json.dumps(invalid))
        with monkeypatch.context() as environment:
            environment.setenv("DSV41_RUN_ROOT", str(root))
            with pytest.raises(ValueError, match="native predecessor"):
                make_l3_inputs(case)


@pytest.mark.parametrize("dsv41_predecessors", ["l25_c1_reuse"], indirect=True)
def test_l25_c1_reuse(tmp_path, st_platform, st_device_ids, monkeypatch, dsv41_predecessors):
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import golden as l25_golden  # noqa: PLC0415
    from tests.st.wse.host_build_graph.dsv41.cases.layers.l25_c1_reuse import (  # noqa: PLC0415
        test_l25_c1_reuse as l25_case,
    )

    case, golden = "l25_c1_reuse", l25_golden
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = make_inputs(25, case)
    work = tmp_path / "build"
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = l25_case.deploy(
                worker,
                inputs,
                built=l25_case.build(build_dir=work),
                build_dir=work,
                config=config,
                reference_dir=tmp_path,
            )
        try:
            submit.assert_called_once()
            assert binding.completion.finalized and len(binding.runs) == 1
            references = binding.layer_contract["final_references"]
            expected = golden.load_device_reference(references["window"])
            specs = l25_case.fields(binding, expected)
            actual = collect(worker, binding, expected, specs=specs)
            owners = {name: spec["owners"] for name, spec in specs.items()}
            checks = l25_case.compare_outputs(case, actual, expected, owners, references)
            assert all(result["passed"] for result in checks.values()), {
                name: result for name, result in checks.items() if not result["passed"]
            }
        finally:
            binding.batch.close()

    root = Path(os.environ["DSV41_RUN_ROOT"]) / "layers"
    for layer, case in ((20, "l20_c1_full"), (24, "l24_c1_reindex")):
        actual = root / case / "run"
        if not (actual / "native-layer.json").is_file():
            actual /= case
        with TemporaryDirectory(dir=tmp_path) as scratch:
            _check_predecessor(actual, Path(scratch) / case, layer)


def _check_predecessor(source, root, layer):
    shutil.copytree(source, root)
    manifest = root / "native-layer.json"
    original = (source / "native-layer.json").read_text()
    faults = [
        "changed-reference",
        "missing-exact",
        "failed-final",
        "wrong-basis",
        "changed-address",
        "missing-output",
        "old-revision",
    ]
    if layer == 20:
        faults += [
            "missing-dequant",
            "wrong-hash",
            "overlapping-candidate",
            "candidate-padding",
            "missing-candidate",
            "changed-replica",
        ]
    else:
        faults.append("unrelated-execution")
    for fault in faults:
        data = json.loads(original)
        _inject_fault(data, fault, root)
        manifest.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="native predecessor"):
            NativeProducer(root, layer)
        if fault == "candidate-padding":
            output = data["outputs"]["cand_pool"]
            for name in (output["owners"][119]["file"], output["reference"]):
                shutil.copyfile(source / name, root / name)
        elif fault == "changed-reference":
            name = data["outputs"]["window"]["reference"]
            shutil.copyfile(source / name, root / name)


def _damage_candidate(data, fault, root):
    output = data["outputs"]["cand_pool"]
    if fault == "overlapping-candidate":
        other = data["outputs"]["candidate_blocks"]["owners"][0]
        output["layout"][0]["address"] = output["owners"][0]["address"] = other["address"] + 4
    elif fault == "missing-candidate":
        output["owners"].pop()
    else:
        entry = output["owners"][119]
        path = root / entry["file"]
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        entry["sha256"] = hashlib.sha256(payload).hexdigest()
        _damage_reference(root, output, (119, 0, -1), 1)


def _damage_reference(root, output, index, mask):
    ref = root / output["reference"]
    values = np.load(ref, allow_pickle=False)
    values[index] ^= mask
    np.save(ref, values, allow_pickle=False)
    output["reference_sha256"] = hashlib.sha256(ref.read_bytes()).hexdigest()


def _inject_fault(data, fault, root):
    checks = data["comparisons"]["selected_positions"]["checks"]
    if fault == "changed-reference":
        _damage_reference(root, data["outputs"]["window"], (slice(None), 0, 0), 8)
    elif fault == "missing-exact":
        del checks["exact"]
    elif fault == "failed-final":
        checks["layer_precision"]["passed"] = False
    elif fault == "missing-dequant":
        del data["comparisons"]["combined_k"]["checks"]["combined_k_dequant"]
    elif fault == "wrong-basis":
        data["index_cache_basis"] = "different"
    elif fault == "changed-address":
        data["outputs"]["selected_positions"]["owners"][0]["address"] += 4
    elif fault == "missing-output":
        del data["outputs"]["slot1_weight_0"], data["comparisons"]["slot1_weight_0"]
    elif fault == "old-revision":
        data["source_revision"] = "0" * 40
    elif fault == "unrelated-execution":
        data["provenance"][1]["execution_sha256"] = "0" * 64
    elif fault == "wrong-hash":
        data["outputs"]["combined_k"]["owners"][7]["sha256"] = "0" * 64
    elif fault.endswith("-candidate") or fault == "candidate-padding":
        _damage_candidate(data, fault, root)
    elif fault == "changed-replica":
        entry = data["outputs"]["combined_k"]["owners"][7]
        path = root / entry["file"]
        payload = bytearray(path.read_bytes())
        payload[544] ^= 8
        path.write_bytes(payload)
        entry["sha256"] = hashlib.sha256(payload).hexdigest()
