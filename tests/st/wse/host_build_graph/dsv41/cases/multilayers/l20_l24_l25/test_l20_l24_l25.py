# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the original whole-chain case on the caller's serialized WSE resource."""

import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, TaskArgs

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import resource_audit as measurement
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_chain
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    LI_GROUPS,
    expert_owners,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    audit_layer_arguments,
    collect,
    measure_owner,
    tail_fields,
    verify_c1_fetch,
    verify_candidate_pool,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    read,
    tensor_endpoint,
)
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.dispatch_counts import host_counts
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.inputs import candidate_pool
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.test_l20_c1_full import (
    fields as l20_fields,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l20_c1_full.test_l20_c1_full import (
    verify_scan,
)
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import golden
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import inputs as context_1k
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program
from tests.st.wse.host_build_graph.dsv41.operators.ffn.program import RESIDENT_COMBINE_BUDGET
from tests.st.wse.host_build_graph.scene_helpers import build_callable, requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def check_history(inputs, expected):
    for sample in inputs.values():
        assert sample.options["index_start"] == 1016
        assert sample.attention["pool"].shape == (1024, 320)
        split, combined, *_, keys, scales = sample.index["history"]
        assert (keys.shape, scales.shape) == ((1016, 64), (1016, 4))
        for pages in (sample.attention["table"], split, combined):
            np.testing.assert_array_equal(np.sort(pages), np.arange(8))
        slots = np.fromfile(Path(sample.options["cache_capture"]) / "slots.bin", "<u4")
        for token, row in enumerate(sample.attention["visible"]):
            np.testing.assert_array_equal(row, np.arange(889 + token, 1017 + token) % 256)
            np.testing.assert_array_equal(row[-(token + 1) :], slots[: token + 1])

    blocks = expected["l20_candidate_blocks"].view("<i4")[:, 0]
    assert np.all(blocks[:, 0] == 128)
    np.testing.assert_array_equal(blocks[:, 1:129], np.tile(np.arange(128), (8, 1)))
    assert np.all(blocks[:, 129:] == -1)
    selections = []
    for layer in (20, 24):
        rows = expected[f"l{layer}_selected_positions"].view("<i4")[:, 0]
        for token, row in enumerate(rows):
            assert row[0] == 512 and len(set(row[1:])) == 512
            assert np.all((row[1:] >= 0) & (row[1:] < 1017 + token))
        selections.append([set(row[1:]) for row in rows])
    assert selections[0] != selections[1]


@pytest.fixture
def wse_chain_work(tmp_path, monkeypatch):
    if "DSV41_FIXTURES" not in os.environ:
        monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    return Path(os.environ.get("DSV41_MULTI_WORK", tmp_path))


@pytest.fixture
def wse_chain_worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        yield worker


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
        shards = child.outputs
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
            if not results[name]["passed"]:
                mismatches = np.flatnonzero(value != reference)
                sample = mismatches[:8]
                results[name].update(
                    mismatches=int(mismatches.size),
                    flat_indices=sample.tolist(),
                    actual=value.flat[sample].tolist(),
                    expected=reference.flat[sample].tolist(),
                )
            continue
        owners = [
            measure_owner(observed, wanted, atol=atol, rtol=rtol, max_nrms=0.008)
            for observed, wanted in zip(value, reference, strict=True)
        ]
        results[name] = dict(
            passed=all(row["passed"] for row in owners), owners=owners, atol=atol, rtol=rtol, max_nrms=0.008
        )
    errors, elements = golden.compare_precision(precise, context_1k.make_inputs(case), expected)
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


class _CaptureCompiler(program.KernelCompiler):
    def compile_orchestration(self, runtime_name, source_path, *, extra_include_dirs, build_dir):
        root = Path(build_dir).resolve()
        trace = root / "combine.txt"
        trace.write_text("")
        wrapper = root / "capture_chain.cpp"
        capture = Path(__file__).with_name("capture_combine.h").resolve()
        wrapper.write_text(
            f"constexpr char CombineTrace[] = {json.dumps(str(trace))};\n"
            f'#include "{capture}"\n#include "{Path(source_path).resolve()}"\n'
        )
        return super().compile_orchestration(
            runtime_name, str(wrapper), extra_include_dirs=extra_include_dirs, build_dir=build_dir
        )


def _deploy_chain(worker, inputs, work, cleanup, **kwargs):
    """Measure only native deployment, before the independent audits and rejection controls."""
    captures = []

    with (
        measurement.collect(work, edge=True) as events,
        patch.object(program, "KernelCompiler", _CaptureCompiler),
        patch.object(worker, "copy_from", side_effect=AssertionError("resident deployment read back Device data")),
    ):
        measured_submit = worker._submit_locked

        def observe(handle, args, config, **options):
            captures.append((config.output_prefix, args))
            return measured_submit(handle, args, config, **options)

        with patch.object(worker, "_submit_locked", side_effect=observe):
            start = perf_counter_ns()
            binding = program.deploy(worker, inputs, **kwargs)
            cleanup.callback(binding.close)
            audit_layer_arguments(binding, binding.args, writes_pool=True)
            deploy_ns = perf_counter_ns() - start
    assert not events.failed, events.failed
    assert [event["op"] for event in events.attempts] == ["submit", "wait"]
    assert all(row["end_ns"] <= events.attempts[0]["start_ns"] for row in events if row["op"] == "h2d")
    submit_event, wait_event = events.attempts
    assert submit_event["worker"] == id(worker)
    assert submit_event["start_ns"] <= submit_event["end_ns"] <= wait_event["start_ns"]
    assert submit_event["handle"] == wait_event["handle"] == id(binding.completion) and wait_event["finalized"]
    assert binding.completion.finalized and binding.runs == (binding.completion,)
    assert len(captures) == 1
    prefix, args = captures[0]
    assert prefix == binding.capture_prefix
    binding.actual_prefix = prefix
    assert set(binding.layers) == {20, 24, 25}
    capture = Path(prefix)
    graph = json.loads((capture / "deps.json").read_text())
    calendar = json.loads((capture / "calendar.json").read_text())
    assert len(calendar["cores"]) == 120
    assert 120 <= sum(bool(steps) for steps in calendar["cores"]) <= 120
    assert sum(stage["kernel_ids"][0] == 138 for stage in graph["tasks"]) == 2
    assert sum(stage["kernel_ids"][0] == 134 for stage in graph["tasks"]) == 3
    assert sum(stage["kernel_ids"][0] == 136 for stage in graph["tasks"]) == 3
    for number, layer in binding.layers.items():
        assert tuple(layer.runs) == binding.runs
        assert layer.completion is binding.completion
        if number != 20:
            assert layer.resident_inputs["completion"] is binding.completion
        layer.actual_roots = (args,)
        audit_layer_arguments(layer, args, writes_pool=True)
    counts = host_counts(work / "measurement.json")
    assert counts["host_submissions"] == 1
    assert counts["grouped"] == counts["singles"] == 0 and counts["h2d_calls"] > 0
    submission = dict(
        owner_instance_id=submit_event.get("owner_instance_id"),
        run_id=submit_event.get("run_id"),
    )
    launch = dict(
        deploy_ns=deploy_ns,
        events=events.attempts,
        counts=counts,
        submit_to_completion_ns=wait_event["end_ns"] - submit_event["start_ns"],
    )
    launch.update(check_chain(binding, submission))
    return binding, launch


@contextmanager
def run_with_worker(
    worker,
    case,
    work,
    *,
    chip_level=0,
    stage_placements=None,
    built=None,
    config=None,
    device_ids=None,
):
    """Keep the chain live for controls and report Golden failures after cleanup."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = context_1k.make_inputs(case)
    expected, remote = context_1k.evaluate_chain(inputs)
    expected["l20_cand_pool"] = candidate_pool(expected["l20_candidate_blocks"])
    inputs = {layer: replace(sample, remote_expert_outputs=remote[layer]) for layer, sample in inputs.items()}
    built = program.build(build_dir=work / "build") if built is None else built
    if config is None:
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
    if not config.output_prefix:
        config.output_prefix = str(work / "capture")
    config.enable_dep_gen = True
    with ExitStack() as cleanup:
        binding, launch = _deploy_chain(
            worker,
            inputs,
            work,
            cleanup,
            built=built,
            stage_placements=stage_placements,
            build_dir=work / "build",
            config=config,
            device_ids=device_ids,
        )
        checks = _audit(worker, case, work, binding, launch, inputs, expected)
        yield binding, inputs, expected
    failed = {name: result for name, result in checks.items() if not result["passed"]}
    if failed:
        raise AssertionError(json.dumps(failed, indent=2))


def _audit(worker, case, work, binding, launch, inputs, expected):
    check_combine_columns(binding, work / "build" / "combine.txt")
    specs = fields(binding, expected)
    actual = collect(worker, binding, expected, specs=specs)
    checks = check(case, actual, expected)
    functional = {}
    for layer, child in binding.layers.items():
        stage = {}
        if layer in (20, 24):
            stage["indexer"] = verify_indexer(child)
        if layer == 20:
            stage["candidate_replicas"] = verify_candidate_pool(child)
            stage["retrieve"] = verify_scan(child)
        if layer == 24:
            stage["rescan_roles"] = len(child.stages["index"]["scan_w"])
        if stage:
            functional[str(layer)] = stage
        verify_c1_fetch(
            child,
            layer,
            actual["l20_selected_positions" if layer == 20 else "l24_selected_positions"],
            actual["l20_compressed_pool"][0],
            inputs[20].attention["table"],
        )
    program.verify_history(binding)
    evidence = dict(
        case=case,
        source_outputs=sorted(actual),
        checks=checks,
        functional=functional,
        runs=len(binding.runs),
        launch=launch,
        peak_bytes=binding.model.peak_bytes,
        next_global_offset=binding.next_global_offset,
    )
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return checks


def _check_controls(chain, inputs, platform):
    # Every layer shares the same successful completion. An empty chip callable supplies an unrelated one.
    empty = build_callable(
        platform,
        Path(__file__).resolve().parents[4] / "direct_launch/kernels",
        "empty_orch.cpp",
        [],
        [],
    )
    handle = chain.worker.register(empty)
    try:
        foreign = chain.worker.submit(handle, TaskArgs())
        foreign.wait(timeout=1200)
    finally:
        chain.worker.unregister(handle)
    assert foreign.finalized and foreign is not chain.completion
    for n in (24, 25):
        with (
            patch.dict(chain.layers[n].resident_inputs, completion=foreign),
            pytest.raises(ValueError, match="completion"),
        ):
            program.verify_history(chain)
    for n in (24, 25):
        with patch.dict(chain.layers[n].resident_inputs, pool=object()), pytest.raises(ValueError, match="history"):
            program.verify_history(chain)
    options = dict(inputs[20].options)
    del options["index_history_basis"]
    with pytest.raises(ValueError, match="index K history"):
        program.full.prepare(chain.worker, dict(vars(inputs[20]), options=options), built=chain.built)
    changed = dict(inputs[24].options, li_hadamard_transpose=np.zeros((128, 128), "<u2"))
    incoming = dict(index_cache_basis=program.index.index_cache_basis(inputs[20].options))
    with pytest.raises(ValueError, match="index K history"):
        program.reindex.prepare(
            chain.worker, dict(vars(inputs[24]), options=changed, incoming=incoming), built=chain.built
        )
    zeros = np.zeros((1, 1), dtype=np.float32)
    for atol, rtol in ((0.002, 0.016), (1e-5, 1e-4)):
        assert measure_owner(zeros, zeros, atol=atol, rtol=rtol, max_nrms=0.008)["passed"]
        for difference in (1e-16, np.inf, np.nan):
            changed = np.full_like(zeros, difference)
            assert not measure_owner(changed, zeros, atol=atol, rtol=rtol, max_nrms=0.008)["passed"]


def test_l20_l24_l25(request, wse_chain_worker, st_device_ids, wse_chain_work, st_platform):
    built = program.build(build_dir=wse_chain_work / "l20_l24_l25/build")
    with run_with_worker(
        wse_chain_worker,
        "l20_l24_l25",
        wse_chain_work / "l20_l24_l25",
        built=built,
        chip_level=requested_chip_level(request),
        device_ids=st_device_ids,
    ) as (chain, inputs, expected):
        check_history(inputs, expected)
        _check_controls(chain, inputs, st_platform)
        # A same-shape earlier selection is still a different generation.
        wrong = chain.layers[20].outputs["selection_fa"]
        with (
            patch.dict(chain.layers[25].resident_inputs, selection_fa=wrong),
            pytest.raises(ValueError, match="L24 selection"),
        ):
            program.verify_history(chain)
        with (
            patch.dict(chain.layers[24].resident_inputs, completion=object()),
            pytest.raises(ValueError, match="completion"),
        ):
            program.verify_history(chain)
        with patch.dict(chain.layers[24].resident_inputs, cand_pool=()), pytest.raises(ValueError, match="candidate"):
            program.verify_history(chain)
        with (
            patch.dict(chain.layers[20].outputs, x=chain.layers[24].outputs["x"]),
            pytest.raises(ValueError, match="original Combine"),
        ):
            program.verify_history(chain)
        program.verify_history(chain)
    assert not wse_chain_worker._fixed_allocations
    malformed = replace(inputs[25], remote_expert_outputs=inputs[25].remote_expert_outputs[:, :2])
    with (
        patch.object(wse_chain_worker, "_submit_locked", side_effect=AssertionError("partial chain reached launch")),
        pytest.raises(ValueError, match="EP returns"),
    ):
        program.deploy(wse_chain_worker, {**inputs, 25: malformed}, built=built, build_dir=wse_chain_work / "rejected")
    assert not wse_chain_worker._fixed_allocations
    with pytest.raises(ValueError, match="closed"):
        program.verify_history(chain)


def test_remapped_multilayer_outputs(request, wse_chain_worker, st_device_ids, wse_chain_work):
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    remapped = (119, *cores[1:-1], cores[0])
    placements = {
        layer: {
            "wo_projection": tuple(remapped[(7 * owner + layer) % CORES] for owner in range(CORES)),
            # Combine receivers and Gate selection live on the identity HC X sources.
            # Only the Gate experts and FFN owners move under this remap.
            "hc_ffn": cores,
            "gate": remapped,
            "ffn": tuple(cores[(layer - owner) % CORES] for owner in range(CORES)),
        }
        for layer in (20, 24, 25)
    }
    with run_with_worker(
        wse_chain_worker,
        "l20_l24_l25",
        wse_chain_work / "remapped",
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        stage_placements=placements,
    ) as (chain, _, _):
        program.verify_history(chain)
        assert chain.args.tensor_count() == 2471
        for layer, layouts in placements.items():
            assert chain.layers[layer].stages["placements"] == layouts
            for stage in ("gate", "ffn"):
                assert chain.layers[layer].stages[stage]["owners"] == expert_owners(placement=layouts[stage])
    assert not wse_chain_worker._fixed_allocations


def check_combine_row(ep, root, row, core, device, size):
    """Verify the resident row against the address actually passed to the Entry."""
    assert (ep.device_id, ep.child, ep.core) == (device, 0, core), "wrong physical source"
    assert ep.nbytes == size, "wrong extent"
    assert ep.address.base == root + row * size, "wrong shard or offset"


def check_combine_reservation(core, layers, budgets, extent):
    """K136 notification storage precedes every per-layer workspace on a receiver."""
    stages = [(stage, size) for _, stage, owner, weight, size in budgets if owner == core and not weight]
    assert stages[:layers] == [("combine", RESIDENT_COMBINE_BUDGET)] * layers
    cursor = 0
    for _, size in stages:
        assert size > 0
        cursor = (cursor + 127) // 128 * 128 + size
    assert cursor == extent, "workspace fields end at a different byte"


def check_shared_half(worker, frame, x, record, expected):
    """Read slot 1 of the K136 receiver that publishes this layer's X in slot 2."""
    core, scratch, scratch_size, landing, length, output, output_size = record
    assert core == frame.core == x.core, "wrong K136 receiver"
    assert (output, output_size) == (x.address.base, x.nbytes), "wrong K136 layer"
    assert scratch_size == 32768 and length == 1024, "wrong K136 extent"
    assert landing + length <= scratch or scratch + scratch_size <= landing, "K136 overlap"
    for start, size in ((scratch, scratch_size), (landing, length)):
        offset = start - frame.address.base
        assert offset % 128 == 0 and 0 <= offset <= frame.nbytes - size, "invalid K136 range"
    target = frame.slice(landing - frame.address.base, length)
    np.testing.assert_array_equal(read(worker, target, "u1", (8, 128)), expected)


def _check_shared_delivery(model, layers, dense, reservations, trace):
    records = [tuple(map(int, line.split())) for line in trace.read_text().splitlines()]
    assert len(records) == 80 * len(layers)
    size = RESIDENT_COMBINE_BUDGET
    for row, layer in enumerate(layers):
        experts = expert_owners(placement=model.placements.get(layer, {}).get("ffn"))
        for rank, core in enumerate(experts[80:]):
            source = model.rows[layer, "FFN.packed.shared", core]
            packed = read(model.worker, source, "u1", (8, 2, 128))
            for half in range(2):
                index = 2 * rank + half
                receiver = dense[index]
                frame = reservations[receiver].slice(row * size, size)
                x = model.rows[layer, "Combine.x", receiver]
                check_shared_half(model.worker, frame, x, records[80 * row + index], packed[:, half])


def check_combine_columns(binding, trace):
    """Check public operands and the actual shared expert deliveries after the terminal wait."""
    from simpler.task_interface import DataType, TensorArgType  # noqa: PLC0415

    model = binding.model
    layers = tuple(model.projections)
    dense = tuple(30 * (r % 4) + r // 4 for r in range(80))
    sizes = {
        "FFN.packed.routed": 3072,
        "FFN.packed.shared": 2048,
        "Gate.selection": 48,
        "Gate.selected": 384,
        "Combine.remote": 3072,
        "Combine.x": 4096,
        "Combine.pre_mix": 128,
    }
    expected = set()
    for n in layers:
        stages = model.placements.get(n, {})
        experts = expert_owners(placement=stages.get("ffn"))
        gates = expert_owners(placement=stages.get("gate"))
        hc = stages.get("hc_ffn")
        owners = dense if hc is None else tuple(hc[30 * (i % 4) + i // 4] for i in range(80))
        spare = iter(c for c in gates if c not in owners)
        scores = tuple(c if c in gates else next(spare) for c in owners)
        roles = {
            "FFN.packed.routed": experts[:80],
            "FFN.packed.shared": experts[80:],
            "Gate.selection": scores[:8],
            "Gate.selected": gates[:90:30],
        }
        for name in sizes:
            expected.update((n, name, c) for c in roles.get(name, dense))
    reservations = {}
    private = ("WO.", "HCFFN.", "QKV.", "Window.shard", "Combine.landing")
    assert not any(col.name.startswith(private) for col in model.columns)
    assert model.args.tensor_count() == 1 + len(model.columns)
    if not model.remapped and not model.transform:
        assert model.args.tensor_count() == 2383
    for index, col in enumerate(model.columns, 1):
        if col.name == "layer_workspace" and col.core in dense:
            assert model.args.tag(index) == TensorArgType.INOUT
            memory = model.worker.device_memory()
            ep = tensor_endpoint(model.args.tensor(index), memory, child=0, core=col.core, device_id=model.device)
            check_combine_reservation(col.core, len(layers), model.budgets, ep.nbytes)
            offset = ep.address.base - memory.get_base_addr(coreid=col.core).base
            assert offset % 128 == 0 and offset + len(layers) * RESIDENT_COMBINE_BUDGET <= 1 << 32
            reservations[col.core] = ep
        if col.name not in sizes:
            continue
        tensor = model.args.tensor(index)
        start, extent = native_span(tensor)
        tag = TensorArgType.INPUT if col.name == "Combine.remote" else TensorArgType.OUTPUT_EXISTING
        assert model.args.tag(index) == tag and DataType(tensor.dtype) == DataType.UINT8
        size = sizes[col.name]
        assert col.stride == size and extent == size * len(col.layers), "wrong Combine column extent"
        assert tensor.buffer.identity == col.tensor.buffer.identity
        for row, n in enumerate(col.layers):
            key = (n, col.name, col.core)
            assert key in expected, f"unexpected Combine source {key}"
            expected.remove(key)
            check_combine_row(model.rows[key], start, row, col.core, model.device, size)
    assert not expected and set(reservations) == set(dense), "incomplete Combine columns"
    _check_shared_delivery(model, layers, dense, reservations, trace)
