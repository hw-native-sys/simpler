# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Complete original layer cases and actual output export for successors."""

import json
import os
import uuid
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import (
    audit_layer_arguments,
    collect,
    tail_fields,
    verify_indexer,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect as measure_host
from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_layer
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    LI_GROUPS,
)
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import (
    Endpoint,
)
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, FA_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as successor

from ...common.native_validation import read, verify_full_scan
from .. import context
from ..l3_c2_reuse import golden as successor_golden
from . import golden


def fields(binding, expected):
    """List every original terminal owner, preserving its golden owner order."""
    specs = tail_fields(binding, expected)
    for name in set(expected) - set(specs):
        dtype = expected[name].dtype.str
        if name == "selected_positions":
            owners = [group[0] for group in LI_GROUPS]
            endpoints = tuple(binding.outputs[name][r] for r in owners)
        elif name == "c2_state":
            owners = list(range(8))
            endpoints = tuple(binding.outputs[name]["endpoints"][r] for r in owners)
        elif name in ("split_k", "split_s", "combined_k"):
            owners = list(range(8))
            endpoints = tuple(binding.outputs["index_cache"][name]["endpoints"][r] for r in owners)
        elif name in ("compressed_pages", "combined_pages"):
            cache = (
                binding.outputs["main_cache"]["pages"]
                if name == "compressed_pages"
                else (binding.outputs["index_cache"]["combined_pages"])
            )
            owners, endpoints = [0], (cache["endpoints"][0],)
        elif name == "compressed_pool":
            pool = binding.outputs["main_cache"]["pool"]
            owners = [2**32 - 1]
            endpoints = (Endpoint(pool["addresses"][0], pool["nbytes"], 0, 0, binding.device_ids[0]),)
        else:
            raise ValueError(f"unmapped source terminal output: {name}")
        specs[name] = dict(owners=owners, endpoints=endpoints, storage_dtype=dtype)
    return specs


@contextmanager
def _measure_stage_uploads(work):
    phases = (
        (program, "prepare_front", "front"),
        (program.cache_producers, "prepare", "cache_producers"),
        (program.index_qw, "prepare", "index_projection"),
        (program.edge, "prepare_attention", "scan_attention"),
        (program, "prepare_tail", "output_ffn"),
    )
    staged = {}
    with measure_host(work, edge=True) as events, ExitStack() as trace:

        def record(method, stage):
            def call(*args, **kwargs):
                first = len(events.initializers)
                result = method(*args, **kwargs)
                staged[stage] = events.initializers[first:]
                return result

            return call

        for module, name, stage in phases:
            trace.enter_context(patch.object(module, name, record(getattr(module, name), stage)))
        yield

        def signature(row):
            return tuple(row[key] for key in ("core", "offset", "nbytes", "owner", "sha256"))

        actual = Counter(signature(row) for row in events if row["op"] == "h2d" and row["memory"] == "sram")
        planned = Counter(signature(row) for rows in staged.values() for row in rows)
        assert set(staged) == {stage for _, _, stage in phases}
        assert all(staged.values())
        assert planned == actual == Counter(map(signature, events.initializers))
        (work / "stage-uploads.json").write_text(
            json.dumps(
                {
                    stage: dict(calls=len(rows), bytes=sum(row["nbytes"] for row in rows))
                    for stage, rows in staged.items()
                },
                indent=2,
            )
            + "\n"
        )


def run_case(case, work, *, platform, device_id, chip_level=0, remap=False, publish_delay_iters=0):
    """Run one layer and export its verified outputs when a run root is set."""
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(2, case)
    if publish_delay_iters:
        inputs.options["publish_delay_iters"] = publish_delay_iters
    expected = context.reference(inputs)
    config = CallConfig()
    config.enable_dep_gen = True
    config.enable_chip_swimlane = 2 if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1" else chip_level
    capture_root = os.environ.get("DSV41_REVIEW_CAPTURE")
    name = f"{case}-remapped" if remap else case
    prefix = Path(capture_root) / name if capture_root else work / "capture"
    config.output_prefix = str(prefix)
    built = program.build(build_dir=work / "build")
    cores = tuple(physical_core_id(o) for o in range(CORES))
    remapped = (143, *cores[1:])
    stage_placements = dict(q=remapped, attention=remapped, gate=remapped) if remap else None
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        with (
            _measure_stage_uploads(work) if remap else nullcontext(),
            patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        ):
            binding = program.deploy(
                worker,
                inputs,
                built=built,
                build_dir=work / "build",
                config=config,
                stage_placements=stage_placements,
            )
        try:
            submit.assert_called_once()
            assert binding.stages["key"].arguments.scalar(8) == publish_delay_iters
            audit_layer_arguments(binding, submit.call_args.args[1])
            assert len(binding.runs) == 1 and binding.completion.finalized
            specs = fields(binding, expected)
            actual = collect(worker, binding, expected, specs=specs)
            checks = golden.check(actual, expected)
            if remap:
                original_checks = golden.check(actual, golden.reference(inputs))
                (work / "original-golden.json").write_text(json.dumps(original_checks, indent=2) + "\n")
                assert all(check["passed"] for check in original_checks.values()), {
                    name: check for name, check in original_checks.items() if not check["passed"]
                }
            assert all(check["passed"] for check in checks.values()), {
                name: check for name, check in checks.items() if not check["passed"]
            }
            capture = prefix.with_name(prefix.name + "-layer")
            calendar = json.loads((capture / "calendar.json").read_text())
            used = {core for core, row in enumerate(calendar["cores"]) if row}
            assert used == (set(cores) | {143} if remap else set(cores))
            graph = json.loads((capture / "deps.json").read_text())
            layout = remapped if remap else cores
            stages = {}
            for kernel, expected_cores in (
                (138, set(layout)),
                (
                    134,
                    {layout[owner] for group in FA_GROUPS for owner in group},
                ),
            ):
                (stage,) = (task for task in graph["tasks"] if task["kernel_ids"][0] == kernel)
                active_cores = {
                    core
                    for core, row in enumerate(calendar["cores"])
                    if any(str(job["task"]) == stage["task_id"] for job in row)
                }
                stages[kernel] = stage["task_id"]
                if kernel == 134 and remap:
                    # sparse_attn adds pure-sender blocks; check_layer verifies exact order.
                    assert stage["block_num"] == len(active_cores) and expected_cores <= active_cores
                else:
                    assert stage["block_num"] == len(expected_cores)
                    assert active_cores == expected_cores
            assert (stages[138], stages[134]) in {(edge["pred"], edge["succ"]) for edge in graph["edges"]}
            sync_checked = check_layer(binding, inputs.options["layer"])
            evidence = dict(
                layer=inputs.options["layer"],
                case=case,
                checks=checks,
                functional=dict(
                    indexer=verify_indexer(binding),
                    retrieval=verify_full_scan(worker, binding.stages["retrieval"]),
                ),
                output_names=sorted(actual),
                runs=len(binding.runs),
                sync_checked=sync_checked,
                chip_swimlane_level=int(config.enable_chip_swimlane),
            )
            if (base := os.environ.get("DSV41_RUN_ROOT")) and not remap:
                profile, topology = direct_profile(worker, device_id)
                checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
                manifest = export_layer(
                    binding,
                    Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", Path(base) / "layers" / case / "run")),
                    layer=inputs.options["layer"],
                    case=case,
                    fields=specs,
                    expected=expected,
                    profile=profile,
                    topology=topology,
                    target=target_fingerprint(checkout),
                    provenance=inputs.incoming.get("provenance", ()),
                )
                evidence.update(native_run_id=manifest["run_id"], topology=topology)
            (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            return evidence
        finally:
            binding.batch.close()


def _successor(expected):
    from ...common.golden.generated_inputs import generated  # noqa: PLC0415
    from ..l3_c2_reuse import golden as successor_golden  # noqa: PLC0415

    # Only the independent L2 reference enters the L3 reference.
    inputs = golden.make_inputs("l2_c2_full")
    inputs.options.update(layer=3, rotated_cache_by_layer={"3": str(generated("window-3"))})
    headers = expected["selected_positions"].view("<i4").reshape(8, 513)
    inputs.incoming = dict(
        table=expected["compressed_pages"].view("<u4").reshape(-1),
        pool=expected["compressed_pool"][0],
        ids=[row[1 : 1 + row[0]] for row in headers],
    )
    target = successor_golden.reference(inputs)
    return inputs, target


def run_pair(work, *, platform, device_id, chip_level=0):
    from ....layers.l3_c2_reuse import program as successor  # noqa: PLC0415
    from ....multilayers.l2_l3 import program as pair  # noqa: PLC0415
    from ..l3_c2_reuse import golden as successor_golden  # noqa: PLC0415

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = context.make_inputs(2, "l2_c2_full")
    expected = context.reference(inputs)
    reader, target = _successor(expected)
    root = work / "build"
    built = {2: program.build(build_dir=root / "l2"), 3: successor.build(build_dir=root / "l3")}
    config = CallConfig()
    config.output_prefix = str(work / "capture")
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        profile, topology = direct_profile(worker, device_id)

        def accept(producer):
            return export_layer(
                producer,
                work / "producer",
                layer=2,
                case="l2_c2_full",
                fields=fields(producer, expected),
                expected=expected,
                profile=profile,
                topology=topology,
                target=target_fingerprint(checkout),
                provenance=inputs.incoming.get("provenance", ()),
            )

        chain = pair.deploy(
            worker,
            {2: inputs, 3: reader},
            built=built,
            build_dir=root,
            device_ids=(device_id,),
            config=config,
            accept=accept,
        )
        try:
            producer, result = chain.layers.values()
            assert producer.batch is result.batch is chain.batch
            assert len(producer.runs) == len(result.runs) == 1
            actual = collect(worker, result, target, specs=tail_fields(result, target))
            checks = successor_golden.check(actual, target)
            assert checks and all(test["passed"] for test in checks.values())
        finally:
            chain.close()
        assert not worker._fixed_allocations
        program.edge.check_pool(worker, vars(inputs))


def _read_layer(worker, binding, expected):
    raw = {}
    actual = collect(worker, binding, expected, specs=fields(binding, expected), raw_owners=raw)
    return actual, raw


def _read_first_run(worker, binding, expected):
    # The replay hook runs before deploy() seals its completed terminal views.
    actual, raw = {}, {}
    for name, spec in fields(binding, expected).items():
        observed = []
        for owner, endpoint in zip(spec["owners"], spec["endpoints"], strict=True):
            captured = []
            observed.append(read(worker, endpoint, spec["storage_dtype"], expected[name].shape[1:], capture=captured))
            (raw[name, owner],) = captured
        actual[name] = np.stack(observed)
    return actual, raw


def _byte_comparison(left, right):
    keys = left.keys() | right.keys()
    return dict(
        compared=len(keys),
        mismatches=[
            (name, owner) for name, owner in sorted(keys) if left.get((name, owner)) != right.get((name, owner))
        ],
    )


def _check_rebound_front(binding, observed):
    """Check each K201 shard and each K1 replica against the independent rank-ordered reference."""
    outputs = binding.stages["front"]["hc"].output_endpoints
    for rank in range(80):
        norm = read(binding.worker, outputs["norm"][rank], "bf16", (8, 64))
        qa = read(binding.worker, outputs["qa"][rank], "bf16", (8, 1280))
        np.testing.assert_array_equal(
            norm, observed["attn_norm"][:, 64 * rank : 64 * (rank + 1)], err_msg=f"Norm {rank}"
        )
        np.testing.assert_array_equal(qa, observed["qa"], err_msg=f"QA {rank}")


def run_rebind(work, *, platform, device_id, change, monkeypatch):
    sync = os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if sync:
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    case = "l2_c2_full"
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    built = program.build(build_dir=work / "build")
    execute = program._execute
    checks = {}
    initial_raw = {}

    def capture(path):
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(path)
        if sync:
            config.enable_chip_swimlane = 2
        return config

    def deploy(worker, sample, config=None, stage_placements=None):
        return program.deploy(
            worker,
            sample,
            built=built,
            build_dir=work / "build",
            config=config,
            stage_placements=stage_placements,
        )

    replay_path = work / "capture-replay"

    def run_twice(binding, prepared, handle, *, config=None):
        first = execute(binding, prepared, handle, config=config)
        initial, raw = _read_first_run(binding.worker, binding, expected)
        checks["original"] = golden.check(initial, expected)
        initial_raw.update(raw)
        with patch.object(binding.worker, "copy_to", side_effect=AssertionError("replay attempted H2D")):
            replay = execute(binding, prepared, handle, config=capture(replay_path))
        assert replay is not first and binding.calls.completed == (first, replay)
        assert all(version == generation.revision == 2 for _, generation, version in prepared.producer.versions)
        return replay

    if change == "x":
        operands, gamma = inputs.front
        changed = bf16(operands[0] * np.float32(0.875) + np.float32(0.0625))
        sample = replace(inputs, front=((changed, *operands[1:]), gamma))
    else:
        visible = inputs.attention["visible"].copy()
        visible[:, 0] = -1
        visible[:, 2] = visible[:, 1]
        sample = replace(
            inputs,
            attention=dict(inputs.attention, sink=inputs.attention["sink"] + np.float32(0.125), visible=visible),
        )
    front = {} if change == "x" else None
    changed_expected = golden.reference(sample, owner_front=front is not None, observations=front)
    worker_options = dict(spec=WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph")
    with Worker(**worker_options) as worker:
        worker.init()
        if change == "x":
            allocations = set(worker._fixed_allocations)
            copy_to = worker.copy_to
            for _ in range(2):
                transfers = []

                def fail_third(*args, **kwargs):
                    if len(transfers) == 2:
                        raise OSError("injected SRAM upload failure")
                    transfers.append(args[0])
                    return copy_to(*args, **kwargs)

                with (
                    patch.object(worker, "copy_to", side_effect=fail_third),
                    patch.object(worker, "_submit_locked") as submit,
                    pytest.raises(OSError, match="injected SRAM upload failure"),
                ):
                    deploy(worker, inputs)
                submit.assert_not_called()
                assert len(transfers) == 2 and set(worker._fixed_allocations) == allocations
        with patch.object(program, "_execute", side_effect=run_twice):
            prior = deploy(worker, inputs, capture(work / "capture"))
        try:
            check_layer(prior, inputs.options["layer"], replay=replay_path)
            replay_actual, replay_raw = _read_layer(worker, prior, expected)
            checks["replay"] = golden.check(replay_actual, expected)
            replay_bytes = _byte_comparison(initial_raw, replay_raw)
            initial_raw.clear()
            del replay_actual, replay_raw
            placement = None
            if change == "sink-and-visible":
                cores = tuple(physical_core_id(owner) for owner in range(CORES))
                remapped = (143, *cores[1:])
                placement = dict(q=remapped, attention=remapped, gate=remapped)
            rebound = deploy(worker, sample, stage_placements=placement)
            try:
                with pytest.raises(ValueError, match="no longer live"):
                    prior.stages["scan_attention"].producer.require_live()
                changed_actual, changed_raw = _read_layer(worker, rebound, changed_expected)
                if front is not None:
                    _check_rebound_front(rebound, front)
            finally:
                rebound.batch.close()
        finally:
            prior.batch.close()
    with Worker(**worker_options) as worker:
        worker.init()
        fresh = deploy(worker, sample)
        try:
            fresh_actual, fresh_raw = _read_layer(worker, fresh, changed_expected)
            if front is not None:
                _check_rebound_front(fresh, front)
        finally:
            fresh.batch.close()
    checks.update(
        rebound=golden.check(changed_actual, changed_expected),
        fresh=golden.check(fresh_actual, changed_expected),
    )
    byte_checks = dict(original_vs_replay=replay_bytes, rebound_vs_fresh=_byte_comparison(changed_raw, fresh_raw))
    evidence = dict(change=change, rebound_placement=placement, golden=checks, byte_comparisons=byte_checks)
    (work / "rebind-checks.json").write_text(json.dumps(evidence, indent=2) + "\n")
    failed = {
        run: {name: item for name, item in results.items() if not item["passed"]} for run, results in checks.items()
    }
    assert not any(failed.values()) and not any(row["mismatches"] for row in byte_checks.values()), (
        failed,
        byte_checks,
    )


def run_cross_batch(work, *, platform, device_id):
    case = "l2_c2_full"
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    downstream, expected_l3 = _successor(expected)
    built = program.build(build_dir=work / "layer2")
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        producer = program.deploy(worker, inputs, built=built, build_dir=work / "layer2")
        try:
            profile, topology = direct_profile(worker, device_id)
            checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
            acceptance = export_layer(
                producer,
                work / "layers" / case / "run",
                layer=2,
                case=case,
                fields=fields(producer, expected),
                expected=expected,
                profile=profile,
                topology=topology,
                target=target_fingerprint(checkout),
                provenance=inputs.incoming.get("provenance", ()),
            )
            native = program.resident_outputs(producer, acceptance=acceptance)
            lease = native["lease"]
            roots = native["selection_sources"]
            retained_tensor = roots[0].tensor()
            downstream.incoming["resident"] = native
            execute = successor.execute_reuse

            def check_read(binding, sample, sources):
                assert lease.state == "reading"
                assert all(a is b for a, b in zip(sources["selection_sources"], roots, strict=True))
                assert sources["pool"] is producer.outputs["main_cache"]["pool"]
                assert sources["pool_binding"] is native["home_tensors"]
                with pytest.raises(ValueError, match="busy"):
                    lease.release()
                with pytest.raises(ValueError, match="overlaps retained"):
                    upload(worker, roots[0].address, bytes(roots[0].nbytes))
                with pytest.raises(ValueError, match="overlaps retained"):
                    program.edge.check_pool(worker, vars(inputs))
                return execute(binding, sample, sources)

            with patch.object(successor, "execute_reuse", side_effect=check_read):
                result = successor.deploy(
                    worker,
                    downstream,
                    built=successor.build(build_dir=work / "layer3"),
                    build_dir=work / "layer3",
                    global_offset=producer.next_global_offset,
                )
            try:
                actual = collect(worker, result, expected_l3, specs=tail_fields(result, expected_l3))
                assert all(item["passed"] for item in successor_golden.check(actual, expected_l3).values())
                assert lease.state == "released" and result.completion.finalized
                assert all(root.address.identity not in worker._fixed_allocations for root in roots)
                program.edge.check_pool(worker, vars(inputs))
                with pytest.raises(ValueError, match="lease"):
                    lease.verify(worker, native)
                with (
                    patch.object(worker, "copy_to", side_effect=AssertionError("expired selection reached H2D")),
                    patch.object(
                        worker, "_submit_locked", side_effect=AssertionError("expired selection reached submit")
                    ),
                    pytest.raises(ValueError, match="stale|revoked"),
                ):
                    worker.device_memory().bind_input(
                        retained_tensor, shape=retained_tensor.shapes, dtype=DataType.UINT8
                    )
            finally:
                result.batch.close()
        finally:
            producer.batch.close()
