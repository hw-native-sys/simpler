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
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, digest
from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import (
    collect,
    tail_fields,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.native_predecessor import (
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    LI_GROUPS,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import (
    Endpoint,
)

from ...common import measurement, scan_attention
from ...common.golden.numerics import bf16
from ...common.layer_outputs import deploy_checked
from ...common.native_validation import read, verify_full_scan
from ...common.task_barrier import check_layer
from ...engram.runner import verify_handoff
from .. import context
from . import application, golden, observations, ownership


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


def _setup(work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    assert profile["config_sha256"] == digest(L25_CONFIG)
    assert profile["hardware"]["core_count"] == 30 and profile["hardware"]["pe_per_core"] == 4
    assert all(digest(path) == sha for path, sha in profile["binaries"].items())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    return profile, previous


def _worker(device_ids):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in device_ids]),
        platform="wsesim",
        runtime="host_build_graph",
        transport="mailbox",
    )


def _topology(worker, device_ids):
    topology = []
    for child, device in enumerate(device_ids):
        memory = worker.device_memory(worker_id=child)
        accessible = memory.get_base_addr(coreid=29).nbytes > 0
        try:
            memory.get_base_addr(coreid=30)
        except (ValueError, RuntimeError, IndexError):
            rejected = True
        else:
            raise ValueError("loaded model exposes Core30")
        topology.append(
            dict(
                device_id=device,
                core_count=30,
                pe_per_core=4,
                core29_accessible=accessible,
                core30_rejected=rejected,
            )
        )
    return topology


def _payloads(worker, prepared):
    result = []
    for endpoint in (
        *prepared.scan.output_addresses["selected_positions"].values(),
        *prepared.attention.output_endpoints,
    ):
        result.append(scan_attention.read(worker, endpoint, "u1", (endpoint.nbytes,)).tobytes())
    assert len(result) == 24
    return tuple(result)


def _reject_invalid(program, worker, inputs, built, devices, events):
    """Reject the last page change at the public layer entry and retry a real interrupted upload."""
    original = set(worker._fixed_allocations)
    prepare = program.edge.prepare_attention
    visited = []

    def invalid(binding, data, cache, *args):
        pages = cache.index_cache
        visited.append(True)
        changed = pages["split_table"] + np.uint32(len(pages["split_table"]))
        with patch.dict(pages, split_table=changed):
            return prepare(binding, data, cache, *args)

    def deploy():
        return program.deploy(worker, inputs, built=built, build_dir=built["_layer"].build_dir, device_ids=devices)

    old = len(events)
    with patch.object(program.edge, "prepare_attention", invalid), pytest.raises(ValueError, match="page table"):
        deploy()
    assert visited == [True] and len(events) == old and set(worker._fixed_allocations) == original
    count = len(events.failed)
    events.fail_after = 2
    try:
        with pytest.raises(OSError, match="injected SRAM"):
            deploy()
    finally:
        events.fail_after = None
    assert len(events) == old + 2 and len(events.failed) == count + 1
    assert set(worker._fixed_allocations) == original
    assert all(e["op"] == "h2d" for e in events[old:])
    return events[old:]


def _terminal_payloads(worker, binding, expected):
    """Read each owner once at this fence, before a replay can replace its output."""
    raw = {}
    actual = {}
    for name, spec in fields(binding, expected).items():
        rows = []
        for owner, ep in zip(spec["owners"], spec["endpoints"], strict=True):
            key = name, owner
            assert key not in raw
            captured = []
            rows.append(read(worker, ep, spec["storage_dtype"], expected[name].shape[1:], capture=captured))
            (raw[key],) = captured
        actual[name] = np.stack(rows)
    assert len(raw) == 350 and sum(map(len, raw.values())) == 12_040_204
    assert actual.keys() == expected.keys()
    return raw, actual


@dataclass(frozen=True)
class _Trial:
    exercise: bool = False
    placement: dict | None = None
    x_inputs: observations.XInputs | None = None


def _exercise_writers(binding, prepared, scope):
    if scope is None:
        ownership.reject_replay_writes(binding, prepared)
        return
    bind = ownership.bind_index_cache

    def observe(*args, **kwargs):
        start = len(scope.events)
        cache = bind(*args, **kwargs)
        scope.writer_control(cache, kwargs["initial"], scope.events[start:])
        return cache

    with patch.object(ownership, "bind_index_cache", observe):
        ownership.reject_replay_writes(binding, prepared)


@contextmanager
def _measure(program, worker, work, *, trial, inputs, built, devices, expected):
    exercise, x_inputs = trial.exercise, trial.x_inputs
    observed = {}
    prepare = program._prepare
    download = worker.copy_from
    with measurement.collect(work, edge=True) as events:
        if exercise:
            observed["failed_prefix"] = _reject_invalid(program, worker, inputs, built, devices, events)

        # This scope measures the default L2 graph. L14 and publishing L2 have separate budgets.
        single_layer = inputs.options["layer"] == 2 and not getattr(inputs, "publish_layer_output", False)
        scope = observations.LayerScope(worker, events) if single_layer else None
        targets = set() if x_inputs is not None else None
        prepare_edge = program.edge.prepare_attention

        def record_edge(*args, **kwargs):
            with patch.object(events, "capture_edge", True):
                return prepare_edge(*args, **kwargs)

        def preparation(binding, *args):
            observed["begin"] = len(events)
            observed["runtime_begin"] = len(events.runtime_writes)
            observed["planned_begin"] = len(events.initializers)
            prepared = prepare(binding, *args)
            if targets is not None:
                targets.update((a.identity, a.base) for a in binding.stages["front"]["hc"].arenas)
            return prepared

        def deploy(*args, **kwargs):
            with program.prepare(*args, **kwargs) as replay:
                replay.launch()
                inspect_run(replay)
                return replay.binding

        def inspect_run(session):
            binding, prepared = session.binding, session.prepared
            begin = observed["begin"]
            if inputs.options["layer"] == 14:
                assert len(binding.runs) == 1
                assert "engram" in binding.bindings.records
            observed["events"] = events[begin:]
            (submitted,) = [e for e in observed["events"] if e["op"] == "submit"]
            writes = events.runtime_writes[observed["runtime_begin"] :]
            submitted["runtime_writes"] = writes
            observed["initialization"] = observations.check_initialization(
                binding,
                inputs,
                observed["events"],
                events.initializers[observed["planned_begin"] :],
                writes,
                scope=scope,
                edge_owners=events.edge_owners,
            )
            if x_inputs is not None:
                x_inputs.observe(work.name, binding, prepared, inputs, events, observed["begin"])
            if not exercise:
                return
            with patch.object(worker, "copy_from", download):
                first = _payloads(worker, prepared)
                terminals, actual = _terminal_payloads(worker, binding, expected)
                observed["initial_checks"] = golden.check(actual, expected)
                assert len(observed["initial_checks"]) == 118
                _strict({"initial": {"checks": observed["initial_checks"]}})
                _exercise_writers(binding, prepared, scope)
            main = binding.stages["main_cache"]
            start = len(events)
            with (
                patch.dict(main, table=main["table"] + np.uint32(1)),
                pytest.raises(ValueError, match="page table"),
            ):
                session.launch()
            with (
                patch.object(prepared, "tasks", prepared.tasks[::-1]),
                pytest.raises(ValueError, match="operand generation"),
            ):
                session.launch()
            foreign = object()
            with (
                patch.object(session, "handle", foreign),
                patch.object(prepared, "handle", foreign),
                pytest.raises(ValueError, match="registration"),
            ):
                session.launch()
            assert len(events) == start
            config = CallConfig()
            config.output_prefix = str(work / "capture-replay")
            config.enable_dep_gen = True
            previous = prepared.submitted
            current = session.launch(config=config)
            observed["replay"] = events[start:]
            counters = Counter(row["op"] for row in observed["replay"])
            assert counters == dict(submit=1, submit_next_level_group=1, wait=1)
            assert current is not previous and binding.calls.completed == (previous, current)
            (submitted_args,) = [e["arguments"] for e in observed["events"] if e["op"] == "submit_next_level_group"]
            (replay_args,) = [e["arguments"] for e in observed["replay"] if e["op"] == "submit_next_level_group"]
            assert len(submitted_args) == 4 and submitted_args == replay_args
            assert [event["handle"] for event in observed["replay"] if event["op"] == "wait"] == [
                id(current),
            ]
            assert [event["handle"] for event in observed["replay"] if event["op"] == "submit"] == [id(current)]
            if x_inputs is not None:
                x_inputs.observe("replay", binding, prepared, inputs, events, start)
            with patch.object(worker, "copy_from", download):
                assert first == _payloads(worker, prepared)
                replayed, _ = _terminal_payloads(worker, binding, expected)
                assert terminals == replayed
            observed["replay_storage"] = dict(owners=len(terminals), nbytes=sum(map(len, terminals.values())))
            with pytest.raises(ValueError, match="last completed"):
                prepared.producer.ownership.authorize_replay(previous)
            assert all(v == 2 == image.revision for _, image, v in prepared.producer.versions)
            replay = scan_attention.capture_counts(work / "capture-replay")
            assert (
                replay["runs"],
                replay["next_level"],
                replay["dispatches"],
                replay["tasks"],
                replay["blocks"],
            ) == (1, 1, 4, 85, 1640)
            observed["replay_counts"] = dict(replay, completion_waits=1, previous_handle_waits=0, h2d_bytes=0)

        with (
            patch.object(program.edge, "prepare_attention", record_edge),
            patch.object(program, "_prepare", preparation),
            observations.capture_x(worker, events, targets),
            scope.observe(deploy) if scope is not None else nullcontext(deploy) as measured,
        ):
            yield observed, measured
        if scope is not None:
            scope.finish(work, observed)


def _observe(case, work, worker, built, inputs, expected, device_ids, chip_level, *, trial):
    placement = trial.placement
    work.mkdir(parents=True, exist_ok=True)
    program = application.program
    topology = _topology(worker, device_ids)
    input_contract = observations.input_contract(inputs)
    config = CallConfig()
    config.enable_chip_swimlane = chip_level
    config.enable_dep_gen = True
    config.output_prefix = str(work / "capture")
    with _measure(
        program, worker, work, trial=trial, inputs=inputs, built=built, devices=device_ids, expected=expected
    ) as (observation, measured):
        binding = deploy_checked(
            measured,
            worker,
            inputs,
            built=built,
            build_dir=work / "build",
            config=config,
            pto_isa_root=None,
            device_ids=device_ids,
            stage_placements=placement,
            edge_placement=placement,
        )
    edge_evidence = scan_attention.check_capture(binding, observation["events"])
    initialization = observation["initialization"]
    assert initialization["edge_owners"] == edge_evidence["allocation_ids"]
    assert initialization["edge_h2d"] == sum(edge_evidence["h2d"]["calls"].values())
    edge_evidence["host"] = observation
    replay = None
    if trial.exercise:
        replay = work / "capture-replay"
        edge_evidence["replay_dispatches"] = scan_attention.invocation(binding, replay, observation["replay"])
        original = {r["device"]: r["identity"] for r in edge_evidence["dispatches"]}
        for row in edge_evidence["replay_dispatches"]:
            previous, current = original[row["device"]], row["identity"]
            assert previous["run_id"] != current["run_id"]
            assert previous["owner_instance_id"] == current["owner_instance_id"]
            for field in ("endpoint_dispatch_id", "local_capture_index"):
                assert previous[field] < current[field]
    sync_checked = check_layer(binding, inputs.options["layer"], replay=replay)
    specs = fields(binding, expected)
    raw = {}
    actual = collect(worker, binding, expected, specs=specs, raw_owners=raw)
    checks = golden.check(actual, expected)
    functional = dict(
        indexer=observations.verify_indexer(binding),
        retrieval=verify_full_scan(worker, binding.stages["retrieval"]),
    )
    if "engram_y" in expected:
        functional["engram"] = verify_handoff(worker, binding, inputs)
    evidence = dict(
        layer=inputs.options["layer"],
        case=case,
        checks=checks,
        functional=functional,
        topology=topology,
        output_names=sorted(actual),
        owner_storage=observations.owner_storage(work, specs, expected, raw),
        input_contract=input_contract,
        runs=len(binding.runs),
        source_schedule="One native C2 layer per Run, with external producers counted separately",
        scan_attention=edge_evidence,
        input_sha256={
            name: sha256(np.asarray(value).tobytes()).hexdigest()
            for name, value in (
                ("x", inputs.front[0][0]),
                ("sink", inputs.attention["sink"]),
                ("visible", inputs.attention["visible"]),
            )
        },
        actual_sha256={name: sha256(a.tobytes()).hexdigest() for name, a in actual.items()},
        sync_checked=sync_checked,
        sync_check="checked" if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1" else "UNVERIFIED",
        capture_requested=bool(config.enable_chip_swimlane),
        chip_swimlane_level=int(config.enable_chip_swimlane),
    )
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence, binding, topology, specs, actual


def _strict(reports):
    failures = {}
    for name, report in reports.items():
        bad = {field: value for field, value in report["checks"].items() if not value["passed"]}
        if bad:
            failures[name] = bad
    if failures:
        raise AssertionError(json.dumps(failures, indent=2))


def _run(case, work, worker, built, inputs, expected, device_ids, chip_level, *, trial=_Trial()):
    evidence, binding, topology, specs, _ = _observe(
        case, work, worker, built, inputs, expected, device_ids, chip_level, trial=trial
    )
    _strict({case: evidence})
    return evidence, binding, topology, specs


def run_case(case, work, *, chip_level=0, device_ids=(0, 1, 2, 3), cross_batch=False, publish_delay_iters=0):
    work = Path(work)
    profile, previous = _setup(work)
    worker = _worker(device_ids)
    try:
        inputs = context.make_inputs(2, case)
        if publish_delay_iters:
            inputs.options["publish_delay_iters"] = publish_delay_iters
        expected = context.reference(inputs)
        built = application.program.build(build_dir=work / "build", pto_isa_root=None)
        worker.init()
        evidence, binding, topology, specs = _run(case, work, worker, built, inputs, expected, device_ids, chip_level)
        assert binding.stages["key"].arguments.scalar(8) == publish_delay_iters
        if case == "l2_c2_full":
            edge = evidence["scan_attention"]
            assert edge["allocations"] == 212
            assert sum(edge["reserved"].values()) == 17_256_960
            assert max(edge["reserved"].values()) == 306_688
            assert len(edge["stable"]) == 756
            assert sum(edge["h2d"]["nbytes"].values()) == 2_775_616
            assert len(edge["expected_writes"]) == 528
            assert sum(row["nbytes"] for row in edge["expected_writes"]) == 14_225_416
            assert len(evidence["checks"]) == 118 and len(evidence["owner_storage"]) == 350
            assert sum(row["bytes"] for row in evidence["owner_storage"]) == 12_040_204
            roles = evidence["functional"]["retrieval"]
            assert roles["launched_scan_cores_per_device"] == [30] * 4
            assert roles["scan_roles_per_device"]["scoring"] == [2] * 4
        checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
        export_root = (
            work / "producer"
            if cross_batch or case not in ("l2_c2_full", "l2_c2_full_128k")
            else Path(os.environ.get("DSV41_NATIVE_EXPORT_ROOT", work / "producer"))
        )
        export = dict(
            layer=inputs.options["layer"],
            case=case,
            fields=specs,
            expected=expected,
            profile=profile,
            topology=topology,
            target=target_fingerprint(checkout),
            provenance=inputs.incoming.get("provenance", ()),
        )
        if cross_batch:
            ownership.reject_bad_sources(binding, export_root, export)
        manifest = export_layer(binding, export_root, **export)
        evidence["native_run_id"] = manifest["run_id"]
        (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        assert manifest["status"] == "PASS"
        if case == "cross_page_top512":
            with pytest.raises(ValueError, match="unused acceptance"):
                application.program.resident_outputs(binding, acceptance=manifest)
        if cross_batch:
            # Failed GM admission must leave the accepted, unconsumed L2 result exportable.
            bad = replace(inputs, attention=dict(inputs.attention, pool_offset=-1))
            allocated = set(worker._fixed_allocations)
            with pytest.raises(ValueError, match="exceeds a selected home GM window"):
                application.program.deploy(worker, bad, built=built, build_dir=work / "build", device_ids=device_ids)
            assert set(worker._fixed_allocations) == allocated
            _reject_l20_at_window_end(worker, work, device_ids)
            assert set(worker._fixed_allocations) == allocated
            layer = observations.submitted_run(worker, binding.completion, evidence["scan_attention"]["host"]["events"])
            _cross_batch(worker, binding, expected, manifest, work / "resident", device_ids, layer)
        return evidence
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous


def _reject_l20_at_window_end(worker, work, device_ids):
    """Reject an aligned, nonempty L20 pool without retiring the accepted L2 batch."""
    from ....layers.l20_c1_full import program as l20  # noqa: PLC0415

    inputs = context.make_inputs(20, "l20_c1_full")
    end = worker.device_memory(worker_id=0).get_base_addr(memory="global").nbytes
    assert end % 64 == 0 and inputs.attention["pool"].nbytes > 0
    inputs.attention["pool_offset"] = end
    with pytest.raises(ValueError, match="exceeds a selected home GM window"):
        l20.deploy(worker, inputs, built={}, build_dir=work / "rejected_l20", device_ids=device_ids)


def _changed():
    inputs = golden.make_inputs("l2_c2_full")
    inputs.attention["sink"] = np.asarray(inputs.attention["sink"], "<f4") + np.float32(0.125)
    slots = inputs.attention["visible"].copy()
    slots[:, 0] = -1
    slots[:, 2] = slots[:, 1]
    inputs.attention["visible"] = slots
    return inputs


def _successor(expected):
    from ...common.golden.generated_inputs import generated  # noqa: PLC0415
    from ..l3_c2_reuse import application as successor  # noqa: PLC0415

    # Only the independent L2 reference enters the L3 reference.
    inputs = golden.make_inputs("l2_c2_full")
    inputs.options.update(layer=3, rotated_cache_by_layer={"3": str(generated("window-3"))})
    headers = expected["selected_positions"].view("<i4").reshape(8, 513)
    inputs.incoming = dict(
        table=expected["compressed_pages"].view("<u4").reshape(-1),
        pool=expected["compressed_pool"][0],
        ids=[row[1 : 1 + row[0]] for row in headers],
    )
    target = successor.golden.reference(inputs)
    return inputs, target


def run_pair(work, device_ids, chip_level):
    from ....multilayers.l2_l3 import program as pair  # noqa: PLC0415
    from ..l3_c2_reuse import application as successor  # noqa: PLC0415
    from ..l3_c2_reuse import runner as reuse  # noqa: PLC0415

    profile, previous = _setup(work)
    worker = _worker(device_ids)
    try:
        inputs = context.make_inputs(2, "l2_c2_full")
        expected = context.reference(inputs)
        reader, target = _successor(expected)
        root = work / "build"
        built = {2: application.program.build(build_dir=root / "l2"), 3: successor.program.build(build_dir=root / "l3")}
        worker.init()
        config = CallConfig()
        config.output_prefix = str(work / "capture")
        config.enable_chip_swimlane = chip_level
        config.enable_dep_gen = True
        checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())

        def accept(producer):
            return export_layer(
                producer,
                work / "producer",
                layer=2,
                case="l2_c2_full",
                fields=fields(producer, expected),
                expected=expected,
                profile=profile,
                topology=_topology(worker, device_ids),
                target=target_fingerprint(checkout),
                provenance=inputs.incoming.get("provenance", ()),
            )

        chain = deploy_checked(
            pair.deploy,
            worker,
            {2: inputs, 3: reader},
            built=built,
            build_dir=root,
            device_ids=device_ids,
            config=config,
            accept=accept,
        )
        try:
            producer, result = chain.layers.values()
            assert producer.batch is result.batch is chain.batch
            assert len(producer.runs) == len(result.runs) == 1
            actual = collect(worker, result, target, specs=reuse.fields(result, target))
            checks = successor.golden.check(actual, target)
            assert checks and all(test["passed"] for test in checks.values())
        finally:
            chain.close()
        assert not worker._fixed_allocations
        ownership.reuse_released_pool(producer)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous


def _cross_batch(worker, binding, expected, manifest, work, devices, layer):
    from ..l3_c2_reuse import application as successor  # noqa: PLC0415
    from ..l3_c2_reuse import runner as reuse  # noqa: PLC0415

    inputs, target = _successor(expected)
    # Obtain a genuine unrelated successful handle without launching another model or Chip task.
    foreign = worker.submit(worker.register(lambda *_: None, kind="orch"))
    foreign_id = foreign._run_id
    foreign.wait(timeout=1200)
    assert foreign.finalized and foreign is not binding.completion and foreign._worker is worker
    for invalid in (None, layer["run_id"]):
        with pytest.raises(AssertionError, match="invalid control run ID"):
            observations.distinct_run(layer, invalid)
    observations.distinct_run(layer, foreign_id)
    ownership.reject_bad_receipts(binding, manifest, foreign)
    native = application.program.resident_outputs(binding, acceptance=manifest)
    ownership.retained(binding, manifest, native, foreign)
    inputs.incoming["resident"] = native
    with pytest.raises(ValueError, match="overlaps retained"):
        application.program.edge.check_pool(worker, vars(inputs))
    with pytest.raises(ValueError, match="lease"):
        native["lease"].verify(worker, dict(native, pool_run_id="wrong-run"))
    built = successor.program.build(build_dir=work / "build")
    config = CallConfig()
    config.output_prefix = str(work / "capture")
    config.enable_dep_gen = True
    ownership.reject_bad_successor(binding, successor.program.deploy, inputs, built, work, devices, config)
    result = deploy_checked(
        successor.program.deploy,
        worker,
        inputs,
        built=built,
        build_dir=work / "build",
        device_ids=devices,
        config=config,
        global_offset=binding.next_global_offset,
    )
    actual = collect(worker, result, target, specs=reuse.fields(result, target))
    checks = successor.golden.check(actual, target)
    assert checks and all(test["passed"] for test in checks.values())
    assert all(e.address.identity not in worker._fixed_allocations for e in native["selection_sources"])
    application.program.edge.check_pool(worker, vars(inputs))
    ownership.reuse_released_pool(binding)
    with pytest.raises(ValueError, match="lease"):
        native["lease"].verify(worker, native)
    with pytest.raises(ValueError, match="released"):
        native["lease"].release()
    (work / "resident.json").write_text(
        json.dumps(dict(source_run_id=manifest["run_id"], checks=checks, negative_control_run=foreign_id), indent=2)
        + "\n"
    )


def _layout():
    q = tuple(tuple((11 * i + 2 + c) % 30 for i in range(30)) for c in range(4))
    scan = tuple(tuple(q[c][owner % 30] for group in LI_GROUPS[2 * c : 2 * c + 2] for owner in group) for c in range(4))
    attention = tuple(
        tuple((7 * (owner % 30) + 13 + 3 * c) % 30 for group in LI_GROUPS[2 * c : 2 * c + 2] for owner in group[:10])
        for c in range(4)
    )
    wo = tuple(tuple((17 * i + 21 + 5 * c) % 30 for i in range(30)) for c in range(4))
    return dict(q=q, scan=scan, attention=attention, wo_input=wo)


def _changed_x():
    inputs = golden.make_inputs("l2_c2_full")
    operands, gamma = inputs.front
    changed = bf16(operands[0] * np.float32(0.875) + np.float32(0.0625))
    assert not np.array_equal(changed, operands[0])
    return replace(inputs, front=((changed, *operands[1:]), gamma))


def _public_failures(work, worker, built, inputs, devices):
    """A public exception returns no front to an internal retry owner."""
    program = application.program
    original = set(worker._fixed_allocations)
    for attempt in range(2):
        folder = work / f"third-upload-{attempt}"
        with measurement.collect(folder, edge=True) as events:
            events.fail_after = 2
            with pytest.raises(OSError, match="injected SRAM"):
                program.deploy(worker, inputs, built=built, build_dir=work / "build", device_ids=devices)
        assert len(events.failed) == 1
        assert [r["op"] for r in events] == ["h2d", "h2d"]
        assert set(worker._fixed_allocations) == original


def _observe_change(folder, worker, built, inputs, devices, chip_level, placement, x_inputs):
    expected = golden.reference(inputs)
    evidence, binding, _, specs, actual = _observe(
        "l2_c2_full",
        folder,
        worker,
        built,
        inputs,
        expected,
        devices,
        chip_level,
        trial=_Trial(placement=placement, x_inputs=x_inputs),
    )
    payloads = _payloads(worker, binding.stages["scan_attention"])
    assert len(expected) == len(evidence["checks"]) == len(actual) == 118
    assert sum(len(x["owners"]) for x in specs.values()) == 350
    np.savez(folder / "actual.npz", **actual)
    np.savez(folder / "golden.npz", **expected)
    np.savez(
        folder / "edge.npz",
        headers=np.stack([np.frombuffer(raw, "u1") for raw in payloads[:8]]),
        attention=np.stack([np.frombuffer(raw, "u1") for raw in payloads[8:]]),
    )
    return evidence, actual, payloads, binding


def _compare_pair(work, first, same_worker, fresh):
    changed, arrays, payloads, _ = same_worker
    repeated, other, outputs, _ = fresh
    assert first["scan_attention"]["attention_sha256"] != changed["scan_attention"]["attention_sha256"]
    assert changed["input_sha256"] == repeated["input_sha256"]
    assert changed["input_contract"] == repeated["input_contract"]
    observations.compare_storage(work, changed, repeated)
    assert changed["actual_sha256"] == repeated["actual_sha256"]
    assert changed["checks"] == repeated["checks"]
    assert arrays.keys() == other.keys() and payloads == outputs
    for name, value in arrays.items():
        assert value.dtype == other[name].dtype and value.shape == other[name].shape
        assert value.tobytes() == other[name].tobytes(), name
    for name in ("selection_sha256", "attention_sha256"):
        assert changed["scan_attention"][name] == repeated["scan_attention"][name]
    reports = dict(changed=changed, fresh=repeated)
    (work / "comparison.json").write_text(json.dumps({k: v["checks"] for k, v in reports.items()}, indent=2) + "\n")
    return reports


def run_rebind(work, device_ids, chip_level, *, change_x=False):
    """Evaluate both real invocations before applying the original numerical assertions."""
    work = Path(work)
    _, previous = _setup(work)
    case = "l2_c2_full"
    create = _changed_x if change_x else _changed
    device_ids = tuple(device_ids) if change_x else tuple(device_ids[i] for i in (2, 0, 3, 1))
    remap = None if change_x else _layout()
    worker = _worker(device_ids)
    try:
        built = application.program.build(build_dir=work / "build")
        worker.init()
        inputs = golden.make_inputs(case)
        x_inputs = observations.XInputs(inputs) if change_x else None
        if change_x:
            _public_failures(work, worker, built, inputs, device_ids)
        first, old, _, _ = _run(
            case,
            work / "first",
            worker,
            built,
            inputs,
            golden.reference(inputs),
            device_ids,
            chip_level,
            trial=_Trial(exercise=True, x_inputs=x_inputs),
        )
        changed = _observe_change(work / "changed", worker, built, create(), device_ids, chip_level, remap, x_inputs)
        before = first["input_sha256"]
        after = changed[0]["input_sha256"]
        assert {name for name in before if before[name] != after[name]} == ({"x"} if change_x else {"sink", "visible"})
        with pytest.raises(ValueError, match="no longer live"):
            old.stages["scan_attention"].producer.require_live()
        assert (
            old.outputs["main_cache"]["pool"]["global_offset"]
            == changed[3].outputs["main_cache"]["pool"]["global_offset"]
        )
        assert old.stages["scan_attention"].submitted is not changed[3].stages["scan_attention"].submitted
        worker.close()
        worker = _worker(device_ids)
        worker.init()
        fresh = _observe_change(work / "fresh", worker, built, create(), device_ids, chip_level, None, x_inputs)
        if x_inputs is not None:
            (work / "x-shards.json").write_text(json.dumps(x_inputs.runs, indent=2) + "\n")
            x_inputs.check(old, changed[3], fresh[3])
        reports = _compare_pair(work, first, changed, fresh)
        if change_x:
            _strict(reports)
        return reports["changed"]["checks"]
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
