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
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support import context
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import _ordered
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import (
    collect,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full import golden
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.test_l2_c2_full import (
    _check_dispatch,
    _check_full_entry,
    fields,
    run_case,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as successor_golden
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l2_l3 import inputs as pair_inputs
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import inputs as chain_inputs
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program
from tests.st.wse.host_build_graph.dsv41.layers.l3_c2_reuse import program as successor
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program as c1
from tests.st.wse.host_build_graph.dsv41.layers.l24_c1_reindex import program as reindex
from tests.st.wse.host_build_graph.dsv41.layers.l25_c1_reuse import program as reuse
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program as chain
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

# ── Execution ─────────────────────────

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _read_layer(worker, binding, expected):
    raw = {}
    actual = collect(worker, binding, expected, specs=fields(binding, expected), raw_owners=raw)
    return actual, raw


def _read_first_run(worker, binding, expected):
    # The session seals its terminal views only after the final replay.
    actual, raw = {}, {}
    for name, field in program._full_outputs(binding).items():
        observed = []
        for owner, endpoint in zip(field.owners, field.endpoints, strict=True):
            captured = []
            observed.append(read(worker, endpoint, field.dtype, expected[name].shape[1:], capture=captured))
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
    frames = binding.stages["mla"]["hc_work"]
    assert len(frames) == 80
    for rank in range(80):
        norm = read(binding.worker, frames[rank].slice(5248, 1024), "bf16", (8, 64))
        qa = read(binding.worker, frames[rank].slice(49600, 20480), "bf16", (8, 1280))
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
    built = program.build_full(build_dir=work / "build")
    checks = {}

    def capture(path):
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(path)
        if sync:
            config.enable_chip_swimlane = 2
        return config

    def deploy(worker, sample, config=None, stage_placements=None):
        return program.deploy_full(
            worker,
            sample,
            built=built,
            build_dir=work / "build",
            config=config,
            stage_placements=stage_placements,
        )

    replay_path = work / "capture-replay"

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
        # The two launches share one registration. Replay consumes the original initialized bytes.
        with program.prepare(
            worker, inputs, built=built, build_dir=work / "build", config=capture(work / "capture")
        ) as session:
            prior = session.binding
            first = session.launch()
            initial, initial_raw = _read_first_run(worker, prior, expected)
            checks["original"] = golden.check(initial, expected)
            with patch.object(worker, "copy_to", side_effect=AssertionError("replay attempted H2D")):
                replay = session.launch(config=capture(replay_path))
            assert replay is not first and tuple(prior.runs) == (first, replay)
            assert first.finalized and replay.finalized
            prior.scan_producer.require_live()
        try:
            original_path = work / "capture-layer"
            original = _check_dispatch(prior, inputs, original_path)
            replayed = _check_dispatch(prior, inputs, replay_path)
            if sync:
                _ordered(((original_path, original), (replay_path, replayed)))
            replay_actual, replay_raw = _read_layer(worker, prior, expected)
            checks["replay"] = golden.check(replay_actual, expected)
            replay_bytes = _byte_comparison(initial_raw, replay_raw)
            initial_raw.clear()
            del replay_actual, replay_raw
            placement = None
            if change == "sink-and-visible":
                cores = tuple(physical_core_id(owner) for owner in range(CORES))
                remapped = (113, *cores[1:113], 0, *cores[114:])
                placement = dict(q=remapped, attention=remapped, gate=remapped)
            rebound = deploy(worker, sample, stage_placements=placement)
            try:
                with pytest.raises(ValueError, match="no longer live|stale|revoked"):
                    prior.stages["scan_attention"].producer.require_live()
                _check_full_entry(rebound, rebound.tasks[0], sample, rebound.placement, placement is not None)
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


def _reject_c1_writers(worker, work, pool):
    offset = pool.byte_offset
    with (
        patch.object(worker, "copy_to", side_effect=AssertionError("retained pool reached upload")),
        patch.object(worker, "_submit_locked", side_effect=AssertionError("retained pool reached submit")),
    ):
        for layer, name, writer in (
            (24, "l24_c1_reindex_standalone", reindex),
            (25, "l25_c1_reuse_standalone", reuse),
            (20, "l20_c1_full", c1),
        ):
            sample = context.make_inputs(layer, name)
            for start in (offset, offset - 64, offset + sample.attention["pool"].nbytes - 64):
                with pytest.raises(ValueError, match="overlaps retained C2 storage"):
                    writer.prepare(worker, sample, built=None, global_offset=start)
        samples = chain_inputs.make_inputs("l20_l24_l25")
        samples[20].attention["pool_offset"] = offset
        with pytest.raises(ValueError, match="overlaps retained C2 storage"):
            chain.deploy(worker, samples, built=chain.build(build_dir=work / "c1"), build_dir=work)


def run_cross_batch(work, *, platform, device_id):
    case = "l2_c2_full"
    inputs = golden.make_inputs(case)
    expected = golden.reference(inputs)
    downstream = pair_inputs.reader_inputs(expected)
    expected_l3 = successor_golden.reference(downstream)
    built = program.build_full(build_dir=work / "layer2")
    with Worker(WorkerSpec(2, device_id=device_id), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        producer = program.deploy_full(worker, inputs, built=built, build_dir=work / "layer2")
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
            _reject_c1_writers(worker, work, lease.pool)
            roots = native["selection_sources"]
            retained_tensor = roots[0].tensor()
            downstream.incoming["resident"] = native
            submit = worker._submit_locked

            def check_read(*args, **kwargs):
                # Cross-batch L3 uses the original eight full Scan roots and the producer's GM home.
                assert lease.state == "reading" and len(roots) == 8
                assert all(a is b for a, b in zip(lease.roots, roots, strict=True))
                assert lease.pool is native["pool"] is native["home_tensors"][0]
                root = args[1]
                assert (root.tensor_count(), root.scalar_count()) == (1979, 0)
                assert root.tensor(360) == lease.pool
                for index, ep in enumerate(roots):
                    assert ep.nbytes == 2052 and root.tensor(1971 + index).buffer.identity == ep.address.identity
                with pytest.raises(ValueError, match="busy"):
                    lease.release()
                with patch.object(worker, "copy_to", side_effect=AssertionError("retained write reached H2D")):
                    with pytest.raises(ValueError, match="overlaps retained"):
                        program.upload(worker, roots[0].address, bytes(roots[0].nbytes))
                with pytest.raises(ValueError, match="overlaps retained"):
                    program.check_pool(worker, vars(inputs))
                return submit(*args, **kwargs)

            with patch.object(worker, "_submit_locked", side_effect=check_read) as reader_submit:
                result = successor.deploy_reuse(
                    worker,
                    downstream,
                    built=successor.build_reuse(build_dir=work / "layer3"),
                    build_dir=work / "layer3",
                    global_offset=producer.next_global_offset,
                )
            try:
                reader_submit.assert_called_once()
                actual = collect(worker, result, expected_l3, specs=successor_golden.fields(result, expected_l3))
                assert all(item["passed"] for item in successor_golden.check(actual, expected_l3).values())
                assert lease.state == "released" and result.completion.finalized
                assert all(root.address.identity not in worker._fixed_allocations for root in roots)
                program.check_pool(worker, vars(inputs))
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


@pytest.mark.parametrize(
    "case,remap",
    [
        *(pytest.param(case, False, id=case) for case in ("with_engram", "cross_page_top512")),
        pytest.param("l2_c2_full", True, id="remapped"),
    ],
)
def test_variant(case, remap, tmp_path, st_platform, st_device_ids, monkeypatch, request):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    if remap or os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    options = dict(platform=st_platform, device_id=st_device_ids[0], chip_level=requested_chip_level(request))
    run_case(case, tmp_path, remap=remap, **options)


def test_delayed_index_writer(request, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("DSV41_NATIVE_EXPORT_ROOT", str(tmp_path / "delayed_index_writer" / "native"))
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
    monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
    if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
        monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    evidence = run_case(
        "l2_c2_full",
        tmp_path / "delayed_index_writer",
        platform=st_platform,
        device_id=st_device_ids[0],
        chip_level=requested_chip_level(request),
        publish_delay_iters=8_388_608,
    )
    assert evidence["sync_checked"] and evidence["functional"]["indexer"]["cache_targets"] == 128


def test_scan_attention_replay_and_rebind(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_rebind(
        tmp_path, platform=st_platform, device_id=st_device_ids[0], change="sink-and-visible", monkeypatch=monkeypatch
    )


def test_scan_attention_replay_changed_input_fresh(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_rebind(tmp_path, platform=st_platform, device_id=st_device_ids[0], change="x", monkeypatch=monkeypatch)


def test_l2_cross_batch_selection_lease(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    monkeypatch.setenv("DSV41_RUN_ROOT", str(tmp_path))
    run_cross_batch(tmp_path, platform=st_platform, device_id=st_device_ids[0])


@pytest.mark.parametrize("stage", ["q", "scan", "attention"])
def test_invalid_placement(stage):
    sample = dict(options=dict(index_ratio=2, index_start=1), index=dict(history=((), ())))
    with pytest.raises(ValueError, match=f"{stage} requires explicit placement rows"):
        program.plan_layout(sample, {stage: None})


def test_conflicting_scan_placement():
    sample = dict(options=dict(index_ratio=2, index_start=1), index=dict(history=((), ())))
    cores = tuple(physical_core_id(i) for i in range(CORES))
    with pytest.raises(ValueError, match="explicit Scan placement differs"):
        program.plan_layout(sample, dict(q=cores, scan=(113, *cores[1:113], 0, *cores[114:])))


def test_full_batch_rollback(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = golden.make_inputs("l2_c2_full")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        baseline = set(worker._fixed_allocations)
        failure = OSError("injected after MLA allocation")
        with (
            patch.object(program.compressor, "bind_c2_fields", side_effect=failure) as inject,
            patch.object(worker, "_submit_locked", side_effect=AssertionError("unprepared C2 submission")),
            pytest.raises(OSError) as caught,
        ):
            program.deploy_full(worker, inputs, built=None, build_dir=tmp_path)
        inject.assert_called_once()
        assert caught.value is failure and set(worker._fixed_allocations) == baseline


@pytest.mark.parametrize("fault", ["reclamation", "registration"])
def test_swa_quarantine_blocks_c2(fault, tmp_path, st_platform, st_device_ids, monkeypatch):
    """Both C2 entry points must honor an unresolved SWA cleanup on the same Worker."""
    from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program as swa  # noqa: PLC0415

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    sample = golden.make_inputs("l2_c2_full")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        handle = object()
        batch = Mock()
        if fault == "reclamation":
            batch.close.side_effect = TimeoutError("SWA close")
        with patch.object(worker, "unregister", side_effect=RuntimeError("SWA unregister")) as unregister:
            swa.release(SimpleNamespace(worker=worker, batch=batch), handle, failed=True)
            batch.close.assert_called_once()
            if fault == "reclamation":
                unregister.assert_not_called()
                assert not getattr(worker, "_dsv41_lost_registration", ())
            else:
                unregister.assert_called_once_with(handle)
                assert worker._dsv41_lost_registration == [(handle, "RuntimeError", "SWA unregister")]
        assert program.reclamation_pending(worker) == (fault == "reclamation")
        assert program.quarantined(worker)
        # Rejection precedes all new transfers, registrations and Run submissions.
        with (
            patch.object(worker, "copy_to", side_effect=AssertionError("quarantined upload")),
            patch.object(worker, "register", side_effect=AssertionError("quarantined registration")),
            patch.object(worker, "_submit_locked", side_effect=AssertionError("quarantined submission")),
        ):
            with pytest.raises(RuntimeError, match=f"{fault} requires Worker teardown"):
                program.deploy_full(worker, sample, built=None, build_dir=tmp_path)
            with pytest.raises(RuntimeError, match=f"{fault} requires Worker teardown"):
                successor.deploy_reuse(worker, {}, built=None, build_dir=tmp_path)
        assert not worker._fixed_allocations
