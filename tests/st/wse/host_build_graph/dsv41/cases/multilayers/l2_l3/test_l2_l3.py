# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the two independent resident Runs and their acceptance boundary."""

import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_predecessor import (
    direct_profile,
    export_layer,
    target_fingerprint,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import native_span
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.test_l2_c2_full import fields
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden as reader_golden
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l2_l3 import golden, inputs
from tests.st.wse.host_build_graph.dsv41.multilayers.l2_l3 import program as pair
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

# ── Execution ─────────────────────────

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.fixture
def wse_chain_worker(st_platform, st_device_ids, tmp_path, monkeypatch):
    if "DSV41_FIXTURES" not in os.environ:
        monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        assert worker.device_memory().get_base_addr(coreid=119).nbytes > 0
        yield worker


@pytest.fixture
def resident(request, tmp_path, wse_chain_worker, st_device_ids):
    worker = wse_chain_worker
    device = st_device_ids[0]
    profile, topology = direct_profile(worker, device)
    checkout = next(p for p in Path(__file__).resolve().parents if (p / "CLAUDE.md").is_file())
    samples, expected = inputs.make_inputs()
    target = reader_golden.reference(samples[3])
    root = tmp_path / "build"
    built = {2: pair.full.build_full(build_dir=root / "l2"), 3: pair.reuse.build_reuse(build_dir=root / "l3")}
    config = CallConfig()
    config.enable_chip_swimlane = requested_chip_level(request)
    config.enable_dep_gen = True

    def run(name, accept):
        work = tmp_path / name
        work.mkdir()
        config.output_prefix = str(work / "capture")

        def publish(producer):
            manifest = export_layer(
                producer,
                work / "producer",
                layer=2,
                case="l2_c2_full",
                fields=fields(producer, expected),
                expected=expected,
                profile=profile,
                topology=topology,
                target=target_fingerprint(checkout),
                provenance=samples[2].incoming.get("provenance", ()),
            )
            return accept(producer, manifest)

        return pair.deploy(
            worker, samples, built=built, build_dir=root, device_ids=(device,), config=config, accept=publish
        )

    return run, samples, expected, target


def test_l2_selection_resident_l3(resident, wse_chain_worker):
    worker = wse_chain_worker
    run, samples, expected, target = resident
    observed = {}

    def accept(producer, manifest):
        with pytest.raises(ValueError, match="overlaps retained"):
            pair.full.check_pool(worker, vars(samples[2]))
        observed["regions"] = golden.handoff_regions(producer)
        golden.reject_overwrite(worker, observed["regions"])
        observed.update(endpoints=golden.selection(producer, expected), manifest=manifest)
        return manifest

    wait = pair.SramBinding.wait
    waiting = []

    def check_fence(batch, handle, timeout=None):
        if observed:
            waiting.append(handle)
            assert not handle.finalized
            golden.reject_overwrite(worker, observed["regions"])
        wait(batch, handle, timeout=timeout)

    with (
        patch.object(pair.SramBinding, "wait", check_fence),
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
    ):
        chain = run("resident", accept)
    try:
        producer, reader = chain.layers.values()
        assert producer.batch is reader.batch is chain.batch
        assert len(producer.runs) == len(reader.runs) == 1
        assert producer.completion is not reader.completion
        assert waiting == [reader.completion]
        golden.check_entries(producer, reader, [call.args[1] for call in submit.call_args_list])
        golden.check_reader(worker, reader, target)
        golden.reject_overwrite(worker, observed["regions"])
        assert golden.selection(producer, expected) == observed["endpoints"]
        with pytest.raises(ValueError, match="unused acceptance"):
            pair.full.require_acceptance(producer, observed["manifest"])
    finally:
        chain.close()
    golden.check_released(worker, observed["regions"])
    pair.full.check_pool(worker, vars(samples[2]))


def test_reject_stale_acceptance(resident, wse_chain_worker):
    run, samples, _, _ = resident
    previous = {}

    def swap_pages(producer, manifest):
        table = producer.table
        assert table.size == 2 and table[0] != table[1]
        previous.update(manifest=manifest, endpoints=golden.handoff_regions(producer), roots=producer.roots["C2.root"])
        producer.table = table[::-1].copy()
        return manifest

    def replay(producer, manifest):
        regions = golden.handoff_regions(producer)
        assert regions[0][0].base == previous["endpoints"][0][0].base
        for current, old in zip(producer.roots["C2.root"], previous["roots"], strict=True):
            assert native_span(current) == native_span(old)
            assert current.buffer.identity != old.buffer.identity
        assert manifest["run_id"] != previous["manifest"]["run_id"]
        return previous["manifest"]

    with patch.object(pair.reuse, "submit_reuse", side_effect=AssertionError("unaccepted L3")) as submit:
        for name, callback, error in (
            ("swapped", swap_pages, "cache page table differs"),
            ("replay", replay, "unused acceptance"),
        ):
            with pytest.raises(ValueError, match=error):
                run(name, callback)
            submit.assert_not_called()
            assert not wse_chain_worker._fixed_allocations
            pair.full.check_pool(wse_chain_worker, vars(samples[2]))


def test_same_core_substitution_external_guard(resident, wse_chain_worker):
    """Record the known acceptance gap and prevent any dispatch with the substituted FA head."""
    run, _, expected, _ = resident
    prepare, launch = pair.reuse.prepare_c2, pair.SramBinding.launch
    entered = []
    replacements = []

    def substitute(reader, inputs, scan, main):
        # The eight selection roots stay intact. Only token 0, half 0, lane 1 changes allocation.
        heads = list(scan)
        original = heads[1]
        assert original.core == 6 and original.nbytes == 2052
        with pytest.raises(ValueError):
            replace(original, address=original.address + 4)
        memory = reader.worker.device_memory()
        fresh = memory.alloc_local((original.core,), shape=(2052,), dtype=DataType.UINT8)
        reader.batch.callback(memory.free_local, fresh)
        heads[1] = replace(original, address=fresh[0])
        assert fresh[0].identity != original.address.identity
        replacements.append(fresh[0].identity)
        return prepare(reader, inputs, scan=tuple(heads), main=main)

    def guard(batch, entry, args, *rest, **kwargs):
        entered.append(args.tensor_count())
        if len(entered) > 1:
            assert args.tensor(1975).buffer.identity == replacements[0]
            raise RuntimeError("external guard stopped L3")
        return launch(batch, entry, args, *rest, **kwargs)

    def accept(producer, manifest):
        golden.selection(producer, expected)
        return manifest

    with (
        patch.object(pair.reuse, "prepare_c2", substitute),
        patch.object(pair.SramBinding, "launch", guard),
        patch.object(wse_chain_worker, "_submit_locked", wraps=wse_chain_worker._submit_locked) as submit,
        pytest.raises(RuntimeError, match="external guard stopped L3"),
    ):
        run("wrong-head", accept)
    assert entered == [2157, 1983]
    submit.assert_called_once()
    assert not wse_chain_worker._fixed_allocations


@pytest.mark.parametrize("layer", [2, 3])
def test_wait_failure(resident, wse_chain_worker, layer):
    """Inject an error at the Host fence after actual device reclamation."""
    run, samples, _, _ = resident
    wait = pair.SramBinding.wait
    waited = []
    accepted = []

    def fail_at_fence(batch, handle, timeout=None):
        wait(batch, handle, timeout=timeout)
        assert handle.finalized
        waited.append(handle)
        if len(waited) == layer - 1:
            raise TimeoutError("injected terminal wait failure")

    def accept(producer, manifest):
        accepted.append(producer.stages["scan_attention"])
        return manifest

    with (
        patch.object(pair.SramBinding, "wait", fail_at_fence),
        patch.object(wse_chain_worker, "unregister", wraps=wse_chain_worker.unregister) as unregister,
        pytest.raises(TimeoutError, match="injected terminal wait failure"),
    ):
        run("failure", accept)
    assert len(waited) == layer - 1
    assert len(accepted) == layer - 2
    if accepted:
        assert accepted[0].exported is accepted[0].receipt is not None
    assert unregister.call_count == 2
    assert unregister.call_args_list[0].args[0] is not unregister.call_args_list[1].args[0]
    assert not wse_chain_worker._fixed_allocations
    pair.full.check_pool(wse_chain_worker, vars(samples[2]))


def _check_quarantined(worker, run):
    from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program as swa  # noqa: PLC0415

    # A second pair must fail during preparation, before any upload, registration or submission.
    with (
        patch.object(worker, "copy_to", side_effect=AssertionError("quarantined upload")),
        patch.object(worker, "register", side_effect=AssertionError("quarantined registration")),
        patch.object(worker, "_submit_locked", side_effect=AssertionError("quarantined submission")),
    ):
        with pytest.raises(RuntimeError, match="teardown"):
            run("quarantined", lambda *_: pytest.fail("quarantined acceptance"))
        # SWA checks the same Worker before it inspects the request or builds a new batch.
        with pytest.raises(RuntimeError, match="teardown"):
            swa.prepare(worker, {}, built=None)


@pytest.mark.parametrize("layer", [2, 3])
def test_unconfirmed_wait(resident, wse_chain_worker, layer):
    """Withhold both application waits on a real submission and verify isolation before drain."""
    worker = wse_chain_worker
    run, _, _, _ = resident
    accepted = []
    pending = []
    wait = pair.SramBinding.wait

    def accept(producer, manifest):
        accepted.append(producer.stages["scan_attention"])
        return manifest

    def interrupt(batch, handle, timeout=None):
        if len(accepted) != layer - 2:
            return wait(batch, handle, timeout=timeout)
        assert timeout == 1200 and not handle.finalized
        pending.append((batch, handle))
        with patch.object(worker, "_wait_run_handle", return_value=False) as fence:
            try:
                wait(batch, handle, timeout=timeout)
            finally:
                fence.assert_called_once()

    with (
        patch.object(pair.SramBinding, "wait", interrupt),
        patch.object(worker, "unregister", wraps=worker.unregister) as unregister,
        pytest.raises(TimeoutError, match="RunHandle.wait"),
    ):
        run("unconfirmed", accept)

    assert len(pending) == 2 and pending[0] == pending[1]
    batch, handle = pending[0]
    assert not handle.finalized and worker._fixed_allocations
    assert pair.full.reclamation_pending(worker)
    assert worker._dsv41_pending is not None
    assert not getattr(worker, "_dsv41_lost_registration", ())
    assert unregister.call_count == len(accepted) == layer - 2
    if accepted:
        assert accepted[0].exported is accepted[0].receipt is not None
    with pytest.raises(RuntimeError, match="unconfirmed"):
        batch.close()
    with pytest.raises(RuntimeError, match="teardown"):
        pair.full.preflight(worker, ())
    _check_quarantined(worker, run)
    with pytest.raises(RuntimeError, match="unconfirmed"), pair.SramBinding(worker):
        pytest.fail("a new batch replaced an unconfirmed reader")
    # The test owns final drain after the application has propagated its error.
    handle.wait(timeout=1200)
    assert handle.finalized and worker._fixed_allocations
    assert pair.full.reclamation_pending(worker)
    worker.close()
    assert not worker._fixed_allocations


def test_unconfirmed_registration(resident, wse_chain_worker):
    """Lose the first unregister acknowledgement after actual device completion."""
    worker = wse_chain_worker
    run, _, _, _ = resident
    unregister = worker.unregister
    attempted = []

    def lose_ack(handle):
        attempted.append(handle)
        unregister(handle)
        if len(attempted) == 1:
            raise RuntimeError("injected unregister acknowledgement loss")

    def reject_acceptance(*args):
        pytest.fail("unconfirmed producer registration reached acceptance")

    with (
        patch.object(worker, "unregister", lose_ack),
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        pytest.raises(RuntimeError, match="injected unregister acknowledgement loss"),
    ):
        run("unregister", reject_acceptance)
    assert submit.call_count == 1
    assert len(attempted) == 2 and attempted[0] is not attempted[1]
    assert not worker._fixed_allocations
    assert pair.full.quarantined(worker) and not pair.full.reclamation_pending(worker)
    assert worker._dsv41_lost_registration == [
        (attempted[0], "RuntimeError", "injected unregister acknowledgement loss")
    ]
    with pytest.raises(RuntimeError, match="registration requires Worker teardown"):
        pair.full.preflight(worker, ())
    _check_quarantined(worker, run)
