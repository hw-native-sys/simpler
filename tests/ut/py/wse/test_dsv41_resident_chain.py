# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The three layer views describe one submission and one terminal fence."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler.device_memory import FixedDeviceMemory
from simpler.task_interface import CallConfig, RunPreparationRefused
from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import resident_layer_graphs
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import test_l20_l24_l25 as runner
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.multilayers.decode_dspark import program as decode
from tests.st.wse.host_build_graph.dsv41.multilayers.l0_l39 import program as backbone
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program as chain


def test_resident_graph_checks_wo_variant_and_direct_cache_edges():
    tasks, edges = [], []

    def edge(source, target):
        if target.endswith(":221"):
            for rank in range(32):
                edges.append(
                    dict(
                        pred=source,
                        succ=target,
                        source="tensormap",
                        tensor_id=f"{source}/{rank}",
                        producer_shape=[136],
                        consumer_shape=[136],
                        producer_start_offset="0",
                        consumer_start_offset="0",
                        consumer_dtype="UINT8",
                        consumer_strides=[1],
                        producer_strides=[1],
                    )
                )
        else:
            edges.append(dict(pred=source, succ=target, source="explicit" if source[:2] == target[:2] else "tensormap"))

    for layer in (25, 24, 20):
        variants = {14: 246, 238: 252, 244: 245}
        if layer == 20:
            variants[101] = 247
        branches = [(201, 1, 14, 17, 216, 134, 101, 136), (201, 229, 18, 20, 221, 134)]
        if layer != 25:
            branches.append((201, 60, 138, 134) if layer == 20 else (201, 138, 134))
        for kernel in {k for branch in branches for k in branch}:
            tasks.append(dict(task_id=f"{layer}:{kernel}", kernel_ids=[variants.get(kernel, kernel)]))
        for branch in branches:
            for a, b in zip(branch[:-1], branch[1:], strict=True):
                edge(f"{layer}:{a}", f"{layer}:{b}")
    edge("20:136", "24:201")
    edge("24:136", "25:201")
    edge("20:60", "24:138")
    edge("20:138", "24:138")
    edge("24:138", "25:134")
    doc = dict(runtime="host_build_graph", tasks=tasks, edges=edges)
    assert set(resident_layer_graphs(doc)) == {20, 24, 25}
    with pytest.raises(AssertionError, match="missing resident edge"):
        resident_layer_graphs(dict(doc, edges=edges[:-1]))
    with pytest.raises(AssertionError, match="inferred from data"):
        resident_layer_graphs(dict(doc, edges=[*edges[:-1], dict(edges[-1], source="explicit")]))
    next(t for t in tasks if t["task_id"] == "20:101")["kernel_ids"] = [101]
    with pytest.raises(AssertionError, match="wrong WO-A"):
        resident_layer_graphs(doc)


@pytest.fixture
def kernel_build(monkeypatch, tmp_path):
    # Exercise the real selectors and native signatures without compiling device code.
    def compile_incore(compiler, source, **kwargs):
        flags = compiler._sim_incore_compile_flags(kwargs.get("core_type", ""))
        return f"{source} {flags}".encode()

    monkeypatch.setattr(chain.KernelCompiler, "__init__", lambda self, platform: None)
    monkeypatch.setattr(chain.KernelCompiler, "_sim_incore_compile_flags", lambda self, core_type: [])
    monkeypatch.setattr(chain.KernelCompiler, "get_orchestration_include_dirs", lambda self, runtime: [])
    monkeypatch.setattr(chain.KernelCompiler, "compile_incore", compile_incore)
    return tmp_path


def test_chain_rejects_missing_compensated_projection_before_preparing_inputs(kernel_build):
    built = chain.build(build_dir=kernel_build)
    missing = replace(built, children=tuple(pair for pair in built.children if pair[0] != 247))
    with pytest.raises(ValueError, match="247"):
        chain.deploy(_worker(), {20: {}, 24: {}, 25: {}}, built=missing, build_dir=None)


def test_reject_full_chain_with_single_layer_kernels(kernel_build):
    built = chain.build(build_dir=kernel_build, single=True)
    with pytest.raises(ValueError, match="missing .*101"):
        chain.deploy(_worker(), {20: {}, 24: {}, 25: {}}, built=built, build_dir=None)


def test_chain_rejects_swapped_wo_before_registration(kernel_build):
    built = chain.build(build_dir=kernel_build)
    cores = dict(built.children)
    cores[101], cores[247] = cores[247], cores[101]
    worker = _worker()
    with pytest.raises(ValueError, match="K101"):
        chain.deploy(
            worker, {20: {}, 24: {}, 25: {}}, built=replace(built, children=tuple(cores.items())), build_dir=None
        )
    worker.register.assert_not_called()


@pytest.mark.parametrize("a,b", [(101, 247), (17, 137), (130, 249), (132, 250), (134, 251), (245, 248)])
def test_backbone_rejects_same_abi_swap_at_build(kernel_build, monkeypatch, a, b):
    build = backbone.ProgramKernels.build

    def swap(children, variants, compiled):
        cores = dict(children)
        left, right = cores[a], cores[b]
        assert left.sig_count == right.sig_count
        assert all(left.sig(i) == right.sig(i) for i in range(left.sig_count))
        cores[a], cores[b] = right, left
        return build(list(cores.items()), variants, compiled)

    monkeypatch.setattr(backbone.ProgramKernels, "build", staticmethod(swap))
    with pytest.raises(ValueError, match=f"K{a}"):
        backbone._children(kernel_build, tuple(backbone.VARIANTS.values()), capture=False, lookup=False)


def _shifted_placement(shift):
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    return tuple(cores[(owner + shift) % CORES] for owner in range(CORES))


def test_remapped_collectives_have_one_membership_per_cross_device_slot():
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    layouts = {
        n: {"wo_projection": tuple(cores[(7 * owner + n) % CORES] for owner in range(CORES))} for n in (20, 24, 25)
    }
    groups = chain._tail_groups(chain._layer_placements(layouts))
    assert groups == {20: (6, 3), 24: (5, 3), 25: (1, 3)}
    same = list(layouts[20]["wo_projection"])
    same[0], same[1] = same[1], same[0]
    layouts[25]["wo_projection"] = tuple(same)
    groups = chain._tail_groups(layouts)
    assert groups[25] == groups[20] != groups[24]


def test_same_layer_wo_and_hc_share_a_single_use_group():
    placements = {}
    for start, layer in enumerate((20, 24, 25), 1):
        shifted = _shifted_placement(start)
        reordered = list(shifted)
        reordered[0], reordered[1] = reordered[1], reordered[0]
        placements[layer] = {"wo_projection": shifted, "hc_ffn": tuple(reordered)}
    groups = chain._tail_groups(chain._layer_placements(placements))
    assert groups == {20: (6, 6), 24: (5, 5), 25: (1, 1)}


def test_reject_excess_group_memberships_before_preparing_layers():
    placements = {
        n: {"wo_projection": _shifted_placement(j), "hc_ffn": _shifted_placement(j + 3)}
        for j, n in enumerate((20, 24, 25), start=1)
    }
    worker = _worker()
    with pytest.raises(ValueError, match="available cross-Device Groups"):
        chain.deploy(worker, dict.fromkeys(placements), built={}, build_dir=None, stage_placements=placements)
    assert not worker.mock_calls


@dataclass
class Sample:
    remote_expert_outputs: object = None


def _worker():
    worker = Mock(level=2, _config=dict(platform="wsesim", runtime="host_build_graph", device_id=0))
    worker.device_memory.return_value = Mock(spec=FixedDeviceMemory)
    worker._submission_lease.side_effect = nullcontext
    worker._source_context_failed = False
    worker._dsv41_pending = None
    worker._dsv41_lost_registration = []
    return worker


def _case(monkeypatch, tmp_path, worker):
    samples = {n: Sample() for n in (20, 24, 25)}
    monkeypatch.setattr(runner.context_1k, "make_inputs", lambda _: samples)
    monkeypatch.setattr(
        runner.context_1k, "evaluate_chain", lambda _: ({"l20_candidate_blocks": None}, dict.fromkeys(samples))
    )
    monkeypatch.setattr(runner, "candidate_pool", lambda _: None)
    return runner.run_with_worker(worker, "l20_l24_l25", tmp_path, built={})


@pytest.mark.parametrize("failure", ["arguments", "trace"])
def test_failed_deployment_audit_releases_worker(monkeypatch, tmp_path, failure):
    worker = _worker()
    released = Mock()
    bindings = []

    def deploy(*args, **kwargs):
        with SramBinding(worker) as batch:
            batch.callback(released)
        binding = Mock(close=Mock(wraps=batch.close))
        bindings.append(binding)
        return binding

    monkeypatch.setattr(chain, "deploy", deploy)
    audit = Mock(side_effect=AssertionError("bad trace") if failure == "arguments" else None)
    monkeypatch.setattr(runner, "audit_layer_arguments", audit)
    events = SimpleNamespace(failed=["bad trace"] if failure == "trace" else [])
    monkeypatch.setattr(runner.measurement, "collect", lambda *args, **kwargs: nullcontext(events))
    for attempt in (1, 2):
        with pytest.raises(AssertionError, match="bad trace"), _case(monkeypatch, tmp_path, worker):
            pytest.fail("invalid trace reached the caller")
        bindings[-1].close.assert_called_once_with()
        assert audit.call_count == released.call_count == attempt
        with SramBinding(worker) as retry:
            pass
        retry.close()


def test_golden_failure_follows_controls_and_cleanup(monkeypatch, tmp_path):
    events = []
    binding = Mock()

    def deploy(worker, inputs, work, cleanup, **kwargs):
        cleanup.callback(events.append, "release")
        return binding, {}

    monkeypatch.setattr(runner, "_deploy_chain", deploy)
    monkeypatch.setattr(runner, "_audit", Mock(return_value={"bad_golden": {"passed": False}}))
    with pytest.raises(AssertionError, match="bad_golden"), _case(monkeypatch, tmp_path, Mock()) as result:
        assert result[0] is binding
        events.append("controls")
    assert events == ["controls", "release"]


def _check_decode_rejected(worker, reason):
    pending = worker._dsv41_pending
    lost = worker._dsv41_lost_registration.copy()
    calls = worker.mock_calls.copy()
    with pytest.raises(RuntimeError, match=f"{reason} requires Worker teardown"):
        decode.run(worker, None, [], {}, build_dir=None)
    assert worker.mock_calls == calls
    assert worker._dsv41_pending is pending
    assert worker._dsv41_lost_registration == lost


def _prepared_chain(worker, batch):
    """Use three different Combine generations and only the producer's candidate rows."""
    model = chain.Chain(worker, 0, 1016, False)
    model.pool = Endpoint(SimpleNamespace(nbytes=1024 * 320), 1024 * 320, 0, 0, 0)

    def rows(n, name, cores, size):
        for c in cores:
            model.rows[n, name, c] = Endpoint(SimpleNamespace(nbytes=size), size, 0, c, 0)

    for n in (20, 24, 25):
        rows(n, "Combine.x", chain.DENSE, 4096)
        rows(n, "Combine.pre_mix", chain.DENSE, 128)
    for n in (20, 24):
        rows(n, "C1.fa", chain.FA, 2052)
    rows(20, "C1.candidate", chain.CORES, 8196)
    rows(20, "Cache.split_k", range(8), 65536)
    rows(20, "Cache.split_s", range(8), 4096)
    rows(20, "Cache.split_pages", range(8), 32)
    binding = chain.full.Binding(worker, batch, model.args, {}, model.budgets, (b"", []))
    binding.model = model
    chain.bind_history(binding, upload=Mock(), pool=Mock(), updates=(object(),))
    return binding


def test_activation_handoff_requires_original_combine(monkeypatch):
    worker = _worker()
    with SramBinding(worker) as batch:
        binding = _prepared_chain(worker, batch)
        for n in (20, 24):
            previous = binding.layers[n]
            resident = chain._resident(previous)
            for name in ("x", "pre_mix"):
                source = resident[name]
                assert source["completion"] is previous
                assert source["endpoints"] is previous.outputs[name]
                for core, endpoint in zip(chain.DENSE, source["endpoints"], strict=True):
                    assert endpoint is binding.model.rows[n, f"Combine.{name}", core]
                with monkeypatch.context() as change:
                    change.setitem(previous.outputs, name, source["endpoints"][::-1])
                    with pytest.raises(ValueError, match="original Combine"):
                        chain._resident(previous)
            with monkeypatch.context() as change:
                change.setattr(previous, "batch", object())
                with pytest.raises(ValueError, match="original Combine"):
                    chain._resident(previous)
    batch.close()


def test_pending_candidates_are_batch_local(monkeypatch):
    worker = _worker()
    with SramBinding(worker) as batch:
        binding = _prepared_chain(worker, batch)
        chain.verify_history(binding)
        consumer = binding.layers[24]
        with monkeypatch.context() as change:
            change.setattr(consumer, "batch", object())
            with pytest.raises(ValueError, match="producer batch"):
                chain.verify_history(binding)
        for name in ("index_cache", "cand_pool"):
            with monkeypatch.context() as change:
                change.setitem(consumer.resident_inputs, name, {})
                with pytest.raises(ValueError, match="pending candidates"):
                    chain.verify_history(binding)
        with monkeypatch.context() as change:
            change.setitem(consumer.resident_inputs, "start", 0)
            with pytest.raises(ValueError, match="rescan history"):
                chain.verify_history(binding)
        for key in ("split_k", "split_s", "split_pages"):
            with monkeypatch.context() as change:
                change.setitem(consumer.resident_inputs["index_cache"], key, ())
                with pytest.raises(ValueError, match="index cache"):
                    chain.verify_history(binding)
        with monkeypatch.context() as change:
            source = binding.layers[20].outputs["selection_fa"]
            change.setitem(binding.layers[25].resident_inputs, "selection_fa", source)
            with pytest.raises(ValueError, match="L24 selection"):
                chain.verify_history(binding)
    batch.close()


@pytest.mark.parametrize(
    ("failure", "confirmed", "submitted"),
    [
        (None, True, True),
        ("submit", True, False),
        ("wait", True, True),
        ("unconfirmed", False, True),
        ("lost acknowledgement", False, False),
        ("cleanup pending", False, True),
    ],
    ids=["None", "submit", "wait", "unconfirmed", "lost-ack", "pending-cleanup"],
)
def test_shared_fence(monkeypatch, failure, confirmed, submitted):
    worker = _worker()
    release = Mock()
    with SramBinding(worker) as batch:
        batch.callback(release)
        binding = _prepared_chain(worker, batch)
    config = CallConfig()
    run = Mock(finalized=False, _cleanup_published=False, _finalization_abandoned=False)
    monkeypatch.setattr(chain.full, "ChipCallable", Mock())
    events = []
    publication = binding.publication
    upload = publication.upload
    cache = binding.stages["cache"]
    finish = Mock(wraps=cache["finish_updates"])
    monkeypatch.setitem(cache, "finish_updates", finish)

    def submit(handle, args, selected, *, before_l2_launch):
        events.append("launch")
        assert (handle, args, selected) == (worker.register.return_value, binding.args, config)
        before_l2_launch(set(), {})
        upload.assert_called_once_with()
        assert publication.phase == "writing"
        publication.pool.begin.assert_called_once_with(worker, 0, publication.updates)
        publication.pool.complete.assert_not_called()
        if failure == "submit":
            raise RunPreparationRefused("submit")
        if failure == "lost acknowledgement":
            raise RuntimeError(failure)
        return run

    def wait(*, timeout):
        events.append("wait")
        assert publication.phase == "submitted"
        release.assert_not_called()
        finish.assert_not_called()
        assert binding.completion is None
        assert all(layer.completion is None for layer in binding.layers.values())
        run.finalized = True
        if failure == "unconfirmed":
            raise RunReclamationUnconfirmed(RuntimeError("unconfirmed"))
        run._cleanup_published = confirmed
        if failure:
            raise RuntimeError(failure)

    worker._submit_locked.side_effect = submit
    run.wait.side_effect = wait
    if failure:
        error = {"submit": RunPreparationRefused, "unconfirmed": RunReclamationUnconfirmed}.get(failure, RuntimeError)
        message = "retained" if failure == "unconfirmed" else failure
        with pytest.raises(error, match=message) as caught:
            chain.full.execute(binding, config)
        assert binding.completion is None
        assert all(layer.completion is None for layer in binding.layers.values())
        finish.assert_called_once_with(run if submitted else None, caught.value, confirmed=confirmed)
        if confirmed:
            publication.pool.complete.assert_called_once_with(worker, revision=0, error=caught.value)
        else:
            publication.pool.complete.assert_not_called()
        with pytest.raises(ValueError, match="closed C1 history"):
            chain.verify_history(binding)
        if not confirmed:
            assert publication.phase == "quarantined"
            assert worker._dsv41_pending is not None
            _check_decode_rejected(worker, "reclamation")
            assert not worker._dsv41_lost_registration
            release.assert_not_called()
            with pytest.raises(RuntimeError, match="unconfirmed"), SramBinding(worker):
                pytest.fail("unconfirmed chain released the worker")
        else:
            assert publication.phase == "aborted"
            release.assert_called_once_with()
            with SramBinding(worker) as retry:
                pass
            retry.close()
    else:
        chain.full.execute(binding, config)
        finish.assert_called_once_with(run)
        publication.pool.complete.assert_called_once_with(worker, revision=0, error=None)
        assert publication.phase == "complete"
        assert binding.completion is run
        chain.verify_history(binding)
        for layer in binding.layers.values():
            assert layer.completion is run
            assert layer.resident_inputs["completion"] is run
        for core, endpoint in zip(chain.FA, chain.selection(binding, 25), strict=True):
            assert endpoint is binding.model.rows[24, "C1.fa", core]
            assert endpoint is not binding.model.rows[20, "C1.fa", core]
        release.assert_not_called()
        binding.close()
        release.assert_called_once_with()
        with pytest.raises(ValueError, match="closed C1 history"):
            chain.verify_history(binding)
    if confirmed:
        assert worker._dsv41_pending is None
        worker.unregister.assert_called_once_with(worker.register.return_value)
    else:
        worker.unregister.assert_not_called()
    assert events == (["launch", "wait"] if submitted else ["launch"])
    worker._submit_locked.assert_called_once()


@pytest.mark.parametrize("failure", ["reclamation", "registration"])
def test_chain_rejects_unsettled_worker(failure):
    worker = _worker()
    handle = object()
    if failure == "reclamation":
        worker._dsv41_pending = (object(), handle)
    else:
        worker._dsv41_lost_registration = [(handle, "RuntimeError", "foreign registration")]
    pending = worker._dsv41_pending
    lost = worker._dsv41_lost_registration.copy()
    with pytest.raises(RuntimeError, match=f"{failure} requires Worker teardown"):
        chain.deploy(worker, {}, built={}, build_dir=None)
    assert not worker.mock_calls
    assert worker._dsv41_pending is pending
    assert worker._dsv41_lost_registration == lost


@pytest.mark.parametrize("additional_failure", [None, "wait", "close"])
def test_unregister_failure_blocks_reuse(monkeypatch, additional_failure):
    worker = _worker()
    released = Mock(side_effect=RuntimeError("close failed") if additional_failure == "close" else None)
    with SramBinding(worker) as batch:
        batch.callback(released)
        binding = _prepared_chain(worker, batch)
    monkeypatch.setattr(chain.full, "ChipCallable", Mock())
    run = Mock(finalized=True, _cleanup_published=True, _finalization_abandoned=False)
    worker._submit_locked.return_value = run
    wait_error = RuntimeError("wait failed")
    unregister_error = RuntimeError("unregister failed")
    if additional_failure == "wait":
        run.wait.side_effect = wait_error
    worker.unregister.side_effect = unregister_error
    with pytest.raises(RuntimeError) as caught:
        chain.full.execute(binding, CallConfig())
    assert caught.value is (wait_error if additional_failure == "wait" else unregister_error)
    assert binding.completion is None
    released.assert_called_once_with()
    assert (worker._dsv41_pending is not None) == (additional_failure == "close")
    handle = worker.register.return_value
    lost = [(handle, "RuntimeError", "unregister failed")]
    assert worker._dsv41_lost_registration == lost
    reason = "reclamation" if additional_failure == "close" else "registration"
    _check_decode_rejected(worker, reason)
    with pytest.raises(RuntimeError, match=f"{reason} requires Worker teardown"):
        chain.deploy(worker, {}, built={}, build_dir=None)
    assert worker._dsv41_lost_registration == lost
    worker.unregister.assert_called_once_with(handle)
