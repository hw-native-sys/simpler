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
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.graph_dependencies import resident_layer_graphs
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import runner
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, interleaved_owner, physical_core_id
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25.kernels.orchestration import deploy as chain
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25.kernels.orchestration import graph
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration.layout import FIELDS
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration import deploy as retrieval


def test_resident_graph_checks_wo_variant_and_direct_cache_edges():
    tasks, edges = [], []

    def edge(source, target):
        edges.append(dict(pred=source, succ=target, source="explicit"))

    for layer in (25, 24, 20):
        variants = graph.KERNEL_VARIANTS[{20: "c1_full", 24: "c1_reindex", 25: "c1_reuse"}[layer]]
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
    edge("20:60", "25:134")
    doc = dict(runtime="host_build_graph", tasks=tasks, edges=edges)
    assert set(resident_layer_graphs(doc)) == {20, 24, 25}
    with pytest.raises(AssertionError, match="missing explicit resident edge"):
        resident_layer_graphs(dict(doc, edges=edges[:-1]))
    next(t for t in tasks if t["task_id"] == "20:101")["kernel_ids"] = [101]
    with pytest.raises(AssertionError, match="wrong WO-A"):
        resident_layer_graphs(doc)


def _shifted_placement(shift):
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    return tuple(cores[(owner + shift) % CORES] for owner in range(CORES))


def test_remapped_collectives_have_one_membership_per_cross_device_slot():
    cores = tuple(physical_core_id(owner) for owner in range(CORES))
    layouts = {
        n: {"wo_projection": tuple(cores[(7 * owner + n) % CORES] for owner in range(CORES))} for n in (20, 24, 25)
    }
    groups = chain._tail_groups(layouts)
    assert len({wo for wo, _ in groups.values()}) == 3
    assert {hc for _, hc in groups.values()} == {3}
    assert all(wo not in (2, 3, 4, 7) for wo, _ in groups.values())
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
    assert all(wo == hc for wo, hc in groups.values())
    assert {wo for wo, _ in groups.values()} == {6, 5, 1}


def test_reject_excess_group_memberships_before_preparing_layers():
    placements = {
        n: {"wo_projection": _shifted_placement(j), "hc_ffn": _shifted_placement(j + 3)}
        for j, n in enumerate((20, 24, 25), start=1)
    }
    worker = Mock()
    with pytest.raises(ValueError, match="available cross-Device Groups"):
        chain.deploy(worker, dict.fromkeys(placements), built={}, build_dir=None, stage_placements=placements)
    assert not worker.mock_calls


@dataclass
class Sample:
    remote_expert_outputs: object = None


def _case(monkeypatch, tmp_path, worker):
    monkeypatch.setattr(runner.context_1k, "make_inputs", lambda _: {20: Sample()})
    monkeypatch.setattr(runner.context_1k, "evaluate_chain", lambda _: ({"l20_candidate_blocks": None}, {20: None}))
    monkeypatch.setattr(runner, "candidate_pool", lambda _: None)
    return runner.run_with_worker(worker, "test", tmp_path, built={})


def test_failed_deployment_audit_releases_worker(monkeypatch, tmp_path):
    worker = Mock()
    region = storage.Region("retained", (1024,), 256)
    bindings = []

    def deploy(*args, **kwargs):
        held = storage.Reservation(worker, (region,))
        binding = Mock()
        binding.close.side_effect = held.close
        bindings.append(binding)
        return binding

    monkeypatch.setattr(runner.program, "deploy", deploy)
    events = SimpleNamespace(failed=["bad trace"])
    monkeypatch.setattr(runner.measurement, "collect", lambda *args, **kwargs: nullcontext(events))
    for _ in range(2):
        with pytest.raises(AssertionError, match="bad trace"), _case(monkeypatch, tmp_path, worker):
            pytest.fail("invalid trace reached the caller")
        bindings[-1].close.assert_called_once_with()
        storage.preflight(worker, (region,))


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


def test_activation_handoff_requires_original_combine():
    batch = object()
    combine = Mock(batch=batch)
    combine.outputs = {
        name: tuple(
            Endpoint(Mock(nbytes=FIELDS[name][1]), FIELDS[name][1], 0, physical_core_id(interleaved_owner(r)), 0)
            for r in range(80)
        )
        for name in ("x", "pre_mix")
    }
    previous = SimpleNamespace(batch=batch, stages={"combine": combine}, outputs=dict(combine.outputs))
    resident = chain._resident(previous)
    for name, source in resident.items():
        assert source["completion"] is previous
        assert source["endpoints"] is combine.outputs[name]
        previous.outputs[name] = source["endpoints"][::-1]
        with pytest.raises(ValueError, match="original Combine"):
            chain._resident(previous)
        previous.outputs[name] = source["endpoints"]
    previous.batch = object()
    with pytest.raises(ValueError, match="original Combine"):
        chain._resident(previous)


def test_pending_candidates_are_batch_local():
    batch = SimpleNamespace(worker=object())
    scan = Mock(spec=retrieval.Deployment, batch=batch, device_ids=(0,), outputs={"cand_pool": {0: object()}})
    scan.candidate_cache = {}
    scan.frames = {(t, 0): SimpleNamespace(visible=1017 + t) for t in range(8)}
    scan.signature = scan._signature()
    inputs = dict(
        candidate_scan=scan, start=1016, index_cache=scan.candidate_cache, cand_pool=scan.outputs["cand_pool"]
    )
    projection = SimpleNamespace(batch=batch)
    retrieval._candidates(batch.worker, scan.device_ids, inputs, projection)
    with pytest.raises(ValueError, match="pending candidates"):
        retrieval._candidates(batch.worker, scan.device_ids, inputs, SimpleNamespace(batch=object()))
    for replacement in (dict(index_cache={}), dict(cand_pool={})):
        with pytest.raises(ValueError, match="pending candidates"):
            retrieval._candidates(batch.worker, scan.device_ids, dict(inputs, **replacement), projection)
    with pytest.raises(ValueError, match="rescan history"):
        retrieval._candidates(batch.worker, scan.device_ids, dict(inputs, start=0), projection)


@pytest.mark.parametrize("failure", [None, "submit", "wait", "unconfirmed"])
def test_shared_fence(monkeypatch, failure):
    worker, batch, run = Mock(), Mock(), Mock()
    tasks, handle = (object(),), object()
    producer = Mock()
    layers = {20: producer, 24: Mock(), 25: Mock()}
    producer.config_for.return_value = producer.config
    for layer in layers.values():
        layer.stages = {"attention": Mock(), "combine": Mock()}
    binding = chain.Binding(worker, (0,), layers)
    binding.batch = batch
    binding.calls.keep(handle)
    events = []
    cache = producer.indexed.cache
    cache.sources = Mock(spec=chain.full.Caches)
    for name in ("begin_updates", "submitted", "finish_updates"):
        monkeypatch.setattr(chain.cache_producers, name, Mock(return_value={}))
    publications = []
    for n in (20, 24):
        span = storage.Region(str(n), (n * 1024,), 256)
        layers[n].indexed.scan.fixed_writes = (span,)
        held = storage.Reservation(worker, (span,), publications=1)
        publications.append(Mock(held=held))

    def launch(h, args, config, *, before_submit=None):
        events.append("launch")
        assert (h, args, config) == (handle, tasks[0], producer.config)
        if before_submit is not None:
            before_submit()
        if failure == "submit":
            raise RuntimeError("submit")
        return run

    def wait(**kwargs):
        events.append("wait")
        for publication in publications:
            assert publication.held.writing is not None
            publication.seal.assert_not_called()
        if failure:
            raise RuntimeError(failure)

    batch.launch.side_effect = launch
    run.wait.side_effect = wait
    if failure == "unconfirmed":
        batch.close.side_effect = RuntimeError("unconfirmed")
    if failure:
        cache.phase = "aborted"
        with pytest.raises(RuntimeError, match=failure):
            chain._submit(binding, handle, tasks, publications)
        for publication in publications:
            publication.seal.assert_not_called()
            assert publication.held.remaining == -1
        assert storage.reclamation_pending(worker) == (failure == "unconfirmed")
        assert cache.sources.release.call_count == int(failure != "unconfirmed")
        chain.cache_producers.finish_updates.assert_called_once()
        assert chain.cache_producers.finish_updates.call_args.kwargs["confirmed"] == (failure != "unconfirmed")
    else:
        chain._submit(binding, handle, tasks, publications)
        for publication in publications:
            publication.held.require_published(worker)
            publication.seal.assert_called_once_with()
        chain.cache_producers.finish_updates.assert_called_once_with(cache, run)
    assert events == (["launch"] if failure == "submit" else ["launch", "wait"])
    batch.launch.assert_called_once()
