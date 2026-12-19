# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Layer graph construction, completion and registration ownership."""

from contextlib import nullcontext
from unittest.mock import Mock, call

import pytest
from simpler.task_interface import TaskArgs
from simpler.worker import ExecutionContextRefused

from tests.st.wse.host_build_graph.dsv41.common.deployment import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.common.host_binding import LayerStage
from tests.st.wse.host_build_graph.dsv41.common.operator_tasks import FENCE, LayerPipeline, Pipeline, Submission
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.kernels.orchestration.deploy import create_binding
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full.kernels.orchestration.layout import validate_frames
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25.kernels.orchestration import layout
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor.kernels.orchestration.deploy import (
    Deployment as C1Deployment,
)
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn_program
from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration.combine import Binding as CombineBinding
from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration.deploy import (
    _resident_inputs,
)
from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration.deploy import (
    layout as ffn_layout,
)
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.upstream_input import validate_source
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection.kernels.orchestration.deploy import _producer_slots


@pytest.mark.parametrize("failure", [None, "prepare", "launch", "wait"])
def test_layer_run(tmp_path, failure):
    events = []
    worker = Mock()
    layer = create_binding(worker, built={}, build_dir=tmp_path)
    worker.unregister.side_effect = events.append
    token = object()

    def fail(where):
        events.append(where)
        if failure == where:
            raise ValueError(where)

    def submit(build):
        build(object(), None, None)
        return Mock(finalized=True, wait=lambda timeout: fail("wait"))

    def source(orch, *, config, dependencies):
        assert not dependencies
        return (token,)

    def consumer(orch, *, config, dependencies):
        assert dependencies == producer.resolve() == (token,)
        fail("launch")
        return object()

    worker.submit.side_effect = submit
    with pytest.raises(ValueError, match=failure) if failure else nullcontext():
        with layer.single_run():
            producer = layer.enqueue("source", source, (1,))
            layer.enqueue("consumer", consumer, (2,))
            fail("prepare")
    assert events[-2:] == [2, 1]
    assert events[:-2] == ["prepare", "launch", "wait"][: {None: 3, "wait": 3, "launch": 2, "prepare": 1}[failure]]
    with pytest.raises(RuntimeError, match="outside"):
        producer.resolve()
    with layer.single_run():
        layer.enqueue("retry", source, (3,))
        failure = None
    assert events[-2:] == ["wait", 3]
    assert layer.cleanup is None and not layer.plan


def test_timeout_drains_before_unregister(tmp_path):
    events = []
    worker = Mock()
    worker.unregister.side_effect = events.append
    layer = create_binding(worker, built={}, build_dir=tmp_path)

    def wait(timeout=None):
        events.append(timeout)
        if timeout is not None:
            raise TimeoutError
        worker.submit.return_value.finalized = True

    worker.submit.return_value.finalized = False
    worker.submit.return_value.wait.side_effect = wait
    with pytest.raises(TimeoutError), layer.single_run():
        layer.enqueue("source", Mock(), (17,))
    assert events == [1200, None, 17]


def test_reuse_prepared_submission():
    worker = Mock()
    blueprint = TaskArgs()
    blueprint.add_scalar(41)
    owner = Mock(worker=worker, input_dependencies=(), deferred_input=False)
    submission = Submission(owner, worker.register(object()), {0: blueprint}, ())
    invocations = []
    for _ in range(2):
        orch = Mock(_worker=worker)
        assert submission.launch(owner, orch, None) == (orch.submit_next_level_group.return_value,)
        args = orch.submit_next_level_group.call_args.args[1]
        orch.submit_next_level_group.assert_called_once_with(submission.handle, args, None, workers=[0])
        assert args[0].scalar(0) == 41
        invocations.append(args[0])
    assert invocations[0] is not invocations[1]
    worker.register.assert_called_once()


def test_multilayer_combine_does_not_overlap_ffn():
    samples = {
        layer: dict(options=dict(slot_rows=[range(rows)] * 3), ep_mx=[range(2)])
        for layer, rows in ((20, 1), (24, 9), (25, 0))
    }
    offsets, _, _ = layout.allocate(samples)
    for layer, capacity in ((20, 16), (24, 24), (25, 8)):
        stage = offsets[layer]
        assert stage["gate"] + layout.gate_frame_bytes(capacity, 2) <= stage["ffn"]
        assert stage["ffn"] + layout.ffn_frame_bytes(capacity) <= stage["combine"]


def test_native_layer_peer_read_and_branch_offsets():
    graph = LayerPipeline(range(4), Mock())
    for kernel in (1, 2):
        plan = Pipeline(graph.devices, graph.program)
        plan.reads_peers = kernel == 2
        plan.fork()
        for chip in plan.chips:
            chip.add(kernel, [(0, (), ())], writes=())
        plan.other()
        for chip in plan.chips:
            chip.add(kernel, [(1, (), ())], writes=())
        plan.join()
        graph.append(str(kernel), plan, {kernel: Mock()})
    for chip in graph.chips:
        assert [header[0] for header, _ in chip.stages] == [1, 1, FENCE, 2, 2]
        assert chip.branches == [(0, 1, 2), (3, 4, 5)]
    assert graph.ranges["2"] == ((3, 5),) * 4


def test_native_layer_reserves_domain_group():
    graph = LayerPipeline(range(4), Mock())
    plan = Pipeline(graph.devices, graph.program)
    plan.chips[0].add(1, [(core, (), ()) for core in range(16)], writes=(), groups=8)
    with pytest.raises(ValueError, match="domain fence"):
        graph.append("invalid", plan, {1: Mock()})


@pytest.mark.parametrize("offsets, pages", [({"ffn": 0}, None), ({}, 0), ({}, None)])
def test_l20_reservations_before_upload(tmp_path, offsets, pages):
    worker = Mock()
    binding = create_binding(worker, built={}, build_dir=tmp_path, stage_offsets=offsets)
    inputs = dict(
        options=dict(slot_rows=[range(1)] * 3),
        ep_mx=[range(2)],
        index=dict(history=([0], [0])),
        attention=dict(table=[0, 1]),
    )
    with pytest.raises(ValueError, match="overlap") if offsets or pages is not None else nullcontext():
        validate_frames(binding, inputs, None, pages)
    assert not worker.method_calls


def test_weights_reject_deferred_completion():
    with pytest.raises(TypeError, match="producer_stage"):
        validate_source(Mock(), dict(shape=[8, 5120], dtype="bf16", completion=LayerStage(0)))


def test_c1_registration_interruption():
    worker = Mock()
    deployment = Mock(options={"batches": [1, 2]})
    deployment._register_batch.side_effect = [Mock(handle=123), KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        C1Deployment.register(deployment, worker, Mock())
    worker.unregister.assert_called_once_with(123)


def test_wo_producer_mapping_keeps_logical_order():
    placement = [(r % 4, r // 4) for r in range(80)]
    address = Mock(nbytes=32768)
    sources = [Endpoint(address, 32768, r // 8 % 4, r // 32 * 8 + r % 8, r // 8 % 4) for r in range(64)]
    slots = _producer_slots(sources, placement)
    assert sorted(slots) == list(range(64))
    assert [placement[slot] for slot in slots] == [(s.child, s.core) for s in sources]
    placement[0] = (0, 29)
    assert _producer_slots(sources, placement) == tuple(range(64))
    assert _producer_slots([sources[0]] * 64, placement) == tuple(range(64))


def test_ffn_input_gather_only_relocates_displaced_rows():
    offsets, sizes, total = ffn_layout(16)
    address = Mock(nbytes=total)
    fields = {
        name: tuple(Endpoint(address, sizes[name], r % 4, r // 4, r % 4) for r in range(120))
        for name in ("input_q", "input_s", "count")
    }
    resident = {
        "slot_count": fields["count"],
        "expert_input_q": list(fields["input_q"]),
        "expert_input_s": list(fields["input_s"]),
    }
    for rank in (0, 1):
        resident["expert_input_q"][rank] = Endpoint(Mock(nbytes=total), sizes["input_q"], rank, rank, rank)
    displaced = fields["input_q"][1]
    spans, regions = [[] for _ in range(120)], []
    _resident_inputs(resident, fields, offsets, sizes, regions, spans)
    assert fields["input_q"][0] is resident["expert_input_q"][0]
    assert fields["input_q"][1] is displaced
    assert len(regions) == sum(map(len, EXPERT_UP)) + 1
    assert spans[1][-1] == (1, offsets["input_q"], offsets["input_q"], sizes["input_q"])


@pytest.mark.parametrize("initial", [TimeoutError, KeyboardInterrupt])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("second", [None, KeyboardInterrupt, ExecutionContextRefused])
def test_interrupted_wait_preserves_unretired_registration(tmp_path, direct, second, initial):
    worker = Mock()
    layer = create_binding(worker, built={}, build_dir=tmp_path)
    run = worker.submit.return_value
    run.finalized = False

    def wait(timeout=None):
        if timeout is not None:
            raise initial()
        worker.unregister.assert_not_called()
        if second:
            raise second("retry")
        run.finalized = True

    run.wait.side_effect = wait
    with pytest.raises(initial):
        if direct:
            layer.complete(run, registrations=(11,))
        else:
            with layer.single_run():
                layer.enqueue("front", Mock(), (11,))
    assert run.wait.call_count == 2
    if second:
        worker.unregister.assert_not_called()
    else:
        worker.unregister.assert_called_once_with(11)


def test_context_refusal_keeps_registration(tmp_path):
    worker = Mock()
    layer = create_binding(worker, built={}, build_dir=tmp_path)
    run = worker.submit.return_value
    run.finalized = False
    run.wait.side_effect = ExecutionContextRefused("wrong context")
    with pytest.raises(ExecutionContextRefused), layer.single_run():
        layer.enqueue("front", Mock(), (11,))
    worker.unregister.assert_not_called()


def test_combine_exchange_failure_unwinds_core():
    worker = Mock()
    program = Mock()
    program.register.return_value = {1: 11, 2: 12}
    program.exchange.register.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        CombineBinding.register(Mock(), worker, program)
    assert worker.unregister.call_args_list == [call(12), call(11)]


def test_combine_core_partial_rollback(monkeypatch):
    worker = Mock()
    worker.register.side_effect = [11, 12, RuntimeError("unavailable")]
    monkeypatch.setattr(ffn_program.ChipCallable, "build", Mock())
    program = ffn_program.CombineProgram(Mock(), b"", Mock(), (136,))
    with pytest.raises(RuntimeError, match="unavailable"):
        program.register(worker, [1, 2, 3])
    assert worker.unregister.call_args_list == [call(12), call(11)]


def test_c1_batch_keeps_producer_for_same_run_retry():
    producer = object()
    batch = {"dependencies": (producer,)}
    owner = Mock(metadata={"batch_bindings": [batch]})
    orch, entry = Mock(), Mock()
    entry.launch.side_effect = [RuntimeError("unavailable"), (object(),)]
    with pytest.raises(RuntimeError, match="unavailable"):
        C1Deployment._submit_batch(owner, orch, [entry], None, 0)
    assert batch["dependencies"] == (producer,)
    C1Deployment._submit_batch(owner, orch, [entry], None, 0)
    assert entry.launch.call_args_list == [call(owner, orch, None, (producer,))] * 2
    with pytest.raises(ValueError, match="fresh producer"):
        C1Deployment._submit_batch(owner, orch, [entry], None, 0)
    assert entry.launch.call_count == 2
