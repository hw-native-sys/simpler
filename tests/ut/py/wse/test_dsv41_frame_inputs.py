# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Keep initialized bytes with their last real reader, including transferred allocations."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.deployment import FrameInputs
from tests.st.wse.host_build_graph.dsv41.common.role_frames import Frame
from tests.st.wse.host_build_graph.dsv41.common.rotation import RotationReplica
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn_program
from tests.st.wse.host_build_graph.dsv41.operators.ffn.kernels.orchestration import deploy as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate.kernels.orchestration import deploy as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.kernels.orchestration import deploy as hc


def _view(base, count):
    return Mock(address=SimpleNamespace(base=base, nbytes=count), nbytes=count)


def _write(worker, base):
    storage.begin_writes(worker, (storage.Region("replacement", (base,), 1),))


def test_frame_inputs_exclude_dynamic_gaps_and_follow_the_transferred_stack():
    batch = Mock()
    with ExitStack() as producer:
        inputs = FrameInputs(batch)
        payload, directory = _view(128, 64), _view(256, 40)
        inputs.write(payload, bytes(64))
        inputs.retain(producer, (directory,))
        batch.input.assert_called_once_with(payload, data=bytes(64))
        consumer = producer.pop_all()
    with consumer:
        for address in (128, 191, 256, 295):
            with pytest.raises(ValueError, match="retained fixed content reader"):
                _write(batch.worker, address)
        for address in (127, 192, 255, 296):
            _write(batch.worker, address)
    for address in (128, 191, 256, 295):
        _write(batch.worker, address)


def test_rotation_stays_immutable_after_producer_retirement():
    producer = Mock()
    reader = Mock(worker=producer.worker)
    view = _view(4096, 2048)
    coefficient = bytes(2048)
    with ExitStack() as retained:
        with ExitStack() as resources:
            producer.callback.side_effect = resources.callback
            rotation = RotationReplica(producer, view, coefficient)
            assert rotation.source(producer, coefficient) is view
            rotation.retain_initialized(retained)
        assert rotation.source(reader, coefficient) is view.tensor
        for address in (4096, 6143):
            with pytest.raises(ValueError, match="retained fixed content reader"):
                _write(reader.worker, address)
        with pytest.raises(ValueError, match="stale rotation replica"):
            rotation.source(reader, b"x" * 2048)
    with pytest.raises(ValueError, match="live initialized producer"):
        rotation.source(reader, coefficient)
    _write(reader.worker, 4096)
    with pytest.raises(ValueError, match="generation"):
        rotation.source(reader, coefficient)


def test_gate_dispatch_splits_dynamic_outputs_from_static_padding(monkeypatch):
    plan = Frame(gate.FIELDS)
    gate._dispatch(plan, 3, 0, 16, ((), (), (), [(0, t) for t in range(8)]), None, None, ep2_layer=None)
    size = plan.layout()
    batch = Mock()
    monkeypatch.setattr(plan, "view", lambda name, start=0, size=None: (name, start, size))
    plan.initialize(FrameInputs(batch), Mock(nbytes=size), size, 0, 0, 0)

    assert [call.args[0] for call in batch.output.call_args_list] == [
        ("dispatch", 0, 8 * 5120),
        ("dispatch", 16 * 5120, 8 * 160),
    ]
    batch.workspace.assert_called_once_with(("full", 0, 81920))
    assert [call.args[0] for call in batch.input.call_args_list if call.args[0][0] == "dispatch"] == [
        ("dispatch", 8 * 5120, 8 * 5120),
        ("dispatch", 16 * 5120 + 8 * 160, 8 * 160 + 8 + 16 * 8),
    ]


def test_hc_temporary_fields_do_not_publish_results():
    batch = Mock()
    hc._register_results(batch, lambda offset, size: (offset, size))
    assert {call.args[0] for call in batch.workspace.call_args_list} == {hc.FIELDS["scratch"], hc.FIELDS["packed"]}
    assert {call.args[0] for call in batch.output.call_args_list} == {
        hc.FIELDS[name] for name in ("y", "norm", "q", "qscale", "coefficients", "qa")
    }


@pytest.mark.parametrize("keep", [False, True])
def test_ffn_down_exposes_local_and_packed_shards_only_when_retained(keep):
    plan = Frame(ffn.FIELDS)
    ffn._reserve_down(plan, 0, 16, keep, ep2=False)
    assert plan.outputs == {"0_q", "0_s"} | ({"0_local", "0_packed"} if keep else set())
    assert plan.sizes["0_local"] == 16 * 64 * 2
    assert ("0_packed" in plan.sizes) == keep
    if keep:
        assert plan.sizes["0_packed"] == 8 * 64 * 2


@pytest.mark.parametrize("slot,rows,width", [(0, 16, 64), (1, 16, 64), (2, 16, 64), (3, 8, 128)])
def test_ffn_ep2_packs_both_origins_only_for_routed_experts(slot, rows, width):
    plan = Frame(ffn.FIELDS)
    # Keep capacity distinct from both packed row counts.
    ffn._reserve_down(plan, slot, 24, keep=True, ep2=True)
    size = plan.layout()
    packed = f"{slot}_packed"
    assert plan.sizes[f"{slot}_local"] == 24 * width * 2
    if slot == 3:
        assert packed in plan.outputs
        assert plan.sizes[packed] == rows * width * 2
        assert plan.offsets[packed] + rows * width * 2 == size
    else:
        assert packed not in plan.sizes
        assert f"{slot}_local" in plan.outputs


def test_ep2_combine_excludes_padding_and_reuses_ordered_down():
    plans = [Mock() for _ in range(120)]
    outputs = ffn_program.combine_inputs(dict(plans=plans, keep_down_shards=True, ep2=True))
    for rank, plan in enumerate(plans):
        if rank < 80:
            assert [call.args[0] for call in plan.endpoint.call_args_list] == [f"{i}_local" for i in range(3)]
            assert plan.endpoint.return_value.slice.call_count == 3
            for call in plan.endpoint.return_value.slice.call_args_list:
                assert call.args == (0, 16 * 64 * 2)
        else:
            plan.endpoint.assert_called_once_with("3_packed")
            assert outputs["slot3_result"][rank - 80] is plan.endpoint.return_value
