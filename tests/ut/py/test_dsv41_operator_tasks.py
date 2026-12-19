# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contracts for the DSv4.1 native operator planner."""

from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from simpler.buffer import mint_owner_instance_id, wrap_device_malloc

from tests.st.wse.host_build_graph.dsv41.common import indexer_qw
from tests.st.wse.host_build_graph.dsv41.common import operator_tasks as tasks


@pytest.mark.parametrize("compute,gather", [(130, 120), (150, 120), (151, 151), (0, 0), (0xFFFFFFFF, 0xFFFFFFFF)])
def test_private_ids(compute, gather):
    ids = tasks._kernel_ids({compute: None}, {gather, 1}, fenced=True, copy=True)
    assert ids[compute] == compute and ids["gather", 1] == 1
    assert len(set(ids.values())) == 5
    assert ids == tasks._kernel_ids({compute: None}, {1, gather}, fenced=True, copy=True)
    assert all(0 <= value <= 0xFFFFFFFF for value in ids.values())


@pytest.mark.parametrize("bad", [-1, 1 << 32, True, 1.0])
def test_bad_kernel_id(bad):
    with pytest.raises(ValueError, match="uint32"):
        tasks._kernel_ids({bad: None}, set(), fenced=False, copy=False)


@pytest.fixture
def view():
    buffer = wrap_device_malloc(0x4000, 4096, mint_owner_instance_id(), 2)

    def make(offset, length):
        return tasks.Tensor(buffer, shapes=(length,), strides=(1,), byte_offset=offset, dtype=tasks.DataType.UINT8)

    return make


@pytest.mark.parametrize(
    "second, writes, count", [(64, (1,), 1), (68, (1,), 1), (72, (0, 1), 1), (72, (1,), 2), (76, (0, 1), 2)]
)
def test_view_offsets(view, second, writes, count):
    chip = tasks.Device()
    chip.add(4, [(7, (view(64, 8), view(second, 8)), ())], writes=writes)
    chip.fold_views()
    args, _ = chip.lower(0, 1 if count == 2 and len(writes) == 1 else 0, len(chip.writes), {4: 4})
    assert args.tensor_count() == count
    assert args.tensor(0).byte_offset == 64
    assert len(chip.writes) == (count if len(writes) == 2 else 1)
    for key in chip.stages[0][1][0][1]:
        parent, offset, length = chip.views.get(key, (key, 0, 8))
        assert chip.tensors[parent].byte_offset + offset == key[1]
        assert length == 8


def test_empty_operand_cannot_alias_parent(view):
    chip = tasks.Device()
    parent = view(0, 100)
    empty = SimpleNamespace(buffer=parent.buffer, shapes=(0,), strides=(1,), byte_offset=16, dtype=parent.dtype)
    chip.add(2, [(0, (parent, empty), ())], writes=(1,))
    with pytest.raises(ValueError, match="nonempty"):
        chip.fold_views()


def test_partial_registration_rollback():
    worker = Mock()
    owner = indexer_qw.Binding(**{field.name: Mock() for field in fields(indexer_qw.Binding)})
    owner.worker = worker
    owner.k_binding.register.side_effect = RuntimeError("K unavailable")
    with pytest.raises(RuntimeError, match="K unavailable"):
        owner.register(Mock(), build_dir=None)
    assert worker.unregister.call_args_list == [
        call(owner.weight_binding.register.return_value.handle),
        call(owner.q_binding.register.return_value.handle),
    ]


def test_retire_requires_matching_worker_and_successful_fence():
    worker = Mock()
    q, weights = Mock(retired=False), Mock(retired=False)
    lease = indexer_qw.Registrations(object(), worker, q, weights, None, [q.handle, weights.handle])
    run = Mock(spec=indexer_qw.RunHandle)
    run._worker = Mock()
    with pytest.raises(ValueError, match="same Worker"):
        lease.retire(run)
    run._worker = worker
    run.wait.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        lease.retire(run)
    worker.unregister.assert_not_called()
    assert not lease.retired and not q.retired
    run.wait.side_effect = None
    lease.retire(run)
    assert worker.unregister.call_args_list == [call(weights.handle), call(q.handle)]
    assert lease.retired and q.retired and weights.retired
    with pytest.raises(RuntimeError, match="already retired"):
        lease.retire(run)


def test_padding_has_no_write_alias(view):
    chip = tasks.Device()
    chip.add(3, [(5, (view(64, 8), view(128, 8)), ())], writes=(1,))
    chip.fold_views()
    args, _ = chip.lower(0, 2, 2, {3: 3})
    assert [args.tag(i) for i in range(4)] == [
        tasks.TensorArgType.INPUT,
        tasks.TensorArgType.INPUT,
        tasks.TensorArgType.INOUT,
        tasks.TensorArgType.INPUT,
    ]
    assert [args.tensor(i).byte_offset for i in range(4)] == [64, 64, 128, 64]


def test_invocation_consumes_prepared_dependencies_once(monkeypatch):
    first, second = object(), object()
    owner = SimpleNamespace(worker=object(), input_dependencies=(first,))
    orch = Mock(_worker=owner.worker)
    blueprint = object()
    invoke = Mock(side_effect=[object(), object()])
    monkeypatch.setattr(tasks, "invocation_args", invoke)
    submission = tasks.Submission(owner, object(), {0: blueprint}, ())
    submission.launch(owner, orch, None)
    assert owner.input_dependencies == () and owner.deferred_input
    with pytest.raises(ValueError, match="fresh producer"):
        submission.launch(owner, orch, None)
    submission.launch(owner, orch, None, (second,))
    assert invoke.call_args_list == [call(blueprint, (first,)), call(blueprint, (second,))]


@pytest.mark.parametrize("failure", ["owner", "worker", "retired"])
def test_rejected_submission_leaves_dependencies_and_peers_untouched(failure):
    worker, producer, peer = object(), object(), Mock()
    owner = SimpleNamespace(worker=worker, input_dependencies=(producer,))
    caller = SimpleNamespace(worker=worker) if failure == "owner" else owner
    orch = Mock(_worker=object() if failure == "worker" else worker)
    submission = tasks.Submission(owner, object(), {}, (peer,), retired=failure == "retired")
    with pytest.raises(ValueError, match="same Binding and Worker"):
        submission.launch(caller, orch, None)
    assert owner.input_dependencies == (producer,)
    peer.bind.assert_not_called()
    orch.submit_next_level_group.assert_not_called()


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("length", [0, 1 << 32])
def test_byte_span_limits_even_for_single_operands(view, compact, length):
    chip = tasks.Device()
    base = view(0, 1)
    operand = SimpleNamespace(buffer=base.buffer, shapes=(length,), strides=(1,), byte_offset=0, dtype=base.dtype)
    chip.cover(operand, write=False)
    with pytest.raises(ValueError, match="uint32"):
        chip.fold_views(compact=compact)


def test_layer_compaction_checks_combined_span(view):
    chip = tasks.Device()
    base = view(0, 1)
    far = SimpleNamespace(buffer=base.buffer, shapes=(1,), strides=(1,), byte_offset=0xFFFFFFFF, dtype=base.dtype)
    chip.cover(base, write=False)
    chip.cover(far, write=True)
    with pytest.raises(ValueError, match="folded operand"):
        chip.fold_views(compact=True)


def test_private_ids_preserve_branch_edges_during_lowering(view):
    chip = tasks.Device()
    for kernel in (150, 151, ("gather", 150), tasks.COPY):
        chip.add(kernel, [(0, (view(0, 8),), ())], writes=())
    chip.branches.append((0, 1, 2))
    ids = tasks._kernel_ids({150: None, 151: None}, {150}, fenced=True, copy=True)
    _, lines = chip.lower(0, 1, 0, ids)
    # Gather, fence and copy take the first free IDs 0, 1 and 2.
    for line, kernel, edge in zip(lines[-5:-1], (150, 151, 0, 2), ((0, 0), (0, 0), (1, 2), (3, 0)), strict=True):
        assert line.startswith(tasks._values((kernel, 1, 1, 0, 0, 0, 0, *edge))[:-1] + ", ")
