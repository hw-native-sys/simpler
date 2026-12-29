# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Negative controls for the same physical and dependency checks used by Indexer runs."""

from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import Mock

import pytest
from simpler.callable_identity import CallableHandle
from simpler.task_interface import TaskArgs
from simpler.worker import RunHandle, RunReclamationUnconfirmed

from tests.st.wse.host_build_graph.dsv41.cases.common.indexer_checks import (
    ENDPOINT,
    Stage,
    check_directory,
    check_graph,
    decode,
)
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common import indexer_exchange, indexer_runtime
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration import deploy as key
from tests.st.wse.host_build_graph.dsv41.operators.q import program as query
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration import qa_norm_input
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration import deploy as weights

DEVICES = (3,)


class _Graph(TypedDict):
    runtime: str
    tasks: list[dict[str, object]]
    edges: list[dict[str, str]]


def _document(stages) -> _Graph:
    return _Graph(
        runtime="host_build_graph",
        tasks=[dict(task_id=str(400 + i), kernel_ids=[s.kernel], block_num=len(s.sites)) for i, s in enumerate(stages)],
        edges=[dict(pred="400", succ="402", source="explicit"), dict(pred="401", succ="402", source="explicit")],
    )


def test_external_qr_completion_precedes_sram_acquisition():
    ready = Mock(spec=RunHandle)
    source = dict(ready_after_task=ready, shape=[1, 1280], scale_shape=[1, 40], shards=[])
    ready.wait.side_effect = RuntimeError("producer failed")
    with pytest.raises(RuntimeError, match="producer failed"):
        query.prepare(None, dict(qr_source=source))
    ready.wait.assert_called_once_with()

    ready.wait.reset_mock(side_effect=True)
    qa_norm_input.wait_for_source(source)
    with pytest.raises(ValueError, match="ten shards"):
        qa_norm_input.validate_source((), source, 1, members=range(10))
    ready.wait.assert_called_once_with()


def test_indexer_dependencies():
    stages = (Stage("idx_weights", 131, (0, 1, 2)), Stage("idx_qb", 130, (3, 4)), Stage("idx_post", 130, (5, 6)))
    control = _document(stages)
    assert check_graph(control, stages) == {"400": "idx_weights", "401": "idx_qb", "402": "idx_post"}
    for first, second in (("400", "401"), ("401", "400")):
        invalid = _document(stages)
        invalid["edges"].append(dict(pred=first, succ=second, source="explicit"))
        with pytest.raises(AssertionError, match="unexpected Indexer dependency"):
            check_graph(invalid, stages)
    with pytest.raises(AssertionError, match="missing Indexer dependencies"):
        check_graph(dict(control, edges=control["edges"][:1]), stages)
    invalid = _document(stages)
    invalid["tasks"][2]["task_id"] = "401"
    with pytest.raises(AssertionError, match="duplicate Indexer task ID"):
        check_graph(invalid, stages)
    invalid = _document(stages)
    invalid["edges"][0]["pred"] = "999"
    with pytest.raises(AssertionError, match="absent Indexer endpoint"):
        check_graph(invalid, stages)
    invalid = _document(stages)
    invalid["tasks"].append(dict(task_id="403", kernel_ids=[219], block_num=30))
    with pytest.raises(AssertionError, match="unexpected Indexer task count"):
        check_graph(invalid, stages)


def test_indexer_shared_core_orders_reuse():
    stages = (Stage("idx_weights", 131, (0, 1, 2)), Stage("idx_qb", 130, (2, 4)), Stage("idx_post", 130, (5, 6)))
    doc = _document(stages)
    with pytest.raises(AssertionError, match="missing Indexer dependencies"):
        check_graph(doc, stages)
    doc["edges"].append(dict(pred="400", succ="401", source="explicit"))
    check_graph(doc, stages)


@pytest.mark.parametrize("wrong", [13, 37])
def test_q_same_offset_wrong_core(wrong):
    tensors = [dict(window=7, tag=t, offset=512) for t in (2, 0, 0)]
    record = dict(scalars=[1, 1, 130, 7, 0, 0], tensors=tensors)
    assert decode(record, "idx_qb", 0, DEVICES) == Stage("idx_qb", 130, (7,))
    tensors[1]["window"] = wrong
    with pytest.raises(AssertionError, match="nonlocal operand"):
        decode(record, "idx_qb", 0, DEVICES)


@pytest.mark.parametrize("count", [3, 64, 65, 120])
def test_indexer_exchange_decode_receiver_mask(count):
    from tests.st.wse.host_build_graph.dsv41.common.host_binding import physical_core_words  # noqa: PLC0415

    cores = (5, 36, 119) if count == 3 else (*range(count - 1), 119)
    mask = 1 | (1 << (count - 1))
    low, high = mask & ((1 << 64) - 1), mask >> 64
    scalars = [1, 3, 2, count, low, high, *physical_core_words(cores)]
    tensors = [dict(window=core, tag=2, offset=128, shapes=[32768]) for core in cores]
    tensors.extend(dict(window=core, tag=0, offset=0, shapes=[2 * ENDPOINT.size]) for core in (cores[0], cores[-1]))
    assert decode(dict(scalars=scalars, tensors=tensors), "qr", 0, DEVICES) == Stage("qr", 1, cores, 3, 2)
    with pytest.raises(AssertionError, match="wrong scalar count"):
        decode(dict(scalars=[*scalars[:6], 0, *scalars[6:]], tensors=tensors), "qr", 0, DEVICES)


def _endpoint(child, core, base):
    return Endpoint(SimpleNamespace(base=base, nbytes=128), 128, child, core, DEVICES[child])


def test_indexer_directory_rejects_swapped_local_shards():
    items = (_endpoint(0, 17, 1024), _endpoint(0, 17, 2048))
    records = [ENDPOINT.pack(e.address.base, 0, e.nbytes, e.device_id, e.core, 1, 0) for e in items]
    check_directory(b"".join(records), items)
    with pytest.raises(AssertionError, match="shard order"):
        check_directory(b"".join(reversed(records)), items)


def test_indexer_transfer_requires_exact_receivers_and_members():
    device = 0
    src = Endpoint(SimpleNamespace(base=4096, nbytes=128), 128, 0, 29, 0)
    dst = Endpoint(SimpleNamespace(base=8192, nbytes=128), 128, 0, 36, 0)
    twin = Endpoint(SimpleNamespace(base=8704, nbytes=128), 128, 0, 36, 0)
    members = ((0, 29), (0, 36), (0, 40))
    cores, receivers, targets = indexer_exchange._layout(((src, dst, twin),), device, members)
    assert cores == (29, 36, 40) and tuple(receivers) == ((0, 36),)
    assert targets == (dst, twin)
    with pytest.raises(ValueError, match="share the receiving Core"):
        indexer_exchange._layout(
            ((src, dst, Endpoint(SimpleNamespace(base=8704, nbytes=128), 128, 0, 37, 0)),), device, members
        )
    with pytest.raises(ValueError, match="missing a source"):
        indexer_exchange._layout(((src, dst, twin),), device, members[1:])
    with pytest.raises(ValueError, match="ranges overlap"):
        indexer_exchange._layout(((src, src),), device, members)


@dataclass(frozen=True)
class Address:
    base: int
    nbytes: int

    def __add__(self, offset):
        return Address(self.base + offset, self.nbytes - offset)


def _external(width=16384, start=32768, child=0, core=1):
    return Endpoint(Address(start, width), width, child, core, DEVICES[child])


@pytest.mark.parametrize("rows", (1, 4, 8))
def test_external_k_tile_consumption(rows):
    members = (17, 9, 22, 8, 1, 2, 6, 90)
    cores = (29, 1, 7, 6, 24, 18, 11, 9)
    sources = {
        member: _external(start=65536 * (rank + 1), core=core)
        for rank, (member, core) in enumerate(zip(members, cores, strict=True))
    }
    direct, live = key._external_x(sources, members, cores, rows)
    assert len(direct) == 8 and all(direct[i] is sources[m] for i, m in enumerate(members))
    assert all(ep.nbytes == 16384 for ep in live)
    sources[17] = _external(width=rows * 128, core=29)
    sources[9] = _external(width=16383, core=1)
    sources[22] = _external(core=36)
    sources[8] = _external(core=16)
    sources[1] = _external(width=16448, core=24)
    direct, live = key._external_x(sources, members, cores, rows)
    assert set(direct) == {4, 5, 6, 7}
    assert [ep.nbytes for ep in live] == [rows * 128] * 4 + [16384] * 4
    assert direct[4].address.base == sources[1].address.base
    for bad in (_external(width=rows * 128 - 1), _external(start=3)):
        with pytest.raises(ValueError, match="aligned BF16 prefix"):
            key._external_x({**sources, 17: bad}, members, cores, rows)


def test_hc_strided_prefixes_exclude_each_gap():
    src = _external(8 * 192)
    rows = tuple(weights._live_rows(dict(endpoint=src, row_stride_bytes=192)))
    assert rows == tuple(src.slice(i * 192, 128) for i in range(8))
    assert tuple(weights._live_rows(dict(endpoint=src))) == (src.slice(0, 1024),)


@pytest.mark.parametrize("changed", ("source", "directory"))
@pytest.mark.parametrize("error", ("retry", "failure"))
def test_indexer_guards_lifetime_and_replay(changed, error):
    worker = Mock()
    batch = Mock(worker=worker)
    batch.wait.side_effect = lambda run, timeout=None: run.wait(timeout=timeout)
    with ExitStack() as cleanup:
        batch.callback = cleanup.callback
        source, table = _external(1024), _external(80, start=65536)
        plan = SimpleNamespace(tables=(table,))
        image = indexer_runtime.read_image(batch, operands=(source,), exchanges=(plan,))
        readers = ExitStack()
        cleanup.callback(readers.close)
        root = SimpleNamespace(
            batch=batch, reader_cleanup=readers, images=(image,), validate=Mock(), tasks=(TaskArgs(),)
        )
        root.abi = Mock()
        binding = SimpleNamespace(root=root, validate=lambda: image.require(worker, 0))
        token = CallableHandle("sha256:" + "1" * 64, "CHIP_CALLABLE", "LOCAL_CHIP")
        entry = indexer_runtime.Registration(binding, object(), token)
        run = Mock(spec=RunHandle)
        run.finalized = False
        batch.launch.return_value = run
        live = source if changed == "source" else table
        address = live.address + (live.nbytes - 1)
        hit = storage.region("last byte", address, 1)
        outside = storage.Region("outside", (address.base + 1,), 1)
        assert entry.launch(binding) is run
        storage.begin_writes(worker, [outside])
        with pytest.raises(ValueError, match="reader"):
            storage.begin_writes(worker, [hit])
        if error == "retry":
            run.finalized = True  # RunHandle.wait() completed without confirming the batch.
            with pytest.raises(RuntimeError, match="previous Indexer invocation"):
                entry.launch(binding)
            with pytest.raises(ValueError, match="reader"):
                storage.begin_writes(worker, [hit])
            run.finalized = False
            run.wait.side_effect = TimeoutError("transient")
            with pytest.raises(TimeoutError):
                entry.wait(run)
            with pytest.raises(ValueError, match="reader"):
                storage.begin_writes(worker, [hit])
            run.finalized = True
            run.wait.side_effect = None
            entry.wait(run)
        else:
            run.finalized = True
            run.wait.side_effect = RuntimeError("confirmed")
            with pytest.raises(RuntimeError, match="confirmed"):
                entry.wait(run)
        assert image.readers == 0
        storage.begin_writes(worker, [hit])
        with pytest.raises(ValueError, match="generation"):
            entry.launch(binding)
        batch.launch.assert_called_once()


@pytest.mark.parametrize("failure", ("wait", "submit"))
def test_unconfirmed_indexer_reclamation_keeps_input(failure):
    worker = Mock()
    batch = Mock(worker=worker)
    batch.wait.side_effect = lambda run, timeout=None: run.wait(timeout=timeout)
    with ExitStack() as cleanup:
        batch.callback = cleanup.callback
        image = indexer_runtime.read_image(batch, operands=(_external(),))
        readers = ExitStack()
        cleanup.callback(readers.close)
        root = SimpleNamespace(
            batch=batch, reader_cleanup=readers, images=(image,), validate=Mock(), tasks=(TaskArgs(),)
        )
        root.abi = Mock()
        binding = SimpleNamespace(root=root, validate=lambda: image.require(worker, 0))
        token = CallableHandle("sha256:" + "2" * 64, "CHIP_CALLABLE", "LOCAL_CHIP")
        entry = indexer_runtime.Registration(binding, object(), token)
        run = Mock(spec=RunHandle)
        run.finalized = True
        run.wait.side_effect = RunReclamationUnconfirmed(RuntimeError("driver"))
        batch.launch.return_value = run
        if failure == "submit":

            def lose_ack(*args, **kwargs):
                batch._state = "quarantined"
                raise OSError("missing submission acknowledgement")

            batch.launch.side_effect = lose_ack
            with pytest.raises(OSError, match="missing submission acknowledgement"):
                entry.launch(binding)
        else:
            entry.launch(binding)
            with pytest.raises(RunReclamationUnconfirmed):
                entry.wait(run)
        assert image.readers == 1 and storage.quarantined(worker)
        with pytest.raises(RuntimeError, match="Worker teardown"):
            storage.begin_writes(worker, [storage.region("source", _external().address, 1)])
