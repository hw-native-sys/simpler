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
from typing import TypedDict
from unittest.mock import Mock, patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program as full
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program as c1
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program as chain
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa import program as hc
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as retrieval
from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.program import RotationReplica


@pytest.fixture(scope="module")
def worker():
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as instance:
        instance.init()
        yield instance


def test_frame_inputs_exclude_dynamic_gaps_and_follow_the_transferred_stack(worker):
    # A completed L2 owns both the pool and the selection. L3 borrows them across producer retirement.
    memory = worker.device_memory()
    home = memory.get_base_addr(memory="global")
    pool = (home + 128).tensor((64,), DataType.UINT8)
    with ExitStack() as producer:
        allocation = memory.alloc_local((0,), shape=(512,), dtype=DataType.UINT8)
        producer.callback(memory.free_local, allocation)
        local = allocation[0]
        window = memory.get_base_addr(coreid=0)
        alias = window + (local.base - window.base)
        root = (local + 256).tensor((40,), DataType.UINT8)
        roots = {"L2.compressed_pool": (pool,), "C2.root": (root,), "Cache.main_pages": (), "C2.fa": ()}
        args = TaskArgs()
        args.add_tensor(pool, TensorArgType.INOUT)
        args.add_tensor(root, TensorArgType.OUTPUT_EXISTING)
        batch = SimpleNamespace(worker=worker)
        table = np.arange(4, dtype="<u4")
        binding = SimpleNamespace(
            worker=worker, batch=batch, roots=roots, tasks=(args,), table=table, completion=object(), device_ids=(0,)
        )
        owner = binding.scan_producer = full.FullProducer(binding, batch, args, roots, table.tobytes())
        binding.placement = SimpleNamespace(start=1)
        receipt = full.Acceptance(Mock(run=binding.completion), b"{}", "completed")
        edge = SimpleNamespace(
            producer=owner,
            receipt=receipt,
            terminals=receipt.terminals,
            paired=False,
            exported=None,
            main={"pool": pool},
        )
        binding.stages = {"scan_attention": edge, "scan": {"selected_positions": (root,), "root_cleanup": producer}}
        boundaries = (home + 128, home + 191, alias + 256, alias + 295)
        full.upload(worker, home + 128, bytes(64))
        full.upload(worker, local + 256, bytes(40))
        owner.retain()
        try:
            for address in boundaries:
                with pytest.raises(ValueError, match="retained C2 storage"):
                    full.upload(worker, address, b"x")
            native = full.resident_outputs(binding, acceptance={})
        finally:
            owner.release()
    request = dict(
        options=dict(layer=20, index_ratio=1, index_start=8),
        attention=dict(pool=np.zeros((256, 320), np.uint8), table=np.arange(2, dtype="<u4")),
    )
    lease = native["lease"]
    try:
        lease.verify(worker, native)
        for offset in (0, 128):
            with pytest.raises(ValueError, match="retained C2 storage"):
                c1.validate_request(worker, (0,), request, 20, offset)
        for offset in (192, 4096):
            assert c1.validate_request(worker, (0,), request, 20, offset).base == home.base + offset
        with pytest.raises(ValueError, match="selection lease"):
            lease.verify(worker, dict(native, pool_run_id="other"))
        for address in boundaries:
            with pytest.raises(ValueError, match="retained C2 storage"):
                full.upload(worker, address, b"x")
        for address in (home + 127, home + 192, local + 255, local + 296):
            full.upload(worker, address, b"x")
    finally:
        lease.release()
    assert c1.validate_request(worker, (0,), request, 20, 128).base == home.base + 128
    with pytest.raises(ValueError, match="expired"):
        lease.verify(worker, native)
    for address in boundaries:
        full.upload(worker, address, b"x")
    assert not worker._fixed_allocations


def test_rotation_stays_immutable_after_producer_retirement(worker):
    memory = worker.device_memory()
    coefficient = np.arange(512, dtype="<f4").tobytes()
    with ExitStack() as owner:
        allocation = memory.alloc_local((0,), shape=(2304,), dtype=DataType.UINT8)
        owner.callback(memory.free_local, allocation)
        origin = allocation[0]
        address = origin + 128
        with SramBinding(worker) as producer:
            view = producer.view(address.tensor((8, 32, 2), DataType.FLOAT32), child=0, core=0, address=address)
            rotation = RotationReplica(producer, view, coefficient)
            assert rotation.source(producer, coefficient) is view

        def write(batch, offset):
            target = origin + offset
            batch.workspace(target.tensor((1,), DataType.UINT8), child=0, core=0, address=target, data=b"x")

        with ExitStack() as retained:
            rotation.retain_initialized(retained)
            producer.close()
            # A conflicting initialization must be rejected before it can alter either coefficient.
            for offset in (128, 2175):
                with pytest.raises(ValueError, match="initialization overlaps"):
                    with SramBinding(worker) as reader:
                        reader.input(rotation.source(reader, coefficient), child=0, core=0)
                        write(reader, offset)
            with SramBinding(worker) as reader:
                assert rotation.source(reader, coefficient) is view.tensor
                reader.input(rotation.source(reader, coefficient), child=0, core=0)
                with pytest.raises(ValueError, match="stale rotation replica"):
                    rotation.source(reader, b"x" * 2048)
                write(reader, 127)
                write(reader, 2176)
            try:
                assert read(worker, view, "u1", (2048,)).tobytes() == coefficient
            finally:
                reader.close()

        with SramBinding(worker) as writer:
            with pytest.raises(ValueError, match="live initialized producer"):
                rotation.source(writer, coefficient)
            write(writer, 128)
            write(writer, 2175)
        writer.close()
        with pytest.raises(ValueError, match="generation"):
            rotation.source(writer, coefficient)


class GateInputs(TypedDict):
    options: dict[str, list[list[tuple[int, int]]]]
    ep_mx: tuple[np.ndarray, np.ndarray]
    gate: tuple[np.ndarray, np.ndarray]


def _gate_inputs() -> GateInputs:
    routes = [[(1, 0), (0, 3)], [(1, 1), (1, 2)], [(0, 2)], [(0, t) for t in range(8)]]
    return GateInputs(
        options={"slot_rows": routes},
        ep_mx=(np.zeros((2, 8, 5120), np.uint8), np.zeros((2, 8, 160), np.uint8)),
        gate=(np.zeros((384, 5120), np.uint16), np.zeros(384, np.float32)),
    )


def test_gate_dispatch_splits_dynamic_outputs_from_static_padding(worker):
    inputs = _gate_inputs()
    with SramBinding(worker) as batch:
        args, fields = gate.prepare_fields(
            batch,
            dict(
                weights=inputs["gate"][0],
                bias=inputs["gate"][1],
                options=inputs["options"],
                local=np.zeros((8, 5120), np.uint16),
                external_mx=inputs["ep_mx"],
            ),
        )
    try:
        # Rank 90 owns the full BF16 broadcast. The other shared lanes have smaller collective scratch.
        for rank, scratch in ((90, 226240), (91, 18432)):
            assert args.tag(rank) == TensorArgType.INOUT
            assert tuple(args.tensor(rank).shapes) == (scratch + 81920,)
        observed = gate.gate_outputs(fields, observe_dispatch=True)
        assert len(fields["dispatch"]) == 108
        for i, ep in enumerate(fields["dispatch"]):
            assert args.tensor(298 + i) == ep.tensor()
            if i < 72:
                assert args.tag(298 + i) == TensorArgType.OUTPUT_EXISTING
                continue
            assert args.tag(298 + i) == TensorArgType.INOUT
            lane = i - 72
            q = observed["slot3_expert_input_q"][lane]
            s = observed["slot3_expert_input_s"][lane]
            assert (q.address.base, q.nbytes) == (ep.address.base, 16 * 5120)
            assert (s.address.base, s.nbytes) == (ep.address.base + 16 * 5120, 16 * 160)
            # K238 fills the first eight rows of each view. The remaining rows, count and map are static.
            data = read(worker, ep, "u1", (84616,)).tobytes()
            assert data[8 * 5120 : 16 * 5120] == bytes(8 * 5120)
            assert data[16 * 5120 + 8 * 160 : 84480] == bytes(8 * 160)
            assert data[84480:84488] == (8).to_bytes(8, "little")
            assert data[84488:] == np.array([(0, t) for t in range(8)], "<u4").tobytes() + bytes(64)
    finally:
        batch.close()


def test_hc_temporary_fields_do_not_publish_results(worker):
    inputs = dict(
        x=np.zeros((8, 4, 5120), np.uint16),
        pre_mix=np.zeros((8, 4), np.float32),
        fn=np.zeros((24, 4, 5120), np.float32),
        gamma=np.zeros(5120, np.uint16),
        scales=np.zeros(3),
        base=np.zeros(24),
        wqa=np.zeros((1280, 5120), np.uint8),
        wscale=np.zeros((1280, 160), np.uint8),
    )
    binding = hc.prepare(worker, inputs)
    try:
        expected = {
            "y": (4224, 1024),
            "norm": (5248, 1024),
            "q": (48256, 512),
            "qscale": (48768, 16),
            "coefficients": (48832, 768),
            "qa": (49600, 20480),
        }
        results = binding.output_endpoints
        assert results.keys() == expected.keys()
        frames = binding["locations"]["frame"]
        assert len(frames) == 80
        for rank, frame in enumerate(frames):
            assert binding["args"].tag(rank) == TensorArgType.INOUT
            assert binding["args"].tensor(rank) == frame.tensor()
            assert frame.nbytes == 215040
            for name, layout in expected.items():
                ep = results[name][rank]
                start = ep.address.base - frame.address.base
                assert (start, ep.nbytes) == layout
                assert ep.address.identity == frame.address.identity
                for low, high in ((7296, 48256), (70080, 70592)):
                    assert start + ep.nbytes <= low or start >= high
    finally:
        binding["batch"].close()


@pytest.mark.parametrize("keep", [False, True])
def test_ffn_down_exposes_local_and_packed_shards_only_when_retained(worker, keep):
    # Rank 0 owns three 64-column down projections. Rank 90 owns one 128-column shared projection.
    # Each has a 2304-byte code and 72-byte scale row per projection regardless of publication.
    def weights(seed, slot, panel, part, rows, cols):
        return np.zeros((rows, cols), np.uint8), np.zeros((rows, cols // 32), np.uint8)

    inputs = dict(_gate_inputs(), publish_layer_output=keep, expert_weights=weights)
    owners = ffn.expert_owners()
    _, gate_sizes = gate.score_plan(inputs, owners)
    _, sizes = ffn.expert_plan(inputs)
    base = 21504 + 16 * 10240
    routed = base + 1600 + 3 * 16 * (2304 + 72) + 2 * (192 if keep else 64)
    shared = base + 1088 + 16 * (2304 + 72)
    assert sizes[owners[0]] - gate_sizes[owners[0]] == routed + (0 if keep else 3 * 16 * 64 * 2)
    assert sizes[owners[90]] - gate_sizes[owners[90]] == shared + (0 if keep else 16 * 128 * 2)

    with SramBinding(worker) as batch:
        fields = ffn.bind_expert_fields(batch, inputs)
    try:
        args = fields["args"]
        assert len(fields["output"]) == 4
        assert len(fields["local"]) == len(fields["packed"]) == (120 if keep else 0)
        if keep:
            for index, ep in enumerate((*fields["local"], *fields["packed"])):
                rank = index % 120
                rows = 16 if index < 120 else 8
                assert ep.core == owners[rank]
                assert ep.nbytes == rows * 2 * (3 * 64 if rank < 80 else 128)
                slot = args.tensor_count() - 240 + index
                assert args.tag(slot) == TensorArgType.OUTPUT_EXISTING
                assert args.tensor(slot) == ep.tensor()
        else:
            assert args.tensor_count() == 7 + 8 + 3 + 108 + 4
    finally:
        batch.close()


@pytest.mark.parametrize("start,rescan", [(8, False), (1016, False), (1016, True)])
def test_chain_scan_registers_whole_outputs_without_prefill(worker, start, rescan):
    inputs = dict(
        options=dict(index_start=start, index_ratio=1),
        index=dict(history=[np.arange((start + 135) // 128, dtype="<u4")]),
        publish_layer_output=True,
        graph_inputs=False,
    )
    fields = retrieval.graph_fields(inputs, c1.positions(inputs, rescan=rescan))
    assert ("C1.candidate" in fields) == (not rescan)
    model = chain.Chain(worker, 0, start, False)
    for name, tag, dtype, shape, *_ in chain._specs(start):
        if name == "C1.fa" or (name == "C1.candidate" and not rescan):
            assert tag == TensorArgType.OUTPUT_EXISTING
            for core, data in fields[name].items():
                assert data is None
                model.columns.append(chain._column(name, core, tag, dtype, shape, {24 if rescan else 20: data}, start))
    with SramBinding(worker) as batch:
        with patch.object(batch, "output", wraps=batch.output) as output, patch.object(batch, "input") as initial:
            chain._allocate(batch, model)
            initial.assert_not_called()
            assert output.call_count == (80 if rescan else 200)
            for call, col in zip(output.call_args_list, model.columns, strict=True):
                assert call.args[0] == col.tensor and call.kwargs["data"] is None
    batch.close()
