# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""URMA uses explicit ordinary GM offsets and the existing SRAM allocator."""

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType, TaskArgs, TensorArgType, _remote_sidecar_for


@pytest.fixture
def memory():
    with Worker(WorkerSpec(2, device_id=3), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        yield worker.device_memory()


def test_urma_gm_view_keeps_window_identity(memory):
    root = memory.get_base_addr(memory="global")
    view = memory.urma_alloc("global", offset=128, shape=(16,), dtype=DataType.UINT32)
    assert view.global_addr == root.global_addr + 128
    assert view.l2_addr == root.l2_addr + 128
    assert view.global_addr >> 48 == 3
    memory.urma_free(view)
    assert view.tensor((16,), DataType.UINT32) == (root + 128).tensor((16,), DataType.UINT32)


def test_urma_sram_shares_local_allocator(memory):
    (local,) = memory.alloc_local([2], shape=(1,), dtype=DataType.UINT8)
    peer = memory.urma_alloc("local", coreid=2, shape=(129,), dtype=DataType.UINT8)
    assert peer.l2_addr == local.l2_addr + 128
    address, identity = peer.base, peer.identity
    memory.urma_free(peer)
    (reused,) = memory.alloc_local([2], shape=(129,), dtype=DataType.UINT8)
    assert reused.base == address and reused.identity != identity
    memory.free_local([local, reused])


def test_urma_output_allows_only_peer_writes():
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)])
    with Worker(spec, platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        addr = worker.device_memory(worker_id=1).get_base_addr(coreid=2)
        owner = TaskArgs()
        owner.add_tensor(addr.tensor((4,), DataType.UINT32), TensorArgType.OUTPUT)

        def bind(access):
            peer = TaskArgs()
            peer.add_peer_tensor(owner.tensor(0), access)
            bindings = {}
            _remote_sidecar_for(peer, bindings)
            members = [peer, owner]
            worker._bind_wse_peer_tensors([0, 1], members, [bindings[peer], ()])
            return members[0].scalar(0)

        assert bind(TensorArgType.OUTPUT) == addr.global_addr
        for access in (TensorArgType.INPUT, TensorArgType.INOUT):
            with pytest.raises(ValueError, match="owner boundary view"):
                bind(access)
