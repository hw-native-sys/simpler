# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cross-Device SRAM and GM URMA through independent destination Batcher memory."""

import contextlib
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.urma.program import make_worker, read_words, register_group

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]

LANE_WORDS = 24576
LINEAR_WORDS = 20481
GUARD = 0xFFFFFFFF

KERNELS = Path(__file__).parent / "kernels"


def _exchange(program, devices, members, *, invalid=False):
    worker = make_worker(devices)
    try:
        entry = worker.register(program)
        worker.init()
        bindings, targets = [], []
        for rank, child in enumerate(members):
            memory = worker.device_memory(worker_id=child)
            source = memory.get_base_addr(coreid=2)
            target = memory.get_base_addr(coreid=8)
            notices = target + 2 * LANE_WORDS * 4
            targets.append(target)
            upload(worker, target, np.full(2 * LANE_WORDS, GUARD, dtype=np.uint32))
            upload(worker, notices, np.zeros(4, dtype=np.uint32))
            args = TaskArgs()
            for window, words in ((source, 2 * LANE_WORDS), (target, 2 * LANE_WORDS), (notices, 4)):
                args.add_tensor(window.tensor((words,), DataType.UINT32), TensorArgType.INOUT)
            peer = devices[members[1 - rank]]
            remote = memory.get_l2_addr(coreid=8, deviceid=peer)
            if invalid and rank == 0:
                remote += 1 << 47
            for value in (1 - rank, remote, source.l2_addr, notices.l2_addr):
                args.add_scalar(value)
            bindings.append(args)

        handle = register_group(worker, entry, bindings, members)
        if invalid:
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=60)
            return
        worker.submit(handle).wait(timeout=60)
        for rank, target in enumerate(targets):
            expected = np.full((2, LANE_WORDS), GUARD, dtype=np.uint32)
            origin = devices[members[1 - rank]] * 50000
            source = np.arange(expected.size, dtype=np.uint32).reshape(expected.shape) + origin
            expected[:, :LINEAR_WORDS] = source[:, :LINEAR_WORDS]
            for row in range(4):
                src = LINEAR_WORDS + row * 768
                dst = LINEAR_WORDS + 16 + row * 1024
                expected[:, dst : dst + 512] = source[:, src : src + 512]
            result = read_words(worker, target, expected.size + 4)
            np.testing.assert_array_equal(result[:-4], expected.ravel())
            np.testing.assert_array_equal(result[-4:], [LINEAR_WORDS * 4, 4 * 512 * 4] * 2)
    finally:
        with contextlib.suppress(RuntimeError) if invalid else contextlib.nullcontext():
            worker.close()


@pytest.fixture
def exchange_program(st_platform):
    signature = [D.INOUT] * 3 + [D.SCALAR] * 4
    return build_callable(
        st_platform, KERNELS, "orchestration.cpp", signature, [("exchange.cpp", signature + [D.SCALAR])]
    )


@pytest.mark.device_count(3)
def test_urma_rank_order_and_sparse_subgroup(exchange_program):
    """Two PEs per sender use group ranks even when physical IDs and worker indices differ."""
    _exchange(exchange_program, [0x8000, 17, 0xFFFF], [2, 0])


@pytest.mark.device_count(2)
def test_urma_abort_then_reopen(exchange_program, st_device_ids, capfd):
    _exchange(exchange_program, st_device_ids, [0, 1], invalid=True)
    assert "WSE URMA address outside local application region" in capfd.readouterr().err
    _exchange(exchange_program, st_device_ids, [0, 1])


def _expected_blocks(sources, to, guard, payload, src_stride, dst_stride):
    expected = guard.copy()
    # Each operation has four blocks, one per source/destination memory pair.
    for source_id, source in enumerate(sources):
        for op in range(2):
            block = 4 * op + 2 * source_id + to
            for row in range(2):
                src = op * payload + row * src_stride
                dst = row * dst_stride
                expected[block, dst : dst + payload] = source[src : src + payload]
    return expected


@pytest.mark.device_count(8, aligned=True)
def test_urma_gm_and_pull(st_platform, st_device_ids):
    """Exercise both operations and all four SRAM/GM endpoint combinations in the real L2 processes."""
    program = build_callable(
        st_platform,
        KERNELS,
        "orchestration.cpp",
        [D.INOUT] * 5 + [D.SCALAR] * 13,
        [("gm_exchange.cpp", [D.INOUT] * 5 + [D.SCALAR] * 14)],
        entry_prefix="gm",
    )
    words, payload = 4096, 1024
    devices = sorted(st_device_ids)
    peers = {3: 7, 7: 3}
    bindings = []
    with make_worker(devices) as worker:
        entry = worker.register(program)
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(len(devices))]
        launch_entry = register_group(worker, entry, bindings)
        # Reallocate for the second round. Each region holds one source and eight destination blocks.
        for epoch, (src_stride, dst_stride) in enumerate(((payload, payload), (1536, 2048)), start=1):
            bindings.clear()
            windows = []
            for rank, mem in enumerate(memories):
                notice = mem.urma_alloc("local", coreid=2, shape=(8,), dtype=DataType.UINT32)
                sram = mem.urma_alloc("local", coreid=2, shape=(9 * words,), dtype=DataType.UINT32)
                gm = mem.urma_alloc("global", offset=256 * (rank + 1), shape=(9 * words,), dtype=DataType.UINT32)
                windows.append((sram, gm, sram + words * 4, gm + words * 4, notice))

            guard = np.full((8, words), GUARD, dtype=np.uint32)
            sources = {}
            for rank, local in enumerate(windows):
                args = TaskArgs()
                for address, extent in zip(local, (words, words, 8 * words, 8 * words, 8), strict=True):
                    args.add_tensor(address.tensor((extent,), DataType.UINT32), TensorArgType.INOUT)
                peer = peers.get(rank, rank)
                for scalar in (devices[peer], epoch, peer):
                    args.add_scalar(scalar)
                for address in (*windows[peer], *local):
                    args.add_scalar(address.l2_addr)
                bindings.append(args)
                for address in local[2:4]:
                    upload(worker, address, guard)
                upload(worker, local[4], np.zeros(8, dtype=np.uint32))
                if rank in peers:
                    first = np.arange(words, dtype=np.uint32) + epoch * 1000000 + devices[rank] * 1000
                    sources[rank] = (first, first + 100)
                    for address, source in zip(local[:2], sources[rank], strict=True):
                        upload(worker, address, source)

            worker.submit(launch_entry).wait(timeout=90)
            for rank, (sram, gm, dst_sram, dst_gm, notice) in enumerate(windows):
                for to, address in enumerate((dst_sram, dst_gm)):
                    expected = guard
                    if rank in peers:
                        expected = _expected_blocks(sources[peers[rank]], to, guard, payload, src_stride, dst_stride)
                    np.testing.assert_array_equal(read_words(worker, address, guard.size), expected.ravel())
                np.testing.assert_array_equal(read_words(worker, notice, 8), 2 * payload * 4 if rank in peers else 0)
                for region in (sram, gm, notice):
                    memories[rank].urma_free(region)
