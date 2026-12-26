# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate local and cross-Device collectives and cumulative destination byte counts."""

from array import array
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]


def expected_output(index, rank):
    """Use the same reference operations for the full group and its six-rank subgroup."""
    count = 8 if index < 11 or index >= 18 else 6
    result = [0] * 64
    if rank >= count:
        return result
    if index >= 18:
        result[:4] = range(701, 705) if index == 18 else range(1, 5)
        return result
    # Map subgroup calls to the equivalent full-group operation.
    op = index if index < 12 else (0, 1, 2, 3, 7, 8)[index - 12]
    if op in (0, 2):
        start = 4 * rank if op == 2 else 0
        result[:4] = range(start + 1, start + 5)
    elif op in (1, 3, 4, 5, 6) and (op != 1 or rank == 0):
        d = rank if op in (4, 6) else 0
        for s in range(count):
            n = (s + d) % 5 if op in (5, 6) else 4
            result[4 * s : 4 * s + n] = [100 * s + 4 * d + j + 1 for j in range(n)]
    elif op >= 7 and (op != 7 or rank == 0):
        n = 33 if index == 7 else (4, 4, 64, 3, 9)[op - 7]
        start = 4 * rank if op == 8 else 0
        result[:n] = [sum(100 * s + start + j + 1 for s in range(count)) for j in range(n)]
    return result


WINDOW_FLOATS = 128 * 1024
LARGE_ELEMENTS = 32768


def rank_input(r):
    data = array("f", [0]) * WINDOW_FLOATS
    for i in range(20):
        off = i * 1024 + r * 8
        data[off : off + 64] = array("f", (100 * r + j + 1 for j in range(64)))
    # Broadcast crosses a 128-byte tile boundary. Protect the first byte after the tail.
    raw = memoryview(data).cast("B")
    raw[r * 32 : r * 32 + 131] = bytes(range(131))
    raw[r * 32 + 256 + 131] = 0xA5
    base = 20480 + r * 8
    data[base : base + LARGE_ELEMENTS] = array("f", (100 * r + j + 1 for j in range(LARGE_ELEMENTS)))
    start = 120 * 4096 + 32 * r
    raw[start : start + 32] = bytes([r + 1]) * 32
    raw[start + 256 : start + 288] = bytes([r + 11]) * 32
    raw[501000:501032] = bytes([r + 1]) * 32
    return data


def check_table(out, rank, members):
    # The Host installs the group followed by the first eight broadcast buffer records.
    words = memoryview(out).cast("B")[502000:].cast("I")
    assert words[0] == rank
    for peer, endpoint in enumerate(members):
        assert tuple(words[1 + 2 * peer : 3 + 2 * peer]) == endpoint
        start = 17 + 8 * peer
        offset = 32 * peer
        assert tuple(words[start : start + 8]) == (offset, 256, offset + 256, 256, offset + 512, 2048, offset + 2560, 6)


def check_rank(r, out, rounds=1):
    base = 20480 + r * 8
    assert out[base + LARGE_ELEMENTS : base + 2 * LARGE_ELEMENTS] == array(
        "f", (2800 + 8 * (j + 1) for j in range(LARGE_ELEMENTS))
    )
    raw = memoryview(out).cast("B")
    start = 120 * 4096 + 32 * r
    assert raw[start + 128 : start + 192] == bytes([(r - 1) % 8 + 1]) * 32 + bytes([(r - 2) % 8 + 11]) * 32
    assert raw[start + 192 : start + 256] == b"".join(bytes([s + (11 if s % 2 else 1)]) * 8 for s in range(8))
    assert list(raw[start + 2560 : start + 2576].cast("I")) == [64 * rounds] * 2 + [56 * rounds] * 2
    length = rounds * 4
    assert raw[501032 : 501032 + length] == bytes([(r - 1) % 8 + 1]) * length
    assert list(raw[501064:501072].cast("I")) == [sum(range(4, length + 1, 4))] * 2
    words = memoryview(out).cast("B").cast("I")
    assert (
        list(words[base + 3 * LARGE_ELEMENTS : base + 3 * LARGE_ELEMENTS + 12])
        == [65536 * rounds, 32768 * rounds, 16384 * rounds] * 4
    )
    for i in range(20):
        off = i * 1024 + r * 8
        actual = out[off + 64 : off + 128].tolist()
        if i == 0:
            assert memoryview(out).cast("B")[off * 4 + 256 : off * 4 + 512] == bytes(range(131)) + b"\xa5" + bytes(124)
        else:
            assert actual == expected_output(i, r), (r, i)
        counters = list(words[off + 640 : off + 646])
        # AllToAllV uses one pair. The six-rank AllReduce reserves its exact per-rank capacity.
        count = 1 if i == 6 else 6
        if i == 11 and r < 6:
            count = (5, 5, 4, 4, 1, 1)[r]
        assert counters[:count] == list(words[off + 640 + count : off + 640 + 2 * count]), (r, i, counters)
        children = (r & -r).bit_length() - 1 if r else 3
        stages = {
            0: [131] if r else [],
            1: [16, 32, 64][:children],
            2: [16 * (r & -r)] if r else [],
            3: [16, 32, 64],
            7: [132] * children,
            8: [64, 32, 16],
        }
        if i in stages:
            assert counters == [n * rounds for n in stages[i]] + [0] * (6 - len(stages[i])), (r, i, counters)
        if i == 9:
            assert counters == [128 * rounds, 64 * rounds, 32 * rounds] * 2
        if i in (5, 6):
            d = r if i == 6 else 0
            assert counters[0] == rounds * 4 * sum((s + d) % 5 for s in range(8) if s != r)


@pytest.mark.device_count(1)
@pytest.mark.parametrize("mapped", [False, True], ids=["ordered", "reversed"])
def test_collective(st_platform, st_device_ids, mapped):
    entry = build_callable(
        st_platform,
        Path(__file__).parent,
        "orchestration.cpp",
        [D.INOUT] * 8 + [D.SCALAR],
        [("kernel.cpp", [D.INOUT])],
    )
    worker = Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph")
    try:
        worker.init()
        memory = worker.device_memory()
        args = TaskArgs()
        windows = []
        for core_index in range(8):
            r = 7 - core_index if mapped else core_index
            w = memory.get_base_addr(coreid=2 * core_index + 1)
            windows.append((r, w))
            data = rank_input(r)
            worker.copy_to(w, data)
            args.add_tensor(w.tensor(shapes=(WINDOW_FLOATS,), dtype=DataType.FLOAT32), TensorArgType.INOUT)
        args.add_scalar(int(mapped))
        members = [(st_device_ids[0], 2 * i + 1) for i in range(8)]
        if mapped:
            members.reverse()
        registration = worker.register(entry)
        # Replay the same SRAM without a second upload. Each run retires before the next.
        for rounds in (1, 2, 3):
            worker.run(registration, args, CallConfig())
            for r, w in windows:
                out = array("f", [0]) * WINDOW_FLOATS
                worker.copy_from(out, w)
                check_table(out, r, members)
                check_rank(r, out, rounds)
    finally:
        worker.close()


@pytest.mark.device_count(4, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
@pytest.mark.parametrize("kernel", ["kernel.cpp", "missing_sender.cpp"], ids=["normal", "missing-sender"])
def test_domain_collectives(st_platform, st_device_ids, kernel, capfd):
    """Interleave physical Devices with identical Core IDs and asymmetric offsets."""
    devices = list(reversed(st_device_ids))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent,
                "domain.cpp",
                [D.INOUT] * 2 + [D.SCALAR] * 4,
                [(kernel, [D.INOUT])],
            )
        )
        worker.init()
        # Both operators must reject an inconsistent order before processing any input.
        for operator in (hc_ffn, wo_input):
            with pytest.raises(ValueError, match="Worker device order"):
                operator.prepare(worker, {}, device_ids=st_device_ids)
        windows = []
        bindings = [TaskArgs() for _ in devices]
        host = worker.create_buffer(WINDOW_FLOATS * 4)
        try:
            for r in range(8):
                child = r % 4
                w = worker.device_memory(worker_id=child).get_base_addr(coreid=1 + 2 * (r // 4))
                windows.append(w)
                host.host_view()[:] = rank_input(r).tobytes()
                worker.copy_to(w, host)
                bindings[child].add_tensor(
                    w.tensor(shapes=(WINDOW_FLOATS,), dtype=DataType.FLOAT32), TensorArgType.INOUT
                )
            for binding in bindings:
                for device in devices:
                    binding.add_scalar(device)

            def launch(orch, _args, _config):
                orch.submit_next_level_group(entry, bindings, CallConfig(), workers=list(range(4)))

            program = worker.register(launch, kind="orch")
            if kernel == "missing_sender.cpp":
                with pytest.raises(RuntimeError):
                    worker.submit(program).wait(timeout=60)
                assert "WSE DMA counter wait timed out" in capfd.readouterr().err
                return
            worker.submit(program).wait(timeout=120)
            for r, w in enumerate(windows):
                worker.copy_from(host, w)
                out = array("f", bytes(host.host_view()))
                check_table(out, r, [(devices[i % 4], 1 + 2 * (i // 4)) for i in range(8)])
                check_rank(r, out)
        finally:
            worker.release_buffer(host)
    finally:
        worker.close()
