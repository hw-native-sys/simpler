# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cross-domain SRAM and GM transfers through the PE URMA port on two four-Device domains."""

import contextlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from tests.st.wse.host_build_graph.scene_helpers import DEFAULT_CORES, build_callable
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.test_recovery import build_startup_fault
from tests.ut.py.test_sim_startup_failure import _run_startup_process

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
]

LANE_WORDS = 24576
GUARD = 0xFFFFFFFF


def _worker(devices):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="wsesim",
        runtime="host_build_graph",
    )


def _build(platform):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.INOUT] * 3 + [D.SCALAR] * 3,
        [("exchange.cpp", [D.INOUT] * 3 + [D.SCALAR] * 4)],
    )


def _bind(worker, child, peer, epoch, fault):
    memory = worker.device_memory(worker_id=child)
    source = memory.get_base_addr(coreid=2)
    target = memory.get_base_addr(coreid=8)
    notices = target + 2 * LANE_WORDS * 4
    args = TaskArgs()
    for window, words in ((source, 2 * LANE_WORDS), (target, 2 * LANE_WORDS), (notices, 6)):
        args.add_tensor(window.tensor(shapes=(words,), dtype=DataType.UINT32), TensorArgType.INOUT)
    upload(worker, target, np.full(2 * LANE_WORDS, GUARD, dtype=np.uint32))
    upload(worker, notices, np.zeros(6, dtype=np.uint32))
    for scalar in (peer, epoch, fault):
        args.add_scalar(scalar)
    return args, target


def _check(worker, target, device, peer, epoch):
    expected = np.full((2, LANE_WORDS), GUARD, dtype=np.uint32)
    if device != peer:
        source = np.arange(2 * LANE_WORDS, dtype=np.uint32).reshape(2, LANE_WORDS) + epoch * 1000000 + peer * 50000
        expected[:, :20480] = source[:, :20480]
        for row in range(4):
            start = 20480 + row * 768
            dest = 20496 + row * 1024
            expected[:, dest : dest + 512] = source[:, start : start + 512]
    result = worker.create_buffer(expected.nbytes + 6 * 4)
    try:
        worker.copy_from(result, target)
        words = np.frombuffer(bytes(result.host_view()), dtype=np.uint32)
    finally:
        worker.release_buffer(result)
    np.testing.assert_array_equal(words[:-6].reshape(expected.shape), expected, err_msg=f"Device {device} payload")
    np.testing.assert_array_equal(words[-6:], epoch if device != peer else 0, err_msg=f"Device {device} notice")


def _exchange(program, devices, *, fault=0, startup_fault=False):
    worker = _worker(devices)
    entry = worker.register(program)
    left, right = devices[len(devices) // 2 - 1], devices[-1]
    peers = {left: right, right: left}

    def launch(orch, _args, _config):
        orch.submit_next_level_group(entry, bindings, CallConfig(), workers=list(range(len(devices))))

    try:
        worker.init()
        launch_entry = worker.register(launch, kind="orch")
        for epoch in (1, 2):
            bindings, targets = [], []
            for child, device in enumerate(devices):
                args, target = _bind(
                    worker, child, peers.get(device, device), epoch, fault if device == left or fault == 3 else 0
                )
                bindings.append(args)
                targets.append(target)
            if startup_fault and epoch == 1:
                notices = [target + 2 * LANE_WORDS * 4 for target in targets]
                for notice in notices:
                    upload(worker, notice, np.full(6, GUARD, dtype=np.uint32))
                with pytest.raises(RuntimeError, match="RunPreparationRefused"):
                    worker.submit(launch_entry).wait(timeout=30)
                marker = Path(os.environ["SIM_STARTUP_FAULT_MARKER"])
                assert marker.stat().st_size == 0
                marker.unlink()
                for notice in notices:
                    np.testing.assert_array_equal(_read(worker, notice, 6), GUARD)
                # Retry the same submission with the same notification windows.
            if fault:
                with pytest.raises(RuntimeError):
                    worker.submit(launch_entry).wait(timeout=90)
                return
            worker.submit(launch_entry).wait(timeout=90)
            assert len(devices) == len(targets)
            for child, device in enumerate(devices):
                _check(worker, targets[child], device, peers.get(device, device), epoch)
    finally:
        # A failed in-core invocation can poison the L2 lane.
        with contextlib.suppress(RuntimeError) if fault else contextlib.nullcontext():
            worker.close()


@pytest.mark.manual(["wsesim"])
@pytest.mark.device_count(2)
@pytest.mark.parametrize(
    ("thread", "single_peer"),
    [("wse-0-0", False), (f"wse-core-{DEFAULT_CORES - 1}", False), (f"wse-core-{DEFAULT_CORES - 1}", True)],
    ids=["worker", "service", "service-one-peer"],
)
def test_urma_startup_rollback(tmp_path, st_device_ids, thread, single_peer):
    """A failed worker or service thread creation must leave external Notify words untouched."""
    library = build_startup_fault(tmp_path, "create", thread)
    env = os.environ.copy()
    marker = tmp_path / "armed"
    marker.write_bytes(b"allow-one" if single_peer else b"")
    env["SIM_STARTUP_FAULT_MARKER"] = str(marker)
    preload = "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"
    env[preload] = os.pathsep.join(filter(None, (env.get(preload), str(library))))
    probe = (
        "from tests.st.wse.host_build_graph.urma.test_urma import _build, _exchange\n"
        f"_exchange(_build('wsesim'), {list(st_device_ids)!r}, startup_fault=True)"
    )
    code, output = _run_startup_process([sys.executable, "-c", probe], env)
    failures = output.count("SIM_STARTUP_CREATE_EAGAIN")
    assert code == 0 and 1 <= failures <= len(st_device_ids), output
    if single_peer:
        assert failures == 1, output


@pytest.mark.device_count(2)
def test_urma_single_device_domains(st_platform, st_device_ids):
    _exchange(_build(st_platform), sorted(st_device_ids))


@pytest.mark.device_count(8, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
def test_bidirectional_urma(st_platform, st_device_ids):
    _exchange(_build(st_platform), sorted(st_device_ids))


@pytest.mark.device_count(8, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        (1, "unknown, stale or unauthorized WSE URMA window"),
        (2, "unreleased URMA ticket"),
        (3, "WSE URMA wait timed out"),
    ],
    ids=["stale-generation", "missing-release", "missing-notification"],
)
def test_urma_abort_then_reopen(st_platform, st_device_ids, capfd, fault, reason):
    program = _build(st_platform)
    devices = sorted(st_device_ids)
    _exchange(program, devices, fault=fault)
    assert reason in capfd.readouterr().err
    _exchange(program, devices)


def _read(worker, address, words):
    result = worker.create_buffer(words * 4)
    try:
        worker.copy_from(result, address)
        return np.frombuffer(bytes(result.host_view()), dtype="<u4")
    finally:
        worker.release_buffer(result)


@pytest.mark.device_count(2)
@pytest.mark.parametrize(
    "mode",
    range(9),
    ids=[
        "valid",
        "write-input",
        "update-input",
        "notify-input",
        "notify-pool",
        "past-view",
        "read-output",
        "update-output",
        "write-output",
    ],
)
def test_urma_managed_boundary(st_platform, st_device_ids, capfd, mode):
    """Reject invalid window declarations before either Device can write data or clear a notice."""
    devices = sorted(st_device_ids)
    output = mode >= 6
    valid = mode in (0, 8)
    signature = [D.IN, D.IN, D.OUT if output else D.INOUT, D.INOUT, D.SCALAR, D.SCALAR]
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "managed_orchestration.cpp",
        signature,
        [("managed_exchange.cpp", signature)],
        pools=((2, 256),),
    )
    bindings, windows = [], []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=[0, 1])

    with _worker(devices) as worker:
        # The grouped launch supplies each chip's private pool as its last tensor.
        entry = worker.register(program.chip)
        worker.init()
        for child in range(2):
            memory = worker.device_memory(worker_id=child)
            gm, sram = memory.get_base_addr(memory="global"), memory.get_base_addr(coreid=2)
            windows.append((gm, sram))
            upload(worker, gm, np.full(25, child + 1, dtype="<u4"))
            upload(worker, sram, np.full(128, GUARD, dtype="<u4"))
            args = TaskArgs()
            tensors = ((gm, 32), (sram, 4), (gm + 64, 32), (sram + 64, 4), (sram + 256, 256))
            for i, (address, size) in enumerate(tensors):
                tag = TensorArgType.INPUT if i < 2 else TensorArgType.INOUT
                if output and i == 2:
                    tag = TensorArgType.OUTPUT_EXISTING
                args.add_tensor(address.tensor((size,), DataType.UINT8), tag)
            args.add_scalar(devices[1 - child])
            args.add_scalar(mode)
            bindings.append(args)
        handle = worker.register(launch, kind="orch")
        if not valid:
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=90)
            reason = "overlaps WSE graph pool" if mode == 4 else "outside writable boundary"
            if mode == 6:
                reason = "outside readable boundary"
            assert reason in capfd.readouterr().err
        else:
            worker.submit(handle).wait(timeout=90)
        for child, (gm, sram) in enumerate(windows):
            payload = np.full(25, child + 1, dtype="<u4")
            notices = np.full(128, GUARD, dtype="<u4")
            if valid and child == 1:
                payload[16:24] = 1
                notices[16] = 1
            np.testing.assert_array_equal(_read(worker, gm, 25), payload)
            np.testing.assert_array_equal(_read(worker, sram, 128), notices)


@pytest.mark.device_count(8, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
def test_urma_gm_and_pull(st_platform, st_device_ids):
    """Exercise both operations and all four SRAM/GM endpoint combinations in the real L2 processes."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "gm_orchestration.cpp",
        [D.INOUT] * 5 + [D.SCALAR] * 2,
        [("gm_exchange.cpp", [D.INOUT] * 5 + [D.SCALAR] * 3)],
    )
    words, payload, src_stride, dst_stride = 4096, 1024, 1536, 2048
    devices = sorted(st_device_ids)
    peers = {devices[3]: devices[7], devices[7]: devices[3]}
    worker = _worker(devices)
    entry = worker.register(program)
    bindings = []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=list(range(8)))

    try:
        worker.init()
        launch_entry = worker.register(launch, kind="orch")
        for epoch in (1, 2):
            bindings.clear()
            targets = {}
            for child, device in enumerate(devices):
                mem = worker.device_memory(worker_id=child)
                sram, gm = mem.get_base_addr(coreid=2), mem.get_base_addr(memory="global")
                srcs, dsts, notice = (sram, gm), (sram + 32768, gm + 32768), sram + 196608
                args = TaskArgs()
                addresses = (*srcs, *dsts, notice)
                extents = (words, words, 8 * words, 8 * words, 8)
                assert len(addresses) == len(extents)
                for index, address in enumerate(addresses):
                    extent = extents[index]
                    args.add_tensor(address.tensor(shapes=(extent,), dtype=DataType.UINT32), TensorArgType.INOUT)
                args.add_scalar(peers.get(device, device))
                args.add_scalar(epoch)
                bindings.append(args)
                if device not in peers:
                    continue
                for i, address in enumerate(srcs):
                    upload(worker, address, np.arange(words, dtype="<u4") + epoch * 1000000 + device * 1000 + i * 100)
                for address in dsts:
                    upload(worker, address, np.full(8 * words, GUARD, dtype="<u4"))
                upload(worker, notice, np.zeros(8, dtype="<u4"))
                targets[device] = dsts, notice
            worker.submit(launch_entry).wait(timeout=90)
            for device, (dsts, notice) in targets.items():
                for to, address in enumerate(dsts):
                    expected = np.full(8 * words, GUARD, dtype="<u4")
                    for from_ in range(2):
                        for op in range(2):
                            block = words * (4 * op + 2 * from_ + to)
                            for row in range(2):
                                start = block + row * dst_stride
                                expected[start : start + payload] = (
                                    epoch * 1000000
                                    + peers[device] * 1000
                                    + from_ * 100
                                    + op * payload
                                    + row * src_stride
                                    + np.arange(payload, dtype="<u4")
                                )
                    np.testing.assert_array_equal(_read(worker, address, 8 * words), expected)
                    if to == 1:
                        sibling = worker.device_memory(worker_id=devices.index(device) - 1)
                        alias = sibling.get_base_addr(memory="global") + 32768
                        np.testing.assert_array_equal(_read(worker, alias, 8 * words), expected)
                np.testing.assert_array_equal(_read(worker, notice, 8), np.full(8, epoch, dtype="<u4"))
    finally:
        worker.close()


@pytest.mark.device_count(8, aligned=True)
@pytest.mark.usefixtures("shared_domain_profile")
def test_urma_kv_page_reuse(st_platform, st_device_ids):
    """Reuse two domain-shared GM pools after each Ready, three Pulls, validation and ACK."""
    signature = [D.INOUT] * 2 + [D.SCALAR] * 2
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "kv_orchestration.cpp",
        signature,
        [("kv_exchange.cpp", signature)],
    )
    devices = sorted(st_device_ids)
    rounds, page_words = 32, 128 * 320 // 4
    guard = np.full((4, page_words), GUARD, dtype=np.uint32)
    bindings = []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=list(range(8)))

    with _worker(devices) as worker:
        entry = worker.register(program)
        worker.init()
        for child in range(8):
            memory = worker.device_memory(worker_id=child)
            pool, notice = memory.get_base_addr(memory="global"), memory.get_base_addr(coreid=2)
            if child % 4 == 3:
                upload(worker, pool, guard)
                upload(worker, notice, np.zeros(1, dtype=np.uint32))
            args = TaskArgs()
            args.add_tensor(pool.tensor(shapes=guard.shape, dtype=DataType.UINT32), TensorArgType.INOUT)
            args.add_tensor(notice.tensor(shapes=(1,), dtype=DataType.UINT32), TensorArgType.INOUT)
            args.add_scalar(devices[7 if child < 4 else 3])
            args.add_scalar(rounds)
            bindings.append(args)
        worker.submit(worker.register(launch, kind="orch")).wait(timeout=90)

        source = np.arange(guard.size, dtype=np.uint32).reshape(guard.shape) + rounds * guard.size
        target = guard.copy()
        target[:3] = source[[2, 0, 3]]
        source[1] = target[rounds % 3]
        for child, expected in ((3, source), (7, target)):
            memory = worker.device_memory(worker_id=child)
            actual = _read(worker, memory.get_base_addr(memory="global"), guard.size)
            np.testing.assert_array_equal(actual, expected.ravel())
            np.testing.assert_array_equal(_read(worker, memory.get_base_addr(coreid=2), 1), [rounds])
