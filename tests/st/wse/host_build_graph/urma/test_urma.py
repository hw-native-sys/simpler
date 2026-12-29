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
import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import _CTRL_WSE_BATCHER_ATTACH

from simpler_setup.environment import PROJECT_ROOT
from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import build_profile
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
CONTENTION_WORDS = 4096


@pytest.fixture(scope="session")
def _single_payload_pool(tmp_path_factory):
    """Build private test libraries with a Batcher pool that holds exactly one payload."""
    directory = tmp_path_factory.mktemp("single-payload-batcher")
    source = PROJECT_ROOT / "src/wse/platform/config/default_simulation.json"
    spec = json.loads(source.read_text())
    spec["hardware"].update(core_count=8, batcher_gm_bytes=CONTENTION_WORDS * 4)
    config = directory / "model.json"
    config.write_text(json.dumps(spec))
    cache = RuntimeBuilder._CACHE_DIR / "wse" / "single-payload-batcher"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return build_profile(config, directory, cache_dir=cache)


def _worker(devices):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="wsesim",
        runtime="host_build_graph",
    )


def _build(platform, *, source_output=False):
    signature = [D.OUT if source_output else D.INOUT, D.INOUT, D.INOUT]
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        signature + [D.SCALAR] * 8,
        [("exchange.cpp", signature + [D.SCALAR] * 9)],
    )


def _bind(worker, child, peer, peer_rank, epoch, fault, *, source_output=False):
    memory = worker.device_memory(worker_id=child)
    source = memory.get_base_addr(coreid=2)
    target = memory.get_base_addr(coreid=8)
    notices = target + 2 * LANE_WORDS * 4
    args = TaskArgs()
    for i, (window, words) in enumerate(((source, 2 * LANE_WORDS), (target, 2 * LANE_WORDS), (notices, 6))):
        tag = TensorArgType.OUTPUT_EXISTING if i == 0 and source_output else TensorArgType.INOUT
        args.add_tensor(window.tensor(shapes=(words,), dtype=DataType.UINT32), tag)
    upload(worker, target, np.full(2 * LANE_WORDS, GUARD, dtype=np.uint32))
    upload(worker, notices, np.zeros(6, dtype=np.uint32))
    peer_target = memory.get_l2_addr(coreid=8, deviceid=peer)
    assert source.l2_addr == memory.get_l2_addr(coreid=2)
    for scalar in (
        peer,
        epoch,
        4 if source_output else fault,
        peer_rank,
        peer_target,
        peer_target + 2 * LANE_WORDS * 4,
        source.l2_addr,
        notices.l2_addr,
    ):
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


def _exchange(program, devices, *, fault=0, startup_fault=False, source_output=False, participants=None):
    worker = _worker(devices)
    entry = worker.register(program)
    participants = list(range(len(devices))) if participants is None else participants
    active_devices = [devices[child] for child in participants]
    ranks = {device: rank for rank, device in enumerate(active_devices)}
    left, right = active_devices[len(active_devices) // 2 - 1], active_devices[-1]
    peers = {left: right, right: left}

    def launch(orch, _args, _config):
        orch.submit_next_level_group(entry, bindings, CallConfig(), workers=participants)

    try:
        worker.init()
        launch_entry = worker.register(launch, kind="orch")
        for epoch in (1, 2):
            bindings, targets = [], []
            for child in participants:
                device = devices[child]
                peer = peers.get(device, device)
                args, target = _bind(
                    worker,
                    child,
                    peer,
                    ranks[peer],
                    epoch,
                    fault if device == left or fault == 3 else 0,
                    source_output=source_output,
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
                # A failed launch did not change the notices. Initialize them explicitly before retry.
                for notice in notices:
                    upload(worker, notice, np.zeros(6, dtype=np.uint32))
            if fault:
                with pytest.raises(RuntimeError):
                    worker.submit(launch_entry).wait(timeout=90)
                return
            worker.submit(launch_entry).wait(timeout=90)
            for device, target in zip(active_devices, targets, strict=True):
                _check(worker, target, device, peers.get(device, device), epoch)
    finally:
        # A failed in-core invocation can poison the L2 lane.
        with contextlib.suppress(RuntimeError) if fault else contextlib.nullcontext():
            worker.close()


@pytest.mark.manual(["wsesim"])
@pytest.mark.device_count(2)
@pytest.mark.parametrize(
    ("thread", "single_peer"),
    [("wse-0-0", False), (f"wse-core-{DEFAULT_CORES - 2}", False), (f"wse-core-{DEFAULT_CORES - 2}", True)],
    ids=["worker", "last-core", "last-core-one-peer"],
)
def test_urma_startup_rollback(tmp_path, st_device_ids, thread, single_peer):
    """A failed run worker creation must leave external Notify words untouched, even with a resident service."""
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
def test_urma_partial_attach_rollback(tmp_path, monkeypatch, st_device_ids, capfd):
    """If a later peer cannot attach, reap the earlier attached workers and allow a fresh session."""
    devices = sorted(st_device_ids)
    fork = os.fork
    children, attached = [], []
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    init_directory = Worker._init_wse_logical_directory

    def record_fork():
        pid = fork()
        if pid:
            children.append(pid)
        return pid

    def remove_backing_after_first_attach(worker, deadline):
        real_worker = worker._worker

        class FaultyControl:
            def control_payload(self, worker_type, child, opcode, payload, timeout):
                # Send the real control RPC. Once the first child has attached,
                # remove its backing so the next child's real RPC must fail.
                result = real_worker.control_payload(worker_type, child, opcode, payload, timeout)
                if opcode == _CTRL_WSE_BATCHER_ATTACH:
                    attached.append(child)
                    if len(attached) == 1:
                        (directory,) = tmp_path.glob("simpler-device-group-*")
                        (directory / f"batcher-{devices[child]}").unlink()
                return result

        worker._worker = FaultyControl()
        try:
            init_directory(worker, deadline)
        finally:
            worker._worker = real_worker

    with monkeypatch.context() as patch, _worker(devices) as worker:
        patch.setattr(os, "fork", record_fork)
        patch.setattr(Worker, "_init_wse_logical_directory", remove_backing_after_first_attach)
        with pytest.raises(RuntimeError, match="prepare_batcher_peers"):
            worker.init()
        assert "WSE Batcher peer backing" in capfd.readouterr().err
        assert attached == [0]
        assert len(children) == 2
        for pid in children:
            with pytest.raises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        assert not list(tmp_path.iterdir())

    with _worker(devices) as fresh:
        fresh.init()
        for child, device in enumerate(devices):
            memory = fresh.device_memory(worker_id=child)
            assert memory.get_base_addr(memory="global").l2_addr == memory.get_l2_addr(memory="global", deviceid=device)
    assert not list(tmp_path.iterdir())


@pytest.mark.device_count(2)
@pytest.mark.parametrize("source_output", [False, True], ids=["inout", "produced-out"])
def test_urma_single_device_domains(st_platform, st_device_ids, source_output):
    _exchange(_build(st_platform, source_output=source_output), sorted(st_device_ids), source_output=source_output)


@pytest.mark.device_count(3)
def test_urma_rank_order_and_sparse_subgroup(st_platform):
    """Peer rank is scoped to group order, not session index or physical Device ID."""
    # The group excludes worker 1, and its participant order differs from the session.
    # Physical IDs with the high bit set also exercise the internal unsigned L3 mapping.
    _exchange(_build(st_platform), [0x8000, 17, 0xFFFF], participants=[2, 0])


@pytest.mark.device_count(8, aligned=True)
def test_bidirectional_urma(st_platform, st_device_ids):
    _exchange(_build(st_platform), sorted(st_device_ids))


@pytest.mark.device_count(2)
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        (1, "WSE URMA"),
        (2, "unreleased URMA ticket"),
        (3, "WSE URMA wait timed out"),
        (5, "WSE URMA"),
        (6, "WSE URMA"),
    ],
    ids=[
        "invalid-peer-address",
        "missing-release",
        "missing-notification",
        "invalid-peer-rank",
        "native-local-address",
    ],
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
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    ids=[
        "valid",
        "write-input",
        "read-into-input",
        "notify-input",
        "notify-pool",
        "past-view",
        "passive-read-source",
        "strided-valid",
        "strided-hole",
        "overlapping-view",
        "passive-read-out",
    ],
)
def test_urma_managed_boundary(st_platform, st_device_ids, capfd, mode):
    """Validate ordinary binding permissions and a Read whose source submits no URMA operation."""
    devices = sorted(st_device_ids)
    signature = [D.OUT if mode == 10 else D.IN, D.IN, D.INOUT, D.INOUT]
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "managed_orchestration.cpp",
        signature + [D.SCALAR] * 8,
        [("managed_exchange.cpp", signature + [D.SCALAR] * 9)],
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
            tensors = ((gm, 40), (sram, 4), (gm + 64, 32), (sram + 64, 4), (sram + 256, 256))
            for i, (address, size) in enumerate(tensors):
                tag = TensorArgType.INPUT if i < 2 else TensorArgType.INOUT
                if i == 0 and mode == 10:
                    tag = TensorArgType.OUTPUT_EXISTING
                if i == 0 and mode in (7, 8):
                    tensor = address.tensor((2, 16), DataType.UINT8, strides=(24, 1))
                elif i == 0 and mode == 9:
                    tensor = address.tensor((2, 24), DataType.UINT8, strides=(8, 1))
                else:
                    tensor = address.tensor((size,), DataType.UINT8)
                args.add_tensor(tensor, tag)
            peer = devices[1 - child]
            pull = mode in (2, 6, 10)
            remote = memory.get_l2_addr(memory="global", deviceid=peer) + (0 if pull or mode == 1 else 64)
            notify_offset = 256 if mode == 4 else 0 if mode == 3 else 64
            notice = memory.get_l2_addr(coreid=2, deviceid=peer) + notify_offset
            if mode in (0, 6, 7, 9) and child == 1:
                upload(worker, sram + 64, np.zeros(1, dtype="<u4"))
            for scalar in (peer, mode, 1 - child, remote, notice, gm.l2_addr, (gm + 64).l2_addr, (sram + 64).l2_addr):
                args.add_scalar(scalar)
            bindings.append(args)
        handle = worker.register(launch, kind="orch")
        if mode not in (0, 6, 7, 9):
            with pytest.raises(RuntimeError):
                worker.submit(handle).wait(timeout=90)
            reason = "accesses a graph-owned SRAM pool" if mode == 4 else "outside an ordinary callable binding"
            assert reason in capfd.readouterr().err
            # Runtime endpoint validation fails during execution and poisons the
            # group; device-memory copy is no longer admitted. Native UT checks
            # that invalid requests do not modify the destination or notification.
            return
        worker.submit(handle).wait(timeout=90)
        for child, (gm, sram) in enumerate(windows):
            payload = np.full(25, child + 1, dtype="<u4")
            notices = np.full(128, GUARD, dtype="<u4")
            if mode in (0, 6, 7, 9) and child == 1:
                payload[16:24] = 1
                notices[16] = 1
            np.testing.assert_array_equal(_read(worker, gm, 25), payload)
            np.testing.assert_array_equal(_read(worker, sram, 128), notices)


@pytest.mark.device_count(8, aligned=True)
def test_urma_gm_and_pull(st_platform, st_device_ids):
    """Exercise both operations and all four SRAM/GM endpoint combinations in the real L2 processes."""
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "gm_orchestration.cpp",
        [D.INOUT] * 5 + [D.SCALAR] * 13,
        [("gm_exchange.cpp", [D.INOUT] * 5 + [D.SCALAR] * 14)],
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
            inactive_gm = []
            for child, device in enumerate(devices):
                mem = worker.device_memory(worker_id=child)
                sram, gm = mem.get_base_addr(coreid=2), mem.get_base_addr(memory="global")
                srcs, dsts, notice = (sram, gm), (sram + 32768, gm + 32768), sram + 196608
                args = TaskArgs()
                for address, extent in zip(
                    (*srcs, *dsts, notice), (words, words, 8 * words, 8 * words, 8), strict=True
                ):
                    args.add_tensor(address.tensor(shapes=(extent,), dtype=DataType.UINT32), TensorArgType.INOUT)
                peer = peers.get(device, device)
                remote_sram = mem.get_l2_addr(coreid=2, deviceid=peer)
                remote_gm = mem.get_l2_addr(memory="global", deviceid=peer)
                for scalar in (
                    peer,
                    epoch,
                    devices.index(peer),
                    remote_sram,
                    remote_gm,
                    remote_sram + 32768,
                    remote_gm + 32768,
                    remote_sram + 196608,
                    *(address.l2_addr for address in (*srcs, *dsts, notice)),
                ):
                    args.add_scalar(scalar)
                bindings.append(args)
                for address in dsts:
                    upload(worker, address, np.full(8 * words, GUARD, dtype="<u4"))
                upload(worker, notice, np.zeros(8, dtype="<u4"))
                if device not in peers:
                    inactive_gm.append(dsts[1])
                    continue
                for i, address in enumerate(srcs):
                    upload(worker, address, np.arange(words, dtype="<u4") + epoch * 1000000 + device * 1000 + i * 100)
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
                np.testing.assert_array_equal(_read(worker, notice, 8), np.full(8, epoch, dtype="<u4"))
            for address in inactive_gm:
                np.testing.assert_array_equal(_read(worker, address, 8 * words), np.full(8 * words, GUARD, dtype="<u4"))
    finally:
        worker.close()


@pytest.mark.device_count(2)
def test_urma_kv_page_reuse(st_platform, st_device_ids):
    """Reuse two independent Device GM pools after each Ready, three Pulls, validation and ACK."""
    signature = [D.INOUT] * 2 + [D.SCALAR] * 7
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "kv_orchestration.cpp",
        signature,
        [("kv_exchange.cpp", signature + [D.SCALAR])],
    )
    devices = sorted(st_device_ids)
    rounds, page_words = 32, 128 * 320 // 4
    guard = np.full((4, page_words), GUARD, dtype=np.uint32)
    bindings = []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=list(range(len(devices))))

    with _worker(devices) as worker:
        entry = worker.register(program)
        worker.init()
        for child in range(len(devices)):
            memory = worker.device_memory(worker_id=child)
            pool, notice = memory.get_base_addr(memory="global"), memory.get_base_addr(coreid=2)
            upload(worker, pool, guard)
            upload(worker, notice, np.zeros(1, dtype=np.uint32))
            args = TaskArgs()
            args.add_tensor(pool.tensor(shapes=guard.shape, dtype=DataType.UINT32), TensorArgType.INOUT)
            args.add_tensor(notice.tensor(shapes=(1,), dtype=DataType.UINT32), TensorArgType.INOUT)
            peer = devices[1 - child]
            for scalar in (
                peer,
                rounds,
                1 - child,
                memory.get_l2_addr(memory="global", deviceid=peer),
                memory.get_l2_addr(coreid=2, deviceid=peer),
                pool.l2_addr,
                notice.l2_addr,
            ):
                args.add_scalar(scalar)
            bindings.append(args)
        worker.submit(worker.register(launch, kind="orch")).wait(timeout=90)

        source = np.arange(guard.size, dtype=np.uint32).reshape(guard.shape) + rounds * guard.size
        target = guard.copy()
        target[:3] = source[[2, 0, 3]]
        source[1] = target[rounds % 3]
        for child, expected in ((0, source), (1, target)):
            memory = worker.device_memory(worker_id=child)
            actual = _read(worker, memory.get_base_addr(memory="global"), guard.size)
            np.testing.assert_array_equal(actual, expected.ravel())
            np.testing.assert_array_equal(_read(worker, memory.get_base_addr(coreid=2), 1), [rounds])


def _sram_stream(platform, devices, *, mode, words):
    signature = [D.INOUT] * 3 + [D.SCALAR] * 7
    program = build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "sram_stream_orchestration.cpp",
        signature,
        [("sram_stream.cpp", signature)],
    )
    bindings, windows = [], []
    nbytes = words * 4

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=[0, 1])

    with _worker(devices) as worker:
        entry = worker.register(program)
        worker.init()
        for rank in range(len(devices)):
            memory = worker.device_memory(worker_id=rank)
            src = memory.get_base_addr(coreid=2)
            dst, notice = src + nbytes, src + 2 * nbytes
            windows.append((src, dst, notice))
            upload(worker, src, np.full(words, GUARD, dtype=np.uint32))
            upload(worker, dst, np.full(words, GUARD, dtype=np.uint32))
            upload(worker, notice, np.zeros(3, dtype=np.uint32))
            args = TaskArgs()
            for window, extent in ((src, words), (dst, words), (notice, 3)):
                args.add_tensor(window.tensor(shapes=(extent,), dtype=DataType.UINT32), TensorArgType.INOUT)
            peer_rank = 1 - rank
            peer_base = memory.get_l2_addr(coreid=2, deviceid=devices[peer_rank])
            for scalar in (
                rank,
                peer_rank,
                src.l2_addr,
                notice.l2_addr,
                peer_base + nbytes,
                peer_base + 2 * nbytes,
                mode,
            ):
                args.add_scalar(scalar)
            bindings.append(args)

        # The SRAM windows and epochs survive every phase within a single grouped launch.
        worker.submit(worker.register(launch, kind="orch")).wait(timeout=90)
        result = []
        for src, dst, notice in windows:
            np.testing.assert_array_equal(_read(worker, src, words), GUARD)
            result.append((_read(worker, dst, words), _read(worker, notice, 3)))
        return result


@pytest.mark.device_count(2)
def test_urma_sram_layer_reuse(st_platform, st_device_ids):
    """Reuse SRAM in 40 Dispatch/Combine pairs, with explicit app consumption ACKs."""
    words = 4096
    results = _sram_stream(st_platform, sorted(st_device_ids), mode=0, words=words)
    for rank, (data, notices) in enumerate(results):
        expected = np.arange(words, dtype=np.uint32) + (2 - rank) * 100000000 + 80 * 100000
        np.testing.assert_array_equal(data, expected)
        np.testing.assert_array_equal(notices, [80, 80, 80])


@pytest.mark.device_count(2)
def test_urma_sram_batch_fragments(st_platform, st_device_ids):
    """Exercise 240/260 KiB, three fragments, aggregate Ready and asymmetric empty routes."""
    row_words = 10240 // 4
    words = 26 * row_words
    results = _sram_stream(st_platform, sorted(st_device_ids), mode=1, words=words)
    for rank, (data, notices) in enumerate(results):
        expected = np.arange(words, dtype=np.uint32) + (2 - rank) * 100000000 + 2 * 100000
        if rank == 0:
            expected[: 3 * row_words] += 100000
        np.testing.assert_array_equal(data, expected)
        np.testing.assert_array_equal(notices, [3, 0, 3])


@pytest.mark.device_count(2)
def test_urma_alloc_with_disabled_batcher(tmp_path, st_platform, st_device_ids, monkeypatch):
    """Logical business allocations do not require a configured Batcher pool."""
    spec = json.loads((PROJECT_ROOT / "src/wse/platform/config/default_simulation.json").read_text())
    spec["hardware"].update(core_count=8, batcher_gm_bytes=0)
    config = tmp_path / "model.json"
    config.write_text(json.dumps(spec))
    cache = RuntimeBuilder._CACHE_DIR / "wse" / "disabled-batcher"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        profile = build_profile(config, tmp_path / "runtime", cache_dir=cache)
    assert profile["hardware"]["batcher_gm_bytes"] == 0
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))

    with _worker(st_device_ids) as worker:
        worker.init()
        for rank, device in enumerate(st_device_ids):
            memory = worker.device_memory(worker_id=rank)
            gm = memory.urma_alloc("global", offset=128, shape=(4,), dtype=DataType.UINT32)
            sram = memory.urma_alloc("local", coreid=2, shape=(4,), dtype=DataType.UINT32)
            assert gm.l2_addr == memory.get_l2_addr(memory="global") + 128
            assert sram.l2_addr == memory.get_l2_addr(coreid=2)
            for index, address in enumerate((gm, sram)):
                assert address.global_addr >> 48 == device
                expected = np.arange(4, dtype=np.uint32) + 10 * rank + index
                upload(worker, address, expected)
                np.testing.assert_array_equal(_read(worker, address, 4), expected)
                memory.urma_free(address)
        assert not worker._fixed_allocations
        assert not worker._fixed_by_window


@pytest.mark.device_count(3)
def test_urma_single_payload_pool_contention(st_platform, st_device_ids, _single_payload_pool, monkeypatch):
    """Two PEs per Device mix Write and Read concurrently through a one-payload Batcher pool."""
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(_single_payload_pool["lib_dir"]))
    signature = [D.IN, D.INOUT, D.INOUT] + [D.SCALAR] * 10
    program = build_callable(
        st_platform,
        Path(__file__).parent / "kernels",
        "pool_orchestration.cpp",
        signature,
        [("pool_contention.cpp", signature)],
    )
    devices = sorted(st_device_ids)
    words = CONTENTION_WORDS
    gm_offset = 2 * words * 4
    bindings = []

    def launch(orch, _args, config):
        orch.submit_next_level_group(entry, bindings, config, workers=[0, 1, 2])

    with _worker(devices) as worker:
        entry = worker.register(program)
        worker.init()
        launch_entry = worker.register(launch, kind="orch")
        for epoch in range(1, 5):
            bindings.clear()
            windows = []
            for child, device in enumerate(devices):
                memory = worker.device_memory(worker_id=child)
                src = memory.get_base_addr(memory="global")
                dst = src + gm_offset
                notice = memory.get_base_addr(coreid=2)
                windows.append((dst, notice))
                upload(worker, src, np.arange(2 * words, dtype="<u4") + epoch * 1000000 + device * 10000)
                upload(worker, dst, np.full(4 * words, GUARD, dtype="<u4"))
                upload(worker, notice, np.zeros(4, dtype="<u4"))
                args = TaskArgs()
                args.add_tensor(src.tensor((2 * words,), DataType.UINT32), TensorArgType.INPUT)
                args.add_tensor(dst.tensor((4 * words,), DataType.UINT32), TensorArgType.INOUT)
                args.add_tensor(notice.tensor((4,), DataType.UINT32), TensorArgType.INOUT)
                next_rank, prev_rank = (child + 1) % 3, (child - 1) % 3
                next_device = devices[next_rank]
                next_src = memory.get_l2_addr(memory="global", deviceid=next_device)
                next_notice = memory.get_l2_addr(coreid=2, deviceid=next_device)
                for scalar in (
                    next_rank,
                    next_device,
                    devices[prev_rank],
                    epoch,
                    next_src + gm_offset,
                    next_notice,
                    next_src,
                    src.l2_addr,
                    dst.l2_addr,
                    notice.l2_addr,
                ):
                    args.add_scalar(scalar)
                bindings.append(args)
            worker.submit(launch_entry).wait(timeout=90)
            for child, (dst, notice) in enumerate(windows):
                expected = np.empty((2, 2, words), dtype="<u4")
                for lane in range(2):
                    for op, peer in enumerate((devices[(child - 1) % 3], devices[(child + 1) % 3])):
                        expected[lane, op] = (
                            np.arange(words, dtype="<u4") + epoch * 1000000 + peer * 10000 + lane * words
                        )
                np.testing.assert_array_equal(_read(worker, dst, 4 * words), expected.ravel())
                np.testing.assert_array_equal(_read(worker, notice, 4), np.full(4, epoch, dtype="<u4"))
