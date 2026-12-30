# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two Direct MPI L2s enqueue a second peer read before either predecessor retires."""

import json
import os
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CommBufferSpec, DataType, GroupTaskArgs, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup import SceneTestLevel, scene_level
from simpler_setup.hardware import verify_l2_transport
from simpler_setup.scene_test import compile_chip_callable_spec, l3_compile_cache_key
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import device_gate_environment
from tests.st.a2a3.host_build_graph.worker_async_fifo.mpi_peer_gate import PEER_COUNT, PeerGates, payload

_NBYTES = PEER_COUNT * 4
_RANKS = (0, 1)
_SUBMISSIONS = ("single", "explicit", "template")
_LOCAL_SUBMISSIONS = [
    pytest.param(
        form,
        id=form if platform == "a2a3" else f"{platform}-{form}",
        marks=[pytest.mark.platforms([platform]), pytest.mark.requires_capability(capability)],
    )
    for platform, capability in (("a2a3", "a3_fabric"), ("a5", "a5_fabric"))
    for form in _SUBMISSIONS
]


def _peer_read(platform, *, cache_only=False):
    kernels = Path(__file__).resolve().parent / "kernels"
    signature = [D.IN, D.OUT, D.INOUT, D.INOUT]
    spec = {
        "orchestration": {
            "source": str(kernels / "orchestration/ordered_peer_read_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(kernels / "aiv/ordered_peer_read.cpp"),
                "core_type": "aiv",
                "signature": signature,
            }
        ],
    }
    runtime = "host_build_graph"
    key = l3_compile_cache_key(__name__, "ordered_peer_read", "peer_read", platform, runtime)
    return compile_chip_callable_spec(spec, platform, runtime, key, cache_only=cache_only)


def _observe_ranks(monkeypatch, directory):
    paths = [str(directory / "network1_gate"), str(directory), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))


def _check_cleanup(capfd, roles):
    reports = [
        json.loads(line)["mpi_direct_cleanup"]
        for line in capfd.readouterr().out.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]
    assert sorted((r["rank"], r["role"]) for r in reports) == list(enumerate(roles)), reports
    assert all(r["cleanup"] == "succeeded" for r in reports), reports
    with capfd.disabled():
        for report in reports:
            print(json.dumps({"mpi_direct_cleanup": report}))
    return reports


@contextmanager
def _local_peer_worker(st_platform, st_device_ids, require_mpi, monkeypatch, capfd):
    require_mpi(native=True, default_mpich=True)
    chip = _peer_read(st_platform)
    _observe_ranks(monkeypatch, Path(__file__).parent)
    with (
        device_gate_environment(),
        Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
            platform=st_platform,
            runtime="host_build_graph",
            transport="mpi",
        ) as worker,
    ):
        handle = worker.register(chip)
        worker.init()
        verify_l2_transport(worker, "mpi", 2)
        yield worker, handle
    _check_cleanup(capfd, ("L3", "L2", "L2"))


@scene_level(SceneTestLevel.NODE)
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_peer_read)
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.parametrize("submission", _LOCAL_SUBMISSIONS)
def test_mpi_same_domain_peer_enqueue_and_result(
    st_platform, st_device_ids, require_mpi, monkeypatch, submission, capfd
):
    with _local_peer_worker(st_platform, st_device_ids, require_mpi, monkeypatch, capfd) as (worker, handle):
        _exercise_peer_reads(worker, handle, (submission, submission))


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a5"])
@pytest.mark.requires_capability("a5_fabric")
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_peer_read)
@pytest.mark.manual
def test_mpi_prepare_failure_during_peer_read(st_platform, st_device_ids, require_mpi, monkeypatch, capfd):
    with _local_peer_worker(st_platform, st_device_ids, require_mpi, monkeypatch, capfd) as (worker, handle):
        _exercise_prepare_failure(worker, handle)


def _exercise_prepare_failure(worker, handle):
    domain = None
    completions = []

    def allocate(orch, *_):
        nonlocal domain
        domain = _allocate_peer(orch, True)
        _initialize_peer(orch, domain, True)

    def graph(slot):
        def submit(orch, _args, cfg):
            results = [
                domain.member(rank).buffers[f"result{slot}"].tensor((PEER_COUNT,), DataType.FLOAT32) for rank in _RANKS
            ]
            markers = [signals.marker(slot, rank, fail_prepare=slot == 1 and rank == 1) for rank in _RANKS]
            _submit_peer(orch, handle, cfg, domain, slot, "explicit", results, markers)

        return submit

    worker.run(worker.register(allocate, kind="orch"))
    try:
        with PeerGates("127.0.0.1", ("explicit", "explicit")) as signals:
            first = worker.submit(worker.register(graph(0), kind="orch"))
            signals.await_launch(0)
            signals.await_entry(0)
            signals.release(0, ranks=(1,))
            signals.await_verification(0, ranks=(1,))

            second = worker.submit(worker.register(graph(1), kind="orch"), completion_callback=completions.append)
            signals.await_launch(1, ranks=(0,))
            assert not first.done and not second.done
            signals.release(0, ranks=(0,))
            signals.await_verification(0, ranks=(0,))
            # The AIV reaches this gate only after eight peer loads and stores.
            signals.await_entry(1, ranks=(0,))
            first.result(timeout=6)
            domain.release()
            assert domain.released and not domain.freed
            signals.release(1, ranks=(1,))
            signals.await_refusal(1, rank=1)
            assert not second.done and not domain.freed
            signals.release(1, ranks=(0,))
            with pytest.raises(RuntimeError, match="prepare_native_run failed"):
                second.result(timeout=30)
            assert len(completions) == 1 and completions[0] is not None
            signals.await_verification(1, ranks=(0,))
            assert domain.freed
    finally:
        domain.release()


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3", "a5"])
@pytest.mark.manual(["a5"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_peer_read)
@pytest.mark.parametrize("submissions", list(product(_SUBMISSIONS, repeat=2)), ids="-".join)
def test_mpi_same_domain_peer_network1(
    st_platform,
    st_device_ids,
    st_network1_remote_device_ids,
    st_network1_peer,
    network1_mpi,
    st_network1_logs,
    require_mpi,
    monkeypatch,
    capfd,
    submissions,
):
    require_mpi(native=True, default_mpich=True)
    host, rank_python = network1_mpi
    peer = st_network1_peer.host
    assert host != peer
    # Each Network1 launcher enters its own checkout before rank startup.
    _observe_ranks(monkeypatch, Path(__file__).parent.relative_to(Path.cwd()))
    chip = _peer_read(st_platform, cache_only=True)
    with (
        device_gate_environment(),
        Worker(
            WorkerSpec(
                3,
                host=host,
                children=[
                    WorkerSpec(2, device_id=st_device_ids[0]),
                    WorkerSpec(2, device_id=st_network1_remote_device_ids[0], host=peer),
                ],
            ),
            platform=st_platform,
            runtime="host_build_graph",
            transport="mpi",
            mpi_python_executable=rank_python,
            startup_timeout_s=st_network1_peer.session_timeout_s,
            session_timeout_s=st_network1_peer.session_timeout_s,
        ) as worker,
    ):
        handle = worker.register(chip)
        worker.init()
        verify_l2_transport(worker, "mpi", 2)
        _exercise_peer_reads(worker, handle, submissions, network_host=host)

    reports = _check_cleanup(capfd, ("L3", "L2", "L2"))
    # Emit only after both rounds of peer reads and all three ranks have been checked.
    receipt = {
        "case": "test_mpi_same_domain_peer_network1",
        "first": submissions[0],
        "second": submissions[1],
        "cleanup": {str(r["rank"]): r["cleanup"] for r in reports},
    }
    Path(st_network1_logs, "network1-result.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")


def _allocate_peer(orch, network_host):
    # Each slot has distinct storage. Sharing a domain does not entitle
    # callers to overwrite data another rank might still be reading.
    buffers = [CommBufferSpec(f"payload{s}", "float32", PEER_COUNT, _NBYTES) for s in range(2)]
    buffers.extend(CommBufferSpec(f"gate{s}", "int64", 32, 256) for s in range(2))
    # Separate cache lines hold A's completion and B's observation of that completion.
    buffers.append(CommBufferSpec("order", "int64", 32, 256))
    if network_host:
        buffers.extend(CommBufferSpec(f"result{s}", "float32", PEER_COUNT, _NBYTES) for s in range(2))
    return orch.allocate_domain(
        name="peer",
        members=_RANKS,
        window_size=sum(b.nbytes for b in buffers),
        buffers=buffers,
        retain_after_run=True,
    )


def _initialize_peer(orch, domain, network_host):
    for rank in _RANKS:
        orch.copy_to_domain(domain, rank, bytes(256), buffer="order")
    for slot, rank in product(range(2), _RANKS):
        orch.copy_to_domain(domain, rank, payload(slot, rank), buffer=f"payload{slot}")
        orch.copy_to_domain(domain, rank, bytes(256), buffer=f"gate{slot}")
        if network_host:
            orch.copy_to_domain(domain, rank, bytes(_NBYTES), buffer=f"result{slot}")


def _submit_peer(orch, handle, cfg, domain, slot, submission, outputs, markers):
    # A group's logical order may change between slots. Each domain rank
    # still belongs to the same worker and keeps its own output and gate.
    ranks = list(reversed(_RANKS)) if slot and submission != "single" else list(_RANKS)
    buffers = [domain.member(rank).buffers for rank in ranks]
    payloads = [b[f"payload{slot}"].tensor((PEER_COUNT,), DataType.FLOAT32) for b in buffers]
    results = [outputs[rank] for rank in ranks]
    gates = [b[f"gate{slot}"].tensor((32,), DataType.INT64) for b in buffers]
    order = [b["order"].tensor((32,), DataType.INT64) for b in buffers]
    markers = [markers[rank] for rank in ranks]
    if submission == "template":
        template = GroupTaskArgs()
        template.add_tensor(payloads)
        template.add_tensor(results, TensorArgType.OUTPUT_EXISTING)
        template.add_tensor(gates, TensorArgType.INOUT)
        template.add_tensor(order, TensorArgType.INOUT)
        template.add_domain_context(domain)
        template.add_scalar(markers)
        orch.submit_next_level_group(handle, template, cfg, workers=ranks)
        return

    members = []
    for index, rank in enumerate(ranks):
        args = TaskArgs()
        args.add_tensor(payloads[index])
        args.add_tensor(results[index], TensorArgType.OUTPUT_EXISTING)
        args.add_tensor(gates[index], TensorArgType.INOUT)
        args.add_tensor(order[index], TensorArgType.INOUT)
        args.add_domain_context(domain, rank)
        args.add_scalar(markers[index])
        if submission == "single":
            orch.submit_next_level(handle, args, cfg, worker=rank)
        else:
            members.append(args)
    if members:
        orch.submit_next_level_group(handle, members, cfg, workers=ranks)


def _exercise_peer_reads(worker, handle, submissions, network_host=None):
    domains = []
    outputs = {}

    def allocate(orch, *_):
        domains.append(_allocate_peer(orch, network_host))

    def initialize(orch, *_):
        _initialize_peer(orch, domain, network_host)

    def graph(slot, *, warmup=False):
        submission = submissions[slot]

        def submit(orch, _args, cfg):
            results = [outputs[slot, rank].tensor((PEER_COUNT,), DataType.FLOAT32) for rank in _RANKS]
            markers = [0 if warmup else signals.marker(slot, rank) for rank in _RANKS]
            _submit_peer(orch, handle, cfg, domain, slot, submission, results, markers)

        return submit

    def check_result(slot, *, warmup=False):
        if not warmup:
            signals.await_verification(slot)
        if network_host:
            return
        for rank in _RANKS:
            with outputs[slot, rank].host_view() as view:
                assert view == payload(slot, 1 - rank), (slot, rank)

    worker.run(worker.register(allocate, kind="orch"))
    domain = domains[0]
    try:
        with PeerGates(network_host or "127.0.0.1", submissions) as signals:
            for slot in range(2):
                for rank in _RANKS:
                    outputs[slot, rank] = (
                        domain.member(rank).buffers[f"result{slot}"] if network_host else worker.create_buffer(_NBYTES)
                    )
            worker.run(worker.register(initialize, kind="orch"))
            if not network_host:
                # Import all four Host FDs and clear warm-up output before staging.
                for slot in range(2):
                    worker.run(worker.register(graph(slot, warmup=True), kind="orch"))
                    check_result(slot, warmup=True)
                    for rank in _RANKS:
                        with outputs[slot, rank].host_view() as view:
                            view[:] = bytes(_NBYTES)

            first = worker.submit(worker.register(graph(0), kind="orch"))
            signals.await_launch(0)
            signals.await_entry(0)
            second = worker.submit(worker.register(graph(1), kind="orch"))
            signals.await_launch(1)
            assert not first.done and not second.done
            signals.release(0)
            signals.await_entry(1)
            first.result(timeout=6)
            check_result(0)
            assert not second.done
            domain.release()
            assert domain.released and not domain.freed
            signals.release(1)
            second.result(timeout=30)
            check_result(1)
            assert domain.freed
    finally:
        domain.release()
    # On a gate failure the enclosing Worker must drain outstanding Runs first.
    if not network_host:
        for output in outputs.values():
            worker.release_buffer(output)
    assert domain.freed


def _nested_peer(orch, args, cfg):
    if not args.scalar_count():
        _initialize_peer(orch, _allocate_peer(orch, False), False)
        return
    slot = args.scalar(0)
    domain = orch.get_domain("peer")
    outputs = [args.tensor(rank) for rank in _RANKS]
    markers = [args.scalar(2 + rank) for rank in _RANKS]
    _submit_peer(orch, args.handle(0), cfg, domain, slot, _SUBMISSIONS[args.scalar(1)], outputs, markers)


@scene_level(SceneTestLevel.NODE)
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_peer_read)
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.parametrize("submission", _LOCAL_SUBMISSIONS)
def test_mpi_two_root_requests_one_subtree(st_platform, st_device_ids, require_mpi, monkeypatch, submission, capfd):
    require_mpi(native=True, default_mpich=True)
    chip = _peer_read(st_platform)
    _observe_ranks(monkeypatch, Path(__file__).parent)
    leaves = [WorkerSpec(2, device_id=int(device)) for device in st_device_ids]
    tree = WorkerSpec(4, children=[WorkerSpec(3, worker_id=7, name="l3", children=leaves)])
    with (
        device_gate_environment(),
        Worker(tree, platform=st_platform, runtime="host_build_graph", transport="mpi") as root,
    ):
        handle = root.register(chip)
        entry_l3 = root.register(_nested_peer, kind="orch", level=3)
        target = root.child("l3").topology

        def parent(orch, params, cfg):
            args = TaskArgs()
            if params is not None:
                slot = params.scalar(0)
                args.add_handle(handle)
                for rank in _RANKS:
                    result = outputs[slot, rank].tensor((PEER_COUNT,), DataType.FLOAT32)
                    args.add_tensor(result, TensorArgType.OUTPUT_EXISTING)
                args.add_scalar(slot)
                args.add_scalar(_SUBMISSIONS.index(submission))
                for rank in _RANKS:
                    args.add_scalar(0 if params.scalar(1) else signals.marker(slot, rank))
            orch.submit_next_level(entry_l3, args, cfg, worker=target)

        entry = root.register(parent, kind="orch")
        root.init()
        outputs = {(slot, rank): root.create_buffer(_NBYTES) for slot in range(2) for rank in _RANKS}

        def submit(slot, warmup=False):
            params = TaskArgs()
            params.add_scalar(slot)
            params.add_scalar(int(warmup))
            return root.submit(entry, params)

        def verify(slot):
            for rank in _RANKS:
                with outputs[slot, rank].host_view() as view:
                    assert view == payload(slot, 1 - rank), (slot, rank)
                    view[:] = bytes(_NBYTES)

        # Allocate and initialize the retained window on the child L3.
        root.run(entry)
        with PeerGates("127.0.0.1", (submission, submission)) as signals:
            for slot in range(2):
                submit(slot, warmup=True).result(timeout=30)
                verify(slot)
            first = submit(0)
            signals.await_launch(0)
            signals.await_entry(0)
            second = submit(1)
            signals.await_launch(1)
            assert not first.done and not second.done
            signals.release(0)
            signals.await_entry(1)
            first.result(timeout=6)
            signals.await_verification(0)
            verify(0)
            assert not second.done
            signals.release(1)
            second.result(timeout=30)
            signals.await_verification(1)
            verify(1)
        for output in outputs.values():
            root.release_buffer(output)
    _check_cleanup(capfd, ("L4", "L3", "L2", "L2"))
