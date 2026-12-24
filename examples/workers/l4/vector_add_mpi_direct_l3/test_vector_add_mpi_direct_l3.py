# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Simulated and Network1 scene tests for Direct MPI L4 worker trees."""

import json
import os
import socket
import struct
import subprocess
import sys
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from simpler.comm_domain import CommDomainRef
from simpler.global_comm_domain import GlobalDomainPhase, decode_domain_command
from simpler.mpi_direct_cleanup import _decode_cleanup_report
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology, expand_l4_mpi_topology
from simpler.remote_l3_protocol import ControlName
from simpler.remote_l3_session import get_inner_handle
from simpler.startup_preparation import NodeStartupHook
from simpler.task_interface import CallConfig, CommBufferSpec, CommDomainHandle, DataType, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable, Worker
from simpler.worker_spec import WorkerSpec

from examples.workers.l4.global_tload_mixed_l3.main import (
    COUNT,
    _add_digest_scalars,
    _build_tload_callable,
    _expected_values,
    _input_values,
)
from simpler_setup import SceneTestLevel, scene_level

from .main import (
    ELEMENTS,
    NBYTES,
    REMOTE_ORCH_TARGET,
    _array,
    _build_chip_callable,
    _check_cleanup_reports,
    remote_l3_vector_orch,
    run,
)
from .prepare import RUNTIME, host_cases, prepare, prepared_cases

_SCENE_MODULE = "examples.workers.l4.vector_add_mpi_direct_l3.test_vector_add_mpi_direct_l3"


class _CoexistingDomains:
    def __init__(self, worker):
        self.worker = worker
        self.owned: CommDomainHandle | None = None

    @contextmanager
    def task_scope(self, args):
        # Only the first L3 owns a second domain during this test.
        action = args.scalar(4)
        if action == 1:

            def allocate(orch, _args, _cfg):
                self.owned = orch.allocate_domain(
                    name="owned-l3",
                    members=(0,),
                    window_size=1024 * 1024,
                    buffers=_tload_buffers(),
                    retain_after_run=True,
                )

            self.worker.run(self.worker.register(allocate, kind="orch"))
            assert self.owned is not None and self.owned.domain_id == args.scalar(0)
        if action == 2:
            assert self.owned is not None
            self.owned.release()
            assert self.owned.freed
            self.owned = None
        if action in (3, 4):
            assert self.owned is not None
            with self.owned.request():
                yield
        else:
            yield

    def close(self):
        if self.owned is not None:
            self.owned.release()
            self.owned = None


def _coexisting_domain_hook(context):
    return _CoexistingDomains(context.inner_worker)


def _tload_buffers():
    return tuple(CommBufferSpec(name, "float32", COUNT, COUNT * 4) for name in ("input", "result"))


def _cross_l3_bound_tload(orch, args, cfg):
    ref = CommDomainRef(args.scalar(2).to_bytes(8, "little"), args.scalar(0), args.scalar(3))
    action = args.scalar(4)
    if action in (1, 2):
        return
    domain = orch.get_domain("owned-l3" if action in (3, 4) else ref)
    if args.scalar_count() > 5:
        with socket.create_connection(("127.0.0.1", args.scalar(5)), timeout=15) as gate:
            gate.sendall(b"A")
            assert gate.recv(1) == b"G"
    target = args.scalar(1)
    if action == 4:
        actual = orch.copy_from_domain(domain, 0, COUNT * 4, buffer="result")
        assert struct.unpack(f"<{COUNT}f", actual) == _expected_values(1)
        return
    if action == 3:
        member = domain.members[0]
        buffers, rank, size = member.buffers, member.domain_rank, len(domain.members)
        orch.copy_to_domain(domain, rank, struct.pack(f"<{COUNT}f", *_input_values(rank)), buffer="input")
    else:
        context = domain[target]
        buffers, rank, size = context.buffers, context.domain_rank, context.domain_size
        actual = orch.copy_from_domain(domain, rank, COUNT * 4, buffer="input")
        assert struct.unpack(f"<{COUNT}f", actual) == _input_values(rank)
    # Both the L3-owned and borrowed domain expose two adjacent declared slices.
    # Absolute copies may cross their boundary, but must stop at the last slice.
    boundary = COUNT * 4
    span = struct.pack("<ff", _input_values(rank)[-1], -1.0)
    orch.copy_to_domain(domain, rank, span, offset=boundary - 4)
    assert orch.copy_from_domain(domain, rank, 8, offset=boundary - 4) == span
    with pytest.raises(ValueError, match="declared buffer slices"):
        orch.copy_from_domain(domain, rank, 2, offset=2 * boundary - 1)
    with pytest.raises(ValueError, match="declared buffer slices"):
        orch.copy_to_domain(domain, rank, b"xx", offset=2 * boundary - 1)
    chip_args = TaskArgs()
    for name, tag in (("input", TensorArgType.INPUT), ("result", TensorArgType.OUTPUT_EXISTING)):
        chip_args.add_tensor(buffers[name].tensor((COUNT,), DataType.FLOAT32), tag)
    chip_args.add_scalar(size)
    chip_args.add_domain_context(domain, rank)
    orch.submit_next_level(args.handle(0), chip_args, cfg, worker=target)
    with pytest.raises(RuntimeError, match="direct device control cannot follow a task submission"):
        orch.copy_from_domain(domain, rank, 4, buffer="input")
    with pytest.raises(RuntimeError, match="direct device control cannot follow a task submission"):
        orch.copy_to_domain(domain, rank, span[:4], buffer="input")


@contextmanager
def _paused_tload(worker, domain, dispatch):
    """Rank 0 holds its borrowed window but has not launched the cross-rank read."""
    with socket.socket() as server:
        server.settimeout(15)
        server.bind(("127.0.0.1", 0))
        server.listen()

        def read_peer(orch, _args, cfg):
            assert orch.get_domain(domain.ref) is domain
            dispatch(orch, cfg, domain.ref, 0, gate_port=server.getsockname()[1])

        first = worker.submit(worker.register(read_peer, kind="orch"))
        gate, _ = server.accept()
        with gate:
            gate.settimeout(15)
            assert gate.recv(1) == b"A"
            released = False

            def resume():
                nonlocal released
                if not released:
                    gate.sendall(b"G")
                    released = True

            assert not first.done, "paused TLOAD completed before release"

            # A whole-run handoff would wait for the very signal emitted after submit.
            blocked = AssertionError("domain reuse waited for the paused TLOAD run")
            with patch.object(first, "_wait_for_handoff", side_effect=blocked):
                try:
                    yield resume
                finally:
                    resume()
        first.result()


def _check_retained_reuse(worker, domain, dispatch):
    def read_again(orch, _args, cfg):
        assert orch.get_domain(domain.ref) is domain
        dispatch(orch, cfg, domain.ref, 0)

    with _paused_tload(worker, domain, dispatch):
        second = worker.submit(worker.register(read_again, kind="orch"))
    second.result()

    payload = struct.pack(f"<{COUNT}f", *(x + 900 for x in _input_values(1)))

    def check_result(orch):
        actual = orch.copy_from_global_domain(domain, 0, len(payload), buffer="result")
        result = struct.unpack(f"<{COUNT}f", actual)
        assert result == _expected_values(2), result[:4]

    def overwrite_peer(orch):
        orch.copy_to_global_domain(domain, 1, payload, buffer="input")

    def copy_behind_tload(operation):
        def copy(orch, *_):
            native = orch._o
            control = worker._global_domain_control
            admitted = False

            def admit(run_id):
                nonlocal admitted
                resume()
                native.await_run_admission(run_id)
                admitted = True

            def send(node, command, data, **kwargs):
                # Physical END can admit the copy before the prior RunHandle publishes its result.
                if command in (ControlName.COPY_FROM_DOMAIN, ControlName.COPY_TO_DOMAIN):
                    assert admitted, f"{command} issued before run admission"
                return control(node, command, data, **kwargs)

            with (
                patch.object(orch, "_o", wraps=native) as observed,
                patch.object(worker, "_global_domain_control", send),
            ):
                observed.await_run_admission.side_effect = admit
                operation(orch)

        worker.run(
            worker.register(
                lambda orch, *_: orch.copy_to_global_domain(domain, 0, bytes(len(payload)), buffer="result"),
                kind="orch",
            )
        )
        with _paused_tload(worker, domain, dispatch) as resume:
            handle = worker.submit(worker.register(copy, kind="orch"))
        handle.result()

    copy_behind_tload(check_result)
    copy_behind_tload(overwrite_peer)

    def verify(orch, _args, _cfg):
        check_result(orch)
        assert orch.copy_from_global_domain(domain, 1, len(payload), buffer="input") == payload

    worker.run(worker.register(verify, kind="orch"))


def _cross_l3_domain_controller(context):
    from _task_interface import _MpiDirectProgress  # noqa: PLC0415 -- imported only in the MPI executor

    assert isinstance(context._progress._native, _MpiDirectProgress)
    worker = context.create_worker()
    platform = context.topology.children_of(0)[0].platform
    chip = worker.register(_build_tload_callable(platform, "tensormap_and_ringbuffer"))
    target = worker.register(
        RemoteCallable(f"{_cross_l3_bound_tload.__module__}:{_cross_l3_bound_tload.__name__}"), workers=[0, 1]
    )
    worker.init()
    control = worker._global_domain_control
    nbytes = COUNT * 4
    payload_format = f"<{COUNT}f"
    rollback = []

    def allocate(orch):
        return orch.allocate_global_domain(
            name="cross-l3-tload",
            members=((0, 0), (1, 0)),
            window_size=1024 * 1024,
            buffers=_tload_buffers(),
            retain_after_run=True,
        )

    def dispatch(orch, cfg, ref, node, action=0, *, gate_port=None):
        args = TaskArgs()
        args.add_scalar(ref.domain_id)
        args.add_scalar(0)
        args.add_scalar(int.from_bytes(ref.owner_instance_id, "little"))
        args.add_scalar(ref.generation)
        args.add_handle(chip)
        args.add_scalar(action)
        if gate_port is not None:
            args.add_scalar(gate_port)
        orch.submit_next_level(target, args, cfg, worker=node)

    def run_tload(orch, cfg, domain):
        # The first kernel reads both ranks, so both inputs must be ready at dispatch.
        for node in range(2):
            orch.copy_to_global_domain(domain, node, struct.pack(payload_format, *_input_values(node)), buffer="input")
        for node in range(2):
            dispatch(orch, cfg, domain.ref, node)

    def check_tload(orch, domain):
        for node in range(2):
            actual = orch.copy_from_global_domain(domain, node, nbytes, buffer="result")
            assert struct.unpack(payload_format, actual) == _expected_values(2)
        assert domain.ref.domain_id > 0

    # Both allocators start from the same ID. Release either owner first and
    # verify the survivor can still be copied, dispatched and finally released.
    def exercise_coexistence(owned_first):
        domains = []

        def open_pair(orch, _args, cfg):
            domain = allocate(orch)
            domains.append(domain)
            dispatch(orch, cfg, domain.ref, 0, action=1)

        worker.run(worker.register(open_pair, kind="orch"))
        domain = domains[0]
        ref = domain.ref

        def action(number):
            worker.run(
                worker.register(lambda orch, _args, cfg: dispatch(orch, cfg, ref, 0, action=number), kind="orch")
            )

        if owned_first:
            action(2)
            worker.run(worker.register(lambda orch, _args, cfg: run_tload(orch, cfg, domain), kind="orch"))
            worker.run(worker.register(lambda orch, _args, _cfg: check_tload(orch, domain), kind="orch"))
            _check_retained_reuse(worker, domain, dispatch)
            domain.release()
        else:
            domain.release()
            action(3)
            action(4)
            action(2)
        assert domain.freed

    exercise_coexistence(owned_first=True)
    exercise_coexistence(owned_first=False)

    def fail_after_import(node, name, payload, **kwargs):
        reply = control(node, name, payload, **kwargs)
        if name in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN):
            rollback.append((node, name))
        if (
            node == 1
            and name == ControlName.ALLOC_DOMAIN
            and decode_domain_command(payload).phase is GlobalDomainPhase.IMPORT
        ):
            raise RuntimeError("injected failure after both L3 subtrees import")
        return reply

    def build(orch, _args, cfg):
        with (
            patch.object(worker, "_global_domain_control", side_effect=fail_after_import),
            pytest.raises(RuntimeError, match="injected failure"),
        ):
            allocate(orch)
        assert rollback == [
            (0, ControlName.UNMAP_DOMAIN),
            (1, ControlName.UNMAP_DOMAIN),
            (0, ControlName.RELEASE_DOMAIN),
            (1, ControlName.RELEASE_DOMAIN),
        ]
        run_tload(orch, cfg, allocate(orch))

    worker.run(worker.register(build, kind="orch"), config=CallConfig())

    def verify(orch, _args, _cfg):
        domain = orch.get_domain("cross-l3-tload")
        check_tload(orch, domain)
        domain.release()

    worker.run(worker.register(verify, kind="orch"))
    print("GLOBAL_DOMAIN_REVIEW_PASS coexistence=both_orders tload=golden rollback=unmap_before_release", flush=True)


def _sim_topology(st_platform, st_device_ids, tmp_path):
    topology = {
        "controller_host": "127.0.0.1",
        "startup_timeout_s": 50,
        "session_timeout_s": 20,
        "executor_ranks": [
            {
                "rank": worker + 1,
                "worker_id": worker,
                "host": "127.0.0.1",
                "platform": st_platform,
                "comm_profile": "sim",
                "device_ids": [device],
            }
            for worker, device in enumerate(st_device_ids)
        ],
    }
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology), encoding="utf-8")
    return topology_path


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
def test_direct_mpi_cross_l3_global_domain(st_platform, st_device_ids, tmp_path, require_mpi):
    launcher = require_mpi(native=True)
    topology_path = _sim_topology(st_platform, st_device_ids, tmp_path)
    _run_cross_l3_topology(topology_path, sys.executable, mpirun_path=launcher)


# Only the retirement probe names a digest. The sender no longer owns a live handle.
def _digest_from_args(args: TaskArgs) -> bytes:
    return b"".join(int(args.scalar(index)).to_bytes(8, "little", signed=False) for index in range(4))


def _check_retired_chip(_orch, args, _cfg):
    with pytest.raises(KeyError, match="is not installed"):
        get_inner_handle(_digest_from_args(args).hex())


class _LocalChipRegistration:
    def __init__(self, context):
        self.worker = context.inner_worker
        self.handle = self.worker.register(_build_chip_callable(context.parameters["platform"], RUNTIME))
        self.child_first = context.rank == 0

    @contextmanager
    def task_scope(self, args):
        if self.handle is not None:
            assert self.handle.digest == (
                _digest_from_args(args) if args.scalar_count() == 4 else args.handle(0).digest
            )
            if self.child_first:
                self.worker.unregister(self.handle)
                self.handle = None
        yield
        # The retirement probe has no L2 worker ID and runs after the parent drops its last handle.
        if self.handle is not None and args.scalar_count() == 4:
            task = TaskArgs()
            task.add_tensor(args.tensor(0), TensorArgType.INPUT)
            task.add_tensor(args.tensor(1), TensorArgType.INPUT)
            task.add_tensor(args.tensor(2), TensorArgType.OUTPUT_EXISTING)
            self.worker.run(
                self.worker.register(
                    lambda orch, _, cfg: orch.submit_next_level(self.handle, task, cfg, worker=0), kind="orch"
                )
            )
            self.worker.unregister(self.handle)
            self.handle = None

    def close(self):
        self.handle = None


def _exercise_chip_registration(worker, platform, *, local_chips=False):
    kernel = _build_chip_callable(platform, RUNTIME)
    first = worker.register(kernel)
    chip = worker.register(kernel)
    vector_add = worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=[0, 1])
    probe = worker.register(RemoteCallable(f"{_SCENE_MODULE}:_check_retired_chip"), workers=[0, 1])
    worker.init()
    worker.unregister(first)
    buffers = [worker.create_buffer(NBYTES) for _ in range(3)]

    def vector_args(handle, lhs, *, retired=False):
        args = TaskArgs()
        for index, value in enumerate((lhs, 3, -1)):
            with buffers[index].host_view() as view:
                view[:] = bytes(_array(value))
            direction = TensorArgType.OUTPUT if index == 2 else TensorArgType.INPUT
            args.add_tensor(buffers[index].tensor((ELEMENTS,), DataType.FLOAT32), direction)
        if retired:
            _add_digest_scalars(args, bytes(handle.digest))
        else:
            args.add_handle(handle)
        return args

    def check_registration(handle, lhs):
        dispatch_entry = worker.register(
            lambda orch, task, cfg: orch.submit_next_level(vector_add, task, cfg, worker=node), kind="orch"
        )
        for node in (0, 1):
            args = vector_args(handle, lhs + node)
            args.add_scalar(0)
            run = worker.submit(dispatch_entry, args=args)
            try:
                with pytest.raises(RuntimeError, match="unretired run"):
                    worker.unregister(handle)
            finally:
                run.wait()
            with buffers[2].host_view() as view:
                assert bytes(view) == bytes(_array(lhs + node + 3))

        worker.unregister(handle)

        local = vector_args(handle, 17, retired=True) if local_chips and handle is chip else None

        def check_children(orch, args, cfg):
            orch.submit_next_level(probe, args, cfg, worker=0)
            orch.submit_next_level(probe, local if local is not None else args, cfg, worker=1)

        args = TaskArgs()
        _add_digest_scalars(args, bytes(handle.digest))
        worker.run(worker.register(check_children, kind="orch"), args=args)
        if local is not None:
            with buffers[2].host_view() as view:
                assert bytes(view) == bytes(_array(20))

    check_registration(chip, 1)
    replacement = worker.register(kernel)
    assert replacement.digest == chip.digest
    with pytest.raises(KeyError, match="is not live"):
        worker.unregister(chip)
    check_registration(replacement, 11)
    for buffer in buffers:
        worker.release_buffer(buffer)


def _chip_registration_controller(context):
    _exercise_chip_registration(context.create_worker(), context.topology.children_of(0)[0].platform, local_chips=True)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.parametrize("entry", ["supervisor", "deployment"])
def test_direct_mpi_chip_registration(st_platform, st_device_ids, tmp_path, require_mpi, capfd, entry):
    launcher = require_mpi(native=True, default_mpich=entry == "deployment")
    if entry == "supervisor":
        path = _sim_topology(st_platform, st_device_ids, tmp_path)
        reports = {}
        controller = f"{_SCENE_MODULE}:_chip_registration_controller"
        hook = NodeStartupHook(f"{_SCENE_MODULE}:_LocalChipRegistration", {"platform": st_platform})
        startup = {rank: {"startup_hook": hook.to_manifest()} for rank in (1, 2)}
        rc = run_supervisor(
            str(path), controller, mpirun_path=launcher, cleanup_reports=reports, startup_by_rank=startup
        )
        assert rc == 0
        topology = json.loads(path.read_text(encoding="utf-8"))
        _check_cleanup_reports(MpiDirectTopology.from_dict(expand_l4_mpi_topology(topology)[0]), reports)
    else:
        children = [{"device_ids": [device]} for device in st_device_ids]
        with Worker(level=4, platform=st_platform, deployment={"children": children}) as worker:
            launch = worker._owned_mpi_launch
            _exercise_chip_registration(worker, st_platform)
        _check_clean_shutdown(launch, capfd)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
def test_declarative_l4_starts_mpi_tree_and_writes_host_output(st_platform, st_device_ids, require_mpi, capfd):
    require_mpi(native=True, default_mpich=True)
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=st_device_ids[0])])
    with Worker(WorkerSpec(4, children=[stage]), platform=st_platform, transport="mpi") as worker:
        launch = worker._owned_mpi_launch
        _run_l4_host_tasks(worker, _build_chip_callable(st_platform, RUNTIME), [(0, 0)], host_cases())
    _check_clean_shutdown(launch, capfd)


# Each L3 owns its intermediate until the controller has observed the run fence.
_intermediates = {}


def _routed_vector_add(orch, args, cfg):
    session = orch._worker._mpi_direct_session
    expected_chip = session.topology.executor_for_rank(args.scalar(2))
    assert session.parent_rank == expected_chip.parent_rank
    owner = expected_chip.worker_id
    if not args.tensor_count():
        orch.free(_intermediates.pop(owner))
        return

    # The intermediate must be written and consumed on its owning L2.
    scratch = orch.alloc_child_tensor(owner, (ELEMENTS,), DataType.FLOAT32)
    _intermediates[owner] = scratch
    intermediate = scratch.tensor((ELEMENTS,), DataType.FLOAT32)
    first = TaskArgs()
    first.add_tensor(args.tensor(0), TensorArgType.INPUT)
    first.add_tensor(args.tensor(1), TensorArgType.INPUT)
    first.add_tensor(intermediate, TensorArgType.OUTPUT_EXISTING)
    orch.submit_next_level(args.handle(0), first, cfg, worker=args.scalar(0))
    second = TaskArgs()
    second.add_tensor(intermediate, TensorArgType.INPUT)
    second.add_tensor(args.tensor(1), TensorArgType.INPUT)
    second.add_tensor(args.tensor(2), TensorArgType.OUTPUT_EXISTING)
    second.add_handle(args.handle(0))
    second.add_scalar(args.scalar(0))
    remote_l3_vector_orch(orch, second, cfg)


def _run_l4_host_tasks(worker, program, routes, cases):
    chip = worker.register(program)
    topology = worker._owned_mpi_launch.topology
    nodes = topology.children_of(0)
    target = worker.register(f"{_SCENE_MODULE}:_routed_vector_add", kind="orch", level=3)
    worker.init()
    buffers = [worker.create_buffer(NBYTES) for _ in range(3)]

    def graph(orch, args, cfg):
        orch.submit_next_level(target, args, cfg, worker=args.scalar(1))

    handles = [chip] * len(routes)
    graph_entry = worker.register(graph, kind="orch")
    for iteration in range(2):
        if iteration:
            # Keep the same program live through independent leaf registrations.
            handles = []
            for node, device in routes:
                stage = worker.child(worker.topology.workers[node])
                handles.append(stage.child(stage.topology.workers[device]).register(program))
            worker.unregister(chip)
        for index, (node, device) in enumerate(routes):
            lhs, rhs, sentinel, golden = cases[2 * iteration + index]
            task = TaskArgs()
            for position, (buffer, value) in enumerate(zip(buffers, (lhs, rhs, sentinel))):
                with buffer.host_view() as view:
                    view[:] = value
                direction = TensorArgType.OUTPUT if position == 2 else TensorArgType.INPUT
                task.add_tensor(buffer.tensor((ELEMENTS,), DataType.FLOAT32), direction)
            expected = topology.children_of(nodes[node].rank)[device]
            release = TaskArgs()
            for request in (task, release):
                request.add_handle(handles[index])
                request.add_scalar(device)
                request.add_scalar(node)
                request.add_scalar(expected.rank)
            worker.run(graph_entry, args=task)
            worker.run(graph_entry, args=release)
            with buffers[2].host_view() as view:
                assert bytes(view) == golden, (iteration, node, device)
    for buffer in buffers:
        worker.release_buffer(buffer)
        assert buffer.closed


def _check_clean_shutdown(launch, capfd):
    assert launch._proc is not None and launch._proc.returncode == 0
    reports = {row["rank"]: _decode_cleanup_report(row) for row in _cleanup_rows(capfd.readouterr().out)}
    _check_cleanup_reports(launch.topology, reports)
    assert reports[0].session_id == launch.session_id


def _check_l4_compute(
    platform,
    program,
    cases,
    capfd,
    devices,
    *,
    split_l3,
    controller_host="127.0.0.1",
    remote_host="127.0.0.1",
    mpi_python_executable=None,
    startup_timeout_s=120,
):
    local_device, remote_device = devices
    local = WorkerSpec(2, device_id=local_device)
    peer = WorkerSpec(2, host=remote_host, device_id=remote_device)
    if split_l3:
        children = [WorkerSpec(3, children=[local]), WorkerSpec(3, host=remote_host, children=[peer])]
        routes = [(0, 0), (1, 0)]
    else:
        children = [WorkerSpec(3, children=[local, peer])]
        routes = [(0, 0), (0, 1)]
    with Worker(
        WorkerSpec(4, host=controller_host, children=children),
        platform=platform,
        transport="mpi",
        mpi_python_executable=mpi_python_executable,
        startup_timeout_s=startup_timeout_s,
    ) as worker:
        launch = worker._owned_mpi_launch
        assert launch is not None
        nodes = launch.topology.children_of(0)
        assert [node.host for node in nodes] == ([controller_host, remote_host] if split_l3 else [controller_host])
        assert [
            (node.worker_id, chip.worker_id, chip.host, chip.device_ids[0])
            for node in nodes
            for chip in launch.topology.children_of(node.rank)
        ] == [(*routes[0], controller_host, local_device), (*routes[1], remote_host, remote_device)]
        _run_l4_host_tasks(worker, program, routes, cases)
    _check_clean_shutdown(launch, capfd)


@pytest.mark.platforms(["a5sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.parametrize("split_l3", [True, False], ids=["two-l3", "one-l3"])
def test_declarative_l4_compute(st_platform, st_device_ids, split_l3, require_mpi, capfd):
    require_mpi(native=True, default_mpich=True)
    program = _build_chip_callable(st_platform, RUNTIME)
    _check_l4_compute(st_platform, program, host_cases(), capfd, st_device_ids, split_l3=split_l3)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a5"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
@pytest.mark.network1_remote_device_count(1)
@pytest.mark.precompile(prepare=prepare)
@pytest.mark.direct_mpi
@pytest.mark.parametrize("split_l3", [True, False], ids=["two-l3", "one-l3"])
def test_network1_declarative_l4_compute(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    require_mpi,
    network1_mpi,
    split_l3,
    capfd,
):
    require_mpi(native=True, default_mpich=True)
    controller_host, mpi_python = network1_mpi
    _check_l4_compute(
        st_platform,
        _build_chip_callable(st_platform, RUNTIME, cache_only=True),
        prepared_cases(),
        capfd,
        (st_device_ids[0], st_network1_remote_device_ids[0]),
        split_l3=split_l3,
        controller_host=controller_host,
        remote_host=st_network1_peer.host,
        mpi_python_executable=mpi_python,
        startup_timeout_s=st_network1_peer.session_timeout_s,
    )


def _cleanup_rows(output):
    return [
        json.loads(line)["mpi_direct_cleanup"]
        for line in output.splitlines()
        if line.startswith('{"mpi_direct_cleanup":')
    ]


@pytest.mark.platforms(["a5sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
def test_l4_mpi_remote_registration_failure_closes_every_rank(st_platform, st_device_ids, require_mpi, capfd):
    require_mpi(native=True, default_mpich=True)
    children = [{"device_ids": [device]} for device in st_device_ids]
    with Worker(level=4, platform=st_platform, deployment={"children": children}) as worker:
        launch = worker._owned_mpi_launch
        assert launch is not None
        worker.register(RemoteCallable(REMOTE_ORCH_TARGET), workers=[0])
        worker.register(RemoteCallable(f"{_SCENE_MODULE}:missing_dispatcher"), workers=[1])
        with pytest.raises(RuntimeError, match="missing_dispatcher"):
            worker.init()
    _check_clean_shutdown(launch, capfd)


def _exit_l3(_orch, _args, _cfg):
    print("Exiting L3 during dispatch", flush=True)
    os._exit(23)


def _run_l4_executor_exit(device):
    worker = Worker(
        level=4, platform="a5sim", deployment={"children": [{"device_ids": [device]}]}, remote_session_timeout_s=5
    )
    launch = worker._owned_mpi_launch
    assert launch is not None
    target = worker.register(RemoteCallable(f"{_SCENE_MODULE}:_exit_l3"), workers=[0])

    def graph(orch, _args, cfg):
        orch.submit_next_level(target, TaskArgs(), cfg, worker=0)

    try:
        worker.init()
        with pytest.raises(RuntimeError, match="worker_id=0|MPI"):
            worker.run(worker.register(graph, kind="orch"))
    finally:
        with pytest.raises(RuntimeError, match="MPI Worker shutdown"):
            worker.close()
    assert launch._proc is not None and launch._proc.wait(timeout=15) != 0


@pytest.mark.platforms(["a5sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(1)
@pytest.mark.direct_mpi
def test_l4_mpi_executor_exit_fails_run_without_claiming_cleanup(st_device_ids, require_mpi):
    require_mpi(native=True, default_mpich=True)
    # A failed MPI world can leave the application's singleton unusable.
    script = f"from {_SCENE_MODULE} import _run_l4_executor_exit; _run_l4_executor_exit({st_device_ids[0]})"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Exiting L3 during dispatch" in result.stdout
    rows = _cleanup_rows(result.stdout)
    assert {row["role"] for row in rows} == {"L4", "L3", "L2"}
    (l3,) = [row for row in rows if row["role"] == "L3"]
    assert l3["cleanup"] == "unknown"


def _run_cross_l3_topology(topology_path, python_executable, *, mpirun_path="mpirun"):
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    reports = {}
    assert (
        run_supervisor(
            str(topology_path),
            f"{_SCENE_MODULE}:_cross_l3_domain_controller",
            mpirun_path=mpirun_path,
            python_executable=python_executable,
            startup_by_rank={
                1: {"startup_hook": NodeStartupHook(f"{_SCENE_MODULE}:_coexisting_domain_hook").to_manifest()}
            },
            cleanup_reports=reports,
        )
        == 0
    )
    _check_cleanup_reports(MpiDirectTopology.from_dict(expand_l4_mpi_topology(topology)[0]), reports)


def _device_spec(device_ids) -> str:
    return ",".join(str(device_id) for device_id in device_ids)


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.network1_remote_device_count(2)
@pytest.mark.precompile(prepare=prepare)
@pytest.mark.direct_mpi
def test_vector_add_mpi_direct_l3(
    st_platform,
    st_device_ids,
    st_network1_peer,
    st_network1_remote_device_ids,
    st_network1_logs,
    require_mpi,
    network1_mpi,
):
    mpirun = require_mpi(native=True)
    local_ip, mpi_python = network1_mpi
    rc = run(
        local_host=local_ip,
        remote_host=st_network1_peer.host,
        python_executable=mpi_python,
        local_devices=_device_spec(st_device_ids),
        remote_devices=_device_spec(st_network1_remote_device_ids),
        platform=st_platform,
        startup_timeout=st_network1_peer.session_timeout_s,
        session_timeout=st_network1_peer.session_timeout_s,
        mpirun_path=mpirun,
    )
    assert rc == 0
