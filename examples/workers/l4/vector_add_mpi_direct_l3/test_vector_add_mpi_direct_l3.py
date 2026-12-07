# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Network1 ST for the complete L4-to-L3 direct MPI path."""

import importlib.util
import json
import os
import shutil
import struct
import sys
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from simpler.comm_domain import CommDomainRef
from simpler.global_comm_domain import GlobalDomainPhase, decode_domain_command
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology, expand_l4_mpi_topology
from simpler.remote_l3_protocol import ControlName
from simpler.startup_preparation import NodeStartupHook
from simpler.task_interface import CallConfig, CommBufferSpec, CommDomainHandle, DataType, TaskArgs, TensorArgType
from simpler.worker import RemoteCallable

from examples.workers.l4.global_tload_mixed_l3.main import (
    COUNT,
    _add_digest_scalars,
    _build_tload_callable,
    _expected_values,
    _input_values,
)
from simpler_setup import SceneTestLevel, scene_level

from .main import _check_cleanup_reports, run


class _CoexistingDomains:
    def __init__(self, worker):
        self.worker = worker
        self.owned: CommDomainHandle | None = None

    @contextmanager
    def task_scope(self, args):
        # Only the first L3 owns a second domain during this test.
        action = args.scalar(8)
        if action == 1:

            def allocate(orch, _args, _cfg):
                self.owned = orch.allocate_domain(
                    name="owned-l3",
                    members=(0,),
                    window_size=1024 * 1024,
                    buffers=_tload_buffers(),
                    retain_after_run=True,
                )

            self.worker.run(allocate)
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
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    ref = CommDomainRef(args.scalar(2).to_bytes(8, "little"), args.scalar(0), args.scalar(3))
    action = args.scalar(8)
    if action in (1, 2):
        return
    domain = orch.get_domain("owned-l3" if action in (3, 4) else ref)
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
    digest = b"".join(args.scalar(i).to_bytes(8, "little") for i in range(4, 8))
    chip_args = TaskArgs()
    for name, tag in (("input", TensorArgType.INPUT), ("result", TensorArgType.OUTPUT_EXISTING)):
        chip_args.add_tensor(buffers[name].tensor((COUNT,), DataType.FLOAT32), tag)
    chip_args.add_scalar(size)
    chip_args.add_domain_context(domain, rank)
    orch.submit_next_level(get_inner_handle(digest.hex()), chip_args, cfg, worker=target)
    with pytest.raises(RuntimeError, match="direct device control cannot follow a task submission"):
        orch.copy_from_domain(domain, rank, 4, buffer="input")
    with pytest.raises(RuntimeError, match="direct device control cannot follow a task submission"):
        orch.copy_to_domain(domain, rank, span[:4], buffer="input")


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

    def dispatch(orch, cfg, ref, node, action=0):
        args = TaskArgs()
        args.add_scalar(ref.domain_id)
        args.add_scalar(0)
        args.add_scalar(int.from_bytes(ref.owner_instance_id, "little"))
        args.add_scalar(ref.generation)
        _add_digest_scalars(args, bytes(chip.digest))
        args.add_scalar(action)
        orch.submit_next_level(target, args, cfg, worker=node)

    def run_tload(orch, cfg, domain):
        for node in range(2):
            orch.copy_to_global_domain(domain, node, struct.pack(payload_format, *_input_values(node)), buffer="input")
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

        worker.run(open_pair)
        domain = domains[0]
        ref = domain.ref

        def action(number):
            worker.run(lambda orch, _args, cfg: dispatch(orch, cfg, ref, 0, action=number))

        if owned_first:
            action(2)
            worker.run(lambda orch, _args, cfg: run_tload(orch, cfg, domain))
            worker.run(lambda orch, _args, _cfg: check_tload(orch, domain))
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

    worker.run(build, config=CallConfig())

    def verify(orch, _args, _cfg):
        domain = orch.get_domain("cross-l3-tload")
        check_tload(orch, domain)
        domain.release()

    worker.run(verify)
    print("GLOBAL_DOMAIN_REVIEW_PASS coexistence=both_orders tload=golden rollback=unmap_before_release", flush=True)


@pytest.mark.platforms(["a2a3sim"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
def test_direct_mpi_cross_l3_global_domain(st_device_ids, tmp_path):
    import _task_interface  # noqa: PLC0415

    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if (
        launcher is None
        or importlib.util.find_spec("mpi4py") is None
        or not hasattr(_task_interface, "_MpiDirectProgress")
    ):
        pytest.skip("Direct MPI requires an MPI-enabled build, launcher and mpi4py")
    topology = {
        "controller_host": "127.0.0.1",
        "startup_timeout_s": 50,
        "session_timeout_s": 20,
        "executor_ranks": [
            {
                "rank": worker + 1,
                "worker_id": worker,
                "host": "127.0.0.1",
                "platform": "a2a3sim",
                "comm_profile": "sim",
                "device_ids": [device],
            }
            for worker, device in enumerate(st_device_ids)
        ],
    }
    topology_path = tmp_path / "topology.json"
    topology_path.write_text(json.dumps(topology), encoding="utf-8")
    assert launcher is not None
    _run_cross_l3_topology(topology_path, sys.executable, mpirun_path=launcher)


def _run_cross_l3_topology(topology_path, python_executable, *, mpirun_path="mpirun"):
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    module = "examples.workers.l4.vector_add_mpi_direct_l3.test_vector_add_mpi_direct_l3"
    reports = {}
    assert (
        run_supervisor(
            str(topology_path),
            f"{module}:_cross_l3_domain_controller",
            mpirun_path=mpirun_path,
            python_executable=python_executable,
            startup_by_rank={1: {"startup_hook": NodeStartupHook(f"{module}:_coexisting_domain_hook").to_manifest()}},
            cleanup_reports=reports,
        )
        == 0
    )
    _check_cleanup_reports(MpiDirectTopology.from_dict(expand_l4_mpi_topology(topology)[0]), reports)


def _device_spec(device_ids) -> str:
    return ",".join(str(device_id) for device_id in device_ids)


def _require_mpi_direct_network1_env() -> tuple[str, str, str]:
    mpi_launcher = shutil.which("mpirun")
    if mpi_launcher is None:
        mpi_launcher = shutil.which("mpiexec")
    if mpi_launcher is None:
        pytest.skip("mpirun or mpiexec is not on PATH")
    assert mpi_launcher is not None
    if importlib.util.find_spec("mpi4py") is None:
        pytest.skip("mpi4py is not installed")
    local_ip = os.environ.get("NETWORK1_LOCAL_IP", "")
    if not local_ip:
        pytest.skip("NETWORK1_LOCAL_IP is required for the L4/rank-0 startup gate")
    mpi_python = os.environ.get("NETWORK1_MPI_PYTHON", "")
    if not mpi_python:
        pytest.skip("NETWORK1_MPI_PYTHON is required on both MPI hosts")
    return mpi_launcher, local_ip, mpi_python


@scene_level(SceneTestLevel.NETWORK1)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("tensormap_and_ringbuffer")
@pytest.mark.device_count(2)
@pytest.mark.network1_remote_device_count(2)
def test_vector_add_mpi_direct_l3(
    st_platform, st_device_ids, st_network1_peer, st_network1_remote_device_ids, st_network1_logs
):
    mpirun, local_ip, mpi_python = _require_mpi_direct_network1_env()
    remote_host, _daemon_port = st_network1_peer.endpoint.rsplit(":", 1)
    rc = run(
        local_host=local_ip,
        remote_host=remote_host,
        python_executable=mpi_python,
        local_devices=_device_spec(st_device_ids),
        remote_devices=_device_spec(st_network1_remote_device_ids),
        platform=st_platform,
        startup_timeout=st_network1_peer.session_timeout_s,
        session_timeout=st_network1_peer.session_timeout_s,
        mpirun_path=mpirun,
    )
    assert rc == 0
