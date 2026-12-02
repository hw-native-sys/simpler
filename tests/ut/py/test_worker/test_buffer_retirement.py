# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Retirement fences on a real Direct MPI L2 route with a deterministic CPU VMM driver."""

import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from simpler import buffer_export
from simpler import remote_l3_protocol as wire
from simpler import remote_l3_session as executor
from simpler import worker as worker_module
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import DataType

from ._harness import _FakeChipImpl


def _record(event):
    root = Path(os.environ["SIMPLER_TEST_VMM_DIRECTORY"])
    with (root / "driver.log").open("a", encoding="utf-8") as stream:
        stream.write(event + "\n")


def install_vmm_driver():
    case = json.loads(os.environ["SIMPLER_TEST_VMM_CASE"])
    operation = case.get("operation")
    injected = False

    class Driver(_FakeChipImpl):
        def __init__(self):
            super().__init__()
            self.tokens = set()
            self.device_id = 0

        def init(self, *args, **kwargs):
            super().init(*args, **kwargs)
            self.device_id = args[4]

        def _malloc_shareable(self, size):
            if case["kind"] == "owner-exit":
                _record("exit")
                os._exit(19)
            ptr = self.malloc(size)
            _record("allocate")
            return SimpleNamespace(device_addr=ptr, mapping_bytes=4096, shareable_handle=ptr + 1)

        def _vmm_borrow(self, base, size, token, retain):
            nonlocal injected
            action = "retain" if retain else "release"
            fault = operation == action and not injected
            if fault:
                injected = True
                if not case["after"]:
                    raise RuntimeError("injected owner failure before applying VMM lease")
            if retain and token not in self.tokens:
                self.tokens.add(token)
                _record("retained")
            if not retain and token in self.tokens:
                self.tokens.remove(token)
                _record("released")
            if fault:
                raise RuntimeError("injected owner failure after applying VMM lease")

        def free(self, pointer):
            nonlocal injected
            if case["kind"] == "free" and not injected:
                injected = True
                _record("free-refused")
                raise RuntimeError("injected storage release failure")
            assert not self.tokens
            super().free(pointer)
            _record("freed" if self.device_id == 0 else "independent-freed")

    worker_module._ChipWorker = Driver
    if case["kind"] == "allocation":
        encode = executor.encode_control_reply

        def substitute_reply(sequence, name, version, code, message, result=b""):
            if name == wire.ControlName.ALLOC_CHIP_BUFFER and not code:
                return encode(sequence, name, version, 1, "allocation response unavailable", b"")
            return encode(sequence, name, version, code, message, result)

        executor.encode_control_reply = substitute_reply


def run_vmm_case(
    tmp_path, monkeypatch, *, controller="tests.ut.py.test_worker.test_buffer_retirement:vmm_controller", **case
):
    pytest.importorskip("mpi4py")
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    if not launcher:
        return pytest.skip("requires MPI launcher")
    script = "from tests.ut.py.test_worker.test_buffer_retirement import install_vmm_driver\ninstall_vmm_driver()\n"
    (tmp_path / "sitecustomize.py").write_text(script, encoding="utf-8")
    monkeypatch.setenv("SIMPLER_TEST_VMM_CASE", json.dumps(case))
    monkeypatch.setenv("SIMPLER_TEST_VMM_DIRECTORY", str(tmp_path))
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(tmp_path), str(Path.cwd()), os.environ.get("PYTHONPATH", "")])
    )
    devices = range(2 if case["kind"] == "lease" else 1)
    topology = MpiDirectTopology.from_dict(
        dict(
            controller_level=3,
            controller_host="localhost",
            controller_platform="a2a3sim",
            executor_ranks=[
                dict(
                    rank=i + 1,
                    level=2,
                    parent_rank=0,
                    worker_id=i,
                    host="localhost",
                    device_ids=[i],
                    global_device_ranks=[i],
                    platform="a2a3sim",
                    comm_profile="sim",
                )
                for i in devices
            ],
        )
    )
    reports = {}
    rc = run_supervisor(
        topology,
        controller,
        cleanup_reports=reports,
        python_executable=sys.executable,
        mpirun_path=launcher,
    )
    if case["kind"] == "owner-exit":
        assert rc != 0
    else:
        assert rc == 0 and set(reports) == set(range(topology.world_size))
    return (tmp_path / "driver.log").read_text().splitlines()


def _check_free_retry(owner, buffer):
    with pytest.raises(RuntimeError, match="storage release failure"):
        owner.free(buffer)
    with pytest.raises(ValueError):
        owner.export_buffer(buffer)
    with pytest.raises(ValueError):
        owner.copy_to(buffer, bytearray(512))
    with pytest.raises(ValueError):
        owner.free(replace(buffer, nbytes=256))
    owner.free(replace(buffer, base=buffer.base + 4096, owner_worker_id=7))
    with pytest.raises(ValueError):
        owner.free(buffer)


def vmm_controller(context):
    case = json.loads(os.environ["SIMPLER_TEST_VMM_CASE"])
    owner = context.create_worker()
    if case["kind"] in ("allocation", "owner-exit"):
        with pytest.raises(RuntimeError):
            owner.alloc_child_tensor(0, (512,), DataType.UINT8, exportable=True)
        assert not owner._vmm_buffers
        return
    buffer = owner.alloc_child_tensor(0, (512,), DataType.UINT8, exportable=True)
    if case["kind"] == "free":
        _check_free_retry(owner, buffer)
        return
    if case["operation"] == "retain":
        with pytest.raises(buffer_export.BufferExportError) as error:
            owner.export_buffer(buffer)
        exported = error.value.exported
    else:
        exported = owner.export_buffer(buffer)
        with pytest.raises(RuntimeError):
            owner.release_export(exported)
    with pytest.raises(RuntimeError, match="external"):
        owner.free(buffer)
    with pytest.raises(RuntimeError, match="external"):
        owner.close()
    # The other route can still allocate and complete an independent copy.
    independent = owner.alloc_child_tensor(1, (4,), DataType.UINT8)
    host = owner.create_buffer(4)
    try:
        host.shm.buf[:4] = b"chip"
        owner.copy_to(independent, host)
        host.shm.buf[:4] = bytes(4)
        owner.copy_from(host, independent)
        assert bytes(host.shm.buf[:4]) == b"chip"
    finally:
        owner.release_buffer(host)
        owner.free(independent)
    owner.release_export(exported)
    owner.free(buffer)


@pytest.mark.parametrize("level", [2, 3])
def test_public_free_retries_cleanup_without_restoring_use(tmp_path, monkeypatch, level):
    if level == 3:
        events = run_vmm_case(tmp_path, monkeypatch, kind="free")
    else:
        monkeypatch.setenv("SIMPLER_TEST_VMM_CASE", json.dumps({"kind": "free"}))
        monkeypatch.setenv("SIMPLER_TEST_VMM_DIRECTORY", str(tmp_path))
        with monkeypatch.context() as local:
            local.setattr(worker_module, "_ChipWorker", worker_module._ChipWorker)
            install_vmm_driver()
            owner = worker_module.Worker(
                level=2, _mpi_job_rank=True, device_id=0, platform="a2a3sim", runtime="tensormap_and_ringbuffer"
            )
            owner.init()
            try:
                _check_free_retry(owner, owner.malloc(512, exportable=True))
            finally:
                owner.close()
        events = (tmp_path / "driver.log").read_text().splitlines()
    assert events == ["allocate", "free-refused", "freed"]


@pytest.mark.parametrize("operation", ["retain", "release"])
@pytest.mark.parametrize("after_execution", [False, True])
def test_mpi_unconfirmed_lease_reconciles_against_the_same_owner(tmp_path, monkeypatch, operation, after_execution):
    events = run_vmm_case(tmp_path, monkeypatch, kind="lease", operation=operation, after=after_execution)
    assert events.count("independent-freed") == 1
    assert events.index("independent-freed") < events.index("freed")
    assert [ev for ev in events if ev != "independent-freed"] == ["allocate", "retained", "released", "freed"]


def test_unreturned_allocation_is_reclaimed_by_rank_teardown(tmp_path, monkeypatch):
    assert run_vmm_case(tmp_path, monkeypatch, kind="allocation") == ["allocate", "freed"]


def test_owner_exit_does_not_fabricate_a_successful_allocation(tmp_path, monkeypatch):
    assert run_vmm_case(tmp_path, monkeypatch, kind="owner-exit") == ["exit"]
