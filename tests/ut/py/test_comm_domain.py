# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import copy
import importlib
import os
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import simpler.worker as worker_mod
from simpler.buffer import AccessMode, AddressSpace, buffer_reference, wrap_vmm_window
from simpler.comm_domain import HostBufferMapping
from simpler.orchestrator import _callback_run
from simpler.task_interface import CommBufferSpec, CommDomainHandle, DataType, GlobalCommDomainHandle, TaskArgs
from simpler.worker import Worker


@pytest.fixture
def rejected_collective_scene(monkeypatch):
    root = Path(__file__).resolve().parents[2] / "st/worker"
    monkeypatch.syspath_prepend(str(root))
    scene = importlib.import_module("collectives.allreduce.test_allreduce")
    assert scene.__file__ is not None
    assert Path(scene.__file__).resolve() == root / "collectives/allreduce/test_allreduce.py"
    return scene


@pytest.mark.parametrize(
    "damage, damaged_device",
    [
        (None, 3),
        ("sdk-alone", 3),
        ("foreign-pid", 3),
        ("stale", 3),
        ("wrong-orch", 3),
        ("wrong-scheduler", 3),
        ("wrong-sdk", 3),
        ("success", 3),
        ("missing", 3),
        ("wrong-orch", 5),
        ("missing", 5),
    ],
)
def test_rejected_collective_requires_owned_fault_and_strong_error(
    rejected_collective_scene, tmp_path, damage, damaged_device
):
    failure = (
        "chip_process dev=3: chip run: RuntimeError: chip run lane is poisoned: "
        "finalize_native_run failed with code 507018 "
        "(run_id=1 slot=0 generation=1 dispatch_id=1 run_epoch=1)"
    )
    fault = (
        "[mono_ns=123][T0x1][ERROR] copy_back_run_outputs_impl: [runtime_maker.cpp:1111] "
        "simpler runtime failed: orch_error_code=5 sched_error_code=0 runtime_status=-5\n"
    )
    logs = {}
    for device, pid in [(3, 111), (5, 222)]:
        source = tmp_path / f"host.{pid}.log"
        prefix = fault if damage == "stale" else "prior setup record\n"
        body = fault
        if device == damaged_device:
            if damage in ("sdk-alone", "stale"):
                body = "SDK error 507018\n"
            elif damage == "wrong-orch":
                body = body.replace("orch_error_code=5", "orch_error_code=6")
            elif damage == "wrong-scheduler":
                body = body.replace("sched_error_code=0", "sched_error_code=100")
            elif damage == "foreign-pid":
                source = tmp_path / "host.999.log"
        source.write_text(prefix + body)
        logs[device] = (pid, source, len(prefix.encode()))
    if damage == "missing":
        logs[damaged_device][1].unlink()
    elif damage == "wrong-sdk":
        failure = failure.replace("507018", "507011")
    elif damage == "success":
        failure = "execution succeeded"
    copied = rejected_collective_scene._copy_rejected_rank_logs(logs, tmp_path / "captured")
    if damage is None:
        rejected_collective_scene._assert_rejected_domain_error(failure, "a2a3", copied)
    else:
        with pytest.raises(AssertionError):
            rejected_collective_scene._assert_rejected_domain_error(failure, "a2a3", copied)


def test_rejected_collective_keeps_sim_invalid_args_contract(rejected_collective_scene):
    rejected_collective_scene._assert_rejected_domain_error("run failed with code -5", "a2a3sim", {})
    with pytest.raises(AssertionError):
        rejected_collective_scene._assert_rejected_domain_error("run failed with code 507018", "a2a3sim", {})


def _emit_rank_log():
    from _task_interface import _host_log_directory  # noqa: PLC0415
    from simpler.task_interface import _flush_host_log_or_warn, _native_emit_host_log  # noqa: PLC0415

    Worker.current()
    source = Path(_host_log_directory()) / f"host.{os.getpid()}.log"
    offset = source.stat().st_size if source.is_file() else 0
    assert _native_emit_host_log(40, "collective_sink_control", "owned child host-log record")
    _flush_host_log_or_warn("collective test")
    Path(sys.argv[1]).write_text(f"{os.getpid()}\n{source}\n{offset}")


def test_rejected_collective_reads_the_rank_native_process_sink(rejected_collective_scene, tmp_path, drain_host_log):
    from simpler.mpi_direct_supervisor import run_supervisor  # noqa: PLC0415
    from simpler.mpi_direct_topology import MpiDirectTopology  # noqa: PLC0415

    marker = tmp_path / "rank-marker"
    topology = MpiDirectTopology.local("a2a3sim", device_ids=[])
    assert (
        run_supervisor(
            topology, "tests.ut.py.test_comm_domain:_emit_rank_log", controller_entry="app", app_args=(str(marker),)
        )
        == 0
    )
    pid, source, offset = marker.read_text().splitlines()
    captured = rejected_collective_scene._copy_rejected_rank_logs(
        {3: (int(pid), Path(source), int(offset))}, tmp_path / "owned"
    )
    assert "[ERROR] collective_sink_control: owned child host-log record" in captured[3]["text"]


@contextmanager
def _domain_worker(level):
    worker = Worker.current()
    assert worker.level == (3 if level == "external-l3" else level)
    members = [(0, 1), (0, 0)] if level == 4 else [1, 0]
    try:
        yield worker, members
    finally:
        if getattr(worker, "_expected_domain_debt", False):
            _close_with_domain_debt(worker)
        else:
            worker.close()


def _domain_job(level, nodeid):
    from simpler.mpi_direct_supervisor import run_supervisor  # noqa: PLC0415
    from simpler.mpi_direct_topology import MpiDirectTopology  # noqa: PLC0415

    level = 3 if level == "external-l3" else level
    parent = int(level == 4)
    ranks: list[dict[str, Any]] = (
        [dict(rank=1, level=3, worker_id=0, host="localhost", platform="a2a3sim")] if parent else []
    )
    for i, global_rank in enumerate((10, 20)):
        ranks.append(
            dict(
                rank=len(ranks) + 1,
                parent_rank=parent,
                level=2,
                worker_id=i,
                host="localhost",
                platform="a2a3sim",
                device_ids=[i],
                global_device_ranks=[global_rank],
            )
        )
    topology = MpiDirectTopology.from_dict(
        dict(controller_level=level, controller_host="localhost", controller_platform="a2a3sim", executor_ranks=ranks)
    )
    reports = {}
    with tempfile.TemporaryDirectory() as directory:
        xml = Path(directory) / "case.xml"
        status = run_supervisor(
            topology,
            "pytest:console_main",
            controller_entry="app",
            app_args=("-q", "--tb=short", f"--junitxml={xml}", nodeid),
            cleanup_reports=reports,
        )
        (case,) = ET.parse(xml).findall(".//testcase")
        assert case.find("error") is None and case.find("failure") is None
        if (skipped := case.find("skipped")) is not None:
            pytest.skip(skipped.get("message", ""))
        if status:
            assert reports[0].cleanup == "failed" and any("unconfirmed" in e for e in reports[0].failures)
            assert any(key.get("name") == "expected_domain_debt" for key in case.findall(".//property"))
        else:
            assert all(report.cleanup == "succeeded" for report in reports.values())
        assert len(reports) == topology.world_size


def domain_rank_test(test):
    """Run the selected pytest case, including its monkeypatches, on the actual MPI controller."""

    @wraps(test)
    def run(**kwargs):
        state = kwargs["domain_worker"]
        if isinstance(state, pytest.FixtureRequest):
            return _domain_job(state.param, state.node.nodeid)
        return test(**kwargs)

    return run


@pytest.fixture(params=[3, 4])
def domain_worker(request):
    if not Worker._in_mpi_application():
        yield request
        return
    with _domain_worker(request.param) as state:
        yield state
        if getattr(state[0], "_expected_domain_debt", False):
            request.node.user_properties.append(("expected_domain_debt", "true"))


def _request(members, **changes) -> dict[str, Any]:
    config = dict(
        name="tp",
        members=members,
        window_size=4096,
        buffers=[CommBufferSpec("payload", "uint8", 32, 64)],
        retain_after_run=True,
    )
    config.update(changes)
    return config


def _close_with_domain_debt(worker):
    worker._expected_domain_debt = True
    with pytest.raises(RuntimeError, match="unconfirmed"):
        worker.close()
    assert not worker._cleanup_journal.empty and worker._worker is None
    assert not worker._named_heap_backings


def _retained(worker, members):
    saved = []
    worker.run(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members))))
    return saved[0]


@domain_rank_test
def test_explicit_empty_workspace_selection_round_trips_to_chip(domain_worker):
    worker, members = domain_worker
    saved = []
    request = _request(members, workspace_engines=[])
    worker.run(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**request)))
    assert saved[0]._config.workspace_mask() == 0
    worker.run(lambda orch, _args, _cfg: saved.append(orch.get_or_allocate_domain(**request)))
    assert saved[0] is saved[1]
    worker.run(lambda orch, _args, _cfg: saved.append(orch.get_or_allocate_domain(**_request(members))))
    assert saved[0] is saved[2]


def _tensor_args(domain):
    args = TaskArgs()
    args.add_tensor(domain.member(0).buffers["payload"].tensor([8], DataType.UINT8))
    return args


def _authorize(worker, args, target):
    from simpler.task_interface import _empty_remote_sidecar_for  # noqa: PLC0415

    worker._child_prov_check_dispatch_locked(args, target, api="test")
    return worker._prepare_buffer_references(args, _empty_remote_sidecar_for(args), target)


@contextmanager
def _race(first, second, entered, resume):
    errors = []

    def invoke(action):
        try:
            action()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=invoke, args=(action,)) for action in (first, second)]
    threads[0].start()
    try:
        assert entered.wait(5)
        threads[1].start()
        yield
    finally:
        resume.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(5)
                assert not thread.is_alive()
    assert errors == []


@pytest.mark.parametrize("sizes", [(4,), (64, 16), (80, 64), (4096, 4096, 16, 16, 16)])
@domain_rank_test
def test_unaligned_buffer_sizes_are_rejected_before_allocation(domain_worker, monkeypatch, sizes):
    worker, members = domain_worker
    specs = [CommBufferSpec(f"buffer_{i}", "uint8", size, size) for i, size in enumerate(sizes)]

    def unexpected_allocation(**_kwargs):
        pytest.fail("invalid buffer layout reached the allocation backend")

    monkeypatch.setattr(worker, "_allocate_domain", unexpected_allocation)
    monkeypatch.setattr(worker, "_allocate_global_domain", unexpected_allocation)

    def build(orch, _args, _cfg):
        for allocate in (orch.allocate_domain, orch.get_or_allocate_domain):
            with pytest.raises(ValueError, match="buffer_.*nbytes.*64"):
                allocate(**_request(members, window_size=16384, buffers=specs))
        assert worker.live_domains == {}
        assert tuple(spec.nbytes for spec in specs) == sizes

    worker.run(build)


@domain_rank_test
def test_unaligned_window_size_is_rejected_before_allocation(domain_worker, monkeypatch):
    worker, members = domain_worker

    def unexpected_allocation(**_kwargs):
        pytest.fail("unaligned rank stride reached the allocation backend")

    monkeypatch.setattr(worker, "_allocate_domain", unexpected_allocation)
    monkeypatch.setattr(worker, "_allocate_global_domain", unexpected_allocation)

    def build(orch, _args, _cfg):
        for allocate in (orch.allocate_domain, orch.get_or_allocate_domain):
            with pytest.raises(ValueError, match="window_size.*64"):
                allocate(**_request(members, window_size=65))
        assert worker.live_domains == {}

    worker.run(build)


@domain_rank_test
def test_caller_padded_buffers_keep_exact_offsets_and_logical_sizes(domain_worker):
    worker, members = domain_worker
    specs = [
        CommBufferSpec("signal", "int32", 1, 64),
        CommBufferSpec("payload", "uint8", 80, 128),
        CommBufferSpec("tail", "int32", 1, 64),
    ]

    def build(orch, _args, _cfg):
        with pytest.raises(ValueError, match="buffers exceed window_size"):
            orch.allocate_domain(**_request(members, window_size=192, buffers=specs))
        assert worker.live_domains == {}
        with orch.allocate_domain(**_request(members, window_size=256, buffers=specs)) as domain:
            for name, offset, nbytes in (("signal", 0, 64), ("payload", 64, 128), ("tail", 192, 64)):
                assert domain.buffer_range(name) == (offset, nbytes)
                if worker.level == 3:
                    for rank in range(len(members)):
                        context = domain.local_context(rank)
                        assert context.local_window_base is None
                        assert context.buffers[name].nbytes == nbytes
                        assert context.actual_window_size == 256
            orch.copy_to_domain(domain, 0, b"x" * 80, buffer="payload")
            assert orch.copy_from_domain(domain, 0, 80, buffer="payload") == b"x" * 80
            assert domain._config is not None
            assert [(spec.count, spec.nbytes) for spec in domain._config.specs()] == [(1, 64), (80, 128), (1, 64)]

    worker.run(build)


@domain_rank_test
def test_reuse_snapshot_data_and_second_run_release(domain_worker):
    worker, members = domain_worker
    request = _request(members)
    saved = []

    def first(orch, _args, _cfg):
        handle = orch.get_or_allocate_domain(**request)
        assert type(handle) is CommDomainHandle is GlobalCommDomainHandle
        assert orch.get_or_allocate_domain(**request) is handle
        assert orch.get_domain("tp") is handle
        assert orch.get_domain(handle.ref) is handle and not handle.borrowed
        payload = handle.member(0).buffers["payload"]
        assert payload.tensor([8], DataType.UINT8).buffer.identity == payload.identity
        assert handle.buffers[0].dtype == "uint8" and handle.buffers[0].count == 32
        assert handle.requested_window_size == 4096
        assert handle.member(0).local_worker_id == 1
        assert [handle.member(rank).global_device_rank for rank in range(2)] == [20, 10]
        orch.copy_to_domain(handle, 0, b"retained", buffer="payload", offset=3)
        saved.append((handle, orch))

    worker.run(first)
    handle, orch = saved[0]
    allocation_count = worker._next_alloc_id
    assert not handle.released and not handle.freed
    assert worker.live_domains == {"tp": handle}
    for name in ("tp", "missing"):
        with pytest.raises(RuntimeError, match="callback"):
            orch.get_or_allocate_domain(**dict(request, name=name))
    # Mutating a caller-owned spec cannot rewrite the captured configuration.
    request["buffers"][0].dtype = "int8"

    def second(orch, _args, _cfg):
        with pytest.raises(ValueError, match="buffers"):
            orch.get_or_allocate_domain(**request)
        same = orch.get_or_allocate_domain(**_request(members))
        assert same is handle and worker._next_alloc_id == allocation_count
        assert orch.copy_from_domain(same, 0, 8, buffer="payload", offset=3) == b"retained"
        orch.release_domain(same)
        assert same.released and not same.freed
        with pytest.raises(KeyError):
            orch.get_domain("tp")
        with pytest.raises(RuntimeError, match="released"):
            same.member(0)

    worker.run(second)
    assert handle.freed and worker.live_domains == {}
    handle.release()


@domain_rank_test
def test_configuration_conflicts_have_no_device_effect(domain_worker, monkeypatch):
    worker, members = domain_worker
    request = _request(members)
    mutations = [dict(members=list(reversed(members))), dict(window_size=8192), dict(retain_after_run=False)]
    for field, value in (
        ("name", "other"),
        ("dtype", "int8"),
        ("count", 8),
        ("nbytes", 128),
        ("load_from_host", True),
        ("store_to_host", True),
    ):
        specs = copy.deepcopy(request["buffers"])
        setattr(specs[0], field, value)
        mutations.append(dict(buffers=specs))

    def build(orch, _args, _cfg):
        handle = orch.allocate_domain(**request)
        allocated = worker._next_alloc_id
        with pytest.raises(ValueError, match="already live"):
            orch.allocate_domain(**request)
        for mutation in mutations:
            with pytest.raises(ValueError, match="configuration differs"):
                orch.get_or_allocate_domain(**dict(request, **mutation))
        session = worker._mpi_direct_session
        changed = tuple(
            replace(spec, global_device_ranks=(spec.global_device_ranks[0] + 20,)) if spec.level == 2 else spec
            for spec in session.topology.executors
        )
        with monkeypatch.context() as patch:
            patch.setattr(session, "topology", replace(session.topology, executors=changed))
            with pytest.raises(ValueError, match="topology"):
                orch.get_or_allocate_domain(**request)
        assert worker._next_alloc_id == allocated
        assert orch.get_domain("tp") is handle
        handle.release()

    worker.run(build)


@domain_rank_test
def test_release_rebuild_does_not_remove_replacement(domain_worker):
    worker, members = domain_worker
    saved = []

    def build(orch, _args, _cfg):
        old = orch.allocate_domain(**_request(members))
        args, ref, identity = _tensor_args(old), old.ref, old.member(0).buffers["payload"].identity
        old.release()
        target = members[0] if worker.level == 3 else members[0][0]
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, args, target)
        new = orch.allocate_domain(**_request(members))
        assert old.domain_id != new.domain_id
        assert new.ref != ref and new.member(0).buffers["payload"].identity != identity
        with pytest.raises(KeyError):
            orch.get_domain(ref)
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, args, target)
        assert orch.get_domain("tp") is new
        saved.extend((old, new))

    worker.run(build)
    old, new = saved
    assert old.freed and not new.freed
    assert worker.live_domains == {"tp": new}
    worker.run(lambda orch, _args, _cfg: orch.release_domain(orch.get_domain("tp")))
    assert new.freed


@domain_rank_test
def test_context_exit_and_worker_close(domain_worker):
    worker, members = domain_worker
    saved = []

    def build(orch, _args, _cfg):
        handle = orch.allocate_domain(**_request(members))
        with pytest.raises(LookupError):
            with orch.get_or_allocate_domain(**_request(members)) as same:
                assert same is handle
                raise LookupError("body failure")
        assert handle.released and not handle.freed
        saved.append(handle)
        saved.append(orch.allocate_domain(**_request(members)))

    worker.run(build)
    assert saved[0].freed and not saved[1].freed
    worker.close()
    assert saved[1].released and saved[1].freed


@domain_rank_test
def test_missing_lookup(domain_worker):
    worker, members = domain_worker

    def build(orch, _args, _cfg):
        with pytest.raises(KeyError):
            orch.get_domain("missing")
        orch.allocate_domain(**_request(members)).release()

    worker.run(build)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@domain_rank_test
def test_post_allocation_failure_does_not_publish_an_incomplete_handle(monkeypatch, domain_worker):
    worker, _members = domain_worker
    try:

        def fail_metadata(*_args):
            raise RuntimeError("metadata assembly failed")

        def build(orch, _args, _cfg):
            with monkeypatch.context() as patch:
                patch.setattr(worker_mod, "GlobalDomainMember", fail_metadata)
                with pytest.raises(RuntimeError, match="metadata assembly failed"):
                    orch.get_or_allocate_domain(**_request([0]))
            with pytest.raises(KeyError):
                orch.get_domain("tp")

        worker.run(build)
        assert worker.live_domains == {}
        worker.run(lambda orch, _args, _cfg: orch.get_or_allocate_domain(**_request([0])).release())
    finally:
        worker.close()


def _chip_domain_request(worker, chip, payload):
    assert payload[:8] == worker._owner_instance_id
    raw = payload[8:]
    allocation, count, rank, size, nbuf = worker_mod._DOMAIN_REQ_HEADER.unpack_from(raw)
    header = worker_mod._DOMAIN_REQ_HEADER.size
    sizes = struct.unpack_from(f"<{nbuf}Q", raw, header)
    if not nbuf:
        assert len(raw) == header  # Release uses the original dense rank and no slice table.
        return allocation, rank, size, sizes, None
    members_at = header + 8 * nbuf
    members = struct.unpack_from(f"<{count}I", raw, members_at)
    assert 0 <= rank < count and members[rank] == chip
    name_at = members_at + 4 * count
    name = worker_mod._read_shm_name(raw, name_at) if len(raw) > name_at else None
    return allocation, rank, size, sizes, name


def _chip_domain_owned(worker, chip, allocation, size, sizes):
    from simpler.global_comm_domain import encode_domain_buffer_refs  # noqa: PLC0415
    from simpler.remote_l3_protocol import encode_chip_domain_outcome  # noqa: PLC0415

    target = next(spec for spec in worker._mpi_direct_worker_specs if spec.worker_id == chip)
    owner = worker._mpi_direct_session.topology.endpoint_owners[target.rank][0]
    records = []
    for index, nbytes in enumerate(sizes):
        ref_id = (allocation << 16) + index + 1
        leaf_buffer = wrap_vmm_window(0x100000 + index * 4096, nbytes, owner, ref_id)
        records.append((buffer_reference(leaf_buffer).to_descriptor(), ref_id, 1))
    return encode_chip_domain_outcome(1, size, "", encode_domain_buffer_refs(records))


def test_failed_creation_stays_cleanup_owned_without_becoming_public(monkeypatch):
    from tests.ut.py.mpi_worker_topology import bind_region_ranks  # noqa: PLC0415

    worker = Worker(level=3, num_sub_workers=0)
    bind_region_ranks(worker, [0])
    worker._worker = SimpleNamespace()
    worker._lifecycle = worker_mod._Lifecycle.READY
    resources = worker_mod._RunResources()
    worker._building_run_resources = resources
    released, failed = [], []

    def reply(chip, control, payload):
        allocation, _, _, sizes, _ = _chip_domain_request(worker, chip, payload)
        if control == worker_mod.ControlName.RELEASE_CHIP_DOMAIN:
            released.append(allocation)
            return b""
        assert control == worker_mod.ControlName.ALLOC_CHIP_DOMAIN
        if not failed:
            failed.append(worker._live_domains["tp"])
            sizes = ()  # Resource committed but the slice reference is missing.
        return _chip_domain_owned(worker, chip, allocation, 8192, sizes)

    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    monkeypatch.setattr(worker, "_global_domain_control", reply)
    request = dict(
        name="tp", members=[0], window_size=4096, buffers=[CommBufferSpec("x", "uint8", 4, 64)], retain_after_run=True
    )
    try:
        with _callback_run(1, worker):
            with pytest.raises(RuntimeError, match="incomplete or duplicate slice references"):
                worker._comm_domain(**request, reuse=False)
            old = failed[0]
            assert worker.live_domains == {}
            with pytest.raises(KeyError):
                worker._get_domain("tp")
            assert old.released and not old.freed
            assert old in resources.pending_release_domains
            new = worker._comm_domain(**request, reuse=True)
            assert new.requested_window_size == 4096 and new.mapping_size == 8192
            assert new is not old and new._config is not None
            assert new.member(0).global_device_rank == 0
            assert new.allocation_id != old.allocation_id
            worker._execute_pending_domain_releases(resources)
            assert old.freed and released == [old.allocation_id]
            assert not new.released and not new.freed
            assert worker._get_domain("tp") is new
    finally:
        # Fake native objects contain no device allocations or operating-system mappings.
        assert worker._mpi_direct_session is not None
        worker._mpi_direct_session.hub.close()
        worker._mpi_direct_session = None
        worker._worker = None
        worker._building_run_resources = None
        worker._live_domains.clear()
        worker.close()


@domain_rank_test
def test_nonretained_and_failed_retained_runs_are_closed(domain_worker):
    worker, members = domain_worker
    saved = []
    worker.run(
        lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members, retain_after_run=False)))
    )
    assert saved[0].released and saved[0].freed

    def failing(orch, _args, _cfg):
        saved.append(orch.get_or_allocate_domain(**_request(members)))
        raise LookupError("orchestration failed")

    with pytest.raises(LookupError, match="orchestration failed"):
        worker.run(failing)
    assert saved[1].released and saved[1].freed
    assert worker.live_domains == {}


@domain_rank_test
def test_legacy_entrypoints_share_reuse_and_release(domain_worker):
    worker, members = domain_worker

    def noop(_orch, _args, _cfg):
        pass

    task = worker.register(noop) if worker.level >= 4 else None

    def build(orch, _args, _cfg):
        request = _request(members)
        if worker.level == 3:
            with pytest.raises(RuntimeError, match="L4"):
                orch.allocate_global_domain(**request)
            request["workers"] = request.pop("members")
            domain = orch.allocate_domain(**request)
        else:
            assert task is not None
            orch.submit_next_level(task, TaskArgs(), worker=members[0][0])
            with pytest.raises(TypeError, match="L3"):
                orch.allocate_domain(**dict(request, workers=request["members"], members=None))
            domain = orch.allocate_global_domain(**request)
            orch.copy_to_global_domain(domain, 0, b"legacy", buffer="payload")
            assert orch.copy_from_domain(domain, 0, 6, buffer="payload") == b"legacy"
        assert orch.get_or_allocate_domain(**_request(members)) is domain
        with pytest.raises(ValueError, match="already live"):
            orch.allocate_domain(**_request(members))
        orch.release_domain(domain)

    worker.run(build)


@pytest.mark.parametrize("release_api", ["handle", "orchestrator"])
@domain_rank_test
def test_retained_domain_release_after_run(domain_worker, release_api, monkeypatch):
    worker, members = domain_worker
    saved = []
    worker.run(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members))))
    domain = saved[0]
    release_calls = []
    backend_name = "_release_domain_claimed" if worker.level == 3 else "_release_global_domain_claimed"
    backend = getattr(worker, backend_name)

    def release_backend(handle):
        release_calls.append(handle)
        backend(handle)

    monkeypatch.setattr(worker, backend_name, release_backend)
    orch = worker._orch
    assert orch is not None
    release = domain.release if release_api == "handle" else lambda: orch.release_domain(domain)
    release()
    assert domain.released and domain.freed and worker.live_domains == {}
    domain.release()
    orch.release_domain(domain)
    orch.release_global_domain(domain)
    assert release_calls == [domain]


@domain_rank_test
def test_retained_domain_serial_access_and_run_registration(domain_worker):
    worker, members = domain_worker
    saved = []
    worker.run(lambda orch, _args, _cfg: saved.append(orch.allocate_domain(**_request(members))))
    domain = saved[0]
    orch = worker._orch
    assert orch is not None
    assert orch.get_domain("tp") is domain
    assert domain.member(0).local_worker_id == 1
    assert domain.buffer_range("payload") == (0, 64)
    if worker.level == 3:
        assert domain.local_context(0) is domain[1]
    orch.copy_to_domain(domain, 0, b"serial", buffer="payload")
    assert orch.copy_from_domain(domain, 0, 6, buffer="payload") == b"serial"
    if worker.level >= 4:
        orch.copy_to_global_domain(domain, 0, b"legacy", buffer="payload")
        assert orch.copy_from_global_domain(domain, 0, 6, buffer="payload") == b"legacy"
    assert not domain.released and not domain.freed

    def lookup(orch, _args, _cfg):
        current = orch.get_domain("tp")
        assert current is domain
        assert current.buffer_range("payload") == (0, 64)
        resources = worker._building_run_resources
        assert resources is not None and resources.requires_ordered_cleanup
        table = resources.live_domains if worker.level == 3 else resources.live_global_domains
        assert table.get("tp") is current

    worker.run(lookup)
    with domain as current:
        assert current is domain
    assert domain.freed


@domain_rank_test
def test_accepted_callback_can_release_while_close_drains(domain_worker):
    worker, members = domain_worker
    saved = []
    request = _request(members, buffers=[CommBufferSpec(name, "uint8", 4, 64) for name in ("payload", "tail")])

    def allocate(orch, _args, _cfg):
        domain = orch.allocate_domain(**request)
        orch.copy_to_domain(domain, 0, b"abcdefgh", offset=60)
        saved.append(domain)

    worker.run(allocate)
    entered, resume = threading.Event(), threading.Event()
    errors = []

    def build(orch, _args, _cfg):
        entered.set()
        assert resume.wait(10)
        domain = orch.get_or_allocate_domain(**request)
        assert orch.get_domain("tp") is domain
        assert domain.member(0).local_worker_id == 1
        with pytest.raises(RuntimeError, match="READY"):
            with worker._operation_lease("fresh operation"):
                pass
        orch.copy_to_domain(domain, 0, b"copy", offset=62)
        assert orch.copy_from_domain(domain, 0, 8, offset=60) == b"abcopygh"
        domain.release()
        assert domain.released and not domain.freed

    def run():
        try:
            worker.run(build)
        except BaseException as exc:
            errors.append(exc)

    def resume_after_close_claim():
        try:
            with worker._hierarchical_start_cv:
                assert worker._hierarchical_start_cv.wait_for(
                    lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=10
                )
            with pytest.raises(RuntimeError, match="READY"):
                worker.create_buffer(1)
            assert worker._orch is not None
            with _callback_run(0, object()), pytest.raises(RuntimeError, match="callback"):
                worker._orch.get_or_allocate_domain(**request)
        except BaseException as exc:
            errors.append(exc)
        finally:
            resume.set()

    runner = threading.Thread(target=run)
    observer = threading.Thread(target=resume_after_close_claim)
    runner.start()
    assert entered.wait(10)
    observer.start()
    try:
        # Native teardown belongs to the init-owner thread; close waits for the accepted callback.
        worker.close()
    finally:
        resume.set()
        runner.join(10)
        observer.join(10)
    assert not runner.is_alive() and not observer.is_alive()
    assert not errors
    assert saved[0].freed


@domain_rank_test
def test_reuse_after_submission_has_no_device_control(domain_worker):
    from simpler.orchestrator import _admit_task_submission  # noqa: PLC0415

    worker, members = domain_worker

    def build(orch, _args, _cfg):
        domain = orch.allocate_domain(**_request(members))
        count = worker._next_alloc_id
        _admit_task_submission(worker)
        assert orch.get_or_allocate_domain(**_request(members)) is domain
        assert worker._next_alloc_id == count
        with pytest.raises(ValueError, match="configuration differs"):
            orch.get_or_allocate_domain(**_request(members, window_size=8192))
        if worker.level == 3:
            with pytest.raises(RuntimeError, match="direct device control"):
                orch.allocate_domain(**_request(members, name="new"))

    worker.run(build)


@pytest.mark.parametrize("use", ["cached", "release_inside", "failed", "copy_to", "copy_from"])
@domain_rank_test
def test_cached_domain_use_enrolls_current_run(domain_worker, use):
    worker, members = domain_worker
    domain = _retained(worker, members)
    args = _tensor_args(domain)
    host = worker.create_buffer(8) if worker.level == 3 and use.startswith("copy") else None

    def consume(orch, _args, _cfg):
        if use == "copy_to":
            if worker.level == 3:
                orch.copy_to(domain.member(0).buffers["payload"], host, nbytes=8)
            else:
                orch.copy_to_domain(domain, 0, b"abcdefgh", buffer="payload")
        elif use == "copy_from":
            if worker.level == 3:
                orch.copy_from(host, domain.member(0).buffers["payload"], nbytes=8)
            else:
                assert len(orch.copy_from_domain(domain, 0, 8, buffer="payload")) == 8
        else:
            worker._record_touched_identities(args)
        if use in ("failed", "copy_to", "copy_from"):
            raise LookupError("consumer failed")
        if use == "release_inside":
            domain.release()
            assert domain.released and not domain.freed
            assert worker._building_run_resources.requires_ordered_cleanup

    if use in ("failed", "copy_to", "copy_from"):
        with pytest.raises(LookupError, match="consumer failed"):
            worker.submit(consume)
        assert domain.released and domain.freed and worker.live_domains == {}
    else:
        run = worker.submit(consume)
        table = run._resources.live_domains if worker.level == 3 else run._resources.live_global_domains
        assert run._resources.requires_ordered_cleanup
        if use == "release_inside":
            pending = (
                run._resources.pending_release_domains
                if worker.level == 3
                else run._resources.pending_release_global_domains
            )
            assert domain in pending and "tp" not in table
        else:
            assert table.get("tp") is domain
        domain.release()
        assert domain.released and not domain.freed
        run.wait()
        assert domain.freed


@domain_rank_test
def test_release_admission_and_worker_ownership(domain_worker):
    from simpler.orchestrator import Orchestrator  # noqa: PLC0415

    worker, members = domain_worker
    domain = _retained(worker, members)
    other = Worker(level=4, num_sub_workers=0)
    with pytest.raises(ValueError, match="creating Worker"):
        Orchestrator(worker._orch._o, other).release_domain(domain)
    scope = domain._release_scope

    def interrupt(_domain):
        raise KeyboardInterrupt("not admitted")

    domain._release_scope = interrupt
    with pytest.raises(KeyboardInterrupt, match="not admitted"):
        domain.release()
    assert not domain.released and not domain.freed
    domain._release_scope = scope
    domain.release()
    domain.release()
    assert domain.freed


@pytest.mark.parametrize("retained", [False, True])
@domain_rank_test
def test_interrupted_pending_publication_preserves_owner(domain_worker, retained):
    worker, members = domain_worker
    saved = [_retained(worker, members)] if retained else []

    class InterruptedQueue(list):
        def append(self, _handle):
            raise KeyboardInterrupt("pending publication")

    def build(orch, _args, _cfg):
        domain = saved[0] if retained else orch.allocate_domain(**_request(members))
        if not retained:
            saved.append(domain)
        resources = worker._building_run_resources
        queue = "pending_release_domains" if worker.level == 3 else "pending_release_global_domains"
        setattr(resources, queue, InterruptedQueue())
        with pytest.raises(KeyboardInterrupt, match="pending publication"):
            domain.release()
        table = resources.live_domains if worker.level == 3 else resources.live_global_domains
        assert table.get("tp") is domain and resources.requires_ordered_cleanup
        assert domain.released and not domain.freed

    worker.run(build)
    assert saved[0].freed


@pytest.mark.parametrize("path", ["explicit", "automatic", "external", "failed_consumer", "close"])
@pytest.mark.parametrize("outcome", ["unknown", "completed"])
@domain_rank_test
def test_failed_release_keeps_debt_without_blocking_tree_teardown(domain_worker, monkeypatch, path, outcome):
    worker, members = domain_worker
    saved, calls, cached = [], [], []
    backend = "_release_domain_claimed" if worker.level == 3 else "_release_global_domain_claimed"
    original = getattr(worker, backend)
    heap_names = tuple(shm.name for shm in worker._named_heap_backings)

    def build(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request(members, retain_after_run=path != "automatic")))
        cached.append(_tensor_args(saved[0]))
        if path == "explicit":
            saved[0].release()

    def fail_consumer(orch, _args, _cfg):
        orch.get_domain("tp")
        raise RuntimeError("consumer failed")

    def release(domain):
        calls.append(domain)
        if outcome == "completed":
            original(domain)
        raise RuntimeError("backend release failed")

    try:
        if path in ("external", "failed_consumer", "close"):
            worker.run(build)
        with monkeypatch.context() as patch:
            patch.setattr(worker, backend, release)
            with pytest.raises(
                RuntimeError, match="unconfirmed" if path == "close" else "consumer failed|release failed"
            ):
                if path == "external":
                    saved[0].release()
                elif path == "failed_consumer":
                    worker.run(fail_consumer)
                elif path == "close":
                    worker.close()
                else:
                    worker.run(build)
            if path == "close":
                assert worker._worker is None and not worker._named_heap_backings
        domain = saved[0]
        assert domain.released and not domain.freed
        target = members[0] if worker.level == 3 else members[0][0]
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, cached[0], target)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="unconfirmed"):
                worker.close()
            assert not domain.freed and not worker._cleanup_journal.empty
            assert worker._worker is None and not worker._named_heap_backings
            for name in heap_names:
                with pytest.raises(FileNotFoundError):
                    worker_mod.SharedMemory(name=name)
        assert calls == [domain]
    finally:
        if saved and not saved[0].freed and not worker._cleanup_journal.empty:
            _close_with_domain_debt(worker)


@pytest.mark.parametrize("pending", [False, True])
@domain_rank_test
def test_interrupted_free_entry_remains_close_owned(domain_worker, monkeypatch, pending):
    worker, members = domain_worker
    saved = []

    def build(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request(members)))
        if pending:
            saved[0].release()

    def interrupt(_handle):
        raise RuntimeError("before free entry")

    boundary = "_free_domain_after_fence" if worker.level == 3 else "_free_global_domain_after_fence"
    try:
        if not pending:
            worker.run(build)
            boundary = "_release_domain_now" if worker.level == 3 else "_release_global_domain_now"
        with monkeypatch.context() as patch:
            patch.setattr(worker, boundary, interrupt)
            with pytest.raises(RuntimeError, match="before free entry"):
                worker.run(build) if pending else saved[0].release()
        assert saved[0].released and not saved[0].freed
        assert not worker._cleanup_journal.empty
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.close()
        assert not saved[0].freed and worker._worker is None
    finally:
        if saved and not saved[0].freed and not worker._cleanup_journal.empty:
            _close_with_domain_debt(worker)


@pytest.mark.parametrize("domain_worker", [4], indirect=True)
@domain_rank_test
def test_confirmed_global_free_retires_interrupted_publication(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    original, calls = worker._release_global_domain_now, []

    def interrupt(handle):
        original(handle)
        calls.append(handle)
        raise KeyboardInterrupt("freed publication interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_release_global_domain_now", interrupt)
        with pytest.raises(KeyboardInterrupt, match="publication"):
            domain.release()
    assert not domain.freed and worker._global_domain_free_results[domain.domain_id] is None
    worker.close()
    assert domain.freed and calls == [domain] and worker._cleanup_journal.empty
    worker._defer_domain_retirement(domain)
    assert worker._cleanup_journal.drive_kinds({"domain-retirement"}) is None
    assert worker._cleanup_journal.empty


@contextmanager
def _domain_serializer_race(worker, monkeypatch, holder, contender, entered, resume):
    condition = worker._submit_mu._cv
    wait = condition.wait
    waiting = threading.Event()
    contender_id = None

    def contend():
        nonlocal contender_id
        contender_id = threading.get_ident()
        contender()

    def observe_wait(*args, **kwargs):
        if threading.get_ident() == contender_id:
            waiting.set()
        return wait(*args, **kwargs)

    monkeypatch.setattr(condition, "wait", observe_wait)
    with _race(holder, contend, entered, resume):
        assert waiting.wait(5), "contender did not reach the submit serializer's wait"
        yield


@pytest.mark.parametrize("conflict", [False, True])
@domain_rank_test
def test_concurrent_creation_is_serialized(domain_worker, monkeypatch, conflict):
    worker, members = domain_worker
    entered, resume, second_entered = threading.Event(), threading.Event(), threading.Event()
    saved = []

    def first(orch, _args, _cfg):
        entered.set()
        assert resume.wait(5)
        saved.append(orch.get_or_allocate_domain(**_request(members)))

    def second(orch, _args, _cfg):
        second_entered.set()
        with pytest.raises(ValueError, match="window_size") if conflict else nullcontext():
            saved.append(orch.get_or_allocate_domain(**_request(members, window_size=8192 if conflict else 4096)))

    with _domain_serializer_race(
        worker, monkeypatch, lambda: worker.run(first), lambda: worker.run(second), entered, resume
    ):
        assert not second_entered.is_set()
    assert worker._next_alloc_id == saved[0].allocation_id + 1
    assert len(saved) == (1 if conflict else 2)
    assert all(domain is saved[0] for domain in saved)


@pytest.mark.parametrize("operation", ["cached", "staging"])
@domain_rank_test
def test_release_waits_for_use_publication_and_staging(domain_worker, monkeypatch, operation):
    worker, members = domain_worker
    domain = _retained(worker, members)
    args = _tensor_args(domain)
    entered, resume, released = threading.Event(), threading.Event(), threading.Event()

    def pause():
        entered.set()
        assert resume.wait(5)
        assert not domain.released and not domain.freed

    def consume(_orch, _args, _cfg):
        worker._record_touched_identities(args)
        pause()

    def release():
        domain.release()
        released.set()

    original = worker._orch._copy_domain_locked

    def copy(*args, **kwargs):
        pause()
        return original(*args, **kwargs)

    if operation == "staging":
        monkeypatch.setattr(worker._orch, "_copy_domain_locked", copy)

    def action():
        if operation == "cached":
            worker.run(consume)
        else:
            worker._orch.copy_to_domain(domain, 0, b"safe")

    with _domain_serializer_race(worker, monkeypatch, action, release, entered, resume):
        assert not released.is_set()
        assert not domain.released and not domain.freed
    assert released.is_set() and domain.freed


@domain_rank_test
def test_domain_lookup_lease_drains_before_close(domain_worker, monkeypatch):
    worker, members = domain_worker
    domain = _retained(worker, members)
    entered, resume = threading.Event(), threading.Event()
    original, found = worker._domain_serialization, []

    @contextmanager
    def pause():
        entered.set()
        assert resume.wait(5)
        with original():
            yield

    def observe_close():
        with worker._hierarchical_start_cv:
            assert worker._hierarchical_start_cv.wait_for(
                lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=5
            )
        assert found == []
        with pytest.raises(RuntimeError, match="READY"):
            worker._get_domain(domain.ref)
        resume.set()

    monkeypatch.setattr(worker, "_domain_serialization", pause)
    with _race(lambda: found.append(worker._get_domain(domain.ref)), observe_close, entered, resume):
        worker.close()
    assert found == [domain] and domain.freed


@domain_rank_test
def test_close_only_scans_owned_comm_directories(monkeypatch, tmp_path, domain_worker):
    comm_root = tmp_path / "comm"
    comm_root.mkdir()
    scanned = tmp_path / "shared-directory-scan"
    unrelated = comm_root / "unrelated.txt"
    unrelated.write_text("other user's temporary file")
    other_worker = comm_root / "other-worker"
    other_worker.mkdir()
    other_marker = other_worker / "marker.ready"
    other_marker.touch()
    listdir, scandir = os.listdir, os.scandir

    def check_scan(path):
        if path in (comm_root, str(comm_root)):
            scanned.write_text(f"pid={os.getpid()}")
            raise AssertionError("shared communication directory must not be enumerated")

    def scoped_listdir(path="."):
        check_scan(path)
        return listdir(path)

    def scoped_scandir(path="."):
        check_scan(path)
        return scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(worker_mod, "_COMM_ROOTINFO_DIR", str(comm_root))
        patch.setattr(os, "listdir", scoped_listdir)
        patch.setattr(os, "scandir", scoped_scandir)
        worker, members = domain_worker
        domain = _retained(worker, members)
        worker.close()

    assert not scanned.exists(), "a parent or child scanned the shared communication directory"
    assert domain.freed
    assert unrelated.read_text() == "other user's temporary file" and other_marker.is_file()
    assert set(comm_root.iterdir()) == {unrelated, other_worker}


@pytest.mark.parametrize("action", ["release", "lookup"])
@pytest.mark.parametrize("waiter", [False, True])
@pytest.mark.timeout(10)
@domain_rank_test
def test_predecessor_destructor_can_access_domain(domain_worker, monkeypatch, action, waiter):
    worker, members = domain_worker
    saved, results = [], []

    class Graph:
        def __call__(self, orch, _args, _cfg):
            saved.append(orch.allocate_domain(**_request(members)))

        def __del__(self):
            try:
                if action == "release":
                    saved[0].release()
                else:
                    assert worker.live_domains["tp"] is saved[0]
                results.append("done")
            except BaseException as exc:
                results.append(exc)

    first = worker.submit(Graph())
    entered, resume = threading.Event(), threading.Event()

    def pause(phase):
        if phase == "after_election":
            entered.set()
            assert resume.wait(5)

    handoff = first._wait_for_handoff

    def resume_waiter():
        resume.set()
        handoff()

    if waiter:
        first._wait_boundary_hook = pause
        monkeypatch.setattr(first, "_wait_for_handoff", resume_waiter)
        with _race(first.wait, lambda: worker.submit(lambda *_: None).wait(), entered, resume):
            pass
    else:
        worker.submit(lambda *_: None).wait()
    first.wait()
    assert results == ["done"] and saved[0].freed == (action == "release")


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "identity",
        "generation",
        "extent",
        "access",
        "path",
        "backend",
        "target",
        "stale",
        "dispatcher",
        "local_dispatcher",
    ],
)
def test_logical_buffer_registration_and_automatic_sidecar(mutation):
    from simpler.buffer import BackendKind, CanonicalIdentity  # noqa: PLC0415
    from simpler.task_interface import (  # noqa: PLC0415
        RemoteAddressSpace,
        RemoteBufferHandle,
        RemoteTensorRef,
        TensorArgType,
        _remote_sidecar_for,
    )

    worker = Worker(level=4, num_sub_workers=0)
    actual = wrap_vmm_window(4096, 64, b"node-own", 7, "L3")
    reference = buffer_reference(actual, owner_worker_id=3, remote_ref=(41, 2))
    assert reference.identity == actual.identity and reference.nbytes == actual.nbytes
    assert reference.backend_kind == BackendKind.REMOTE_SIDECAR and reference.access == actual.access
    assert reference.base == 0 and reference.body == b"" and reference.owner_worker_path_id == 0
    assert reference.address_space == actual.address_space and replace(reference)._remote_ref == (41, 2)
    changes = {
        "identity": {"identity": CanonicalIdentity(b"forged!!", 7, 1)},
        "generation": {"identity": CanonicalIdentity(b"node-own", 7, 2)},
        "extent": {"nbytes": 65},
        "access": {"access": AccessMode.READ},
        "path": {"owner_worker_path_id": 1},
        "backend": {"backend_kind": BackendKind.VMM_WINDOW, "body": (4096).to_bytes(8, "little")},
    }
    if mutation == "local_dispatcher":
        reference = replace(reference, _remote_ref=None)
    with worker._child_prov_lock:
        worker._record_device_alloc(reference, domain_allocation_id=7)
    ordinary = RemoteBufferHandle._from_remote_allocation(
        worker_id=3,
        buffer_id=90,
        generation=5,
        address_space=RemoteAddressSpace.REMOTE_DEVICE,
        nbytes=64,
        remote_addr=8192,
        rkey_or_token=0,
    )
    args = TaskArgs()
    args.add_tensor(
        replace(reference, **changes.get(mutation, {})).tensor([4], DataType.UINT8, byte_offset=4),
        TensorArgType.INPUT if mutation == "access" else TensorArgType.INOUT,
    )
    args.add_tensor(RemoteTensorRef(ordinary, offset=8, shape=(4,), dtype=DataType.UINT8))
    args.add_scalar(19)
    sidecar = _remote_sidecar_for(args)
    assert sidecar is not None
    if mutation == "stale":
        worker._drop_domain_allocs(7)
    try:
        with worker._child_prov_lock:
            with (
                pytest.raises(ValueError, match="stale|registration|registered|dispatcher")
                if mutation
                else nullcontext()
            ):
                prepared = worker._prepare_buffer_references(
                    args, None if mutation == "dispatcher" else sidecar, 4 if mutation == "target" else 3
                )
                worker._child_prov_check_dispatch_locked(args, 3, api="test")
            if mutation is None:
                assert prepared is not None
                assert worker._prepare_buffer_references(args, sidecar, 3) == prepared
                assert _remote_sidecar_for(args) == sidecar and sidecar.tensors[0] is None
                assert args.tensor(0).buffer == reference.to_descriptor() and args.tensor(0).byte_offset == 4
                assert args.scalar(0) == 19 and args.tag(0) == TensorArgType.INOUT
                ordinary_sidecar = prepared.tensors[1]
                assert ordinary_sidecar is not None and ordinary_sidecar.handle is ordinary
                generated = prepared.tensors[0]
                assert generated is not None and generated.handle is None
                assert (generated.desc.buffer_id, generated.desc.generation, generated.desc.offset) == (41, 2, 4)
                reference._remote_ref = (999, 999)
                assert worker._prepare_buffer_references(args, sidecar, 3) == prepared
                read = replace(reference, access=AccessMode.READ)
                for tag in (TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT):
                    with pytest.raises(ValueError, match="access"):
                        TaskArgs().add_tensor(read.tensor([4], DataType.UINT8), tag)
                worker._record_device_alloc(read, domain_allocation_id=7)
                read_args = TaskArgs()
                read_args.add_tensor(read.tensor([4], DataType.UINT8), TensorArgType.INPUT)
                read_prepared = worker._prepare_buffer_references(read_args, replace(sidecar, tensors=(None,)), 3)
                assert read_prepared is not None
                read_sidecar = read_prepared.tensors[0]
                assert read_sidecar is not None and read_sidecar.present
    finally:
        worker.close()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("host_nbytes", [16, 32])
def test_domain_and_host_descriptors_cannot_alias_identity(reverse, separate, host_nbytes):
    from simpler.buffer import ImportContext, ImportRegistry, wrap_process_local_host  # noqa: PLC0415
    from simpler.comm_endpoints import DEVICE_AICPU  # noqa: PLC0415
    from simpler.task_interface import _materialize_chip_task_args  # noqa: PLC0415

    domain = wrap_vmm_window(4096, 32, b"creator1", 1)
    host = wrap_process_local_host(8192, host_nbytes, b"creator1", 1)
    ordered = (host, domain) if reverse else (domain, host)
    registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=b"creator1"))

    def materialize(buffers):
        args = TaskArgs()
        for buffer in buffers:
            args.add_tensor(buffer.tensor([8], DataType.UINT8))
        return _materialize_chip_task_args(args, registry)

    try:
        if separate:
            assert materialize(ordered[:1]).tensor(0).data == (8192 if reverse else 4096)
        with pytest.raises(ValueError, match="different descriptor"):
            materialize(ordered[1:] if separate else ordered)
        assert materialize(ordered[:1]).tensor(0).data == (8192 if reverse else 4096)
    finally:
        registry.close()


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@domain_rank_test
def test_registered_views_resolve_and_revalidate_after_revocation(domain_worker):
    from simpler.buffer import ImportContext, ImportRegistry  # noqa: PLC0415
    from simpler.comm_endpoints import DEVICE_AICPU  # noqa: PLC0415
    from simpler.task_interface import _materialize_chip_task_args  # noqa: PLC0415

    worker, members = domain_worker
    domain = _retained(worker, members)
    actual = domain.local_context(0).buffers["payload"]
    logical = buffer_reference(actual)
    registry = ImportRegistry(
        ImportContext(deployment=DEVICE_AICPU, device_owner_instance_id=worker._owner_instance_id)
    )
    try:
        backing = worker._reexport(logical.to_descriptor())
        args = TaskArgs()
        for offset in (4, 12):
            args.add_tensor(backing.tensor([2], DataType.FLOAT32, byte_offset=offset))
        with pytest.raises(ValueError, match="unrelated|REMOTE_SIDECAR"):
            _materialize_chip_task_args(args, registry)
        for offset, value in ((4, b"abcd"), (12, b"efgh")):
            worker.run(lambda orch, *_: orch.copy_to_domain(domain, 0, value, buffer="payload", offset=offset))
            observed = []
            worker.run(
                lambda orch, *_: observed.append(
                    orch.copy_from_domain(domain, 0, len(value), buffer="payload", offset=offset)
                )
            )
            assert observed == [value]
        assert args.tensor(0).buffer.identity == args.tensor(1).buffer.identity == actual.identity
        owner, other = members
        assert backing.owner_worker_id == owner
        with worker._child_prov_lock:
            prepared = _authorize(worker, args, owner)
            assert [ref.desc.offset for ref in prepared.tensors] == [4, 12]
            with pytest.raises(ValueError, match="targets another worker"):
                _authorize(worker, args, other)
        with pytest.raises(ValueError, match="registered backing"):
            worker._reexport(replace(logical, nbytes=logical.nbytes + 1).to_descriptor())
        domain.release()
        with worker._child_prov_lock, pytest.raises(ValueError, match="stale"):
            _authorize(worker, args, owner)
        with pytest.raises(ValueError, match="stale"):
            worker._reexport(logical.to_descriptor())
    finally:
        registry.close()


@pytest.mark.parametrize("engines", [(), ("sdma",), ("rdma",)])
@domain_rank_test
def test_checked_device_context_rejects_missing_urma(domain_worker, engines):
    worker, members = domain_worker

    def build(orch, _args, _cfg):
        handle = orch.allocate_domain(**_request(members))
        if worker.level != 3:
            with pytest.raises(KeyError):
                handle.device_context(0, workspace_engines=("urma",))
            return
        handle._config = replace(handle._config, workspace_engines=engines)
        with pytest.raises(ValueError, match="urma.*not initialized"):
            handle.device_context(handle.workers[0], workspace_engines=("urma",))

    worker.run(build)


@domain_rank_test
def test_checked_device_context_validates_live_domain_and_scalar_use(domain_worker):
    worker, members = domain_worker
    if worker.level != 3:
        return
    saved = []

    def allocate(orch, _args, _cfg):
        handle = orch.allocate_domain(**_request(members))
        handle._config = replace(handle._config, workspace_engines=("urma",))
        saved.append(handle)
        target = handle.workers[0]
        assert handle.device_context(target, workspace_engines=("urma",)) == handle[target].device_ctx
        with pytest.raises(KeyError):
            handle.device_context(999, workspace_engines=("urma",))
        with pytest.raises(ValueError, match="distinct names"):
            handle.device_context(target, workspace_engines=("unknown",))

    worker.run(allocate)
    handle = saved[0]

    def reuse(_orch, _args, _cfg):
        handle.device_context(handle.workers[0], workspace_engines=("urma",))
        resources = worker._building_run_resources
        table = resources.live_domains if worker.level == 3 else resources.live_global_domains
        assert table[handle.name] is handle

    worker.run(reuse)
    handle.release()
    with pytest.raises(RuntimeError, match="released"):
        handle.device_context(handle.workers[0], workspace_engines=("urma",))


@pytest.mark.parametrize(
    ("domain_worker", "platform"), [(3, "a5"), (3, "a2a3"), ("external-l3", "a2a3")], indirect=["domain_worker"]
)
@pytest.mark.parametrize("fail_second_import", [False, True])
@domain_rank_test
def test_host_domain_wire_cpu_import_retention_and_rollback(
    domain_worker, monkeypatch, fail_second_import, native_host_memory, platform
):
    worker, _members = domain_worker
    # Exercise real parent transactions with a host-only stand-in for the native child allocator.
    monkeypatch.setitem(worker._config, "platform", platform)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    owners = {}
    captured = []
    imports = []

    def reply(chip, control, payload):
        allocation, rank, size, sizes, name = _chip_domain_request(worker, chip, payload)
        if control == worker_mod.ControlName.RELEASE_CHIP_DOMAIN:
            owner = owners.pop(chip)
            owner.close()
            owner.unlink()
            return b""
        assert control == worker_mod.ControlName.ALLOC_CHIP_DOMAIN
        assert rank == chip and name and sizes == (64, 64)
        if chip == 0:
            captured.append(worker._live_domains["host"])
        owners[chip] = native_host_memory(name=name, size=size)
        return _chip_domain_owned(worker, chip, allocation, size, sizes)

    def import_mapping(name, size):
        if fail_second_import and imports:
            raise RuntimeError("injected CPU import failure")
        mapping = HostBufferMapping(name, size)
        imports.append(mapping)
        return mapping

    monkeypatch.setattr(worker, "_global_domain_control", reply)
    monkeypatch.setattr(worker_mod, "HostBufferMapping", import_mapping)
    request = _request(
        [0, 1],
        name="host",
        memory_source=AddressSpace.HOST,
        buffers=[CommBufferSpec("prefix", "uint8", 64, 64), CommBufferSpec("table", "uint8", 64, 64)],
    )

    def allocate(orch, _args, _cfg):
        orch.get_or_allocate_domain(**request)

    if fail_second_import:
        with pytest.raises(RuntimeError, match="CPU import failure"):
            worker.run(allocate)
        assert captured[0].released and captured[0].freed
        assert len(imports) == 1 and imports[0].buf is None
        assert owners == {}
        return

    worker.run(allocate)
    domain = captured[0]
    offset, nbytes = domain.buffer_range("table")
    table = domain.member(1).buffers["table"]
    assert table.shm is domain.member(1).buffers["prefix"].shm
    with table.shm.buf[offset : offset + nbytes] as view:
        view[:] = bytes([37]) * 64
    assert bytes(owners[1].buf[64:128]) == bytes([37]) * 64
    assert bytes(owners[0].buf[64:128]) == bytes(64)
    worker.run(allocate)
    assert captured == [domain]  # Reuse does not allocate or clear the backing.
    saved = domain.member(1).buffers["table"]
    with saved.shm.buf[offset : offset + nbytes] as view:
        assert bytes(view) == bytes([37]) * 64
    names = {mapping.name for mapping in imports}
    assert len(names) == 2
    if platform == "a2a3":
        prefix = worker_mod._shm_name(worker._shm_token, f"a3-{os.getpgrp():x}-")
        assert prefix is not None
        assert all(name.startswith(prefix) and len(name) <= 30 for name in names)
    domain.release()
    assert domain.freed and owners == {}
    assert all(mapping.buf is None for mapping in imports)
    assert saved.shm.buf is None
    for name in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("phase", ["before_truncate", "before_reply", "after_reply"])
@pytest.mark.parametrize("platform", ["a5", "a2a3"])
@domain_rank_test
def test_host_domain_creator_death_is_reclaimed_by_worker_close(
    domain_worker, monkeypatch, native_host_memory, phase, platform
):
    if not os.path.isdir("/dev/shm"):
        pytest.skip("namespace scanning requires Linux /dev/shm")
    posixshmem = pytest.importorskip("_posixshmem")
    worker, _members = domain_worker
    before_reply = phase != "after_reply"
    monkeypatch.setitem(worker._config, "platform", platform)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    foreign = native_host_memory(name=worker_mod._shm_name(uuid.uuid4().hex, "host-test"))
    names = []
    creators = []
    saved = []

    def reply(chip, control, payload):
        allocation, rank, size, sizes, name = _chip_domain_request(worker, chip, payload)
        if control == worker_mod.ControlName.RELEASE_CHIP_DOMAIN:
            raise RuntimeError("Host window creator exited")
        assert control == worker_mod.ControlName.ALLOC_CHIP_DOMAIN
        assert rank == chip and name
        names.append(name)
        # This owner uses POSIX directly, so its name survives process death.
        creator = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import os, sys, signal, _posixshmem; "
                "fd = _posixshmem.shm_open('/' + sys.argv[1], os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600); "
                "size = int(sys.argv[2]);\n"
                "if size: os.ftruncate(fd, size)\n"
                "os.close(fd); "
                "print('ready', flush=True); signal.pause()",
                name,
                str(0 if phase == "before_truncate" else size),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        creators.append(creator)
        assert creator.stdout is not None
        assert select.select([creator.stdout], [], [], 10)[0]
        assert creator.stdout.readline().strip() == "ready"
        if before_reply:
            creator.kill()
            assert creator.wait(timeout=5) == -signal.SIGKILL
            raise RuntimeError("Host window creator exited before reply")
        return _chip_domain_owned(worker, chip, allocation, size, sizes)

    monkeypatch.setattr(worker, "_global_domain_control", reply)

    def allocate(orch, _args, _cfg):
        saved.append(orch.allocate_domain(**_request([0, 1], memory_source=AddressSpace.HOST)))

    try:
        if before_reply:
            with pytest.raises(RuntimeError, match="creator exited"):
                worker.run(allocate)
        else:
            worker.run(allocate)
            assert len(saved[0]._host_mappings) == 2
            for creator in creators:
                creator.kill()
                assert creator.wait(timeout=5) == -signal.SIGKILL
            borrowed = saved[0].member(0).buffers["payload"].shm
        assert len(names) == 2 and len(set(names)) == 2
        assert all(len(name) <= 30 for name in names)
        assert all(Path("/dev/shm", name).exists() for name in names)
        _close_with_domain_debt(worker)
        if not before_reply:
            assert borrowed.buf is None
        assert all(not Path("/dev/shm", name).exists() for name in names)
        assert Path("/dev/shm", foreign.name).exists()
    finally:
        for creator in creators:
            if creator.poll() is None:
                creator.kill()
            creator.wait(timeout=5)
            if creator.stdout is not None:
                creator.stdout.close()
        for name in names:
            try:
                posixshmem.shm_unlink("/" + name)
            except FileNotFoundError:
                pass


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("release_path", ["explicit", "automatic", "worker_close"])
@domain_rank_test
def test_host_exports_fence_worker_domain_cleanup(domain_worker, native_host_memory, release_path):
    worker, members = domain_worker
    saved, views = [], []

    def allocate(orch, _args, _cfg):
        domain = orch.allocate_domain(**_request(members, retain_after_run=release_path != "automatic"))
        saved.append(domain)
        # The sim domain drives the real Worker lifecycle; CPU imports model
        # the Host windows without requiring an A5 allocator on a UT runner.
        for _ in members:
            owner = native_host_memory()
            domain._host_mappings.append(HostBufferMapping(owner.name, owner.size))
        views.append(np.ndarray((8,), dtype=np.int32, buffer=domain._host_mappings[-1].buf)[1:3])

    try:
        if release_path == "automatic":
            with pytest.raises(BufferError, match="export"):
                worker.run(allocate)
        else:
            worker.run(allocate)
            with pytest.raises(BufferError, match="export"):
                saved[0].release() if release_path == "explicit" else worker.close()
        domain = saved[0]
        assert not domain.released and not domain.freed
        assert worker._live_domains[domain.name] is domain
        assert domain.allocation_id not in worker._domain_free_results
        assert worker._worker is not None and worker._mpi_direct_session.active
        assert worker._lifecycle is worker_mod._Lifecycle.READY
        with domain._host_mappings[0].buf as view:
            view[0] = 19
        views[0][0] = 23
        assert views[0][0] == 23
    finally:
        views.clear()
    if release_path == "explicit":
        domain.release()
    else:
        worker.close()
    assert domain.released and domain.freed
    assert not domain._host_mappings


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@domain_rank_test
def test_worker_close_checks_exports_before_releasing_any_domain(domain_worker, native_host_memory):
    worker, members = domain_worker
    domains = []

    def allocate(orch, _args, _cfg):
        for name in ("borrowed", "unborrowed"):
            domain = orch.allocate_domain(**_request(members, name=name))
            owner = native_host_memory()
            domain._host_mappings.append(HostBufferMapping(owner.name, owner.size))
            domains.append(domain)

    worker.run(allocate)
    with domains[0]._host_mappings[0].buf:
        with pytest.raises(BufferError, match="export"):
            worker.close()
        assert all(not domain.released and not domain.freed for domain in domains)
        assert not worker._domain_free_results
        with domains[1]._host_mappings[0].buf as view:
            view[0] = 31
    worker.close()
    assert all(domain.freed for domain in domains)


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@domain_rank_test
def test_worker_close_rechecks_exports_created_by_admitted_run(domain_worker, native_host_memory):
    worker, members = domain_worker
    entered, resume = threading.Event(), threading.Event()
    domains, views, errors = [], [], []
    owner = native_host_memory()

    def allocate(orch, _args, _cfg):
        entered.set()
        assert resume.wait(10)
        domain = orch.allocate_domain(**_request(members))
        mapping = HostBufferMapping(owner.name, owner.size)
        domain._host_mappings.append(mapping)
        domains.append(domain)
        views.append(np.ndarray((8,), dtype=np.int32, buffer=mapping.buf)[1:3])

    def run():
        try:
            worker.run(allocate)
        except BaseException as exc:
            errors.append(exc)

    def resume_after_close_claim():
        try:
            with worker._hierarchical_start_cv:
                assert worker._hierarchical_start_cv.wait_for(
                    lambda: worker._lifecycle is worker_mod._Lifecycle.CLOSED, timeout=10
                )
        except BaseException as exc:
            errors.append(exc)
        finally:
            resume.set()

    runner = threading.Thread(target=run)
    observer = threading.Thread(target=resume_after_close_claim)
    runner.start()
    try:
        assert entered.wait(10)
        observer.start()
        with pytest.raises(BufferError, match="export"):
            worker.close()
        assert worker._lifecycle is worker_mod._Lifecycle.CLOSED
        assert not worker._teardown_attempted and worker._worker is not None
        assert not domains[0].released and not domains[0].freed
        assert worker._live_domains[domains[0].name] is domains[0]
        views[0][0] = 41
        assert views[0][0] == 41
    finally:
        resume.set()
        runner.join(10)
        if observer.ident is not None:
            observer.join(10)
        views.clear()
    assert not runner.is_alive() and not observer.is_alive() and not errors
    worker.close()
    assert domains[0].freed


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@domain_rank_test
def test_a3_host_domain_sdma_requires_native_worker_opt_in(domain_worker, monkeypatch):
    worker, members = domain_worker
    monkeypatch.setitem(worker._config, "platform", "a2a3")
    with pytest.raises(ValueError, match="requires Worker"):
        worker.run(
            lambda orch, _args, _cfg: orch.allocate_domain(
                **_request(members, memory_source=AddressSpace.HOST, workspace_engines=("sdma",))
            )
        )
    assert worker.live_domains == {}


@pytest.mark.parametrize("domain_worker", [3], indirect=True)
@pytest.mark.parametrize("abort_fails", [False, True])
@domain_rank_test
def test_a3_host_domain_reclaims_backing_after_lost_reply(domain_worker, monkeypatch, native_host_memory, abort_fails):
    if abort_fails and not os.path.isdir("/dev/shm"):
        pytest.skip("namespace scanning requires Linux /dev/shm")
    worker, members = domain_worker
    monkeypatch.setitem(worker._config, "platform", "a2a3")
    monkeypatch.setitem(worker._config, "enable_sdma", True)
    monkeypatch.setattr(worker, "_ensure_comm_base", lambda: None)
    names = []
    released = []
    owners = {}

    def backing_exists(name):
        try:
            fd = getattr(shared_memory, "_posixshmem").shm_open(f"/{name}", os.O_RDONLY, 0)
        except FileNotFoundError:
            return False
        os.close(fd)
        return True

    def reply(chip, control, payload):
        from simpler.remote_l3_protocol import encode_chip_domain_outcome  # noqa: PLC0415

        allocation, rank, size, sizes, name = _chip_domain_request(worker, chip, payload)
        if control == worker_mod.ControlName.RELEASE_CHIP_DOMAIN:
            released.append(chip)
            if abort_fails:
                raise RuntimeError("injected Host abort failure")
            owner = owners.pop(chip)
            owner.close()
            owner.unlink()
            return b""
        assert control == worker_mod.ControlName.ALLOC_CHIP_DOMAIN
        mask = struct.unpack_from("<I", payload, 8 + worker_mod._DOMAIN_WORKSPACE_MASK_OFFSET)[0]
        assert mask == 1 and name and not backing_exists(name)
        names.append(name)
        if rank == 0 or abort_fails:
            owners[chip] = native_host_memory(name=name, size=size)
        if rank == 0:
            return _chip_domain_owned(worker, chip, allocation, size, sizes)
        if abort_fails:
            raise RuntimeError("injected Host registration failure: lost reply")
        return encode_chip_domain_outcome(
            worker_mod._DOMAIN_REPLY_REJECTED, 0, "injected Host registration failure", b""
        )

    monkeypatch.setattr(worker, "_global_domain_control", reply)
    with pytest.raises(RuntimeError, match="injected Host registration failure"):
        worker.run(
            lambda orch, _args, _cfg: orch.get_or_allocate_domain(
                **_request(members, memory_source=AddressSpace.HOST, workspace_engines=("sdma",))
            )
        )
    assert len(set(names)) == len(members)
    assert sorted(released) == sorted(members if abort_fails else members[:1])
    assert worker.live_domains == {}
    if abort_fails:
        assert all(backing_exists(name) for name in names)
        _close_with_domain_debt(worker)
    assert all(not backing_exists(name) for name in names)


def mpi_l3_domain_controller(context):
    worker = context.create_worker()
    retained = []
    before = b"prefix sentinel"
    values = (b"first member", b"second member")
    ordered = (1, 0)

    def allocate(orch, _args, _config):
        domain = orch.allocate_domain(
            name="reordered",
            members=ordered,
            window_size=512,
            buffers=(CommBufferSpec("prefix", "uint8", 64, 64), CommBufferSpec("payload", "uint8", 64, 64)),
            retain_after_run=True,
        )
        for rank, worker_id in enumerate(ordered):
            ctx = domain[worker_id]
            assert ctx.domain_rank == rank
            assert ctx.local_window_base is None
            assert ctx.buffers["payload"].base == 0
            orch.copy_to_domain(domain, rank, before, buffer="prefix")
            orch.copy_to_domain(domain, rank, values[rank], buffer="payload", offset=5)
        retained.append(domain)

    def verify(orch, _args, _config):
        domain = orch.get_domain("reordered")
        assert domain is retained[0]
        for rank, payload in enumerate(values):
            assert orch.copy_from_domain(domain, rank, len(before), buffer="prefix") == before
            assert orch.copy_from_domain(domain, rank, len(payload), buffer="payload", offset=5) == payload
        domain.release()

    worker.run(allocate)
    worker.run(verify)
    assert retained[0].freed


def test_direct_mpi_l3_domain_reordered_members_keep_and_retire_window(tmp_path, monkeypatch):
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    from simpler.mpi_direct_supervisor import run_supervisor  # noqa: PLC0415

    if not (launcher := shutil.which("mpiexec") or shutil.which("mpirun")):
        return pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(root), os.environ.get("PYTHONPATH", ""))))
    ranks = [
        {
            "rank": worker + 1,
            "worker_id": worker,
            "level": 2,
            "host": "localhost",
            "platform": "a2a3sim",
            "device_ids": [worker],
        }
        for worker in range(2)
    ]
    topology = tmp_path / "topology.json"
    topology.write_text(
        json.dumps(
            {
                "controller_host": "localhost",
                "controller_level": 3,
                "controller_platform": "a2a3sim",
                "executor_ranks": ranks,
            }
        )
    )
    reports = {}
    assert (
        run_supervisor(
            topology,
            "tests.ut.py.test_comm_domain:mpi_l3_domain_controller",
            mpirun_path=launcher,
            cleanup_reports=reports,
        )
        == 0
    )
    assert set(reports) == {0, 1, 2}
    assert all(report.cleanup == "succeeded" for report in reports.values())
