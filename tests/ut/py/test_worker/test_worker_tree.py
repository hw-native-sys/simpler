# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Startup and shutdown of a declared Worker tree."""

import os
import socket
import sys
import time
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from simpler import Worker, WorkerSpec
from simpler._scoped_registration import Registration
from simpler.startup_preparation import NodeStartupHook

from ._harness import TEST_WALL_BUDGET_S, hard_timeout, requires_sim_binaries


@pytest.mark.parametrize("level", [3, 4, 5, 6])
def test_mailbox_tree_has_one_lifecycle(level, tmp_path):
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub", name="cpu", worker_id=25)])
    for parent in range(4, level + 1):
        spec = WorkerSpec(parent, children=[spec, WorkerSpec(kind="sub", worker_id=7)])

    with hard_timeout(TEST_WALL_BUDGET_S), Worker(spec, transport="mailbox", heap_ring_size=1 << 20) as worker:
        assert worker.spec is spec
        tree = worker.topology
        assert tree.level == level
        target = 25 if level == 3 else 7
        assert tree.subworkers[0].worker_id == target
        report = tmp_path / "subworker.pid"

        def record_pid(_args):
            report.write_text(str(os.getpid()))

        handle = worker.register(record_pid, children=[tree.subworkers[0]])
        worker.init()
        assert worker.topology is tree
        entry = worker.register(
            lambda orch, _args, _cfg: orch.submit_sub(handle, worker=orch.topology.subworkers[0]), kind="orch"
        )
        worker.run(entry)
        assert int(report.read_text()) == worker._sub_pids[0]
        with pytest.raises(RuntimeError, match="already initialized"):
            worker.init()
        pids = [*worker._sub_pids, *worker._next_level_pids]
        assert len(pids) == (1 if level == 3 else 2)

    worker.close()
    with pytest.raises(RuntimeError, match="closed"):
        worker.init()
    for pid in pids:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)


@pytest.mark.parametrize(
    ("transport", "batch"),
    [
        pytest.param("mailbox", True, id="within-batch"),
        pytest.param("mailbox", False, id="between-programs"),
        pytest.param("mpi", True, id="mpi-within-batch", marks=pytest.mark.direct_mpi),
    ],
)
def test_startup_deadline_stops_new_registrations_but_allows_rollback(monkeypatch, require_mpi, transport, batch):
    if transport == "mpi":
        require_mpi(native=True, default_mpich=True)
    targets = [WorkerSpec(kind="sub") for _ in range(2 if batch else 1)]
    spec = WorkerSpec(3, children=targets)
    control = Registration._control
    installs = []
    waits = []
    releases = []
    offset = 0.0

    def expire_after_first(self, worker, slot, token, *, install, **kwargs):
        nonlocal offset
        result = control(self, worker, slot, token, install=install, **kwargs)
        if install:
            installs.append(slot)
            waits.append(kwargs["timeout_s"])
            offset = 120.0
        else:
            releases.append(slot)
        return result

    with Worker(spec, platform="a2a3sim", transport=transport, startup_timeout_s=60, py_control_timeout_s=90) as worker:
        worker.register(lambda args: 1, kind="sub")
        if not batch:
            worker.register(lambda args: 2, kind="sub")
        monkeypatch.setattr(Registration, "_control", expire_after_first)
        monkeypatch.setattr("simpler.worker._monotonic", lambda: time.monotonic() + offset)
        with pytest.raises(TimeoutError, match="register callable.*deadline"):
            worker.init()
        assert len(installs) == 1
        if transport == "mpi":
            assert waits == [90]
        else:
            assert 0 < waits[0] <= 60
        if batch:
            assert releases == installs
        assert not worker._has_live_resources()


@pytest.mark.parametrize("startup", [True, False], ids=["startup", "dynamic"])
def test_mailbox_subtree_registration_uses_parent_budget(monkeypatch, tmp_path, startup):
    stage = WorkerSpec(3, children=[WorkerSpec(kind="sub"), WorkerSpec(kind="sub")])
    spec = WorkerSpec(4, children=[stage])
    actions = tmp_path / "child-controls"
    loans = []
    offset = 0.0
    control = Registration._control

    def observe(self, worker, slot, token, *, install, **kwargs):
        nonlocal offset
        if token is not None:
            loans.append((install, token))
        result = control(self, worker, slot, token, install=install, **kwargs)
        if token is None:
            with actions.open("a") as log:
                print(install, slot, self.program.digest.hex(), file=log)
            if install:
                offset = 120.0
        return result

    monkeypatch.setattr(Registration, "_control", observe)
    monkeypatch.setattr("simpler.worker._monotonic", lambda: time.monotonic() + offset)
    with hard_timeout(TEST_WALL_BUDGET_S), Worker(spec, transport="mailbox", startup_timeout_s=60) as worker:
        if not startup:
            worker.init()
        handle = worker.register(lambda args: None, kind="sub", level=2)
        if startup:
            with pytest.raises(RuntimeError, match="register callable.*deadline"):
                worker.init()
        else:
            worker.unregister(handle)
    assert loans == [(True, loans[0][1]), (False, loans[0][1])]
    controls = actions.read_text().splitlines()
    digest = controls[0].split()[-1]
    targets = [0] if startup else [0, 1]
    assert controls == [f"{install} {slot} {digest}" for install in (True, False) for slot in targets]


def test_nested_deadline_reaps_the_ready_sibling(monkeypatch):
    """A late child must fail even if it would fit a fresh startup window."""
    application_pid = os.getpid()
    started = []
    fork = os.fork

    def observe_fork():
        pid = fork()
        if pid:
            started.append(pid)
        return pid

    monotonic = time.monotonic
    spec = WorkerSpec(
        4,
        children=[
            WorkerSpec(kind="sub", name="ready"),
            WorkerSpec(3, name="late", worker_id=25, children=[WorkerSpec(kind="sub")]),
        ],
    )

    def clock():
        return monotonic() + (0 if os.getpid() == application_pid else 120)

    with hard_timeout(TEST_WALL_BUDGET_S), Worker(spec, startup_timeout_s=60, heap_ring_size=1 << 20) as worker:
        monkeypatch.setattr(os, "fork", observe_fork)
        monkeypatch.setattr(time, "monotonic", clock)
        with pytest.raises(RuntimeError, match="late.*25.*deadline"):
            worker.init()
        assert worker._last_rollback is not None
        assert len(worker._last_rollback["graceful"]) == 1
        assert not worker._last_rollback["killed"]
        assert len(started) == 2
        for pid in started:
            with pytest.raises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        assert not worker._has_live_resources()
        with pytest.raises(RuntimeError, match="startup failed"):
            worker.init()


def test_sparse_tree_uses_the_declared_device_owners():
    first = WorkerSpec(3, name="first", worker_id=25, children=[WorkerSpec(2, device_id=3)])
    second = WorkerSpec(
        3,
        name="second",
        worker_id=7,
        children=[
            WorkerSpec(2, name="a", device_id=1, worker_id=25),
            WorkerSpec(kind="sub", worker_id=25),
            WorkerSpec(2, name="b", device_id=8, worker_id=7),
        ],
    )
    spec = WorkerSpec(4, children=[first, second])
    with Worker(
        spec,
        platform="a5sim",
        runtime="host_build_graph",
        disable_pgo=True,
        session_timeout_s=13,
        startup_timeout_s=25,
        collect_across_runs=True,
        heap_ring_size=1 << 20,
    ) as worker:
        tree = worker.topology
        assert [child.worker_id for child in tree.workers] == [25, 7]
        assert [child.global_device_rank for child in tree["second"].workers] == [1, 0]
        left, right = worker._next_level_workers
        assert left.topology is tree["second"] and left.spec is second
        assert right.topology is tree["first"] and right.spec is first
        assert left._config["device_ids"] == (8, 1)
        assert left._config["global_device_ranks"] == (0, 1)
        assert right._config["global_device_ranks"] == (2,)
        for scheduler in (left, right):
            assert scheduler._disable_pgo
            assert scheduler._config["collect_across_runs"]
            assert scheduler._startup_timeout_s == 25
            assert scheduler._remote_session_timeout_s() == 13
            assert scheduler._config["heap_ring_size"] == 1 << 20
            assert scheduler._config["platform"] == "a5sim"
            assert scheduler._config["runtime"] == "host_build_graph"
            assert scheduler._config["comm_profile"] == "sim"
            assert not scheduler._use_default_l3_mpi


def test_a5_hbg_mpi_tree_uses_root_calendar_policy():
    spec = WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])])
    with Worker(spec, platform="a5sim", runtime="host_build_graph", transport="mpi", disable_pgo=True) as worker:
        assert worker._owned_mpi_launch is not None
        assert worker._owned_mpi_launch.topology.controller_disable_pgo


def test_declared_trees_cannot_be_extended_or_attached():
    node = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(WorkerSpec(4, children=[node])) as parent, Worker(level=3) as child:
        with pytest.raises(ValueError, match="fixed"):
            parent.add_worker(child)
    with Worker(level=4) as parent, Worker(node) as child:
        with pytest.raises(ValueError, match="fixed"):
            parent.add_worker(child)


@pytest.mark.parametrize("level", [2, 3, 6])
@requires_sim_binaries
def test_sim_device_starts_alone_and_nested(level):
    spec = WorkerSpec(2, device_id=0)
    for parent in range(3, level + 1):
        spec = WorkerSpec(parent, children=[spec])
    transport = "auto" if level == 2 else "mailbox"
    with (
        hard_timeout(TEST_WALL_BUDGET_S),
        Worker(spec=spec, platform="a2a3sim", transport=transport, heap_ring_size=1 << 20) as worker,
    ):
        worker.init()
        assert worker._initialized
    assert not worker._has_live_resources()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"level": 3}, "WorkerSpec"),
        ({"device_ids": [0]}, "device_ids"),
        ({"subworker_ids": [7]}, "WorkerSpec"),
        ({"global_device_ranks": [1]}, "global_device_ranks"),
        ({"enable_sdma": True}, "enable_sdma"),
        ({"startup_hook": lambda: None}, "NodeStartupHook"),
        ({"collect_across_runs": 1}, "collect_across_runs"),
        ({"heap_ring_size": True}, "heap_ring_size"),
        ({"heap_ring_size": -1}, "heap_ring_size"),
        ({"heap_ring_size": 1 << 64}, "heap_ring_size"),
        ({"transport": "unsupported"}, "transport"),
        ({"transport": "mpi", "platform": "a5sim", "runtime": "invalid"}, "Direct MPI"),
        ({"transport": "mpi", "platform": "a2a3sim", "comm_profile": "a3-fabric-v1"}, "comm_profile"),
        ({"transport": "mailbox", "platform": "a5sim", "comm_profile": "a5-fabric-v1"}, "comm_profile"),
        ({"transport": "mailbox", "mpi_python_executable": sys.executable}, "require MPI"),
        ({"transport": "mailbox", "startup_hook": NodeStartupHook("test:setup")}, "require MPI"),
        ({"startup_timeout_s": float("nan")}, "startup_timeout_s"),
        ({"py_control_timeout_s": float("nan")}, "py_control_timeout_s"),
        ({"py_control_timeout_s": float("inf")}, "py_control_timeout_s"),
        ({"py_control_timeout_s": -1}, "py_control_timeout_s"),
        ({"py_control_timeout_s": 0}, "py_control_timeout_s"),
        ({"session_timeout_s": float("inf")}, "session_timeout_s"),
        ({"session_timeout_s": 0}, "session_timeout_s"),
    ],
)
def test_invalid_root_options_fail_before_startup(options, message):
    spec = WorkerSpec(4, children=[WorkerSpec(3, children=[WorkerSpec(kind="sub")])])
    with pytest.raises((TypeError, ValueError), match=message):
        Worker(spec, **options)


def test_placement_constraints_are_checked_only_at_worker_construction(monkeypatch):
    local, remote = "192.0.2.10", "192.0.2.20"
    probe = Mock()
    monkeypatch.setattr(socket, "socket", lambda *_: nullcontext(probe))
    probe.getsockname.return_value = (local, 0)
    stage = WorkerSpec(3, host=remote, children=[WorkerSpec(kind="sub")])
    assert stage.resolve().host == remote
    with pytest.raises(ValueError, match="root host"):
        Worker(stage)
    with pytest.raises(ValueError, match="require MPI"):
        Worker(WorkerSpec(4, host=local, children=[stage]), transport="mailbox")


def test_transport_requires_an_eligible_target():
    with pytest.raises(ValueError, match="standalone L2"):
        Worker(WorkerSpec(2, device_id=0), transport="mailbox")
    with pytest.raises(ValueError, match="non-root Direct MPI scheduler"):
        Worker(WorkerSpec(3, children=[WorkerSpec(2, device_id=0)]), startup_hook=NodeStartupHook("test:setup"))


@pytest.mark.parametrize(
    ("options", "device", "mpi"),
    [
        ({}, True, True),
        ({"runtime": "host_build_graph"}, True, True),
        ({"platform": "a5sim"}, True, False),
        ({"platform": "a2a3sim", "transport": "mailbox"}, True, False),
        ({"platform": "a2a3sim"}, False, True),
        ({}, False, False),
    ],
)
def test_auto_respects_the_standalone_transport_policy(options, device, mpi):
    target = WorkerSpec(2, device_id=1) if device else WorkerSpec(kind="sub")
    with Worker(WorkerSpec(3, children=[target]), **options) as worker:
        assert worker._use_default_l3_mpi is (sys.platform == "linux" and mpi)
        assert worker._owned_mpi_launch is None


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, (120, 1)),
        ({"health_timeout_s": 0.5}, (0.5, 0.25)),
        ({"health_timeout_s": 10, "heartbeat_interval_s": 0.25}, (10, 0.25)),
    ],
)
def test_mpi_tree_uses_independent_health_timeout(options, expected):
    spec = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(spec, transport="mpi", session_timeout_s=120, **options) as worker:
        topology = worker._owned_mpi_launch.topology
        assert topology.session_timeout_s == 120
        assert (topology.effective_health_timeout_s, topology.heartbeat_interval_s) == expected


@pytest.mark.parametrize(
    "options",
    [
        {"health_timeout_s": -1},
        {"heartbeat_interval_s": True},
        {"heartbeat_interval_s": float("nan")},
        {"health_timeout_s": 1, "heartbeat_interval_s": 1},
    ],
)
def test_reject_invalid_health_settings_before_launch(options):
    with pytest.raises(ValueError, match="health_timeout_s|heartbeat_interval_s"):
        Worker(WorkerSpec(3, children=[WorkerSpec(kind="sub")]), transport="mpi", **options)
