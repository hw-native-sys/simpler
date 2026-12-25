# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Explicit communication access contracts at the orchestration boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import WorkerSpec
from simpler.buffer import AddressSpace
from simpler.comm_domain import CommDomainRef, DomainConfig
from simpler.orchestrator import Orchestrator, _callback_run
from simpler.task_interface import CommDomainHandle
from simpler.worker import Worker, _RunResources


@pytest.fixture
def declaration():
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        transport="mailbox",
        platform="a2a3",
        runtime="tensormap_and_ringbuffer",
    )
    resources = _RunResources()
    worker._building_run_resources = resources
    domain = CommDomainHandle(
        name="owned", workers=(0, 1), allocation_id=0, retain_after_run=True, _release_fn=lambda _h: None
    )
    domain._config = DomainConfig.capture((0, 1), 64, (), True, ())
    worker._live_domains[domain.name] = domain
    try:
        yield worker, Orchestrator(None, worker), resources, domain
    finally:
        worker._building_run_resources = None
        worker._live_domains.clear()


def test_declaration_requires_current_worker_callback(declaration):
    worker, orch, _resources, domain = declaration
    with pytest.raises(RuntimeError, match="callback"):
        orch.declare_comm_domains([domain])
    with _callback_run(1, object()), pytest.raises(RuntimeError, match="callback"):
        orch.declare_comm_domains([domain])


def test_declaration_retains_scalar_only_domain_until_run_fence(declaration):
    worker, orch, resources, domain = declaration
    with _callback_run(1, worker):
        orch.declare_comm_domains([domain])
        orch.declare_comm_domains([])
    assert resources.declared_comm_domains == {0: domain}
    assert domain._run_uses[id(resources)] is resources
    assert resources.live_domains[domain.name] is domain


def test_declaration_rejects_foreign_domain_without_claiming_it(declaration):
    worker, orch, resources, _domain = declaration
    foreign = CommDomainHandle(name="other", workers=(0, 1), retain_after_run=True, _release_fn=lambda _h: None)
    with _callback_run(1, worker), pytest.raises(ValueError, match="belong"):
        orch.declare_comm_domains([foreign])
    assert resources.declared_comm_domains is None
    assert not foreign._run_uses


def test_declaration_keeps_both_host_and_device_contexts_live(declaration):
    worker, orch, resources, device = declaration
    host = CommDomainHandle(
        name="host",
        workers=(0, 1),
        allocation_id=1,
        retain_after_run=True,
        _release_fn=lambda _h: None,
        memory_source=AddressSpace.HOST,
    )
    host._config = DomainConfig.capture((0, 1), 64, (), True, (), memory_source=AddressSpace.HOST)
    worker._live_domains[host.name] = host
    with _callback_run(1, worker):
        orch.declare_comm_domains([host, device])
    assert resources.declared_comm_domains == {0: device, 1: host}
    assert resources.retained_domain_uses == {0: device, 1: host}
    for domain in (device, host):
        assert domain._run_uses[id(resources)] is resources
        assert resources.live_domains[domain.name] is domain


@pytest.mark.parametrize("unsupported", ["mpi-host", "host-workspace", "workspace", "nonretained", "released"])
def test_declaration_rejects_unsupported_domain(declaration, unsupported):
    worker, orch, resources, domain = declaration
    if unsupported == "mpi-host":
        worker._mpi_direct_worker_ids = [1]
        domain._config = DomainConfig.capture((0, 1), 64, (), True, (), memory_source=AddressSpace.HOST)
    elif unsupported == "host-workspace":
        domain._config = DomainConfig.capture(
            (0, 1), 64, (), True, (), workspace_engines=("urma",), memory_source=AddressSpace.HOST
        )
    elif unsupported == "workspace":
        domain._config = DomainConfig.capture((0, 1), 64, (), True, (), workspace_engines=("sdma",))
    elif unsupported == "nonretained":
        domain.retain_after_run = False
    else:
        domain._released = True
    with _callback_run(1, worker), pytest.raises((ValueError, RuntimeError)):
        orch.declare_comm_domains([domain])
    assert resources.declared_comm_domains is None


@pytest.mark.parametrize(
    ("platform", "case", "expected"),
    [
        ("a5", "device", True),
        ("a5", "host", True),
        ("a5", "temporary", False),
        ("a5", "cleanup", False),
        ("a5", "workspace", False),
        ("a5", "released", False),
        ("a5", "missing-borrow", False),
        ("a2a3", "device", False),
    ],
)
def test_ordered_activation_requires_retained_resources_without_a_declaration(platform, case, expected):
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in range(2)]),
        platform=platform,
        runtime="tensormap_and_ringbuffer",
    )
    resources = _RunResources()
    resources.requires_ordered_cleanup = case == "cleanup"
    source = AddressSpace.HOST if case == "host" else AddressSpace.DEVICE
    retained = case != "temporary"
    domain = CommDomainHandle(
        name="owned",
        workers=(0, 1),
        allocation_id=0,
        retain_after_run=retained,
        _release_fn=lambda _h: None,
        memory_source=source,
    )
    domain._config = DomainConfig.capture(
        (0, 1), 64, (), retained, (), memory_source=source, workspace_engines=("sdma",) if case == "workspace" else ()
    )
    worker._live_domains[domain.name] = domain
    if case != "missing-borrow":
        worker._retain_native_domains(resources)
    resources.live_domains[domain.name] = domain
    if case == "released":
        domain._released = True
    sealed = {}

    class SealRecorder:
        def _seal_run_resources(self, run_id, domain_ids, complete, *, runtime_resources_retained):
            sealed.update(
                run_id=run_id,
                domain_ids=domain_ids,
                complete=complete,
                runtime_resources_retained=runtime_resources_retained,
            )

    worker._orch = SealRecorder()
    worker._seal_comm_resources(7, resources)

    assert sealed == {
        "run_id": 7,
        "domain_ids": [],
        "complete": False,
        "runtime_resources_retained": expected,
    }


@pytest.mark.parametrize(
    "case",
    [
        "device",
        "cleanup",
        "stale",
        "released",
        "workspace",
        "host",
        "nested",
        "dispatched",
        "unbound",
        "mixed",
        "borrowed",
        "foreign-owner",
        "outside-request",
        "tm",
    ],
)
@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_direct_mpi_ordered_activation_requires_one_retained_device_request(case, platform):
    runtime = "tensormap_and_ringbuffer" if case == "tm" else "host_build_graph"
    worker = Worker(WorkerSpec(3), platform=platform, runtime=runtime)
    topology = SimpleNamespace(controller_level=4 if case in {"nested", "dispatched"} else 3)
    worker._mpi_direct_session = SimpleNamespace(topology=topology)
    worker._mpi_direct_worker_ids = [0, 1]
    native = Mock()
    worker._orch = Orchestrator(native, worker)
    resources = _RunResources()
    resources.requires_ordered_cleanup = case == "cleanup"
    source = AddressSpace.HOST if case == "host" else AddressSpace.DEVICE
    owner = b"other-id" if case == "foreign-owner" else worker._owner_instance_id
    domain = CommDomainHandle(
        name="tp",
        workers=(0, 1),
        domain_id=71,
        generation=2,
        ref=CommDomainRef(owner, 71, 2),
        retain_after_run=True,
        _release_fn=None if case == "borrowed" else lambda _h: None,
        memory_source=source,
    )
    domain._config = DomainConfig.capture(
        (0, 1), 64, (), True, (), memory_source=source, workspace_engines=("rdma",) if case == "workspace" else ()
    )
    worker._live_global_domains[domain.name] = domain
    resources.live_global_domains[domain.name] = domain
    if case != "outside-request":
        resources.request_domains.add(domain)
    worker._retain_backing(resources, (worker._owner_instance_id, 71, 1 if case == "stale" else 2), domain)
    if case == "released":
        domain._released = True
    if case == "mixed":
        worker._retain_backing(resources, 3, CommDomainHandle(name="local", allocation_id=3, _release_fn=None))

    resources.parent_dispatch = case in {"dispatched", "unbound"}
    worker._seal_comm_resources(7, resources)

    eligible = case in {"device", "dispatched"}
    identity = (tuple(worker._owner_instance_id), 71, 2) if eligible else None
    native._seal_run_resources.assert_called_once_with(7, [], False, eligible, identity)


def test_parent_dispatch_scopes_only_the_childs_own_window():
    worker = Worker(WorkerSpec(3), platform="a2a3", runtime="host_build_graph")
    resources = _RunResources(parent_dispatch=True)
    worker._building_run_resources = resources
    domain = CommDomainHandle(
        name="peer",
        workers=(0, 1),
        domain_id=71,
        generation=2,
        ref=CommDomainRef(worker._owner_instance_id, 71, 2),
        retain_after_run=True,
        _release_fn=lambda _h: None,
    )
    domain._request_required = True
    with _callback_run(7, worker), pytest.raises(RuntimeError, match="requires domain.request"):
        worker._use_domain(domain)
    worker._live_global_domains[domain.name] = domain
    try:
        with _callback_run(7, worker):
            worker._use_domain(domain)
            assert resources.request_domains == {domain}
            assert domain._run_uses[id(resources)] is resources
        with pytest.raises(RuntimeError, match="requires domain.request"):
            worker._use_domain(domain)
    finally:
        worker._building_run_resources = None
        worker._live_global_domains.clear()
        domain._run_uses.clear()
