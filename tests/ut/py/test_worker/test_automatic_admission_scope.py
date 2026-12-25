#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Admission bounds for L3 workers and their chip endpoints."""

import time
from multiprocessing.shared_memory import SharedMemory

import pytest
from simpler import WorkerSpec
from simpler.worker import (
    _AUTOMATIC_IDENTITY_DIRECTORY_SETS,
    _BOOTSTRAP_SETS,
    _CHIP_STARTUP_FMT,
    _OFF_PIPELINE_LEASE,
    MAILBOX_REQUEST_FRAMES,
    MAILBOX_RUN_ENTRY_STRIDE,
    Worker,
    mailbox_size,
)

from ._harness import fake_chip_l3


def _default_worker(**overrides):
    spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    return Worker(
        spec,
        platform=overrides.pop("platform", "a2a3"),
        runtime=overrides.pop("runtime", "host_build_graph"),
        transport=overrides.pop("transport", "mailbox"),
        **overrides,
    )


def test_the_directory_is_a_64_kib_entry_table_not_a_device_budget():
    # Derived from the entry stride rather than written down, so it moves with the wire struct
    # instead of silently disagreeing with it. The table is the cost: ~384 B per identity.
    expected = (64 * 1024) // MAILBOX_RUN_ENTRY_STRIDE - MAILBOX_REQUEST_FRAMES
    assert _AUTOMATIC_IDENTITY_DIRECTORY_SETS == expected
    assert _AUTOMATIC_IDENTITY_DIRECTORY_SETS > _BOOTSTRAP_SETS
    # The whole directory's table stays inside the budget it was derived from.
    table_bytes = MAILBOX_RUN_ENTRY_STRIDE * (_AUTOMATIC_IDENTITY_DIRECTORY_SETS + MAILBOX_REQUEST_FRAMES)
    assert table_bytes <= 64 * 1024


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_a_local_l3_worker_sizes_itself(platform, runtime):
    worker = _default_worker(platform=platform, runtime=runtime)
    assert worker._automatic_admission_requested is True
    assert worker._chip_directory_size() == _AUTOMATIC_IDENTITY_DIRECTORY_SETS


@pytest.mark.parametrize("platform", ["a2a3", "a5", "a2a3sim", "a5sim"])
@pytest.mark.parametrize("runtime", ["host_build_graph", "tensormap_and_ringbuffer"])
def test_mpi_l3_identity_bound_is_independent_of_mailbox_size(platform, runtime):
    with _default_worker(platform=platform, runtime=runtime, transport="mpi") as worker:
        expected = _AUTOMATIC_IDENTITY_DIRECTORY_SETS if platform in ("a2a3", "a5") else _BOOTSTRAP_SETS
        assert worker.run_identity_capacity == expected
        assert worker._chip_directory_size() == _BOOTSTRAP_SETS


def test_mpi_cpu_only_worker_keeps_bootstrap_bound():
    tree = WorkerSpec(3, children=[WorkerSpec(kind="sub")])
    with Worker(tree, platform="a5", transport="mpi") as worker:
        assert worker.run_identity_capacity == _BOOTSTRAP_SETS


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim", "wsesim"])
def test_a_simulated_platform_is_excluded_here_and_not_inside_the_endpoint(platform):
    """The exclusion has to be the parent's, because the parent decides first.

    This answer sizes the mailbox entry table and seeds the FIFO bound before any child reports
    anything, so leaving it to the endpoint grants a simulated backend the whole directory — and
    an endpoint with no ledger to prove a set with then reports that grant straight back as what
    it can hold. Every simulated route therefore keeps the depth it had.
    """
    worker = _default_worker(platform=platform)
    assert worker._automatic_admission_requested is False
    assert worker._chip_directory_size() == _BOOTSTRAP_SETS


def test_a_nested_worker_does_not_own_the_admission_it_would_report_to():
    child_spec = WorkerSpec(3, children=[WorkerSpec(2, device_id=1)])
    parent = Worker(WorkerSpec(4, children=[child_spec]), platform="a2a3", runtime="host_build_graph")
    child = parent._next_level_workers[0]
    assert child._automatic_admission_requested is False
    assert child._chip_directory_size() == _BOOTSTRAP_SETS


def test_a_worker_another_startup_initializes_does_not_size_itself():
    # What a Direct MPI session's inner Worker looks like: no parent object, only the record
    # that someone else's startup is driving it.
    worker = _default_worker()
    assert worker._automatic_admission_requested is True
    worker._is_startup_root = False
    assert worker._automatic_admission_requested is False
    assert worker._chip_directory_size() == _BOOTSTRAP_SETS


def test_a_parent_holding_a_remote_endpoint_does_not_size_itself():
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    parent = Worker(WorkerSpec(4, children=[stage]), platform="a2a3", transport="mpi")
    assert parent._automatic_admission_requested is False


@pytest.mark.parametrize("level", [2, 4])
def test_only_level_three_has_chip_endpoints_of_its_own_to_measure(level):
    worker = Worker(WorkerSpec(level, device_id=0 if level == 2 else None), platform="a2a3", runtime="host_build_graph")
    assert worker._automatic_admission_requested is False


def test_the_directory_sized_mailbox_is_a_table_not_more_frames():
    # The whole point of the two numbers being allowed to differ: going from the old default to
    # the directory adds entry-table bytes only, and stays within one frame's worth of them.
    small = mailbox_size(_BOOTSTRAP_SETS)
    directory = mailbox_size(_AUTOMATIC_IDENTITY_DIRECTORY_SETS)
    added = directory - small
    assert added == MAILBOX_RUN_ENTRY_STRIDE * (_AUTOMATIC_IDENTITY_DIRECTORY_SETS - _BOOTSTRAP_SETS)
    assert added <= 64 * 1024


def test_external_startup_uses_the_native_grant(monkeypatch):
    with fake_chip_l3(monkeypatch, init=False) as worker:
        assert worker._is_startup_root
        worker.init(_startup_deadline=time.monotonic() + 20.0)
        assert not worker._is_startup_root
        assert worker._chip_directory_size() == _BOOTSTRAP_SETS


@pytest.mark.parametrize("level", [2, 3, 4])
@pytest.mark.parametrize("key", ["pipeline_depth", "pending_run_depth", "launch_depth"])
@pytest.mark.parametrize("value", [0, 1, 4, None, False])
def test_removed_controls_are_rejected_before_startup(level, key, value):
    with pytest.raises(TypeError, match=rf"Worker.{key} was removed.*resource-based admission"):
        Worker(WorkerSpec(level, device_id=0 if level == 2 else None), **{key: value})


@pytest.mark.parametrize("grant", [0, _AUTOMATIC_IDENTITY_DIRECTORY_SETS + 1])
def test_child_grants_must_fit_the_shared_directory(grant):
    worker = _default_worker()
    worker._mailbox_granted_sets = worker._chip_directory_size()
    mailbox = SharedMemory(create=True, size=mailbox_size(worker._mailbox_granted_sets))
    try:
        assert mailbox.buf is not None
        _CHIP_STARTUP_FMT.pack_into(mailbox.buf, _OFF_PIPELINE_LEASE, grant, 0)
        worker._chip_shms = [mailbox]
        with pytest.raises(RuntimeError, match=f"invalid run-slot grant {grant}"):
            worker._read_chip_startup_grants()
    finally:
        mailbox.close()
        mailbox.unlink()
