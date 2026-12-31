# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Base communicator generations are isolated across Worker lifetimes."""

import os
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import simpler.worker as worker_mod
from simpler.comm_generation import CommGeneration
from simpler.worker import Worker


@pytest.fixture(autouse=True)
def isolated_bootstrap_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(worker_mod, "_COMM_ROOTINFO_DIR", str(tmp_path))
    registry = str(tmp_path / f"simpler-comm-{os.getuid()}")
    monkeypatch.setattr(worker_mod, "CommGeneration", lambda: CommGeneration(registry))


def make_unstarted_worker(**config):
    worker = Worker(level=3, num_sub_workers=0, **config)
    worker._assign_shm_namespace()
    return worker


def test_recycled_worker_address_does_not_reuse_rootinfo(monkeypatch, tmp_path):
    monkeypatch.setattr(worker_mod, "id", lambda _worker: 0x1234, raising=False)
    first = make_unstarted_worker()
    try:
        first_path = first._comm_plan_rootinfo_path()
        assert first._comm_plan_rootinfo_path() == first_path
    finally:
        first.close()
    del first

    stale = tmp_path / Path(first_path).name
    stale.write_bytes(b"predecessor rootinfo")
    marker = tmp_path / f"barrier_{stale.name}_rootinfo_ready_111_0.ready"
    marker.write_text("1")
    second = make_unstarted_worker()
    try:
        second_path = second._comm_plan_rootinfo_path()
        assert second_path != first_path
        assert not (tmp_path / Path(second_path).name).exists()
        assert second._comm_plan_rootinfo_path() == second_path
        assert stale.read_bytes() == b"predecessor rootinfo"
        assert marker.read_text() == "1"
    finally:
        second.close()


@pytest.mark.parametrize("worker_platform", ["a2a3sim", "a5sim", "a2a3", "a5"])
def test_live_workers_have_independent_rootinfo_paths(monkeypatch, worker_platform):
    monkeypatch.setattr(worker_mod, "id", lambda _worker: 0x1234, raising=False)
    first = make_unstarted_worker(platform=worker_platform)
    second = make_unstarted_worker(platform=worker_platform)
    try:
        assert first._comm_plan_rootinfo_path() != second._comm_plan_rootinfo_path()
    finally:
        second.close()
        first.close()


def test_base_comm_dispatch_shares_one_path_and_reuses_communicator():
    worker = make_unstarted_worker(device_ids=[0, 1])
    requests = {}

    def initialize(chip_idx, request_name):
        request = SharedMemory(name=request_name)
        try:
            request_buf = request.buf
            assert request_buf is not None
            payload = bytes(request_buf)
            rank, nranks = worker_mod._COMM_INIT_HEADER.unpack_from(payload)
            path = payload[worker_mod._COMM_INIT_HEADER.size :].split(b"\0", 1)[0].decode()
            assert chip_idx not in requests
            requests[chip_idx] = (rank, nranks, path)
        finally:
            request.close()

    worker._worker = cast(Any, SimpleNamespace(control_comm_init=initialize))
    try:
        path = worker._comm_plan_rootinfo_path()
        worker._ensure_comm_base()
        worker._ensure_comm_base()
        assert worker._comm_base_ready
        assert requests == {0: (0, 2, path), 1: (1, 2, path)}
    finally:
        worker._worker = None
        worker.close()
