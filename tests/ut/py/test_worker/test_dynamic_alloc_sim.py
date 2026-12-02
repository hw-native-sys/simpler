# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415
"""Dynamic simulator communication domains over real MPI L2 rank subsets."""

from __future__ import annotations

import sys

import pytest
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.task_interface import CommBufferSpec, TaskArgs
from simpler.worker import Worker

from simpler_setup.runtime_builder import RuntimeBuilder


@pytest.mark.parametrize(
    "scenario,chips",
    [
        ("allocate", 2),
        ("with", 2),
        ("reuse", 2),
        ("duplicate", 2),
        ("unwind", 2),
        ("disjoint", 4),
        ("overlap", 4),
    ],
)
def test_dynamic_domain(scenario, chips):
    try:
        RuntimeBuilder(platform="a2a3sim").get_binaries("tensormap_and_ringbuffer")
    except FileNotFoundError as exc:
        pytest.skip(f"a2a3sim binaries unavailable: {exc}")
    topology = MpiDirectTopology.local("a2a3sim", device_ids=list(range(chips)))
    reports = {}
    assert (
        run_supervisor(
            topology,
            "tests.ut.py.test_worker.test_dynamic_alloc_sim:_run_domain_case",
            controller_entry="app",
            app_args=(scenario,),
            cleanup_reports=reports,
        )
        == 0
    )
    assert set(reports) == set(range(chips + 1))
    assert all(report.cleanup == "succeeded" for report in reports.values())


def _run_domain_case():
    scenario = sys.argv[1]
    root = Worker.current()
    sentinel = RuntimeError("orchestration interrupted with a live domain")

    def execute(orch, _args, _config):
        def allocate(name, members):
            return orch.allocate_domain(
                name=name,
                workers=members,
                window_size=4096,
                buffers=[CommBufferSpec(name="scratch", dtype="float32", count=16, nbytes=64)],
            )

        def check_members(domain, members):
            assert domain.workers == tuple(members)
            for rank, child in enumerate(members):
                local = domain[child]
                assert (local.domain_rank, local.domain_size) == (rank, len(members))
                assert local.actual_window_size >= 4096
                assert local.buffers["scratch"].nbytes == 64
                assert local.local_window_base is None
                # Encode the symbolic context through the same scalar API used by a kernel.
                args = TaskArgs()
                args.add_scalar(local.device_ctx)
            assert len({domain[child].buffers["scratch"].identity for child in members}) == len(members)

        if scenario == "with":
            with allocate("pair", [0, 1]) as domain:
                check_members(domain, [0, 1])
                assert not domain.released
            assert domain.released
            return
        left_members = {"disjoint": [0, 2], "overlap": [0, 1, 2]}.get(scenario, [0, 1])
        left = allocate("left", left_members)
        check_members(left, left_members)
        if scenario == "unwind":
            raise sentinel
        try:
            if scenario == "duplicate":
                with pytest.raises(ValueError, match="already live"):
                    allocate("left", left_members)
            elif scenario == "reuse":
                previous = left.allocation_id
                left.release()
                with allocate("left", left_members) as second:
                    assert second.allocation_id != previous
                    check_members(second, left_members)
            elif scenario in ("disjoint", "overlap"):
                right_members = [1, 3] if scenario == "disjoint" else [1, 2, 3]
                with allocate("right", right_members) as right:
                    check_members(right, right_members)
                    assert left.allocation_id != right.allocation_id
                    for chip in set(left_members).intersection(right_members):
                        assert left[chip].device_ctx != right[chip].device_ctx
                        assert left[chip].buffers["scratch"].identity != right[chip].buffers["scratch"].identity
        finally:
            if not left.released:
                left.release()
        assert left.released

    if scenario == "unwind":
        with pytest.raises(RuntimeError) as exc:
            root.run(execute)
        assert exc.value is sentinel
    else:
        root.run(execute)
    assert not root.live_domains
