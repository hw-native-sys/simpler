# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two Direct MPI L2s enqueue a second peer read before either predecessor retires."""

import os
import struct
from pathlib import Path

import pytest
from simpler.task_interface import CommBufferSpec, DataType, SpmdTaskArgs, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup import SceneTestLevel, scene_level
from tests.st.a2a3.host_build_graph.worker_async_endpoint.test_worker_async_endpoint import _wait_for_gate
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import device_gate_environment
from tests.st.a2a3.host_build_graph.worker_async_fifo.test_worker_async_fifo import (
    TestWorkerAsyncIndependentDomainsHbg as _PeerScene,
)
from tests.st.worker.comm_domain import fabric

_COUNT = 16 * 1024
_NBYTES = _COUNT * 4
_RANKS = (0, 1)


def _payload(slot, rank):
    return struct.pack("<f", 1 + 2 * slot + rank) * _COUNT


@scene_level(SceneTestLevel.NODE)
@pytest.mark.platforms(["a2a3"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.device_count(2)
@pytest.mark.direct_mpi
@pytest.mark.precompile(prepare=_PeerScene._compile_l3_callables)
@pytest.mark.manual(["a2a3"])
@pytest.mark.coverage_skip(reason=fabric.A2_FABRIC_SKIP, platforms=["a2a3"])
@pytest.mark.parametrize("submission", ["single", "group", "spmd"])
def test_mpi_same_domain_peer_enqueue_and_result(
    st_platform, st_device_ids, require_mpi, tmp_path, monkeypatch, submission
):
    require_mpi(native=True, default_mpich=True)
    fabric.require_a3_fabric(st_device_ids[0])
    chip = _PeerScene().build_callable(st_platform)["peer_read"]
    (tmp_path / "sitecustomize.py").write_text(
        Path(__file__).with_name("mpi_peer_gate.py").read_text(encoding="utf-8") + f"\ninstall({str(tmp_path)!r})\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(tmp_path), os.environ.get("PYTHONPATH", ""))))
    with (
        device_gate_environment(),
        Worker(
            level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids, l2_transport="mpi"
        ) as worker,
    ):
        handle = worker.register(chip)
        worker.init()
        _exercise_peer_reads(worker, handle, tmp_path, submission)


def _exercise_peer_reads(worker, handle, directory, submission):
    domains = []
    outputs = {}

    def allocate(orch, *_):
        # Each slot has distinct storage. Sharing a domain does not entitle
        # callers to overwrite data another rank might still be reading.
        buffers = [CommBufferSpec(f"payload{s}", "float32", _COUNT, _NBYTES) for s in range(2)]
        buffers.extend(CommBufferSpec(f"gate{s}", "int64", 32, 256) for s in range(2))
        domains.append(
            orch.allocate_domain(
                name="peer", members=_RANKS, window_size=2 * (_NBYTES + 256), buffers=buffers, retain_after_run=True
            )
        )

    def initialize(orch, *_):
        for slot, rank in outputs:
            orch.copy_to_domain(domain, rank, _payload(slot, rank), buffer=f"payload{slot}")
            orch.copy_to_domain(domain, rank, bytes(256), buffer=f"gate{slot}")

    def graph(slot, *, warmup=False):
        def submit(orch, _args, cfg):
            # A group's logical order may change between slots. Each domain rank
            # still belongs to the same worker and keeps its own output and gate.
            ranks = list(reversed(_RANKS)) if slot and submission != "single" else list(_RANKS)
            buffers = [domain.member(rank).buffers for rank in ranks]
            payloads = [b[f"payload{slot}"].tensor((_COUNT,), DataType.FLOAT32) for b in buffers]
            results = [outputs[slot, rank].tensor((_COUNT,), DataType.FLOAT32) for rank in ranks]
            gates = [b[f"gate{slot}"].tensor((32,), DataType.INT64) for b in buffers]
            markers = [0 if warmup else 1 + 2 * slot + rank for rank in ranks]
            if submission == "spmd":
                template = SpmdTaskArgs()
                template.add_tensor(payloads)
                template.add_tensor(results, TensorArgType.OUTPUT_EXISTING)
                template.add_tensor(gates, TensorArgType.INOUT)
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
                args.add_domain_context(domain, rank)
                args.add_scalar(markers[index])
                if submission == "single":
                    orch.submit_next_level(handle, args, cfg, worker=rank)
                else:
                    members.append(args)
            if members:
                orch.submit_next_level_group(handle, members, cfg, workers=ranks)

        return submit

    def check_result(slot):
        for rank in _RANKS:
            assert not (directory / f"expired-{1 + 2 * slot + rank}").exists(), (slot, rank)
            with outputs[slot, rank].host_view() as view:
                assert view == _payload(slot, 1 - rank), (slot, rank)

    def await_both(event, slot):
        paths = [directory / f"{event}-{1 + 2 * slot + rank}" for rank in _RANKS]
        _wait_for_gate(lambda: all(path.exists() for path in paths), f"missing {event} for slot {slot}", timeout=6)

    worker.run(allocate)
    domain = domains[0]
    try:
        with domain.request():
            for slot in range(2):
                for rank in _RANKS:
                    outputs[slot, rank] = worker.create_buffer(_NBYTES)
            worker.run(initialize)
            # Import the four Host FDs before staging. Stale warm-up output must
            # never satisfy a result assertion when device execution is gated.
            for slot in range(2):
                worker.run(graph(slot, warmup=True))
                check_result(slot)
                for rank in _RANKS:
                    with outputs[slot, rank].host_view() as view:
                        view[:] = bytes(_NBYTES)

            try:
                first = worker.submit(graph(0))
                await_both("entered", 0)
                second = worker.submit(graph(1))
                await_both("launched", 1)
                assert not first.done and not second.done
                assert not any((directory / f"entered-{marker}").exists() for marker in (3, 4))
                (directory / "release-0").touch()
                await_both("entered", 1)
                first.result(timeout=6)
                check_result(0)
                assert not second.done
                domain.release()
                assert domain.released and not domain.freed
                (directory / "release-1").touch()
                second.result(timeout=30)
                check_result(1)
                assert domain.freed
            finally:
                for slot in range(2):
                    (directory / f"release-{slot}").touch()
    finally:
        domain.release()
        for output in outputs.values():
            worker.release_buffer(output)
    assert domain.freed
