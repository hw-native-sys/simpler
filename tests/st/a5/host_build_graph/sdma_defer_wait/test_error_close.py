# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check unconfirmed window reclamation after an accepted SDMA request fails registration."""

import logging
import sys
from pathlib import Path

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    CallConfig,
    CommBufferSpec,
    DataType,
    TaskArgs,
    TensorArgType,
    _bind_host_log_session_directory,
)
from simpler.worker import Worker

from simpler_setup.scene_test import _pto_isa_compile_cache_token, compile_chip_callable_spec, scene_level
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment
from tests.st.a5.host_build_graph.async_completion.helpers import (
    close_after_failure,
    error_log_cursor,
    failure_evidence,
    read_host_tensor,
    stage_host_tensor,
)

HERE = Path(__file__).resolve().parent
GATE_INCLUDE = HERE.parents[2] / "a2a3/host_build_graph/worker_async_fifo/kernels"
ELEMENTS = 1024 * 1024
DOMAIN = "sdma_error_retention"


def compile_error_case(platform):
    signature = [D.IN, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR, D.SCALAR]
    spec = {
        "orchestration": {
            "source": str(HERE / "kernels/orchestration/error_after_post.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": signature,
        },
        "incores": [
            {
                "func_id": 0,
                "source": str(HERE / "kernels/aiv/error_after_post.cpp"),
                "core_type": "aiv",
                "signature": signature,
                "extra_include_dirs": [str(GATE_INCLUDE)],
            }
        ],
    }
    return compile_chip_callable_spec(
        spec, platform, "host_build_graph", (str(HERE), "error_after_post", platform, _pto_isa_compile_cache_token())
    )


@pytest.fixture(autouse=True)
def _gate_failure_budgets():
    with device_gate_environment():
        yield


def _wait_for_gate(gate, stage):
    try:
        gate.wait_entered()
    except AssertionError as error:
        raise AssertionError(f"SDMA handshake timeout at rank {gate.rank} ({stage}): {error}") from error


def _release_overflow(pending, ready, last_start):
    # The last rank cannot post its TGET until every peer has registered one.
    _wait_for_gate(last_start, "before TGET")
    for gate in ready[:-1]:
        _wait_for_gate(gate, "TGET registration")
    assert [gate.entry_count() for gate in ready] == [1] * (len(ready) - 1) + [0]
    assert not pending.done
    last_start.release()
    _wait_for_gate(ready[-1], "TGET registration")
    assert [gate.entry_count() for gate in ready] == [1] * len(ready)
    for gate in ready:
        gate.release()


@pytest.mark.manual
@pytest.mark.platforms(["a5"])
@pytest.mark.runtime("host_build_graph")
@pytest.mark.sdma
@pytest.mark.parametrize(
    "ranks",
    [pytest.param(2, marks=pytest.mark.device_count(2)), pytest.param(4, marks=pytest.mark.device_count(4))],
)
@scene_level(3)
def test_sdma_error_keeps_domain_unreclaimed(st_platform, st_device_ids, ranks, tmp_path, capfd, caplog, monkeypatch):
    assert len(st_device_ids) >= ranks
    device_logs = tmp_path / "ascend"
    device_logs.mkdir()
    monkeypatch.setenv("ASCEND_PROCESS_LOG_PATH", str(device_logs))
    monkeypatch.setenv("ASCEND_GLOBAL_LOG_LEVEL", "3")
    caplog.set_level(logging.ERROR, logger="simpler")
    host_dir = Path(_bind_host_log_session_directory())
    worker = Worker(
        level=3, platform=st_platform, runtime="host_build_graph", device_ids=st_device_ids[:ranks], num_sub_workers=0
    )
    handle = worker.register(compile_error_case(st_platform))
    closed = False
    try:
        worker.init()
        source = torch.arange(ELEMENTS, dtype=torch.float32) % 251
        sources = [worker.create_buffer(source.nbytes) for _ in range(ranks)]
        for rank, staging in enumerate(sources):
            stage_host_tensor(staging, source + rank * 1000)
        poison = worker.create_buffer(source.nbytes)
        stage_host_tensor(poison, torch.full_like(source, -1))
        readback = worker.create_buffer(source.nbytes)
        domains = []

        def submit(ready=(), last_start=None):
            def orchestrate(orch, _args, config):
                domain = orch.get_or_allocate_domain(
                    name=DOMAIN,
                    members=list(range(ranks)),
                    window_size=source.nbytes * 2,
                    buffers=[
                        CommBufferSpec(name=name, dtype="float32", count=ELEMENTS, nbytes=source.nbytes)
                        for name in ("source", "destination")
                    ],
                    retain_after_run=True,
                    workspace_engines=("sdma",),
                )
                domains.append(domain)
                for rank in range(ranks):
                    orch.copy_to(domain[rank].buffers["source"], sources[rank])
                    orch.copy_to(domain[rank].buffers["destination"], poison)
                for rank in range(ranks):
                    args = TaskArgs()
                    args.add_tensor(
                        domain[rank].buffers["source"].tensor((ELEMENTS,), DataType.FLOAT32), TensorArgType.INPUT
                    )
                    args.add_tensor(
                        domain[rank].buffers["destination"].tensor((ELEMENTS,), DataType.FLOAT32), TensorArgType.INOUT
                    )
                    args.add_scalar(domain.device_context(rank, workspace_engines=("sdma",)))
                    args.add_scalar(ELEMENTS)
                    args.add_scalar(ready[rank].address if ready else 0)
                    args.add_scalar(last_start.address if last_start is not None and rank == ranks - 1 else 0)
                    orch.submit_next_level(handle, args, config, worker=rank)

            chip_config = CallConfig()
            chip_config.outer_calendar_hash = 0
            return worker.submit(worker.register(orchestrate, kind="orch"), config=chip_config)

        submit().wait(timeout=30)
        domain = domains[0]
        for rank in range(ranks):
            worker.copy_from(readback, domain[rank].buffers["destination"])
            torch.testing.assert_close(
                read_host_tensor(readback, source), source + ((rank + 1) % ranks) * 1000, rtol=0, atol=0
            )
        ready = [DeviceGate(worker, rank) for rank in range(ranks)]
        last_start = DeviceGate(worker, ranks - 1)
        capfd.readouterr()
        chip_pids = tuple(worker._chip_pids)  # noqa: SLF001
        assert len(chip_pids) == len(set(chip_pids)) == ranks
        cursor = error_log_cursor()
        pending = submit(ready, last_start)
        _release_overflow(pending, ready, last_start)
        with pytest.raises(RuntimeError) as error:
            pending.wait(timeout=45)
        evidence = failure_evidence(error.value, capfd.readouterr(), cursor)
        (tmp_path / "sdma_error.log").write_text(evidence)
        with pytest.raises(RuntimeError) as failure:
            worker.close()
        assert str(failure.value) == f"domain {domain.name!r}: window reclamation is unconfirmed"
        assert set(chip_pids) <= worker.teardown_reports().keys()
        closed = True
        assert domain.released and not domain.freed
        # close() reaps the chip processes before reporting the domain error.
        # Each child flushes its own Host log on exit.
        for rank, pid in enumerate(chip_pids):
            device = st_device_ids[rank]
            log = host_dir / f"host.{pid}.log"
            assert log.is_file(), f"missing Host log for rank {rank}, device {device}: {log}"
            with log.open("rb") as stream:
                stream.seek(cursor.get(log, 0))
                native = stream.read().decode(errors="replace")
            (tmp_path / f"device-{device}-host.log").write_text(native)
            # Stream abort reports the terminal error before the normal copy-back path.
            assert any(
                "runtime error -102 (ASYNC_WAIT_OVERFLOW)" in line
                or ("Observed runtime status: -102 " in line and "error=ASYNC_WAIT_OVERFLOW" in line)
                for line in native.splitlines()
            ), f"missing ASYNC_WAIT_OVERFLOW (-102) for rank {rank}, device {device}, pid {pid}\n{native}"
        with pytest.raises(RuntimeError, match=r"requires an initialized \(READY\) worker"):
            worker.create_buffer(4)
        (tmp_path / "retention.txt").write_text(f"{ranks} ranks: window reclamation unconfirmed\n")
    finally:
        if not closed:
            if sys.exc_info()[0] is None:
                worker.close()
            else:
                close_after_failure(worker)
