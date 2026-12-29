# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Two peer COUNTER qualification cases; direct observer probes cannot substitute for these runs."""

import os
from contextlib import ExitStack

import pytest
from simpler.task_interface import DataType

from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate
from tests.st.a5.host_build_graph.async_completion.helpers import error_log_cursor, failure_evidence

from .helpers import PeerCounterRunner, l3_case

pytestmark = [
    pytest.mark.manual,
    pytest.mark.platforms(["a5sim", "a5"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(2),
]


@l3_case
@pytest.mark.parametrize("diagnostics", [0, 2])
def test_peer_counter_epoch_boundaries(st_platform, st_device_ids, tmp_path, diagnostics):
    with PeerCounterRunner(st_platform, st_device_ids, tmp_path, diagnostics=diagnostics) as runner:
        for epoch, value_tag, reset in ((1, 101, True), (2, 102, False), (1, 103, True)):
            runner.run(epoch, value_tag, reset=reset)


@l3_case
@pytest.mark.parametrize("diagnostics", [0, 2])
def test_peer_counter_c_plus_one_progress(st_platform, st_device_ids, tmp_path, diagnostics):
    with PeerCounterRunner(st_platform, st_device_ids, tmp_path, pressure=True, diagnostics=diagnostics) as runner:
        runner.run(1, 201, reset=True)


@l3_case
def test_group_prepare_failure_with_peer_waiting(st_platform, st_device_ids, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("SIMPLER_SCHEDULER_TIMEOUT_MS", "3000")
    monkeypatch.setenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", "8000000")
    monkeypatch.setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", "10000")
    read_fd, write_fd = os.pipe()
    try:
        with ExitStack() as cleanup:
            runner = cleanup.enter_context(PeerCounterRunner(st_platform, st_device_ids, tmp_path, diagnostics=0))
            runner.run(1, 101, reset=True)
            worker = runner.worker
            registered = DeviceGate(worker, rank=0)
            completions = []
            domain = None

            def submit(orch, _args, config):
                nonlocal domain
                domain = orch.get_domain("resident_peer_counter")
                members = [
                    runner.args(domain, 0, 2, 102, registration=registered.device.tensor((16,), DataType.INT64)),
                    runner.args(domain, 1, 2, 102, release_fd=read_fd),
                ]
                orch.submit_next_level_group(runner.callable_handle, members, config, workers=[0, 1])

            capfd.readouterr()
            cursor = error_log_cursor()
            run = worker.submit(worker.register(submit, kind="orch"), completion_callback=completions.append)
            try:
                registered.wait_entered()
            finally:
                os.write(write_fd, b"1")
            with pytest.raises(RuntimeError, match="prepare_native_run failed") as failed:
                run.wait(timeout=25)
            assert len(completions) == 1 and completions[0] is not None
            evidence = failure_evidence(failed.value, capfd.readouterr(), cursor)
            assert "SCHEDULER_TIMEOUT" in evidence, evidence
            assert domain is not None
            chip_pids = tuple(worker._chip_pids)  # noqa: SLF001 -- attribute a failed exit to this Group
            assert len(set(chip_pids)) == 2
            try:
                # Consume the runner's exit once, even if close reports retained owners.
                cleanup.close()
            except RuntimeError as error:
                expected = f"domain {domain.name!r}: window reclamation is unconfirmed"
                # A child refusing to tear down live communication owners exits
                # nonzero. Check its own diagnostic before accepting that exit.
                if error.__cause__ is not None:
                    cause = str(error.__cause__)
                    assert cause in {f"child teardown: pid {pid} exited with code 1" for pid in chip_pids}
                    stderr = capfd.readouterr().err
                    assert "RuntimeError: communication cleanup is unconfirmed; keeping communication owners" in stderr
                    expected += f"; {cause}"
                assert str(error) == expected
                assert domain.released and not domain.freed
            else:
                assert domain.freed
            assert worker.teardown_reports().keys() == set(chip_pids)
    finally:
        os.close(write_fd)
        os.close(read_fd)
