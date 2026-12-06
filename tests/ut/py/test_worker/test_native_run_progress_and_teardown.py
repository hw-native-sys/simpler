# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Local mailbox progress and failed-run resource ownership."""

import contextlib
import logging
import multiprocessing
import threading
import time
from enum import IntEnum

import pytest
from _task_interface import _ChipRun  # pyright: ignore[reportMissingImports]
from simpler.task_interface import (
    ArgDirection,
    ChipCallable,
    DataType,
    ExecutionContextRefused,
    TaskArgs,
    TensorArgType,
)
from simpler.worker import RunHandle, Worker

from tests.ut.py import test_chip_worker as chip_worker_fixtures
from tests.ut.py.test_chip_worker import (
    _committed_memory_query,
    _delivery_waiter,
    _MailboxProbe,
    _progress_control,
    _submit_progress_call,
)

kernel_symbol_runtime = chip_worker_fixtures.kernel_symbol_runtime
l3_progress_owner = chip_worker_fixtures.l3_progress_owner


class _ProgressSlot(IntEnum):
    URMA_DRAIN_PROBES = 47
    VERDICT_GATE_ENABLED = 48
    VERDICT_GATE_ENTERED = 49
    VERDICT_GATE_RELEASE = 50
    VERDICT_GATE_RC = 51
    FINALIZE_ORDINAL2_GATE = 52
    FINALIZE_ORDINAL2_ENTERED = 53
    FINALIZE_ORDINAL2_RELEASE = 54
    PROVE_LAST_USE_ON_ERROR_FINALIZE = 56
    FINALIZE_ORDINAL1_GATE_ON_CALL = 57
    FINALIZE_ORDINAL1_ENTERED = 58
    FINALIZE_ORDINAL1_RELEASE = 59
    ORDINAL1_FINALIZE_CALLS = 62
    PROVEN_BORROW_RELEASES = 64
    HOST_DDR_MAPS = 65
    HOST_DDR_UNMAPS = 66
    DOMAIN_ALLOC_CALLS = 67
    DOMAIN_RELEASE_CALLS = 68
    CCU_STOP_CALLS = 69
    PEER_CANCEL_OBSERVED = 70
    GENERIC_POLL_ONCE_ORDINAL1 = 71
    WAIT_INCOMPLETE_ONCE_ORDINAL1 = 72
    VERDICT_POLL_ERROR_ORDINAL1 = 73
    VERDICT_PROBE_CALLS = 74
    CCU_FINISH_RC = 75
    CCU_RECLAIM_RC = 76
    VERDICT_POLL_ERROR_ALLOW = 77
    COMMITTED_DEVICE_MEMORY = 78
    VERDICT_GATE_SETTLED = 79
    VERDICT_GATE_RETURNS = 80
    STREAM_SYNC_TIMEOUT_MS = 81
    STREAM_SYNC_BUDGET_MS = 82
    DIAGNOSTIC_RC = 83
    DIAGNOSTIC_READS = 84
    DIAGNOSTIC_RELEASE = 85
    ORDINAL1_FINALIZE_RETURNS = 86
    OBSERVED_DIAGNOSTIC_RC = 87
    FAILED_CQE_OBSERVATIONS = 88
    CONTEXT_REFUSAL_RANK_0 = 89
    CONTEXT_REFUSAL_RANK_1 = 90
    ALLOW_CONTEXT_REFUSAL_BORROW = 91
    DOMAIN_RELEASE_RANK_0 = 92
    DOMAIN_RELEASE_RANK_1 = 93


class TestNativeRunProgressAndTeardown:
    def test_l3_urma_drain_pending_does_not_block_other_run_requests(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_delay_get(0)
        control.test_progress_set(39, -1010)
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)

        with pytest.raises(TimeoutError):
            first.wait(timeout=0.1)
        assert control.test_progress_wait(_ProgressSlot.URMA_DRAIN_PROBES, 3, 5000)
        assert control.test_progress_get(2) == 0
        assert not first.done

        second = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 2, 2000)

        control.test_progress_set(39, 0)
        control.test_progress_set(16, 1)
        control.test_progress_set(9, 1)
        control.test_progress_set(10, 1)
        first.wait(timeout=5)
        second.wait(timeout=5)
        assert control.test_progress_get(21) == 1001
        assert control.test_progress_get(22) == 1002
        assert control.test_progress_get(4) == 2

    @pytest.mark.parametrize("before_wait", [False, True], ids=["requested-observation", "ordinary-poll"])
    def test_l3_observation_failure_acks_mailbox_frames_while_drain_blocks(self, l3_progress_owner, before_wait):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        probe = _MailboxProbe(worker, pipeline_depth=2)

        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)

        results = []

        waiter = None
        second = None
        try:
            if before_wait:
                control.test_progress_set(9, -1)
            else:
                waiter = _delivery_waiter(first, results, daemon=True)
                waiter.start()
                assert control.test_progress_wait(38, 1, 5000)
                control.test_progress_set(39, 507018)
            assert control.test_progress_wait(2, 1, 5000)
            if before_wait:
                assert control.test_progress_get(38) == 0
                assert not first.done
                assert control.test_progress_get(4) == 0, "finalizer must still be held in simpler_wait_run"

                gens_before = probe.entry_generations()
                assert gens_before[0] >= 1 and gens_before[0] % 2 == 1
                assert max(gens_before[1:]) == 0

                second = _submit_progress_call(worker, handle)
                probe.wait_until(
                    lambda: any(gen >= 5 and gen % 2 == 0 for gen in probe.entry_generations()[1:])
                    and probe.all_frames_idle(),
                    fail_msg=lambda: (
                        f"second mailbox request was not acknowledged while drain blocked: "
                        f"gens={probe.entry_generations()}, frame_states={probe.frame_states()}"
                    ),
                )

                assert probe.entry_generations()[0] == gens_before[0]
                assert control.test_progress_get(4) == 0
                assert control.test_progress_get(0) == 1
                assert not first.done
            else:
                # A confirmed non-generic observation error reaches the parent before drain finishes.
                assert waiter is not None
                waiter.join(5.0)
                assert not waiter.is_alive()
                assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
                assert control.test_progress_get(4) == 0, "finalizer must still be held in simpler_wait_run"
                assert control.test_progress_get(45) == 0, "native carrier must stay live while drain blocks"

                second = _submit_progress_call(worker, handle)
                probe.wait_until(
                    lambda: any(gen >= 5 and gen % 2 == 0 for gen in probe.entry_generations())
                    and probe.all_frames_idle(),
                    fail_msg=lambda: (
                        f"second mailbox request was not acknowledged while drain blocked: "
                        f"gens={probe.entry_generations()}, frame_states={probe.frame_states()}"
                    ),
                )
                assert control.test_progress_get(4) == 0
                assert control.test_progress_get(45) == 0

            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if not before_wait:
                assert control.test_progress_wait(45, 1, 5000)
            if before_wait:
                with pytest.raises(RuntimeError, match="507018") as first_err:
                    first.wait(timeout=5.0)
                assert "-1000" not in str(first_err.value)
            with pytest.raises(RuntimeError, match=r"507018|-1000" if before_wait else "507018"):
                second.wait(timeout=5.0)
            assert control.test_progress_get(4) == 1
        finally:
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if waiter is not None:
                waiter.join(5.0)
                assert not waiter.is_alive()

    @pytest.mark.parametrize(
        ("prove_last_use", "after_end"),
        [(False, False), (True, False), (True, True)],
        ids=["unproven-finalize", "proven-finalize", "after-ended-proven"],
    )
    @pytest.mark.parametrize("l3_progress_owner", ["operand"], indirect=True)
    def test_l3_confirmed_error_reaches_parent_before_blocked_finalize_and_releases_once(
        self, l3_progress_owner, prove_last_use, after_end
    ):
        worker, control, handle = l3_progress_owner
        operand = worker.device_memory(worker_id=0).malloc(4)
        args = TaskArgs()
        args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)

        if prove_last_use:
            control.test_progress_set(
                _ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1
            )  # PROVE_LAST_USE_ON_ERROR_FINALIZE = 1
        control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL = 1
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        control.test_progress_set(16, 1)

        first = worker.submit(lambda orch, _args, cfg: orch.submit_next_level(handle, args, cfg, worker=0))
        assert control.test_progress_wait(1, 1, 5000)
        assert control.test_progress_get(36) == 1

        results: list[str | BaseException | None] = []

        waiter = _delivery_waiter(first, results, daemon=True)
        try:
            if after_end:
                control.test_progress_set(9, 1)  # physical END -> stream error observed in _observe_ended_error
                waiter.start()
            else:
                waiter.start()
                assert control.test_progress_wait(38, 1, 5000)
                control.test_progress_set(39, 507018)

            assert control.test_progress_wait(
                _ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000
            )  # FINALIZE_ORDINAL1_ENTERED
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
            assert control.test_progress_get(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE) == 0
            assert control.test_progress_get(4) == 0
            assert control.test_progress_get(45) == 0
            assert control.test_progress_get(43) == 0
            assert control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == (1 if after_end else 0)

            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            assert control.test_progress_wait(45, 1, 5000)
            assert control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_CALLS) == 1
            assert control.test_progress_get(4) == 1
            assert control.test_progress_get(45) == 1
            if prove_last_use:
                assert control.test_progress_wait(_ProgressSlot.PROVEN_BORROW_RELEASES, 1, 5000)
                assert control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 1
                assert control.test_progress_get(43) == 0
                assert control.test_progress_get(35) == 0
            else:
                assert control.test_progress_wait(43, 1, 5000)
                assert control.test_progress_get(43) == 1
                assert control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 0
                assert control.test_progress_get(35) == 1
        finally:
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            waiter.join(5.0)
            assert not waiter.is_alive()

    @pytest.mark.parametrize("members", [[0], [0, 1]], ids=["one-rank", "two-ranks"])
    def test_l3_confirmed_error_defers_domain_and_host_map_until_finalize_settles(
        self, monkeypatch, kernel_symbol_runtime, members
    ):
        from simpler.task_interface import CommDomainHandle, TensorTransfer  # noqa: PLC0415

        monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
        control = _progress_control(monkeypatch, kernel_symbol_runtime, comm_lifecycle=True, host_map=True)

        worker = Worker(
            level=3,
            device_ids=members,
            num_sub_workers=0,
            platform="a5",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=2,
            launch_depth=2,
        )
        target = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.IN], func_name="domain_map_fail", binary=b"\0", children=[]
        )
        handle = worker.register(target)
        worker.init()
        host_buf = worker.create_buffer(64)
        operand = worker.device_memory(worker_id=0).malloc(4)
        saved_domains: list[CommDomainHandle] = []
        closed_worker = False
        try:
            control.test_progress_set(
                _ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1
            )  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL
            control.test_progress_set(18, 507018)
            control.test_progress_set(32, 507018)
            control.test_progress_set(16, 1)

            def build_graph(orch, _args, cfg):
                dom = orch.allocate_domain(
                    name="run_dom",
                    members=members,
                    window_size=64,
                    retain_after_run=False,
                )
                saved_domains.append(dom)
                t_args = TaskArgs()
                t_args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
                t_args.add_tensor(
                    host_buf.tensor((4,), DataType.INT32),
                    TensorArgType.INPUT,
                    transfer=TensorTransfer.MAP,
                )
                orch.submit_next_level(handle, t_args, cfg, worker=0)

            first = worker.submit(build_graph)
            assert control.test_progress_wait(1, 1, 5000)
            assert control.test_progress_get(_ProgressSlot.DOMAIN_ALLOC_CALLS) == len(members)  # DOMAIN_ALLOC_CALLS
            assert control.test_progress_get(_ProgressSlot.HOST_DDR_MAPS) == 1  # HOST_DDR_MAPS on rank 0

            results: list[str | BaseException | None] = []

            waiter = _delivery_waiter(first, results, daemon=True)
            waiter.start()
            assert control.test_progress_wait(38, 1, 5000)
            control.test_progress_set(39, 507018)

            assert control.test_progress_wait(
                _ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000
            )  # FINALIZE_ORDINAL1_ENTERED
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
            assert control.test_progress_get(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE) == 0
            assert (
                control.test_progress_get(_ProgressSlot.DOMAIN_RELEASE_CALLS) == 0
            )  # DOMAIN_RELEASE_CALLS == 0 while latched
            assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 0  # HOST_DDR_UNMAPS == 0 while latched
            assert (
                control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 0
            )  # PROVEN_BORROW_RELEASES == 0 while latched
            assert worker._cleanup_journal.has_kind("domain-retirement")

            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            assert control.test_progress_wait(_ProgressSlot.PROVEN_BORROW_RELEASES, 1, 5000)
            with pytest.raises(RuntimeError, match="window reclamation is unconfirmed"):
                worker.close()
            closed_worker = True
            assert not saved_domains[0].freed
            assert (
                control.test_progress_get(_ProgressSlot.DOMAIN_RELEASE_CALLS) == 0
            )  # non-CCU poisoned lane refuses collective release
            assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 1  # one Host unmap
            assert control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 1  # one proven borrow release
            assert control.test_progress_get(43) == 0
        finally:
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if not closed_worker:
                with contextlib.suppress(RuntimeError):
                    worker.close()

    @pytest.mark.parametrize(
        "mode",
        ["progress-error", "finish-error", "reclaim-failure"],
        ids=["progress-error", "finish-error", "reclaim-failure"],
    )
    def test_l3_ccu_started_error_fences_until_peer_stop_and_releases_once(
        self, monkeypatch, kernel_symbol_runtime, mode
    ):
        from simpler import worker as worker_module  # noqa: PLC0415
        from simpler.task_interface import CommDomainHandle, TensorTransfer  # noqa: PLC0415

        monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
        monkeypatch.setattr("simpler.ccu.runtime_build_identity", lambda: (b"\0" * 32, b"\0" * 32))
        control = _progress_control(monkeypatch, kernel_symbol_runtime, comm_lifecycle=True, host_map=True)

        worker = Worker(
            level=3,
            device_ids=[0, 1],
            num_sub_workers=0,
            platform="a5",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=2,
            launch_depth=2,
        )
        target = ChipCallable.build(
            signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.SCALAR],
            func_name="ccu_domain_fail",
            binary=b"\0",
            children=[],
            ccu_modules=[b"ccu_mod"],
        )
        handle = worker.register(target)
        worker.init()
        operand, host_buf = worker.device_memory(worker_id=0).malloc(4), worker.create_buffer(64)
        saved_domains: list[CommDomainHandle] = []
        closed_worker = False
        try:
            control.test_progress_set(
                _ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1
            )  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(
                _ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 0 if mode == "reclaim-failure" else 1
            )  # FINALIZE_ORDINAL1_GATE_ON_CALL
            if mode == "finish-error":
                control.test_progress_set(_ProgressSlot.CCU_FINISH_RC, -1005)  # CCU_FINISH_RC
            else:
                control.test_progress_set(18, 507018)
                control.test_progress_set(32, 507018)
            control.test_progress_set(
                _ProgressSlot.CCU_RECLAIM_RC, -1005 if mode == "reclaim-failure" else 0
            )  # CCU_RECLAIM_RC
            control.test_progress_set(16, 1)

            def build_ccu_graph(orch, _args, cfg):
                dom = orch.allocate_domain(
                    name="ccu_dom",
                    members=[0, 1],
                    window_size=64,
                    workspace_engines=("ccu",),
                    retain_after_run=False,
                )
                saved_domains.append(dom)
                reg0 = dom.get_or_register_ccu(handle, ccu_id=0, worker=0)
                t_args = TaskArgs()
                t_args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
                t_args.add_tensor(
                    host_buf.tensor((16,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.MAP
                )
                t_args.add_scalar(dom.device_context(0))
                orch.submit_next_level(handle, t_args, cfg, worker=0, ccu_bindings=(reg0,))

            first = worker.submit(build_ccu_graph)
            assert control.test_progress_wait(1, 1, 5000)

            results: list[str | BaseException | None] = []

            waiter = _delivery_waiter(first, results, daemon=True)
            waiter.start()
            if mode == "finish-error":
                control.test_progress_set(9, 1)  # physical END -> finish_ccu_run fails with -1005
            else:
                assert control.test_progress_wait(38, 1, 5000)
                control.test_progress_set(39, 507018)

            def await_deferred_state(expected: int) -> None:
                addr = worker_module._buffer_field_addr(
                    worker._chip_shms[0].buf, worker_module._OFF_DEFERRED_CLOSE_ACTIVE
                )
                dl = time.monotonic() + 5.0
                while worker_module._mailbox_load_i32(addr) != expected:
                    assert time.monotonic() < dl
                    threading.Event().wait(0.002)

            if mode == "reclaim-failure":
                waiter.join(5.0)
                assert not waiter.is_alive()
                assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
                assert control.test_progress_wait(_ProgressSlot.CCU_STOP_CALLS, 1, 5000)  # CCU_STOP_CALLS
                await_deferred_state(worker_module._DEFERRED_CLOSE_FAILED)
                with pytest.raises(RuntimeError):
                    worker.close()
                closed_worker = True
                assert not saved_domains[0].freed
                assert (
                    control.test_progress_get(_ProgressSlot.DOMAIN_RELEASE_CALLS) == 0
                )  # healthy peer rank never entered collective release
                return

            assert control.test_progress_wait(
                _ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000
            )  # FINALIZE_ORDINAL1_ENTERED after peer-stop grant
            waiter.join(5.0)
            assert not waiter.is_alive()
            expected_err = "-1005" if mode == "finish-error" else "507018"
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and expected_err in str(results[0])
            assert (
                control.test_progress_get(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE) == 0
                and control.test_progress_get(_ProgressSlot.CCU_STOP_CALLS) == 1
            )
            assert control.test_progress_get(_ProgressSlot.DOMAIN_RELEASE_CALLS) == 0 and control.test_progress_get(
                _ProgressSlot.PROVEN_BORROW_RELEASES
            ) == (1 if mode == "finish-error" else 0)
            assert worker._cleanup_journal.has_kind("domain-deferred")

            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            assert control.test_progress_wait(45, 1, 5000)
            await_deferred_state(0)
            # After proven CCU reclamation completes, explicit Host buffer close succeeds.
            host_buf.close()
            assert host_buf.closed
            worker.close()
            closed_worker = True
            assert saved_domains[0].freed
            assert worker._cleanup_journal.empty
            assert (
                control.test_progress_get(_ProgressSlot.DOMAIN_RELEASE_CALLS) == 2
                and control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 1
            )
            assert control.test_progress_get(43) == 0
        finally:
            for slot in (59, 16, 3):
                control.test_progress_set(slot, 1)
            if not closed_worker:
                try:
                    worker.close()
                except Exception:  # noqa: BLE001
                    pass
            elif not host_buf.closed:
                try:
                    host_buf.close()
                except RuntimeError:
                    pass

    @pytest.mark.parametrize("requested_observation", [False, True], ids=["ordinary-poll", "requested-observation"])
    def test_l3_single_generic_observation_error_recovers_and_delivers_outputs(
        self, l3_progress_owner, requested_observation
    ):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(
            _ProgressSlot.GENERIC_POLL_ONCE_ORDINAL1, 1
        )  # GENERIC_POLL_ONCE_ORDINAL1: inject single -1000
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        if requested_observation:
            with pytest.raises(TimeoutError):
                first.wait(timeout=0.02)
            assert control.test_progress_wait(38, 1, 5000)
        else:
            deadline = time.monotonic() + 2.0
            while control.test_progress_get(_ProgressSlot.GENERIC_POLL_ONCE_ORDINAL1) != 0:
                assert time.monotonic() < deadline
                threading.Event().wait(0.001)
        assert not first.done
        control.test_progress_set(16, 1)
        control.test_progress_set(9, 1)
        first.wait(timeout=5.0)
        assert control.test_progress_get(21) == 1001

        control.test_progress_set(10, 1)
        second = _submit_progress_call(worker, handle)
        second.wait(timeout=5.0)
        assert control.test_progress_get(22) == 1002
        assert control.test_progress_get(4) == 2

    @pytest.mark.parametrize(
        "method", ["_progress_observation_nonblocking", "_probe_stopped_verdict", "_observe_ended_error"]
    )
    def test_l3_context_refusal_retries_the_same_staged_run(self, monkeypatch, request, method):
        retried = multiprocessing.get_context("fork").Event()
        original = getattr(_ChipRun, method)
        refused = False

        def observe(chip_run):
            nonlocal refused
            if not refused:
                refused = True
                raise ExecutionContextRefused("temporary context refusal")
            retried.set()
            return original(chip_run)

        monkeypatch.setattr(_ChipRun, method, observe)
        worker, control, handle = request.getfixturevalue("l3_progress_owner")
        if method == "_probe_stopped_verdict":
            control.test_progress_set(39, -1010)
        if method == "_observe_ended_error":
            control.test_progress_set(9, 1)
        control.test_progress_set(16, 1)
        run = _submit_progress_call(worker, handle)
        results = []
        waiter = _delivery_waiter(run, results, daemon=True)
        waiter.start()
        try:
            assert retried.wait(5), method
        finally:
            control.test_progress_set(39, 0)
            control.test_progress_set(9, 1)
            control.test_progress_set(3, 1)
            waiter.join(5)
        assert not waiter.is_alive()
        assert results == ["delivered"]

    def test_l3_persistent_context_refusal_unblocks_default_wait(self, monkeypatch, kernel_symbol_runtime):
        from simpler import worker as worker_module  # noqa: PLC0415

        fork = multiprocessing.get_context("fork")
        refusal_seen = fork.Event()
        allow_observation = fork.Event()
        original = _ChipRun._progress_observation_nonblocking

        def observe(chip_run):
            if not allow_observation.is_set():
                refusal_seen.set()
                raise ExecutionContextRefused("execution context refused with code -107002")
            return original(chip_run)

        monkeypatch.setattr(_ChipRun, "_progress_observation_nonblocking", observe)
        control = _progress_control(monkeypatch, kernel_symbol_runtime, peer_cancel=True, pipeline_depth=1)
        worker = Worker(
            level=3,
            device_ids=[0],
            num_sub_workers=0,
            platform="a2a3sim",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=1,
            launch_depth=1,
        )
        handle = worker.register(
            ChipCallable.build(signature=[], func_name="context_failure", binary=b"\0", children=[])
        )
        worker.init()
        box = _MailboxProbe(worker, pipeline_depth=1)
        run = _submit_progress_call(worker, handle)
        results = []

        def wait_without_deadline():
            try:
                run.wait()
            except Exception as error:  # noqa: BLE001 -- surface the waiter result in the test thread
                results.append(error)

        waiter = threading.Thread(target=wait_without_deadline, daemon=True)
        waiter.start()
        try:
            assert refusal_seen.wait(5)
            waiter.join(2)
            assert not waiter.is_alive(), "default wait stayed blocked after persistent context refusal"
            assert len(results) == 1 and isinstance(results[0], RuntimeError)
            assert "ExecutionContextRefused: execution context refused with code -107002" in str(results[0])
            assert run.done
            assert control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_CALLS) == 0
            assert box.deferred_close() == 0
            # Terminal publication permits reuse. Set the old word as a new
            # run might while the original carrier is still owed finalization.
            assert box.entry_generations()[0] % 2 == 0
            worker_module._mailbox_store_i32(box.entry_cancel_addr(0), 1)
        finally:
            allow_observation.set()
            control.test_progress_set(3, 1)
            waiter.join(5)
            worker.close()
        assert control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_CALLS) == 1
        assert control.test_progress_get(_ProgressSlot.PEER_CANCEL_OBSERVED) == 0

    @pytest.mark.parametrize("fault_ranks", [(0,), (1,), (0, 1)], ids=["rank-0", "rank-1", "close-first"])
    def test_l3_context_refusal_retains_group_domain_and_mappings(
        self, monkeypatch, kernel_symbol_runtime, fault_ranks
    ):
        from simpler.task_interface import TensorTransfer  # noqa: PLC0415

        members = [0, 1]
        slots = [_ProgressSlot.CONTEXT_REFUSAL_RANK_0, _ProgressSlot.CONTEXT_REFUSAL_RANK_1]
        codes = [-107002, 107003]
        control = _progress_control(monkeypatch, kernel_symbol_runtime, comm_lifecycle=True, host_map=True)
        control.test_progress_set(_ProgressSlot.ALLOW_CONTEXT_REFUSAL_BORROW, 1)
        worker = Worker(
            level=3, device_ids=members, num_sub_workers=0, platform="a5", runtime="tensormap_and_ringbuffer"
        )
        target = ChipCallable.build(signature=[ArgDirection.IN], func_name="context_failure", binary=b"\0", children=[])
        handle = worker.register(target)
        worker.init()
        host = worker.create_buffer(64)
        domains = []
        mailboxes = [_MailboxProbe(worker, chip_index=i) for i in members]

        def build_graph(orch, _args, cfg):
            domains.append(orch.allocate_domain(name="ctx_domain", members=members, window_size=64))
            rank_args = []
            for _ in members:
                args = TaskArgs()
                args.add_tensor(host.tensor((16,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.MAP)
                rank_args.append(args)
            orch.submit_next_level_group(handle, rank_args, cfg, workers=members)

        try:
            run = worker.submit(build_graph)
            assert control.test_progress_wait(1, 2, 5000)
            for rank in fault_ranks:
                control.test_progress_set(slots[rank], codes[rank])
            # Let the unaffected rank report completion even while a peer's
            # context cannot be bound to observe its own native execution.
            control.test_progress_set(3, 1)
            with pytest.raises(
                RuntimeError, match="ExecutionContextRefused: execution context validation failed"
            ) as error:
                run.wait(timeout=2)
            assert any(f"with code {codes[rank]}" in str(error.value) for rank in fault_ranks)
            assert run.done
            assert all(box.deferred_close() == 0 for box in mailboxes)
            assert not domains[0].freed
            assert control.test_progress_get(_ProgressSlot.HOST_DDR_MAPS) == 2
            assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 0
            release_attempts = [
                control.test_progress_get(slot)
                for slot in (_ProgressSlot.DOMAIN_RELEASE_RANK_0, _ProgressSlot.DOMAIN_RELEASE_RANK_1)
            ]
            assert release_attempts == [int(rank not in fault_ranks) for rank in members]
            assert control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 2 - len(fault_ranks)

            if len(fault_ranks) == 2:
                with pytest.raises(RuntimeError, match="context|window reclamation|Host mapping"):
                    worker.close()
                assert all(box.deferred_close() == 0 for box in mailboxes)
                assert control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_CALLS) == 0
                assert not domains[0].freed
                assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 0
                assert control.test_progress_get(_ProgressSlot.DOMAIN_RELEASE_CALLS) == 0
            else:
                with pytest.raises(
                    RuntimeError, match="Host mapping QUIESCE failed|in-flight or unproven uses|unreclaimed"
                ):
                    worker.release_buffer(host)
                assert not host.closed and host.shm is not None
                assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 0
        finally:
            for slot in slots:
                control.test_progress_set(slot, 0)
            control.test_progress_set(3, 1)
            with contextlib.suppress(RuntimeError):
                worker.close()

    def test_l3_failed_cqe_reaches_parent_on_first_observation_before_finalize(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(32, -1010)  # stopped, waiting for the CQE
        control.test_progress_set(16, 1)  # allow the strong wait during cleanup
        control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 1)  # hold the first finalizer
        run = _submit_progress_call(worker, handle)
        results = []
        waiter = _delivery_waiter(run, results, daemon=True)
        waiter.start()
        try:
            assert control.test_progress_wait(_ProgressSlot.URMA_DRAIN_PROBES, 1, 5000)
            control.test_progress_set(9, -1011)  # scanner received a failed CQE
            assert control.test_progress_wait(_ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000)  # finalizer entered
            waiter.join(5)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError)
            assert "progress_run_observation failed with code -1011" in str(results[0])
            assert control.test_progress_get(_ProgressSlot.FAILED_CQE_OBSERVATIONS) == 1
            assert control.test_progress_get(45) == 0  # finalizer still holds the carrier
        finally:
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            control.test_progress_set(3, 1)
            waiter.join(5)

    def test_l3_persistent_generic_verdict_probe_error_terminates_after_three_attempts(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(
            _ProgressSlot.VERDICT_POLL_ERROR_ORDINAL1, 2
        )  # VERDICT_POLL_ERROR_ORDINAL1 = gated -1000
        control.test_progress_set(
            _ProgressSlot.VERDICT_POLL_ERROR_ALLOW, 1
        )  # VERDICT_POLL_ERROR_ALLOW = allow attempt 1
        control.test_progress_set(16, 1)
        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        try:
            with pytest.raises(TimeoutError):
                first.wait(timeout=0.05)
            # Attempt 1 fails with -1000 and stays retryable across intervening ordinary progress.
            assert control.test_progress_wait(_ProgressSlot.VERDICT_PROBE_CALLS, 1, 5000)
            assert control.test_progress_wait(
                _ProgressSlot.VERDICT_PROBE_CALLS, 2, 5000
            )  # second attempt entered after intervening progress
            assert not first.done
            # Allow attempt 2 to return -1000; run must still remain retryable.
            control.test_progress_set(_ProgressSlot.VERDICT_POLL_ERROR_ALLOW, 2)
            assert control.test_progress_wait(
                _ProgressSlot.VERDICT_PROBE_CALLS, 3, 5000
            )  # third attempt entered after intervening progress
            assert not first.done
            # Allow attempt 3 to return -1000; third consecutive generic verdict error terminates the run.
            control.test_progress_set(_ProgressSlot.VERDICT_POLL_ERROR_ALLOW, 3)
            with pytest.raises(RuntimeError, match="507018"):
                first.wait(timeout=5.0)
            assert control.test_progress_get(_ProgressSlot.VERDICT_PROBE_CALLS) == 3
        finally:
            control.test_progress_set(_ProgressSlot.VERDICT_POLL_ERROR_ALLOW, 10)
            control.test_progress_set(3, 1)

    def test_l3_wait_incomplete_stays_retryable_and_isolates_reused_cancel_word(
        self, monkeypatch, kernel_symbol_runtime
    ):
        from simpler import worker as worker_module  # noqa: PLC0415

        monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
        control = _progress_control(monkeypatch, kernel_symbol_runtime, peer_cancel=True, pipeline_depth=1)

        worker = Worker(
            level=3,
            device_ids=[0],
            num_sub_workers=0,
            platform="a2a3sim",
            runtime="tensormap_and_ringbuffer",
            pipeline_depth=1,
            launch_depth=1,
        )
        handle = worker.register(
            ChipCallable.build(signature=[], func_name="wait_incomplete_cancel", binary=b"\0", children=[])
        )
        worker.init()
        try:
            # Part 1: SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE during verdict collection stays retryable.
            control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING -> trigger verdict probe
            control.test_progress_set(_ProgressSlot.WAIT_INCOMPLETE_ONCE_ORDINAL1, 1)  # WAIT_INCOMPLETE_ONCE_ORDINAL1
            first = _submit_progress_call(worker, handle)
            assert control.test_progress_wait(1, 1, 5000)
            with pytest.raises(TimeoutError):
                first.wait(timeout=0.02)
            assert control.test_progress_wait(38, 1, 5000)
            deadline = time.monotonic() + 2.0
            while control.test_progress_get(_ProgressSlot.WAIT_INCOMPLETE_ONCE_ORDINAL1) != 0:
                assert time.monotonic() < deadline
                threading.Event().wait(0.001)
            assert not first.done
            control.test_progress_set(39, 0)
            control.test_progress_set(16, 1)
            control.test_progress_set(9, 1)
            first.wait(timeout=5.0)
            assert control.test_progress_get(21) == 1001

            # Part 2: A carrier surviving terminal _TASK_FAILED detaches from the mailbox entry's cancel word.
            entry0_cancel_addr = _MailboxProbe(worker, pipeline_depth=1).entry_cancel_addr(0)

            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE, 0)
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_GATE, 1)  # FINALIZE_ORDINAL2_GATE = 1
            control.test_progress_set(24, 507018)
            control.test_progress_set(12, 2)
            control.test_progress_set(18, 507018)
            control.test_progress_set(32, -1010)  # enable specific progress error path for ordinal 2

            second = _submit_progress_call(worker, handle)
            assert control.test_progress_wait(1, 2, 5000)
            with pytest.raises(TimeoutError):
                second.wait(timeout=0.02)
            assert control.test_progress_wait(38, 2, 5000)
            control.test_progress_set(10, -507018)  # specific progress failure -> early _TASK_FAILED + detach
            assert control.test_progress_wait(
                _ProgressSlot.FINALIZE_ORDINAL2_ENTERED, 1, 5000
            )  # FINALIZE_ORDINAL2_ENTERED
            with pytest.raises(RuntimeError, match="507018"):
                second.wait(timeout=5.0)
            # Keeping entry 0's cancel word at 1 across finalize unblock proves native detach ran.
            worker_module._mailbox_store_i32(entry0_cancel_addr, 1)
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE, 1)  # FINALIZE_ORDINAL2_RELEASE
            assert control.test_progress_wait(45, 2, 5000)
            assert control.test_progress_get(_ProgressSlot.PEER_CANCEL_OBSERVED) == 0  # PEER_CANCEL_OBSERVED stays 0
            worker_module._mailbox_store_i32(entry0_cancel_addr, 0)
        finally:
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            worker.close()

    @pytest.mark.parametrize("expire", [False, True], ids=["stream-recovers", "stream-times-out"])
    def test_l3_verdict_probe_services_control_while_stream_is_busy(self, l3_progress_owner, expire):
        worker, control, handle = l3_progress_owner
        backend_budget_ms = 40
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(_ProgressSlot.VERDICT_GATE_ENABLED, 1)  # VERDICT_GATE_ENABLED
        control.test_progress_set(_ProgressSlot.COMMITTED_DEVICE_MEMORY, 4096)  # COMMITTED_DEVICE_MEMORY
        control.test_progress_set(_ProgressSlot.STREAM_SYNC_TIMEOUT_MS, backend_budget_ms)
        if expire:
            control.test_progress_set(
                _ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1
            )  # PROVE_LAST_USE_ON_ERROR_FINALIZE
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL

        first = _submit_progress_call(worker, handle)
        results = []
        waiter = _delivery_waiter(first, results, daemon=True)
        replies = []
        query = _committed_memory_query(worker, replies)
        waiter.start()
        try:
            assert control.test_progress_wait(_ProgressSlot.VERDICT_GATE_ENTERED, 1, 5000)  # VERDICT_GATE_ENTERED
            query.start()
            query.join(5.0)
            assert not query.is_alive(), "child did not reply to control with a verdict pending"
            assert replies == [4096]
            assert not first.done
            assert control.test_progress_get(_ProgressSlot.VERDICT_GATE_SETTLED) == 0  # VERDICT_GATE_SETTLED
            assert control.test_progress_get(4) == 0  # FINALIZE_CALLS
            if expire:
                # Advance the simulated SDK clock to the configured timeout
                # while the stream is busy and the CQE gate remains closed.
                control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 2)
                waiter.join(5.0)
                assert not waiter.is_alive(), "the Run did not report the expired stream budget"
                assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507046" in str(results[0])
                assert (
                    control.test_progress_get(_ProgressSlot.STREAM_SYNC_BUDGET_MS) == backend_budget_ms
                )  # STREAM_SYNC_BUDGET_MS
                assert (
                    control.test_progress_get(_ProgressSlot.VERDICT_PROBE_CALLS)
                    == control.test_progress_get(_ProgressSlot.VERDICT_GATE_RETURNS)
                    == 1
                )
                assert control.test_progress_wait(
                    _ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000
                )  # FINALIZE_ORDINAL1_ENTERED
                assert (
                    control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_RETURNS) == 0
                )  # ORDINAL1_FINALIZE_RETURNS
            else:
                control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 1)  # VERDICT_GATE_RELEASE
                assert control.test_progress_wait(_ProgressSlot.VERDICT_GATE_SETTLED, 1, 5000)
                control.test_progress_set(3, 1)
        finally:
            control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 1)
            control.test_progress_set(3, 1)
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            if query.ident is not None:
                query.join(5.0)
                assert not query.is_alive()
            waiter.join(5.0)
            assert not waiter.is_alive()
        if not expire:
            assert results == ["delivered"]
            assert control.test_progress_get(21) == 1001
            assert control.test_progress_get(4) == 1

    def test_l3_verdict_probe_acks_mailbox_frames_while_blocked(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        control.test_progress_set(18, 507018)  # strong wait result
        control.test_progress_set(32, 507018)  # execution wait result
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(_ProgressSlot.VERDICT_GATE_ENABLED, 1)  # VERDICT_GATE_ENABLED
        control.test_progress_set(_ProgressSlot.VERDICT_GATE_RC, 507018)  # VERDICT_GATE_RC
        control.test_progress_set(_ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
        control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 1)  # FINALIZE_ORDINAL1_GATE_ON_CALL
        probe = _MailboxProbe(worker, pipeline_depth=2)

        first = _submit_progress_call(worker, handle)
        results = []
        waiter = _delivery_waiter(first, results, daemon=True)
        second = None
        waiter.start()
        try:
            assert control.test_progress_wait(_ProgressSlot.VERDICT_GATE_ENTERED, 1, 5000)  # VERDICT_GATE_ENTERED
            before = probe.entry_generations()
            second = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: any(
                    gen > old and gen % 2 == 1 and consumed > 0
                    for gen, old, consumed in zip(probe.entry_generations(), before, probe.consumed_generations())
                )
                and probe.all_frames_idle(),
                fail_msg=lambda: f"successor frame not consumed: {probe.entry_generations()}, {probe.frame_states()}",
            )
            assert control.test_progress_get(_ProgressSlot.VERDICT_GATE_RETURNS) == 0, (
                "stream wait returned before the successor frame was consumed"
            )
            assert not first.done

            control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 1)
            assert control.test_progress_wait(
                _ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000
            )  # FINALIZE_ORDINAL1_ENTERED
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])
            assert (
                control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_RETURNS) == 0
            )  # first native carrier retained

            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            control.test_progress_set(3, 1)
            with pytest.raises(RuntimeError):
                second.wait(timeout=5.0)
            second = None
        finally:
            control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 1)
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            control.test_progress_set(3, 1)
            waiter.join(5.0)
            assert not waiter.is_alive()
            if second is not None:
                with contextlib.suppress(RuntimeError):
                    second.wait(timeout=5.0)

    @pytest.mark.parametrize("l3_progress_owner", ["operand-and-output"], indirect=True)
    def test_l3_verdict_probe_reports_sdk_error_before_cqe_and_diagnostics(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        operand = worker.device_memory(worker_id=0).malloc(4)
        output = worker.create_buffer(4)
        with output.host_view() as view:
            view[:] = b"keep"
        args = TaskArgs()
        args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
        args.add_tensor(output.tensor((1,), DataType.INT32), TensorArgType.OUTPUT)
        control.test_progress_set(39, -1010)  # SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING
        control.test_progress_set(_ProgressSlot.VERDICT_GATE_ENABLED, 1)  # VERDICT_GATE_ENABLED
        control.test_progress_set(_ProgressSlot.VERDICT_GATE_RC, 507018)  # SDK stream error
        control.test_progress_set(_ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1)  # PROVE_LAST_USE_ON_ERROR_FINALIZE
        control.test_progress_set(_ProgressSlot.COMMITTED_DEVICE_MEMORY, 4096)  # COMMITTED_DEVICE_MEMORY
        control.test_progress_set(_ProgressSlot.DIAGNOSTIC_RC, -103)  # device diagnostic detail

        first = worker.submit(lambda orch, _args, cfg: orch.submit_next_level(handle, args, cfg, worker=0))
        results = []
        replies = []
        waiter = _delivery_waiter(first, results, daemon=True)
        query = _committed_memory_query(worker, replies)
        waiter.start()
        try:
            assert control.test_progress_wait(_ProgressSlot.VERDICT_GATE_ENTERED, 1, 5000)  # VERDICT_GATE_ENTERED
            assert control.test_progress_get(36) == 1  # operand borrow
            query.start()
            query.join(5.0)
            assert not query.is_alive(), "child did not reply while stream observation was pending"
            assert replies == [4096]
            assert not first.done

            control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 1)  # SDK returns the configured error
            waiter.join(5.0)
            assert not waiter.is_alive()
            assert len(results) == 1 and isinstance(results[0], RuntimeError)
            assert "collect_native_run_verdict failed with code 507018" in str(results[0])
            assert control.test_progress_get(3) == 0  # CQE still pending
            assert control.test_progress_get(_ProgressSlot.DIAGNOSTIC_READS) == 0  # no diagnostic read before last use
            assert control.test_progress_get(45) == control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 0
            assert (
                control.test_progress_get(_ProgressSlot.VERDICT_PROBE_CALLS)
                == control.test_progress_get(_ProgressSlot.VERDICT_GATE_RETURNS)
                == 1
            )
            control.test_progress_set(3, 1)  # late CQE
            assert control.test_progress_wait(
                _ProgressSlot.DIAGNOSTIC_READS, 1, 5000
            )  # finalizer is reading diagnostics
            assert control.test_progress_get(_ProgressSlot.OBSERVED_DIAGNOSTIC_RC) == 0
            assert control.test_progress_get(45) == control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 0
            with pytest.raises(RuntimeError, match="collect_native_run_verdict failed with code 507018"):
                first.wait(timeout=5.0)
        finally:
            control.test_progress_set(_ProgressSlot.VERDICT_GATE_RELEASE, 1)
            control.test_progress_set(3, 1)
            control.test_progress_set(_ProgressSlot.DIAGNOSTIC_RELEASE, 1)  # allow diagnostic read to finish
            if query.ident is not None:
                query.join(5.0)
                assert not query.is_alive()
            waiter.join(5.0)
            assert not waiter.is_alive()
        assert control.test_progress_wait(_ProgressSlot.PROVEN_BORROW_RELEASES, 1, 5000)  # PROVEN_BORROW_RELEASES
        with output.host_view() as view:
            assert bytes(view) == b"keep"
        worker.close()
        assert (
            control.test_progress_get(_ProgressSlot.DIAGNOSTIC_READS) == 1
            and control.test_progress_get(_ProgressSlot.OBSERVED_DIAGNOSTIC_RC) == -103
        )
        assert (
            control.test_progress_get(45)
            == control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_CALLS)
            == control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES)
            == 1
        )
        assert control.test_progress_get(21) == control.test_progress_get(43) == 0

    @pytest.mark.parametrize("l3_progress_owner", [(3, 1)], indirect=True)
    def test_l3_terminal_shutdown_acks_mailbox_while_prepared_abandon_blocks(self, l3_progress_owner):
        from simpler import worker as worker_module  # noqa: PLC0415

        worker, control, handle = l3_progress_owner
        probe = _MailboxProbe(worker, pipeline_depth=3)

        control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_GATE, 1)
        control.test_progress_set(29, 1)
        control.test_progress_set(9, 1)
        first = _submit_progress_call(worker, handle)
        observer_errors = []

        def wait_first():
            try:
                first.wait(timeout=10)
            except BaseException as error:  # noqa: BLE001 -- asserted after join
                observer_errors.append(error)

        observer = threading.Thread(target=wait_first, daemon=True)
        second = None
        third = None
        try:
            assert control.test_progress_wait(30, 1, 5000)
            control.test_progress_set(9, 0)
            observer.start()
            probe.wait_for_word(probe.request_word_addrs(), 1)
            second = _submit_progress_call(worker, handle)
            probe.wait_for_word(probe.frame_state_addrs(), worker_module._PREPARE_READY)
            control.test_progress_set(31, 1)
            assert control.test_progress_wait(0, 2, 5000)

            control.test_progress_set(18, 507018)
            control.test_progress_set(32, 507018)
            control.test_progress_set(39, 507018)
            assert control.test_progress_wait(_ProgressSlot.FINALIZE_ORDINAL2_ENTERED, 1, 5000)
            assert control.test_progress_get(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE) == 0

            gens_before = probe.entry_generations()
            third = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: (
                    (gens := probe.entry_generations())
                    and any(gen >= 7 and gen % 2 == 0 for gen in gens)
                    and any(gen > prev for gen, prev in zip(gens, gens_before))
                    and probe.all_frames_idle()
                ),
                fail_msg=lambda: (
                    f"third frame was not acknowledged while prepared B abandon blocked: "
                    f"gens={probe.entry_generations()}"
                ),
            )
            assert control.test_progress_get(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE) == 0
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            observer.join(5.0)
            assert not observer.is_alive()
            assert (
                len(observer_errors) == 1
                and isinstance(observer_errors[0], RuntimeError)
                and "507018" in str(observer_errors[0])
            )
            with pytest.raises(RuntimeError):
                second.wait(timeout=5.0)
            with pytest.raises(RuntimeError):
                third.wait(timeout=5.0)
        finally:
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL2_RELEASE, 1)
            control.test_progress_set(31, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)
            if observer.ident is not None:
                observer.join(5.0)

    def test_l3_strong_observation_after_end_acks_mailbox_frames_while_blocked(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        probe = _MailboxProbe(worker, pipeline_depth=2)

        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        try:
            # Complete physical execution on first while gating simpler_wait_run (slot 16 == 0)
            # so the child publishes _TASK_ENDED and enters observation.
            control.test_progress_set(9, 1)
            assert control.test_progress_wait(2, 1, 5000)
            assert control.test_progress_get(16) == 0

            gens_before = probe.entry_generations()
            second = _submit_progress_call(worker, handle)
            probe.wait_until(
                lambda: any(
                    gen >= 5 and gen % 2 == 1 and consumed > 0
                    for gen, consumed in zip(probe.entry_generations()[1:], probe.consumed_generations()[1:])
                )
                and probe.all_frames_idle(),
                fail_msg=lambda: (
                    f"second frame was not acknowledged while strong observation blocked: "
                    f"gens={probe.entry_generations()}, consumed={probe.consumed_generations()}, "
                    f"frame_states={probe.frame_states()}"
                ),
            )
            assert probe.entry_generations()[0] == gens_before[0]
            assert control.test_progress_get(16) == 0
            control.test_progress_set(16, 1)
            control.test_progress_set(10, 1)
            first.wait(timeout=5.0)
            second.wait(timeout=5.0)
        finally:
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)

    @pytest.mark.parametrize("l3_progress_owner", [(3, 1)], indirect=True)
    def test_l3_terminal_second_publish_acks_frame_reusing_failed_entry(self, l3_progress_owner):
        worker, control, handle = l3_progress_owner
        probe = _MailboxProbe(worker, pipeline_depth=3)

        first = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(1, 1, 5000)
        second = _submit_progress_call(worker, handle)
        assert control.test_progress_wait(0, 2, 5000)
        third = None
        try:
            control.test_progress_set(
                _ProgressSlot.FINALIZE_ORDINAL1_GATE_ON_CALL, 2
            )  # FINALIZE_ORDINAL1_GATE_ON_CALL = 2 (second publish loop)
            control.test_progress_set(18, 507018)
            control.test_progress_set(33, 507018)
            control.test_progress_set(16, 1)
            control.test_progress_set(9, -1)  # stop_progress = True via error_finish_deferred

            assert control.test_progress_wait(
                _ProgressSlot.FINALIZE_ORDINAL1_ENTERED, 1, 5000
            )  # FINALIZE_ORDINAL1_ENTERED
            gens_before: list[int] = []

            def _entry1_released() -> bool:
                nonlocal gens_before
                gens_before = probe.entry_generations()
                return gens_before[1] > 0 and gens_before[1] % 2 == 0

            probe.wait_until(
                _entry1_released,
                fail_msg=lambda: (
                    f"failed entry 1 was not released while second publish blocked: gens={probe.entry_generations()}"
                ),
            )

            consumed_before = probe.consumed_generations()
            third = _submit_progress_call(worker, handle)

            def reused_entry_acknowledged():
                generations = probe.entry_generations()
                consumed = probe.consumed_generations()
                return probe.all_frames_idle() and any(
                    before > 0
                    and before % 2 == 0
                    and generation > before
                    and generation % 2 == 0
                    and frame_ack > prior_ack
                    for before, generation, frame_ack, prior_ack in zip(
                        gens_before, generations, consumed, consumed_before
                    )
                )

            probe.wait_until(
                reused_entry_acknowledged,
                fail_msg=lambda: (
                    f"third frame reusing a failed entry was not acknowledged: "
                    f"gens_before={gens_before}, gens={probe.entry_generations()}"
                ),
            )
            assert control.test_progress_get(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE) == 0

            control.test_progress_set(33, 507018)
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            with pytest.raises(RuntimeError, match="507018"):
                first.wait(timeout=5.0)
            with pytest.raises(RuntimeError):
                second.wait(timeout=5.0)
            with pytest.raises(RuntimeError):
                third.wait(timeout=5.0)
        finally:
            control.test_progress_set(33, 0)
            control.test_progress_set(_ProgressSlot.FINALIZE_ORDINAL1_RELEASE, 1)
            control.test_progress_set(16, 1)
            control.test_progress_set(3, 1)


def test_retained_wait_joiner_retries_after_context_refusal(monkeypatch):
    entered = threading.Event()
    joiner_waiting = threading.Event()
    allow_refusal = threading.Event()
    attempts = []

    class ObservedCondition(threading.Condition):
        def wait(self, timeout=None):
            joiner_waiting.set()
            return super().wait(timeout)

    def retry(handle, retained, timeout):
        assert retained == (42, "carrier")
        assert 0 <= timeout <= 5.0
        attempts.append(threading.get_ident())
        if len(attempts) == 1:
            entered.set()
            assert allow_refusal.wait(timeout=5.0)
            raise ExecutionContextRefused("wrong worker context")
        handle._retained_chip_cleanup = None

    worker = Worker(level=3, num_sub_workers=1)
    monkeypatch.setattr(worker, "_retry_retained_chip_cleanup", retry)
    handle = RunHandle._completed(worker)
    handle._cv = ObservedCondition()
    handle._retained_chip_cleanup = (42, "carrier")
    handle._error = RuntimeError("execution stream failed with code 507018")
    results = []

    def wait():
        try:
            handle.wait(timeout=5.0)
        except Exception as error:  # noqa: BLE001
            results.append(error)

    first = threading.Thread(target=wait, daemon=True)
    second = threading.Thread(target=wait, daemon=True)
    first.start()
    try:
        assert entered.wait(timeout=5.0)
        second.start()
        assert joiner_waiting.wait(timeout=5.0)
    finally:
        allow_refusal.set()
        first.join(5.0)
        if second.ident is not None:
            second.join(5.0)
    assert not first.is_alive() and not second.is_alive()
    assert attempts == [first.ident, second.ident]
    assert any(isinstance(result, ExecutionContextRefused) for result in results)
    assert any(isinstance(result, RuntimeError) and "507018" in str(result) for result in results)
    assert handle._retained_chip_cleanup is None


def test_l3_retained_context_refusal_blocks_unregister_free_and_new_tasks_until_settled(
    monkeypatch, kernel_symbol_runtime
):
    from simpler.task_interface import TensorTransfer  # noqa: PLC0415

    control = _progress_control(monkeypatch, kernel_symbol_runtime, host_map=True)
    control.test_progress_set(_ProgressSlot.ALLOW_CONTEXT_REFUSAL_BORROW, 1)
    worker = Worker(
        level=3,
        device_ids=[0],
        num_sub_workers=0,
        platform="a5",
        runtime="tensormap_and_ringbuffer",
        pipeline_depth=2,
        launch_depth=2,
    )
    target = ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN], func_name="retained_context_guard", binary=b"\0", children=[]
    )
    handle = worker.register(target)
    worker.init()
    operand = worker.device_memory(worker_id=0).malloc(4)
    host = worker.create_buffer(64)
    closed_worker = False

    def submit_task():
        def build(orch, _args, cfg):
            args = TaskArgs()
            args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
            args.add_tensor(host.tensor((16,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.MAP)
            orch.submit_next_level(handle, args, cfg, worker=0)

        return worker.submit(build)

    try:
        first = submit_task()
        assert control.test_progress_wait(1, 1, 5000)
        control.test_progress_set(_ProgressSlot.CONTEXT_REFUSAL_RANK_0, -107002)
        control.test_progress_set(3, 1)
        with pytest.raises(RuntimeError, match="ExecutionContextRefused"):
            first.wait(timeout=5.0)
        assert first.done

        assert worker._worker is not None
        errors = worker._worker.broadcast_unregister_all(handle.digest)
        assert any("retained" in err or "unretired" in err for err in errors)
        with pytest.raises(RuntimeError, match="retained|unresolved execution context"):
            submit_task().wait(timeout=5.0)
        with pytest.raises(RuntimeError, match="retained|unretired"):
            worker.device_memory(worker_id=0).free(operand)
        assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 0

        # Once context refusal clears, the next control or frame settles retained runs and frees resources.
        control.test_progress_set(_ProgressSlot.CONTEXT_REFUSAL_RANK_0, 0)
        control.test_progress_set(16, 1)
        worker.unregister(handle)
        worker.release_buffer(host)
        assert host.closed
        worker.close()
        closed_worker = True
        assert control.test_progress_get(_ProgressSlot.ORDINAL1_FINALIZE_CALLS) == 1
        assert control.test_progress_get(_ProgressSlot.HOST_DDR_UNMAPS) == 1
    finally:
        control.test_progress_set(_ProgressSlot.CONTEXT_REFUSAL_RANK_0, 0)
        control.test_progress_set(16, 1)
        control.test_progress_set(3, 1)
        if not closed_worker:
            with contextlib.suppress(RuntimeError):
                worker.close()


def test_await_deferred_chip_closes_handles_dead_child_and_timeouts(monkeypatch):
    from simpler import worker as worker_module  # noqa: PLC0415
    from simpler.task_interface import CommTeardownDeferred  # noqa: PLC0415

    class _FakeShm:
        def __init__(self, initial: int) -> None:
            self.buf = bytearray(worker_module.MAILBOX_FRAME_SIZE)
            addr = worker_module._buffer_field_addr(self.buf, worker_module._OFF_DEFERRED_CLOSE_ACTIVE)
            worker_module._mailbox_store_i32(addr, initial)

    worker = Worker(level=3, device_ids=[0], num_sub_workers=0)
    worker._py_control_timeout_s = 0.01

    # Dead child exits immediately without waiting for deadline and raises RuntimeError.
    worker._chip_shms = [_FakeShm(worker_module._DEFERRED_CLOSE_CCU_PENDING)]
    worker._chip_pids = [12345]
    sleep_calls = 0

    def fail_if_slept(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1

    monkeypatch.setattr(worker_module, "_sleep", fail_if_slept)
    monkeypatch.setattr(worker_module.os, "waitid", lambda *_args: object())
    with pytest.raises(RuntimeError, match="exited or timed out"):
        worker._await_deferred_chip_closes()
    assert sleep_calls == 0

    # Alive child timing out in _DEFERRED_CLOSE_CCU_PENDING raises CommTeardownDeferred.
    monkeypatch.setattr(worker_module.os, "waitid", lambda *_args: None)
    with pytest.raises(CommTeardownDeferred, match="deferred close is still pending"):
        worker._await_deferred_chip_closes()

    # Alive child timing out in _DEFERRED_CLOSE_NON_CCU_CLOSING raises RuntimeError.
    worker._chip_shms = [_FakeShm(worker_module._DEFERRED_CLOSE_NON_CCU_CLOSING)]
    with pytest.raises(RuntimeError, match="exited or timed out"):
        worker._await_deferred_chip_closes()

    # startup_abort suppresses timeout/dead-child exceptions.
    worker._await_deferred_chip_closes(startup_abort=True)


def test_l3_ccu_proactive_reclaim_retries_after_terminal_control_recovery(monkeypatch, kernel_symbol_runtime):
    from simpler import worker as worker_module  # noqa: PLC0415
    from simpler.task_interface import CommDomainHandle, TensorTransfer  # noqa: PLC0415

    monkeypatch.setattr(logging.getLogger("simpler"), "level", logging.WARNING)
    monkeypatch.setattr("simpler.ccu.runtime_build_identity", lambda: (b"\0" * 32, b"\0" * 32))
    control = _progress_control(monkeypatch, kernel_symbol_runtime, comm_lifecycle=True, host_map=True)

    worker = Worker(
        level=3,
        device_ids=[0, 1],
        num_sub_workers=0,
        platform="a5",
        runtime="tensormap_and_ringbuffer",
        pipeline_depth=2,
        launch_depth=2,
    )
    target = ChipCallable.build(
        signature=[ArgDirection.IN, ArgDirection.IN, ArgDirection.SCALAR],
        func_name="ccu_retry_reclaim",
        binary=b"\0",
        children=[],
        ccu_modules=[b"ccu_mod"],
    )
    handle = worker.register(target)
    worker.init()
    operand, host_buf = worker.device_memory(worker_id=0).malloc(4), worker.create_buffer(64)
    saved_domains: list[CommDomainHandle] = []
    closed_worker = False
    try:
        control.test_progress_set(_ProgressSlot.PROVE_LAST_USE_ON_ERROR_FINALIZE, 1)
        control.test_progress_set(18, 507018)
        control.test_progress_set(32, 507018)
        control.test_progress_set(_ProgressSlot.CCU_RECLAIM_RC, -1005)
        control.test_progress_set(16, 1)

        def build_ccu_graph(orch, _args, cfg):
            dom = orch.allocate_domain(
                name="ccu_retry_dom",
                members=[0, 1],
                window_size=64,
                workspace_engines=("ccu",),
                retain_after_run=False,
            )
            saved_domains.append(dom)
            reg0 = dom.get_or_register_ccu(handle, ccu_id=0, worker=0)
            t_args = TaskArgs()
            t_args.add_tensor(operand.tensor((1,), DataType.INT32), TensorArgType.INPUT)
            t_args.add_tensor(host_buf.tensor((16,), DataType.INT32), TensorArgType.INPUT, transfer=TensorTransfer.MAP)
            t_args.add_scalar(dom.device_context(0))
            orch.submit_next_level(handle, t_args, cfg, worker=0, ccu_bindings=(reg0,))

        first = worker.submit(build_ccu_graph)
        assert control.test_progress_wait(1, 1, 5000)

        results: list[str | BaseException | None] = []
        waiter = _delivery_waiter(first, results, daemon=True)
        waiter.start()
        assert control.test_progress_wait(38, 1, 5000)
        control.test_progress_set(39, 507018)
        waiter.join(5.0)
        assert not waiter.is_alive()
        assert len(results) == 1 and isinstance(results[0], RuntimeError) and "507018" in str(results[0])

        addr = worker_module._buffer_field_addr(worker._chip_shms[0].buf, worker_module._OFF_DEFERRED_CLOSE_ACTIVE)
        dl = time.monotonic() + 5.0
        while worker_module._mailbox_load_i32(addr) != worker_module._DEFERRED_CLOSE_FAILED:
            assert time.monotonic() < dl
            threading.Event().wait(0.002)

        # Clear the transient reclaim failure so terminal domain release triggers reclaim_stopped_ccu_owners
        # and the child retries reclaim_ccu_terminal_lane(), clearing _OFF_DEFERRED_CLOSE_ACTIVE to 0.
        control.test_progress_set(_ProgressSlot.CCU_RECLAIM_RC, 0)
        control.test_progress_set(3, 1)
        worker.close()
        closed_worker = True
        assert saved_domains[0].freed
        assert worker._cleanup_journal.empty
        assert control.test_progress_get(_ProgressSlot.PROVEN_BORROW_RELEASES) == 1
    finally:
        control.test_progress_set(_ProgressSlot.CCU_RECLAIM_RC, 0)
        control.test_progress_set(16, 1)
        control.test_progress_set(3, 1)
        if not closed_worker:
            with contextlib.suppress(RuntimeError):
                worker.close()
