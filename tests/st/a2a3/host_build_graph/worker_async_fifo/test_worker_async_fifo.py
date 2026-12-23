#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Onboard validation for whole-run FIFO admission and retained-domain joins.

The second run can prepare behind the first run's device gate. Its launch
requires the first run's SubTask fence to release. Once the live FIFO is full,
the next submission must wait before entering its graph callback.

Single-rank retained-domain joined cases omit the SubTask fence: the successor reaches the
native launch boundary while its predecessor is gated, but its device gate is
entered only after the predecessor is released.
Multi-rank peer cases keep activation behind the whole parent even after one
local predecessor has retired, preserving window contents for its remote reader.
"""

import atexit
import copy
import ctypes
import tempfile
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path

import pytest
import torch
from simpler.task_interface import (
    MAILBOX_RUN_ENTRY_STRIDE,
    MAILBOX_RUN_ENTRY_TABLE_OFFSET,
    AddressSpace,
    CommBufferSpec,
    DataType,
    TaskArgs,
    TensorArgType,
    TensorTransfer,
    mailbox_run_entry_count,
)
from simpler.task_interface import ArgDirection as D
from simpler.worker import (
    _FRAME_STAGED,
    _HELD_ENQUEUED,
    _NATIVE_PREPARED,
    _OFF_ENTRY_ACCEPTED,
    _OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS,
    _OFF_ENTRY_GENERATION,
    _OFF_ENTRY_PREPARATION_DISPOSITION,
    _OFF_ENTRY_RUN_ID,
    _OFF_ENTRY_STATE,
    _TASK_DONE,
    _TASK_ENDED,
    _TASK_LAUNCHED,
    _VALIDATED_ONLY,
    _mailbox_load_i32,
    _mailbox_load_u64,
)

from simpler_setup import SceneTestCase, scene_test
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment
from tests.st.admission_probes import fill_fifo

_PIPELINED_VECTOR_ORCH = "kernels/orchestration/pipelined_vector_orch.cpp"
_TMR_KERNELS = "../../tensormap_and_ringbuffer/worker_async_fifo/kernels"


def _rebase_callable(callable_spec: dict, kernels_dir: str) -> dict:
    """Copy a CALLABLE with every ``kernels/...`` source rebased onto ``kernels_dir``."""
    out = copy.deepcopy(callable_spec)
    for entry in out["callables"]:
        if "orchestration" not in entry:
            continue
        entry["orchestration"]["source"] = entry["orchestration"]["source"].replace("kernels", kernels_dir, 1)
        for incore in entry["incores"]:
            incore["source"] = incore["source"].replace("kernels", kernels_dir, 1)
    return out


_CHAIN_LENGTH = 512


@pytest.fixture(scope="class", autouse=True)
def _device_gate_failure_budgets():
    with device_gate_environment():
        yield


_SIZE = 128 * 128

_DIR_TAGS = {
    D.IN: TensorArgType.INPUT,
    D.OUT: TensorArgType.OUTPUT_EXISTING,
    D.INOUT: TensorArgType.INOUT,
}


def _chip_args(handles, orch_signature, *scalars):
    """A ``TaskArgs`` naming each ``Buffer`` as a whole-buffer float32 view, tagged by the signature."""
    args = TaskArgs()
    for handle, direction in zip(handles, orch_signature):
        args.add_tensor(handle.tensor((_SIZE,), DataType.FLOAT32), _DIR_TAGS[direction])
    if len(orch_signature) == 4:
        args.add_tensor(
            handles[1].tensor((_SIZE,), DataType.FLOAT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE
        )
    for value in scalars:
        args.add_scalar(value)
    return args


class _FileSignal:
    """Pickle-safe parent/child signal for the standalone scene runner."""

    def __init__(self, label: str):
        token = uuid.uuid4().hex
        self._path = Path(tempfile.gettempdir()) / f"simpler-worker-async-fifo-{label}-{token}"

    def clear(self) -> None:
        with suppress(FileNotFoundError):
            self._path.unlink()

    def set(self) -> None:
        self._path.touch(exist_ok=True)

    def wait(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._path.exists():
                return True
            time.sleep(0.001)
        return self._path.exists()


_SUB_ENTERED = _FileSignal("entered")
_SUB_RELEASE = _FileSignal("release")


def _clear_signals() -> None:
    _SUB_ENTERED.clear()
    _SUB_RELEASE.clear()


atexit.register(_clear_signals)


def _subtask_fence(entered, release):
    # Serialize the signal paths with the callable, including in a fresh child.
    def wait_for_release(_args):
        entered.set()
        if not release.wait(30.0):
            raise RuntimeError("whole-run FIFO test timed out waiting for the release fence")

    return wait_for_release


_wait_for_release = _subtask_fence(_SUB_ENTERED, _SUB_RELEASE)


def _wait_for_backend_prepared_successor(worker, predecessor, successor, timeout=10.0, worker_indices=(0,)):
    entries = []
    for rank in worker_indices:
        mapping = worker._chip_shms[rank].buf  # noqa: SLF001 -- identified mailbox evidence
        assert mapping is not None
        base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        count = mailbox_run_entry_count(worker._chip_run_resource_set_counts[rank])  # noqa: SLF001
        entries.append([base + MAILBOX_RUN_ENTRY_TABLE_OFFSET + i * MAILBOX_RUN_ENTRY_STRIDE for i in range(count)])

    def read(address):
        generation = _mailbox_load_u64(address + _OFF_ENTRY_GENERATION)
        row = (
            _mailbox_load_u64(address + _OFF_ENTRY_RUN_ID),
            _mailbox_load_i32(address + _OFF_ENTRY_STATE),
            _mailbox_load_i32(address + _OFF_ENTRY_PREPARATION_DISPOSITION),
            _mailbox_load_i32(address + _OFF_ENTRY_ACCEPTED),
        )
        return row if generation % 2 == 1 and generation == _mailbox_load_u64(address + _OFF_ENTRY_GENERATION) else None

    snapshots = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshots = [[read(address) for address in rank_entries] for rank_entries in entries]
        if snapshots != [[read(address) for address in rank_entries] for rank_entries in entries]:
            continue
        if all(
            any(row is not None and row[0] == predecessor and row[1] == _TASK_LAUNCHED for row in rows)
            and (successor, _FRAME_STAGED, _NATIVE_PREPARED, 0) in rows
            for rows in snapshots
        ):
            return
        time.sleep(0.001)
    raise AssertionError(
        f"run {successor} never published native preparation behind active run {predecessor}; "
        f"last rank snapshots (run, state, disposition, accepted): {snapshots}"
    )


def _wait_for_joined_successor(worker, predecessor, successor, worker_indices=(0, 1), timeout=5.0):
    entries = []
    for rank in worker_indices:
        mapping = worker._chip_shms[rank].buf  # noqa: SLF001 -- identified mailbox evidence
        assert mapping is not None
        base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        count = (len(mapping) - MAILBOX_RUN_ENTRY_TABLE_OFFSET) // MAILBOX_RUN_ENTRY_STRIDE
        entries.append([base + MAILBOX_RUN_ENTRY_TABLE_OFFSET + i * MAILBOX_RUN_ENTRY_STRIDE for i in range(count)])

    def read(address):
        generation = _mailbox_load_u64(address + _OFF_ENTRY_GENERATION)
        row = (
            _mailbox_load_u64(address + _OFF_ENTRY_RUN_ID),
            _mailbox_load_i32(address + _OFF_ENTRY_STATE),
        )
        return row if generation % 2 == 1 and generation == _mailbox_load_u64(address + _OFF_ENTRY_GENERATION) else None

    snapshots = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshots = [[read(address) for address in rank_entries] for rank_entries in entries]
        if snapshots != [[read(address) for address in rank_entries] for rank_entries in entries]:
            continue
        if all((predecessor, _TASK_LAUNCHED) in rows and (successor, _TASK_LAUNCHED) in rows for rows in snapshots):
            return
        time.sleep(0.001)
    raise AssertionError(
        f"run {successor} never launched behind gated run {predecessor}; last rank snapshots: {snapshots}"
    )


def _wait_for_chip_run_entry(worker, rank, run_id, state, timeout=5.0, *, disposition=None, held=False):
    mapping = worker._chip_shms[rank].buf  # noqa: SLF001 -- identified mailbox evidence
    assert mapping is not None
    base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    count = (len(mapping) - MAILBOX_RUN_ENTRY_TABLE_OFFSET) // MAILBOX_RUN_ENTRY_STRIDE
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for index in range(count):
            address = base + MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE
            generation = _mailbox_load_u64(address + _OFF_ENTRY_GENERATION)
            if (
                generation % 2 == 1
                and _mailbox_load_u64(address + _OFF_ENTRY_RUN_ID) == run_id
                and _mailbox_load_i32(address + _OFF_ENTRY_STATE) == state
                and (not held or _mailbox_load_i32(address + _OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS) == _HELD_ENQUEUED)
                and (
                    disposition is None
                    or _mailbox_load_i32(address + _OFF_ENTRY_PREPARATION_DISPOSITION) == disposition
                )
                and generation == _mailbox_load_u64(address + _OFF_ENTRY_GENERATION)
            ):
                return address, generation
        time.sleep(0.001)
    raise AssertionError(f"rank {rank} run {run_id} state {state}, disposition {disposition}, held={held} missing")


def _wait_for_chip_run_retirement(entry, timeout=5.0):
    address, generation = entry
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # The saved entry belonged to the acknowledged, gated invocation. A
        # changed generation is its terminal handback, even if END was brief.
        if _mailbox_load_u64(address + _OFF_ENTRY_GENERATION) != generation or _mailbox_load_i32(
            address + _OFF_ENTRY_STATE
        ) in (_TASK_ENDED, _TASK_DONE):
            return
        time.sleep(0.001)
    raise AssertionError("the released local predecessor never retired")


@scene_test(level=3, runtime="host_build_graph")
class TestWorkerAsyncWholeRunFifo(SceneTestCase):
    """Backend preparation overlaps the predecessor, with bounded run admission."""

    CALLABLE = {
        "callables": [
            {
                "name": "vector",
                "orchestration": {
                    "source": _PIPELINED_VECTOR_ORCH,
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.IN, D.OUT, D.IN],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "kernels/aiv/gated_add.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.IN, D.OUT],
                    },
                    {
                        "func_id": 1,
                        "source": "kernels/aiv/kernel_add_scalar.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.OUT],
                    },
                ],
            },
            {"name": "wait_for_release", "callable": _wait_for_release},
        ],
    }

    CASES = [
        {
            "name": "whole_run_fifo",
            "platforms": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 1},
            "params": {},
        },
    ]

    @staticmethod
    def _tensor_from_host_buffer(worker, value):
        buffer = worker.create_buffer(_SIZE * torch.float32.itemsize)
        tensor = torch.frombuffer(buffer.shm.buf, dtype=torch.float32, count=_SIZE)
        tensor.fill_(value)
        return buffer, tensor

    def _run_and_validate_l3(  # noqa: PLR0913 -- mirror the scene-test runner hook
        self,
        worker,
        compiled_callables,
        sub_handles,
        case,
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        output_prefix="",
    ):
        """Run the custom concurrency checks from the standalone scene runner.

        Unlike a regular scene case, this test has no single orchestration
        callback or generated argument set.  Pytest collects the test methods
        below directly. The standalone runner reaches them through this hook.
        """
        del (
            rounds,
            skip_golden,
            enable_chip_swimlane,
            enable_dump_args,
            enable_pmu,
            enable_dep_gen,
            enable_scope_stats,
            output_prefix,
        )
        # The pytest fixture publishes these maps on the class.  Standalone
        # execution passes the same registered handles into this hook instead.
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        platform = str(worker._config["platform"])  # noqa: SLF001 -- scene-test white-box validation
        assert platform in case["platforms"]
        self.test_a_run_whose_cleanup_touches_the_device_degrades_to_depth_one(platform, worker)
        for shared_control in (False, True):
            self.test_run(platform, worker, shared_control)

    def test_a_run_whose_cleanup_touches_the_device_degrades_to_depth_one(self, st_platform, st_worker):
        """A CommDomain release is mailbox control the whole-run FIFO cannot order.

        The FIFO orders tasks. A domain's teardown happens after the native
        fence and reaches a child through the mailbox, so N+1 allocating a
        domain while N is still releasing one can leave two collectives each
        holding a different chip's mailbox. A run that takes such a resource
        therefore degrades this worker to depth one: the successor's graph
        callback does not start at all until that teardown has run.

        The sibling test above pins the other half — a run that only dispatches
        tasks keeps the full depth, and its successor's callback does run while
        it is still fenced.
        """
        if st_platform != "a2a3":
            pytest.skip("whole-run FIFO leases require an a2a3 onboard worker")

        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        entered_callback = threading.Event()
        cleanup_entered = threading.Event()
        cleanup_release = threading.Event()
        handoff_waiting = threading.Event()
        result = {}
        submitter = None
        finisher = None
        first = None
        original_release = st_worker._release_domain_now  # noqa: SLF001 -- gate the actual device cleanup
        original_wait = None

        def gated_release(handle):
            cleanup_entered.set()
            assert cleanup_release.wait(30.0), "cleanup gate was never released"
            original_release(handle)

        st_worker._release_domain_now = gated_release  # noqa: SLF001
        try:
            sub_handle = type(self)._st_sub_handles["wait_for_release"]

            def first_graph(orch, _args, _cfg):
                # Control before any submit: a task travels the ready queue and
                # this travels the mailbox, so the two are not ordered.
                with orch.allocate_domain(name="degrade", workers=[0], window_size=4096, buffers=[]):
                    pass
                orch.submit_sub(sub_handle)

            first = st_worker.submit(st_worker.register(first_graph, kind="orch"))
            assert _SUB_ENTERED.wait(30.0), "the first run never reached its SUB fence"

            def finish_first():
                try:
                    first.wait(30.0)
                except BaseException as error:  # noqa: BLE001 -- re-raised on the test thread
                    result["first_error"] = error

            finisher = threading.Thread(target=finish_first, daemon=True)
            finisher.start()
            _SUB_RELEASE.set()
            assert cleanup_entered.wait(10.0), "the predecessor never reached device cleanup"
            original_wait = first._cv.wait  # noqa: SLF001 -- observe the real condition wait

            def observed_wait(timeout=None):
                handoff_waiting.set()
                return original_wait(timeout)

            first._cv.wait = observed_wait  # noqa: SLF001

            def second_graph(_orch, _args, _cfg):
                with first._cv:  # noqa: SLF001 -- check the cleanup boundary at callback entry
                    assert first._cleanup_published, "successor callback entered before cleanup publication"  # noqa: SLF001
                entered_callback.set()

            def submit_second():
                try:
                    result["handle"] = st_worker.submit(st_worker.register(second_graph, kind="orch"))
                except BaseException as error:  # noqa: BLE001 -- re-raised on the test thread
                    result["error"] = error

            submitter = threading.Thread(target=submit_second, daemon=True)
            submitter.start()

            assert handoff_waiting.wait(10.0), "the successor never entered the cleanup handoff wait"
            # Taking the same lock proves Condition.wait atomically registered
            # its waiter and released the lock, rather than merely announcing a call.
            with first._cv:  # noqa: SLF001
                assert not first._cleanup_published  # noqa: SLF001
                assert not entered_callback.is_set(), "successor entered while predecessor cleanup was held"
            cleanup_release.set()
            finisher.join(30.0)
            assert not finisher.is_alive()
            if "first_error" in result:
                raise result["first_error"]
            submitter.join(30.0)
            assert not submitter.is_alive()
            if "error" in result:
                raise result["error"]
            assert entered_callback.is_set(), "the successor stayed blocked after its predecessor's cleanup ran"
            result["handle"].wait(30.0)
        finally:
            cleanup_release.set()
            _SUB_RELEASE.set()
            if finisher is not None:
                finisher.join(30.0)
            if submitter is not None:
                submitter.join(30.0)
            st_worker._release_domain_now = original_release  # noqa: SLF001
            if original_wait is not None:
                first._cv.wait = original_wait  # noqa: SLF001
            for handle in (first, result.get("handle")):
                if handle is not None:
                    with suppress(Exception):
                        handle.wait(30.0)

    @pytest.mark.parametrize("shared_control", [False, True], ids=["independent-input", "shared-read-only-input"])
    def test_run(self, st_platform, st_worker, shared_control):
        if st_platform != "a2a3":
            pytest.skip("whole-run FIFO leases require an a2a3 onboard worker")

        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        admitted = []
        deferred_callback = threading.Event()
        deferred_result = {}
        buffers = []
        tensors = []
        submitter = None
        first = None
        second = None
        gate = None
        try:
            gate = DeviceGate(st_worker)
            for value in (2.0, 3.0, 0.0, 5.0, 7.0, 0.0):
                buffer, tensor = self._tensor_from_host_buffer(st_worker, value)
                buffers.append(buffer)
                tensors.append(tensor)
            first_a, first_b, first_out, second_a, second_b, second_out = tensors
            first_bufs, second_bufs = buffers[:3], buffers[3:]
            if shared_control:
                second_bufs[1] = first_bufs[1]
                second_b = first_b
            vector_handle = type(self)._st_chip_handles["vector"]
            vector_signature = type(self)._st_chip_handles["vector_sig"]
            sub_handle = type(self)._st_sub_handles["wait_for_release"]

            def submit_vector(orch, arg_buffers, *, gate_address=0, hold_open=False):
                chip_args = _chip_args(arg_buffers, vector_signature, gate_address)
                orch.submit_next_level(vector_handle, chip_args, self._build_config(self.CASES[0]["config"]), worker=0)
                if hold_open:
                    orch.submit_sub(sub_handle)

            first = st_worker.submit(
                st_worker.register(
                    lambda orch, _args, _cfg: submit_vector(
                        orch, first_bufs, gate_address=gate.address, hold_open=True
                    ),
                    kind="orch",
                )
            )
            # HBG reads the scalar from b during native host construction;
            # TMR's device orchestration uses its constant step increment.
            first_scalar = first_b[0].item() if self._st_runtime == "host_build_graph" else 1
            first_expected = first_a + first_b + _CHAIN_LENGTH * first_scalar
            # Run-level acceptance also includes the intentionally blocked SUB
            # task, whose compatibility endpoint acknowledges only on return.
            # Observe the chip frame directly so that fence cannot postpone the
            # successor submission until its 30-second timeout.
            gate.wait_entered()
            assert _SUB_ENTERED.wait(10.0), "the first run's SubTask did not start"
            second_graph_done = threading.Event()

            def second_graph(orch, _args, _cfg):
                submit_vector(orch, second_bufs)
                second_graph_done.set()

            second = st_worker.submit(st_worker.register(second_graph, kind="orch"))
            assert second_graph_done.is_set(), "the second run did not build ahead"
            _wait_for_backend_prepared_successor(st_worker, first._run_id, second._run_id)

            admitted.extend((first, second))
            fill_fifo(st_worker, admitted)

            def deferred_graph(_orch, _args, _cfg):
                deferred_callback.set()

            def submit_deferred():
                try:
                    deferred_result["handle"] = st_worker.submit(st_worker.register(deferred_graph, kind="orch"))
                except BaseException as error:  # noqa: BLE001 -- re-raised on the test thread
                    deferred_result["error"] = error

            submitter = threading.Thread(target=submit_deferred, daemon=True)
            submitter.start()
            native = st_worker._orch._o  # noqa: SLF001 -- real admission waiter
            deadline = time.monotonic() + 10.0
            while native._begin_run_waiter_count_for_test() != 1:
                assert not deferred_callback.is_set(), "the deferred callback bypassed full admission capacity"
                assert time.monotonic() < deadline, "deferred submission never registered its native admission wait"
                time.sleep(0.001)
            assert not deferred_callback.is_set(), "deferred callback entered while admission was parked"

            gate.release()
            _SUB_RELEASE.set()
            first.wait(10.0)
            submitter.join(10.0)
            assert not submitter.is_alive()
            if "error" in deferred_result:
                raise deferred_result["error"]
            assert deferred_callback.is_set(), (
                "the deferred submission did not enter after the first run freed its slot"
            )
            second.wait(10.0)
            second_scalar = second_b[0].item() if self._st_runtime == "host_build_graph" else 1
            second_expected = second_a + second_b + _CHAIN_LENGTH * second_scalar
            assert torch.allclose(first_out, first_expected), "the first run did not execute correctly on the NPU"
            assert torch.allclose(second_out, second_expected), "the prepared run did not execute correctly on the NPU"
            for pending in admitted[2:]:
                pending.wait(10.0)
            deferred_result["handle"].wait(10.0)
        finally:
            if gate is not None:
                with suppress(Exception):
                    gate.release()
            _SUB_RELEASE.set()
            if submitter is not None:
                submitter.join(10.0)
            handles = [first, second, *admitted[2:], deferred_result.get("handle")]
            for handle in handles:
                if handle is not None:
                    with suppress(Exception):
                        handle.wait(10.0)
            tensors.clear()
            tensor = None
            first_a = first_b = first_out = second_a = second_b = second_out = None
            if all(handle is None or handle.done for handle in handles):
                for buffer in buffers:
                    buffer.close()
                if gate is not None:
                    gate.close()


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestWorkerAsyncWholeRunFifoTmr(TestWorkerAsyncWholeRunFifo):
    """TMR prepares successors with the same worker-wide heap sizing."""

    # Device orchestration names TMR's Tensor; the AIV gate is shared.
    CALLABLE = _rebase_callable(TestWorkerAsyncWholeRunFifo.CALLABLE, _TMR_KERNELS)
    CALLABLE["callables"][0]["orchestration"]["signature"] = [D.IN, D.IN, D.OUT]
    CALLABLE["callables"][0]["incores"][0]["source"] = "kernels/aiv/gated_add.cpp"

    CASES = [
        {
            **case,
            "config": {**case["config"], "runtime_env": {"ring_heap": 128 * 1024 * 1024}},
        }
        for case in TestWorkerAsyncWholeRunFifo.CASES
    ]


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestWorkerAsyncWholeRunFifoTmrMultiRank(SceneTestCase):
    """Every rank of a prepared run stages before the active run retires."""

    CALLABLE = {
        "callables": [
            {
                "name": "vector",
                "orchestration": {
                    "source": f"{_TMR_KERNELS}/orchestration/single_vector_add_orch.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.IN, D.OUT],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": "kernels/aiv/gated_add.cpp",
                        "core_type": "aiv",
                        "signature": [D.IN, D.IN, D.OUT],
                    },
                ],
            },
            {"name": "wait_for_release", "callable": _wait_for_release},
        ],
    }
    CASES = [
        {
            "name": "whole_run_fifo_multi_rank",
            "platforms": ["a2a3"],
            "config": {"device_count": 2, "num_sub_workers": 1},
            "params": {},
        },
    ]

    _tensor_from_host_buffer = staticmethod(TestWorkerAsyncWholeRunFifo._tensor_from_host_buffer)

    def _run_and_validate_l3(  # noqa: PLR0913 -- mirror the scene-test runner hook
        self,
        worker,
        compiled_callables,
        sub_handles,
        case,
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
        output_prefix="",
    ):
        del (
            rounds,
            skip_golden,
            enable_chip_swimlane,
            enable_dump_args,
            enable_pmu,
            enable_dep_gen,
            enable_scope_stats,
            output_prefix,
        )
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        platform = str(worker._config["platform"])  # noqa: SLF001 -- scene-test white-box validation
        assert platform in case["platforms"]
        self._validate_all_ranks_prepare_successor_while_predecessor_active(platform, worker)

    def _validate_all_ranks_prepare_successor_while_predecessor_active(self, st_platform, st_worker):
        if st_platform != "a2a3":
            pytest.skip("multi-rank prepared-state validation requires an a2a3 onboard worker")

        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        worker_indices = (0, 1)
        buffers = []
        tensors = []
        first = None
        second = None
        gates = []
        try:
            for rank in worker_indices:
                gates.append(DeviceGate(st_worker, rank))
            for rank in worker_indices:
                for value in (2.0 + rank, 3.0 + rank, 0.0, 5.0 + rank, 7.0 + rank, 0.0):
                    buffer, tensor = self._tensor_from_host_buffer(st_worker, value)
                    buffers.append(buffer)
                    tensors.append(tensor)

            vector_handle = type(self)._st_chip_handles["vector"]
            vector_signature = type(self)._st_chip_handles["vector_sig"]
            sub_handle = type(self)._st_sub_handles["wait_for_release"]
            config = self._build_config(self.CASES[0]["config"])

            def submit_rank_vectors(orch, run_offset, *, hold_open=False):
                for rank in worker_indices:
                    tensor_offset = rank * 6 + run_offset
                    chip_args = _chip_args(
                        buffers[tensor_offset : tensor_offset + 3],
                        vector_signature,
                        gates[rank].address if hold_open else 0,
                    )
                    orch.submit_next_level(vector_handle, chip_args, config, worker=rank)
                if hold_open:
                    orch.submit_sub(sub_handle)

            first = st_worker.submit(
                st_worker.register(lambda orch, _args, _cfg: submit_rank_vectors(orch, 0, hold_open=True), kind="orch")
            )
            for gate in gates:
                gate.wait_entered()
            assert _SUB_ENTERED.wait(10.0), "the first run's SubTask did not start"

            second = st_worker.submit(
                st_worker.register(lambda orch, _args, _cfg: submit_rank_vectors(orch, 3), kind="orch")
            )
            _wait_for_backend_prepared_successor(
                st_worker, first._run_id, second._run_id, worker_indices=worker_indices
            )

            for gate in gates:
                gate.release()
            _SUB_RELEASE.set()
            first.wait(30.0)
            second.wait(30.0)
            for rank in worker_indices:
                offset = rank * 6
                assert torch.allclose(tensors[offset + 2], tensors[offset] + tensors[offset + 1])
                assert torch.allclose(tensors[offset + 5], tensors[offset + 3] + tensors[offset + 4])
        finally:
            for gate in gates:
                with suppress(Exception):
                    gate.release()
            _SUB_RELEASE.set()
            for handle in (first, second):
                if handle is not None:
                    with suppress(Exception):
                        handle.wait(30.0)
            tensors.clear()
            tensor = None
            if all(handle is None or handle.done for handle in (first, second)):
                for buffer in buffers:
                    buffer.close()
                for gate in gates:
                    gate.close()


@scene_test(level=3, runtime="host_build_graph")
class TestWorkerAsyncWholeRunFifoHbgMultiRank(TestWorkerAsyncWholeRunFifoTmrMultiRank):
    """Apply the original all-rank preparation/FIFO assertions to HBG."""

    CASES = copy.deepcopy(TestWorkerAsyncWholeRunFifoTmrMultiRank.CASES)
    CASES[0]["name"] = "whole_run_fifo_hbg_multi_rank"


@scene_test(level=3, runtime="host_build_graph")
class TestWorkerAsyncRetainedDomainFifoHbgMultiRank(TestWorkerAsyncWholeRunFifoHbgMultiRank):
    """Retained VMM operands keep all-rank preparation and whole-parent FIFO."""

    CASES = copy.deepcopy(TestWorkerAsyncWholeRunFifoHbgMultiRank.CASES)
    CASES[0]["name"] = "retained_domain_fifo_hbg_multi_rank"
    EXPECT_JOINED_LAUNCH = False
    DOMAIN_RANKS = (0, 1)

    def _observe_successor(self, worker, first, second, gates, successor_gates):
        _wait_for_backend_prepared_successor(worker, first._run_id, second._run_id, worker_indices=self.DOMAIN_RANKS)

    def _release_successor(self, domain, gates):
        for gate in gates:
            gate.wait_entered()
        for gate in gates:
            gate.release()

    def _verify_domain_result(self, worker, domain):
        for rank in self.DOMAIN_RANKS:
            for name, expected in (("first_out", 5.0 + 2 * rank), ("second_out", 12.0 + 2 * rank)):
                payload = worker._orch.copy_from_domain(domain, rank, _SIZE * 4, buffer=name)
                actual = torch.frombuffer(bytearray(payload), dtype=torch.float32)
                assert torch.allclose(actual, torch.full((_SIZE,), expected, dtype=torch.float32)), (rank, name)
        domain.release()
        assert domain.freed

    def _validate_all_ranks_prepare_successor_while_predecessor_active(self, st_platform, st_worker):
        assert st_platform == "a2a3"
        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        request = {
            "name": "fifo_retained",
            "members": self.DOMAIN_RANKS,
            "window_size": 6 * _SIZE * 4,
            "buffers": [
                CommBufferSpec(name, "float32", _SIZE, _SIZE * 4)
                for name in ("first_a", "first_b", "first_out", "second_a", "second_b", "second_out")
            ],
            "retain_after_run": True,
        }
        saved = []
        first = None
        second = None
        gates = []
        successor_gates = []
        vector = type(self)._st_chip_handles["vector"]
        signature = type(self)._st_chip_handles["vector_sig"]
        sub = type(self)._st_sub_handles["wait_for_release"]
        config = self._build_config(self.CASES[0]["config"])

        def initialize(orch, _args, _cfg):
            domain = orch.allocate_domain(**request)
            saved.append(domain)
            for rank in self.DOMAIN_RANKS:
                for name, value in zip(
                    ("first_a", "first_b", "first_out", "second_a", "second_b", "second_out"),
                    (2.0 + rank, 3.0 + rank, 0.0, 5.0 + rank, 7.0 + rank, 0.0),
                ):
                    payload = torch.full((_SIZE,), value, dtype=torch.float32).numpy().tobytes()
                    orch.copy_to_domain(domain, rank, payload, buffer=name)

        def vectors(orch, prefix, *, hold_open=False, ungated=False):
            domain = orch.get_or_allocate_domain(**request)
            assert domain is saved[0]
            for rank in self.DOMAIN_RANKS:
                buffers = domain.local_context(rank).buffers
                operands = [buffers[f"{prefix}_{suffix}"] for suffix in ("a", "b", "out")]
                gate_address = 0
                if not ungated:
                    gate_address = (
                        gates[rank].address
                        if hold_open
                        else (successor_gates[rank].address if self.EXPECT_JOINED_LAUNCH else 0)
                    )
                args = _chip_args(operands, signature, gate_address)
                orch.submit_next_level(vector, args, config, worker=rank)
            if hold_open and not self.EXPECT_JOINED_LAUNCH:
                orch.submit_sub(sub)

        try:
            gates.extend(DeviceGate(st_worker, rank) for rank in self.DOMAIN_RANKS)
            if self.EXPECT_JOINED_LAUNCH:
                successor_gates.extend(DeviceGate(st_worker, rank) for rank in self.DOMAIN_RANKS)
            st_worker.run(st_worker.register(initialize, kind="orch"))
            if self.EXPECT_JOINED_LAUNCH:
                st_worker.run(
                    st_worker.register(lambda orch, _args, _cfg: vectors(orch, "first", ungated=True), kind="orch")
                )
            first = st_worker.submit(
                st_worker.register(lambda orch, _args, _cfg: vectors(orch, "first", hold_open=True), kind="orch")
            )
            for gate in gates:
                gate.wait_entered()
            if not self.EXPECT_JOINED_LAUNCH:
                assert _SUB_ENTERED.wait(10.0)
            second = st_worker.submit(
                st_worker.register(lambda orch, _args, _cfg: vectors(orch, "second"), kind="orch")
            )
            self._observe_successor(st_worker, first, second, gates, successor_gates)
            assert not saved[0].released and not saved[0].freed
            for gate in gates:
                gate.release()
            _SUB_RELEASE.set()
            self._release_successor(saved[0], successor_gates)
            for handle in (second, first) if self.EXPECT_JOINED_LAUNCH else (first, second):
                handle.wait(30.0)
            self._verify_domain_result(st_worker, saved[0])
        finally:
            for gate in (*gates, *successor_gates):
                with suppress(Exception):
                    gate.release()
            _SUB_RELEASE.set()
            handles = (first, second)
            for handle in handles:
                if handle is not None:
                    with suppress(Exception):
                        handle.wait(30.0)
            if saved and all(handle is None or handle.done for handle in handles):
                with suppress(Exception):
                    saved[0].release()
                for gate in (*gates, *successor_gates):
                    gate.close()


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestWorkerAsyncRetainedDomainFifoTmrMultiRank(TestWorkerAsyncRetainedDomainFifoHbgMultiRank):
    """Apply the same retained-domain FIFO contract to TMR."""

    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainFifoHbgMultiRank.CASES)
    CASES[0]["name"] = "retained_domain_fifo_tmr_multi_rank"


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestWorkerAsyncRetainedDomainJoinedHbgSingleRank(TestWorkerAsyncRetainedDomainFifoHbgMultiRank):
    """A single-rank domain enqueues a successor behind a gated predecessor."""

    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainFifoHbgMultiRank.CASES)
    CASES[0]["name"] = "retained_domain_joined_hbg_single_rank"
    CASES[0]["config"]["device_count"] = 1
    EXPECT_JOINED_LAUNCH = True
    DOMAIN_RANKS = (0,)

    def _observe_successor(self, worker, first, second, gates, successor_gates):
        _wait_for_joined_successor(worker, first._run_id, second._run_id, worker_indices=self.DOMAIN_RANKS)
        for first_gate, second_gate in zip(gates, successor_gates):
            second_gate._copy(to_device=False, offset=0)  # noqa: SLF001 -- independent test-control storage
            assert ctypes.c_int64.from_buffer(second_gate.host.shm.buf).value == 0
            first_gate.wait_entered()


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestWorkerAsyncRetainedDomainJoinedTmrSingleRank(TestWorkerAsyncRetainedDomainJoinedHbgSingleRank):
    """TMR preserves device ordering and domain lifetime across a native join."""

    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainJoinedHbgSingleRank.CASES)
    CASES[0]["name"] = "retained_domain_joined_tmr_single_rank"


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestWorkerAsyncRetainedDomainJoinedReleaseHbgSingleRank(TestWorkerAsyncRetainedDomainJoinedHbgSingleRank):
    """Revocation retains backing until every joined successor has finished."""

    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainJoinedHbgSingleRank.CASES)
    CASES[0]["name"] = "retained_domain_joined_release_hbg_single_rank"

    def _release_successor(self, domain, gates):
        for gate in gates:
            gate.wait_entered()
        domain.release()
        assert domain.released and not domain.freed
        for gate in gates:
            gate.release()

    def _verify_domain_result(self, worker, domain):
        assert domain.released and domain.freed


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestWorkerAsyncRetainedDomainJoinedReleaseTmrSingleRank(TestWorkerAsyncRetainedDomainJoinedReleaseHbgSingleRank):
    """TMR defers a joined domain's release through the successor fence."""

    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainJoinedReleaseHbgSingleRank.CASES)
    CASES[0]["name"] = "retained_domain_joined_release_tmr_single_rank"


@scene_test(level=3, runtime="host_build_graph")
class TestWorkerAsyncRetainedDomainPeerFenceHbg(TestWorkerAsyncWholeRunFifoHbgMultiRank):
    """A local END cannot authorize overwriting a window its peer still reads."""

    CALLABLE = copy.deepcopy(TestWorkerAsyncWholeRunFifoHbgMultiRank.CALLABLE)
    CALLABLE["callables"] = [CALLABLE["callables"][0]]
    CALLABLE["callables"].append(
        {
            "name": "peer_read",
            "orchestration": {
                "source": "kernels/orchestration/peer_read_orch.cpp",
                "function_name": "aicpu_orchestration_entry",
                "signature": [D.IN, D.OUT],
            },
            "incores": [
                {
                    "func_id": 0,
                    "source": "../../../../../examples/a5/host_mte_domain/kernels/aiv/peer_read.cpp",
                    "core_type": "aiv",
                    "signature": [D.IN, D.OUT],
                }
            ],
        }
    )
    CASES = [
        {
            "name": "retained_domain_peer_fence_hbg",
            "platforms": ["a2a3"],
            "config": {"device_count": 2, "num_sub_workers": 0},
            "params": {},
        }
    ]

    def _validate_all_ranks_prepare_successor_while_predecessor_active(self, st_platform, st_worker):
        assert st_platform == "a2a3"
        request = {
            "name": "peer_fifo",
            "members": (0, 1),
            "window_size": 6 * _SIZE * 4,
            "buffers": [
                CommBufferSpec(name, "float32", _SIZE, _SIZE * 4)
                for name in ("a", "b", "x", "peer_out", "new_a", "new_b")
            ],
            "retain_after_run": True,
        }
        saved = []
        gates = []
        first = second = None
        vector = type(self)._st_chip_handles["vector"]
        vector_signature = type(self)._st_chip_handles["vector_sig"]
        peer_read = type(self)._st_chip_handles["peer_read"]
        config = self._build_config(self.CASES[0]["config"])

        def initialize(orch, _args, _cfg):
            domain = orch.allocate_domain(**request)
            saved.append(domain)
            for rank in (0, 1):
                for name, value in (
                    ("a", 2.0),
                    ("b", 3.0),
                    ("x", 5.0),
                    ("peer_out", 0.0),
                    ("new_a", 5.0),
                    ("new_b", 7.0),
                ):
                    payload = torch.full((_SIZE,), value, dtype=torch.float32).numpy().tobytes()
                    orch.copy_to_domain(domain, rank, payload, buffer=name)

        def submit_writer(orch, domain, names, gate_address):
            buffers = domain.local_context(0).buffers
            args = _chip_args([buffers[name] for name in names], vector_signature, gate_address)
            orch.submit_next_level(vector, args, config, worker=0)

        def predecessor(orch, _args, _cfg):
            domain = orch.get_or_allocate_domain(**request)
            submit_writer(orch, domain, ("a", "b", "x"), gates[0].address)
            context = domain.local_context(1)
            args = TaskArgs()
            args.add_tensor(context.buffers["x"].tensor((_SIZE,), DataType.FLOAT32), TensorArgType.INPUT)
            args.add_tensor(
                context.buffers["peer_out"].tensor((_SIZE,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING
            )
            args.add_scalar(context.device_ctx)
            args.add_scalar(gates[1].address)
            orch.submit_next_level(peer_read, args, config, worker=1)

        def successor(orch, _args, _cfg):
            domain = orch.get_or_allocate_domain(**request)
            submit_writer(orch, domain, ("new_a", "new_b", "x"), 0)

        try:
            gates.extend(DeviceGate(st_worker, rank) for rank in (0, 1))
            st_worker.run(st_worker.register(initialize, kind="orch"))
            first = st_worker.submit(st_worker.register(predecessor, kind="orch"))
            for gate in gates:
                gate.wait_entered()
            local_entry = _wait_for_chip_run_entry(st_worker, 0, first._run_id, _TASK_LAUNCHED)
            gates[0].release()
            _wait_for_chip_run_retirement(local_entry)
            second = st_worker.submit(st_worker.register(successor, kind="orch"))
            # A materialized local front cannot prepare before activation:
            # an earlier dispatch may still arrive ahead of it in this lane.
            _wait_for_chip_run_entry(st_worker, 0, second._run_id, _FRAME_STAGED, disposition=_VALIDATED_ONLY)
            assert not st_worker._orch._run_activation_authorized(second._run_id)
            gates[1].wait_entered()
            gates[1].release()
            second.wait(30.0)
            first.wait(30.0)
            for rank, name, expected in ((1, "peer_out", 5.0), (0, "x", 12.0)):
                payload = st_worker._orch.copy_from_domain(saved[0], rank, _SIZE * 4, buffer=name)
                actual = torch.frombuffer(bytearray(payload), dtype=torch.float32)
                assert torch.equal(actual, torch.full((_SIZE,), expected, dtype=torch.float32)), (rank, name)
            saved[0].release()
            assert saved[0].freed
        finally:
            for gate in gates:
                with suppress(Exception):
                    gate.release()
            handles = (first, second)
            for handle in handles:
                if handle is not None:
                    with suppress(Exception):
                        handle.wait(30.0)
            if saved and all(handle is None or handle.done for handle in handles):
                with suppress(Exception):
                    saved[0].release()
                for gate in gates:
                    gate.close()


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestWorkerAsyncRetainedDomainPeerFenceTmr(TestWorkerAsyncRetainedDomainPeerFenceHbg):
    """TMR keeps a peer's old window contents until its whole parent ends."""

    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainPeerFenceHbg.CASES)
    CASES[0]["name"] = "retained_domain_peer_fence_tmr"


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestWorkerAsyncIndependentDomainsHbg(TestWorkerAsyncRetainedDomainPeerFenceHbg):
    """An independent successor advances while another rank still reads its predecessor."""

    CALLABLE = copy.deepcopy(TestWorkerAsyncRetainedDomainPeerFenceHbg.CALLABLE)
    CALLABLE["callables"][0]["orchestration"]["source"] = "kernels/orchestration/resource_vector_orch.cpp"
    CALLABLE["callables"][0]["orchestration"]["signature"] = [D.IN, D.IN, D.OUT, D.INOUT]
    CALLABLE["callables"][1]["orchestration"]["source"] = "kernels/orchestration/resource_peer_read_orch.cpp"
    CALLABLE["callables"][1]["orchestration"]["signature"] = [D.IN, D.OUT, D.INOUT]
    CASES = copy.deepcopy(TestWorkerAsyncRetainedDomainPeerFenceHbg.CASES)
    CASES[0]["name"] = "independent_domains_hbg"

    def _validate_all_ranks_prepare_successor_while_predecessor_active(self, st_platform, st_worker):
        assert st_platform == "a2a3"
        domains, gates, runs = [], [], []
        config = self._build_config(self.CASES[0]["config"])
        vector = type(self)._st_chip_handles["vector"]
        peer = type(self)._st_chip_handles["peer_read"]

        def initialize(orch, _args, _cfg):
            for slot in range(2):
                domain = orch.allocate_domain(
                    name=f"independent_{slot}",
                    members=(0, 1),
                    window_size=4 * _SIZE * 4,
                    buffers=[CommBufferSpec(name, "float32", _SIZE, _SIZE * 4) for name in ("a", "b", "x", "peer_out")],
                    retain_after_run=True,
                )
                domains.append(domain)
                for rank in (0, 1):
                    for name, value in (("a", 2.0 + 3 * slot), ("b", 3.0 + 4 * slot), ("x", 5.0), ("peer_out", 0.0)):
                        prepared = getattr(self, "_prepared_domain_payloads", None)
                        payload = (
                            prepared[value] if prepared is not None else torch.full((_SIZE,), value).numpy().tobytes()
                        )
                        orch.copy_to_domain(domain, rank, payload, buffer=name)

        def submit(orch, slot, *, ungated=False):
            domain = orch.get_domain(domains[slot].name)
            orch.declare_comm_domains([domain])
            for rank in (0, 1):
                context = domain.local_context(rank)
                gate = gates[slot * 2 + rank]
                args = TaskArgs()
                reading_peer = slot == 0 and rank == 1
                for name, tag in (
                    (("x", TensorArgType.INPUT), ("peer_out", TensorArgType.OUTPUT_EXISTING))
                    if reading_peer
                    else (("a", TensorArgType.INPUT), ("b", TensorArgType.INPUT), ("x", TensorArgType.OUTPUT_EXISTING))
                ):
                    args.add_tensor(context.buffers[name].tensor((_SIZE,), DataType.FLOAT32), tag)
                # The scalar gate pointer aliases this tracked tensor resource.
                args.add_tensor(gate.device.tensor((32,), DataType.INT64), TensorArgType.INOUT)
                if reading_peer:
                    args.add_scalar(context.device_ctx)
                args.add_scalar(0 if ungated else gate.address)
                orch.submit_next_level(peer if reading_peer else vector, args, config, worker=rank)

        try:
            gates.extend(DeviceGate(st_worker, rank) for _slot in range(2) for rank in (0, 1))
            st_worker.run(st_worker.register(initialize, kind="orch"))
            assert domains[0].allocation_id != domains[1].allocation_id
            st_worker.run(st_worker.register(lambda orch, _a, _c: submit(orch, 1, ungated=True), kind="orch"))
            for rank in (0, 1):
                st_worker._orch.copy_to_domain(domains[1], rank, bytes(_SIZE * 4), buffer="x")
            runs.append(st_worker.submit(st_worker.register(lambda orch, _a, _c: submit(orch, 0), kind="orch")))
            for gate in gates[:2]:
                gate.wait_entered()
            runs.append(st_worker.submit(st_worker.register(lambda orch, _a, _c: submit(orch, 1), kind="orch")))
            _wait_for_joined_successor(st_worker, runs[0]._run_id, runs[1]._run_id, worker_indices=(0, 1))
            gates[0].release()
            gates[2].wait_entered()
            gates[1].wait_entered()
            assert not runs[0].done
            gates[2].release()
            gates[1].release()
            gates[3].wait_entered()
            gates[3].release()
            for run in runs:
                run.wait(30.0)
            for domain, rank, name, expected in (
                (domains[0], 1, "peer_out", 5.0),
                (domains[1], 0, "x", 12.0),
                (domains[1], 1, "x", 12.0),
            ):
                payload = st_worker._orch.copy_from_domain(domain, rank, _SIZE * 4, buffer=name)
                actual = torch.frombuffer(bytearray(payload), dtype=torch.float32)
                assert torch.equal(actual, torch.full((_SIZE,), expected)), (rank, name)
        finally:
            for gate in gates:
                with suppress(Exception):
                    gate.release()
            for run in runs:
                with suppress(Exception):
                    run.wait(30.0)
            if all(run.done for run in runs):
                for domain in domains:
                    domain.release()
                    assert domain.freed
                for gate in gates:
                    gate.close()


@scene_test(level=3, runtime="tensormap_and_ringbuffer", automatic_admission=True)
class TestWorkerAsyncIndependentDomainsTmr(TestWorkerAsyncIndependentDomainsHbg):
    """TMR enqueues independent domains while preserving skewed peer reads."""

    CASES = copy.deepcopy(TestWorkerAsyncIndependentDomainsHbg.CASES)
    CASES[0]["name"] = "independent_domains_tmr"


@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestWorkerAsyncSameDomainHeldTmr(SceneTestCase):
    """Device submission can precede the full success decision for a shared window."""

    CALLABLE = {"callables": [copy.deepcopy(TestWorkerAsyncIndependentDomainsHbg.CALLABLE["callables"][0])]}
    CASES = [
        {
            "name": f"same_domain_held_{'host_' if host_operand else ''}{decision}_tmr",
            "platforms": ["a2a3"],
            "config": {"device_count": 2, "num_sub_workers": 0},
            "params": {"cancel": decision == "cancel", "host_operand": host_operand},
        }
        for host_operand in (False, True)
        for decision in ("go", "cancel")
    ]

    @staticmethod
    def _payload(value):
        return torch.full((_SIZE,), value, dtype=torch.float32).numpy().tobytes()

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        cancel = case["params"]["cancel"]
        host_operand = case["params"]["host_operand"]
        ranks = (0, 1)
        nbytes = _SIZE * 4
        config = self._build_config(case["config"])
        domains, gates, outputs, runs, entries = [], [], [], [], []
        host = worker.create_buffer(nbytes)
        sentinel = self._payload(0.0)

        def initialize(orch, _args, _cfg):
            names = ("a", "x") if host_operand else ("a", "b", "x")
            domain = orch.allocate_domain(
                name="held",
                members=ranks,
                window_size=len(names) * nbytes,
                buffers=[CommBufferSpec(name, "float32", _SIZE, nbytes) for name in names],
                retain_after_run=True,
            )
            domains.append(domain)
            for rank in ranks:
                orch.copy_to_domain(domain, rank, self._payload(2.0 + rank), buffer="a")
                if not host_operand:
                    orch.copy_to_domain(domain, rank, self._payload(3.0), buffer="b")
                    continue
                # A2/A3 MTE maps only the local Host window. Give each rank its own operand.
                operand = orch.allocate_domain(
                    name=f"host_{rank}",
                    members=(rank,),
                    window_size=nbytes,
                    buffers=[CommBufferSpec("b", "float32", _SIZE, nbytes)],
                    memory_source=AddressSpace.HOST,
                    retain_after_run=True,
                )
                domains.append(operand)
                operand.member(0).buffers["b"].shm.buf[:nbytes] = self._payload(3.0)

        def submit(orch, successor):
            domain = orch.get_domain("held")
            assert domain is domains[0]
            orch.declare_comm_domains(domains)
            for rank in ranks:
                gate = gates[2 * int(successor) + rank]
                buffers = domain.local_context(rank).buffers
                args = TaskArgs()
                b = domains[1 + rank].member(0).buffers["b"] if host_operand else buffers["b"]
                for source in (buffers["x" if successor else "a"], b):
                    args.add_tensor(source.tensor((_SIZE,), DataType.FLOAT32), TensorArgType.INPUT)
                out = outputs[rank] if successor else buffers["x"]
                args.add_tensor(out.tensor((_SIZE,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
                args.add_tensor(gate.device.tensor((32,), DataType.INT64), TensorArgType.INOUT)
                args.add_scalar(gate.address)
                orch.submit_next_level(compiled_callables["vector"], args, config, worker=rank)

        def check_output(rank, executions):
            # Only the test-owned sentinel and gate are read outside the ordinary admission fence.
            assert gates[2 + rank].entry_count() == executions, rank
            worker._worker.copy_from(rank, host.to_descriptor(), outputs[rank].to_descriptor(), nbytes, 0, 0)
            expected = self._payload(8.0 + rank) if executions else sentinel
            assert bytes(host.shm.buf[:nbytes]) == expected, rank

        def release_host_operands():
            for operand in domains[1:]:
                operand.release()
                assert operand.released and not operand.freed

        def complete(error):
            assert error is None
            for rank in ranks:
                check_output(rank, 0)
            if cancel:
                raise RuntimeError("injected completion failure")

        try:
            gates.extend(DeviceGate(worker, rank) for _ in range(2) for rank in ranks)
            host.shm.buf[:nbytes] = sentinel
            for rank in ranks:
                outputs.append(worker.device_memory(worker_id=rank).malloc(nbytes))
                worker.copy_to(outputs[rank], host, nbytes=nbytes)
                gates[2 + rank].release()
            worker.run(worker.register(initialize, kind="orch"))
            first = worker.submit(
                worker.register(lambda orch, *_: submit(orch, False), kind="orch"), completion_callback=complete
            )
            runs.append(first)
            for gate in gates[:2]:
                gate.wait_entered()
            second = worker.submit(
                worker.register(lambda orch, *_: submit(orch, True), kind="orch"), success_predecessor=first
            )
            runs.append(second)
            for rank in ranks:
                entries.append(_wait_for_chip_run_entry(worker, rank, second._run_id, _FRAME_STAGED, held=True))
                check_output(rank, 0)
            assert not first.done
            release_host_operands()
            for gate in gates[:2]:
                gate.wait_entered()
                gate.release()
            if cancel:
                with pytest.raises(RuntimeError, match="injected completion failure"):
                    first.result(timeout=30)
                with pytest.raises(RuntimeError, match="predecessor failed"):
                    second.result(timeout=30)
            else:
                first.result(timeout=30)
                second.result(timeout=30)
            for rank in ranks:
                _wait_for_chip_run_retirement(entries[rank])
                check_output(rank, 0 if cancel else 1)
            domains[0].release()
            assert all(domain.freed for domain in domains)
        finally:
            for gate in gates[:2]:
                with suppress(Exception):
                    gate.release()
            for run in runs:
                with suppress(Exception):
                    run.wait(30.0)
            if all(run.finalized for run in runs):
                for domain in domains:
                    if not domain.released:
                        domain.release()
                for rank, output in enumerate(outputs):
                    worker.device_memory(worker_id=rank).free(output)
                for gate in gates:
                    gate.close()
            host.close()


if __name__ == "__main__":
    with device_gate_environment():
        SceneTestCase.run_module(__name__)
