#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Default-admission scenes shared by the four onboard program backends.

The finite workload widens the observation window; only coherent mailbox identities,
native admission observations and device execution intervals establish ordering.
"""

import contextlib
import copy
import ctypes
import importlib
import sys
import threading
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest
import torch
from simpler.task_interface import (
    MAILBOX_RUN_ENTRY_STRIDE,
    MAILBOX_RUN_ENTRY_TABLE_OFFSET,
    DataType,
    TaskArgs,
    TensorArgType,
    TensorTransfer,
    mailbox_run_entry_count,
)
from simpler.worker import (
    _IDLE,
    _OFF_ENTRY_ADMISSIBLE_SETS,
    _OFF_ENTRY_GENERATION,
    _TASK_ACCEPTED,
    _TASK_DONE,
    _TASK_ENDED,
    _TASK_FAILED,
    _TASK_LAUNCHED,
    _mailbox_load_i32,
    _mailbox_load_u64,
)

from simpler_setup import SceneTestCase
from simpler_setup.scene_test import build_output_prefix
from tests.st import early_enqueue_evidence as evidence
from tests.st.a2a3.host_build_graph.early_enqueue import test_early_enqueue as mailbox
from tests.st.a2a3.host_build_graph.worker_async_fifo.test_worker_async_fifo import (
    _SUB_ENTERED,
    _SUB_RELEASE,
    _wait_for_release,
)
from tests.st.a2a3.tensormap_and_ringbuffer.early_enqueue import test_early_enqueue as stream_evidence

_SIZE = 128 * 128
_TIMEOUT = 60.0
_SPIN = 100_000_000
_ROUNDS = 24  # Workload length, never an admission or resource-set request.


def callable_spec(arch, runtime):
    module = importlib.import_module(f"tests.st.{arch}.{runtime}.early_enqueue.test_early_enqueue")
    spec = copy.deepcopy(module._CALLABLES)
    for entry in spec["callables"]:
        for item in [entry["orchestration"], *entry["incores"]]:
            item["source"] = str((Path(module.__file__).parent / item["source"]).resolve())
    if runtime == "host_build_graph":
        spec["callables"].append(
            {
                "name": "reported_fatal",
                "orchestration": {
                    "source": str(Path(__file__).with_name("automatic_reported_fatal.cpp")),
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [],
                },
                "incores": [],
            }
        )
    spec["callables"].append({"name": "hold_open", "callable": _wait_for_release})
    return spec


def until(predicate, label, timeout=_TIMEOUT):
    deadline = time.monotonic() + timeout
    cadence = threading.Event()
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        cadence.wait(0.001)
    raise AssertionError(f"timed out observing {label}")


@contextlib.contextmanager
def entries(worker, endpoint=0):
    grant = int(worker._chip_run_resource_set_counts[endpoint])
    mapping = worker._chip_shms[endpoint].buf
    assert mapping is not None
    address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    views = []
    try:
        for index in range(mailbox_run_entry_count(grant)):
            offset = MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE
            views.append((address + offset, mapping[offset : offset + MAILBOX_RUN_ENTRY_STRIDE]))
        yield views
    finally:
        for _, view in views:
            view.release()


def snapshot(views):
    before = [_mailbox_load_u64(a + _OFF_ENTRY_GENERATION) for a, _ in views]
    states = mailbox._coherent_snapshot(views)
    capacities = [_mailbox_load_i32(a + _OFF_ENTRY_ADMISSIBLE_SETS) for a, _ in views]
    stable_states = states == mailbox._coherent_snapshot(views)
    stable_capacities = capacities == [_mailbox_load_i32(a + _OFF_ENTRY_ADMISSIBLE_SETS) for a, _ in views]
    after = [_mailbox_load_u64(a + _OFF_ENTRY_GENERATION) for a, _ in views]
    if states is None or before != after or not stable_states or not stable_capacities:
        return []
    return [
        (identity, state, accepted, generation, capacity)
        for (identity, state, accepted), generation, capacity in zip(states, after, capacities)
    ]


def completed_capacity(row, run_id):
    identity, state, accepted, generation, capacity = row
    # The parent consumes DONE and releases the entry before the whole run
    # retires. Its even generation preserves this dispatch's terminal report;
    # an odd IDLE entry is newly allocated and may still carry an old capacity.
    terminal = state == _TASK_DONE or (state == _IDLE and generation > 0 and generation % 2 == 0)
    return identity.run_id == run_id and accepted == _TASK_ACCEPTED and terminal and capacity > 1


class NativeRunTrace(evidence.RunTrace):
    """Join mailbox lease identities to actual native invocations, including retries."""

    def __init__(self, worker):
        super().__init__(worker)
        self.invocations = {}

    def _note_identity(self, pid, span):
        super()._note_identity(pid, span)
        attributes = evidence._attributes(span)
        key = tuple(int(attributes[name]) for name in ("dispatch_id", "slot_id", "generation"))
        assert span.inv > 0 and key[2] > 0, attributes
        self.invocations.setdefault(key, set()).add((pid, span.inv))


class Observe:
    def __init__(self, worker, views):
        self.views = views
        self.case_runs = mailbox._CaseRuns(views)
        self.trace = NativeRunTrace(worker)
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.windows = set()
        self.by_slot = {}
        self.accepted = set()
        self.completed_identities = set()
        self.failed_identities = set()
        self.mapping_hold = views[0][1][0:1]
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        try:
            while not self.stop.is_set():
                rows = snapshot(self.views)
                self.case_runs.note([(r[0], r[1], r[2]) for r in rows])
                own_rows = [r for r in rows if mailbox._run_key(r[0]) in self.case_runs]
                active_ids = [r[0].dispatch_id for r in own_rows if r[1] == _TASK_LAUNCHED]
                done_ids = [r[0].dispatch_id for r in own_rows if r[1] == _TASK_DONE]
                if active_ids and done_ids:
                    assert max(done_ids) < min(active_ids), "endpoint completion overtook FIFO order"
                launched = []
                for identity, state, accepted, generation, _ in rows:
                    key = mailbox._run_key(identity)
                    if key is None or key not in self.case_runs:
                        continue
                    # Releasing a terminal entry advances its odd ownership
                    # generation once. It still names that exact accepted lease.
                    entry_identity = (tuple(identity), generation if generation % 2 else generation - 1)
                    if state == _TASK_FAILED and generation > 0:
                        # Failure is not physical proof. It ends only the test's
                        # barrier so the original strong wait can report it.
                        self.failed_identities.add(entry_identity)
                    elif (
                        accepted == _TASK_ACCEPTED
                        and generation > 0
                        and (
                            (state == _TASK_ENDED and generation % 2 == 1)
                            or state == _TASK_DONE
                            or (state == _IDLE and generation > 0 and generation % 2 == 0)
                        )
                    ):
                        self.completed_identities.add(entry_identity)
                    if state == _TASK_LAUNCHED and accepted == _TASK_ACCEPTED:
                        assert generation % 2 == 1 and identity.generation > 0
                        full = (*key, identity.generation)
                        launched.append(full)
                        self.accepted.add(full)
                        history = self.by_slot.setdefault(key[1], [])
                        if not history or history[-1] != full:
                            history.append(full)
                if launched:
                    self.windows.add(tuple(sorted(launched)))
                self.ready.set()
                self.stop.wait(0.001)
        except BaseException as error:  # noqa: BLE001 -- relayed after the reader stops
            self.error = error
            self.ready.set()

    def __enter__(self):
        self.thread.start()
        if not self.ready.wait(_TIMEOUT):
            self.__exit__()
            raise AssertionError("mailbox reader did not start")
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(_TIMEOUT)
        assert not self.thread.is_alive(), "mailbox reader did not stop; its mapping export is retained"
        self.mapping_hold.release()
        if self.error:
            raise self.error

    def assert_refilled(self):
        wide = [window for window in self.windows if len(window) >= 3]
        assert len(wide) >= 2, f"no sustained third-set use: {self.windows}"
        assert len({max(row[0] for row in window) for window in wide}) >= 2
        assert any(len(history) >= 2 for history in self.by_slot.values()), self.by_slot
        for history in self.by_slot.values():
            assert [row[0] for row in history] == sorted({row[0] for row in history}), history
            assert len({row[2] for row in history}) == len(history), history
        records = []

        def native_identities():
            records.extend(self.trace.take())
            return self.accepted <= self.trace.invocations.keys()

        until(native_identities, "native invocations for every sampled accepted lease generation")

        def joined():
            records.extend(self.trace.take())
            # A failed prepare can emit its identity before the successful retry
            # span arrives. Include newly read attempts, never freeze that set.
            accepted = {(pid, row[0], row[1], inv) for row in self.accepted for pid, inv in self.trace.invocations[row]}
            assert len({(pid, inv) for pid, _, _, inv in accepted}) == len(accepted), self.trace.invocations
            return [
                r
                for r in records
                if r.get("observed")
                and r.get("unfired")
                and r["query_rc"] == 0
                and (r["pid"], *r["successor"], r["inv"]) in accepted
                and (r["pid"], *r["predecessor"], r["predecessor_inv"]) in accepted
            ]

        accepted_records = until(joined, "an accepted successor enqueued before its named predecessor completed")

        def ordered():
            records.extend(self.trace.take())
            pairs = self.trace.ordered_pairs(accepted_records, self.case_runs)
            return pairs and pairs == evidence.established_pairs(accepted_records, self.case_runs)

        assert until(ordered, "device execution order for the observed joined identities")


@pytest.mark.usefixtures("device_strace")
class AutomaticAdmissionScene(SceneTestCase):
    """One fresh Worker per scene, with the cold observation preceding every warm one."""

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        self.test_run(case["platforms"][0], worker)

    def host(self, worker, value):
        buffer = worker.create_buffer(_SIZE * torch.float32.itemsize)
        tensor = torch.frombuffer(buffer.shm.buf, dtype=torch.float32, count=_SIZE)
        tensor.fill_(value)
        return buffer, tensor

    def group(self, worker, value=2.0):
        pairs = [self.host(worker, v) for v in (value, 0.5, 0.0)]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def expected(self, value):
        # The HBG graph adds 512 device operands and one host scalar; the TMR
        # chain adds 64 device operands. Every scene supplies the operand 0.5.
        return value + (256.5 if self._st_runtime == "host_build_graph" else 32.0)

    def submit(self, worker, buffers, *, endpoint=0, spin=_SPIN, hold=False, entered=None, name="vector"):
        config = self._build_config({}, output_prefix=self.prefix)
        handle = type(self)._st_chip_handles[name]

        def graph(orch, _args, _config):
            if entered:
                entered.set()
            args = TaskArgs()
            for buffer, direction in zip(
                buffers, [TensorArgType.INPUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING]
            ):
                args.add_tensor(buffer.tensor((_SIZE,), DataType.FLOAT32), direction)
            if self._st_runtime == "host_build_graph" and name != "reported_fatal":
                args.add_tensor(
                    buffers[1].tensor((_SIZE,), DataType.FLOAT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE
                )
            if name != "reported_fatal" or self._st_runtime == "tensormap_and_ringbuffer":
                args.add_scalar(spin)
            orch.submit_next_level(handle, args, config, worker=endpoint)
            if hold:
                orch.submit_sub(type(self)._st_sub_handles["hold_open"])

        return worker.submit(worker.register(graph, kind="orch"))

    def assert_mode(self, worker, platform):
        assert platform in ("a2a3", "a5")
        assert worker._automatic_admission_requested
        assert "workspace_budget_bytes" not in worker._config
        assert 1 <= worker._orch._o._admissible_depth <= min(worker._chip_run_resource_set_counts)

    def cold(self, worker):
        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        buffers, tensors = self.group(worker)
        second_buffers, second_tensors = self.group(worker, 7.0)
        handles = []
        result = {}
        entered = threading.Event()
        thread = None
        try:
            first = self.submit(worker, buffers, spin=0, hold=True)
            handles.append(first)
            assert _SUB_ENTERED.wait(_TIMEOUT)
            with entries(worker) as views:
                rows = until(
                    lambda: [r for r in snapshot(views) if completed_capacity(r, first._run_id)],
                    "chip completion capacity",
                )
                assert not first.done, "chip completion incorrectly retired the whole logical run"
                assert {r[0].slot_id for r in rows} == {0}

                def submit_second():
                    try:
                        result["handle"] = self.submit(worker, second_buffers, spin=0, entered=entered)
                    except BaseException as error:  # noqa: BLE001 -- rethrown after join
                        result["error"] = error

                thread = threading.Thread(target=submit_second, daemon=True)
                thread.start()
                assert entered.wait(_TIMEOUT), "cold successor could not enter while the first run was held"
                assert not first.done
                _SUB_RELEASE.set()
                first.wait(_TIMEOUT)
                thread.join(_TIMEOUT)
                assert not thread.is_alive()
                if "error" in result:
                    raise result["error"]
                handles.append(result["handle"])
                assert entered.is_set()
                handles[-1].wait(_TIMEOUT)
            torch.testing.assert_close(tensors[2], torch.full_like(tensors[2], self.expected(2.0)))
            torch.testing.assert_close(second_tensors[2], torch.full_like(second_tensors[2], self.expected(7.0)))
        finally:
            _SUB_RELEASE.set()
            if thread:
                thread.join(_TIMEOUT)
                assert not thread.is_alive()
            for handle in {*handles, *([result["handle"]] if "handle" in result else [])}:
                handle.wait(_TIMEOUT)

    def sequential(self, worker):
        samples = []
        with entries(worker) as views:
            for value in range(4):
                buffers, tensors = self.group(worker, float(value))
                handle = self.submit(worker, buffers, spin=0)
                run_id = handle._run_id
                handle.wait(_TIMEOUT)
                rows = [r for r in snapshot(views) if r[0].run_id == run_id]
                assert rows and {r[0].slot_id for r in rows} == {0}, rows
                samples.append(max(r[4] for r in rows))
                torch.testing.assert_close(tensors[2], torch.full_like(tensors[2], self.expected(value)))
        assert len(set(samples)) == 1, f"sequential calls grew capacity by call count: {samples}"

    def refill(self, worker):
        handles, keepalive = [], []
        submitted = {}
        with entries(worker) as views, Observe(worker, views) as observer:
            try:
                for index in range(_ROUNDS):
                    buffers, tensors = self.group(worker, float(index))
                    keepalive.append((buffers, tensors))
                    handles.append(self.submit(worker, buffers))
                    run_id = handles[-1]._run_id
                    accepted = until(
                        lambda: next(
                            (
                                r
                                for r in snapshot(views)
                                if r[0].run_id == run_id
                                and r[1] in (_TASK_LAUNCHED, _TASK_ENDED, _TASK_DONE)
                                and r[2] == _TASK_ACCEPTED
                            ),
                            None,
                        ),
                        "owned HOST inputs after native acceptance",
                    )
                    generation = accepted[3]
                    lease = (tuple(accepted[0]), generation if generation % 2 else generation - 1)
                    submitted[lease] = handles[-1]
                    # submit returns after Python graph construction. Accepted LAUNCHED
                    # proves native materialization and input copy have completed.
                    tensors[0].fill_(-999)
                    tensors[1].fill_(-999)
                    # Drain each half before reusing its slots. A cold grant can
                    # accommodate this entire workload without a single reuse.
                    if index + 1 in (_ROUNDS // 2, _ROUNDS):
                        # Program can publish DONE inline and the parent can reuse
                        # the entry between samples. The original L3 handle retains
                        # that run's terminal status. wait() still checks the result.
                        until(
                            lambda: not observer.failed_identities.isdisjoint(submitted)
                            or all(
                                key in observer.completed_identities or handle.done for key, handle in submitted.items()
                            ),
                            "completion of the accepted refill wave before waiting for results",
                        )
                        for handle in handles:
                            handle.wait(_TIMEOUT)
                        submitted.clear()
                for index, (_, tensors) in enumerate(keepalive):
                    expected = self.expected(index)
                    torch.testing.assert_close(tensors[2].clone(), torch.full_like(tensors[2], expected))
            except Exception:
                # Diagnostics cannot replace the original error or interrupt mandatory cleanup.
                with contextlib.suppress(Exception):
                    print(
                        "automatic refill failure:\n" + stream_evidence._log_window_text(observer.trace),
                        file=sys.stderr,
                    )
                    print(
                        f"runs={observer.case_runs.sorted_keys()} accepted={sorted(observer.accepted)} "
                        f"windows={sorted(observer.windows)} slots={observer.by_slot}",
                        file=sys.stderr,
                    )
                raise
            finally:
                for _, tensors in keepalive:
                    tensors.clear()
                for handle in handles:
                    handle.wait(_TIMEOUT)
        observer.assert_refilled()

    def device_chain(self, worker):
        host_input = self.host(worker, 2.0)[0]
        control = self.host(worker, 0.5)[0]
        readback, tensor = self.host(worker, 0.0)
        memory = worker.device_memory(worker_id=0)
        device = [memory.malloc(host_input.nbytes) for _ in range(_ROUNDS + 2)]
        handles, tensors = [], []
        try:
            worker.copy_to(device[0], host_input)
            operand = control
            if self._st_runtime == "tensormap_and_ringbuffer":
                worker.copy_to(device[-1], control)
                operand = device[-1]
            with entries(worker) as views, Observe(worker, views) as observer:
                try:
                    for source, target in zip(device[:_ROUNDS], device[1 : _ROUNDS + 1]):
                        handles.append(self.submit(worker, [source, operand, target]))
                        if len(handles) == _ROUNDS // 2:
                            # The second half consumes the first half's DEVICE result
                            # and can reuse slots released by those completed runs.
                            handles[-1].wait(_TIMEOUT)
                    last_run = handles[-1]._run_id
                    until(
                        lambda: any(
                            r[0].run_id == last_run and r[1] == _TASK_LAUNCHED and r[2] == _TASK_ACCEPTED
                            for r in snapshot(views)
                        ),
                        "last DEVICE consumer",
                    )
                    with pytest.raises(RuntimeError, match="still referenced by an in-flight"):
                        memory.free(device[_ROUNDS - 1])
                    for handle in handles:
                        handle.wait(_TIMEOUT)
                finally:
                    for handle in handles:
                        handle.wait(_TIMEOUT)
            worker.copy_from(readback, device[_ROUNDS])
            torch.testing.assert_close(tensor.clone(), torch.full_like(tensor, 2.0 + _ROUNDS * self.expected(0)))
            # A TMR run that used only DEVICE args proved no private staging bytes.
            # Reuse its slots with HOST demand and validate the new input copies.
            buffers, tensors = self.group(worker, 17.0)
            self.submit(worker, buffers, spin=0).wait(_TIMEOUT)
            torch.testing.assert_close(tensors[2].clone(), torch.full_like(tensors[2], self.expected(17.0)))
            observer.assert_refilled()
        finally:
            del tensor
            tensors.clear()
            for handle in handles:
                handle.wait(_TIMEOUT)
            for buffer in device:
                memory.free(buffer)

    def error_and_close(self, worker):
        buffers, tensors = self.group(worker, 19.0)
        good, failure = None, None
        tmr = self._st_runtime == "tensormap_and_ringbuffer"
        trace = evidence.RunTrace(worker)
        good_error, failure_error = None, None
        cleanup_errors = []
        with contextlib.ExitStack() as exports, entries(worker) as views:
            # A retained run error can keep this frame alive through its traceback.
            exports.callback(tensors.clear)
            case_runs = mailbox._CaseRuns(views)
            try:
                good = self.submit(worker, buffers)
                good_id = good._run_id
                until(
                    lambda: any(
                        r[0].run_id == good_id and r[1] == _TASK_LAUNCHED and r[2] == _TASK_ACCEPTED
                        for r in snapshot(views)
                    ),
                    "good predecessor launched",
                )
                bad_buffers, bad_tensors = self.group(worker)
                exports.callback(bad_tensors.clear)
                if self._st_runtime == "host_build_graph":
                    # The HBG callback reports its failure before device launch.
                    with pytest.raises(RuntimeError):
                        failure = self.submit(worker, [], name="reported_fatal", spin=0)
                        failure.wait(_TIMEOUT)
                else:
                    failure = self.submit(worker, bad_buffers, name="reported_fatal", spin=0)
                    failure_id = failure._run_id
                    with pytest.raises(RuntimeError) as observed:
                        failure.wait(_TIMEOUT)
                    failure_error = str(observed.value)
                try:
                    good.wait(_TIMEOUT)
                except RuntimeError as error:
                    if not tmr:
                        raise
                    good_error = str(error)
                if not tmr:
                    torch.testing.assert_close(tensors[2], torch.full_like(tensors[2], self.expected(19.0)))
                rows = snapshot(views)
                case_runs.note([(r[0], r[1], r[2]) for r in rows])
                if tmr:
                    assert failure is not None
                    identities = {r[0].run_id: mailbox._run_key(r[0]) for r in rows}
                    pair = (identities[good_id], identities[failure_id])
                    records = []
                    # A stopped Context can fail a peer. Tie any propagated
                    # error to this pair's original SDK failure.
                    good_outcome = (None, None, good_error)
                    if good_error is None:
                        good_outcome = (tensors[2].clone(), torch.full_like(tensors[2], self.expected(19.0)), None)
                    stream_evidence._assert_stream_observations(
                        trace,
                        worker._chip_pids[0],
                        case_runs,
                        [good_outcome, (None, None, failure_error)],
                        records,
                        "automatic admission queued stream failure",
                    )

                    def joined_failure():
                        records.extend(trace.take())
                        return pair in trace.joined_pairs(records, case_runs, worker._chip_pids[0])

                    assert until(joined_failure, "this failing successor joined behind its successful predecessor")
            finally:
                if good:
                    try:
                        good.wait(_TIMEOUT)
                    except RuntimeError as error:
                        if not tmr:
                            raise
                        cleanup_errors.append(str(error))
                if failure:
                    try:
                        failure.wait(_TIMEOUT)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
        if tmr:
            assert all(error in (good_error, failure_error) for error in cleanup_errors), cleanup_errors
        # Fatal reporting can poison the endpoint; outstanding-close has its own fresh scene.

    def test_run(self, st_platform, st_worker):
        self.assert_mode(st_worker, st_platform)
        self.prefix = str(build_output_prefix("automatic_admission"))
        try:
            self.cold(st_worker)
            self.sequential(st_worker)
            self.refill(st_worker)
            self.error_and_close(st_worker)
        finally:
            _SUB_RELEASE.set()
            st_worker.close()


class AutomaticDeviceDemandScene(AutomaticAdmissionScene):
    def test_run(self, st_platform, st_worker):
        self.assert_mode(st_worker, st_platform)
        self.prefix = str(build_output_prefix("automatic_device_demand"))
        try:
            self.device_chain(st_worker)
            self.refill(st_worker)
        finally:
            st_worker.close()


class AutomaticOutstandingCloseScene(AutomaticAdmissionScene):
    def test_run(self, st_platform, st_worker):
        self.assert_mode(st_worker, st_platform)
        self.prefix = str(build_output_prefix("automatic_outstanding_close"))
        handles = []
        with contextlib.ExitStack() as readers:
            outputs = []
            try:
                for index in range(8):
                    buffers, tensors = self.group(st_worker, float(index))
                    # This separate mapping survives the Worker's close/unlink.
                    # Drop every tensor over the owner's mapping before teardown.
                    assert buffers[2].shm is not None
                    output = SharedMemory(name=buffers[2].shm.name, create=False)
                    readers.callback(output.close)
                    outputs.append(output)
                    del tensors
                    handles.append(self.submit(st_worker, buffers))
                with entries(st_worker) as views:
                    until(
                        lambda: any(r[1] == _TASK_LAUNCHED and r[2] == _TASK_ACCEPTED for r in snapshot(views)),
                        "outstanding accepted device work before close",
                    )
                assert st_worker._accepted_run_handles
                st_worker.close()
                for handle in handles:
                    handle.wait(_TIMEOUT)
                for index, output in enumerate(outputs):
                    # Clone from the independent mapping; no tensor view outlives it.
                    actual = torch.frombuffer(output.buf, dtype=torch.float32, count=_SIZE).clone()
                    torch.testing.assert_close(actual, torch.full_like(actual, self.expected(index)))
            finally:
                st_worker.close()


class AutomaticTwoEndpointScene(AutomaticAdmissionScene):
    def test_run(self, st_platform, st_worker):
        self.assert_mode(st_worker, st_platform)
        assert len(st_worker._chip_shms) == 2
        self.prefix = str(build_output_prefix("automatic_two_endpoint_fold"))
        groups = [self.group(st_worker, value) for value in (2.0, 7.0)]
        config = self._build_config({}, output_prefix=self.prefix)
        _SUB_ENTERED.clear()
        _SUB_RELEASE.clear()
        thread = None
        pending = []
        errors = []

        def graph(orch, _args, _config):
            for endpoint, (buffers, _) in enumerate(groups):
                args = TaskArgs()
                for buffer, direction in zip(
                    buffers, [TensorArgType.INPUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING]
                ):
                    args.add_tensor(buffer.tensor((_SIZE,), DataType.FLOAT32), direction)
                if self._st_runtime == "host_build_graph":
                    args.add_tensor(
                        buffers[1].tensor((_SIZE,), DataType.FLOAT32), TensorArgType.INPUT, transfer=TensorTransfer.NONE
                    )
                args.add_scalar(0 if endpoint == 0 else _SPIN * 2)
                orch.submit_next_level(type(self)._st_chip_handles["vector"], args, config, worker=endpoint)

        def hold_graph(orch, _args, _config):
            orch.submit_sub(type(self)._st_sub_handles["hold_open"])

        def fill_capacity(count):
            try:
                hold_graph_entry = st_worker.register(hold_graph, kind="orch")
                for _ in range(count + 1):
                    pending.append(st_worker.submit(hold_graph_entry))
            except BaseException as error:  # noqa: BLE001 -- relayed after join
                errors.append(error)

        try:
            with entries(st_worker, 0) as fast, entries(st_worker, 1) as slow:
                first = st_worker.submit(st_worker.register(graph, kind="orch"))
                run_id = first._run_id

                def asymmetric_completion():
                    fast_before = snapshot(fast)
                    slow_rows = snapshot(slow)
                    if fast_before != snapshot(fast):
                        return False
                    return any(completed_capacity(r, run_id) for r in fast_before) and any(
                        r[0].run_id == run_id and r[1] == _TASK_LAUNCHED and r[2] == _TASK_ACCEPTED for r in slow_rows
                    )

                until(asymmetric_completion, "fast endpoint complete while slow endpoint holds the same logical run")
                first.wait(_TIMEOUT)
                capacities = [max(r[4] for r in snapshot(v) if r[0].run_id == run_id) for v in (fast, slow)]
                folded = min(capacities)
                assert folded > 1

                # Hold whole runs in the FIFO so the next submission exposes the
                # bound applied when both endpoints reported at retirement.
                thread = threading.Thread(target=fill_capacity, args=(folded,), daemon=True)
                thread.start()
                assert _SUB_ENTERED.wait(_TIMEOUT)
                until(
                    lambda: st_worker._orch._o._begin_run_waiter_count_for_test() == 1,
                    "native admission waiter at folded endpoint capacity",
                )
                assert len(pending) == folded, capacities
                _SUB_RELEASE.set()
                thread.join(_TIMEOUT)
                assert not thread.is_alive()
                if errors:
                    raise errors[0]
                assert len(pending) == folded + 1
                for handle in pending:
                    handle.wait(_TIMEOUT)
                for index, (_, tensors) in enumerate(groups):
                    torch.testing.assert_close(
                        tensors[2], torch.full_like(tensors[2], self.expected((2.0, 7.0)[index]))
                    )
        finally:
            _SUB_RELEASE.set()
            try:
                if thread:
                    thread.join(_TIMEOUT)
                    assert not thread.is_alive()
            finally:
                for _, tensors in groups:
                    tensors.clear()
                st_worker.close()
