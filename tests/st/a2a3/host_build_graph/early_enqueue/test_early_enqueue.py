#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Onboard validation for early enqueue on the public ``Worker.submit`` route.

The backend can enqueue a successor while its predecessor executes. The following
observations belong to the submitted runs.

  admitted   two mailbox frames hold two *different* runs, both TASK_LAUNCHED with both sticky
             acceptance words set.
  ordered    for a named (predecessor, successor) pair, the successor's native submission
             *completed* and the identified predecessor's whole-operator boundary was still
             unfired. That places the completed enqueue before the predecessor's completion,
             which no host-side state can: a frame stays TASK_LAUNCHED after the device has
             finished — the child publishes that word and `continue`s — and a run's output only
             reaches the host at its finalize.
  serial     absolute device cycles place the predecessor's AICPU work before the successor's.
  retained   both runs then produce their own correct results, so the overlap is a capability
             rather than two runs treading on each other: each keeps its own inputs, output
             buffer and outcome across the window.

The joined-launch receipt must match both native invocations on the same chip child.
The device wall covers AICPU work. It cannot measure the final return of the AICore
kernel. The device-result chain checks that each successor consumes the preceding result.

The control uses conflicting chip swimlane settings. The backend must serialize that pair.
"""

import contextlib
import ctypes
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

import pytest
import torch
from simpler.task_interface import (
    MAILBOX_RUN_ENTRY_STRIDE,
    MAILBOX_RUN_ENTRY_TABLE_OFFSET,
    DataType,
    TaskArgs,
    Tensor,
    TensorArgType,
    TensorTransfer,
    mailbox_run_entry_count,
)
from simpler.task_interface import ArgDirection as D
from simpler.worker import (
    _OFF_ENTRY_ACCEPTED,
    _OFF_ENTRY_STATE,
    _TASK_ACCEPTED,
    _TASK_LAUNCHED,
    _mailbox_load_i32,
    _read_run_entry_identity,
)

from simpler_setup import SceneTestCase, scene_test
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment
from tests.st.admission_probes import ReuseEvidence, wait_for_first_release
from tests.st.early_enqueue_evidence import RunTrace as _RunTrace
from tests.st.early_enqueue_evidence import await_records as _await_records

_KERNELS = "../worker_async_fifo/kernels"

_CHAIN_LENGTH = 512
# Long enough that the host can observe the overlap window, bounded so a
# regression fails on an assertion rather than on the op-execute timeout.
_DEVICE_SPIN_ITERS = 200_000_000
# Shorter per run, because the refill case runs four of them back to back and only needs each to
# outlast one sampling pass rather than a whole host observation window.
_REFILL_SPIN_ITERS = 40_000_000
_SIZE = 128 * 128
_FRAME_COUNT = 2
# Minimum simultaneous launches required in the three-run case.
_THREE_FRAMES = 3
# Per-run spin for the three-set refill case. Longer than the pair refill's, because a triple
# needs a wider window than a pair: the third run's launch waits for the *second* run's boundary to
# be published, so each run has to outlast two admissions rather than one. Measured on a2a3, where
# the shorter spin left no instant with three runs launched at once.
_THREE_RUN_REFILL_SPIN_ITERS = _DEVICE_SPIN_ITERS // 2
# Consecutive submissions the refill case makes, as the capacity contract states it.
_REFILL_RUNS = 16
# How long to keep draining the children's log files after their runs have finished. The writers
# are asynchronous, so this covers the lag between a record being accepted and written — not the
# run itself, which has already been waited for. Exhausting it is an absence, and the caller's
# own assertion reports it as one.
_EVIDENCE_BUDGET_S = 10.0
# How long a collecting case gives the background publication barrier. Bounded rather than untimed
# because this call is also made while unwinding, where an unbounded wait would replace the error
# being unwound with a hang. Exhausting it bounds the wait only: the writer behind it is still
# running, so the case reports a failure and keeps its output directory rather than removing one
# the collector may still be writing into.
_FLUSH_BUDGET_S = 120.0

_DIR_TAGS = {
    D.IN: TensorArgType.INPUT,
    D.OUT: TensorArgType.OUTPUT_EXISTING,
    D.INOUT: TensorArgType.INOUT,
}

_CALLABLES = {
    "callables": [
        {
            "name": "vector",
            "orchestration": {
                "source": f"{_KERNELS}/orchestration/pipelined_vector_orch.cpp",
                "function_name": "aicpu_orchestration_entry",
                "signature": [D.IN, D.IN, D.OUT, D.IN],
            },
            "incores": [
                {
                    "func_id": 0,
                    "source": f"{_KERNELS}/aiv/delayed_add.cpp",
                    "core_type": "aiv",
                    "signature": [D.IN, D.IN, D.OUT],
                },
                {
                    "func_id": 1,
                    "source": f"{_KERNELS}/aiv/kernel_add_scalar.cpp",
                    "core_type": "aiv",
                    "signature": [D.IN, D.OUT],
                },
            ],
        },
    ],
}


def _chip_args(handles, orch_signature, *scalars):
    """A ``TaskArgs`` naming each ``Buffer`` as a whole-buffer float32 view, tagged by signature."""
    args = TaskArgs()
    for handle, direction in zip(handles, orch_signature):
        args.add_tensor(handle.tensor((_SIZE,), DataType.FLOAT32), _DIR_TAGS[direction])
    # Host orchestration reads the control separately from its H2D device operand.
    args.add_tensor(
        Tensor(handles[1], shapes=(_SIZE,), dtype=DataType.FLOAT32),
        TensorArgType.INPUT,
        transfer=TensorTransfer.NONE,
    )
    for value in scalars:
        args.add_scalar(value)
    return args


@contextlib.contextmanager
def _frames(worker):
    """Each run-state entry's ``(address, buffer)``, every view released before this exits.

    Inspect the whole negotiated table, including entries used during hand-off.

    A view sliced out of the chip mailbox's shared memory is an *export* of it, and an export is
    exactly what makes ``SharedMemory.close()`` raise ``BufferError``. A failing assertion keeps
    the frame locals of everything on the stack alive into the fixture's ``Worker.close()``, so a
    view this module does not release itself becomes a teardown error that replaces the case's own
    finding — which is why this is a scope rather than a plain list.
    """
    count = worker._chip_run_resource_set_counts[0]  # noqa: SLF001 -- negotiated table
    shm_buf = worker._chip_shms[0].buf  # noqa: SLF001 -- white-box mailbox observation
    assert shm_buf is not None
    mailbox_addr = ctypes.addressof(ctypes.c_char.from_buffer(shm_buf))
    views = [
        shm_buf[
            MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE : MAILBOX_RUN_ENTRY_TABLE_OFFSET
            + (index + 1) * MAILBOX_RUN_ENTRY_STRIDE
        ]
        for index in range(mailbox_run_entry_count(count))
    ]
    try:
        yield [
            (mailbox_addr + MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE, view)
            for index, view in enumerate(views)
        ]
    finally:
        for view in views:
            view.release()


def _coherent_snapshot(entries):
    """Every entry's ``(identity, state, accepted)`` at one instant, or None.

    Two passes over the **states**, not only over the identities. A single pass is not an
    instant: it can read entry A launched, and then — after A has retired and its successor E
    has launched — read E launched too, and report both as launched when neither overlapped the
    other. Re-reading every state and requiring each to be unchanged is what makes the returned
    set a claim about one point in time rather than about a window.

    The identities are re-read for the same reason they always were: an entry whose identity
    moved between the passes was reused mid-read, so nothing sampled from it names a run.
    """

    def _states():
        return [
            (_mailbox_load_i32(addr + _OFF_ENTRY_STATE), _mailbox_load_i32(addr + _OFF_ENTRY_ACCEPTED))
            for addr, _ in entries
        ]

    before_identity = [_read_run_entry_identity(buf) for _, buf in entries]
    before_state = _states()
    after_state = _states()
    after_identity = [_read_run_entry_identity(buf) for _, buf in entries]
    if before_identity != after_identity or before_state != after_state:
        return None
    return [(identity, state, accepted) for identity, (state, accepted) in zip(after_identity, after_state)]


def _all_distinct_runs_launched(snapshot, expected):
    """Whether the snapshot holds at least `expected` different runs, each launched and accepted.

    Counted over the entries that carry a launched run, never over the whole table. The table is
    `M = granted + K` entries so that a hand-off can be taken before a set frees, so entries
    beyond the runs in flight are idle by construction — a predicate requiring every entry
    launched could never be satisfied at any grant.
    """
    keys = _launched_run_keys(snapshot)
    if keys is None:
        return False
    return len(keys) >= expected


def _two_distinct_runs_launched(snapshot):
    """Whether the snapshot holds two different runs, both launched and both accepted."""
    return _all_distinct_runs_launched(snapshot, _FRAME_COUNT)


def _launched_run_keys(snapshot):
    """The keys of every run a snapshot shows launched and accepted, or None when it is unusable."""
    if snapshot is None:
        return None
    keys = set()
    for identity, state, accepted in snapshot:
        if state != _TASK_LAUNCHED or accepted != _TASK_ACCEPTED:
            continue
        key = _run_key(identity)
        if key is None:
            return None
        keys.add(key)
    return keys


def _run_key(identity):
    """The ``(dispatch id, pipeline slot)`` pair a chip child gives its native run.

    Both halves reach the native descriptor unchanged from this frame, so a record's identities
    are comparable with what the parent can see. A frame that has never carried a run reads as
    dispatch zero and is not a key.
    """
    _run_id, slot_id, _generation, dispatch_id, *_rest = identity
    return None if dispatch_id == 0 else (dispatch_id, slot_id)


def _dispatch_floor(frames):
    """The highest dispatch id this Worker has issued before the caller submits anything.

    Read from a coherent snapshot, so the two frames are not mixed across an instant. A frame
    that has never carried a run reads as zero, so a fresh Worker's floor is zero.
    """
    deadline = time.monotonic() + 1.0
    while True:
        snapshot = _coherent_snapshot(frames)
        if snapshot is not None:
            return max((identity[3] for identity, _, _ in snapshot), default=0)
        if time.monotonic() >= deadline:
            raise AssertionError("the mailbox frames never read coherently, so no dispatch floor could be taken")
        time.sleep(0.001)


class _CaseRuns:
    """The runs *this* case submitted, and nothing else.

    A `WorkerThread` allocates dispatch ids monotonically and the parent writes them into the
    frames in that order, so the highest id in any frame before the case submits anything is the
    last id issued to this Worker. Every run the case goes on to submit therefore has a strictly
    higher id, and that floor is what keeps a **previous** case's record out of the evidence.

    A per-file byte cursor cannot do that on its own: the earlier case's writer is asynchronous,
    so its record may only be appended after the cursor's baseline — but its dispatch id is below
    the floor either way. Nor can a bare frame snapshot: the frames still hold the previous case's
    terminal identities until this case overwrites them, so "seen in a frame" is *observed ever*,
    not *submitted here*.

    Runs are sampled rather than declared, because the parent has no path from a submitted handle
    to the dispatch id the scheduler gave it. So the set is what was observed at or above the
    floor, and a record counts only when **both** of its ends are in it.
    """

    def __init__(self, frames):
        self.floor = _dispatch_floor(frames)
        self._keys: set[tuple] = set()

    def note(self, snapshot):
        """Record every run a coherent snapshot names that this case could have submitted."""
        if snapshot is None:
            return
        for identity, _, _ in snapshot:
            key = _run_key(identity)
            if key is not None and key[0] > self.floor:
                self._keys.add(key)

    def __contains__(self, key):
        return key in self._keys

    def __len__(self):
        return len(self._keys)

    def sorted_keys(self):
        return sorted(self._keys)


def _wait_for_one_launched_frame(worker, timeout):
    with _frames(worker) as frames:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snapshot = _coherent_snapshot(frames)
            if snapshot is not None and any(state == _TASK_LAUNCHED for _, state, _ in snapshot):
                return
            time.sleep(0.001)
        raise AssertionError("no run reached its device launch fence")


# AICore rows place the cycle interval at [3:5], scheduler rows at [2:4].
# AICore rows end in receive_to_start_cycles. Scheduler rows end in finish_time.
_STREAM_WIDTHS = {"aicore_tasks": 6, "scheduler_tasks": 4}


def _record_rows(artifact, stream, where):
    """One artifact's rows for a stream, each checked against the stream's width.

    ``aicore_tasks`` is a bare array and is emitted at every level; ``scheduler_tasks`` is an
    object with a ``records`` key and appears only from ``SCHEDULE_TIMING`` up. A malformed row
    fails here rather than being dropped: skipping it would turn a corrupt publication into a
    silent pass, which is the opposite of what this reads for.
    """
    width = _STREAM_WIDTHS[stream]
    section = artifact.get(stream)
    rows = section.get("records") if isinstance(section, dict) else section
    assert isinstance(rows, list), f"{where} published no usable {stream} array: {type(section).__name__}"
    for row in rows:
        assert isinstance(row, list) and len(row) == width, (
            f"{where} published a {stream} row of width {len(row) if isinstance(row, list) else '?'}, "
            f"expected {width}: {row}"
        )
    return rows


def _assert_per_run_artifacts(artifacts, found_paths, *, expected_level):
    """Each collecting run published its own complete artifact, and only its own.

    Task registrations repeat across runs. The execution interval in each artifact
    bounds both streams even when another run shares its ready queues.
    """
    assert len(artifacts) >= 2, (
        f"expected one swimlane artifact per collecting run, found {len(artifacts)}; the prefix held {found_paths}"
    )

    ends = sorted((a["metadata"]["collection"]["execution_end"] for a in artifacts), key=lambda end: end["sequence"])
    for first, second in zip(ends[:-1], ends[1:], strict=True):
        assert 0 < first["sequence"] < second["sequence"], (first, second)
        assert first["end_cycle"] <= second["start_cycle"], (first, second)

    # Which submission each artifact belongs to, published by the collector from
    # the identity its own run was prepared with. Without it a reader has the
    # files and no way to say which `Worker.submit` produced which — and the
    # keys have to be *distinct*, because a value repeated across runs would
    # pair every artifact with the same dispatch.
    dispatches = [a["metadata"]["collection"]["dispatch"] for a in artifacts]
    for dispatch in dispatches:
        assert dispatch["status"] == "identified", (
            f"a collecting run published no submission identity: {dispatch}; a public Worker route always "
            f"states one, so this is the identity plumbing failing rather than a low-level caller"
        )
        assert dispatch["owner_instance_id"] and set(dispatch["owner_instance_id"]) != {"0"}, (
            f"the submitting Worker's nonce is absent or all-zero: {dispatch}"
        )
        for field in ("run_id", "endpoint_dispatch_id"):
            assert isinstance(dispatch[field], int) and dispatch[field] > 0, (
                f"{field} is not a usable identity: {dispatch}"
            )
    keys = [(d["owner_instance_id"], d["chip_rank"], d["run_id"], d["endpoint_dispatch_id"]) for d in dispatches]
    assert len(set(keys)) == len(keys), f"two artifacts claimed one submission: {keys}"
    assert len({d["owner_instance_id"] for d in dispatches}) == 1, (
        f"one Worker's runs reported more than one incarnation nonce: {dispatches}"
    )

    for artifact in artifacts:
        collection = artifact["metadata"]["collection"]
        end = collection["execution_end"]
        where = f"execution {end['sequence']}"
        assert 0 < end["start_cycle"] < end["end_cycle"] and end["published_buffers"] > 0, end
        assert (end["status"], end["dropped_records"]) == (0, 0), end

        # The level the run asked for is the level its file says it collected at. A run that
        # silently took its neighbour's level is the shared-level-word hazard the admission
        # predicate exists to prevent, and it would otherwise be invisible.
        assert artifact["chip_swimlane_level"] == expected_level, (
            f"{where} collected at level {artifact['chip_swimlane_level']}, not the {expected_level} it asked for"
        )

        # Completeness, loss and cross-check, each as its own statement. `verdict` alone is not
        # enough: a published partial carries a verdict that says so, and these name which part.
        assert collection["verdict"] == "published", f"{where} did not publish cleanly: {collection}"
        assert collection["metadata_complete"] is True, f"{where} published short metadata: {collection}"
        assert collection["processing_complete"] is True, f"{where} did not finish processing: {collection}"
        assert collection["handoff_identity_verified"] is True, (
            f"{where} could not cross-check its hand-off identity: {collection}"
        )
        for field in (
            "transport_retired",
            "transport_retired_records",
            "unattributable_handoffs",
            "not_received_buffers",
            "unpublished_loss",
            "cut_failed_queues",
        ):
            assert collection[field] == 0, f"{where} reported {field}={collection[field]}: {collection}"

        # Core types are per run and were captured at this run's own admission. The launch rule
        # that produced them is `set_core_type_rule(num_aicore, block_dim)`: a contiguous AIC
        # prefix of one core per block, then AIV for the rest. Length alone proves nothing --
        # the writer pads a short or missing table out to `num_cores` with AIV -- so the AIC
        # prefix is what distinguishes a real admission-time copy from that padding, and it is
        # asserted by content and position rather than by count.
        core_types = artifact["metadata"]["core_types"]
        num_cores = artifact["metadata"]["num_cores"]
        assert len(core_types) == num_cores, f"{where} published {len(core_types)} core types for {num_cores} cores"
        aic_count = sum(1 for ct in core_types if ct == "aic")
        assert core_types == ["aic"] * aic_count + ["aiv"] * (num_cores - aic_count), (
            f"{where} published core types that are not an AIC prefix followed by AIV: {core_types}"
        )
        assert 0 < aic_count < num_cores, (
            f"{where} published {aic_count} AIC cores of {num_cores}; an all-AIV table is what the "
            f"writer emits when the run's own copy never reached the bucket: {core_types}"
        )

        streams = ["aicore_tasks"] + (["scheduler_tasks"] if expected_level >= 2 else [])
        for stream in streams:
            rows = _record_rows(artifact, stream, where)
            assert rows, f"{where} published no {stream} records, so that stream's ownership is unchecked"
            start = 3 if stream == "aicore_tasks" else 2
            for row in rows:
                if stream == "aicore_tasks":
                    receive = row[5]
                    assert type(receive) is int and 0 <= receive < row[start], (where, stream, row)
                assert end["start_cycle"] <= row[start] <= row[start + 1] <= end["end_cycle"], (
                    f"{where} published a {stream} record outside its execution interval: {row}, {end}"
                )


def _swimlane_artifacts(output_prefix):
    """Every published swimlane run file under one output prefix, parsed.

    Retention writes one file per run, under a directory the collector reserves for itself, so
    the shape is discovered rather than assumed: a reader that hard-coded the layout would pass
    on a collector that wrote nothing.
    """
    found = []
    for path in sorted(Path(output_prefix).rglob("*.json")):
        try:
            with path.open() as handle:
                parsed = json.load(handle)
        except (OSError, ValueError):
            continue
        # The writer emits the `collection` block only for a retained run, so
        # the key's presence is the signal; there is no `present` field in the
        # file, that guard lives on the C++ side.
        if isinstance(parsed.get("metadata", {}).get("collection"), dict):
            found.append(parsed)
    return found


@pytest.mark.usefixtures("device_strace")
class _EarlyEnqueueBase(SceneTestCase):
    """Two-run sequence shared by the joined and serial cases."""

    CALLABLE = _CALLABLES
    # Swimlane level every run of the class submits at. Zero leaves the
    # sequence non-diagnostic, which is what the original classes need; a
    # subclass that sets it puts both runs at one level, which is the only
    # shape the joined diagnostic path admits.
    _SWIMLANE_LEVEL = 0

    @pytest.mark.runtime_product("auxiliary")
    @pytest.mark.coverage_skip(
        reason="early enqueue drives its own multi-run sequences; see the cases below",
        platforms=["a2a3", "a5"],
    )
    def test_run(self):
        """Not the standard single-case golden path.

        These classes have no single orchestration callback and no generated argument set: each
        drives its own multi-run sequence and checks the results itself. Requesting no fixtures
        keeps the skip from allocating a device for nothing.
        """
        pytest.skip("early enqueue drives its own multi-run sequences; see the cases below")

    @staticmethod
    def _tensor_from_host_buffer(worker, value):
        buffer = worker.create_buffer(_SIZE * torch.float32.itemsize)
        tensor = torch.frombuffer(buffer.shm.buf, dtype=torch.float32, count=_SIZE)
        tensor.fill_(value)
        return buffer, tensor

    @staticmethod
    def _link(value, control):
        """One run's arithmetic: the orchestration adds the control tensor, then its first element
        once per chain step. Composing this is what a chained device result has to show."""
        return value + control + _CHAIN_LENGTH * control

    def _submit_vector(self, worker, arg_buffers, output_prefix, *, spin_iters=0, gate_address=None, swimlane=None):
        name = "vector" if gate_address is None else "gated_vector"
        control = spin_iters if gate_address is None else gate_address
        vector_handle = type(self)._st_chip_handles[name]
        vector_signature = type(self)._st_chip_handles[f"{name}_sig"]
        # A non-empty output prefix is what makes the chip child bind its host log to a file
        # instead of leaving it on the inherited stderr, which is what gives the joined-launch
        # spans a destination this process can read by child pid. No diagnostic flag is set, so
        # nothing else is written there.
        config = self._build_config(
            self.CASES[0]["config"],
            enable_chip_swimlane=type(self)._SWIMLANE_LEVEL if swimlane is None else swimlane,
            output_prefix=output_prefix,
        )

        def graph(orch, _args, _cfg):
            chip_args = _chip_args(arg_buffers, vector_signature, control)
            orch.submit_next_level(vector_handle, chip_args, config, worker=0)

        return worker.submit(worker.register(graph, kind="orch"))

    @staticmethod
    def _expected(a, b):
        """The chain's result for one run's inputs, read before the run overwrites its output."""
        return a + b + _CHAIN_LENGTH * b[0]

    def _observe_two_launched_runs(self, worker, timeout, case_runs):
        """Watch for two different runs launched and accepted at once.

        Returns whether that state was ever observed, and records every run a sampled frame
        names in ``case_runs`` so the ordering records can be held to this case's own runs. The
        watch ends when no frame is launched any more, which is as long as there is anything
        left to observe; it does not claim the predecessor's device boundary was unfinished at
        the sampled instant.
        """
        with _frames(worker) as frames:
            deadline = time.monotonic() + timeout
            saw_any_launched = False
            while time.monotonic() < deadline:
                snapshot = _coherent_snapshot(frames)
                case_runs.note(snapshot)
                if _two_distinct_runs_launched(snapshot):
                    return True
                if snapshot is not None:
                    launched = any(state == _TASK_LAUNCHED for _, state, _ in snapshot)
                    if launched:
                        saw_any_launched = True
                    elif saw_any_launched:
                        return False
                time.sleep(0.001)
            raise AssertionError(f"no run stayed launched long enough to sample within {timeout}s")

    def _run_two_and_observe(self, worker, output_prefix, case_runs, *, mixed=False):
        """Submit a long predecessor and a trivial successor; report whether they overlapped.

        Both runs' results are checked afterwards, which is what makes an observed overlap a
        capability rather than a corruption: each run keeps its own inputs, output and outcome
        across the window in which both were on the device.
        """
        buffers = []
        tensors = []
        # Distinct output sentinels keep result attribution observable for both runs.
        for value in (2.0, 3.0, 0.0, 5.0, 7.0, 0.0):
            buffer, tensor = self._tensor_from_host_buffer(worker, value)
            buffers.append(buffer)
            tensors.append(tensor)
        first_a, first_b, first_out, second_a, second_b, second_out = tensors
        first_bufs, second_bufs = buffers[:3], buffers[3:]
        first_expected = self._expected(first_a, first_b)
        second_expected = self._expected(second_a, second_b)

        first = self._submit_vector(worker, first_bufs, output_prefix, spin_iters=_DEVICE_SPIN_ITERS)
        _wait_for_one_launched_frame(worker, 20.0)
        second = self._submit_vector(worker, second_bufs, output_prefix, swimlane=1 if mixed else None)

        overlapped = self._observe_two_launched_runs(worker, 60.0, case_runs)
        first.wait()
        second.wait()
        torch.testing.assert_close(first_out, first_expected)
        torch.testing.assert_close(second_out, second_expected)
        return overlapped


@scene_test(level=3, runtime="host_build_graph")
class TestEarlyEnqueuePair(_EarlyEnqueueBase):
    """A successor's work reaches the device while its predecessor runs."""

    CALLABLE = {
        "callables": [
            *_CALLABLES["callables"],
            {
                **_CALLABLES["callables"][0],
                "name": "gated_vector",
                "incores": [
                    {
                        **_CALLABLES["callables"][0]["incores"][0],
                        "source": f"{_KERNELS}/aiv/gated_add.cpp",
                    },
                    _CALLABLES["callables"][0]["incores"][1],
                ],
            },
        ],
    }

    @pytest.fixture(scope="class", autouse=True)
    def _gate_failure_budgets(self):
        with device_gate_environment():
            yield

    CASES = [
        {
            "name": "early_enqueue",
            "manual": ["a2a3"],
            "platforms": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 0},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        # regression.
        self.test_two_runs_are_launched_and_accepted_at_once("a2a3", worker)
        self.test_sustained_refill_overlaps_successive_run_pairs("a2a3", worker)
        self.test_observe_and_refill_overlaps_successive_run_pairs("a2a3", worker)

    def test_two_runs_are_launched_and_accepted_at_once(self, st_platform, st_worker):
        """Admission, the ordering the admission exists for, and what the device then did."""
        if st_platform != "a2a3":
            pytest.skip("early enqueue is gated to a2a3 onboard host_build_graph")
        trace = _RunTrace(st_worker)
        # Taken before anything is submitted, so the frames' residual identities from an earlier
        # case fall below the floor and cannot be counted as this case's runs.
        with _frames(st_worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with tempfile.TemporaryDirectory(prefix="simpler-early-enqueue-") as output_prefix:
            assert self._run_two_and_observe(st_worker, output_prefix, case_runs), (
                "two different runs were never observed launched and accepted at the same time"
            )

            assert len(case_runs) == 2, f"unexpected runs above floor {case_runs.floor}: {case_runs.sorted_keys()}"
            trace.assert_ordered(case_runs.sorted_keys(), _EVIDENCE_BUDGET_S)

    def test_sustained_refill_overlaps_successive_run_pairs(self, st_platform, st_worker):
        self._assert_sustained_refill(st_platform, st_worker, observe_on_refill=False)

    def test_observe_and_refill_overlaps_successive_run_pairs(self, st_platform, st_worker):
        """A two-slot client waits for the oldest result before refilling that slot."""
        self._assert_sustained_refill(st_platform, st_worker, observe_on_refill=True)

    def _assert_sustained_refill(self, st_platform, st_worker, *, observe_on_refill):
        """Each accepted successor must refill before its predecessor leaves the device."""
        if st_platform != "a2a3":
            pytest.skip("early enqueue is gated to a2a3 onboard host_build_graph")

        trace = _RunTrace(st_worker)
        gates, buffers, groups, handles, run_ids, outs, expected = [], [], [], [], [], [], []
        records: list[dict] = []
        a = b = out = None
        try:
            # Allocate test-owned control storage before occupying any admission slot.
            for _ in range(3):
                gates.append(DeviceGate(st_worker))
            for index in range(4):
                a_buf, a = self._tensor_from_host_buffer(st_worker, float(index + 1))
                b_buf, b = self._tensor_from_host_buffer(st_worker, float(index + 2))
                out_buf, out = self._tensor_from_host_buffer(st_worker, 0.0)
                group = [a_buf, b_buf, out_buf]
                buffers.extend(group)
                groups.append(group)
                expected.append(self._expected(a, b))
                outs.append(out)

            with tempfile.TemporaryDirectory(prefix="simpler-early-enqueue-refill-") as output_prefix:
                for index, group in enumerate(groups):
                    address = gates[index].address if index < len(gates) else 0
                    handle = self._submit_vector(st_worker, group, output_prefix, gate_address=address)
                    handles.append(handle)
                    run_id = handle._run_id  # noqa: SLF001 -- capture submission identity before wait clears it
                    assert run_id is not None and run_id not in run_ids
                    run_ids.append(run_id)
                    if index:
                        # Acceptance is a persistent per-run predicate, not a sampled
                        # window in the reusable mailbox. The predecessor is still gated.
                        self._wait_accepted(st_worker, run_id)
                        predecessor = gates[index - 1]
                        predecessor.wait_entered()
                        predecessor.release()
                        if observe_on_refill:
                            handles[index - 1].wait(30.0)
                    if index < len(gates):
                        gates[index].wait_entered()
                for handle in handles:
                    handle.wait(30.0)
                self._assert_refill_evidence(trace, records, run_ids)

            for index, (out, want) in enumerate(zip(outs, expected)):
                assert torch.equal(out, want), f"run {index} produced the wrong result"
        finally:
            # Release every gate on failure so cleanup can drain all submitted runs.
            for gate in gates:
                with contextlib.suppress(Exception):
                    gate.release()
            for handle in handles:
                with contextlib.suppress(Exception):
                    handle.wait(30.0)
            outs.clear()
            a = b = out = None
            if all(handle.done for handle in handles):
                for buffer in buffers:
                    buffer.close()
                for gate in gates:
                    gate.close()

    @staticmethod
    def _wait_accepted(worker, run_id):
        deadline = time.monotonic() + 10.0
        while not worker._orch._run_accepted(run_id):  # noqa: SLF001 -- persistent per-run acceptance
            assert time.monotonic() < deadline, f"run {run_id} never reached native acceptance"
            time.sleep(0.001)

    @staticmethod
    def _assert_refill_evidence(trace, records, run_ids):
        """Match durable native receipts to all four submitted ids."""

        _await_records(trace, records, _EVIDENCE_BUDGET_S, lambda _: trace.submitted_keys(run_ids) is not None)
        keys = trace.submitted_keys(run_ids)
        assert keys is not None, f"missing or ambiguous identities for submissions {run_ids}: {trace.keys_by_run_id}"
        trace.assert_ordered(keys, _EVIDENCE_BUDGET_S, records=records)


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True)
class TestEarlyEnqueuePairSwimlane(_EarlyEnqueueBase):
    """The same overlap, with swimlane collection on at one level on both runs.

    This is the case the diagnostic opening exists for. Before it, a run with any diagnostic flag
    set waited for its predecessor to be terminal no matter what, so the admission observed here
    was unreachable with collection enabled.

    What it adds to the non-diagnostic class is not a second ordering proof — that mechanism is
    the same one, and it is checked the same way — but that the overlap still holds while two
    runs are collecting, and that each of them then publishes its own artifact. Both runs carry
    the same level because the device latches one shared level word when its producer
    initialises; a transition is declined rather than reconciled, so a mixed pair never reaches
    this path at all.

    Retention is on, so each run's records outlive its own boundary and are written by the
    collector's background writer. That is why the artifacts are read after the flush rather than
    at either run's completion.
    """

    _SWIMLANE_LEVEL = 2

    CASES = [
        {
            "name": "early_enqueue_swimlane",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 0},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self.test_two_collecting_runs_overlap_and_each_publishes_its_own("a2a3", worker)

    def test_two_collecting_runs_overlap_and_each_publishes_its_own(self, st_platform, st_worker):
        """Admission, device order and per-run artifacts, with collection enabled throughout."""
        if st_platform != "a2a3":
            pytest.skip("early enqueue is gated to a2a3 onboard host_build_graph")
        trace = _RunTrace(st_worker)
        with _frames(st_worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with tempfile.TemporaryDirectory(prefix="simpler-early-enqueue-swimlane-") as output_prefix:
            assert self._run_two_and_observe(st_worker, output_prefix, case_runs), (
                "two different runs collecting at level 2 were never observed launched at once"
            )

            trace.assert_ordered(case_runs.sorted_keys(), _EVIDENCE_BUDGET_S)

            # Retention hands each run's records to a background writer, so the files exist only
            # once a flush has published everything closed up to here. A failing flush is also
            # how a loss this collector could not charge would surface, which is why it is
            # asserted rather than ignored.
            st_worker.flush_diagnostics()
            artifacts, found_paths = _published_artifacts(output_prefix)

        _assert_per_run_artifacts(artifacts, found_paths, expected_level=type(self)._SWIMLANE_LEVEL)


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True)
class TestEarlyEnqueuePairSwimlaneLevelOne(TestEarlyEnqueuePairSwimlane):
    """The same case at ``TASK_TIMING``, the other level the admission accepts.

    Both levels are admitted and the predicate requires the two runs to agree, so each needs its
    own evidence: a level is one shared word the device latches when its producer initialises,
    and the pools a level arms differ. At level 1 there is no scheduler-task stream, so record
    ownership is checked on the AICore rows alone -- which the shared assertions follow from the
    class's level rather than assuming.
    """

    _SWIMLANE_LEVEL = 1

    CASES = [
        {
            "name": "early_enqueue_swimlane_level_one",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 0},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self.test_two_collecting_runs_overlap_and_each_publishes_its_own("a2a3", worker)


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestEarlyEnqueueDiagnosticControl(_EarlyEnqueueBase):
    """A successor changing a shared chip swimlane setting must wait for the first run."""

    CASES = [
        {
            "name": "serial_control",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 0},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self.test_incompatible_swimlanes_serialize("a2a3", worker)

    def test_incompatible_swimlanes_serialize(self, st_platform, st_worker):
        if st_platform != "a2a3":
            pytest.skip("early enqueue is gated to a2a3 onboard host_build_graph")
        trace = _RunTrace(st_worker)
        with _frames(st_worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with tempfile.TemporaryDirectory(prefix="simpler-early-enqueue-control-") as output_prefix:
            assert not self._run_two_and_observe(st_worker, output_prefix, case_runs, mixed=True), (
                "incompatible diagnostic settings allowed concurrent launches"
            )
            trace.assert_serial(case_runs, _EVIDENCE_BUDGET_S)


@scene_test(level=3, runtime="host_build_graph")
class TestDeviceResultChain(_EarlyEnqueueBase):
    """``A(x) -> y -> B(y) -> z -> C(z)``: a successor consumes a predecessor's device output.

    The same early-enqueue capability, with the intermediate results staying on the device. Each
    successor names its predecessor's output buffer by device address alone, so the caller neither
    waits for the predecessor nor copies the bytes anywhere between submissions.

    What each check can see, and what it cannot:

    chained    the final result is the arithmetic of all three runs composed, and each
               intermediate is read back separately afterwards. Composition is the only way the
               final value can be right, which is what makes this a chain rather than three runs
               that happened to agree.
    on device  ``y`` and ``z`` are allocated on child rank 0, and the only host transfers
               the case makes are the initial copy-in and the closing read-back. Nothing in the
               chain round-trips, because there is no call that would.
    enqueued   a named pair's successor completed its native submission while the identified
               predecessor was still incomplete. Their AICPU intervals are ordered.
    submitted  three runs are submitted without a caller-side wait between them.
    held       while a run naming ``y`` is in flight, ``memory.free(y)`` is refused; once the
               chain is finished the same address releases cleanly. That pair is the borrow: the
               caller keeps the right to release, and only *now* is unsafe.

    The host build reads its control tensor's first element, so that argument stays a host buffer.
    A device tensor in that position would be a host graph build depending on a predecessor's
    unfinished result, which the runtime defers to depth one rather than serving — a different
    case, and deliberately not this one.
    """

    CASES = [
        {
            "name": "device_chain",
            "platforms": ["a2a3"],
            "config": {"device_count": 1, "num_sub_workers": 0},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self.test_a_device_result_feeds_the_next_two_runs("a2a3", worker)

    def _submit_link(self, worker, source, control, target, output_prefix):
        """Submit one link, ``target = f(source, control)``, with the spin that widens the window.

        ``source`` and ``target`` are whichever handles the caller passes — a host buffer for the
        chain's first input and its device allocations for everything after it. The argument list
        is built exactly as the two-run case builds its own; only the handles differ.
        """
        return self._submit_vector(worker, (source, control, target), output_prefix, spin_iters=_REFILL_SPIN_ITERS)

    def test_a_device_result_feeds_the_next_two_runs(self, st_platform, st_worker):
        if st_platform != "a2a3":
            pytest.skip("the device chain is gated to a2a3 onboard host_build_graph")

        worker = st_worker
        trace = _RunTrace(worker)
        # Before anything is submitted, so an earlier case's terminal frame identities fall below
        # the floor and cannot be counted towards this chain.
        with _frames(worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)

        x_buffer, _ = self._tensor_from_host_buffer(worker, 2.0)
        control_buffer, _ = self._tensor_from_host_buffer(worker, 0.5)
        readback_buffer, readback = self._tensor_from_host_buffer(worker, 0.0)

        # The caller provides every intermediate up front, which is what lets the chain pass
        # addresses: no allocation happens between submissions.
        memory = worker.device_memory(worker_id=0)
        intermediates = [memory.malloc(x_buffer.nbytes) for _ in range(3)]
        y, z, w = intermediates
        # The runs have to be *sampled* into `case_runs`: the parent holds no path from a
        # submitted handle to the dispatch id the scheduler gave it, so a record's ends can only
        # be recognised as this case's by having been seen in a frame at or above the floor. The
        # sampler runs for the whole submit-and-wait window, which is the only time they are there.
        stop = threading.Event()

        def sample():
            with _frames(worker) as frames:
                while not stop.is_set():
                    case_runs.note(_coherent_snapshot(frames))
                    time.sleep(0.0005)

        sampler = threading.Thread(target=sample, name="device-chain-sampler", daemon=True)
        sampler.start()
        # Bound before the try, so cleanup can drain whatever was admitted even when the first
        # submission is what failed.
        handles: list = []
        # Not a context manager: the directory holds this case's trace destination, so it is
        # removed only once the case has passed. A failure keeps it, and says where it is.
        output_prefix = tempfile.mkdtemp(prefix="simpler-device-chain-")
        try:
            handles = [
                self._submit_link(worker, x_buffer, control_buffer, y, output_prefix),
                self._submit_link(worker, y, control_buffer, z, output_prefix),
                self._submit_link(worker, z, control_buffer, w, output_prefix),
            ]

            # A launched run names `y`, so the caller's release of it is refused. Taken before
            # any wait, which is the only point at which the window is open.
            _wait_for_one_launched_frame(worker, timeout=30.0)
            with pytest.raises(RuntimeError, match="still referenced by an in-flight"):
                memory.free(y)

            for handle in handles:
                handle.wait()
            stop.set()
            sampler.join(timeout=5.0)

            first = self._link(2.0, 0.5)
            second = self._link(first, 0.5)
            third = self._link(second, 0.5)
            for handle, expected, label in ((y, first, "y"), (z, second, "z"), (w, third, "w")):
                worker.copy_from(readback_buffer, handle)
                assert torch.allclose(readback, torch.full((_SIZE,), expected)), (
                    f"device result {label} is not its link of the chain: got {readback[0].item()}, "
                    f"expected {expected}; trace kept at {output_prefix}"
                )

            # The same address releases cleanly now, which is what shows the refusal above was
            # a window rather than a hold the caller can never discharge.
            memory.free(y)
            intermediates[0] = None

            trace.assert_ordered(case_runs.sorted_keys(), _EVIDENCE_BUDGET_S, require_all=False)
            shutil.rmtree(output_prefix, ignore_errors=True)
        finally:
            stop.set()
            sampler.join(timeout=5.0)
            _release_chain_buffers(memory, handles, intermediates)


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestThreeRunCapacity(_EarlyEnqueueBase):
    """A third run reaches the device while the first is executing."""

    CASES = [
        {
            "name": "three_run_capacity",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
            },
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self._require_three_sets(worker)
        self.test_three_runs_are_launched_and_accepted_at_once("a2a3", worker)

    @staticmethod
    def _require_three_sets(worker):
        assert worker._chip_run_resource_set_counts[0] >= _THREE_FRAMES  # noqa: SLF001

    def _observe_three_launched_runs(self, worker, timeout, case_runs):
        """Watch for three different runs launched and accepted at once.

        Returns the keys of the runs seen together, or None when the window closed without three
        of them ever being visible at one instant. Every sampled frame's runs are recorded in
        ``case_runs`` so the ordering records can be held to this case's own runs.
        """
        with _frames(worker) as frames:
            deadline = time.monotonic() + timeout
            saw_any_launched = False
            while time.monotonic() < deadline:
                snapshot = _coherent_snapshot(frames)
                case_runs.note(snapshot)
                if _all_distinct_runs_launched(snapshot, _THREE_FRAMES):
                    return _launched_run_keys(snapshot)
                if snapshot is not None:
                    launched = any(state == _TASK_LAUNCHED for _, state, _ in snapshot)
                    if launched:
                        saw_any_launched = True
                    elif saw_any_launched:
                        return None
                time.sleep(0.001)
            raise AssertionError(f"no run stayed launched long enough to sample within {timeout}s")

    def _submit_three(self, worker, output_prefix, spin_iters, handles, buffers):
        """Three runs with no wait between them, each with its own buffers and expectation.

        ``handles`` and ``buffers`` belong to the caller and are appended to as each run is made,
        so a submission that fails part way still leaves the caller holding every run already in
        flight and the memory those runs are reading.
        """
        tensors = []
        for value in (2.0, 3.0, 0.0, 5.0, 7.0, 0.0, 11.0, 13.0, 0.0):
            buffer, tensor = self._tensor_from_host_buffer(worker, value)
            buffers.append(buffer)
            tensors.append(tensor)
        expectations = []
        for index in range(3):
            group = buffers[index * 3 : index * 3 + 3]
            a, b, out = tensors[index * 3 : index * 3 + 3]
            expectations.append((out, self._expected(a, b)))
            handles.append(self._submit_vector(worker, group, output_prefix, spin_iters=spin_iters))
            if index == 0:
                _wait_for_one_launched_frame(worker, 20.0)
        return expectations

    def test_three_runs_are_launched_and_accepted_at_once(self, st_platform, st_worker):
        """Three accepted submissions, one device order, three correct results."""
        if st_platform != "a2a3":
            pytest.skip("three-run capacity is gated to a2a3 onboard host_build_graph")
        self._require_three_sets(st_worker)
        level = type(self)._SWIMLANE_LEVEL
        trace = _RunTrace(st_worker)
        with _frames(st_worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with _OutputPrefix("simpler-three-run-", "three-run window") as prefix:
            output_prefix = prefix.path
            # Held by this scope, not by the helper: a submission that fails after making one or
            # two of the runs still leaves them drainable here, with their arguments alive.
            handles: list = []
            buffers: list = []
            expectations: list = []
            try:
                expectations = self._submit_three(st_worker, output_prefix, _DEVICE_SPIN_ITERS, handles, buffers)
                together = self._observe_three_launched_runs(st_worker, 60.0, case_runs)
            finally:
                # Before anything of this case's leaves scope, whatever the submission or the
                # observation did: a run still in flight owns its arguments and its output buffer,
                # and the output directory is this case's too -- which a collecting subclass's
                # background writer is still holding until the barrier below returns. Whether it
                # did is what decides if the directory may be removed at all.
                settle_failures, prefix.quiesced = _settle_runs(st_worker, handles, level, "three-run window")
            # Reached only with no primary error, so these have nothing to hide behind.
            assert not settle_failures, f"this case did not come to a clean stop: {settle_failures}"
            for out, expected in expectations:
                torch.testing.assert_close(out, expected)

            assert together is not None, (
                "three different runs were never observed launched and accepted at the same time, so a third "
                "resource set never carried a run"
            )
            assert len(together) == _THREE_FRAMES, f"fewer than three runs were named together: {sorted(together)}"

            trace.assert_ordered(sorted(together), _EVIDENCE_BUDGET_S)

            # A collecting subclass reaches here having run this exact sequence with every run at
            # its level, so the assertions above are that subclass's own evidence rather than
            # something it inherits without executing. What only a collecting run can add is what
            # follows: three overlapping collections each published their own file.
            if level:
                artifacts, found_paths = _published_artifacts(output_prefix)
                assert len(artifacts) >= _THREE_FRAMES, (
                    f"expected one swimlane artifact per collecting run, found {len(artifacts)}; "
                    f"the prefix held {found_paths}"
                )
                _assert_per_run_artifacts(artifacts, found_paths, expected_level=level)

    def test_sixteen_runs_keep_refilling_the_sets_they_retire(self, st_platform, st_worker):
        """Sixteen consecutive submissions that keep all three sets occupied as they turn over.

        Correct results alone would pass under ordinary serial execution, so they are not the
        evidence. What is:

        three-deep  some instant showed three different runs launched and accepted at once, so the
                    third set carried a run rather than standing idle.
        sustained   that happened again later in the sequence, over a strictly higher frontier of
                    dispatch ids — a run admitted after earlier ones had gone. One opening triple
                    says the depth was reached once; a later one says it is being refilled.
        ordered     no resource set was ever seen carrying a *lower* dispatch id than one it had
                    already carried, so a set passes from one run to a later-submitted one.
        distinct    every one of the sixteen runs produced its own output.
        collected   for a collecting subclass, every one of the sixteen also published its own
                    file. Submission continues across the collector's publication boundaries.
        """
        if st_platform != "a2a3":
            pytest.skip("three-run capacity is gated to a2a3 onboard host_build_graph")
        self._require_three_sets(st_worker)
        level = type(self)._SWIMLANE_LEVEL
        with _frames(st_worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with _frames(st_worker) as frames:
            # Every distinct set of three runs seen launched together, in the order first seen; the
            # dispatch ids each resource set was seen carrying, in the order they appeared; and the
            # widest set of runs ever launched at one instant.
            triples: list[frozenset] = []
            dispatches_by_slot: dict[int, list[int]] = {}
            widest = 0
            stop = threading.Event()

            def sample():
                nonlocal widest
                while not stop.is_set():
                    snapshot = _coherent_snapshot(frames)
                    case_runs.note(snapshot)
                    keys = _launched_run_keys(snapshot)
                    if keys:
                        widest = max(widest, len(keys))
                        for dispatch_id, slot_id in keys:
                            seen = dispatches_by_slot.setdefault(slot_id, [])
                            if not seen or seen[-1] != dispatch_id:
                                seen.append(dispatch_id)
                        if len(keys) >= _THREE_FRAMES:
                            triple = frozenset(keys)
                            if triple not in triples:
                                triples.append(triple)
                    time.sleep(0.001)

            sampler = threading.Thread(target=sample, daemon=True)
            sampler.start()
            handles: list = []
            buffers: list = []
            try:
                with _OutputPrefix("simpler-three-run-refill-", "sixteen-run refill") as prefix:
                    output_prefix = prefix.path
                    expectations = []
                    try:
                        for index in range(_REFILL_RUNS):
                            tensors = []
                            group = []
                            for value in (float(index + 2), float(index + 3), 0.0):
                                buffer, tensor = self._tensor_from_host_buffer(st_worker, value)
                                buffers.append(buffer)
                                group.append(buffer)
                                tensors.append(tensor)
                            a, b, out = tensors
                            expectations.append((out, self._expected(a, b)))
                            handles.append(
                                self._submit_vector(
                                    st_worker, group, output_prefix, spin_iters=_THREE_RUN_REFILL_SPIN_ITERS
                                )
                            )
                    finally:
                        # Every submitted run is drained, and every collecting run published, before
                        # this case's buffers or its output directory leave scope -- whether the loop
                        # finished or a submission failed part way. What that proved decides whether
                        # the directory may be removed.
                        settle_failures, prefix.quiesced = _settle_runs(st_worker, handles, level, "sixteen-run refill")
                    # Reached only with no primary error, so these have nothing to hide behind.
                    assert not settle_failures, f"this case did not come to a clean stop: {settle_failures}"
                    for out, expected in expectations:
                        torch.testing.assert_close(out, expected)
                    if level:
                        artifacts, found_paths = _published_artifacts(output_prefix)
                        assert len(artifacts) >= _REFILL_RUNS, (
                            f"expected one swimlane artifact per collecting run, found {len(artifacts)} for "
                            f"{_REFILL_RUNS} runs; the prefix held {found_paths}"
                        )
                        _assert_per_run_artifacts(artifacts, found_paths, expected_level=level)
            finally:
                stop.set()
                sampler.join(timeout=5.0)

            assert len(handles) == _REFILL_RUNS, f"only {len(handles)} of {_REFILL_RUNS} runs were submitted"
            assert _THREE_FRAMES <= widest <= st_worker._chip_run_resource_set_counts[0], dispatches_by_slot
            frontiers = [max(dispatch_id for dispatch_id, _ in triple) for triple in triples]
            assert len(triples) >= 2 and max(frontiers) > min(frontiers), (
                f"three runs were never seen in flight together a second time over later identities, so the third "
                f"set was filled once rather than refilled: frontiers={frontiers}, "
                f"triples={[sorted(triple) for triple in triples]}"
            )
            regressed = {slot: ids for slot, ids in dispatches_by_slot.items() if ids != sorted(ids)}
            assert not regressed, (
                f"a resource set was seen carrying an earlier run after a later one, so the sets are not passing "
                f"from one run to its successor: {regressed}"
            )


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True, automatic_admission=True)
class TestThreeRunCapacitySwimlane(TestThreeRunCapacity):
    """The three-run shape with swimlane collection on, at ``SCHEDULE_TIMING``.

    The capability this covers: enabling collection used to decide which launches the lane
    permits. At three resource sets a collecting run was refused the join outright and waited to
    reach the front, so the collected pipeline was shallower than the one the same Worker runs
    without collection. Three collecting runs must now reach the device together, the device must
    show ordered execution intervals, and each must publish its own file.

    It adds no case of its own, and that is the point: setting ``_SWIMLANE_LEVEL`` puts every run
    the inherited cases submit at this level, so those cases *execute here* against collecting
    runs rather than being cited from the class above. Both of them then end on this class's own
    extra evidence, which only a collecting run can produce — one published artifact per run, each
    carrying its own identity:

    - ``test_three_runs_are_launched_and_accepted_at_once`` — three collecting runs accepted at
      one instant, the device order they then took, and three separate files.
    - ``test_sixteen_runs_keep_refilling_the_sets_they_retire`` — at least three concurrent
      launches, sixteen collecting runs and sixteen separate files.

    pytest collects both inherited methods on this class and on its level-1 subclass, so the CI
    job runs each of them once per level. The standalone path has one entry per case and runs the
    first of them; ``--case`` picks the case, not the method.
    """

    _SWIMLANE_LEVEL = 2

    CASES = [
        {
            "name": "three_run_capacity_swimlane",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
            },
            "params": {},
        },
    ]


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True, automatic_admission=True)
class TestThreeRunCapacitySwimlaneLevelOne(TestThreeRunCapacitySwimlane):
    """The same three-run shape at ``TASK_TIMING``.

    The level is one shared word the device latches when its producer initialises, and the pools a
    level arms differ, so the two admitted levels each need their own evidence at three runs just
    as they did at two. At level 1 there is no scheduler-task stream and the shared assertions
    follow the class's level rather than assuming it.
    """

    _SWIMLANE_LEVEL = 1

    CASES = [
        {
            "name": "three_run_capacity_swimlane_level_one",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
            },
            "params": {},
        },
    ]


def _drain_handles(handles, what):
    """Wait for every submitted run before the caller's resources leave scope.

    Each is waited for independently and no failure is raised from here, so a run that failed
    cannot replace the caller's own finding while the caller is unwinding. The failures are
    returned instead: a caller that reaches its normal end with a non-empty list has no primary
    error to preserve and must report these itself.
    """
    failures = []
    for handle in handles:
        try:
            handle.wait()
        except Exception as error:  # noqa: BLE001 -- must not replace the caller's failure
            failures.append(str(error))
            print(f"[{what} cleanup] a run did not finish: {error}")
    return failures


def _settle_runs(worker, handles, level, what):
    """Bring this case's runs, and its collection, to a stop before its output prefix may go.

    Returns ``(failures, quiesced)``. ``quiesced`` is true only when nothing can still be writing
    into the prefix: every run was waited for, and for a collecting class the publication barrier
    returned. Two things leave it false.

    A run that did not finish may still be writing, and it also leaves
    ``flush_diagnostics``'s no-outstanding-run precondition unmet, so the barrier is not attempted
    after a failed drain.

    A barrier that raises -- including on its own budget -- bounds the wait, not the writer: with
    retention on, each run's records outlive its own boundary and are written afterwards by the
    collector's background writer, which this call cannot cancel or join. So an exhausted budget
    says publication was not proved to have stopped, not that it has.

    No failure is raised from here, so an unwinding caller keeps its own finding; the failures are
    returned instead, and a caller that reaches its normal end with a non-empty list has nothing
    to hide behind and must report them.
    """
    failures = [f"a run did not finish: {error}" for error in _drain_handles(handles, what)]
    if failures or not level:
        return failures, not failures
    try:
        worker.flush_diagnostics(_FLUSH_BUDGET_S)
    except Exception as error:  # noqa: BLE001 -- must not replace the caller's failure
        print(f"[{what} cleanup] the collecting runs did not all publish: {error}")
        return [f"a collecting run did not publish: {error}"], False
    return [], True


class _OutputPrefix:
    """A case's output directory, removed only once nothing can still be writing into it.

    ``tempfile.TemporaryDirectory`` removes on every exit, including the one taken while a
    collector's writer still owns queued output -- and a run's publication barrier bounds the wait
    it makes, not that writer. Removing the directory then takes a destination the collector is
    still using. So the caller sets ``quiesced`` from what it proved (see `_settle_runs`), and a
    directory that was not proved idle is kept and named rather than removed.
    """

    def __init__(self, prefix, what):
        self.path = tempfile.mkdtemp(prefix=prefix)
        self.what = what
        self.quiesced = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.quiesced:
            shutil.rmtree(self.path, ignore_errors=True)
        else:
            print(f"[{self.what} cleanup] kept {self.path}: its writers were not proved stopped")
        return False


def _published_artifacts(output_prefix):
    """This prefix's published swimlane runs, with the file list that explains an empty read.

    Both are taken inside the prefix's lifetime so a miss reports what was actually written
    rather than a directory that no longer exists by the time the assertion runs.
    """
    artifacts = _swimlane_artifacts(output_prefix)
    found_paths = sorted(str(p.relative_to(output_prefix)) for p in Path(output_prefix).rglob("*") if p.is_file())
    return artifacts, found_paths


def _release_chain_buffers(memory, handles, intermediates):
    """Drain the runs, then release what is left, without replacing the caller's failure.

    Freeing straight away is what a device chain must not do on an early exit: a run may still be
    in flight, so the release is *correctly* refused, and that refusal would surface in place of
    the assertion that actually failed — and would skip every buffer after it. So the runs are
    waited for first, each release is attempted independently, and a failure here is reported
    rather than raised. No reset and no retry: waiting is what makes a release legitimate, and a
    release that still refuses is a finding to read, not something to force.
    """
    for handle in handles:
        try:
            handle.wait()
        except Exception as error:  # noqa: BLE001 -- must not replace the caller's failure
            print(f"[device-chain cleanup] a run did not finish: {error}")
    for index, handle in enumerate(intermediates):
        if handle is None:
            continue
        try:
            memory.free(handle)
        except Exception as error:  # noqa: BLE001 -- same
            print(f"[device-chain cleanup] intermediate {index} could not be released: {error}")


#: Simultaneous launches this workload must demonstrate.
_WIDE_SETS = 5
#: How long the window is watched for the full width, after every submission is out. Bounded so a
#: regression fails on the assertion rather than on the scene-test deadline.
_WIDE_WINDOW_BUDGET_S = 60.0
#: How long a stopped sampler is given to return. Exceeding it is a failure, not a timeout that is
#: then ignored: the sampler takes no blocking call and checks its stop event every iteration.
_OBSERVER_JOIN_BUDGET_S = 5.0
#: How long the first sample is waited for, so the observer's span is established before any
#: submission rather than assumed from `Thread.start`.
_OBSERVER_READY_BUDGET_S = 10.0


class _EntrySampler:
    """Background sampling of one endpoint's run-state entries, with a proved ownership boundary.

    The sampler reads integer addresses into the chip mailbox's shared memory, so it must be
    *proved* stopped before that mapping can go. A timed `join` whose result is not checked proves
    nothing, and raising after a timeout still unwinds into the release — so this holds its own
    export of the shared buffer for the thread's whole life. An export is what makes
    ``SharedMemory.close()`` raise ``BufferError`` rather than unmap, so a sampler that will not
    stop leaves the segment mapped and its close reports the live reader, instead of this case
    reading freed memory. The export is released only after the thread is observed dead.

    `__enter__` returns once the sampler has completed a sample, so "sampling spans the body" is
    established rather than assumed from `Thread.start`. A sampler that raises carries its
    exception to the caller rather than losing it on a daemon thread.

    Subclasses implement `observe(snapshot)`; the loop owns the cadence, and every path sleeps —
    a tight loop on an unstable table spends the window competing with the thread publishing
    into it.
    """

    def __init__(self, worker, entries, case_runs, chip_index=0):
        self._entries = entries
        self._case_runs = case_runs
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        shm_buf = worker._chip_shms[chip_index].buf  # noqa: SLF001 -- white-box mailbox observation
        assert shm_buf is not None
        self._mapping_hold = shm_buf[0:1]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples = 0
        self.incoherent = 0

    def observe(self, snapshot) -> None:
        """Called once per sample with a coherent snapshot, or None when the read was unstable."""
        raise NotImplementedError

    def _run(self):
        try:
            while not self._stop.is_set():
                snapshot = _coherent_snapshot(self._entries)
                self._case_runs.note(snapshot)
                self.samples += 1
                if snapshot is None:
                    self.incoherent += 1
                else:
                    self.observe(snapshot)
                self._ready.set()
                time.sleep(0.001)
        except BaseException as error:  # noqa: BLE001 -- carried to the caller by __exit__
            self._error = error
            self._ready.set()

    def __enter__(self):
        self._thread.start()
        if not self._ready.wait(timeout=_OBSERVER_READY_BUDGET_S):
            self._shutdown()
            raise AssertionError(
                f"the entry sampler did not complete a sample within {_OBSERVER_READY_BUDGET_S}s, so nothing "
                f"below would have been observed"
            )
        if self._error is not None:
            self._shutdown()
            raise AssertionError(f"the entry sampler failed before sampling: {self._error!r}")
        return self

    def _shutdown(self):
        self._stop.set()
        self._thread.join(timeout=_OBSERVER_JOIN_BUDGET_S)
        if self._thread.is_alive():
            raise AssertionError(
                f"the entry sampler did not exit within {_OBSERVER_JOIN_BUDGET_S}s of being stopped; its export "
                f"of the chip mailbox is deliberately still held, so this endpoint's shared memory stays mapped "
                f"and its close will report the live reader rather than this case reading freed memory"
            )
        self._mapping_hold.release()

    def __exit__(self, exc_type, _exc, _tb):
        self._shutdown()
        if exc_type is None and self._error is not None:
            raise AssertionError(f"the entry sampler failed while sampling: {self._error!r}")
        return False


class _ReuseObserver(_EntrySampler):
    def __init__(self, worker, entries, case_runs):
        super().__init__(worker, entries, case_runs)
        self.evidence = ReuseEvidence(worker._chip_run_resource_set_counts[0])  # noqa: SLF001

    def observe(self, snapshot):
        self.evidence.observe(snapshot)


class _WideWindowObserver(_EntrySampler):
    """Watches for the widest instant of launched, accepted runs across a submission window.

    Samples to its deadline rather than stopping at the first instant that shows nothing launched:
    runs retire at different times, so a gap between one retiring and the next launching is an
    ordinary part of the window and says nothing about whether the width was ever reached.

    `history` records the launched count at each transition. It is diagnostic context for a failure
    — it shows whether any width was reached and how the window moved — and on its own it cannot
    tell a product clamp from an observation that missed the instant: both can produce a history
    whose maximum is below the target.
    """

    def __init__(self, worker, entries, case_runs, want, chip_index=0):
        super().__init__(worker, entries, case_runs, chip_index)
        self._want = want
        self.together = None
        self.widest = set()
        self.history: list[int] = []
        self._last = -1

    def observe(self, snapshot) -> None:
        keys = _launched_run_keys(snapshot)
        if keys is None:
            self.incoherent += 1
            return
        if len(keys) != self._last:
            self.history.append(len(keys))
            self._last = len(keys)
        if len(keys) > len(self.widest):
            self.widest = set(keys)
        if len(keys) >= self._want and self.together is None:
            self.together = set(keys)

    def report(self) -> str:
        return (
            f"widest instant {sorted(self.widest)} over {self.samples} samples "
            f"({self.incoherent} incoherent); launched-count transitions {self.history}"
        )


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestRunCapacityBeyondTheOldCeiling(_EarlyEnqueueBase):
    """Five different runs are launched and accepted together, each with its own result."""

    CASES = [
        {
            "name": "capacity_beyond_the_old_ceiling",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
            },
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self._require_wide_sets(worker)
        self.test_five_runs_are_launched_and_accepted_at_once("a2a3", worker)

    @staticmethod
    def _require_wide_sets(worker):
        # The grant, not the request: a backend that clamped would leave this class asserting a
        # capacity the child never gave it, which is exactly the state this case exists to refuse.
        negotiated = worker._chip_run_resource_set_counts[0]  # noqa: SLF001 -- scene-test validation
        assert negotiated >= _WIDE_SETS, f"five runs require at least five granted sets, got {negotiated}"

    def _wide_inputs(self, worker, index):
        # Keep CPU exports out of the submission frame. A failed first launch
        # retains that frame through pytest teardown, when the Worker closes.
        a, x = self._tensor_from_host_buffer(worker, float(2 * index + 2))
        b, y = self._tensor_from_host_buffer(worker, float(2 * index + 3))
        out, _ = self._tensor_from_host_buffer(worker, 0.0)
        return [a, b, out], self._expected(x, y)

    def test_five_runs_are_launched_and_accepted_at_once(self, st_platform, st_worker):
        """Five accepted submissions over five sets, each with its own correct result."""
        if st_platform != "a2a3":
            pytest.skip("this capacity case is gated to the a2a3 onboard host_build_graph route")
        self._require_wide_sets(st_worker)
        with _frames(st_worker) as frames:
            case_runs = _CaseRuns(frames)
            with _OutputPrefix("simpler-wide-capacity-", "wide-capacity window") as prefix:
                handles: list = []
                inputs = [self._wide_inputs(st_worker, index) for index in range(_WIDE_SETS)]
                observer = _WideWindowObserver(st_worker, frames, case_runs, _WIDE_SETS)
                try:
                    # Sampling spans the submission window rather than starting after it.
                    with observer:
                        for index, (group, _) in enumerate(inputs):
                            handles.append(
                                self._submit_vector(st_worker, group, prefix.path, spin_iters=_DEVICE_SPIN_ITERS)
                            )
                            if index == 0:
                                # The first run has to be on the device before the rest are made, or
                                # every one could be admitted into an idle pipeline with nothing held
                                # open.
                                _wait_for_one_launched_frame(st_worker, 20.0)
                        deadline = time.monotonic() + _WIDE_WINDOW_BUDGET_S
                        while observer.together is None and time.monotonic() < deadline:
                            time.sleep(0.001)
                    together = observer.together
                finally:
                    settle_failures, prefix.quiesced = _settle_runs(st_worker, handles, 0, "wide-capacity window")
                assert not settle_failures, f"this case did not come to a clean stop: {settle_failures}"
                for group, expected in inputs:
                    out = torch.frombuffer(group[2].shm.buf, dtype=torch.float32, count=_SIZE).clone()
                    torch.testing.assert_close(out, expected)

                assert together is not None, (
                    f"{_WIDE_SETS} different runs were never observed launched and accepted at the same time, "
                    f"so the capacity above the old three-set layout never carried runs"
                )
                assert len(together) == _WIDE_SETS, (
                    f"fewer than {_WIDE_SETS} runs were named together: {sorted(together)}"
                )


_REUSE_SUBMISSIONS = 64


@scene_test(level=3, runtime="host_build_graph", automatic_admission=True)
class TestWorkedCapacityExample(_EarlyEnqueueBase):
    """Sixty-four submissions exercise launch, execution order and slot generation reuse."""

    CASES = [
        {
            "name": "worked_capacity_example",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
            },
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self.test_sixty_four_runs_reuse_granted_sets("a2a3", worker)

    @pytest.mark.platforms(["a2a3"])
    def test_sixty_four_runs_reuse_granted_sets(self, st_platform, st_worker):
        """Verify every result and observe the sequence of leases on reused slots."""
        if st_platform != "a2a3":
            pytest.skip("the worked capacity example is gated to the a2a3 onboard host_build_graph route")
        with _frames(st_worker) as entries:
            case_runs = _CaseRuns(entries)

            handles: list = []
            buffers: list = []
            expectations: list = []
            # Sampling spans the whole body, and the scope is what proves the sampler stopped
            # before the entry views it reads are released — on every path, including the
            # readiness handshake failing and a submission raising. See `_EntrySampler`.
            with _ReuseObserver(st_worker, entries, case_runs) as observer:
                with tempfile.TemporaryDirectory(prefix="simpler-a2a3-hbg-worked-") as output_prefix:
                    try:
                        for index in range(_REUSE_SUBMISSIONS):
                            if index == 8:
                                # Exercise reuse even when the directory can name all 64 runs.
                                wait_for_first_release(st_worker, handles[0])
                            group = []
                            tensors = []
                            for value in (float(index % 7 + 2), float(index % 5 + 3), 0.0):
                                buffer, tensor = self._tensor_from_host_buffer(st_worker, value)
                                group.append(buffer)
                                tensors.append(tensor)
                            buffers.extend(group)
                            expectations.append((tensors[2], self._expected(tensors[0], tensors[1])))
                            handles.append(
                                self._submit_vector(st_worker, group, output_prefix, spin_iters=_REFILL_SPIN_ITERS)
                            )
                    finally:
                        # Every submitted run is drained before this case's buffers or its output
                        # directory leave scope, whether the loop finished or a submission failed
                        # part way. More than three are outstanding at this point, which is itself
                        # part of what this case covers.
                        drain_failures = _drain_handles(handles, "a2a3 worked capacity example")
                    assert not drain_failures, f"a run of this case did not finish: {drain_failures}"
                    for out, expected in expectations:
                        torch.testing.assert_close(out, expected)

        assert len(handles) == _REUSE_SUBMISSIONS, f"only {len(handles)} of {_REUSE_SUBMISSIONS} runs were submitted"
        observer.evidence.assert_refilled()


if __name__ == "__main__":
    from simpler_setup.scene_test import _temporary_env

    with _temporary_env({"SIMPLER_DEVICE_STRACE_ENABLE": "1"}):
        SceneTestCase.run_module(__name__)
