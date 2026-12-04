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

``launch_depth=2`` lets a staged successor's native submission reach the device while the run
ahead of it is still executing. Four things are checked, on the real submit route, for exactly
the runs the case submitted.

  admitted   two mailbox frames hold two *different* runs, both TASK_LAUNCHED with both sticky
             acceptance words set. At depth one that state is unreachable at any instant, and not
             for timing reasons: the successor's launch is not attempted until it is the lane's
             front, which requires its predecessor to be terminal and its frame retired. So two
             coexisting launched runs is the admission change itself.
  ordered    for a named (predecessor, successor) pair, the successor's native submission
             *completed* and the identified predecessor's whole-operator boundary was still
             unfired. That places the completed enqueue before the predecessor's completion,
             which no host-side state can: a frame stays TASK_LAUNCHED after the device has
             finished — the child publishes that word and `continue`s — and a run's output only
             reaches the host at its finalize.
  serial     and the device then ran that same pair one whole operator at a time, in that order.
             Each run records two passive device-timestamp markers: one on its AICore stream
             after any cross-run wait and before its kernel launch, one on its AICPU stream
             behind the wait on its *own* AICore boundary. So a successor's
             `aicore_start >= predecessor.whole_operator_end` says its AICore stream was not
             released before the predecessor's AICore kernel had returned. Both are
             `aclrtEventGetTimestamp` readings — "syscnt when event recorded", one chip-wide
             counter — which is what makes a reading on one stream comparable with one on
             another. The AICPU run wall is kept alongside as bounded supporting evidence.
  retained   both runs then produce their own correct results, so the overlap is a capability
             rather than two runs treading on each other: each keeps its own inputs, output
             buffer and outcome across the window.

The ordering observation is taken inside the child, immediately after its own submission returned
success, and published as a ``chip.run.joined_launch`` host span — the trace mechanism the run's
other markers already use, at the default-visible timing tier, so it needs no new API, no mailbox
field, no protocol change and no log-level flag. A query that could not answer is carried as
``observed=0`` rather than folded into the answer, and the span is emitted whatever it says, so a
reader can tell an unfavourable observation from a missing one. The device times ride the same
mechanism: ``chip.run.runner_run.device_wall`` is the product's own, and
``chip.run.runner_run.device_boundaries`` carries the two marker readings under the same
non-diagnostic capture gate, each with the rc that says why a position is unavailable.

**No device stream waits on the markers.** Recording an event is not a wait and no stream waits on
one, so they add no ordering to the streams they sit in and cannot make a missing production wait
look satisfied. The production completion fence keeps its own completion-only events and its own
contract; these are separate handles with a separate creation flag, because a timestamp needs a
capability the completion flag does not promise.

Retrieving a reading is this event's own bounded completion step and then the timestamp call: the
device having passed the record does not by itself make the timestamp retrievable. The first step
blocks the host thread that reads, and queues nothing, so it adds no device ordering; it is taken
at that run's finalize, once the run's own completion has been established. A reading is then
accepted only when it can be tied to the run that asked — that run recorded that position, exactly
one record has happened since the last attributed reading, and the value advances. Anything else is
unavailable.

Every counted edge belongs entirely to the case that counted it. Three independent filters:

* the records are read only from this worker's own chip children's log files, through a per-file
  byte cursor opened at each file's current size;
* both ends must be runs the case itself submitted, which :class:`_CaseRuns` decides from a
  **dispatch-id floor** taken before the case submits anything — the frames still hold a previous
  case's terminal identities until this case overwrites them, and that case's writer is
  asynchronous, so neither a frame snapshot nor a byte cursor excludes an older edge on its own;
* the four span families are joined on the invocation id every span of one run shares.

**What is not claimed.** The timestamp unit is device-uptime microseconds on a2a3, so a pair whose
two readings land in the same tick is counted separately: the ordering held to the resolution
available, and no sub-microsecond exclusion follows from a 1 MHz reading. It still counts towards
the serialization claim, because the predecessor's marker is ahead of the boundary event consumed
by the successor's wait, while the 1 µs clock can assign both records the same tick. A missing wait
releases the successor while the predecessor's long-running kernel is still executing, which is
visible as overlap at this resolution. A position this run did not record, or whose reading could
not be attributed to it, is *unmeasured* and can never make a case pass.

The depth-one class below runs the same sequence with the key absent. It is the control for both
the "admitted" observation and the records: neither may appear there.

Onboard only, a2a3 host_build_graph: the ordering is queued onto per-run device streams, and the
runtime capability gate answers for exactly that pairing.

Run under pytest, which builds one Worker per class and so gives this class its depth of two. The
standalone ``run_module`` path shares one Worker across every class in the file at the *minimum*
requested depth, so there it needs ``--case early_enqueue`` to select this class on its own.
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
    _OFF_ENTRY_GENERATION,
    _OFF_ENTRY_STATE,
    _TASK_ACCEPTED,
    _TASK_LAUNCHED,
    _mailbox_load_i32,
    _mailbox_load_u64,
    _read_run_entry_identity,
)

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.tools.strace_timing import parse_spans
from tests.st.a2a3.host_build_graph.worker_async_fifo.device_gate import DeviceGate, device_gate_environment

#: The point-in-time host span one joined launch publishes. Its attributes carry both run
#: identities, so a claim belongs to an exact pair, and carry `observed` separately from
#: `unfired` so a failed query reads as a failed query.
_JOIN_SPAN = "chip.run.joined_launch"
#: The run's own host span, whose attributes name the run its invocation belongs to.
_RUN_SPAN = "chip.run"
#: That run's AICPU device wall, whose attributes carry absolute device-counter bounds. Emitted
#: by default: `device_phase_capture_enabled()` is on unless SIMPLER_DEVICE_STRACE_ENABLE=0, and
#: the span tier is the default-visible one.
_DEVICE_WALL_SPAN = "chip.run.runner_run.device_wall"
#: That run's two passive device-boundary marker times, under the same gate. `aic_start` is the
#: instant its AICore stream was released to begin its kernel; `wo_end` is the instant its own
#: AICore kernel had returned. Both are `aclrtEventGetTimestamp` readings — the device's own
#: syscnt at the record — so they are comparable across runs and streams on one device.
_BOUNDARY_SPAN = "chip.run.runner_run.device_boundaries"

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
# The frames a three-set endpoint negotiates. Only the class that requests three sets reads this
# many: at the default request the third frame is never published to.
_THREE_FRAMES = 3
# Per-run spin for the three-set refill case. Longer than the depth-two refill's, because a triple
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
def _frames(worker, count=_FRAME_COUNT):
    """Each run-state entry's ``(address, buffer)``, every view released before this exits.

    ``count`` is how many run-resource sets this Worker's endpoint negotiated; the entry table
    also holds the hand-offs in flight, so it is one per run plus the request frames.

    A view sliced out of the chip mailbox's shared memory is an *export* of it, and an export is
    exactly what makes ``SharedMemory.close()`` raise ``BufferError``. A failing assertion keeps
    the frame locals of everything on the stack alive into the fixture's ``Worker.close()``, so a
    view this module does not release itself becomes a teardown error that replaces the case's own
    finding — which is why this is a scope rather than a plain list.
    """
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
    _protocol, _run_id, slot_id, _generation, dispatch_id, *_rest = identity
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
            return max((identity[4] for identity, _, _ in snapshot), default=0)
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


def _child_log_directory():
    """The directory this worker's chip children append their host logs to.

    The children inherited the parent's logger state at fork, so either the parent was already
    bound and they write where it writes, or neither was and they bind the same process-tree
    spool the parent's own module constant names. One call covers both.
    """
    from _task_interface import _host_log_directory  # noqa: PLC0415
    from simpler.task_interface import _bind_host_log_session_directory  # noqa: PLC0415

    return _host_log_directory() or _bind_host_log_session_directory()


def _attributes(span):
    """One span's ``k=v`` attribute string as a dict."""
    return dict(pair.split("=", 1) for pair in span.attrs.split() if "=" in pair)


def _join_record(span):
    """One joined-launch span as a record, or a marker for one that did not survive its write."""
    attributes = _attributes(span)
    try:
        return {
            "pid": span.pid,
            "inv": span.inv,
            "successor": (int(attributes["s_disp"]), int(attributes["s_slot"])),
            "predecessor": (int(attributes["p_disp"]), int(attributes["p_slot"])),
            "successor_epoch": int(attributes["s_epoch"]),
            "predecessor_epoch": int(attributes["p_epoch"]),
            "observed": attributes["observed"] == "1",
            "unfired": attributes["unfired"] == "1",
            "query_rc": int(attributes["rc"]),
        }
    except (KeyError, ValueError):
        # The logger marks a field it truncated with `~`. Keep the raw text rather than dropping
        # it: a record that cannot be read is a different failure from no record at all.
        return {"pid": span.pid, "inv": span.inv, "malformed": span.attrs}


class _RunTrace:
    """A byte cursor over each of this worker's chip children's host-log files.

    The host log is one append-only file per process (``host.<pid>.log``), so a window into it is
    a byte offset per file. A count over the concatenation of several files is not a cursor: a
    file that sorts earlier appending between two reads shifts every later record, which both
    admits records from before the window and hides the ones inside it.

    Reading only this worker's own children, and only whole lines, is the other half of
    attribution — a record still has to name a run the case submitted, which
    :func:`_established_pairs` requires.

    Each cursor opens at its files' current size, so its window begins where it was created: an
    earlier case on the same worker, or an earlier session that happened to reuse a pid, cannot
    supply a record to a later one.

    Four span families are collected, joined on ``(pid, invocation)``, which every span of one
    run shares:

    ``chip.run``                              the run's identity, so an invocation can be named.
    ``chip.run.runner_run.device_wall``       that run's absolute AICPU-wall bounds.
    ``chip.run.runner_run.device_boundaries`` that run's AICore release instant and the instant
                                              its own AICore kernel had returned.
    ``chip.run.joined_launch``                which pairs were joined, and what the successor read
                                              of its predecessor's boundary once its submission
                                              had succeeded.
    """

    def __init__(self, worker):
        directory = Path(_child_log_directory())
        self._pids = list(worker._chip_pids)  # noqa: SLF001 -- white-box child attribution
        self._paths = {pid: directory / f"host.{pid}.log" for pid in self._pids}
        self._offsets = {pid: self._size(pid) for pid in self._pids}
        #: ``(pid, inv)`` -> the ``(dispatch id, pipeline slot)`` that invocation ran.
        self.run_of_invocation: dict[tuple, tuple] = {}
        #: Parent submission id -> the native run keys published for that submission.
        self.keys_by_run_id: dict[int, set[tuple]] = {}
        #: ``(pid, inv)`` -> that run's AICPU device wall, as absolute counter ticks.
        self.wall_of_invocation: dict[tuple, dict] = {}
        #: ``(pid, inv)`` -> that run's two device-boundary marker times, or their reasons.
        self.boundary_of_invocation: dict[tuple, dict] = {}

    def _size(self, pid):
        try:
            return self._paths[pid].stat().st_size
        except OSError:
            return 0

    @property
    def pids(self):
        """The chip children whose records this cursor will accept."""
        return list(self._pids)

    def take(self):
        """Every joined-launch record appended since the previous call.

        The other three families are folded into this cursor's own state rather than returned:
        they are looked up by invocation, not iterated.
        """
        fresh = []
        for pid in self._pids:
            blob = b""
            with contextlib.suppress(OSError):
                blob = self._paths[pid].read_bytes()
            window = blob[self._offsets[pid] :]
            consumed = window.rfind(b"\n") + 1
            if consumed <= 0:
                continue
            self._offsets[pid] += consumed
            lines = window[:consumed].decode("utf-8", errors="replace").splitlines()
            for span in parse_spans(lines):
                if span.pid != pid:
                    continue
                if span.name == _JOIN_SPAN:
                    fresh.append(_join_record(span))
                elif span.name == _RUN_SPAN:
                    self._note_identity(pid, span)
                elif span.name == _DEVICE_WALL_SPAN:
                    self._note_wall(pid, span)
                elif span.name == _BOUNDARY_SPAN:
                    self._note_boundaries(pid, span)
        return fresh

    def _note_identity(self, pid, span):
        attributes = _attributes(span)
        with contextlib.suppress(KeyError, ValueError):
            key = (int(attributes["dispatch_id"]), int(attributes["slot_id"]))
            self.run_of_invocation[pid, span.inv] = key
            run_id = int(attributes["run_id"])
            self.keys_by_run_id.setdefault(run_id, set()).add(key)

    def submitted_keys(self, run_ids):
        """Resolve exact native identities in parent submission order."""
        matches = [self.keys_by_run_id.get(run_id, set()) for run_id in run_ids]
        if any(len(keys) != 1 for keys in matches):
            return None
        keys = [next(iter(keys)) for keys in matches]
        return keys if len(set(keys)) == len(run_ids) else None

    def _note_wall(self, pid, span):
        attributes = _attributes(span)
        with contextlib.suppress(KeyError, ValueError):
            self.wall_of_invocation[pid, span.inv] = {
                "device": int(attributes["dev_id"]),
                "start": int(attributes["dev_start_cycle"]),
                "end": int(attributes["dev_end_cycle"]),
                "hz": int(attributes["dev_cnt_hz"]),
            }

    def _note_boundaries(self, pid, span):
        """One run's marker times. A position with a non-zero rc carries no time, by construction.

        The emitter writes 0 for an unavailable position and the rc that says why, so a reader
        must check the rc rather than the value — a zero could not otherwise be told from an
        absence.
        """
        attributes = _attributes(span)
        with contextlib.suppress(KeyError, ValueError):
            aicore_rc = int(attributes["aic_rc"])
            whole_operator_rc = int(attributes["wo_rc"])
            self.boundary_of_invocation[pid, span.inv] = {
                "device": int(attributes["dev_id"]),
                "aicore_start": int(attributes["aic_start"]) if aicore_rc == 0 else None,
                "aicore_rc": aicore_rc,
                "whole_operator_end": int(attributes["wo_end"]) if whole_operator_rc == 0 else None,
                "whole_operator_rc": whole_operator_rc,
                "hz": int(attributes["ts_hz"]),
            }

    def _of_run(self, table, pid, run_key):
        for (row_pid, inv), row in table.items():
            if row_pid == pid and self.run_of_invocation.get((row_pid, inv)) == run_key:
                return row
        return None

    def wall_of_run(self, pid, run_key):
        """That run's AICPU device wall on this child, or None while it has not been published."""
        return self._of_run(self.wall_of_invocation, pid, run_key)

    def boundaries_of_run(self, pid, run_key):
        """That run's marker times on this child, or None while they have not been published."""
        return self._of_run(self.boundary_of_invocation, pid, run_key)


def _established_pairs(records, case_runs):
    """The pairs whose ordering the records actually establish.

    A record counts only when the query answered *and* the predecessor's whole-operator boundary
    had not fired: that pair's successor completed its native submission before its predecessor
    completed. A failed query counts for neither side.

    Both ends must also be runs *this case* submitted, and must differ. A dispatch id is unique
    within one worker thread but restarts at 1 in each, and a previous case on the same Worker
    leaves both its terminal identities in the frames — so without :class:`_CaseRuns` an older
    edge could be counted towards this case's refill.
    """
    return {
        (record["predecessor"], record["successor"])
        for record in records
        if record.get("observed")
        and record.get("unfired")
        and record["successor"] != record["predecessor"]
        and record["successor"] in case_runs
        and record["predecessor"] in case_runs
    }


def _whole_operator_order(trace, records, case_runs):
    """Split the established pairs by the *whole-operator* relation on the device's own clock.

    Returns ``(ordered, overlapping, within_tick, unmeasured)``:

    * **ordered** — the successor's AICore stream was released *strictly after* the predecessor's
      own AICore kernel had returned. This is the whole-operator serialization the queued wait
      constructs, measured rather than inferred.
    * **overlapping** — the successor was released before that instant. A real failure of the
      ordering edge, whichever tier it happened on.
    * **within_tick** — the two readings are the same tick. The predecessor's marker is queued
      ahead of the boundary event consumed by the successor's wait, but the 1 µs device clock can
      assign those distinct operations the same value. This shows no measurable overlap, not
      strict ordering below one tick. A missing wait instead releases the successor while the
      predecessor's long-running kernel is still executing and lands in ``overlapping``. The
      cases therefore hold the serialization claim against ``ordered | within_tick``.
    * **unmeasured** — a position was unavailable, the two runs report different devices, or the
      two readings are on different tick rates. Never a pass.

    The two readings come from separate passive markers: the successor's on its AICore stream
    after any cross-run wait and before its kernel launch, the predecessor's on its AICPU stream
    behind the wait on its *own* AICore boundary. Both are `aclrtEventGetTimestamp` values, which
    the SDK documents as "get syscnt when event recorded" — one chip-wide counter read at the
    instant the stream reached the record — which is what makes a reading taken on one stream
    comparable with one taken on another. No stream waits on either marker, so neither can make a
    missing production wait appear satisfied, and retrieving one queues nothing.

    A position is unavailable when this run did not record it, when its event could not be created
    or recorded, when its completion step or the timestamp call failed, when a recorded generation
    went unread, or when the value did not advance — the last three being how a value belonging to
    another run on the same re-recorded event is excluded. `aic_rc` / `wo_rc` carry which, and an
    unavailable position never becomes a time.
    """
    pids = {record["pid"] for record in records if not record.get("malformed")}
    ordered, overlapping, within_tick, unmeasured = set(), set(), set(), set()
    for pair in _established_pairs(records, case_runs):
        decided = False
        for pid in pids:
            ahead = trace.boundaries_of_run(pid, pair[0])
            behind = trace.boundaries_of_run(pid, pair[1])
            if ahead is None or behind is None:
                continue
            if ahead["device"] != behind["device"] or ahead["hz"] != behind["hz"]:
                continue
            end = ahead["whole_operator_end"]
            start = behind["aicore_start"]
            if end is None or start is None:
                continue
            decided = True
            if start > end:
                ordered.add(pair)
            elif start == end:
                within_tick.add(pair)
            else:
                overlapping.add(pair)
        if not decided:
            unmeasured.add(pair)
    return ordered, overlapping, within_tick, unmeasured


def _non_overlapping_whole_operator_pairs(trace, records, case_runs):
    """Pairs whose markers show no overlap at the device clock's resolution."""
    ordered, _, within_tick, _ = _whole_operator_order(trace, records, case_runs)
    return ordered | within_tick


def _boundary_detail(trace, pairs):
    """Per-pair marker readings, for a failure message that names why rather than only that."""
    detail = {}
    for pid in trace.pids:
        for pair in pairs:
            ahead = trace.boundaries_of_run(pid, pair[0])
            behind = trace.boundaries_of_run(pid, pair[1])
            detail[pair] = {"predecessor": ahead, "successor": behind}
    return detail


def _device_execution_order(trace, records, case_runs):
    """Split the established pairs by what the device's own clock says about them.

    Returns ``(ordered, overlapping, unmeasured)``. A pair is *ordered* when the successor's
    device wall begins no earlier than the predecessor's ends, *overlapping* when it begins
    earlier, and *unmeasured* when either wall has not been published.

    ``dev_start_cycle`` / ``dev_end_cycle`` are absolute ticks of the device's free-running
    system counter — CNTVCT_EL0 rescaled into the platform's profiling-counter unit — which is
    never reset per run. Two runs' ticks on one device are therefore directly comparable, which
    is what makes this a statement about device execution rather than about host submission
    order, and it is the comparison the emitter documents as its purpose. A pair whose two runs
    report different ``dev_id`` is not compared at all.

    **This is the AICPU run wall, and it is bounded supporting evidence.** The wall brackets
    `aicpu_execute`, which returns once the AICore workers have answered the handshake — not once
    their kernels have returned. So an ordered pair here establishes that the device ran the two
    runs' AICPU work serially and in that order, and it **cannot falsify** a missing
    successor-AICore wait. An *overlap* is still a real failure, which is why the cases assert on
    it. The whole-operator relation is :func:`_whole_operator_order`, which is what decides.
    """
    pids = {record["pid"] for record in records if not record.get("malformed")}
    ordered, overlapping, unmeasured = set(), set(), set()
    for pair in _established_pairs(records, case_runs):
        walls = [
            (trace.wall_of_run(pid, pair[0]), trace.wall_of_run(pid, pair[1]))
            for pid in pids
            if trace.wall_of_run(pid, pair[0]) is not None and trace.wall_of_run(pid, pair[1]) is not None
        ]
        comparable = [(ahead, behind) for ahead, behind in walls if ahead["device"] == behind["device"]]
        if not comparable:
            unmeasured.add(pair)
            continue
        for ahead, behind in comparable:
            bucket = ordered if behind["start"] >= ahead["end"] else overlapping
            bucket.add(pair)
    return ordered, overlapping, unmeasured


def _chain_pairs(pairs):
    """The pairs that form a path `a -> b -> c`, or an empty set when none do.

    Two adjacent orderings over three runs are what makes a three-deep sequence provably serial:
    one pair alone leaves the third run unplaced.
    """
    by_predecessor: dict = {}
    for predecessor, successor in pairs:
        by_predecessor.setdefault(predecessor, set()).add(successor)
    chained = set()
    for predecessor, successors in by_predecessor.items():
        for successor in successors:
            for tail in by_predecessor.get(successor, ()):
                chained.add((predecessor, successor))
                chained.add((successor, tail))
    return chained


def _chained(pairs):
    """Whether some pair's predecessor is another pair's successor.

    What separates one chain of refills from two unrelated openings: a run that was the
    successor of one early enqueue going on to be the predecessor of the next.
    """
    successors = {successor for _, successor in pairs}
    return any(predecessor in successors for predecessor, _ in pairs)


def _await_records(cursor, records, budget_s, satisfied):
    """Drain into ``records`` until ``satisfied``, or until the budget runs out.

    The child's writer is asynchronous and the parent's flush drains only the parent's own sink,
    so a read taken straight after ``wait()`` is no guarantee that the child's record has been
    written. This polls instead, and returns on the budget rather than raising, so the caller's
    own assertion names which half was missing.
    """
    deadline = time.monotonic() + budget_s
    while True:
        records.extend(cursor.take())
        if satisfied(records):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def _wait_for_one_launched_frame(worker, timeout):
    with _frames(worker) as frames:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snapshot = _coherent_snapshot(frames)
            if snapshot is not None and any(state == _TASK_LAUNCHED for _, state, _ in snapshot):
                return
            time.sleep(0.001)
        raise AssertionError("no run reached its device launch fence")


# Record rows are positional, and both streams end with the epoch their producer stamped:
#   aicore_tasks    [core, task_token, reg_task_id, start, end, receive_to_start, run_epoch]
#   scheduler_tasks [core, reg_task_id, dispatch_time, finish_time, run_epoch]
# `reg_task_id` is a per-core dispatch sequence, not a run-unique name: two runs, and two
# cores within one run, may legitimately carry the same value. Ownership is read from the
# trailing `run_epoch` only.
_STREAM_WIDTHS = {"aicore_tasks": 7, "scheduler_tasks": 5}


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

    Separate from the overlap assertions because it checks a different thing: not that the runs
    overlapped, but that overlapping did not let one run's collection reach the other's file.
    Ownership is read from the per-record ``run_epoch``, the one field whose value names a run:
    the file's own rows say which run they belong to rather than the filename saying it for them.
    """
    assert len(artifacts) >= 2, (
        f"expected one swimlane artifact per collecting run, found {len(artifacts)}; the prefix held {found_paths}"
    )

    epochs = [a["metadata"]["collection"]["run_epoch"] for a in artifacts]
    assert len(set(epochs)) == len(epochs), f"two artifacts claimed the same run epoch: {epochs}"
    assert all(e != 0 for e in epochs), f"an artifact published the no-identity epoch: {epochs}"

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
        epoch = collection["run_epoch"]
        where = f"run {epoch}"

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

        # Record ownership, on the records themselves. Two runs collecting at once share every
        # pool and every ready queue, so a buffer routed by the wrong epoch is the failure this
        # checks. `aicore_tasks` is present at every level; `scheduler_tasks` only from level 2,
        # so the streams checked follow the level rather than being assumed, and each one has to
        # carry rows on its own -- a stream that published nothing is unchecked, not clean.
        streams = ["aicore_tasks"] + (["scheduler_tasks"] if expected_level >= 2 else [])
        for stream in streams:
            rows = _record_rows(artifact, stream, where)
            assert rows, f"{where} published no {stream} records, so that stream's ownership is unchecked"
            for row in rows:
                assert row[-1] == epoch, f"{where} published a {stream} record stamped for run {row[-1]}: {row}"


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


class _EarlyEnqueueBase(SceneTestCase):
    """The two-run sequence, shared by the opt-in class and its depth-one control."""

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

    def _submit_vector(self, worker, arg_buffers, output_prefix, *, spin_iters=0, gate_address=None):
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
            enable_chip_swimlane=type(self)._SWIMLANE_LEVEL,
            output_prefix=output_prefix,
        )

        def graph(orch, _args, _cfg):
            chip_args = _chip_args(arg_buffers, vector_signature, control)
            orch.submit_next_level(vector_handle, chip_args, config, worker=0)

        return worker.submit(graph)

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

    def _run_two_and_observe(self, worker, output_prefix, case_runs):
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
        second = self._submit_vector(worker, second_bufs, output_prefix)

        overlapped = self._observe_two_launched_runs(worker, 60.0, case_runs)
        first.wait()
        second.wait()
        torch.testing.assert_close(first_out, first_expected)
        torch.testing.assert_close(second_out, second_expected)
        return overlapped


@scene_test(level=3, runtime="host_build_graph")
class TestEarlyEnqueueDepthTwo(_EarlyEnqueueBase):
    """At ``launch_depth=2`` a successor's work reaches the device while its predecessor runs."""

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
            "config": {"device_count": 1, "num_sub_workers": 0, "launch_depth": 2},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        # The standalone path shares one Worker across every class in the file at the minimum
        # requested depth, so this class only gets its two when it is selected on its own. Say
        # so here rather than letting the admission assertion report a depth-one run as a
        # regression.
        assert worker._launch_depth == 2, (  # noqa: SLF001 -- scene-test validation
            "this class needs a Worker at launch_depth=2; run it under pytest, or standalone "
            "with --case early_enqueue so no depth-one class shares the Worker"
        )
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

            # The mailbox observation above shows two runs launched at once. This shows *when*: a
            # record taken after the successor's native submission returned success, reporting
            # the identified predecessor's whole-operator boundary still unfired. That places
            # the completed enqueue before the predecessor's completion, which no host-side
            # signal can. The child's writer is asynchronous, so the record is waited for — and
            # so is the device wall, which is published later, at each run's finalize.
            records: list[dict] = []
            _await_records(
                trace,
                records,
                _EVIDENCE_BUDGET_S,
                lambda seen: bool(_non_overlapping_whole_operator_pairs(trace, seen, case_runs)),
            )

        assert len(case_runs) <= 2, (
            f"more runs than this case submitted were attributed to it: {case_runs.sorted_keys()} "
            f"above dispatch floor {case_runs.floor}"
        )
        assert records, (
            f"no joined-launch record reached this process from children {trace.pids}, so nothing carried the ordering"
        )
        established = _established_pairs(records, case_runs)
        assert established, (
            f"no joined launch found its predecessor's boundary unfired for a pair of runs this "
            f"case submitted; this case's runs={case_runs.sorted_keys()} above dispatch floor "
            f"{case_runs.floor}, records={records}"
        )

        # What the device itself did with the pair whose submissions overlapped. This is the
        # whole-operator relation: the successor's AICore stream was released only after the
        # predecessor's own AICore kernel had returned.
        ordered, overlapping, within_tick, unmeasured = _whole_operator_order(trace, records, case_runs)
        non_overlapping = ordered | within_tick
        assert not overlapping, (
            f"a joined successor's AICore stream was released before its predecessor's whole "
            f"operator had finished, so the queued ordering edge did not hold: {sorted(overlapping)}; "
            f"{_boundary_detail(trace, overlapping)}"
        )
        assert non_overlapping, (
            f"no pair this case submitted has comparable whole-operator boundary readings: "
            f"unmeasured={sorted(unmeasured)}; {_boundary_detail(trace, established)}"
        )

        # The AICPU walls, as bounded supporting evidence: an overlap there is a failure too.
        _, wall_overlapping, _ = _device_execution_order(trace, records, case_runs)
        assert not wall_overlapping, (
            f"a joined pair's AICPU device walls overlap: {sorted(wall_overlapping)}; walls={trace.wall_of_invocation}"
        )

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

        def chain_proved(seen):
            keys = trace.submitted_keys(run_ids)
            if keys is None:
                return False
            required = set(zip(keys, keys[1:]))
            return required.issubset(_non_overlapping_whole_operator_pairs(trace, seen, set(keys)))

        _await_records(trace, records, _EVIDENCE_BUDGET_S, chain_proved)
        keys = trace.submitted_keys(run_ids)
        assert keys is not None, f"missing or ambiguous identities for submissions {run_ids}: {trace.keys_by_run_id}"
        required = set(zip(keys, keys[1:]))
        case_runs = set(keys)
        established = _established_pairs(records, case_runs)
        assert required.issubset(established), (
            f"missing early-enqueue edges {sorted(required - established)}; records={records}"
        )
        ordered, overlapping, within_tick, unmeasured = _whole_operator_order(trace, records, case_runs)
        assert not overlapping, (
            f"whole operators overlapped: {sorted(overlapping)}; {_boundary_detail(trace, overlapping)}"
        )
        assert required.issubset(ordered | within_tick), (
            f"missing whole-operator boundary evidence: {sorted(required - (ordered | within_tick))}; "
            f"unmeasured={sorted(unmeasured)}; {_boundary_detail(trace, required)}"
        )
        _, wall_overlapping, _ = _device_execution_order(trace, records, case_runs)
        assert not wall_overlapping, f"AICPU device walls overlapped: {sorted(wall_overlapping)}"


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True)
class TestEarlyEnqueueDepthTwoSwimlane(_EarlyEnqueueBase):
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
            "config": {"device_count": 1, "num_sub_workers": 0, "launch_depth": 2},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        assert worker._launch_depth == 2, (  # noqa: SLF001 -- scene-test validation
            "this class needs a Worker at launch_depth=2; run it under pytest, or standalone "
            "with --case early_enqueue_swimlane so no depth-one class shares the Worker"
        )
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

            records: list[dict] = []
            _await_records(
                trace,
                records,
                _EVIDENCE_BUDGET_S,
                lambda seen: bool(_non_overlapping_whole_operator_pairs(trace, seen, case_runs)),
            )

            # Retention hands each run's records to a background writer, so the files exist only
            # once a flush has published everything closed up to here. A failing flush is also
            # how a loss this collector could not charge would surface, which is why it is
            # asserted rather than ignored.
            st_worker.flush_diagnostics()
            artifacts, found_paths = _published_artifacts(output_prefix)

        assert records, (
            f"no joined-launch record reached this process from children {trace.pids}, so nothing carried the ordering"
        )
        established = _established_pairs(records, case_runs)
        assert established, (
            "no pair was established with collection enabled: the successor's submission never "
            f"completed while its predecessor's boundary was unfired. records={records}"
        )
        ordered, overlapping, within_tick, unmeasured = _whole_operator_order(trace, records, case_runs)
        assert not overlapping, (
            f"the device overlapped whole operators for {overlapping}, which the ordering must prevent"
        )
        assert ordered or within_tick, (
            f"no established pair could be placed on the device clock: unmeasured={unmeasured}"
        )

        _assert_per_run_artifacts(artifacts, found_paths, expected_level=type(self)._SWIMLANE_LEVEL)


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True)
class TestEarlyEnqueueDepthTwoSwimlaneLevelOne(TestEarlyEnqueueDepthTwoSwimlane):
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
            "config": {"device_count": 1, "num_sub_workers": 0, "launch_depth": 2},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        assert worker._launch_depth == 2, (  # noqa: SLF001 -- scene-test validation
            "this class needs a Worker at launch_depth=2; run it under pytest, or standalone "
            "with --case early_enqueue_swimlane_level_one so no depth-one class shares the Worker"
        )
        self.test_two_collecting_runs_overlap_and_each_publishes_its_own("a2a3", worker)


@scene_test(level=3, runtime="host_build_graph")
class TestEarlyEnqueueDepthOneControl(_EarlyEnqueueBase):
    """Without the key, the same sequence keeps the successor off the device until promotion."""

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
        self.test_no_overlap_without_the_opt_in("a2a3", worker)

    def test_no_overlap_without_the_opt_in(self, st_platform, st_worker):
        """The control for the admission observation, and for the records that follow it.

        No overlap is expected, so no joined launch is either: the same spans that carry the
        depth-two evidence must be absent here. An assertion on their absence is what makes
        them evidence rather than a marker the lane emits regardless of depth.
        """
        if st_platform != "a2a3":
            pytest.skip("early enqueue is gated to a2a3 onboard host_build_graph")
        trace = _RunTrace(st_worker)
        with _frames(st_worker) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with tempfile.TemporaryDirectory(prefix="simpler-early-enqueue-control-") as output_prefix:
            assert not self._run_two_and_observe(st_worker, output_prefix, case_runs), (
                "two runs were launched and accepted at once with launch_depth unset, so the depth-two "
                "observation measures nothing the serial path did not already do"
            )
            # Any record at all is a failure here, so no case-run filter is applied: this class
            # has its own Worker and its own children, and the cursor reads only their files from
            # the size they had before the case began.
            records: list[dict] = []
            _await_records(trace, records, _EVIDENCE_BUDGET_S, lambda seen: bool(seen))
        assert not records, f"a joined launch was recorded with launch_depth unset: {records}"


@scene_test(level=3, runtime="host_build_graph")
class TestDeviceResultChain(_EarlyEnqueueBase):
    """``A(x) -> y -> B(y) -> z -> C(z)``: a successor consumes a predecessor's device output.

    The same early-enqueue capability, with the intermediate results staying on the device. Each
    successor names its predecessor's output buffer by device address alone, so the caller neither
    waits for the predecessor nor copies the bytes anywhere, and the device still runs one whole
    operator at a time.

    What each check can see, and what it cannot:

    chained    the final result is the arithmetic of all three runs composed, and each
               intermediate is read back separately afterwards. Composition is the only way the
               final value can be right, which is what makes this a chain rather than three runs
               that happened to agree.
    on device  ``y`` and ``z`` are allocated on child rank 0, and the only host transfers
               the case makes are the initial copy-in and the closing read-back. Nothing in the
               chain round-trips, because there is no call that would.
    enqueued   a named pair's successor completed its native submission while the identified
               predecessor's whole-operator boundary was still unfired, and the device then ran
               that pair one operator at a time in that order. Both come from the records the
               two-run case above reads, through the same cursor and the same case-run filter.
               With device arguments this is what could not happen before: the lane refused every
               device tensor outright, whatever its owner.
    refilled   three runs pass through two pipeline slots with no ``wait`` between submissions, so
               the third is admitted by a retirement rather than by the caller draining anything.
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
            "config": {"device_count": 1, "num_sub_workers": 0, "launch_depth": 2},
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        assert worker._launch_depth == 2, (  # noqa: SLF001 -- scene-test validation
            "this class needs a Worker at launch_depth=2; run it under pytest, or standalone "
            "with --case device_chain so no depth-one class shares the Worker"
        )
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

            records: list[dict] = []
            _await_records(
                trace,
                records,
                _EVIDENCE_BUDGET_S,
                lambda seen: bool(_established_pairs(seen, case_runs)),
            )

            established = _established_pairs(records, case_runs)
            assert established, (
                "no pair this chain submitted was recorded with its successor's submission complete and "
                f"its predecessor's whole-operator boundary still unfired: records={records}, "
                f"case runs={case_runs.sorted_keys()}; trace kept at {output_prefix}"
            )

            ordered, overlapping, within_tick, unmeasured = _whole_operator_order(trace, records, case_runs)
            assert not overlapping, (
                f"a chained successor's AICore stream was released before its predecessor's whole operator "
                f"had finished: {sorted(overlapping)}; {_boundary_detail(trace, overlapping)}; "
                f"trace kept at {output_prefix}"
            )
            assert ordered | within_tick, (
                f"no chained pair has comparable whole-operator boundary readings: unmeasured={sorted(unmeasured)}; "
                f"{_boundary_detail(trace, established)}; trace kept at {output_prefix}"
            )
            shutil.rmtree(output_prefix, ignore_errors=True)
        finally:
            stop.set()
            sampler.join(timeout=5.0)
            _release_chain_buffers(memory, handles, intermediates)


@scene_test(level=3, runtime="host_build_graph")
class TestThreeRunCapacity(_EarlyEnqueueBase):
    """At ``pipeline_depth=3`` a third run reaches the device while the first is still executing.

    ``launch_depth`` alone cannot produce this: a launched run holds its resource set for its whole
    life, so with two sets the third submission waits for a retirement however deep the launch
    budget is. Requesting three sets is what lets the third run be prepared and accepted, and the
    device still runs one whole operator at a time — each launch is queued behind the boundary of
    the run immediately ahead of it.

    What each check can see:

    accepted   three different runs were observed launched and accepted at one instant, read from
               a coherent mailbox snapshot, while none of them had finished.
    ordered    the whole-operator boundaries of the pairs the children recorded do not overlap and
               follow submission order, so three accepted runs did not become three concurrent
               operators.
    distinct   every run's own output is correct, so the three sets held three runs' parameters,
               graphs and results rather than sharing any of them.
    refilled   a run submitted after the first retired was itself observed launched alongside two
               others, which is the freed set carrying a later run rather than one opening window.
    """

    CASES = [
        {
            "name": "three_run_capacity",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
                "launch_depth": 3,
                "pipeline_depth": 3,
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
        # Both paths give this class its own Worker: pytest builds one per class, and the
        # standalone path partitions its groups by requested capacity. A Worker here at any other
        # budget means this case is reading a Worker that is not the one it asked for.
        assert worker._launch_depth == 3, (  # noqa: SLF001 -- scene-test validation
            f"this class needs a Worker at launch_depth=3, got {worker._launch_depth}"  # noqa: SLF001
        )
        assert worker._pipeline_depth_request == 3, (  # noqa: SLF001 -- scene-test validation
            f"this class needs a Worker at pipeline_depth=3, got {worker._pipeline_depth_request}"  # noqa: SLF001
        )

    def _observe_three_launched_runs(self, worker, timeout, case_runs):
        """Watch for three different runs launched and accepted at once.

        Returns the keys of the runs seen together, or None when the window closed without three
        of them ever being visible at one instant. Every sampled frame's runs are recorded in
        ``case_runs`` so the ordering records can be held to this case's own runs.
        """
        with _frames(worker, _THREE_FRAMES) as frames:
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
        with _frames(st_worker, _THREE_FRAMES) as floor_entries:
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

            # What the device then did with the pairs the children recorded: the ordering edge is
            # the same one the two-run case reads, and three accepted runs must not have become
            # three concurrent operators.
            records: list[dict] = []
            _await_records(
                trace,
                records,
                _EVIDENCE_BUDGET_S,
                lambda seen: len(_chain_pairs(_non_overlapping_whole_operator_pairs(trace, seen, case_runs))) >= 2,
            )
            assert records, (
                f"no joined-launch record reached this process from children {trace.pids}, so nothing carried "
                f"the ordering of the three accepted runs"
            )
            ordered, overlapping, within_tick, unmeasured = _whole_operator_order(trace, records, case_runs)
            assert not overlapping, (
                f"a joined successor's AICore stream was released before its predecessor's whole operator had "
                f"finished: {sorted(overlapping)}; {_boundary_detail(trace, overlapping)}"
            )
            # Both adjacent pairs, not just one: three accepted runs are only proved serial if the
            # second was ordered behind the first *and* the third behind the second. `_chained`
            # keeps the pairs that form that path, so two of them over three runs is the chain.
            non_overlapping = ordered | within_tick
            chain = _chain_pairs(non_overlapping)
            assert len(chain) >= 2, (
                f"the three accepted runs were not shown ordered end to end: chained={sorted(chain)}, "
                f"comparable={sorted(non_overlapping)}, unmeasured={sorted(unmeasured)}; "
                f"{_boundary_detail(trace, _established_pairs(records, case_runs))}"
            )
            assert len({key for pair in chain for key in pair}) == _THREE_FRAMES, (
                f"the ordered chain does not span all three runs: chained={sorted(chain)}"
            )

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
                    file. Three retained runs is the whole backlog this capability grants, so
                    sixteen of them over three sets is collection being sustained across reused
                    resources: each admission past the third waited for a publication to return
                    the capacity it took, and no run took another's identity on the way through.

        No count here bounds concurrency from above: the mailbox this reads has three frames, so
        a fourth simultaneous run would not be visible in it at all.

        What the reuse observation is: the mailbox showing a set under a second run's identity.
        That is a physical observation of the set being handed on, and the production path only
        hands it on after the earlier run's lifetime closed — but this case reads the handover, it
        does not witness each step of that closure.
        """
        if st_platform != "a2a3":
            pytest.skip("three-run capacity is gated to a2a3 onboard host_build_graph")
        self._require_three_sets(st_worker)
        level = type(self)._SWIMLANE_LEVEL
        with _frames(st_worker, _THREE_FRAMES) as floor_entries:
            case_runs = _CaseRuns(floor_entries)
        with _frames(st_worker, _THREE_FRAMES) as frames:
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
                        if len(keys) == _THREE_FRAMES:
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
            assert widest == _THREE_FRAMES, (
                f"the widest instant held {widest} launched run(s), so three runs were never in flight over the "
                f"three sets this Worker was granted: per-set dispatch ids {dispatches_by_slot}"
            )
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


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True)
class TestThreeRunCapacitySwimlane(TestThreeRunCapacity):
    """The three-run shape with swimlane collection on, at ``SCHEDULE_TIMING``.

    The capability this covers: enabling collection used to decide which launches the lane
    permits. At three resource sets a collecting run was refused the join outright and waited to
    reach the front, so the collected pipeline was shallower than the one the same Worker runs
    without collection. Three collecting runs must now reach the device together, the device must
    still run them one whole operator at a time, and each must publish its own file.

    It adds no case of its own, and that is the point: setting ``_SWIMLANE_LEVEL`` puts every run
    the inherited cases submit at this level, so those cases *execute here* against collecting
    runs rather than being cited from the class above. Both of them then end on this class's own
    extra evidence, which only a collecting run can produce — one published artifact per run, each
    carrying its own identity:

    - ``test_three_runs_are_launched_and_accepted_at_once`` — three collecting runs accepted at
      one instant, the device order they then took, and three separate files.
    - ``test_sixteen_runs_keep_refilling_the_sets_they_retire`` — the same three sets turning over
      sixteen collecting runs, and sixteen separate files. Three retained runs is the whole
      backlog granted, so this is where publication has to keep returning capacity.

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
                "launch_depth": 3,
                "pipeline_depth": 3,
            },
            "params": {},
        },
    ]


@scene_test(level=3, runtime="host_build_graph", collect_across_runs=True)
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
                "launch_depth": 3,
                "pipeline_depth": 3,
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


#: Run-resource sets a case asks for when it is proving the capacity has no fixed number in it.
#: Above the three every per-set owner used to be laid out for, so a pass here cannot be a pass on
#: a width that happened to exist.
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


class _WorkedCapacityObserver(_EntrySampler):
    """The worked example's evidence: sets held, runs launched, and how each set turned over.

    `widest_held` is the capacity actually in use at one instant, taken from the entry generations'
    parity; `widest` is how many of those were launched and accepted. They are different numbers,
    and keeping them apart is what separates the grant from the launch budget.

    `frontiers` records the highest dispatch id at each new widest instant, so a width reached once
    can be told from one reached again over later runs. `dispatches_by_slot` records the order each
    set carried, which is what shows a set passing from one run to its successor.
    """

    def __init__(self, worker, entries, case_runs, chip_index=0):
        super().__init__(worker, entries, case_runs, chip_index)
        self.widest = 0
        self.widest_held = 0
        self.held_sets: set[int] = set()
        self.frontiers: list[int] = []
        self.dispatches_by_slot: dict[int, list[int]] = {}

    def observe(self, snapshot) -> None:
        held = _held_run_sets(self._entries)
        if held is not None:
            self.held_sets.update(held)
            self.widest_held = max(self.widest_held, len(held))
        keys = _launched_run_keys(snapshot)
        if not keys:
            return
        if len(keys) >= self.widest and len(keys) > 1:
            self.widest = len(keys)
            self.frontiers.append(max(dispatch_id for dispatch_id, _ in keys))
        for dispatch_id, slot_id in keys:
            seen = self.dispatches_by_slot.setdefault(slot_id, [])
            if not seen or seen[-1] != dispatch_id:
                seen.append(dispatch_id)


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


@scene_test(level=3, runtime="host_build_graph")
class TestRunCapacityBeyondTheOldCeiling(_EarlyEnqueueBase):
    """At ``pipeline_depth=5`` five runs are in flight at once, which no fixed layout could carry.

    Three was the width every per-set owner used to be built for, so a request of five is the
    claim this capacity has no number in it any more: the arena, the mailbox, the per-run runner
    storage, the wait table and the workspace ledger are each sized to what this Worker asked for.

    What each check can see:

    granted    the endpoint negotiated five task frames, so five runs have somewhere to go.
    accepted   five different runs were observed launched and accepted at one coherent instant.
    distinct   every run's own output is correct, so five sets held five runs' parameters, graphs
               and results rather than sharing any of them.
    """

    CASES = [
        {
            "name": "capacity_beyond_the_old_ceiling",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
                "launch_depth": _WIDE_SETS,
                "pipeline_depth": _WIDE_SETS,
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
        assert worker._pipeline_depth_request == _WIDE_SETS, (  # noqa: SLF001 -- scene-test validation
            f"this class needs a Worker at pipeline_depth={_WIDE_SETS}, got {worker._pipeline_depth_request}"  # noqa: SLF001
        )
        # The grant, not the request: a backend that clamped would leave this class asserting a
        # capacity the child never gave it, which is exactly the state this case exists to refuse.
        negotiated = worker._chip_run_resource_set_counts[0]  # noqa: SLF001 -- scene-test validation
        assert negotiated == _WIDE_SETS, (
            f"the a2a3 endpoint granted {negotiated} run-resource sets for a {_WIDE_SETS}-set request, so the "
            f"capacity was clamped somewhere and nothing below could observe it"
        )

    def test_five_runs_are_launched_and_accepted_at_once(self, st_platform, st_worker):
        """Five accepted submissions over five sets, each with its own correct result."""
        if st_platform != "a2a3":
            pytest.skip("this capacity case is gated to the a2a3 onboard host_build_graph route")
        self._require_wide_sets(st_worker)
        with _frames(st_worker, _WIDE_SETS) as frames:
            case_runs = _CaseRuns(frames)
            with _OutputPrefix("simpler-wide-capacity-", "wide-capacity window") as prefix:
                handles: list = []
                buffers: list = []
                expectations: list = []
                tensors = []
                for index in range(_WIDE_SETS):
                    for value in (float(2 * index + 2), float(2 * index + 3), 0.0):
                        buffer, tensor = self._tensor_from_host_buffer(st_worker, value)
                        buffers.append(buffer)
                        tensors.append(tensor)
                observer = _WideWindowObserver(st_worker, frames, case_runs, _WIDE_SETS)
                try:
                    # Sampling spans the submission window rather than starting after it.
                    with observer:
                        for index in range(_WIDE_SETS):
                            group = buffers[index * 3 : index * 3 + 3]
                            a, b, out = tensors[index * 3 : index * 3 + 3]
                            expectations.append((out, self._expected(a, b)))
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
                for out, expected in expectations:
                    torch.testing.assert_close(out, expected)

                assert together is not None, (
                    f"{_WIDE_SETS} different runs were never observed launched and accepted at the same time, "
                    f"so the capacity above the old three-set layout never carried runs"
                )
                assert len(together) == _WIDE_SETS, (
                    f"fewer than {_WIDE_SETS} runs were named together: {sorted(together)}"
                )


#: The contract's worked example: eight run-resource sets with four of them on the device at
#: once, and sixty-four submissions turning over through them. Eight is above every width this
#: layout ever had, and the launch budget is deliberately *below* the grant — the two are
#: separate budgets and a case that conflates them proves neither.
_WORKED_SETS = 8
_WORKED_LAUNCH_DEPTH = 4
_WORKED_SUBMISSIONS = 64


def _held_run_sets(entries):
    """Which resource sets hold a run at one coherent instant, or None.

    An entry's generation is odd while it is occupied and even once released, so the odd ones are
    the runs in flight — staged, activated and launched alike — and the sets they name are the
    capacity actually in use. That is a different number from how many are *launched*: a run
    holding its set while it waits behind the launch budget is precisely what the sets beyond that
    budget buy, and it is the only observation that separates the two bounds.

    Two passes, for the reason :func:`_coherent_snapshot` takes two: one pass over a table being
    refilled can read a set after it was released and another before it was taken, and so report an
    instant that never existed.
    """

    def _read():
        return [
            (_mailbox_load_u64(addr + _OFF_ENTRY_GENERATION), _read_run_entry_identity(buf)[2]) for addr, buf in entries
        ]

    before = _read()
    after = _read()
    if before != after:
        return None
    return {slot for generation, slot in after if generation % 2 == 1}


def _observe_launch_prefix(entries, want, timeout, case_runs):
    """Watch for `want` different runs launched and accepted at one coherent instant.

    Returns the widest set of keys seen together, which the caller compares against what the
    launch budget allows. Unlike the capacity cases this does not require the *grant*'s worth of
    runs to be launched: `launch_depth` bounds how many reach the device, and that bound is the
    claim.
    """
    deadline = time.monotonic() + timeout
    widest: set = set()
    while time.monotonic() < deadline:
        snapshot = _coherent_snapshot(entries)
        case_runs.note(snapshot)
        keys = _launched_run_keys(snapshot)
        if keys is not None and len(keys) > len(widest):
            widest = set(keys)
            if len(widest) >= want:
                return widest
        time.sleep(0.001)
    return widest


@scene_test(level=3, runtime="host_build_graph")
class TestWorkedCapacityExample(_EarlyEnqueueBase):
    """The contract's worked example, end to end: eight sets, four launched, sixty-four runs.

    Three claims this suite's other cases cannot make, because each needs the two budgets to be
    *different* numbers and the run count to exceed the sets:

    separated  `launch_depth=4` under `pipeline_depth=8` must hold the device to four runs while
               more than four are admitted and prepared. A case where the two are equal cannot
               tell a launch budget from a resource budget.
    sustained  sixty-four submissions retire through eight reused sets, with the widest observed
               instant reached again later over a strictly higher frontier of dispatch ids — a set
               carrying a *later* run, not one opening window.
    ordered    no set is ever seen carrying an earlier run after a later one, so a set passes from
               one run to its successor rather than being shared.

    What the reuse observation is: a run-state entry showing a set under a second run's identity.
    That is a physical observation of the set being handed on, and the production path only hands
    it on after the earlier run's lifetime closed — this case reads the handover, it does not
    witness each step of that closure.
    """

    CASES = [
        {
            "name": "worked_capacity_example",
            "platforms": ["a2a3"],
            "manual": ["a2a3"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
                "launch_depth": _WORKED_LAUNCH_DEPTH,
                "pipeline_depth": _WORKED_SETS,
            },
            "params": {},
        },
    ]

    def _run_and_validate_l3(self, worker, compiled_callables, sub_handles, case, **kwargs):
        del kwargs
        type(self)._st_chip_handles = compiled_callables
        type(self)._st_sub_handles = sub_handles
        assert str(worker._config["platform"]) in case["platforms"]  # noqa: SLF001 -- scene-test validation
        self._require_worked_budgets(worker)
        self.test_sixty_four_runs_retire_through_eight_sets("a2a3", worker)

    @staticmethod
    def _require_worked_budgets(worker):
        assert worker._pipeline_depth_request == _WORKED_SETS, (  # noqa: SLF001 -- scene-test validation
            f"this class needs pipeline_depth={_WORKED_SETS}, got {worker._pipeline_depth_request}"  # noqa: SLF001
        )
        assert worker._launch_depth == _WORKED_LAUNCH_DEPTH, (  # noqa: SLF001 -- scene-test validation
            f"this class needs launch_depth={_WORKED_LAUNCH_DEPTH}, got {worker._launch_depth}"  # noqa: SLF001
        )
        negotiated = worker._chip_run_resource_set_counts[0]  # noqa: SLF001 -- scene-test validation
        assert negotiated == _WORKED_SETS, (
            f"the endpoint negotiated {negotiated} sets for a {_WORKED_SETS}-set request, so the capacity was "
            f"clamped somewhere and nothing below could observe it"
        )

    @pytest.mark.platforms(["a2a3"])
    def test_sixty_four_runs_retire_through_eight_sets(self, st_platform, st_worker):
        """Sustained submission at the contracted budgets, with the launch bound held."""
        if st_platform != "a2a3":
            pytest.skip("the worked capacity example is gated to the a2a3 onboard host_build_graph route")
        self._require_worked_budgets(st_worker)
        with _frames(st_worker, _WORKED_SETS) as entries:
            case_runs = _CaseRuns(entries)

            handles: list = []
            buffers: list = []
            expectations: list = []
            # Sampling spans the whole body, and the scope is what proves the sampler stopped
            # before the entry views it reads are released — on every path, including the
            # readiness handshake failing and a submission raising. See `_EntrySampler`.
            with _WorkedCapacityObserver(st_worker, entries, case_runs) as observer:
                with tempfile.TemporaryDirectory(prefix="simpler-a2a3-hbg-worked-") as output_prefix:
                    try:
                        for index in range(_WORKED_SUBMISSIONS):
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

        assert len(handles) == _WORKED_SUBMISSIONS, f"only {len(handles)} of {_WORKED_SUBMISSIONS} runs were submitted"
        # Four on the device at once, and never a fifth: the launch budget is a separate bound
        # from the eight sets, and a run beyond it is prepared rather than launched.
        assert observer.widest >= 2, (
            f"no instant held two launched runs, so nothing above the serial path was observed: "
            f"per-set dispatch ids {observer.dispatches_by_slot}"
        )
        # The configured grant, observed rather than inferred: every one of the eight sets holding a
        # run at one coherent instant. That is what separates the grant from the launch budget —
        # four is all the launch budget can ever account for — and it is the claim an implementation
        # advertising eight while recycling fewer cannot satisfy.
        #
        # Occupancy comes from the entry generation's parity, which is what the protocol itself uses
        # to mean occupied, so a set counted here holds a run whether that run is staged, activated
        # or launched.
        assert observer.widest_held == _WORKED_SETS, (
            f"at most {observer.widest_held} of {_WORKED_SETS} resource sets were ever held at one instant, so the "
            f"grant this Worker was given is not the capacity it reached: sets seen carrying a run "
            f"{sorted(observer.held_sets)}"
        )
        assert len(observer.held_sets) == _WORKED_SETS, (
            f"only {len(observer.held_sets)} resource set(s) ever carried a run across {_WORKED_SUBMISSIONS} "
            f"submissions: {sorted(observer.held_sets)}"
        )
        assert observer.widest <= _WORKED_LAUNCH_DEPTH, (
            f"{observer.widest} runs were launched and accepted at one instant, above the launch_depth of "
            f"{_WORKED_LAUNCH_DEPTH} this Worker was configured with"
        )
        # The launch budget reached, not merely respected. With the grant full and the device
        # busy, a peak below it would mean the configured depth is not what the lane actually
        # fills — which a bound-only assertion cannot tell from a serial pipeline.
        assert observer.widest == _WORKED_LAUNCH_DEPTH, (
            f"the widest instant held {observer.widest} launched runs, not the {_WORKED_LAUNCH_DEPTH} this Worker "
            f"was "
            f"given, so the launch budget was never reached: per-set dispatch ids {observer.dispatches_by_slot}"
        )
        assert len(observer.frontiers) >= 2 and max(observer.frontiers) > min(observer.frontiers), (
            f"the widest instant was never reached again over later identities, so the sets were filled once "
            f"rather than refilled: observer.frontiers={observer.frontiers}"
        )
        regressed = {slot: ids for slot, ids in observer.dispatches_by_slot.items() if ids != sorted(ids)}
        assert not regressed, (
            f"a resource set was seen carrying an earlier run after a later one, so the sets are not passing "
            f"from one run to its successor: {regressed}"
        )
        assert len(observer.dispatches_by_slot) >= 2, (
            f"only {len(observer.dispatches_by_slot)} resource set(s) were ever seen carrying a run: "
            f"{observer.dispatches_by_slot}"
        )


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
