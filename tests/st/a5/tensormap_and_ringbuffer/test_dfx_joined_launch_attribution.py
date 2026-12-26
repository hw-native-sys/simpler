#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Continuous collecting runs through ``Worker.submit``, each owning their diagnostic artifacts.

The agreeing case offers six public submissions through a two-run execution front,
without intermediate semantic waits or flushes. It requires actual slot/generation
reuse and a later joined receipt after reuse;
the first pair alone cannot qualify refill. The mixed pair remains a serial
fallback control. Buffer initialization is outside the submission window, but
host scheduling can still miss overlap: that is a failure, never a retry-to-pass.

Early enqueue already carried pairs that collect nothing. The case this suite is about is the one
that used to be refused outright — two runs with every diagnostic owner on, offered to the device
together — and it asserts the two things that capability has to be:

  joined        on hardware, the successor's submission completed while its predecessor was still
                executing. The witness is the receipt the runner publishes on
                ``chip.run.joined_launch`` for a join that succeeded, read in the direction it was
                published and only where it says so: the query answered (``observed=1``,
                ``rc=0``) and found the predecessor's whole-operator boundary **unfired**. A
                successor that joined only after its predecessor had finished publishes a record
                too, with ``unfired=0``, and must not pass. Both dispatch IDs are in that record,
                so the evidence names *these* two diagnostic runs and in which order.
  attributed    each artifact carries exactly one run identity, the two runs' identities differ,
                and the identity inside each artifact is the one the submitting child independently
                recorded in ``dispatch_identity.json`` beside it. Two files with two different
                sequences prove nothing on their own: swapping them would pass. Agreeing with the
                sidecar written by a different writer, in a different language, from the same
                frame identity, is what makes a file *that run's*.

Every owner this backend has a device producer for is enabled at once, and each one's artifact is
published in the same ``recording_N/execution_<sequence>/`` directory:

  chip_swimlane  ``chip_swimlane_records.json``, one JSON object whose
                 ``metadata.collection`` carries the device execution end, verdict and the
                 dispatch identity. This is the owner the identity assertions read.
  args_dump      ``args_dump/args_dump.json``, the manifest naming that run's payload file.
  pmu            ``pmu.csv``.
  dep_gen        ``deps.json``.
  scope_stats    ``scope_stats/scope_stats.jsonl``, a metadata line then per-record identities.

``collect_across_runs`` is on — declared on the class, which is where the framework grants it: it
partitions the Worker group and reaches ``Worker(collect_across_runs=...)``, because retention is
granted once and changes what a returning ``run()`` means. That is the mode the capability is:
retained, background publication, two runs open at once. With it off the collectors keep one
accumulator and reset it per run, which is the default path the no-diagnostics case holds as the
control — and under retention that control reads its output tree only after
``flush_diagnostics()``, the barrier that says the files up to here exist.

**Simulation.** ``simpler_launch_run_joined`` is ``PTO_RUNTIME_ERR_UNSUPPORTED`` on the simulated
backend and ``supports_joined_native_launch_ctx`` answers 0, because a simulated context takes the
execution claim at prepare and never holds two runs. So the sim rows assert the other half: the
pair serializes, no join is published, and every attribution claim above still holds. The joined
receipt is asserted on the onboard rows, where a join is reachable.

The mixed-mode case is a requirement rather than a degradation. A pair whose settings disagree —
a different swimlane level, a different PMU event mode — cannot join, because each is one word in
a device header the device latches once. The runs then go in queue order, publish no joined
receipt, and *both* keep a complete diagnostic. Nothing is turned off to make them fit. That
absence is read only once both runs' own host spans are in the window, which the per-process
writer's ordering makes a boundary rather than a deadline.

Artifacts are resolved by searching below the prefix, never by assuming a flat path: a chip child
rewrites its own output into a ``rank<N>/d<N>`` namespace of its own, and which child served a run
is not this process's to predict.
"""

import contextlib
import json
import os
import struct
import time
from collections import Counter
from pathlib import Path

import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from simpler_setup import SceneTestCase, scene_test
from simpler_setup.tools._core_swimlane_convert import TASK_BASE, TASK_MASK, read_capture_metadata
from simpler_setup.tools.dfx_output import execution_prefix
from simpler_setup.tools.strace_timing import parse_spans
from tests.st.a5.core_swimlane import check_core_only, check_exported_intervals, scalar_mark_ids
from tests.st.admission_probes import wait_for_first_release

#: The payload that keeps a run on the device long enough for its successor to be offered beside
#: it, with the chain and the spin this tree's own early-enqueue suite uses.
KERNELS_BASE = "early_enqueue/kernels"
_CHAIN_LENGTH = 64
#: Bounded so a regression fails on an assertion rather than on the op-execute timeout. Zero in
#: simulation, where the kernel runs on a host thread and no pair can be joined anyway.
_SPIN_ITERS = 200_000_000

#: What each run of a pair fills its two inputs with — `value` and `value + 1`. No two runs share
#: one, so a record holding the other run's value is the two collections crossing in one artifact.
_PAIR_INPUT_VALUES = (5.0, 11.0)
#: Six runs exercise slot reuse and the PMU unpublished-output table.
_REFILL_INPUT_VALUES = (5.0, 11.0, 17.0, 23.0, 29.0, 35.0)

SIZE = 128 * 128
DTYPE = torch.float32
_F32 = DataType.FLOAT32

#: A swimlane level the joined pair decision admits. Levels 3 and 4 arm phase
#: pools whose ordering has not been established and are refused.
_SWIMLANE_TASK_TIMING = 1
#: Any PMU event mode works; what matters is that a joined pair names the same
#: one, because it selects the counter group the device programs.
_PMU_PIPE_UTILIZATION = 2

#: Files relative to the directory for one Device execution.
_OWNER_ARTIFACTS = {
    "chip_swimlane": "chip_swimlane_records.json",
    "dump_args": "args_dump/args_dump.json",
    "pmu": "pmu.csv",
    "dep_gen": "deps.json",
    "scope_stats": "scope_stats/scope_stats.jsonl",
}
#: The owner whose artifact carries the device execution end and the dispatch identity, which is what the
#: attribution assertions read. Every backend has a device producer for it.
_IDENTITY_OWNER = "chip_swimlane"
#: The verdicts that leave a readable artifact. A run that settled as any of these published a
#: complete terminal status; anything else means the collector could not settle this run.
_PUBLISHING_VERDICTS = frozenset({"published", "partial_safe", "partial_cut_unknown"})

#: The span one *successful* joined launch publishes, carrying both dispatch IDs and what the
#: successor read of its predecessor's boundary once its own submission had completed. The runner
#: emits it only once that submission has succeeded, and emits it whatever the ordering query
#: answered — so its presence is the join and its fields are the ordering.
_JOIN_SPAN = "chip.run.joined_launch"
#: A run's own enclosing host span, written when that run finalizes. One per run, and — because a
#: process's host log is drained by a single writer in enqueue order — always *after* any joined
#: record that run published. Seeing both runs' is therefore the observation boundary: any joined
#: record for the pair is already in the window, so an absence is an absence.
_RUN_SPAN = "chip.run"
#: How long to wait for that boundary. The writers are asynchronous, so this covers the lag
#: between a record being accepted and written — not the runs, which have been waited for.
#: Exhausting it is a failed observation, which is reported as one rather than as an absence.
_EVIDENCE_BUDGET_S = 10.0

_DIR_TAGS = {
    D.IN: TensorArgType.INPUT,
    D.OUT: TensorArgType.OUTPUT_EXISTING,
    D.INOUT: TensorArgType.INOUT,
}


def _golden(a, b):
    return a + _CHAIN_LENGTH * b


def _find_artifacts(prefix: Path, owner: str) -> list:
    """Find every published owner file, including misplaced or duplicate copies."""
    return sorted(prefix.rglob(_OWNER_ARTIFACTS[owner]))


def _assert_ordered_ends(runs, what):
    ends = [run["execution_end"] for run in runs]
    for first, second in zip(ends[:-1], ends[1:], strict=True):
        assert first["sequence"] < second["sequence"], f"{what}: device END sequence is out of order: {ends}"
        assert first["end_cycle"] <= second["start_cycle"], f"{what}: device execution intervals overlap: {ends}"


def _read_sidecar(path: Path) -> dict:
    """The dispatch identity the submitting child wrote beside its artifacts."""
    return json.loads(path.read_text())


def _aicore_executions(rows) -> Counter:
    """How many AICore executions this run had per task, from the swimlane's own rows.

    An AICore row is an independent record of each dispatched subtask. A mix task appears
    once per subtask, so its count can be compared with PMU rows from that task.
    """
    return Counter(row[1] for row in rows)


def _read_args_manifest(path: Path) -> dict:
    """One run's argument-dump manifest."""
    return json.loads(path.read_text())


def _first_float32(payload: bytes, arg: dict) -> float:
    """The first element of the payload one argument record names."""
    return struct.unpack_from("<f", payload, arg["bin_offset"])[0]


def _record_value(payload: bytes, tensor_args: list, task_id: int, arg_index: int, stage: str, sequence) -> float:
    """The value one named argument of one task reports at one capture stage, in this run.

    Matched on all four of run, task, argument index and stage, because a capture is one record per
    `(run, task, argument, stage)` and nothing weaker identifies one: the union of a task's
    arguments at one stage is satisfied by a value that landed on the wrong argument. Exactly one
    record may match, and an index the producer could not resolve is not an index — a record
    carrying `arg_index_ambiguous` is refused rather than read as the argument it names.
    """
    matches = [
        arg
        for arg in tensor_args
        if int(arg["task_id"], 16) == task_id and arg.get("arg_index") == arg_index and arg.get("stage") == stage
    ]
    assert len(matches) == 1, (
        f"run {sequence}'s task 0x{task_id:x} has {len(matches)} records for argument {arg_index} at {stage}, "
        f"where a capture is one record per run, task, argument and stage"
    )
    assert matches[0].get("arg_index_ambiguous") is not True, (
        f"run {sequence}'s task 0x{task_id:x} reports argument {arg_index} at {stage} with an unresolved index"
    )
    return _first_float32(payload, matches[0])


def _cycles_by_core(rows: list) -> str:
    """Each core's row count and its highest cycle total, for a zero-cycle failure to carry.

    A counting window is per core, so a run whose rows are all zero and a run where only some
    cores report are different defects, and the rows already hold which is which. This is the
    message's content only — the assertion it accompanies is unchanged.
    """
    per_core: dict = {}
    for row in rows:
        counted, highest = per_core.get(row[1], (0, 0))
        per_core[row[1]] = (counted + 1, max(highest, int(row[5])))
    return ", ".join(
        f"core {core}: {counted} rows, max {highest} cycles" for core, (counted, highest) in sorted(per_core.items())
    )


def _execution_order(rows) -> list:
    """The tasks this run executed, ordered by when the swimlane says each started.

    Identity for the content checks below has to come from somewhere other than the content.
    These rows are the chip swimlane's, written by a different producer from the argument dump,
    and `start_cycles` is column 3 — so which of two tasks ran first is established without
    reading a single argument byte. A mix task appears once per subtask; the earliest start of
    any of them is the task's.
    """
    earliest = {}
    for row in rows:
        token, start = row[1], row[3]
        if token not in earliest or start < earliest[token]:
            earliest[token] = start
    return [token for token, _ in sorted(earliest.items(), key=lambda pair: pair[1])]


def _read_pmu_rows(path: Path):
    """One run's PMU CSV as its header fields and its data rows."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    assert lines, f"{path} is empty"
    header = lines[0].split(",")
    return header, [line.split(",") for line in lines[1:]]


def _read_scope_stats(path: Path):
    """One scope-stats artifact with its metadata and data rows."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    assert lines, f"{path} is empty"
    metadata = json.loads(lines[0])
    records = [json.loads(line) for line in lines[1:]]
    assert records, f"{path} carries metadata but no records"
    return metadata


def _attributes(span) -> dict:
    """One span's ``k=v`` attribute string as a dict."""
    return dict(pair.split("=", 1) for pair in span.attrs.split() if "=" in pair)


def _join_records(spans, pid) -> list:
    """Every joined-launch record one child published, as records rather than as a set.

    The runner emits this span whatever its ordering query answered, so the fields decide what a
    record means and none of them may be discarded: ``observed`` says the query was answered,
    ``unfired`` says the predecessor's whole-operator boundary had not fired when the successor's
    submission completed, and ``rc`` says why a query could not answer. A record that cannot be
    read is kept as itself, because an unreadable record is a different finding from no record.
    """
    records = []
    for span in spans:
        if span.name != _JOIN_SPAN or span.pid != pid:
            continue
        attributes = _attributes(span)
        try:
            records.append(
                {
                    "successor": int(attributes["s_disp"]),
                    "predecessor": int(attributes["p_disp"]),
                    "observed": attributes["observed"] == "1",
                    "unfired": attributes["unfired"] == "1",
                    "query_rc": int(attributes["rc"]),
                }
            )
        except (KeyError, ValueError):
            records.append({"malformed": span.attrs})
    return records


def _established_pairs(records) -> set:
    """The ``(predecessor, successor)`` dispatch IDs whose ordering these records establish.

    A record counts only when the query answered, it answered 0, and the predecessor's
    whole-operator boundary had **not** fired: that pair's successor completed its native
    submission before its predecessor completed, which is the only reading that places the two on
    the device together. A fired boundary means the submission and the completion raced and
    nothing is claimed; a failed query counts for neither side. Both are reported by the caller
    rather than read as a success.

    The IDs are ordered by predecessor and successor: a joined API invocation taken after the predecessor had
    completed would satisfy an unordered membership test, which is exactly the implementation this
    acceptance has to reject.
    """
    return {
        (record["predecessor"], record["successor"])
        for record in records
        if record.get("observed")
        and record.get("unfired")
        and record.get("query_rc") == 0
        and record["successor"] != record["predecessor"]
    }


def _child_log_directory() -> str:
    """Where this worker's chip children append their host logs.

    The children inherited the parent's logger state at fork, so either the parent was already
    bound and they write where it writes, or neither was and they bind the same process-tree spool
    the parent's own module constant names.
    """
    from _task_interface import _host_log_directory  # noqa: PLC0415
    from simpler.task_interface import _bind_host_log_session_directory  # noqa: PLC0415

    return _host_log_directory() or _bind_host_log_session_directory()


def _with_child_evidence(trace, what: str, call):
    """Run `call`, attaching the children's log window to whatever it raises.

    The HBG failure this exists for happens inside the drain, before any assertion of this
    suite's own runs — so a message built at an assertion would never be reached. The original
    exception stays the cause of the one raised here, and a window that could not be read is
    reported rather than swallowed: losing the first failure to a second one while collecting
    evidence about it would be the worse trade.
    """
    try:
        return call()
    except BaseException as error:
        raise RuntimeError(f"{what}: {error}\n{trace.safe_window_text()}") from error


class _ChildTrace:
    """A byte window over each of this worker's chip children's host logs.

    The host log is one append-only file per process (``host.<pid>.log``), so a window into it is
    a byte offset per file. A count over the concatenation of several files is not a window: a
    file that sorts earlier appending between two reads shifts every later record.

    Opened at the files' current size, so the window begins where this object was created — which
    is what keeps an earlier pair's records, and an earlier session that happened to reuse a pid,
    out of a later pair's evidence. The offsets are never advanced: a caller polls the same window
    until the records it needs are in it.
    """

    def __init__(self, worker):
        directory = Path(_child_log_directory())
        self._paths = {pid: directory / f"host.{pid}.log" for pid in worker._chip_pids}  # noqa: SLF001
        self._offsets = {pid: self._size(path) for pid, path in self._paths.items()}

    @staticmethod
    def _size(path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    def _iter_spans(self):
        """Whole-line spans in the opened window, streamed without retaining log history."""
        for pid, path in self._paths.items():
            with contextlib.suppress(OSError), path.open("rb") as handle:
                handle.seek(self._offsets[pid])
                for line in handle:
                    if not line.endswith(b"\n"):
                        break
                    for span in parse_spans([line.decode("utf-8", errors="replace")]):
                        if span.pid == pid:
                            yield span

    def spans(self) -> list:
        """Every whole-line span this worker's own children appended since the window opened."""
        return list(self._iter_spans())

    def window_text(self, *, budget: int = 16384) -> str:
        """The bytes each child appended since this window opened, for a failure to carry.

        The collectors state why a run was refused in the child's own host log, and nothing
        collects that file in ordinary CI — so a failure that does not carry the window is a
        failure with no cause attached. This is that window verbatim rather than parsed: the
        reason lines are not spans and no parser here knows their shape.

        Only the tail is read, not read-then-sliced: a diagnostic run's log is as large as the
        run was long, and a failure report must not pull all of it into memory to quote 16 KiB.
        The tail is where a refusal is written, since it is stated as the run ends.

        Every child is named even when it appended nothing, and a file that is missing or
        shorter than its own offset says so — a truncated window is itself evidence about the
        run, and reporting it as empty would hide that.
        """
        chunks = []
        for pid, path in sorted(self._paths.items()):
            opened_at = self._offsets[pid]
            try:
                with path.open("rb") as handle:
                    size = os.fstat(handle.fileno()).st_size
                    if size < opened_at:
                        chunks.append(
                            f"--- child {pid}: {path} is {size} B, shorter than the {opened_at} B this "
                            f"window opened at; it was replaced or truncated ---"
                        )
                        continue
                    if size == opened_at:
                        chunks.append(f"--- child {pid}: nothing appended since byte {opened_at} ---")
                        continue
                    start = max(opened_at, size - budget)
                    handle.seek(start)
                    kept = handle.read(size - start)
            except OSError as error:
                chunks.append(f"--- child {pid}: {path} unreadable ({error.__class__.__name__}) ---")
                continue
            elided = start - opened_at
            head = (
                f"--- child {pid}: {size - opened_at} B since byte {opened_at}"
                + (f", first {elided} B elided" if elided else "")
                + " ---"
            )
            chunks.append(head + "\n" + kept.decode("utf-8", errors="replace").rstrip("\n"))
        return "\n".join(chunks) if chunks else "--- this worker reported no chip children ---"

    def safe_window_text(self) -> str:
        """`window_text` that never raises, so it cannot replace the failure it is reporting."""
        try:
            initial = {}
            lines = []
            names = {
                "chip.run",
                "chip.run.bind",
                "chip.run.prepare_execution",
                "chip.run.runner_run",
                "chip.run.runner_run.device_wall",
                "chip.run.joined_launch",
            }
            for span in self._iter_spans():
                if span.inv <= 0:
                    continue
                invocations = initial.setdefault(span.pid, [])
                if span.inv not in invocations and len(invocations) < 2:
                    invocations.append(span.inv)
                if span.inv in invocations and span.name in names:
                    lines.append(
                        f"pid={span.pid} inv={span.inv} name={span.name} ts={span.ts} dur={span.dur} {span.attrs}"
                    )
            return "--- initial invocation timing ---\n" + "\n".join(lines) + "\n" + self.window_text()
        except BaseException as error:  # noqa: BLE001 -- reported in place of the window it could not read
            return f"--- the child log window could not be read: {error!r} ---"


@scene_test(level=3, runtime="tensormap_and_ringbuffer", collect_across_runs=True)
class TestDfxJoinedLaunchAttribution(SceneTestCase):
    """Continuous diagnostic submissions over the public API, each owning its records."""

    #: Every owner this runtime has a device producer for. host_build_graph builds its graph on
    #: the host, so dep_gen and scope_stats have none there and its copy names a different set.
    #: Which argument of each marked task carries the handoff, by the index it holds in its own
    #: task's argument list. Every task here is `kSpinAdd(a, b, out)` over the same three tensors
    #: and `out` is the chained buffer, so the first task's output and the second task's input are
    #: the same argument of two different tasks, read at two different stages.
    PRODUCER_OUTPUT_ARG = 2
    CONSUMER_INPUT_ARG = 2
    CONSUMER_OUTPUT_ARG = 2

    DEVICE_OWNERS = ("chip_swimlane", "dump_args", "pmu", "dep_gen", "scope_stats")

    CALLABLE = {
        "callables": [
            {
                "name": "vector",
                "orchestration": {
                    "source": f"{KERNELS_BASE}/orchestration/pipelined_vector_orch.cpp",
                    "function_name": "aicpu_orchestration_entry",
                    "signature": [D.IN, D.IN, D.OUT],
                },
                "incores": [
                    {
                        "func_id": 0,
                        "source": f"{KERNELS_BASE}/aiv/spin_add.cpp",
                        "core_type": "aiv",
                        # The kernel reads its third argument whenever the accumulate scalar is
                        # set — every task of this chain but the first — and writes it always, so
                        # the declaration is INOUT. A kernel declared OUT is captured after its
                        # completion only, which loses the content a consuming task read.
                        "signature": [D.IN, D.IN, D.INOUT],
                    },
                ],
            },
        ],
    }

    # Retain the diagnostics of both runs while varying only the collector settings.
    CASES = [
        {
            "name": "agreeing_pair",
            "platforms": ["a5sim", "a5"],
            "manual": ["a5"],
            "config": {
                "device_count": 1,
                "num_sub_workers": 0,
            },
        },
    ]

    def test_run(self, st_platform, st_worker, tmp_path):
        worker = st_worker
        simulated = st_platform.endswith("sim")

        # Separate windows keep the continuous agreeing sequence and the mixed pair from
        # supplying each other's joined-launch evidence.
        trace = _ChildTrace(worker)
        _with_child_evidence(
            trace,
            "six continuously refilled diagnostic runs",
            lambda: self._refill_owns_its_records(worker, tmp_path / "agreeing", simulated, trace),
        )

        trace = _ChildTrace(worker)
        mixed = self._assert_pair_owns_its_records(worker, tmp_path / "mixed", simulated, disagree=True, trace=trace)
        self._assert_join_evidence(trace, mixed, expect_joined=False, what="a disagreeing pair")

        self._assert_no_artifact_without_diagnostics(worker, tmp_path / "off")

    # -- configurations --------------------------------------------------

    def _diagnostic_config(self, prefix: Path, *, shifted: bool):
        """Every owner this runtime has a device producer for, enabled at once.

        `shifted` moves exactly one setting without turning any owner off, which is what makes a
        pair disagree for the reason the pair decision is about: two runs naming different settings
        for one shared device word, rather than one run collecting less than the other.
        """
        owners = set(type(self).DEVICE_OWNERS)
        return self._build_config(
            self.CASES[0]["config"],
            enable_chip_swimlane=(2 if shifted else _SWIMLANE_TASK_TIMING) if "chip_swimlane" in owners else 0,
            enable_dump_args="dump_args" in owners,
            enable_pmu=_PMU_PIPE_UTILIZATION if "pmu" in owners else 0,
            enable_dep_gen="dep_gen" in owners,
            enable_scope_stats="scope_stats" in owners,
            output_prefix=str(prefix),
        )

    def _checked_owners(self):
        """The owners this backend publishes a file for."""
        return [owner for owner in type(self).DEVICE_OWNERS if owner in _OWNER_ARTIFACTS]

    # -- submission ------------------------------------------------------

    def _chip_args(self, buffers, spin_iters):
        """One chip task's args: this run's three tensors, tagged by the orch signature."""
        signature = type(self)._st_chip_handles["vector_sig"]
        args = TaskArgs()
        for buffer, direction in zip(buffers, signature):
            args.add_tensor(buffer.tensor((SIZE,), _F32), _DIR_TAGS[direction])
        args.add_scalar(spin_iters)
        return args

    def _submit(self, worker, buffers, chip_config, spin_iters):
        handle = type(self)._st_chip_handles["vector"]

        def graph(orch, _args, _cfg):
            orch.submit_next_level(handle, self._chip_args(buffers, spin_iters), chip_config, worker=0)

        return worker.submit(worker.register(graph, kind="orch"))

    def _submit_pair(self, worker, root: Path, simulated: bool, *, disagree: bool):
        """Two submissions, each with its own buffers and its own destination.

        Both are in flight before either is waited on: that is what offers the pair to the backend
        at all. Waiting on the first before submitting the second would serialize them here, in the
        test, and both the join and the attribution assertion would be about nothing.

        Every accepted handle is returned even when a later submission raises, because an accepted
        run is the caller's to drain whatever happened after it: abandoning one leaves its slot and
        its buffers held for the worker's life.
        """
        root.mkdir(parents=True, exist_ok=True)
        spin_iters = 0 if simulated else _SPIN_ITERS
        handles = []
        views = []
        try:
            for index, value in enumerate(_PAIR_INPUT_VALUES):
                nbytes = SIZE * DTYPE.itemsize
                buffers = [worker.create_buffer(nbytes) for _ in range(3)]
                tensors = [torch.frombuffer(buffer.shm.buf, dtype=DTYPE, count=SIZE) for buffer in buffers]
                tensors[0].fill_(value)
                tensors[1].fill_(value + 1.0)
                tensors[2].zero_()
                prefix = root / f"run{index}"
                # Only the second run's settings move, so the pair agrees or disagrees by exactly
                # one word.
                chip_config = self._diagnostic_config(prefix, shifted=disagree and index == 1)
                handles.append(self._submit(worker, buffers, chip_config, spin_iters))
                views.append((tensors, prefix))
        except BaseException:
            # Whatever was accepted still has to retire, and its views have to go before anything
            # can unlink the memory behind them. The drain's own failure must not replace the one
            # being unwound, so it is suppressed here and the first cause is re-raised.
            with contextlib.suppress(BaseException):
                self._drain(handles)
            views.clear()
            raise
        return handles, views

    @staticmethod
    def _drain(handles):
        """Wait on every accepted handle, reporting the first failure last.

        A failure in one wait must not skip the rest: each remaining run is still on the device and
        still owns its slot.
        """
        first_error = None
        for handle in handles:
            try:
                handle.wait()
            except BaseException as error:  # noqa: BLE001 -- re-raised below, after every run is drained
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    # -- the cases -------------------------------------------------------

    def _refill_owns_its_records(self, worker, root: Path, simulated: bool, trace):
        """Refill a two-run front without draining the pair or flushing its writers."""
        what = "six continuously refilled diagnostic runs"
        root.mkdir(parents=True, exist_ok=True)
        prepared = []
        tensors = []
        handles = []
        try:
            # Allocation and tensor initialization must not consume the overlap window between
            # execution-credit reuse and the next submit. Each run keeps its own buffers alive.
            for index, value in enumerate(_REFILL_INPUT_VALUES):
                buffers = [worker.create_buffer(SIZE * DTYPE.itemsize) for _ in range(3)]
                tensors = [torch.frombuffer(buffer.shm.buf, dtype=DTYPE, count=SIZE) for buffer in buffers]
                tensors[0].fill_(value)
                tensors[1].fill_(value + 1.0)
                tensors[2].zero_()
                prefix = root / f"run{index}"
                prepared.append((buffers, tensors, prefix, self._diagnostic_config(prefix, shifted=False)))

            # Submission uses physical execution credit. A strong wait here would also
            # observe already queued successors on their shared streams and serialize refill.
            for index, (buffers, _tensors, _prefix, config) in enumerate(prepared):
                if index == 2:
                    # Refill the first released slot with the second run still in flight.
                    wait_for_first_release(worker, handles[0])
                handles.append(self._submit(worker, buffers, config, 0 if simulated else _SPIN_ITERS))
            self._drain(handles)
            for index, (_buffers, tensors, _prefix, _config) in enumerate(prepared):
                assert torch.allclose(tensors[2], _golden(tensors[0], tensors[1]), rtol=self.RTOL, atol=self.ATOL), (
                    f"{what}: run {index} did not produce its own golden result"
                )
            prefixes = [prefix for _buffers, _tensors, prefix, _config in prepared]
        except BaseException:
            # A later submit/wait failure must not abandon an already accepted successor or
            # replace the original failure with a subsequent cleanup error.
            with contextlib.suppress(BaseException):
                self._drain(handles)
            raise
        finally:
            # Tracebacks retain loop locals; empty the view lists themselves.
            for entry in prepared:
                entry[1].clear()
            tensors.clear()
            prepared.clear()

        # This is the first flush in the sequence. It observes background publication rather
        # than granting credit between submissions.
        worker.flush_diagnostics()
        runs = []
        for index, (prefix, value) in enumerate(zip(prefixes, _REFILL_INPUT_VALUES)):
            for owner in self._checked_owners():
                assert _find_artifacts(prefix, owner), f"{what}: run {index} published no {owner} artifact"
            runs.append(self._assert_one_run_owns_this_namespace(prefix, index, simulated, what, input_value=value))

        _assert_ordered_ends(runs, what)
        assert len({run["run_id"] for run in runs}) == len(runs), f"{what}: a dispatch run ID was reused: {runs}"
        assert all(run["owner_instance_id"] and run["host_pid"] for run in runs), (
            f"{what}: a run has no owner identity: {runs}"
        )
        assert len({(run["owner_instance_id"], run["host_pid"]) for run in runs}) == 1, (
            f"{what}: submissions changed owner instead of reusing its resources: {runs}"
        )
        previous_slots = {}
        reused_slots = set()
        reused_successors = []
        for index, run in enumerate(runs):
            slot, generation = run["pipeline_slot"], run["pipeline_generation"]
            assert isinstance(slot, int) and slot >= 0 and isinstance(generation, int) and generation > 0, (
                f"{what}: run {index} has no valid execution-resource identity: {run}"
            )
            if slot in previous_slots:
                previous_index, previous_generation = previous_slots[slot]
                assert generation > previous_generation, f"{what}: a slot generation did not advance: {runs}"
                reused_slots.add(slot)
                if previous_index <= index - 2:
                    reused_successors.append(index)
            previous_slots[slot] = (index, generation)
        assert reused_slots, f"{what}: no execution-resource slot was reused: {runs}"

        # Pipeline slots are not collector banks. Early enqueue is proved by the runner's
        # existing receipt, not by a repeated slot, the number of submissions or wall time.
        spans = self._wait_for_both_runs(trace, runs, what)
        records = _join_records(spans, runs[0]["host_pid"])
        established = _established_pairs(records)
        adjacent = {
            (left["endpoint_dispatch_id"], right["endpoint_dispatch_id"]) for left, right in zip(runs, runs[1:])
        }
        if simulated:
            assert not (adjacent & established), f"{what}: simulated runs unexpectedly joined: {records}"
        else:
            assert (runs[0]["endpoint_dispatch_id"], runs[1]["endpoint_dispatch_id"]) in established, (
                f"{what}: the initial diagnostic pair did not establish early enqueue: {records}"
            )
            after_reuse = {
                (runs[index - 1]["endpoint_dispatch_id"], runs[index]["endpoint_dispatch_id"])
                for index in reused_successors
            }
            assert after_reuse & established, (
                f"{what}: no successor joined after execution-resource reuse; wanted {sorted(after_reuse)}, "
                f"observed {records}. An initial joined pair followed by serial refills is insufficient."
            )

    def _assert_pair_owns_its_records(self, worker, root: Path, simulated: bool, *, disagree: bool, trace):
        """Submit a pair, check both results and every artifact, and return what each run is.

        The returned records are in submission order, so the first is the predecessor and the
        second the successor — which is the direction the joined-launch assertion requires.

        `trace` is the window these children's reasons are read out of when anything here fails.
        """
        what = "a disagreeing pair" if disagree else "an agreeing pair"
        return _with_child_evidence(
            trace, what, lambda: self._pair_owns_its_records(worker, root, simulated, disagree=disagree, what=what)
        )

    def _pair_owns_its_records(self, worker, root: Path, simulated: bool, *, disagree: bool, what: str):
        """The pair case itself, with its failures carried by the caller above."""
        handles, views = self._submit_pair(worker, root, simulated, disagree=disagree)
        try:
            self._drain(handles)
            results = [
                torch.allclose(tensors[2], _golden(tensors[0], tensors[1]), rtol=self.RTOL, atol=self.ATOL)
                for tensors, _prefix in views
            ]
            prefixes = [prefix for _tensors, prefix in views]
        finally:
            # Dropped before the framework-driven close can unlink the shm.
            views.clear()

        for index, ok in enumerate(results):
            assert ok, f"{what}: run {index} did not produce its own golden result"

        worker.flush_diagnostics()

        runs = []
        for index, prefix in enumerate(prefixes):
            for owner in self._checked_owners():
                found = _find_artifacts(prefix, owner)
                assert found, (
                    f"{what}: run {index} enabled {owner} and published no artifact below {prefix}; "
                    f"an owner that did not admit the run is indistinguishable from one that did "
                    f"and wrote nothing"
                )
            runs.append(self._assert_one_run_owns_this_namespace(prefix, index, simulated, what))

        _assert_ordered_ends(runs, what)
        assert runs[0]["run_id"] != runs[1]["run_id"], (
            f"{what}: both runs reported dispatch identity {runs[0]['run_id']}"
        )
        return runs

    def _assert_one_run_owns_this_namespace(
        self, prefix: Path, index: int, simulated: bool, what: str, *, input_value=None
    ) -> dict:
        """Everything one run's own artifacts must agree about. Returns what identifies it."""
        identity_files = _find_artifacts(prefix, _IDENTITY_OWNER)
        assert len(identity_files) == 1, (
            f"{what}: run {index} published {len(identity_files)} {_IDENTITY_OWNER} artifacts below {prefix}; "
            f"one run writes one"
        )
        path = identity_files[0]
        raw = json.loads(path.read_text())
        collection = raw["metadata"]["collection"]
        end = collection["execution_end"]
        rows = raw["aicore_tasks"]
        assert "run_epoch" not in collection, f"{path}: Chip Swimlane published a Host execution epoch"
        assert end["sequence"] > 0 and path.parent.name == f"execution_{end['sequence']}", (path, end)
        for owner in self._checked_owners():
            assert _find_artifacts(prefix, owner) == [path.parent / _OWNER_ARTIFACTS[owner]]
        assert 0 < end["start_cycle"] < end["end_cycle"], end
        assert (end["status"], end["dropped_records"]) == (0, 0), end
        if raw["metadata"].get("scheduler_model") != "calendar":
            assert end["published_buffers"] > 0, end
        assert rows and all(end["start_cycle"] <= row[3] <= row[4] <= end["end_cycle"] for row in rows), (path, end)

        # The terminal status, as the writer settled it.
        assert collection.get("verdict") in _PUBLISHING_VERDICTS, (
            f"{what}: run {index} settled as {collection.get('verdict')!r}, which leaves no readable artifact"
        )
        assert collection.get("processing_complete") is True, f"{what}: run {index} was published unprocessed"
        assert collection.get("not_received_buffers") == 0, (
            f"{what}: run {index} published without {collection.get('not_received_buffers')} of its buffers"
        )
        assert collection.get("unpublished_loss") == 0, (
            f"{what}: run {index} lost {collection.get('unpublished_loss')} records before publication"
        )

        sequence = end["sequence"]

        # The submitting child writes its dispatch identity at the original call prefix.
        sidecars = sorted(prefix.rglob("dispatch_identity.json"))
        assert len(sidecars) == 1, f"{what}: run {index} has {len(sidecars)} dispatch identities below {prefix}"
        assert execution_prefix(path.parent) == sidecars[0].parent
        sidecar = _read_sidecar(sidecars[0])
        dispatch = collection.get("dispatch", {})
        assert dispatch.get("status") == "identified", (
            f"{what}: run {index}'s artifact names no submission: {dispatch!r}"
        )
        for field in ("run_id", "owner_instance_id", "endpoint_dispatch_id", "pipeline_slot", "pipeline_generation"):
            assert dispatch.get(field) == sidecar.get(field), (
                f"{what}: run {index}'s artifact reports {field}={dispatch.get(field)!r} where the child that "
                f"submitted it recorded {sidecar.get(field)!r}"
            )

        # The argument dump, read for its content rather than for its existence. These runs
        # execute a chain of tasks that each name three tensors, so a manifest with no args is an
        # owner that was admitted and captured nothing — which the file alone cannot be told from
        # one that captured everything there was. The artifact must name this device execution.
        if "dump_args" in self._checked_owners():
            manifest_path = _find_artifacts(prefix, "dump_args")[0]
            manifest = _read_args_manifest(manifest_path)
            assert manifest.get("collection_verdict") in _PUBLISHING_VERDICTS, (
                f"{what}: run {index} settled its args dump as {manifest.get('collection_verdict')!r}"
            )
            assert manifest.get("counts_unknown") is False, (
                f"{what}: run {index} published an args dump whose producer accounting was unreadable"
            )
            args = manifest.get("args", [])
            assert manifest.get("total_args", 0) > 0 and args, (
                f"{what}: run {index} enabled the argument dump over tasks that carry tensor arguments and "
                f"recorded none of them; {manifest_path} is the empty manifest an owner with no capture "
                f"publishes"
            )
            assert manifest.get("execution_sequence") == sequence, (
                f"{manifest_path}: ArgsDump and Chip Swimlane execution sequences disagree"
            )
            # The payload the manifest points at, which is what makes the records content rather
            # than a list of shapes.
            bin_file = manifest.get("bin_file")
            assert bin_file == "args.bin", manifest_path
            payload = manifest_path.parent / bin_file
            assert payload.is_file() and payload.stat().st_size > 0, (
                f"{what}: run {index}'s args dump names {bin_file}, which holds no bytes"
            )

            # And the bytes are this run's own data. The first task's inputs are the buffers this
            # process seeded, and each run seeded a value no other run used, so decoding them is
            # what separates "a payload exists" from "the payload is this run's". A record whose
            # content came from the pair's other run, or from before that run filled its inputs,
            # shows up here and nowhere else.
            payload_bytes = payload.read_bytes()
            seed = _PAIR_INPUT_VALUES[index] if input_value is None else input_value
            seeded = {seed, seed + 1.0}
            tensor_args = [
                arg
                for arg in args
                if arg.get("dtype") == "FLOAT32" and arg.get("kind") == "tensor" and arg.get("bin_size", 0) >= 4
            ]
            # The handoff between the two marked tasks, at pinned arithmetic values, read one
            # argument at a time. The orchestration marks the first two tasks: the first computes
            # `a + b` into a buffer, the second reads that buffer and adds `b` to it, and every
            # later task in the chain writes the same buffer again. So the values below are the
            # ones a per-task capture must report, and a capture taken at the run's boundaries
            # reports the pre-run content on one side and the chain's final value on the other.
            #
            # Which of the two ran first comes from the swimlane's `start_cycles`, not from the
            # bytes being checked, so no value here is both the oracle and the subject.
            a = seed
            b = a + 1.0
            final = float(_golden(a, b))
            captured_tasks = {int(arg["task_id"], 16) for arg in tensor_args}
            assert len(captured_tasks) == 2, (
                f"{what}: run {index} captured {sorted(captured_tasks)}; the workload marks exactly two tasks, "
                f"so anything else means the records are not the ones this check reads"
            )
            marked = [token for token in _execution_order(rows) if token in captured_tasks]
            assert len(marked) == 2, (
                f"{what}: the swimlane orders {marked} of the two captured tasks {sorted(captured_tasks)}; both "
                f"must appear there for their order to be established independently"
            )
            producer_id, consumer_id = marked
            cls = type(self)

            # The inputs this process seeded, each against the argument that reads it, so a record
            # holding the pair's other run's values — or this buffer's content from before the run
            # filled it — fails on the argument that carried it.
            for arg_index, seed in enumerate((a, b)):
                read = _record_value(payload_bytes, tensor_args, producer_id, arg_index, "before_dispatch", sequence)
                assert read == seed, (
                    f"{what}: run {index}'s first marked task reports {read} for argument {arg_index} at its own "
                    f"dispatch where it reads {seed}; this run seeded {sorted(seeded)}"
                )

            produced = _record_value(
                payload_bytes, tensor_args, producer_id, cls.PRODUCER_OUTPUT_ARG, "after_completion", sequence
            )
            assert produced == a + b, (
                f"{what}: run {index}'s first marked task reports {produced} for argument "
                f"{cls.PRODUCER_OUTPUT_ARG} at its own completion where it computed a + b = {a + b}; the buffer "
                f"held {sorted(seeded)} before the run and {final} after"
            )
            consumed = _record_value(
                payload_bytes, tensor_args, consumer_id, cls.CONSUMER_INPUT_ARG, "before_dispatch", sequence
            )
            assert consumed == a + b, (
                f"{what}: run {index}'s second marked task reports {consumed} for argument "
                f"{cls.CONSUMER_INPUT_ARG} at its own dispatch where it reads the a + b = {a + b} its predecessor "
                f"wrote; the buffer held {sorted(seeded)} before the run and {final} after"
            )
            consumer_output = _record_value(
                payload_bytes, tensor_args, consumer_id, cls.CONSUMER_OUTPUT_ARG, "after_completion", sequence
            )
            assert consumer_output == a + 2.0 * b, (
                f"{what}: run {index}'s second marked task reports {consumer_output} for argument "
                f"{cls.CONSUMER_OUTPUT_ARG} at its own completion where it computed (a + b) + b = {a + 2.0 * b}; "
                f"{final} is what the chain left in that buffer"
            )

        # PMU, against what this run is independently known to have executed. A count of rows
        # cannot catch a lost measurement, and the cells cannot vouch for themselves, so the
        # expectation comes from the swimlane's own AICore rows: one PMU row per executed
        # subtask, naming the same task. The cycle *value* is asserted only on hardware — a
        # simulated backend programs no counters, so a zero there is honest rather than a loss.
        #
        # The cycle check below stays exact. What its message may not do is name a cause: rows
        # that carry correct identities and zero totals are equally consistent with a framework
        # enable that did not stick, a counting window the AICore never gated open, a counting
        # range that measured nothing, and a register table whose entry for this core is not
        # this core's. So the message reports the observation and lists what it does not
        # separate.
        if "pmu" in self._checked_owners():
            header, rows = _read_pmu_rows(_find_artifacts(prefix, "pmu")[0])
            assert header[:6] == ["thread_id", "core_id", "task_id", "func_id", "core_type", "pmu_total_cycles"], (
                f"{what}: run {index}'s PMU csv does not carry the columns this check reads: {header!r}"
            )
            assert header[-2:] == ["recording_key", "execution_sequence"], header
            assert {(int(row[-2]), int(row[-1])) for row in rows} == {(end["recording_key"], sequence)}
            for row in rows:
                assert len(row) == len(header) and row[2].strip(), (
                    f"{what}: run {index} published a PMU row naming no task: {row!r}"
                )
            executed = _aicore_executions(raw["aicore_tasks"])
            assert executed, (
                f"{what}: run {index} published no AICore task rows, so there is no independent record of "
                f"what it executed to check its measurements against"
            )
            measured = Counter(int(row[2], 16) for row in rows)
            assert measured == executed, (
                f"{what}: run {index} executed {sum(executed.values())} AICore subtasks and measured "
                f"{sum(measured.values())}; unmeasured {sorted((executed - measured).elements())}, "
                f"measured-but-not-executed {sorted((measured - executed).elements())}"
            )
            if not simulated:
                assert any(int(row[5]) > 0 for row in rows), (
                    f"{what}: run {index} measured every executed subtask and reports zero cycles on all "
                    f"{len(rows)} of its PMU rows; per core: {_cycles_by_core(rows)}. The rows carry this run's "
                    f"own task identities, so the records were produced and attributed — what is zero is only the "
                    f"counter values. This does not establish which of a lost framework enable, an AICore gate "
                    f"that never opened, a counting range that measured nothing, or a register table entry that "
                    f"is not this core's produced it. The collector states this run's control read-back on one "
                    f"`PmuCollector terminal: run ...` line, and that line reports two instants from two "
                    f"separate fields: `enabled` / `not-enabled` are what each core's init read **before any "
                    f"task ran**, and `held` / `lost` are what its own close read **after every task had**. The "
                    f"pair is the discriminator — `enabled` with `lost` is a window that was armed and stopped "
                    f"being armed, `not-enabled` is one that never took the write, and `enabled` with neither "
                    f"close code is a core whose close never ran. Both are read through the address the AICPU "
                    f"programmed and neither observes the AICore's own gate, so neither is proof a counter was "
                    f"counting. The per-code counts cover every producer that claimed the run; the "
                    f"physical id and register values are the *first* reporting producer's only. That line, when "
                    f"it was emitted and the window below reaches it, is in the attached child log; its absence "
                    f"here says nothing about what was observed"
                )

        # Scope Stats and Chip Swimlane share the device execution sequence.
        if "scope_stats" in self._checked_owners():
            metadata = _read_scope_stats(_find_artifacts(prefix, "scope_stats")[0])
            assert metadata.get("fatal") is False, f"{what}: run {index} latched a scope-stats fatal: {metadata!r}"
            assert metadata.get("dropped", 0) == 0, f"{what}: run {index} dropped scope records: {metadata!r}"
            assert metadata.get("execution_sequence") == sequence, (
                f"{what}: run {index}'s Scope Stats and Chip Swimlane execution sequences disagree"
            )

        return {
            "execution_end": end,
            "host_invocation": collection["host_invocation"],
            **{
                key: sidecar.get(key)
                for key in (
                    "run_id",
                    "host_pid",
                    "owner_instance_id",
                    "pipeline_slot",
                    "pipeline_generation",
                    "endpoint_dispatch_id",
                )
            },
        }

    def _wait_for_both_runs(self, trace, runs: list, what: str) -> list:
        """Block until this child's own span for each of the pair's runs is readable.

        This is the observation boundary, and it is a proof rather than a timeout. A process's
        host log is drained by one writer in enqueue order; a joined launch is published while the
        successor's submission completes, and each run's enclosing ``chip.run`` span is written
        when that run finalizes — after it. So both runs' spans being in the window means any
        joined record this pair produced is already in it too, which is what lets an absence be
        read as an absence rather than as a read taken too early.
        """
        pid = runs[0]["host_pid"]
        expected = {run["host_invocation"]["inv"]: run for run in runs}
        assert len(expected) == len(runs) and min(expected) > 0, (what, runs)
        assert all(run["host_invocation"]["pid"] == pid for run in runs), (what, runs)
        deadline = time.monotonic() + _EVIDENCE_BUDGET_S
        while True:
            spans = trace.spans()
            roots = [s for s in spans if s.pid == pid and s.name == _RUN_SPAN and s.inv in expected]
            if len(roots) >= len(runs):
                assert len(roots) == len(runs) and {s.inv for s in roots} == expected.keys(), (what, roots)
                for root in roots:
                    attrs = _attributes(root)
                    # Simulated chip.run roots carry only the STRACE envelope.
                    if "dispatch_id" in attrs:
                        assert int(attrs["dispatch_id"]) == expected[root.inv]["endpoint_dispatch_id"], (what, root)
                return spans
            assert time.monotonic() < deadline, f"{what}: missing {_RUN_SPAN} roots on child {pid}: {expected}"
            time.sleep(0.05)

    def _assert_join_evidence(self, trace, runs, *, expect_joined: bool, what: str):
        """Whether the device held these two runs together, by the runner's own receipt.

        The receipt is read in the direction it was published — the successor is the run submitted
        second — and only an answered query that found the predecessor's boundary *unfired* counts.
        A joined API invocation made after the predecessor had already completed publishes a
        record too, and it must not pass as evidence.
        """
        predecessor, successor = runs[0], runs[1]
        assert successor["host_pid"] == predecessor["host_pid"], (
            f"{what}: the pair was served by children {predecessor['host_pid']} and {successor['host_pid']}, "
            f"so no join between them was ever possible"
        )
        pid = successor["host_pid"]
        spans = self._wait_for_both_runs(trace, runs, what)
        records = _join_records(spans, pid)
        established = _established_pairs(records)
        wanted = (predecessor["endpoint_dispatch_id"], successor["endpoint_dispatch_id"])

        if expect_joined:
            assert wanted in established, (
                f"{what}: no joined launch proved dispatch {wanted[1]} was submitted before dispatch {wanted[0]} "
                f"completed. The records on child {pid} were {records}; an "
                f"implementation that serialized every diagnostic run, and one whose successor joined only after "
                f"its predecessor had finished, both look exactly like this.\n{trace.safe_window_text()}"
            )
        else:
            assert wanted not in established and wanted[::-1] not in established, (
                f"{what}: the device joined dispatches {wanted}, which this pair must not be. The records on child "
                f"{pid} were {records}"
            )

    def _assert_no_artifact_without_diagnostics(self, worker, root: Path):
        """The control: a destination named, every owner off, and nothing written there.

        The prefix is set exactly as a collecting run sets it, so this says "a run with somewhere
        to write wrote nothing" rather than "a run with nowhere to write wrote nothing" — which
        would hold however much the collectors published. No spin: there is no window to observe
        here, only an output tree to find empty.

        The flush is what makes the emptiness a finding on this Worker. Retention is on for the
        class, so a returning `run()` no longer implies a file exists; without the barrier an
        artifact this control is supposed to catch could simply not have been written yet.
        """
        trace = _ChildTrace(worker)
        return _with_child_evidence(
            trace, "the no-diagnostics control", lambda: self._no_artifact_without_diagnostics(worker, root)
        )

    def _no_artifact_without_diagnostics(self, worker, root: Path):
        """The control itself, with its failures carried by the caller above."""
        root.mkdir(parents=True, exist_ok=True)
        nbytes = SIZE * DTYPE.itemsize
        buffers = [worker.create_buffer(nbytes) for _ in range(3)]
        tensors = [torch.frombuffer(buffer.shm.buf, dtype=DTYPE, count=SIZE) for buffer in buffers]
        tensors[0].fill_(3.0)
        tensors[1].fill_(4.0)
        tensors[2].zero_()
        quiet = self._build_config(self.CASES[0]["config"], output_prefix=str(root))
        ok = False
        try:
            self._submit(worker, buffers, quiet, 0).wait()
            ok = torch.allclose(tensors[2], _golden(tensors[0], tensors[1]), rtol=self.RTOL, atol=self.ATOL)
        finally:
            tensors.clear()
        assert ok, "the default path stopped producing its own result"
        worker.flush_diagnostics()
        for owner in self._checked_owners():
            assert not _find_artifacts(root, owner), f"a run with no diagnostics enabled published a {owner} artifact"


@scene_test(level=3, runtime="tensormap_and_ringbuffer", collect_across_runs=True)
class TestCoreSwimlaneExecHandoff(TestDfxJoinedLaunchAttribution):
    """Exercise the real Host launch packet and AICPU entry on one retained Worker."""

    CASES = [
        {
            "name": "queued_core_and_chip_swimlane_runs",
            "platforms": ["a5"],
            "manual": True,
            "config": {"device_count": 1, "num_sub_workers": 0},
        },
    ]

    def test_run(self, st_platform, st_worker, tmp_path):
        sequences = []
        views = []
        handles = []
        for index, value in enumerate((*_PAIR_INPUT_VALUES, _PAIR_INPUT_VALUES[0] + 1)):
            buffers = [st_worker.create_buffer(SIZE * DTYPE.itemsize) for _ in range(3)]
            a, b, result = [torch.frombuffer(buf.shm.buf, dtype=DTYPE, count=SIZE) for buf in buffers]
            a.fill_(value)
            b.fill_(value + 1)
            result.zero_()
            prefix = tmp_path / f"run{index}"
            config = self._build_config(
                {},
                enable_chip_swimlane=1,
                enable_core_swimlane=True,
                output_prefix=str(prefix),
            )
            views.append((buffers, a, b, result, prefix, config))
        try:
            for buffers, _a, _b, _result, _prefix, config in views:
                handles.append(self._submit(st_worker, buffers, config, 0))
        finally:
            self._drain(handles)
        st_worker.flush_diagnostics()
        for _buffers, a, b, result, prefix, _config in views:
            torch.testing.assert_close(result, _golden(a, b), rtol=0, atol=0)
            (path,) = prefix.rglob("core_swimlane/core_swimlane.bin")
            capture = read_capture_metadata(path)
            assert capture["capture_mode"] == "continuous" and capture["capture_complete"]
            sequences.append(capture["execution_sequence"])
            (chip_path,) = _find_artifacts(prefix, "chip_swimlane")
            assert path == chip_path.parent / "core_swimlane" / "core_swimlane.bin"
            chip_records = json.loads(chip_path.read_text())
            chip = chip_records["metadata"]["collection"]["execution_end"]
            assert chip["sequence"] == capture["execution_sequence"]
            assert chip["recording_key"] == capture["recording_key"]
            # Compare this execution's bindings. An equal count can hide activity on the wrong workers.
            scheduled_vectors = {row[0] for row in chip_records["aicore_tasks"]}
            vector_workers = set()
            with path.open("rb") as raw:
                for core in capture["cores"]:
                    size = core["raw_bytes"]
                    if "initial_wptr" in core:
                        assert core["run_retired"] == 1 and core["producer_stopped"] == 0
                        assert size > 0, core
                    samples = raw.read(size)
                    if core["worker_id"] in scheduled_vectors:
                        assert core["task_marks"] is True, core
                        ids = [mark for mark in scalar_mark_ids(samples) if TASK_BASE <= mark <= TASK_BASE + TASK_MASK]
                        calls = sorted(
                            (row for row in chip_records["aicore_tasks"] if row[0] == core["worker_id"]),
                            key=lambda row: row[3],
                        )
                        assert ids == [TASK_BASE | (row[2] & TASK_MASK) for row in calls for _ in range(2)]
                    # STATE record (tag F) with the vector unit busy.
                    if any(word >> 28 == 0xF and word & (1 << 17) for (word,) in struct.iter_unpack("<I", samples)):
                        worker = core["worker_id"]
                        assert worker is not None and worker not in vector_workers, core
                        assert core["core_type"] == 2 and chip_records["metadata"]["core_types"][worker] == "aiv", core
                        vector_workers.add(worker)
            assert scheduled_vectors and vector_workers == scheduled_vectors, (
                f"run {capture['execution_sequence']}: vector workers {sorted(vector_workers)}, "
                f"scheduled {sorted(scheduled_vectors)}"
            )
            check_exported_intervals(path, chip_records["aicore_tasks"], "tensormap_and_ringbuffer")
        assert all(first < second for first, second in zip(sequences[:-1], sequences[1:], strict=True))
        # Reuse the same Worker after joint runs to catch stale feature flags.
        for core_only in (True, False):
            prefix = tmp_path / ("core_only" if core_only else "chip_only")
            buffers, a, b, result, _, _ = views[0]
            result.zero_()
            config = self._build_config(
                {},
                enable_chip_swimlane=0 if core_only else 1,
                enable_core_swimlane=core_only,
                output_prefix=str(prefix),
            )
            self._submit(st_worker, buffers, config, 0).wait()
            st_worker.flush_diagnostics()
            torch.testing.assert_close(result, _golden(a, b), rtol=0, atol=0)
            captures = list(prefix.rglob("core_swimlane/core_swimlane.bin"))
            chips = _find_artifacts(prefix, "chip_swimlane")
            if core_only:
                assert not chips
                (path,) = captures
                check_core_only(path, "tensormap_and_ringbuffer", _CHAIN_LENGTH)
            else:
                assert not captures
                (chip_path,) = chips
                assert json.loads(chip_path.read_bytes())["aicore_tasks"]


if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
