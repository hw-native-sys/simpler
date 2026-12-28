#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Parse simpler host-side trace markers (``[STRACE]``) into per-stage timing.

The host runtime emits one ``[STRACE]`` line per span on scope exit (RAII
markers in ``src/common/log/include/common/strace.h``), gated by the
compile-time ``SIMPLER_HOST_STRACE`` macro (on by default) and emitted at
``LOG_TIMING``. Device-domain phases (AICPU subdivision of the on-NPU wall)
are emitted by the host after readback as ``clk=dev`` spans nested under
``chip.run.runner_run.device_wall``.

Device phases declare an invocation-local ID (``di``), parent ID (``dp``),
track (``dt``) and display label (``dl``). Timestamps are RunWall offsets.

Marker grammar (matched anywhere on the line, so the CANN/host log prefix is
ignored)::

    [STRACE] v=1 pid=<n> tid=<n> inv=<n> hid=<hex> depth=<n> name=<dotted> ts=<ns> dur=<ns> [k=v ...]

Grouping:
    * ``(pid, inv)`` identifies one ``simpler_run`` invocation — all its spans
      share these. ``inv`` is a process-wide id (atomic-allocated, so unique even
      across concurrent calls), NOT a token index.
    * ``hid`` is the callable's content hash (stable across slot reuse / runs).
      The most-frequently-seen hid bucket is the decode callable (one
      invocation per token); a once-seen hid is prefill.
    * Device phase parents are explicit. Other spans use the dotted name
      hierarchy, independent of physical write order and clock domain.

Print a per-callable TPOT table, per-round measurements or a timing tree.
Use simpler_setup.tools.host_trace to export a Host Swimlane.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from urllib.parse import unquote

# A record's attribute list runs to the end of its line, so what bounds it is the
# lookahead for the next record's log prefix — which is why this pattern exists at
# all. Two complete records do share one physical line: ranks forked by an L3
# share the capture fd. The func segment excludes ':' because `LOG_TIMING` passes
# `__FUNCTION__`, an unqualified name. A qualified name containing '::' stops
# this alternative from matching, leaving `[STRACE]` to bound the record.
_HOST_LOG_TIME = r"\[mono_ns=\d+\]"
_HOST_LOG_PREFIX = _HOST_LOG_TIME + r"\[T0x[0-9a-fA-F]+\]\[[A-Z]+\]\s+[^:\r\n]+:\s+"
# MULTILINE anchors the `$` alternative at every line end, so a caller passing a
# multi-line blob rather than one line per item keeps every record but the last.
_STRACE_RE = re.compile(
    r"\[STRACE\]\s+v=(?P<v>\d+)\s+pid=(?P<pid>\d+)\s+tid=(?P<tid>\d+)\s+"
    r"inv=(?P<inv>\d+)\s+hid=(?P<hid>[0-9a-fA-F]+)\s+depth=(?P<depth>\d+)\s+"
    r"name=(?P<name>\S+)\s+ts=(?P<ts>\d+)\s+dur=(?P<dur>\d+)(?P<attrs>.*?)"
    rf"(?={_HOST_LOG_PREFIX}|\[STRACE\]|\r?$)",
    re.MULTILINE,
)
# A record start, matched independently of whether the rest of that record
# survived the write that emitted it.
_STRACE_HEAD_RE = re.compile(r"\[STRACE\]\s+v=\d+")
# The writer's own loss report, emitted at each quiescent boundary when the drop
# total has grown. The counters live in process memory and die with it, so this
# record is the only way a reader holding just the log learns that records are
# missing — and the breakdown says which knob is wrong.
_DROP_SUMMARY_RE = re.compile(
    r"\[HOSTLOG_DROPS\]\s+v=(?P<v>\d+)\s+pid=(?P<pid>\d+)\s+new=(?P<new>\d+)\s+total=(?P<total>\d+)\s+"
    r"queue_full=(?P<queue_full>\d+)\s+claim_exhausted=(?P<claim_exhausted>\d+)\s+"
    r"output_failed=(?P<output_failed>\d+)\s+not_admitted=(?P<not_admitted>\d+)",
)
# The emitter percent-encodes any byte that would otherwise be record grammar —
# see `encode_host_span_field` in src/common/log/host_log.cpp.
_PERCENT_ESCAPE_RE = re.compile(r"%([0-9A-Fa-f]{2})")
# One file per process in either the transient session spool or an explicitly
# bound directory. It holds everything that logger emits, so a
# process's spans are in the same file. See docs/dfx/host-trace.md.
_LOG_FILE_GLOB = "host.*.log"


def expand_log_source(source):
    """Resolve one CLI input to the files to read.

    A directory expands to its per-process log files, so a session spool or
    explicitly bound destination can be passed without shell globbing.
    Sorted, because a reader comparing two runs should not have to care that the
    shell and the filesystem disagree about order.

    Public because the other log readers in this package take the same input and
    must resolve it the same way.
    """
    path = pathlib.Path(source)
    if not path.is_dir():
        return [path]
    log_files = sorted(path.glob(_LOG_FILE_GLOB))
    if not log_files:
        raise SystemExit(f"{source} is a directory but holds no {_LOG_FILE_GLOB} files")
    return log_files


def decode_field(text):
    """Reverse the emitter's percent-encoding of a name or attribute value.

    A field the emitter truncated ends in ``~``, which is left in place: it is a
    marker that the value is incomplete, not an encoded byte.
    """
    return _PERCENT_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


@dataclass
class Span:
    pid: int
    tid: int
    inv: int
    hid: str
    depth: int
    name: str
    ts: int
    dur: int
    attrs: str

    @property
    def is_device(self) -> bool:
        return "clk=dev" in self.attrs and "clk=dev" in self.attrs.split()


def unique_spans(spans):
    """Collapse exact records from overlapping logs, preserving conflicting evidence."""
    return list({(s.pid, s.tid, s.inv, s.hid, s.depth, s.name, s.ts, s.dur, s.attrs): s for s in spans}.values())


class NativeOverlapError(ValueError):
    """Raised when pipeline markers do not prove native preparation overlap."""


@dataclass(frozen=True)
class NativeDispatchIdentity:
    pid: int
    run_id: int
    dispatch_id: int
    ctx: int
    slot_id: int
    generation: int

    @property
    def sequence(self):
        """FIFO order on a single scheduler or verified direct lane."""
        return self.dispatch_id or self.generation


@dataclass(frozen=True)
class NativeOverlapCheck:
    predecessor: NativeDispatchIdentity
    successor: NativeDispatchIdentity


@dataclass
class Invocation:
    """A call's spans, including any matched work from previous prepare attempts."""

    pid: int
    inv: int
    hid: str
    spans: list = field(default_factory=list)

    def root(self):
        """Find the logical Host Call regardless of physical scope depth or write order."""
        return next((s for s in self.spans if s.name == "chip.run"), None)

    def host_intervals(self, name):
        return unique_spans(s for s in self.spans if s.name == name and not s.is_device)

    def duration_ns(self, span) -> int | None:
        """Sum disjoint Host work. Incomplete orchestration has no duration sample."""
        if span.is_device or span.name not in _PREPARE_WORK:
            return span.dur
        parts = self.host_intervals(span.name)
        if span.name == _HOST_ORCH_SPAN:
            graph = any(_parsed_attrs(s).get("part") == "graph" for s in parts)
            image = any(s.inv == self.inv and _parsed_attrs(s).get("part") == "image" for s in parts)
            if not graph or not image:
                missing = "graph" if not graph else "final image"
                print(
                    f"warning: incomplete Host Orch for pid={self.pid} inv={self.inv} (missing {missing})",
                    file=sys.stderr,
                )
                return None
        return sum(s.dur for s in parts)

    def by_name(self):
        m = {}
        for s in self.spans:
            previous = m.get(s.name)
            if previous is None or s.ts < previous.ts:
                m[s.name] = s
        return m


def count_record_heads(lines):
    """Count ``[STRACE]`` record starts, torn ones included.

    Pairs with :func:`parse_spans`, which yields only records that survived
    intact. A shortfall between the two counts is instrumentation loss, and
    without it a torn record is indistinguishable from a real measurement.
    """
    return sum(len(_STRACE_HEAD_RE.findall(line)) for line in lines)


def parse_drop_summaries(lines):
    """Return the cumulative loss report per process, keyed by pid.

    A process reports a growth at every quiescent boundary, so the last record
    for a pid carries its running totals. Keyed by pid because each process has
    its own queue and its own counters.
    """
    latest = {}
    for line in lines:
        for match in _DROP_SUMMARY_RE.finditer(line):
            if int(match["v"]) != 1:
                continue
            pid = int(match["pid"])
            total = int(match["total"])
            previous = latest.get(pid)
            if previous is None or total >= previous["total"]:
                latest[pid] = {
                    key: int(match[key])
                    for key in ("total", "queue_full", "claim_exhausted", "output_failed", "not_admitted")
                }
    return latest


def warn_about_lost_records(lines, spans):
    """Report both ways a log can be incomplete, before any timing is derived.

    They are separate channels and only one is visible in the records: a torn
    record leaves a header behind, while a dropped one leaves nothing at all and
    is knowable only from the writer's own summary.
    """
    heads = count_record_heads(lines)
    if heads > len(spans):
        print(
            f"warning: {heads - len(spans)} of {heads} [STRACE] records are incomplete and are "
            "excluded from the timing below",
            file=sys.stderr,
        )
    for pid, counts in sorted(parse_drop_summaries(lines).items()):
        print(
            f"warning: pid {pid} dropped {counts['total']} host-log record(s) before they reached the "
            f"destination (queue_full={counts['queue_full']} claim_exhausted={counts['claim_exhausted']} "
            f"output_failed={counts['output_failed']} not_admitted={counts['not_admitted']}); "
            "the timing below is computed from an incomplete log",
            file=sys.stderr,
        )


def read_log_spans(sources):
    """Read mixed STRACE logs from files, process directories or standard input."""
    lines = []
    for source in sources:
        if source == "-":
            lines.extend(sys.stdin)
            continue
        for path in expand_log_source(source):
            with open(path, encoding="utf-8", errors="replace") as f:
                lines.extend(f)

    spans = list(parse_spans(lines))
    warn_about_lost_records(lines, spans)
    return spans


def parse_spans(lines):
    """Yield every complete span, including adjacent records on one line."""
    for span, _record in parse_span_records(lines):
        yield span


def parse_span_records(lines):
    """Yield each complete span with its own exact [STRACE] record text."""
    for line in lines:
        for m in _STRACE_RE.finditer(line):
            span = Span(
                pid=int(m["pid"]),
                tid=int(m["tid"]),
                inv=int(m["inv"]),
                hid=m["hid"].lower(),
                depth=int(m["depth"]),
                name=decode_field(m["name"]),
                ts=int(m["ts"]),
                dur=int(m["dur"]),
                attrs=m["attrs"].strip(),
            )
            yield span, m.group(0).rstrip("\r\n")


# A span name leads with the word for the level that produced it. The words come
# from `simpler.worker_level.WorkerLevel`, and this parser cannot import the
# runtime package, so this is a second copy of that ladder.
# `test_every_level_word_the_ladder_names_is_a_word_this_parser_knows` compares
# the two as sets: a level added there and not here makes `span_family` answer
# `unknown` for a word the runtime emits, which puts per-task spans into
# invocation grouping instead of excluding them.
_CHIP_WORD = "chip"
_CORE_WORD = "core"
_NODE_WORDS = ("node", "network1", "network2", "network3")

# Reserved for producers outside simpler: `ext.<producer>.<span>`. Without a
# reserved word a caller's span called `host.foo` would parse as one of ours.
_EXTERNAL_WORD = "ext"


def span_family(name):
    """Classify `name` by the producer its leading word names.

    Returns ``"chip"``, ``"core"``, ``"node"``, ``"external"``, or ``"unknown"``.
    Every level at or above L3 answers ``"node"`` — the family takes its lowest
    member's name — because they run the same orchestrator and scheduler code and
    so form one family whichever word a given process resolved to.
    """
    head = name.split(".", 1)[0]
    if head == _EXTERNAL_WORD:
        return "external"
    if head == _CHIP_WORD:
        return "chip"
    if head == _CORE_WORD:
        return "core"
    if head in _NODE_WORDS:
        return "node"
    return "unknown"


def node_span_leaf(name):
    """The part of a node-family span name after its level word, else ``None``.

    Call sites match on the leaf rather than the whole name because the level
    word varies by the process that emitted it — ``node.submit`` from an L3 and
    ``network1.submit`` from an L4 are the same decision point.
    """
    if span_family(name) != "node":
        return None
    _, _, leaf = name.partition(".")
    return leaf


def external_producer(name):
    """The producer segment of an ``ext.<producer>.<span>`` name, else ``None``.

    All three segments must be present and non-empty: ``ext.pypto.decode_layer``
    attributes to ``pypto``, while ``ext.foo`` names no span of its own,
    ``ext..foo`` names no producer, and ``ext.pypto.`` names a producer but no
    span. None of those resolve, so a malformed name lands in an unattributed
    lane instead of another producer's.

    Attribution is separate from :func:`span_family`, which answers only whether
    a name is ours. A name under ``ext.`` is never ours whatever follows it.
    """
    if span_family(name) != "external":
        return None
    parts = name.split(".")
    if len(parts) < 3 or not parts[1] or not parts[2]:
        return None
    return parts[1]


def invocation_spans(spans):
    """Return the spans the invocation-keyed views may consume.

    Scheduler, direct submission and external spans have no invocation.
    Worker waits use the handle ID, which can collide with a native invocation.

    Everything else is kept, **including a name this parser does not recognize**.
    Dropping an unfamiliar family silently is how ``chip.prewarm.build`` once
    vanished from the tables.
    """
    return [
        span
        for span in spans
        if span.name != "chip.direct_submit"
        and not span.name.startswith("worker.")
        and span_family(span.name) not in ("node", "external")
    ]


def group_invocations(spans):
    """Group spans into Invocation objects keyed by (pid, inv)."""
    groups: dict = {}
    for s in spans:
        key = (s.pid, s.inv)
        inv = groups.get(key)
        if inv is None:
            inv = Invocation(pid=s.pid, inv=s.inv, hid=s.hid)
            groups[key] = inv
        if s.name == "chip.run":
            inv.hid = s.hid
        inv.spans.append(s)
    # Stable order: by pid then inv.
    return [groups[k] for k in sorted(groups)]


def bucket_by_hid(invocations):
    """Map hid -> [Invocation], ordered by inv within each bucket."""
    buckets: dict = defaultdict(list)
    for inv in invocations:
        buckets[inv.hid].append(inv)
    for bucket in buckets.values():
        bucket.sort(key=lambda i: i.inv)
    return buckets


# Ordinary and joined submissions share the same per-invocation host spans.
_PREPARE_SPAN = "chip.run.bind"
_HOST_ORCH_SPAN = "chip.run.bind.orch"
# The optional bind breakdown names its segments independently of the
# lightweight intervals. Both views use the same labels for their shared work.
HOST_ORCH_LABELS = {
    _HOST_ORCH_SPAN: "Host Orch",
    "chip.run.bind.host_orch": "Graph Build",
    "chip.run.bind.graph_pack": "Graph Pack",
    "chip.run.bind.orch.heap_plan": "Heap Plan",
    "chip.run.bind.calendar": "Scheduler State Build",
    "chip.run.bind.calendar.plan": "Calendar Plan",
}
_PREPARE_WORK = {_PREPARE_SPAN, *HOST_ORCH_LABELS}
_DEVICE_SPAN = "chip.run.runner_run"
_RELEASE_SPAN = "chip.run.claim_release"
_JOIN_SPAN = "chip.run.joined_launch"
_DEVICE_WALL_SPAN = "chip.run.runner_run.device_wall"
_NATIVE_REQUIRED_SPANS = (_PREPARE_SPAN, _DEVICE_SPAN, _RELEASE_SPAN)
_PIPELINE_IDENTITY_FIELDS = ("run_id", "dispatch_id", "slot_id", "generation")


def _run_invocations(invocations, *, require_complete=False):
    """Attach actual work from retryable prepares to the final call on the same lease."""
    pending = defaultdict(list)
    for inv in invocations:
        root = inv.root()
        if root is None:
            continue
        attrs = _parsed_attrs(root)
        key = (inv.pid, inv.hid, attrs.get("ctx"), *(attrs.get(k) for k in _PIPELINE_IDENTITY_FIELDS))
        if attrs.get("retry") == 1:
            if None not in key:
                pending[key].extend(s for s in inv.spans if not s.is_device and s.name in _PREPARE_WORK)
            elif require_complete:
                raise NativeOverlapError(f"incomplete retry identity for pid={inv.pid} inv={inv.inv}")
            continue
        work = pending.pop(key, [])
        yield Invocation(inv.pid, inv.inv, inv.hid, work + inv.spans) if work else inv
    if require_complete and pending:
        raise NativeOverlapError(f"missing final invocation for retry: {next(iter(pending))}")


def _native_dispatches(spans):
    """Map each native run's identity to its invocation and all prepare intervals.

    The identity rides on the root ``chip.run`` span, and every sub-span of
    that run shares its ``(pid, inv)`` — so grouping by invocation is what joins
    the windows to the identity. An invocation whose root carries no identity is
    not a phased native run and is skipped.
    """
    direct = defaultdict(list)
    for span in spans:
        if span.name == "chip.direct_submit" and span.inv == 0:
            attrs = _parsed_attrs(span)
            direct[span.pid, attrs.get("ctx"), attrs.get("slot_id"), attrs.get("generation")].append(span.ts)

    fields = (*_PIPELINE_IDENTITY_FIELDS, "ctx")
    dispatches = {}
    groups = group_invocations(invocation_spans(spans))
    for invocation in _run_invocations(groups, require_complete=True):
        root = invocation.root()
        assert root is not None
        attrs = _parsed_attrs(root)
        if not any(field in attrs for field in fields):
            continue
        missing = [field for field in fields if field not in attrs]
        if missing:
            raise NativeOverlapError(
                f"{root.name} (pid={root.pid} inv={root.inv}) is missing identity field(s): {', '.join(missing)}"
            )
        try:
            identity = NativeDispatchIdentity(
                pid=root.pid,
                run_id=int(attrs["run_id"]),
                dispatch_id=int(attrs["dispatch_id"]),
                ctx=int(attrs["ctx"], 16),
                slot_id=int(attrs["slot_id"]),
                generation=int(attrs["generation"]),
            )
        except (TypeError, ValueError) as exc:
            raise NativeOverlapError(f"{root.name} has a non-integer identity") from exc
        if not root.inv or identity.ctx <= 0 or identity.sequence <= 0:
            raise NativeOverlapError(f"invalid native execution lane: {identity}")
        if not identity.dispatch_id:
            submits = direct[root.pid, attrs["ctx"], identity.slot_id, identity.generation]
            first_bind = min((s.ts for s in invocation.host_intervals(_PREPARE_SPAN)), default=root.ts)
            if identity.run_id or len(submits) != 1 or submits[0] > min(first_bind, root.ts):
                raise NativeOverlapError(f"missing or ambiguous direct submission for {identity}")
        if identity in dispatches:
            raise NativeOverlapError(f"duplicate identity for pid={identity.pid} sequence={identity.sequence}")
        for name in ("chip.run", _JOIN_SPAN, _DEVICE_WALL_SPAN):
            if sum(span.name == name for span in invocation.spans) > 1:
                raise NativeOverlapError(f"duplicate {name} for pid={root.pid} inv={root.inv}")
        dispatches[identity] = invocation
    return dispatches


def assert_device_wall_order(predecessor, successor):
    """Check AICPU execution order using absolute RunWall cycles on one chip."""
    fields = ("dev_id", "dev_cnt_hz", "dev_start_cycle", "dev_end_cycle")
    prior, current = _parsed_attrs(predecessor), _parsed_attrs(successor)
    for span, wall in ((predecessor, prior), (successor, current)):
        if (
            span.name != _DEVICE_WALL_SPAN
            or wall.get("clk") != "dev"
            or not all(isinstance(wall.get(key), int) for key in fields)
            or wall["dev_id"] < 0
            or wall["dev_cnt_hz"] <= 0
            or not 0 < wall["dev_start_cycle"] < wall["dev_end_cycle"]
        ):
            raise NativeOverlapError(f"invalid AICPU device wall: {wall}")
    if prior["dev_id"] != current["dev_id"] or prior["dev_cnt_hz"] != current["dev_cnt_hz"]:
        raise NativeOverlapError(f"incomparable AICPU device walls: {prior}, {current}")
    if current["dev_start_cycle"] < prior["dev_end_cycle"]:
        raise NativeOverlapError(f"AICPU execution overlapped or reordered: {prior}, {current}")


def check_joined_launch(predecessor, successor, receipt):
    """Validate a join against both chip.run roots and return whether the predecessor was still pending."""
    prior, current, join = map(_parsed_attrs, (predecessor, successor, receipt))
    if (
        predecessor.name != "chip.run"
        or successor.name != "chip.run"
        or receipt.name != _JOIN_SPAN
        or not predecessor.pid == successor.pid == receipt.pid
        or min(predecessor.inv, successor.inv) <= 0
        or predecessor.inv == successor.inv
        or successor.inv != receipt.inv
        or not prior.get("ctx")
        or prior["ctx"] != current.get("ctx")
    ):
        raise NativeOverlapError(f"joined launch does not identify the adjacent invocations: {join}")
    expected = {
        "p_inv": predecessor.inv,
        "p_disp": prior.get("dispatch_id"),
        "p_slot": prior.get("slot_id"),
        "s_disp": current.get("dispatch_id"),
        "s_slot": current.get("slot_id"),
    }
    if expected["p_slot"] == expected["s_slot"] or any(
        not isinstance(value, int) or value < 0 or join.get(key) != value for key, value in expected.items()
    ):
        raise NativeOverlapError(f"joined launch does not identify the adjacent runs: {join}")
    if join.get("observed") != 1 or join.get("rc") != 0 or join.get("unfired") not in (0, 1):
        raise NativeOverlapError(f"invalid joined launch observation: {join}")
    return bool(join["unfired"])


def assert_native_overlap(spans, *, require_hidden=False):
    """Prove native prepare overlap and FIFO launch ordering for adjacent runs.

    Two properties per adjacent pair on one worker lane:

    * ``bind(N+1)`` overlaps ``runner_run(N)`` — the intervals intersect, which
      is what makes the successor's preparation concurrent with the
      predecessor's device work.
    * An ordinary launch follows ``claim_release(N)``. A joined enqueue can
      precede release. Its receipt must match both runs and their AICPU
      execution intervals must be ordered on the same device.

    ``bind`` is the successor's own arena build and host orchestration and sits
    inside its prepare, so reading it is conservative: an overlap it reports is
    one the prepare certainly had.

    ``require_hidden`` additionally demands that the preparation *finish* inside
    the predecessor's device window — fully hidden rather than merely
    overlapping. That is a claim about pipeline depth and is sensitive to host
    scheduling, so it is opt-in: a bind that runs long on a contended machine
    still overlaps.
    """
    dispatches = _native_dispatches(list(spans))
    by_worker = defaultdict(list)
    for identity, invocation in dispatches.items():
        final = {s.name for s in invocation.spans if s.inv == invocation.inv and not s.is_device}
        missing = [name for name in _NATIVE_REQUIRED_SPANS if name not in final]
        if missing:
            raise NativeOverlapError(f"sequence={identity.sequence} is missing span(s): {', '.join(missing)}")
        by_worker[identity.pid, identity.ctx].append((identity, invocation.by_name()))

    checks = []
    for lane in by_worker.values():
        if len({bool(identity.dispatch_id) for identity, _ in lane}) > 1:
            raise NativeOverlapError("mixed scheduled and direct submissions have no common FIFO sequence")
        lane.sort(key=lambda item: item[1][_DEVICE_SPAN].ts)
        for (predecessor, pred_spans), (successor, succ_spans) in zip(lane, lane[1:]):
            if successor.sequence <= predecessor.sequence:
                raise NativeOverlapError(
                    f"launch order is not monotonic: predecessor={predecessor.sequence} successor={successor.sequence}"
                )
            pred_device = pred_spans[_DEVICE_SPAN]
            pred_release = pred_spans[_RELEASE_SPAN]
            binds = dispatches[successor].host_intervals(_PREPARE_SPAN)
            succ_device = succ_spans[_DEVICE_SPAN]
            pred_device_end = pred_device.ts + pred_device.dur
            if not any(max(s.ts, pred_device.ts) < min(s.ts + s.dur, pred_device_end) for s in binds):
                raise NativeOverlapError(
                    f"preparation did not overlap: sequence={successor.sequence} "
                    f"binds={[(s.ts, s.ts + s.dur) for s in binds]} predecessor_device="
                    f"[{pred_device.ts},{pred_device_end}]"
                )
            succ_prepare_end = max(s.ts + s.dur for s in binds)
            if require_hidden and succ_prepare_end > pred_device_end:
                raise NativeOverlapError(
                    f"preparation was not fully hidden: sequence={successor.sequence} prepare_end="
                    f"{succ_prepare_end} predecessor_device_end={pred_device_end}"
                )
            if _JOIN_SPAN in succ_spans:
                check_joined_launch(pred_spans["chip.run"], succ_spans["chip.run"], succ_spans[_JOIN_SPAN])
                if _DEVICE_WALL_SPAN not in pred_spans or _DEVICE_WALL_SPAN not in succ_spans:
                    raise NativeOverlapError(f"missing AICPU device wall: sequence={successor.sequence}")
                assert_device_wall_order(pred_spans[_DEVICE_WALL_SPAN], succ_spans[_DEVICE_WALL_SPAN])
            elif succ_device.ts < pred_release.ts:
                raise NativeOverlapError(
                    f"device execution reordered before the claim release: sequence={successor.sequence} "
                    f"device_start={succ_device.ts} predecessor_release={pred_release.ts}"
                )
            checks.append(NativeOverlapCheck(predecessor=predecessor, successor=successor))
    if not checks:
        raise NativeOverlapError("need at least two complete native runs on one worker lane")
    return checks


def _fmt_us(ns: int) -> str:
    return f"{ns / 1000.0:.1f}"


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _median(values):
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def _run_buckets(buckets):
    """Exclude registration and proof records before counting or ranking callables.

    These groups can share hid=0 with HBG. Other consumers still have access
    to the raw groups when they need out-of-run events.
    """
    runs = {}
    for hid, group in buckets.items():
        calls = list(_run_invocations(group))
        if calls:
            runs[hid] = calls
    return runs


def print_tpot_table(buckets, label_for_hid=None, stream=sys.stdout):
    """Print a per-callable TPOT table. The most-invoked bucket is decode."""
    buckets = _run_buckets(buckets)
    if not buckets:
        print("No [STRACE] markers found.", file=stream)
        return

    ordered = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    for hid, invs in ordered:
        label = (label_for_hid or {}).get(hid, "")
        header = f"callable hid={hid}"
        if label:
            header += f" ({label})"
        header += f" — {len(invs)} invocation(s)"
        print(header, file=stream)

        durs = [inv.root().dur for inv in invs]
        print(
            f"  chip.run: mean={_fmt_us(int(_mean(durs)))}us min={_fmt_us(min(durs))}us max={_fmt_us(max(durs))}us",
            file=stream,
        )

        # Mean of each sub-stage across invocations (by span name).
        stage_durs: dict = defaultdict(list)
        for inv in invs:
            for name, span in inv.by_name().items():
                if name == "chip.run":
                    continue
                duration = inv.duration_ns(span)
                if duration is not None:
                    stage_durs[name].append(duration)
        for name in sorted(stage_durs, key=lambda n: (-len(stage_durs[n]), n)):
            ds = stage_durs[name]
            indent = "  " + "  " * name.count(".")
            print(f"{indent}{name}: mean={_fmt_us(int(_mean(ds)))}us (n={len(ds)})", file=stream)
        print(file=stream)


_ROUNDS_TABLE_COLUMNS = ("Host", "Device", "Orch", "Sched", "AICore")


def _round_metrics(inv):
    """Report each role on its own clock in microseconds."""
    names = inv.by_name()
    phases = device_phases(unique_spans(inv.spans))

    def duration(span):
        return (inv.duration_ns(span) or 0) / 1000.0 if span is not None else 0.0

    def phase_span(marker):
        phase = phases.get(f"{_DEVICE_WALL_SPAN}.{marker}")
        return phase.span if phase is not None else None

    host_orch = names.get(_HOST_ORCH_SPAN)
    return (
        duration(names.get("chip.run")),
        duration(names.get(_DEVICE_WALL_SPAN)),
        duration(host_orch if host_orch and not host_orch.is_device else phase_span("orch")),
        duration(phase_span("sched")),
        duration(names.get("chip.run.runner_run.aicore_wall")),
    )


def print_rounds_table(buckets, stream=sys.stdout):
    """Print per-round Host/Device/Orch/Sched/AICore times for the busiest hid.

    This renders the per-round benchmark table that ``scene_test`` used to print
    inline. The most-invoked hid bucket is treated as the rounds (one row per
    invocation, ordered by ``inv``); each row's metrics come from
    :func:`_round_metrics`. Columns without any measured durations are hidden.

    The output format is consumed by ``tools/benchmark_rounds.sh``'s
    framework-table parser (header ``Round  Host (us) …``, ``Avg Host:``
    terminator).
    """
    buckets = _run_buckets(buckets)
    if not buckets:
        print("No [STRACE] markers found.", file=stream)
        return

    # Busiest hid = the rounds (decode emits one invocation per token; a static
    # L2 example emits one per --rounds repetition).
    invs = max(buckets.values(), key=len)
    rows = [_round_metrics(inv) for inv in sorted(invs, key=lambda i: i.inv)]

    n = len(rows)
    # Host (col 0) is always captured → averaged over all rounds. Every other
    # column is shown only if some round captured it, and averaged over nonzero.
    host_vals = sorted(r[0] for r in rows)
    host_avg = sum(host_vals) / n

    nz = {}  # col idx -> sorted nonzero values (cols 1..N)
    for idx in range(1, len(_ROUNDS_TABLE_COLUMNS)):
        vals = sorted(r[idx] for r in rows if r[idx] > 0.0)
        if vals:
            nz[idx] = vals
    shown = [0] + [idx for idx in range(1, len(_ROUNDS_TABLE_COLUMNS)) if idx in nz]

    def _avg(idx):
        return sum(nz[idx]) / len(nz[idx])

    header = f"  {'Round':<6}"
    for idx in shown:
        header += f"  {_ROUNDS_TABLE_COLUMNS[idx] + ' (us)':>12}"
    print(header, file=stream)
    print("  " + "-" * (len(header) - 2), file=stream)
    for i, r in enumerate(rows):
        line = f"  {i:<6d}"
        for idx in shown:
            line += f"  {r[idx]:>12.1f}" if idx == 0 or r[idx] > 0 else f"  {'-':>12}"
        print(line, file=stream)

    summary = f"  Avg Host: {host_avg:.1f} us"
    for idx in shown[1:]:
        summary += f"  |  Avg {_ROUNDS_TABLE_COLUMNS[idx]}: {_avg(idx):.1f} us"
        if idx == 1 or len(nz[idx]) < n:
            summary += f" [{len(nz[idx])}/{n}]"
    summary += f"  ({n} rounds)"
    print(summary, file=stream)

    trim = 10
    if n > 2 * trim:
        tc = n - 2 * trim
        host_trim = sum(host_vals[trim:-trim]) / tc
        msg = f"  Trimmed Avg Host: {host_trim:.1f} us"
        if 1 in nz and len(nz[1]) > 2 * trim:
            dev = nz[1]
            msg += f"  |  Trimmed Avg Device: {sum(dev[trim:-trim]) / (len(dev) - 2 * trim):.1f} us"
        msg += f"  (dropped {trim} low + {trim} high, {tc} rounds used)"
        print(msg, file=stream)


def _bucket_label(buckets, hid):
    """Short human label for an hid: 'decode' (busiest bucket) / 'prefill' (once) / hid prefix."""
    if not buckets:
        return hid[:8]
    ordered = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    if hid == ordered[0][0] and len(ordered[0][1]) > 1:
        return "decode"
    if len(buckets.get(hid, [])) == 1:
        return "prefill"
    return hid[:8]


_PHASE_FIELDS = {"di", "dp", "dt", "dl"}
_OPAQUE_FIELDS = _PHASE_FIELDS | {"hi", "hp", "hf", "ho", "ht", "hn", "hz"}


def _parsed_attrs(span):
    attrs = {}
    for attribute in span.attrs.split():
        key, separator, value = attribute.partition("=")
        if not separator:
            continue
        # Ambiguous declarations cannot prove parentage or track placement.
        if key in _PHASE_FIELDS and key in attrs:
            attrs[key] = None
            continue
        # User-selected track names and flow IDs are opaque, including leading zeros.
        if key not in _OPAQUE_FIELDS and re.fullmatch(r"-?\d+", value):
            attrs[key] = int(value)
        else:
            field_value = decode_field(value)
            attrs[key] = unquote(field_value) if external_producer(span.name) else field_value
    return attrs


@dataclass(frozen=True)
class DevicePhase:
    """A measured interval with its declared parent, independent of layout."""

    span: Span
    id: str
    track: str
    label: str
    parent: DevicePhase | None

    @property
    def end(self):
        return self.span.ts + self.span.dur

    @property
    def track_parent(self):
        """The nearest ancestor on this serial track can enclose this slice."""
        ancestor = self.parent
        while ancestor and ancestor.track != self.track:
            ancestor = ancestor.parent
        return ancestor


def _phase_conflicts(phases):
    """A serial track cannot represent overlapping siblings. Reject both sides."""
    siblings = defaultdict(list)
    for phase in phases:
        enclosing = phase.track_parent
        siblings[phase.track, enclosing.id if enclosing else None].append(phase)
    conflicts = set()
    for group in siblings.values():
        latest = None
        for phase in sorted(group, key=lambda p: p.span.ts):
            if latest and phase.span.ts < latest.end:
                conflicts.update((phase.id, latest.id))
            if not latest or phase.end > latest.end:
                latest = phase
    return conflicts


def device_phases(spans) -> dict[str, DevicePhase]:
    """Resolve one invocation's declared phases by marker name, parents first.

    Only a unique chain back to the RunWall can place a phase. No absolute
    counter is needed here, so relative-only captures retain their tree.
    """
    records = [(s, _parsed_attrs(s)) for s in spans if s.is_device]
    names = Counter(s.name for s, _ in records)
    ids = Counter(attrs.get("di") for _, attrs in records)
    children = defaultdict(list)
    pending = deque()
    for span, attrs in records:
        if not all(attrs.get(field) for field in ("di", "dt", "dl")):
            continue
        if names[span.name] != 1 or ids[attrs["di"]] != 1 or span.dur <= 0:
            continue
        if span.name == _DEVICE_WALL_SPAN:
            if span.ts == 0 and "dp" not in attrs:
                pending.append((span, attrs, None))
        elif attrs.get("dp"):
            children[attrs["dp"]].append((span, attrs))

    ordered = []
    while pending:
        span, attrs, parent = pending.popleft()
        phase = DevicePhase(span, attrs["di"], attrs["dt"], attrs["dl"], parent)
        ordered.append(phase)
        for child, fields in children[phase.id]:
            if (child.tid, child.hid) != (span.tid, span.hid):
                continue
            if span.ts <= child.ts and child.ts + child.dur <= phase.end:
                pending.append((child, fields, phase))

    conflicts = _phase_conflicts(ordered)
    accepted = {}
    for phase in ordered:
        if phase.id not in conflicts and (phase.parent is None or phase.parent.span.name in accepted):
            accepted[phase.span.name] = phase
    return accepted


def load_host_phase_records(paths):
    """Read host phase records from ``host_phase_records.jsonl`` files.

    One JSON object per prepare pass, as written by a runtime with a host prepare
    path. Malformed lines are skipped rather than fatal: the artifact is appended
    to while a run is in flight, so a truncated last line is an ordinary outcome,
    not a broken file. A line that parses but is not an object, or whose
    ``records`` is not a list, is malformed in the same sense and skipped here so
    no consumer has to re-check it.
    """
    passes = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    one_pass = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(one_pass, dict) or not isinstance(one_pass.get("records", []), list):
                    continue
                passes.append(one_pass)
    return passes


# Bind segments share the chip.run.bind prefix. Image staging runs during publication.
_BIND_PHASE_NAMES = frozenset(
    {
        "args",
        "arena_build",
        "static_arena",
        "gm_heap",
        "shared_mem",
        "runtime_init",
        "host_orch",
        "graph_pack",
        "arena_h2d",
        "image_stage",
        "host_view_close",
    }
)


_NON_SEGMENT_BIND_SPANS = {"orch", "calendar", "compatibility", "overlap", "prebuilt"}


def bind_segment_name(span):
    """Keep unknown direct segments visible to the counter reports."""
    parent, _, phase = span.name.rpartition(".")
    if not span.is_device and parent == _PREPARE_SPAN and phase and phase not in _NON_SEGMENT_BIND_SPANS:
        return phase
    return None


# Phases a recorder worker emits, so a record carrying a tid of its own belongs
# on the recorder lane rather than the main one. Current names only: the record
# phase has also been called "record_node" and "record_in_graph_task", and this
# set accepts neither. An unknown phase name is silently attributed to host_main
# rather than rejected, so a log from either era draws its recorder work on the
# main lane -- re-capture rather than read an old log through this tool.
_RECORD_WORKER_PHASE_NAMES = frozenset({"record_sub_task", "build_graph_image"})


def host_record_spans(spans, passes):
    """Join phase records to Host invocations by PID and invocation ID.

    A matching bind supplies the main thread. Recorder events keep their own
    thread IDs. Both sources use CLOCK_MONOTONIC. Original timestamps place
    image staging inside publication even though its name uses the bind prefix.
    Passes without a matching bind are counted as dropped.

    **A segment the log already carries as a span is skipped here.** The runtime
    emits each bind segment as a `[STRACE]` span, and that span carries the
    segment's attributes — byte and tensor counts, fault and CPU counters — where
    this artifact carries only ``detail``. So the log wins and the artifact fills
    in the segments it has that the log does not: a run whose breakdown switch was
    off collects records without emitting spans, and then the artifact is the only
    source. Orchestrator operations have no span form at all and always come from
    here.

    Returns the spans, the number of passes with no matching ``bind`` span, and
    the number of records skipped as already present in the log.
    """
    bind_by_key = {(span.pid, span.inv): span for span in spans if span.name == _PREPARE_SPAN and not span.is_device}
    already_in_log = {(span.pid, span.inv, span.name) for span in spans if not span.is_device}
    out = []
    dropped_passes = 0
    skipped_records = 0
    for one_pass in passes:
        key = (one_pass.get("pid"), one_pass.get("inv"))
        parent = bind_by_key.get(key)
        if parent is None:
            dropped_passes += 1
            continue
        for record in one_pass.get("records", []):
            try:
                start = int(record["start_ns"])
                end = int(record["end_ns"])
                phase = str(record["phase"])
            except (KeyError, TypeError, ValueError):
                continue
            raw_tid = record.get("tid", parent.tid)
            try:
                record_tid = int(raw_tid)
            except (TypeError, ValueError):
                record_tid = parent.tid
            if record_tid <= 0:
                record_tid = parent.tid
            is_record_worker = "tid" in record and record_tid != parent.tid
            if phase in _BIND_PHASE_NAMES:
                name = f"{_PREPARE_SPAN}.{phase}"
                if (parent.pid, parent.inv, name) in already_in_log:
                    skipped_records += 1
                    continue
                depth = parent.depth + 1
                record_tid = parent.tid
                phase_thread = "host_main"
            else:
                name = f"{_PREPARE_SPAN}.host_orch.{phase}"
                depth = parent.depth + 2
                if phase in _RECORD_WORKER_PHASE_NAMES and is_record_worker:
                    phase_thread = "graph_record_worker"
                elif phase == "graph_submit":
                    phase_thread = "graph_submit_main"
                else:
                    phase_thread = "host_main"
            out.append(
                Span(
                    pid=parent.pid,
                    tid=record_tid,
                    inv=parent.inv,
                    hid=parent.hid,
                    depth=depth,
                    name=name,
                    ts=start,
                    dur=max(0, end - start),
                    attrs=(
                        f"detail={record.get('detail', 0)} src=host_phase_records host_phase_thread={phase_thread}"
                        + (" hn=Graph_Recorder" if phase_thread == "graph_record_worker" else "")
                    ),
                )
            )
    return out, dropped_passes, skipped_records


def _print_agg_tree(invs, stream=sys.stdout):
    """Aggregate median durations using a single Host hierarchy per callable.

    Ordinary dotted parents can be absent in individual calls. Resolve their
    names across all calls, but require a valid device chain in each call.
    """
    host_nodes = {s.name: s for inv in invs for s in inv.spans if not s.is_device}
    samples = defaultdict(list)
    children = defaultdict(dict)
    for inv in invs:
        named = inv.by_name()
        phases = device_phases(unique_spans(inv.spans))
        for span in named.values():
            if span.is_device and span.name != _DEVICE_WALL_SPAN and span.name not in phases:
                if _PHASE_FIELDS.intersection(_parsed_attrs(span)):
                    continue  # An invalid declaration must not acquire a guessed parent.
            path = []
            node = span
            while node:
                phase = phases.get(node.name) if node.is_device else None
                label = phase.label.replace("_", " ") if phase else node.name.rsplit(".", 1)[-1]
                if not node.is_device:
                    label = HOST_ORCH_LABELS.get(node.name, label)
                path.append((node.name, label, node.is_device))
                if phase and phase.parent:
                    node = phase.parent.span
                elif (
                    not node.is_device
                    and node.name in HOST_ORCH_LABELS
                    and node.name.rpartition(".")[0] == _PREPARE_SPAN
                    and node.name != _HOST_ORCH_SPAN
                    and _HOST_ORCH_SPAN in named
                ):
                    node = named[_HOST_ORCH_SPAN]
                else:
                    parent = node.name.rpartition(".")[0]
                    # Only a local device record can enclose an unlabelled task slot.
                    node = host_nodes.get(parent) or (named.get(parent) if node.is_device and not phase else None)
            key = tuple(reversed(path))
            duration = inv.duration_ns(span)
            if duration is not None:
                samples[key].append(duration)
            children[key[:-1]][key] = span.ts

    def emit(path):
        for child, _ in sorted(children[path].items(), key=lambda item: item[1]):
            _, label, device = child[-1]
            tag = " [dev]" if device else ""
            duration = f"{_median(samples[child]) / 1000.0:.1f} us" if samples[child] else "-"
            stream.write(f"{'  ' * len(path)}{label:<22}{tag:>6}  {duration:>15}\n")
            emit(child)

    emit(())


def print_tree(buckets, stream=sys.stdout):
    """Print an indented tree of median span durations for each callable."""
    buckets = _run_buckets(buckets)
    if not buckets:
        print("No [STRACE] markers found.", file=stream)
        return
    ordered = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    for hid, invs in ordered:
        label = _bucket_label(buckets, hid)
        n = len(invs)
        suffix = f" — median of {n} invocation(s)" if n > 1 else " — 1 invocation"
        print(f"callable hid={hid} ({label}){suffix}", file=stream)
        _print_agg_tree(invs, stream=stream)
        print(file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "log",
        nargs="+",
        help="one or more host/CANN logs containing [STRACE] lines, '-' for stdin, or a directory holding "
        f"{_LOG_FILE_GLOB} files. Several inputs are concatenated: records carry their "
        "own pid, so a whole run's per-process logs, or logs from several runs, can be passed together.",
    )
    ap.add_argument(
        "--rounds-table",
        action="store_true",
        help="print a per-round Host/Device/Orch/Sched/AICore table (the format tools/benchmark_rounds.sh "
        "parses) instead of the per-callable TPOT table",
    )
    ap.add_argument(
        "--tree",
        action="store_true",
        help="print an indented nested span tree per callable (device_wall → sub-phases), "
        "instead of the per-callable TPOT table",
    )
    ap.add_argument(
        "--assert-native-overlap",
        action="store_true",
        help="fail unless adjacent dispatches prove prepare(N+1) overlaps device(N) and preserve ordered launch",
    )
    ap.add_argument(
        "--require-hidden-prepare",
        action="store_true",
        help="with --assert-native-overlap, also require prepare(N+1) to finish inside device(N) "
        "(fully hidden, not merely overlapping — sensitive to host scheduling)",
    )
    args = ap.parse_args(argv)

    spans = read_log_spans(args.log)
    invocations = group_invocations(invocation_spans(spans))
    buckets = bucket_by_hid(invocations)

    if args.assert_native_overlap:
        try:
            checks = assert_native_overlap(spans, require_hidden=args.require_hidden_prepare)
        except NativeOverlapError as exc:
            print(f"native overlap assertion failed: {exc}", file=sys.stderr)
            return 2
        print(f"Native overlap verified for {len(checks)} adjacent dispatch pair(s).")
    elif args.rounds_table:
        print_rounds_table(buckets)
    elif args.tree:
        print_tree(buckets)
    else:
        print_tpot_table(buckets)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
