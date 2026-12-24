# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read child-owned evidence for joined submissions and device execution order."""

import re
import time
from pathlib import Path

from simpler_setup.tools.strace_timing import assert_device_wall_order, check_joined_launch, parse_spans


def _child_log_directory():
    """The directory this worker's chip children append their host logs to."""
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
            "receipt": span,
            "pid": span.pid,
            "inv": span.inv,
            "successor": (int(attributes["s_disp"]), int(attributes["s_slot"])),
            "predecessor": (int(attributes["p_disp"]), int(attributes["p_slot"])),
            "predecessor_inv": int(attributes["p_inv"]),
            "observed": attributes["observed"] == "1",
            "unfired": attributes["unfired"] == "1",
            "query_rc": int(attributes["rc"]),
        }
    except (KeyError, ValueError):
        # The logger marks a field it truncated with `~`. Keep the raw text rather than dropping
        # it: a record that cannot be read is a different failure from no record at all.
        return {"pid": span.pid, "inv": span.inv, "malformed": span.attrs}


def _native_stream_failure(line):
    """The existing native SDK failure record; it deliberately carries no run_id."""
    match = re.search(
        r"Run device failure: device=(?P<device>-?\d+) runner=(?P<ctx>0x[0-9a-fA-F]+) rc=(?P<rc>-?\d+) "
        r"generation=(?P<generation>\d+) "
        r"dispatch_id=(?P<dispatch_id>\d+) pipeline_slot=(?P<slot_id>\d+) "
        r"cid=-?\d+ chip_hash=0x[0-9a-fA-F]+ chip_dev=0x[0-9a-fA-F]+ "
        r"runtime_args=(?:0x[0-9a-fA-F]+|\(nil\))\s*$",
        line,
    )
    return None if match is None else {name: int(value, 0) for name, value in match.groupdict().items()}


def _handle_stream_failure(error):
    """A supported strong-observation status with the original native handle identity."""
    matches = list(
        re.finditer(
            r"finalize_native_run failed with code (?P<rc>-?\d+) "
            r"\(run_id=(?P<run_id>\d+) slot=(?P<slot_id>\d+) generation=(?P<generation>\d+) "
            r"dispatch_id=(?P<dispatch_id>\d+)\)",
            error,
        )
    )
    if len(matches) != 1:
        return None
    fields = {name: int(value) for name, value in matches[0].groupdict().items()}
    # This bounded controlled-fault scene has only qualified this SDK status. Other failures
    # remain failures with their original evidence, rather than becoming a generic poison pass.
    return fields if fields["rc"] == 507018 else None


def _established(record, case_runs, pid):
    return (
        record.get("observed")
        and record["unfired"]
        and record["query_rc"] == 0
        and (pid is None or record["pid"] == pid)
        and record["predecessor_inv"] > 0
        and record["inv"] > 0
        and record["predecessor_inv"] != record["inv"]
        and record["predecessor"][0] < record["successor"][0]
        and record["predecessor"] in case_runs
        and record["successor"] in case_runs
    )


def established_pairs(records, case_runs, pid=None):
    """The successor was submitted while its named predecessor was still incomplete."""
    return {(record["predecessor"], record["successor"]) for record in records if _established(record, case_runs, pid)}


def await_records(cursor, records, budget_s, satisfied):
    """Drain whole records until the evidence arrives or the caller's budget expires."""
    deadline = time.monotonic() + budget_s
    while True:
        records.extend(cursor.take())
        if satisfied(records):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def requires_aicore_wall(platform, runtime):
    return platform == "a5" and runtime == "host_build_graph"


def assert_aicore_order(ahead, behind):
    """Compare AICore business work on its own clock, independent of the AICPU origin."""
    assert ahead is not None and behind is not None, f"Missing AICore work interval: {ahead}, {behind}"
    bounds = []
    for span in (ahead, behind):
        attrs = _attributes(span)
        assert attrs["clk"] == "dev" and attrs["clock_source"] == "aicore", span
        start, end, rate = (int(attrs[key]) for key in ("aicore_start_cycle", "aicore_end_cycle", "aicore_cnt_hz"))
        assert 0 < start < end and rate > 0, span
        bounds.append((start, end, rate))
    first, second = bounds
    assert first[2] == second[2] and first[1] <= second[0], f"AICore work out of order or incomparable: {bounds}"


class RunTrace:
    """A byte cursor per child, opened before submission at the current end of its own log."""

    def __init__(self, worker, directory=None):
        directory = Path(directory or _child_log_directory())
        self._pids = list(worker._chip_pids)  # noqa: SLF001 -- white-box child attribution
        # Worker forks and appends chip PIDs in its explicit configured device order.
        config = getattr(worker, "_config", {}) or {}
        device_ids = config.get("device_ids")
        self.device_by_pid = {}
        if (
            isinstance(device_ids, (list, tuple))
            and len(device_ids) == len(self._pids)
            and len(set(self._pids)) == len(self._pids)
            and all(isinstance(device, int) and not isinstance(device, bool) and device >= 0 for device in device_ids)
        ):
            self.device_by_pid = dict(zip(self._pids, device_ids))
        self._paths = {pid: directory / f"host.{pid}.log" for pid in self._pids}
        self._offsets = {pid: self._size(pid) for pid in self._pids}
        #: Where each file stood when this cursor opened, so a diagnostic window can start there
        #: rather than at whatever the record cursor has since consumed.
        self._origins = dict(self._offsets)
        self.require_aicore = requires_aicore_wall(config.get("platform"), config.get("runtime"))
        self.run_of_invocation = {}
        self.keys_by_run_id = {}
        self.full_identity_of_invocation = {}
        self.identity_conflicts = set()
        self.native_stream_failures = []
        self.roots = {}
        self.joins = {}
        self.runner_runs = {}
        self.claim_releases = {}
        self.device_walls = {}
        self.aicore_walls = {}

    def _size(self, pid):
        try:
            return self._paths[pid].stat().st_size
        except FileNotFoundError:
            return 0

    @property
    def pids(self):
        """The chip children whose records this cursor will accept."""
        return list(self._pids)

    def take(self):
        """Every joined-launch record appended since the previous call.

        Identity, device execution and native failure records are folded into this cursor's own state;
        only joined-launch records are returned.
        """
        fresh = []
        for pid in self._pids:
            window = self._window(pid, self._offsets[pid])
            consumed = window.rfind(b"\n") + 1
            if consumed <= 0:
                continue
            self._offsets[pid] += consumed
            lines = window[:consumed].decode("utf-8", errors="replace").splitlines()
            for line in lines:
                failure = _native_stream_failure(line)
                if failure is not None:
                    self.native_stream_failures.append({**failure, "pid": pid})
            for span in parse_spans(lines):
                if span.pid != pid:
                    continue
                if span.name == "chip.run.joined_launch":
                    self._note_span(self.joins, pid, span)
                    fresh.append(_join_record(span))
                elif span.name == "chip.run":
                    self._note_identity(pid, span)
                elif span.name == "chip.run.runner_run":
                    self._note_span(self.runner_runs, pid, span)
                elif span.name == "chip.run.claim_release":
                    self._note_span(self.claim_releases, pid, span)
                elif span.name == "chip.run.runner_run.device_wall":
                    self._note_span(self.device_walls, pid, span)
                elif span.name == "chip.run.runner_run.aicore_wall":
                    self._note_span(self.aicore_walls, pid, span)
        return fresh

    def _window(self, pid, offset):
        try:
            with self._paths[pid].open("rb") as source:
                source.seek(offset)
                return source.read()
        except FileNotFoundError:
            return b""

    def child_log_window(self, keep_lines=900):
        """Failure diagnostics start where the cursor opened, independent of its read position."""
        return {
            pid: self._window(pid, self._origins[pid]).decode("utf-8", errors="replace").splitlines()[-keep_lines:]
            for pid in self._pids
        }

    def _note_span(self, table, pid, span):
        key = pid, span.inv
        if key in table:
            self.identity_conflicts.add(key)
        table[key] = span

    def _note_identity(self, pid, span):
        attributes = _attributes(span)
        self._note_span(self.roots, pid, span)
        key = pid, span.inv
        try:
            run = int(attributes["dispatch_id"]), int(attributes["slot_id"])
            self.run_of_invocation[key] = run
            self.keys_by_run_id.setdefault(int(attributes["run_id"]), set()).add(run)
            self.full_identity_of_invocation[key] = {
                name: int(attributes[name], 0) for name in ("run_id", "dispatch_id", "slot_id", "generation", "ctx")
            }
        except (KeyError, ValueError):
            self.identity_conflicts.add(key)

    def submitted_keys(self, run_ids):
        """Resolve exact native identities in parent submission order."""
        matches = [self.keys_by_run_id.get(run_id, set()) for run_id in run_ids]
        if any(len(keys) != 1 for keys in matches):
            return None
        keys = [next(iter(keys)) for keys in matches]
        return keys if len(set(keys)) == len(run_ids) else None

    def _owned_device(self, key):
        if key in self.identity_conflicts:
            return None
        device = self.device_by_pid.get(key[0])
        # A failed stream observation can have an exact native identity without a device wall.
        if key in self.device_walls and _attributes(self.device_walls[key]).get("dev_id") != str(device):
            return None
        return device

    def identity_of_run(self, pid, run_key):
        """A unique native root and its configured device for stream-error attribution."""
        matches = [
            (key, identity)
            for key, identity in self.full_identity_of_invocation.items()
            if key[0] == pid and self.run_of_invocation[key] == run_key
        ]
        if len(matches) != 1:
            return None
        key, identity = matches[0]
        device = self._owned_device(key)
        return None if device is None else {**identity, "device": device, "pid": pid}

    def stream_failure(self, pid, error):
        """Match a handle's exact SDK status to its root and original native record.

        The native line has no run_id. Only the exact matching root supplies that field. This
        proves the call whose stream observation failed, not which queued kernel caused it.
        """
        fields = _handle_stream_failure(error)
        if fields is None:
            return None
        identity = self.identity_of_run(pid, (fields["dispatch_id"], fields["slot_id"]))
        if identity is None or any(identity[name] != fields[name] for name in ("run_id", "generation")):
            return None
        records = [
            row
            for row in self.native_stream_failures
            if all(
                row[name] == identity[name] for name in ("pid", "ctx", "device", "generation", "dispatch_id", "slot_id")
            )
        ]
        if not records or any(row["rc"] != fields["rc"] for row in records):
            return None
        return {**identity, **fields}

    def _intervals_ready(self, key):
        return (
            key in self.roots
            and key in self.device_walls
            and self._owned_device(key) is not None
            and (not self.require_aicore or key in self.aicore_walls)
        )

    def _assert_execution_order(self, left, right):
        assert_device_wall_order(self.device_walls[left], self.device_walls[right])
        if self.require_aicore:
            assert_aicore_order(self.aicore_walls[left], self.aicore_walls[right])

    def assert_serial(self, case_runs, budget_s, *, pid=None):
        """A child's FIFO log contains any receipt before the corresponding run's final root."""
        if pid is None:
            (pid,) = self._pids
        records = []

        def retired():
            return sorted(
                (run, key)
                for key, run in self.run_of_invocation.items()
                if key[0] == pid and run[0] > case_runs.floor and self._intervals_ready(key)
            )

        assert await_records(self, records, budget_s, lambda _: len(retired()) >= 2), (
            f"both serial control runs must retire on child {pid}: {self.run_of_invocation}"
        )
        (first, left), (second, right) = retired()
        assert first[0] < second[0] and set(case_runs.sorted_keys()) <= {first, second}, (first, second)
        assert not any(
            r["pid"] == pid and ("malformed" in r or r["successor"][0] > case_runs.floor) for r in records
        ), f"serial control published a joined launch: {records}"
        release = self.claim_releases.get(left)
        launch = self.runner_runs.get(right)
        assert release is not None and launch is not None, (
            f"missing serial host evidence for {left} -> {right}: release={release}, launch={launch}"
        )
        assert 0 < release.ts <= launch.ts, f"successor launched before claim release: {release}, {launch}"
        self._assert_execution_order(left, right)

    def _joined_invocations(self, records, case_runs, pid):
        """An SDK failure can still have a join receipt and both identified native roots."""
        seen = set()
        for record in records:
            if not _established(record, case_runs, pid):
                continue
            pair = record["predecessor"], record["successor"]
            left = record["pid"], record["predecessor_inv"]
            right = record["pid"], record["inv"]
            if any(key not in self.roots or self._owned_device(key) is None for key in (left, right)):
                continue
            assert check_joined_launch(self.roots[left], self.roots[right], record["receipt"]), record
            assert right not in seen, f"ambiguous joined launch for {right}: {record}"
            seen.add(right)
            yield pair, left, right

    def joined_pairs(self, records, case_runs, pid=None):
        return {pair for pair, _, _ in self._joined_invocations(records, case_runs, pid)}

    def ordered_pairs(self, records, case_runs, pid=None):
        """Missing invocations or required execution intervals leave that edge unproved."""
        # Prepare retries may emit multiple roots. Only an attempt with device work
        # can be the common execution on both sides of an adjacent join.
        executions = {}
        for key, run in self.run_of_invocation.items():
            if key in self.device_walls or key in self.aicore_walls:
                executions.setdefault((key[0], run), set()).add(key[1])

        ordered = set()
        for pair, left, right in self._joined_invocations(records, case_runs, pid):
            if not self._intervals_ready(left) or not self._intervals_ready(right):
                continue
            for run, (child, inv) in zip(pair, (left, right)):
                attempts = executions[child, run]
                assert attempts == {inv}, f"multiple executed invocations on child {child} for {run}: {attempts}"
            self._assert_execution_order(left, right)
            ordered.add(pair)
        return ordered

    def assert_ordered(self, keys, budget_s, *, pid=None, records=None, require_all=True):
        """Check adjacent joins in submission order on one child, including late log writes."""
        if pid is None:
            (pid,) = self._pids
        assert len(keys) >= 2 and len(set(keys)) == len(keys), f"need distinct submitted dispatches: {keys}"
        required = set(zip(keys, keys[1:]))
        records = [] if records is None else records

        def ready(seen):
            ordered = self.ordered_pairs(seen, keys, pid)
            return required <= ordered if require_all else bool(required & ordered)

        assert await_records(self, records, budget_s, ready), (
            f"missing joined execution evidence on child {pid}: expected={required}, receipts={records}, "
            f"roots={self.run_of_invocation}, conflicts={self.identity_conflicts}, "
            f"AICPU={self.device_walls}, AICore={self.aicore_walls}"
        )
