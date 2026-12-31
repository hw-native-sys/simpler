# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent Serving submissions; no Prefill/Decode ordering lives here."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Callable

from .main import _read_terminal_result, _terminal_write_result, _wait

_HEADERS = ("request_id", "task_id", "task_type", "target_instance")


def parse_command(value):
    if not isinstance(value, dict) or set(value) != {*_HEADERS, "parameters"}:
        raise ValueError("a command requires request_id, task_id, task_type, target_instance and parameters")
    for name in ("request_id", "task_id"):
        identity = value[name]
        if type(identity) not in (str, int) or identity == "" or len(str(identity)) > 256:
            raise ValueError(f"{name} must be a nonempty string or integer")
    if value["task_type"] not in ("compute", "transfer"):
        raise ValueError("task_type must be compute or transfer")
    if type(value["target_instance"]) is not int or not isinstance(value["parameters"], dict):
        raise ValueError("target_instance must be an integer and parameters must be an object")
    return value


@dataclass
class Submission:
    lane: tuple[str, int]
    endpoints: tuple[int, ...]
    result: Path
    submit: Callable
    rank: int | None = None


@dataclass(eq=False)
class _Observation:
    plan: Submission
    task: _Task
    completion: object = None
    state: str = "prepared"
    attempted: bool = False
    claim: Lock = field(default_factory=Lock)
    finished: Future = field(default_factory=Future)

    @property
    def endpoints(self):
        return self.plan.endpoints


@dataclass
class _Task:
    command: dict
    remaining: int
    lock: Lock = field(default_factory=Lock)
    error: str | None = None
    uncertain: bool = False

    @property
    def key(self):
        return self.command["request_id"], self.command["task_id"]

    def reply(self, status, **fields):
        return {**{key: self.command[key] for key in _HEADERS}, "status": status, **fields}


class CommandDispatcher:
    def __init__(self, run, publish):
        self.run, self.publish = run, publish
        self.limit = run.config.get("max_inflight_tasks", 32)
        if type(self.limit) is not int or self.limit <= 0:
            raise ValueError("max_inflight_tasks must be a positive integer")
        self.lock = Lock()
        self.tasks = {}
        self.publishing = set()
        self.pools = {}
        self.stack = ExitStack()
        self.notification_error = None

    def __enter__(self):
        try:
            for lane in self.run.lane_keys:
                pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
                # Allocate every observer before any Serving task can be submitted.
                pool.submit(lambda: None).result()
                self.pools[lane] = pool
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *error):
        self.stack.close()
        if error[0] is None and self.notification_error is not None:
            raise self.notification_error

    def emit(self, record):
        try:
            self.publish(record)
        except Exception as error:
            with self.lock:
                if self.notification_error is None:
                    self.notification_error = error

    def submit(self, value):
        command = parse_command(value)
        task = _Task(command, 0)
        with self.lock:
            if task.key in self.tasks or task.key in self.publishing:
                raise ValueError("a task identity is already active on this connection")
            full = len(self.tasks) >= self.limit
        if full:
            self.emit(task.reply("failed", error="in-flight task capacity exceeded", uncertain=False))
            return
        try:
            plans = self.run.prepare_command(command)
            if not plans or any(plan.lane not in self.pools for plan in plans):
                raise ValueError("command has no valid execution target")
            observations = [_Observation(plan, task) for plan in plans]
        except Exception as error:
            self.emit(task.reply("failed", error=str(error), uncertain=False))
            return
        task.remaining = len(observations)
        with self.lock:
            self.tasks[task.key] = task
        submission_error = None
        observer_error = None
        try:
            for record in observations:
                with self.lock:
                    self.run.pending.append(record)
                record.state = "pending"
                record.attempted = True
                record.completion = record.plan.submit()
        except BaseException as error:
            submission_error = error
            task.error = str(error) or type(error).__name__
        else:
            self.emit(task.reply("accepted"))
        finally:
            for record in observations:
                if not record.attempted:
                    record.state = "unsent"
                    self.observe(record)
                    continue
                try:
                    self.pools[record.plan.lane].submit(self.observe, record)
                except BaseException as error:
                    # Admission can precede a lost Future; the observation has one shared claim.
                    self.observe(record)
                    observer_error = observer_error or error
        if submission_error is not None and not isinstance(submission_error, Exception):
            raise submission_error
        if observer_error is not None:
            raise observer_error
        if self.notification_error is not None:
            raise self.notification_error

    def observe(self, record):
        if record.claim.acquire(blocking=False):
            try:
                if record.state == "unsent":
                    result = {"error": "submission was not attempted", "uncertain": False}
                else:
                    try:
                        if record.plan.rank is None:
                            # A compute callback's file precedes the outer L3 run's teardown.
                            _wait(record.completion)
                            result = _read_terminal_result(record.plan.result)
                        else:
                            result = _terminal_write_result(record.completion, record.plan.result)
                    except BaseException as error:
                        result = {"error": str(error) or type(error).__name__, "uncertain": True}
                self.finish(record, result)
            finally:
                record.finished.set_result(None)
        return record.finished.result()

    def finish(self, record, result):
        unsent = record.state == "unsent"
        record.state = (
            "uncertain" if result["uncertain"] else "rejected" if result["error"] is not None else "completed"
        )
        if not result["uncertain"]:
            with self.lock:
                if record in self.run.pending:
                    self.run.pending.remove(record)
            with suppress(OSError):
                record.plan.result.unlink(missing_ok=True)
        task = record.task
        with task.lock:
            if record.plan.rank is not None:
                status = (
                    "rank-not-submitted"
                    if unsent
                    else "rank-uncertain"
                    if result["uncertain"]
                    else ("rank-failed" if result["error"] is not None else "rank-complete")
                )
                self.emit(task.reply(status, rank=record.plan.rank, **result))
            task.remaining -= 1
            task.uncertain |= result["uncertain"]
            if task.error is None:
                task.error = result["error"]
            if task.remaining == 0:
                if not task.uncertain:
                    with self.lock:
                        # Free capacity for other commands before sending the receipt.
                        self.publishing.add(task.key)
                        self.tasks.pop(task.key, None)
                self.emit(
                    task.reply(
                        "failed" if task.error is not None or task.uncertain else "completed",
                        error=task.error,
                        uncertain=task.uncertain,
                    )
                )
                with self.lock:
                    self.publishing.discard(task.key)
