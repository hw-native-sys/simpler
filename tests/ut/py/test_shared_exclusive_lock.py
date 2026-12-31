#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for `_SharedExclusiveLock`, the serializer behind run admission.

Control commands that belong to no run hold it shared — they must exclude
admission, not each other — while a submit holds it alone. These are pure
threading tests: no worker, no device.
"""

from __future__ import annotations

import threading

import pytest
from simpler.worker import _SharedExclusiveLock

# Long enough that a genuinely blocked acquire is not mistaken for a slow one,
# short enough that a broken lock fails the suite in seconds rather than hanging.
BLOCKED_S = 0.3
ACQUIRED_S = 5.0


def _run(target) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def test_shared_holders_overlap() -> None:
    """Every shared holder is admitted at once — the point of the split."""
    lock = _SharedExclusiveLock()
    holders = 8
    inside = threading.Barrier(holders + 1)
    release = threading.Event()

    def hold() -> None:
        with lock.shared():
            inside.wait(timeout=ACQUIRED_S)
            release.wait(timeout=ACQUIRED_S)

    threads = [_run(hold) for _ in range(holders)]
    # Barrier trips only if all `holders` are inside their `with` simultaneously.
    inside.wait(timeout=ACQUIRED_S)
    release.set()
    for thread in threads:
        thread.join(timeout=ACQUIRED_S)
        assert not thread.is_alive()


def test_exclusive_excludes_shared() -> None:
    lock = _SharedExclusiveLock()
    held = threading.Event()
    entered_shared = threading.Event()
    release = threading.Event()

    def hold_exclusive() -> None:
        with lock.exclusive():
            held.set()
            release.wait(timeout=ACQUIRED_S)

    def take_shared() -> None:
        with lock.shared():
            entered_shared.set()

    writer = _run(hold_exclusive)
    assert held.wait(timeout=ACQUIRED_S)
    reader = _run(take_shared)
    assert not entered_shared.wait(timeout=BLOCKED_S), "shared entered while exclusive was held"

    release.set()
    assert entered_shared.wait(timeout=ACQUIRED_S), "shared never entered after exclusive released"
    for thread in (writer, reader):
        thread.join(timeout=ACQUIRED_S)
        assert not thread.is_alive()


def test_shared_excludes_exclusive() -> None:
    lock = _SharedExclusiveLock()
    held = threading.Event()
    entered_exclusive = threading.Event()
    release = threading.Event()

    def hold_shared() -> None:
        with lock.shared():
            held.set()
            release.wait(timeout=ACQUIRED_S)

    def take_exclusive() -> None:
        with lock.exclusive():
            entered_exclusive.set()

    reader = _run(hold_shared)
    assert held.wait(timeout=ACQUIRED_S)
    writer = _run(take_exclusive)
    assert not entered_exclusive.wait(timeout=BLOCKED_S), "exclusive entered while shared was held"

    release.set()
    assert entered_exclusive.wait(timeout=ACQUIRED_S), "exclusive never entered after shared released"
    for thread in (reader, writer):
        thread.join(timeout=ACQUIRED_S)
        assert not thread.is_alive()


def test_waiting_exclusive_blocks_new_shared() -> None:
    """Writer-preferring: a stream of control commands cannot starve a submit."""
    lock = _SharedExclusiveLock()
    first_held = threading.Event()
    entered_exclusive = threading.Event()
    entered_late_shared = threading.Event()
    release_first = threading.Event()

    def hold_shared() -> None:
        with lock.shared():
            first_held.set()
            release_first.wait(timeout=ACQUIRED_S)

    def take_exclusive() -> None:
        with lock.exclusive():
            entered_exclusive.set()

    def take_late_shared() -> None:
        with lock.shared():
            entered_late_shared.set()

    reader = _run(hold_shared)
    assert first_held.wait(timeout=ACQUIRED_S)
    writer = _run(take_exclusive)
    # Give the writer time to register itself as waiting before the late reader.
    assert not entered_exclusive.wait(timeout=BLOCKED_S)
    late_reader = _run(take_late_shared)
    assert not entered_late_shared.wait(timeout=BLOCKED_S), "shared jumped the queue ahead of a waiting exclusive"

    release_first.set()
    assert entered_exclusive.wait(timeout=ACQUIRED_S)
    assert entered_late_shared.wait(timeout=ACQUIRED_S)
    for thread in (reader, writer, late_reader):
        thread.join(timeout=ACQUIRED_S)
        assert not thread.is_alive()


class _ObservedCondition:
    """Forwards a condition and records which threads have entered ``wait``.

    Same shape as the worker-test observer: ``__enter__`` / ``__exit__`` and
    ``wait`` delegate, and everything else is forwarded. One event per thread,
    so two waiters can be observed one after the other.
    """

    def __init__(self, condition: threading.Condition) -> None:
        self._condition = condition
        self._entered: dict[int, threading.Event] = {}
        self._entered_guard = threading.Lock()

    def __enter__(self):
        return self._condition.__enter__()

    def __exit__(self, *exc_info):
        return self._condition.__exit__(*exc_info)

    def wait(self, timeout=None):
        self._mark_entered(threading.get_ident())
        return self._condition.wait(timeout)

    def wait_entered(self, ident: int) -> threading.Event:
        with self._entered_guard:
            event = self._entered.get(ident)
            if event is None:
                event = threading.Event()
                self._entered[ident] = event
            return event

    def _mark_entered(self, ident: int) -> None:
        with self._entered_guard:
            event = self._entered.get(ident)
            if event is None:
                event = threading.Event()
                self._entered[ident] = event
        event.set()

    def __getattr__(self, name):
        return getattr(self._condition, name)


def _refusal(api: str, holder: str) -> str:
    return (
        f"{api}: this thread already holds this Worker's run-admission serializer for {holder}; "
        "this call needs it exclusively and waiting here would never return. "
        "Leave that scope first, or make this call from another thread."
    )


def test_exclusive_from_a_thread_holding_shared_is_refused() -> None:
    lock = _SharedExclusiveLock()
    with lock.shared("scope-label"):
        with pytest.raises(RuntimeError) as raised:
            with lock.exclusive("Op.name"):
                pass
    message = str(raised.value)
    assert message == _refusal("Op.name", "scope-label")
    assert "scope-label" in message
    assert "Op.name" in message
    assert "before submitting" not in message


def test_the_refusal_leaves_the_lock_usable_for_the_same_thread() -> None:
    lock = _SharedExclusiveLock()
    with lock.shared("scope-label"):
        with pytest.raises(RuntimeError):
            with lock.exclusive("Op.name"):
                pass
    with lock.exclusive("X"):
        pass


def test_a_refused_exclusive_leaks_no_waiting_writer() -> None:
    lock = _SharedExclusiveLock()
    entered = threading.Event()

    def take_shared() -> None:
        with lock.shared("other-thread"):
            entered.set()

    with lock.shared("holder"):
        with pytest.raises(RuntimeError):
            with lock.exclusive("Op.name"):
                pass
        assert lock._waiting_exclusive == 0  # noqa: SLF001
        other = _run(take_shared)
        assert entered.wait(timeout=ACQUIRED_S), "a new shared holder did not enter after a refused exclusive"
    other.join(timeout=ACQUIRED_S)
    assert not other.is_alive()


def test_nested_shared_reports_the_outermost_holder() -> None:
    lock = _SharedExclusiveLock()
    with lock.shared("outer"):
        with lock.shared("inner"):
            pass
        with pytest.raises(RuntimeError) as raised:
            with lock.exclusive("Op.name"):
                pass
    assert str(raised.value) == _refusal("Op.name", "outer")
    with lock.exclusive("Op.name"):
        pass


def test_writer_preference_is_unchanged() -> None:
    """A waiting exclusive holder is admitted ahead of a shared holder that arrives later."""
    lock = _SharedExclusiveLock()
    observed = _ObservedCondition(lock._cv)  # noqa: SLF001
    lock._cv = observed  # noqa: SLF001

    reader_held = threading.Event()
    release_reader = threading.Event()
    entered: list[str] = []

    def hold_shared() -> None:
        with lock.shared("reader"):
            reader_held.set()
            assert release_reader.wait(timeout=ACQUIRED_S)

    def take_exclusive() -> None:
        with lock.exclusive("writer"):
            entered.append("writer")

    def take_late_shared() -> None:
        with lock.shared("late-reader"):
            entered.append("late-reader")

    reader = _run(hold_shared)
    assert reader_held.wait(timeout=ACQUIRED_S)
    writer = _run(take_exclusive)
    assert writer.ident is not None
    assert observed.wait_entered(writer.ident).wait(timeout=ACQUIRED_S), "exclusive never reached the condition wait"

    late_reader = _run(take_late_shared)
    assert late_reader.ident is not None
    late_waited = observed.wait_entered(late_reader.ident).wait(timeout=ACQUIRED_S)
    assert late_waited, "late shared never reached the condition wait"

    release_reader.set()
    for thread in (reader, writer, late_reader):
        thread.join(timeout=ACQUIRED_S)
        assert not thread.is_alive()
    assert entered == ["writer", "late-reader"]


def test_the_lock_counters_return_to_zero() -> None:
    lock = _SharedExclusiveLock()
    with lock.shared("outer"):
        with lock.shared("inner"):
            with pytest.raises(RuntimeError):
                with lock.exclusive("Op.name"):
                    pass
    with lock.exclusive("Op.name"):
        pass
    assert lock._shared == 0  # noqa: SLF001
    assert lock._exclusive is False  # noqa: SLF001
    assert lock._waiting_exclusive == 0  # noqa: SLF001
    assert lock._shared_threads == {}  # noqa: SLF001
