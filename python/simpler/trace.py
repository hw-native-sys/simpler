# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Put a caller's own spans on the host timeline.

Synchronous scopes keep their thread stack. Logical tracks accept independent
lifetimes whose endpoints may be on different threads in this process.

    requests = trace.track("requests")
    requests.begin("read", 17)
    with trace.span("publish", flow_out="request17"):
        ...
    trace.instant("received", flow_in="request17")
    requests.end(17)

Three properties hold by construction rather than by documentation, which is why
this surface exists at all next to the seven-argument `_emit_host_span`:

- **One clock.** A caller never handles a timestamp; the wrapper reads
  `_monotonic_now_ns`, the same clock every host record is stamped with.
- **One namespace.** Every name emitted here is prefixed `ext.<producer>.`, so a
  caller cannot land a span in one of ours whatever it passes.
- **One gate.** `enabled()` is the runtime host-span query the C++ emit sites
  read, not a second notion of "on".

This is not a side channel for callers. `[STRACE]` is the host's one timeline
format, and a caller's interval is a span for the same reason a runtime's own
bind segment is; what the reserved namespace separates is *whose* span it is, not
which format it uses.

See [docs/dfx/host-trace.md](../../docs/dfx/host-trace.md) for the record grammar
and what the `ext.` namespace guarantees in each view.
"""

import functools
import inspect
import re
from typing import Any, Callable, Optional
from urllib.parse import quote

from _task_interface import (  # pyright: ignore[reportMissingImports]
    _emit_host_span,
    _host_spans_active,
    _monotonic_now_ns,
)

__all__ = ["Producer", "Track", "enabled", "instant", "producer", "span", "track"]

# The leading word reserved for producers outside simpler: `ext.<producer>.<span>`.
# `simpler_setup.tools.strace_timing.span_family` reads it.
_RESERVED_WORD = "ext"

# A producer segment is one dot-free word, because attribution splits the name on
# dots and reads the second segment. Everything else is percent-encoded by the
# record writer rather than rejected, so this is the only spelling constraint.
_PRODUCER_PATTERN = re.compile(r"\A[A-Za-z0-9_-]+\Z")

# The producer a caller that names none writes under. Deliberately a constant
# rather than a name derived from the running program: every derivation is a
# heuristic with its own special cases, and one call to `producer()` names an
# application better than any of them.
_UNNAMED_APPLICATION = "app"


def _emit(name: str, start_ns: int, duration_ns: int, attributes: dict) -> None:
    """Write one span record.

    `inv` is the STRACE invocation ID, `hid` the callable digest, and `depth`
    the scheduler's nesting level. External spans leave all three at zero.
    """
    # The log escapes the assembled payload. Protect field boundaries inside each
    # value first so a note containing " ht=..." cannot redirect the record.
    payload = " ".join(f"{key}={quote(str(value), safe=':')}" for key, value in attributes.items())
    _emit_host_span(name, 0, 0, 0, start_ns, duration_ns, payload)


_WIRE_KEYS = frozenset("ht hi hp hs hk hn hz hf ho hb he".split())


def _token(value: str | int) -> str:
    if not isinstance(value, (str, int)) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", str(value)):
        raise ValueError("expected a nonempty trace token containing only letters, digits, dot, dash or underscore")
    return str(value)


def _fields(attributes: dict) -> dict:
    if any(not key or re.search(r"[\s=\x00]", key) for key in attributes):
        raise ValueError("invalid trace attribute name")
    if _WIRE_KEYS.intersection(attributes):
        raise ValueError("reserved Host Trace attribute")
    links = {}
    for argument, field in (("flow_in", "hf"), ("flow_out", "ho")):
        if argument in attributes:
            links[field] = _token(attributes.pop(argument))
    return {**links, **attributes}


class Span:
    """One named region of a caller's code, times itself, emits on exit.

    Both uses re-read the gate at the moment they run, never at the moment the
    span was created: a `with` block on `__enter__`, a decorated call on every
    call. A module decorated while the threshold was still at its default
    therefore starts producing spans as soon as a worker seeds a lower one.

    A decorated `async def` gets a coroutine wrapper, so its span covers the
    body's execution rather than the coroutine's creation.

    One instance times one scope, since it holds the one start timestamp:
    entering the same instance twice before its first exit mispairs the two.
    `span()` returns a fresh instance per call, and the decorator times each call
    without touching the instance, so only a stored-and-shared instance can reach
    that.
    """

    __slots__ = ("_attributes", "_name", "_start_ns")

    def __init__(self, name: str, attributes: dict) -> None:
        self._name = name
        self._attributes = attributes
        self._start_ns: Optional[int] = None

    def __enter__(self) -> "Span":
        self._start_ns = _monotonic_now_ns() if _host_spans_active() else None
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        start_ns = self._start_ns
        self._start_ns = None
        if start_ns is not None:
            _emit(self._name, start_ns, _monotonic_now_ns() - start_ns, self._attributes)
        return False

    def __call__(self, function: Callable[..., Any]) -> Callable[..., Any]:
        name = self._name
        attributes = self._attributes

        if inspect.iscoroutinefunction(function):
            # A sync wrapper around a coroutine function would time the coroutine's
            # *creation* — a few hundred nanoseconds — and close the span before the
            # body ran at all. The choice is made here, at decoration, so the call
            # path carries no extra test.
            @functools.wraps(function)
            async def async_wrapper(*args, **kwargs):
                if not _host_spans_active():
                    return await function(*args, **kwargs)
                start_ns = _monotonic_now_ns()
                try:
                    return await function(*args, **kwargs)
                finally:
                    _emit(name, start_ns, _monotonic_now_ns() - start_ns, {"ht": "Coroutines", **attributes})

            return async_wrapper

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if not _host_spans_active():
                return function(*args, **kwargs)
            start_ns = _monotonic_now_ns()
            try:
                return function(*args, **kwargs)
            finally:
                _emit(name, start_ns, _monotonic_now_ns() - start_ns, attributes)

        return wrapper

    def __repr__(self) -> str:
        return f"Span({self._name!r})"


class Track:
    """Process-local track. Reuse the same token on both sides of a handoff."""

    __slots__ = ("_prefix", "_track", "_serial")

    def __init__(self, producer: str, name: str, *, serial: bool = False):
        self._prefix = f"ext.{_token(producer)}."
        self._track = f"{self._prefix}{_token(name)}"
        self._serial = int(serial)

    def span(
        self, name: str, *, span_id: str | int | None = None, parent: str | int | None = None, **attrs: Any
    ) -> Span:
        """Time a logical interval. Nest only under the named parent on this track."""
        if not name:
            raise ValueError("span name must be non-empty")
        fields = {"ht": self._track, "hs": self._serial}
        if span_id is not None:
            fields["hi"] = _token(span_id)
        if parent is not None:
            fields["hp"] = _token(parent)
        return Span(self._prefix + name, {**fields, **_fields(attrs)})

    def begin(self, name: str, token: str | int) -> None:
        """Open one lifetime, identified uniquely within this process and track."""
        if not name:
            raise ValueError("span name must be non-empty")
        anchor = f"{self._track}:{_token(token)}"
        if _host_spans_active():
            _emit(self._prefix + name, _monotonic_now_ns(), 0, {"hk": "m", "hb": anchor, "hs": self._serial})

    def end(self, token: str | int) -> None:
        """Close the lifetime on the calling thread without retaining a registry."""
        anchor = f"{self._track}:{_token(token)}"
        if _host_spans_active():
            _emit(self._prefix + "end", _monotonic_now_ns(), 0, {"hk": "m", "he": anchor})


class Producer:
    """One named external producer, owning the `ext.<name>.` segment of the namespace."""

    __slots__ = ("_prefix", "name")

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not _PRODUCER_PATTERN.match(name):
            raise ValueError(
                f"producer name must be one word of letters, digits, '_' or '-' — got {name!r}. "
                "Attribution splits ext.<producer>.<span> on dots, so a dotted name names no producer."
            )
        self.name = name
        self._prefix = f"{_RESERVED_WORD}.{name}."

    def span(self, name: str, **attributes: Any) -> Span:
        """A span named `ext.<producer>.<name>`, for use as a context manager or a decorator.

        The name is refused when empty whether or not the gate is open, so an
        unnamed span — `ext.<producer>.`, which attributes to nobody — fails the
        same way in a run with spans off as in one with them on.
        """
        if not name:
            raise ValueError("span name must be non-empty: ext.<producer>. names a producer but no span")
        return Span(self._prefix + name, _fields(attributes))

    def instant(self, name: str, **attributes: Any) -> None:
        """Mark an observation on the current thread, optionally carrying a flow endpoint."""
        if not name:
            raise ValueError("instant name must be non-empty")
        if _host_spans_active():
            _emit(self._prefix + name, _monotonic_now_ns(), 0, {"hk": "i", **_fields(attributes)})

    def track(self, name: str, *, serial: bool = False) -> Track:
        """Declare a logical resource or asynchronous request track."""
        return Track(self.name, name, serial=serial)

    def enabled(self) -> bool:
        """Whether this process is emitting host spans right now.

        Worth asking before building attributes that cost more than the span. Every
        producer asks the same gate: this is the runtime query the C++ emit sites
        read, and it is false in a build with host spans compiled out, so there is
        one answer rather than two.
        """
        return _host_spans_active()

    def __repr__(self) -> str:
        return f"Producer({self.name!r})"


def producer(name: str) -> Producer:
    """A producer that names itself, for a library instrumenting its own code.

    A library takes one of these rather than the module-level `span`, whose
    producer is the unnamed default shared by whatever else in the process did not
    name itself either.
    """
    return Producer(name)


# The module-level surface is one producer's own methods, the shape `random`
# exposes a hidden `Random` instance's: one call layer rather than a wrapper per
# function, and no second implementation to drift from this one.
_APPLICATION = Producer(_UNNAMED_APPLICATION)

track = _APPLICATION.track
instant = _APPLICATION.instant
span = _APPLICATION.span
enabled = _APPLICATION.enabled
