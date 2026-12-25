# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Terminal cleanup waits for SHUTDOWN while a provider store still holds records.

The serve loop is nested inside the chip child. These tests execute that
function against a scripted mailbox. Each step is an observed load, store, or
call. Nothing here infers order from a delay.
"""

from __future__ import annotations

import ast
import copy
import inspect
import struct
from types import SimpleNamespace
from typing import Any, Callable

from simpler import worker as worker_module
from simpler.host_ddr_l3 import ChildHostMappings

_STATE_ADDR = 11
_SHUTDOWN_ADDR = 22
_PARENT_PID = 50
_LOOP_LIMIT = 3

_CLEANUP_NAMES = (
    "ChildHostMappings",
    "CTRL_GLOBAL_DOMAIN_RELEASE",
    "CTRL_GLOBAL_DOMAIN_UNMAP",
    "_CONTROL_DONE",
    "_CONTROL_REQUEST",
    "_CTRL_CCU_DOMAIN",
    "_CTRL_DELEGATED_REGION",
    "_CTRL_DFX_FLUSH",
    "_CTRL_FREE",
    "_CTRL_HOST_DDR",
    "_CTRL_IMPORT_RELEASE",
    "_CTRL_RELEASE_DOMAIN",
    "_CTRL_UNREGISTER",
    "_OFF_CALLABLE",
    "_SHUTDOWN",
    "_SHUTDOWN_REQUESTED",
    "_STARTUP_POLL_INTERVAL_S",
)


class _Store:
    def __init__(self, held: bool) -> None:
        self.held = held
        self.reads = 0

    @property
    def holds_resources(self) -> bool:
        self.reads += 1
        return self.held


class _Mailbox:
    """Scripted control frame. Publishing SHUTDOWN is a mailbox write, not a wait."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.ppid = _PARENT_PID
        self.state_word = worker_module._IDLE
        self.shutdown_word = 0
        self.sleeps = 0
        self.buf = bytearray(64)
        struct.pack_into("Q", self.buf, worker_module._OFF_CALLABLE, worker_module._CTRL_DELEGATED_REGION)

    def getppid(self) -> int:
        self.events.append(("ppid", self.ppid))
        return self.ppid

    def load(self, addr: int) -> int:
        if addr == _STATE_ADDR:
            self.events.append(("state", self.state_word))
            return self.state_word
        if addr == _SHUTDOWN_ADDR:
            self.events.append(("shutdown_word", self.shutdown_word))
            return self.shutdown_word
        raise AssertionError(f"unexpected mailbox address {addr}")

    def store(self, addr: int, value: int) -> None:
        self.events.append(("store", addr, value))
        # The parent broadcasts SHUTDOWN only after it has observed CONTROL_DONE.
        if addr == _STATE_ADDR and value == worker_module._CONTROL_DONE:
            self.state_word = worker_module._SHUTDOWN

    def sleep(self, _interval: float) -> None:
        self.sleeps += 1
        self.events.append(("sleep", self.sleeps))
        if self.sleeps > _LOOP_LIMIT:
            raise AssertionError("terminal cleanup loop did not stop")
        if self.state_word != worker_module._SHUTDOWN and self.shutdown_word != worker_module._SHUTDOWN_REQUESTED:
            self.state_word = worker_module._SHUTDOWN

    def handle_control(self, sub_cmd: int, *, terminal: bool = False) -> tuple[int, str]:
        self.events.append(("handle", int(sub_cmd), bool(terminal)))
        return 0, ""

    def write_error(self, _buf: bytearray, code: int, msg: str) -> None:
        self.events.append(("write_error", int(code), msg))

    def reject(self) -> None:
        self.events.append(("reject",))


def _child_mappings() -> ChildHostMappings:
    chip = SimpleNamespace(
        _validate_execution_context=lambda: None,
        _quiesce_host_uses=lambda: True,
        finalize=lambda: None,
    )
    return ChildHostMappings(
        chip,
        SimpleNamespace(),
        owner_instance_id=b"\x01" * 16,
        rank=0,
        rank_count=1,
        alive=lambda: True,
    )


def _load_cleanup() -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(worker_module._run_chip_main_loop))
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "serve_terminal_host_cleanup"
    )


_CLEANUP_DEF = _load_cleanup()


def _run_cleanup(mailbox: _Mailbox, *, mappings: object, held: bool) -> _Store:
    store = _Store(held)
    namespace: dict[str, Any] = {name: getattr(worker_module, name) for name in _CLEANUP_NAMES}
    namespace.update(
        os=SimpleNamespace(getppid=mailbox.getppid),
        struct=struct,
        import_registry=SimpleNamespace(host_mappings=mappings),
        provider_region_store=store,
        global_domain_store=SimpleNamespace(domains={}),
        ccu_terminal_requested=False,
        parent_pid=_PARENT_PID,
        state_addr=_STATE_ADDR,
        shutdown_addr=_SHUTDOWN_ADDR,
        buf=mailbox.buf,
        shutdown_message="chip_process dev=0: task loop shut down",
        handle_control=mailbox.handle_control,
        reject_terminal_frames=mailbox.reject,
        _mailbox_load_i32=mailbox.load,
        _mailbox_store_i32=mailbox.store,
        _write_error=mailbox.write_error,
        _sleep=mailbox.sleep,
    )
    module = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(_CLEANUP_DEF)], type_ignores=[]))
    exec(compile(module, "serve_terminal_host_cleanup", "exec"), namespace)  # noqa: S102
    cleanup: Callable[[], None] = namespace["serve_terminal_host_cleanup"]
    cleanup()
    mailbox.events.append(("returned",))
    return store


def test_child_host_mappings_waits_for_shutdown_when_the_store_is_empty() -> None:
    mailbox = _Mailbox()
    store = _run_cleanup(mailbox, mappings=_child_mappings(), held=False)

    assert store.held is False
    assert mailbox.events == [
        ("ppid", _PARENT_PID),
        ("state", worker_module._IDLE),
        ("shutdown_word", 0),
        ("reject",),
        ("sleep", 1),
        ("ppid", _PARENT_PID),
        ("state", worker_module._SHUTDOWN),
        ("returned",),
    ]
    assert ("handle", worker_module._CTRL_DELEGATED_REGION, True) not in mailbox.events
    assert mailbox.shutdown_word == 0


def test_held_store_without_child_mappings_serves_delegated_release_until_shutdown() -> None:
    mailbox = _Mailbox()
    mailbox.state_word = worker_module._CONTROL_REQUEST
    store = _run_cleanup(mailbox, mappings=SimpleNamespace(), held=True)

    assert store.reads == 1
    assert store.held is True
    assert mailbox.events == [
        ("ppid", _PARENT_PID),
        ("state", worker_module._CONTROL_REQUEST),
        ("shutdown_word", 0),
        ("handle", worker_module._CTRL_DELEGATED_REGION, True),
        ("write_error", 0, ""),
        ("store", _STATE_ADDR, worker_module._CONTROL_DONE),
        ("reject",),
        ("sleep", 1),
        ("ppid", _PARENT_PID),
        ("state", worker_module._SHUTDOWN),
        ("returned",),
    ]
    done_at = mailbox.events.index(("store", _STATE_ADDR, worker_module._CONTROL_DONE))
    shutdown_at = mailbox.events.index(("state", worker_module._SHUTDOWN))
    assert done_at < shutdown_at
    assert mailbox.events[-1] == ("returned",)


def test_empty_store_without_child_mappings_returns_before_the_wait_loop() -> None:
    mailbox = _Mailbox()
    mailbox.state_word = worker_module._CONTROL_REQUEST
    store = _run_cleanup(mailbox, mappings=SimpleNamespace(), held=False)

    assert store.reads == 1
    assert store.held is False
    assert mailbox.sleeps == 0
    assert mailbox.events == [("returned",)]


def test_parent_exit_returns_without_observing_shutdown() -> None:
    mailbox = _Mailbox()
    mailbox.ppid = _PARENT_PID + 1
    mailbox.state_word = worker_module._CONTROL_REQUEST
    store = _run_cleanup(mailbox, mappings=SimpleNamespace(), held=True)

    assert store.reads == 1
    assert store.held is True
    assert mailbox.shutdown_word == 0
    assert mailbox.sleeps == 0
    assert mailbox.events == [
        ("ppid", _PARENT_PID + 1),
        ("returned",),
    ]
    assert ("state", worker_module._SHUTDOWN) not in mailbox.events
    assert ("store", _STATE_ADDR, worker_module._CONTROL_DONE) not in mailbox.events
