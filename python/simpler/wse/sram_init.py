# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exclusive preparation and replay of local WSE SRAM operands."""

from __future__ import annotations

import threading
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Literal
from weakref import ReferenceType, WeakKeyDictionary, ref

from ..callable_identity import CallableHandle
from ..device_memory import FixedDeviceMemory
from ..task_interface import RunPreparationRefused, TaskArgs
from ..worker import RunReclamationUnconfirmed
from ._view import SramOperand, resolve, revalidate, validate_writes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ..buffer import FixedMemoryAddress
    from ..task_interface import CallConfig, Tensor
    from ..worker import RunHandle, Worker
    from ._view import OperandRole


_lock = threading.Lock()
_owners: WeakKeyDictionary[Worker, ReferenceType[SramBinding] | None] = WeakKeyDictionary()


def _owner(worker: Worker) -> SramBinding | None:
    if worker not in _owners:
        return None
    owner = _owners[worker]
    binding = owner() if owner is not None else None
    if owner is None or binding is None:
        raise RuntimeError("WSE Run cleanup is unconfirmed, Worker teardown required")
    return binding


def _require_confirmed_owner(worker: Worker, *, writes=()) -> None:
    """An independent upload cannot replace a prepared or replayable SRAM operand."""
    with _lock:
        batch = _owner(worker)
        if batch is None or not writes:
            return
        for view, role in batch._roles.items():
            if role is not None and any(start < view.base + view.span and view.base < end for start, end in writes):
                raise ValueError("upload overlaps a retained SRAM operand")


class SramBinding:
    """Plan under exclusive ownership. Successful context exit finishes H2D."""

    def __init__(self, worker: Worker):
        self._worker = worker
        self._state = "new"
        self._resources = ExitStack()
        self._roles: dict[SramOperand, OperandRole | None] = {}
        self._init_writes: dict[SramOperand, bytes | None] = {}
        self._indirect_inputs: set[SramOperand] = set()
        self._run: RunHandle | None = None
        self._reclaimed = False

    @property
    def worker(self) -> Worker:
        return self._worker

    def _require_idle(self) -> None:
        if self._state == "running" and self._reclaimed and self._run is not None and self._run.finalized:
            return
        raise RuntimeError("WSE Worker is busy or Run cleanup is unconfirmed")

    def __enter__(self) -> SramBinding:
        worker = self.worker
        config = worker._config
        if worker.level != 2 or config.get("platform") != "wsesim" or config.get("runtime") != "host_build_graph":
            raise ValueError("SRAM preparation requires a local L2 wsesim host_build_graph Worker")
        with _lock:
            if self._state != "new":
                raise RuntimeError("cannot re-enter an SRAM binding")
            previous = _owner(worker)
            if previous is not None:
                previous._require_idle()
                previous._state = "closed"
            self._state = "acquiring"
            _owners[worker] = ref(self)
        try:
            if previous is not None:
                previous._resources.close()
            memory = worker.device_memory()
            if not isinstance(memory, FixedDeviceMemory):
                raise ValueError("SRAM preparation requires local fixed memory")
            self._planner = threading.get_ident()
            self._state = "planning"
            return self
        except BaseException:
            self._release()
            raise

    def _planning(self, view: SramOperand | None = None) -> None:
        if self._state != "planning" or self._planner != threading.get_ident():
            raise RuntimeError("SRAM registration requires the active preparation context")
        with _lock:
            if _owner(self.worker) is not self:
                raise RuntimeError("inactive SRAM binding")
        if view is not None and view not in self._roles:
            raise ValueError("SRAM view belongs to a different binding")

    def callback(self, fn: Callable, *args) -> None:
        """Release an owned resource on failure, close or replacement."""
        self._planning()
        self._resources.callback(fn, *args)

    def view(self, tensor: Tensor, *, child: int, core: int, address: FixedMemoryAddress) -> SramOperand:
        """Resolve a writable view without reserving its contents for a role."""
        self._planning()
        if address is None:
            raise ValueError("a neutral SRAM view requires the original writable address")
        view = resolve(self.worker, tensor, child, core, address)
        with _lock:
            self._roles[view] = None
        return view

    def input(
        self,
        tensor: Tensor | SramOperand,
        *,
        child: int | None = None,
        core: int | None = None,
        address: FixedMemoryAddress | None = None,
        data: bytes | Literal[0] | None = None,
    ) -> SramOperand:
        """Protect existing input bytes or initialize a writable input."""
        return self._register("input", tensor, child, core, address, data)

    def output(
        self,
        tensor: Tensor | SramOperand,
        *,
        child: int | None = None,
        core: int | None = None,
        address: FixedMemoryAddress | None = None,
        data: bytes | Literal[0] | None = None,
    ) -> SramOperand:
        """Declare a writable result, optionally with initial contents."""
        return self._register("output", tensor, child, core, address, data)

    def workspace(
        self,
        tensor: Tensor | SramOperand,
        *,
        child: int | None = None,
        core: int | None = None,
        address: FixedMemoryAddress | None = None,
        data: bytes | Literal[0] | None = None,
    ) -> SramOperand:
        """Declare temporary storage, optionally with initial contents."""
        return self._register("workspace", tensor, child, core, address, data)

    def _register(
        self,
        role: OperandRole,
        tensor: Tensor | SramOperand,
        child: int | None,
        core: int | None,
        address: FixedMemoryAddress | None,
        data: bytes | Literal[0] | None,
    ) -> SramOperand:
        if isinstance(tensor, SramOperand):
            view = tensor
            self._planning(view)
            if child is not None or core is not None or address is not None:
                raise ValueError("an SRAM operand already specifies its placement")
            if self._roles[view] is not None:
                raise ValueError("SRAM operand already has a role")
        else:
            self._planning()
            if child is None or core is None:
                raise ValueError("SRAM tensor requires child and core")
            if address is None and (role != "input" or data is not None):
                raise ValueError("only an existing input can omit the writable address")
            view = resolve(self.worker, tensor, child, core, address)

        if data is not None:
            if not view.contiguous:
                raise ValueError("SRAM initialization requires a contiguous target")
            if not ((type(data) is int and data == 0) or (isinstance(data, bytes) and len(data) == view.nbytes)):
                raise ValueError("expected integer 0 or packed bytes matching the SRAM view length")
        # Independent uploads inspect roles under the same lock order.
        # A batch may initialize its own already reserved destinations.
        with self.worker._fixed_memory_lock, _lock:
            for owner, ranges in self.worker._fixed_write_leases.items():
                if owner is self or getattr(owner, "batch", None) is self:
                    continue
                if any(start < view.base + view.span and view.base < end for start, end in ranges):
                    raise ValueError("SRAM operand overlaps a pending write")
            if data is not None:
                self._init_writes[view] = data if isinstance(data, bytes) else None
            self._roles[view] = role
        return view

    def indirect_input(self, view: SramOperand) -> None:
        """Pin an indirectly read operand for each Run without assigning a role."""
        self._planning(view)
        self._indirect_inputs.add(view)

    def _validate(self) -> None:
        for view in self._roles:
            revalidate(self.worker, view)

    def _initialize(self) -> None:
        self._validate()
        if not self._roles:
            return
        # A live allocation alone does not exclude a late bind through its root.
        with self.worker._fixed_memory_lock:
            validate_writes(self.worker, self._roles, self._init_writes)
            if not self._init_writes:
                return
            # The binding itself may already own outputs until close.
            copy_inputs = self._copy_inputs
            self.worker._fixed_write_leases[copy_inputs] = tuple(
                (view.base, view.base + view.nbytes) for view in self._init_writes
            )
        try:
            copy_inputs()
        finally:
            with self.worker._fixed_memory_lock:
                self.worker._fixed_write_leases.pop(copy_inputs, None)

    def _copy_inputs(self) -> None:
        # Each synchronous copy finishes reading the staging buffer before its next use.
        host = self.worker.create_buffer(max(view.nbytes for view in self._init_writes))
        try:
            for view, data in self._init_writes.items():
                assert view.address is not None
                size = view.nbytes
                host.host_view()[:size] = bytes(size) if data is None else data
                self.worker.copy_to(view.address, host, nbytes=size)
        finally:
            self.worker.release_buffer(host)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._planning()
        self._state = "preparing"
        if exc_type is not None:
            self._release()
            return
        try:
            self._initialize()
        except BaseException:
            self._release()
            raise
        self._init_writes.clear()
        self._state = "ready"

    def _quarantine(self) -> None:
        # Quarantine must outlive this binding, even when submit returned no handle.
        with _lock:
            _owners[self.worker] = None
            self._state = "quarantined"

    def launch(
        self,
        root: Callable | CallableHandle,
        args: TaskArgs | None = None,
        config: CallConfig | None = None,
        *,
        before_submit: Callable[[], None] | None = None,
    ) -> RunHandle:
        """Submit one L2 Chip asynchronously."""
        with _lock:
            if _owner(self.worker) is not self:
                raise RuntimeError("inactive SRAM binding")
            if self._state != "ready":
                self._require_idle()
            self._state = "launching"

        def on_reserved(identities, window_ranges):
            for view in self._indirect_inputs:
                origin = view.window.identity
                if view.tensor.buffer.identity not in identities and origin not in identities:
                    raise ValueError(f"missing retained SRAM allocation or root window for Core {view.core}")
                # Suballocations and borrowed inputs already reserve their full extent.
                if view.address is not None and view.tensor.buffer.identity == origin:
                    end = view.offset
                    for start, stop in sorted(window_ranges.get(origin, ())):
                        if start > end:
                            break
                        end = max(end, stop)
                    if end < view.offset + view.span:
                        raise ValueError(f"missing retained SRAM range for Core {view.core}")
            if before_submit is not None:
                before_submit()
            self._state = "submitting"

        previous = self._run
        try:
            # After _require_idle observes finalized, the cached outcome is immutable.
            if previous is not None and previous._error is not None:
                raise RuntimeError("previous WSE Run failed; prepare a new SRAM binding") from previous._error
            self._validate()
            self._reclaimed = False
            with self.worker._submission_lease():
                self._run = self.worker._submit_locked(root, args, config, before_l2_launch=on_reserved)
            assert self._run is not None
            self._state = "running"
            return self._run
        except BaseException as error:
            if self._run is not previous or (
                self._state == "submitting" and not isinstance(error, RunPreparationRefused)
            ):
                self._quarantine()
            elif self._state != "quarantined":
                # Callers need the submit outcome even if a release callback also fails.
                try:
                    self._release()
                except BaseException as cleanup:
                    raise error from cleanup
            raise

    def wait(self, run: RunHandle, timeout: float | None = None) -> None:
        """Wait for this binding's current Run and confirm its SRAM can be reused."""
        with _lock:
            if run is None or run is not self._run:
                raise ValueError("expected the current SRAM RunHandle")
        self._wait_and_confirm(run, timeout)

    def _wait_and_confirm(self, run: RunHandle, timeout: float | None) -> None:
        """Wait on the selected Run. Only its current owner can publish reclamation."""
        try:
            run.wait(timeout=timeout)
        except BaseException as error:
            unconfirmed = isinstance(error, RunReclamationUnconfirmed)
            if unconfirmed or run.finalized:
                with _lock:
                    if self._state == "running" and self._run is run and not self._reclaimed:
                        # An L2 fence can publish a terminal error while the
                        # Worker still owns the device's backing references.
                        if (
                            not unconfirmed
                            and run._cleanup_published
                            and not run._finalization_abandoned
                            and not self.worker._source_context_failed
                        ):
                            self._reclaimed = True
                        else:
                            _owners[self.worker] = None
                            self._state = "quarantined"
            raise
        with _lock:
            if self._state == "running" and self._run is run:
                self._reclaimed = True

    def _release(self) -> None:
        try:
            self._init_writes.clear()
            self._resources.close()
        finally:
            with _lock:
                self._state = "closed"
                del _owners[self.worker]

    def close(self) -> None:
        """Retire an idle binding."""
        with _lock:
            if self._state == "closed":
                return
            if _owner(self.worker) is not self:
                raise RuntimeError("inactive SRAM binding")
            if self._state != "ready":
                self._require_idle()
            self._state = "closing"
        self._release()


@contextmanager
def exclusive(worker: Worker) -> Iterator[None]:
    """Serialize other native operations with preparation and Run cleanup."""
    with SramBinding(worker) as binding:
        yield
    binding.close()


def _wait_for_sram_run(run: RunHandle) -> None:
    """Confirm the owning batch's fence when the Run is its current invocation."""
    with _lock:
        owner = _owners.get(run._worker)
        binding = owner() if owner is not None else None
        if binding is not None and binding._run is not run:
            binding = None
    if binding is not None:
        binding._wait_and_confirm(run, None)
    else:
        run.wait()
