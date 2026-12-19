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
from typing import TYPE_CHECKING
from weakref import ReferenceType, WeakKeyDictionary, ref

from ..device_memory import FixedDeviceMemory
from ..task_interface import TaskArgs, TensorArgType
from ..worker import RunReclamationUnconfirmed
from ._view import SramOperand, resolve, validate_writes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ..buffer import FixedMemoryAddress
    from ..task_interface import Tensor
    from ..worker import RunHandle, Worker


_lock = threading.Lock()
_owners: WeakKeyDictionary[Worker, ReferenceType[SramBinding] | None] = WeakKeyDictionary()


def _owner(worker: Worker) -> SramBinding | None:
    if worker not in _owners:
        return None
    owner = _owners[worker]
    if owner is None:
        raise RuntimeError("WSE Run cleanup is unconfirmed, Worker teardown required")
    return owner()


class SramBinding:
    """Plan under exclusive ownership. Successful context exit finishes H2D."""

    def __init__(self, worker: Worker):
        self._worker = worker
        self._state = "new"
        self._resources = ExitStack()
        self._views: set[SramOperand] = set()
        self._writes: dict[SramOperand, bytes | None] = {}
        self._protected: set[SramOperand] = set()
        self._outputs: set[SramOperand] = set()
        self._inputs: list[tuple[int, TaskArgs]] = []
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
        if (
            worker.level != 3
            or config.get("platform") != "wsesim"
            or config.get("runtime") != "host_build_graph"
            or not config.get("device_ids")
        ):
            raise ValueError("SRAM preparation requires a local L3 wsesim host_build_graph Worker")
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
            if not isinstance(worker.device_memory(worker_id=0), FixedDeviceMemory):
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
        if view is not None and view not in self._views:
            raise ValueError("SRAM view belongs to a different binding")

    def callback(self, fn: Callable, *args) -> None:
        """Release an owned resource on failure, close or replacement."""
        self._planning()
        self._resources.callback(fn, *args)

    def view(self, tensor: Tensor, *, child: int, core: int, address: FixedMemoryAddress | None = None) -> SramOperand:
        """Omitting the original writable address borrows and protects the Tensor."""
        self._planning()
        view = resolve(self.worker, tensor, child, core, address)
        self._views.add(view)
        if address is None:
            self._protected.add(view)
        return view

    def protect(self, view: SramOperand) -> None:
        """Exclude a live range from static initialization."""
        self._planning(view)
        self._protected.add(view)

    def runtime_write(self, view: SramOperand) -> None:
        """Exclude a runtime destination from static initialization."""
        self._planning(view)
        if view.address is None:
            raise ValueError("runtime write requires the original writable address")
        self._outputs.add(view)

    def retain(self, view: SramOperand) -> None:
        """Pin an indirect operand in each Run without adding graph arguments."""
        self._planning(view)
        args = TaskArgs()
        args.add_tensor(view.tensor, TensorArgType.INPUT)
        self._inputs.append((view.child, args))

    def _add_write(self, view: SramOperand, data: bytes | None) -> None:
        self._planning(view)
        if view.address is None or not view.contiguous:
            raise ValueError("SRAM initialization requires a writable contiguous target")
        if view in self._writes:
            raise ValueError("duplicate SRAM write")
        self._writes[view] = data

    def write(self, view: SramOperand, data: bytes) -> None:
        """Initialize a contiguous slice from an exact packed byte string."""
        if not isinstance(data, bytes) or len(data) != view.nbytes:
            raise ValueError("expected exactly one byte string matching the SRAM view length")
        self._add_write(view, data)

    def zero(self, view: SramOperand) -> None:
        """Initialize a contiguous slice to zero."""
        self._add_write(view, None)

    def _validate(self) -> None:
        for view in self._views:
            current = resolve(self.worker, view.tensor, view.child, view.core, view.address)
            if current.window.identity != view.window.identity or current.device != view.device:
                raise ValueError("SRAM window or physical Device changed")

    def _initialize(self) -> None:
        self._validate()
        if self._writes or self._outputs:
            validate_writes(self.worker, self._writes, self._protected, self._outputs)
        for view, data in self._writes.items():
            assert view.address is not None
            host = self.worker.create_buffer(view.nbytes)
            try:
                host.host_view()[:] = bytes(view.nbytes) if data is None else data
                self.worker.copy_to(view.address, host)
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
        self._writes.clear()
        self._state = "ready"

    def _completed(self, error: BaseException | None) -> None:
        with _lock:
            if isinstance(error, RunReclamationUnconfirmed):
                # Failed graph cancellation can publish this without ever
                # returning a handle. The quarantine must outlive this binding.
                _owners[self.worker] = None
                self._state = "quarantined"
            else:
                self._reclaimed = True

    def launch(self, worker: Worker, root: Callable) -> RunHandle:
        """Submit one native root. The returned handle owns the wait protocol."""
        if worker is not self.worker:
            raise ValueError("SRAM binding belongs to another Worker")
        with _lock:
            if _owner(worker) is not self:
                raise RuntimeError("inactive SRAM binding")
            if self._state != "ready":
                self._require_idle()
            self._state = "launching"

        def graph(orch, args, config):
            if self._inputs:
                orch._retain_device_inputs(tuple(self._inputs))
            root(orch, args, config)

        try:
            if self._run is not None:
                self._run.wait()
            self._validate()
            self._reclaimed = False
            self._run = worker.submit(graph, completion_callback=self._completed)
        except BaseException:
            if self._state != "quarantined":
                self._release()
            raise
        self._state = "running"
        return self._run

    def _release(self) -> None:
        try:
            self._writes.clear()
            self._resources.close()
        finally:
            with _lock:
                self._state = "closed"
                del _owners[self.worker]

    def close(self) -> None:
        """Discard a prepared binding or retire one after confirmed cleanup."""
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
