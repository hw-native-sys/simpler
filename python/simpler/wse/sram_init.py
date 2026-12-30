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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from weakref import ReferenceType, WeakKeyDictionary, ref

from ..callable_identity import CallableHandle
from ..device_memory import FixedDeviceMemory
from ..task_interface import RunPreparationRefused, TaskArgs, TensorArgType
from ..worker import RunReclamationUnconfirmed
from ._view import SramOperand, resolve, revalidate, validate_writes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ..buffer import Buffer, FixedMemoryAddress
    from ..task_interface import CallConfig, Tensor
    from ..worker import RunHandle, Worker
    from ..worker_spec import WorkerTopology
    from ._view import OperandRole


_lock = threading.Lock()
_owners: WeakKeyDictionary[Worker, ReferenceType[SramBinding] | None] = WeakKeyDictionary()


def _owner(worker: Worker) -> SramBinding | None:
    if worker not in _owners:
        return None
    owner = _owners[worker]
    binding = owner() if owner is not None else None
    if owner is None or (binding is None and worker.level == 2):
        raise RuntimeError("WSE Run cleanup is unconfirmed, Worker teardown required")
    return binding


@dataclass(frozen=True, eq=False)
class SramDevice:
    """One direct L2 topology node and its L3-owned storage. No independent Run lifecycle."""

    topology: WorkerTopology
    _owner: Worker
    _memory: FixedDeviceMemory

    @property
    def child(self) -> int:
        return self._memory.worker_id

    @property
    def level(self) -> int:
        return self.topology.level

    def device_memory(self, *, worker_id: int | None = None) -> FixedDeviceMemory:
        """An L2 plan has exactly one chip, addressed locally as zero."""
        if worker_id is not None and (type(worker_id) is not int or worker_id != 0):
            raise ValueError("expected chip 0 in a single-device plan")
        return self._memory

    def create_buffer(self, nbytes: int) -> Buffer:
        return self._owner.create_buffer(nbytes)

    def release_buffer(self, buffer: Buffer) -> None:
        self._owner.release_buffer(buffer)

    def copy_from(self, dst: Buffer, src: FixedMemoryAddress, **kwargs) -> None:
        if src._window.owner_worker_id != self.child:
            raise ValueError("source belongs to another chip")
        self._owner.copy_from(dst, src, **kwargs)

    def copy_to(self, dst: FixedMemoryAddress, src: Buffer, **kwargs) -> None:
        if dst._window.owner_worker_id != self.child:
            raise ValueError("destination belongs to another chip")
        self._owner.copy_to(dst, src, **kwargs)


class SramPlan:
    """Registration API shared by a binding and its single-chip plans."""

    def __init__(self, binding: SramBinding, device: SramDevice):
        if binding.worker is not device._owner:
            raise ValueError("device belongs to a different SRAM owner")
        self._parent = binding
        self._device = device

    @property
    def worker(self) -> Worker | SramDevice:
        return self._device

    @property
    def _binding(self) -> SramBinding:
        return self._parent

    def _planning(self, view: SramOperand | None = None) -> None:
        self._binding._planning(view)
        if view is not None and view.worker_id != self._device.child:
            raise ValueError("SRAM view belongs to another chip")

    def callback(self, fn: Callable, *args) -> None:
        """Release an owned resource on failure, close or replacement."""
        self._planning()
        self._binding._resources.callback(fn, *args)

    def view(self, tensor: Tensor, *, child: int, core: int, address: FixedMemoryAddress) -> SramOperand:
        """Resolve a writable view without reserving its contents for a role."""
        self._planning()
        if address is None or child is None:
            raise ValueError("a neutral SRAM view requires a child and the original writable address")
        view = resolve(self.worker, tensor, child, core, address)
        self._binding._roles[view] = None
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
            if self._binding._roles[view] is not None:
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
            if type(data) is int and data == 0:
                self._binding._init_writes[view] = None
            elif isinstance(data, bytes) and len(data) == view.nbytes:
                self._binding._init_writes[view] = data
            else:
                raise ValueError("expected integer 0 or packed bytes matching the SRAM view length")
        self._binding._roles[view] = role
        return view

    def indirect_input(self, view: SramOperand) -> None:
        """Pin an indirectly read operand for each Run without assigning a role."""
        self._planning(view)
        binding = self._binding
        if view not in binding._indirect_inputs:
            args = TaskArgs()
            args.add_tensor(view.tensor, TensorArgType.INPUT)
            slot = 0 if binding.worker.level == 2 else binding.worker._next_level_slot(view.worker_id)
            binding._indirect_inputs[view] = (slot, args)


class SramBinding(SramPlan):
    """Plan under exclusive ownership. Successful context exit finishes H2D."""

    def __init__(self, worker: Worker):
        self._worker = worker
        self._state = "new"
        self._resources = ExitStack()
        self._entry = ExitStack()
        self._resources.callback(self._entry.close)
        self._devices: dict[WorkerTopology, SramDevice] = {}
        self._roles: dict[SramOperand, OperandRole | None] = {}
        self._init_writes: dict[SramOperand, bytes | None] = {}
        self._indirect_inputs: dict[SramOperand, tuple[int, TaskArgs]] = {}
        self._run: RunHandle | None = None
        self._reclaimed = False

    @property
    def _binding(self) -> SramBinding:
        return self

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
            worker.level not in (2, 3)
            or config.get("platform") != "wsesim"
            or config.get("runtime") != "host_build_graph"
            or (worker.level == 3 and not config.get("device_ids"))
        ):
            raise ValueError("SRAM preparation requires a local L2 or L3 wsesim host_build_graph Worker")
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
            memory = (
                worker.device_memory()
                if worker.level == 2
                else worker.device_memory(worker_id=worker._next_level_id(0))
            )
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

    def for_child(self, child: WorkerTopology) -> SramPlan:
        """Plan one direct L2 node from worker.topology.workers.

        The plan's worker selects the node's fixed memory and supports host transfers.
        Register chip 0 within the plan; every operand keeps its L3 worker_id for
        retention and replay. Only the parent binding initializes, launches and retires.
        """
        self._planning()
        if self.worker.level != 3 or child not in self.worker.topology.workers:
            raise ValueError("expected a direct L2 child of the bound L3 Worker")
        if child not in self._devices:
            memory = self.worker.device_memory(worker_id=child)
            if not isinstance(memory, FixedDeviceMemory) or memory.device_id != child.device_id:
                raise ValueError("child must own local fixed memory on its declared Device")
            self._devices[child] = SramDevice(child, self.worker, memory)
        return SramPlan(self, self._devices[child])

    def _validate(self) -> None:
        for view in self._roles:
            revalidate(self.worker, view)

    def _initialize(self) -> None:
        self._validate()
        if self._roles:
            validate_writes(self.worker, self._roles, self._init_writes)
        if not self._init_writes:
            return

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

    def _cleanup_failed(self) -> bool:
        with self.worker._hierarchical_start_cv:
            return self.worker._ordered_cleanup_error is not None

    def _completed(self, error: BaseException | None) -> None:
        if isinstance(error, RunReclamationUnconfirmed) or self._cleanup_failed():
            self._quarantine()
            return
        with _lock:
            self._reclaimed = True

    def _submission_failed(self, graph: Callable) -> None:
        # An interrupted cancellation can leave the accepted graph without
        # a public handle or a completion callback. Its keepalive owns us.
        if self._state == "quarantined":
            return
        if not self._reclaimed:
            with self.worker._hierarchical_start_cv:
                for handle in self.worker._accepted_run_handles:
                    keepalive = handle._keepalive
                    if keepalive and keepalive[0] is graph:
                        self._run = handle
                        self._state = "interrupted"
                        return
            if self._cleanup_failed():
                self._quarantine()
                return
        self._release()

    def launch(
        self,
        root: Callable | CallableHandle,
        args: TaskArgs | None = None,
        config: CallConfig | None = None,
        *,
        before_submit: Callable[[], None] | None = None,
    ) -> RunHandle:
        """Submit one L2 Chip or one L3 graph asynchronously."""
        if self.worker.level == 3 and (args is not None or config is not None or before_submit is not None):
            raise ValueError("pass L3 arguments and configuration in the graph callback")
        with _lock:
            if _owner(self.worker) is not self:
                raise RuntimeError("inactive SRAM binding")
            if self._state != "ready":
                self._require_idle()
            self._state = "launching"

        def graph(orch, args, config):
            if self._indirect_inputs:
                orch._retain_device_inputs(tuple(self._indirect_inputs.values()))
            root(orch, args, config)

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
            if self.worker.level == 2:
                with self.worker._submission_lease():
                    self._run = self.worker._submit_locked(root, args, config, before_l2_launch=on_reserved)
            else:
                self._entry.close()
                entry = self.worker.register(graph, kind="orch")
                self._entry.callback(self.worker.unregister, entry)
                self._run = self.worker.submit(entry, completion_callback=self._completed)
            assert self._run is not None
            self._state = "running"
            return self._run
        except BaseException as error:
            if self.worker.level == 3:
                self._submission_failed(graph)
            elif self._run is not previous or (
                self._state == "submitting" and not isinstance(error, RunPreparationRefused)
            ):
                self._quarantine()
            elif self._state != "quarantined":
                self._release()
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
            if self.worker.level == 2 and (unconfirmed or run.finalized):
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
        if self.worker.level == 2:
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
        """Wait out interrupted submission cleanup or retire an idle binding."""
        with _lock:
            if self._state == "closed":
                return
            if _owner(self.worker) is not self:
                raise RuntimeError("inactive SRAM binding")
            pending = self._run if self._state == "interrupted" else None
            if pending is None and self._state != "ready":
                self._require_idle()
            self._state = "closing"
        if pending is not None:
            try:
                pending._wait_for_handoff()
                if not pending.finalized:
                    raise RuntimeError("WSE Run cleanup is unconfirmed")
            except BaseException:
                with _lock:
                    if self._state == "closing":
                        self._state = "interrupted"
                raise
            if pending._finalization_abandoned or self._cleanup_failed():
                self._quarantine()
                raise RuntimeError("WSE Run cleanup is unconfirmed, Worker teardown required")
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
