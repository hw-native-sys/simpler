# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Orchestrator — DAG builder passed to a Worker submit/run callback.

A thin Python facade over the C++ ``Orchestrator``. The Worker creates one
Orchestrator handle at init, retrieves the C++ object via ``Worker.get_orchestrator()``,
and passes the handle to the user's orch function::

    def my_orch(orch, args, cfg):
        # chip_handle/sub_handle come from Worker.register(...)
        # build the args object yourself as Tensors; tags drive dependency inference
        a = TaskArgs()
        a.add_tensor(input_handle.tensor(shape, dtype),  TensorArgType.INPUT)
        a.add_tensor(output_handle.tensor(shape, dtype), TensorArgType.OUTPUT)
        orch.submit_next_level(chip_handle, a, cfg, worker=0)  # handle from Worker.register(chip_callable)

        sub_args = TaskArgs()
        sub_args.add_tensor(output_handle.tensor(shape, dtype), TensorArgType.INPUT)
        orch.submit_sub(sub_handle, sub_args)

    entry = w.register(my_orch, kind="orch")
    handle = w.submit(entry, my_args, my_config)
    handle.wait()

Scope and submission-close lifecycle is managed by ``Worker.submit()``;
completion is managed by its ``RunHandle``. ``Worker.run()`` remains the
blocking ``submit(...).wait()`` entry point.
"""

from __future__ import annotations

import contextlib
import operator
import struct
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple, cast

from _task_interface import _CompletionCallbackThread, _group_host_sources, _GroupArgsExpander, _RootTask
from _task_interface import _Orchestrator as _COrchestrator  # pyright: ignore[reportMissingImports]

from ._callable_args import bind_arguments
from ._host_geometry import HostRegion, HostRegionTooComplex
from .buffer import (
    AddressSpace,
    BackendKind,
    Buffer,
    BufferDescriptor,
    CanonicalIdentity,
    HostTensorView,
    Tensor,
    _host_element_offset,
    _host_tensor_format,
    _host_tensor_view,
    _pack_host_element,
)
from .buffer_export import BufferExport
from .callable_identity import CallableHandle
from .task_interface import (
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CommDomainHandle,
    CommDomainRef,
    DataType,
    DeviceMemoryInfo,
    GlobalCommDomainHandle,
    GlobalCommDomainView,
    GroupTaskArgs,
    RemoteAddressSpace,
    TaskArgs,
    TaskCompletion,
    TaskHandle,
    TensorArgType,
    TensorTransfer,
    _bind_group_domain_slots,
    _empty_remote_sidecar_for,
    _remote_sidecar_for,
    _RemoteTaskArgsSidecar,
    _require_data_args,
    _validate_chip_directions,
    _validate_remote_sidecar_access,
    get_element_size,
)
from .worker_spec import WorkerTopology
from .workspace_config import WorkspaceEngines


def _require_handle(
    callable_or_handle: Any,
    *,
    kind: str,
    worker: Any = None,
    expected_namespace: str | None = None,
    targets: tuple[int, ...] = (),
    ccu_bindings: Any = None,
) -> tuple[bytes, str, str, tuple[int, ...], ChipCallable | None]:
    """Validate the handle, its live registration and its authorized targets."""
    if isinstance(callable_or_handle, ChipCallable) or hasattr(callable_or_handle, "buffer_ptr"):
        raise TypeError(
            f"{kind} expects a CallableHandle. Register the ChipCallable via "
            "`handle = worker.register(chip_callable)` and pass `handle` here."
        )
    if not isinstance(callable_or_handle, CallableHandle):
        raise TypeError(f"{kind} expects a CallableHandle returned by Worker.register")
    if worker is not None:
        state = worker._resolve_handle(callable_or_handle, expected_namespace=expected_namespace)
        if (
            state.target_namespace == "LOCAL_CHIP"
            and ccu_bindings is None
            and getattr(state.target, "ccu_module_count", 0)
        ):
            raise ValueError("CCU task requires explicit ccu_bindings")
        chip = state.target if state.target_namespace == "LOCAL_CHIP" else None
        if (
            (chip is not None and worker._host_buffers is not None)
            or getattr(worker, "_building_run_resources", None) is not None
        ) and _callback_frame_for(worker) is None:
            raise RuntimeError(f"{kind} requires this Worker's graph callback thread")
        if getattr(worker, "_scoped_handles", None):
            grant = worker._registration_for(callable_or_handle)
            if grant is not None:
                return state.digest, state.kind, state.target_namespace, grant.check_submission(kind, targets), chip
        return state.digest, state.kind, state.target_namespace, state.eligible_worker_ids, chip
    if expected_namespace is not None and callable_or_handle.target_namespace != expected_namespace:
        raise TypeError(
            f"{kind} cannot run {callable_or_handle.target_namespace}; expected {expected_namespace} "
            f"for {callable_or_handle.hashid}"
        )
    return callable_or_handle.digest, callable_or_handle.kind, callable_or_handle.target_namespace, (), None


def _require_worker_id(value: Any, *, argument: str, role: str = "NEXT_LEVEL") -> int:
    """Return an exact integer worker ID without accepting coercible values."""
    if isinstance(value, bool):
        raise TypeError(f"{argument} must be an integer {role} worker id")
    try:
        worker_id = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{argument} must be an integer {role} worker id") from exc
    if worker_id < 0:
        raise ValueError(f"{argument} must be a non-negative {role} worker id")
    return worker_id


def _split_next_level_args(
    args: TaskArgs, chip: ChipCallable | None, worker: Any = None
) -> tuple[TaskArgs, _RemoteTaskArgsSidecar | None]:
    if not isinstance(args, TaskArgs):
        raise TypeError("NEXT_LEVEL submit expects TaskArgs")
    # Only _prepare_ccu_submission may encode references, after checking
    # the handle and recording the owning domain for coordinated teardown.
    if args.ccu_bindings():
        raise ValueError("pre-encoded CCU references are not allowed. Pass registration handles via ccu_bindings")
    sidecar = _remote_sidecar_for(args)
    if chip is not None:
        if worker is not None and worker._host_buffers is not None:
            # A caller can reuse mutable TaskArgs between Host admission and native publication.
            args = args._copy_for_submit()
        _validate_chip_directions(chip, args)
    return args, sidecar


def _reject_remote_sidecar_args(args: object, *, kind: str) -> None:
    _require_data_args(args)
    if isinstance(args, TaskArgs) and _remote_sidecar_for(args) is not None:
        raise TypeError(f"RemoteTensorRef is only supported for Direct MPI NEXT_LEVEL submits, not {kind}")


def _reject_device_args(args: object, *, kind: str) -> None:
    """Refuse a DEVICE-space tensor bound for a host endpoint.

    A Python sub-worker maps its args into its own process and hands them to torch, so a device
    address there is dereferenced as a host pointer. Rejecting at submit gives the caller an error
    naming the argument instead of a segfault inside the child.
    """
    if not isinstance(args, TaskArgs):
        return
    from .buffer import AddressSpace  # noqa: PLC0415

    for i in range(args.tensor_count()):
        desc = args.tensor(i).buffer
        if args.transfer(i) == TensorTransfer.MAP:
            raise ValueError(f"{kind}: MAP requires its prepared device endpoint")
        if desc.address_space == AddressSpace.DEVICE:
            raise ValueError(
                f"{kind}: argument {i} is a DEVICE-space tensor ({desc.backend_kind.name}); a Python "
                f"sub-worker runs on the host and can only take HOST-space tensors"
            )


def _remote_data_eligible_worker_ids(
    parent: Any,
    remote_sidecar: _RemoteTaskArgsSidecar | None,
    callable_worker_ids: tuple[int, ...],
    target: int,
) -> list[int]:
    worker_ids = [int(worker_id) for worker_id in callable_worker_ids]
    if remote_sidecar is None:
        return worker_ids

    allowed = set(worker_ids)
    for tensor_sidecar in getattr(remote_sidecar, "tensors", ()):
        if tensor_sidecar is None or not getattr(tensor_sidecar, "present", False):
            continue
        desc = tensor_sidecar.desc
        if RemoteAddressSpace(int(desc.address_space)) == RemoteAddressSpace.HOST_INLINE:
            continue
        handle = tensor_sidecar.handle
        consumer_slot = handle._worker_slot if handle is not None else desc.owner_worker_id
        allowed.intersection_update({consumer_slot})

    final_worker_ids = [worker_id for worker_id in worker_ids if worker_id in allowed]
    if target not in allowed:
        public_id = parent._next_level_id(target) if parent is not None else target
        raise ValueError(f"remote tensor sidecars leave no eligible remote worker for target {public_id}")
    return final_worker_ids


# Which graph callbacks the *current thread* is inside. Direct device control
# has to be ordered against the run that issued it, and a process-wide "a run is
# building" flag cannot say that: a public ``Worker.copy_*`` on another thread
# would be charged to whichever run happens to be building and blocked behind
# it.
#
# A run id alone cannot say it either, because it names nothing on its own —
# run 1 exists on every Worker. An L4 callback drives its children's runs on its
# own thread, so the frames nest and a control call has to find the one for the
# Worker it is about to touch. Applying the innermost frame instead would order
# a call on Worker B against Worker A's run, and skip B's own reservation
# entirely.
_CALLBACK_RUN = threading.local()


class _HostArgument(NamedTuple):
    tensor: Tensor
    region: HostRegion
    tag: TensorArgType
    index: int


class _HostBindings:
    """One invocation's immutable declarations, grouped by the storage owner."""

    def __init__(self, worker: Any, args: TaskArgs | None = None) -> None:
        self.worker = worker
        self.views: dict[CanonicalIdentity, list[_HostArgument]] = {}
        self._inherited: list[tuple[int, int]] = []
        if args is not None:
            self._bind(args)

    def _check_inherited(self, desc: BufferDescriptor, *, bind: bool) -> None:
        # A fork inherits addresses, but every Worker has its own registration
        # table. A second identity for the same mapping has no caller grant.
        if desc.backend_kind not in (BackendKind.FORK_SHM, BackendKind.FORK_COW, BackendKind.OWNER_HOST):
            return
        base = int.from_bytes(desc.body[:8], "little")
        end = base + desc.nbytes
        if any(start < end and base < stop for start, stop in self._inherited):
            raise ValueError("inherited address conflicts with the identity of live Host storage")
        if bind:
            self._inherited.append((base, end))

    def _bind(self, args: TaskArgs) -> None:
        # TaskArgs is a reusable builder. Neither set_tag nor clear can change
        # the access promised to the caller once the callback starts.
        for index in range(args.tensor_count()):
            tensor = args.tensor(index)
            desc = tensor.buffer
            if desc.address_space != AddressSpace.HOST:
                continue
            if desc.backend_kind == BackendKind.REMOTE_SIDECAR and not desc.identity.buffer_id:
                # Inline payloads have no shared storage behind their placeholder.
                continue
            owner = self.worker._host_storage_identity(desc)
            if owner not in self.views:
                self._check_inherited(desc, bind=True)
            region = HostRegion.from_tensor(tensor, desc.window_origin)
            self.views.setdefault(owner, []).append(_HostArgument(tensor, region, args.tag(index), index))

        for views in self.views.values():
            inputs = [arg for arg in views if arg.tag == TensorArgType.INPUT]
            for writer in views:
                if writer.tag == TensorArgType.INPUT:
                    continue
                for source in inputs:
                    try:
                        overlap = source.region.overlaps(writer.region)
                    except HostRegionTooComplex as exc:
                        raise HostRegionTooComplex(
                            f"cannot prove Host INPUT argument {source.index} and writable argument "
                            f"{writer.index} are disjoint"
                        ) from exc
                    if overlap:
                        raise ValueError(
                            f"Host INPUT argument {source.index} overlaps writable argument {writer.index}"
                        )

    def require(
        self,
        desc: BufferDescriptor,
        *,
        write: bool,
        tensor: Tensor | None = None,
        span: tuple[int, int] | None = None,
    ) -> None:
        """Check one scalar, copy interval, or complete view against its original grant."""
        views = self.views.get(self.worker._host_storage_identity(desc))
        if not views:
            if self._inherited:
                self._check_inherited(desc, bind=False)
            # Independent allocations are authorized by the Worker's live mapping registry.
            return
        # A validated operand cannot overlap an INPUT if it is writable.
        # Preserve the window grant even when another import shares these bytes.
        for arg in views:
            if tensor is not None and tensor == arg.tensor:
                if write and arg.tag == TensorArgType.INPUT:
                    raise ValueError("cannot write to an INPUT tensor")
                return
        if span is not None:
            region = HostRegion.span(desc.window_origin + span[0], span[1])
        else:
            assert tensor is not None
            region = HostRegion.from_tensor(tensor, desc.window_origin)
        self._require_region(views, desc.identity, region, write=write)

    def require_remote_copy(self, owner: CanonicalIdentity, offset: int, size: int, *, write: bool) -> None:
        # L4 sidecars already encode imported views in the owner's coordinates.
        views = self.views.get(owner)
        if views:
            self._require_region(views, owner, HostRegion.span(offset, size), write=write)

    @staticmethod
    def _require_region(
        views: list[_HostArgument], identity: CanonicalIdentity, region: HostRegion, *, write: bool
    ) -> None:
        unknown = None
        for arg in views:
            if arg.tensor.buffer.identity != identity or (write and arg.tag == TensorArgType.INPUT):
                continue
            try:
                if arg.region.covers(region):
                    return
            except HostRegionTooComplex:
                # A different declaration may prove coverage independently.
                unknown = arg.index
        if unknown is not None:
            raise HostRegionTooComplex(
                f"cannot prove Host argument {unknown} covers bytes [{region.start}, {region.end})"
            )
        if write and any(arg.tag == TensorArgType.INPUT and arg.region.overlaps(region) for arg in views):
            raise ValueError("cannot write to an INPUT tensor")
        raise ValueError("Host access is outside the caller's declared views")

    def check_child(self, args: TaskArgs, *, chip: bool) -> _HostBindings | None:
        if self.views:
            for index in range(args.tensor_count()):
                tensor = args.tensor(index)
                if tensor.buffer.address_space == AddressSpace.HOST:
                    self.require(tensor.buffer, tensor=tensor, write=args.tag(index) != TensorArgType.INPUT)
        # Chips have transfer-specific alias rules, including independent
        # device snapshots. Their writes still require a parent grant.
        if not chip and args.tensor_count() > 1:
            return _HostBindings(self.worker, args)
        return None

    def check_sub(self, args: TaskArgs) -> list[int]:
        child = self.check_child(args, chip=False)
        if not self.worker._mpi_sub_links or (child is None and not self.views):
            return []
        child = child or _HostBindings(self.worker, args)
        copy_only = []
        for owner, views in child.views.items():
            inputs = [v.region for v in views if v.tag == TensorArgType.INPUT]
            inputs.extend(v.region for v in self.views.get(owner, ()) if v.tag == TensorArgType.INPUT)
            if not inputs:
                continue
            # MappedArg exposes a contiguous memoryview, including stride gaps.
            # Exclude the FD only if that span could expose actual INPUT bytes.
            for view in views:
                if view.tag == TensorArgType.INPUT:
                    continue
                region = view.region
                span = HostRegion.span(region.start, region.end - region.start)
                try:
                    if not any(source.overlaps(span) for source in inputs):
                        continue
                except HostRegionTooComplex:
                    pass  # No proof of separation. Keep the write in a private copy.
                copy_only.append(view.index)
        return copy_only


class _CallbackFrame:
    __slots__ = (
        "has_submitted_task",
        "run_id",
        "worker",
        "initializing_domain",
        "domain_initialization_error",
        "mailbox_inputs",
        "host",
    )

    def __init__(self, worker: Any, run_id: int, args: TaskArgs | None = None) -> None:
        self.worker = worker
        self.run_id = int(run_id)
        self.has_submitted_task = False
        self.initializing_domain = False
        self.domain_initialization_error: BaseException | None = None
        self.mailbox_inputs: dict[CanonicalIdentity, Buffer] | None = None
        self.host = _HostBindings(worker, args)


def _callback_frames() -> list[_CallbackFrame]:
    frames = getattr(_CALLBACK_RUN, "frames", None)
    if frames is None:
        frames = []
        _CALLBACK_RUN.frames = frames
    return frames


def _callback_frame_for(worker: Any) -> _CallbackFrame | None:
    """The innermost open callback on this thread that belongs to *worker*."""
    for frame in reversed(_callback_frames()):
        if frame.worker is worker:
            return frame
    return None


@contextlib.contextmanager
def _callback_run(run_id: int, worker: Any = None, args: TaskArgs | None = None):
    """Mark this thread as executing *worker*'s *run_id* graph callback."""
    frames = _callback_frames()
    frames.append(_CallbackFrame(worker, run_id, args))
    try:
        yield
    finally:
        frames.pop()


def _check_domain_initializer_context(worker: Any, api: str) -> None:
    frame = _callback_frame_for(worker)
    if frame is not None:
        if frame.initializing_domain:
            raise RuntimeError(f"{api}: cannot be called from a domain initializer; only CPU writes are allowed")
        if frame.domain_initialization_error is not None:
            raise RuntimeError(
                f"{api}: domain initialization failed in this run"
            ) from frame.domain_initialization_error


def _admit_task_submission(worker: Any = None, handle: CallableHandle | None = None) -> None:
    """Gate one native task-submission attempt and record possible work in flight.

    Direct device control after this point cannot be ordered against it: the
    task reaches its child through the ready queue and the control through the
    mailbox, and waiting for the run to hold the FIFO head says nothing about
    which of the two arrives first. Two of them on different chips can each hold
    one mailbox and wait for the other.

    The sticky refusal is re-read here for the same reason control re-reads it:
    an open callback that caught a failed rollback would otherwise keep
    submitting on top of device state this worker can no longer reclaim.
    """
    _check_domain_initializer_context(worker, "submit")
    if worker is not None:
        worker._require_no_ordered_cleanup_failure("submit")
    frame = _callback_frame_for(worker)
    if frame is not None:
        # A native call may commit before raising. Retain only after all
        # Python checks have passed, including those for the last group member.
        if worker is not None and handle is not None:
            worker._retain_task_callable(handle)
        frame.has_submitted_task = True


@contextlib.contextmanager
def _admit_next_level_submission(worker: Any, handle: CallableHandle, worker_ids: Sequence[int]):
    """Keep scheduler targets available from final admission through native submit."""
    if worker is None or worker.level < 4:
        _admit_task_submission(worker, handle)
        yield
        return
    with worker._scheduler_admission_lock:
        # Another registration can fail while this task prepares its arguments.
        for worker_id in worker_ids:
            worker._require_child_available(worker_id)
        _admit_task_submission(worker, handle)
        yield


@contextlib.contextmanager
def direct_control(worker: Any, native_orch: Any, api: str, *, allow_after_submit: bool = False):
    """Order one command that reaches a child outside any TaskSlot.

    `malloc`, `copy_*`, domain and region creation, and every `remote_*`
    buffer call travel the mailbox rather than the ready queue, so the
    whole-run FIFO does not sequence them. Two cases, and the reservation is
    held for the *whole* call in both — a check that only samples state leaves
    the command itself outside the decision it just made.

    A call issued inside a graph callback belongs to that run and waits for it
    to hold the FIFO head. A call that belongs to no run is ordered only by
    being alone: it takes the same serializer submission uses, so no run can be
    admitted between the check and the command.
    """
    _check_domain_initializer_context(worker, api)
    frame = _callback_frame_for(worker)
    if frame is not None:
        if frame.has_submitted_task and not allow_after_submit:
            raise RuntimeError(
                f"{api}: direct device control cannot follow a task submission in the same run — the task "
                "travels the ready queue and this travels the mailbox, so their order is not defined and two "
                "such pairs can deadlock across chips. Issue all control before the run's first submit_*()"
            )
        # A run that is already known to have left device state behind is not a
        # valid owner for more of it, even though it is still open: its callback
        # may have caught the rollback failure and carried on.
        if worker is not None:
            worker._require_no_ordered_cleanup_failure(api)
        if native_orch is not None:
            native_orch.await_run_admission(frame.run_id)
        yield
        return
    if worker is None:
        yield
        return
    with worker._control_reservation(api):
        yield


class Orchestrator:
    """DAG builder. Valid only inside the registered orchestration.

    Wraps a borrowed reference to the C++ Orchestrator owned by the parent
    Worker. The Python ``Worker`` keeps a strong reference to the parent
    C++ Worker for the entire orch-fn execution, so the borrowed reference
    stays valid.
    """

    def __init__(self, c_orchestrator: _COrchestrator, worker: Any | None = None) -> None:
        self._o = c_orchestrator
        # Back-reference to the Python Worker so dynamic-allocate APIs
        # (allocate_domain / release_domain) can dispatch CTRL_* through the
        # Worker's chip mailboxes.  None when the Orchestrator is constructed
        # in isolation for tests.
        self._worker = worker
        self._group_expander = _GroupArgsExpander()
        # The allocating scope owns the original descriptor and local mapping,
        # even if a later allocation reuses the same storage.
        self._heap_scopes: list[dict[int, tuple[Buffer, BufferDescriptor, int]]] = []

    @property
    def topology(self) -> WorkerTopology:
        """The current scheduler's subtree, including its direct child selectors."""
        if self._worker is None:
            raise RuntimeError("topology requires an owning Worker")
        return self._worker.topology

    def _host_callback(self, tensor: Tensor) -> _CallbackFrame:
        frame = _callback_frame_for(self._worker)
        if self._worker is None or frame is None:
            raise RuntimeError("Host tensor access requires an active orchestration callback")
        if not isinstance(tensor, Tensor):
            raise TypeError("Host tensor access requires a Tensor")
        return frame

    def _host_element(
        self, tensor: Tensor, indices: tuple[int, ...], *, write: bool
    ) -> tuple[_CallbackFrame, str, int]:
        frame = self._host_callback(tensor)
        fmt = _host_tensor_format(tensor)
        size = struct.calcsize(fmt)
        offset = _host_element_offset(tensor, indices, size)
        frame.host.require(tensor.buffer, tensor=tensor, write=write, span=(offset, size))
        return frame, fmt, offset

    def get_tensor_data(self, tensor: Tensor, indices: tuple[int, ...]) -> int | float:
        """Read one ready Host element by logical indices, without waiting for a producer.

        For an OUTPUT, read only elements already produced by this call.
        """
        frame, fmt, offset = self._host_element(tensor, indices, write=False)
        with frame.worker._host_view_storage(tensor.buffer) as storage:
            return struct.unpack_from(fmt, storage, offset)[0]

    def set_tensor_data(self, tensor: Tensor, indices: tuple[int, ...], value: int | float) -> None:
        """Write one Host element before submitting consumers.

        Wait for all conflicting readers and writers first. INPUT arguments
        are read-only even if the underlying buffer permits writes.
        """
        frame, fmt, offset = self._host_element(tensor, indices, write=True)
        encoded = _pack_host_element(fmt, value)
        with frame.worker._host_view_storage(tensor.buffer, write=True) as storage:
            storage.cast("B")[offset : offset + len(encoded)] = encoded

    def host_view(self, tensor: Tensor) -> memoryview | HostTensorView:
        """Read ready Host input metadata as a zero-copy, read-only strided view.

        Use the view and any slices only within this callback. Keep the input
        alive and stable for the read. Local heap views must also stay within
        the allocating scope. A child may read a ready forwarded input.
        This read neither schedules a task nor waits for a producer. Integer
        and FLOAT32 elements support native indexing.
        """
        frame = self._host_callback(tensor)
        frame.host.require(tensor.buffer, tensor=tensor, write=False)
        with frame.worker._host_view_storage(tensor.buffer) as storage:
            return _host_tensor_view(tensor, storage)

    def _next_level_slot(self, value: int | WorkerTopology, *, argument: str = "worker_id") -> int:
        if isinstance(value, WorkerTopology):
            value = self.topology._target_id(value, "worker")
        key = _require_worker_id(value, argument=argument)
        if self._worker is None or getattr(self._worker, "_next_level_slots", None) is None:
            return key
        return self._worker._next_level_slot(key)

    def _expected_next_level_namespace(self) -> str | None:
        if self._worker is None:
            return None
        if getattr(self._worker, "_next_level_workers", []):
            return "LOCAL_PYTHON"
        if getattr(self._worker, "_chip_shms", []):
            return "LOCAL_CHIP"
        return None

    def _program_inputs(self, chip: ChipCallable | None) -> tuple:
        if chip is None or self._worker is None:
            return ()
        config = self._worker._config
        if config.get("platform") != "wsesim" and config.get("runtime") in (
            "tensormap_and_ringbuffer",
            "host_build_graph",
        ):
            return (self._worker,)
        return ()

    def declare_comm_domains(self, handles: Sequence[CommDomainHandle]) -> None:
        """Declare the complete implicit memory-access contract for this run.

        The caller must protect local storage through copyback and order
        conflicting window accesses across ranks. This declaration neither
        snapshots data nor waits for remote readers. A retained mapping
        keeps the window address valid while borrowed.

        All leaf tasks must restrict implicit communication (including scalar
        context pointers) to these domains. Every other memory access must be
        described by its actual TaskArgs tensor and access tag. This assertion
        permits independent runs to enqueue before all predecessor ranks end.
        It does not remove tensor dependencies or authorize concurrent reuse of
        a domain. Repeated declarations accumulate until submission closes.

        Only owned, retained Device or local Host domains without auxiliary
        workspaces are supported. Native early enqueue requires owner records
        for the context and all windows. Eligible adjacent A5 local L3 runs
        can activate in device order without this declaration. The caller
        remains responsible for cross-run data safety.
        """
        _check_domain_initializer_context(self._worker, "declare_comm_domains")
        if self._worker is None:
            raise RuntimeError("declare_comm_domains requires a Worker orchestration callback")
        self._worker._declare_comm_domains(handles)

    # ------------------------------------------------------------------
    # User-facing submit API
    # ------------------------------------------------------------------

    def submit_next_level(
        self,
        callable_handle: Any,
        args: TaskArgs,
        config: CallConfig | None = None,
        *,
        worker: int | WorkerTopology,
        ccu_bindings=None,
        completion: TaskCompletion | None = None,
    ) -> TaskHandle:
        """Submit a NEXT_LEVEL task by registered callable handle.

        ``callable_handle`` must be returned by ``Worker.register``. Tags inside ``args`` drive deps.
        ``worker`` selects a direct compute child by logical ID or topology node.
        ``ccu_bindings`` is a sequence of domain registration handles used by this rank.
        Bindings are explicit; scalar arguments do not select a communication domain.
        Returns an opaque ``TaskHandle`` accepted by ``TaskArgs.add_dep`` or
        ``TaskArgs.add_dep_wait`` during the same orchestration run.
        Pass a fresh ``TaskCompletion`` to observe this task before the run ends.
        """
        cpp_worker_id = self._next_level_slot(worker, argument="worker")
        api = "Orchestrator.submit_next_level"
        _check_domain_initializer_context(self._worker, api)
        cfg = config if config is not None else CallConfig()
        remote_chip = self._worker is not None and self._worker._is_remote_chip(cpp_worker_id)
        expected_namespace = (
            None
            if isinstance(callable_handle, CallableHandle)
            and callable_handle.target_namespace == "REMOTE_TASK_DISPATCHER"
            else self._expected_next_level_namespace()
        )
        digest, kind, target_namespace, eligible_worker_ids, chip = _require_handle(
            callable_handle,
            kind=api,
            targets=(cpp_worker_id,),
            worker=self._worker,
            expected_namespace=expected_namespace,
            ccu_bindings=ccu_bindings,
        )
        if ccu_bindings is not None and target_namespace != "LOCAL_CHIP":
            raise ValueError("ccu_bindings require a local CHIP submission")
        if target_namespace != "REMOTE_TASK_DISPATCHER" and self._worker is not None:
            self._worker._require_local_next_level_target(cpp_worker_id, api="submit_next_level")
        c_args, explicit_remote_sidecar = _split_next_level_args(args, chip, self._worker)
        context_domains = []
        if explicit_remote_sidecar is not None and self._worker is not None:
            c_args, explicit_remote_sidecar = self._worker._bind_domain_contexts(
                c_args, explicit_remote_sidecar, cpp_worker_id, context_domains
            )
        if target_namespace == "REMOTE_TASK_DISPATCHER" or remote_chip:
            if remote_chip:
                eligible_worker_ids = (cpp_worker_id,)
            remote_sidecar = (
                explicit_remote_sidecar if explicit_remote_sidecar is not None else _empty_remote_sidecar_for(c_args)
            )
            _validate_remote_sidecar_access(c_args, remote_sidecar)
        else:
            if explicit_remote_sidecar is not None:
                raise TypeError("RemoteTensorRef is only supported for Direct MPI NEXT_LEVEL submits")
            remote_sidecar = None
        worker = self._worker
        ccu_domains = None
        if worker is not None and ccu_bindings is not None:
            (c_args,), ccu_domains = worker._prepare_ccu_submission(
                [cpp_worker_id], [c_args], ccu_bindings=ccu_bindings
            )
        local_mappings = []
        if worker is not None:
            frame = _callback_frame_for(worker)
            if frame is not None:
                frame.host.check_child(c_args, chip=target_namespace == "LOCAL_CHIP" or remote_chip)
            worker._prepare_child_resources(
                c_args,
                cpp_worker_id,
                local_mappings,
                device_target=target_namespace == "LOCAL_CHIP",
                mpi_chip=remote_chip,
            )
        # Provenance validation precedes run ownership publication. Once a remote
        # ref is published, only the run fence may release it because the native
        # submit can commit before an exception reaches Python.
        needs_prov = worker is not None and worker._names_device_allocation(c_args)
        prov_guard: Any = worker._child_prov_lock if worker is not None and needs_prov else contextlib.nullcontext()
        with prov_guard:
            if worker is not None and needs_prov:
                worker._child_prov_check_dispatch_locked(c_args, cpp_worker_id, api="submit_next_level")
                remote_sidecar = worker._prepare_buffer_references(c_args, remote_sidecar, cpp_worker_id)
                c_args = worker._bind_fixed_storage_references(c_args)
            final_worker_ids = (
                _remote_data_eligible_worker_ids(self._worker, remote_sidecar, eligible_worker_ids, cpp_worker_id)
                if remote_sidecar is not None
                else list(eligible_worker_ids)
            )
            bound = [c_args]
            bind_arguments(self._worker, (cpp_worker_id,), bound, (args,))
            c_args = bound[0]
            views = (
                worker._prepare_mpi_submission((remote_sidecar,))
                if worker is not None and remote_sidecar is not None
                else contextlib.nullcontext()
            )
            with views as pending:
                if worker is not None and remote_sidecar is not None:
                    if remote_chip or (
                        target_namespace == "REMOTE_TASK_DISPATCHER" and worker._mpi_l3_stages_host(cpp_worker_id)
                    ):
                        c_args, remote_sidecar = worker._bind_mpi_host_views(
                            c_args, remote_sidecar, cpp_worker_id, pending=pending
                        )
                    if remote_chip:
                        worker._validate_map_aliases(c_args)
                if worker is not None:
                    worker._record_submission_uses(
                        [c_args],
                        context_domains,
                        ccu_domains,
                        provenance_locked=needs_prov,
                        local_mappings=local_mappings,
                    )
            with _admit_next_level_submission(worker, callable_handle, (cpp_worker_id,)):
                return self._o.submit_next_level(
                    digest,
                    kind,
                    target_namespace,
                    c_args,
                    cfg,
                    cpp_worker_id,
                    final_worker_ids,
                    remote_sidecar,
                    completion,
                    *self._program_inputs(chip),
                )

    def _group_snapshot(
        self, args: GroupTaskArgs, workers: list[int], remote_chips: list[bool], context_domains: list[CommDomainHandle]
    ):
        direct_mpi = any(remote_chips)
        if direct_mpi:
            assert self._worker is not None
            chips = self._worker._mpi_direct_chip_ids
            if self._worker.level != 3 or not all(remote_chips) or not chips.issuperset(workers):
                raise ValueError("GroupTaskArgs requires direct L2 CHIP children of the submitting L3")
        elif self._worker is not None:
            if self._worker.level != 3:
                raise ValueError("GroupTaskArgs requires an L3-to-L2 CHIP submission")
            for rank, target in enumerate(workers):
                if target >= len(self._worker._chip_shms):
                    raise ValueError(f"GroupTaskArgs rank {rank}: no local CHIP worker {target}")

        # Resolve each generation once. Expansion may still fail on a later rank.
        plan, domains = args._submission_snapshot()
        contexts = []
        for domain, (_, ref) in domains:
            domain._require_ready()
            if self._lookup_domain(ref, context_domains) is not domain:
                raise ValueError(f"GroupTaskArgs: stale or foreign domain {domain.name!r}")
            if direct_mpi:
                # L2 resolves its own addresses from the same sidecars as an explicit Group.
                contexts.append([0] * len(workers))
                continue
            row = []
            for rank, target in enumerate(workers):
                worker_id = self._worker._next_level_id(target) if self._worker is not None else target
                ctx = domain.contexts.get(worker_id)
                if ctx is None or not ctx.device_ctx:
                    raise ValueError(
                        f"GroupTaskArgs rank {rank}, worker {worker_id}: no device context in domain {domain.name!r}"
                    )
                row.append(ctx.device_ctx)
            contexts.append(row)
        return plan, domains, contexts

    def submit_next_level_group(  # noqa: PLR0912 -- linear per-member sidecar + eligibility + kind4-provenance passes, one branch each
        self,
        callable_handle: Any,
        args_list: list[TaskArgs] | GroupTaskArgs,
        config: CallConfig | None = None,
        *,
        workers: Sequence[int | WorkerTopology],
        ccu_bindings=None,
        completion: TaskCompletion | None = None,
    ) -> TaskHandle:
        """Submit one group DAG node with explicit or templated member arguments.

        Pass one ``TaskArgs`` per worker or one ``GroupTaskArgs`` for the group.
        Both forms return one handle and share dependency and completion rules.
        A ``GroupTaskArgs`` template selects tensor descriptors by logical rank
        and resolves domain resources by worker ID for local or Direct MPI
        L3-to-L2 submissions, including nested L3s. The full group must pass
        the same validation as an explicit list before it can be published.

        ``workers`` contains the direct compute node or logical ID for each
        member. Each worker executes the corresponding entry in ``args_list``.
        ``ccu_bindings`` is either a common sequence of domain registration handles or
        a mapping from every submitted worker id to its own sequence (possibly empty).
        Only listed missions launch; algorithm participation is the caller's responsibility.
        Returns one opaque ``TaskHandle`` for the group DAG node.
        A fresh ``completion`` lets the orchestration callback wait for the
        whole group, including output delivery, while the run is open.

        Eligible consecutive local groups can queue in device order on
        each chip before the previous group returns. Host data dependencies
        and explicit dependencies still wait for completion. Use an explicit
        dependency when execution requires the whole group to succeed.
        A late failure can reach the caller after more work has queued.

        Device-side push/notify peers belong in the same Run and should be
        submitted as one group with disjoint member buffers. Per-card blocking
        Runs can strand a waiter before its producer is admitted. Peer writes
        are not inferred from local tensor tags; device signals and completion
        tokens establish the cross-card payload dependencies.
        """
        _check_domain_initializer_context(self._worker, "Orchestrator.submit_next_level_group")
        cfg = config if config is not None else CallConfig()
        worker_ids = [self._next_level_slot(value, argument="workers entries") for value in workers]
        template = args_list if isinstance(args_list, GroupTaskArgs) else None
        if not isinstance(args_list, GroupTaskArgs) and len(worker_ids) != len(args_list):
            raise ValueError("workers length must match args_list length")
        if len(set(worker_ids)) != len(worker_ids):
            raise ValueError("workers must not contain duplicate NEXT_LEVEL worker ids")
        expected_namespace = (
            None
            if isinstance(callable_handle, CallableHandle)
            and callable_handle.target_namespace == "REMOTE_TASK_DISPATCHER"
            else self._expected_next_level_namespace()
        )
        digest, kind, target_namespace, eligible_worker_ids, chip = _require_handle(
            callable_handle,
            kind="orch.submit_next_level_group",
            targets=tuple(worker_ids),
            worker=self._worker,
            expected_namespace=expected_namespace,
            ccu_bindings=ccu_bindings,
        )
        if ccu_bindings is not None and target_namespace != "LOCAL_CHIP":
            raise ValueError("ccu_bindings require a local CHIP submission")
        if target_namespace != "REMOTE_TASK_DISPATCHER" and self._worker is not None:
            for worker_id in worker_ids:
                self._worker._require_local_next_level_target(worker_id, api="submit_next_level_group")
        remote_chips = [self._worker is not None and self._worker._is_remote_chip(w) for w in worker_ids]
        context_domains = []
        frame = _callback_frame_for(self._worker)
        checked_members = None
        if isinstance(args_list, GroupTaskArgs):
            if target_namespace != "LOCAL_CHIP":
                raise ValueError("GroupTaskArgs requires an L3-to-L2 CHIP submission")
            plan, domains, contexts = self._group_snapshot(args_list, worker_ids, remote_chips, context_domains)
            if self._worker is not None and not any(remote_chips) and ccu_bindings is None:
                if frame is not None and frame.host.views and plan._has_host_tensors():
                    # The native template publishes a dependency summary, not the
                    # individual operands whose permissions must be checked.
                    checked_members = self._group_expander.expand(plan, worker_ids, contexts)
                    for member in checked_members:
                        frame.host.check_child(member, chip=True)
                group = self._worker._prepare_local_group_template(plan, worker_ids, contexts, context_domains, chip)
                if group is not None:
                    eligible = [eligible_worker_ids] * len(worker_ids) if eligible_worker_ids else []
                    with _admit_next_level_submission(self._worker, callable_handle, worker_ids):
                        return self._o.submit_next_level_group(
                            digest,
                            kind,
                            target_namespace,
                            group,
                            cfg,
                            eligible,
                            completion,
                            *self._program_inputs(chip),
                        )
            args_list = (
                checked_members
                if checked_members is not None
                else self._group_expander.expand(plan, worker_ids, contexts)
            )
            if any(remote_chips) and domains:
                _bind_group_domain_slots(plan, domains, worker_ids, args_list)
        c_args_list = []
        explicit_remote_sidecars = []
        has_explicit_remote_sidecar = False
        for args, target_id in zip(args_list, worker_ids):
            c_args, sidecar = _split_next_level_args(args, chip, self._worker if template is None else None)
            if sidecar is not None and self._worker is not None:
                c_args, sidecar = self._worker._bind_domain_contexts(c_args, sidecar, target_id, context_domains)
            c_args_list.append(c_args)
            explicit_remote_sidecars.append(sidecar)
            has_explicit_remote_sidecar = has_explicit_remote_sidecar or sidecar is not None
        if target_namespace == "REMOTE_TASK_DISPATCHER" or any(remote_chips):
            remote_sidecars = [
                (sidecar if sidecar is not None else _empty_remote_sidecar_for(c_args))
                if target_namespace == "REMOTE_TASK_DISPATCHER" or remote_chip
                else _RemoteTaskArgsSidecar()
                for c_args, sidecar, remote_chip in zip(c_args_list, explicit_remote_sidecars, remote_chips)
            ]
            for sidecar, remote_chip in zip(explicit_remote_sidecars, remote_chips):
                if sidecar is not None and target_namespace != "REMOTE_TASK_DISPATCHER" and not remote_chip:
                    raise TypeError("RemoteTensorRef requires a remote target")
        else:
            if has_explicit_remote_sidecar:
                raise TypeError("RemoteTensorRef is only supported for Direct MPI NEXT_LEVEL submits")
            remote_sidecars = None
        if remote_sidecars is not None:
            for c_args, remote_sidecar in zip(c_args_list, remote_sidecars):
                if remote_sidecar.tensors or remote_sidecar.inline_payload:
                    _validate_remote_sidecar_access(c_args, remote_sidecar)
        worker_id_sets = (
            [
                _remote_data_eligible_worker_ids(
                    self._worker,
                    remote_sidecar,
                    eligible_worker_ids if target_namespace == "REMOTE_TASK_DISPATCHER" else (worker_id,),
                    worker_id,
                )
                for remote_sidecar, worker_id in zip(remote_sidecars, worker_ids)
            ]
            if remote_sidecars is not None
            else [list(eligible_worker_ids) for _ in args_list]
            if eligible_worker_ids
            else []
        )
        # Per-member kind4 dispatch guard: each member's child_memory pointers
        # must be live on that member's exact submitted target.
        # Run this fallible analysis before publishing remote-ref ownership.
        worker = self._worker
        local_group = target_namespace == "LOCAL_CHIP" and remote_sidecars is None
        if worker is not None and local_group:
            worker._check_group_host_sources(_group_host_sources(c_args_list), worker_ids, template)
        ccu_domains = None
        if worker is not None and ccu_bindings is not None:
            c_args_list, ccu_domains = worker._prepare_ccu_submission(
                worker_ids, c_args_list, ccu_bindings=ccu_bindings
            )
        member_checks: list[tuple[int, TaskArgs]] = []
        local_mappings = []
        if worker is not None:
            for g, c_args in enumerate(c_args_list):
                if frame is not None and checked_members is None:
                    frame.host.check_child(c_args, chip=target_namespace == "LOCAL_CHIP" or remote_chips[g])
                worker._prepare_child_resources(
                    c_args,
                    worker_ids[g],
                    local_mappings,
                    device_target=target_namespace == "LOCAL_CHIP",
                    mpi_chip=remote_chips[g],
                )
                if worker._names_device_allocation(c_args):
                    member_checks.append((g, c_args))
        needs_prov = bool(member_checks or ccu_domains)
        prov_guard: Any = worker._child_prov_lock if worker is not None and needs_prov else contextlib.nullcontext()
        with prov_guard:
            group_uses = None
            if worker is not None and local_group and needs_prov:
                group_uses = worker._check_group_allocations_locked(c_args_list, worker_ids)
            for index, c_args in member_checks:
                assert worker is not None
                # A rejected group needs the original rank and argument diagnostics.
                if group_uses is None:
                    worker._child_prov_check_dispatch_locked(
                        c_args,
                        worker_ids[index],
                        api="submit_next_level_group",
                        group_template=(index, template) if template is not None else None,
                    )
                prepared = worker._prepare_buffer_references(
                    c_args, remote_sidecars[index] if remote_sidecars is not None else None, worker_ids[index]
                )
                c_args_list[index] = worker._bind_fixed_storage_references(c_args)
                if remote_sidecars is not None:
                    remote_sidecars[index] = prepared
                    worker_id_sets[index] = _remote_data_eligible_worker_ids(
                        self._worker,
                        prepared,
                        eligible_worker_ids if target_namespace == "REMOTE_TASK_DISPATCHER" else (worker_ids[index],),
                        worker_ids[index],
                    )
            bind_arguments(self._worker, worker_ids, c_args_list, args_list)
            views = (
                worker._prepare_mpi_submission(remote_sidecars)
                if worker is not None and remote_sidecars is not None
                else contextlib.nullcontext()
            )
            with views as pending:
                if worker is not None and remote_sidecars is not None:
                    for index, worker_id in enumerate(worker_ids):
                        if remote_chips[index] or (
                            target_namespace == "REMOTE_TASK_DISPATCHER" and worker._mpi_l3_stages_host(worker_id)
                        ):
                            member = remote_sidecars[index]
                            assert member is not None
                            c_args_list[index], remote_sidecars[index] = worker._bind_mpi_host_views(
                                c_args_list[index], member, worker_id, pending=pending
                            )
                        if remote_chips[index]:
                            worker._validate_map_aliases(c_args_list[index])
                if worker is not None:
                    worker._record_submission_uses(
                        c_args_list,
                        context_domains,
                        ccu_domains,
                        pending=group_uses,
                        provenance_locked=needs_prov,
                        local_mappings=local_mappings,
                    )
            with _admit_next_level_submission(worker, callable_handle, worker_ids):
                return self._o.submit_next_level_group(
                    digest,
                    kind,
                    target_namespace,
                    c_args_list,
                    cfg,
                    worker_ids,
                    worker_id_sets,
                    remote_sidecars,
                    completion,
                    *self._program_inputs(chip),
                )

    def submit_sub(
        self,
        callable_handle: Any,
        args: TaskArgs | None = None,
        *,
        worker: int | WorkerTopology | None = None,
        completion: TaskCompletion | None = None,
    ):
        """Submit a SUB task by registered callable handle.

        ``args`` may be omitted for a tag-less task (no dependencies, no outputs).
        ``worker`` selects a direct SubWorker by topology node or logical ID.
        Compute children and SubWorkers have separate ID spaces.
        Omit ``worker`` to use the full pool for an unrestricted handle.
        Pass a fresh ``TaskCompletion`` to observe this task before the run ends.
        """
        _check_domain_initializer_context(self._worker, "Orchestrator.submit_sub")
        if args is None:
            args = TaskArgs()
        digest, kind, target_namespace, eligible, _ = _require_handle(
            callable_handle,
            kind="orch.submit_sub",
            worker=self._worker,
            expected_namespace="LOCAL_PYTHON",
        )
        if isinstance(worker, WorkerTopology):
            worker = self.topology._target_id(worker, "sub")
        elif worker is not None:
            worker = _require_worker_id(worker, argument="worker", role="SUB")
        if eligible:
            if worker is None and len(eligible) == 1:
                worker = eligible[0]
            if worker not in eligible:
                raise ValueError(f"submit_sub requires a worker in {eligible}")
        if self._worker is not None and worker is not None:
            worker = self._worker._subworker_slot(worker)
        _require_data_args(args)
        sidecar = _remote_sidecar_for(args) if isinstance(args, TaskArgs) else None
        if sidecar is not None:
            if not sidecar.domain_contexts or sidecar.inline_payload or any(sidecar.tensors):
                raise TypeError(
                    "RemoteTensorRef is only supported for Direct MPI NEXT_LEVEL submits, not orch.submit_sub"
                )
            self._bind_sub_domains(sidecar.domain_contexts, worker)
        _reject_device_args(args, kind="orch.submit_sub")
        frame = _callback_frame_for(self._worker)
        copy_only = frame.host.check_sub(args) if frame is not None else []
        fds = []
        if self._worker is not None:
            (args,), fds = self._worker._bind_mpi_subworker_buffers([args], self._o, [copy_only], worker)
            self._worker._record_submission_uses([args])
        _admit_task_submission(self._worker, callable_handle)
        if sidecar is None:
            self._o.submit_sub(digest, kind, target_namespace, args, worker, completion, fds)
        else:
            self._o.submit_sub(digest, kind, target_namespace, args, worker, completion, fds, sidecar)

    def _bind_sub_domains(self, bindings, slot):
        owner = self._worker
        if owner is None or slot is None or _callback_frame_for(owner) is None:
            raise ValueError("SubWorker domain requires a directed submission in its owner's callback")
        live = owner.live_domains
        for binding in bindings:
            domain = binding.domain
            ref = CommDomainRef(binding.owner_instance_id, binding.domain_id, binding.generation)
            if (
                live.get(domain.name) is not domain
                or domain.ref != ref
                or not domain._is_subworker_domain
                or not 0 <= binding.domain_rank < len(domain._worker_slots)
                or domain._worker_slots[binding.domain_rank] != slot
            ):
                raise ValueError("stale, foreign or misdirected SubWorker domain context")
            owner._use_domain(domain)

    def submit_sub_group(self, callable_handle: Any, args_list: list):
        """Submit a group of SUB tasks (N TaskArgs → N workers, 1 DAG node)."""
        _check_domain_initializer_context(self._worker, "Orchestrator.submit_sub_group")
        digest, kind, target_namespace, _eligible_worker_ids, _ = _require_handle(
            callable_handle,
            kind="orch.submit_sub_group",
            worker=self._worker,
            expected_namespace="LOCAL_PYTHON",
        )
        frame = _callback_frame_for(self._worker)
        copy_only = []
        for args in args_list:
            _reject_remote_sidecar_args(args, kind="orch.submit_sub_group")
            _reject_device_args(args, kind="orch.submit_sub_group")
            copy_only.append(frame.host.check_sub(args) if frame is not None else [])
        fds = []
        if self._worker is not None:
            args_list, fds = self._worker._bind_mpi_subworker_buffers(args_list, self._o, copy_only)
            self._worker._record_submission_uses(args_list)
        _admit_task_submission(self._worker, callable_handle)
        self._o.submit_sub_group(digest, kind, target_namespace, args_list, fds)

    # ------------------------------------------------------------------
    # Dynamic CommDomain allocation (collective; blocks orch_fn for the
    # duration of the alloc / release handshake)
    # ------------------------------------------------------------------

    def allocate_domain(  # noqa: PLR0913 -- domain configuration and storage options
        self,
        *,
        name: str,
        members: Sequence | None = None,
        window_size: int | None = None,
        buffers: Sequence[CommBufferSpec] = (),
        retain_after_run: bool = False,
        workers: Sequence[int] | None = None,
        workspace_engines: WorkspaceEngines = (),
        memory_source: AddressSpace = AddressSpace.DEVICE,
        initializer: Callable[[CommDomainHandle], None] | None = None,
        window_buffers: dict[int, Buffer] | dict[WorkerTopology, BufferExport] | None = None,
        bindings: dict | None = None,
    ) -> CommDomainHandle:
        """Create a domain over chips or direct A5 L4 SubWorkers.

        Creation is synchronous; L3 control must precede the first task submission.
        Buffer ``nbytes`` must be caller-padded to a multiple of 64 bytes, and
        ``window_size`` must be a multiple of 64 covering their sum.
        No implicit padding is inserted.
        ``workers`` is the legacy L3 spelling; it cannot be combined with ``members``.
        Temporary domains retire after the creating Run drains. Retained domains
        survive successful runs until explicit release or Worker.close(). Order
        conflicting accesses across Runs, including reads by peers. A3 Host
        windows and domains requesting SDMA or RDMA use
        the native communicator and require all members to reside on the L3 host.
        A5 Direct MPI uses the L3 host's communicator for Host windows and Device
        SDMA or URMA workspaces on TMR and HBG. A5 RDMA requires TMR.
        A5 CCU requires Device windows and members on the L3 host.
        Domains provide synchronous mapped-window communication by default.
        On A2/A3, L3 Device domains can request a dedicated RDMA workspace on
        TMR or HBG. Only TMR supports selecting SDMA on these domains.
        SDMA domains reuse the local Worker's workspace on each device.
        On A5, workspace_engines accepts names from sdma/urma/rdma/ccu, or a mapping
        from those names to SdmaConfig/UrmaConfig/RdmaConfig/CcuConfig. Name sequences use
        default settings. Configuration is immutable for the domain's lifetime.
        URMA requires a dedicated domain. Peer access uses registered memory
        through the URMA workspace. RDMA requires a separate domain with
        its own low-address window.
        ``memory_source=AddressSpace.HOST`` creates independent Host windows on
        onboard L3 A2/A3 TMR and A5 TMR or HBG. Local device access uses MTE. For A5 peer
        access, request ``workspace_engines=("urma",)``. For A2/A3 peer access,
        request ``workspace_engines=("sdma",)``.
        L3 CPU access uses ``Buffer.shm.buf`` and ``domain.buffer_range(name)``.
        ``initializer(domain)`` optionally fills all Host rank windows synchronously
        on the L3 CPU after mapping/registration and before this call returns.
        Only L3 Host-source domains support it. It must return None and may not
        submit tasks, issue Worker/control operations, or release the domain.
        Failure rolls back creation; live CPU exports can defer physical cleanup.

        Alternatively, pass ``window_buffers={member_id: buffer, ...}`` to borrow
        one live Host Buffer per member from this Worker's create_buffer().
        Their common size determines window_size. Contents are preserved.
        Do not combine with initializer or bindings. Order conflicting uses
        yourself and wait for domain.freed before releasing the Buffers.

        On A5 L4 with Direct MPI, use direct SubWorker nodes as members and map each
        node to a live Fabric BufferExport from its NPU's L3 in window_buffers.
        Omit window_size, buffers and workspace_engines. Member order defines
        ranks. Use add_domain_context and direct submit_sub to that rank.

        On L3 wsesim, ``bindings={name: {"source": gm_tensor, "reader_ranks": [...]}}``
        maps existing home-GM pages read-only into selected members instead of allocating.
        Reader ranks index ``members``. Sources must be contiguous, exclusive, exact
        page-aligned ranges. This mode cannot combine with window_size, buffers,
        workspaces or an initializer; it neither copies nor clears source data.
        Bind before the first task. Use the returned member buffers as ordinary
        input Tensors; inferred dependencies retain the original source identity.
        Retained handles reuse only identical sources/ranges/permissions/readers.
        Release refuses new uses immediately and unmaps after in-flight uses drain.
        """
        if (members is None) == (workers is None):
            raise TypeError("provide exactly one of members or legacy workers")
        if workers is not None and self._worker is not None and self._worker.level != 3:
            raise TypeError("legacy workers= is only supported by an L3 Worker")
        return self._domain(
            name,
            members if members is not None else workers,
            window_size,
            buffers,
            retain_after_run,
            workspace_engines=workspace_engines,
            memory_source=memory_source,
            initializer=initializer,
            window_buffers=window_buffers,
            bindings=bindings,
            reuse=False,
        )

    def get_or_allocate_domain(  # noqa: PLR0913 -- same configuration contract as allocate_domain
        self,
        *,
        name: str,
        members: Sequence,
        window_size: int | None = None,
        buffers: Sequence[CommBufferSpec] = (),
        retain_after_run: bool = False,
        workspace_engines: WorkspaceEngines = (),
        memory_source: AddressSpace = AddressSpace.DEVICE,
        initializer: Callable[[CommDomainHandle], None] | None = None,
        window_buffers: dict[int, Buffer] | dict[WorkerTopology, BufferExport] | None = None,
        bindings: dict | None = None,
    ) -> CommDomainHandle:
        """Return the same live handle on an exact configuration match, otherwise create it.

        Member order, full buffer definitions, window request, retention and topology must match.
        Borrowed windows must match by Buffer identity and generation in member order.
        A hit neither allocates nor initializes the existing window, even if a
        different ``initializer`` is supplied. The callback is not retained or
        compared as configuration. Recreating a released domain initializes again.
        See ``allocate_domain`` for the synchronous Host initializer contract.
        """
        return self._domain(
            name,
            members,
            window_size,
            buffers,
            retain_after_run,
            workspace_engines=workspace_engines,
            memory_source=memory_source,
            initializer=initializer,
            window_buffers=window_buffers,
            bindings=bindings,
            reuse=True,
        )

    def _domain(  # noqa: PLR0913 -- shared domain configuration
        self,
        name,
        members,
        window_size,
        buffers,
        retain_after_run,
        *,
        workspace_engines=(),
        memory_source=AddressSpace.DEVICE,
        initializer=None,
        window_buffers=None,
        bindings=None,
        reuse,
    ):
        if self._worker is None:
            raise RuntimeError("domain allocation requires an Orchestrator bound to a Worker")
        return self._worker._comm_domain(
            name=str(name),
            members=members,
            window_size=window_size,
            buffers=buffers,
            retain_after_run=retain_after_run,
            reuse=reuse,
            workspace_engines=workspace_engines,
            memory_source=memory_source,
            initializer=initializer,
            window_buffers=window_buffers,
            bindings=bindings,
        )

    def _retain_device_inputs(self, inputs: tuple[tuple[int, TaskArgs], ...]) -> None:
        """Pin indirect device operands through this run's fence, without submitting a task."""
        worker = self._worker
        if worker is None or worker._building_run_resources is None:
            raise RuntimeError("indirect inputs require an active graph callback")
        with worker._child_prov_lock:
            for child, args in inputs:
                worker._child_prov_check_dispatch_locked(args, child, api="retain_device_inputs")
            worker._record_submission_uses([args for _, args in inputs], provenance_locked=True)

    def get_domain(self, name: str | CommDomainRef) -> CommDomainHandle:
        """Look up an owned domain by name or ref, or borrow an already-granted domain by ref."""
        return self._lookup_domain(name, None)

    def _lookup_domain(
        self, name: str | CommDomainRef, context_domains: list[CommDomainHandle] | None
    ) -> CommDomainHandle:
        if self._worker is None:
            raise RuntimeError("get_domain requires an Orchestrator bound to a Worker")
        return self._worker._get_domain(name, context_domains)

    def release_domain(self, handle: CommDomainHandle) -> None:
        """Release a domain through its creating Worker's completion fence."""
        if (
            self._worker is None
            or handle._ref is None
            or handle._ref.owner_instance_id != self._worker._owner_instance_id
        ):
            raise ValueError("release_domain requires the domain's creating Worker")
        handle.release()

    def allocate_global_domain(
        self,
        *,
        name: str,
        members: Sequence[tuple[int, int]],
        window_size: int,
        buffers: Sequence[CommBufferSpec] = (),
        retain_after_run: bool = False,
    ) -> CommDomainHandle:
        """Compatibility spelling of ``allocate_domain(members=...)`` for L4."""
        if self._worker is None or self._worker.level < 4:
            raise RuntimeError("allocate_global_domain requires an L4+ Worker")
        return self.allocate_domain(
            name=name, members=members, window_size=window_size, buffers=buffers, retain_after_run=retain_after_run
        )

    release_global_domain = release_domain

    def get_global_domain(self, domain_id: int) -> GlobalCommDomainView:
        """Return the committed L3-local view for a domain created by L4."""
        if self._worker is None:
            raise RuntimeError("get_global_domain requires an Orchestrator bound to a Worker")
        return self._worker._get_global_domain(int(domain_id))

    @staticmethod
    def _global_copy_range(handle: GlobalCommDomainHandle, *, buffer: str | None, offset: int, nbytes: int) -> int:
        absolute = int(offset)
        if absolute < 0 or nbytes <= 0:
            raise ValueError("Global CommDomain copy offset must be non-negative and size must be positive")
        limit = handle.mapping_size
        if buffer is not None:
            buffer_offset, buffer_nbytes = handle.buffer_range(str(buffer))
            if absolute > buffer_nbytes or nbytes > buffer_nbytes - absolute:
                raise ValueError(f"Global CommDomain copy exceeds buffer {buffer!r}")
            absolute += buffer_offset
        elif absolute > limit or nbytes > limit - absolute:
            raise ValueError("Global CommDomain copy exceeds the mapped window")
        return absolute

    def copy_to_domain(
        self,
        handle: CommDomainHandle,
        domain_rank: int,
        data: bytes,
        *,
        buffer: str | None = None,
        offset: int = 0,
    ) -> None:
        """Synchronously stage bytes into a Device-source domain.

        L3 staging precedes task submission and stays within declared buffer slices.
        Use `Buffer.shm.buf` and `domain.buffer_range(name)` for Host-source domains.
        """
        self._copy_domain(handle, domain_rank, bytes(data), buffer, offset, writing=True)

    def copy_from_domain(
        self,
        handle: CommDomainHandle,
        domain_rank: int,
        nbytes: int,
        *,
        buffer: str | None = None,
        offset: int = 0,
    ) -> bytes:
        """Synchronously read Device-source bytes with the same rules as copy_to_domain."""
        return cast(bytes, self._copy_domain(handle, domain_rank, int(nbytes), buffer, offset, writing=False))

    copy_to_global_domain = copy_to_domain
    copy_from_global_domain = copy_from_domain

    def _copy_domain(self, handle, rank, data, buffer, offset, *, writing):
        if self._worker is None:
            raise RuntimeError("domain copy requires an Orchestrator bound to a Worker")
        if handle._is_subworker_domain:
            raise ValueError("SubWorker domains do not support domain copies. Use batch_put in a SubWorker callback")
        # L4 can interleave domain copies and child submissions within its
        # own run. The copy still needs admission before it can use the domain.
        with (
            self._worker._operation_lease("domain copy", allow_continuation=True),
            direct_control(
                self._worker, self._o, "Orchestrator.domain copy", allow_after_submit=self._worker.level >= 4
            ),
        ):
            return self._copy_domain_locked(handle, rank, data, buffer, offset, writing=writing)

    def _copy_domain_locked(self, handle, rank, data, buffer, offset, *, writing):
        assert self._worker is not None
        if not handle.borrowed:
            if handle._ref is None or handle._ref.owner_instance_id != self._worker._owner_instance_id:
                raise ValueError("domain copy requires the domain's creating Worker")
            self._worker._use_domain(handle)
        size = len(data) if writing else data
        handle._require_live()
        absolute = self._global_copy_range(handle, buffer=buffer, offset=offset, nbytes=size)
        handle.member(rank)
        end = absolute + size
        if self._worker.level == 3 and buffer is None and end > sum(spec.nbytes for spec in handle.buffers):
            raise ValueError("L3 domain copy must lie within declared buffer slices")
        if handle.borrowed and self._worker._mpi_direct_worker_ids:
            return self._worker._copy_borrowed_domain(handle, rank, absolute, size, data if writing else None)
        if handle._global and not handle.borrowed:
            if writing:
                self._worker._copy_to_global_domain(handle, rank, data, absolute)
                return None
            return self._worker._copy_from_global_domain(handle, rank, size, absolute)
        # Local domains use the ordinary VMM Buffer copy and provenance checks.
        context = handle.local_context(rank)
        ranges = []
        position = 0
        for spec in handle.buffers:
            begin, stop = max(absolute, position), min(end, position + spec.nbytes)
            if begin < stop:
                ranges.append((context.buffers[spec.name], begin - position, begin - absolute, stop - begin))
            position += spec.nbytes
        host = self._worker.create_buffer(size)
        try:
            if writing:
                host.shm.buf[:size] = data
            for device, device_offset, host_offset, count in ranges:
                if writing:
                    self.copy_to(device, host, dst_offset=device_offset, src_offset=host_offset, nbytes=count)
                else:
                    self.copy_from(host, device, dst_offset=host_offset, src_offset=device_offset, nbytes=count)
            return None if writing else bytes(host.shm.buf[:size])
        finally:
            # Control copies have finished and this private staging buffer was never submitted.
            self._worker._close_owned_buffer(host, host.identity)

    def create_worker_chip_region(self, *, worker_id: int | WorkerTopology, payload_bytes: int, counter_bytes: int):
        """Create an L3-L2 communication region on one NEXT_LEVEL chip worker."""
        if self._worker is None:
            raise RuntimeError("create_worker_chip_region requires an Orchestrator bound to a Worker")
        with self._control_admission("create_worker_chip_region"):
            return self._worker._create_worker_chip_region(
                self._next_level_slot(worker_id), int(payload_bytes), int(counter_bytes)
            )

    def create_worker_chip_queue(
        self, *, worker_id: object, depth: object, input_arena_bytes: object, output_arena_bytes: object
    ):
        """Create an L3-L2 message queue on one NEXT_LEVEL chip worker."""
        if self._worker is None:
            raise RuntimeError("create_worker_chip_queue requires an Orchestrator bound to a Worker")
        from .worker_chip_message_queue import create_worker_chip_queue  # noqa: PLC0415

        return create_worker_chip_queue(
            self,
            worker_id=worker_id,
            depth=depth,
            input_arena_bytes=input_arena_bytes,
            output_arena_bytes=output_arena_bytes,
        )

    # ------------------------------------------------------------------
    # Nested scope (Strict-1 per-scope rings)
    # ------------------------------------------------------------------
    #
    # Tasks and allocations inside a nested ``with orch.scope():`` bind to a
    # deeper heap ring (``min(depth, MAX_RING_DEPTH-1)``) so their
    # memory reclaims independently of the outer scope. ``scope_end`` is
    # non-blocking — it releases scope refs and returns; call
    # the ``RunHandle`` returned by ``Worker.submit`` for a synchronous wait.
    #
    # Usage::
    #
    #     def my_orch(orch, args):
    #         with orch.scope():
    #             orch.submit_next_level(a, ..., worker=0)
    #             orch.submit_next_level(b, ..., worker=0)
    #         orch.submit_next_level(c, ..., worker=0)  # outer-scope ring

    def scope_begin(self) -> None:
        """Open a nested scope explicitly.

        Prefer the ``scope()`` context manager, which pairs the end for you. Every
        ``scope_begin()`` must be matched by a ``scope_end()``.
        """
        _check_domain_initializer_context(self._worker, "Orchestrator.scope_begin")
        self._scope_begin()

    def scope_end(self) -> None:
        """Close the scope opened by the matching ``scope_begin()``."""
        _check_domain_initializer_context(self._worker, "Orchestrator.scope_end")
        self._scope_end()

    @contextlib.contextmanager
    def scope(self) -> Iterator[Orchestrator]:
        """Open a nested scope for the ``with`` block.

        Tasks submitted inside the block use a deeper heap ring so they
        reclaim independently of the outer scope (see Strict-1 in
        ``.claude/plans/HIERARCHICAL_RUNTIME_REFACTOR.md``).
        """
        _check_domain_initializer_context(self._worker, "Orchestrator.scope")
        self._scope_begin()
        try:
            yield self
        finally:
            self._scope_end()

    def _control_admission(self, api: str):
        """Hold this call's ordering against runs for its whole duration.

        Entered before any Worker lock: the wait can be long, and a callback
        holding ``_child_prov_lock`` across it would block the very paths that
        let the active run finish.
        """
        return direct_control(self._worker, self._o, f"Orchestrator.{api}")

    def committed_device_memory(self, worker_id: int | WorkerTopology) -> int:
        """Total device HBM (bytes) committed by next-level worker *worker_id*'s ``MemoryAllocator``.

        The query goes to the chip outside the task queue. Order it with other
        direct controls so it cannot sample allocations halfway through a run.
        """
        with self._control_admission("committed_device_memory"):
            return int(self._o.committed_device_memory(self._next_level_slot(worker_id)))

    def flush_diagnostics(self, worker_id: int | WorkerTopology, timeout_s: float) -> tuple[int, int, int, int]:
        """Publish every diagnostic run next-level worker *worker_id* has closed.

        The barrier behind `Worker.flush_diagnostics()` and `Worker.close()`:
        with cross-run collection on, a run returning no longer means its
        diagnostic file exists, and this is what says the files up to now do.
        Raises when a promised file is missing.

        `timeout_s` follows the native protocol unchanged — a negative value
        means no deadline, and a zero budget on a caller that had one is
        refused rather than turned into an unbounded wait
        (`LocalMailboxEndpoint::control_dfx_flush`). Returns that call's
        `(session_id, watermark_epoch, published, failed)`.

        Travels the same chip control channel as every other command here, so
        it takes the same admission.
        """
        with self._control_admission("flush_diagnostics"):
            return self._o.flush_diagnostics(self._next_level_slot(worker_id), float(timeout_s))

    def device_memory_info(self, worker_id: int | WorkerTopology) -> DeviceMemoryInfo:
        """Device-wide ACL_HBM_MEM free/total byte snapshot for *worker_id*."""
        with self._control_admission("device_memory_info"):
            return self._o.device_memory_info(self._next_level_slot(worker_id))

    def alloc_child_tensor(
        self, worker_id: int | WorkerTopology, shapes: tuple[int, ...], dtype: DataType, *, exportable: bool = False
    ) -> Buffer:
        """Allocate a caller-owned device buffer for a tensor on a next-level chip."""
        if self._worker is None:
            raise RuntimeError("orch.alloc_child_tensor requires a Worker context")
        rank = self._next_level_slot(worker_id)
        nbytes = get_element_size(dtype)
        for extent in shapes:
            dim = int(extent)
            if dim < 0:
                raise ValueError("tensor dimensions must be nonnegative")
            nbytes *= dim
        self._worker._check_chip_worker_id(rank)
        return self._worker._malloc_device_buffer(rank, nbytes, exportable=exportable)

    def export_child_buffer(self, buffer: Buffer) -> BufferExport:
        """Lease a shareable child allocation to a trusted consumer."""
        if self._worker is None:
            raise RuntimeError("orch.export_child_buffer requires a Worker context")
        return self._worker.export_buffer(buffer)

    def release_child_export(self, exported: BufferExport) -> None:
        """Retire a child buffer lease after the consumer's cleanup succeeds."""
        if self._worker is None:
            raise RuntimeError("orch.release_child_export requires a Worker context")
        self._worker.release_export(exported)

    def free(self, handle: Buffer) -> None:
        """Release a device buffer through the chip that allocated it."""
        if self._worker is None:
            raise RuntimeError("orch.free requires a Worker context")
        self._worker._free_device_buffer(handle)

    def copy_to(self, dst: Buffer, src, *, dst_offset: int = 0, src_offset: int = 0, nbytes: int | None = None) -> None:
        """H2D: copy ``nbytes`` from ``src_offset`` in host ``src`` to ``dst_offset`` in device
        ``dst``. Delegates to ``Worker.copy_to``."""
        if self._worker is None:
            raise RuntimeError("orch.copy_to requires a Worker context")
        self._worker.copy_to(dst, src, dst_offset=dst_offset, src_offset=src_offset, nbytes=nbytes)

    def copy_from(
        self, dst, src: Buffer, *, dst_offset: int = 0, src_offset: int = 0, nbytes: int | None = None
    ) -> None:
        """D2H: copy ``nbytes`` from ``src_offset`` in device ``src`` to ``dst_offset`` in host
        ``dst``. Delegates to ``Worker.copy_from``."""
        if self._worker is None:
            raise RuntimeError("orch.copy_from requires a Worker context")
        self._worker.copy_from(dst, src, dst_offset=dst_offset, src_offset=src_offset, nbytes=nbytes)

    def alloc(self, shape: Sequence[int], dtype: DataType) -> Buffer:
        """Allocate a runtime-managed intermediate buffer; returns a ``Buffer``.

        The backing is a MAP_SHARED slab (visible to forked child workers), auto-reclaimed once every
        downstream consumer has completed and the run's scope ends — no manual free. Name it in a task
        arg with ``handle.tensor(shape, dtype)``: its canonical identity dependency-wires to this
        alloc's synthetic producer slot (tag it OUTPUT/INOUT on the producer, INPUT on the consumer).

        Use this for chip-A → chip-B intermediate buffers instead of pre-allocating with
        ``torch.share_memory_()`` — the runtime owns the lifecycle. Equivalent to
        ``worker.alloc_shared_tensor``, additionally registered as an L3-L2 orch-comm host buffer so it
        may back an L3-L2 message-queue payload.
        """
        _check_domain_initializer_context(self._worker, "Orchestrator.alloc")
        assert self._worker is not None, "orch.alloc requires an L3+ orchestration context"
        handle = self._worker._alloc_heap_tensor(self, shape, dtype)
        self._worker._register_worker_chip_orch_comm_host_buffer(handle)
        return handle

    # ------------------------------------------------------------------
    # Internal (called by Worker.submit)
    # ------------------------------------------------------------------

    def _scope_begin(self) -> None:
        self._o._scope_begin()
        self._heap_scopes.append({})

    def _scope_end(self) -> None:
        self._o._scope_end()
        self._heap_scopes.pop()

    def _local_heap_address(self, descriptor: BufferDescriptor) -> int | None:
        buffer_id = int(descriptor.identity.buffer_id)
        for scope in reversed(self._heap_scopes):
            if buffer_id in scope:
                handle, original, address = scope[buffer_id]
                if not handle.closed and original == descriptor:
                    return address
        return None

    def _begin_run(
        self,
        hold_activation: bool = False,
        enqueue_before_success: bool = False,
        predecessor_callback: _CompletionCallbackThread | None = None,
    ) -> _RootTask | None:
        return self._o._begin_run(hold_activation, enqueue_before_success, predecessor_callback)

    def _resolve_held_run(self, run_id: int, success: bool) -> None:
        self._o._resolve_held_run(run_id, success)

    def _wait_any_run(self, run_ids: list[int], timeout: float) -> int:
        return int(self._o._wait_any_run(run_ids, timeout))

    def _wake_wait_any(self) -> None:
        self._o._wake_wait_any()

    def _cancel_wait_any(self) -> None:
        self._o._cancel_wait_any()

    def _set_comm_execution_fence(self, allocation_id: int, enabled: bool) -> None:
        self._o._set_comm_execution_fence(allocation_id, enabled)

    def _run_activation_authorized(self, run_id: int) -> bool:
        return bool(self._o._run_activation_authorized(run_id))

    def _request_parent_cancel(self, run_id: int) -> None:
        self._o._request_parent_cancel(run_id)

    def _abandon_parent_cancel(self, run_id: int) -> None:
        self._o._abandon_parent_cancel(run_id)

    def _close_run_submission(self, run_id: int) -> None:
        self._o._close_run_submission(run_id)

    def _seal_run_resources(
        self,
        run_id: int,
        domain_allocation_ids: list[int],
        complete: bool,
        *,
        runtime_resources_retained: bool = False,
        retained_mpi_domain: CommDomainRef | None = None,
    ) -> None:
        domain = retained_mpi_domain
        identity = None if domain is None else (tuple(domain.owner_instance_id), domain.domain_id, domain.generation)
        self._o._seal_run_resources(run_id, domain_allocation_ids, complete, runtime_resources_retained, identity)

    def _fail_run_submission(self, run_id: int, message: str = "") -> None:
        self._o._fail_run_submission(run_id, message)

    def _wait_run(self, task: _RootTask) -> None:
        try:
            self._o._wait_run(task)
        finally:
            # The handle can cache a native error and its traceback.
            del task

    def _run_accepted(self, run_id: int) -> bool:
        return bool(self._o._run_accepted(run_id))

    def _wait_run_for(self, task: _RootTask, timeout_seconds: float) -> bool:
        try:
            return bool(self._o._wait_run_for(task, timeout_seconds))
        finally:
            del task

    def _run_done(self, task: _RootTask) -> bool:
        return bool(self._o._run_done(task))

    def _run_cancel_cleanup_failed(self, run_id: int) -> bool:
        return bool(self._o._run_cancel_cleanup_failed(run_id))

    def _run_l2_draining(self, run_id: int) -> bool:
        return bool(self._o._run_l2_draining(run_id))

    def _release_run(self, run_id: int) -> None:
        self._o._release_run(run_id)
