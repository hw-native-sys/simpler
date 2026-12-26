# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLW0603, PLC0415
"""Public Python API for task_interface nanobind bindings.

Re-exports the canonical C++ types (DataType, ChipTensor, ChipStorageTaskArgs, TaskArgs,
TaskHandle, TensorArgType) plus ``scalar_to_uint64``, and re-exports the address-free ``Tensor`` —
the task argument users build — from ``simpler.buffer``. Torch-aware helpers
(``make_chip_tensor_arg``, ``torch_dtype_to_datatype``) live in ``simpler_setup.torch_interop`` —
this module has no torch dependency.

``ChipTensor`` carries a materialized address and stays in the chip process.
The runtime snapshot stores these descriptors in ``wse::ChipArgs`` on WSE
and ``ChipStorageTaskArgs`` on the other platforms.

Usage:
    from simpler.task_interface import DataType, TaskArgs, Tensor, TensorArgType
    from simpler_setup.torch_interop import make_chip_tensor_arg
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import operator
import os
import shutil
import sys
import tempfile
import threading
import uuid
import weakref
from dataclasses import dataclass
from enum import IntEnum
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    # Annotation-only: `CallableHandle` is imported lazily at its use site, and
    # PEP 563 keeps these annotations as strings, so nothing is imported at
    # runtime.
    from simpler_setup.runtime_builder import RuntimeBinaries

    from .callable_identity import CallableHandle

import _task_interface as _ti_module  # pyright: ignore[reportMissingImports]
from _task_interface import (  # pyright: ignore[reportMissingImports]
    COMM_CONTEXT_ABI,
    MAILBOX_ARGS_CAPACITY,
    MAILBOX_ERROR_DEFERRED,
    MAILBOX_ERROR_MSG_SIZE,
    MAILBOX_FRAME_SIZE,
    MAILBOX_OFF_ERROR_MSG,
    MAILBOX_OFF_TEARDOWN_REPORT,
    MAILBOX_PREPARATION_DISPOSITION_VALUES,
    MAILBOX_REQUEST_FRAME_OFFSETS,
    MAILBOX_REQUEST_FRAMES,
    MAILBOX_RUN_ENTRY_OFFSETS,
    MAILBOX_RUN_ENTRY_STRIDE,
    MAILBOX_RUN_ENTRY_TABLE_OFFSET,
    MAILBOX_SIZE,
    MAILBOX_STATE_VALUES,
    MAX_REGISTERED_CALLABLE_IDS,
    MAX_TENSOR_DIMS,
    MAX_WIRE_TENSOR_DIMS,
    PROV_DESCRIPTOR_MISMATCH,
    PROV_NOT_LIVE,
    SIMPLER_TEARDOWN_REPORT_BYTES,
    TEARDOWN_REPORT_SCHEMA,
    ArgDirection,
    CallConfig,
    ChipCallable,
    ChipStorageTaskArgs,
    ChipTensor,
    CommMarkerCleanupError,
    CommTeardownDeferred,
    CoreCallable,
    CoreSwimlaneCaptureFailed,
    DataType,
    DeviceMemoryInfo,
    ExecutionContextRefused,
    HeapProbeReport,
    ProvenanceTable,
    RunPreparationRefused,
    RuntimeEnv,
    TaskArgs,
    TaskCompletion,
    TaskHandle,
    TaskState,
    TensorArgType,
    WorkerType,
    _ChipWorker,
    _register_remote_add_tensor_hook,
    _Worker,
    _WseChipArgs,
    arg_direction_name,
    get_dtype_name,
    get_element_size,
    mailbox_run_entry_count,
    mailbox_size,
    read_args_from_blob,
)
from _task_interface import (
    _emit_host_log as _native_emit_host_log,
)
from _task_interface import (
    _flush_host_log as _native_flush_host_log,
)
from _task_interface import (
    _host_log_directory as _native_host_log_directory,
)
from _task_interface import (
    _host_log_dropped_records as _native_host_log_dropped_records,
)
from _task_interface import (
    _host_log_pending_records as _native_host_log_pending_records,
)
from _task_interface import (
    _initialize_host_log as _native_initialize_host_log,
)
from _task_interface import (
    _set_host_log_directory as _native_set_host_log_directory,
)
from _task_interface import (
    _start_host_log_writer as _native_start_host_log_writer,
)
from _task_interface import (
    scalar_to_uint64 as _native_scalar_to_uint64,
)

from .buffer import AddressSpace, Buffer, ImportContext, ImportRegistry, Tensor, TensorTransfer
from .comm_domain import CommDomainRef, normalize_workspace_engines, seal_host_mappings
from .comm_endpoints import DEVICE_AICPU


def _validate_chip_directions(target: ChipCallable | None, args: TaskArgs) -> None:
    """Reject conflicting declarations and insufficient grants before any argument is imported."""
    _ti_module._validate_chip_directions(target, args)


def _validate_chip_storage_directions(target: ChipCallable | None, args: ChipStorageTaskArgs) -> None:
    """Reject missing or conflicting ChipStorageTaskArgs tensor directions against the target callable."""
    for i in range(args.tensor_count()):
        direction = args.direction(i)
        if direction not in (ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT):
            raise ValueError(f"argument {i} requires a tensor direction")
        if target is not None and i < target.sig_count and direction != target.sig(i):
            raise ValueError(
                f"argument {i}: ChipStorageTaskArgs direction {direction.name} "
                f"conflicts with callable direction {target.sig(i).name}"
            )


def _validate_heap_capacity_bytes(heap_bytes: int, *, api: str) -> int:
    """Validate an explicit HBG heap capacity byte count across ChipWorker and Worker."""
    if isinstance(heap_bytes, bool):
        raise TypeError(f"{api}: heap_bytes must be an integer")
    try:
        value = operator.index(heap_bytes)
    except TypeError as exc:
        raise TypeError(f"{api}: heap_bytes must be an integer") from exc
    min_bytes = int(_ti_module._HBG_MIN_HEAP_BYTES)
    max_bytes = int(_ti_module._HBG_MAX_HEAP_BYTES)
    if value < min_bytes or value > max_bytes:
        raise ValueError(f"{api}: heap_bytes={value} must be in [{min_bytes}, {max_bytes}] bytes")
    return value


def _materialize_chip_task_args(
    args: TaskArgs, registry: ImportRegistry, *, wse: bool = False
) -> ChipStorageTaskArgs | _WseChipArgs:
    """Resolve accepted argument descriptors into this process's chip-only POD.

    The caller owns submission/callable checks, backing retention and the registry's
    lifetime. Mapping and conversion do not copy tensor contents or close imports,
    including when a later descriptor fails to resolve.
    """
    if not isinstance(args, TaskArgs):
        raise TypeError("chip argument materialization requires address-free TaskArgs")
    _require_data_args(args)
    return registry._materialize_chip_args(args, wse=wse)


def _assert_bindings_match_source_tree() -> None:
    """Refuse a `_task_interface` built from a different revision of this tree.

    An editable install pins the compiled extension at install time
    (``editable.rebuild = false``) while this file is read live, so switching
    branches or rebasing moves the Python source out from under a fixed binary.
    Nothing then rebuilds, and a changed struct layout — `CallConfig` losing a
    field, say — makes attributes read as 0 with no error at all.

    Only source-tree installs are checked: a wheel has no ``.git`` to compare
    against, and a build with no git available carries an empty stamp.

    A *missing* stamp is not the same as an empty one. The attribute only
    disappears on an extension compiled before it existed, which in a checkout
    new enough to run this function is by definition a different revision — the
    exact case this guards, and the one every already-installed worktree is in
    the moment this lands. Treating it like "cannot tell" would let precisely
    those through.
    """
    import subprocess  # noqa: PLC0415

    repo_root = Path(__file__).resolve().parents[2]
    if not (repo_root / ".git").exists():
        return
    if not hasattr(_ti_module, "__build_commit__"):
        raise ImportError(
            "_task_interface predates the build stamp, so it was compiled before the "
            "revision you are running and its struct layouts may not match the Python "
            "that drives them — fields can read as 0 with no error.\n"
            "Rebuild:  pip install --no-build-isolation -e ."
        )
    built_from: str = _ti_module.__build_commit__
    if not built_from:
        return
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:  # noqa: BLE001
        return
    if result.returncode != 0:
        return
    head = result.stdout.strip()
    if not head or head == built_from:
        return
    raise ImportError(
        f"_task_interface was built from {built_from[:12]}, but this source tree is at "
        f"{head[:12]}. The compiled extension does not rebuild on import "
        f"(editable.rebuild = false), so its struct layouts may no longer match the "
        f"Python that drives them — fields can read as 0 with no error.\n"
        f"Rebuild:  pip install --no-build-isolation -e ."
    )


_assert_bindings_match_source_tree()

from .global_comm_domain import GlobalDomainAttachment, GlobalDomainBuffer, GlobalDomainMember  # noqa: E402

__all__ = [
    "COMM_CONTEXT_ABI",
    "DataType",
    "DeviceMemoryInfo",
    "ExecutionContextRefused",
    "HeapProbeReport",
    "CoreSwimlaneCaptureFailed",
    "CommMarkerCleanupError",
    "RunPreparationRefused",
    "get_element_size",
    "get_dtype_name",
    "MAX_TENSOR_DIMS",
    "MAX_WIRE_TENSOR_DIMS",
    "Tensor",
    "ChipTensor",
    "ChipStorageTaskArgs",
    "TensorArgType",
    "TensorTransfer",
    "TaskArgs",
    "GroupTaskArgs",
    "TaskCompletion",
    "TaskHandle",
    "RemoteAddressSpace",
    "RemoteBufferHandle",
    "RemoteBufferExport",
    "RemoteTensorRef",
    "ArgDirection",
    "CoreCallable",
    "ChipCallable",
    "CallConfig",
    "RuntimeEnv",
    "ChipWorker",
    "arg_direction_name",
    "scalar_to_uint64",
    # Distributed runtime
    "WorkerType",
    "TaskState",
    "ProvenanceTable",
    "PROV_NOT_LIVE",
    "PROV_DESCRIPTOR_MISMATCH",
    "_Worker",
    "MAILBOX_SIZE",
    "MAILBOX_REQUEST_FRAMES",
    "MAILBOX_REQUEST_FRAME_OFFSETS",
    "MAILBOX_RUN_ENTRY_OFFSETS",
    "MAILBOX_RUN_ENTRY_STRIDE",
    "MAILBOX_RUN_ENTRY_TABLE_OFFSET",
    "mailbox_size",
    "mailbox_run_entry_count",
    "MAILBOX_FRAME_SIZE",
    "MAILBOX_OFF_ERROR_MSG",
    "MAILBOX_ERROR_DEFERRED",
    "MAILBOX_ERROR_MSG_SIZE",
    "MAILBOX_STATE_VALUES",
    "MAILBOX_PREPARATION_DISPOSITION_VALUES",
    "MAILBOX_ARGS_CAPACITY",
    "MAILBOX_OFF_TEARDOWN_REPORT",
    "SIMPLER_TEARDOWN_REPORT_BYTES",
    "TEARDOWN_REPORT_SCHEMA",
    "read_args_from_blob",
    # Dynamic CommDomain allocation (orch-only API)
    "CommBufferSpec",
    "ChipDomainContext",
    "CommDomainHandle",
    "CommTeardownDeferred",
    "CommDomainRef",
    "CommDomainMember",
    "GlobalCommDomainHandle",
    "GlobalCommDomainView",
]

COMM_MAX_RANK_NUM = 64


class RemoteAddressSpace(IntEnum):
    """How a remote buffer's bytes are reached.

    ``HOST_INLINE`` carries bytes in the message. ``REMOTE_DEVICE`` names an
    owner allocation. Direct MPI exports a ``REMOTE_WINDOW`` by POSIX shared
    memory name, so the importing rank must share the owner's SHM namespace.
    """

    HOST_INLINE = 1
    REMOTE_DEVICE = 2
    REMOTE_WINDOW = 3
    UB_LDST = 4


_REMOTE_BUFFER_ACCESS_READ = 1 << 0
_REMOTE_BUFFER_ACCESS_WRITE = 1 << 1
_REMOTE_BUFFER_ACCESS_READ_WRITE = _REMOTE_BUFFER_ACCESS_READ | _REMOTE_BUFFER_ACCESS_WRITE
_REMOTE_BUFFER_HANDLE_TOKEN = object()
_REMOTE_BUFFER_EXPORT_TOKEN = object()


class RemoteBufferHandle:
    """A reference to memory on a remote worker.

    Returned by ``Worker.remote_malloc`` (an *owner* handle) or by
    ``Worker.remote_import`` (an *imported* handle, told apart by
    ``is_imported``). The two are not interchangeable: owner handles are freed
    with ``remote_free``, imported ones with ``remote_release_import``.
    Every allocation and import belongs to its creating Worker and session.

    ``RemoteTensorRef.host_inline`` produces a third form, with
    ``address_space`` of ``HOST_INLINE``: it carries its bytes in the message
    and names no remote allocation, so neither release call applies —
    ``remote_free`` rejects it outright and it is never ``is_imported``.

    Construct only through ``Worker`` or ``RemoteTensorRef.host_inline``; the
    constructor is token-guarded.
    """

    __slots__ = (
        "_worker_id",
        "_owner_worker_id",
        "_worker_slot",
        "_owner_slot",
        "_buffer_id",
        "_generation",
        "_import_id",
        "_address_space",
        "_nbytes",
        "_offset",
        "_remote_addr",
        "_rkey_or_token",
        "_ub_ldst_va",
        "_access_flags",
        "_released",
        "_slot_ref_tokens",
        "_import_ref_tokens",
        "_owner_handle_ref",
        "_owner_import_ref_token",
        "__weakref__",
    )

    def __init__(  # noqa: PLR0913
        self,
        *,
        worker_id: int,
        owner_worker_id: int | None = None,
        buffer_id: int,
        generation: int,
        import_id: int = 0,
        address_space: RemoteAddressSpace = RemoteAddressSpace.REMOTE_DEVICE,
        nbytes: int = 0,
        offset: int = 0,
        remote_addr: int = 0,
        rkey_or_token: int = 0,
        ub_ldst_va: int = 0,
        access_flags: int = 3,
        released: bool = False,
        owner_handle_ref: RemoteBufferHandle | None = None,
        owner_import_ref_token: object | None = None,
        _internal_token: object | None = None,
    ) -> None:
        address_space = RemoteAddressSpace(int(address_space))
        if _internal_token is not _REMOTE_BUFFER_HANDLE_TOKEN:
            raise TypeError("RemoteBufferHandle values are returned by Worker.remote_malloc/import")

        self._worker_id = int(worker_id)
        self._owner_worker_id = int(worker_id if owner_worker_id is None else owner_worker_id)
        # Tensor identity and MPI RPCs always address the native slots.
        self._worker_slot = self._worker_id
        self._owner_slot = self._owner_worker_id
        self._buffer_id = int(buffer_id)
        self._generation = int(generation)
        self._import_id = int(import_id)
        self._address_space = address_space
        self._nbytes = int(nbytes)
        self._offset = int(offset)
        self._remote_addr = int(remote_addr)
        self._rkey_or_token = int(rkey_or_token)
        self._ub_ldst_va = int(ub_ldst_va)
        self._access_flags = int(access_flags)
        self._released = bool(released)
        self._slot_ref_tokens: set[object] = set()
        self._import_ref_tokens: set[object] = set()
        self._owner_handle_ref = owner_handle_ref
        self._owner_import_ref_token = owner_import_ref_token

        if self._worker_id < 0:
            raise ValueError("RemoteBufferHandle.worker_id must be non-negative")
        if self._owner_worker_id < 0:
            raise ValueError("RemoteBufferHandle.owner_worker_id must be non-negative")
        if self._buffer_id < 0 or self._generation < 0 or self._import_id < 0:
            raise ValueError("RemoteBufferHandle ids must be non-negative")
        if self._nbytes < 0:
            raise ValueError("RemoteBufferHandle.nbytes must be non-negative")
        if self._offset < 0:
            raise ValueError("RemoteBufferHandle.offset must be non-negative")
        if self._address_space != RemoteAddressSpace.HOST_INLINE and self._buffer_id == 0:
            raise ValueError("RemoteBufferHandle.buffer_id must be non-zero for remote buffers")
        if self._address_space == RemoteAddressSpace.REMOTE_DEVICE and self._worker_id != self._owner_worker_id:
            raise ValueError("REMOTE_DEVICE handles must be consumed on their owner worker")
        if (
            self._address_space in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST)
            and self._import_id == 0
        ):
            raise ValueError("imported remote handles require a non-zero import_id")
        if self._access_flags & ~0x3:
            raise ValueError("RemoteBufferHandle.access_flags contains unknown bits")

    @classmethod
    def _from_remote_allocation(
        cls,
        *,
        worker_id: int,
        buffer_id: int,
        generation: int,
        address_space: RemoteAddressSpace,
        nbytes: int,
        remote_addr: int = 0,
        rkey_or_token: int = 0,
        ub_ldst_va: int = 0,
        released: bool = False,
    ) -> RemoteBufferHandle:
        return cls(
            worker_id=worker_id,
            owner_worker_id=worker_id,
            buffer_id=buffer_id,
            generation=generation,
            import_id=0,
            address_space=address_space,
            nbytes=nbytes,
            offset=0,
            remote_addr=remote_addr,
            rkey_or_token=rkey_or_token,
            ub_ldst_va=ub_ldst_va,
            access_flags=3,
            released=released,
            _internal_token=_REMOTE_BUFFER_HANDLE_TOKEN,
        )

    @classmethod
    def _from_imported_mapping(  # noqa: PLR0913
        cls,
        *,
        worker_id: int,
        owner_worker_id: int,
        buffer_id: int,
        generation: int,
        import_id: int,
        address_space: RemoteAddressSpace,
        nbytes: int,
        offset: int,
        remote_addr: int = 0,
        rkey_or_token: int = 0,
        ub_ldst_va: int = 0,
        access_flags: int = 0,
        released: bool = False,
        owner_handle_ref: RemoteBufferHandle | None = None,
        owner_import_ref_token: object | None = None,
    ) -> RemoteBufferHandle:
        return cls(
            worker_id=worker_id,
            owner_worker_id=owner_worker_id,
            buffer_id=buffer_id,
            generation=generation,
            import_id=import_id,
            address_space=address_space,
            nbytes=nbytes,
            offset=offset,
            remote_addr=remote_addr,
            rkey_or_token=rkey_or_token,
            ub_ldst_va=ub_ldst_va,
            access_flags=access_flags,
            released=released,
            owner_handle_ref=owner_handle_ref,
            owner_import_ref_token=owner_import_ref_token,
            _internal_token=_REMOTE_BUFFER_HANDLE_TOKEN,
        )

    def _tensor_descriptor(self, offset: int, nbytes: int) -> _RemoteTensorDesc:
        """Describe a slice with an offset relative to this allocation or mapping."""
        if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes:
            raise ValueError("remote tensor descriptor exceeds its buffer")
        return _RemoteTensorDesc(
            address_space=self.address_space,
            owner_worker_id=self._owner_slot,
            buffer_id=self._buffer_id,
            generation=self._generation,
            offset=self._offset + offset,
            nbytes=nbytes,
            remote_addr=self._remote_addr,
            rkey_or_token=self._rkey_or_token,
        )

    @property
    def worker_id(self) -> int:
        """Logical ID of the consumer, which is the importer for a mapped window."""
        return self._worker_id

    @property
    def owner_worker_id(self) -> int:
        """Logical ID of the Worker that owns the underlying allocation."""
        return self._owner_worker_id

    @property
    def import_id(self) -> int:
        """Nonzero on an imported handle; ``0`` on an owner handle."""
        return self._import_id

    @property
    def address_space(self) -> RemoteAddressSpace:
        """How these bytes are reached; see ``RemoteAddressSpace``."""
        return self._address_space

    @property
    def nbytes(self) -> int:
        """Size of the allocation in bytes, or of the payload for ``HOST_INLINE``."""
        return self._nbytes

    @property
    def released(self) -> bool:
        """Whether the handle has been freed or released."""
        return self._released

    @property
    def access_flags(self) -> int:
        """Permitted access as a read/write bitmask; an export may only narrow it."""
        return self._access_flags

    @property
    def is_imported(self) -> bool:
        """Whether this came from ``remote_import`` rather than ``remote_malloc``."""
        return self._import_id != 0

    @property
    def _live_slot_refs(self) -> int:
        return len(self._slot_ref_tokens)

    @property
    def _live_import_refs(self) -> int:
        return len(self._import_ref_tokens)

    def _mark_released(self) -> None:
        self._released = True

    def _acquire_slot_ref(self, token: object | None = None) -> object:
        if self._released:
            raise RuntimeError("RemoteBufferHandle has already been released")
        if token is None:
            token = object()
        self._slot_ref_tokens.add(token)
        return token

    def _release_slot_ref(self, token: object | None = None) -> None:
        if token is not None:
            self._slot_ref_tokens.discard(token)
            return
        if not self._slot_ref_tokens:
            raise RuntimeError("RemoteBufferHandle live slot refs underflow")
        self._slot_ref_tokens.pop()

    def _acquire_import_ref(self, token: object | None = None) -> object:
        if self._released:
            raise RuntimeError("RemoteBufferHandle has already been released")
        if token is None:
            token = object()
        self._import_ref_tokens.add(token)
        return token

    def _release_import_ref(self, token: object | None = None) -> None:
        if token is not None:
            self._import_ref_tokens.discard(token)
            return
        if not self._import_ref_tokens:
            raise RuntimeError("RemoteBufferHandle live import refs underflow")
        self._import_ref_tokens.pop()

    def __repr__(self) -> str:
        return (
            "RemoteBufferHandle("
            f"worker_id={self.worker_id}, owner_worker_id={self.owner_worker_id}, "
            f"address_space={self.address_space.name}, nbytes={self.nbytes}, released={self.released})"
        )


class RemoteBufferExport:
    """Opaque descriptor returned by ``Worker.remote_export``.

    The transport fields are intentionally kept private so callers cannot forge
    or log remote keys by accidentally treating the export as a plain dataclass.
    """

    __slots__ = (
        "_owner_worker_id",
        "_buffer_id",
        "_generation",
        "_address_space",
        "_offset",
        "_nbytes",
        "_export_id",
        "_remote_addr",
        "_rkey_or_token",
        "_ub_ldst_va",
        "_access_flags",
        "_transport_profile",
        "_transport_descriptor",
        "_owner_handle",
        "_worker_owner_id",
        "_sealed",
    )

    def __init__(  # noqa: PLR0913
        self,
        *,
        owner_worker_id: int,
        buffer_id: int,
        generation: int,
        address_space: RemoteAddressSpace,
        offset: int,
        nbytes: int,
        export_id: int,
        remote_addr: int,
        rkey_or_token: int,
        ub_ldst_va: int,
        access_flags: int,
        transport_profile: str,
        transport_descriptor: bytes = b"",
        _owner_handle: RemoteBufferHandle | None = None,
        _worker_owner_id: str | None = None,
        _internal_token: object | None = None,
    ) -> None:
        if _internal_token is not _REMOTE_BUFFER_EXPORT_TOKEN:
            raise TypeError("RemoteBufferExport values are returned by Worker.remote_export")
        object.__setattr__(self, "_sealed", False)
        object.__setattr__(self, "_owner_worker_id", int(owner_worker_id))
        object.__setattr__(self, "_buffer_id", int(buffer_id))
        object.__setattr__(self, "_generation", int(generation))
        object.__setattr__(self, "_address_space", RemoteAddressSpace(int(address_space)))
        object.__setattr__(self, "_offset", int(offset))
        object.__setattr__(self, "_nbytes", int(nbytes))
        object.__setattr__(self, "_export_id", int(export_id))
        object.__setattr__(self, "_remote_addr", int(remote_addr))
        object.__setattr__(self, "_rkey_or_token", int(rkey_or_token))
        object.__setattr__(self, "_ub_ldst_va", int(ub_ldst_va))
        object.__setattr__(self, "_access_flags", int(access_flags))
        object.__setattr__(self, "_transport_profile", str(transport_profile))
        object.__setattr__(self, "_transport_descriptor", bytes(transport_descriptor))
        object.__setattr__(self, "_owner_handle", _owner_handle)
        object.__setattr__(self, "_worker_owner_id", None if _worker_owner_id is None else str(_worker_owner_id))

        for name in (
            "_owner_worker_id",
            "_buffer_id",
            "_generation",
            "_offset",
            "_nbytes",
            "_export_id",
            "_remote_addr",
            "_rkey_or_token",
            "_ub_ldst_va",
            "_access_flags",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"RemoteBufferExport.{name[1:]} must be non-negative")
        if self._owner_worker_id < 0 or self._buffer_id == 0 or self._generation == 0 or self._export_id == 0:
            raise ValueError("RemoteBufferExport requires live owner buffer identity and export_id")
        if self._nbytes <= 0:
            raise ValueError("RemoteBufferExport.nbytes must be positive")
        if self._address_space not in (RemoteAddressSpace.REMOTE_WINDOW, RemoteAddressSpace.UB_LDST):
            raise ValueError("RemoteBufferExport address_space must be REMOTE_WINDOW or UB_LDST")
        if self._access_flags == 0 or self._access_flags & ~_REMOTE_BUFFER_ACCESS_READ_WRITE:
            raise ValueError("RemoteBufferExport.access_flags must use read/write bits")
        object.__setattr__(self, "_sealed", True)

    @classmethod
    def _from_remote_export(  # noqa: PLR0913
        cls,
        *,
        owner_worker_id: int,
        buffer_id: int,
        generation: int,
        address_space: RemoteAddressSpace,
        offset: int,
        nbytes: int,
        export_id: int,
        remote_addr: int,
        rkey_or_token: int,
        ub_ldst_va: int,
        access_flags: int,
        transport_profile: str,
        transport_descriptor: bytes = b"",
        _owner_handle: RemoteBufferHandle | None = None,
        worker_owner_id: str | None = None,
    ) -> RemoteBufferExport:
        return cls(
            owner_worker_id=owner_worker_id,
            buffer_id=buffer_id,
            generation=generation,
            address_space=address_space,
            offset=offset,
            nbytes=nbytes,
            export_id=export_id,
            remote_addr=remote_addr,
            rkey_or_token=rkey_or_token,
            ub_ldst_va=ub_ldst_va,
            access_flags=access_flags,
            transport_profile=transport_profile,
            transport_descriptor=transport_descriptor,
            _owner_handle=_owner_handle,
            _worker_owner_id=worker_owner_id,
            _internal_token=_REMOTE_BUFFER_EXPORT_TOKEN,
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("RemoteBufferExport is immutable")
        object.__setattr__(self, name, value)

    @property
    def owner_worker_id(self) -> int:
        """Logical ID of the Worker that owns the exported allocation."""
        return self._owner_worker_id

    @property
    def address_space(self) -> RemoteAddressSpace:
        """How the exported bytes are reached."""
        return self._address_space

    @property
    def offset(self) -> int:
        """Start of the exported range within the owner buffer."""
        return self._offset

    @property
    def nbytes(self) -> int:
        """Length of the exported range in bytes."""
        return self._nbytes

    @property
    def access_flags(self) -> int:
        """Access granted here; a subset of the owner handle's flags."""
        return self._access_flags

    @property
    def transport_profile(self) -> str:
        """Transport this export was minted for."""
        return self._transport_profile

    def __repr__(self) -> str:
        return (
            "RemoteBufferExport("
            f"owner_worker_id={self.owner_worker_id}, address_space={self.address_space.name}, "
            f"offset={self.offset}, nbytes={self.nbytes}, access_flags={self.access_flags}, "
            f"transport_profile={self.transport_profile!r})"
        )


@dataclass(frozen=True)
class _RemoteTensorDesc:
    address_space: RemoteAddressSpace
    owner_worker_id: int = -1
    buffer_id: int = 0
    offset: int = 0
    nbytes: int = 0
    remote_addr: int = 0
    rkey_or_token: int = 0
    generation: int = 0
    inline_payload_offset: int = 0
    inline_payload_len: int = 0
    flags: int = 0


@dataclass(frozen=True)
class _RemoteTensorSidecar:
    present: bool
    desc: _RemoteTensorDesc
    handle: RemoteBufferHandle | None = None


@dataclass(frozen=True)
class _DomainContextBinding:
    owner_instance_id: bytes
    domain_id: int
    generation: int
    domain_rank: int
    scalar_index: int
    domain: CommDomainHandle


@dataclass(frozen=True)
class _RemoteTaskArgsSidecar:
    tensors: tuple[_RemoteTensorSidecar | None, ...] = ()
    inline_payload: bytes = b""
    domain_contexts: tuple[_DomainContextBinding, ...] = ()
    host_socket: int = -1
    host_fds: tuple[int, ...] = ()


@dataclass(frozen=True)
class RemoteTensorRef:
    """A Host tensor argument that lives on, or travels to, a remote worker.

    ``nbytes`` defaults to the byte size of the tensor view. An explicit
    range must cover the view and fit within the handle.
    """

    handle: RemoteBufferHandle
    offset: int = 0
    shape: tuple[int, ...] = ()
    dtype: DataType = DataType.FLOAT32
    nbytes: int | None = None
    inline_payload: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.handle, RemoteBufferHandle):
            raise TypeError("RemoteTensorRef.handle must be a RemoteBufferHandle")
        shape = tuple(int(x) for x in self.shape)
        if any(x < 0 for x in shape):
            raise ValueError("RemoteTensorRef.shape entries must be non-negative")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "offset", int(self.offset))
        if self.offset < 0:
            raise ValueError("RemoteTensorRef.offset must be non-negative")
        view_nbytes = _remote_tensor_nbytes(shape, self.dtype)
        nbytes = view_nbytes if self.nbytes is None else int(self.nbytes)
        object.__setattr__(self, "nbytes", nbytes)
        payload = bytes(self.inline_payload)
        object.__setattr__(self, "inline_payload", payload)
        if nbytes < 0:
            raise ValueError("RemoteTensorRef.nbytes must be non-negative")
        if nbytes < view_nbytes:
            raise ValueError("RemoteTensorRef.nbytes is smaller than the tensor view extent")
        element_size = int(get_element_size(self.dtype))
        if self.offset % element_size or (self.handle._offset + self.offset) % element_size:
            raise ValueError("RemoteTensorRef offset must be aligned within both the window and the allocation")
        if self.handle.address_space == RemoteAddressSpace.HOST_INLINE:
            if len(payload) != nbytes:
                raise ValueError("HOST_INLINE payload length must match RemoteTensorRef.nbytes")
        elif payload:
            raise ValueError("inline_payload is only valid for HOST_INLINE RemoteTensorRef")
        if self.offset + nbytes > self.handle.nbytes:
            raise ValueError("RemoteTensorRef range exceeds RemoteBufferHandle.nbytes")
        if self.handle.released:
            raise ValueError("RemoteTensorRef cannot reference a released RemoteBufferHandle")

    @classmethod
    def host_inline(cls, payload: bytes, *, shape: tuple[int, ...], dtype: DataType) -> RemoteTensorRef:
        """Build a reference whose payload travels inline, naming no remote memory.

        ``payload`` length must equal the byte size implied by ``shape`` and
        ``dtype``, and shape entries must be non-negative.
        """
        data = bytes(payload)
        shape_tuple = tuple(int(x) for x in shape)
        if any(x < 0 for x in shape_tuple):
            raise ValueError("RemoteTensorRef.shape entries must be non-negative")
        expected_nbytes = _remote_tensor_nbytes(shape_tuple, dtype)
        if len(data) != expected_nbytes:
            raise ValueError("HOST_INLINE payload length must match shape*dtype size")
        handle = RemoteBufferHandle(
            worker_id=0,
            owner_worker_id=0,
            buffer_id=0,
            generation=0,
            address_space=RemoteAddressSpace.HOST_INLINE,
            nbytes=expected_nbytes,
            _internal_token=_REMOTE_BUFFER_HANDLE_TOKEN,
        )
        return cls(handle=handle, offset=0, shape=shape_tuple, dtype=dtype, nbytes=expected_nbytes, inline_payload=data)


@dataclass
class _RemoteTaskArgsStorage:
    sidecars: list[_RemoteTensorSidecar | None]
    inline_payload: bytearray
    domain_contexts: list[_DomainContextBinding]


_TASK_ARGS_CLEAR = getattr(TaskArgs.clear, "_simpler_native_fn", TaskArgs.clear)
_TASK_ARGS_SNAPSHOT_FOR_REPLAY = getattr(
    TaskArgs.snapshot_for_replay, "_simpler_native_fn", TaskArgs.snapshot_for_replay
)
# Preserve sidecar tables and lock across importlib.reload() so TaskArgs instances created before
# a reload retain their remote, domain-context, and callable bindings without adding strong refs.
_existing_remote_storage = globals().get("_REMOTE_TASK_ARGS_STORAGE")
_REMOTE_TASK_ARGS_STORAGE: weakref.WeakKeyDictionary[TaskArgs, _RemoteTaskArgsStorage] = (
    _existing_remote_storage if _existing_remote_storage is not None else weakref.WeakKeyDictionary()
)
_existing_remote_lock = globals().get("_REMOTE_TASK_ARGS_STORAGE_LOCK")
_REMOTE_TASK_ARGS_STORAGE_LOCK = _existing_remote_lock if _existing_remote_lock is not None else threading.Lock()
_existing_callable_args = globals().get("_CALLABLE_ARGUMENTS")
_CALLABLE_ARGUMENTS: weakref.WeakKeyDictionary[TaskArgs, list[CallableHandle]] = (
    _existing_callable_args if _existing_callable_args is not None else weakref.WeakKeyDictionary()
)
del _existing_remote_storage, _existing_remote_lock, _existing_callable_args


def _task_args_add_handle(self: TaskArgs, handle: CallableHandle) -> None:
    """Append a program for a scheduler to borrow, independently of tensors and scalars."""
    from .callable_identity import CallableHandle  # noqa: PLC0415

    if not isinstance(handle, CallableHandle):
        raise TypeError("add_handle requires a CallableHandle returned by Worker.register")
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        _CALLABLE_ARGUMENTS.setdefault(self, []).append(handle)


def _task_args_handle(self: TaskArgs, index: int) -> CallableHandle:
    """Return the zero-based program argument in insertion order."""
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("handle index must be an integer")
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        handles = _CALLABLE_ARGUMENTS.get(self)
        if not handles or not 0 <= index < len(handles):
            raise IndexError("handle index out of range")
        return handles[index]


def _callable_arguments(args: TaskArgs) -> tuple[CallableHandle, ...]:
    if args._callable_refs():
        raise ValueError("raw callable references cannot be submitted as TaskArgs")
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        return tuple(_CALLABLE_ARGUMENTS.get(args, ()))


def _require_data_args(args: object) -> None:
    if isinstance(args, TaskArgs) and _callable_arguments(args):
        raise ValueError("L2 and SubWorker tasks cannot receive handle arguments")


def _inline_sidecar_from_ref(storage: _RemoteTaskArgsStorage, ref: RemoteTensorRef) -> _RemoteTensorSidecar:
    assert ref.nbytes is not None
    desc = _RemoteTensorDesc(
        address_space=RemoteAddressSpace.HOST_INLINE,
        owner_worker_id=0,
        nbytes=ref.nbytes,
        inline_payload_offset=len(storage.inline_payload),
        inline_payload_len=len(ref.inline_payload),
    )
    storage.inline_payload.extend(ref.inline_payload)
    return _RemoteTensorSidecar(True, desc)


def _storage_for_remote_task_args(args: TaskArgs) -> _RemoteTaskArgsStorage:
    """``args``' sidecar storage, extended to cover every arg added so far.

    ``sidecars`` is indexed by arg position and covers a prefix of the list: a local arg names no
    remote memory, so it occupies a ``None`` slot, and the positions past the last remote ref carry
    no slot at all. The caller appends this ref's own sidecar after adding its placeholder, so
    padding here is what puts that append at the placeholder's index.
    """
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        storage = _REMOTE_TASK_ARGS_STORAGE.get(args)
        if storage is None:
            storage = _RemoteTaskArgsStorage([], bytearray(), [])
            _REMOTE_TASK_ARGS_STORAGE[args] = storage
        while len(storage.sidecars) < TaskArgs.tensor_count(args):
            storage.sidecars.append(None)
        return storage


def _task_args_add_remote_tensor(
    self: TaskArgs, tensor: Any, tag: TensorArgType, transfer: TensorTransfer | None, no_dep: bool
) -> None:
    """Handle non-``Tensor`` arguments passed to ``TaskArgs.add_tensor``.

    A ``RemoteTensorRef`` adds a placeholder ``Tensor`` and stores the remote descriptor in the sidecar.
    """
    if not isinstance(tensor, RemoteTensorRef):
        raise TypeError(f"TaskArgs.add_tensor requires a Tensor or RemoteTensorRef, got {type(tensor).__name__}")
    if transfer == TensorTransfer.MAP:
        raise ValueError("MAP requires a shared Host FD, which RemoteTensorRef does not carry")
    from .buffer import AddressSpace, remote_sidecar_tensor

    handle = tensor.handle
    inline = handle.address_space == RemoteAddressSpace.HOST_INLINE
    nbytes = tensor.nbytes
    assert nbytes is not None
    non_inline_desc = None if inline else handle._tensor_descriptor(tensor.offset, nbytes)
    placeholder = remote_sidecar_tensor(
        shapes=tuple(int(s) for s in tensor.shape),
        dtype=int(tensor.dtype.value),
        # Overlap checks compare all imports of the same allocation in owner coordinates.
        nbytes=handle._offset + handle.nbytes,
        owner_worker_id=0 if inline else handle._owner_slot,
        buffer_id=0 if inline else int(handle._buffer_id),
        generation=0 if inline else int(handle._generation),
        # REMOTE_DEVICE routes the sidecar to its owner. remote_malloc allocates Host storage.
        address_space=AddressSpace.HOST,
        byte_offset=handle._offset + tensor.offset,
    )
    # Validate weak-key usability and prepare sidecar storage before mutating the native argument
    # list so unhashable TaskArgs subclasses leave native arguments unchanged.
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        storage = _REMOTE_TASK_ARGS_STORAGE.get(self)
        if storage is None:
            storage = _RemoteTaskArgsStorage([], bytearray(), [])
            _REMOTE_TASK_ARGS_STORAGE[self] = storage
            created_storage = True
        else:
            created_storage = False
    # Invoke the native C++ binding directly so TaskArgs subclasses overriding add_tensor are not
    # re-entered with the internal placeholder, and commit sidecars/payload only after native append succeeds.
    try:
        TaskArgs.add_tensor(self, placeholder, tag, transfer=transfer, no_dep=no_dep)
    except BaseException:
        if created_storage:
            with _REMOTE_TASK_ARGS_STORAGE_LOCK:
                if _REMOTE_TASK_ARGS_STORAGE.get(self) is storage and not (
                    storage.sidecars or storage.inline_payload or storage.domain_contexts
                ):
                    _REMOTE_TASK_ARGS_STORAGE.pop(self, None)
        raise
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        target_len = TaskArgs.tensor_count(self) - 1
        while len(storage.sidecars) < target_len:
            storage.sidecars.append(None)
        if non_inline_desc is not None:
            storage.sidecars.append(_RemoteTensorSidecar(True, non_inline_desc, handle))
        else:
            storage.sidecars.append(_inline_sidecar_from_ref(storage, tensor))


def _task_args_clear(self: TaskArgs) -> None:
    _TASK_ARGS_CLEAR(self)
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        _REMOTE_TASK_ARGS_STORAGE.pop(self, None)
        _CALLABLE_ARGUMENTS.pop(self, None)


def _task_args_snapshot_for_replay(self: TaskArgs) -> TaskArgs | None:
    """Copy local argument descriptors or return None for unsupported bindings.

    Keep buffers and resources named by scalars alive until the last replay
    completes. A snapshot does not retain them. Never reuse orch.alloc() or
    worker.alloc_shared_tensor() intermediates across runs, even with FORK_SHM.
    """
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        if self in _REMOTE_TASK_ARGS_STORAGE or self in _CALLABLE_ARGUMENTS:
            return None
        return _TASK_ARGS_SNAPSHOT_FOR_REPLAY(self)


def _task_args_add_domain_context(self: TaskArgs, domain: CommDomainHandle, rank: int) -> None:
    """Append a domain context scalar, resolved on the target chip at submission."""
    if not isinstance(domain, CommDomainHandle):
        raise TypeError("add_domain_context requires a CommDomainHandle")
    domain._require_ready()
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < len(domain.members):
        raise ValueError("domain context rank is outside the domain")
    ref = domain.ref
    binding = _DomainContextBinding(
        ref.owner_instance_id, ref.domain_id, ref.generation, rank, self.scalar_count(), domain
    )
    storage = _storage_for_remote_task_args(self)
    self.add_scalar(0)
    storage.domain_contexts.append(binding)


setattr(_task_args_clear, "_simpler_native_fn", _TASK_ARGS_CLEAR)
setattr(_task_args_snapshot_for_replay, "_simpler_native_fn", _TASK_ARGS_SNAPSHOT_FOR_REPLAY)
_register_remote_add_tensor_hook(_task_args_add_remote_tensor)
TaskArgs.add_handle = _task_args_add_handle
TaskArgs.handle = _task_args_handle
TaskArgs.add_domain_context = _task_args_add_domain_context
TaskArgs.clear = _task_args_clear
TaskArgs.snapshot_for_replay = _task_args_snapshot_for_replay


class GroupTaskArgs(_ti_module.GroupTaskArgs):
    """Argument template for one L3-to-L2 CHIP group.

    Pass this template to ``submit_next_level_group`` in place of a list of
    ``TaskArgs``. The order of ``workers`` determines each member's logical rank.

    Add tensors before scalars and domain contexts. Each scalar slot accepts
    one value or a list/tuple in worker order. The template holds
    descriptor snapshots. Keep their backing storage live through completion.
    """

    def __init__(self) -> None:
        super().__init__()
        self._domains: dict[CommDomainHandle, tuple[int, CommDomainRef]] = {}
        self._domain_lock = threading.Lock()

    def _submission_snapshot(self):
        # Capture the copy-on-write plan and the table its scalar indices address together.
        with self._domain_lock:
            return self._snapshot(), tuple(self._domains.items())

    def add_domain_context(self, domain: CommDomainHandle) -> None:
        """Append the device context belonging to each member's actual worker."""
        if not isinstance(domain, CommDomainHandle):
            raise TypeError("add_domain_context requires a CommDomainHandle")
        domain._require_ready()
        ref = domain.ref
        with self._domain_lock:
            index, _ = self._domains.setdefault(domain, (len(self._domains), ref))
            self._add_domain_index(index)


def _bind_group_domain_slots(plan, domains, workers: list[int], members: list[TaskArgs]) -> None:
    """Bind only the native template's domain slots. An ordinary scalar can also be zero."""
    slots = plan._domain_slots()
    for rank, (target, member) in enumerate(zip(workers, members)):
        storage = _storage_for_remote_task_args(member)
        for scalar_index, domain_index in slots:
            domain, (_, ref) = domains[domain_index]
            domain_rank = domain._domain_ranks.get(target)
            if domain_rank is None:
                raise ValueError(f"GroupTaskArgs rank {rank}, worker {target}: no member in domain {domain.name!r}")
            storage.domain_contexts.append(
                _DomainContextBinding(
                    ref.owner_instance_id, ref.domain_id, ref.generation, domain_rank, scalar_index, domain
                )
            )


def _remote_tensor_nbytes(shape: tuple[int, ...], dtype: DataType) -> int:
    element_count = int(prod(shape)) if shape else 1
    return element_count * int(get_element_size(dtype))


def _empty_remote_sidecar_for(args: TaskArgs) -> _RemoteTaskArgsSidecar:
    return _RemoteTaskArgsSidecar(tuple(None for _ in range(TaskArgs.tensor_count(args))), b"")


def _remote_sidecar_for(args: TaskArgs) -> _RemoteTaskArgsSidecar | None:
    if not _REMOTE_TASK_ARGS_STORAGE:
        return None
    with _REMOTE_TASK_ARGS_STORAGE_LOCK:
        storage = _REMOTE_TASK_ARGS_STORAGE.get(args)
        if storage is None:
            return None
        # The wire form is one slot per arg; local args added after the last remote ref are the
        # tail `sidecars` does not reach. More slots than args is storage for a different arg list.
        missing = TaskArgs.tensor_count(args) - len(storage.sidecars)
        if missing < 0:
            _REMOTE_TASK_ARGS_STORAGE.pop(args, None)
            return None
        tensors = tuple(storage.sidecars) + (None,) * missing
        return _RemoteTaskArgsSidecar(tensors, bytes(storage.inline_payload), tuple(storage.domain_contexts))


def _remote_access_label(flags: int) -> str:
    flags = int(flags)
    if flags == _REMOTE_BUFFER_ACCESS_READ:
        return "read"
    if flags == _REMOTE_BUFFER_ACCESS_WRITE:
        return "write"
    if flags == _REMOTE_BUFFER_ACCESS_READ_WRITE:
        return "readwrite"
    return f"0x{flags:x}"


def _required_remote_access_for_tag(tag: TensorArgType) -> int:
    if tag == TensorArgType.INPUT:
        return _REMOTE_BUFFER_ACCESS_READ
    if tag in (TensorArgType.OUTPUT, TensorArgType.OUTPUT_EXISTING):
        return _REMOTE_BUFFER_ACCESS_WRITE
    if tag == TensorArgType.INOUT:
        return _REMOTE_BUFFER_ACCESS_READ_WRITE
    raise ValueError(f"unsupported TensorArgType for remote tensor: {tag!r}")


def _validate_remote_sidecar_access(args: TaskArgs, remote_sidecar: _RemoteTaskArgsSidecar | None) -> None:
    if remote_sidecar is None:
        return
    tensor_count = int(TaskArgs.tensor_count(args))
    if len(remote_sidecar.tensors) != tensor_count:
        raise ValueError("remote tensor sidecar count does not match TaskArgs tensor count")

    for idx, tensor_sidecar in enumerate(remote_sidecar.tensors):
        if tensor_sidecar is None or not tensor_sidecar.present:
            continue
        tag = args.tag(idx)
        required = _required_remote_access_for_tag(tag)
        desc = tensor_sidecar.desc
        if RemoteAddressSpace(int(desc.address_space)) == RemoteAddressSpace.HOST_INLINE:
            granted = _REMOTE_BUFFER_ACCESS_READ
        else:
            handle = tensor_sidecar.handle
            if not isinstance(handle, RemoteBufferHandle):
                raise TypeError(f"remote tensor {idx} sidecar handle must be a RemoteBufferHandle")
            if handle.released:
                raise ValueError(f"remote tensor {idx} references a released RemoteBufferHandle")
            tensor = args.tensor(idx)
            if desc != handle._tensor_descriptor(tensor.byte_offset - handle._offset, desc.nbytes):
                raise ValueError(f"remote tensor {idx} descriptor differs from its buffer")
            granted = int(handle.access_flags)
        if required & ~granted:
            tag_name = getattr(tag, "name", str(tag))
            raise ValueError(
                f"remote tensor {idx} tag {tag_name} requires {_remote_access_label(required)} access; "
                f"handle grants {_remote_access_label(granted)}"
            )


class _CommWorkspaceStruct(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint64), ("size", ctypes.c_uint64)]


class _CommContextStruct(ctypes.Structure):
    _fields_ = [
        ("rankId", ctypes.c_uint32),
        ("rankNum", ctypes.c_uint32),
        ("winSize", ctypes.c_uint64),
        ("windowsIn", ctypes.c_uint64 * COMM_MAX_RANK_NUM),
        ("windowsOut", ctypes.c_uint64 * COMM_MAX_RANK_NUM),
        ("workspaces", _CommWorkspaceStruct * 4),
    ]


assert ctypes.sizeof(_CommContextStruct) == 1104


def scalar_to_uint64(value) -> int:
    """Convert a scalar value to ``uint64``.

    *value* can be a Python int, float, bool, a numpy integer scalar, an
    ``IntEnum`` member, or a ctypes scalar.

    The accepted ctypes types are the integer widths (``c_int8`` ..
    ``c_uint64``), ``c_float``, ``c_double`` and ``c_bool``, and any subclass
    of one of them. A pointer or character type (``c_void_p``, ``c_char_p``,
    ``c_char``, ``c_wchar``) is refused: its buffer holds an address or a
    character rather than a number a slot can carry.

    A byte-order-qualified variant (``c_uint32.__ctype_be__`` on a
    little-endian host, and its ``__ctype_le__`` counterpart on a big-endian
    one) is also refused. Its bytes are stored in the opposite order, so
    copying them would encode a different number than the same value written
    from orchestration, and ``to_u64`` has no reversed-order form to agree
    with.

    The encoding matches C++ ``to_u64()`` bit for bit, so a slot written from
    Python and one written from orchestration read back identically.

    A ctypes scalar is read at its own width and **zero-extended**, never
    sign-extended: ``c_int8(-1)`` is ``0xFF``, matching ``to_u64(int8_t{-1})``.
    Reading it back with the matching width (``scalar<int8_t>``) still yields
    ``-1``.

    Python float values (and ``numpy.float64``, which is itself a ``float``
    subclass) are converted to IEEE 754 single precision (32-bit) and their
    bit pattern is zero-extended to uint64. This may cause a loss of
    precision. A finite value outside single-precision range (``1e100``)
    raises rather than being stored as an infinity; ``inf`` and ``nan`` pass
    through as themselves. For double precision, use ``ctypes.c_double`` -- a
    bare Python float carries no width, so this is the one encoding that
    cannot align with its C++ counterpart, where ``to_u64(1.5)`` is a double.
    A narrower numpy float (e.g. ``numpy.float32``) is rejected rather than
    silently coerced through ``int()`` -- wrap it in ``float(...)`` first if
    that narrowing is what you want.

    An integer outside the 64-bit two's-complement range raises rather than
    truncating to its low 64 bits.
    """
    return _native_scalar_to_uint64(value)


@dataclass
class CommBufferSpec:
    """A named slice of the per-rank communicator window.

    Buffers are placed sequentially inside the window in declaration order,
    without implicit padding. ``nbytes`` is the caller-padded physical size
    and must be a positive multiple of 64 bytes. ``count`` may describe a
    smaller logical extent. ``window_size`` must cover all physical sizes
    and must also be a multiple of 64 bytes.
    The ``CommDomainHandle.contexts[chip_idx].buffers`` dict returned by
    ``Orchestrator.allocate_domain`` is keyed by ``CommBufferSpec.name``.
    """

    name: str
    dtype: str
    count: int
    nbytes: int
    load_from_host: bool = False
    store_to_host: bool = False


@dataclass
class ChipDomainContext:
    """Per-domain view handed to a chip worker: its rank within the domain and
    the local slice of the symmetric window.
    """

    name: str
    domain_rank: int
    domain_size: int
    device_ctx: int
    local_window_base: int
    actual_window_size: int
    # Named slices for this chip only. The controller sees a Host mapping, a mailbox
    # VMM_WINDOW descriptor or an MPI REMOTE_SIDECAR reference to a chip-owned window.
    buffers: dict[str, Buffer]


CommDomainMember = GlobalDomainMember


class _DomainReleaseAttempt:
    """One in-flight domain release attempt with its own immutable completion outcome."""

    __slots__ = ("done", "join_interrupt", "outcome", "owner_thread_id")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.outcome: BaseException | None = None
        self.owner_thread_id = threading.get_ident()
        self.join_interrupt: KeyboardInterrupt | None = None


class CommDomainHandle:
    """User-facing handle for one dynamically-allocated CommDomain.

    Returned by the L3/L4 ``Orchestrator.allocate_domain(...)`` API.  Acts as a context
    manager: ``with`` exit *marks* the handle for release and prevents
    further use; the actual backend free runs **after** ``Worker.run`` has
    drained any tasks the orch function submitted using this domain.  This
    is required because ``submit_*`` only enqueues to the DAG — freeing
    before drain would create a use-after-free on the chip side.

    Lifecycle states::

        live           — allocated, indexable, can be passed to submit_*
        released       — release() called; further indexing raises;
                          backend memory still alive until Worker.run drain
        freed          — physical reclamation has been confirmed

    Most users only see ``released``; the ``live → released`` transition
    happens at ``with`` exit (or explicit ``release()``), and the
    ``released → freed`` transition is the runtime's job at end-of-run.

    Callers must treat handle attributes and context/buffer mappings as read-only
    metadata. Reassignment is unsupported; configure through allocation arguments
    and end ownership through ``release()``. Buffer contents remain writable.
    Tensor submissions register domain use in the current run, including cached
    Tensors. Scalar-only use requires explicit lookup. Failed or unconfirmed
    reclamation remains tracked and reported with ``freed=False``. Retained
    handles may be inspected and released serially after run completion.
    """

    __slots__ = (
        "name",
        "workers",
        "contexts",
        "_window_views",
        "allocation_id",
        "_global",
        "_domain_size",
        "_allocation_pending",
        "_initializing",
        "_initialization_failed",
        "_domain_ranks",
        "_worker_slots",
        "_node_slots",
        "_borrowed",
        "_release_fn",
        "_run_use_lock",
        "_run_uses",
        "_release_scope",
        "_use_fn",
        "_released",
        "_release_deferred",
        "_release_state_cv",
        "_release_state_epoch",
        "_active_release_attempt",
        "_release_complete",
        "_freed",
        "members",
        "buffers",
        "domain_id",
        "generation",
        "mapping_size",
        "retain_after_run",
        "attachments",
        "_config",
        "_ref",
        "requested_window_size",
        "memory_source",
        "_host_mappings",
        "_backend_release",
        "_fabric_windows",
        "_ccu_register_fn",
        "_ccu_registrations",
        "_ccu_registration_lock",
        "_ccu_registration_failed",
    )

    def __init__(  # noqa: PLR0913 -- preserve the L3 and legacy L4 constructor keywords
        self,
        *,
        name: str,
        workers: tuple[int, ...] = (),
        contexts: dict[int, ChipDomainContext] | None = None,
        allocation_id: int = 0,
        _release_fn,
        members: tuple[GlobalDomainMember, ...] = (),
        buffers: tuple[GlobalDomainBuffer, ...] = (),
        domain_id: int | None = None,
        generation: int = 1,
        mapping_size: int = 0,
        retain_after_run: bool = False,
        attachments: tuple[GlobalDomainAttachment, ...] = (),
        _domain_size: int | None = None,
        _domain_ranks: dict[int, int] | None = None,
        ref: CommDomainRef | None = None,
        requested_window_size: int | None = None,
        memory_source: AddressSpace = AddressSpace.DEVICE,
        _release_scope: Callable[[CommDomainHandle], contextlib.AbstractContextManager] = contextlib.nullcontext,
        _use_fn: Callable[[CommDomainHandle], None] | None = None,
    ) -> None:
        self.name = name
        self.memory_source = memory_source
        self._host_mappings = []
        self._backend_release = None
        self._fabric_windows: tuple[tuple[bytes, int, int], ...] = ()
        self._ccu_register_fn = None
        self._ccu_registrations = {}
        self._ccu_registration_lock = threading.RLock()
        self._ccu_registration_failed = False
        # Cleanup and dispatch keep the backend routes even when the public member IDs are sparse.
        self._node_slots = tuple(member.node_worker_id for member in members)
        self._worker_slots = self.workers = tuple(workers)
        self.contexts: dict[int, ChipDomainContext] = dict(contexts or {})
        self._window_views: dict[str, tuple[tuple[tuple[int, ...], tuple[int, ...], DataType], tuple[Tensor, ...]]] = {}
        self.allocation_id = int(allocation_id)
        self._global = domain_id is not None
        self._allocation_pending = False
        self._initializing = False
        self._initialization_failed = False
        self._domain_size = len(self.workers) if _domain_size is None else int(_domain_size)
        self._domain_ranks = (
            {worker: rank for rank, worker in enumerate(self.workers)} if _domain_ranks is None else dict(_domain_ranks)
        )
        self._run_use_lock = threading.RLock()
        self._run_uses: dict[int, Any] = {}
        self._borrowed = _release_fn is None
        self._release_fn = _release_fn
        self._release_scope = _release_scope
        self._use_fn = _use_fn
        self.members = tuple(members)
        self.buffers = tuple(buffers)
        self.domain_id = self.allocation_id if domain_id is None else int(domain_id)
        self.generation = int(generation)
        self.mapping_size = int(mapping_size)
        self.retain_after_run = bool(retain_after_run)
        self.attachments = tuple(attachments)
        self._config = None
        self._released = False
        self._release_deferred = False
        self._release_state_cv = threading.Condition()
        self._release_state_epoch = 0
        self._active_release_attempt: _DomainReleaseAttempt | None = None
        self._release_complete = False
        self._freed = False
        self._ref = ref
        self.requested_window_size = self.mapping_size if requested_window_size is None else int(requested_window_size)

    def get_or_register_ccu(self, callable_handle: CallableHandle, *, ccu_id: int, worker: int):
        """Register a kernel on a domain member without launching it.

        ``worker`` is the L2 Worker ID used for submission, not a logical domain
        rank. Repeating the same registration returns the cached handle.
        """
        self._require_ready()
        if self._ccu_register_fn is None:
            raise RuntimeError("CCU registration requires an owned L3 domain")
        return self._ccu_register_fn(self, callable_handle, ccu_id=ccu_id, worker=worker)

    def __getitem__(self, chip_idx: int) -> ChipDomainContext:
        self._require_live()
        return self.contexts[chip_idx]

    def device_context(self, worker: int, *, workspace_engines=()) -> int:
        """Return a live context requiring the named communication engines.

        Engine selection is immutable for the domain's lifetime. SDMA domains
        use the Worker's workspace with the domain's peer mappings.
        This method records scalar-only context use in the orchestration run.
        """
        self._require_ready()
        context = self[worker]
        required = normalize_workspace_engines(workspace_engines)
        initialized = self._config.workspace_engines if self._config is not None else ()
        for engine in required:
            if engine not in initialized:
                raise ValueError(
                    f"domain {self.name!r}: {engine} workspace is not initialized; "
                    f"request workspace_engines={required!r} when allocating the domain"
                )
        if context.device_ctx == 0:
            raise RuntimeError(f"domain {self.name!r}: device context is null")
        if self._use_fn is not None:
            self._use_fn(self)
        return context.device_ctx

    def _require_ready(self) -> None:
        self._require_live()
        if self._initializing:
            raise RuntimeError(f"CommDomainHandle({self.name!r}) is initializing")

    def _require_live(self) -> None:
        if self._initialization_failed:
            raise RuntimeError(f"CommDomainHandle({self.name!r}) initialization failed")
        if self._released:
            raise RuntimeError(f"CommDomainHandle({self.name!r}) is already released")

    def member(self, domain_rank: int) -> GlobalDomainMember:
        """Return rank-ordered topology and ordinary Buffer slices."""
        self._require_live()
        rank = int(domain_rank)
        if rank < 0 or rank >= len(self.members):
            raise IndexError(f"domain rank {rank} is out of range")
        return self.members[rank]

    def local_context(self, domain_rank: int) -> ChipDomainContext:
        """Return this creator's local chip mapping; L4 creators hold no such mappings."""
        member = self.member(domain_rank)
        context = self[member.local_worker_id]
        if context.domain_rank != member.domain_rank:
            raise KeyError(f"domain rank {domain_rank} is not mapped on this node")
        return context

    @property
    def ref(self) -> CommDomainRef:
        """Return identity; scalar-only use still requires owner lookup in each run."""
        self._require_live()
        if self._ref is None:
            raise RuntimeError("domain has no exported reference")
        return self._ref

    @property
    def borrowed(self) -> bool:
        return self._borrowed

    def buffer_range(self, name: str) -> tuple[int, int]:
        self._require_live()
        offset = 0
        for buffer in self.buffers:
            if buffer.name == name:
                return offset, buffer.nbytes
            offset += buffer.nbytes
        raise KeyError(f"domain {self.name!r} has no buffer {name!r}")

    @property
    def released(self) -> bool:
        """True once release has been accepted (including ``with`` exit).

        The Worker keeps the window alive for all accepted uses. Check
        ``freed`` to confirm physical reclamation.
        A release refused because of live Host CPU exports leaves this false.
        """
        return self._released

    @property
    def freed(self) -> bool:
        """True once the Worker confirms physical reclamation.

        All accepted uses must reach their fences first. An ``orch_fn`` will
        never observe ``True`` for a handle it released within the same run.
        """
        return self._freed

    def _mark_freed(self) -> None:
        with self._release_state_cv:
            self._freed = True
            self._release_complete = True
            self._release_deferred = False
            self._release_state_epoch += 1

    def _mark_release_deferred(self) -> None:
        with self._release_state_cv:
            self._release_complete = False
            self._release_deferred = True
            self._release_state_epoch += 1

    def _mark_release_terminal(self) -> None:
        with self._release_state_cv:
            self._release_complete = True
            self._release_deferred = False
            self._release_state_epoch += 1

    def _finish_release_attempt(
        self,
        attempt: _DomainReleaseAttempt,
        outcome: BaseException | None,
        entered_backend: bool,
        prev_deferred: bool,
        start_epoch: int,
    ) -> None:
        interrupt: BaseException | None = None
        published = False
        while True:
            try:
                with self._release_state_cv:
                    if self._active_release_attempt is not attempt:
                        return
                    if not published:
                        attempt.outcome = outcome
                        if outcome is None:
                            if self._release_state_epoch == start_epoch:
                                self._release_complete = True
                                self._release_deferred = False
                                self._release_state_epoch += 1
                        elif isinstance(outcome, CommTeardownDeferred):
                            self._release_complete = False
                            self._release_deferred = True
                            self._release_state_epoch += 1
                        else:
                            self._release_complete = entered_backend
                            self._release_deferred = prev_deferred if not entered_backend else False
                            self._release_state_epoch += 1
                        published = True
                    attempt.done.set()
                    self._active_release_attempt = None
                break
            except BaseException as exc:  # noqa: BLE001 -- preserve async interrupt while finishing publication
                interrupt = exc
        if interrupt is not None:
            raise interrupt

    def release(self) -> None:
        """Mark this handle for collective release.

        Coordinate release across threads sharing the owning handle. Even
        outside a callback, release can return with ``released=True`` and
        ``freed=False`` while accepted runs still use the window. Wait for
        those runs with ``RunHandle.result()`` and check ``freed``. With all
        uses retired, a first successful release frees the window synchronously.

        Host CPU arrays and memoryviews must be dropped first. Live exports
        raise ``BufferError`` without marking the domain released; retry after
        dropping them. Accepted release prevents new CPU exports immediately.

        Once release is accepted, indexing raises and the handle cannot be
        used for new submissions. If all ranks defer release
        (``CommTeardownDeferred``), views stay revoked; retry ``release()`` or
        ``worker.close()`` after active uses retire. Repeated ``release()``
        does not drain pending runs or retry a terminal cleanup failure.
        The Worker tracks unconfirmed cleanup for ``Worker.close()``.
        """
        if self._initializing:
            raise RuntimeError("cannot release a domain from its initializer")
        if self.borrowed:
            raise RuntimeError("borrowed domain handles cannot release their owner")
        with self._release_state_cv:
            if self._freed or (self._release_complete and not self._release_deferred):
                return
            active = self._active_release_attempt
        if active is not None:
            active.done.wait()
            if active.outcome is not None:
                raise active.outcome
            return
        attempt: _DomainReleaseAttempt | None = None
        joined: _DomainReleaseAttempt | None = None
        prev_deferred = False
        start_epoch = 0
        outcome: BaseException | None = None
        entered_backend = False
        with self._release_scope(self):
            try:
                with self._release_state_cv:
                    if self._freed or (self._release_complete and not self._release_deferred):
                        return
                    if self._active_release_attempt is not None:
                        joined = self._active_release_attempt
                    else:
                        prev_deferred = self._release_deferred
                        start_epoch = self._release_state_epoch
                        attempt = _DomainReleaseAttempt()
                        self._active_release_attempt = attempt
                if joined is None:
                    assert attempt is not None
                    seal_host_mappings(self._host_mappings)
                    self._released = True
                    assert self._release_fn is not None
                    entered_backend = True
                    self._release_fn(self)
                    return
            except BaseException as exc:  # noqa: BLE001
                outcome = exc
                if isinstance(exc, CommTeardownDeferred) and attempt is not None and attempt.join_interrupt is not None:
                    raise attempt.join_interrupt from exc
                raise
            finally:
                if attempt is not None:
                    self._finish_release_attempt(attempt, outcome, entered_backend, prev_deferred, start_epoch)
        joined.done.wait()
        if joined.outcome is not None:
            raise joined.outcome
        return

    def __enter__(self) -> CommDomainHandle:
        if self.borrowed:
            raise RuntimeError("borrowed domain handles cannot own a with scope")
        self._require_live()
        return self

    def __exit__(self, *_):
        self.release()

    def __repr__(self) -> str:
        if self._freed:
            state = "freed"
        elif self._released:
            state = "released-pending-free"
        else:
            state = "live"
        return f"CommDomainHandle(name={self.name!r}, workers={self.workers}, {state})"


# The legacy L4 spelling denotes the same owning handle type.
GlobalCommDomainHandle = CommDomainHandle


class GlobalCommDomainView:
    """L3-local imported view and its receiving-node attachment row."""

    __slots__ = (
        "_committed",
        "attachments",
        "contexts",
        "domain_id",
        "generation",
        "mapping_size",
        "members",
        "name",
    )

    def __init__(
        self,
        *,
        name: str,
        members: tuple[GlobalDomainMember, ...],
        contexts: dict[int, ChipDomainContext],
        domain_id: int,
        generation: int,
        mapping_size: int,
        attachments: tuple[GlobalDomainAttachment, ...] = (),
    ) -> None:
        self.name = str(name)
        self.members = tuple(members)
        self.attachments = tuple(attachments)
        self.contexts = dict(contexts)
        self.domain_id = int(domain_id)
        self.generation = int(generation)
        self.mapping_size = int(mapping_size)
        self._committed = False

    def __getitem__(self, local_worker_id: int) -> ChipDomainContext:
        if not self._committed:
            raise RuntimeError(f"GlobalCommDomainView({self.name!r}) is not committed")
        return self.contexts[int(local_worker_id)]

    @property
    def committed(self) -> bool:
        return self._committed


_HOST_LOG_SESSION_OWNER_PID = os.getpid()
_HOST_LOG_SESSION_DIRECTORY = Path(tempfile.gettempdir()) / (
    f"simpler-host-logs-{_HOST_LOG_SESSION_OWNER_PID}-{uuid.uuid4().hex}"
)


def _bind_host_log_session_directory() -> str:
    """Bind the process tree to one log directory that outlives every capture."""
    bound = _native_host_log_directory()
    if bound:
        return str(bound)
    _HOST_LOG_SESSION_DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    _native_set_host_log_directory(str(_HOST_LOG_SESSION_DIRECTORY))
    bound = _native_host_log_directory()
    if not bound:
        raise RuntimeError(f"cannot bind simpler Host log directory {_HOST_LOG_SESSION_DIRECTORY}")
    return str(bound)


def _cleanup_host_log_session_directory() -> None:
    """Remove the transient spool at normal owner-process exit."""
    if os.getpid() != _HOST_LOG_SESSION_OWNER_PID:
        return
    with contextlib.suppress(BaseException):
        _native_flush_host_log(1000)
    with contextlib.suppress(OSError):
        shutil.rmtree(_HOST_LOG_SESSION_DIRECTORY)


atexit.register(_cleanup_host_log_session_directory)


def _initialize_host_log(log_level: int | None = None, *, defer_writer: bool = False) -> None:
    """Seed host-log state, optionally leaving its writer stopped for local forks.

    Also points the Python `simpler` logger at that same host logger, so the two
    stop being separate logging systems that agree only on a threshold. This is
    the right moment for it: the extension is loaded by definition here, whereas
    installing the handler at import time would put the extension on the import
    path of the logging surface.
    """
    from . import _log  # noqa: PLC0415

    if log_level is None:
        log_level = _log.get_current_config()
    if int(log_level) not in (10, 20, 25, 30, 40, 60):
        raise ValueError(f"unsupported simpler log threshold: {log_level}")
    if not _native_initialize_host_log(int(log_level), bool(defer_writer)):
        raise RuntimeError(f"cannot initialize simpler host logging at threshold {log_level}")
    _log.attach_unified_log_handler(_native_emit_host_log, _native_host_log_directory)


def _start_host_log_writer() -> None:
    """Start the process-owned writer after the process's final local fork."""
    if not _native_start_host_log_writer():
        raise RuntimeError("cannot start simpler host-log writer")


def _flush_host_log(timeout_ms: int = 1000) -> bool:
    """Wait boundedly for this process's accepted host-log records."""
    return bool(_native_flush_host_log(int(timeout_ms)))


def _host_log_dropped_records() -> int:
    """Return the process-owned sink's explicit loss counter."""
    return int(_native_host_log_dropped_records())


def _host_log_pending_records() -> int:
    """Return accepted records that the process writer has not completed."""
    return int(_native_host_log_pending_records())


def _flush_host_log_or_warn(context: str, timeout_ms: int = 1000) -> bool:
    """Flush boundedly and make a timeout or logger failure observable."""
    try:
        flushed = _flush_host_log(timeout_ms)
    except BaseException as flush_error:  # noqa: BLE001
        # The native logger is the failed component, so stderr is the only
        # non-recursive diagnostic path left during teardown.
        with contextlib.suppress(BaseException):
            sys.stderr.write(f"WARNING: host-log flush failed during {context}: {flush_error}\n")
        return False
    if flushed:
        return True

    try:
        pending: int | str = _host_log_pending_records()
    except BaseException:  # noqa: BLE001
        pending = "unknown"
    try:
        dropped: int | str = _host_log_dropped_records()
    except BaseException:  # noqa: BLE001
        dropped = "unknown"
    with contextlib.suppress(BaseException):
        sys.stderr.write(
            f"WARNING: host-log flush timed out after {timeout_ms} ms during {context}; "
            f"pending_records={pending}, dropped_records={dropped}; accepted records may be lost.\n"
        )
    return False


def _resolve_collect_across_runs(collect_across_runs: bool | None, dfx_session: bool | None) -> bool:
    """One value from the canonical name and the name the option shipped under.

    `None` is "not given" for both, which is what makes the two spellings
    symmetric: either one alone decides, giving both different values is an
    error rather than a silent winner, and giving neither leaves the option off.
    """
    if dfx_session is None:
        return bool(collect_across_runs)
    if collect_across_runs is not None and bool(collect_across_runs) != bool(dfx_session):
        raise ValueError(
            f"collect_across_runs={collect_across_runs!r} and dfx_session={dfx_session!r} disagree; pass one of them"
        )
    return bool(dfx_session)


# One 64 KiB mailbox table holds the run identities and in-flight handoffs.
# The device allocates storage on demand as these identities are leased.
_AUTOMATIC_IDENTITY_DIRECTORY_SETS = (64 * 1024) // MAILBOX_RUN_ENTRY_STRIDE - MAILBOX_REQUEST_FRAMES


def _initialize_chip_runtime(  # noqa: PLR0913 -- explicit binary, workspace and environment options initialize one native owner
    impl: _ChipWorker,
    device_id: int,
    bins: RuntimeBinaries,
    *,
    log_level: int | None = None,
    runtime_env: RuntimeEnv | None = None,
    collect_across_runs: bool = False,
    workspace_budget_bytes: int = 0,
    manage_workspace: bool = False,
    automatic_admission: bool = False,
    borrowed_context_generation: int | None = None,
    disable_pgo: bool = False,
) -> bool:
    """Bind one native chip runtime from binary paths and initialize its host logger.

    The caller owns lifecycle admission, callable slots and cleanup after failure.
    """
    _initialize_host_log(log_level)
    dispatcher_path = getattr(bins, "dispatcher_path", None)
    sim_context_path = getattr(bins, "sim_context_path", None)
    sdma_warmup_path = getattr(bins, "sdma_warmup_path", None)
    init_options: dict[str, Any] = {}
    if disable_pgo:
        init_options["disable_pgo"] = True
    if borrowed_context_generation is not None:
        init_options["borrowed_context_generation"] = borrowed_context_generation
        # Borrowed bootstrap takes no Program-owned SDMA warmup ELF.
        sdma_warmup_path = None
    required_a5_calendar_host_contract = getattr(bins, "a5_calendar_host_contract_version", None)
    if required_a5_calendar_host_contract is not None:
        init_options["required_a5_calendar_host_contract"] = int(required_a5_calendar_host_contract)
    # C++ retains libcpu_sim_context.so in the sim process registry. Sim has
    # no dispatcher; onboard bootstrap consumes its actual binary path.
    impl.init(
        str(bins.host_path),
        "" if bins.aicpu_path is None else str(bins.aicpu_path),
        str(bins.aicore_path),
        "" if dispatcher_path is None else str(dispatcher_path),
        int(device_id),
        runtime_env,
        "" if sim_context_path is None else str(sim_context_path),
        "" if sdma_warmup_path is None else str(sdma_warmup_path),
        bool(collect_across_runs),
        int(workspace_budget_bytes),
        bool(manage_workspace),
        _AUTOMATIC_IDENTITY_DIRECTORY_SETS if automatic_admission else 0,
        **init_options,
    )
    # The runtime installs its workspace owner during init. Only endpoints
    # that can measure their resources publish updates to the orchestrator.
    return automatic_admission and bool(impl.automatic_admission)


class ChipWorker:
    """Unified execution interface wrapping the host runtime C API.

    The runtime library and target device are bound once via init() and
    cannot be changed.
    Public dispatch uses opaque ``CallableHandle`` values. Integer execution
    slots are private to this wrapper and the runtime ABI.

    Usage::

        worker = ChipWorker()
        worker.init(device_id=0, bins=bins)
        handle = worker.register_callable(chip_callable)
        worker.run(handle, args=orch_args, config=CallConfig())
        worker.unregister_callable(handle)
        worker.finalize()
    """

    def __init__(self):
        self._impl = _ChipWorker()
        self._owner_id = uuid.uuid4().hex
        self._lifecycle_lock = threading.Lock()
        self._init_owner_thread: threading.Thread | None = None
        self._init_in_progress = False
        self._registry_lock = threading.Lock()
        self._callable_registry: dict[int, ChipCallable] = {}
        self._identity_registry: dict[bytes, Any] = {}
        self._live_handles: dict[int, bytes] = {}
        self._next_handle_id = 0
        self._run_lock = threading.Lock()
        self._argument_imports: ImportRegistry | None = None

    def init(  # noqa: PLR0913 -- one-time configuration for this chip context
        self,
        device_id: int,
        # Structurally typed: any object exposing the *_path attributes below.
        # Not RuntimeBinaries — that lives in simpler_setup, which this package
        # must not depend on.
        bins: Any,
        log_level: int | None = None,
        runtime_env: RuntimeEnv | None = None,
        *,
        collect_across_runs: bool | None = None,
        dfx_session: bool | None = None,
        workspace_budget_bytes: int = 0,
        manage_workspace: bool = False,
        disable_pgo: bool = False,
    ):
        """Attach the calling thread to ``device_id``, load the host runtime
        library, and cache platform binaries.

        Can only be called once — the runtime and device cannot be changed
        after init.

        Seeds the extension-owned HostLogger state before C++ loads any
        consumer. Each consumer contains its own logger implementation and
        receives that state pointer during module init. On sim, C++ retains
        libcpu_sim_context.so in a process-wide RTLD_GLOBAL registry so
        host_runtime.so can resolve the PTO simulator hooks.

        Args:
            device_id: NPU device ID to attach the calling thread to.
            bins: A `simpler_setup.runtime_builder.RuntimeBinaries` (or any
                object exposing host_path / aicpu_path / aicore_path /
                sim_context_path / dispatcher_path / sdma_warmup_path, plus
                optional ``a5_calendar_host_contract_version``).
                ``dispatcher_path`` is required for onboard platforms and
                ignored on sim (set to None). ``sdma_warmup_path`` is optional
                everywhere: without it the first TPREFETCH_ASYNC pays the cold
                SDMA control path instead of init absorbing it.
            log_level: Threshold (10=DEBUG, 20=INFO, 25=TIMING, 30=WARN,
                40=ERROR, 60=NUL). Defaults to a snapshot of the simpler
                logger via `_log.get_current_config()`.
            runtime_env: Runtime capacities copied at initialization. The worker
                provisions storage as needed within the declared capacities.
            workspace_budget_bytes: Finite byte budget for this context's
                workspace regions — the per-slot retained temporary buffer and
                the three pooled arena regions. 0 (the default) enforces no
                budget; it does not decide whether those regions have an owner,
                which the onboard program init entry gives them for every
                caller. A non-zero value on a module without workspace support
                raises rather than running unmanaged.
                Partial accounting: external tensors, run-result and
                diagnostics regions, code and device ELF, RTS and provider
                memory are outside it, so it is not a device-wide ceiling.
            manage_workspace: Accepted and ignored. Those same four regions are
                put under one owner by the onboard program init entry, for
                every caller, so nothing has to request it: a superseded
                generation is released once its last consumer retires rather
                than when its replacement is published, a failed growth leaves
                the previous plan installed, and a failed release is recorded
                instead of discarded. Kept so existing callers keep working. A
                simulated backend manages no device workspace and is
                unchanged.
            collect_across_runs: Let a run's records outlive its own boundary,
                so the sealing and the file write happen while the next run
                executes instead of at the boundary. Off when neither this nor
                `dfx_session` is given, and off means today's behaviour in
                every respect — including that a run's swimlane file exists
                when its `run()` returns.

                Every collection level is served, orchestrator phases (level 4)
                included: each run's phases go to its own background file.
                The level a collector serves is the one its device pools were
                built for — the first collected run's, or the first run after a
                shape change rebuilt them — so a device-orchestrated run that
                would need an orchestrator pool an earlier, lower level did not
                build is refused before anything is allocated, leaving every
                earlier run's records intact. Profile at the level you want from
                the first collected run.

                `run()` returning does not mean that run's diagnostic files are
                complete: the sealing and the write it moved off the boundary
                may still be in flight. `flush_diagnostics()` returning is the
                statement that every artifact its enabled collectors promised up
                to that point is published, and it raises rather than returns
                over one of those that is missing. So wait for every run, then
                flush, then read what each collector promises — the swimlane,
                the args dump, scope stats, `deps.json`, PMU's CSV.

                What a collector promises is its own rule rather than a file per
                run: a PMU run proved to have produced no records writes no
                `pmu.csv` and is still a success, so an absent file is not by
                itself a failure. `Worker.flush_diagnostics` carries each
                collector's rule. `deps.json` on `host_build_graph` is a further
                step removed from the run, because the graph is built during
                `submit`: the file describes what was going to execute, and can
                be published for a run that never launched or that later failed
                on the device.

                Device collectors share `recording_N/execution_M/` under the
                output prefix. Args Dump finishes writing the payload in the
                background before publishing `args_dump/args_dump.json`.
                Read the published manifest's `bin_file` field to locate the
                optional `args.bin` in the same directory.
                Reusing a prefix preserves earlier executions. A run that dies
                without an observed device fence cannot be recovered on this
                path. See docs/dfx/args-dump.md for the default path.
            dfx_session: The name this option shipped under, accepted as an
                alias. Giving both spellings different values is an error.
            disable_pgo: Defaults to False. Set True to bypass online Calendar
                PGO for A5 host_build_graph. Other runtimes reject True.
                Temporary DFX option for cache investigation. Its use is
                discouraged in production releases.

        For tests that need to drive the binding directly with arbitrary path
        strings (e.g. to assert dlopen failure on `/nonexistent/foo.so`), call
        `_ChipWorker.init(...)` from `_task_interface` instead of going
        through this wrapper.
        """
        if not isinstance(disable_pgo, bool):
            raise TypeError("disable_pgo must be a bool")
        if runtime_env is not None:
            snapshot = RuntimeEnv(runtime_env)
            snapshot.validate()
            runtime_env = snapshot
        with self._lifecycle_lock:
            if self._init_in_progress:
                raise RuntimeError("ChipWorker.init() is already in progress")
            if self._impl.initialized:
                raise RuntimeError("ChipWorker is already initialized")
            self._init_owner_thread = threading.current_thread()
            self._init_in_progress = True

        try:
            _initialize_chip_runtime(
                self._impl,
                device_id,
                bins,
                log_level=log_level,
                runtime_env=runtime_env,
                collect_across_runs=_resolve_collect_across_runs(collect_across_runs, dfx_session),
                workspace_budget_bytes=workspace_budget_bytes,
                manage_workspace=manage_workspace,
                automatic_admission=getattr(bins, "dispatcher_path", None) is not None,
                disable_pgo=disable_pgo,
            )
            for slot_id, callable_obj in list(self._callable_registry.items()):
                self._impl.register_callable(int(slot_id), callable_obj)
        finally:
            with self._lifecycle_lock:
                self._init_in_progress = False

    def flush_diagnostics(self, timeout_ms: int = 30000) -> None:
        """Publish every diagnostic run this chip has closed.

        A no-op unless `init(collect_across_runs=True)` let runs be retained.
        Raises RuntimeError when a run that was promised a file did not get
        one; a published partial carries its verdict in the file and is not a
        failure.
        """
        self._impl.flush_diagnostics(int(timeout_ms))

    def finalize(self):
        """Tear down everything: device resources and runtime library.

        Terminal operation — the object cannot be reused after this.
        """
        with self._run_lock:
            with self._lifecycle_lock:
                owner = self._init_owner_thread
                if owner is not None and owner is not threading.current_thread():
                    raise RuntimeError("ChipWorker.finalize() must run on the thread that called ChipWorker.init()")
                if self._init_in_progress:
                    raise RuntimeError("ChipWorker.finalize() cannot run while ChipWorker.init() is in progress")
            try:
                self._impl.finalize()
            except BaseException:
                # The registries name what the native side still holds. A teardown
                # that did not complete leaves those resources alive, so dropping
                # the registries would hide them from a retry and from the caller.
                _flush_host_log_or_warn("ChipWorker.finalize()")
                raise
            self._close_argument_imports()
            _flush_host_log_or_warn("ChipWorker.finalize()")
            with self._registry_lock:
                self._callable_registry.clear()
                self._identity_registry.clear()
                self._live_handles.clear()

    def _allocate_slot_locked(self) -> int:
        for slot_id in range(MAX_REGISTERED_CALLABLE_IDS):
            if slot_id not in self._callable_registry:
                return slot_id
        raise RuntimeError(
            "ChipWorker.register_callable: callable capacity exhausted "
            f"(MAX_REGISTERED_CALLABLE_IDS={MAX_REGISTERED_CALLABLE_IDS})"
        )

    def _make_handle_locked(self, state):
        from .callable_identity import CallableHandle  # noqa: PLC0415

        handle_id = self._next_handle_id
        self._next_handle_id += 1
        self._live_handles[handle_id] = state.digest
        return CallableHandle._from_registration(
            hashid=state.hashid,
            kind=state.kind,
            target_namespace=state.target_namespace,
            handle_id=handle_id,
            owner_id=self._owner_id,
        )

    def _rollback_handle_locked(self, handle) -> None:
        state = self._identity_registry.get(handle.digest)
        self._live_handles.pop(handle._handle_id, None)
        if state is None:
            return
        state.ref_count -= 1
        if state.ref_count > 0:
            return
        self._callable_registry.pop(state.slot_id, None)
        self._identity_registry.pop(state.digest, None)

    def _resolve_handle_locked(self, handle):
        from .callable_identity import CallableHandle  # noqa: PLC0415

        if not isinstance(handle, CallableHandle):
            raise TypeError("ChipWorker.run expects a CallableHandle returned by ChipWorker.register_callable")
        if handle._owner_id != self._owner_id:
            raise KeyError(f"CallableHandle {handle.hashid} does not belong to this ChipWorker")
        digest = self._live_handles.get(handle._handle_id)
        if digest is None or digest != handle.digest:
            raise KeyError(f"CallableHandle {handle.hashid} is not live on this ChipWorker")
        state = self._identity_registry.get(digest)
        if state is None:
            raise KeyError(f"CallableHandle {handle.hashid} is not registered")
        if (
            handle.hashid != state.hashid
            or handle.kind != state.kind
            or handle.target_namespace != state.target_namespace
        ):
            raise RuntimeError(f"CALLABLE_HANDLE_MUTATED: {handle.hashid}")
        return state

    def _resolve_handle(self, handle):
        with self._registry_lock:
            return self._resolve_handle_locked(handle)

    def register_callable(self, callable):
        """Prepare a ``ChipCallable`` and return an opaque handle.

        The runtime still uses an integer slot internally, but the caller never
        chooses or observes it.
        """
        if not isinstance(callable, ChipCallable):
            raise TypeError("ChipWorker.register_callable only supports ChipCallable targets")
        from .callable_identity import (  # noqa: PLC0415
            _CallableIdentityState,
            build_chip_callable_descriptor,
            compute_callable_hashid,
            hashid_to_digest,
        )

        if self.initialized:
            self._impl._validate_execution_context()
        descriptor = build_chip_callable_descriptor(target=callable)
        hashid = compute_callable_hashid(descriptor)
        digest = hashid_to_digest(hashid)
        with self._registry_lock:
            state = self._identity_registry.get(digest)
            if state is not None:
                if state.descriptor != descriptor or state.kind != "CHIP_CALLABLE":
                    raise RuntimeError(f"HASHID_DESCRIPTOR_MISMATCH: {hashid}")
                state.ref_count += 1
                return self._make_handle_locked(state)
            slot_id = self._allocate_slot_locked()
            state = _CallableIdentityState(
                hashid=hashid,
                digest=digest,
                kind="CHIP_CALLABLE",
                target_namespace="LOCAL_CHIP",
                descriptor=descriptor,
                slot_id=slot_id,
                target=callable,
                ref_count=1,
            )
            self._identity_registry[digest] = state
            self._callable_registry[slot_id] = callable
            handle = self._make_handle_locked(state)

        if self.initialized:
            try:
                self._impl.register_callable(int(slot_id), callable)
            except Exception:
                with self._registry_lock:
                    self._rollback_handle_locked(handle)
                raise
        return handle

    def run(
        self,
        handle: CallableHandle,
        args: TaskArgs | ChipStorageTaskArgs,
        config: CallConfig | None = None,
        **kwargs: Any,
    ):
        """Launch a callable previously returned by ``register_callable``.

        Args:
            handle: ``CallableHandle`` returned by ``register_callable``.
            args: TaskArgs with scalar values, HOST/NONE controls (HBG), and
                contiguous HOST/H2D tensors.
                DEVICE descriptors require submit() on an L2 Worker, which validates
                their live source registration. ChipStorageTaskArgs is accepted
                for compatibility with callers supplying resolved addresses.
            config: Optional CallConfig. If None, a default is created.
            **kwargs: Overrides applied to config, such as ``output_prefix``.
                A run always takes the whole device;
                orchestration reads the resulting width back through
                ``rt_available_cluster_count()``.

        Returns ``None``. Per-stage run timing is emitted as ``[STRACE]`` log
        markers by the platform — see ``docs/dfx/host-trace.md``.

        Keep tensor backing storage alive through return. Success,
        RunPreparationRefused and CoreSwimlaneCaptureFailed release TaskArgs imports.
        Other native errors retain the mappings and require successful
        finalize() before another public run.
        """
        with self._run_lock:
            state = self._resolve_handle(handle)
            if self._argument_imports is not None:
                raise RuntimeError("ChipWorker.run: retained argument mappings require successful finalize()")
            config = self._run_config(config, kwargs)
            if isinstance(args, TaskArgs):
                args = _ti_module._snapshot_local_task_args(args)
                _validate_chip_directions(state.target, args)
                for i in range(args.tensor_count()):
                    if args.tensor(i).buffer.address_space == AddressSpace.DEVICE:
                        raise ValueError(
                            f"ChipWorker.run: argument {i} is DEVICE; use submit() on an L2 Worker "
                            "for source registration and lifetime validation"
                        )
                    if args.transfer(i) == TensorTransfer.NONE:
                        continue
                    if args.transfer(i) != TensorTransfer.H2D:
                        raise ValueError(
                            f"ChipWorker.run: argument {i} requires NONE or H2D; "
                            "use submit() on an L2 Worker for MAP preparation and lifetime validation"
                        )
                    tensor = args.tensor(i)
                    expected = 1
                    shapes, strides = tensor.shapes, tensor.strides
                    for dim in range(len(shapes) - 1, -1, -1):
                        if shapes[dim] != 1 and strides[dim] != expected:
                            raise ValueError(f"ChipWorker.run: argument {i} requires contiguous H2D storage")
                        expected *= shapes[dim]
                registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU))
                self._argument_imports = registry
                try:
                    args = _materialize_chip_task_args(
                        args, registry, wse=getattr(self._impl, "_wse_runtime", False) is True
                    )
                except BaseException:
                    self._close_argument_imports()
                    raise
            try:
                self._impl.run(int(state.slot_id), args, config)
            except (RunPreparationRefused, CoreSwimlaneCaptureFailed):
                self._close_argument_imports()
                raise
            self._close_argument_imports()

    def _close_argument_imports(self) -> None:
        registry = self._argument_imports
        if registry is not None:
            registry.close()
            self._argument_imports = None

    def unregister_callable(self, handle) -> None:
        """Drop one live callable handle and release its private resources when final."""
        if self.initialized:
            self._impl._validate_execution_context()
        with self._registry_lock:
            state = self._resolve_handle_locked(handle)
            self._live_handles.pop(handle._handle_id, None)
            state.ref_count -= 1
            if state.ref_count > 0:
                return
            slot_id = state.slot_id
            self._callable_registry.pop(slot_id, None)
            self._identity_registry.pop(state.digest, None)

        if self.initialized:
            self._impl.unregister_callable(int(slot_id))

    def _register_callable_at_slot(self, callable_id, callable):
        self._impl.register_callable(int(callable_id), callable)

    @staticmethod
    def _run_config(config, overrides):
        if config is None:
            config = CallConfig()
        for k, v in overrides.items():
            setattr(config, k, v)
        if config.output_prefix:
            _bind_host_log_session_directory()
        return config

    def _run_slot(self, callable_id, args, config=None, **kwargs):
        # Returns None; per-stage timing is emitted as `[STRACE]` log markers.
        self._impl.run(int(callable_id), args, self._run_config(config, kwargs))

    def _run_slot_with_pipeline_lease(self, callable_id, args, slot_id, generation, config=None, **kwargs):
        if config is None:
            config = CallConfig()
        for k, v in kwargs.items():
            setattr(config, k, v)
        if config.output_prefix:
            _bind_host_log_session_directory()
        self._impl._run_with_pipeline_lease(int(callable_id), args, config, int(slot_id), int(generation))

    def _prepare_native_run_with_pipeline_lease(self, callable_id, args, slot_id, generation, config=None, **kwargs):
        """Prepare one native run without crossing its device launch fence.

        Admission validates the lease generation. Pass the returned handle
        to launch, poll, wait and finalize on this ChipWorker. Its read-only
        identity remains available for diagnostics after finalization.
        Keep every tensor backing buffer referenced by ``args`` alive until
        finalize returns.
        """
        if config is None:
            config = CallConfig()
        for k, v in kwargs.items():
            setattr(config, k, v)
        if config.output_prefix:
            _bind_host_log_session_directory()
        return self._impl._prepare_native_run_with_pipeline_lease(
            int(callable_id), args, config, int(slot_id), int(generation)
        )

    def _launch_native_run(self, run):
        self._impl._launch_native_run(run)

    def _poll_native_run(self, run):
        return bool(self._impl._poll_native_run(run))

    def _wait_native_run(self, run):
        self._impl._wait_native_run(run)

    def _finalize_native_run(self, run):
        self._impl._finalize_native_run(run)

    def _probe_run_retention(
        self,
        run,
        successor,
        successor_gate_addr,
        launch_successor=True,
        boundary_timeout_ms=0,
        successor_start_timeout_ms=0,
        use_retained_sync=False,
    ):
        """Run #2267's late-read retention fixture; see run_retention_probe.h.

        ``run`` must be launched and undrained, ``successor`` prepared on
        another slot. Both are left finalizable and the caller still owes
        ``_finalize_native_run`` for each. Onboard only.
        """
        return self._impl._probe_run_retention(
            run,
            successor,
            int(successor_gate_addr),
            bool(launch_successor),
            int(boundary_timeout_ms),
            int(successor_start_timeout_ms),
            bool(use_retained_sync),
        )

    def _unregister_slot(self, callable_id):
        self._impl.unregister_callable(int(callable_id))

    @property
    def aicpu_dlopen_count(self):
        """Number of distinct callable identities the AICPU has dlopened for."""
        return self._impl.aicpu_dlopen_count

    @property
    def host_dlopen_count(self):
        """Number of host-side orch SO dlopens (host_build_graph variants)."""
        return self._impl.host_dlopen_count

    @property
    def run_stream_set_create_count(self):
        """Successful AICore stream creations in the runner's pool, including replacements."""
        return self._impl.run_stream_set_create_count

    @property
    def scheduler_runtime_mode(self) -> int:
        """SCHEDULER_RUNTIME_MODE_* of the most recent bind; 0 if none published."""
        return self._impl.scheduler_runtime_mode

    @property
    def scheduler_mode_publish_count(self) -> int:
        """How many binds have published a scheduler selection."""
        return self._impl.scheduler_mode_publish_count

    @property
    def unobserved_completed_run_count(self) -> int:
        """Recorded-complete calls whose result has not been delivered yet."""
        return self._impl.unobserved_completed_run_count

    @property
    def unobserved_completed_run_high_water(self) -> int:
        """Largest unobserved_completed_run_count sampled; monotonic."""
        return self._impl.unobserved_completed_run_high_water

    @property
    def automatic_admission(self) -> bool:
        """Whether this worker's context sizes its own run concurrency."""
        return bool(self._impl.automatic_admission)

    @property
    def supports_joined_native_launch(self):
        """Whether one run's native submission may be ordered behind another's right now."""
        return bool(self._impl.supports_joined_native_launch)

    def set_exported_device_regions_live(self, live):
        """Declare whether this worker's host side still owns exported device regions.

        While it does, no run is ordered behind another: those regions are released before the
        child's device reset.
        """
        self._impl.set_exported_device_regions_live(bool(live))

    def runtime_buffer_addr(self, run):
        """Return this native run's host storage address, or zero when unavailable.

        The diagnostic snapshot does not retain the storage. Keep the run
        alive and exclude finalization while using the address.
        """
        return int(self._impl.runtime_buffer_addr(run))

    def arena_bank_gm_heap_base(self, bank_id):
        """Committed GM heap base of one arena bank, or 0 when uncommitted."""
        return int(self._impl.arena_bank_gm_heap_base(int(bank_id)))

    def retained_temp_addr(self, slot_id):
        """Retained temporary-buffer address for one slot, or 0 when unheld."""
        return int(self._impl.retained_temp_addr(int(slot_id)))

    @property
    def has_fixed_memory_windows(self) -> bool:
        """Whether this runtime exposes platform-owned device address windows."""
        return self._impl.has_fixed_memory_windows

    def get_fixed_memory_window(self, core_id: int, device_id: int = -1) -> tuple[int, int]:
        """Return (device address, size in bytes) for local SRAM or global memory (-1)."""
        return self._impl.get_fixed_memory_window(core_id, device_id)

    def malloc(self, size):
        """Allocate memory. Returns a pointer (uint64)."""
        return int(self._impl.malloc(int(size)))

    def free(self, ptr):
        """Free memory allocated by ``malloc()``."""
        self._impl.free(int(ptr))

    def copy_to(self, dst, src, size):
        """Copy *size* bytes from host *src* to worker *dst*."""
        self._impl.copy_to(int(dst), int(src), int(size))

    def copy_from(self, dst, src, size):
        """Copy *size* bytes from worker *src* to host *dst*."""
        self._impl.copy_from(int(dst), int(src), int(size))

    def comm_init(self, rank: int, nranks: int, rootinfo_path: str) -> int:
        """Initialize a distributed communicator for this rank.

        ChipWorker owns ACL bring-up and the aclrtStream internally, so
        callers never touch ``aclInit`` / ``aclrtSetDevice`` / stream
        lifetimes.  On sim, ACL / stream are not used.  Pair with
        ``comm_destroy`` for teardown.

        Args:
            rank: This process's rank (0-based).
            nranks: Total number of ranks.
            rootinfo_path: Filesystem path used for rank handshake.

        Returns:
            Opaque communicator handle (uint64) for the other ``comm_*`` calls.
        """
        return int(self._impl.comm_init(int(rank), int(nranks), str(rootinfo_path)))

    def comm_alloc_windows(self, comm_handle: int, win_size: int) -> int:
        """Allocate per-rank windows. Returns a device CommContext pointer (uint64)."""
        return int(self._impl.comm_alloc_windows(int(comm_handle), int(win_size)))

    def comm_get_local_window_base(self, comm_handle: int) -> int:
        """Return this rank's local window base address (uint64)."""
        return int(self._impl.comm_get_local_window_base(int(comm_handle)))

    def comm_get_window_size(self, comm_handle: int) -> int:
        """Return the actual per-rank window size in bytes."""
        return int(self._impl.comm_get_window_size(int(comm_handle)))

    def comm_derive_context(
        self,
        comm_handle: int,
        rank_ids: list[int],
        domain_rank: int,
        window_offset: int,
        window_size: int,
    ) -> int:
        """Derive a domain-local device CommContext from an allocated base communicator."""
        return int(
            self._impl.comm_derive_context(
                int(comm_handle),
                [int(x) for x in rank_ids],
                int(domain_rank),
                int(window_offset),
                int(window_size),
            )
        )

    def comm_barrier(self, comm_handle: int) -> None:
        """Synchronize all ranks."""
        self._impl.comm_barrier(int(comm_handle))

    def comm_destroy(self, comm_handle: int) -> None:
        """Destroy the communicator and release its resources."""
        self._impl.comm_destroy(int(comm_handle))

    def comm_destroy_all(self) -> None:
        """Destroy all communicators owned by this worker."""
        self._impl.comm_destroy_all()

    @property
    def device_id(self):
        """ACL device ordinal this worker is bound to."""
        return self._impl.device_id

    @property
    def initialized(self):
        """Whether the underlying native worker has completed init."""
        return self._impl.initialized

    @property
    def committed_device_memory(self) -> int:
        """Total device HBM (bytes) committed by this chip worker's MemoryAllocator."""
        return int(self._impl.committed_device_memory)

    def device_memory_info(self) -> DeviceMemoryInfo:
        """Device-wide ACL_HBM_MEM free/total byte snapshot."""
        return self._impl.device_memory_info()

    @property
    def supports_heap_sizing(self) -> bool:
        """Whether this initialized runtime supports host-only HBG heap probing and pre-commit sizing."""
        return bool(self._impl.supports_heap_sizing)

    def probe_heap(
        self,
        handle: CallableHandle,
        args: TaskArgs | ChipStorageTaskArgs | None = None,
    ) -> HeapProbeReport:
        """Run host-only HBG orchestration and heap planning without committing the device heap."""
        with self._run_lock:
            if self._argument_imports is not None:
                raise RuntimeError("ChipWorker.probe_heap: retained argument mappings require successful finalize()")
            if not self.initialized:
                raise RuntimeError("ChipWorker.probe_heap: ChipWorker is not initialized")
            self._impl._require_heap_sizing_supported("probe_heap")
            state = self._resolve_handle(handle)
            if args is None:
                return self._impl.probe_heap(int(state.slot_id), ChipStorageTaskArgs())
            if isinstance(args, ChipStorageTaskArgs):
                _validate_chip_storage_directions(state.target, args)
                return self._impl.probe_heap(int(state.slot_id), args)
            if isinstance(args, TaskArgs):
                _require_data_args(args)
                if _remote_sidecar_for(args) is not None:
                    raise TypeError("ChipWorker.probe_heap: remote tensor descriptors are not supported")
                snap = _ti_module._snapshot_local_task_args(args)
                _validate_chip_directions(state.target, snap)
                for i in range(snap.tensor_count()):
                    if snap.tensor(i).buffer.address_space == AddressSpace.DEVICE:
                        raise ValueError(
                            f"ChipWorker.probe_heap: argument {i} is DEVICE; use Worker.probe_heap or "
                            "ChipStorageTaskArgs for device descriptors"
                        )
                    if snap.transfer(i) == TensorTransfer.NONE:
                        continue
                    if snap.transfer(i) != TensorTransfer.H2D:
                        raise ValueError(
                            f"ChipWorker.probe_heap: argument {i} requires NONE or H2D; "
                            f"{snap.transfer(i).name} is not supported"
                        )
                registry = ImportRegistry(ImportContext(deployment=DEVICE_AICPU))
                try:
                    chip_args = _materialize_chip_task_args(snap, registry)
                    return self._impl.probe_heap(int(state.slot_id), chip_args)
                finally:
                    registry.close()
            raise TypeError("ChipWorker.probe_heap expects TaskArgs, ChipStorageTaskArgs, or None")

    def set_heap_capacity(self, heap_bytes: int) -> None:
        """Set the HBG GM heap capacity before the first run commits the pool."""
        with self._run_lock:
            if self._argument_imports is not None:
                raise RuntimeError(
                    "ChipWorker.set_heap_capacity: retained argument mappings require successful finalize()"
                )
            if not self.initialized:
                raise RuntimeError("ChipWorker.set_heap_capacity: ChipWorker is not initialized")
            self._impl._require_heap_sizing_supported("set_heap_capacity")
            value = _validate_heap_capacity_bytes(heap_bytes, api="ChipWorker.set_heap_capacity")
            self._impl.set_heap_capacity(value)
