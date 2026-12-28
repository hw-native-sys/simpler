# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker — unified factory for all hierarchy levels.

Callable identity is exposed as an opaque ``CallableHandle`` returned by
``Worker.register``. Root execution uses a chip program at L2 or a registered
Python orchestration at L3 and above. The orchestration submits child handles
through the Orchestrator. L≥3 targets resolve the handle's stable SHA-256
digest to a private L2-side slot. Python registrations for Direct MPI
SubWorkers use MPI_SUB_CONTROL, including dynamic registrations. Later
registrations for mailbox SubWorkers use the mailbox control plane.

Usage::

    stage = WorkerSpec(3, name="l3", children=[
        WorkerSpec(2, device_id=8),
        WorkerSpec(kind="sub"),
    ])
    with Worker(WorkerSpec(4, children=[stage]), platform="a2a3") as root:
        chip = root.register(chip_callable)
        entry_l3 = root.child("l3").register(l3_orch, kind="orch")

        def dispatch(orch, args, config):
            request = TaskArgs()
            request.add_handle(chip)
            orch.submit_next_level(entry_l3, request, config, worker=orch.topology["l3"])

        entry = root.register(dispatch, kind="orch")
        root.init()
        root.run(entry)

The importable l3_orch receives the chip program as args.handle(0).
"""

from __future__ import annotations

import contextlib
import ctypes
import enum
import errno
import hashlib
import importlib
import inspect
import itertools
import json
import logging
import math
import mmap
import operator
import os
import re
import secrets
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from typing import Any, NamedTuple, NoReturn, Union

import cloudpickle
from _task_interface import (
    _DEFAULT_RUN_RESOURCE_SETS as _BOOTSTRAP_SETS,
)
from _task_interface import (  # pyright: ignore[reportMissingImports]
    HOST_STRACE_ENABLED,
    MAX_REGISTERED_CALLABLE_IDS,
    WorkerType,
    _CallArgumentSnapshot,
    _chip_mailbox_layout,
    _ChipRun,
    _ChipRunCancelledBeforeLaunch,
    _CompletionCallbackThread,
    _decode_buffer_descriptor_wire,
    _DeviceBufferInUse,
    _DeviceLeaseControlNotSent,
    _DeviceLeaseRejected,
    _DeviceLeaseReplyPending,
    _emit_host_span,
    _encode_buffer_descriptor_wire,
    _mailbox_load_i32,
    _mailbox_load_u64,
    _mailbox_store_i32,
    _mailbox_store_u64,
    _MpiDirectTransportHub,
    _publish_staged_and_wait_activate,
    _read_control_copy_request,
    _read_group_member,
    _region_vmm_granularity,
    _RunBufferUses,
    _RunRetirementError,
    _set_host_span_level_prefix,
    _snapshot_local_task_args,
    _UnadmittedAllocationError,
    _worker_host_counter_map_supported,
    _worker_host_mapped_region_ack_cleanup_error,
    _worker_host_mapped_region_import_onboard,
    _worker_host_mapped_region_import_sim,
    _worker_host_mapped_region_peek_cleanup_error,
    _WseCallArgumentSnapshot,
    get_element_size,
    read_args_from_blob,
)
from _task_interface import (
    _host_spans_active as _native_host_spans_active,
)

from . import _log as _simpler_log
from . import buffer_export as _buffer_export
from ._callable_args import borrow_arguments, retain_root_arguments
from ._chip_affinity import bind_chip_affinity, plan_chip_affinity
from ._host_exports import HostMemfd
from ._host_trace_detail import detail_enabled as _host_trace_detail
from ._parent_cancel import RUN_CANCELLATION_ATTEMPTS as _RUN_CANCELLATION_ATTEMPTS
from ._parent_cancel import MailboxCancellation, ParentCancellation, bind_parent_run
from ._registration_scope import (
    WorkerRef,
    check_callback_result,
    child_ref,
    require_synchronous_callback,
    select_targets,
    validate_child_orchestration,
)
from ._runtime_env import a2a3_cleanup_timeout_s
from ._scoped_registration import REGISTER_SUBTREE, UNREGISTER_SUBTREE, Registration
from ._shared_memory import SharedMemoryAttachment
from ._worker_tree import LaunchMode, WorkerPlan, resolve_launch_plan
from .buffer import (
    OWNER_INSTANCE_ID_BYTES,
    AccessMode,
    AddressSpace,
    BackendKind,
    Buffer,
    BufferCapability,
    BufferDescriptor,
    BufferLocation,
    CanonicalIdentity,
    FixedMemoryAddress,
    ImportContext,
    ImportRegistry,
    LocalEndpointBufferIdentityAllocator,
    _DeviceBufferSource,
    _HostBufferRegistry,
    _NativeRegistration,
    _wrap_heap_allocation,
    buffer_reference,
    capabilities_for_adapter,
    create_host_fd_buffer,
    create_host_shared_buffer,
    host_ptr_nbytes,
    mint_owner_instance_id,
    re_export,
    remote_backing_identity,
    select_adapter,
    wrap_device_malloc,
    wrap_fork_inherited,
    wrap_vmm_window,
)
from .buffer_export import BufferExport, DomainWindowExport
from .callable_identity import (
    CALLABLE_HASH_DIGEST_BYTES,
    CallableHandle,
    _CallableIdentityState,
    build_chip_callable_descriptor,
    build_python_import_descriptor,
    build_python_serialized_descriptor,
    compute_callable_hashid,
    hashid_to_digest,
    parse_python_callable_payload,
    parse_python_import_target,
)
from .comm_domain import CommDomainRef, DomainConfig, HostBufferMapping, seal_host_mappings
from .comm_endpoints import (
    DEVICE_AICORE,
    DEVICE_AICPU,
    HOST_CPU,
    AdapterKind,
    AdapterProfile,
    AttachmentRole,
    BackendPlan,
    BackendResolver,
    DefaultRegionAccessService,
    EndpointDeployment,
    EndpointRecord,
    EndpointRegistry,
    EndpointResolveError,
    EndpointResolveReason,
    MpiSessionView,
    RegionAccessService,
    RegionLayoutSpec,
    ResolvedRegionSpec,
    SingleOwner,
    UnsupportedRegionPlan,
    _EndpointTopologyEntry,
    _EndpointTopologySnapshot,
    _format_worker_path,
    _normalize_node_identity,
    at,
    parse_endpoint_path,
)
from .comm_generation import CommGeneration
from .comm_provider import (
    DeviceAllocationTarget,
    ProviderRegionStore,
    ProviderReleaseResult,
    ProviderReleaseStatus,
    RegionAllocationContext,
    RegionAllocationSpec,
    RegionControlError,
    RegionControlErrorKind,
    RegionEnvironmentKind,
    RegionPartKind,
    _align_up,
    _posix_object_size,
    _posix_token_from_descriptor,
    _vmm_shareable_facts,
)
from .comm_provider_control import (
    RELEASE_ACK_BYTES,
    RELEASE_REPLY_BYTES,
    REQUEST_HEADER_BYTES,
    DelegatedAllocateReply,
    DelegatedAllocateReplyTag,
    DelegatedRegionOperation,
    DelegatedReleaseReply,
    DelegatedReleaseReplyTag,
    DelegatedReleaseRequest,
    ProviderTransactionTable,
    _hop_staging_copy,
    _inspect_delegated_route,
    encode_reply,
    encode_request,
    handle_terminal_delegated_region,
    mpi_region_owner_id,
    parse_reply,
    parse_request,
    publish_reply,
    supports_mpi_delegated_region,
)
from .comm_region import (
    MaterializationContext,
    MaterializationError,
    MaterializationRefusal,
    RegionInstance,
    RegionInstanceRegistry,
    RegionInstanceState,
    _resolve_delegated_provider_route,
    materialize_region_instance,
    project_region_allocation_spec,
    validate_single_owner_region_shape,
)
from .device_memory import (
    DynamicDeviceMemory,
    FixedDeviceMemory,
    _fixed_window_request,
    _FixedPlacement,
    _LocalProgram,
    _RunLocalMemory,
)
from .global_comm_domain import (
    CTRL_GLOBAL_DOMAIN_COPY_FROM,
    CTRL_GLOBAL_DOMAIN_COPY_TO,
    CTRL_GLOBAL_DOMAIN_IMPORT,
    CTRL_GLOBAL_DOMAIN_PREPARE,
    CTRL_GLOBAL_DOMAIN_RELEASE,
    CTRL_GLOBAL_DOMAIN_UNMAP,
    GLOBAL_DOMAIN_BUFFER_REF_BYTES,
    GLOBAL_DOMAIN_DESCRIPTOR_BYTES,
    GLOBAL_DOMAIN_MAX_BUFFER_REFS,
    GLOBAL_DOMAIN_MAX_COPY_BYTES,
    GLOBAL_DOMAIN_MAX_RANKS,
    GLOBAL_DOMAIN_MAX_STRING_BYTES,
    GLOBAL_DOMAIN_PROFILE_A3_FABRIC,
    GLOBAL_DOMAIN_PROFILE_IDS,
    GLOBAL_DOMAIN_PROFILE_SIM,
    GLOBAL_DOMAIN_VERSION,
    LOCAL_COPY_REPLY,
    LOCAL_COPY_REQUEST,
    LOCAL_DOMAIN_MAGIC,
    LOCAL_IMPORT_REPLY,
    LOCAL_IMPORT_REQUEST,
    LOCAL_PREPARE_REPLY,
    LOCAL_PREPARE_REQUEST,
    LOCAL_RELEASE_REQUEST,
    NESTED_GLOBAL_DOMAIN_CONTEXT,
    NESTED_GLOBAL_DOMAIN_ID,
    GlobalCommInitCommand,
    GlobalDomainAttachment,
    GlobalDomainBuffer,
    GlobalDomainCommand,
    GlobalDomainCopyCommand,
    GlobalDomainDescriptor,
    GlobalDomainMember,
    GlobalDomainPhase,
    GlobalDomainReleaseCommand,
    decode_comm_init,
    decode_comm_init_result,
    decode_copy_command,
    decode_copy_result,
    decode_descriptor_table,
    decode_domain_buffer_refs,
    decode_domain_command,
    decode_release_command,
    encode_comm_init,
    encode_comm_init_result,
    encode_copy_command,
    encode_copy_result,
    encode_descriptor_table,
    encode_domain_buffer_refs,
    encode_domain_command,
    encode_release_command,
    resolve_global_comm_capability,
    validate_descriptor_table,
    validate_global_comm_profile,
)
from .host_ddr import HostMappingRegistry
from .host_ddr_l3 import ChildHostMappings, ParentHostMappings
from .mpi_direct_topology import (
    MpiDirectExecutorSpec,
    MpiDirectTopology,
    mpi_deployment,
    supports_mpi_l2_host_none,
)
from .mpi_direct_worker_launch import _WorkerMpiLaunch
from .orchestrator import (
    Orchestrator,
    _callback_frame_for,
    _callback_run,
    _check_domain_initializer_context,
    direct_control,
)
from .remote_l3_protocol import DIRECT_MPI_TRANSPORT_PROFILE
from .task_interface import (
    _AUTOMATIC_IDENTITY_DIRECTORY_SETS,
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
    MAILBOX_STATE_VALUES,
    MAX_TENSOR_DIMS,
    PROV_NOT_LIVE,
    SIMPLER_TEARDOWN_REPORT_BYTES,
    TEARDOWN_REPORT_SCHEMA,
    ArgDirection,
    CallConfig,
    ChipCallable,
    ChipDomainContext,
    CommBufferSpec,
    CommDomainHandle,
    CommMarkerCleanupError,
    CommTeardownDeferred,
    DataType,
    DeviceMemoryInfo,
    ExecutionContextRefused,
    GlobalCommDomainHandle,
    GlobalCommDomainView,
    GroupTaskArgs,
    ProvenanceTable,
    RemoteAddressSpace,
    RemoteBufferExport,
    RemoteBufferHandle,
    RunPreparationRefused,
    RuntimeEnv,
    TaskArgs,
    TensorArgType,
    TensorTransfer,
    _bind_host_log_session_directory,
    _ChipWorker,
    _flush_host_log_or_warn,
    _initialize_chip_runtime,
    _initialize_host_log,
    _materialize_chip_task_args,
    _remote_sidecar_for,
    _RemoteTaskArgsSidecar,
    _RemoteTensorDesc,
    _RemoteTensorSidecar,
    _require_data_args,
    _required_remote_access_for_tag,
    _start_host_log_writer,
    _validate_chip_directions,
    _Worker,
    mailbox_size,
)
from .teardown_report import (
    TeardownReport,
    decode_teardown_report,
    encode_teardown_report_payload,
)
from .worker_chip_orch_comm import (
    WorkerChipOrchRegion,
    worker_chip_orch_region_desc_from_local_views,
)
from .worker_level import WorkerLevel
from .worker_level import span_prefix as _span_prefix
from .worker_spec import WorkerSpec, WorkerTopology

_native_mailbox_load_i32 = _mailbox_load_i32
_native_mailbox_store_i32 = _mailbox_store_i32

# Upper bound on how long the parent waits for every chip's bootstrap mailbox
# to leave IDLE.  Well above a realistic HCCL init (seconds) but short enough
# that a hung child fails the suite instead of the CI job timing out.
_BOOTSTRAP_WAIT_TIMEOUT_S = 120.0
_BOOTSTRAP_POLL_INTERVAL_S = 0.001
_PY_CONTROL_TIMEOUT_S = 30.0
# L2 endpoint metadata currently reaches the parent through the canonical fatal
# text emitted by the orchestration wrapper; keep this pattern in sync with the
# wrapper's ``L3-L2 endpoint error ... region=<id>`` format.
_WORKER_CHIP_ENDPOINT_ERROR_REGION_RE = re.compile(r"\bL3-L2 endpoint error\b[^\n]*\bregion=(\d+)\b")
_SPSC_QUEUE_ERROR_MARKER = "SPSC queue endpoint error"
_SPSC_QUEUE_IDENTITY_RE = re.compile(r" \[session=0x([0-9A-Fa-f]{16}) transaction=([0-9]{1,20})\]")


def _host_spans_active() -> bool:
    """Whether host-span emission is compiled in and enabled at runtime."""
    return HOST_STRACE_ENABLED and _native_host_spans_active()


def _trace_work(name: str, start: int, owner: int | _TracedDispatch, attrs: str = "") -> None:
    if not start:
        return
    end = time.monotonic_ns()
    if isinstance(owner, int):
        run_id = owner
        identity = f"run_id={run_id}"
    else:
        run_id = owner.identity.run_id
        identity = owner.trace_attrs
        if not identity:
            owner.trace_attrs = identity = f"run_id={run_id} dispatch_id={owner.identity.dispatch_id}"
    _emit_host_span(name, run_id, 0, 0, start, end - start, f"{identity} {attrs}".rstrip() if attrs else identity)


@contextlib.contextmanager
def _worker_scope(name: str, owner: int | _TracedDispatch, *, detail: bool = False) -> Iterator[None]:
    """Time synchronous worker work. Do not enter on an empty mailbox poll."""
    if not _host_spans_active() or (detail and not _host_trace_detail()):
        yield
        return
    start = time.monotonic_ns()
    try:
        yield
    finally:
        _trace_work(name, start, owner)


# ---------------------------------------------------------------------------
# Unified mailbox layout (must match worker_manager.h MAILBOX_OFF_*)
# ---------------------------------------------------------------------------
#
# One layout for both NEXT_LEVEL (chip) and SUB workers. TASK_READY carries
# the stable callable digest prefix in the args region; children resolve it
# to their private integer slot before reading the TaskArgs blob.

_OFF_STATE = 0
_OFF_ERROR = 4
_OFF_CALLABLE = 8
_OFF_CONFIG = 16
# Packed CallConfig wire layout — must match call_config.h byte for byte:
# 8 int32 (enable_chip_swimlane, enable_core_swimlane,
# enable_dump_args, enable_pmu, enable_dep_gen, enable_scope_stats,
# core_swimlane_ring_size_mib, calendar_pgo_mode) + 1024-byte output_prefix.
_CFG_FMT = struct.Struct("=8i1024s")
# The generation-safe pipeline lease follows CONFIG. Args start after the
# lease, rounded up to 8 bytes so the first
# Tensor.data (uint64_t at OFF_ARGS+8) is 8-byte aligned, avoiding
# SIGBUS on strict-alignment platforms (aarch64 atomics, some ARM cores).
_PIPELINE_LEASE_FMT = struct.Struct("=IIQ")
# INIT_READY uses the same base-frame area for the slot grant and capability flags.
_CHIP_STARTUP_FMT = struct.Struct("=I4xQ")
assert _CHIP_STARTUP_FMT.size == _PIPELINE_LEASE_FMT.size
_CHIP_FIXED_MEMORY_WINDOWS = 1
_OFF_PIPELINE_LEASE = (_OFF_CONFIG + _CFG_FMT.size + 7) & ~7
_OFF_ARGS = (_OFF_PIPELINE_LEASE + _PIPELINE_LEASE_FMT.size + 7) & ~7
assert _OFF_ARGS % 8 == 0, "_OFF_ARGS must be 8-aligned for Tensor.data"
_OFF_TASK_CALLABLE_HASH = _OFF_ARGS
_OFF_TASK_ARGS_BLOB = _OFF_TASK_CALLABLE_HASH + CALLABLE_HASH_DIGEST_BYTES
# MAILBOX_ARGS_CAPACITY bounds inline blobs. Chip children get their argument
# capacity and offsets together from _chip_mailbox_layout.
# The parent resets the disposition word to NONE when it allocates an entry, so
# a child never publishes it: staging reports VALIDATED_ONLY or NATIVE_PREPARED
# and nothing else. Declared so the wire check below covers the whole enum.
_DISPOSITION_NONE = 0
_VALIDATED_ONLY = 1
_NATIVE_PREPARED = 2
_TASK_ACCEPTED = 1

# A request frame's own header: which run-state entry this payload belongs to,
# that entry's generation, and this frame's generation — which the child echoes
# into the entry to say the blob is copied and the frame is the parent's again.
_OFF_FRAME_ENTRY_INDEX = MAILBOX_FRAME_SIZE - MAILBOX_ERROR_MSG_SIZE - 32
_OFF_FRAME_ENTRY_GENERATION = MAILBOX_FRAME_SIZE - MAILBOX_ERROR_MSG_SIZE - 24
_OFF_FRAME_GENERATION = MAILBOX_FRAME_SIZE - MAILBOX_ERROR_MSG_SIZE - 16

# Field offsets inside one MailboxRunEntry. A run's whole cross-process state
# lives here, for its whole life: the 64 KiB request frame that delivered the
# payload goes back as soon as the blob is copied out, which is why the
# acceptance word the *device* writes cannot live there.
_OFF_ENTRY_STATE = 0
_OFF_ENTRY_ERROR = 4
_OFF_ENTRY_ACCEPTED = 8
_OFF_ENTRY_PREPARATION_DISPOSITION = 12
_OFF_ENTRY_GENERATION = 16
_OFF_ENTRY_FRAME_CONSUMED_GENERATION = 24
_OFF_ENTRY_RUN_ID = 32
_OFF_ENTRY_SLOT_ID = 40
_OFF_ENTRY_LEASE_GENERATION = 48
_OFF_ENTRY_DISPATCH_ID = 56
_OFF_ENTRY_TASK_SLOT = 64
_OFF_ENTRY_GROUP_INDEX = 72
_OFF_ENTRY_GROUP_SIZE = 80
_OFF_ENTRY_ERROR_TEXT = 88
# The child publishes the number of run-resource sets it can hold atomically
# before physical END and with semantic terminal. Zero means no capacity report.
_OFF_ENTRY_ADMISSIBLE_SETS = _OFF_ENTRY_ERROR_TEXT + MAILBOX_ERROR_MSG_SIZE
_OFF_ENTRY_OBSERVATION_REQUESTED = _OFF_ENTRY_ADMISSIBLE_SETS + 4
_OFF_ENTRY_PEER_CANCEL_REQUESTED = _OFF_ENTRY_OBSERVATION_REQUESTED + 4
_OFF_ENTRY_PREPARE_ORDERED = _OFF_ENTRY_PEER_CANCEL_REQUESTED + 4
_OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS = _OFF_ENTRY_PREPARE_ORDERED + 4
_ENTRY_BYTES = _OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS + 4
_HELD_ENQUEUED = 2  # Child acknowledgement on the separate enqueue grant word.
# Mirrors MAILBOX_OFF_SHUTDOWN / MAILBOX_SHUTDOWN_REQUESTED: termination is a
# sticky one-way word on the control frame, not a MailboxState. _OFF_STATE has
# three writers (parent CONTROL_REQUEST, child CONTROL_DONE, C++
# return-to-IDLE), any of which overwrites a _SHUTDOWN store; only a
# terminating parent writes this word, 0 -> 1, and nothing clears it. The word
# is reserved on every frame so a task-args blob can never reach it.
_OFF_SHUTDOWN = MAILBOX_FRAME_SIZE - MAILBOX_ERROR_MSG_SIZE - 80
_SHUTDOWN_REQUESTED = 1
# In the reserved gap after the teardown report. Published once by the
# parent after every chip has confirmed its missions stopped, for this mailbox lifetime.
_OFF_CCU_PEERS_STOPPED = _OFF_SHUTDOWN - 4
# The other reserved word in this gap is a sticky child-to-parent signal.
# An A5 chip that used Core Swimlane must close its HAL channels serially.
_OFF_A5_CORE_SWIMLANE_USED = _OFF_SHUTDOWN - 8
_A5_CORE_SWIMLANE_RUNTIMES = {"tensormap_and_ringbuffer", "host_build_graph"}
# The chip child's teardown observation. Like the shutdown word it is reserved
# on every frame so a task-args blob can never reach it, and it is a record
# rather than a state word because its fields only mean anything together.
# `schema` sits at offset 0 of the record and is released last, so a reader
# that acquire-loads _TEARDOWN_REPORT_SCHEMA has the whole record.
_OFF_TEARDOWN_REPORT = _OFF_SHUTDOWN - SIMPLER_TEARDOWN_REPORT_BYTES - 8
_MAILBOX_ARGS_CAPACITY = _OFF_TEARDOWN_REPORT - _OFF_TASK_ARGS_BLOB
_OFF_CONTROL_CALLABLE_HASH = _OFF_ARGS + 32
# MAILBOX_OFF_ERROR_MSG / MAILBOX_ERROR_MSG_SIZE come from the C++
# nanobind module so the two sides cannot drift.

_IDLE = 0
_TASK_READY = 1
_TASK_DONE = 2
_SHUTDOWN = 3
_CONTROL_REQUEST = 4
_CONTROL_DONE = 5
# Startup readiness handshake. A child writes INIT_READY after its own init
# (ChipWorker.init / inner Worker.init) succeeds, or INIT_FAILED after it fails,
# leaving the cause in the mailbox error region. The parent's readiness barrier
# (_await_children_ready) blocks on every child reaching INIT_READY before any
# dispatch, which also keeps cross-rank init skew out of the per-rank host-side
# stream sync budget (issue #897); INIT_FAILED, a dead child, or a blown
# deadline aborts startup with a bounded error instead of an unbounded spin.
_INIT_READY = 6
_INIT_FAILED = 7
_FRAME_STAGED = 8
_TASK_LAUNCHED = 9
_TASK_FAILED = 10
_ACTIVATE = 11
_PREPARE_READY = 12
_TASK_ENDED = 13
_ACTIVE_PREPARE_READY = 14
_CANCEL_STAGED = 15


def _assert_mailbox_wire_constants() -> None:
    """Fail import if these constants disagree with the C++ enums.

    The state word and the disposition word are a cross-process contract: a
    parent writes them and its forked child reads them, so a value that differs
    from the C++ side is a protocol mismatch between two live processes. Nothing
    else catches it — the two declarations are in different languages, so there
    is no compile error, and a wrong value reads as a legal-but-different state
    rather than as corruption. The constants stay literals because they are read
    on the mailbox polling path; this checks them instead of replacing them.
    """
    declared = {
        "IDLE": _IDLE,
        "TASK_READY": _TASK_READY,
        "TASK_DONE": _TASK_DONE,
        "SHUTDOWN": _SHUTDOWN,
        "CONTROL_REQUEST": _CONTROL_REQUEST,
        "CONTROL_DONE": _CONTROL_DONE,
        "INIT_READY": _INIT_READY,
        "INIT_FAILED": _INIT_FAILED,
        "FRAME_STAGED": _FRAME_STAGED,
        "TASK_LAUNCHED": _TASK_LAUNCHED,
        "TASK_ENDED": _TASK_ENDED,
        "CANCEL_STAGED": _CANCEL_STAGED,
        "TASK_FAILED": _TASK_FAILED,
        "ACTIVATE": _ACTIVATE,
        "PREPARE_READY": _PREPARE_READY,
        "ACTIVE_PREPARE_READY": _ACTIVE_PREPARE_READY,
    }
    dispositions = {
        "NONE": _DISPOSITION_NONE,
        "VALIDATED_ONLY": _VALIDATED_ONLY,
        "NATIVE_PREPARED": _NATIVE_PREPARED,
    }
    for name, table, native in (
        ("MailboxState", declared, MAILBOX_STATE_VALUES),
        ("MailboxPreparationDisposition", dispositions, MAILBOX_PREPARATION_DISPOSITION_VALUES),
    ):
        # Report every disagreement at once: a renumbering usually moves several
        # values, and fixing them one import at a time is needless.
        mismatched = sorted(
            f"{key}: python={value} c++={native[key]}"
            for key, value in table.items()
            if key not in native or native[key] != value
        )
        if mismatched:
            raise RuntimeError(
                f"{name} constants in simpler.worker disagree with the C++ enum: "
                + "; ".join(mismatched)
                + ". These cross a process boundary, so the mismatch would surface as a hung or "
                "misrouted child rather than an error."
            )
        # A value the C++ side has and Python does not is a state a child can
        # legitimately publish and this module would not recognise.
        missing = sorted(set(native) - set(table))
        if missing:
            raise RuntimeError(
                f"{name} has enumerators the Python side does not declare: {', '.join(missing)}. "
                "A child can publish them and this module would not recognise the value."
            )

    # Layout rather than enumerators: these offsets are derived independently
    # on both sides from the same rules, so a disagreement is a silently
    # misplaced read in one process rather than a compile error.
    layout = {
        "MAILBOX_OFF_TEARDOWN_REPORT": (_OFF_TEARDOWN_REPORT, MAILBOX_OFF_TEARDOWN_REPORT),
        "MAILBOX_ARGS_CAPACITY": (_MAILBOX_ARGS_CAPACITY, MAILBOX_ARGS_CAPACITY),
        # The run-state entry's fields, against `offsetof` on the C++ struct.
        # These are the words this child writes into the parent's address
        # space, so a field placed differently is a store landing on another
        # field in a live process.
        "entry.state": (_OFF_ENTRY_STATE, MAILBOX_RUN_ENTRY_OFFSETS["state"]),
        "entry.error": (_OFF_ENTRY_ERROR, MAILBOX_RUN_ENTRY_OFFSETS["error"]),
        "entry.accepted": (_OFF_ENTRY_ACCEPTED, MAILBOX_RUN_ENTRY_OFFSETS["accepted"]),
        "entry.preparation_disposition": (
            _OFF_ENTRY_PREPARATION_DISPOSITION,
            MAILBOX_RUN_ENTRY_OFFSETS["preparation_disposition"],
        ),
        "entry.entry_generation": (_OFF_ENTRY_GENERATION, MAILBOX_RUN_ENTRY_OFFSETS["entry_generation"]),
        "entry.frame_consumed_generation": (
            _OFF_ENTRY_FRAME_CONSUMED_GENERATION,
            MAILBOX_RUN_ENTRY_OFFSETS["frame_consumed_generation"],
        ),
        "entry.run_id": (_OFF_ENTRY_RUN_ID, MAILBOX_RUN_ENTRY_OFFSETS["run_id"]),
        "entry.slot_id": (_OFF_ENTRY_SLOT_ID, MAILBOX_RUN_ENTRY_OFFSETS["slot_id"]),
        "entry.generation": (_OFF_ENTRY_LEASE_GENERATION, MAILBOX_RUN_ENTRY_OFFSETS["generation"]),
        "entry.dispatch_id": (_OFF_ENTRY_DISPATCH_ID, MAILBOX_RUN_ENTRY_OFFSETS["dispatch_id"]),
        "entry.task_slot": (_OFF_ENTRY_TASK_SLOT, MAILBOX_RUN_ENTRY_OFFSETS["task_slot"]),
        "entry.group_index": (_OFF_ENTRY_GROUP_INDEX, MAILBOX_RUN_ENTRY_OFFSETS["group_index"]),
        "entry.group_size": (_OFF_ENTRY_GROUP_SIZE, MAILBOX_RUN_ENTRY_OFFSETS["group_size"]),
        "entry.error_text": (_OFF_ENTRY_ERROR_TEXT, MAILBOX_RUN_ENTRY_OFFSETS["error_text"]),
        "entry.admissible_run_resource_sets": (
            _OFF_ENTRY_ADMISSIBLE_SETS,
            MAILBOX_RUN_ENTRY_OFFSETS["admissible_run_resource_sets"],
        ),
        "entry.observation_requested": (
            _OFF_ENTRY_OBSERVATION_REQUESTED,
            MAILBOX_RUN_ENTRY_OFFSETS["observation_requested"],
        ),
        "entry.peer_cancel_requested": (
            _OFF_ENTRY_PEER_CANCEL_REQUESTED,
            MAILBOX_RUN_ENTRY_OFFSETS["peer_cancel_requested"],
        ),
        "entry.prepare_ordered": (_OFF_ENTRY_PREPARE_ORDERED, MAILBOX_RUN_ENTRY_OFFSETS["prepare_ordered"]),
        "entry.enqueue_before_success": (
            _OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS,
            MAILBOX_RUN_ENTRY_OFFSETS["enqueue_before_success"],
        ),
        # And the request frame's header, which binds a payload to its entry.
        "frame.entry_index": (_OFF_FRAME_ENTRY_INDEX, MAILBOX_REQUEST_FRAME_OFFSETS["entry_index"]),
        "frame.entry_generation": (
            _OFF_FRAME_ENTRY_GENERATION,
            MAILBOX_REQUEST_FRAME_OFFSETS["entry_generation"],
        ),
        "frame.frame_generation": (_OFF_FRAME_GENERATION, MAILBOX_REQUEST_FRAME_OFFSETS["frame_generation"]),
    }
    if _ENTRY_BYTES > MAILBOX_RUN_ENTRY_STRIDE:
        raise RuntimeError(
            f"a run-state entry needs {_ENTRY_BYTES} bytes but the stride between them is "
            f"{MAILBOX_RUN_ENTRY_STRIDE}; one entry's error text would overwrite the next entry's state"
        )
    drifted = sorted(f"{key}: python={mine} c++={theirs}" for key, (mine, theirs) in layout.items() if mine != theirs)
    if drifted:
        raise RuntimeError(
            "mailbox frame layout in simpler.worker disagrees with the C++ header: " + "; ".join(drifted)
        )


_assert_mailbox_wire_constants()


def _shm_name(token: str, suffix: str):
    """Deterministic POSIX shm name from the root token and a per-child suffix.
    Returns None (random name) when token is empty. Truncates the token to
    8 hex characters so the full name fits within macOS's 30-character
    POSIX-shm-name limit (PSHMNAMLEN=31 including NUL).

    Each Worker generates its own token, so a name identifies one mailbox of
    one startup epoch. Being a fixed name rather than a random one, a segment
    left behind by a crashed prior run makes ``SharedMemory(create=True)`` fail
    with ``FileExistsError`` instead of being silently bypassed."""
    if not token:
        return None
    return f"sp-{token[:8]}-{suffix}"


# Startup readiness bound. A child that neither reports INIT_READY/INIT_FAILED
# nor exits within this window is treated as hung and startup is aborted.
# Allow for slow device startup. The root Worker can set startup_timeout_s.
_STARTUP_TIMEOUT_S = 300.0
# Parent poll granularity while waiting for children to become ready. Cheap
# shared-memory reads dominate; the sleep only caps waitpid/deadline syscall
# frequency and is far below any real init-skew alignment concern.
_STARTUP_POLL_INTERVAL_S = 0.001
# On startup rollback, a next-level child that reached its serve loop is asked
# to close gracefully (so it unlinks the nested mailbox shms only it knows the
# names of) before being SIGKILLed. This bounds that graceful wait.
_ROLLBACK_GRACEFUL_TIMEOUT_S = 10.0
# A chip/sub child exiting after SHUTDOWN still has to release everything it
# imported — on a large-scope run (dsv4 HBG: ~80 backings incl. a 2 GiB ring
# heap) the per-mapping teardown alone runs ~10 s — so the close-path reap
# gets its own, larger budget. Rollback stays at the tighter value above: its
# wait guards an unlink-only graceful path that is stuck when it exceeds it.
_CLOSE_CHILD_REAP_TIMEOUT_S = 60.0
_CLOSE_A5_CORE_SWIMLANE_REAP_TIMEOUT_S = 120.0


def _adopt_canonical_collect_across_runs(config: dict) -> dict:
    """Resolve the cross-run collection opt-in to its canonical config key.

    `collect_across_runs` is the key everything downstream reads;
    `dfx_session` is the name the option shipped under and resolves to the same
    key, on the rule the `ChipWorker.init` keywords follow: either spelling
    alone decides, and the two carrying different values is an error rather
    than a silent winner. Returns the same mapping it was given.
    """
    if "dfx_session" not in config:
        return config
    alias = bool(config["dfx_session"])
    if "collect_across_runs" in config and bool(config["collect_across_runs"]) != alias:
        raise ValueError("Worker config gives collect_across_runs and dfx_session different values; pass one of them")
    config["collect_across_runs"] = alias
    return config


def _monotonic() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


# Native allocation takes size_t; the L3 mailbox and BufferDescriptor carry uint64.
_MAX_DEVICE_BYTES = min(ctypes.c_size_t(-1).value, (1 << 64) - 1)

# Bounded re-check interval for a close() joiner waiting on an in-flight
# _CloseAttempt. A joiner normally wakes immediately on the completing thread's
# notify_all(); the timeout is a backstop so that if that notify is skipped (an
# async BaseException landing between publishing `done` and notifying), the
# joiner still re-observes `done` within this interval instead of blocking
# forever.
_CLOSE_JOIN_RECHECK_S = 1.0
# Upper bound on how long close() waits for a cancelled init() to unwind.
# The cancel token is only observed at cooperative points (the child-readiness
# poll and the READY commit gate), so an init blocked inside a native segment
# — ChipWorker.init(), the fork phase — reaches none of them. Past this bound
# close() raises rather than blocking forever; the init epoch is left to
# complete on its own thread.
_CLOSE_CANCEL_UNWIND_TIMEOUT_S = 60.0
# Bounded re-check interval for a RunHandle waiter parked behind the elected
# waiter. Same backstop role as _CLOSE_JOIN_RECHECK_S: if the elected waiter's
# notify_all() is skipped (an async BaseException landing between publishing the
# terminal state and notifying), a parked waiter re-observes that state within
# this interval instead of blocking forever.
_RUN_HANDLE_WAIT_RECHECK_S = 1.0


def _strided_byte_span(shapes: Sequence[int], strides: Sequence[int], itemsize: int) -> int:
    """Bytes from the first element through the last, including stride gaps."""
    if 0 in shapes:
        return 0
    return itemsize * (1 + sum((size - 1) * stride for size, stride in zip(shapes, strides)))


def _copy_span_base(base: int, offset: int) -> int:
    """The address a copy span starts at, ``offset`` bytes into the backing mapped at ``base``.

    The single definition of what a copy offset means. Both ends of every control-plane copy go
    through it: at L2 the Worker advances the base it resolved in this process, at L3+ the chip child
    advances the base its own ``ImportRegistry`` resolved. Neither ever receives an already-advanced
    address, so the two tiers cannot drift on whether an offset was applied once, twice, or by whom.
    """
    return base + offset


def _require_copy_span(extent: int, offset: int, nbytes: int, *, side: str, api: str) -> None:
    """Require ``[offset, offset + nbytes)`` to lie within a backing of ``extent`` bytes.

    Bounded by subtraction rather than by comparing ``offset + nbytes``: Python ints do not wrap, but
    the C++ receive-side gate bounds the same span the same way, and one shape across the boundary is
    what keeps the two from disagreeing about an edge case neither can reach alone.
    """
    if offset < 0:
        raise ValueError(f"Worker.{api}: {side}_offset must be non-negative, got {offset}")
    if nbytes < 0:
        raise ValueError(f"Worker.{api}: nbytes must be non-negative, got {nbytes}")
    if offset > extent or nbytes > extent - offset:
        raise ValueError(f"Worker.{api}: {side} range [{offset}, {offset}+{nbytes}) exceeds the {extent}-byte backing")


# Control sub-commands (written at _OFF_CALLABLE as uint64)
_CTRL_MALLOC = 0
_CTRL_FREE = 1
# Host<->device copy. Both ends are handles: the payload at _OFF_ARGS carries the two descriptors
# and the span (length + one offset per end), and the child resolves each through the ImportRegistry
# that also resolves task arguments — the owner's mapped address is not the child's, and never
# crosses the fork.
_CTRL_COPY_TO = 2
_CTRL_COPY_FROM = 3
# Pre-warm a chip child by callable digest. The child resolves the digest to
# its own target-local slot and prepares that slot so the first run() does not
# pay the H2D upload cost. Sent from the parent right after startup.
_CTRL_PREPARE = 4
# Dynamic post-init register of a ChipCallable. Parent stages the bytes
# in a per-register POSIX shm and writes (digest, shm_name, blob_size) into
# the mailbox; the child mmaps the shm, allocates its own local slot, and
# prepares that slot. See docs/callable-identity-registration.md for the design.
_CTRL_REGISTER = 5
# Symmetric unregister by callable digest. The child drops one local reference
# and frees the target-local slot when the final digest reference is removed.
_CTRL_UNREGISTER = 6
# Dynamic CommDomain allocate / release (collective across the participating
# subset).  Parent stages the request in a POSIX shm whose name is at
# OFF_ARGS+0; for alloc, it also pre-allocates a reply shm whose name is at
# OFF_ARGS+32.  Both shms have a fixed header (see _DOMAIN_REQ_HEADER /
# _DOMAIN_REPLY_HEADER) followed by variable buffer/rank data.
_CTRL_ALLOC_DOMAIN = 7
_CTRL_RELEASE_DOMAIN = 8
# Lazy base-comm init driven from Orchestrator.allocate_domain on first use.
# Request shm carries `<II` header (rank, nranks) + NUL-terminated
# rootinfo_path bytes.  Chip child calls cw.comm_init(rank, nranks,
# rootinfo_path). The serve loop retains the successful handle so subsequent
# CTRL_ALLOC_DOMAIN calls can find it.
_CTRL_COMM_INIT = 9
_CTRL_PY_REGISTER = 10
_CTRL_PY_UNREGISTER = 11
_CTRL_PY_IMPORT_REGISTER = 12
# Explicit Buffer eviction carries its canonical identity in the digest slot.
_CTRL_IMPORT_RELEASE = 13
# Operation names a child puts in its error message when a control command
# fails, so the parent's re-raised text names the operation and not just a
# numeric sub-command. Absent entries fall back to the raw number.
_CTRL_OP_NAMES = {
    _CTRL_REGISTER: "register",
    _CTRL_UNREGISTER: "unregister",
    _CTRL_PY_REGISTER: "py_register",
    _CTRL_PY_IMPORT_REGISTER: "py_register",
    _CTRL_PY_UNREGISTER: "py_unregister",
    _CTRL_IMPORT_RELEASE: "import_release",
}

# 16 and 17 are unused retired control-command numbers and must not be reassigned.
_CTRL_COMMITTED_DEVICE_MEMORY = 18
# L4-to-local-L3 envelope for the Global CommDomain control protocol. The
# enclosed command uses remote_l3_protocol.ControlName; values 18-23 belong to
# chip-child controls.
_CTRL_GLOBAL_DOMAIN_NODE = 24
_CTRL_DEVICE_MEMORY_INFO = 25
_CTRL_OP_NAMES[_CTRL_DEVICE_MEMORY_INFO] = "device_memory_info"
# Distributed Host registration uses generic control_payload transport.
_CTRL_HOST_DDR = 29
_CTRL_OP_NAMES[_CTRL_HOST_DDR] = "host_ddr"
_CALENDAR_PGO_PLATFORMS = ("a5", "a5sim", "a6")
_L3_HOST_MAP_PLATFORMS = ("a2a3", "a5")

# Publish every diagnostic run this chip child has closed. 26 is the delegated
# region control; 27 mirrors worker_manager.h::CTRL_DFX_FLUSH.
_CTRL_DFX_FLUSH = 27
_CTRL_CCU_DOMAIN = 28
_CCU_DOMAIN_REQUEST = struct.Struct("<QQI32si")
_CCU_CONFIRM_PRODUCERS_STOPPED = 11
_CCU_STOP_MISSIONS = 12
_CTRL_BUFFER_EXPORT = 30
_CTRL_FIXED_MEMORY_WINDOW = 31
# Chip-child command 32 belongs to Global CommDomain unmapping.
_CTRL_WSE_GM_RANGE = 33
_CTRL_OP_NAMES[_CTRL_WSE_GM_RANGE] = "wse_gm_range"
_WSE_GM_FRAME = struct.Struct("<QIIQQQQ")
assert _WSE_GM_FRAME.size == 48
_CTRL_OP_NAMES[_CTRL_FIXED_MEMORY_WINDOW] = "fixed_memory_window"
_FIXED_WINDOW_FRAME = struct.Struct("<qqQQ")  # request: core, device, 0, 0; reply: status, 0, base, size
_FIXED_WINDOW_UNAVAILABLE = 1
_FIXED_WINDOW_INVALID_CORE = 2
_CTRL_OP_NAMES[_CTRL_DFX_FLUSH] = "flush_diagnostics"
# The native flush wait takes a millisecond count in a C `int`. The wire field
# is 64-bit, so a malformed frame is clamped here rather than left to fail
# inside the binding with an overflow that says nothing about the cause.
_MAX_FLUSH_TIMEOUT_MS = 2**31 - 1
_CTRL_DELEGATED_REGION = 26
_LOCAL_GLOBAL_CONTROL_HEADER = struct.Struct("<IIQ")
_CTRL_OP_NAMES[_CTRL_GLOBAL_DOMAIN_NODE] = "global_domain"
_CTRL_OP_NAMES[_CTRL_DELEGATED_REGION] = "delegated_region"

# Layout of the CTRL_COMM_INIT request shm.
_COMM_INIT_HEADER = struct.Struct("<II")  # rank (u32), nranks (u32)
assert _COMM_INIT_HEADER.size == 8

_PY_CALLABLE_MAGIC = b"SPYC"
_PY_CALLABLE_VERSION = 1
_PY_CALLABLE_SERIALIZER_CLOUDPICKLE = 1
_PY_CALLABLE_HEADER = struct.Struct("<4sBBHQ")

# Reserved 32-byte region at the start of OFF_ARGS used by _CTRL_REGISTER to
# carry the NUL-terminated POSIX shm name. POSIX shm names on Linux are
# bounded well below this, but the on-wire field is fixed-width to keep
# the layout simple.
#
# _CTRL_ALLOC_DOMAIN uses two such slots back to back at OFF_ARGS (request
# shm at offset 0, reply shm at offset CTRL_SHM_NAME_BYTES).  _CTRL_RELEASE_DOMAIN
# uses only the first slot.
_CTRL_SHM_NAME_BYTES = 32

_COMM_ROOTINFO_DIR = "/tmp"
_COMM_ROOTINFO_NAME_PATTERN = r"pto_multi_comm_([0-9a-f]{32})_([0-9a-f]{1,8})\.bin"
_COMM_ROOTINFO_RE = re.compile(_COMM_ROOTINFO_NAME_PATTERN + r"(?:\.tmp\.[0-9]+)?")
_COMM_DESTROY_MARKER_RE = re.compile(
    _COMM_ROOTINFO_NAME_PATTERN
    + r"\.(?:destroy_failed\.[0-9a-f]{1,16}|destroy_released\.[0-9a-f]{1,16}\.[0-9]+)(?:\.tmp)?"
)
_COMM_BARRIER_MARKER_RE = re.compile(
    r"barrier_" + _COMM_ROOTINFO_NAME_PATTERN + r"_[a-z0-9_]+_[0-9a-f]{1,16}_[0-9]+\.ready(?:\.tmp(?:\.[0-9]+)?)?"
)


def _comm_marker_namespace(token: str) -> str:
    return os.path.join(_COMM_ROOTINFO_DIR, f"simpler-comm-{token}")


def _remove_empty_comm_directory(path: str) -> None:
    try:
        os.rmdir(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


# Domain-allocation request shm layout: 120-byte header + buffer_nbytes (u64) +
# rank_ids (u32).  Buffer specs first so they remain 8-byte aligned regardless
# of rank_count parity; rank_ids come last (u32 has no alignment concern).
_DOMAIN_REQ_HEADER = struct.Struct("<QIIQI92x")
_MPI_DOMAIN_REQUEST = struct.Struct("<8s32s32s")
# fields: allocation_id (u64), rank_count (u32), domain_rank (u32),
#         window_size (u64), buffer_count (u32), workspace_mask (u32),
#         84-byte CommWorkspaceConfig at offset 32, command-specific word (u32)
assert _DOMAIN_REQ_HEADER.size == 120
_DOMAIN_WORKSPACE_CONFIG_OFFSET = 32
_DOMAIN_WORKSPACE_CONFIG = struct.Struct("<IIIII64s")
_DOMAIN_WORKSPACE_MASK_OFFSET = struct.calcsize("<QIIQI")
# Allocation and release use separate requests. The final word carries the
# local Host retention flag on allocation and the reclamation status on release.
_DOMAIN_RETAIN_HOST_OFFSET = _DOMAIN_WORKSPACE_CONFIG_OFFSET + _DOMAIN_WORKSPACE_CONFIG.size
_DOMAIN_RELEASE_STATUS_OFFSET = _DOMAIN_REQ_HEADER.size - 4
assert _DOMAIN_RETAIN_HOST_OFFSET == _DOMAIN_RELEASE_STATUS_OFFSET
_DOMAIN_RELEASE_STATUS_UNCONFIRMED = 0
_DOMAIN_RELEASE_STATUS_RECLAIMED = 1
_DOMAIN_RELEASE_STATUS_RECLAIMED_MARKER_CLEANUP_FAILED = 2
_CTRL_ERR_MARKER_CLEANUP_FAILED = -9

# Domain-allocation reply shm layout: 40-byte header + buffer_ptrs (u64), then
# a presence byte and 128-byte Fabric handle. A zero presence byte means no handle.
_DOMAIN_REPLY_HEADER = struct.Struct("<QQQQI4x")
_DOMAIN_REPLY_FABRIC = struct.Struct("<B128s")
# fields: committed (u64), device_ctx (u64), local_window_base (u64),
#         actual_window_size (u64), buffer_count (u32), padding (4 bytes)
assert _DOMAIN_REPLY_HEADER.size == 40
# `committed` records a cleanup obligation, including an unpublished allocation
# retained after initialization failed. Native code sets it before returning or
# throwing; it does not imply the window is usable. The parent's shm is
# zero-filled, so an unwritten slot records no reported ownership.
_OFF_DOMAIN_REPLY_COMMITTED = 0
_DOMAIN_REPLY_REJECTED = 2

# Control args layout (reuses task mailbox fields when state == _CONTROL_*):
#   offset  8 (_OFF_CALLABLE):  uint64  sub-command
#   offset 16:                  uint64  arg0 (size for malloc/register; ptr for free; region id)
#   offset 40:                  uint64  result (returned ptr from malloc)
_CTRL_OFF_ARG0 = 16
_CTRL_OFF_RESULT = 40
_DEVICE_MEMORY_INFO = struct.Struct("<QQ")
# Mirrors worker_manager.h::DfxFlushReport — session_id, watermark_epoch,
# published, failed. Fixed width so it rides the existing control result slot.
_DFX_FLUSH_REPORT = struct.Struct("<QQQQ")


class _NoBufferConsumerError(RuntimeError):
    """A level >= 3 Worker has no local or Direct MPI child that can consume its Buffer.

    Typed so a caller whose buffers have an in-process consumer instead — the remote L3 runner, whose
    orchestration fn dereferences the backing itself — can tell this refusal apart from every other
    way ``create_buffer`` fails and supply its own backing.
    """


@dataclass
class _CallableRegistration:
    target: Any
    kind: str
    target_namespace: str
    descriptor: bytes
    hashid: str
    digest: bytes
    payload: bytes | None = None
    local_program: _LocalProgram | None = None


def _publish_l4_members(domain: CommDomainHandle | GlobalCommDomainView, plan: WorkerPlan) -> None:
    """Use the same logical member coordinates on the controller and its L3s."""
    nodes = plan.workers
    chips = tuple(node.workers for node in nodes)
    domain.members = tuple(
        replace(
            member,
            node_worker_id=nodes[member.node_worker_id].child_id,
            local_worker_id=chips[member.node_worker_id][member.local_worker_id].child_id,
        )
        for member in domain.members
    )
    domain.attachments = tuple(
        replace(row, node_worker_id=nodes[row.node_worker_id].child_id) for row in domain.attachments
    )
    if isinstance(domain, GlobalCommDomainView):
        domain.contexts = {domain.members[ctx.domain_rank].local_worker_id: ctx for ctx in domain.contexts.values()}


def _validate_global_device_ranks(label: str, global_device_ranks: tuple[int, ...], device_count: int) -> None:
    """One rank per local device, unique and non-negative."""
    if len(global_device_ranks) != device_count:
        raise ValueError(f"{label} must match device_ids length")
    if any(rank < 0 for rank in global_device_ranks) or len(set(global_device_ranks)) != len(global_device_ranks):
        raise ValueError(f"{label} must be unique and non-negative")


@dataclass
class _MpiDirectSessionRuntime:
    topology: MpiDirectTopology
    session_id: int
    hub: _MpiDirectTransportHub
    parent_rank: int = 0
    start_progress: Callable[[], Any] | None = None
    job_failed: Callable[[], bool] | None = None
    progress: Any = None
    session_epoch: int = 1
    active: bool = False
    retired: bool = False
    failure: str = ""
    unavailable_workers: frozenset[int] = frozenset()


_DomainAllocationKey = Union[int, tuple[bytes, int, int]]


@dataclass
class _GlobalNodeDomainState:
    command: GlobalDomainCommand
    prepared_domain_ranks: set[int] = field(default_factory=set)
    descriptors: dict[int, GlobalDomainDescriptor] = field(default_factory=dict)
    local_window_bases: dict[int, int] = field(default_factory=dict)
    mapping_sizes: dict[int, int] = field(default_factory=dict)
    contexts: dict[int, ChipDomainContext] = field(default_factory=dict)
    view: GlobalCommDomainView | None = None
    phase: GlobalDomainPhase = GlobalDomainPhase.PREPARE_EXPORT
    borrowed_handle: CommDomainHandle | None = None


@dataclass(frozen=True)
class _GlobalNodeRuntime:
    worker_id: int
    device_ids: tuple[int, ...]
    platform: str
    comm_profile: str
    global_device_ranks: tuple[int, ...]
    node_rank: int
    node_count: int
    cluster_id: str
    is_remote: bool


class _SharedExclusiveLock:
    """Held by many in shared mode, or by one alone in exclusive mode.

    Run admission and device control both need ordering against each other, but
    not the same amount of it. A control command that belongs to no run needs
    "no run may be admitted while I run" — a property of the worker. Two such
    commands on different chips do not need to exclude *each other*, and making
    them do so serializes every mailbox round-trip in the tree behind one
    mutex. Admission takes this exclusively, control takes it shared.

    Writer-preferring: once a submit is waiting, new shared holders queue behind
    it, so a stream of control commands cannot starve admission.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._shared = 0
        self._exclusive = False
        self._waiting_exclusive = 0

    @contextlib.contextmanager
    def shared(self) -> Iterator[None]:
        """Admit alongside other shared holders; excludes exclusive holders."""
        with self._cv:
            while self._exclusive or self._waiting_exclusive:
                self._cv.wait()
            self._shared += 1
        try:
            yield
        finally:
            with self._cv:
                self._shared -= 1
                if self._shared == 0:
                    self._cv.notify_all()

    @contextlib.contextmanager
    def exclusive(self) -> Iterator[None]:
        """Admit alone: waits out every shared holder and excludes new ones."""
        with self._cv:
            self._waiting_exclusive += 1
            try:
                while self._exclusive or self._shared:
                    self._cv.wait()
            finally:
                self._waiting_exclusive -= 1
            self._exclusive = True
        try:
            yield
        finally:
            with self._cv:
                self._exclusive = False
                self._cv.notify_all()


# Which Workers this thread already holds a control reservation on. One control
# call can be built out of others (a queue out of a region) and the serializer
# it takes is not re-entrant — but the re-entrance is per Worker: a call that
# reaches a *different* Worker owes that Worker its own reservation.
_CONTROL_RESERVATION = threading.local()


def _held_control_reservations() -> set[int]:
    held = getattr(_CONTROL_RESERVATION, "workers", None)
    if held is None:
        held = set()
        _CONTROL_RESERVATION.workers = held
    return held


def _domain_reply_committed(reply_shm: SharedMemory | None) -> bool:
    """Whether the chip owning *reply_shm* reported an allocation to clean up.

    The parent creates the shm zero-filled, so a chip that never ran, never
    allocated, or died before reporting ownership reads as not committed.
    """
    return _domain_reply_ownership(reply_shm) == 1


def _domain_reply_ownership(reply_shm: SharedMemory | None) -> int:
    buf = reply_shm.buf if reply_shm is not None else None
    if buf is None:
        return 0
    return struct.unpack_from("<Q", buf, _OFF_DOMAIN_REPLY_COMMITTED)[0]


def _raise_first(step, items) -> None:
    """Apply ``step`` to every item, then raise the first error it produced.

    Teardown of a resource set is terminal: one handle that cannot be reclaimed
    must not strand the rest, and it must not be reported as success either —
    an unreclaimed device resource is what poisons the worker for its successor.
    """
    first_error: BaseException | None = None
    for item in items:
        try:
            step(item)
        except BaseException as exc:  # noqa: BLE001
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def _raise_cleanup_first(step, items) -> None:
    """Apply ``step`` to every item; terminal cleanup failures outrank clean deferrals."""
    first_terminal: BaseException | None = None
    first_deferred_interrupt: BaseException | None = None
    first_deferred: CommTeardownDeferred | None = None
    for item in items:
        try:
            step(item)
        except CommTeardownDeferred as exc:
            if first_deferred is None:
                first_deferred = exc
        except _DeferredReleaseInterrupted as exc:
            if first_deferred_interrupt is None:
                first_deferred_interrupt = exc
        except BaseException as exc:  # noqa: BLE001
            if _is_deferred_join_interrupt(exc):
                if first_deferred_interrupt is None:
                    first_deferred_interrupt = exc
            elif first_terminal is None:
                first_terminal = exc
    if first_terminal is not None:
        raise first_terminal
    if first_deferred_interrupt is not None:
        raise first_deferred_interrupt
    if first_deferred is not None:
        raise first_deferred


@dataclass
class _ThreadFanoutState:
    item: Any
    claim_lock: Any = field(default_factory=threading.Lock)
    claimed: bool = False
    target_completed: threading.Event = field(default_factory=threading.Event)
    launch_confirmed: bool = False
    attempted_once: bool = False
    terminal_start_failure: bool = False


@dataclass
class _ThreadFanoutCandidate:
    completed: threading.Event = field(default_factory=threading.Event)
    decided: threading.Event = field(default_factory=threading.Event)
    admitted: bool | None = None
    thread: threading.Thread | None = None


@dataclass
class _ThreadFanoutDrainCursor:
    phases: tuple[Any, ...]
    after_phase: Any | None
    next_phase: int = 0

    @property
    def exhausted(self) -> bool:
        return self.next_phase == len(self.phases)

    def advance(self) -> None:
        phase = self.next_phase
        self.phases[phase]()
        self.next_phase = phase + 1
        if self.after_phase is not None:
            self.after_phase(phase)


class _ThreadFanout:
    """Own every possible launch until no target can retain caller state."""

    def __init__(self, items, target, name_prefix: str, after_start, after_phase) -> None:
        self._states = [_ThreadFanoutState(item) for item in items]
        self._target = target
        self._name_prefix = name_prefix
        self._after_start = after_start
        self._after_phase = after_phase
        self._candidates: list[_ThreadFanoutCandidate] = []
        self._first_error: BaseException | None = None

    def _record_error(self, exc: BaseException) -> None:
        if self._first_error is None:
            self._first_error = exc

    def _set_event(self, event: threading.Event) -> None:
        while not event.is_set():
            try:
                event.set()
            except BaseException as exc:  # noqa: BLE001, PERF203
                self._record_error(exc)

    def _wait_event(self, event: threading.Event) -> None:
        while not event.is_set():
            try:
                event.wait()
            except BaseException as exc:  # noqa: BLE001, PERF203
                self._record_error(exc)

    def _publish_decision(self, candidate: _ThreadFanoutCandidate, value: bool) -> None:
        # Admission is one-way.  An interrupt can land after the candidate was
        # admitted but before its rank is recorded as confirmed; cleanup must
        # never retract that publication under a target leaving the gate.
        if candidate.admitted is None:
            candidate.admitted = value
        self._set_event(candidate.decided)

    def _invoke(self, state: _ThreadFanoutState, candidate: _ThreadFanoutCandidate) -> None:
        try:
            self._wait_event(candidate.decided)
            if candidate.admitted is not True:
                return
            with state.claim_lock:
                if state.claimed:
                    return
                state.claimed = True
            try:
                self._target(state.item)
            finally:
                self._set_event(state.target_completed)
        finally:
            self._set_event(candidate.completed)

    def _attempt_start(self, state: _ThreadFanoutState) -> bool | None:
        candidate = _ThreadFanoutCandidate()
        try:
            thread = threading.Thread(
                target=self._invoke,
                args=(state, candidate),
                name=f"{self._name_prefix}{state.item}",
            )
        except Exception as exc:
            self._record_error(exc)
            state.terminal_start_failure = True
            return None
        except BaseException as exc:  # noqa: BLE001
            self._record_error(exc)
            return False
        try:
            candidate.thread = thread
            self._candidates.append(candidate)
            thread.start()
            self._publish_decision(candidate, True)
            state.launch_confirmed = True
            return True
        except Exception as exc:  # noqa: BLE001
            self._record_error(exc)
            self._publish_decision(candidate, False)
            state.terminal_start_failure = True
            return None
        except BaseException as exc:  # noqa: BLE001
            self._record_error(exc)
            self._publish_decision(candidate, False)
            return False

    def _finish_launches(self) -> None:
        # Give every participant one opportunity before retrying an ambiguous
        # BaseException boundary on any one participant.
        for state in self._states:
            if state.attempted_once:
                continue
            if state.launch_confirmed or state.terminal_start_failure:
                state.attempted_once = True
                continue
            result = self._attempt_start(state)
            if result is True and self._after_start is not None:
                self._after_start(state.item)
            state.attempted_once = True

        for state in self._states:
            while not state.launch_confirmed and not state.terminal_start_failure:
                result = self._attempt_start(state)
                if result is True and self._after_start is not None:
                    self._after_start(state.item)

    def _cancel_undecided_candidates(self) -> None:
        for candidate in self._candidates:
            if not candidate.decided.is_set():
                self._publish_decision(candidate, False)

    def _wait_for_targets(self) -> None:
        for state in self._states:
            if state.launch_confirmed:
                self._wait_event(state.target_completed)

    def _join_candidates(self) -> None:
        for candidate in self._candidates:
            thread = candidate.thread
            assert thread is not None
            if not thread._started.is_set():  # noqa: SLF001 -- a cancelled ambiguous start cannot access target state
                continue
            self._wait_event(candidate.completed)
            while True:
                try:
                    thread.join()
                    break
                except BaseException as exc:  # noqa: BLE001, PERF203
                    self._record_error(exc)

    def _drain(self, cursor: _ThreadFanoutDrainCursor) -> None:
        # Every launched candidate may still reference caller-owned state, so
        # this boundary cannot abandon the cursor after an interruption. Keep
        # retrying on a constant stack until ownership is fully drained.
        while True:
            try:
                if cursor.exhausted:
                    return
                cursor.advance()
            except BaseException as exc:  # noqa: BLE001
                self._record_error(exc)

    def run(self) -> None:
        cursor = _ThreadFanoutDrainCursor(
            phases=(
                self._finish_launches,
                self._cancel_undecided_candidates,
                self._wait_for_targets,
                self._join_candidates,
            ),
            after_phase=self._after_phase,
        )
        self._drain(cursor)
        if self._first_error is not None:
            raise self._first_error


def _start_and_join_threads(
    items,
    target,
    *,
    name_prefix: str,
    _after_start: Any | None = None,
    _after_phase: Any | None = None,
) -> None:
    """Start all targets and defer interruptions until every launch is drained.

    ``Thread.start`` may be interrupted after the OS thread exists but before
    it returns. Candidates are owned before start and gated until the launch is
    accepted, so an ambiguous candidate is harmless and can be retried.
    """
    _ThreadFanout(items, target, name_prefix, _after_start, _after_phase).run()


@dataclass
class _IsolatedCallResult:
    value: Any | None = None
    error: BaseException | None = None
    completed: bool = False


def _run_isolated_call(
    result: _IsolatedCallResult,
    operation,
    *,
    name_prefix: str,
    after_success: Any | None = None,
) -> None:
    """Run a control call outside the caller's async-exception boundary."""

    def invoke(_item) -> None:
        try:
            result.value = operation()
            if after_success is not None:
                after_success()
            result.completed = True
        except BaseException as exc:  # noqa: BLE001
            result.error = exc

    _start_and_join_threads((0,), invoke, name_prefix=name_prefix)


@dataclass
class _OwnedSharedMemorySlot:
    shm: SharedMemory | None = None
    owns_name: bool = False
    close_buffer: Any | None = None
    close_mmap: Any | None = None


@dataclass
class _SharedMemoryCreateResult:
    shm: SharedMemory | None = None
    error: BaseException | None = None


class _SharedMemoryOwner:
    """Own fixed named shm slots before any create operation can publish one."""

    def __init__(self, capacity: int) -> None:
        self._slots = [_OwnedSharedMemorySlot() for _ in range(capacity)]
        self._create_cursor = 0
        self._attempted = 0
        self._cleanup_step = 0
        self._cleanup_error: BaseException | None = None

    @staticmethod
    def _create_in_helper(slot: _OwnedSharedMemorySlot, size: int, result: _SharedMemoryCreateResult) -> None:
        while True:
            # Several mailbox control payloads reserve 32 bytes including the
            # trailing NUL for this token. Keep the explicit collision-safe
            # name below that ABI limit while retaining 96 bits of entropy.
            name = f"smp_{uuid.uuid4().hex[:24]}"
            shm = SharedMemory.__new__(SharedMemory)
            shm._name = f"/{name}" if SharedMemory._prepend_leading_slash else name  # noqa: SLF001
            shm._fd = -1  # noqa: SLF001
            shm._mmap = None  # noqa: SLF001
            shm._buf = None  # noqa: SLF001
            slot.shm = shm
            slot.owns_name = False
            try:
                SharedMemory.__init__(shm, name=name, create=True, size=size)
            except FileExistsError as exc:
                if _shm_slot_has_created_resource(slot):
                    slot.owns_name = True
                    result.error = exc
                    return
                slot.shm = None
                continue
            except BaseException as exc:  # noqa: BLE001
                slot.owns_name = _shm_slot_has_created_resource(slot)
                result.error = exc
                return
            slot.owns_name = True
            result.shm = shm
            return

    def create(self, size: int) -> SharedMemory:
        if self._create_cursor >= len(self._slots):
            raise RuntimeError("shared-memory owner capacity exhausted")
        slot = self._slots[self._create_cursor]
        result = _SharedMemoryCreateResult()
        self._attempted = self._create_cursor + 1

        def create_in_helper(_item) -> None:
            try:
                self._create_in_helper(slot, size, result)
            except BaseException as exc:  # noqa: BLE001
                result.error = exc

        _start_and_join_threads((0,), create_in_helper, name_prefix="shm-create-")
        if result.error is not None:
            raise result.error
        shm = result.shm
        if shm is None:
            raise RuntimeError("shared-memory helper completed without a result")
        self._create_cursor += 1
        return shm


def _remember_cleanup_error(first_error: BaseException | None, exc: BaseException) -> BaseException:
    return exc if first_error is None else first_error


def _shm_slot_has_created_resource(slot: _OwnedSharedMemorySlot) -> bool:
    shm = slot.shm
    if shm is None:
        return False
    if os.name == "posix" and getattr(shm, "_fd", -1) >= 0:
        return True
    return getattr(shm, "_mmap", None) is not None or getattr(shm, "_buf", None) is not None


def _release_owned_shm_buffer(slot: _OwnedSharedMemorySlot) -> None:
    shm = slot.shm
    if shm is None:
        return
    if slot.close_buffer is None:
        slot.close_buffer = shm._buf  # noqa: SLF001
    buffer = slot.close_buffer
    if shm._buf is buffer:  # noqa: SLF001
        shm._buf = None  # noqa: SLF001
    if buffer is not None:
        buffer.release()
    slot.close_buffer = None


def _close_owned_shm_mmap(slot: _OwnedSharedMemorySlot) -> None:
    shm = slot.shm
    if shm is None:
        return
    if slot.close_mmap is None:
        slot.close_mmap = shm._mmap  # noqa: SLF001
    mapped = slot.close_mmap
    if shm._mmap is mapped:  # noqa: SLF001
        shm._mmap = None  # noqa: SLF001
    if mapped is not None and not getattr(mapped, "closed", False):
        mapped.close()
    slot.close_mmap = None


def _close_owned_shm_fd(slot: _OwnedSharedMemorySlot) -> None:
    if os.name != "posix" or slot.shm is None:
        return
    shm = slot.shm
    fd = shm._fd  # noqa: SLF001
    if fd < 0:
        return
    shm._fd = -1  # noqa: SLF001
    os.close(fd)


_SHM_CLEANUP_PHASES = 7


class _SharedMemoryCleanupCursor:
    def __init__(self, owner: _SharedMemoryOwner, after_error: Any | None, after_step: Any | None) -> None:
        self._owner = owner
        self._after_error = after_error
        self._after_step = after_step
        self._pending_error: BaseException | None = None
        self._pending_advance = False

    @property
    def exhausted(self) -> bool:
        return self._owner._cleanup_step >= self._owner._attempted * _SHM_CLEANUP_PHASES

    def _finish_step(self) -> None:
        self._owner._cleanup_step += 1
        if self._after_step is not None:
            self._after_step()

    def _queue_error(self, exc: BaseException, *, advance: bool) -> None:
        if self._pending_error is None:
            self._pending_error = exc
            self._pending_advance = advance
        elif self._owner._cleanup_error is None:
            self._owner._cleanup_error = self._pending_error

    def _capture_interruption(self, exc: BaseException) -> None:
        seen: set[int] = set()
        first = exc
        while first.__context__ is not None and id(first) not in seen:
            seen.add(id(first))
            first = first.__context__
        if self._pending_error is None:
            self._pending_error = first
            self._pending_advance = False
        elif self._owner._cleanup_error is None:
            self._owner._cleanup_error = self._pending_error

    def _record_pending_error(self) -> None:
        pending = self._pending_error
        assert pending is not None
        self._owner._cleanup_error = _remember_cleanup_error(self._owner._cleanup_error, pending)
        if self._after_error is not None:
            self._after_error()
        advance = self._pending_advance
        self._pending_error = None
        self._pending_advance = False
        if advance:
            self._finish_step()

    def _run_step(self) -> None:
        slot_index, phase = divmod(self._owner._cleanup_step, _SHM_CLEANUP_PHASES)
        slot = self._owner._slots[slot_index]
        shm = slot.shm
        try:
            if phase == 0:
                slot.owns_name = slot.owns_name or _shm_slot_has_created_resource(slot)
            elif phase == 1:
                if slot.owns_name and os.name == "posix" and shm is not None and shm._name is not None:  # noqa: SLF001
                    resource_tracker.register(shm._name, "shared_memory")  # noqa: SLF001
            elif phase == 2:
                if slot.owns_name and shm is not None:
                    shm.unlink()
            elif phase == 3:
                if slot.owns_name and os.name == "posix" and shm is not None and shm._name is not None:  # noqa: SLF001
                    resource_tracker.register(shm._name, "shared_memory")  # noqa: SLF001
                    resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001
            elif phase == 4:
                _release_owned_shm_buffer(slot)
            elif phase == 5:
                _close_owned_shm_mmap(slot)
            else:
                _close_owned_shm_fd(slot)
        except FileNotFoundError:
            self._finish_step()
        except Exception as exc:  # noqa: BLE001
            self._queue_error(exc, advance=True)
        else:
            self._finish_step()

    def drain(self, pending_interruption: BaseException | None = None) -> None:
        if pending_interruption is not None:
            self._capture_interruption(pending_interruption)
        while not self.exhausted or self._pending_error is not None:
            try:
                if self._pending_error is not None:
                    self._record_pending_error()
                else:
                    self._run_step()
            except BaseException as exc:  # noqa: BLE001
                self._capture_interruption(exc)


def _close_unlink_shms(
    owner: _SharedMemoryOwner,
    *,
    _after_error: Any | None = None,
    _after_step: Any | None = None,
) -> BaseException | None:
    """Drain every owned shm and return the first non-benign cleanup error."""
    pending_interruption: BaseException | None = None
    while True:
        try:
            cursor = _SharedMemoryCleanupCursor(owner, _after_error, _after_step)
            if pending_interruption is None:
                _start_and_join_threads((0,), lambda _item: cursor.drain(), name_prefix="shm-cleanup-")
            else:
                # A setup/fanout interruption is itself a cleanup error, but
                # cannot be allowed to bypass the owner whose names are still
                # live. The cursor records it and drains from the durable step.
                cursor.drain(pending_interruption)
            if not cursor.exhausted:
                cursor.drain()
            return owner._cleanup_error
        except BaseException as exc:  # noqa: BLE001, PERF203
            if pending_interruption is None:
                pending_interruption = exc


def _run_with_owned_shared_memory(
    capacity: int,
    operation,
    *,
    name_prefix: str,
    after_success: Any | None = None,
) -> Any:
    """Run one complete shm lifecycle outside the caller's signal boundary.

    Python delivers ``KeyboardInterrupt`` to the main thread.  Constructing the
    owner inside the isolated helper means an interrupt can either prevent the
    lifecycle from starting, or be deferred until every acquired name has been
    unlinked and closed; it can never abort the caller immediately before its
    cleanup call.
    """
    result = _IsolatedCallResult()

    def run_lifecycle() -> Any:
        owner = _SharedMemoryOwner(capacity)
        value: Any | None = None
        operation_error: BaseException | None = None
        cleanup_error: BaseException | None = None
        cleanup_done = False
        try:
            value = operation(owner)
        except BaseException as exc:  # noqa: BLE001
            operation_error = exc
        while not cleanup_done:
            try:
                cleanup_error = _close_unlink_shms(owner)
                cleanup_done = True
            except BaseException as exc:  # noqa: BLE001
                # This handles a synchronous failure at the cleanup call entry.
                # Caller-directed asynchronous exceptions cannot reach this
                # lifecycle thread.
                operation_error = _remember_cleanup_error(operation_error, exc)
        if operation_error is not None:
            raise operation_error
        if cleanup_error is not None:
            raise cleanup_error
        return value

    _run_isolated_call(result, run_lifecycle, name_prefix=name_prefix, after_success=after_success)
    if result.error is not None:
        raise result.error
    if not result.completed:
        raise RuntimeError("shared-memory lifecycle did not publish an outcome")
    return result.value


def _validate_domain_allocation(
    worker: Worker,
    name: str,
    workers: tuple[int, ...],
    window_size: int,
    buffers: list[CommBufferSpec],
) -> _RunResources:
    """Validate a domain request before any communicator or shm side effect."""
    if worker.level < 3:
        raise RuntimeError("allocate_domain requires level >= 3")
    if worker._worker is None:
        raise RuntimeError("allocate_domain requires a hierarchical Worker (_start_hierarchical ran)")
    resources = worker._building_run_resources
    if resources is None:
        raise RuntimeError("allocate_domain is only valid while a run's graph is being built")
    if not workers:
        raise ValueError("allocate_domain: workers must be non-empty")
    if len(set(workers)) != len(workers):
        raise ValueError(f"allocate_domain: workers contains duplicates: {workers}")
    device_ids = worker._native_comm_workers()
    for worker_id in workers:
        if worker_id not in device_ids:
            raise ValueError(f"allocate_domain: worker_id {worker_id} outside the local communicator")
    if window_size <= 0:
        raise ValueError("allocate_domain: window_size must be positive")
    buffer_names = [buffer.name for buffer in buffers]
    if len(set(buffer_names)) != len(buffer_names):
        raise ValueError(f"allocate_domain: duplicate buffer names: {buffer_names}")
    total_buffer_nbytes = sum(int(buffer.nbytes) for buffer in buffers)
    if total_buffer_nbytes > window_size:
        raise ValueError(
            f"allocate_domain: buffers sum to {total_buffer_nbytes} bytes, exceeds window_size={window_size}"
        )
    if name in worker._live_domains:
        raise ValueError(f"allocate_domain: domain {name!r} already live")
    return resources


def _allocate_local_slot(registry: dict[int, Any]) -> int:
    for i in range(MAX_REGISTERED_CALLABLE_IDS):
        if i not in registry:
            return i
    raise RuntimeError(
        "LOCAL_SLOT_EXHAUSTED: no free target-local callable slots "
        f"(MAX_REGISTERED_CALLABLE_IDS={MAX_REGISTERED_CALLABLE_IDS})"
    )


def _install_local_identity(
    registry: dict[int, Any],
    identity_table: dict[bytes, int],
    identity_refs: dict[bytes, int],
    digest: bytes,
    target: Any,
) -> int:
    if len(digest) != CALLABLE_HASH_DIGEST_BYTES:
        raise RuntimeError(f"callable digest must be {CALLABLE_HASH_DIGEST_BYTES} bytes")
    slot = identity_table.get(digest)
    if slot is not None:
        identity_refs[digest] = identity_refs.get(digest, 1) + 1
        return int(slot)
    slot = _allocate_local_slot(registry)
    registry[slot] = target
    identity_table[digest] = slot
    identity_refs[digest] = 1
    return slot


def _remove_local_identity(
    registry: dict[int, Any],
    identity_table: dict[bytes, int],
    identity_refs: dict[bytes, int],
    digest: bytes,
) -> tuple[int | None, bool]:
    slot = identity_table.get(digest)
    if slot is None:
        return None, False
    refs = identity_refs.get(digest, 1) - 1
    if refs > 0:
        identity_refs[digest] = refs
        return int(slot), False
    identity_refs.pop(digest, None)
    identity_table.pop(digest, None)
    registry.pop(int(slot), None)
    return int(slot), True


def _pack_py_callable_payload(target) -> bytes:
    payload = cloudpickle.dumps(target)
    return (
        _PY_CALLABLE_HEADER.pack(
            _PY_CALLABLE_MAGIC,
            _PY_CALLABLE_VERSION,
            _PY_CALLABLE_SERIALIZER_CLOUDPICKLE,
            0,
            len(payload),
        )
        + payload
    )


def _import_registration(target: str, *, mailbox: bool) -> _CallableRegistration:
    module, qualname = parse_python_import_target(target)
    descriptor = build_python_import_descriptor(module, qualname)
    hashid = compute_callable_hashid(descriptor)
    return _CallableRegistration(
        target=target,
        kind="PYTHON_IMPORT",
        target_namespace="LOCAL_PYTHON" if mailbox else "REMOTE_TASK_DISPATCHER",
        descriptor=descriptor,
        hashid=hashid,
        digest=hashid_to_digest(hashid),
        payload=target.encode("utf-8"),
    )


def _build_callable_registration(worker: Worker, target, *, disable_pgo: bool = False) -> _CallableRegistration:
    if not isinstance(disable_pgo, bool):
        raise TypeError("disable_pgo must be a bool")
    if disable_pgo:
        if (
            not isinstance(target, ChipCallable)
            or worker._config.get("platform") not in _CALENDAR_PGO_PLATFORMS  # noqa: SLF001
            or worker._config.get("runtime") != "host_build_graph"  # noqa: SLF001
        ):
            raise ValueError(
                "disable_pgo=True requires a ChipCallable on an A5 host_build_graph Worker "
                "(L2, L3 or a declared tree) or an A6 host_build_graph L2 Worker"
            )
        target = target._with_calendar_pgo_disabled()  # noqa: SLF001
    if isinstance(target, ChipCallable):
        platform, runtime = worker._config["platform"], worker._config["runtime"]
        descriptor = build_chip_callable_descriptor(
            target=target,
            platform=platform,
            runtime=runtime,
        )
        hashid = compute_callable_hashid(descriptor)
        return _CallableRegistration(
            target=target,
            kind="CHIP_CALLABLE",
            target_namespace="LOCAL_CHIP",
            descriptor=descriptor,
            hashid=hashid,
            digest=hashid_to_digest(hashid),
            payload=None,
        )
    if not callable(target):
        raise TypeError("Worker.register: non-ChipCallable target must be callable")
    require_synchronous_callback(target, "Worker.register: Python target")
    payload = _pack_py_callable_payload(target)
    descriptor = build_python_serialized_descriptor(payload)
    hashid = compute_callable_hashid(descriptor)
    return _CallableRegistration(
        target=target,
        kind="PYTHON_SERIALIZED",
        target_namespace="LOCAL_PYTHON",
        descriptor=descriptor,
        hashid=hashid,
        digest=hashid_to_digest(hashid),
        payload=payload,
    )


def _descriptor_digest(descriptor: bytes) -> bytes:
    return hashid_to_digest(compute_callable_hashid(descriptor))


def _validate_descriptor_digest(*, expected: bytes, descriptor: bytes, context: str) -> None:
    actual = _descriptor_digest(descriptor)
    if actual != expected:
        raise RuntimeError(
            f"HASHID_DESCRIPTOR_MISMATCH: {context} requested {_format_digest(expected)} "
            f"but payload is {_format_digest(actual)}"
        )


def _validate_chip_payload_digest(
    callable_obj: ChipCallable,
    digest: bytes,
    *,
    platform: str = "",
    runtime: str = "",
    context: str,
) -> None:
    descriptor = build_chip_callable_descriptor(target=callable_obj, platform=platform, runtime=runtime)
    _validate_descriptor_digest(expected=digest, descriptor=descriptor, context=context)


def _read_chip_callable(buf: memoryview) -> ChipCallable:
    with _ctrl_payload(buf, what="CTRL_REGISTER") as payload:
        return ChipCallable.from_bytes(bytes(payload))


def _load_py_callable_from_payload(payload: bytes):
    _version, _serializer, serializer_payload = parse_python_callable_payload(payload)
    fn = cloudpickle.loads(serializer_payload)
    if not callable(fn):
        raise RuntimeError(f"python callable payload decoded to non-callable {type(fn).__name__}")
    require_synchronous_callback(fn, "decoded Python callable")
    return fn


def _load_py_import_target(target: str):
    module_name, qualname = parse_python_import_target(target)
    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"python import target {target!r} is not callable")
    require_synchronous_callback(obj, f"python import target {target!r}")
    return obj


def _read_control_digest(buf) -> bytes:
    return bytes(buf[_OFF_CONTROL_CALLABLE_HASH : _OFF_CONTROL_CALLABLE_HASH + CALLABLE_HASH_DIGEST_BYTES])


_IDENTITY_WIRE = struct.Struct(f"<{OWNER_INSTANCE_ID_BYTES}sQI")
assert _IDENTITY_WIRE.size <= CALLABLE_HASH_DIGEST_BYTES


def _pack_identity_wire(identity: CanonicalIdentity) -> bytes:
    """CanonicalIdentity's three meaningful fields, packed to fit the digest-sized control slot
    _CTRL_IMPORT_RELEASE reuses. Deliberately not the identity's own bytes — see
    ``CanonicalIdentity``'s binding docstring on why it exposes no ``pack()``: this reconstructs
    the wire form field-by-field, the same way ``remote_l3_protocol.py`` encodes one for the
    cross-machine wire, rather than dumping the object's raw memory.
    """
    body = _IDENTITY_WIRE.pack(identity.owner_instance_id, identity.buffer_id, identity.generation)
    return body.ljust(CALLABLE_HASH_DIGEST_BYTES, b"\x00")


def _unpack_identity_wire(buf: bytes) -> CanonicalIdentity:
    owner_instance_id, buffer_id, generation = _IDENTITY_WIRE.unpack_from(buf, 0)
    return CanonicalIdentity(owner_instance_id, buffer_id, generation)


def _read_task_digest(buf) -> bytes:
    return bytes(buf[_OFF_TASK_CALLABLE_HASH : _OFF_TASK_CALLABLE_HASH + CALLABLE_HASH_DIGEST_BYTES])


def _read_request_frame_header(buf: memoryview) -> tuple[int, int, int]:
    """Read one request frame's header: ``(entry index, entry generation, frame generation)``.

    This is what binds a payload to the run it belongs to. The child checks the entry generation
    against the entry itself before acting on anything in the frame, so a frame left over from a
    previous occupant of that entry is refused rather than executed under the new identity.
    """
    return (
        struct.unpack_from("=Q", buf, _OFF_FRAME_ENTRY_INDEX)[0],
        struct.unpack_from("=Q", buf, _OFF_FRAME_ENTRY_GENERATION)[0],
        struct.unpack_from("=Q", buf, _OFF_FRAME_GENERATION)[0],
    )


class _RunEntryIdentity(NamedTuple):
    run_id: int
    slot_id: int
    generation: int
    dispatch_id: int
    task_slot: int
    group_index: int
    group_size: int


class _TracedDispatch:
    """Trace fields belong to one dispatch, even when the parent reuses the mailbox entry."""

    identity: _RunEntryIdentity
    trace_attrs: str = ""
    trace_key: str = ""

    def dispatch_trace_key(self, parent_pid: int) -> str:
        if not self.trace_key:
            item = self.identity
            self.trace_key = (
                f"{parent_pid:x}.{item.run_id:x}.{item.task_slot:x}.{item.group_index:x}.{item.dispatch_id:x}"
            )
        return self.trace_key


def _read_run_entry_identity(buf: memoryview) -> _RunEntryIdentity:
    return _RunEntryIdentity(*struct.unpack_from("=7Q", buf, _OFF_ENTRY_RUN_ID))


def _can_deliver_unrequested(live_execution: bool, pending_activation: bool, entry_addrs: list[int]) -> bool:
    """Prefer activation, then deliver on idle or when every entry is occupied."""
    if pending_activation:
        return False
    # An odd generation denotes an occupied entry. One free entry rules out pressure.
    return not live_execution or all(_mailbox_load_u64(addr + _OFF_ENTRY_GENERATION) & 1 for addr in entry_addrs)


def _write_error_fields(buf, code: int, msg: str, code_offset: int, message_offset: int) -> None:
    """Write an error code and NUL-terminated, zero-padded UTF-8 message."""
    struct.pack_into("i", buf, code_offset, code)
    encoded = msg.encode("utf-8", "replace")
    n = min(len(encoded), MAILBOX_ERROR_MSG_SIZE - 1)
    buf[message_offset : message_offset + n] = encoded[:n]
    buf[message_offset + n : message_offset + MAILBOX_ERROR_MSG_SIZE] = b"\x00" * (MAILBOX_ERROR_MSG_SIZE - n)


def _write_entry_error(buf: memoryview, code: int, msg: str = "") -> None:
    """Write an error pair into one run-state entry before its terminal state."""
    _write_error_fields(buf, code, msg, _OFF_ENTRY_ERROR, _OFF_ENTRY_ERROR_TEXT)


def _write_entry_admissible_sets(entry_addr: int, sets: int) -> None:
    """Publish measured capacity before physical END or semantic terminal.

    The child retains the entry after END and may update this figure at terminal.
    Both accesses are atomic; zero means this endpoint reports no measurement.
    """
    _mailbox_store_i32(entry_addr + _OFF_ENTRY_ADMISSIBLE_SETS, int(sets))


def _publish_native_promotion(entry_addr: int, entry_buf: memoryview, identity: tuple, disposition: int) -> bool:
    """Publish a staged run's promotion to native preparation, writing only the disposition word.

    The state word is the parent's handoff: the parent takes a staged run by compare-exchanging
    ``_FRAME_STAGED`` to ``_ACTIVATE``, and that command is lost if anyone else stores over it. So
    this writes the disposition alone — the endpoint reads it on every staged poll — and the only
    transition of the state word out of ``_FRAME_STAGED`` remains the parent's exchange. Reading
    the state word here and storing it back would not exclude that exchange; not writing it does.

    The disposition word has a single writer, this child, and its one reader takes it only while
    the run is staged under the identity it checks, so a write that lands after the parent's
    exchange is never read. Returns whether the promotion was published.
    """
    if disposition != _NATIVE_PREPARED:
        return False
    if _read_run_entry_identity(entry_buf) != identity:
        return False
    _mailbox_store_i32(entry_addr + _OFF_ENTRY_PREPARATION_DISPOSITION, disposition)
    return True


class _RequestHeaderInvalid(Exception):
    """A request frame header no publication into this endpoint could have written.

    Distinct from a *stale* header, and the distinction decides who answers for it.

    A stale header is a legal race: the parent released the entry and, in the same step, reclaimed
    the frame from its own record, so the header still names a real entry at a generation that has
    moved on. Nothing waits on it — the parent's reclamation is its own evidence — so the child
    returns the frame and touches no entry.

    An invalid header is one that could not have been published at all: an entry index outside this
    endpoint's table, or an even generation, which publication never writes. The child therefore
    cannot name the run the frame belongs to, which leaves it no entry it may publish into and no
    successor it may charge; and the parent, holding a record that still looks live, has no
    reclamation of its own to make. So neither side can resolve it locally, and the bounded outcome
    is this endpoint's own stop: every run it still holds gets a terminal under one reason, and no
    run of a different identity is written to at all.
    """


def _return_request_frame(frame_addr: int, entry_addr: int, frame_generation: int) -> None:
    """Hand one request frame back to the parent, having copied its payload out.

    The frame's own state word first and the consumption ACK last. The parent treats that ACK
    alone as permission to refill the frame, so every store this side makes must precede it: an
    ``_IDLE`` landing after the parent has published the next payload erases a ``_TASK_READY``,
    and the task it carried is then never served and its run never terminates. Both stores are
    release stores, so whoever observes the ACK observes the ``_IDLE`` before it.

    A level, not a pulse: the parent compares this value with the generation of the frame it
    published, so an echo it does not see on one poll it sees on the next.
    """
    _mailbox_store_i32(frame_addr + _OFF_STATE, _IDLE)
    _mailbox_store_u64(entry_addr + _OFF_ENTRY_FRAME_CONSUMED_GENERATION, frame_generation)


def _abandon_request_frame(frame_addr: int) -> None:
    """Stop re-reading a frame this side may not acknowledge, claiming no entry at all.

    The header is the only thing identifying the frame's owner, so when it does not name a live
    occupant this side has nothing it may publish: the ACK would be a store into whichever run
    holds that entry now, and an error report would be charged to it. Resetting the frame's own
    state word is this side's whole obligation.

    Whether anybody is still waiting afterwards is not this function's claim — it depends on which
    of the two cases :class:`_RequestHeaderInvalid` describes the caller is in, and the caller
    decides that before calling.
    """
    _mailbox_store_i32(frame_addr + _OFF_STATE, _IDLE)


def _config_diagnostics_any(cfg: CallConfig) -> bool:
    """Mirror of `CallConfig::diagnostics_any()`, which nanobind does not bind."""
    return bool(
        cfg.enable_chip_swimlane
        or cfg.enable_core_swimlane
        or cfg.enable_dump_args
        or cfg.enable_pmu
        or cfg.enable_dep_gen
        or cfg.enable_scope_stats
    )


class _DispatchProvenance(NamedTuple):
    """Which submission one chip run serves, as the native lane receives it.

    Field names match the native entry points' keyword arguments, so a caller
    splats this rather than restating them. The default is "nothing stated": an
    empty nonce, which the native side treats as the absent value and a reader
    refuses to match on. Never a zeroed identity.
    """

    owner_instance_id: bytes = b""
    chip_rank: int = 0
    capture_index: int = 0
    task_slot: int = 0
    group_index: int = 0
    group_size: int = 0


def _write_dispatch_identity_sidecar(
    output_prefix: str,
    *,
    frame_identity: tuple[int, int, int, int, int, int, int],
    chip_rank: int,
    capture_index: int,
    callable_digest: bytes,
    owner_instance_id: bytes,
) -> None:
    """Write parent-DAG identity beside one Rank-local diagnostic artifact."""
    run_id, pipeline_slot, generation, endpoint_dispatch_id, task_slot, group_index, group_size = frame_identity
    if run_id == 0 or generation == 0 or endpoint_dispatch_id == 0 or group_size == 0 or group_index >= group_size:
        raise RuntimeError(f"invalid diagnostic task frame identity {frame_identity}")
    os.makedirs(output_prefix, exist_ok=True)
    path = os.path.join(output_prefix, "dispatch_identity.json")
    temporary_path = f"{path}.{os.getpid()}.tmp"
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "task_slot": task_slot,
        "group_index": group_index,
        "group_size": group_size,
        # This runs in the ChipWorker child serving the dispatch, so the pid is
        # that child's own — the one whose `host.<pid>.log` holds the
        # `chip.run.runner_run` window bracketing this capture's device work.
        # Nothing else joins the two artifacts: the members of one group share
        # `run_id`, `endpoint_dispatch_id`, `pipeline_slot` and `generation`, so
        # without this the offline placement cannot tell one Rank's window from
        # another's when both run the same shape.
        "host_pid": os.getpid(),
        # The submitting Worker's incarnation nonce, which a retained artifact
        # publishes too. A pid recycles and a capture index restarts at zero, so
        # this is what separates two incarnations writing under one prefix; it is
        # never derived from either.
        "owner_instance_id": owner_instance_id.hex(),
        "chip_rank": chip_rank,
        "local_capture_index": capture_index,
        "endpoint_dispatch_id": endpoint_dispatch_id,
        "pipeline_slot": pipeline_slot,
        "pipeline_generation": generation,
        "callable_digest": callable_digest.hex(),
    }
    with open(temporary_path, "w") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    os.replace(temporary_path, path)


def _format_digest(digest: bytes) -> str:
    return "sha256:" + digest.hex()


def _handle_py_callable_control(
    buf,
    registry: dict[int, Any],
    identity_table: dict[bytes, int],
    identity_refs: dict[bytes, int],
    sub_cmd: int,
    *,
    context: str,
    orchestration: bool = False,
) -> None:
    digest = _read_control_digest(buf)
    payload = b""
    if sub_cmd in (_CTRL_PY_REGISTER, _CTRL_PY_IMPORT_REGISTER):
        with _ctrl_payload(buf, what="Python callable") as staged:
            payload = bytes(staged)
    _apply_py_callable_control(
        registry, identity_table, identity_refs, sub_cmd, digest, payload, context=context, orchestration=orchestration
    )


def _apply_py_callable_control(
    registry, identity_table, identity_refs, sub_cmd, digest, payload, *, context, orchestration=False
):
    if sub_cmd == _CTRL_PY_REGISTER:
        descriptor = build_python_serialized_descriptor(payload)
        _validate_descriptor_digest(expected=digest, descriptor=descriptor, context=f"{context} python callable")
        if digest in identity_table:
            identity_refs[digest] = identity_refs.get(digest, 1) + 1
            return
        _install_local_identity(
            registry,
            identity_table,
            identity_refs,
            digest,
            _load_py_callable_from_payload(payload),
        )
    elif sub_cmd == _CTRL_PY_IMPORT_REGISTER:
        target = payload.decode("utf-8")
        module, qualname = parse_python_import_target(target)
        descriptor = build_python_import_descriptor(module, qualname)
        _validate_descriptor_digest(expected=digest, descriptor=descriptor, context=f"{context} python import")
        if digest in identity_table:
            identity_refs[digest] = identity_refs.get(digest, 1) + 1
            return
        fn = _load_py_import_target(target)
        if orchestration:
            validate_child_orchestration(fn)
        _install_local_identity(registry, identity_table, identity_refs, digest, fn)
    elif sub_cmd == _CTRL_PY_UNREGISTER:
        _remove_local_identity(registry, identity_table, identity_refs, digest)
    else:
        raise RuntimeError(f"{context}: unknown control sub-command {int(sub_cmd)}")


def _mailbox_addr(shm: SharedMemory) -> int:
    buf = shm.buf
    assert buf is not None
    return ctypes.addressof(ctypes.c_char.from_buffer(buf))


def _mailbox_extent(shm: SharedMemory) -> int:
    """Bytes reachable from ``_mailbox_addr(shm)``.

    Read off the mapping rather than recomputed from the grant: the C++
    registration checks the grant's entry table and argument slots against this number, so a
    size derived from the grant would make the check compare the claim with
    itself. ``shm.buf`` is the mapping ``_mailbox_addr`` takes its address
    from, so its length is the extent that address is good for.
    """
    buf = shm.buf
    assert buf is not None
    return buf.nbytes


def _native_mailbox_addr(worker: _Worker, shm: SharedMemory) -> int:
    """Give the native endpoint a mapping independent of Python finalization."""
    return worker._map_mailbox(shm._fd, _mailbox_extent(shm))  # noqa: SLF001 -- POSIX SharedMemory backing


def _require_matching_pids(shms: list[SharedMemory], pids: list[int], kind: str) -> None:
    """Guard the shm/pid pairing the C++ liveness check depends on.

    Registering a mailbox against the wrong child pid would make the endpoint
    watch an unrelated process, so a length mismatch is rejected instead of
    being silently truncated by ``zip``.
    """
    if len(shms) != len(pids):
        raise RuntimeError(f"{kind} worker shm/pid count mismatch: {len(shms)} mailboxes, {len(pids)} pids")


def _buffer_field_addr(buf, offset: int) -> int:
    """Absolute address of a field inside a shared-memory buffer.

    Used to feed `_mailbox_load_i32` / `_mailbox_store_i32`, which operate on
    raw pointers so the acquire/release semantics match the C++ side
    (worker_manager.cpp::read_mailbox_state / write_mailbox_state).
    """
    return ctypes.addressof(ctypes.c_char.from_buffer(buf)) + offset


def _child_used_a5_core_swimlane(shm: SharedMemory) -> bool:
    buf = shm.buf
    return buf is not None and bool(_mailbox_load_i32(_buffer_field_addr(buf, _OFF_A5_CORE_SWIMLANE_USED)))


def _request_child_shutdown(buf) -> None:
    """Ask the child owning this mailbox to leave its serve loop.

    Sole Python writer of the termination request; the C++ local endpoint is
    the other writer. The sticky ``_OFF_SHUTDOWN`` word goes first so a child
    sampling it between the two stores already leaves by the shutdown path;
    the ``_SHUTDOWN`` state word follows for a child parked on that word alone.
    """
    _mailbox_store_i32(_buffer_field_addr(buf, _OFF_SHUTDOWN), _SHUTDOWN_REQUESTED)
    _mailbox_store_i32(_buffer_field_addr(buf, _OFF_STATE), _SHUTDOWN)


def _write_error(buf, code: int, msg: str = "") -> None:
    """Write an (error code, message) tuple into the mailbox error region.

    The message is UTF-8-encoded and truncated to ``MAILBOX_ERROR_MSG_SIZE - 1``
    bytes so a NUL terminator always fits — the C++ reader assumes
    NUL-terminated content. On success (code=0) callers may pass an empty
    message; the region is zero-padded.
    """
    _write_error_fields(buf, code, msg, _OFF_ERROR, MAILBOX_OFF_ERROR_MSG)


def _read_error_msg(buf) -> str:
    """Read the mailbox error message, trimming at the first NUL."""
    raw = bytes(buf[MAILBOX_OFF_ERROR_MSG : MAILBOX_OFF_ERROR_MSG + MAILBOX_ERROR_MSG_SIZE])
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("utf-8", "replace")


class _PreparationCleanupError(RuntimeError):
    """Two causes share one bounded mailbox slot."""


def _format_exc(prefix: str, exc: BaseException) -> str:
    if isinstance(exc, _PreparationCleanupError):
        return f"{exc} ({prefix})"
    return f"{prefix}: {type(exc).__name__}: {exc}"


def _reexport_args_from_mailbox(buf, worker: Worker) -> tuple[TaskArgs, list[bytes], dict[CanonicalIdentity, Buffer]]:
    """Re-export the mailbox tensor args for an orchestrator (nested L4→L3) child.

    Each received ref's backing is re-exported (per-backing, no map, canonical identity preserved), and
    a new ref carrying the original view (byte_offset / shapes / strides / dtype) is built over it. The
    inner orch fn forwards these to L2 with no map cost (no descriptor pass-through); dependency
    inference keys on the invariant identity. The compute leaf downstream maps lazily.

    Re-export is per-tensor; the container is the same ``TaskArgs`` the submitter built, so the
    scalars ride across unchanged and an orch fn reads its args the same way at every level.
    """
    args_ptr = _buffer_field_addr(buf, _OFF_TASK_ARGS_BLOB)
    args = read_args_from_blob(args_ptr, _MAILBOX_ARGS_CAPACITY)
    out = TaskArgs()
    borrowed: dict[CanonicalIdentity, Buffer] = {}
    context = worker._owner_endpoint_context(mailbox=True)
    for i in range(args.tensor_count()):
        ref = args.tensor(i)
        desc = ref.buffer
        if context.borrows_mailbox_storage(desc):
            h_prime = borrowed.get(desc.identity)
            if h_prime is None:
                borrowed[desc.identity] = h_prime = re_export(desc)
            elif h_prime.to_descriptor() != desc:
                raise ValueError("conflicting descriptors for a borrowed mailbox input")
        else:
            h_prime = worker._reexport(desc)
        out.add_tensor(
            h_prime.tensor(
                shapes=ref.shapes,
                dtype=ref.dtype,
                strides=ref.strides,
                byte_offset=ref.byte_offset,
            ),
            args.tag(i),
            transfer=args.transfer(i),
        )
    for i in range(args.scalar_count()):
        out.add_scalar(args.scalar(i))
    return out, args._callable_refs(), borrowed


# Idle mailbox polls between `getppid()` samples in a forked child. One poll
# costs ~0.1 us, so this samples roughly every 100 us — fast enough that an
# orphan is reaped before it is noticeable, cheap enough to be lost in the
# noise of the poll itself.
_PARENT_LIVENESS_POLL_INTERVAL = 1000


class _NestedMailboxRun:
    """A child invocation owns its entry and borrowed handles until result delivery."""

    def __init__(
        self,
        worker: Worker,
        entry: memoryview,
        submit: Callable[[contextlib.ExitStack], RunHandle],
        relay: Callable[[], None],
        staged: bool,
    ):
        self.worker = worker
        self.entry = entry[:]
        self.addr = _buffer_field_addr(entry, 0)
        self.generation = _mailbox_load_u64(self.addr + _OFF_ENTRY_GENERATION)
        self.identity = _read_run_entry_identity(entry)
        self.submit = submit
        self.relay = relay
        self.staged = staged
        self.owners = contextlib.ExitStack()
        self.build: Future[RunHandle] | None = None
        self.run: RunHandle | None = None

    def publish(self) -> None:
        if self.staged:
            # The L3 callback has not run. Only the incoming frame has been decoded.
            _mailbox_store_i32(self.addr + _OFF_ENTRY_PREPARATION_DISPOSITION, _VALIDATED_ONLY)
            _mailbox_store_i32(self.addr + _OFF_ENTRY_STATE, _FRAME_STAGED)

    def _check_identity(self) -> None:
        if (
            _mailbox_load_u64(self.addr + _OFF_ENTRY_GENERATION) != self.generation
            or _read_run_entry_identity(self.entry) != self.identity
        ):
            raise _RequestHeaderInvalid("stale nested run-state entry")

    def progress(self, active: int, builder: ThreadPoolExecutor) -> bool:
        """Return true only after this invocation's terminal state is visible."""
        if self.run is None and self.build is None:
            if self.staged:
                state = _mailbox_load_i32(self.addr + _OFF_ENTRY_STATE)
                if state == _CANCEL_STAGED:
                    return self._finish(1, "predecessor failed before launch")
                if state != _ACTIVATE:
                    return False
            if not self.worker._can_submit_dispatched(active):
                return False
            self._check_identity()
        if self.run is None:
            try:
                if active and self.build is None:
                    # The receiver must deliver the front result even when
                    # the next callback waits on its own TaskCompletion.
                    self.build = builder.submit(self.submit, self.owners)
                if self.build is not None and not self.build.done():
                    return False
                self.run = self.build.result() if self.build is not None else self.submit(self.owners)
            except Exception as exc:  # noqa: BLE001 -- failures belong to this request.
                return self._finish(1, _format_exc("child_worker level=3", exc))
            _mailbox_store_i32(self.addr + _OFF_ENTRY_ACCEPTED, _TASK_ACCEPTED)
            # Request semantic observation once. The nonblocking done probe alone
            # does not request copyback from execution-only endpoints.
            self.worker.wait_any((self.run,), timeout=0)
        if not self.run.done:
            return False
        try:
            self.run.result()
        except Exception as exc:  # noqa: BLE001 -- report through this run's entry.
            return self._finish(1, _format_exc("child_worker level=3", exc))
        return self._finish(0, "")

    def _finish(self, code: int, message: str) -> bool:
        self._check_identity()
        self.owners.close()
        self.relay()
        _write_entry_error(self.entry, code, message)
        _mailbox_store_i32(self.addr + _OFF_ENTRY_STATE, _TASK_DONE if code == 0 else _TASK_FAILED)
        self.entry.release()
        return True

    def close(self) -> None:
        self.owners.close()
        self.entry.release()


def _run_mailbox_loop(
    buf,
    state_addr: int,
    *,
    handle_task,
    handle_control,
    on_shutdown=None,
) -> None:
    """The mailbox state machine every forked child runs.

    Sole waiter on a child mailbox: sub workers, nested next-level workers and
    chip processes all reach the parent through this one loop, differing only
    in what they do with a task and which control sub-commands they accept.

    `handle_task(frame_buf, entry_buf)` and `handle_control(sub_cmd)` each return
    an ``(error_code, message)`` pair and are responsible for catching their own
    exceptions, because the message wording is what the parent re-raises and
    only the caller knows its own context. The pair is published to the run's
    own entry *before* its DONE state, so the parent never observes completion
    without the matching error report.

    A nested L3 with multiple slots returns a pending invocation instead.
    Its request frame is reusable once decoded. Its run-state entry stays
    live through activation, device execution and result delivery.

    `on_shutdown()` runs on SHUTDOWN before the loop exits, for children that
    own a nested Worker; per-child resource teardown that must survive an
    exception belongs in the caller's own ``finally``.

    A parent that dies without sending SHUTDOWN (SIGKILL from a timeout, an OOM
    kill, a cancelled CI job) would otherwise leave this loop polling a mailbox
    nobody writes to, for the lifetime of the machine. The loop therefore
    samples its own parent and leaves by the SHUTDOWN path once it changes.

    Termination is read from the sticky ``_OFF_SHUTDOWN`` word as well as the
    state word: the ``_CONTROL_DONE`` this loop publishes for an in-flight
    control command overwrites a concurrent ``_SHUTDOWN`` store, and only the
    sticky word survives that.
    """
    parent_pid = os.getppid()
    liveness_countdown = _PARENT_LIVENESS_POLL_INTERVAL
    shutdown_addr = _buffer_field_addr(buf, _OFF_SHUTDOWN)
    mailbox_addr = _buffer_field_addr(buf, 0)
    # Both pools. A request frame carries one submission's bytes; the run-state
    # entry its header names carries the run.
    frame_bufs = [
        buf[(1 + index) * MAILBOX_FRAME_SIZE : (2 + index) * MAILBOX_FRAME_SIZE]
        for index in range(MAILBOX_REQUEST_FRAMES)
    ]
    frame_addrs = [mailbox_addr + (1 + index) * MAILBOX_FRAME_SIZE for index in range(MAILBOX_REQUEST_FRAMES)]
    pending: list[_NestedMailboxRun] = []
    live_entry_count = (len(buf) - MAILBOX_RUN_ENTRY_TABLE_OFFSET) // MAILBOX_RUN_ENTRY_STRIDE

    def serve_one_request(frame_index: int) -> None:
        """Run the submission on `frame_index` and publish it into its own entry."""
        frame_buf = frame_bufs[frame_index]
        frame_addr = frame_addrs[frame_index]
        entry_index, entry_generation, frame_generation = _read_request_frame_header(frame_buf)
        if entry_index >= live_entry_count or entry_generation % 2 == 0:
            # Checked before the index is used to compute an address: an out-of-range header would
            # otherwise store into whatever follows the entry table in this mapping, and an even
            # generation names no publication at all.
            _abandon_request_frame(frame_addr)
            raise _RequestHeaderInvalid(
                f"request frame {frame_index} names entry {entry_index} at generation "
                f"{entry_generation}, which no publication into this endpoint's {live_entry_count} "
                f"entries could have written"
            )
        entry_addr = mailbox_addr + MAILBOX_RUN_ENTRY_TABLE_OFFSET + entry_index * MAILBOX_RUN_ENTRY_STRIDE
        live_generation = _mailbox_load_u64(entry_addr + _OFF_ENTRY_GENERATION)
        if live_generation != entry_generation:
            # A frame left over from a previous occupant of that entry. The entry now belongs to
            # another run, so nothing in it is read, written or acknowledged.
            _abandon_request_frame(frame_addr)
            return
        entry_buf = buf[
            MAILBOX_RUN_ENTRY_TABLE_OFFSET + entry_index * MAILBOX_RUN_ENTRY_STRIDE : MAILBOX_RUN_ENTRY_TABLE_OFFSET
            + (entry_index + 1) * MAILBOX_RUN_ENTRY_STRIDE
        ]
        try:
            if _mailbox_load_i32(entry_addr + _OFF_ENTRY_PEER_CANCEL_REQUESTED):
                result = 1, "parent dispatch failed before task entry (peer error 108)"
            else:
                result = handle_task(frame_buf, entry_buf)
            # The payload is consumed, so the frame is the parent's again — before this run's own
            # result is published, because the two are independent and because the terminal state
            # is this side's last access to the entry the ACK is written through.
            _return_request_frame(frame_addr, entry_addr, frame_generation)
            if isinstance(result, _NestedMailboxRun):
                pending.append(result)
                result.publish()
                return
            code, msg = result
            # rc and text first, the terminal state last: the parent is the
            # entry's sole accessor from the instant it observes that state.
            _write_entry_error(entry_buf, code, msg)
            _mailbox_store_i32(entry_addr + _OFF_ENTRY_STATE, _TASK_DONE if code == 0 else _TASK_FAILED)
        finally:
            entry_buf.release()

    # No thread starts until a second callback overlaps a live predecessor.
    builder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simpler-child-graph")

    def progress_pending() -> None:
        active = 0
        for invocation in tuple(pending):
            if invocation.progress(active, builder):
                pending.remove(invocation)
            elif invocation.run is None:
                break  # No later callback can overtake this activation.
            else:
                active += 1

    try:
        while True:
            state = _mailbox_load_i32(state_addr)
            if state == _SHUTDOWN or _mailbox_load_i32(shutdown_addr) == _SHUTDOWN_REQUESTED:
                break
            if pending:
                progress_pending()
            served = False
            for frame_index in range(MAILBOX_REQUEST_FRAMES):
                if _mailbox_load_i32(frame_addrs[frame_index] + _OFF_STATE) in (_TASK_READY, _PREPARE_READY):
                    serve_one_request(frame_index)
                    served = True
                    break
            if served:
                continue
            if state == _CONTROL_REQUEST and not pending:
                sub_cmd = struct.unpack_from("Q", buf, _OFF_CALLABLE)[0]
                code, msg = handle_control(int(sub_cmd))
                _write_error(buf, code, msg)
                _mailbox_store_i32(state_addr, _CONTROL_DONE)
                continue
            liveness_countdown -= 1
            if liveness_countdown <= 0:
                liveness_countdown = _PARENT_LIVENESS_POLL_INTERVAL
                # Comparing against the pid captured at entry rather than
                # testing for pid 1: a subreaper (container init, systemd
                # user session) adopts orphans instead of init, so the pid
                # changes but never becomes 1. A live parent's pid cannot
                # change, so this cannot fire spuriously.
                if os.getppid() != parent_pid:
                    break
    except _RequestHeaderInvalid as header_error:
        # An invalid entry identity cannot be attributed to any outstanding run.
        _write_error(buf, 1, str(header_error))
        _mailbox_store_i32(shutdown_addr, _SHUTDOWN_REQUESTED)
    finally:
        try:
            builder.shutdown(wait=True)
            if on_shutdown is not None:
                on_shutdown()
        finally:
            for invocation in pending:
                invocation.close()
            for frame_buf in frame_bufs:
                frame_buf.release()


def _sub_worker_loop(
    buf,
    shared_heap_files: tuple[tuple[bytes, int, tuple[int, ...]], ...] = (),
) -> None:
    """Run a CPU SubWorker process and read the unified mailbox layout.

    On success writes ``error=0`` and an empty message. On failure writes
    ``error=1`` and ``f"sub_worker: <ExcType>: <msg>"`` into the mailbox
    error-message region; the parent's endpoint reports it as a failed
    completion, which the run's waiter rethrows as ``std::runtime_error``.
    """
    state_addr = _buffer_field_addr(buf, _OFF_STATE)
    registry: dict[int, Any] = {}
    identity_table: dict[bytes, int] = {}
    identity_refs: dict[bytes, int] = {}
    # SUB is a Python host process. Device VAs are never valid here.
    import_registry = ImportRegistry(
        ImportContext(deployment=HOST_CPU, shared_heap_files=shared_heap_files, mailbox=True)
    )

    def handle_task(task_buf, _entry_buf) -> tuple[int, str]:
        digest = _read_task_digest(task_buf)
        cid = identity_table.get(digest)
        fn = registry.get(int(cid)) if cid is not None else None
        if fn is None:
            return 1, f"sub_worker: callable hash {_format_digest(digest)} not registered"
        try:
            # Compute leaf: materialize each arg (map-once) into a MappedArg the Python
            # callable computes on via torch.frombuffer(arg.buffer, ...).
            args_ptr = _buffer_field_addr(task_buf, _OFF_TASK_ARGS_BLOB)
            args = import_registry.mapped_args_from_blob(args_ptr, _MAILBOX_ARGS_CAPACITY)
            check_callback_result(fn(args), "SubWorker callback")
        except Exception as e:  # noqa: BLE001
            return 1, _format_exc("sub_worker", e)
        return 0, ""

    def handle_control(sub_cmd: int) -> tuple[int, str]:
        try:
            if sub_cmd == _CTRL_IMPORT_RELEASE:
                import_registry.unregister(_unpack_identity_wire(_read_control_digest(buf)))
            else:
                _handle_py_callable_control(
                    buf,
                    registry,
                    identity_table,
                    identity_refs,
                    sub_cmd,
                    context="sub_worker",
                )
        except Exception as e:  # noqa: BLE001
            return 1, _format_exc("sub_worker control", e)
        return 0, ""

    try:
        _run_mailbox_loop(buf, state_addr, handle_task=handle_task, handle_control=handle_control)
    finally:
        import_registry.close()


def _read_shm_name(buf, offset: int) -> str:
    """Decode a NUL-terminated POSIX shm name out of a fixed-width slot.

    Shared by every control sub-command that stages payload via a separate
    shm — CTRL_REGISTER (one slot), CTRL_ALLOC_DOMAIN (two slots), and
    CTRL_RELEASE_DOMAIN (one slot).
    """
    raw = bytes(buf[offset : offset + _CTRL_SHM_NAME_BYTES])
    nul = raw.find(b"\x00")
    return raw[: nul if nul >= 0 else _CTRL_SHM_NAME_BYTES].decode("utf-8", "replace")


def _handle_ctrl_alloc_domain(cw: _ChipWorker, buf: memoryview, *, base_comm_handle: int) -> None:
    """CTRL_ALLOC_DOMAIN handler — runs on the chip child.

    Reads the request shm (header + buffer_nbytes + rank_ids), calls
    ``ChipWorker.comm_alloc_domain_windows`` (which drives the collective
    handshake via file barriers), carves buffer pointers locally, and writes
    (device_ctx, local_window_base, buffer_ptrs) into the parent-owned reply
    shm.  Failures propagate as exceptions; the dispatch loop turns them into
    a CONTROL_DONE with non-zero error code.
    """
    request_shm_name = _read_shm_name(buf, _OFF_ARGS)
    reply_shm_name = _read_shm_name(buf, _OFF_ARGS + _CTRL_SHM_NAME_BYTES)

    _allocate_native_windows(cw, request_shm_name, reply_shm_name, base_comm_handle, mailbox=True)


def _allocate_native_windows(cw, request_shm_name, reply_shm_name, base_comm_handle, *, mailbox=False):
    req_shm = SharedMemoryAttachment.from_name(request_shm_name)
    req_buf = req_shm.buf
    assert req_buf is not None
    try:
        (allocation_id, rank_count, domain_rank, window_size, buffer_count) = _DOMAIN_REQ_HEADER.unpack_from(req_buf, 0)
        tail = len(req_buf) - _DOMAIN_REQ_HEADER.size - buffer_count * 8 - rank_count * 4
        # An attachment may expose page padding after the optional Host name.
        if domain_rank >= rank_count or tail < 0 or (0 < tail < _CTRL_SHM_NAME_BYTES and any(req_buf[-tail:])):
            raise ValueError("invalid native domain request")
        workspace_mask = struct.unpack_from("<I", req_buf, _DOMAIN_WORKSPACE_MASK_OFFSET)[0]
        urma_jetties, urma_sq_depth, ccu_mode, rdma_qp_num, rdma_base_port, rdma_ip = (
            _DOMAIN_WORKSPACE_CONFIG.unpack_from(req_buf, _DOMAIN_WORKSPACE_CONFIG_OFFSET)
        )
        # Layout: header | buffer_nbytes[buffer_count] (u64) | rank_ids[rank_count] (u32)
        nbytes_offset = _DOMAIN_REQ_HEADER.size
        nbytes_struct = struct.Struct(f"<{buffer_count}Q") if buffer_count else struct.Struct("")
        buffer_nbytes = nbytes_struct.unpack_from(req_buf, nbytes_offset) if buffer_count else ()
        rank_ids_offset = nbytes_offset + nbytes_struct.size
        rank_ids_struct = struct.Struct(f"<{rank_count}I")
        rank_ids = list(rank_ids_struct.unpack_from(req_buf, rank_ids_offset))
        tail_offset = rank_ids_offset + rank_ids_struct.size
        host_shm_name = ""
        if len(req_buf) >= tail_offset + _CTRL_SHM_NAME_BYTES:
            host_shm_name = _read_shm_name(req_buf, tail_offset)
        retain_host = struct.unpack_from("<I", req_buf, _DOMAIN_RETAIN_HOST_OFFSET)[0]
        if retain_host and (retain_host != 1 or not mailbox or not host_shm_name or workspace_mask):
            raise ValueError("invalid native Host domain retention request")
    finally:
        req_buf.release()
        req_shm.close()

    # Opened before the collective so the commit can be published the instant
    # the window exists. Everything after that point — the carving bounds check,
    # the pack — can fail with the allocation already made, and a parent that
    # inferred "not allocated" from the failure would leak it.
    reply_shm = SharedMemoryAttachment.from_name(reply_shm_name)
    reply_buf = reply_shm.buf
    assert reply_buf is not None
    try:
        # The Fabric trailer is optional. The commit slot must be available
        # even when the backend fails before it can return a Fabric handle.
        if len(reply_buf) < _DOMAIN_REPLY_HEADER.size + buffer_count * 8:
            raise ValueError("invalid native domain reply capacity")
        handle = _require_base_communicator(base_comm_handle)
        device_ctx, local_window_base, actual_window_size = cw.comm_alloc_domain_windows(
            int(handle),
            int(allocation_id),
            rank_ids,
            int(domain_rank),
            int(window_size),
            _buffer_field_addr(reply_buf, _OFF_DOMAIN_REPLY_COMMITTED),
            workspace_mask=workspace_mask,
            **({"host_shm_name": host_shm_name} if host_shm_name else {}),
            **({"retain_after_run": True} if retain_host else {}),
            urma_jetties_per_aiv=urma_jetties,
            urma_sq_depth=urma_sq_depth,
            ccu_mode=ccu_mode,
            rdma_qp_num=rdma_qp_num,
            rdma_base_port=rdma_base_port,
            rdma_local_ip=rdma_ip.split(b"\0", 1)[0].decode("ascii"),
        )

        # Carve buffer pointers sequentially inside the local window.
        buffer_ptrs: list[int] = []
        offset = 0
        for nbytes in buffer_nbytes:
            if offset + nbytes > window_size:
                raise ValueError(
                    f"alloc_domain: buffer #{len(buffer_ptrs)} (nbytes={nbytes}) at offset={offset} "
                    f"overflows window_size {window_size}"
                )
            buffer_ptrs.append(int(local_window_base) + offset)
            offset += int(nbytes)

        _DOMAIN_REPLY_HEADER.pack_into(
            reply_buf, 0, 1, int(device_ctx), int(local_window_base), int(actual_window_size), int(buffer_count)
        )
        if buffer_ptrs:
            struct.pack_into(f"<{len(buffer_ptrs)}Q", reply_buf, _DOMAIN_REPLY_HEADER.size, *buffer_ptrs)
        fabric_handle = cw.comm_query_domain_fabric_handle(int(handle), int(allocation_id))
        if fabric_handle:
            _DOMAIN_REPLY_FABRIC.pack_into(reply_buf, _DOMAIN_REPLY_HEADER.size + buffer_count * 8, 1, fabric_handle)
        return allocation_id, domain_rank, device_ctx, tuple(zip(buffer_ptrs, buffer_nbytes))
    finally:
        reply_buf.release()
        reply_shm.close()


def _handle_ctrl_comm_init(cw: _ChipWorker, buf: memoryview) -> int:
    """CTRL_COMM_INIT handler — drives `cw.comm_init` on the chip child.

    The native runtime caches the communicator and returns its existing
    handle on duplicate dispatch. Only a successful return publishes a handle
    to the serve loop.
    """
    request_shm_name = _read_shm_name(buf, _OFF_ARGS)
    return _init_native_comm(cw, request_shm_name)


def _init_native_comm(cw: _ChipWorker, request_shm_name: str) -> int:
    req_shm = SharedMemoryAttachment.from_name(request_shm_name)
    req_buf = req_shm.buf
    assert req_buf is not None
    try:
        (rank, nranks) = _COMM_INIT_HEADER.unpack_from(req_buf, 0)
        # rootinfo_path is the rest of the shm, NUL-terminated.
        raw = bytes(req_buf[_COMM_INIT_HEADER.size :])
        nul = raw.find(b"\x00")
        rootinfo_path = raw[: nul if nul >= 0 else len(raw)].decode("utf-8", "replace")
    finally:
        req_buf.release()
        req_shm.close()

    handle = cw.comm_init(int(rank), int(nranks), rootinfo_path)
    if handle == 0:
        raise RuntimeError("comm_init returned 0 handle for hidden base communicator")
    return int(handle)


@dataclass
class _L2GlobalDomain:
    domain_id: int
    generation: int
    domain_rank: int
    rank_count: int
    descriptor: GlobalDomainDescriptor
    local_window_base: int
    mapping_size: int
    requested_window_size: int
    device_ctx: int = 0
    descriptor_table: bytes = b""


@dataclass
class _L2GlobalDomainStore:
    domains: dict[int, _L2GlobalDomain] = field(default_factory=dict)


@contextlib.contextmanager
def _ctrl_payload(buf: memoryview, *, what: str) -> Iterator[memoryview]:
    """Borrow only the bytes declared in this control frame. The sender owns the name."""
    size = struct.unpack_from("Q", buf, _CTRL_OFF_ARG0)[0]
    if not size:
        raise RuntimeError(f"{what} control payload must be non-empty")
    with contextlib.closing(SharedMemoryAttachment.from_name(_read_shm_name(buf, _OFF_ARGS))) as staged:
        if size > staged.size:
            raise RuntimeError(f"{what} control payload exceeds staged shm")
        assert staged.buf is not None
        with staged.buf[:size] as payload:
            yield payload


def _ccu_control_requires_idle(buf: memoryview) -> bool:
    try:
        with _ctrl_payload(buf, what="CCU domain") as payload:
            if len(payload) < _CCU_DOMAIN_REQUEST.size:
                return False
            operation = _CCU_DOMAIN_REQUEST.unpack_from(payload)[2]
    except Exception:  # noqa: BLE001 -- the control handler reports malformed requests
        return False
    # Terminal preflight owns its native-state check and must reach prepared
    # successors even when the parent will never activate them.
    return operation not in (6, _CCU_CONFIRM_PRODUCERS_STOPPED, _CCU_STOP_MISSIONS)


def _delegated_next_child_id(current_path: str, provider_path: bytes, worker: Worker) -> int:
    hop = _inspect_delegated_route(current_path, provider_path)
    child_id = int(hop.child_id)
    for spec in getattr(worker, "_mpi_direct_worker_specs", ()):
        if spec.worker_id == child_id and spec.level == hop.child_level:
            return child_id
    if int(hop.child_level) == 2:
        device_ids = list(worker._config.get("device_ids", []))
        if child_id < 0 or child_id >= len(device_ids):
            raise RegionControlError(RegionControlErrorKind.INVALID_FIELD_VALUE, "next L2 child does not exist")
        return child_id
    known = tuple(int(worker_id) for worker_id in getattr(worker, "_next_level_worker_ids", ()))
    if child_id not in known:
        raise RegionControlError(RegionControlErrorKind.INVALID_FIELD_VALUE, "next child does not exist")
    return child_id


def _forward_delegated_region(worker: Worker, current_path: str, staged: memoryview) -> None:
    envelope = parse_request(staged)
    child_id = _delegated_next_child_id(current_path, envelope.provider_path, worker)
    native = worker._worker
    if native is None:
        raise RuntimeError("delegated region control requires an initialized Worker")
    hop = _hop_staging_copy(envelope)
    if child_id in getattr(worker, "_mpi_direct_worker_ids", ()):
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        try:
            reply = bytes(native.remote_domain_control(child_id, int(ControlName.DELEGATED_REGION), bytes(hop)))
        except Exception:
            # A live upstream must learn when a nested L3 has lost the route to
            # its provider. Otherwise it treats the forwarded failure as retryable.
            if (
                current_path == worker._delegated_control_path
                or envelope.operation is not DelegatedRegionOperation.DELEGATED_RELEASE
                or worker._mpi_delegated_route_failure(envelope.provider_path, current_path=current_path) is None
            ):
                raise
            publish_reply(
                staged,
                encode_reply(
                    DelegatedReleaseReply(
                        tag=DelegatedReleaseReplyTag.ERROR,
                        session_instance_id=envelope.session_instance_id,
                        transaction_id=envelope.transaction_id,
                        error_kind=RegionControlErrorKind.STORE_LIFECYCLE,
                    )
                ),
            )
            return
    else:
        reply = bytes(
            native.control_payload(
                WorkerType.NEXT_LEVEL,
                child_id,
                _CTRL_DELEGATED_REGION,
                hop,
                getattr(worker, "_py_control_timeout_s", _PY_CONTROL_TIMEOUT_S),
            )
        )
    reply_envelope = parse_reply(reply)
    if (
        reply_envelope.operation is not envelope.operation
        or reply_envelope.session_instance_id != envelope.session_instance_id
        or int(reply_envelope.transaction_id) != int(envelope.transaction_id)
    ):
        raise RegionControlError(
            RegionControlErrorKind.INVALID_FIELD_VALUE,
            "delegated region reply identity mismatch",
        )
    publish_reply(staged, reply_envelope.frame)


def _handle_ctrl_delegated_region_hop(buf: memoryview, inner_worker: Worker, current_path: str) -> None:
    with _ctrl_payload(buf, what="delegated region") as view:
        _forward_delegated_region(inner_worker, current_path, view)


def _handle_ctrl_delegated_region_terminal(
    buf: memoryview, table: ProviderTransactionTable, store: ProviderRegionStore
) -> None:
    with _ctrl_payload(buf, what="delegated region") as view:
        handle_terminal_delegated_region(view, table, store)


def _delegated_allocate_outcome_is_fatal(outcome: DelegatedAllocateReply) -> bool:
    if outcome.tag is DelegatedAllocateReplyTag.ALLOCATED:
        return False
    return not (
        outcome.tag is DelegatedAllocateReplyTag.ERROR
        and outcome.error_kind is RegionControlErrorKind.BACKEND_FAILURE
        and not bool(outcome.cleanup_debt_remaining)
    )


def _delegated_release_outcome_is_fatal(tag: DelegatedReleaseReplyTag) -> bool:
    return tag not in (DelegatedReleaseReplyTag.RELEASED, DelegatedReleaseReplyTag.ALREADY_GONE)


def _validate_local_global_header(
    magic: bytes, version: int, domain_id: int, generation: int, *, operation: str
) -> None:
    if magic != LOCAL_DOMAIN_MAGIC or version != GLOBAL_DOMAIN_VERSION:
        raise RuntimeError(f"{operation}: local protocol magic or version mismatch")
    if domain_id == 0 or generation == 0:
        raise RuntimeError(f"{operation}: domain identity must be positive")


def _global_domain_payload(buf, *, direct: bool) -> contextlib.AbstractContextManager[memoryview]:
    return memoryview(buf) if direct else _ctrl_payload(buf, what="Global CommDomain")


def _handle_ctrl_global_domain_prepare(
    cw: _ChipWorker, buf, store: _L2GlobalDomainStore, *, direct: bool = False
) -> None:
    with _global_domain_payload(buf, direct=direct) as payload:
        if len(payload) < max(LOCAL_PREPARE_REQUEST.size, LOCAL_PREPARE_REPLY.size + GLOBAL_DOMAIN_DESCRIPTOR_BYTES):
            raise RuntimeError("Global CommDomain prepare payload is too small")
        fields = LOCAL_PREPARE_REQUEST.unpack_from(payload, 0)
        magic, version, domain_id, generation, domain_rank, rank_count, profile_id, window_size = fields
        _validate_local_global_header(magic, version, domain_id, generation, operation="prepare")
        if rank_count <= 0 or rank_count > GLOBAL_DOMAIN_MAX_RANKS or domain_rank >= rank_count:
            raise RuntimeError("Global CommDomain prepare rank identity is invalid")
        if profile_id not in GLOBAL_DOMAIN_PROFILE_IDS.values() or window_size <= 0:
            raise RuntimeError("Global CommDomain prepare profile or window size is invalid")
        prior = store.domains.get(int(domain_id))
        if prior is not None:
            if (
                prior.generation != generation
                or prior.domain_rank != domain_rank
                or prior.rank_count != rank_count
                or prior.descriptor.profile_id != profile_id
                or prior.requested_window_size != window_size
            ):
                raise RuntimeError("Global CommDomain prepare conflicts with a live domain")
            descriptor = prior.descriptor
            local_base = prior.local_window_base
            mapping_size = prior.mapping_size
        else:
            descriptor_bytes, local_base, mapping_size = cw.comm_global_domain_prepare(
                int(domain_id),
                int(domain_rank),
                int(rank_count),
                int(window_size),
                int(profile_id),
            )
            descriptor = GlobalDomainDescriptor.decode(bytes(descriptor_bytes))
            if (
                descriptor.domain_rank != domain_rank
                or descriptor.rank_count != rank_count
                or descriptor.profile_id != profile_id
                or descriptor.mapping_size != mapping_size
                or descriptor.mapping_size < window_size
            ):
                cw.comm_global_domain_unmap(int(domain_id))
                cw.comm_global_domain_release(int(domain_id))
                raise RuntimeError("Global CommDomain backend returned an inconsistent descriptor")
            store.domains[int(domain_id)] = _L2GlobalDomain(
                domain_id=int(domain_id),
                generation=int(generation),
                domain_rank=int(domain_rank),
                rank_count=int(rank_count),
                descriptor=descriptor,
                local_window_base=int(local_base),
                mapping_size=int(mapping_size),
                requested_window_size=int(window_size),
            )
        LOCAL_PREPARE_REPLY.pack_into(
            payload,
            0,
            LOCAL_DOMAIN_MAGIC,
            GLOBAL_DOMAIN_VERSION,
            int(domain_id),
            int(generation),
            int(local_base),
            int(mapping_size),
        )
        start = LOCAL_PREPARE_REPLY.size
        payload[start : start + GLOBAL_DOMAIN_DESCRIPTOR_BYTES] = descriptor.encode()


def _handle_ctrl_global_domain_import(
    cw: _ChipWorker, buf, store: _L2GlobalDomainStore, *, direct: bool = False
) -> None:
    with _global_domain_payload(buf, direct=direct) as payload:
        if len(payload) < LOCAL_IMPORT_REQUEST.size:
            raise RuntimeError("Global CommDomain import payload is truncated")
        magic, version, domain_id, generation, descriptor_count = LOCAL_IMPORT_REQUEST.unpack_from(payload, 0)
        _validate_local_global_header(magic, version, domain_id, generation, operation="import")
        expected_size = LOCAL_IMPORT_REQUEST.size + int(descriptor_count) * GLOBAL_DOMAIN_DESCRIPTOR_BYTES
        if descriptor_count <= 0 or descriptor_count > GLOBAL_DOMAIN_MAX_RANKS or expected_size > len(payload):
            raise RuntimeError("Global CommDomain import descriptor table size is invalid")
        entry = store.domains.get(int(domain_id))
        if entry is None or entry.generation != generation:
            raise RuntimeError("Global CommDomain import requires a matching prepared domain")
        descriptor_bytes = bytes(payload[LOCAL_IMPORT_REQUEST.size : expected_size])
        descriptors = tuple(
            GlobalDomainDescriptor.decode(descriptor_bytes[offset : offset + GLOBAL_DOMAIN_DESCRIPTOR_BYTES])
            for offset in range(0, len(descriptor_bytes), GLOBAL_DOMAIN_DESCRIPTOR_BYTES)
        )
        profile = next(
            name for name, profile_id in GLOBAL_DOMAIN_PROFILE_IDS.items() if profile_id == entry.descriptor.profile_id
        )
        validate_descriptor_table(descriptors, rank_count=entry.rank_count, profile=profile)
        if descriptors[entry.domain_rank] != entry.descriptor:
            raise RuntimeError("Global CommDomain import table does not contain the local exported descriptor")
        if entry.descriptor_table and entry.descriptor_table != descriptor_bytes:
            raise RuntimeError("Global CommDomain repeated import carries a different descriptor table")
        if entry.device_ctx == 0:
            entry.device_ctx = int(cw.comm_global_domain_import(int(domain_id), descriptor_bytes))
            if entry.device_ctx == 0:
                raise RuntimeError("Global CommDomain backend returned a zero device context")
            entry.descriptor_table = descriptor_bytes
        if len(payload) < LOCAL_IMPORT_REPLY.size:
            raise RuntimeError("Global CommDomain import reply capacity is too small")
        LOCAL_IMPORT_REPLY.pack_into(
            payload,
            0,
            LOCAL_DOMAIN_MAGIC,
            GLOBAL_DOMAIN_VERSION,
            int(domain_id),
            int(generation),
            entry.device_ctx,
            entry.local_window_base,
            entry.mapping_size,
        )


def _handle_ctrl_global_domain_release(
    cw: _ChipWorker, buf, store: _L2GlobalDomainStore, *, unmap_only: bool = False, direct: bool = False
) -> None:
    with _global_domain_payload(buf, direct=direct) as payload:
        if len(payload) < LOCAL_RELEASE_REQUEST.size:
            raise RuntimeError("Global CommDomain release payload is truncated")
        magic, version, domain_id, generation = LOCAL_RELEASE_REQUEST.unpack_from(payload, 0)
        _validate_local_global_header(magic, version, domain_id, generation, operation="release")
        entry = store.domains.get(int(domain_id))
        if entry is not None and entry.generation != generation:
            raise RuntimeError("Global CommDomain release generation mismatch")
        # Native prepare may retain a partial allocation before returning an
        # error, in which case the Python store has no completed descriptor.
        if unmap_only:
            cw.comm_global_domain_unmap(int(domain_id))
            if entry is not None:
                entry.device_ctx = 0
        else:
            cw.comm_global_domain_release(int(domain_id))
            store.domains.pop(int(domain_id), None)


def _handle_ctrl_global_domain_copy(
    cw: _ChipWorker, buf, store: _L2GlobalDomainStore, *, copy_to_device: bool, direct: bool = False
) -> None:
    with _global_domain_payload(buf, direct=direct) as payload:
        if len(payload) < LOCAL_COPY_REQUEST.size:
            raise RuntimeError("Global CommDomain copy payload is truncated")
        magic, version, domain_id, generation, offset, nbytes = LOCAL_COPY_REQUEST.unpack_from(payload, 0)
        operation = "copy-to" if copy_to_device else "copy-from"
        _validate_local_global_header(magic, version, domain_id, generation, operation=operation)
        entry = store.domains.get(int(domain_id))
        if entry is None or entry.generation != generation or entry.device_ctx == 0:
            raise RuntimeError(f"Global CommDomain {operation} requires an imported live domain")
        if nbytes <= 0 or nbytes > GLOBAL_DOMAIN_MAX_COPY_BYTES:
            raise RuntimeError(f"Global CommDomain {operation} size is invalid")
        if offset > entry.mapping_size or nbytes > entry.mapping_size - offset:
            raise RuntimeError(f"Global CommDomain {operation} range exceeds the local window")
        if copy_to_device:
            data_offset = LOCAL_COPY_REQUEST.size
            if data_offset + nbytes > len(payload):
                raise RuntimeError("Global CommDomain copy-to data is truncated")
            exported = ctypes.c_char.from_buffer(payload, data_offset)
            try:
                cw.copy_to(entry.local_window_base + int(offset), ctypes.addressof(exported), int(nbytes))
            finally:
                del exported
        else:
            data_offset = LOCAL_COPY_REPLY.size
            if data_offset + nbytes > len(payload):
                raise RuntimeError("Global CommDomain copy-from reply capacity is too small")
            exported = ctypes.c_char.from_buffer(payload, data_offset)
            try:
                cw.copy_from(ctypes.addressof(exported), entry.local_window_base + int(offset), int(nbytes))
            finally:
                del exported
        LOCAL_COPY_REPLY.pack_into(
            payload,
            0,
            LOCAL_DOMAIN_MAGIC,
            GLOBAL_DOMAIN_VERSION,
            int(domain_id),
            int(generation),
            int(nbytes),
        )


def _sweep_l2_global_domains(cw: _ChipWorker, store: _L2GlobalDomainStore) -> None:
    if not store.domains:
        return

    import _posixshmem  # noqa: PLC0415

    # The exiting chip child owns only its local PREPARE names. Unlinking a
    # simulator name leaves existing peer mappings and the owner window intact.
    failures = []
    for entry in store.domains.values():
        if entry.descriptor.profile_id != GLOBAL_DOMAIN_PROFILE_IDS[GLOBAL_DOMAIN_PROFILE_SIM]:
            continue
        handle = entry.descriptor.handle
        try:
            _posixshmem.shm_unlink(handle.decode("ascii"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            failures.append(f"shm_unlink({handle!r}) failed: {exc}")

    # Only the coordinator knows that every peer has revoked its imports.
    # A local shutdown must retain both the journal and the owner windows.
    message = f"Global CommDomain cleanup requires coordinated unmap/release: {sorted(store.domains)}"
    raise RuntimeError("; ".join([message, *failures]))


def _provider_sweep_debt_errors(results: tuple[ProviderReleaseResult, ...]) -> list[BaseException]:
    errors: list[BaseException] = []
    for result in results:
        if result.status is not ProviderReleaseStatus.CLEANUP_INCOMPLETE:
            continue
        if result.failures:
            detail = ", ".join(
                f"{failure.part.name} {failure.backend_operation.name} {failure.typed_cause.name}"
                for failure in result.failures
            )
        else:
            detail = "CLEANUP_INCOMPLETE"
        errors.append(RuntimeError(f"provider resource {result.provider_resource_id}: {detail}"))
    return errors


def _read_teardown_report(shm: SharedMemory, child_pid: int) -> TeardownReport:
    """Copy one reaped child's teardown record out of its mailbox.

    Acquire-loads the schema word first, so a record whose payload write was
    cut short by a killed child never reads as a partly populated success. Any
    failure here is the reader's unknown answer, never an error: close is
    already reporting whatever went wrong with the teardown itself.
    """
    try:
        buf = shm.buf
        if buf is None:
            return TeardownReport()
        if _mailbox_load_i32(_buffer_field_addr(buf, _OFF_TEARDOWN_REPORT)) != TEARDOWN_REPORT_SCHEMA:
            return TeardownReport()
        raw = bytes(buf[_OFF_TEARDOWN_REPORT : _OFF_TEARDOWN_REPORT + SIMPLER_TEARDOWN_REPORT_BYTES])
        return decode_teardown_report(raw, expected_pid=child_pid)
    except BaseException:  # noqa: BLE001
        return TeardownReport()


def _finalize_chip_worker_and_publish(buf: memoryview, cw: _ChipWorker) -> None:
    """Finalize this child and publish its retained teardown observation.

    Both startup failure and the main loop's exit go through here. Terminal
    Host recovery can already have finalized the native owner; native finalize
    is idempotent and preserves that owner's captured report. Publication runs
    even when teardown raises and never replaces its outcome.
    """
    try:
        cw.finalize()
    finally:
        _flush_host_log_or_warn("chip_process finalize")
        _publish_teardown_report(buf, cw)


def _publish_teardown_report(buf: memoryview, cw: _ChipWorker) -> None:
    """Publish this child's teardown observation on the control frame, payload first.

    The schema word is released last, so a parent that acquire-loads it has the
    whole record and a parent that finds anything else has none of it. Every
    failure here is swallowed: the observation must never displace the teardown
    outcome the parent is about to be told about, and an unpublished record is
    already the reader's unknown answer.
    """
    try:
        raw = cw.teardown_report_bytes()
        if raw is None:
            return
        payload = encode_teardown_report_payload(raw, child_pid=os.getpid())
        buf[_OFF_TEARDOWN_REPORT + 4 : _OFF_TEARDOWN_REPORT + SIMPLER_TEARDOWN_REPORT_BYTES] = payload[4:]
        _mailbox_store_i32(_buffer_field_addr(buf, _OFF_TEARDOWN_REPORT), TEARDOWN_REPORT_SCHEMA)
    except BaseException:  # noqa: BLE001
        return


def _teardown_chip_process_resources(
    import_registry: ImportRegistry,
    cw: _ChipWorker,
    global_domain_store: _L2GlobalDomainStore,
    provider_region_store: ProviderRegionStore,
) -> None:
    errors: list[BaseException] = []
    try:
        import_registry.close()
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)
    try:
        _sweep_l2_global_domains(cw, global_domain_store)
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)
    try:
        errors.extend(_provider_sweep_debt_errors(provider_region_store.sweep()))
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)
    if not errors:
        return
    aggregated = RuntimeError("chip process resource teardown failed: " + "; ".join(str(item) for item in errors))
    aggregated.__cause__ = errors[0]
    raise aggregated


def _handle_ctrl_release_domain(
    cw: _ChipWorker, buf: memoryview, *, base_comm_handle: int
) -> tuple[int, CommMarkerCleanupError | None]:
    """Release a published domain or locally abort an unpublished allocation."""
    request_shm_name = _read_shm_name(buf, _OFF_ARGS)
    return _release_native_windows(cw, request_shm_name, base_comm_handle)


def _release_native_windows(cw, request_shm_name, base_comm_handle, *, revoke=None):
    req_shm = SharedMemoryAttachment.from_name(request_shm_name)
    req_buf = req_shm.buf
    assert req_buf is not None
    try:
        (allocation_id, rank_count, domain_rank, abort_initialization, _bc) = _DOMAIN_REQ_HEADER.unpack_from(req_buf, 0)
        struct.pack_into("<I", req_buf, _DOMAIN_RELEASE_STATUS_OFFSET, _DOMAIN_RELEASE_STATUS_UNCONFIRMED)
        handle = _require_base_communicator(base_comm_handle)
        if abort_initialization not in (0, 1):
            raise ValueError("invalid domain release mode")
        if revoke is not None:
            revoke(allocation_id)
        release = cw.comm_abort_domain_windows if abort_initialization else cw.comm_release_domain_windows
        try:
            release(int(handle), int(allocation_id), int(rank_count), int(domain_rank))
        except CommMarkerCleanupError as exc:
            struct.pack_into(
                "<I",
                req_buf,
                _DOMAIN_RELEASE_STATUS_OFFSET,
                _DOMAIN_RELEASE_STATUS_RECLAIMED_MARKER_CLEANUP_FAILED,
            )
            return int(allocation_id), exc
        struct.pack_into("<I", req_buf, _DOMAIN_RELEASE_STATUS_OFFSET, _DOMAIN_RELEASE_STATUS_RECLAIMED)
        return int(allocation_id), None
    finally:
        req_buf.release()
        req_shm.close()


def _require_base_communicator(handle: int) -> int:
    """Domain controls require a successful bootstrap in this chip's serve loop."""
    if not handle:
        raise RuntimeError("chip has no base communicator — CTRL_COMM_INIT must succeed first")
    return int(handle)


def _ensure_prepared(cw, registry, prepared, cid: int, *, device_id: int) -> None:
    if cid in prepared:
        return
    callable_obj = registry.get(cid)
    if callable_obj is None:
        raise RuntimeError(f"chip_process dev={device_id}: cid {cid} not in registry")
    cw.register_callable(cid, callable_obj)
    prepared.add(cid)


def _supports_local_host_mappings(platform: str | None, runtime: str | None) -> bool:
    return platform in _L3_HOST_MAP_PLATFORMS and runtime == "tensormap_and_ringbuffer"


def _run_chip_main_loop(  # noqa: PLR0913, PLR0915 -- chip-child entry receives explicit handler dependencies and carries one control branch per sub-command
    cw: _ChipWorker,
    buf: memoryview,
    mailbox_addr: int,
    state_addr: int,
    device_id: int,
    registry: dict[int, Any],
    identity_table: dict[bytes, int],
    identity_refs: dict[bytes, int],
    owner_instance_id: bytes,
    *,
    chip_platform: str,
    chip_runtime: str = "",
    on_task_done_success=None,
    prepared: set[int] | None = None,
    granted_sets: int = 1,
    chip_rank: int | None = None,
    chip_count: int = 0,
    provider_region_store: ProviderRegionStore,
    reports_admissible_sets: bool = False,
    fork_inherited: bool = True,
    expected_parent_pid: int | None = None,
    shared_heap_files: tuple[tuple[bytes, int, tuple[int, ...]], ...] = (),
) -> None:
    """Chip-process handlers for `_run_mailbox_loop`.

    `on_task_done_success`, if provided, is invoked after a successful chip task
    and before publishing TASK_DONE. It must return ``(code, msg)`` — typically
    ``(0, "")`` on success, or an error tuple if the hook itself failed (e.g.
    D2H staging error). Returning a non-zero code overrides the kernel's
    success.

    Published task frames carry a callable digest. The child resolves it to a
    target-local slot. ``_CTRL_REGISTER`` prepares that slot before publishing
    its digest, including for programs registered before Worker.init().
    A task frame for an unprepared slot fails immediately.

    ``owner_instance_id`` is the parent Worker's nonce — the only owner whose
    DEVICE_MALLOC/VMM_WINDOW backings this chip may materialize. Region Buffer
    identity uses the AICPU endpoint allocator constructed before INIT_READY.
    ``provider_region_store`` is that Store; a missing Store is an invariant
    failure. ``reports_admissible_sets`` is whether this endpoint measures its
    own run concurrency; when it does not, each terminal entry publishes zero
    rather than the grant, which is the "no report" the parent's fold reads.
    """
    prepared = prepared if prepared is not None else set()
    if provider_region_store is None:
        raise RuntimeError(f"chip_process dev={device_id}: ProviderRegionStore is required before INIT_READY")
    provider_transaction_table = ProviderTransactionTable()
    import_registry = ImportRegistry(
        ImportContext(
            deployment=DEVICE_AICPU,
            device_owner_instance_id=owner_instance_id,
            fork_inherited=fork_inherited,
            shared_heap_files=shared_heap_files,
            mailbox=True,
        ),
    )
    if chip_count >= 1 and chip_rank is not None and _supports_local_host_mappings(chip_platform, chip_runtime):
        import_registry.host_mappings = ChildHostMappings(
            cw,
            import_registry,
            owner_instance_id=owner_instance_id,
            rank=chip_rank,
            rank_count=chip_count,
            alive=lambda: True,
        )
    global_domain_store = _L2GlobalDomainStore()
    base_comm_handle = 0
    ccu_terminal_requested = False
    diagnostic_capture_index = 0
    external_capture = chip_platform == "wsesim" and bool(os.environ.get("SIMPLER_WSE_CAPTURE_DIR"))
    ccu_bindings = {}
    ccu_binding_acquisitions = {}
    ccu_callables = {}
    ccu_contexts = {}

    def read_task_config(
        task_buf: memoryview,
        frame_identity: _RunEntryIdentity,
        callable_digest: bytes,
    ) -> tuple[CallConfig, _DispatchProvenance]:
        nonlocal diagnostic_capture_index
        capture_index = diagnostic_capture_index
        cfg = _read_config_from_mailbox(
            task_buf,
            chip_rank=chip_rank,
            capture_index=capture_index,
            external_capture=external_capture,
        )
        # Submission identity belongs to control flow even when no diagnostic
        # artifacts are requested. Sidecars retain their rank-local output gate.
        provenance = _DispatchProvenance(
            owner_instance_id=owner_instance_id,
            chip_rank=chip_rank if chip_rank is not None else 0,
            capture_index=capture_index,
            task_slot=frame_identity.task_slot,
            group_index=frame_identity.group_index,
            group_size=frame_identity.group_size,
        )
        if chip_rank is not None and cfg.output_prefix and (_config_diagnostics_any(cfg) or external_capture):
            _write_dispatch_identity_sidecar(
                cfg.output_prefix,
                frame_identity=frame_identity,
                chip_rank=chip_rank,
                capture_index=capture_index,
                callable_digest=callable_digest,
                owner_instance_id=owner_instance_id,
            )
            diagnostic_capture_index += 1
        return cfg, provenance

    def finish_task_logging(cfg: CallConfig | None, code: int, msg: str) -> tuple[int, str]:
        # TASK_DONE permits the parent to read this child's completed invocation.
        if cfg is not None and cfg.enable_chip_swimlane and cfg.output_prefix:
            if not _flush_host_log_or_warn(f"chip_process dev={device_id}: task completion"):
                return 1, msg or f"chip_process dev={device_id}: diagnostic Host log flush failed"
        return code, msg

    def reclaim_stopped_ccu_owners() -> None:
        grant = _buffer_field_addr(buf, _OFF_CCU_PEERS_STOPPED)
        if ccu_terminal_requested and _mailbox_load_i32(grant):
            cw.reclaim_stopped_ccu_owners()
            _mailbox_store_i32(grant, 0)

    def handle_control(  # noqa: PLR0912, PLR0915 -- one branch per control sub-command
        sub_cmd: int,
        *,
        terminal: bool = False,
    ) -> tuple[int, str]:
        nonlocal base_comm_handle, ccu_terminal_requested
        code = 0
        msg = ""
        try:
            if terminal and sub_cmd != _CTRL_DFX_FLUSH:
                reclaim_stopped_ccu_owners()
            if sub_cmd == _CTRL_BUFFER_EXPORT:
                with _ctrl_payload(buf, what="VMM buffer") as payload:
                    payload[:] = _buffer_export._handle_command(cw, payload)
            elif sub_cmd == _CTRL_FIXED_MEMORY_WINDOW:
                with _ctrl_payload(buf, what="fixed memory window") as payload:
                    if len(payload) != _FIXED_WINDOW_FRAME.size:
                        raise ValueError("invalid fixed memory window request size")
                    core_id, memory_device_id, _, _ = _FIXED_WINDOW_FRAME.unpack_from(payload)
                    try:
                        _FIXED_WINDOW_FRAME.pack_into(
                            payload, 0, 0, 0, *cw.get_fixed_memory_window(core_id, memory_device_id)
                        )
                    except NotImplementedError:
                        _FIXED_WINDOW_FRAME.pack_into(payload, 0, _FIXED_WINDOW_UNAVAILABLE, 0, 0, 0)
                    except ValueError:
                        _FIXED_WINDOW_FRAME.pack_into(payload, 0, _FIXED_WINDOW_INVALID_CORE, 0, 0, 0)
            elif sub_cmd == _CTRL_WSE_GM_RANGE:
                with _ctrl_payload(buf, what="WSE GM grant") as payload:
                    if len(payload) != _WSE_GM_FRAME.size:
                        raise ValueError("invalid WSE GM grant request size")
                    token, operation, source, offset, extent, _, _ = _WSE_GM_FRAME.unpack(payload)
                    if operation == 0:
                        base, mapped = cw.import_gm_range(token, source, offset, extent)
                        _WSE_GM_FRAME.pack_into(payload, 0, token, operation, source, offset, extent, base, mapped)
                    elif operation == 1:
                        cw.release_gm_range(token)
                    else:
                        raise ValueError("invalid WSE GM grant operation")
            elif sub_cmd == _CTRL_MALLOC:
                size = struct.unpack_from("Q", buf, _CTRL_OFF_ARG0)[0]
                ptr = cw.malloc(size)
                struct.pack_into("Q", buf, _CTRL_OFF_RESULT, ptr)
            elif sub_cmd == _CTRL_FREE:
                ptr = struct.unpack_from("Q", buf, _CTRL_OFF_ARG0)[0]
                if not (
                    isinstance(import_registry.host_mappings, ChildHostMappings)
                    and import_registry.host_mappings.native_finalized
                ):
                    cw.free(ptr)
            elif sub_cmd in (_CTRL_COPY_TO, _CTRL_COPY_FROM):
                # Both ends resolve through the same map-once cache the task-args path uses, so a
                # backing already imported for a task is the one this copy reaches. The offset is
                # applied here rather than sent as an address: the parent's mapping of either
                # backing means nothing in this process, so only a base resolved locally can be
                # advanced. `_read_control_copy_request` has already bounded both spans.
                dst_desc, src_desc, n, dst_off, src_off = _read_control_copy_request(mailbox_addr)
                dst = _copy_span_base(import_registry.materialize(dst_desc).base, dst_off)
                src = _copy_span_base(import_registry.materialize(src_desc).base, src_off)
                if sub_cmd == _CTRL_COPY_TO:
                    cw.copy_to(dst, src, n)
                else:
                    cw.copy_from(dst, src, n)
            elif sub_cmd == _CTRL_PREPARE:
                digest = _read_control_digest(buf)
                cid = identity_table.get(digest)
                if cid is None:
                    raise RuntimeError(
                        f"prepare chip={device_id}: callable hash {_format_digest(digest)} not registered"
                    )
                _ensure_prepared(cw, registry, prepared, int(cid), device_id=device_id)
            elif sub_cmd == _CTRL_REGISTER:
                digest = _read_control_digest(buf)
                callable_obj = _read_chip_callable(buf)
                _validate_chip_payload_digest(
                    callable_obj,
                    digest,
                    platform=chip_platform,
                    runtime=chip_runtime,
                    context=f"chip_process dev={device_id}",
                )
                if digest in identity_table:
                    identity_refs[digest] = identity_refs.get(digest, 1) + 1
                else:
                    cid = _allocate_local_slot(registry)
                    # Self-heal when a prior unregister popped the local
                    # identity table but failed before clearing device
                    # prepared state for the reusable private slot.
                    if int(cid) in prepared:
                        try:
                            cw.unregister_callable(int(cid))
                        except Exception:  # noqa: BLE001
                            pass
                        prepared.discard(int(cid))
                    cw.register_callable_from_blob(int(cid), callable_obj.buffer_ptr())
                    prepared.add(int(cid))
                    # The native slot is ready before the digest can be resolved.
                    registry[cid] = callable_obj
                    identity_refs[digest] = 1
                    identity_table[digest] = cid
            elif sub_cmd == _CTRL_UNREGISTER:
                digest = _read_control_digest(buf)
                cid = identity_table.get(digest)
                if cid is not None:
                    refs = identity_refs.get(digest, 1)
                    if refs > 1:
                        identity_refs[digest] = refs - 1
                    else:
                        # Mutate the resolver only after native unregister
                        # succeeds. A device error must not leave the digest
                        # absent locally while its prepared slot remains live.
                        if not (
                            isinstance(import_registry.host_mappings, ChildHostMappings)
                            and import_registry.host_mappings.native_finalized
                        ):
                            cw.unregister_callable(int(cid))
                        identity_refs.pop(digest, None)
                        identity_table.pop(digest, None)
                        registry.pop(int(cid), None)
                        prepared.discard(int(cid))
            elif sub_cmd == _CTRL_ALLOC_DOMAIN:
                _handle_ctrl_alloc_domain(cw, buf, base_comm_handle=base_comm_handle)
            elif sub_cmd == _CTRL_CCU_DOMAIN:
                with _ctrl_payload(buf, what="CCU domain") as payload:
                    size = len(payload)
                    if size < _CCU_DOMAIN_REQUEST.size:
                        raise ValueError("CCU domain control payload size mismatch")
                    allocation, generation, operation, digest, _ = _CCU_DOMAIN_REQUEST.unpack_from(payload)
                    if terminal and operation not in (
                        3,
                        4,
                        7,
                        _CCU_CONFIRM_PRODUCERS_STOPPED,
                        _CCU_STOP_MISSIONS,
                    ):
                        raise RuntimeError("CCU admission is closed; only cleanup controls are accepted")
                    terminal_operation = operation in (_CCU_CONFIRM_PRODUCERS_STOPPED, _CCU_STOP_MISSIONS)
                    comm = base_comm_handle if terminal_operation else _require_base_communicator(base_comm_handle)
                    result = 0
                    if terminal_operation:
                        if size != _CCU_DOMAIN_REQUEST.size:
                            raise ValueError("CCU terminal control payload size mismatch")
                        ccu_terminal_requested = True
                        cw.control_ccu_terminal(operation)
                    elif operation == 9:
                        try:
                            tail = _CCU_DOMAIN_REQUEST.size
                            collective_id, rank_count, domain_rank, ccu_id = struct.unpack_from("<QIII", payload, tail)
                            if size != tail + 20 + rank_count * 4 or rank_count < 1 or domain_rank >= rank_count:
                                raise ValueError("invalid domain CCU registration topology")
                            rank_ids = list(struct.unpack_from(f"<{rank_count}I", payload, tail + 20))
                            cid = identity_table.get(digest)
                            if cid is None:
                                raise RuntimeError("CCU callable is not registered on this chip")
                            from .ccu import runtime_build_identity  # noqa: PLC0415

                            sdk_id, isa_id = runtime_build_identity()
                            result = cw.register_ccu_callable(
                                comm,
                                collective_id,
                                int(cid),
                                rank_ids,
                                domain_rank,
                                sdk_id,
                                isa_id,
                                8,
                                allocation,
                                ccu_id,
                            )
                        except Exception:
                            if not cw.communication_cleanup_confirmed():
                                raise
                            result = -1
                        else:
                            ccu_bindings[result] = (allocation, ccu_id)
                            ccu_binding_acquisitions[result] = ccu_binding_acquisitions.get(result, 0) + 1
                    elif operation == 10:
                        cw.release_ccu_registration(comm, allocation)
                        remaining = ccu_binding_acquisitions.get(allocation, 1) - 1
                        if remaining:
                            ccu_binding_acquisitions[allocation] = remaining
                        else:
                            ccu_binding_acquisitions.pop(allocation, None)
                            ccu_bindings.pop(allocation, None)
                    elif operation == 5:
                        tail = _CCU_DOMAIN_REQUEST.size
                        collective_id, rank_count, domain_rank = struct.unpack_from("<QII", payload, tail)
                        if size != tail + 16 + rank_count * 4 or rank_count < 2 or domain_rank >= rank_count:
                            raise ValueError("invalid CCU registration topology")
                        rank_ids = list(struct.unpack_from(f"<{rank_count}I", payload, tail + 16))
                        cid = identity_table.get(digest)
                        if cid is None:
                            raise RuntimeError("CCU callable is not registered on this chip")
                        from .ccu import ChipCcuBinding, runtime_build_identity  # noqa: PLC0415 -- A5-only control

                        sdk_id, isa_id = runtime_build_identity()
                        result = cw.register_ccu_callable(
                            comm, collective_id, int(cid), rank_ids, domain_rank, sdk_id, isa_id, allocation
                        )
                        binding = ccu_bindings.setdefault(result, ChipCcuBinding(cw, comm, result, 120.0))
                        ccu_callables[digest] = binding
                    elif operation == 6:
                        if size != _CCU_DOMAIN_REQUEST.size + 8:
                            raise ValueError("CCU context association payload size mismatch")
                        binding = ccu_callables[digest]
                        context = struct.unpack_from("<Q", payload, _CCU_DOMAIN_REQUEST.size)[0]
                        ccu_contexts[(digest, context)] = (binding, allocation)
                        result = binding.registration
                    else:
                        if size != _CCU_DOMAIN_REQUEST.size:
                            raise ValueError("CCU run control payload size mismatch")
                        result = cw.control_ccu_run(comm, allocation, operation, generation)
                    struct.pack_into("<i", payload, _CCU_DOMAIN_REQUEST.size - 4, result)
            elif sub_cmd == _CTRL_RELEASE_DOMAIN:
                released, marker_cleanup_error = _handle_ctrl_release_domain(cw, buf, base_comm_handle=base_comm_handle)
                for registration, binding in tuple(ccu_bindings.items()):
                    if isinstance(binding, tuple) and binding[0] == released:
                        del ccu_bindings[registration]
                        ccu_binding_acquisitions.pop(registration, None)
                for key, (_, allocation) in tuple(ccu_contexts.items()):
                    if allocation == released:
                        del ccu_contexts[key]
                if marker_cleanup_error is not None:
                    raise marker_cleanup_error
            elif sub_cmd == _CTRL_COMM_INIT:
                base_comm_handle = _handle_ctrl_comm_init(cw, buf)
            elif sub_cmd == _CTRL_HOST_DDR:
                mappings = import_registry.host_mappings
                if not isinstance(mappings, ChildHostMappings):
                    raise RuntimeError("L3 MAP requires local onboard TMR chip workers")
                with _ctrl_payload(buf, what="Host DDR") as payload:
                    reply = mappings.handle(bytes(payload))
                    if len(reply) != len(payload):
                        raise RuntimeError("Host DDR control reply size differs from its request")
                    payload[:] = reply
            elif sub_cmd == _CTRL_DELEGATED_REGION:
                _handle_ctrl_delegated_region_terminal(buf, provider_transaction_table, provider_region_store)
            elif sub_cmd == _CTRL_COMMITTED_DEVICE_MEMORY:
                struct.pack_into("Q", buf, _CTRL_OFF_RESULT, cw.committed_device_memory)
            elif sub_cmd == _CTRL_DEVICE_MEMORY_INFO:
                info = cw.device_memory_info()
                _DEVICE_MEMORY_INFO.pack_into(buf, _CTRL_OFF_RESULT, info.free_bytes, info.total_bytes)
            elif sub_cmd == _CTRL_DFX_FLUSH:
                # Synchronous in the serve loop. The parent only issues this
                # with no run outstanding, so no task frame is staged behind it
                # and the handler cannot collide with an active run.
                #
                # The budget is the parent's, carried in a0, and a frame
                # without one is a malformed request rather than an invitation
                # to pick a ceiling here.
                timeout_ms = struct.unpack_from("Q", buf, _CTRL_OFF_ARG0)[0]
                if timeout_ms == 0:
                    raise RuntimeError("flush_diagnostics: control frame carried no timeout budget")
                if not (
                    isinstance(import_registry.host_mappings, ChildHostMappings)
                    and import_registry.host_mappings.native_finalized
                ):
                    cw.flush_diagnostics(min(int(timeout_ms), _MAX_FLUSH_TIMEOUT_MS))
                _DFX_FLUSH_REPORT.pack_into(buf, _CTRL_OFF_RESULT, 0, 0, 0, 0)
            elif sub_cmd == _CTRL_IMPORT_RELEASE:
                import_registry.unregister(_unpack_identity_wire(_read_control_digest(buf)))
            elif sub_cmd == CTRL_GLOBAL_DOMAIN_PREPARE:
                _handle_ctrl_global_domain_prepare(cw, buf, global_domain_store)
            elif sub_cmd == CTRL_GLOBAL_DOMAIN_IMPORT:
                _handle_ctrl_global_domain_import(cw, buf, global_domain_store)
            elif sub_cmd == CTRL_GLOBAL_DOMAIN_RELEASE:
                _handle_ctrl_global_domain_release(cw, buf, global_domain_store)
            elif sub_cmd == CTRL_GLOBAL_DOMAIN_UNMAP:
                _handle_ctrl_global_domain_release(cw, buf, global_domain_store, unmap_only=True)
            elif sub_cmd == CTRL_GLOBAL_DOMAIN_COPY_TO:
                _handle_ctrl_global_domain_copy(
                    cw,
                    buf,
                    global_domain_store,
                    copy_to_device=True,
                )
            elif sub_cmd == CTRL_GLOBAL_DOMAIN_COPY_FROM:
                _handle_ctrl_global_domain_copy(
                    cw,
                    buf,
                    global_domain_store,
                    copy_to_device=False,
                )
            else:
                raise RuntimeError(f"unknown control sub-command {int(sub_cmd)}")
        except CommMarkerCleanupError as e:
            code = _CTRL_ERR_MARKER_CLEANUP_FAILED
            msg = _format_exc(f"chip_process dev={device_id} ctrl={int(sub_cmd)}", e)
        except CommTeardownDeferred as e:
            code = MAILBOX_ERROR_DEFERRED
            msg = _format_exc(f"chip_process dev={device_id} ctrl={int(sub_cmd)}", e)
        except Exception as e:  # noqa: BLE001
            code = 1
            if sub_cmd in (_CTRL_REGISTER, _CTRL_UNREGISTER):
                op = "register" if sub_cmd == _CTRL_REGISTER else "unregister"
                msg = _format_exc(f"{op} hash={_format_digest(_read_control_digest(buf))} chip={device_id}", e)
            else:
                msg = _format_exc(f"chip_process dev={device_id} ctrl={int(sub_cmd)}", e)
        finally:
            # An exported region is a device resource this child's host side owns and releases
            # before its reset, so while one is held no run may be ordered behind another.
            #
            # In a `finally` covering every sub-command, because a command that *failed* can still
            # have left the store owning a resource: a delegated allocation publishes its reply
            # after the resource record exists, and publication allocates, so it can raise with the
            # region live. The outer loop survives that error, so a flag left at its previous value
            # would say no region is held while one is. The same reasoning covers a failed release,
            # whose debt keeps the resource — and the query is non-mutating, so asking costs the
            # error path nothing and changes nothing about it.
            try:
                cw.set_exported_device_regions_live(provider_region_store.holds_resources)
            except Exception as flag_error:  # noqa: BLE001
                # The flag could not be refreshed, so what this worker owns is unknown. Declare a
                # region live: withholding every join is the answer that cannot be unsafe.
                #
                # The command's own failure is what the caller asked about, so it is settled first
                # and anything that happens while cleaning up is appended to it, never over it.
                if code == 0:
                    code = 1
                    msg = _format_exc(f"chip_process dev={device_id} ctrl={int(sub_cmd)} region ownership", flag_error)
                elif code == _CTRL_ERR_MARKER_CLEANUP_FAILED:
                    code = 1
                    msg = (msg + "; " if msg else "") + _format_exc(
                        f"chip_process dev={device_id} ctrl={int(sub_cmd)} region ownership", flag_error
                    )
                conservative = False
                try:
                    cw.set_exported_device_regions_live(True)
                    conservative = True
                except Exception:  # noqa: BLE001
                    pass
                if not conservative:
                    # The native flag may still read false while a region is held, which would let
                    # a later run be ordered behind another whose failure could end the generation
                    # those regions belong to. Reporting the command error and carrying on would
                    # leave exactly that. So the child stops taking work, through the same
                    # shutdown word the loop already polls and the parent already writes — no new
                    # teardown path, and the dispatches that would have been admitted fail instead.
                    #
                    # The lane is stopped *first*, and separately. Breaking the loop is not enough:
                    # the ordinary close that follows drains, and a drain launches before it waits,
                    # so an activated prepared successor would reach the device on the way out —
                    # moving the unsafe admission into cleanup rather than preventing it. Runs
                    # already launched keep their own drains.
                    try:
                        cw._stop_chip_run_lane_admission()  # noqa: SLF001 -- no public equivalent
                    except Exception as stop_error:  # noqa: BLE001
                        msg = (msg + "; " if msg else "") + _format_exc(
                            f"chip_process dev={device_id} stop chip run lane admission", stop_error
                        )
                    if code == MAILBOX_ERROR_DEFERRED:
                        code = 1
                        msg = msg or f"chip_process dev={device_id} ctrl={int(sub_cmd)}: shutdown requested"
                    _mailbox_store_i32(_buffer_field_addr(buf, _OFF_SHUTDOWN), _SHUTDOWN_REQUESTED)
        return code, msg

    # One run-state entry per run this endpoint may hold, plus the hand-offs in
    # flight: `M = granted + K`. Never the mailbox's compile-time width — a child
    # granted fewer sets than some other endpoint must not poll, or answer on, an
    # entry its parent will never publish to.
    live_entry_count = granted_sets + MAILBOX_REQUEST_FRAMES

    def run_staged_frame_loop() -> None:  # noqa: PLR0912, PLR0915 -- one progress owner drives control and every run
        nonlocal ccu_terminal_requested
        # Two pools, with different lifetimes. A request frame carries one
        # submission's bytes and goes back as soon as they are copied out; a
        # run-state entry carries the run itself, for as long as it lives.
        frame_bufs = [
            buf[(1 + index) * MAILBOX_FRAME_SIZE : (2 + index) * MAILBOX_FRAME_SIZE]
            for index in range(MAILBOX_REQUEST_FRAMES)
        ]
        frame_addrs = [mailbox_addr + (1 + index) * MAILBOX_FRAME_SIZE for index in range(MAILBOX_REQUEST_FRAMES)]
        state_addr0, state_addr1 = (addr + _OFF_STATE for addr in frame_addrs)
        ready_states = (_TASK_READY, _PREPARE_READY, _ACTIVE_PREPARE_READY, _ACTIVATE)
        _, args_capacity, args_offsets = _chip_mailbox_layout(granted_sets, chip_platform)
        args_addrs = [mailbox_addr + offset for offset in args_offsets]
        entry_bufs = [
            buf[
                MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE : MAILBOX_RUN_ENTRY_TABLE_OFFSET
                + (index + 1) * MAILBOX_RUN_ENTRY_STRIDE
            ]
            for index in range(live_entry_count)
        ]
        entry_addrs = [
            mailbox_addr + MAILBOX_RUN_ENTRY_TABLE_OFFSET + index * MAILBOX_RUN_ENTRY_STRIDE
            for index in range(live_entry_count)
        ]

        @dataclass
        class _StagedRun(_TracedDispatch):
            index: int
            entry_buf: memoryview
            entry_addr: int
            entry_generation: int
            identity: _RunEntryIdentity
            cid: int
            config: CallConfig
            provenance: _DispatchProvenance
            activated: bool
            digest: bytes
            prepare_front: bool = False
            chip_run: Any = None
            launched_published: bool = False
            ended_published: bool = False
            observation_requested: bool = False
            published_disposition: int = _DISPOSITION_NONE
            uses_ccu: bool = False
            ccu_binding: Any = None
            ccu_started: bool = False
            native_activated: bool = False
            prepare_ordered: bool = False
            enqueued_held: bool = False
            cancelled_before_launch: bool = False

            def preparation_failure_is_local(self) -> bool:
                # _prepare_front rethrows the run's cached failure. The normal
                # progress loop delivers it once if rollback released every use.
                return (
                    not self.prepare_ordered
                    and not self.uses_ccu
                    and not self.chip_run.lane_poisoned
                    and not self.chip_run._owner_recovery_required
                    and self.chip_run.done()
                )

        staged_runs: dict[int, _StagedRun] = {}
        # Keep run objects alive after frame handback while peers coordinate native CCU cleanup.
        terminal_staged_runs: list[_StagedRun] = []

        def task_frame_references_digest(digest: bytes) -> bool:
            # A live run's digest, from this side's own record of it: the frame
            # that carried the bytes may already be back with the parent, so the
            # payload is no longer where it could be re-read.
            return any(staged.digest == digest for staged in staged_runs.values())

        def publish_terminal(staged: _StagedRun, code: int) -> None:
            # Timestamp immediately before release. Emit afterwards using only
            # the private identity, as the parent may already have reused the entry.
            publish_ns = time.monotonic_ns() if _host_spans_active() else 0
            _mailbox_store_i32(
                staged.entry_addr + _OFF_ENTRY_STATE,
                _TASK_DONE if code == 0 else _TASK_FAILED,
            )
            if publish_ns:
                item = staged.identity
                _emit_host_span(
                    "chip.publish_result",
                    item.run_id,
                    0,
                    0,
                    publish_ns,
                    0,
                    f"hk=i ho=c{staged.dispatch_trace_key(parent_pid)} run_id={item.run_id} "
                    f"dispatch_id={item.dispatch_id} outcome={code}",
                )

        def fail_run(staged: _StagedRun, message: str) -> None:
            _write_entry_error(staged.entry_buf, 1, message)
            publish_terminal(staged, 1)

        def release_request_frame(frame_index: int, entry_addr: int, frame_generation: int) -> None:
            """Say the payload is copied, which hands this frame back to the parent.

            Published before anything slow — the preparation below can take as long as it likes
            without holding 64 KiB of transport that nothing needs any more. See
            :func:`_return_request_frame` for the store order this depends on.
            """
            _return_request_frame(frame_addrs[frame_index], entry_addr, frame_generation)

        # Each mmap can hold an fd. Keep only this child's live entry capacity,
        # even when a long L3 scope stages many more blocks before dispatch.
        template_mappings: OrderedDict[int, SharedMemoryAttachment] = OrderedDict()

        def map_template(block: int, name: str) -> tuple[SharedMemoryAttachment, bool]:
            template = template_mappings.get(block)
            if template is not None and template.name == name:
                template_mappings.move_to_end(block)
                return template, False
            # Earlier frames have copied their TaskArgs. Close first so even
            # a failed attachment leaves no stale cache entry.
            if template is not None:
                template_mappings.pop(block).close()
            elif len(template_mappings) >= live_entry_count:
                template_mappings.popitem(last=False)[1].close()
            template = SharedMemoryAttachment.from_name(name)
            try:
                template_mappings[block] = template
            except BaseException:
                template.close()
                raise
            return template, True

        def stage_request(frame_index: int, frame_state: int) -> _StagedRun | None:
            """Take one hand-off: verify it, copy the payload out, and give the frame back."""
            request_start = time.monotonic_ns() if _host_spans_active() else 0
            frame_buf = frame_bufs[frame_index]
            frame_addr = frame_addrs[frame_index]
            # Bounds and identity decide whether this side may publish into that entry at all, so
            # both are settled before it claims any right to, and outside the handler below: a
            # header it cannot attribute is not a failure it may report against a run.
            entry_index, entry_generation, frame_generation = _read_request_frame_header(frame_buf)
            if entry_index >= live_entry_count or entry_generation % 2 == 0:
                _abandon_request_frame(frame_addr)
                raise _RequestHeaderInvalid(
                    f"request frame {frame_index} names entry {entry_index} at generation "
                    f"{entry_generation}, which no publication into this endpoint's {live_entry_count} "
                    f"entries could have written"
                )
            # The entry's generation. It is what distinguishes this run from any later occupant of
            # the same entry, so a frame left over from a previous one is refused rather than acted
            # on under the new identity — and refused silently, because the parent reclaimed that
            # frame from its own record when it released the entry.
            live_generation = _mailbox_load_u64(entry_addrs[entry_index] + _OFF_ENTRY_GENERATION)
            if live_generation != entry_generation:
                _abandon_request_frame(frame_addr)
                return None
            entry_buf = entry_bufs[entry_index]
            entry_addr = entry_addrs[entry_index]
            try:
                identity = _read_run_entry_identity(entry_buf)
                run_id, slot_id, generation, dispatch_id, _task_slot, group_index, group_size = identity
                pipeline_slot, pipeline_reserved, pipeline_generation = _PIPELINE_LEASE_FMT.unpack_from(
                    frame_buf, _OFF_PIPELINE_LEASE
                )
                if run_id == 0 or generation == 0 or dispatch_id == 0:
                    raise RuntimeError(f"invalid run identity {identity}")
                if slot_id != pipeline_slot:
                    raise RuntimeError(
                        f"run-state entry {entry_index} and its payload disagree about the resource set "
                        f"(identity={slot_id}, lease={pipeline_slot})"
                    )
                if pipeline_reserved != 0 or pipeline_generation != generation:
                    raise RuntimeError(
                        "payload pipeline lease does not match its run identity "
                        f"(reserved={pipeline_reserved}, lease_generation={pipeline_generation}, "
                        f"identity_generation={generation})"
                    )

                digest = _read_task_digest(frame_buf)
                cid = identity_table.get(digest)
                if cid is None:
                    raise RuntimeError(f"callable hash {_format_digest(digest)} not registered")
                if cid not in prepared:
                    raise RuntimeError(
                        f"cid {cid} not prepared before task publication (register via _CTRL_REGISTER first)"
                    )
                staged_config, staged_provenance = read_task_config(frame_buf, identity, digest)
                # The frame protects the args until read_args_from_blob has copied
                # them, including when the blob follows the run-state table.
                template_bytes = struct.unpack_from("Q", frame_buf, _OFF_CALLABLE)[0]
                if template_bytes:
                    read_start = time.monotonic_ns() if _host_spans_active() else 0
                    name = _read_shm_name(frame_buf, _OFF_TASK_ARGS_BLOB)
                    block, image_generation = struct.unpack_from(
                        "=QQ", frame_buf, _OFF_TASK_ARGS_BLOB + _CTRL_SHM_NAME_BYTES
                    )
                    template, mapped = map_template(block, name)
                    assert template.buf is not None
                    if template_bytes > template.size:
                        raise RuntimeError("Group template length exceeds shared memory capacity")
                    with template.buf[:template_bytes] as payload:
                        args = _read_group_member(payload, group_index, group_size, image_generation)
                    if read_start:
                        _emit_host_span(
                            "chip.group_read",
                            run_id,
                            0,
                            0,
                            read_start,
                            time.monotonic_ns() - read_start,
                            f"run_id={run_id} dispatch_id={dispatch_id} task_slot={_task_slot} "
                            f"group_index={group_index} group_size={group_size} "
                            f"group_block={block} group_generation={image_generation} group_mapped={int(mapped)}",
                        )
                else:
                    args = read_args_from_blob(args_addrs[frame_index], args_capacity)
                staged = _StagedRun(
                    index=entry_index,
                    entry_buf=entry_buf,
                    entry_addr=entry_addr,
                    entry_generation=entry_generation,
                    identity=identity,
                    cid=int(cid),
                    config=staged_config,
                    provenance=staged_provenance,
                    activated=frame_state in (_TASK_READY, _ACTIVATE),
                    digest=digest,
                    prepare_front=frame_state == _ACTIVE_PREPARE_READY,
                )
                staged.pending_args = args  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001
                message = _format_exc(f"chip_process dev={device_id} frame={frame_index}", e)
                # Reached only with the entry's identity already established, so this run is this
                # side's to report. Every access to the frame completes before the terminal state,
                # and the ACK is the last of them: the parent may free and refill both the frame
                # and the entry the instant it observes that state, so a store made afterwards
                # lands in a live successor's payload or identity.
                release_request_frame(frame_index, entry_addr, frame_generation)
                _write_entry_error(entry_buf, 1, message)
                _mailbox_store_i32(entry_addr + _OFF_ENTRY_STATE, _TASK_FAILED)
                return None
            release_request_frame(frame_index, entry_addr, frame_generation)
            if request_start:
                _trace_work(
                    "chip.read_request",
                    request_start,
                    run_id,
                    f"hf=d{staged.dispatch_trace_key(parent_pid)} hz=L2_Worker hn=Host_Main "
                    f"dispatch_id={dispatch_id} task_slot={_task_slot} group_index={group_index}",
                )
            return staged

        def submit_run(staged: _StagedRun, *, defer_staged_publish: bool = False) -> None:
            run_id, slot_id, generation, dispatch_id, _task_slot, _group_index, _group_size = staged.identity
            # The bytes were decoded into the wire TaskArgs while the frame was still held; those
            # tensors resolve to local bases (map-once, cached by canonical identity) and rebuild
            # at those bases, as the non-pipelined task path does. The lane copies the args into
            # its own storage, so this POD need not outlive the call.
            params_start = time.monotonic_ns() if _host_spans_active() else 0
            args = staged.pending_args  # type: ignore[attr-defined]
            plan = args.ccu_bindings()
            staged.uses_ccu = bool(plan)
            if staged.uses_ccu:
                from .ccu import ChipCcuRunSet  # noqa: PLC0415

                registrations = []
                for allocation, registration, ccu_id in plan:
                    if ccu_bindings.get(registration) != (allocation, ccu_id):
                        raise ValueError("invalid or expired domain CCU binding")
                    if registration not in registrations:
                        registrations.append(registration)
                staged.ccu_binding = ChipCcuRunSet(cw, base_comm_handle, registrations, dispatch_id, dispatch_id)
            with _worker_scope("chip.check_arguments", staged, detail=True):
                _validate_chip_directions(registry.get(staged.cid), args)
                Worker._validate_map_aliases(args)
            if staged.config.output_prefix:
                _bind_host_log_session_directory()
            # Reserve before native admission; uncertain completion retains the use.
            if import_registry.host_mappings is not None:
                import_registry.host_mappings.acquire(staged.identity, args)
            try:
                with _worker_scope("chip.resolve_addresses", staged, detail=True):
                    chip_args = _materialize_chip_task_args(args, import_registry, wse=chip_platform == "wsesim")
            except BaseException:
                if import_registry.host_mappings is not None:
                    import_registry.host_mappings.release(staged.identity)
                raise
            _trace_work("chip.prepare_arguments", params_start, staged)
            try:
                staged.chip_run = cw._submit_chip_run_materialized(
                    staged.cid,
                    chip_args,
                    staged.config,
                    slot_id,
                    generation,
                    run_id,
                    dispatch_id,
                    staged.entry_addr + _OFF_ENTRY_ACCEPTED,
                    _TASK_ACCEPTED,
                    False,
                    **staged.provenance._asdict(),
                )
                staged.pending_args = None  # type: ignore[attr-defined]
                staged.chip_run.bind_peer_cancel(staged.entry_addr + _OFF_ENTRY_PEER_CANCEL_REQUESTED)
                if getattr(staged, "prepare_front", False):
                    staged.chip_run._prepare_front()
            except Exception as error:
                if settle_before_launch(staged, error):
                    return
                raise
            if (
                staged.config.enable_core_swimlane
                and chip_platform == "a5"
                and chip_runtime in _A5_CORE_SWIMLANE_RUNTIMES
            ):
                _mailbox_store_i32(mailbox_addr + _OFF_A5_CORE_SWIMLANE_USED, 1)
            raw_disposition = staged.chip_run.preparation_disposition
            disposition = int(getattr(raw_disposition, "value", raw_disposition))
            if disposition not in (_VALIDATED_ONLY, _NATIVE_PREPARED):
                raise RuntimeError(f"chip run lane returned invalid preparation disposition {disposition}")
            _mailbox_store_i32(staged.entry_addr + _OFF_ENTRY_PREPARATION_DISPOSITION, disposition)
            _write_entry_error(staged.entry_buf, 0, "")
            staged.published_disposition = disposition
            if defer_staged_publish:
                return
            _mailbox_store_i32(staged.entry_addr + _OFF_ENTRY_STATE, _FRAME_STAGED)
            if staged.activated:
                activate_run(staged)

        def discard_unlaunched_ccu(staged: _StagedRun) -> None:
            if staged.ccu_binding is not None and not staged.ccu_started:
                staged.ccu_binding.discard()
                staged.ccu_binding = None

        def settle_before_launch(
            staged: _StagedRun,
            error: Exception | None,
            cancel_message: str = "peer failed in the same run before activation",
        ) -> bool:
            """Consume a proven local cancellation. Other failures remain the caller's to report."""
            run = staged.chip_run
            if error is not None and (run is None or staged.ccu_binding is None):
                # An ordinary submission or one without a handle needs an explicit refusal.
                if not isinstance(error, (RunPreparationRefused, _UnadmittedAllocationError)):
                    return False
                needs_recovery = False
            else:
                needs_recovery = run._owner_recovery_required
            if staged.ccu_binding is not None and (
                staged.ccu_binding.started
                or staged.native_activated
                or needs_recovery
                or (run is not None and (run.launched or run.lane_poisoned))
            ):
                if error is None:
                    raise RuntimeError("CCU cancellation requires native owner recovery")
                return False

            try:
                discard_unlaunched_ccu(staged)
                if not needs_recovery and import_registry.host_mappings is not None:
                    import_registry.host_mappings.release(staged.identity)
            except Exception as cleanup:
                if error is None:
                    raise
                # The mailbox carries one string. Keep both causes ahead of optional context.
                raise _PreparationCleanupError(f"{type(error).__name__}: {error}; cleanup: {cleanup}") from error

            if error is not None and not isinstance(error, _ChipRunCancelledBeforeLaunch):
                return False
            staged.cancelled_before_launch = True
            staged_runs.pop(staged.index, None)
            fail_run(staged, cancel_message)
            return True

        def abandon_before_launch(staged: _StagedRun, reason: str) -> None:
            staged.chip_run.abandon()
            if staged.ccu_binding is not None:
                # A failed retry may already be terminal, even after a successful rollback.
                try:
                    staged.chip_run._raise_if_failed()
                except Exception as error:
                    if not settle_before_launch(staged, error, reason):
                        raise
                    return
            settle_before_launch(staged, None, reason)

        def close_ccu_admission() -> None:
            nonlocal ccu_terminal_requested
            ccu_terminal_requested = True
            cw._fence_chip_run_lane()

        def cancel_before_activation(staged: _StagedRun) -> bool:
            if not _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_PEER_CANCEL_REQUESTED):
                return False
            abandon_before_launch(staged, "peer failed in the same run before activation")
            return True

        def activate_run(staged: _StagedRun) -> bool:
            if cancel_before_activation(staged):
                return True
            for previous in staged_runs.values():
                if (
                    previous.identity.dispatch_id < staged.identity.dispatch_id
                    and not previous.ended_published
                    and (previous.ccu_binding is not None or staged.ccu_binding is not None)
                ):
                    return False
            if staged.ccu_binding is not None:
                # Direct activation grants permission before the Host orchestration has necessarily run.
                if staged.published_disposition != _NATIVE_PREPARED:
                    if not staged.prepare_ordered and not request_ordered_preparation(staged):
                        return True
                    if staged.published_disposition != _NATIVE_PREPARED:
                        return False
                    if cancel_before_activation(staged):
                        return True
                staged.ccu_binding.begin()
                staged.ccu_started = True
            try:
                with _worker_scope("chip.activate", staged):
                    staged.chip_run.activate()
                staged.native_activated = True
            except BaseException:
                # A launched CCU mission keeps its uses until coordinated cleanup.
                if (
                    staged.ccu_binding is None
                    and import_registry.host_mappings is not None
                    and not staged.chip_run._owner_recovery_required
                ):
                    import_registry.host_mappings.release(staged.identity)
                raise
            return True

        def finish_ccu_run(staged: _StagedRun) -> None:
            if staged.ccu_started:
                staged.ccu_binding.finish()
                staged.ccu_started = False

        def republish_native_preparation(staged: _StagedRun, native_prepared: bool | None = None) -> None:
            """Publish a staged run's preparation once it becomes native, not only when it staged.

            A run staged behind a predecessor that has not launched yet cannot be prepared beside
            it, so it stages validated-only and the lane prepares it later — when that predecessor
            reaches the device. The parent caches what was published, so without this the run waits
            for ordinary promotion instead of the early launch it has earned.

            Only the disposition word is written; the state word belongs to the parent's exchange.
            See :func:`_publish_native_promotion`.
            """
            if staged.published_disposition != _VALIDATED_ONLY:
                return
            if native_prepared is None:
                raw = staged.chip_run.preparation_disposition
                native_prepared = int(getattr(raw, "value", raw)) == _NATIVE_PREPARED
            if not native_prepared:
                return
            disposition = _NATIVE_PREPARED
            if _publish_native_promotion(staged.entry_addr, staged.entry_buf, staged.identity, disposition):
                staged.published_disposition = disposition

        def request_ordered_preparation(staged: _StagedRun) -> bool:
            """Return False only if cancellation has handed the entry back to its parent."""
            try:
                staged.chip_run._prepare_front()
            except Exception as error:
                if staged.uses_ccu and settle_before_launch(staged, error):
                    return False
                raise
            staged.prepare_ordered = True
            republish_native_preparation(staged)
            return True

        def publish_completed_run(staged: _StagedRun, ccu_error: Exception | None = None) -> tuple[int, str]:
            trace_start = time.monotonic_ns() if _host_spans_active() else 0
            try:
                return finish_and_publish(staged, ccu_error)
            finally:
                if trace_start:
                    _trace_work("chip.deliver_result", trace_start, staged)

        def finish_and_publish(staged: _StagedRun, ccu_error: Exception | None) -> tuple[int, str]:
            code = 0
            msg = ""
            try:
                trace_start = time.monotonic_ns() if _host_spans_active() else 0
                try:
                    staged.chip_run._raise_if_failed()
                finally:
                    if trace_start:
                        _trace_work("chip.observe_result", trace_start, staged)
                if ccu_error is not None:
                    raise ccu_error
                finish_ccu_run(staged)
            except Exception as e:  # noqa: BLE001
                if staged.uses_ccu and not staged.native_activated:
                    if settle_before_launch(staged, e):
                        return 1, str(e)
                elif (
                    import_registry.host_mappings is not None
                    and not staged.ccu_started
                    and not staged.chip_run._owner_recovery_required
                ):
                    import_registry.host_mappings.release(staged.identity)
                # A late failure after physical END still requires peer-coordinated cleanup.
                if staged.uses_ccu:
                    close_ccu_admission()
                    terminal_staged_runs.append(staged)
                code = 1
                msg = _format_exc(f"chip_process dev={device_id}: chip run", e)
            else:
                if import_registry.host_mappings is not None:
                    import_registry.host_mappings.release(staged.identity)
            if code == 0 and on_task_done_success is not None:
                try:
                    code, msg = on_task_done_success()
                except Exception as e:  # noqa: BLE001
                    code = 1
                    msg = _format_exc(f"chip_process dev={device_id}: task completion hook", e)
            code, msg = finish_task_logging(staged.config, code, msg)
            # rc and text first, the terminal state last: from the instant the parent observes
            # that state it is the entry's sole accessor, so everything it will read has to be
            # in place before the store that hands it over. This is the child's final access.
            _write_entry_error(staged.entry_buf, code, msg)
            # What this endpoint can hold, measured after this run released its
            # own resources. Published here for the same reason and under the
            # same ordering as the rc: the parent reads it only once it owns the
            # entry. Zero when this endpoint does not size itself, which is what
            # `Orchestrator::note_endpoint_capacity` reads as "no report" — so
            # an endpoint that measures nothing folds into nothing rather than
            # republishing the grant it was given.
            _write_entry_admissible_sets(
                staged.entry_addr, cw._admissible_run_resource_sets if reports_admissible_sets else 0
            )
            publish_terminal(staged, code)
            staged_runs.pop(staged.index, None)
            return code, msg

        parent_pid = os.getppid() if expected_parent_pid is None else expected_parent_pid
        liveness_countdown = _PARENT_LIVENESS_POLL_INTERVAL
        shutdown_message = f"chip_process dev={device_id}: task loop shut down"
        shutdown_addr = _buffer_field_addr(buf, _OFF_SHUTDOWN)
        ccu_control_requires_idle: bool | None = None

        def enqueue_held_if_authorized(staged: _StagedRun, entry_state: int) -> bool:
            nonlocal shutdown_message
            if (
                staged.native_activated
                or staged.enqueued_held
                or entry_state != _FRAME_STAGED
                or not _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS)
                or _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_PEER_CANCEL_REQUESTED)
            ):
                return True
            if (
                _mailbox_load_u64(staged.entry_addr + _OFF_ENTRY_GENERATION) != staged.entry_generation
                or _read_run_entry_identity(staged.entry_buf) != staged.identity
            ):
                shutdown_message = f"chip_process dev={device_id}: stale held enqueue authorization"
                return False
            try:
                if not staged.prepare_ordered:
                    # The held grant follows native acceptance of every
                    # earlier parent; frame consumption alone is insufficient.
                    if not request_ordered_preparation(staged):
                        return True
                staged.enqueued_held = staged.chip_run._enqueue_held()
                if staged.enqueued_held:
                    # Preserve FRAME_STAGED and any concurrent ACTIVATE or CANCEL command.
                    _mailbox_store_i32(staged.entry_addr + _OFF_ENTRY_ENQUEUE_BEFORE_SUCCESS, _HELD_ENQUEUED)
            except Exception as error:
                if staged.preparation_failure_is_local():
                    return True
                shutdown_message = _format_exc("chip run held enqueue", error)
                return False
            return True

        def activate_pending_runs() -> bool:
            nonlocal shutdown_message

            broke_on_activation = False
            for staged in list(staged_runs.values()):
                entry_state = _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_STATE)
                if entry_state == _CANCEL_STAGED:
                    if (
                        staged.activated
                        or staged.native_activated
                        or _read_run_entry_identity(staged.entry_buf) != staged.identity
                    ):
                        shutdown_message = f"chip_process dev={device_id}: stale staged cancellation"
                        return False
                    try:
                        abandon_before_launch(staged, "predecessor failed before launch")
                    except Exception as e:
                        shutdown_message = _format_exc("chip run cancellation", e)
                        return False
                    continue
                if (
                    not staged.prepare_ordered
                    and not staged.native_activated
                    and _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_PREPARE_ORDERED)
                    and not _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_PEER_CANCEL_REQUESTED)
                ):
                    if (
                        _mailbox_load_u64(staged.entry_addr + _OFF_ENTRY_GENERATION) != staged.entry_generation
                        or _read_run_entry_identity(staged.entry_buf) != staged.identity
                    ):
                        shutdown_message = f"chip_process dev={device_id}: stale preparation authorization"
                        return False
                    try:
                        if not request_ordered_preparation(staged):
                            continue
                    except Exception as error:
                        if staged.preparation_failure_is_local():
                            continue
                        shutdown_message = _format_exc("chip run preparation authorization", error)
                        return False
                if not enqueue_held_if_authorized(staged, entry_state):
                    return False
                if (
                    staged.native_activated
                    or staged.cancelled_before_launch
                    or (entry_state != _ACTIVATE and not staged.activated)
                ):
                    continue
                if _read_run_entry_identity(staged.entry_buf) != staged.identity:
                    stale_message = f"chip_process dev={device_id}: stale activation identity"
                    try:
                        abandon_before_launch(staged, stale_message)
                    except Exception as e:  # noqa: BLE001
                        shutdown_message = _format_exc(stale_message, e)
                        broke_on_activation = True
                        break
                    continue
                try:
                    staged.activated = True
                    activate_run(staged)
                except Exception as e:  # noqa: BLE001
                    shutdown_message = _format_exc(f"chip_process dev={device_id}: native activation", e)
                    broke_on_activation = True
                    break
            return not broke_on_activation

        def reject_terminal_frames():
            for frame_index in range(MAILBOX_REQUEST_FRAMES):
                state = _mailbox_load_i32(frame_addrs[frame_index] + _OFF_STATE)
                if state in ready_states:
                    staged = stage_request(frame_index, state)
                    if staged is not None:
                        fail_run(staged, shutdown_message)

        def serve_terminal_host_cleanup():
            mappings = import_registry.host_mappings
            if (
                not isinstance(mappings, ChildHostMappings)
                and not ccu_terminal_requested
                and not global_domain_store.domains
            ):
                return
            # The parent can retain cleanup obligations after NONE/H2D uses
            # retire. Keep the endpoint until the parent completes its protocol
            # and shuts down the transport, even without cached MAP resources.
            cleanup_controls = {
                _CTRL_HOST_DDR,
                _CTRL_CCU_DOMAIN,
                _CTRL_DFX_FLUSH,
                _CTRL_FREE,
                _CTRL_IMPORT_RELEASE,
                _CTRL_UNREGISTER,
                _CTRL_RELEASE_DOMAIN,
                CTRL_GLOBAL_DOMAIN_RELEASE,
                CTRL_GLOBAL_DOMAIN_UNMAP,
                _CTRL_DELEGATED_REGION,
            }
            while os.getppid() == parent_pid:
                state = _mailbox_load_i32(state_addr)
                if state == _SHUTDOWN or _mailbox_load_i32(shutdown_addr) == _SHUTDOWN_REQUESTED:
                    return
                if state == _CONTROL_REQUEST:
                    sub_cmd = int(struct.unpack_from("Q", buf, _OFF_CALLABLE)[0])
                    if sub_cmd in cleanup_controls:
                        code, msg = handle_control(sub_cmd, terminal=True)
                    else:
                        code, msg = 1, shutdown_message
                    _write_error(buf, code, msg)
                    _mailbox_store_i32(state_addr, _CONTROL_DONE)
                reject_terminal_frames()
                # Terminal teardown only; no accepted task waits for this loop.
                _sleep(_STARTUP_POLL_INTERVAL_S)

        try:
            while True:
                control_state = _mailbox_load_i32(state_addr)
                if control_state == _SHUTDOWN or _mailbox_load_i32(shutdown_addr) == _SHUTDOWN_REQUESTED:
                    break
                if control_state == _CONTROL_REQUEST:
                    sub_cmd = struct.unpack_from("Q", buf, _OFF_CALLABLE)[0]
                    registry_control = sub_cmd in (_CTRL_PREPARE, _CTRL_REGISTER, _CTRL_UNREGISTER, _CTRL_HOST_DDR)
                    if sub_cmd == _CTRL_CCU_DOMAIN:
                        if ccu_control_requires_idle is None:
                            ccu_control_requires_idle = _ccu_control_requires_idle(buf)
                        registry_control = ccu_control_requires_idle
                    defer_control = registry_control and bool(staged_runs)
                    if sub_cmd == _CTRL_UNREGISTER:
                        defer_control = defer_control or task_frame_references_digest(_read_control_digest(buf))
                    if not defer_control:
                        code, msg = handle_control(int(sub_cmd))
                        ccu_control_requires_idle = None
                        _write_error(buf, code, msg)
                        _mailbox_store_i32(state_addr, _CONTROL_DONE)
                        if ccu_terminal_requested:
                            shutdown_message = f"chip_process dev={device_id}: CCU terminal cleanup closed admission"
                            break
                        # A handler that could not establish conservative
                        # resource ownership requests this worker's own stop.
                        # Honour it here, before anything below stages,
                        # activates or drives a run: the loop's own check is at
                        # the top, so waiting for the next iteration would admit
                        # exactly the work the stop exists to prevent. The
                        # response above is already published, so the caller
                        # still gets the command's own error.
                        if _mailbox_load_i32(shutdown_addr) == _SHUTDOWN_REQUESTED:
                            shutdown_message = (
                                f"chip_process dev={device_id}: stopped after a control command left device-resource "
                                f"ownership unknown"
                            )
                            break

                new_runs: list[_StagedRun] = []
                invalid_header: str | None = None
                # The parent publishes serially and can refill a frame as soon as stage_request
                # returns it. Sample both before either handback. Acquiring frame 1 also makes
                # any earlier publication to frame 0 visible to a second read.
                state0 = _mailbox_load_i32(state_addr0)
                state1 = _mailbox_load_i32(state_addr1)
                if state1 in ready_states and state0 not in ready_states:
                    state0 = _mailbox_load_i32(state_addr0)
                for frame_index, frame_state in enumerate((state0, state1)):
                    if frame_state in ready_states:
                        try:
                            staged = stage_request(frame_index, frame_state)
                        except _RequestHeaderInvalid as header_error:
                            invalid_header = f"chip_process dev={device_id}: {header_error}"
                            break
                        if staged is not None:
                            new_runs.append(staged)
                if invalid_header is not None:
                    # Bounded and endpoint-wide: this side cannot attribute the header to a run and
                    # will not charge it to one, so it stops and the close below gives every run it
                    # still holds a terminal under this one reason. See _RequestHeaderInvalid.
                    shutdown_message = invalid_header
                    break

                if not activate_pending_runs():
                    break

                if len(new_runs) > 1:
                    new_runs.sort(key=lambda run: run.identity.dispatch_id)
                fast_cohort_wait = (
                    len(new_runs) == 1
                    and not staged_runs
                    and new_runs[0].prepare_front
                    and not new_runs[0].activated
                    and _mailbox_load_i32 is _native_mailbox_load_i32
                    and _mailbox_store_i32 is _native_mailbox_store_i32
                )
                broke_on_fast_activate = False
                for staged in new_runs:
                    if ccu_terminal_requested:
                        fail_run(staged, shutdown_message)
                        continue
                    defer_publish = fast_cohort_wait
                    try:
                        with _worker_scope("chip.submit_request", staged):
                            submit_run(staged, defer_staged_publish=defer_publish)
                    except Exception as e:  # noqa: BLE001
                        message = _format_exc(f"chip_process dev={device_id}: chip run submit", e)
                        if staged.uses_ccu:
                            close_ccu_admission()
                            terminal_staged_runs.append(staged)
                            shutdown_message = message
                        fail_run(staged, message)
                    else:
                        if staged.cancelled_before_launch:
                            continue
                        staged_runs[staged.index] = staged
                        if defer_publish:
                            if staged.published_disposition != _NATIVE_PREPARED or not isinstance(
                                staged.chip_run, _ChipRun
                            ):
                                _mailbox_store_i32(staged.entry_addr + _OFF_ENTRY_STATE, _FRAME_STAGED)
                                continue
                            direct_activate = staged.ccu_binding is None
                            try:
                                with _worker_scope("chip.wait_and_activate", staged):
                                    outcome = _publish_staged_and_wait_activate(
                                        staged.chip_run,
                                        mailbox_addr,
                                        state_addr,
                                        shutdown_addr,
                                        staged.entry_addr,
                                        staged.identity,
                                        direct_activate,
                                    )
                            except Exception as e:  # noqa: BLE001
                                staged.activated = True
                                if (
                                    direct_activate
                                    and import_registry.host_mappings is not None
                                    and not staged.chip_run._owner_recovery_required
                                ):
                                    import_registry.host_mappings.release(staged.identity)
                                shutdown_message = _format_exc(f"chip_process dev={device_id}: native activation", e)
                                broke_on_fast_activate = True
                                break
                            if outcome == 2:
                                staged.activated = True
                                staged.native_activated = True
                            elif outcome == 1 and not activate_pending_runs():
                                broke_on_fast_activate = True
                                break
                if broke_on_fast_activate:
                    break

                if ccu_terminal_requested:
                    break

                ordered = list(staged_runs.values())
                if len(ordered) > 1:
                    ordered.sort(key=lambda run: run.identity.dispatch_id)
                requests = []
                for staged in ordered:
                    if not staged.observation_requested and _mailbox_load_i32(
                        staged.entry_addr + _OFF_ENTRY_OBSERVATION_REQUESTED
                    ):
                        if _read_run_entry_identity(staged.entry_buf) != staged.identity:
                            shutdown_message = f"chip_process dev={device_id}: stale observation request identity"
                            break
                        staged.observation_requested = True
                    requests.append((staged.chip_run, staged.observation_requested, staged.launched_published))
                if len(requests) != len(ordered):
                    break
                try:
                    progress: list[tuple[bool, bool, bool, bool]] = (
                        ordered[0].chip_run._progress_mailbox(requests) if ordered else []
                    )
                    if len(progress) != len(ordered):
                        raise RuntimeError("chip mailbox returned an unexpected number of run states")
                except Exception as e:  # noqa: BLE001
                    shutdown_message = _format_exc(f"chip_process dev={device_id}: chip run progress", e)
                    break

                stop_progress = False
                for staged, (native_prepared, launched, ended, terminal) in zip(ordered, progress):
                    try:
                        republish_native_preparation(staged, native_prepared)
                        if launched and not staged.launched_published:
                            _mailbox_store_i32(staged.entry_addr + _OFF_ENTRY_STATE, _TASK_LAUNCHED)
                            staged.launched_published = True
                            continue
                        if not ended and not terminal:
                            continue
                        if terminal:
                            # Failed rollback gives no proof of physical END.
                            code, msg = publish_completed_run(staged)
                            if code != 0 and (ccu_terminal_requested or staged.chip_run.lane_poisoned):
                                shutdown_message = msg
                                stop_progress = True
                                break
                            continue
                        if not staged.ended_published:
                            try:
                                finish_ccu_run(staged)
                            except Exception as error:  # noqa: BLE001
                                _, shutdown_message = publish_completed_run(staged, error)
                                stop_progress = True
                                break
                            # Physical retirement returns execution credit only. The entry,
                            # native carrier, IO and strong observer remain this call's owners.
                            trace_start = time.monotonic_ns() if _host_spans_active() else 0
                            try:
                                _write_entry_admissible_sets(
                                    staged.entry_addr,
                                    cw._admissible_run_resource_sets if reports_admissible_sets else 0,
                                )
                                _mailbox_store_i32(staged.entry_addr + _OFF_ENTRY_STATE, _TASK_ENDED)
                                staged.ended_published = True
                            finally:
                                if trace_start:
                                    _trace_work("chip.publish_execution_end", trace_start, staged)
                    except Exception as e:  # noqa: BLE001
                        shutdown_message = _format_exc(f"chip_process dev={device_id}: chip run progress", e)
                        stop_progress = True
                        break
                if stop_progress:
                    break

                # Every activation above is processed before a blocking observer. The
                # staged loop already polls this shared mailbox continuously, so a
                # parent request needs no new sleeping waiter or wakeup primitive.
                live_execution = any(run.launched_published and not run.ended_published for run in staged_runs.values())
                pending_activation = any(not run.activated for run in staged_runs.values())
                deliver_unrequested = None
                for staged in ordered:
                    # Activation can terminal-publish and remove another member
                    # of this snapshot. Its entry is then the parent's to reuse.
                    if staged_runs.get(staged.index) is not staged:
                        continue
                    requested = staged.observation_requested or bool(
                        _mailbox_load_i32(staged.entry_addr + _OFF_ENTRY_OBSERVATION_REQUESTED)
                    )
                    newly_requested = requested and not staged.observation_requested
                    if newly_requested:
                        if _read_run_entry_identity(staged.entry_buf) != staged.identity:
                            shutdown_message = f"chip_process dev={device_id}: stale observation request identity"
                            stop_progress = True
                            break
                        staged.observation_requested = True
                    if newly_requested or (requested and staged.ended_published):
                        # Acquire new requests and consume any installed
                        # activations before entering a strong observer.
                        if not activate_pending_runs():
                            stop_progress = True
                            break
                        if staged_runs.get(staged.index) is not staged:
                            continue
                    # Only a published physical END can enter the strong observer.
                    if not staged.ended_published:
                        continue
                    if not requested:
                        # Share the fallback decision only within this progress pass.
                        if deliver_unrequested is None:
                            deliver_unrequested = _can_deliver_unrequested(
                                live_execution, pending_activation, entry_addrs
                            )
                        if not deliver_unrequested:
                            continue
                    # Native preparation or launch above can take longer than a
                    # parent publication. Service any frame that arrived since
                    # the scan before entering the stream-wide observer, which
                    # would otherwise prevent this thread from staging it.
                    if any(_mailbox_load_i32(address + _OFF_STATE) in ready_states for address in frame_addrs):
                        break
                    try:
                        if _read_run_entry_identity(staged.entry_buf) != staged.identity:
                            raise RuntimeError("stale observation request identity")
                        code, msg = publish_completed_run(staged)
                        if code != 0 and (ccu_terminal_requested or staged.chip_run.lane_poisoned):
                            shutdown_message = msg
                            stop_progress = True
                            break
                    except Exception as e:  # noqa: BLE001
                        shutdown_message = _format_exc(f"chip_process dev={device_id}: result observation", e)
                        stop_progress = True
                        break
                if stop_progress:
                    break
                liveness_countdown -= 1
                if liveness_countdown <= 0:
                    liveness_countdown = _PARENT_LIVENESS_POLL_INTERVAL
                    if os.getppid() != parent_pid:
                        shutdown_message = f"chip_process dev={device_id}: parent exited"
                        break
        finally:
            if ccu_terminal_requested or any(staged.uses_ccu for staged in staged_runs.values()):
                ccu_terminal_requested = True
                # A local CCU failure can arrive before the parent checks producer completion.
                # Hand back frames while keeping every native owner until the
                # parent confirms that all peers have stopped their missions.
                cw._fence_chip_run_lane()
                for staged in staged_runs.values():
                    fail_run(staged, shutdown_message)
                    terminal_staged_runs.append(staged)
                staged_runs.clear()
                reject_terminal_frames()
                for index, entry_buf in enumerate(entry_bufs):
                    entry_state_addr = entry_addrs[index] + _OFF_ENTRY_STATE
                    if _mailbox_load_u64(entry_addrs[index] + _OFF_ENTRY_GENERATION) % 2 == 0:
                        continue
                    if _mailbox_load_i32(entry_state_addr) not in (_TASK_DONE, _TASK_FAILED):
                        _write_entry_error(entry_buf, 1, shutdown_message)
                        _mailbox_store_i32(entry_state_addr, _TASK_FAILED)
                serve_terminal_host_cleanup()
                reclaim_stopped_ccu_owners()
            try:
                cw._stop_chip_run_lane_admission()  # noqa: SLF001 -- terminal child teardown
                cw._close_chip_run_lane()
            except Exception as e:  # noqa: BLE001
                shutdown_message += "; " + _format_exc("chip run lane close", e)
            for staged in list(staged_runs.values()):
                # Progressing one run can retire another before its entry is visited.
                # Launched runs retain their own outcome after the lane is drained;
                # unlaunched runs may only have been abandoned by close.
                try:
                    if not staged.ccu_started:
                        discard_unlaunched_ccu(staged)
                    if staged.chip_run.launched:
                        if staged.chip_run.done():
                            publish_completed_run(staged)
                            continue
                    elif (
                        import_registry.host_mappings is not None
                        and not staged.ccu_started
                        and not staged.chip_run._owner_recovery_required
                    ):
                        import_registry.host_mappings.release(staged.identity)
                except Exception as e:  # noqa: BLE001
                    fail_run(staged, _format_exc(f"chip_process dev={device_id}: chip run completion", e))
                    continue
                fail_run(staged, shutdown_message)
            if isinstance(import_registry.host_mappings, ChildHostMappings):
                # Keep frame handback ahead of terminal publication when the
                # endpoint remains alive to serve coordinated Host cleanup.
                reject_terminal_frames()
            for index, entry_buf in enumerate(entry_bufs):
                entry_state_addr = entry_addrs[index] + _OFF_ENTRY_STATE
                # Occupancy is the generation's answer, not the state's: an entry the parent has
                # published but this side has not staged yet still reads `_IDLE`, and sweeping by
                # state alone would leave exactly those runs with no terminal and the parent
                # waiting on them for ever. Odd means occupied.
                if _mailbox_load_u64(entry_addrs[index] + _OFF_ENTRY_GENERATION) % 2 == 0:
                    continue
                if _mailbox_load_i32(entry_state_addr) not in (_TASK_DONE, _TASK_FAILED):
                    _write_entry_error(entry_buf, 1, shutdown_message)
                    _mailbox_store_i32(entry_state_addr, _TASK_FAILED)
            serve_terminal_host_cleanup()
            for entry_buf in entry_bufs:
                entry_buf.release()
            for frame_buf in frame_bufs:
                frame_buf.release()
            for mapping in template_mappings.values():
                mapping.close()

    try:
        run_staged_frame_loop()
    finally:
        _teardown_chip_process_resources(import_registry, cw, global_domain_store, provider_region_store)


def _chip_process_loop(  # noqa: PLR0913 -- chip-child entry receives binaries, identities, log config and runtime capacities explicitly
    buf: memoryview,
    bins,
    device_id: int,
    owner_instance_id: bytes,
    aicpu_owner_instance_id: bytes,
    aicore_owner_instance_id: bytes,
    log_level: int = 25,
    platform: str = "",
    runtime: str = "",
    runtime_env=None,
    chip_rank: int | None = None,
    chip_count: int = 0,
    collect_across_runs: bool = False,
    disable_pgo: bool = False,
    automatic_admission: bool = False,
    fork_inherited: bool = True,
    expected_parent_pid: int | None = None,
    shared_heap_files: tuple[tuple[bytes, int, tuple[int, ...]], ...] = (),
    device_group: tuple[str, Sequence[int]] | None = None,
) -> None:
    """Run in the chip child and load host_runtime.so in its own address space.

    `log_level` is the parent's snapshot of the simpler logger (computed via
    `_log.get_current_config()`); the child cannot read the parent's logger
    after fork, so the value is passed explicitly.

    The main loop is delegated to ``_run_chip_main_loop`` — see its docstring
    for the TASK_READY / CONTROL_REQUEST / SHUTDOWN state machine.

    This child's four workspace regions have an owner because the onboard
    program init entry installs one; nothing has to be carried across the fork
    for that. A simulated backend manages no device workspace and is unchanged.
    """
    import traceback as _tb  # noqa: PLC0415

    reports_admissible_sets = False
    try:
        cw = _ChipWorker() if device_group is None else _ChipWorker._for_device_group(*device_group)
        reports_admissible_sets = _initialize_chip_runtime(
            cw,
            device_id,
            bins,
            log_level=log_level,
            runtime_env=runtime_env,
            collect_across_runs=collect_across_runs,
            automatic_admission=automatic_admission,
            disable_pgo=disable_pgo,
        )
    except Exception as e:
        _tb.print_exc()
        # Publish the cause into the mailbox and flag INIT_FAILED so the
        # parent's readiness barrier returns a bounded error instead of
        # spinning forever on a child that will never reach INIT_READY.
        _write_error(buf, 1, _format_exc(f"chip_process dev={device_id} init", e))
        _mailbox_store_i32(_buffer_field_addr(buf, _OFF_STATE), _INIT_FAILED)
        return

    try:
        granted_sets = int(cw._run_slot_grant)
        if granted_sets < 1 or _chip_mailbox_layout(granted_sets, platform)[0] > len(buf):
            raise ValueError(f"invalid chip run-slot grant {granted_sets} for a {len(buf)}-byte mailbox")
    except Exception as e:
        _tb.print_exc()
        _write_error(buf, 1, _format_exc(f"chip_process dev={device_id} prepare", e))
        _mailbox_store_i32(_buffer_field_addr(buf, _OFF_STATE), _INIT_FAILED)
        # This branch already owns a real device teardown, and the child exits
        # normally from it, so its observation is publishable — the same
        # finalize-then-publish shape the main loop's exit uses.
        _finalize_chip_worker_and_publish(buf, cw)
        return

    mailbox_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    state_addr = mailbox_addr + _OFF_STATE
    environment = RegionEnvironmentKind.SIM if str(platform).endswith("sim") else RegionEnvironmentKind.ONBOARD
    try:
        _ = aicore_owner_instance_id
        allocator = LocalEndpointBufferIdentityAllocator(aicpu_owner_instance_id)
        provider_region_store = ProviderRegionStore(
            RegionAllocationContext(
                environment_kind=environment,
                target=DeviceAllocationTarget(int(device_id)),
            ),
            identity_allocator=allocator,
        )
    except Exception as e:
        _tb.print_exc()
        _write_error(buf, 1, _format_exc(f"chip_process dev={device_id} provider store", e))
        _mailbox_store_i32(_buffer_field_addr(buf, _OFF_STATE), _INIT_FAILED)
        try:
            cw.finalize()
        finally:
            _flush_host_log_or_warn("chip_process finalize")
        return
    if expected_parent_pid is not None and os.getppid() != expected_parent_pid:
        _write_error(buf, 1, f"chip_process dev={device_id}: parent exited during init")
        _mailbox_store_i32(state_addr, _INIT_FAILED)
        _finalize_chip_worker_and_publish(buf, cw)
        return
    # Signal init success. The parent's readiness barrier waits for every chip
    # child to reach _INIT_READY before dispatching the first task, so the
    # per-rank host-side stream sync budget only covers actual op execution
    # rather than absorbing peer-rank init skew.
    capabilities = _CHIP_FIXED_MEMORY_WINDOWS if getattr(cw, "has_fixed_memory_windows", False) is True else 0
    _CHIP_STARTUP_FMT.pack_into(buf, _OFF_PIPELINE_LEASE, granted_sets, capabilities)
    _mailbox_store_i32(state_addr, _INIT_READY)
    sys.stderr.write(f"[chip_process pid={os.getpid()} dev={device_id}] ready\n")
    sys.stderr.flush()

    try:
        _run_chip_main_loop(
            cw,
            buf,
            mailbox_addr,
            state_addr,
            device_id,
            {},
            {},
            {},
            owner_instance_id,
            chip_platform=platform,
            chip_runtime=runtime,
            granted_sets=granted_sets,
            chip_rank=chip_rank,
            chip_count=chip_count,
            provider_region_store=provider_region_store,
            reports_admissible_sets=reports_admissible_sets,
            fork_inherited=fork_inherited,
            expected_parent_pid=expected_parent_pid,
            shared_heap_files=shared_heap_files,
        )
    finally:
        # After the teardown, whether or not it raised: the C++ side captured
        # its observation before throwing, and the parent's shared mailbox
        # outlives this process.
        _finalize_chip_worker_and_publish(buf, cw)


def _level_capture_prefix(prefix: str, worker: Worker) -> str:
    """The diagnostics prefix one level hands to the level below it.

    A Worker its parent attached owns a namespace under that parent's, named by
    the role it plays and the id the parent gave it. Without one, two Workers at
    the same level write over each other: each numbers its own chips from zero,
    so both claim `rank0/d0`, and on two machines neither even sees the
    collision. A Worker with no parent is the top of its own tree and keeps the
    prefix it was handed, which leaves a single-tree layout as it was.
    """
    if not prefix or worker._topology_worker_id is None:
        return prefix
    return os.path.join(prefix, f"{_span_prefix(worker.level)}{worker._topology_worker_id}")


def _read_config_from_mailbox(
    buf: memoryview,
    *,
    chip_rank: int | None = None,
    capture_index: int | None = None,
    level_worker: Worker | None = None,
    external_capture: bool = False,
) -> CallConfig:
    """Reconstruct a CallConfig from the unified mailbox layout."""
    (
        swl,
        core_swl,
        dt,
        pmu,
        dep_gen,
        scope_stats,
        core_swimlane_ring_size_mib,
        calendar_pgo_mode,
        prefix_bytes,
    ) = _CFG_FMT.unpack_from(buf, _OFF_CONFIG)
    cfg = CallConfig()
    cfg.enable_chip_swimlane = swl
    cfg.enable_core_swimlane = bool(core_swl)
    cfg.enable_dump_args = int(dt)
    cfg.enable_pmu = pmu
    cfg.enable_dep_gen = bool(dep_gen)
    cfg.enable_scope_stats = bool(scope_stats)
    cfg.core_swimlane_ring_size_mib = core_swimlane_ring_size_mib
    cfg.calendar_pgo_mode = calendar_pgo_mode
    # NUL-terminated C string in a 1024-byte field.
    cfg.output_prefix = prefix_bytes.split(b"\x00", 1)[0].decode("utf-8")
    # Applied before the log directory is bound, so this Worker's own records
    # land in the namespace it owns rather than in its parent's.
    if level_worker is not None:
        cfg.output_prefix = _level_capture_prefix(cfg.output_prefix, level_worker)
    if (
        cfg.output_prefix
        and chip_rank is not None
        and capture_index is not None
        and (_config_diagnostics_any(cfg) or external_capture)
    ):
        # Every diagnostic below output_prefix uses a fixed filename, so N
        # ChipWorker children sharing one prefix overwrite each other's
        # artifacts. rankN/dN is the storage convention that separates them, and
        # it is read only by the offline tools: no runtime or platform code
        # parses this path, or knows that a Rank is what produced it.
        cfg.output_prefix = os.path.join(cfg.output_prefix, f"rank{chip_rank}", f"d{capture_index}")
    return cfg


def _run_local_global_domain_control(  # noqa: PLR0912 -- one ordered dispatcher for the Global CommDomain protocol
    inner_worker: Worker,
    runtime: _GlobalNodeRuntime,
    comm_inits: dict[str, GlobalCommInitCommand],
    control_name: int,
    request: bytes,
) -> bytes:
    """Execute one Global CommDomain command inside a local L3 scheduler."""
    from .remote_l3_protocol import ControlName  # noqa: PLC0415

    control = ControlName(control_name)
    if control is ControlName.COMM_INIT:
        command = decode_comm_init(request)
        if command.cluster_id != runtime.cluster_id:
            raise ValueError("COMM_INIT cluster_id does not match the local L3 topology")
        if command.profile != runtime.comm_profile:
            raise ValueError("COMM_INIT profile does not match the local L3 topology")
        if command.node_rank != runtime.node_rank or command.node_count != runtime.node_count:
            raise ValueError("COMM_INIT node identity does not match the local L3 topology")
        local_members = tuple(member for member in command.members if member.node_worker_id == runtime.worker_id)
        if not local_members:
            raise ValueError("COMM_INIT topology has no local members")
        for member in local_members:
            if member.local_worker_id < 0 or member.local_worker_id >= len(runtime.global_device_ranks):
                raise ValueError("COMM_INIT local worker id exceeds the local L3 device list")
            if member.global_device_rank != runtime.global_device_ranks[member.local_worker_id]:
                raise ValueError("COMM_INIT global device rank does not match the local L3 topology")
        prior = comm_inits.get(command.topology_hash)
        if prior is not None and prior != command:
            raise ValueError("COMM_INIT topology hash conflicts with an earlier command")
        capability = resolve_global_comm_capability(
            platform=runtime.platform,
            profile=runtime.comm_profile,
            local_device_count=len(runtime.global_device_ranks),
        )
        comm_inits[command.topology_hash] = command
        return encode_comm_init_result(capability)

    if control is ControlName.ALLOC_DOMAIN:
        command = decode_domain_command(request)
        if not any(init.profile == command.profile and init.members == command.members for init in comm_inits.values()):
            raise RuntimeError("ALLOC_DOMAIN requires a matching COMM_INIT topology")
        if command.phase is GlobalDomainPhase.PREPARE_EXPORT:
            if command.descriptors:
                raise ValueError("PREPARE_EXPORT must not carry descriptors")
            return encode_descriptor_table(inner_worker._prepare_global_domain_node(command, runtime.worker_id))
        if command.phase is GlobalDomainPhase.IMPORT:
            inner_worker._import_global_domain_node(command, runtime.worker_id)
            return b""
        if command.phase is GlobalDomainPhase.COMMIT:
            backings = inner_worker._commit_global_domain_node(command)
            return encode_domain_buffer_refs(
                [(buffer_reference(backing).to_descriptor(), 0, 0) for backing in backings]
            )
        if command.phase is GlobalDomainPhase.ABORT:
            inner_worker._release_global_domain_node(
                GlobalDomainReleaseCommand(command.domain_id, command.generation),
                unmap_only=True,
            )
            return b""
        raise ValueError("ALLOC_DOMAIN phase is not supported")

    if control is ControlName.RELEASE_DOMAIN:
        inner_worker._release_global_domain_node(decode_release_command(request))
        return b""
    if control is ControlName.UNMAP_DOMAIN:
        inner_worker._release_global_domain_node(decode_release_command(request), unmap_only=True)
        return b""
    if control is ControlName.COPY_TO_DOMAIN:
        inner_worker._copy_global_domain_node(
            decode_copy_command(request, include_data=True),
            copy_to_device=True,
        )
        return b""
    if control is ControlName.COPY_FROM_DOMAIN:
        result = inner_worker._copy_global_domain_node(
            decode_copy_command(request, include_data=False),
            copy_to_device=False,
        )
        return encode_copy_result(result)
    raise ValueError(f"unsupported local Global CommDomain control {int(control)}")


def _with_mailbox_inputs(graph, inputs: dict[CanonicalIdentity, Buffer]):
    """Only this invocation may resolve the borrowed descriptors received in its frame."""

    def invoke(orch, args, config):
        frame = _callback_frame_for(orch._worker)
        assert frame is not None
        frame.mailbox_inputs = inputs
        return graph(orch, args, config)

    return invoke


def _child_worker_loop(
    buf: memoryview,
    registry: dict[int, Any],
    identity_table: dict[bytes, int],
    identity_refs: dict[bytes, int],
    subtree_handles: dict[bytes, CallableHandle],
    inner_worker: Worker,
    global_node: _GlobalNodeRuntime | None = None,
    control_path: str | None = None,
    granted_sets: int = 1,
) -> None:
    """Runs in forked child process. Any-level Worker as child of its parent.

    Polls the unified mailbox for (callable digest, config, args_blob). Looks
    up the orchestration function in the child registry. Multi-slot L3 children
    build graphs in dispatch order and deliver each child Run independently.
    Also services CONTROL_REQUEST
    so the L4 parent's dynamic register/unregister broadcasts cascade
    into the inner Worker (see docs section 7).
    """
    state_addr = _buffer_field_addr(buf, _OFF_STATE)
    global_comm_inits: dict[str, GlobalCommInitCommand] = {}

    parent_cancel = MailboxCancellation(_mailbox_load_i32)
    # A nested orchestration can change both target and config. Relay evidence
    # from its own children before publishing its result, at every tree level.
    core_swimlane_children = list(inner_worker._next_level_shms)
    if (
        inner_worker._config.get("platform") == "a5"
        and inner_worker._config.get("runtime") in _A5_CORE_SWIMLANE_RUNTIMES
    ):
        core_swimlane_children.extend(inner_worker._chip_shms)

    def relay_swimlane() -> None:
        if core_swimlane_children and any(_child_used_a5_core_swimlane(shm) for shm in core_swimlane_children):
            _mailbox_store_i32(state_addr + _OFF_A5_CORE_SWIMLANE_USED, 1)
            core_swimlane_children.clear()

    def handle_task(task_buf, _entry_buf) -> tuple[int, str] | _NestedMailboxRun:
        digest = _read_task_digest(task_buf)
        cid = identity_table.get(digest)
        orch_fn = registry.get(int(cid)) if cid is not None else None
        if orch_fn is None:
            return 1, f"child_worker: callable hash {_format_digest(digest)} not registered"
        try:
            # Orchestrator (not a compute leaf): re-export each received backing to a local
            # handle H' (per-backing, no map) so the inner orch sees only its own handles;
            # pure forwarding to L2 carries no map cost.
            args, refs, borrowed = _reexport_args_from_mailbox(task_buf, inner_worker)
            if borrowed:
                orch_fn = _with_mailbox_inputs(orch_fn, borrowed)
            cfg = _read_config_from_mailbox(task_buf, level_worker=inner_worker)
            cancel_addr = _buffer_field_addr(_entry_buf, _OFF_ENTRY_PEER_CANCEL_REQUESTED)
            if granted_sets > 1:

                def submit(owners: contextlib.ExitStack) -> RunHandle:
                    cancel = owners.enter_context(parent_cancel.watch(cancel_addr))
                    owners.enter_context(borrow_arguments(inner_worker, args, refs, subtree_handles))
                    with cancel.activate(inner_worker):
                        return inner_worker._submit_dispatched(orch_fn, args, cfg)

                staged = _mailbox_load_i32(_buffer_field_addr(task_buf, _OFF_STATE)) == _PREPARE_READY
                return _NestedMailboxRun(inner_worker, _entry_buf, submit, relay_swimlane, staged)
            with (
                parent_cancel.task(cancel_addr, inner_worker),
                borrow_arguments(inner_worker, args, refs, subtree_handles),
            ):
                inner_worker._run_dispatched(orch_fn, args, cfg)
        except Exception as e:  # noqa: BLE001
            return 1, _format_exc(f"child_worker level={inner_worker.level}", e)
        finally:
            if granted_sets == 1:
                relay_swimlane()
        return 0, ""

    def handle_control(sub_cmd: int) -> tuple[int, str]:  # noqa: PLR0912
        try:
            if sub_cmd == REGISTER_SUBTREE:
                received_at = _monotonic()
                token = _read_control_digest(buf)
                with _ctrl_payload(buf, what="subtree registration") as raw:
                    payload = bytes(raw)
                if token in subtree_handles or hashlib.sha256(payload).digest() != token:
                    raise ValueError("invalid subtree registration token")
                subtree_handles[token] = inner_worker._install_subtree(token, payload, received_at=received_at)
            elif sub_cmd == UNREGISTER_SUBTREE:
                token = _read_control_digest(buf)
                inner_worker._unregister_subtree(token, subtree_handles.pop(token, None))
            elif sub_cmd == _CTRL_IMPORT_RELEASE:
                if warning := inner_worker._release_import_recursive(_unpack_identity_wire(_read_control_digest(buf))):
                    print(warning, file=sys.stderr, flush=True)
            elif sub_cmd in (_CTRL_PY_REGISTER, _CTRL_PY_IMPORT_REGISTER, _CTRL_PY_UNREGISTER):
                _handle_py_callable_control(
                    buf,
                    registry,
                    identity_table,
                    identity_refs,
                    sub_cmd,
                    context=f"child_worker level={inner_worker.level}",
                    orchestration=True,
                )
            elif sub_cmd == _CTRL_GLOBAL_DOMAIN_NODE:
                if global_node is None:
                    raise RuntimeError("Global CommDomain control requires a local L3 child")
                with _ctrl_payload(buf, what="Global CommDomain") as payload:
                    if len(payload) < _LOCAL_GLOBAL_CONTROL_HEADER.size:
                        raise RuntimeError("local Global CommDomain control payload is truncated")
                    control_name, request_size, response_size = _LOCAL_GLOBAL_CONTROL_HEADER.unpack_from(payload, 0)
                    capacity = len(payload) - _LOCAL_GLOBAL_CONTROL_HEADER.size
                    if request_size > capacity:
                        raise RuntimeError("local Global CommDomain request exceeds staged payload")
                    if response_size != 0:
                        raise RuntimeError("local Global CommDomain request contains a response")
                    start = _LOCAL_GLOBAL_CONTROL_HEADER.size
                    request = bytes(payload[start : start + request_size])
                    response = _run_local_global_domain_control(
                        inner_worker,
                        global_node,
                        global_comm_inits,
                        int(control_name),
                        request,
                    )
                    if len(response) > capacity:
                        raise RuntimeError("local Global CommDomain response exceeds staged payload")
                    payload[start : start + len(response)] = response
                    _LOCAL_GLOBAL_CONTROL_HEADER.pack_into(
                        payload,
                        0,
                        int(control_name),
                        int(request_size),
                        len(response),
                    )
            elif sub_cmd == _CTRL_DELEGATED_REGION:
                if not control_path:
                    raise RuntimeError("delegated region hop requires the parent-registry control path")
                _handle_ctrl_delegated_region_hop(buf, inner_worker, control_path)
            else:
                raise RuntimeError(f"unknown control sub-command {sub_cmd}")
        except Exception as e:  # noqa: BLE001
            if sub_cmd == _CTRL_IMPORT_RELEASE and isinstance(e, BufferError):
                return 1, "Release outstanding Host views and retry release_buffer with the same Buffer"
            if sub_cmd in (REGISTER_SUBTREE, UNREGISTER_SUBTREE, _CTRL_IMPORT_RELEASE) and isinstance(e, RuntimeError):
                # Every hop already adds its logical child ID. Keep the leaf
                # diagnostic within the fixed-size mailbox error field.
                return 1, str(e)
            op = _CTRL_OP_NAMES.get(sub_cmd, f"ctrl={sub_cmd}")
            return 1, _format_exc(f"child_worker level={inner_worker.level} {op}", e)
        return 0, ""

    try:
        _run_mailbox_loop(
            buf,
            state_addr,
            handle_task=handle_task,
            handle_control=handle_control,
            on_shutdown=inner_worker.close,
        )
    finally:
        parent_cancel.close()


def _journal_child_survivors(  # noqa: PLR0913 -- one (shms, pids) pair per child kind, plus the report sink
    journal, sub_shms, sub_pids, chip_shms, chip_pids, next_shms, next_pids, reaped, reports=None
):
    """Register unreaped child processes and their paired shms in the cleanup
    journal so a subsequent close() can retry.

    A chip child journaled here is one that outlived the close deadline, so the
    first reap pass could not read its teardown record. The retry owns that
    read: it happens inside the same closure, after the reap succeeds and
    before the shm is closed, which is the last moment the record exists.
    Without it a child that publishes late would vanish from
    ``teardown_reports()``, which would say "never reaped" about a child that
    was.
    """
    for shms, pids, kind in (
        (sub_shms, sub_pids, "sub"),
        (chip_shms, chip_pids, "chip"),
        (next_shms, next_pids, "next"),
    ):
        # Only chip children run a device teardown, so only they carry a record.
        kind_reports = reports if kind == "chip" else None
        for i in range(min(len(shms), len(pids))):
            pid = pids[i]
            if pid in reaped:
                continue
            shm = shms[i]

            def _make_cleanup(_shm=shm, _pid=pid, _kind=kind, _reports=kind_reports):
                def _cleanup_child():
                    try:
                        wpid, _status = os.waitpid(_pid, os.WNOHANG)
                    except ChildProcessError:
                        wpid = _pid
                    except OSError:
                        wpid = 0
                    if wpid == 0:
                        raise RuntimeError(f"child {_kind} pid {_pid} still alive; shm not freed")
                    # Reaped, so nothing can still be writing the record, and
                    # the shm is about to go. Read once: a journal retry after
                    # a close failure must not replace what the first read
                    # already established.
                    if _reports is not None and _pid not in _reports:
                        _reports[_pid] = _read_teardown_report(_shm, _pid)
                    cleanup_error = None
                    try:
                        _shm.close()
                    except BaseException as exc:  # noqa: BLE001
                        cleanup_error = exc
                    try:
                        _shm.unlink()
                    except FileNotFoundError:
                        pass
                    except BaseException as exc:  # noqa: BLE001
                        cleanup_error = cleanup_error or exc
                    if cleanup_error is not None:
                        raise cleanup_error

                return _cleanup_child

            journal.add("child", f"{kind} pid {pid} (shm unreclaimed)", _make_cleanup())

        for orphan_index, shm in enumerate(shms[len(pids) :], start=len(pids)):

            def _cleanup_orphan_shm(_shm=shm):
                try:
                    _shm.close()
                finally:
                    with contextlib.suppress(FileNotFoundError):
                        _shm.unlink()

            journal.add("shm", f"{kind} mailbox {orphan_index} without live child", _cleanup_orphan_shm)


class _Lifecycle(enum.Enum):
    """The single authoritative *public-admission* lifecycle of a Worker (5
    states), guarded by ``_hierarchical_start_cv``.

    ``NEW → INITIALIZING → READY | FAILED → CLOSED``. Every level uses this
    machine: an L2 worker inits synchronously (no child barrier) but still claims
    INITIALIZING so two concurrent ``init()`` calls serialize on the same epoch.
    close() while INITIALIZING cooperatively cancels the in-progress init and
    ultimately reaches CLOSED.

    CLOSED permanently fences new work. Selected continuations and local
    Host import cleanup remain possible until teardown. Each private
    ``_CloseAttempt`` tears down children based on the resources still present
    (``_worker``/mailboxes).
    """

    NEW = enum.auto()
    INITIALIZING = enum.auto()
    READY = enum.auto()
    FAILED = enum.auto()
    CLOSED = enum.auto()


@dataclass(frozen=True)
class _CloseOutcome:
    """One immutable result published by a close attempt."""

    error: BaseException | None
    incomplete: bool
    cleanup_complete: bool = False


_NATIVE_WORKER_CLOSE = ("native", "hierarchical Worker")


class CleanupJournal:
    """Post-success resource cleanup journal shared by _teardown_ready_tree
    and _abort_hierarchical. Entries removed only after native free succeeds."""

    def __init__(self):
        self._entries = []
        self._errors = []

    def add(self, kind, identity, cleanup_fn):
        self._entries.append((kind, identity, cleanup_fn))

    def __contains__(self, key: tuple[str, str]) -> bool:
        return any((entry_kind, entry_identity) == key for entry_kind, entry_identity, _fn in self._entries)

    def add_once(self, kind, identity, cleanup_fn):
        if (kind, identity) not in self:
            self.add(kind, identity, cleanup_fn)

    def discard(self, kind: str, identity: str) -> None:
        key = (kind, identity)
        self._entries = [entry for entry in self._entries if (entry[0], entry[1]) != key]

    def extend(self, entries):
        self._entries.extend(entries)

    @property
    def empty(self):
        return len(self._entries) == 0

    def __len__(self):
        return len(self._entries)

    @property
    def errors(self):
        return list(self._errors)

    def drive(self, only: set[tuple[str, str]] | None = None) -> BaseException | None:
        errors = []
        terminal_errors = []
        deferred_interrupts = []
        deferred_errors = []
        succeeded = []
        for entry in list(self._entries):
            kind, identity, cleanup_fn = entry
            if only is not None and (kind, identity) not in only:
                continue
            try:
                cleanup_fn()
            except CommTeardownDeferred as exc:
                errors.append(exc)
                deferred_errors.append(exc)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                if _is_deferred_join_interrupt(exc):
                    deferred_interrupts.append(exc)
                else:
                    terminal_errors.append(exc)
            else:
                succeeded.append(entry)
        if succeeded:
            self._entries = [entry for entry in self._entries if not any(entry is done for done in succeeded)]
        if errors:
            self._errors.extend(errors)
        if terminal_errors:
            return terminal_errors[0]
        if deferred_interrupts:
            return deferred_interrupts[0]
        if deferred_errors:
            return deferred_errors[0]
        return None

    def has_kind(self, kind: str) -> bool:
        return any(entry_kind == kind for entry_kind, _identity, _cleanup in self._entries)

    def drive_kinds(self, kinds: set[str]) -> BaseException | None:
        """Drive every retained entry whose resource kind is in ``kinds``."""
        return self.drive({(kind, identity) for kind, identity, _cleanup in self._entries if kind in kinds})


class _HostRelease:
    """One sender. Waiters may acquire wake, but must never make active look busy again."""

    def __init__(self) -> None:
        self.tid = threading.get_ident()
        self.active = threading.Lock()
        self.wake = threading.Lock()

    def wait(self, timeout: float) -> bool:
        # A waiter interrupted after acquire can only delay the next recheck.
        if not self.wake.acquire(timeout=timeout):
            return False
        self.wake.release()
        return True


class _CloseAttempt:
    """Private completion record for one close() teardown attempt.

    close() publishes CLOSED atomically and installs a fresh attempt; concurrent
    close()s pin to the attempt they observed (via ``_close_completion``) and
    wait on its ``done``, so every joiner of the same attempt sees the same
    outcome. ``incomplete`` retains the public error/debt status; the
    outcome's independent ``cleanup_complete`` requires positive reclamation
    proof and can be true while the original semantic error is still reported.

    CLOSED is terminal for public admission, but teardown debt is retryable. A
    later close() re-drives entries left in ``CleanupJournal``; a drain timeout
    likewise leaves the native tree intact for a later attempt.
    """

    __slots__ = ("_outcome", "draining_chip_runs", "framework_run_error", "transferred_run_error")

    def __init__(self) -> None:
        self._outcome: _CloseOutcome | None = None
        # Error-delivery fact retained across retries once close takes these
        # runs. Their completion still requires each actual fence.
        self.draining_chip_runs = False
        self.framework_run_error: BaseException | None = None
        # A transferred ticket's cleanup proof is independent of the first error.
        self.transferred_run_error = False

    @property
    def done(self) -> bool:
        return self._outcome is not None

    @property
    def error(self) -> BaseException | None:
        outcome = self._outcome
        return None if outcome is None else outcome.error

    @property
    def incomplete(self) -> bool:
        outcome = self._outcome
        return False if outcome is None else outcome.incomplete

    def publish(
        self,
        error: BaseException | None,
        incomplete: bool,
        *,
        cleanup_complete: bool = False,
        fallback_error: BaseException | None = None,
    ) -> _CloseOutcome:
        """Install the attempt's only outcome despite pre-commit interruptions."""
        effective_error = error
        effective_incomplete = incomplete
        effective_cleanup_complete = cleanup_complete
        try:
            while True:
                try:
                    committed = self._outcome
                    if committed is not None:
                        return committed
                    candidate = _CloseOutcome(
                        effective_error if effective_error is not None else fallback_error,
                        effective_incomplete,
                        effective_cleanup_complete,
                    )
                    self._outcome = candidate
                    return candidate
                except BaseException as exc:  # noqa: BLE001, PERF203
                    # An interruption after STORE_ATTR observes the immutable
                    # committed result and remains local to this publisher. An
                    # interruption before STORE_ATTR becomes the shared result.
                    if self._outcome is not None:
                        raise
                    if effective_error is None:
                        effective_error = exc
                    effective_incomplete = True
                    effective_cleanup_complete = False
        except BaseException as exc:  # noqa: BLE001
            if self._outcome is not None:
                raise
            if effective_error is None:
                effective_error = exc
            return self.publish(effective_error, True, fallback_error=fallback_error)


class _StartupCancelled(BaseException):
    """Raised inside a forked child when the parent cooperatively cancels its
    startup (SIGTERM). Unwinds the child's own ``setup`` — recursively rolling
    back any grandchildren it already forked — before it exits.

    Derives from ``BaseException`` because it is delivered from a signal
    handler and must not be absorbed by the child's own ``except Exception``
    handlers. Root-thread cancellation uses ``InitCancelled`` instead."""


class _HeldFifoFull(Exception):
    """Admission needs outer completion of the FIFO head's predecessor."""


class _WorkerClosedError(RuntimeError):
    """An operation lease was refused because close() fenced admission."""


class _DomainAdmissionStopped(RuntimeError):
    """The allocation was refused before any rank received a request."""


class _DomainReleaseMarkerCleanupError(RuntimeError):
    """Every rank confirmed physical window reclamation, but marker cleanup failed."""


class _DeferredReleaseInterrupted(BaseException):
    """Confirmed collective deferral whose joiner received a KeyboardInterrupt."""

    def __init__(self, interrupt: KeyboardInterrupt, deferred: CommTeardownDeferred) -> None:
        super().__init__(str(interrupt))
        self.interrupt = interrupt
        self.deferred = deferred


def _is_deferred_join_interrupt(exc: BaseException) -> bool:
    """Return whether ``exc`` is an interrupted join with a confirmed deferral."""
    return isinstance(exc, KeyboardInterrupt) and isinstance(exc.__cause__, CommTeardownDeferred)


class InitCancelled(RuntimeError):
    """Raised from ``Worker.init()`` when a concurrent ``close()`` cancelled the
    startup epoch before it committed READY.

    An ordinary ``RuntimeError`` — the init-owner thread is a normal caller, so
    the cancellation must be catchable by ``except Exception``. Distinct from
    ``_StartupCancelled``, which is signal-delivered inside a forked child."""


class RunReclamationUnconfirmed(RuntimeError):
    """Completion callback outcome when run resources still belong to Worker.close()."""

    def __init__(self, cause: BaseException | None):
        super().__init__("Run resources must be retained until Worker.close() confirms teardown")
        self.__cause__ = cause


_L2LaunchHook = Callable[[set[CanonicalIdentity], dict[CanonicalIdentity, list[tuple[int, int]]]], None]


class _MpiHostWindow(NamedTuple):
    """Local grant and original storage coordinates for a peer mapping."""

    descriptor: BufferDescriptor
    origin: tuple[CanonicalIdentity, int, int, int]
    attachment: SharedMemoryAttachment


class _RemoteBufferBinding(NamedTuple):
    """Immutable transport identity, retained through deferred release."""

    session_id: int
    worker_slot: int
    worker_id: int
    owner_worker_id: int
    import_id: int
    access_flags: int
    ub_ldst_va: int
    desc: _RemoteTensorDesc


@dataclass(eq=False)
class _RemoteSlotRefClaim:
    """One replayable remote-buffer reference owned by a run cleanup journal."""

    handle: RemoteBufferHandle
    token: object = field(default_factory=object)


@dataclass
class _RunResources:
    """Python resources whose lifetime ends at one native run fence."""

    local_memory: _RunLocalMemory | None = None
    remote_slot_refs: list[_RemoteSlotRefClaim | RemoteBufferHandle] = field(default_factory=list)
    live_domains: dict[str, CommDomainHandle] = field(default_factory=dict)
    parent_dispatch: bool = False
    ccu_domains: dict[int, CommDomainHandle] = field(default_factory=dict)
    ccu_bindings: dict[tuple[int, bytes], bytes] = field(default_factory=dict)
    pending_release_domains: list[CommDomainHandle] = field(default_factory=list)
    retained_domain_uses: dict[_DomainAllocationKey, CommDomainHandle] = field(default_factory=dict)
    sweep_attempted_domain_ids: set[int] = field(default_factory=set)
    domains_fenced: bool = False
    declared_comm_domains: dict[int, CommDomainHandle] | None = None
    live_global_domains: dict[str, GlobalCommDomainHandle] = field(default_factory=dict)
    pending_release_global_domains: list[GlobalCommDomainHandle] = field(default_factory=list)
    worker_chip_orch_comm_host_buffers: dict[int, int] = field(default_factory=dict)
    # Every Buffer identity a NEXT_LEVEL dispatch (submit_next_level / _group) sent as a Tensor
    # arg during this run. release_buffer() checks this set across every not-yet-settled run before
    # releasing, so a Buffer never goes away while a dispatched task still names it.
    touched_identities: _RunBufferUses = field(default_factory=_RunBufferUses)
    callable_handle_ids: set[int] = field(default_factory=set)
    # MPI staging and resizable Host exports stay pinned until fence or tree teardown.
    mpi_host_views: dict[CanonicalIdentity, memoryview] = field(default_factory=dict)
    retained_host_run_id: int | None = None
    # True once the owning run's fence has claimed the domains above. A release
    # that arrives after this has no fence left to run behind and frees inline.
    # Read and written only under `domain_lock`.
    retired: bool = False
    # Serializes one domain's release transition against the fence that retires
    # this run. Without it a release can read `retired` as False, be preempted,
    # and append to a queue the fence has already drained for the last time —
    # unreachable from the fence and from close(), which the release itself
    # made blind by dropping the handle from `_live_domains`.
    domain_lock: threading.Lock = field(default_factory=threading.Lock)
    # Sticky: this run's cleanup itself touches the device, so a successor may
    # not be admitted until that cleanup has finished.
    #
    # Ordering task dispatch cannot order cleanup, which runs
    # after the native fence and reaches a child through mailbox control rather
    # than a TaskSlot: N+1 allocating a domain while N is still releasing one
    # can leave two collectives each holding a different chip's mailbox and
    # waiting for the other. Runs that only dispatch tasks keep the full
    # admission depth; a run that acquires any of these degrades itself to
    # depth one. Set, never cleared.
    requires_ordered_cleanup: bool = False

    def release_mpi_host_backings(self) -> None:
        for view in self.mpi_host_views.values():
            view.release()
        self.mpi_host_views.clear()


@dataclass
class _PendingRemoteImportReleaseState:
    """Durable local phases after a deferred import-release RPC starts."""

    owner_ref: RemoteBufferHandle | None
    owner_ref_token: object | None = None
    rpc_complete: bool = False
    owner_release_complete: bool = False
    error: BaseException | None = None


@dataclass
class _RunFinalizationCursor:
    """Own the boundary between each one-shot run cleanup operation."""

    steps: tuple[tuple[str, Any], ...]
    next_step: int = 0
    cleanup_error: BaseException | None = None
    deferred_error: CommTeardownDeferred | None = None
    deferred_interrupt: KeyboardInterrupt | None = None
    boundary_error: BaseException | None = None
    incomplete: bool = False

    @property
    def exhausted(self) -> bool:
        return self.next_step == len(self.steps)

    def _remember_cleanup_error(self, exc: BaseException) -> None:
        if isinstance(exc, CommTeardownDeferred):
            if self.deferred_error is None:
                self.deferred_error = exc
            return
        if self.cleanup_error is None:
            self.cleanup_error = exc

    def remember_boundary_error(self, exc: BaseException) -> None:
        if self.boundary_error is None:
            self.boundary_error = exc

    def _advance(self, after_step) -> None:
        index = self.next_step
        name, operation = self.steps[index]
        try:
            operation()
        except _DeferredReleaseInterrupted as exc:
            self._remember_cleanup_error(exc.deferred)
            if self.deferred_interrupt is None:
                exc.interrupt.__cause__ = exc.deferred
                self.deferred_interrupt = exc.interrupt
        except Exception as exc:  # noqa: BLE001
            self._remember_cleanup_error(exc)
        self.next_step = index + 1
        if after_step is not None:
            after_step(name)

    def drain(self, after_step) -> None:
        while not self.exhausted:
            starting_step = self.next_step
            try:
                self._advance(after_step)
            except BaseException as exc:  # noqa: BLE001
                self.remember_boundary_error(exc)
                if self.next_step == starting_step:
                    # An uncommitted operation has ambiguous ownership and is
                    # not replayable: its native side effect may have landed.
                    self.incomplete = True
                    return


class _AbandonedRunKeepaliveCursor:
    """Drain retained references only after the native tree is gone."""

    def __init__(self, handles: list[RunHandle]) -> None:
        self._handles = handles
        self.first_error: BaseException | None = None

    def drain(self, pending_error: BaseException | None = None) -> None:
        if pending_error is not None and self.first_error is None:
            self.first_error = pending_error
        # These references become safe to drop only after native teardown and
        # no later close attempt re-enters this terminal phase. Retry on a
        # constant stack so repeated interruptions neither leak stack frames
        # nor report cleanup complete early.
        while True:
            try:
                if not self._handles:
                    return
                handle = self._handles[-1]
                if handle._release_retained_inputs is not None:
                    error = handle._release_retained_inputs()
                    handle._release_retained_inputs = None
                    if self.first_error is None:
                        self.first_error = error
                handle._keepalive = None
                self._handles.pop()
            except BaseException as exc:  # noqa: BLE001
                if self.first_error is None:
                    self.first_error = exc


# A native queue cannot participate in Python's cyclic GC. These roots pin the
# Python owners until explicit wait/close establishes safe retirement, including
# when the application drops all of its Python handles while a callback is queued.
_native_submission_roots: dict[PreparedSubmission, tuple[Any, ...]] = {}


class RunHandle:
    """Completion handle returned by :meth:`Worker.submit`.

    A handle owns the run's Python keepalives and keeps its Worker alive until
    the native completion fence has fired and run-owned resources are cleaned
    up. Waiting is idempotent; every waiter observes the same terminal result.
    """

    _release_retained_inputs: Callable[[], BaseException | None] | None = None
    _parent_task: ParentCancellation | None = None

    # Only published hierarchical handles can drive earlier callbacks. Graph
    # rollback drains its own cancelled run while the submit lock is held.
    _in_hierarchical_fifo = False

    def __init__(
        self,
        worker: Worker,
        run_id: int,
        keepalive: tuple[Any, ...],
        resources: _RunResources | None = None,
        *,
        completion: Any = None,
    ) -> None:
        self._completion = completion
        self._worker = worker
        self._run_id: int | None = run_id
        self._keepalive: tuple[Any, ...] | None = keepalive
        self._resources = resources if resources is not None else _RunResources()
        self._cv = threading.Condition()
        self._wait_in_progress: object = False
        self._accept_wait_in_progress = False
        self._launch_accepted = False
        self._terminal = False
        self._execution_done = False
        self._error: BaseException | None = None
        self._finalization_error: BaseException | None = None
        self._finalization_abandoned = False
        # Set only after this run's fence-owned cleanup has actually run. The
        # native fence firing is not the same event: it says the device is
        # drained, not that the CommDomain / L3-L2 / remote-slot teardown that
        # follows it has happened. A successor keyed on the native answer would
        # be admitted while that teardown is still outstanding.
        self._cleanup_published = False
        self._success_predecessor: RunHandle | None = None
        self._success_successors: list[int] = []
        self._completion_callback: Callable[[BaseException | None], None] | None = None
        self._completion_callback_thread: _CompletionCallbackThread | None = None
        self._outer_completion_pending = False

    @classmethod
    def _completed(cls, worker: Worker) -> RunHandle:
        handle = cls.__new__(cls)
        handle._worker = worker
        handle._run_id = None
        handle._completion = None
        handle._keepalive = None
        handle._resources = _RunResources()
        handle._cv = threading.Condition()
        handle._wait_in_progress = False
        handle._accept_wait_in_progress = False
        handle._launch_accepted = True
        handle._terminal = True
        handle._execution_done = True
        handle._error = None
        handle._finalization_error = None
        handle._finalization_abandoned = False
        # Nothing was ever admitted, so there is no cleanup owing.
        handle._cleanup_published = True
        handle._success_predecessor = None
        handle._success_successors = []
        handle._completion_callback = None
        handle._completion_callback_thread = None
        handle._outer_completion_pending = False
        return handle

    @staticmethod
    def _deadline(timeout: float | None) -> float | None:
        if timeout is None:
            return None
        value = float(timeout)
        if value < 0 or not math.isfinite(value):
            raise ValueError("RunHandle timeout must be a non-negative finite number of seconds")
        return _monotonic() + value

    @property
    def done(self) -> bool:
        """True after this run's native completion or a terminal error is cached.

        A direct L2 query reports physical execution completion. An explicit
        wait checks stream errors and can include later work on the same
        streams. Hierarchical runs report semantic terminal completion.
        Wait for success before reading Program Host outputs. This property
        alone does not grant permission to reclaim resources.
        """
        with self._cv:
            if self._execution_done:
                return True
            if self._terminal:
                return True
            # Wait/finalize may release the native identity.
            if self._wait_in_progress:
                return False
            self._execution_done = self._worker._run_handle_done(self._completion)
            return self._execution_done

    @property
    def finalized(self) -> bool:
        """Whether the final result and cleanup outcome have been published.

        Unlike ``done``, this excludes physical completion awaiting cleanup.
        An interrupted wait can leave this false. A true value does not imply
        success or permit reuse of resources quarantined by a failed run.
        Reading this property never observes or consumes the cached error.
        """
        with self._cv:
            return self._terminal

    def _clear_wait_owner(self, election: object = True) -> None:
        """Make an interrupted pre-finalization fence wait re-electable."""
        try:
            while self._wait_in_progress is election:
                try:
                    self._wait_in_progress = False
                except BaseException:  # noqa: BLE001, PERF203
                    pass
            try:
                with self._cv:
                    self._cv.notify_all()
            except BaseException:  # noqa: BLE001
                # Parked waiters use bounded re-checks and observe the plain flag.
                pass
        except BaseException:  # noqa: BLE001
            self._clear_wait_owner(election)

    def _clear_acceptance_owner(self) -> None:
        """Make an interrupted acceptance wait re-electable."""
        try:
            while self._accept_wait_in_progress:
                try:
                    self._accept_wait_in_progress = False
                except BaseException:  # noqa: BLE001, PERF203
                    pass
            try:
                with self._cv:
                    self._cv.notify_all()
            except BaseException:  # noqa: BLE001
                # Parked waiters use bounded re-checks and observe the plain flag.
                pass
        except BaseException:  # noqa: BLE001
            self._clear_acceptance_owner()

    def _publish_acceptance(self) -> None:
        """Publish launch acceptance before releasing its elected owner."""
        try:
            while not self._launch_accepted or self._accept_wait_in_progress:
                try:
                    self._launch_accepted = True
                    self._accept_wait_in_progress = False
                except BaseException:  # noqa: BLE001, PERF203
                    pass
            try:
                with self._cv:
                    self._cv.notify_all()
            except BaseException:  # noqa: BLE001
                # Launch acceptance is visible before notification.
                pass
        except BaseException:  # noqa: BLE001
            self._publish_acceptance()

    def _publish_terminal(self, error: BaseException | None) -> BaseException | None:
        """Publish one terminal result despite interruptions between assigns."""
        effective_error = error
        try:
            # Both ordinary finalization and interrupted-finalizer recovery
            # converge here, before publishing the success dependency outcome.
            callback = self._completion_callback
            if callback is not None:
                self._outer_completion_pending = True
                self._completion_callback = None
                try:
                    if self._completion_callback_thread is not None:
                        self._completion_callback_thread.set_active(True)
                    callback_outcome = (
                        RunReclamationUnconfirmed(effective_error) if self._finalization_abandoned else effective_error
                    )
                    self._worker._invoke_completion_callback(callback, callback_outcome)
                except BaseException as callback_error:
                    if effective_error is None:
                        effective_error = callback_error
                finally:
                    if self._completion_callback_thread is not None:
                        self._completion_callback_thread.set_active(False)
            if self._outer_completion_pending:
                self._worker._complete_outer_callback(self)
                self._outer_completion_pending = False
            while not self._terminal or self._wait_in_progress or self._accept_wait_in_progress:
                try:
                    if not self._terminal:
                        self._error = effective_error
                        self._run_id = None
                        self._completion = None
                        if not self._finalization_abandoned:
                            self._keepalive = None
                        self._launch_accepted = True
                        self._terminal = True
                    self._wait_in_progress = False
                    self._accept_wait_in_progress = False
                except BaseException as exc:  # noqa: BLE001, PERF203
                    if not self._terminal and effective_error is None:
                        effective_error = exc
            try:
                with self._cv:
                    self._cv.notify_all()
            except BaseException:  # noqa: BLE001
                # Terminal is visible before notification; bounded re-checks
                # cover a skipped wakeup.
                pass
            return self._error
        except BaseException as exc:  # noqa: BLE001
            if not self._terminal and effective_error is None:
                effective_error = exc
            return self._publish_terminal(effective_error)

    def _cache_finalization_error(self, error: BaseException | None) -> None:
        """Store the finalizer outcome before control returns to its caller."""
        try:
            while True:
                try:
                    self._finalization_error = error
                    return
                except BaseException:  # noqa: BLE001, PERF203
                    pass
        except BaseException:  # noqa: BLE001
            self._cache_finalization_error(error)

    def _recover_and_publish_terminal(self, error: BaseException) -> BaseException | None:
        """Finish interrupted finalization without reopening its cleanup."""
        try:
            while True:
                try:
                    if self._terminal:
                        return self._error
                    recover = getattr(self._worker, "_recover_interrupted_run_finalization", None)
                    if recover is not None:
                        recover(self, error)
                    return self._publish_terminal(error)
                except BaseException:  # noqa: BLE001, PERF203
                    # Recovery and terminal publication form one monotonic
                    # transition. Re-entering recovery only repeats ownership
                    # publication; it never replays a cleanup step.
                    pass
        except BaseException:  # noqa: BLE001
            return self._recover_and_publish_terminal(error)

    def _resolve_success_predecessor(self, deadline: float | None) -> None:
        predecessor = self._success_predecessor
        if predecessor is None:
            return
        remaining = None if deadline is None else max(0.0, deadline - _monotonic())
        try:
            predecessor.wait(remaining)
        except BaseException as error:  # noqa: BLE001 -- distinguish a cached failure from a wait interruption
            if not predecessor._terminal or error is not predecessor._error:
                raise
        run_id = self._run_id
        if run_id is not None:
            self._worker._resolve_held_run(run_id, predecessor._error is None)
        self._success_predecessor = None

    def _resolve_success_successors(self) -> None:
        with self._cv:
            successors = tuple(self._success_successors)
        for run_id in successors:
            self._worker._resolve_held_run(run_id, self._error is None)
            with self._cv:
                if run_id in self._success_successors:
                    self._success_successors.remove(run_id)

    def wait(self, timeout: float | None = None) -> None:  # noqa: PLR0912 -- one owner spans fence through publication
        """Wait for completion, raising ``TimeoutError`` or the run's error."""
        # One owner spans the native fence through finalization. An interruption
        # before finalization clears that election; one after finalization starts
        # never re-enters cleanup and conservatively abandons any unpublished
        # ownership. Terminal fields are monotonic, and parked waiters use
        # bounded re-checks when notification itself is interrupted.
        deadline = self._deadline(timeout)
        run_id = self._run_id
        if self._in_hierarchical_fifo and run_id is not None:
            for held in self._worker._held_runs_through(run_id - 1):
                held._resolve_success_predecessor(deadline)
        self._resolve_success_predecessor(deadline)
        if self._terminal:
            self._resolve_success_successors()
        elected = False
        finalization_started = False
        final_error: BaseException | None = None
        native_error: BaseException | None = None
        try:
            with self._cv:
                callback_thread = self._completion_callback_thread
                if callback_thread is not None and callback_thread.is_current:
                    raise RuntimeError("RunHandle.wait() cannot wait from this run's completion callback")
                while not self._terminal and self._wait_in_progress:
                    remaining = None if deadline is None else deadline - _monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError("RunHandle.wait() timed out")
                    recheck = (
                        _RUN_HANDLE_WAIT_RECHECK_S if remaining is None else min(remaining, _RUN_HANDLE_WAIT_RECHECK_S)
                    )
                    self._cv.wait(timeout=recheck)
                if self._terminal:
                    error = self._error
                    if error is not None:
                        raise error
                    return
                run_id = self._run_id
                completion = self._completion
                elected = True
                self._wait_in_progress = True

            boundary_hook = getattr(self, "_wait_boundary_hook", None)
            if boundary_hook is not None:
                boundary_hook("after_election")

            assert run_id is not None
            remaining = None if deadline is None else max(0.0, deadline - _monotonic())
            try:
                if remaining == 0:
                    completed = self._worker._wait_run_handle(completion, remaining)
                else:
                    with _worker_scope("worker.wait_result", run_id):
                        completed = self._worker._wait_run_handle(completion, remaining)
            except ExecutionContextRefused:
                # No native completion verdict exists; the elected waiter
                # unwinds without retiring the run or its argument references.
                raise
            except Exception as exc:  # native run failures are terminal
                completed = True
                native_error = exc
            finally:
                # Cached exceptions retain the waiter frames after finalization.
                del completion

            if not completed:
                raise TimeoutError("RunHandle.wait() timed out")

            if native_error is None:
                with self._cv:
                    self._execution_done = True

            # The native result is terminal. An elected acceptance observer
            # retains its task reference until its own wait returns.
            with self._cv:
                while self._accept_wait_in_progress:
                    remaining = None if deadline is None else deadline - _monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError("RunHandle.wait() timed out")
                    recheck = (
                        _RUN_HANDLE_WAIT_RECHECK_S if remaining is None else min(remaining, _RUN_HANDLE_WAIT_RECHECK_S)
                    )
                    self._cv.wait(timeout=recheck)

            # Finalization owns the accepted-set retirement from this point.
            # An escape after this flag takes conservative abandonment rather
            # than re-entering cleanup or native run release.
            finalization_started = True
            with _worker_scope("worker.finalize_result", run_id):
                final_error = self._worker._finalize_run_handle(self, run_id, native_error)
                if boundary_hook is not None:
                    boundary_hook("after_finalize")
                published_error = self._publish_terminal(final_error)
        except BaseException as exc:  # noqa: BLE001
            if not elected:
                raise
            if not finalization_started:
                self._clear_wait_owner()
                raise

            preferred_error = native_error
            if preferred_error is None:
                preferred_error = self._finalization_error
            if preferred_error is None:
                preferred_error = final_error if final_error is not None else exc
            published_error = self._recover_and_publish_terminal(preferred_error)

        self._resolve_success_successors()
        self._teardown_delegated_fatal_after_wait(published_error)
        if published_error is not None:
            raise published_error

    def _teardown_delegated_fatal_after_wait(self, primary_error: BaseException | None = None) -> None:
        teardown = getattr(self._worker, "_teardown_delegated_fatal_if_safe", None)
        if callable(teardown):
            teardown(primary_error)

    def result(self, timeout: float | None = None) -> None:
        """Alias for :meth:`wait`; successful runs have no return value."""
        self.wait(timeout)

    def _wait_for_serialization(self) -> None:
        """Drain this run before another submission, without poisoning it."""
        try:
            self.wait()
        except Exception:
            # The result remains cached for this handle's public wait/result.
            pass

    def _wait_for_handoff(self) -> None:
        """Drain this run *and* its device-touching cleanup before a successor.

        The run's own failure is not this caller's problem — a failed kernel
        says nothing about whether cleanup succeeded — so a task error is
        swallowed here exactly as pre-submission draining does. What must not be
        swallowed is a *cleanup* failure, and that is published by the cleanup
        itself rather than inferred from this exception: whoever ran the cleanup
        recorded it on the worker before dropping the handle, and any waiter
        could have been the one to run it. So this waits, then lets the
        admission check see the poison.
        """
        try:
            self.wait()
        except Exception:
            # Cached on the handle for its public wait()/result().
            pass

    def _wait_for_acceptance(self) -> None:
        """Wait until this run's dispatches cross their acceptance boundary."""
        elected = False
        acceptance_completed = False
        try:
            with self._cv:
                while not self._terminal and self._accept_wait_in_progress:
                    self._cv.wait(timeout=_RUN_HANDLE_WAIT_RECHECK_S)
                if self._terminal or self._launch_accepted:
                    return
                completion = self._completion
                elected = True
                self._accept_wait_in_progress = True

            boundary_hook = getattr(self, "_wait_boundary_hook", None)
            if boundary_hook is not None:
                boundary_hook("after_acceptance_election")

            self._worker._wait_run_handle_accepted(completion)
            acceptance_completed = True
            if boundary_hook is not None:
                boundary_hook("after_acceptance_wait")
            self._publish_acceptance()
        except BaseException:
            if not elected:
                raise
            if acceptance_completed:
                self._publish_acceptance()
            else:
                self._clear_acceptance_owner()
            raise


class PreparedSubmission(RunHandle):
    """One-shot native submission with the ordinary RunHandle completion contract.

    Pass ``native_handle`` to a native adapter on the Python thread. The adapter
    retains a NativeSubmissionRef and calls submit from its framework queue.
    Cancel a prepared invocation if enqueue fails. wait()/Worker.close() retire
    owners; an unsubmitted, uncancelled invocation makes close time out safely.
    External tensor and stream owners belong in prepare_submission(keepalive=...).
    """

    _framework_claimed = False
    _framework_cancelled = False
    _framework_source_release_unknown = False

    @property
    def done(self) -> bool:
        if self._framework_claimed:
            raise RuntimeError("framework-owned submission cannot be publicly observed")
        return super().done

    def wait(self, timeout: float | None = None) -> None:
        if self._framework_claimed:
            raise RuntimeError("framework-owned submission cannot be publicly observed")
        super().wait(timeout)

    def _claim_framework_observation(
        self, stream_owner: object, binding_identity: tuple[int, int, int, int], resolve_stream: Callable[[], int]
    ) -> None:
        """Privately move this unexported token's observation to its existing Worker."""
        self._worker._claim_framework_observation(self, stream_owner, binding_identity, resolve_stream)

    def _retire_framework(self, *, wait_for_own_completion: bool = False) -> bool:
        return self._framework_progress(wait_for_own_completion=wait_for_own_completion)

    def _wait_framework(self, timeout: float | None = None) -> None:
        self._framework_progress(explicit_wait=True, deadline=self._deadline(timeout))

    def _framework_progress(
        self, *, wait_for_own_completion: bool = False, explicit_wait: bool = False, deadline: float | None = None
    ) -> bool:
        if not self._framework_claimed:
            raise RuntimeError("submission has no framework observation owner")
        if self._framework_source_release_unknown:
            assert self._error is not None
            raise self._error
        election = object()
        try:
            with self._cv:
                while self._wait_in_progress:
                    if not explicit_wait and not wait_for_own_completion:
                        return False
                    remaining = _RUN_HANDLE_WAIT_RECHECK_S if deadline is None else deadline - _monotonic()
                    if remaining <= 0:
                        if wait_for_own_completion:
                            return False
                        raise TimeoutError("framework submission wait timed out")
                    self._cv.wait(min(remaining, _RUN_HANDLE_WAIT_RECHECK_S))
                if self._terminal:
                    if self._error is not None:
                        raise self._error
                    return True
                self._wait_in_progress = election

            return self._settle_framework_progress(wait_for_own_completion, explicit_wait, deadline)
        finally:
            if self._wait_in_progress is election:
                self._clear_wait_owner(election)

    def _settle_framework_progress(
        self, wait_for_own_completion: bool, explicit_wait: bool, deadline: float | None
    ) -> bool:
        error = None
        try:
            safe = self._progress_framework_native(wait_for_own_completion, explicit_wait, deadline)
        except ExecutionContextRefused:
            # Context validation precedes observation and preserves the carrier.
            raise
        except BaseException as exc:  # noqa: BLE001
            error = exc
            # A known no-publication refusal or an actual native destruction
            # fact permits per-call cleanup even when error delivery failed.
            safe = (
                self._framework_cancelled
                or isinstance(exc, RunPreparationRefused)
                or self._native_submission._framework_transferred
                or (explicit_wait and not self._native_submission._owner_recovery_required)
            )
        if error is not None and not isinstance(error, TimeoutError) and self._error is None:
            self._error = error
        if safe:
            try:
                self._worker._finish_framework_submission(self)
            except BaseException as exc:  # noqa: BLE001
                if self._error is None:
                    self._error = exc
                raise self._error
        if safe is None and wait_for_own_completion:
            # Close needs the expired slice even when a prior transfer error is cached.
            return False
        if self._error is not None:
            raise self._error
        if error is not None:
            raise error
        if safe is None:
            raise TimeoutError("framework submission wait timed out")
        return safe

    def _drain_framework_for_close(self, deadline: float) -> bool:
        """Return False on slice expiry, leaving any cached run error for close to report."""
        try:
            return self._framework_progress(wait_for_own_completion=True, deadline=deadline)
        except RuntimeError as primary:
            if (
                self._error is primary
                and not self.safe_to_release
                and not self._framework_source_release_unknown
                and _monotonic() < deadline
            ):
                try:
                    return self._framework_progress(wait_for_own_completion=True, deadline=deadline)
                except Exception as retry_error:
                    if retry_error is not primary:
                        raise primary from retry_error
            raise

    def _progress_framework_native(
        self, wait_for_own_completion: bool, explicit_wait: bool, deadline: float | None
    ) -> bool | None:
        """Return release safety, or None if a wait expired without a native verdict."""
        remaining = -1.0 if deadline is None else max(0.0, deadline - _monotonic())
        if explicit_wait:
            if not self._native_submission._wait_framework(remaining):
                # A timeout supplies no release proof for this wait.
                return None
            return not self._native_submission._owner_recovery_required
        safe = self._native_submission._retire_framework(wait_for_own_completion, remaining)
        if not safe and wait_for_own_completion and deadline is not None:
            return None
        return safe

    @property
    def safe_to_release(self) -> bool:
        """Whether existing cleanup has discharged this call's external owner uses.

        Independent of success: wait() still raises the original execution error.
        A timeout or unknown cleanup keeps this false until safe owner recovery.
        """
        with self._cv:
            return self._terminal and self not in _native_submission_roots

    @property
    def native_handle(self):
        return self._native_submission.capsule()

    def cancel(self) -> bool:
        """Cancel before native submit starts and attempt retirement.

        True means submission was cancelled, not that cleanup succeeded. Check
        safe_to_release before dropping owners; failed retirement retains them
        for Worker.close(). False means the token was already consumed/cancelled.
        An exception is not proof that cancellation did not take effect: keep
        tracking the ticket until safe retirement or successful owner close.
        """
        if not self._native_submission.cancel():
            return False
        if self._framework_claimed:
            self._framework_cancelled = True
        try:
            if self._framework_claimed:
                self._wait_framework()
            else:
                self.wait()
        except RunPreparationRefused:
            pass
        return True


def _exit_after_host_log_flush(status: int) -> NoReturn:
    """Boundedly preserve accepted records before a fork child uses os._exit()."""
    _flush_host_log_or_warn("fork-child os._exit()")
    os._exit(status)


def _forked_child_main(buf: memoryview, label: str, setup, serve, make_group_leader: bool = False) -> None:
    """Run a forked child to completion, always terminating via ``os._exit``.

    ``setup()`` runs the child's fallible init and returns an opaque context;
    any failure there publishes INIT_FAILED with the cause and exits. On
    success the child publishes INIT_READY (the parent's readiness barrier
    unblocks) and ``serve(ctx)`` runs the mailbox loop.

    ``make_group_leader`` puts the child in its own process group so the startup
    root can reap the whole subtree (this child plus every descendant it forks)
    with one ``killpg``; deeper descendants inherit the group and do not set
    their own. During ``setup`` a SIGTERM is a cooperative cancel: it raises
    ``_StartupCancelled``, which unwinds ``setup`` (recursively tearing down any
    grandchildren and their nested shms) before the child exits. Once the setup
    frame has returned or unwound, SIGTERM terminates directly instead of
    injecting another Python exception into readiness publication or failure
    handling.

    Load-bearing invariant: a forked child must NEVER let an exception unwind
    back into the forked copy of the parent's ``_start_hierarchical`` frames.
    Those frames carry the parent's inherited child-PID lists, so an unwind
    into the startup rollback path would SIGKILL this child's *siblings* (real
    processes at those PIDs). Catch everything and exit instead.
    """
    exit_code = 1  # Fail closed; only a clean serve() return marks success.
    try:
        import traceback as _tb  # noqa: PLC0415

        if make_group_leader:
            with contextlib.suppress(OSError):
                os.setpgid(0, 0)

        state_addr = _buffer_field_addr(buf, _OFF_STATE)
        setup_active = True

        def _on_cancel(_signum, _frame):
            # Make cancellation one-shot so setup unwinding cannot be interrupted again.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if setup_active:
                raise _StartupCancelled()
            os._exit(1)

        prev_term = signal.signal(signal.SIGTERM, _on_cancel)
        try:
            try:
                ctx = setup()
                # setup may recursively fork a complete lower-level subtree.
                # Starting here keeps every C++ writer behind the final fork.
                _start_host_log_writer()
            finally:
                setup_active = False
        except _StartupCancelled:
            # Parent cancelled us mid-init; setup() already unwound its own subtree.
            _tb.print_exc()
        except BaseException as e:  # noqa: BLE001
            _tb.print_exc()
            _write_error(buf, 1, _format_exc(f"{label} init", e))
            _mailbox_store_i32(state_addr, _INIT_FAILED)
        else:
            # Serving is torn down via the SHUTDOWN mailbox state, not the cancel signal.
            # signal.signal returns None when the prior handler was not installed from
            # Python (e.g. a C library / host default); restore SIG_DFL in that case so
            # the round-trip does not raise TypeError.
            signal.signal(signal.SIGTERM, prev_term if prev_term is not None else signal.SIG_DFL)
            _mailbox_store_i32(state_addr, _INIT_READY)
            try:
                serve(ctx)
            except BaseException:  # noqa: BLE001
                _tb.print_exc()
            else:
                exit_code = 0
    finally:
        _exit_after_host_log_flush(exit_code)


# ---------------------------------------------------------------------------
# Worker factory
# ---------------------------------------------------------------------------


def attach_exception_note(error: BaseException, note: str) -> None:
    """Mirror ``BaseException.add_note`` onto ``error.__notes__``.

    Interpreters without ``add_note`` still expose the list on ``__notes__``.
    """
    adder = getattr(error, "add_note", None)
    if callable(adder):
        adder(note)
        return
    notes = getattr(error, "__notes__", None)
    if isinstance(notes, list):
        notes.append(note)
        return
    object.__setattr__(error, "__notes__", [note])


class _DeviceAllocations:
    """Every live child device allocation, in both forms a dispatch consumes.

    The snapshot answers lifetime, ownership and capability questions; the native table answers the
    per-argument dispatch check, which walks a whole argument list and would otherwise materialize a
    Python object per argument. One object owns both, so an allocation cannot be live in one and
    absent from the other -- the register / revoke / clear methods here are the only way to change
    either, and each writes both.

    Not a lock: the caller holds ``Worker._child_prov_lock`` across every method.
    """

    __slots__ = ("_snapshots", "_table")

    def __init__(self) -> None:
        self._snapshots: dict[CanonicalIdentity, Buffer] = {}
        self._table = ProvenanceTable()

    def register(self, snapshot: Buffer, *, domain_member: bool) -> None:
        """Make ``snapshot`` nameable by an operand. It must be a Buffer no caller can still reach,
        so that neither form can drift from the descriptor registered here."""
        self._snapshots[snapshot.identity] = snapshot
        self._table.insert(snapshot.to_descriptor(), snapshot._owner_slot, domain_member)

    def revoke(self, identity: CanonicalIdentity) -> None:
        """Drop one allocation; an identity that is not registered is left alone."""
        self._snapshots.pop(identity, None)
        self._table.erase(identity)

    def clear(self) -> None:
        self._snapshots.clear()
        self._table.clear()

    def get(self, identity: CanonicalIdentity) -> Buffer | None:
        """The registered snapshot for ``identity``, or None."""
        return self._snapshots.get(identity)

    def values(self) -> Iterable[Buffer]:
        """Every registered snapshot."""
        return self._snapshots.values()

    def allow_mapped_worker(self, identity: CanonicalIdentity, worker: int) -> None:
        self._table.allow_mapped_worker(identity, worker)

    def prepare_group_template(self, plan, workers, contexts, token, chip, touched: _RunBufferUses, orch):
        return plan._local_group(workers, contexts, token, chip, self._table, touched, orch)

    def check_group(
        self, members: list[TaskArgs], workers: list[int], touched: _RunBufferUses
    ) -> _RunBufferUses | None:
        return self._table._check_group(members, workers, touched)

    def check_dispatch(self, args: Any, target_worker_id: int) -> tuple[int, int] | None:
        """None when every device arg in ``args`` is live on ``target_worker_id``, else the first
        offending ``(arg_index, reason)``."""
        return self._table.check_dispatch(args, target_worker_id)

    def __contains__(self, identity: CanonicalIdentity) -> bool:
        return identity in self._snapshots

    def __len__(self) -> int:
        return len(self._snapshots)


# One arena base alignment (DeviceArena::kDefaultBaseAlign). A budget below
# this could not serve a single region, so it is refused rather than latched.
_WORKSPACE_MIN_BUDGET_BYTES = 1024


def _reject_unsupported_worker_options(config: dict) -> None:
    if not isinstance(config.get("bind_numa_memory", False), bool):
        raise TypeError("bind_numa_memory must be a bool")
    for removed in ("pipeline_depth", "pending_run_depth", "launch_depth"):
        if removed in config:
            raise TypeError(
                f"Worker.{removed} was removed. Omit it to use resource-based admission. "
                "For serial execution, wait for each run before submitting the next."
            )
    if "enable_sdma" in config:
        raise TypeError("Worker no longer accepts enable_sdma")
    if "calendar_phase_selection" in config:
        raise TypeError("Worker does not support calendar_phase_selection")
    # WorkerSpec resolution fills in a default profile even for a local chip.
    if config.get("platform") == "a6" and config.get("comm_profile") is not None:
        raise ValueError("A6 requires a single-device L2 Worker without communication")


def _config_with_valid_workspace_budget_shape(config: dict) -> dict:
    """Return `config`, having rejected a workspace budget of the wrong shape.

    Shape only: what values are allowed, and which routes may carry the key at
    all, is decided where the route is known (``_validated_workspace_budget`` /
    ``_init_hierarchical``) so the two cannot drift apart.
    """
    budget = config.get("workspace_budget_bytes")
    # bool is an int subclass, and True would silently mean one byte.
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)):
        raise TypeError("workspace_budget_bytes must be an int")
    return config


def _nonzero_uint64(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    result = operator.index(value)
    if not 0 < result < 1 << 64:
        raise ValueError(f"{name} must be a nonzero uint64")
    return result


_a5_l2_initialized = False


class Worker:
    """Unified worker for all hierarchy levels.

    Pass a WorkerSpec to fix the entire tree at construction. The root owns
    startup and shutdown. All children inherit its settings and transport.
    Inspect spec and topology before init(). Entering a with block leaves
    startup explicit and closes the tree on exit.

    Owned A2/A3 and A5 program Workers initialize one ISA SDMA workspace per
    device. Domains request peer access separately via ``workspace_engines=("sdma",)``.

    ``disable_pgo=True`` disables online Calendar PGO for A5 HBG Workers
    (including simulation) and A6 HBG L2 Workers. It is a temporary DFX option for
    diagnosing cache growth and is discouraged in production releases.

    ``bind_numa_memory=True`` requests CPU and memory placement on the same NUMA
    node for forked local A5 HBG chip workers on Linux, including a single chip.
    An explicit inherited memory policy takes precedence.

    Each local A5 HBG chip plans its own calendar, including group submissions.
    """

    supports_direct_mpi_subworkers = True

    def __init__(self, spec: WorkerSpec, *, disable_pgo: bool = False, **config) -> None:
        if not isinstance(spec, WorkerSpec):
            raise TypeError("Worker requires a WorkerSpec")
        if not isinstance(disable_pgo, bool):
            raise TypeError("disable_pgo must be a bool")
        _reject_unsupported_worker_options(config)
        config["disable_pgo"] = disable_pgo
        plan, mode = resolve_launch_plan(spec, _adopt_canonical_collect_across_runs(config))
        validate_global_comm_profile("Worker", plan.settings["platform"], plan.settings["comm_profile"])
        self._initialize_plan(plan, mode)

    @property
    def spec(self) -> WorkerSpec | None:
        """Original declaration, if the application supplied one."""
        return self._worker_plan.spec

    @property
    def topology(self) -> WorkerTopology:
        """Resolved subtree in declaration order, available before init()."""
        return self._worker_plan.topology

    @classmethod
    def _from_mpi_rank(cls, plan: WorkerPlan) -> Worker:
        """Initialize local runtime state for a rank placed by the application root."""
        worker = cls.__new__(cls)
        worker._initialize(plan)
        worker._topology_worker_id = plan.topology.worker_id
        return worker

    def _next_level_id(self, slot: int) -> int:
        """Return the logical owner ID for a native compute slot."""
        return self._next_level_ids[slot] if self._next_level_ids else slot

    def _next_level_slot(self, worker_id: int | WorkerTopology) -> int:
        """Resolve one public compute target before entering the native API."""
        if isinstance(worker_id, WorkerTopology):
            worker_id = self.topology._target_id(worker_id, "worker")
        if isinstance(worker_id, bool):
            raise TypeError("expected an integer NEXT_LEVEL worker id")
        key = operator.index(worker_id)
        try:
            return self._next_level_slots[key]
        except KeyError:
            raise ValueError(f"unknown NEXT_LEVEL Worker ID {key}") from None

    def _initialize_plan(self, plan: WorkerPlan, mode: LaunchMode) -> None:
        """Build scheduler owners without resolving a subtree as a new root."""
        self._initialize(plan, local=mode == "local")
        self._use_default_l3_mpi = mode == "default_mpi"
        if mode == "mpi":
            with self._hierarchical_start_cv:
                self._configure_owned_mpi_locked()
        elif mode == "local" and self.level >= 4:
            for child in plan.workers:
                inner = Worker.__new__(Worker)
                inner._initialize_plan(child, mode)
                self._attach_local_worker(inner)

    def _initialize(self, plan: WorkerPlan, *, local: bool = False) -> None:  # noqa: PLR0915
        self._worker_plan = plan
        # A forked executor also inherits a copy of the root and its registration references.
        self._root_pid = os.getpid() if plan.topology.worker_id is None else None
        self._use_default_l3_mpi = False
        level = plan.topology.level
        # Device buffers at a leaf name its own local device in slot zero.
        self._next_level_ids = (0,) if level == 2 else tuple(child.child_id for child in plan.workers)
        self._next_level_slots = {key: slot for slot, key in enumerate(self._next_level_ids)}
        config = dict(plan.settings)
        disable_pgo = config.pop("disable_pgo", False)
        self._subworker_ids = tuple(sub.child_id for sub in plan.subworkers)
        self._subworker_indices = {key: slot for slot, key in enumerate(self._subworker_ids)}
        if level == 2:
            config["device_id"] = plan.topology.device_id
        elif level == 3 and local:
            config["device_ids"] = tuple(child.topology.device_id for child in plan.workers)
            config["global_device_ranks"] = tuple(child.topology.global_device_rank for child in plan.workers)
        if config.get("platform") == "a6":
            if level != 2 or config.get("device_ids") is not None:
                raise ValueError("A6 requires a single-device L2 Worker without communication")
            if config.get("runtime") != "host_build_graph":
                raise ValueError("A6 supports only host_build_graph")
        if disable_pgo and (
            config.get("platform") not in _CALENDAR_PGO_PLATFORMS or config.get("runtime") != "host_build_graph"
        ):
            raise ValueError("disable_pgo=True requires an A5 host_build_graph declared tree, or A6 at level 2")
        self._disable_pgo = disable_pgo
        self.level = level
        self._delegated_control_path = _format_worker_path(int(level))
        self._delegated_session_fatal: BaseException | None = None
        # Rebound from the level in `init()`; the default matches the C++ table's
        # so a span emitted before init names L3 rather than nothing.
        self._host_span_prefix = _span_prefix(WorkerLevel.node)
        # Both checks run as the config is stored, so neither a key of the wrong
        # type nor a stale alias can reach any later stage; the budget's value
        # range and supported routes are checked where the route is known.
        self._config = _config_with_valid_workspace_budget_shape(_adopt_canonical_collect_across_runs(config))
        self._callable_registry: dict[int, Any] = {}
        self._identity_registry: dict[bytes, _CallableIdentityState] = {}
        self._live_handles: dict[int, bytes] = {}
        # Different acquisitions of one native slot can bind different private storage.
        self._local_programs: dict[int, _LocalProgram] = {}
        self._scoped_handles: dict[int, Registration] = {}
        self._failed_subtree_installs: dict[bytes, str] = {}
        self._direct_registrations: dict[tuple[str, int, bytes], int] = {}
        self._borrowed_handles: dict[int, int] = {}
        self._owner_id = uuid.uuid4().hex
        self._shm_token: str = ""
        self._shm_tree_tokens: set[str] = set()
        self._uncertain_hashids: set[bytes] = set()
        self._unavailable_scheduler_children: set[int] = set()
        # Order scheduler isolation against final target validation and native
        # submission. Child control round trips must stay outside this lock.
        self._scheduler_admission_lock = threading.Lock()
        # Single authoritative lifecycle state (see _Lifecycle). All reads and
        # writes hold _hierarchical_start_cv. `_initialized` / `_hierarchical_
        # started` are read-only views of this field, kept for call-site brevity.
        self._lifecycle = _Lifecycle.NEW
        # The first BaseException that unwound init(), captured before rollback
        # runs so every waiter observes the same original cause and a cleanup
        # error cannot overwrite it.
        self._startup_error: BaseException | None = None
        # The current/last close() teardown attempt (private teardown phase, not
        # a public lifecycle state). Concurrent close()s pin to the attempt they
        # observe and wait on its completion; None until the first close().
        self._close_completion: _CloseAttempt | None = None
        # True once close() has entered teardown. A journal residual overrides
        # this replay latch and permits a later close() to re-drive the recorded
        # post-success cleanup actions.
        self._teardown_attempted: bool = False
        self._cancel_token: bool = False
        self._cleanup_journal = CleanupJournal()
        # Under _hierarchical_start_mu, each in-flight Host invalidation pins
        # the transport without granting a lease to start nested work.
        self._host_releases: dict[CanonicalIdentity, _HostRelease] = {}
        self._active_ops: int = 0
        # Per-thread lease depth. A thread inside a leased operation that calls
        # close() would drain its own never-releasing lease, so close() rejects
        # such a reentrant call (e.g. worker.close() from inside an orch fn).
        # Guarded by _hierarchical_start_cv.
        self._lease_depth: dict[int, int] = {}
        # Per-thread run-finalization depth. Delegated release during the one-shot
        # cleanup cursor must latch fatal without re-entering Worker.close().
        self._run_finalization_depth: dict[int, int] = {}
        # Thread that claimed the current startup epoch (set at NEW->INITIALIZING).
        # Native objects (ChipWorker / _Worker) bind the device to the calling
        # thread (aclrtSetDevice) and are same-thread-only, so their teardown must
        # run on this thread: a non-owner close() of a READY tree is always
        # rejected — even after the owner thread has exited, because thread
        # affinity does not transfer (a foreign finalize would run against the
        # wrong / unbound device context). A close() while INITIALIZING is served
        # by cooperative cancellation on a non-owner thread and rejected on the
        # init-owner thread itself; any thread may join an in-flight close().
        self._init_owner_thread: threading.Thread | None = None

        # Narrow lock around `_callable_registry` mutation so concurrent
        # register / unregister calls don't trip CPython's non-atomic
        # len()+assign. The wire-level concurrency (Python control ↔ C++
        # dispatch) is now handled at the C++ boundary via mailbox_mu_, so
        # no quiescent-state guard is needed.
        self._registry_lock = threading.Lock()
        self._callable_transaction_locks: weakref.WeakValueDictionary[bytes, threading.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._pending_unregister_hashids: set[bytes] = set()
        self._py_control_timeout_s = float(config.get("py_control_timeout_s", _PY_CONTROL_TIMEOUT_S))
        # Upper bound on how long the readiness barrier waits for a forked child
        # to report INIT_READY/INIT_FAILED before treating it as hung. Must be
        # finite, else the deadline can never trip and the "bounded startup"
        # guarantee is void (NaN compares false against every deadline).
        self._startup_timeout_s = float(config.get("startup_timeout_s", _STARTUP_TIMEOUT_S))
        if not (self._startup_timeout_s > 0 and math.isfinite(self._startup_timeout_s)):
            raise ValueError("Worker startup_timeout_s must be a positive finite number of seconds")
        # The parent allocates the mailbox before the child publishes its grant.
        self._mpi_staging_grant = 0
        self._mailbox_granted_sets = _BOOTSTRAP_SETS
        # Per-startup bookkeeping consumed by the rollback path: PIDs the barrier
        # already reaped (must not be re-SIGKILLed — the PID may be reused) and
        # PIDs that reached their serve loop (READY → asked to close gracefully
        # so they unlink their own nested shms). Reset at each _start_hierarchical.
        self._startup_reaped_pids: set[int] = set()
        self._startup_ready_pids: set[int] = set()
        # Root-visible journal of this level's process-group-leader PIDs. On the
        # startup root each direct child is a group leader (pgid == pid), so its
        # whole inherited-group subtree — including grandchildren the leader
        # forked — is reachable by killpg(pid) even after the leader itself has
        # been reaped and dropped from the direct-pid lists. Reset per startup.
        self._startup_group_leader_pids: set[int] = set()
        # Disposition of the last rollback (graceful vs. killed PIDs); diagnostics
        # and tests read it to confirm READY children were closed, not killed.
        self._last_rollback: dict[str, list[int]] | None = None
        self._hierarchical_start_mu = threading.Lock()
        self._hierarchical_start_cv = threading.Condition(self._hierarchical_start_mu)
        # Graph construction is synchronous and serialized even when
        # independent subtrees execute concurrently.
        # Exclusive for run admission, shared for control that belongs to no run:
        # such a command must exclude admission, but not other chips' commands.
        self._submit_mu = _SharedExclusiveLock()
        # Guarded by _hierarchical_start_cv. L3 handles precede orchestration;
        # L2 handles are installed before the submission lease ends. Retirement
        # follows fence-owned cleanup, so close() drains the exact accepted set.
        self._accepted_run_handles: set[RunHandle] = set()
        # A nonterminal cancellation or ambiguous finalization boundary has no
        # fence-owned cleanup Python can safely replay. Keep that run's callback
        # and resource references alive outside close()'s drain set; whole-tree
        # teardown is the only remaining safe reclamation boundary.
        self._abandoned_run_handles: list[RunHandle] = []
        # Set once a cleanup-bearing run's ordered cleanup failed. That cleanup
        # is collective control on the children, so a failure leaves device
        # state this process can neither describe nor reclaim; admitting more
        # work would build on it. Sticky — there is no recovery short of close.
        # Guarded by _hierarchical_start_cv.
        self._ordered_cleanup_error: BaseException | None = None
        # Sticky copy of this Worker's native return-boundary mapping cleanup
        # diagnostic. Native storage is acknowledged only after this field and
        # the admission poison above have been published.
        self._worker_host_mapped_cleanup_error: RuntimeError | None = None
        # (snapshot awaiting acknowledgement, retained distinct detail
        # fragments). This is an ordered diagnostic set, not a resource-count
        # ledger: an identical repeated failure adds no actionable information.
        # Keep it immutable so one attribute assignment publishes both pieces
        # atomically with respect to asynchronous Python exceptions.
        self._worker_host_mapped_cleanup_state: tuple[str | None, tuple[str, ...]] = (None, ())
        # submit graph construction is serialized by _submit_mu. Resource
        # creation helpers use this pointer to bind new objects to the handle
        # being built; the pointer is cleared before submit() returns.
        self._building_run_resources: _RunResources | None = None
        # Absolute time.monotonic() deadline for the current startup epoch, set
        # once at init() and shared by every child group and recursive descendant
        # so the whole tree comes up within a single startup_timeout_s budget.
        self._startup_deadline: float = 0.0
        # True on the worker whose init() the user called (the startup root).
        # The root's direct children are process-group leaders, so the root can
        # killpg a whole subtree; nested (recursive) workers inherit their
        # parent's group and rely on the root's killpg as the hard backstop.
        self._is_startup_root: bool = True

        self._runtime_env: RuntimeEnv | None = None

        # Level-2 internals
        self._chip_worker: _ChipWorker | None = None
        # Live direct-chip runs by the run id their RunHandle carries. The lane
        # is the admission authority and holds its own FIFO; this only maps a
        # handle back to its run so waiting and finalization can find it.
        self._chip_runs: dict[int, Any] = {}
        # Original stream owners survive per-call retirement until an explicit
        # successful observation acknowledges every binding in the native ledger.
        self._framework_observation_roots: dict[tuple[int, int, int, int], tuple[object, Callable[[], int]]] = {}
        self._framework_observation_error: BaseException | None = None
        self._chip_run_callable_ids: dict[int, int] = {}
        self._chip_run_seq: int = 0
        # Mirrors _chip_runs' own lifecycle so release_buffer() sees the actual
        # L2 argument identities, which live outside the L3 orchestration resources.
        self._chip_run_touched_identities: dict[int, set[CanonicalIdentity]] = {}
        # Root window views have no independent allocation identity. Track
        # their half-open byte spans until the same fence as the touched set.
        self._chip_window_ranges: dict[int, dict[CanonicalIdentity, list[tuple[int, int]]]] = {}

        # Level-3+ internals
        self._worker: _Worker | None = None
        self._run_retirement_error: _RunRetirementError | None = None
        self._orch: Orchestrator | None = None
        self._chip_shms: list[SharedMemory] = []
        self._chip_pids: list[int] = []
        self._child_reap_timeouts: dict[int, float] = {}
        # Run-slot grant published by each initialized chip, in device order.
        self._chip_run_resource_set_counts: list[int] = []
        # Teardown observations copied out of each reaped chip child's mailbox,
        # keyed by that child's pid. Absent means the child never reaped, which
        # is a different answer from an uncommitted record.
        self._teardown_reports: dict[int, TeardownReport] = {}
        self._sub_shms: list[SharedMemory] = []
        self._sub_pids: list[int] = []

        # Local Mailbox scheduler children of an L4+ Worker.
        self._next_level_workers: list[Worker] = []
        self._topology_parent: Worker | None = None
        # The id a parent gave this Worker, which is also the namespace its
        # diagnostics go under. Held here and not only in the parent's list
        # because the process that writes them is the forked child, which
        # reaches the parent's bookkeeping no more easily than any other.
        self._topology_worker_id: int | None = None
        self._next_level_worker_ids: list[int] = []
        self._next_level_shms: list[SharedMemory] = []
        self._next_level_pids: list[int] = []
        self._mpi_direct_session: _MpiDirectSessionRuntime | None = None
        self._mpi_direct_worker_ids: list[int] = []
        self._mpi_direct_chip_ids: frozenset[int] = frozenset()
        self._mpi_host_links: dict[int, socket.socket] = {}
        self._mpi_host_leaf = False
        self._next_level_worker_id_count: int = 0
        # Fallback ownership for private helpers used outside Worker.submit.
        # Normal orchestration-owned refs live in RunHandle._resources.
        self._active_remote_slot_refs: list[_RemoteSlotRefClaim | RemoteBufferHandle] = []
        self._remote_buffer_identities: weakref.WeakKeyDictionary[RemoteBufferHandle, _RemoteBufferBinding] = (
            weakref.WeakKeyDictionary()
        )
        self._pending_remote_buffer_frees: list[RemoteBufferHandle] = []
        # One publication/drain boundary for every remote release debt.  In
        # particular, an owner free must not append after a run fence has taken
        # the queue's only snapshot, and two callers must not both send it.
        self._remote_import_release_mu = threading.RLock()
        self._pending_remote_import_releases: list[RemoteBufferHandle] = []
        self._pending_remote_import_release_states: dict[RemoteBufferHandle, _PendingRemoteImportReleaseState] = {}

        # Dynamic CommDomain allocations.  Keyed by user-facing name (unique
        # among live handles).  ``orch.allocate_domain`` adds entries here;
        # ``release()`` removes them and queues a deferred backend free.
        self._live_domains: dict[str, CommDomainHandle] = {}
        self._domain_lifetime_mu = threading.RLock()
        self._retained_domain_backings: dict[_DomainAllocationKey, CommDomainHandle] = {}
        self._live_global_domains: dict[str, GlobalCommDomainHandle] = {}
        self._domain_window_exports: dict[int, tuple[DomainWindowExport, CommDomainHandle]] = {}
        self._global_node_domains: dict[int, _GlobalNodeDomainState] = {}
        self._chip_global_domain_store = _L2GlobalDomainStore()
        self._local_global_comm_inits: dict[str, GlobalCommInitCommand] = {}
        self._global_cluster_id = uuid.uuid4().hex
        # Local and global domains share one per-Worker identity space. The
        # global wire format reserves zero, so all allocations start at one.
        self._next_alloc_id: int = 1
        self._ccu_registration_collectives: dict[tuple[bytes, tuple[int, ...]], int] = {}
        # Cache the per-chip registrations for each communication context and callable.
        self._ccu_context_registrations: dict[tuple[Any, bytes], list[int]] = {}
        self._ccu_terminal_error: BaseException | None = None
        self._ccu_terminal_lock = threading.Lock()
        # Exactly one caller drives CTRL_RELEASE_DOMAIN for a given allocation,
        # and every other caller waits for its outcome. Several paths can reach
        # one handle at once — an end-of-run or close() sweep working from its
        # snapshot, and a release on an already retired run — where a second
        # release of a live allocation is a backend double free, and returning
        # before the first one finishes would let close() tear the mailboxes
        # down under an in-flight release.
        self._domain_free_mu = threading.Lock()
        # One collective control round must finish on every chip before the next.
        # This gate covers RPC fanout only; retained preparation remains concurrent.
        self._domain_control_mu = threading.Lock()
        self._domain_free_results: dict[int, BaseException | None] = {}
        self._global_domain_free_mu = threading.Lock()
        self._global_domain_free_results: dict[int, BaseException | None] = {}
        self._alloc_id_lock = threading.Lock()
        # Base HCCL/sim communicator is built lazily on the first
        # ``orch.allocate_domain`` call (see ``_ensure_comm_base``).  We
        # keep ``Worker.init()`` cheap — it only forks chip children and
        # starts the C++ scheduler; no comm work happens there.
        self._comm_domain_error: BaseException | None = None
        self._close_sweep_terminal_error: BaseException | None = None
        self._comm_domain_alloc_errors: dict[int, BaseException] = {}
        self._comm_base_ready: bool = False
        self._comm_generation: CommGeneration | None = None

        self._endpoint_registry: EndpointRegistry | None = None
        self._endpoint_registry_epoch: int = 0
        self._region_access_service: RegionAccessService | None = None

        self._region_instance_registry = RegionInstanceRegistry()
        self._worker_chip_orch_comm_host_buffers: dict[int, int] = {}

        self._init_device_allocation_tables()

        # Owner-side Buffer state: a per-incarnation opaque nonce, the allocator bound to that
        # nonce, and the live handles this Worker owns. create_buffer allocates a handle whose
        # self-describing descriptor rides embedded in every Tensor built over it (no export
        # handshake); consumers materialize it lazily on receipt.
        #
        # The endpoint registry mints `EndpointIdentity.session_instance_id` from this same nonce,
        # and the sharing is load-bearing rather than incidental: it is the key of the registry's
        # `owner_instance_id -> owner endpoint` binding, which is the only way a consumer holding a
        # `BufferDescriptor` can name the endpoint that minted it — the descriptor itself cannot,
        # since the nonce is opaque, `owner_worker_path_id` is diagnostic by contract, and
        # `address_space` does not say which card.
        #
        # Both identities share this mint point. The HOST nonce and the allocator bound to it
        # are fixed here; the first init() does not replace them.
        self._owner_instance_id: bytes = mint_owner_instance_id()
        self._device_group_directory: tempfile.TemporaryDirectory | None = None
        self._buffer_identity_allocator = LocalEndpointBufferIdentityAllocator(self._owner_instance_id)
        self._buffers: dict[CanonicalIdentity, Buffer] = {}
        self._host_buffers: _HostBufferRegistry | None = None
        # A nested task sees a fresh descriptor. Only the private backing is
        # registered for teardown and shared with downstream MPI endpoints.
        self._mpi_host_loans: dict[CanonicalIdentity, tuple[Buffer, Buffer]] = {}
        self._mpi_window_owner_id = mint_owner_instance_id()
        self._mpi_host_windows: dict[CanonicalIdentity, _MpiHostWindow] = {}
        self._shared_heap_files: tuple[tuple[bytes, int, tuple[int, ...]], ...] = ()
        self._input_heap_ids: dict[int, CanonicalIdentity] = {}
        self._exec_chip = False
        # Local chip endpoint incarnation facts, frozen once per (chip index, deployment).
        # AICPU/AICORE each have a nonce; only AICPU has a Buffer identity allocator.
        self._device_endpoint_identities: dict[tuple[int, EndpointDeployment], tuple[bytes, bool]] = {}
        # Re-export table (points 1-4): an upper-level ref received by this worker's orch is re-exported
        # to a local handle H' under this worker's identity, per-backing (keyed by source identity),
        # so each level's orch sees only its own handles. No map here — H' relabels the backing;
        # a compute leaf maps lazily. Lifetime is worker-scoped for now.
        self._reexport_by_source: dict[CanonicalIdentity, Buffer] = {}
        # make_tensor_arg memo: a Host tensor's storage base -> its handle, so every ref
        # over the same storage shares one canonical identity (dependencies key on it). Worker-scoped.
        self._fork_tensor_handles: dict[int, Buffer] = {}
        self._fork_builtins: weakref.WeakValueDictionary[CanonicalIdentity, Buffer] = weakref.WeakValueDictionary()
        # L2 leaf only: the in-process consumer import cache. An L2 Worker materializes its own tensor
        # args itself (no forked child, no mailbox), resolving each ref's descriptor to a local base
        # map-once — the chip-child path minus the mailbox hop. Lazily created on first L2 run.
        self._chip_import_registry: ImportRegistry | None = None
        self._host_import_registry: ImportRegistry | None = None
        self._host_group_mappings: ParentHostMappings | None = None
        self._host_group_mutex = threading.RLock()
        self._host_group_teardown_thread: int | None = None
        self._owned_mpi_launch: _WorkerMpiLaunch | None = None

    def _configure_owned_mpi_locked(self) -> None:
        launch = _WorkerMpiLaunch(
            mpi_deployment(self._worker_plan), python_executable=self._config.get("mpi_python_executable")
        )
        self._configure_mpi_direct_locked(
            launch.topology,
            launch.session_id,
            launch.hub,
            parent_rank=0,
            start_progress=lambda: launch.start(self._startup_deadline),
            job_failed=launch.failed,
        )
        self._owned_mpi_launch = launch
        self._global_cluster_id = launch.cluster_id

    @property
    def _initialized(self) -> bool:
        """True only in READY — the worker's tree is live and dispatchable.

        False once CLOSED (the moment close() claims the epoch), so a dispatch /
        register / create_buffer that races an in-progress close() is
        rejected rather than entering the teardown window.
        """
        return self._lifecycle is _Lifecycle.READY

    @property
    def _hierarchical_started(self) -> bool:
        """True while an L3+ hierarchy is READY (children forked, scheduler up).

        NOT true during teardown: teardown drives the children off resource
        presence (``_worker`` / child mailboxes), never off this property, so a
        CLOSED worker mid-teardown does not re-admit anything through it."""
        return self._lifecycle is _Lifecycle.READY and self.level >= 3

    def _comm_plan_rootinfo_path(self) -> str:
        """Owned rootinfo path shared by the local Worker and its native ranks."""
        if self._config.get("platform") not in ("a2a3", "a5"):
            group = f"{os.getpgrp():x}"
            namespace = _comm_marker_namespace(self._shm_token)
            os.makedirs(namespace, mode=0o700, exist_ok=True)
            directory = os.path.join(namespace, group)
            os.makedirs(directory, mode=0o700, exist_ok=True)
            tag = f"pto_multi_comm_{self._shm_token}_{group}.bin"
            return os.path.join(directory, tag)
        if self._comm_generation is None:
            self._comm_generation = CommGeneration()
        return self._comm_generation.rootinfo_path

    def _close_comm_generation(self) -> None:
        if self._comm_generation is not None:
            self._comm_generation.close()
            self._comm_generation = None

    def _allocate_next_level_worker_id(self) -> int:
        worker_id = self._next_level_worker_id_count
        self._next_level_worker_id_count += 1
        return worker_id

    def _is_remote_chip(self, worker_id: int) -> bool:
        return self.level == 3 and int(worker_id) in self._mpi_direct_worker_ids

    def _mpi_l3_stages_host(self, worker_id: int) -> bool:
        if self.level != 4 or worker_id not in self._mpi_direct_worker_ids:
            return False
        session = self._mpi_direct_session
        if session is None:
            return False
        return any(
            spec.worker_id == worker_id and session.topology.children_of(spec.rank)
            for spec in self._mpi_direct_worker_specs
        )

    @property
    def _mpi_direct_worker_specs(self) -> tuple[MpiDirectExecutorSpec, ...]:
        session = self._mpi_direct_session
        return (
            tuple(spec for spec in session.topology.children_of(session.parent_rank) if spec.level != 0)
            if session is not None
            else ()
        )

    @property
    def _mpi_subworker_specs(self) -> tuple[MpiDirectExecutorSpec, ...]:
        session = getattr(self, "_mpi_direct_session", None)
        return (
            tuple(spec for spec in session.topology.children_of(session.parent_rank) if spec.level == 0)
            if session is not None
            else ()
        )

    def _configure_mpi_direct(
        self,
        topology: MpiDirectTopology,
        session_id: int,
        hub: _MpiDirectTransportHub,
        *,
        parent_rank: int = 0,
        start_progress: Callable[[], Any] | None = None,
        job_failed: Callable[[], bool] | None = None,
    ) -> tuple[int, ...]:
        with self._hierarchical_start_cv:
            return self._configure_mpi_direct_locked(
                topology, session_id, hub, parent_rank=parent_rank, start_progress=start_progress, job_failed=job_failed
            )

    def _configure_mpi_direct_locked(
        self,
        topology: MpiDirectTopology,
        session_id: int,
        hub: _MpiDirectTransportHub,
        *,
        parent_rank: int,
        start_progress: Callable[[], Any] | None,
        job_failed: Callable[[], bool] | None,
    ) -> tuple[int, ...]:
        if self._lifecycle is not _Lifecycle.NEW:
            raise RuntimeError("Worker._configure_mpi_direct after init")
        if self.level < 3:
            raise TypeError("direct MPI children require a level >= 3 parent")
        children = topology.children_of(parent_rank)
        specs = tuple(spec for spec in children if spec.level != 0)
        if any(spec.level != self.level - 1 for spec in specs):
            raise ValueError("direct MPI child level does not match the parent Worker")
        if self.level == 3 and start_progress is None:
            raise ValueError("a direct MPI L3 must configure its progress startup")
        if self.level == 3 and self._config.get("device_ids"):
            raise ValueError("a direct MPI L3 must launch all L2 devices as MPI executors")
        if self.level >= 4:
            self._check_mpi_controller_children()
        first_id = self._first_subworker_slot()
        expected_ids = tuple(range(first_id, first_id + len(specs)))
        if self._mpi_direct_session is not None or tuple(spec.worker_id for spec in specs) != expected_ids:
            raise ValueError("MPI direct worker ids must match dense NEXT_LEVEL allocation order")
        for spec in specs:
            MpiSessionView(self._delegated_control_path, session_id, 1, spec.rank, spec.worker_id, False)
        self._next_level_worker_id_count = first_id
        self._mpi_direct_worker_ids = [self._allocate_next_level_worker_id() for _ in specs]
        self._mpi_direct_chip_ids = frozenset(spec.worker_id for spec in specs if spec.level == 2)
        self._mpi_direct_session = _MpiDirectSessionRuntime(
            topology, session_id, hub, parent_rank, start_progress, job_failed
        )
        self._invalidate_endpoint_registry()
        return tuple(self._mpi_direct_worker_ids)

    def _check_mpi_controller_children(self) -> None:
        if self._config.get("device_ids") or self._next_level_workers:
            raise ValueError("direct MPI controller cannot have local child workers; configure them on executor ranks")

    @staticmethod
    def _remaining_until(deadline: float, what: str) -> float:
        # A blocking op's slice of the single root startup deadline. Raising here
        # keeps the timeout local and clear, and avoids settimeout(0.0) — which
        # would flip the socket to non-blocking and surface BlockingIOError.
        remaining = deadline - _monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{what}: startup deadline exceeded")
        return remaining

    def _registration_remaining(self, deadline: float | None, what: str = "register callable") -> float | None:
        """Only startup registrations share the tree's deadline."""
        return None if deadline is None else self._remaining_until(deadline, what)

    def _registration_timeout(self, deadline: float | None, *, subworker: bool = False) -> float:
        remaining = self._registration_remaining(deadline)
        # Timing out an MPI SubWorker reply closes the shared transport needed for rollback.
        if remaining is None or (subworker and self._mpi_subworker_specs):
            return self._py_control_timeout_s
        return min(self._py_control_timeout_s, remaining)

    def _mpi_chip_payload(self, spec: MpiDirectExecutorSpec, digest: bytes) -> bytes:
        from .remote_l3_protocol import (  # noqa: PLC0415
            ChipCallableBlobLocation,
            RemoteChipCallablePayload,
            encode_remote_chip_callable_payload,
        )

        with self._registry_lock:
            state = self._identity_registry[digest]
        if not isinstance(state.target, ChipCallable):
            raise RuntimeError(f"inner chip hashid {state.hashid} does not carry a ChipCallable target")
        descriptor = build_chip_callable_descriptor(
            target=state.target,
            platform=spec.platform,
            runtime=spec.runtime,
        )
        if descriptor != state.descriptor:
            raise RuntimeError(f"inner chip hashid {state.hashid} was registered for a different platform/runtime")
        blob = ctypes.string_at(int(state.target.buffer_ptr()), int(state.target.buffer_size()))
        return encode_remote_chip_callable_payload(
            RemoteChipCallablePayload(
                descriptor_bytes=descriptor,
                blob_location=ChipCallableBlobLocation.INLINE_BLOB,
                blob_size=len(blob),
                blob_sha256=hashlib.sha256(blob).digest(),
                inline_blob=blob,
                staged_blob_token=b"",
            )
        )

    @staticmethod
    def _validate_global_node_config(
        *,
        label: str,
        platform: str,
        device_ids: tuple[int, ...],
        comm_profile: str,
        global_device_ranks: tuple[int, ...],
    ) -> None:
        validate_global_comm_profile(label, platform, comm_profile)
        _validate_global_device_ranks(f"{label}.global_device_ranks", global_device_ranks, len(device_ids))

    def _local_domain_node_id(self) -> int:
        # A routing identity for this L3's local chip group, without another process.
        return max((len(self._config.get("device_ids", ())) - 1, *self._mpi_direct_worker_ids), default=-1) + 1

    def _mixed_domain_members(self, members) -> tuple[tuple[int, int], ...]:
        local_count = len(self._config.get("device_ids", ()))
        return tuple(
            (self._local_domain_node_id(), member) if member < local_count else (member, 0) for member in members
        )

    def _resolved_global_nodes(self) -> dict[int, _GlobalNodeRuntime]:
        configs: list[tuple[int, tuple[int, ...], str, str, tuple[int, ...], bool]] = []
        if self.level == 3 and self._config.get("device_ids"):
            configs.append(
                (
                    self._local_domain_node_id(),
                    tuple(self._config["device_ids"]),
                    str(self._config.get("platform", "")),
                    str(self._config.get("comm_profile", "sim")),
                    tuple(self._config.get("global_device_ranks", ())),
                    False,
                )
            )
        for spec in self._mpi_direct_worker_specs:
            assert self._mpi_direct_session is not None
            devices = self._mpi_direct_session.topology.device_members(spec)
            configs.append(
                (
                    int(spec.worker_id),
                    tuple(device for device, _, _ in devices),
                    spec.platform,
                    spec.comm_profile,
                    tuple(rank for _, _, rank in devices),
                    True,
                )
            )
        for worker_id, child in zip(self._next_level_worker_ids, self._next_level_workers):
            if child.level != 3:
                continue
            device_ids = tuple(int(device_id) for device_id in child._config.get("device_ids", ()))
            platform = str(child._config.get("platform", ""))
            comm_profile = str(child._config.get("comm_profile", "sim"))
            global_device_ranks = tuple(int(rank) for rank in child._config.get("global_device_ranks", ()))
            configs.append(
                (
                    int(worker_id),
                    device_ids,
                    platform,
                    comm_profile,
                    global_device_ranks,
                    False,
                )
            )
        configs.sort(key=lambda item: item[0])

        seen_ranks: set[int] = set()
        for worker_id, _device_ids, _platform, _profile, ranks, _is_remote in configs:
            overlap = seen_ranks.intersection(ranks)
            if overlap:
                raise ValueError(
                    f"Global CommDomain worker {worker_id} duplicates global_device_ranks {sorted(overlap)}"
                )
            seen_ranks.update(ranks)

        resolved: dict[int, _GlobalNodeRuntime] = {}
        node_count = len(configs)
        for node_rank, (worker_id, device_ids, platform, profile, ranks, is_remote) in enumerate(configs):
            self._validate_global_node_config(
                label=f"{'remote' if is_remote else 'local'} L3 worker {worker_id}",
                platform=platform,
                device_ids=device_ids,
                comm_profile=profile,
                global_device_ranks=ranks,
            )
            resolved[worker_id] = _GlobalNodeRuntime(
                worker_id=worker_id,
                device_ids=device_ids,
                platform=platform,
                comm_profile=profile,
                global_device_ranks=ranks,
                node_rank=node_rank,
                node_count=node_count,
                cluster_id=self._global_cluster_id,
                is_remote=is_remote,
            )
        return resolved

    def _activate_mpi_direct_workers(self, deadline: float) -> None:
        if self._mpi_direct_session is None:
            return
        session = self._mpi_direct_session
        topology, session_id, hub = session.topology, session.session_id, session.hub
        assert self._worker is not None
        session_timeout = topology.session_timeout_s
        try:
            if session.progress is not None:
                session.progress.attach(self._worker, self._remaining_until(deadline, "direct MPI HELLO"))
            for spec in (*self._mpi_direct_worker_specs, *self._mpi_subworker_specs):
                remaining = self._remaining_until(deadline, "direct MPI endpoint attach")
                self._worker.add_remote_l3_mpi(
                    spec.worker_id,
                    session_id,
                    spec.comm_profile,
                    hub,
                    remaining,
                    session_timeout,
                    spec.level,
                    local_host=topology.deployment_host(spec.rank) == topology.deployment_host(spec.parent_rank),
                    stage_l3_host_buffers=spec.level == 3 and self._mpi_l3_stages_host(spec.worker_id),
                    stage_l2_host_none=(spec.level == 2 and supports_mpi_l2_host_none(spec.platform, spec.runtime)),
                )
            self._remaining_until(deadline, "direct MPI L3 activation")
            self._observe_mpi_sessions()
            with self._hierarchical_start_cv:
                if session.retired or session.failure or session.unavailable_workers or self._cancel_token:
                    raise InitCancelled("Direct MPI session became unavailable during startup")
                session.active = True
                self._invalidate_endpoint_registry()
        except BaseException:
            with self._hierarchical_start_cv:
                self._retire_mpi_direct_session_locked()
            raise

    def _require_remote_worker_started(self, worker_id: int) -> None:
        """Argument + resource gate for the public remote-memory APIs. Admission
        (READY) is decided by the ``_operation_lease`` these APIs already hold —
        this checks only worker id, level, and transport **presence** (not the
        public lifecycle), so an operation legitimately admitted before a
        concurrent ``close()`` published CLOSED still completes during the drain
        instead of spuriously failing."""
        if self.level < 4 and not self._is_remote_chip(worker_id):
            raise TypeError("remote memory APIs require a remote child of a hierarchical Worker")
        self._require_remote_transport(worker_id)

    def _require_remote_transport(self, worker_id: int) -> None:
        """Internal transport gate for the low-level ``_send_*`` helpers, which
        also run from close()'s teardown (lifecycle is already CLOSED then).
        The native Worker owns the MPI endpoints until close() returns."""
        if int(worker_id) not in self._mpi_direct_worker_ids:
            raise ValueError("remote memory APIs require a Direct MPI worker id")
        if self._worker is None:
            raise RuntimeError("remote memory APIs require a started hierarchical Worker")

    @staticmethod
    def _host_ptr_value(ptr: Any) -> int:
        if isinstance(ptr, int):
            return int(ptr)
        if isinstance(ptr, ctypes.c_void_p):
            if ptr.value is None:
                raise ValueError("host_ptr must not be NULL")
            return int(ptr.value)
        data_ptr = getattr(ptr, "data_ptr", None)
        if callable(data_ptr):
            data_ptr_value: Any = data_ptr()
            return int(data_ptr_value)
        try:
            return ctypes.addressof(ptr)
        except TypeError:
            pass
        try:
            return ctypes.addressof(ptr.contents)
        except AttributeError as exc:
            raise TypeError("host_ptr must be an integer address, ctypes object, or object with data_ptr()") from exc

    def _remote_buffer_identity(self, handle: RemoteBufferHandle) -> _RemoteBufferBinding:
        session = self._mpi_direct_session
        return _RemoteBufferBinding(
            session.session_id if session is not None else 0,
            handle._worker_slot,
            handle.worker_id,
            handle.owner_worker_id,
            handle.import_id,
            handle.access_flags,
            handle._ub_ldst_va,
            handle._tensor_descriptor(0, handle.nbytes),
        )

    def _bind_remote_buffer(self, handle: RemoteBufferHandle) -> RemoteBufferHandle:
        # Only this exact handle participates in the allocation's release and reference accounting.
        with self._remote_import_release_mu:
            handle._worker_id = self._next_level_id(handle._worker_slot)
            handle._owner_worker_id = self._next_level_id(handle._owner_slot)
            self._remote_buffer_identities[handle] = self._remote_buffer_identity(handle)
        return handle

    def _require_remote_buffer_owner(self, handle: RemoteBufferHandle) -> None:
        with self._remote_import_release_mu:
            if self._remote_buffer_identities.get(handle) != self._remote_buffer_identity(handle):
                raise ValueError("RemoteBufferHandle belongs to a different Worker or MPI session, or was modified")

    def _require_live_remote_buffer(self, handle: RemoteBufferHandle) -> None:
        if not isinstance(handle, RemoteBufferHandle):
            raise TypeError("expected a RemoteBufferHandle returned by Worker.remote_malloc/import")
        if handle.address_space == RemoteAddressSpace.HOST_INLINE:
            raise ValueError("HOST_INLINE RemoteBufferHandle is not a remote allocation")
        self._require_remote_buffer_owner(handle)
        if handle.released:
            raise RuntimeError("RemoteBufferHandle has already been released")
        self._require_remote_worker_started(handle._worker_slot)

    @staticmethod
    def _remote_access_flags(access: str | int) -> int:
        if isinstance(access, str):
            normalized = access.strip().lower().replace("_", "").replace("-", "")
            if normalized in ("read", "r"):
                return 1
            if normalized in ("write", "w"):
                return 2
            if normalized in ("readwrite", "rw", "writeread", "wr"):
                return 3
            raise ValueError("remote buffer access must be 'read', 'write', or 'readwrite'")
        flags = int(access)
        if flags <= 0 or flags & ~0x3:
            raise ValueError("remote buffer access flags must use read/write bits")
        return flags

    def _remote_release_binding_locked(self, handle: RemoteBufferHandle) -> _RemoteBufferBinding:
        # Queued releases can outlive the application handle's validity.
        # Use the original transport identity, including for an isolated RPC.
        binding = self._remote_buffer_identities[handle]
        session = self._mpi_direct_session
        if binding.session_id != (session.session_id if session is not None else 0):
            raise ValueError("cannot release a remote buffer from another session")
        self._require_remote_transport(binding.worker_slot)
        return binding

    def _send_remote_free(self, handle: RemoteBufferHandle) -> None:
        binding = self._remote_release_binding_locked(handle)
        if binding.import_id:
            raise ValueError("remote_free is invalid for imported handles; use remote_release_import")
        assert self._worker is not None
        self._worker.remote_free(binding.worker_slot, binding.desc.buffer_id, binding.desc.generation)

    def _send_remote_release_import(self, binding: _RemoteBufferBinding) -> None:
        if not binding.import_id:
            raise ValueError("remote_release_import expects an imported remote handle")
        assert self._worker is not None
        self._worker.remote_release_import(
            binding.worker_slot,
            binding.desc.owner_worker_id,
            binding.desc.buffer_id,
            binding.desc.generation,
            binding.import_id,
        )

    def remote_malloc(self, *, worker: int | WorkerTopology, nbytes: int) -> RemoteBufferHandle:
        """Allocate ``nbytes`` on a started remote worker and return an owner handle.

        ``worker`` selects a direct MPI child by logical ID or topology node.
        Call after ``init()`` with a positive ``nbytes``.
        """
        worker_slot = self._next_level_slot(worker)
        size = int(nbytes)
        if size <= 0:
            raise ValueError("Worker.remote_malloc nbytes must be positive")
        with self._operation_lease("remote_malloc"), self._control_admission("remote_malloc"):
            self._require_remote_worker_started(worker_slot)
            assert self._worker is not None
            fields = self._worker.remote_malloc(worker_slot, size)
            if fields[0] != worker_slot:
                raise RuntimeError("Worker.remote_malloc reply differs from the requested worker")
            handle = RemoteBufferHandle._from_remote_allocation(
                worker_id=int(fields[0]),
                buffer_id=int(fields[1]),
                generation=int(fields[2]),
                address_space=RemoteAddressSpace(int(fields[3])),
                nbytes=int(fields[4]),
                remote_addr=int(fields[5]),
                rkey_or_token=int(fields[6]),
                ub_ldst_va=int(fields[7]),
            )
            return self._bind_remote_buffer(handle)

    def remote_free(self, handle: RemoteBufferHandle) -> None:
        """Free an owner remote allocation.

        Idempotent: freeing an already-released handle is a no-op. Rejects
        imported handles (use ``remote_release_import``) and ``HOST_INLINE``
        handles, which are not remote allocations. If the buffer is still
        referenced by a live task slot or by an outstanding import, the free is
        recorded and deferred until those references drop rather than issued now.
        """
        if not isinstance(handle, RemoteBufferHandle):
            raise TypeError("expected a RemoteBufferHandle returned by Worker.remote_malloc/import")
        if handle.address_space == RemoteAddressSpace.HOST_INLINE:
            raise ValueError("HOST_INLINE RemoteBufferHandle is not a remote allocation")
        if handle.is_imported:
            raise ValueError("remote_free is invalid for imported handles; use remote_release_import")
        self._require_remote_buffer_owner(handle)
        if handle.released:
            with self._remote_import_release_mu:
                if handle not in self._pending_remote_buffer_frees:
                    return
        # Public admission: READY-only + drained. (The private _send_* transport
        # helper accepts CLOSED so teardown can flush pending frees, so remote_free
        # must fence admission itself rather than lean on the transport gate.)
        with self._operation_lease("remote_free"):
            with self._remote_import_release_mu:
                if handle.released:
                    if handle not in self._pending_remote_buffer_frees:
                        return
                    if handle._live_slot_refs > 0 or handle._live_import_refs > 0:
                        return
                if handle._live_slot_refs > 0 or handle._live_import_refs > 0:
                    # Deferred: nothing reaches the owner here, so there is no
                    # command to order against a run. The fence flushes it, and
                    # the ordering that matters is the fence's own.
                    self._publish_pending_remote_buffer_free(handle)
                    return
            with self._control_admission("remote_free"):
                # Admission can block behind a graph callback that acquires a
                # slot/import ref, and another free can have completed while we
                # waited. Re-read both facts at the linearization boundary.
                with self._remote_import_release_mu:
                    if handle.released:
                        if handle not in self._pending_remote_buffer_frees:
                            return
                        if handle._live_slot_refs > 0 or handle._live_import_refs > 0:
                            return
                        self._flush_pending_remote_frees()
                        return
                    if handle._live_slot_refs > 0 or handle._live_import_refs > 0:
                        self._publish_pending_remote_buffer_free(handle)
                        return
                    # Publish logical release before the RPC. A Python async
                    # exception can otherwise land after the remote allocation
                    # is gone but before the handle is marked. FREE_REMOTE_BUFFER
                    # is idempotent by (buffer_id, generation), so a retained
                    # debt may safely be retried if queue retirement is
                    # interrupted after the reply.
                    self._publish_pending_remote_buffer_free(handle)
                    self._flush_pending_remote_frees()

    def _check_host_copy(self, handle: Buffer | RemoteBufferHandle, offset: int, size: int, *, write: bool) -> None:
        frame = _callback_frame_for(self)
        if frame is None:
            return
        if isinstance(handle, RemoteBufferHandle):
            owner = remote_backing_identity(handle._owner_slot, handle._buffer_id, handle._generation)
            frame.host.require_remote_copy(owner, offset, size, write=write)
        else:
            frame.host.require(handle.to_descriptor(), write=write, span=(offset, size))

    def remote_copy_to(self, handle: RemoteBufferHandle, host_ptr: Any, nbytes: int, *, offset: int = 0) -> None:
        """Copy ``nbytes`` from host memory into an owner remote buffer.

        Requires an owner handle, not an imported one. ``offset + nbytes`` must
        fall within ``handle.nbytes``.
        """
        with self._operation_lease("remote_copy_to"), self._control_admission("remote_copy_to"):
            self._require_live_remote_buffer(handle)
            if handle.is_imported:
                raise ValueError("Worker.remote_copy_to expects an owner remote buffer handle")
            size = int(nbytes)
            start = int(offset)
            if size < 0 or start < 0:
                raise ValueError("Worker.remote_copy_to size and offset must be non-negative")
            if start + size > handle.nbytes:
                raise ValueError("Worker.remote_copy_to range exceeds RemoteBufferHandle.nbytes")
            self._check_host_copy(handle, start, size, write=True)
            assert self._worker is not None
            self._worker.remote_copy_to(
                handle._worker_slot,
                handle._buffer_id,
                handle._generation,
                start,
                self._host_ptr_value(host_ptr),
                size,
                handle.nbytes,
            )

    def remote_copy_from(self, handle: RemoteBufferHandle, host_ptr: Any, nbytes: int, *, offset: int = 0) -> None:
        """Copy ``nbytes`` out of an owner remote buffer into host memory.

        Requires an owner handle, not an imported one. ``offset + nbytes`` must
        fall within ``handle.nbytes``.
        """
        with self._operation_lease("remote_copy_from"), self._control_admission("remote_copy_from"):
            self._require_live_remote_buffer(handle)
            if handle.is_imported:
                raise ValueError("Worker.remote_copy_from expects an owner remote buffer handle")
            size = int(nbytes)
            start = int(offset)
            if size < 0 or start < 0:
                raise ValueError("Worker.remote_copy_from size and offset must be non-negative")
            if start + size > handle.nbytes:
                raise ValueError("Worker.remote_copy_from range exceeds RemoteBufferHandle.nbytes")
            self._check_host_copy(handle, start, size, write=False)
            assert self._worker is not None
            self._worker.remote_copy_from(
                self._host_ptr_value(host_ptr),
                handle._worker_slot,
                handle._buffer_id,
                handle._generation,
                start,
                size,
                handle.nbytes,
            )

    def remote_export(
        self,
        handle: RemoteBufferHandle,
        *,
        offset: int = 0,
        nbytes: int | None = None,
        access: str | int = "readwrite",
        transport_profile: str = DIRECT_MPI_TRANSPORT_PROFILE,
    ) -> RemoteBufferExport:
        """Export a range of an owner buffer so another worker can import it.

        ``nbytes=None`` exports from ``offset`` to the end of the buffer. The
        requested ``access`` must be a subset of the handle's own access flags —
        an export can narrow permissions but never widen them.
        """
        with self._operation_lease("remote_export"), self._control_admission("remote_export"):
            return self._remote_export_locked(
                handle, offset=offset, nbytes=nbytes, access=access, transport_profile=transport_profile
            )

    def _remote_export_locked(
        self,
        handle: RemoteBufferHandle,
        *,
        offset: int = 0,
        nbytes: int | None = None,
        access: str | int = "readwrite",
        transport_profile: str = DIRECT_MPI_TRANSPORT_PROFILE,
    ) -> RemoteBufferExport:
        self._require_live_remote_buffer(handle)
        if handle.is_imported:
            raise ValueError("Worker.remote_export expects an owner remote buffer handle")
        start = int(offset)
        size = handle.nbytes - start if nbytes is None else int(nbytes)
        if start < 0 or size <= 0:
            raise ValueError("Worker.remote_export offset must be non-negative and nbytes must be positive")
        if start + size > handle.nbytes:
            raise ValueError("Worker.remote_export range exceeds RemoteBufferHandle.nbytes")
        flags = self._remote_access_flags(access)
        if flags & ~handle.access_flags:
            raise ValueError("Worker.remote_export requested access is not allowed by handle")
        assert self._worker is not None
        fields = self._worker.remote_export(
            handle._owner_slot,
            handle._buffer_id,
            handle._generation,
            handle._offset,
            start,
            size,
            flags,
            str(transport_profile),
            handle.nbytes,
        )
        exported = RemoteBufferExport._from_remote_export(
            owner_worker_id=handle.owner_worker_id,
            buffer_id=int(fields[1]),
            generation=int(fields[2]),
            address_space=RemoteAddressSpace(int(fields[3])),
            offset=int(fields[4]),
            nbytes=int(fields[5]),
            export_id=int(fields[6]),
            remote_addr=int(fields[7]),
            rkey_or_token=int(fields[8]),
            ub_ldst_va=int(fields[9]),
            access_flags=int(fields[10]),
            transport_profile=str(fields[11]),
            transport_descriptor=bytes(fields[12]),
            _owner_handle=handle,
            worker_owner_id=self._owner_id,
        )
        if (
            fields[0] != handle._owner_slot
            or exported._buffer_id != handle._buffer_id
            or exported._generation != handle._generation
            or exported.offset != handle._offset + start
            or exported.nbytes != size
            or exported.access_flags != flags
        ):
            raise RuntimeError("Worker.remote_export reply differs from the requested allocation or grant")
        return exported

    def remote_import(
        self, exported: RemoteBufferExport, *, worker: int | WorkerTopology, access: str | int | None = None
    ) -> RemoteBufferHandle:
        """Import an exported buffer on ``worker`` and return an imported handle.

        ``worker`` selects the importing child by logical ID or topology node.
        ``access`` defaults to the export's own flags. Rejects an export minted
        by a different ``Worker`` and one whose owner buffer has been freed.
        """
        # Argument validation (type / forged / stale) is independent of lifecycle
        # and runs before admission; the lease guards the actual transport.
        if not isinstance(exported, RemoteBufferExport):
            raise TypeError("Worker.remote_import expects a RemoteBufferExport returned by remote_export")
        owner = exported._owner_handle
        if exported._worker_owner_id != self._owner_id or owner is None:
            raise ValueError("Worker.remote_import rejects forged or different Worker RemoteBufferExport values")
        if owner.released:
            raise ValueError("Worker.remote_import rejects stale RemoteBufferExport values for released buffers")
        self._require_remote_buffer_owner(owner)
        if (
            owner.is_imported
            or exported.owner_worker_id != owner.worker_id
            or exported._buffer_id != owner._buffer_id
            or exported._generation != owner._generation
            or exported.offset + exported.nbytes > owner.nbytes
            or exported._access_flags & ~owner.access_flags
        ):
            raise ValueError("Worker.remote_import export differs from its owner allocation")
        with self._operation_lease("remote_import"), self._control_admission("remote_import"):
            return self._remote_import_locked(exported, worker=worker, access=access)

    def _remote_import_locked(
        self, exported: RemoteBufferExport, *, worker: int | WorkerTopology, access: str | int | None = None
    ) -> RemoteBufferHandle:
        importer_slot = self._next_level_slot(worker)
        owner_slot = self._next_level_slot(exported.owner_worker_id)
        self._require_remote_worker_started(importer_slot)
        flags = exported._access_flags if access is None else self._remote_access_flags(access)
        if flags & ~exported._access_flags:
            raise ValueError("Worker.remote_import requested access is not a subset of export access")
        assert self._worker is not None
        native_worker = self._worker
        owner_handle = exported._owner_handle
        assert owner_handle is not None
        owner_ref_token = object()
        call_result = _IsolatedCallResult()

        def import_mapping():
            result = native_worker.remote_import(
                importer_slot,
                owner_slot,
                exported._buffer_id,
                exported._generation,
                int(exported._address_space),
                exported._offset,
                exported._nbytes,
                exported._export_id,
                exported._remote_addr,
                exported._rkey_or_token,
                exported._ub_ldst_va,
                exported._access_flags,
                exported._transport_profile,
                exported._transport_descriptor,
                flags,
            )
            # Only a confirmed reply can supply the identity for RELEASE_IMPORT.
            if (
                result[:4] != (importer_slot, owner_slot, exported._buffer_id, exported._generation)
                or result[5:8] != (int(exported.address_space), exported.nbytes, exported.offset)
                or result[9] != result[4]
                or result[11] != flags
            ):
                raise RuntimeError("Worker.remote_import reply differs from the requested allocation, window or grant")
            return result

        def rollback() -> None:
            if call_result.value is not None:
                native_worker.remote_release_import(*call_result.value[:5])
            with self._remote_import_release_mu:
                owner_handle._release_import_ref(owner_ref_token)

        try:
            with self._remote_import_release_mu:
                owner_handle._acquire_import_ref(owner_ref_token)
            _run_isolated_call(call_result, import_mapping, name_prefix="simpler-remote-import-")
            if call_result.error is not None:
                raise call_result.error
            fields = call_result.value
            assert fields is not None
            handle = RemoteBufferHandle._from_imported_mapping(
                worker_id=int(fields[0]),
                owner_worker_id=int(fields[1]),
                buffer_id=int(fields[2]),
                generation=int(fields[3]),
                import_id=int(fields[4]),
                address_space=RemoteAddressSpace(int(fields[5])),
                nbytes=int(fields[6]),
                offset=int(fields[7]),
                remote_addr=int(fields[8]),
                rkey_or_token=int(fields[9]),
                ub_ldst_va=int(fields[10]),
                access_flags=int(fields[11]),
                owner_handle_ref=owner_handle,
                owner_import_ref_token=owner_ref_token,
            )
            return self._bind_remote_buffer(handle)
        except BaseException:
            if call_result.error is not None:
                self._record_unreclaimable(
                    "Worker.remote_import: import was not confirmed; the owner reference is retained until teardown",
                    call_result.error,
                )
                raise
            # The RPC never started or returned a confirmed mapping. Retire the
            # owner token only after any required release has succeeded.
            cleanup = _IsolatedCallResult()
            try:
                _run_isolated_call(cleanup, rollback, name_prefix="simpler-remote-import-rollback-")
            except BaseException as exc:  # noqa: BLE001
                if cleanup.error is None:
                    cleanup.error = exc
            if not cleanup.completed:
                self._record_unreclaimable(
                    "Worker.remote_import: rollback was not confirmed; resources are retained until teardown",
                    cleanup.error,
                )
            raise

    def _publish_pending_remote_import_release(
        self,
        handle: RemoteBufferHandle,
        state: _PendingRemoteImportReleaseState,
        pending_error: BaseException | None = None,
    ) -> None:
        """Publish release ownership before any import-release RPC can start."""
        with self._remote_import_release_mu:
            try:
                existing = self._pending_remote_import_release_states.get(handle)
                if existing is None:
                    self._pending_remote_import_release_states[handle] = state
                if handle not in self._pending_remote_import_releases:
                    self._pending_remote_import_releases.append(handle)
                handle._mark_released()
            except BaseException as exc:  # noqa: BLE001
                self._publish_pending_remote_import_release(handle, state, pending_error or exc)
                return
            if pending_error is not None:
                raise pending_error

    def _publish_pending_remote_buffer_free(
        self, handle: RemoteBufferHandle, pending_error: BaseException | None = None
    ) -> None:
        """Atomically publish an owner-free debt and logical release."""
        with self._remote_import_release_mu:
            try:
                if handle not in self._pending_remote_buffer_frees:
                    self._pending_remote_buffer_frees.append(handle)
                handle._mark_released()
            except BaseException as exc:  # noqa: BLE001
                self._publish_pending_remote_buffer_free(handle, pending_error or exc)
                return
            if pending_error is not None:
                raise pending_error

    def remote_release_import(self, handle: RemoteBufferHandle) -> None:
        """Release an imported remote handle.

        Idempotent, and rejects owner handles (use ``remote_free``). Deferred
        while a live task slot still references it. Releasing the last import of
        a buffer whose owner already called ``remote_free`` completes that free.
        """
        if not isinstance(handle, RemoteBufferHandle):
            raise TypeError("expected a RemoteBufferHandle returned by Worker.remote_import")
        if not handle.is_imported:
            raise ValueError("Worker.remote_release_import expects an imported remote handle")
        self._require_remote_buffer_owner(handle)
        if handle.released:
            return
        # Public admission: READY-only + drained (the private _send_* transport
        # accepts CLOSED for teardown, so fence admission here).
        with self._operation_lease("remote_release_import"):
            with self._remote_import_release_mu:
                if handle.released:
                    return
                if handle._live_slot_refs > 0:
                    # Deferred: see remote_free — nothing is sent from here.
                    self._publish_pending_remote_import_release(
                        handle,
                        _PendingRemoteImportReleaseState(
                            owner_ref=handle._owner_handle_ref,
                            owner_ref_token=handle._owner_import_ref_token,
                        ),
                    )
                    return
            with self._control_admission("remote_release_import"):
                with self._remote_import_release_mu:
                    if handle.released:
                        return
                    if handle._live_slot_refs > 0:
                        self._publish_pending_remote_import_release(
                            handle,
                            _PendingRemoteImportReleaseState(
                                owner_ref=handle._owner_handle_ref,
                                owner_ref_token=handle._owner_import_ref_token,
                            ),
                        )
                        return
                    self._publish_pending_remote_import_release(
                        handle,
                        _PendingRemoteImportReleaseState(
                            owner_ref=handle._owner_handle_ref,
                            owner_ref_token=handle._owner_import_ref_token,
                        ),
                    )
                    self._flush_pending_remote_frees()

    def _adopt_remote_slot_refs(self, handles: list[Any]) -> None:
        resources = self._building_run_resources
        if resources is None:
            self._active_remote_slot_refs.extend(handles)
        else:
            resources.remote_slot_refs.extend(handles)
            # Releasing a remote slot ref is an RPC to its owner, so it is
            # cleanup that reaches off this process.
            if handles:
                resources.requires_ordered_cleanup = True

    def _release_remote_slot_refs(self, refs: list[Any]) -> None:
        while refs:
            # Preserve acquisition order. If a release is interrupted, later
            # claims must remain owned rather than being retired ahead of the
            # ambiguous claim. Token releases are idempotent across the
            # release/delete boundary.
            ref = refs[0]
            with self._remote_import_release_mu:
                if isinstance(ref, _RemoteSlotRefClaim):
                    ref.handle._release_slot_ref(ref.token)
                else:
                    ref._release_slot_ref()
            del refs[0]

    def _release_active_remote_slot_refs(self, resources: _RunResources | None = None) -> None:
        if resources is None:
            refs = self._active_remote_slot_refs
        else:
            refs = resources.remote_slot_refs
        self._release_remote_slot_refs(refs)

    def _flush_pending_remote_frees(self) -> None:  # noqa: PLR0912
        errors: list[str] = []
        first_async_error: BaseException | None = None

        def remember_error(exc: BaseException, context: str) -> None:
            nonlocal first_async_error
            if isinstance(exc, Exception):
                errors.append(f"{context}: {exc}")
            elif first_async_error is None:
                first_async_error = exc

        with self._remote_import_release_mu:
            release_states = self._pending_remote_import_release_states
            pending_imports = self._pending_remote_import_releases
            if not pending_imports and not release_states and not self._pending_remote_buffer_frees:
                return
            self._pending_remote_import_releases = []
            for handle in release_states:
                if handle not in pending_imports:
                    pending_imports.append(handle)
            remaining_imports: list[RemoteBufferHandle] = []
            for handle in pending_imports:
                context = f"release_import worker_id={handle.worker_id} import_id={handle.import_id}"
                state = release_states.get(handle)
                if state is None:
                    state = _PendingRemoteImportReleaseState(
                        owner_ref=handle._owner_handle_ref,
                        owner_ref_token=handle._owner_import_ref_token,
                    )
                    release_states[handle] = state
                if handle._live_slot_refs > 0:
                    remaining_imports.append(handle)
                    continue
                if state.error is not None:
                    remaining_imports.append(handle)
                    remember_error(state.error, context)
                    continue

                rpc_boundary_error: BaseException | None = None
                if not state.rpc_complete:
                    rpc_result = _IsolatedCallResult()
                    try:
                        binding = self._remote_release_binding_locked(handle)
                        _run_isolated_call(
                            rpc_result,
                            lambda: self._send_remote_release_import(binding),
                            name_prefix="simpler-remote-import-release-",
                            after_success=lambda: setattr(state, "rpc_complete", True),
                        )
                    except BaseException as exc:  # noqa: BLE001
                        rpc_boundary_error = exc
                    if rpc_result.error is not None:
                        rpc_boundary_error = rpc_result.error
                    if rpc_boundary_error is not None:
                        remember_error(rpc_boundary_error, context)
                        if not state.rpc_complete:
                            state.error = rpc_boundary_error
                            self._record_unreclaimable(
                                "Worker.remote_release_import: the release RPC did not publish completion; "
                                "the import is retained until whole-tree teardown",
                                rpc_boundary_error,
                            )
                            remaining_imports.append(handle)
                            continue

                if state.owner_ref is None:
                    state.owner_release_complete = True
                elif not state.owner_release_complete:
                    owner_boundary_error: BaseException | None = None
                    owner_result = _IsolatedCallResult()
                    owner_ref = state.owner_ref
                    owner_ref_token = state.owner_ref_token
                    owner_release = (
                        owner_ref._release_import_ref
                        if owner_ref_token is None
                        else lambda: owner_ref._release_import_ref(owner_ref_token)
                    )
                    try:
                        _run_isolated_call(
                            owner_result,
                            owner_release,
                            name_prefix="simpler-remote-import-owner-release-",
                            after_success=lambda: setattr(state, "owner_release_complete", True),
                        )
                    except BaseException as exc:  # noqa: BLE001
                        owner_boundary_error = exc
                    if owner_result.error is not None:
                        owner_boundary_error = owner_result.error
                    if owner_boundary_error is not None:
                        remember_error(owner_boundary_error, context)
                        if not state.owner_release_complete:
                            state.error = owner_boundary_error
                            self._record_unreclaimable(
                                "Worker.remote_release_import: the release RPC completed but its owner "
                                "reference could not be retired",
                                owner_boundary_error,
                            )
                            remaining_imports.append(handle)
                            continue

                while handle._owner_import_ref_token is not None:
                    try:
                        handle._owner_import_ref_token = None
                    except BaseException as exc:  # noqa: BLE001, PERF203
                        remember_error(exc, context)
                while handle._owner_handle_ref is not None:
                    try:
                        handle._owner_handle_ref = None
                    except BaseException as exc:  # noqa: BLE001, PERF203
                        remember_error(exc, context)
                release_states.pop(handle, None)
            self._pending_remote_import_releases.extend(remaining_imports)

        with self._remote_import_release_mu:
            # Keep the durable queue intact while RPCs are in flight. If an
            # async exception escapes between a successful idempotent free and
            # retirement below, the old debt is replayed rather than lost.
            pending = list(self._pending_remote_buffer_frees)
            remaining: list[RemoteBufferHandle] = []
            for handle in pending:
                if handle._live_slot_refs > 0 or handle._live_import_refs > 0:
                    remaining.append(handle)
                    continue
                try:
                    self._send_remote_free(handle)
                except BaseException as exc:  # noqa: BLE001
                    remaining.append(handle)
                    if isinstance(exc, Exception):
                        errors.append(f"free worker_id={handle.worker_id} buffer_id={handle._buffer_id}: {exc}")
                    elif first_async_error is None:
                        first_async_error = exc
                    continue
            self._pending_remote_buffer_frees[:] = remaining
        if first_async_error is not None:
            raise first_async_error
        if errors:
            # Every handle is attempted and the ones that failed stay pending,
            # but the failure is the caller's answer: this runs inside the run
            # fence's cleanup, and swallowing it would publish a run as cleanly
            # finished while a remote allocation it owns is still held.
            raise RuntimeError(
                f"Worker._flush_pending_remote_frees: {len(errors)} deferred remote buffer cleanup(s) "
                f"failed and remain owed. First error: {errors[0]}"
            )

    # ------------------------------------------------------------------
    # Callable registration (before init)
    # ------------------------------------------------------------------

    def _make_handle_locked(self, state: _CallableIdentityState, program: _LocalProgram | None) -> CallableHandle:
        # A forked subtree and its declaration share the pre-fork handles
        # but must mint distinct IDs for every subsequent acquisition.
        handle_id = secrets.randbits(128)
        self._live_handles[handle_id] = state.digest
        if program is not None:
            self._local_programs[handle_id] = program
        return CallableHandle._from_registration(
            hashid=state.hashid,
            kind=state.kind,
            target_namespace=state.target_namespace,
            handle_id=handle_id,
            owner_id=self._owner_id,
        )

    def _require_known_registration_locked(self, digest: bytes) -> None:
        if digest in self._uncertain_hashids:
            raise RuntimeError(f"REGISTER_CLEANUP_UNCERTAIN: {_format_digest(digest)}")

    def _install_registration_locked(
        self, reg: _CallableRegistration, *, grant: Registration | None = None
    ) -> tuple[CallableHandle, bool]:
        self._require_known_registration_locked(reg.digest)
        state = self._identity_registry.get(reg.digest)
        is_new = state is None
        if state is not None:
            if (
                state.descriptor != reg.descriptor
                or state.kind != reg.kind
                or state.target_namespace != reg.target_namespace
            ):
                raise RuntimeError(f"HASHID_DESCRIPTOR_MISMATCH: {reg.hashid}")
        else:
            state = _CallableIdentityState(
                hashid=reg.hashid,
                digest=reg.digest,
                kind=reg.kind,  # type: ignore[arg-type]
                target_namespace=reg.target_namespace,  # type: ignore[arg-type]
                descriptor=reg.descriptor,
                slot_id=-1,
                target=reg.target,
            )

        # One digest can reach a direct child and a deeper subtree through
        # different handles. Only the first direct acquisition needs a slot.
        if grant is None or grant.direct:
            if state.slot_id < 0:
                state.slot_id = self._allocate_cid()
                self._callable_registry[state.slot_id] = state.target
            state.direct_ref_count += 1
        state.ref_count += 1
        if is_new:
            self._identity_registry[reg.digest] = state
        handle = self._make_handle_locked(state, reg.local_program)
        if grant is not None:
            self._scoped_handles[handle._handle_id] = grant
        return handle, is_new

    def _local_program_for(self, handle: CallableHandle | None) -> _LocalProgram | None:
        if handle is None or not self._local_programs:
            return None
        with self._registry_lock:
            token = self._borrowed_handles.get(handle._handle_id, handle._handle_id)
            return self._local_programs.get(token)

    def _release_handle_locked(self, handle: CallableHandle) -> None:
        """Consume one acquisition on unregister or failed publication."""
        state = self._identity_registry[handle.digest]
        token = handle._handle_id
        grant = self._scoped_handles.pop(token, None)
        self._live_handles.pop(token, None)
        self._local_programs.pop(token, None)
        if grant is None or grant.direct:
            state.direct_ref_count -= 1
        state.ref_count -= 1
        self._reclaim_registration_locked(state)

    def _reclaim_registration_locked(self, state: _CallableIdentityState) -> None:
        if state.slot_id >= 0 and state.direct_ref_count == 0:
            self._callable_registry.pop(state.slot_id)
            if state.ref_count:
                # A live forwarding reference can acquire a new slot later.
                state.slot_id = -1
        if state.ref_count == 0:
            self._identity_registry.pop(state.digest)

    def _resolve_handle_locked(
        self,
        handle: CallableHandle,
        *,
        expected_namespace: str | None = None,
    ) -> _CallableIdentityState:
        if not isinstance(handle, CallableHandle):
            raise TypeError("expected a CallableHandle returned by Worker.register")
        if handle._owner_id != self._owner_id:
            raise KeyError(f"CallableHandle {handle.hashid} does not belong to this Worker")
        token = self._borrowed_handles.get(handle._handle_id, handle._handle_id)
        digest = self._live_handles.get(token)
        if digest is None or digest != handle.digest:
            raise KeyError(f"CallableHandle {handle.hashid} is not live on this Worker")
        self._require_known_registration_locked(digest)
        state = self._identity_registry.get(digest)
        if state is None:
            raise KeyError(f"CallableHandle {handle.hashid} is not registered")
        if (
            handle.hashid != state.hashid
            or handle.kind != state.kind
            or handle.target_namespace != state.target_namespace
        ):
            raise RuntimeError(f"CALLABLE_HANDLE_MUTATED: {handle.hashid}")
        if expected_namespace is not None and state.target_namespace != expected_namespace:
            raise TypeError(f"cannot run {state.target_namespace}; expected {expected_namespace} for {state.hashid}")
        return state

    def _resolve_handle(
        self,
        handle: CallableHandle,
        *,
        expected_namespace: str | None = None,
    ) -> _CallableIdentityState:
        with self._registry_lock:
            state = self._resolve_handle_locked(handle, expected_namespace=expected_namespace)
            grant = self._registration_for(handle)
            if grant is not None and grant.kind == "chip":
                return replace(state, eligible_worker_ids=grant.direct)
            return state

    def _retain_task_callable(self, handle: CallableHandle) -> None:
        """Pin the exact acquisition lent to the run, even for equal program digests."""
        with self._registry_lock:
            self._resolve_handle_locked(handle)
            resources = self._building_run_resources
            if resources is not None:
                resources.callable_handle_ids.add(self._borrowed_handles.get(handle._handle_id, handle._handle_id))

    def _wait_out_init_locked(self, api: str) -> None:
        """Block while an epoch is INITIALIZING, then reject a terminal epoch.

        Must hold ``_hierarchical_start_cv``. Returns with the lifecycle in a
        non-INITIALIZING state; raises on FAILED (re-raising the original
        startup cause) or CLOSED so a mutation never lands on a dead epoch.
        """
        while self._lifecycle is _Lifecycle.INITIALIZING:
            self._hierarchical_start_cv.wait()
        if self._lifecycle is _Lifecycle.FAILED:
            raise RuntimeError(
                f"Worker.{api}: hierarchical startup failed; close this Worker and create a new one"
            ) from self._startup_error
        if self._lifecycle is _Lifecycle.CLOSED:
            # A register/unregister that lost the wake race to a concurrent
            # close() still sees the original startup cause if one was recorded
            # (a FAILED epoch that close() then reaped), not just "closed".
            raise RuntimeError(f"Worker.{api}: worker is closed") from self._startup_error

    def _validate_chip_execution_context(self) -> None:
        """Reject before caller-state publication; retry with the required current context."""
        if self.level == 2 and self._chip_worker is not None:
            self._chip_worker._validate_execution_context()

    @contextlib.contextmanager
    def _operation_lease(
        self,
        api: str,
        *,
        requires_execution_context: bool = True,
        allow_continuation: bool = False,
        retiring_export: bool = False,
        completion_observation: bool = False,
    ):
        """Admit an operation onto a READY worker and hold a lease for its whole
        duration, so a concurrent close() drains it before teardown.

        Fail-fast: admits only a READY worker (a non-READY worker — NEW,
        INITIALIZING, CLOSED, FAILED — is rejected immediately, not waited on,
        per the state/API matrix for dispatch/buffer). Selected nested APIs may
        continue during CLOSED only while this thread already holds this
        worker's lease, which pins the tree until the outer operation exits. The lease is
        released on exit and wakes a close() that is draining. Use around any API
        that touches the live tree and can run past its admission check (run /
        callable registration / host-buffer / remote-memory).

        Current-context validation runs outside the lifecycle lock while the
        lease pins the native tree. Only pure source-descriptor queries opt out;
        refusal releases the temporary lease before the operation body starts.
        An existing export can retire after an ordered cleanup or delegated
        region failure while the Worker and its control channel admit commands.
        Completion observation only drains existing work and must remain usable
        after execution admission is poisoned by a cleanup failure.
        """
        _check_domain_initializer_context(self, api)
        tid = threading.get_ident()
        with self._hierarchical_start_cv:
            if not completion_observation:
                self._consume_worker_host_mapped_cleanup_error_locked(api)
            continued = (
                allow_continuation and self._lifecycle is _Lifecycle.CLOSED and self._lease_depth.get(tid, 0) > 0
            )
            if self._lifecycle is not _Lifecycle.READY and not continued:
                error = _WorkerClosedError if self._lifecycle is _Lifecycle.CLOSED else RuntimeError
                raise error(f"Worker.{api}: requires an initialized (READY) worker") from self._startup_error
            session = self._mpi_direct_session
            if session is not None and session.job_failed is not None and session.job_failed():
                if not (allow_continuation and self._lease_depth.get(tid, 0) > 0):
                    raise RuntimeError(f"Worker.{api}: direct MPI job is closing after a remote L2 failure")
            if self._ordered_cleanup_error is not None and not (retiring_export or completion_observation):
                raise RuntimeError(
                    f"Worker.{api}: a prior run's ordered cleanup failed, so this worker's device state is "
                    "unreclaimed and no further work is admitted. "
                    "Retire any live buffer exports, then close() this worker"
                ) from self._ordered_cleanup_error
            if self._delegated_session_fatal is not None and not (retiring_export or completion_observation):
                raise RuntimeError(
                    f"Worker.{api}: delegated-region session is fatal and no further work is admitted; "
                    "close this Worker"
                ) from self._delegated_session_fatal
            self._active_ops += 1
            self._lease_depth[tid] = self._lease_depth.get(tid, 0) + 1
        try:
            if requires_execution_context:
                self._validate_chip_execution_context()
            yield
        finally:
            with self._hierarchical_start_cv:
                self._active_ops -= 1
                depth = self._lease_depth.get(tid, 0) - 1
                if depth <= 0:
                    self._lease_depth.pop(tid, None)
                else:
                    self._lease_depth[tid] = depth
                self._hierarchical_start_cv.notify_all()

    def _invalidate_endpoint_registry(self) -> None:
        self._endpoint_registry = None
        self._region_access_service = None
        self._endpoint_registry_epoch += 1

    def _require_ready_for_region_planning(self, api: str = "region planning") -> None:
        """Admit only a Worker that owns a control subtree to declare a region.

        This is a control-tree visibility rule, not a capability decision: level says who may
        *declare* a region over its own subtree, the same way it says an L4 submits only to its L3
        children. It never decides whether two endpoints can share memory — that is deployment,
        interconnect, backing and live attachment, none of which appear here. A level < 3 Worker has
        no subtree to enumerate, so it has no members to name; it can still be a *member* of a
        region its parent declares.

        Lifecycle admission is deliberately absent: `_operation_lease` is the single fence for
        READY, cleanup errors and the close race.
        """
        if self.level < 3:
            raise RuntimeError(f"Worker.{api}: region planning requires a level >= 3 Worker")

    def _endpoint_topology_snapshot(self) -> _EndpointTopologySnapshot:
        self._require_ready_for_region_planning("_endpoint_topology_snapshot")
        root_level = int(self.level)
        root_path = _format_worker_path(root_level)
        entries: list[_EndpointTopologyEntry] = []
        session = self._mpi_direct_session
        node_identity = (
            "local"
            if session is None
            else _normalize_node_identity(session.topology.deployment_host(session.parent_rank))
        )
        self._append_endpoint_topology(entries, self, root_path, node_identity, include_self=True)
        entries.sort(key=lambda entry: self._endpoint_topology_sort_key(entry, root_level))
        return _EndpointTopologySnapshot(
            root_level=root_level,
            session_instance_id=self._owner_instance_id,
            entries=tuple(entries),
        )

    def _append_endpoint_topology(
        self,
        entries: list[_EndpointTopologyEntry],
        worker: Worker,
        path: str,
        node_identity: str,
        *,
        include_self: bool,
    ) -> None:
        if include_self:
            entries.append(
                _EndpointTopologyEntry(
                    path,
                    HOST_CPU,
                    node_identity,
                    worker._owner_instance_id,
                    True,
                )
            )
        if int(worker.level) == 3:
            self._append_device_endpoint_topology(
                entries,
                path,
                worker._config.get("device_ids", ()),
                node_identity,
                local_worker=worker,
            )
        for child_index, child in zip(worker._next_level_worker_ids, worker._next_level_workers):
            child_path = _format_worker_path(int(child.level), parent_path=path, index=int(child_index))
            self._append_endpoint_topology(entries, child, child_path, node_identity, include_self=True)
        for spec in worker._mpi_direct_worker_specs:
            session = worker._mpi_direct_session
            assert session is not None
            view = MpiSessionView(
                path,
                session.session_id,
                session.session_epoch,
                spec.rank,
                spec.worker_id,
                worker is self
                and session.active
                and not session.retired
                and not session.failure
                and spec.worker_id not in session.unavailable_workers,
            )
            mpi_node_identity = _normalize_node_identity(session.topology.deployment_host(spec.rank))
            mpi_path = _format_worker_path(spec.level, parent_path=path, index=int(spec.worker_id))
            if spec.level == 3:
                entries.append(_EndpointTopologyEntry(mpi_path, HOST_CPU, mpi_node_identity, mpi_session=view))
            chips = (
                (spec,)
                if spec.level == 2
                else tuple(child for child in session.topology.children_of(spec.rank) if child.level == 2)
            )
            if not chips:
                self._append_device_endpoint_topology(
                    entries, mpi_path, spec.device_ids, mpi_node_identity, mpi_session=view
                )
            for chip in chips:
                chip_path = (
                    mpi_path if chip is spec else _format_worker_path(2, parent_path=mpi_path, index=chip.worker_id)
                )
                chip_node = _normalize_node_identity(session.topology.deployment_host(chip.rank))
                supports_region = supports_mpi_delegated_region(chip.platform, chip.runtime)
                owner = mpi_region_owner_id(session.session_id, chip.rank) if supports_region else None
                entries.append(_EndpointTopologyEntry(chip_path, DEVICE_AICORE, chip_node, mpi_session=view))
                entries.append(_EndpointTopologyEntry(chip_path, DEVICE_AICPU, chip_node, owner, supports_region, view))

    def _append_device_endpoint_topology(
        self,
        entries: list[_EndpointTopologyEntry],
        path_to_l3: str,
        device_ids,
        node_identity: str,
        *,
        local_worker: Worker | None = None,
        mpi_session: MpiSessionView | None = None,
    ) -> None:
        identities = None if local_worker is None else local_worker._ensure_local_device_endpoint_identities()
        for child_index, _device_id in enumerate(tuple(device_ids)):
            device_path = _format_worker_path(2, parent_path=path_to_l3, index=child_index)
            if identities is None:
                entries.append(
                    _EndpointTopologyEntry(device_path, DEVICE_AICORE, node_identity, mpi_session=mpi_session)
                )
                entries.append(
                    _EndpointTopologyEntry(device_path, DEVICE_AICPU, node_identity, mpi_session=mpi_session)
                )
                continue
            aicore_nonce, aicore_allocator = identities[(child_index, DEVICE_AICORE)]
            aicpu_nonce, aicpu_allocator = identities[(child_index, DEVICE_AICPU)]
            entries.append(
                _EndpointTopologyEntry(device_path, DEVICE_AICORE, node_identity, aicore_nonce, aicore_allocator)
            )
            entries.append(
                _EndpointTopologyEntry(device_path, DEVICE_AICPU, node_identity, aicpu_nonce, aicpu_allocator)
            )

    def _ensure_local_device_endpoint_identities(
        self,
    ) -> dict[tuple[int, EndpointDeployment], tuple[bytes, bool]]:
        device_ids = tuple(self._config.get("device_ids", ()))
        for index in range(len(device_ids)):
            for deployment, has_allocator in ((DEVICE_AICPU, True), (DEVICE_AICORE, False)):
                key = (index, deployment)
                if key not in self._device_endpoint_identities:
                    self._device_endpoint_identities[key] = (mint_owner_instance_id(), has_allocator)
        return self._device_endpoint_identities

    def _freeze_subtree_device_endpoint_identities(self) -> None:
        if int(self.level) == 3:
            self._ensure_local_device_endpoint_identities()
            return
        for child in self._next_level_workers:
            child._freeze_subtree_device_endpoint_identities()

    def _endpoint_topology_sort_key(self, entry: _EndpointTopologyEntry, root_level: int):
        deployment_order = {HOST_CPU: 0, DEVICE_AICORE: 1, DEVICE_AICPU: 2}
        return (parse_endpoint_path(entry.path, root_level=root_level).sort_key, deployment_order[entry.deployment])

    def _observe_mpi_sessions(self) -> None:
        with self._hierarchical_start_cv:
            session = self._mpi_direct_session
            if session is None or session.retired:
                return
            epoch = session.session_epoch
        closed, failure, unavailable = session.hub.session_snapshot()
        with self._scheduler_admission_lock, self._hierarchical_start_cv:
            if self._mpi_direct_session is not session or session.session_epoch != epoch or session.retired:
                return
            unavailable = session.unavailable_workers | frozenset(unavailable)
            failure = session.failure or failure
            if (closed, failure, unavailable) == (False, session.failure, session.unavailable_workers):
                return
            session.retired = bool(closed)
            session.failure = str(failure)
            session.unavailable_workers = unavailable
            if closed or failure:
                session.active = False
            session.session_epoch += 1
            self._invalidate_endpoint_registry()
            self._hierarchical_start_cv.notify_all()

    def _retire_mpi_direct_session_locked(self) -> None:
        """The caller holds the lifecycle condition lock."""
        session = self._mpi_direct_session
        if session is not None and not session.retired:
            session.retired = True
            session.active = False
            if not session.failure:
                session.session_epoch += 1
            self._invalidate_endpoint_registry()

    def _get_endpoint_registry(self) -> EndpointRegistry:
        self._require_ready_for_region_planning("_get_endpoint_registry")
        self._observe_mpi_sessions()
        with self._hierarchical_start_cv:
            if self._endpoint_registry is None:
                self._endpoint_registry = EndpointRegistry.from_snapshot(
                    self._endpoint_topology_snapshot(), registry_epoch=self._endpoint_registry_epoch
                )
            return self._endpoint_registry

    def _validate_endpoint_registry(self, registry: EndpointRegistry, members: Sequence[EndpointRecord]) -> None:
        self._observe_mpi_sessions()
        with self._hierarchical_start_cv:
            if (registry.session_instance_id, registry.registry_epoch) != (
                self._owner_instance_id,
                self._endpoint_registry_epoch,
            ):
                raise EndpointResolveError(EndpointResolveReason.REGISTRY_MISMATCH, "stale endpoint registry")
            registry.require_mpi_sessions_available(members)
            session = self._mpi_direct_session
            root_path = _format_worker_path(int(self.level))
            specs = {spec.worker_id: spec for spec in self._mpi_direct_worker_specs}
            rank_paths = {
                _format_worker_path(spec.level, parent_path=root_path, index=spec.worker_id) for spec in specs.values()
            }
            for member in members:
                view = registry.mpi_session_for_endpoint(member)
                rank_path = "/".join(member.path.split("/", 2)[:2])
                if view is None:
                    if rank_path in rank_paths:
                        raise EndpointResolveError(EndpointResolveReason.MPI_SESSION_UNAVAILABLE, "missing MPI view")
                    continue
                spec = specs.get(view.worker_id)
                if (
                    session is None
                    or spec is None
                    or not session.active
                    or session.retired
                    or session.failure
                    or spec.worker_id in session.unavailable_workers
                    or view
                    != MpiSessionView(
                        root_path, session.session_id, session.session_epoch, spec.rank, spec.worker_id, True
                    )
                ):
                    raise EndpointResolveError(EndpointResolveReason.MPI_SESSION_UNAVAILABLE, "stale MPI session view")

    def _plan_current_region(
        self, registry: EndpointRegistry, resolved: ResolvedRegionSpec, layout: RegionLayoutSpec
    ) -> BackendPlan | UnsupportedRegionPlan:
        self._validate_endpoint_registry(registry, resolved.members)
        plan = BackendResolver(registry, self._get_region_access_service(), self._supports_host_counter_map).plan(
            resolved, layout
        )
        self._validate_endpoint_registry(registry, resolved.members)
        return plan

    def _supports_host_counter_map(self, provider_path: str) -> bool:
        try:
            _, device_id, platform = _resolve_delegated_provider_route(self, provider_path)
        except MaterializationRefusal:
            return False
        if platform in ("a2a3sim", "a5sim"):
            return True
        return platform in ("a2a3", "a5") and _worker_host_counter_map_supported(device_id)

    def _get_region_access_service(self) -> RegionAccessService:
        service = self._region_access_service
        if service is None:
            service = DefaultRegionAccessService()
            self._region_access_service = service
        return service

    def _resolve_region_spec(self, members, topology: SingleOwner):
        self._require_ready_for_region_planning("_resolve_region_spec")
        with self._operation_lease("_resolve_region_spec"):
            return self._get_endpoint_registry().resolve_region_spec(members, topology)

    def _plan_region(
        self, members, topology: SingleOwner, layout_summary: RegionLayoutSpec
    ) -> BackendPlan | UnsupportedRegionPlan:
        self._require_ready_for_region_planning("_plan_region")
        with self._operation_lease("_plan_region"):
            registry = self._get_endpoint_registry()
            resolved = registry.resolve_region_spec(members, topology)
            return self._plan_current_region(registry, resolved, layout_summary)

    def _materialize_region_instance(
        self, members, topology: SingleOwner, layout_summary: RegionLayoutSpec
    ) -> RegionInstance:
        self._require_ready_for_region_planning("_materialize_region_instance")
        with (
            self._operation_lease("_materialize_region_instance"),
            self._control_admission("materialize_region_instance"),
        ):
            registry = self._get_endpoint_registry()
            resolved = registry.resolve_region_spec(members, topology)
            plan = self._plan_current_region(registry, resolved, layout_summary)
            return materialize_region_instance(
                MaterializationContext(worker=self, registry=registry, plan=plan, layout=layout_summary)
            )

    def _admitted_worker_chip_region_context(
        self, worker_id: int, payload_bytes: int, counter_bytes: int
    ) -> MaterializationContext:
        worker_id = int(worker_id)
        root_path = _format_worker_path(int(self.level))
        provider_path = _format_worker_path(2, parent_path=root_path, index=worker_id)
        provider = at(provider_path, DEVICE_AICPU)
        layout = RegionLayoutSpec(payload_bytes=int(payload_bytes), counter_bytes=int(counter_bytes))
        members = (at(root_path, HOST_CPU), provider)
        topology = SingleOwner(provider=provider)
        registry = self._get_endpoint_registry()
        resolved = registry.resolve_region_spec(members, topology)
        plan = self._plan_current_region(registry, resolved, layout)
        ctx = MaterializationContext(worker=self, registry=registry, plan=plan, layout=layout)
        validate_single_owner_region_shape(ctx)
        return ctx

    def _project_admitted_worker_chip_region_spec(
        self, worker_id: int, payload_bytes: int, counter_bytes: int
    ) -> RegionAllocationSpec:
        ctx = self._admitted_worker_chip_region_context(int(worker_id), int(payload_bytes), int(counter_bytes))
        return project_region_allocation_spec(ctx.plan, ctx.layout)

    def child(self, key: str | WorkerTopology) -> WorkerRef:
        """Select a direct child by name or by node in this Worker's topology."""
        return child_ref(self, self.topology, key)

    def _require_application_root(self) -> None:
        if self._root_pid != os.getpid():
            raise RuntimeError("Registration and submission require the application root in its owning process")

    def _check_scope_open(self) -> None:
        self._require_application_root()
        with self._hierarchical_start_cv:
            self._wait_out_init_locked("child")

    def _register_scoped(self, scope, target, *, kind, level, children, disable_pgo):
        selected = target.chip if self.level == 2 and isinstance(target, _LocalProgram) else target
        kind, targets = select_targets(self, scope, selected, kind=kind, level=level, children=children)
        if self.level == 2:
            return self._register_direct(target, disable_pgo=disable_pgo)
        registration = Registration.create(
            self,
            scope,
            kind,
            targets,
            target,
            targeted=children is not None or scope.kind == "sub",
            disable_pgo=disable_pgo,
        )
        return self._acquire_registration(registration)

    def _install_subtree(self, token: bytes, payload: bytes, *, received_at: float) -> CallableHandle:
        registration, deadline = Registration.receive(self, payload, received_at=received_at)
        try:
            return self._acquire_registration(registration, deadline=deadline)
        except BaseException as error:
            # The parent's compensating release names the loan even when no handle was returned.
            with self._registry_lock:
                if registration.program.digest in self._uncertain_hashids:
                    self._failed_subtree_installs[token] = str(error)
            raise

    def _unregister_subtree(self, token: bytes, handle: CallableHandle | None) -> None:
        if handle is not None:
            self._unregister_scoped(self.topology, handle, strict=True)
        elif token in self._failed_subtree_installs:
            raise RuntimeError(f"REGISTER_CLEANUP_UNCERTAIN: {self._failed_subtree_installs.pop(token)}")

    def _acquire_registration(self, registration: Registration, *, deadline: float | None = None) -> CallableHandle:
        def reserve():
            with self._registry_lock:
                handle, _ = self._install_registration_locked(registration.program, grant=registration)
                return handle

        with self._hierarchical_start_cv:
            self._wait_out_init_locked("register")
            if self._lifecycle is _Lifecycle.NEW:
                return reserve()
        if registration.root_only:
            with self._operation_lease("register"):
                return reserve()
        with self._operation_lease("register"), self._registration_transaction(registration.program):
            handle = reserve()
            try:
                registration.publish(self, deadline=deadline)
            except BaseException:
                with self._registry_lock:
                    self._release_handle_locked(handle)
                raise
            return handle

    def _registration_for(self, handle: CallableHandle) -> Registration | None:
        token = self._borrowed_handles.get(handle._handle_id, handle._handle_id)
        return self._scoped_handles.get(token)

    def _unregister_scoped(self, scope: WorkerTopology | None, handle: CallableHandle, *, strict: bool = False) -> None:
        if not isinstance(handle, CallableHandle):
            raise TypeError("Worker.unregister expects a CallableHandle returned by Worker.register")

        def consume(*, pending: bool):
            with self._registry_lock:
                token, _, state = self._coerce_handle_state(handle)
                grant = self._scoped_handles[token]
                if grant.scope is not scope:
                    raise ValueError("only the original registration scope can unregister this handle")
                if any(
                    token in run._resources.callable_handle_ids
                    for run in itertools.chain(self._accepted_run_handles, self._abandoned_run_handles)
                ):
                    raise RuntimeError("Worker.unregister: callable is referenced by an unretired run")
                if pending:
                    # Purely forwarded programs all have slot -1, so fence the release by digest.
                    self._pending_unregister_hashids.add(state.digest)
                    self._live_handles.pop(token)
                else:
                    self._release_handle_locked(handle)
                return grant

        with self._hierarchical_start_cv:
            self._wait_out_init_locked("unregister")
            if self._lifecycle is _Lifecycle.NEW:
                grant = consume(pending=False)
                return
            registration = self._registration_for(handle)
        if registration is not None and registration.root_only:
            with self._operation_lease("unregister"), self._hierarchical_start_cv:
                grant = consume(pending=False)
            return
        with self._operation_lease("unregister"), self._registration_transaction(handle, unregister=True):
            pending = handle.target_namespace == "LOCAL_PYTHON"
            with self._hierarchical_start_cv:
                grant = consume(pending=pending)
            try:
                grant.release(self, strict=strict)
            finally:
                if pending:
                    with self._registry_lock:
                        self._pending_unregister_hashids.discard(handle.digest)
                        self._release_handle_locked(handle)

    def register(
        self,
        target,
        *,
        kind: str | None = None,
        level: int | None = None,
        children: Sequence[WorkerRef | WorkerTopology] | None = None,
        disable_pgo: bool = False,
    ) -> CallableHandle:
        """Register a program in this subtree and return an independently owned handle.

        Chip programs default to all L2s. Python orchestrations select this
        scheduler and sub programs select its direct CPU pool. Select an
        absolute level or an exact list of child references or topology nodes.
        On a declared tree, only a root-only orchestration may capture a closure.
        Child schedulers import a module-level function on either transport.

        On host_build_graph, ``disable_pgo=True`` opts a ChipCallable out of
        Calendar PGO for A5 (including simulation) or A6 L2. The option is
        part of the callable identity. Worker-level opt-out applies to all
        registrations.
        """
        return self._register_scoped(
            self.topology, target, kind=kind, level=level, children=children, disable_pgo=disable_pgo
        )

    def _register_direct(self, target, *, disable_pgo=False) -> CallableHandle:
        program = target if isinstance(target, _LocalProgram) else None
        if program is not None:
            if self.level != 2:
                raise TypeError("a program with run-local allocations requires a direct L2 Worker")
            target = program.chip
        reg = _build_callable_registration(self, target, disable_pgo=disable_pgo)
        reg.local_program = program

        # L2 installs a NEW registration while holding the lifecycle lock, so
        # init cannot start and finish its pre-warm snapshot between the epoch
        # check and registry publication. A post-start registration always goes
        # through the READY-only lease; it never falls back to NEW semantics if
        # close claims the epoch after this check.
        with self._hierarchical_start_cv:
            self._wait_out_init_locked("register")
            if self._lifecycle is _Lifecycle.NEW:
                with self._registry_lock:
                    handle, _is_new = self._install_registration_locked(reg)
                return handle
        with self._operation_lease("register"), self._callable_transaction_lock(reg.digest):
            return self._post_start_register_l2(reg, reg.target)

    def _registration_transaction(self, program: _CallableRegistration | CallableHandle, *, unregister=False):
        if program.target_namespace == "LOCAL_PYTHON" and self._python_unregister_pending(program.digest):
            if unregister:
                raise KeyError("UNREGISTER_TOMBSTONE_ACTIVE: callable handle already pending unregister")
            raise RuntimeError(f"REGISTER_TOMBSTONE_ACTIVE: {program.hashid}")
        return self._callable_transaction_lock(program.digest)

    def _python_unregister_pending(self, digest: bytes) -> bool:
        # A busy Python child can be waiting for the caller. Reject competing
        # mutations before waiting for the unregister control to return.
        with self._registry_lock:
            return digest in self._pending_unregister_hashids

    def _callable_transaction_lock(self, digest: bytes):
        # PREPARE, COMMIT, rollback and unregister share the peer's digest entry.
        with self._registry_lock:
            return self._callable_transaction_locks.setdefault(digest, threading.Lock())

    def _post_start_register_l2(self, reg: _CallableRegistration, target: ChipCallable) -> CallableHandle:
        """Publish a post-READY L2 registration and pre-warm its device slot, so
        the very first ``run(handle, …)`` is a clean cache hit.

        Caller holds the operation lease and the digest's transaction lock.
        Repeated registrations can reuse the slot once the native registration
        succeeds or retry after the failed handle has been rolled back.
        """
        with self._registry_lock:
            handle, is_new = self._install_registration_locked(reg)
        if not is_new:
            return handle
        assert self._chip_worker is not None
        with self._registry_lock:
            slot_id = self._identity_registry[handle.digest].slot_id
        try:
            self._chip_worker.register_callable(slot_id, target)
        except Exception:
            with self._registry_lock:
                self._release_handle_locked(handle)
            raise
        return handle

    def _first_subworker_slot(self) -> int:
        return max(self._next_level_worker_id_count, len(self._config.get("device_ids", ())))

    def _subworker_slot(self, worker_id: int) -> int:
        """Translate at the native boundary, after the parent has allocated its compute children."""
        if worker_id not in self._subworker_indices:
            raise ValueError(f"unknown SubWorker ID {worker_id}")
        return self._first_subworker_slot() + self._subworker_indices[worker_id]

    def _allocate_cid(self) -> int:
        """Return the smallest unused cid in [0, MAX_REGISTERED_CALLABLE_IDS).

        Caller must hold ``_registry_lock``. Walks the integers in order so
        an ``unregister(handle)`` followed by a fresh ``register`` reuses K
        instead of colliding with an existing entry — ``len(registry)``
        would silently overwrite the next gap-after-the-hole.
        """
        for i in range(MAX_REGISTERED_CALLABLE_IDS):
            if i not in self._callable_registry:
                return i
        # The AICPU side keeps a fixed-size orch_so_table_ keyed by cid;
        # raise here so the failure surfaces at register-time with a
        # protocol-aware message, not later from
        # DeviceRunner::register_callable with a generic
        # "out of range" log.
        raise RuntimeError(
            "Worker.register: callable capacity exhausted "
            f"(MAX_REGISTERED_CALLABLE_IDS={MAX_REGISTERED_CALLABLE_IDS}); "
            "unregister unused callables before registering more"
        )

    def _isolate_chip_cleanup(self, digest: bytes, scheduler_ids: tuple[int, ...]) -> BaseException | None:
        """Finish publishing the isolation before propagating an interrupt."""
        interrupted = None
        while True:
            try:
                with self._registry_lock:
                    self._uncertain_hashids.add(digest)
                if scheduler_ids:
                    # A dispatcher can look up any inherited chip. Exclude its
                    # subtree from tasks, but keep it reachable for cleanup.
                    with self._scheduler_admission_lock, self._hierarchical_start_cv:
                        session = self._mpi_direct_session
                        if session is None:
                            self._unavailable_scheduler_children.update(scheduler_ids)
                        else:
                            session.unavailable_workers |= frozenset(scheduler_ids)
                            session.session_epoch += 1
                            self._invalidate_endpoint_registry()
                return interrupted
            except (KeyboardInterrupt, SystemExit) as exc:
                # Retry only local state publication, never a child decrement.
                if interrupted is None:
                    interrupted = exc

    def _coerce_handle_state(self, handle_or_slot) -> tuple[int, bytes, _CallableIdentityState]:
        if isinstance(handle_or_slot, CallableHandle):
            if handle_or_slot._handle_id in self._borrowed_handles:
                raise ValueError("cannot unregister a borrowed CallableHandle")
            state = self._resolve_handle_locked(handle_or_slot)
            return handle_or_slot._handle_id, state.digest, state
        raise TypeError("Worker.unregister expects a CallableHandle returned by Worker.register")

    def _pre_start_unregister_if_needed(self, handle_or_slot) -> bool:
        with self._hierarchical_start_cv:
            self._wait_out_init_locked("unregister")
            if self._lifecycle is not _Lifecycle.NEW:
                return False
            with self._registry_lock:
                self._coerce_handle_state(handle_or_slot)
                self._release_handle_locked(handle_or_slot)
            return True

    def unregister(self, handle_or_slot) -> None:
        """Drop a ``CallableHandle`` from the registry and propagate cleanup.

        Symmetric to ``Worker.register`` for the dynamic post-init path.
        The target-local resources become reusable for the next
        ``register`` call — the only practical way to keep a long-running worker under the
        ``MAX_REGISTERED_CALLABLE_IDS`` ceiling when JIT or plugin code
        churns through callables.

        At L2, current-context refusal precedes handle/ref-count mutation and
        leaves the registration valid for retry in the required context.

        A failed chip release consumes this handle and reports a warning.
        Unconfirmed cleanup blocks the digest and the affected scheduler
        children until the Worker is closed and rebuilt.

        The last L2 registration remains valid while an ordinary run or prepared
        submission retains its use. Retry after safe retirement; physical device
        completion alone does not release the registration use.

        Raises:
          KeyError: handle was never registered.
          RuntimeError: the last registration still has an unretired use.
        """
        self._require_application_root()
        if self.level >= 3:
            self._unregister_scoped(self.topology, handle_or_slot)
        else:
            self._unregister_direct(handle_or_slot)

    def _unregister_direct(self, handle_or_slot) -> None:
        if self._pre_start_unregister_if_needed(handle_or_slot):
            return
        # Every post-start path takes the READY-only lease before touching the
        # registry. The lease rechecks lifecycle after the pre-start decision,
        # so a close claim in between rejects the operation rather than changing
        # it into a registry-only mutation on a CLOSED worker.
        with self._operation_lease("unregister"):
            if not isinstance(handle_or_slot, CallableHandle):
                raise TypeError("Worker.unregister expects a CallableHandle returned by Worker.register")
            with self._callable_transaction_lock(handle_or_slot.digest), self._registry_lock:
                _, _, state = self._coerce_handle_state(handle_or_slot)
                if state.ref_count == 1:
                    cid = state.slot_id
                    if cid in self._chip_run_callable_ids.values():
                        raise RuntimeError("Worker.unregister: callable is referenced by an unretired L2 use")
                    assert self._chip_worker is not None
                    self._chip_worker.unregister_callable(cid)
                self._release_handle_locked(handle_or_slot)

    def _broadcast_import_release(self, identity: CanonicalIdentity) -> str | None:
        """Ask local children to drop cached shared-memory imports.
        Orchestration children must confirm eviction before the owner can
        forget its handle. The following policy applies to compute leaves only.

        Return a best-effort warning for the caller to emit after releasing
        ownership. A diagnostic handler may reenter release_buffer().
        """
        if self._worker is None or self._mpi_direct_session is not None:
            return
        errors = []
        unconfirmed = False
        digest = _pack_identity_wire(identity)
        for pool in (WorkerType.NEXT_LEVEL, WorkerType.SUB):
            results = self._worker.broadcast_control_all(
                pool, _CTRL_IMPORT_RELEASE, None, digest, timeout_s=self._py_control_timeout_s
            )
            for result in results:
                if not result.ok:
                    slot = result.worker_id
                    worker_id = (
                        self._subworker_ids[slot - self._first_subworker_slot()]
                        if pool == WorkerType.SUB
                        else self._next_level_id(slot)
                    )
                    errors.append(f"{pool.name}[{worker_id}]: {result.error_message}")
                    if pool == WorkerType.NEXT_LEVEL and self.level >= 4:
                        unconfirmed = True
        if unconfirmed:
            raise RuntimeError(
                f"Child did not confirm Host import release: {', '.join(errors)}. "
                "After a mailbox timeout, close and recreate the Worker."
            )
        if errors:
            return (
                f"Worker.release_buffer(identity={identity}): {len(errors)} children reported errors "
                f"(continuing best-effort). First error: {errors[0]}"
            )
        return None

    def _release_import_recursive(self, identity: CanonicalIdentity) -> str | None:
        """Drop ``identity`` from this Worker's own same-process caches, then forward one
        more hop down this Worker's own children, since a NEXT_LEVEL child may itself have
        materialized ``identity`` further down its own tree (chip/SUB leaves, or its own
        NEXT_LEVEL children in turn).

        A forwarding handle can exist even when this endpoint never read the backing.
        """
        if self._chip_import_registry is not None:
            self._chip_import_registry.unregister(identity)
        if self._host_import_registry is not None:
            self._host_import_registry.unregister(identity)
        self._reexport_by_source.pop(identity, None)
        return self._broadcast_import_release(identity)

    def _attach_local_worker(self, worker: Worker) -> int:
        worker_id = self._allocate_next_level_worker_id()
        worker._topology_parent = self
        worker._topology_worker_id = worker_id
        self._next_level_workers.append(worker)
        self._next_level_worker_ids.append(worker_id)
        return worker_id

    def _assign_shm_namespace(self, used_prefixes: set[str] | None = None) -> set[str]:
        """Assign one root-visible mailbox token to every Worker in this tree."""
        if used_prefixes is None:
            used_prefixes = set()
            shm_dir = "/dev/shm"
            if os.path.isdir(shm_dir):
                for entry in os.scandir(shm_dir):
                    if entry.name.startswith("sp-") and len(entry.name) >= 12:
                        used_prefixes.add(entry.name[3:11])
        while True:
            token = uuid.uuid4().hex
            if token[:8] not in used_prefixes:
                break
        used_prefixes.add(token[:8])
        self._shm_token = token
        tokens = {self._shm_token}
        for child in self._next_level_workers:
            tokens.update(child._assign_shm_namespace(used_prefixes))
        self._shm_tree_tokens = tokens
        return tokens

    # ------------------------------------------------------------------
    # init — auto-discovery
    # ------------------------------------------------------------------

    def _burn_buffer_identity(self) -> CanonicalIdentity:
        return self._buffer_identity_allocator.burn_identity()

    def init(  # noqa: PLR0912, PLR0915
        self,
        runtime_env: RuntimeEnv | None = None,
        *,
        _startup_deadline: float | None = None,
        borrowed_context_generation: int | None = None,
    ) -> None:
        """Initialize the worker and bring its whole subtree to READY.

        For an L3+ worker ``init`` is the single startup submission point: it
        starts every local child (sub / chip / next-level), waits for the whole
        subtree — recursively, for L4+ — to publish INIT_READY, activates any
        Direct MPI endpoints, starts the C++ scheduler, and only then publishes
        READY in one atomic commit. It returns with the tree ready to run, or
        raises after a bounded rollback that reaps local children, including
        exec-mode chips, best-effort. A child wedged in native code past the
        deadline may be left behind (see the deferred un-reaped-child / nested-shm items).
        ``run`` / ``create_buffer`` / the remote register/memory APIs never
        trigger startup.

        Args:
            runtime_env: Ring capacities are fixed at startup for this worker
                and its chip descendants.
                For independent MPI launches, match all supplied settings in
                each device-owning executor rank before launch.
            borrowed_context_generation: Direct onboard L2 only. Nonzero caller-managed
                generation for the current RTS context. The caller keeps that context alive;
                close releases runtime resources without resetting the caller's device.
            _startup_deadline: Internal. Absolute ``time.monotonic()`` deadline
                inherited from a parent's startup epoch so a recursive descendant
                consumes the parent's remaining budget instead of restarting the
                timeout. ``None`` starts a fresh epoch.
        """
        init_options = {}
        if borrowed_context_generation is not None:
            if self.level != 2:
                raise ValueError("borrowed_context_generation requires a direct L2 Worker")
            if self._config["platform"].endswith("sim"):
                raise ValueError("borrowed initialization requires an onboard platform")
            init_options["borrowed_context_generation"] = _nonzero_uint64(
                borrowed_context_generation, "borrowed_context_generation"
            )
        if runtime_env is not None:
            snapshot = RuntimeEnv(runtime_env)
            snapshot.validate()
            runtime_env = snapshot
        if self._owned_mpi_launch is not None and self._topology_parent is not None:
            raise ValueError("an automatic MPI job must be started by its root Worker")
        # Claim the startup epoch atomically: NEW -> INITIALIZING under the
        # lifecycle lock so a concurrent init / register / close observes one
        # linear transition and never a half-built Worker. Every level claims the
        # epoch so two concurrent init() calls serialize on it; an L2 worker
        # still inits synchronously in-process, with no child barrier.
        with self._hierarchical_start_cv:
            if self._lifecycle is _Lifecycle.INITIALIZING:
                raise RuntimeError("Worker.init() is already in progress")
            if self._lifecycle is _Lifecycle.READY:
                raise RuntimeError("Worker already initialized")
            if self._lifecycle is _Lifecycle.FAILED:
                raise RuntimeError("Worker startup failed; close this Worker and create a new one")
            if self._lifecycle is _Lifecycle.CLOSED:
                # CLOSED is a permanent admission fence: a closed worker (even one
                # whose private teardown is still finishing) is never revived by a
                # concurrent init().
                raise RuntimeError("Worker is closed; create a new Worker")
            if self._topology_parent is not None and _startup_deadline is None:
                raise RuntimeError("Worker.init(): a Worker attached as a child is initialized by its parent")
            own_deadline = _monotonic() + self._startup_timeout_s
            if self._use_default_l3_mpi and self._mpi_direct_session is None and _startup_deadline is None:
                self._configure_owned_mpi_locked()
            if self._owned_mpi_launch is not None:
                self._owned_mpi_launch.check_startup_capabilities()
                assert self._mpi_direct_session is not None
                self._mpi_direct_session.topology = self._owned_mpi_launch.set_runtime_env(runtime_env)
            self._runtime_env = runtime_env
            self._startup_error = None
            self._init_owner_thread = threading.current_thread()
            self._cancel_token = False
            if _startup_deadline is None or not self._shm_token:
                self._assign_shm_namespace()
            if bytes(self._buffer_identity_allocator.owner_instance_id) != self._owner_instance_id:
                raise RuntimeError("Worker buffer identity allocator is not bound to the HOST owner nonce")
            self._lifecycle = _Lifecycle.INITIALIZING
            self._is_startup_root = _startup_deadline is None
            self._startup_deadline = own_deadline if _startup_deadline is None else min(_startup_deadline, own_deadline)
            self._hierarchical_start_cv.notify_all()

        group_directory = None
        try:
            if _monotonic() >= self._startup_deadline:
                raise RuntimeError("Worker startup deadline exceeded before initialization")
            if self.level == 2:
                self._init_level2(**init_options)
            elif self.level >= 3:
                self._init_hierarchical()
                if self._config.get("device_ids"):
                    from simpler_setup.platform_info import DEVICE_GROUP_PLATFORMS  # noqa: PLC0415

                    if self._config["platform"] in DEVICE_GROUP_PLATFORMS:
                        group_directory = tempfile.TemporaryDirectory(prefix="simpler-device-group-")
                if group_directory is None:
                    self._start_hierarchical()
                else:
                    self._start_hierarchical(group_directory.name)
            else:
                raise ValueError(f"Worker: level {self.level} not supported")
            # Atomic READY commit inside the exception boundary: publish the
            # single lifecycle state so no thread ever observes a started
            # hierarchy while the worker is not yet READY.
            self._observe_mpi_sessions()
            with self._hierarchical_start_cv:
                session = self._mpi_direct_session
                if session is not None and (
                    not session.active or session.retired or session.failure or session.unavailable_workers
                ):
                    raise InitCancelled("Direct MPI session is unavailable before READY")
                # The root deadline covers every descendant. Check it while
                # holding the same lifecycle lock that publishes READY.
                if _monotonic() >= self._startup_deadline:
                    raise RuntimeError("Worker startup deadline exceeded before READY")
                if self._cancel_token:
                    raise InitCancelled("init cancelled by close() before READY commit")
                self._device_group_directory = group_directory
                group_directory = None
                self._lifecycle = _Lifecycle.READY
                self._hierarchical_start_cv.notify_all()
        except BaseException as exc:
            # Any unwind (init failure or KeyboardInterrupt) rolls back through
            # one path: capture the original cause first (so a cleanup error
            # cannot overwrite it and every waiter sees the same reason), roll
            # back, commit FAILED even if rollback raises, then surface.
            with self._hierarchical_start_cv:
                if self._startup_error is None:
                    self._startup_error = exc
            try:
                self._cleanup_partial_init()
            finally:
                # _start_hierarchical() quiesces the process-owned log writer
                # before its first fork. If anything fails before the normal
                # post-fork restart, restore that process-global service after
                # rollback; otherwise this failed Worker silently disables logs
                # from unrelated Workers and callers in the same parent.
                if self.level >= 3:
                    try:
                        _start_host_log_writer()
                    except BaseException as log_restore_error:  # noqa: BLE001 -- preserve the startup cause
                        with contextlib.suppress(BaseException):
                            sys.stderr.write(
                                f"[worker pid={os.getpid()}] WARN: failed to restore host-log writer after "
                                f"startup rollback: {log_restore_error}\n"
                            )
                with self._hierarchical_start_cv:
                    # Only an INITIALIZING epoch commits FAILED. FAILED is only
                    # written by the init thread. CLOSED is absorbing.
                    if self._lifecycle is _Lifecycle.INITIALIZING:
                        self._lifecycle = _Lifecycle.FAILED
                    self._hierarchical_start_cv.notify_all()
            raise
        finally:
            if group_directory is not None:
                # On partial startup the children are reaped before removing their directory.
                group_directory.cleanup()

    def _validated_workspace_budget(self, platform: str) -> int:
        """Resolve this Worker's workspace budget, or refuse the request.

        Absent is the default and changes nothing. A present value is checked
        here — where the platform and the route are both known — rather than at
        construction, so an unsupported combination fails before the ChipWorker
        and its device attach exist.
        """
        if "workspace_budget_bytes" not in self._config:
            return 0
        budget = int(self._config["workspace_budget_bytes"])
        if budget <= 0:
            raise ValueError(f"workspace_budget_bytes must be a positive byte count, got {budget}")
        # Below one base alignment no region can be served, so the budget could
        # only ever refuse every request.
        if budget < _WORKSPACE_MIN_BUDGET_BYTES:
            raise ValueError(
                f"workspace_budget_bytes must be at least {_WORKSPACE_MIN_BUDGET_BYTES} bytes, got {budget}"
            )
        if str(platform).endswith("sim"):
            raise ValueError(
                f"workspace_budget_bytes is not supported on platform {platform!r}: "
                "the simulation backend manages no device workspace"
            )
        return budget

    def _check_workspace_live(self) -> None:
        """Refuse a protected teardown while workspace still has a drainable consumer.

        Driven on its own, before the pre-transport batch is registered, because
        ``CleanupJournal.drive`` continues past a failing entry: an entry that
        merely sorts first would not stop the owner Buffers from being released.

        In-process level 2 only: this reads ``self._chip_worker``, and a Worker
        whose chips are forked children has none. Those children own the same
        four regions and close them inside their own process; no report crosses
        the fork.

        Three outcomes, and the two failures are not the same. ``disabled``
        means the four regions have no owner on this context, which protects
        nothing. ``unavailable`` means they *are* owned and their accounting
        could not be read — treating that as ``disabled`` would release the
        Buffers a live consumer may still be reading, so it refuses instead. A
        context that never published a block has no ownership fact to protect
        and is exempt on that fact alone.
        """
        cw = self._chip_worker
        if cw is None:
            return
        status, report = cw.workspace_report()
        if status == "disabled":
            return
        if status == "unavailable":
            raise RuntimeError(
                "workspace: a budget is enabled but its accounting could not be read; "
                "refusing to release owner Buffers while its consumers are unknown"
            )
        if not report["blocks_published"]:
            return
        if report["live_blocked"]:
            raise RuntimeError(
                f"workspace: {report['live_blocked']} run(s) still hold workspace and can still be "
                "drained; finalize those runs and close again"
            )

    def _init_level2(self, *, borrowed_context_generation: int | None = None) -> None:
        from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

        platform = self._config["platform"]
        runtime = self._config["runtime"]
        device_id = self._config.get("device_id", 0)

        builder = RuntimeBuilder(platform)
        binaries = builder.get_binaries(runtime)

        # This is the one route whose teardown can be fenced before the public
        # Buffer release (see _check_workspace_live), so it is the one route the
        # budget is supported on. Validated here, before the ChipWorker exists.
        workspace_budget = self._validated_workspace_budget(platform)
        self._chip_worker = _ChipWorker()
        assert self._chip_worker is not None
        if platform == "a5":
            device_id = int(device_id)
            # The binding accepts a C++ int, and native init rejects negatives before loading CANN.
            if 0 <= device_id < (1 << 31):
                global _a5_l2_initialized  # noqa: PLW0603 -- CANN state persists across Worker lifetimes
                _a5_l2_initialized = True
        _initialize_chip_runtime(
            self._chip_worker,
            device_id,
            binaries,
            runtime_env=self._runtime_env,
            collect_across_runs=bool(self._config.get("collect_across_runs", False)),
            workspace_budget_bytes=workspace_budget,
            automatic_admission=platform in ("a2a3", "a5", "a6"),
            borrowed_context_generation=borrowed_context_generation,
            disable_pgo=self._disable_pgo,
        )

        # Pre-warm any registered ChipCallable so the first run(handle, …)
        # does not pay the H2D upload cost.
        for cid, target in self._callable_registry.items():
            if isinstance(target, ChipCallable):
                self._registration_remaining(self._startup_deadline)
                self._chip_worker.register_callable(cid, target)

    def _uses_exec_chip(self) -> bool:
        return (
            _a5_l2_initialized
            and self._is_startup_root
            and self._config.get("platform") == "a5"
            and self._config.get("runtime") == "tensormap_and_ringbuffer"
            and bool(self._config.get("device_ids"))
        )

    def _init_hierarchical(self) -> None:
        device_ids = self._config.get("device_ids", [])
        n_sub = len(self._subworker_ids)
        heap_ring_size = self._config.get("heap_ring_size", None)

        # A chip child owns its own ChipWorker, and this process
        # has no way to ask that child whether its workspace still has a
        # drainable consumer before it broadcasts SHUTDOWN and reaps it. Without
        # that question the budget's teardown protection does not exist on this
        # route, so asking for it fails instead of running unprotected.
        if "workspace_budget_bytes" in self._config:
            raise ValueError(
                "workspace_budget_bytes is only supported on a same-process level-2 Worker; "
                "this Worker owns chip children, whose workspace cannot be checked before shutdown"
            )

        # 1. Allocate sub-worker mailboxes: a control frame, the request frames,
        #    and one run-state entry per run this Worker could ever ask a child to
        #    hold plus the hand-offs in flight. Sized from the request rather than
        #    from a grant — the grant is published by a child that does not exist
        #    until the fork below, and it is never above what was asked for, so
        #    the region a request sizes always reaches it. Only the entry table
        #    grows with the grant, so a deeper context costs a few hundred bytes
        #    per run rather than another 64 KiB frame.
        #
        #    Resolved here rather than at construction because the request a
        #    self-sizing Worker carries is the identity directory, and whether
        #    this Worker sizes itself depends on a role — root of its own
        #    startup or not — that `init()` is what decides. One source of truth
        #    for the two numbers: the region is sized to the count the children
        #    are asked for, which is what keeps "a grant can never exceed the
        #    request" true.
        local_sub_count = 0 if self._mpi_subworker_specs else n_sub
        if local_sub_count or device_ids or self._next_level_workers:
            self._mailbox_granted_sets = self._chip_directory_size()
            mailbox_bytes = mailbox_size(self._mailbox_granted_sets)
        else:
            mailbox_bytes = 0
        for i in range(local_sub_count):
            shm = SharedMemory(create=True, size=mailbox_bytes, name=_shm_name(self._shm_token, f"sub-{i}"))
            assert shm.buf is not None
            _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
            self._sub_shms.append(shm)

        # 2. Prepare chip-worker config (L3 only — L4+ has Worker children instead)
        if device_ids:
            from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

            platform = self._config["platform"]
            runtime = self._config["runtime"]
            if _supports_local_host_mappings(platform, runtime):
                self._host_buffers = _HostBufferRegistry(self._registry_lock, self._buffers)
            builder = RuntimeBuilder(platform)
            binaries = builder.get_binaries(runtime)

            # Each chip child receives these paths and constructs its own ChipWorker.
            # Exec children reconstruct RuntimeBinaries from the bootstrap payload;
            # forked children inherit the object.
            self._l3_bins = binaries

            # Only chip mailboxes can have separate per-frame argument storage.
            chip_bytes, _, _ = _chip_mailbox_layout(self._mailbox_granted_sets, platform)
            for i, _dev_id in enumerate(device_ids):
                shm = SharedMemory(create=True, size=chip_bytes, name=_shm_name(self._shm_token, f"chip-{i}"))
                assert shm.buf is not None
                _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
                self._chip_shms.append(shm)

        # 3. Allocate next-level Worker child mailboxes (L4+ only).
        for i, _inner in enumerate(self._next_level_workers):
            shm = SharedMemory(create=True, size=mailbox_bytes, name=_shm_name(self._shm_token, f"next-{i}"))
            assert shm.buf is not None
            _mailbox_store_i32(_buffer_field_addr(shm.buf, _OFF_STATE), _IDLE)
            self._next_level_shms.append(shm)

        self._exec_chip = self._uses_exec_chip()
        if not self._exec_chip:
            self._worker = _Worker(self.level) if heap_ring_size is None else _Worker(self.level, int(heap_ring_size))
            return

        # File-backed heaps can be mapped at a different VA by a new chip interpreter.
        # The native Worker owns duplicate fds; temporary creator handles close here.
        from _task_interface import DEFAULT_HEAP_RING_SIZE, MAX_RING_DEPTH  # noqa: PLC0415

        heap_bytes = DEFAULT_HEAP_RING_SIZE if heap_ring_size is None else int(heap_ring_size)
        with contextlib.ExitStack() as stack:
            heap_fds = []
            if heap_bytes > 0:
                for _ in range(MAX_RING_DEPTH):
                    if hasattr(os, "memfd_create"):
                        fd = os.memfd_create("simpler-heap", os.MFD_CLOEXEC)
                        stack.callback(os.close, fd)
                    else:
                        fd = stack.enter_context(tempfile.TemporaryFile()).fileno()
                    os.ftruncate(fd, heap_bytes)
                    heap_fds.append(fd)
            self._worker = _Worker(self.level, heap_bytes, heap_fds)
        assert self._worker is not None
        self._shared_heap_files += ((self._owner_instance_id, os.getpid(), tuple(self._worker._shared_heap_fds())),)

    def _record_chip_pid(self, pid: int) -> None:
        if pid not in self._chip_pids:
            self._chip_pids.append(pid)
            if self._config.get("platform") == "a2a3":
                self._child_reap_timeouts[pid] = a2a3_cleanup_timeout_s()
        if self._is_startup_root:
            self._startup_group_leader_pids.add(pid)

    def _has_local_a2a3_chip(self) -> bool:
        if self._config.get("platform") == "a2a3" and self._config.get("device_ids"):
            return True
        return any(child._has_local_a2a3_chip() for child in self._next_level_workers)

    def _launch_chip_process(self, idx, dev_id, chip_log_level, deadline) -> int:
        if self._exec_chip:
            from .chip_process import launch_chip  # noqa: PLC0415

            return launch_chip(self, idx, dev_id, chip_log_level, deadline)
        return os.fork()

    def _start_hierarchical(self, group_directory: str | None = None) -> None:  # noqa: PLR0912, PLR0915 -- local fork loops and remote activation share one startup deadline
        """Start every local child, await the subtree, register endpoints, start the scheduler.

        Called by init(), which owns the lifecycle state. Repeated calls after
        the hierarchy reaches READY have no effect. Any startup failure here
        propagates to init(), whose single rollback entry (_cleanup_partial_init)
        closes the C++ Worker (if the scheduler started) and tears the whole
        epoch down. The readiness barriers raise on any child failure/exit/hang.
        """
        if self._hierarchical_started:
            return
        if self._mpi_direct_session is not None and self.level >= 4:
            self._check_mpi_controller_children()
        device_ids = tuple(self._config.get("device_ids", ()))
        deadline = self._startup_deadline
        global_nodes = self._resolved_global_nodes() if self.level >= 4 else {}

        # Seed this process's logger before the first fork: the spans its own
        # scheduler emits obey the Python logger level, and every child inherits
        # the state. Every level needs this — `init()` rejects device_ids above
        # L3, so a network1 process owns no chips yet still drives next-level Workers
        # and emits their spans. A chip child re-seeds its inherited state before
        # binding the logger copies embedded in the runtime modules it loads.
        chip_log_level = _simpler_log.get_current_config()
        _initialize_host_log(chip_log_level, defer_writer=True)

        # Bind the level word this process's host-scheduler spans lead with. The
        # C++ emit sites in Orchestrator / WorkerThread are level-agnostic — the
        # same code drives next-level children at every level above the chip — so
        # the word is a property of the process. Resolved once here and pushed, so
        # there is a single derivation rather than one on each side.
        #
        # The first binding in a process wins, because a SpanScope holds the name
        # pointer it was given. So a process that inits Workers at two levels keeps
        # the first level's word, and self._host_span_prefix is whatever is really
        # bound — never what this Worker asked for. Say so instead of letting the
        # mismatch show up as mislabelled spans much later.
        requested = _span_prefix(self.level)
        self._host_span_prefix = _set_host_span_level_prefix(requested)
        if self._host_span_prefix != requested:
            logging.getLogger("simpler").warning(
                "host-scheduler spans in this process are labelled %r, not %r: one process carries one "
                "span vocabulary and an earlier Worker bound it first",
                self._host_span_prefix,
                requested,
            )

        self._startup_reaped_pids = set()
        self._startup_ready_pids = set()
        self._startup_group_leader_pids = set()

        # Direct MPI starts SubWorker ranks through the supervisor. Only local
        # SubWorkers have a mailbox and need a fork here.
        for i, shm in enumerate(self._sub_shms):
            pid = os.fork()
            if pid == 0:
                buf = shm.buf
                assert buf is not None
                _forked_child_main(
                    buf,
                    f"sub worker {i}",
                    lambda: None,
                    lambda _, b=buf: _sub_worker_loop(b, shared_heap_files=self._shared_heap_files),
                    make_group_leader=self._is_startup_root,
                )
            else:
                self._sub_pids.append(pid)
                if self._is_startup_root:
                    self._startup_group_leader_pids.add(pid)

        # SUB children have no fallible device/runtime init, but they join the
        # same readiness contract so a child that dies before entering its loop
        # aborts startup rather than surfacing later as a hung submit_sub.
        self._await_children_ready(self._sub_shms, self._sub_pids, "sub", deadline)

        # Start ChipWorker processes (L3 with device_ids). Always use the plain
        # task-loop variant; the base communicator is established lazily on first
        # ``orch.allocate_domain`` via CTRL_COMM_INIT.
        if device_ids:
            self._ensure_local_device_endpoint_identities()
            device_group = (group_directory, device_ids) if group_directory is not None else None
            placements = plan_chip_affinity(
                self._config["platform"],
                self._config["runtime"],
                device_ids,
                bind_numa_memory=self._config.get("bind_numa_memory", False),
            )
            for idx, dev_id in enumerate(device_ids):
                pid = self._launch_chip_process(idx, dev_id, chip_log_level, deadline)
                if pid == 0:
                    buf = self._chip_shms[idx].buf
                    assert buf is not None
                    if self._is_startup_root:
                        with contextlib.suppress(OSError):
                            os.setpgid(0, 0)
                    # Failures before the chip loop starts leave its mailbox IDLE.
                    # Notify the parent and never unwind into its startup frames.
                    try:
                        if placements:
                            bind_chip_affinity(placements[idx])
                        _chip_process_loop(
                            buf,
                            self._l3_bins,
                            dev_id,
                            self._owner_instance_id,
                            self._device_endpoint_identities[(idx, DEVICE_AICPU)][0],
                            self._device_endpoint_identities[(idx, DEVICE_AICORE)][0],
                            log_level=chip_log_level,
                            platform=str(self._config["platform"]),
                            runtime=str(self._config["runtime"]),
                            runtime_env=self._runtime_env,
                            device_group=device_group,
                            chip_rank=idx,
                            chip_count=len(device_ids),
                            shared_heap_files=self._shared_heap_files,
                            collect_across_runs=bool(self._config.get("collect_across_runs", False)),
                            disable_pgo=self._disable_pgo,
                            automatic_admission=self._automatic_admission_requested,
                        )
                    except BaseException as e:  # noqa: BLE001
                        import traceback as _tb  # noqa: PLC0415

                        _tb.print_exc()
                        if _mailbox_load_i32(_buffer_field_addr(buf, _OFF_STATE)) == _IDLE:
                            _write_error(buf, 1, _format_exc(f"chip worker {idx} dev={dev_id} init", e))
                            _mailbox_store_i32(_buffer_field_addr(buf, _OFF_STATE), _INIT_FAILED)
                        _exit_after_host_log_flush(1)
                    _exit_after_host_log_flush(0)
                self._record_chip_pid(pid)

            # Cross-chip init barrier.  ChipWorker.init can have a long right tail
            # during device startup. Without this barrier a fast-init chip
            # starts its aclrtSyncStream window N seconds before a slow peer
            # reaches the same point, and any cross-rank wait inside the op (HCCL
            # notify, etc.) charges the slow peer's remaining init time against
            # the fast peer's PLATFORM_STREAM_SYNC_TIMEOUT_MS budget — the cascade
            # documented in issue #897.  A chip that fails or dies during init
            # raises here rather than spinning forever.
            self._await_children_ready(self._chip_shms, self._chip_pids, "chip", deadline)
            self._chip_run_resource_set_counts, self._fixed_memory_chips = self._read_chip_startup_grants()

        # Fork next-level Worker children (L4+ with Worker children).
        # Each child process eagerly inits the inner Worker, which forks its own
        # chip/sub (and, for L5+, deeper next-level) children and blocks on their
        # readiness before returning — so the process tree nests correctly (L4 →
        # L3 child → L3's chip/sub grandchildren) and INIT_READY propagates up
        # only after the whole subtree is ready.
        #
        # AICPU/AICORE nonces are topology facts: freeze them on the in-process
        # L3 objects before fork so the parent registry and the child chip
        # allocator share one reverse-binding.
        for inner_worker in self._next_level_workers:
            inner_worker._freeze_subtree_device_endpoint_identities()
        for idx, inner_worker in enumerate(self._next_level_workers):
            worker_id = self._next_level_worker_ids[idx]
            global_node = global_nodes.get(worker_id)
            child_path = _format_worker_path(
                int(inner_worker.level),
                parent_path=self._delegated_control_path,
                index=int(worker_id),
            )
            inner_worker._delegated_control_path = child_path
            pid = os.fork()
            if pid == 0:
                buf = self._next_level_shms[idx].buf
                assert buf is not None

                def _setup(inner=inner_worker, startup_buf=buf):
                    inner._shared_heap_files = self._shared_heap_files
                    # The subtree shares the parent deadline. Delay INIT_READY
                    # until we can publish its run-slot grant as well.
                    inner.init(
                        runtime_env=self._runtime_env,
                        _startup_deadline=deadline,
                    )
                    try:
                        grant = 1
                        if self.level == 4 and inner.level == 3 and inner._chip_run_resource_set_counts:
                            assert inner._orch is not None
                            grant = min(_BOOTSTRAP_SETS, inner._orch._o._admissible_depth)
                        _CHIP_STARTUP_FMT.pack_into(startup_buf, _OFF_PIPELINE_LEASE, grant, 0)
                        return grant
                    except BaseException:
                        with contextlib.suppress(BaseException):
                            inner.close()
                        raise

                _forked_child_main(
                    buf,
                    f"next_level worker {idx}",
                    _setup,
                    lambda grant, b=buf, inner=inner_worker, node=global_node, path=child_path: _child_worker_loop(
                        b, {}, {}, {}, {}, inner, node, path, granted_sets=grant
                    ),
                    make_group_leader=self._is_startup_root,
                )
            else:
                self._next_level_pids.append(pid)
                # A forked L3 must reap its own chip children before it can exit.
                if inner_worker._has_local_a2a3_chip():
                    self._child_reap_timeouts[pid] = a2a3_cleanup_timeout_s()
                if self._is_startup_root:
                    self._startup_group_leader_pids.add(pid)

        # The recursive readiness edge: a next-level child's own init blocks on
        # its descendants, so its INIT_READY means the whole subtree is ready. A
        # failure, exit, or hang aborts startup here.
        self._await_children_ready(self._next_level_shms, self._next_level_pids, "next_level", deadline)

        mpi_session = self._mpi_direct_session
        if mpi_session is not None and mpi_session.start_progress is not None:
            start_progress, mpi_session.start_progress = mpi_session.start_progress, None
            mpi_session.progress = start_progress()

        # The process-owned writer thread must start after the last local fork.
        _start_host_log_writer()
        self._activate_mpi_direct_workers(deadline)

        # _init_hierarchical constructs _Worker before child startup. Forked
        # children inherit the HeapRing mapping. Exec chips map its shared file
        # descriptors. Register PROCESS-mode workers via the unified mailbox.
        dw = self._worker
        assert dw is not None
        # A lease must be valid on every endpoint. Subsequent resource reports
        # can reduce admission without invalidating any outstanding leases.
        grants = self._chip_run_resource_set_counts
        if self.level == 3 and self._mpi_direct_session is not None:
            if grant := self._mpi_direct_session.hub.staging_grant:
                grants = [*grants, grant]
        common_grant = min(grants, default=_BOOTSTRAP_SETS)
        dw.configure_pipeline_depth(common_grant)

        # Register chip workers as NEXT_LEVEL (L3). The child pid lets the C++
        # endpoint fail a dispatch whose child died instead of spinning on a
        # mailbox that can no longer be completed. The grant is the child
        # resource-set count, and it travels with the extent of the region this
        # process mapped for it, which is what the C++ side checks it against.
        if device_ids:
            _require_matching_pids(self._chip_shms, self._chip_pids, "chip")
            for shm, pid, granted_sets in zip(self._chip_shms, self._chip_pids, self._chip_run_resource_set_counts):
                dw.add_next_level_worker(
                    _native_mailbox_addr(dw, shm),
                    _mailbox_extent(shm),
                    pid,
                    granted_sets,
                    True,
                    self._config["platform"],
                )

        # Register Worker children as NEXT_LEVEL (L4+)
        if self._next_level_shms and not hasattr(dw, "add_next_level_worker_at"):
            raise RuntimeError("explicit NEXT_LEVEL worker ids require a rebuilt _task_interface module")
        _require_matching_pids(self._next_level_shms, self._next_level_pids, "next_level")
        for idx, shm in enumerate(self._next_level_shms):
            worker_id = self._next_level_worker_ids[idx]
            assert shm.buf is not None
            grant, _ = _CHIP_STARTUP_FMT.unpack_from(shm.buf, _OFF_PIPELINE_LEASE)
            if not 1 <= grant <= self._mailbox_granted_sets:
                raise RuntimeError(f"next-level worker {worker_id} published invalid run-slot grant {grant}")
            dw.add_next_level_worker_at(
                worker_id, _native_mailbox_addr(dw, shm), _mailbox_extent(shm), self._next_level_pids[idx], grant
            )

        _require_matching_pids(self._sub_shms, self._sub_pids, "sub")
        for shm, pid in zip(self._sub_shms, self._sub_pids):
            dw.add_sub_worker(_native_mailbox_addr(dw, shm), _mailbox_extent(shm), pid)

        # Start Scheduler + WorkerThreads (C++ threads start here, after fork)
        dw.init()

        self._orch = Orchestrator(dw.get_orchestrator(), self)

        self._connect_mpi_host_links(deadline)
        # Publish pending programs only after every route has joined the tree.
        for registration in self._scoped_handles.values():
            registration.publish(self, deadline=deadline)

    def _await_children_ready(self, shms, pids, kind: str, deadline: float) -> None:
        """Block until every forked child reports INIT_READY, or abort.

        Polls each child's mailbox: INIT_READY resets the slot to _IDLE (so the
        C++ dispatch state machine resumes from the canonical "ready for work"
        state), records the pid as having reached its serve loop, and retires
        it; INIT_FAILED surfaces the child's own error; ``waitpid(WNOHANG)``
        catches a child that died before signalling (recording the reaped pid so
        rollback never re-SIGKILLs a possibly-reused PID). ``deadline`` is the
        single startup-epoch deadline shared by every child group and every
        recursive descendant, so a deep tree cannot multiply the timeout; a
        child that hangs past it aborts the epoch. A failure raises
        ``RuntimeError`` — the caller rolls back the whole startup epoch.
        """

        def label(slot: int) -> str:
            plan = self._worker_plan
            child = (plan.subworkers if kind == "sub" else plan.workers)[slot]
            name = f"{child.topology.name!r} " if child.topology.name else ""
            return f"{kind} worker {name}id={child.child_id} (pid {pids[slot]})"

        pending = list(range(len(shms)))
        while pending:
            still_pending = []
            for i in pending:
                buf = shms[i].buf
                assert buf is not None
                addr = _buffer_field_addr(buf, _OFF_STATE)
                state = _mailbox_load_i32(addr)
                if state == _INIT_READY:
                    _mailbox_store_i32(addr, _IDLE)
                    self._startup_ready_pids.add(pids[i])
                    continue
                if state == _INIT_FAILED:
                    raise RuntimeError(f"{label(i)} failed during init: {_read_error_msg(buf)}")
                try:
                    wpid, status = os.waitpid(pids[i], os.WNOHANG)
                except ChildProcessError:
                    self._startup_reaped_pids.add(pids[i])
                    if _mailbox_load_i32(addr) == _INIT_FAILED:
                        raise RuntimeError(f"{label(i)} failed during init: {_read_error_msg(buf)}") from None
                    raise RuntimeError(f"{label(i)} exited during init before signalling ready") from None
                if wpid != 0:
                    self._startup_reaped_pids.add(pids[i])
                    if _mailbox_load_i32(addr) == _INIT_FAILED:
                        raise RuntimeError(f"{label(i)} failed during init: {_read_error_msg(buf)}")
                    raise RuntimeError(f"{label(i)} exited during init before signalling ready (wait status {status})")
                still_pending.append(i)
            pending = still_pending
            if pending:
                if self._cancel_token:
                    raise InitCancelled(f"{kind} worker readiness wait cancelled by close()")
                if _monotonic() > deadline:
                    waiting = ", ".join(label(i) for i in pending)
                    raise RuntimeError(
                        f"{waiting} did not become ready within {self._startup_timeout_s}s (startup deadline exceeded)"
                    )
                _sleep(_STARTUP_POLL_INTERVAL_S)

    # ------------------------------------------------------------------
    # Hierarchical abort
    # ------------------------------------------------------------------

    def _abort_hierarchical(self, deadline: float | None = None) -> None:  # noqa: PLR0912 -- graceful/cooperative-cancel-then-killpg rollback across sub/chip/next-level, bounded-wait, reap, free shms
        """Tear down the whole forked subtree + shms after a bootstrap failure.

        Called from the init() failure path — the single rollback entry
        (_cleanup_partial_init) — so `dw.init()` may or may not have run.

        ``deadline`` is one absolute ``time.monotonic()`` budget shared by both
        phases (cooperative wait and the final reap), so the whole rollback is
        bounded end-to-end; a survivor still alive at the deadline is left to the
        OS/init rather than blocking this thread on a D-state child. Defaults to
        one ``_ROLLBACK_GRACEFUL_TIMEOUT_S`` window.

        Teardown proceeds in two bounded phases within one cleanup budget:

        1. Cooperative. A child that reached its serve loop (READY) is asked to
           close gracefully via SHUTDOWN so it finalizes its device / unlinks its
           own nested shms. A next-level child still inside ``inner.init()``
           (mid-init, and possibly already the parent of grandchildren) is sent
           SIGTERM, which unwinds its ``inner.init()`` and recursively reclaims
           its grandchildren and their nested shms.
        2. Hard backstop. Any child still alive past the cleanup deadline is
           reaped. As the startup root, ``killpg`` takes the whole subtree — the
           child and every descendant that inherited its process group — so a
           mid-init grandchild is reaped here rather than left to the
           multiprocessing resource_tracker; a nested (non-root) worker SIGKILLs
           the direct pid and relies on the root's killpg. PIDs the barrier
           already reaped are excluded so a reused PID is never signalled.
        """
        if deadline is None:
            deadline = _monotonic() + _ROLLBACK_GRACEFUL_TIMEOUT_S
        reaped = set(self._startup_reaped_pids)
        graceful: list[int] = []
        cancelled: list[int] = []
        killed: list[int] = []

        # A next-level child may have published INIT_READY in the window between
        # the barrier last polling it and aborting on a failing sibling — its
        # mailbox still reads INIT_READY (only the barrier resets it to IDLE).
        # Promote it to READY so it is torn down gracefully (SHUTDOWN unlinks its
        # own nested shms) rather than cooperatively cancelled after it has
        # already restored the default SIGTERM disposition.
        for idx, pid in enumerate(self._next_level_pids):
            if pid in reaped or pid in self._startup_ready_pids:
                continue
            buf = self._next_level_shms[idx].buf if idx < len(self._next_level_shms) else None
            if buf is not None and _mailbox_load_i32(_buffer_field_addr(buf, _OFF_STATE)) == _INIT_READY:
                self._startup_ready_pids.add(pid)

        # Phase 1a: READY children (sub / chip / next-level) close gracefully.
        for pids_list, shms_list in (
            (self._next_level_pids, self._next_level_shms),
            (self._chip_pids, self._chip_shms),
            (self._sub_pids, self._sub_shms),
        ):
            for idx, pid in enumerate(pids_list):
                if pid in reaped or pid not in self._startup_ready_pids:
                    continue
                buf = shms_list[idx].buf if idx < len(shms_list) else None
                if buf is None:
                    continue
                _request_child_shutdown(buf)
                graceful.append(pid)

        # Phase 1b: mid-init next-level children get a cooperative cancel so they
        # unwind inner.init() and recursively reclaim their own subtree.
        for pid in self._next_level_pids:
            if pid in reaped or pid in self._startup_ready_pids:
                continue
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(pid, signal.SIGTERM)
            cancelled.append(pid)

        waiting = set(graceful) | set(cancelled)
        if waiting:
            while waiting and _monotonic() <= deadline:
                for pid in list(waiting):
                    try:
                        wpid, _status = os.waitpid(pid, os.WNOHANG)
                    except ChildProcessError:
                        waiting.discard(pid)
                        reaped.add(pid)
                        continue
                    if wpid != 0:
                        waiting.discard(pid)
                        reaped.add(pid)
                if waiting:
                    _sleep(_STARTUP_POLL_INTERVAL_S)

        # Phase 2: hard backstop for any survivor. A not-yet-reaped pid still
        # holds its slot (no reuse), so killpg on the root reaps the survivor's
        # whole group (it + inherited-group descendants) safely.
        pids = list(self._chip_pids) + list(self._sub_pids) + list(self._next_level_pids)
        for pid in pids:
            if pid in reaped:
                continue
            if self._is_startup_root:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        # Bounded final reap within the shared deadline: a SIGKILL'd child exits
        # promptly, so poll with WNOHANG rather than a blocking waitpid — a
        # D-state (uninterruptible) survivor must not pin this thread past the
        # cleanup budget. One sweep always runs (a just-killed pid is usually
        # already reapable); a pid not reaped by the deadline is left to the
        # OS/init rather than extending the budget.
        to_reap = {p for p in pids if p in killed or p not in reaped}
        while to_reap:
            for pid in list(to_reap):
                try:
                    wpid, _status = os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    to_reap.discard(pid)
                    reaped.add(pid)
                    continue
                if wpid != 0:
                    to_reap.discard(pid)
                    reaped.add(pid)
            if to_reap and _monotonic() <= deadline:
                _sleep(_STARTUP_POLL_INTERVAL_S)
            else:
                break

        # Leader-reaped-but-descendants-alive sweep: a group-leader child that
        # died on its own (barrier waitpid'd it, so it is in `reaped` and was
        # skipped above) may have left grandchildren it forked before dying.
        # Those inherited its process group and were reparented to init, so they
        # are unreachable by waitpid but still reachable by killpg on the leader's
        # pgid (== the leader pid) as long as the group has a live member.
        # Fire-and-forget: init reaps the orphans. Like every killpg-based
        # reclaim this assumes the reaped leader's pid has not yet been reused as
        # a new group leader (Linux allocates pids ~monotonically, so the reuse
        # window here is negligible).
        if self._is_startup_root:
            for leader_pid in self._startup_group_leader_pids:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(leader_pid, signal.SIGKILL)

        self._last_rollback = {
            "graceful": [p for p in graceful if p not in killed],
            "killed": list(killed),
        }

        # Release the pre-fork _Worker so a retry / close() won't double-free
        # the HeapRing mmap the C++ ctor grabbed.
        self._worker = None
        self._orch = None

        # Signal delivery is not reclamation. Use the same pid/shm pairing and
        # journal handoff as normal close; a SIGKILL survivor remains retryable.
        try:
            self._reclaim_child_groups(deadline)
        except BaseException as exc:  # noqa: BLE001 -- rollback remains best-effort
            sys.stderr.write(
                f"[worker pid={os.getpid()}] WARN: startup child reclaim failed (continuing best-effort): {exc}\n"
            )
            sys.stderr.flush()
        self._startup_group_leader_pids.clear()

    def _cleanup_partial_init(self) -> None:
        """Best-effort cleanup for init() failures before the Worker is public-live.

        One absolute cleanup deadline is created here and shared by every phase
        (including ``_abort_hierarchical``) so the whole rollback is bounded
        end-to-end rather than each phase re-acquiring a full timeout.
        """
        with self._hierarchical_start_cv:
            self._retire_mpi_direct_session_locked()
        deadline = _monotonic() + _ROLLBACK_GRACEFUL_TIMEOUT_S

        with contextlib.suppress(BaseException):
            self._teardown_worker_tree(startup_abort=True, deadline=deadline)
        if self._comm_generation is not None:
            key = ("comm-generation", "local handshake generation")
            self._cleanup_journal.add_once(*key, self._close_comm_generation)
            self._cleanup_journal.drive({key})
        self._comm_base_ready = False

    @property
    def live_domains(self) -> dict[str, CommDomainHandle]:
        """Read-only snapshot of currently-live dynamic CommDomain handles.

        Useful for debugging.  Mutating the returned dict has no effect; use
        ``handle.release()`` or ``orch.release_domain(handle)`` to free.
        """
        return {
            name: handle
            for name, handle in {**self._live_domains, **self._live_global_domains}.items()
            if handle._config is not None and not handle.released
        }

    def _validate_worker_chip_id(self, worker_id: int) -> None:
        if self.level < 3:
            raise RuntimeError("create_worker_chip_region requires a hierarchical Worker")
        if self._worker is None:
            raise RuntimeError("create_worker_chip_region requires Worker.init()")
        if self._is_remote_chip(worker_id):
            return
        device_ids = self._config.get("device_ids", [])
        if worker_id < 0 or worker_id >= len(device_ids):
            raise ValueError(f"create_worker_chip_region: worker_id {worker_id} outside [0, {len(device_ids)})")

    def _poison_spsc_queue_from_endpoint_error(
        self, exc: BaseException, resources: _RunResources | None = None
    ) -> bool:
        _, marker, detail = str(exc).partition(_SPSC_QUEUE_ERROR_MARKER)
        if not marker:
            return False
        match = _SPSC_QUEUE_IDENTITY_RE.match(detail)
        if match is None:
            self._record_unreclaimable(
                "spsc queue: endpoint error marker is malformed; no further work is admitted",
                exc,
            )
            return True
        session = struct.pack("<Q", int(match.group(1), 16))
        transaction_id = int(match.group(2))
        if transaction_id == 0:
            self._record_unreclaimable(
                "spsc queue: endpoint error transaction id is illegal; no further work is admitted",
                exc,
            )
            return True
        try:
            self._region_instance_registry.record_data_plane_failure_by_allocation_identity(
                resources, session, transaction_id, exc
            )
        except MaterializationError as routing:
            self._record_unreclaimable(
                "spsc queue: data-plane failure routing failed for allocation identity; no further work is admitted",
                routing,
            )
            return True
        self._record_unreclaimable(
            "spsc queue: issued local operation failed; no further work is admitted",
            exc,
        )
        return True

    def _poison_run_endpoint(self, error: BaseException | None, resources: _RunResources, l2_draining: bool) -> None:
        if error is not None and not self._poison_spsc_queue_from_endpoint_error(error, resources):
            self._poison_worker_chip_region_from_endpoint_error(error, resources, l2_draining=l2_draining)

    def _poison_worker_chip_region_from_endpoint_error(
        self, exc: BaseException, resources: _RunResources | None = None, *, l2_draining: bool = False
    ) -> bool:
        match = _WORKER_CHIP_ENDPOINT_ERROR_REGION_RE.search(str(exc))
        region_id = int(match.group(1)) if match else 0
        if region_id == 0:
            # A driver failure may leave no per-run endpoint record. Fence
            # admission without guessing which region failed.
            if not l2_draining:
                return False
            self._record_unreclaimable("L2 is draining; no further work is admitted", exc)
            return True
        try:
            self._region_instance_registry.record_data_plane_failure(resources, region_id, exc)
        except MaterializationError as routing:
            self._record_unreclaimable(
                f"region instance: data-plane failure routing failed for resource {region_id}; "
                "no further work is admitted",
                routing,
            )
            return True
        self._record_unreclaimable(
            f"region instance: issued local operation failed for resource {region_id}; no further work is admitted",
            exc,
        )
        return True

    def _register_worker_chip_orch_comm_host_buffer(self, handle) -> None:
        if not isinstance(handle, Buffer):
            raise TypeError("L3-L2 host buffer registration expects a Buffer")
        if handle.address_space != AddressSpace.HOST:
            raise ValueError("L3-L2 payload buffer must be host storage, not device storage")
        base = int(handle.base)
        nbytes = int(handle.nbytes)
        if base <= 0 or nbytes <= 0:
            return
        resources = self._building_run_resources
        buffers = (
            self._worker_chip_orch_comm_host_buffers
            if resources is None
            else resources.worker_chip_orch_comm_host_buffers
        )
        buffers[base] = max(
            int(buffers.get(base, 0)),
            nbytes,
        )

    def _validate_worker_chip_orch_comm_host_buffer(self, handle) -> None:
        if not isinstance(handle, Buffer):
            raise ValueError("L3-L2 payload buffer must be a Buffer returned by orch.alloc(...)")
        if handle.address_space != AddressSpace.HOST:
            raise ValueError("L3-L2 payload buffer must be host storage, not device storage")
        base = int(handle.base)
        nbytes = int(handle.nbytes)
        if base <= 0 or nbytes <= 0:
            raise ValueError("L3-L2 payload buffer must have a nonzero address and size")
        resources = self._building_run_resources
        buffers = (
            self._worker_chip_orch_comm_host_buffers
            if resources is None
            else resources.worker_chip_orch_comm_host_buffers
        )
        registered_nbytes = buffers.get(base)
        if registered_nbytes is None:
            raise ValueError("L3-L2 payload buffer is not registered; use a handle returned by orch.alloc(...)")
        if nbytes > int(registered_nbytes):
            raise ValueError(
                f"L3-L2 payload buffer size {nbytes} exceeds registered shared storage {registered_nbytes}"
            )

    def _consume_worker_host_mapped_cleanup_error_locked(self, api: str) -> RuntimeError | None:
        """Publish and then acknowledge this Worker's native cleanup debt.

        Must hold ``_hierarchical_start_cv``. The native read is intentionally
        non-destructive: an asynchronous exception before both sticky Python
        fields are assigned leaves the diagnostic available for the next
        boundary. Acknowledgement may be interrupted only after admission is
        already poisoned.
        """
        cleanup_error = _worker_host_mapped_region_peek_cleanup_error(self._owner_id)
        pending_snapshot, details = self._worker_host_mapped_cleanup_state
        if not cleanup_error:
            if pending_snapshot is not None:
                self._worker_host_mapped_cleanup_state = (None, details)
            return self._worker_host_mapped_cleanup_error

        if cleanup_error != pending_snapshot:
            detail = cleanup_error
            if pending_snapshot is not None and cleanup_error.startswith(f"{pending_snapshot}; "):
                # Native acknowledgement removes an observed prefix. If a
                # finalizer appends another diagnostic before that ack, retain
                # only the newly appended suffix in Python's stable copy.
                detail = cleanup_error[len(pending_snapshot) + 2 :]
            if detail and detail not in details:
                details = (*details, detail)
            self._worker_host_mapped_cleanup_state = (cleanup_error, details)

        leaked = self._worker_host_mapped_cleanup_error
        if leaked is None:
            leaked = RuntimeError(
                f"Worker.{api}: a native L3 Host mapping owned by this Worker finalized without explicit close "
                "and could not be reclaimed; no further work is admitted"
            )
            self._worker_host_mapped_cleanup_error = leaked
        leaked.__cause__ = RuntimeError("; ".join(details))
        if self._ordered_cleanup_error is None:
            self._ordered_cleanup_error = leaked

        _worker_host_mapped_region_ack_cleanup_error(self._owner_id, cleanup_error)
        self._worker_host_mapped_cleanup_state = (None, details)
        return self._worker_host_mapped_cleanup_error

    def _consume_worker_host_mapped_cleanup_error(self, api: str) -> RuntimeError | None:
        with self._hierarchical_start_cv:
            return self._consume_worker_host_mapped_cleanup_error_locked(api)

    def _import_provider_part(
        self,
        descriptor: BufferDescriptor,
        *,
        part: RegionPartKind | None = None,
        worker_id: int = 0,
        expected_device_id: int | None = None,
        map_counter: bool = False,
        expected_backend_kind: BackendKind | None = None,
        import_owner: str | None = None,
    ):
        native_owner = self._owner_id if import_owner is None else import_owner
        expected = self._provider_import_backend_kind() if expected_backend_kind is None else expected_backend_kind
        if descriptor.backend_kind is not expected:
            raise RuntimeError("create_worker_chip_region: unsupported import backend")
        selected = None if part is None else RegionPartKind(part)
        if expected is BackendKind.POSIX_SHM:
            token = _posix_token_from_descriptor(descriptor)
            mapping_bytes = _posix_object_size(token)
            if mapping_bytes < int(descriptor.nbytes):
                raise RuntimeError("POSIX shm object is shorter than the descriptor logical bytes")
            if selected is RegionPartKind.COUNTER and mapping_bytes < _align_up(int(descriptor.nbytes), 64):
                raise RuntimeError("COUNTER POSIX shm object is shorter than the 64-byte padded span")
            return _worker_host_mapped_region_import_sim(token, int(mapping_bytes), native_owner)
        if expected is BackendKind.VMM_SHAREABLE:
            device_id, shareable_handle, mapping_bytes = _vmm_shareable_facts(descriptor)
            namespace_id = (
                int(expected_device_id)
                if expected_device_id is not None
                else int(self._provider_import_device_id(int(worker_id)))
            )
            if int(device_id) != int(namespace_id):
                raise RuntimeError("committed VMM device_id is outside this worker's device namespace")
            try:
                granularity = int(_region_vmm_granularity(int(device_id)))
            except Exception as exc:
                raise RuntimeError(str(exc) or "VMM granularity query failed") from exc
            if granularity < 1 or int(mapping_bytes) % granularity != 0:
                raise RuntimeError("VMM mapping_bytes must be a positive multiple of runtime granularity")
            if selected is RegionPartKind.COUNTER and int(mapping_bytes) < _align_up(int(descriptor.nbytes), 64):
                raise RuntimeError("COUNTER VMM mapping_bytes must cover 64-byte alignment")
            return _worker_host_mapped_region_import_onboard(
                int(device_id),
                int(shareable_handle),
                int(mapping_bytes),
                native_owner,
                selected is RegionPartKind.COUNTER and map_counter,
                selected is RegionPartKind.COUNTER and not map_counter,
            )
        raise RuntimeError("create_worker_chip_region: unsupported import backend")

    def _provider_import_backend_kind(self, platform: str | None = None) -> BackendKind:
        if platform is None:
            platform = str(self._config.get("platform", ""))
        return BackendKind.POSIX_SHM if platform.endswith("sim") else BackendKind.VMM_SHAREABLE

    def _provider_import_device_id(self, worker_id: int) -> int:
        device_ids = list(self._config.get("device_ids", []))
        index = int(worker_id)
        if index < 0 or index >= len(device_ids):
            raise RuntimeError("committed VMM device_id is outside this worker's device namespace")
        return int(device_ids[index])

    def _import_region_part_lease(
        self,
        worker_id: int,
        resource_id: int,
        descriptor: BufferDescriptor,
        *,
        part: RegionPartKind | None = None,
        expected_device_id: int | None = None,
        map_counter: bool = False,
        expected_backend_kind: BackendKind | None = None,
        import_owner: str | None = None,
    ):
        del resource_id
        return self._import_provider_part(
            descriptor,
            part=part,
            worker_id=int(worker_id),
            expected_device_id=expected_device_id,
            map_counter=map_counter,
            expected_backend_kind=expected_backend_kind,
            import_owner=import_owner,
        )

    def _create_worker_chip_region(self, worker_id: int, payload_bytes: int, counter_bytes: int):
        if payload_bytes <= 0:
            raise ValueError("create_worker_chip_region: payload_bytes must be positive")
        if counter_bytes <= 0 or counter_bytes % 4 != 0:
            raise ValueError("create_worker_chip_region: counter_bytes must be positive and a multiple of 4")
        self._validate_worker_chip_id(int(worker_id))
        resources = self._building_run_resources
        instance: RegionInstance | None = None
        region = None
        required_ordered_cleanup_before = resources.requires_ordered_cleanup if resources is not None else False
        try:
            root_path = _format_worker_path(int(self.level))
            provider_path = _format_worker_path(2, parent_path=root_path, index=int(worker_id))
            provider = at(provider_path, DEVICE_AICPU)
            layout = RegionLayoutSpec(payload_bytes=int(payload_bytes), counter_bytes=int(counter_bytes))
            members = (at(root_path, HOST_CPU), provider)
            topology = SingleOwner(provider=provider)
            instance = self._materialize_region_instance(members, topology, layout)
            payload_view = instance.local_view(RegionPartKind.PAYLOAD)
            counter_view = instance.local_view(RegionPartKind.COUNTER)
            if payload_view is None or counter_view is None:
                raise RuntimeError("create_worker_chip_region: materialized instance is missing local views")
            desc = worker_chip_orch_region_desc_from_local_views(
                instance.provider_resource_id, payload_view, counter_view
            )
            region = WorkerChipOrchRegion(self, instance, desc)
            if resources is not None:
                resources.requires_ordered_cleanup = True
            return region
        except BaseException:
            if resources is not None:
                resources.requires_ordered_cleanup = required_ordered_cleanup_before
            if instance is not None and instance._state is RegionInstanceState.LIVE and not instance._close_attempted:
                try:
                    self._region_instance_registry.close(instance)
                except BaseException as close_exc:  # noqa: BLE001
                    raise self._record_unreclaimable(
                        f"create_worker_chip_region: rollback could not close the L3 Host mapping for region "
                        f"{int(instance.provider_resource_id)} on worker {int(worker_id)}; "
                        "it is leaked and no further work is admitted",
                        close_exc,
                    )
            deferred_native_cleanup_error = self._consume_worker_host_mapped_cleanup_error(
                "create_worker_chip_region rollback"
            )
            if deferred_native_cleanup_error is not None:
                region_id = int(instance.provider_resource_id) if instance is not None else 0
                raise self._record_unreclaimable(
                    f"create_worker_chip_region: rollback could not close the L3 Host mapping for region "
                    f"{region_id} on worker {int(worker_id)}; it is leaked and no further work is admitted",
                    deferred_native_cleanup_error.__cause__ or deferred_native_cleanup_error,
                )
            raise

    def _sweep_region_instances(self) -> None:
        self._region_instance_registry.sweep()

    def _unsafe_to_close_now(self) -> bool:
        tid = threading.get_ident()
        with self._hierarchical_start_mu:
            if tid in self._lease_depth or tid in self._run_finalization_depth or self._owns_host_release_locked(tid):
                return True
        if id(self) in _held_control_reservations():
            return True
        if _callback_frame_for(self) is not None:
            return True
        return self._close_completion is not None

    def _latch_delegated_session_fatal(self, error: BaseException) -> None:
        cause = error if isinstance(error, BaseException) else RuntimeError(str(error))
        with self._hierarchical_start_cv:
            if self._delegated_session_fatal is None:
                self._delegated_session_fatal = cause
        self._region_instance_registry.close_delegated_admission()

    def _require_no_delegated_session_fatal(self, api: str) -> None:
        with self._hierarchical_start_cv:
            error = self._delegated_session_fatal
        if error is not None:
            raise RuntimeError(
                f"Worker.{api}: delegated-region session is fatal and no further work is admitted; close this Worker"
            ) from error

    def _teardown_delegated_fatal_if_safe(self, primary_error: BaseException | None = None) -> None:
        if self._delegated_session_fatal is None:
            return
        if self._unsafe_to_close_now():
            return
        try:
            self.close()
        except BaseException as close_error:
            if primary_error is None:
                raise
            try:
                attach_exception_note(
                    primary_error,
                    f"delegated-fatal teardown failed: {type(close_error).__name__}: {close_error}",
                )
            except BaseException:
                pass

    def _exchange_delegated_region(self, staged: memoryview) -> None:
        _forward_delegated_region(self, self._delegated_control_path, staged)

    def _dispatch_delegated_allocate(self, staged) -> bytes:
        view = staged if isinstance(staged, memoryview) else memoryview(staged)
        try:
            self._exchange_delegated_region(view)
            outcome = parse_reply(view).decode_outcome()
        except BaseException as exc:
            self._latch_delegated_session_fatal(exc)
            self._teardown_delegated_fatal_if_safe()
            raise
        if not isinstance(outcome, DelegatedAllocateReply):
            mismatch = RuntimeError("delegated allocate reply operation mismatch")
            self._latch_delegated_session_fatal(mismatch)
            self._teardown_delegated_fatal_if_safe()
            raise mismatch
        if _delegated_allocate_outcome_is_fatal(outcome):
            self._latch_delegated_session_fatal(
                RuntimeError("delegated allocate returned a terminal session-fatal outcome")
            )
            self._teardown_delegated_fatal_if_safe()
        return view.tobytes()

    def _mpi_delegated_route_failure(self, provider_path: bytes, *, current_path: str | None = None) -> str | None:
        session = self._mpi_direct_session
        if session is None:
            return None
        child_id = _delegated_next_child_id(current_path or self._delegated_control_path, provider_path, self)
        if child_id not in self._mpi_direct_worker_ids:
            return None
        closed, failure, unavailable = session.hub.session_snapshot()
        if failure:
            return str(failure)
        # Retirement closes planning admission while the transport still serves cleanup.
        if closed:
            return "Direct MPI control hub is closed"
        if child_id in unavailable:
            return f"Direct MPI route to worker {child_id} is unavailable"
        return None

    def _dispatch_delegated_release(
        self, *, session_instance_id, transaction_id, provider_path, acknowledged_transaction_id: int | None = None
    ):
        request = DelegatedReleaseRequest(
            session_instance_id=bytes(session_instance_id),
            transaction_id=int(transaction_id),
            provider_path=bytes(provider_path),
            acknowledged_transaction_id=acknowledged_transaction_id,
        )
        request_bytes = REQUEST_HEADER_BYTES + len(request.provider_path)
        if acknowledged_transaction_id is not None:
            request_bytes += RELEASE_ACK_BYTES
        staged = encode_request(request, staged_capacity=max(request_bytes, RELEASE_REPLY_BYTES))
        view = memoryview(staged)
        mpi_release = _delegated_next_child_id(self._delegated_control_path, request.provider_path, self) in getattr(
            self, "_mpi_direct_worker_ids", ()
        )
        try:
            self._exchange_delegated_region(view)
            outcome = parse_reply(view).decode_outcome()
        except BaseException as exc:
            self._latch_delegated_session_fatal(exc)
            if not mpi_release:
                self._teardown_delegated_fatal_if_safe()
            raise
        if isinstance(outcome, DelegatedReleaseReply) and _delegated_release_outcome_is_fatal(outcome.tag):
            self._latch_delegated_session_fatal(RuntimeError("delegated release returned a session-fatal outcome"))
            if not mpi_release:
                self._teardown_delegated_fatal_if_safe()
        result = getattr(outcome, "result", None)
        return result if result is not None else outcome

    def _close_worker_chip_orch_comm(self) -> None:
        self._worker_chip_orch_comm_host_buffers.clear()
        self._region_instance_registry.sweep()

    # ------------------------------------------------------------------
    # Dynamic CommDomain allocation (driven by Orchestrator.allocate_domain;
    # do not call directly from user code — use the orch API.)
    # ------------------------------------------------------------------

    def _native_comm_workers(self) -> dict[int, int]:
        """Stable local communicator order, independent of MPI placement and domain order."""
        session = self._mpi_direct_session
        if session is None:
            return dict(enumerate(self._config.get("device_ids", ())))
        topology = session.topology
        host = topology.deployment_host(session.parent_rank)
        return {
            spec.worker_id: spec.device_ids[0]
            for spec in sorted(self._mpi_direct_worker_specs, key=lambda spec: spec.worker_id)
            if spec.level == 2 and topology.deployment_host(spec.rank) == host
        }

    def _ensure_comm_base(self) -> None:
        """Bootstrap the local native communicator concurrently across co-located L2s."""
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        if getattr(self, "_comm_base_ready", False):
            return
        assert self._worker is not None
        device_ids = self._native_comm_workers()
        rootinfo_path = self._comm_plan_rootinfo_path()

        # Layout: header (rank, nranks) + NUL-terminated rootinfo_path bytes.
        path_bytes = rootinfo_path.encode("utf-8") + b"\x00"
        req_size = _COMM_INIT_HEADER.size + len(path_bytes)

        def initialize(request_owner: _SharedMemoryOwner) -> None:
            request_shms: dict[int, SharedMemory] = {}
            for rank, chip_idx in enumerate(device_ids):
                req = request_owner.create(req_size)
                request_shms[chip_idx] = req
                req_buf = req.buf
                assert req_buf is not None
                _COMM_INIT_HEADER.pack_into(req_buf, 0, rank, len(device_ids))
                req_buf[_COMM_INIT_HEADER.size : _COMM_INIT_HEADER.size + len(path_bytes)] = path_bytes

            dw = self._worker
            assert dw is not None
            errors: dict[int, BaseException] = {}

            def dispatch(chip_idx: int) -> None:
                try:
                    if self._is_remote_chip(chip_idx):
                        self._global_domain_control(
                            chip_idx, ControlName.INIT_CHIP_COMM, request_shms[chip_idx].name.encode("ascii")
                        )
                    else:
                        dw.control_comm_init(chip_idx, request_shms[chip_idx].name)
                except BaseException as e:  # noqa: BLE001
                    errors[chip_idx] = e

            _start_and_join_threads(device_ids, dispatch, name_prefix="comm_init_chip_")
            if errors:
                first = next(iter(errors.items()))
                raise RuntimeError(
                    f"_ensure_comm_base failed on {len(errors)}/{len(device_ids)} chips; "
                    f"first error chip={first[0]}: {first[1]}"
                )

        try:
            _run_with_owned_shared_memory(
                len(device_ids),
                initialize,
                name_prefix="shm-comm-init-lifecycle-",
                after_success=lambda: setattr(self, "_comm_base_ready", True),
            )
        except BaseException as error:
            with self._alloc_id_lock:
                if self._comm_domain_error is None:
                    self._comm_domain_error = error
            raise

    def _domain_slots(self, node_id: int | WorkerTopology, chip_id: int | WorkerTopology) -> tuple[int, int]:
        """Resolve each L2 relative to its own L3, independently of domain rank."""
        node = self._next_level_slot(node_id)
        parent = self._worker_plan.workers[node]
        if isinstance(chip_id, WorkerTopology):
            chip_id = parent.topology._target_id(chip_id, "worker")
        if isinstance(chip_id, bool):
            raise TypeError("expected an integer L2 Worker ID")
        chip_id = operator.index(chip_id)
        for slot, child in enumerate(parent.workers):
            if child.child_id == chip_id:
                return node, slot
        raise ValueError(f"unknown chip ID {chip_id} on Worker {node_id}")

    def _publish_domain_ids(self, handle: CommDomainHandle) -> None:
        """Translate the committed domain only. The native transaction keeps its routes."""
        if self.level == 4:
            _publish_l4_members(handle, self._worker_plan)
        elif self.level == 3:
            if len(handle.members) != len(handle._worker_slots):
                raise ValueError("domain member count differs from worker count")
            handle.workers = tuple(self._next_level_id(slot) for slot in handle._worker_slots)
            handle.contexts = {self._next_level_id(slot): context for slot, context in handle.contexts.items()}
            handle.members = tuple(
                replace(member, node_worker_id=-1, local_worker_id=worker_id)
                for member, worker_id in zip(handle.members, handle.workers)
            )
            handle.attachments = tuple(
                replace(row, node_worker_id=self._next_level_id(row.node_worker_id)) for row in handle.attachments
            )

    def _validate_mpi_native_domain(self, config: DomainConfig) -> None:
        platform = self._config.get("platform")
        local = self._native_comm_workers()
        if platform not in ("a2a3", "a5") or not set(config.members).issubset(local):
            raise ValueError("Native Direct MPI domains require onboard A3 or A5 L2 ranks on the L3 host")
        if "ccu" in config.workspace_engines:
            raise ValueError("CCU workspaces require local mailbox L2 workers")
        # Each L2 returns all its slice references in a single control reply.
        if len(config.buffers) > GLOBAL_DOMAIN_MAX_BUFFER_REFS:
            raise ValueError(f"Native MPI domains support at most {GLOBAL_DOMAIN_MAX_BUFFER_REFS} buffers per rank")

    def _domain_config(  # noqa: PLR0912 -- validate domain topology and platform-specific engines
        self, members, window_size, buffers, retain_after_run, workspace_engines=(), memory_source=AddressSpace.DEVICE
    ) -> DomainConfig:
        if self.level == 3:
            ids = tuple(self._config.get("device_ids", ()))
            members = tuple(self._next_level_slot(member) for member in members)
            remote_members = set(self._mpi_direct_worker_ids)
            registered = set(range(len(ids))) | remote_members
            if any(member not in registered for member in members):
                raise ValueError("domain members must name registered chip worker ids")
            ranks = tuple(int(rank) for rank in self._config.get("global_device_ranks", ()))
            _validate_global_device_ranks("Worker.global_device_ranks", ranks, len(ids))
            topology = (self._config.get("platform"), ids, ranks)
            if remote_members.intersection(members):
                nodes = self._resolved_global_nodes()
                topology = (
                    self._global_cluster_id,
                    tuple(
                        (
                            node,
                            chip,
                            nodes[node].device_ids[chip],
                            nodes[node].global_device_ranks[chip],
                            nodes[node].platform,
                            nodes[node].comm_profile,
                        )
                        for node, chip in self._mixed_domain_members(members)
                    ),
                )
        elif self.level >= 4:
            members = tuple(self._domain_slots(node, chip) for node, chip in members)
            nodes = self._resolved_global_nodes()
            targets = []
            for node_id, chip in members:
                node = nodes.get(node_id)
                if node is None or chip < 0 or chip >= len(node.device_ids):
                    raise ValueError("domain members must name registered (node, chip) worker ids")
                targets.append(
                    (
                        node_id,
                        chip,
                        node.device_ids[chip],
                        node.global_device_ranks[chip],
                        node.platform,
                        node.comm_profile,
                    )
                )
            topology = (self._global_cluster_id, tuple(targets))
        else:
            raise RuntimeError("communication domains require an L3+ Worker")
        config = DomainConfig.capture(
            members, window_size, buffers, retain_after_run, topology, workspace_engines, memory_source
        )
        runtime = self._config.get("runtime")
        if (
            self.level == 3
            and remote_members.intersection(members)
            and (config.memory_source == AddressSpace.HOST or config.workspace_engines)
        ):
            self._validate_mpi_native_domain(config)
        if config.memory_source == AddressSpace.HOST:
            if self.level != 3 or self._config.get("platform") not in ("a2a3", "a5"):
                raise ValueError("Host-source domains require onboard L3 A2/A3 or A5")
            if self._config.get("platform") == "a2a3":
                if runtime != "tensormap_and_ringbuffer":
                    raise ValueError("A2/A3 Host-source domains require tensormap_and_ringbuffer")
                if config.workspace_engines not in ((), ("sdma",)):
                    raise ValueError("Host-source domains on a2a3 support only the SDMA workspace")
                return config
            if runtime not in ("tensormap_and_ringbuffer", "host_build_graph"):
                raise ValueError("A5 Host-source domains require tensormap_and_ringbuffer or host_build_graph")
            if any(engine != "urma" for engine in config.workspace_engines):
                raise ValueError("Host-source domains support only the URMA workspace")
        if config.workspace_engines:
            if self.level != 3:
                raise ValueError("workspace_engines selection is supported only on L3 domains")
            platform = self._config.get("platform")
            if "urma" in config.workspace_engines and platform != "a5":
                raise ValueError("URMA workspace requires A5 onboard")
            if platform != "a5":
                if platform != "a2a3" or config.workspace_engines not in (("sdma",), ("rdma",)):
                    raise ValueError("Device workspaces require onboard A5 or A2/A3 with SDMA or RDMA")
                if "sdma" in config.workspace_engines and runtime != "tensormap_and_ringbuffer":
                    raise ValueError("A2/A3 SDMA domains require tensormap_and_ringbuffer")
                if runtime not in ("tensormap_and_ringbuffer", "host_build_graph"):
                    raise ValueError("A2/A3 RDMA domains require tensormap_and_ringbuffer or host_build_graph")
            if "rdma" in config.workspace_engines:
                if platform == "a5" and runtime != "tensormap_and_ringbuffer":
                    raise ValueError("A5 RDMA domains require tensormap_and_ringbuffer")
                rdma = config.rdma_config()
                if rdma.roce_ips and len(rdma.roce_ips) != len(config.members):
                    raise ValueError("roce_ips must have one device address per domain member")
                if platform == "a5" and (rdma.qp_num != 1 or rdma.base_port is not None or rdma.roce_ips):
                    raise ValueError("non-default RdmaConfig is supported only by A3 IN_DIE domains")
            if "urma" in config.workspace_engines:
                if runtime not in ("tensormap_and_ringbuffer", "host_build_graph"):
                    raise ValueError(
                        "URMA domain workspaces require the A5 tensormap_and_ringbuffer or host_build_graph runtime"
                    )
                if config.memory_source == AddressSpace.HOST:
                    # Native ranks omit any interleaved L2s on other hosts.
                    prefix = tuple(self._native_comm_workers())[: len(config.members)]
                    if config.members != prefix:
                        raise ValueError("Host-source URMA requires ranks in dense prefix order")
        return config

    def _initialize_domain(self, handle, initializer) -> None:
        if initializer is None:
            return
        frame = _callback_frame_for(self)
        assert frame is not None
        handle._initializing = True
        frame.initializing_domain = True
        try:
            result = initializer(handle)
            if result is not None:
                if inspect.iscoroutine(result) or inspect.isgenerator(result):
                    result.close()
                del result
                raise TypeError("domain initializer must be synchronous and return None")
        except BaseException as error:
            handle._initialization_failed = True
            handle.retain_after_run = False
            frame.domain_initialization_error = error
            raise
        finally:
            handle._initializing = False
            frame.initializing_domain = False

    def _comm_domain(  # noqa: PLR0912 -- domain creation, reuse and optional native CCU binding
        self,
        *,
        name,
        members,
        window_size,
        buffers,
        retain_after_run,
        reuse,
        workspace_engines=(),
        memory_source=AddressSpace.DEVICE,
        initializer=None,
        bindings=None,
    ):
        _check_domain_initializer_context(self, "allocate_domain")
        if bindings is not None:
            if (
                window_size is not None
                or buffers
                or workspace_engines
                or initializer is not None
                or memory_source != AddressSpace.DEVICE
            ):
                raise ValueError("existing GM bindings do not allocate windows, workspaces or initialize payloads")
            from .wse_gm_domain import bind_domain  # noqa: PLC0415

            return bind_domain(
                self, name=name, members=members, bindings=bindings, retain_after_run=retain_after_run, reuse=reuse
            )
        if initializer is not None:
            if not callable(initializer):
                raise TypeError("domain initializer must be callable")
            callback = getattr(initializer, "__call__", initializer)
            if any(
                check(fn)
                for check in (inspect.iscoroutinefunction, inspect.isgeneratorfunction, inspect.isasyncgenfunction)
                for fn in (initializer, callback)
            ):
                raise TypeError("domain initializer must be synchronous and return None")
            if self.level != 3 or memory_source != AddressSpace.HOST:
                raise ValueError("domain initializer requires an L3 Host-source domain")
        resources = self._building_run_resources
        if _callback_frame_for(self) is None or resources is None:
            raise RuntimeError("domain creation and reuse require this Worker's orchestration callback")
        control = (
            self._control_admission("allocate_domain")
            if self.level == 3 and (not reuse or name not in self.live_domains)
            else contextlib.nullcontext()
        )
        with control:
            if not name:
                raise ValueError("domain name must be non-empty")
            config = self._domain_config(
                members, window_size, buffers, retain_after_run, workspace_engines, memory_source
            )
            mixed = (
                self.level == 3
                and config.memory_source == AddressSpace.DEVICE
                and not config.workspace_engines
                and any(self._is_remote_chip(member) for member in config.members)
            )
            table = self._live_domains if self.level == 3 and not mixed else self._live_global_domains
            if name in (self._live_global_domains if table is self._live_domains else self._live_domains):
                raise ValueError(f"domain {name!r} already uses another topology")
            handle = table.get(name)
            if handle is not None:
                if not reuse:
                    raise ValueError(f"domain {name!r} is already live")
                if handle._config is None:
                    raise RuntimeError(f"domain {name!r} has an unfinished allocation")
                difference = handle._config.difference(config)
                if difference:
                    raise ValueError(f"domain {name!r} configuration differs: {difference}")
                self._use_domain(handle)
                return handle
            try:
                if self.level == 3 and not mixed:
                    handle = self._allocate_domain(name=name, config=config)
                    handle.retain_after_run = config.retain_after_run
                    ranks = (
                        {spec.worker_id: spec.global_device_ranks[0] for spec in self._mpi_direct_worker_specs}
                        if self._mpi_direct_worker_ids
                        else config.topology[2]
                    )
                    handle.members = tuple(
                        GlobalDomainMember(-1, chip, ranks[chip], rank, handle.contexts[chip].buffers)
                        for rank, chip in enumerate(config.members)
                    )
                    handle.buffers = tuple(
                        GlobalDomainBuffer(b[0], b[3], b[1], b[2], b[4], b[5]) for b in config.buffers
                    )
                    handle._ref = CommDomainRef(self._owner_instance_id, handle.domain_id, handle.generation)
                    handle.mapping_size = min(context.actual_window_size for context in handle.contexts.values())
                else:
                    # Serialize the whole transaction including rollback, never the wait for the FIFO head.
                    admission = (
                        direct_control(self, self._orch._o, "Worker.allocate_domain", allow_after_submit=True)
                        if self.level >= 4 and self._orch is not None
                        else contextlib.nullcontext()
                    )
                    with admission, self._domain_control_mu:
                        self._check_domain_allocation_admission()
                        handle = self._allocate_global_domain(
                            name=name,
                            members=self._mixed_domain_members(config.members) if mixed else config.members,
                            window_size=config.window_size,
                            buffers=config.specs(),
                            retain_after_run=config.retain_after_run,
                        )
                    if mixed:
                        handle._worker_slots = handle.workers = config.members
                        handle._domain_size = len(config.members)
                        handle._domain_ranks = {member: rank for rank, member in enumerate(config.members)}
                        state = self._global_node_domain_for_ref(handle.ref)
                        handle.contexts = dict(state.contexts) if state is not None else {}
                self._publish_domain_ids(handle)
                handle._ccu_register_fn = self._get_or_register_domain_ccu
                handle._use_fn = self._use_domain
                self._use_domain(handle)
                self._initialize_domain(handle, initializer)
                handle._config = config
                if mixed and config.retain_after_run:
                    with self._domain_lifetime_mu:
                        self._retained_domain_backings[self._domain_provenance_key(handle)] = handle
                return handle
            except BaseException as creation_error:
                # The backend live table also owns partially committed allocations. Close the
                # failed transaction without publishing it, keeping its existing fence debt.
                failed = table.get(name)
                if failed is not None:
                    release = self._release_global_domain_handle if failed._global else self._release_domain_handle
                    try:
                        seal_host_mappings(failed._host_mappings)
                        failed._released = True
                        release(failed, resources)
                    except BaseException as cleanup_error:
                        raise creation_error from cleanup_error
                raise

    def _supports_early_domain_use(self, config: DomainConfig) -> bool:
        if not config.retain_after_run or config.workspace_engines:
            return False
        if config.memory_source == AddressSpace.HOST:
            return not any(self._is_remote_chip(member) for member in config.members)
        return config.memory_source == AddressSpace.DEVICE

    def _declare_comm_domains(self, handles) -> None:
        resources = self._building_run_resources
        if self.level != 3 or _callback_frame_for(self) is None or resources is None:
            raise RuntimeError("declare_comm_domains requires this L3 Worker's orchestration callback")
        handles = tuple(handles)
        for handle in handles:
            if not isinstance(handle, CommDomainHandle) or self._live_domains.get(handle.name) is not handle:
                raise ValueError("declared communication domain must belong to this Worker")
            handle._require_ready()
            config = handle._config
            if not handle.retain_after_run or config is None or not self._supports_early_domain_use(config):
                raise ValueError("declaration requires retained Device or local Host domains without workspaces")
        for handle in handles:
            self._use_domain(handle)
        if resources.declared_comm_domains is None:
            resources.declared_comm_domains = {}
        resources.declared_comm_domains.update((handle.allocation_id, handle) for handle in handles)

    def _ordered_mpi_domain(self, resources: _RunResources) -> CommDomainRef | None:
        session = self._mpi_direct_session
        if (
            self.level != 3
            or self._config.get("platform") not in ("a2a3", "a5")
            or self._config.get("runtime") != "host_build_graph"
            or session is None
            or session.topology.controller_level != (4 if resources.parent_dispatch else 3)
            or resources.requires_ordered_cleanup
            or resources.live_domains
            or resources.ccu_domains
            or len(resources.live_global_domains) != 1
            or len(resources.retained_domain_uses) != 1
        ):
            return None
        domain = next(iter(resources.live_global_domains.values()))
        # A live use and a matching backing are both required. An idle window
        # pinned for L2 teardown alone does not appear in live_global_domains.
        if (
            self._live_global_domains.get(domain.name) is not domain
            or domain.borrowed
            or domain.released
            or domain.freed
            or not domain.retain_after_run
            or domain._config is None
            or domain._config.memory_source != AddressSpace.DEVICE
            or domain._config.workspace_engines
            or domain._ref != CommDomainRef(self._owner_instance_id, domain.domain_id, domain.generation)
            or resources.retained_domain_uses.get(self._domain_provenance_key(domain)) is not domain
        ):
            return None
        return domain._ref

    def _seal_comm_resources(self, run_id: int, resources: _RunResources) -> None:
        orch = self._orch
        assert orch is not None
        if resources.live_global_domains:
            # A retained MPI domain permits matching FIFO launches only. Keep
            # disjoint-resource overlap and speculative success holds disabled.
            domain = self._ordered_mpi_domain(resources)
            orch._seal_run_resources(
                run_id, [], False, runtime_resources_retained=domain is not None, retained_mpi_domain=domain
            )
            return
        declared = resources.declared_comm_domains
        local_only = not (resources.requires_ordered_cleanup or resources.ccu_domains)
        complete = (
            local_only
            and declared is not None
            and all(
                declared.get(handle.allocation_id) is handle
                and not handle.released
                and self._live_domains.get(handle.name) is handle
                for handle in resources.live_domains.values()
            )
        )
        # Scalar contexts can refer to any backing in the native admission snapshot.
        held = resources.retained_domain_uses
        runtime_resources_retained = (
            local_only
            and self.level == 3
            and self._config.get("platform") == "a5"
            and all(held.get(handle.allocation_id) is handle for handle in resources.live_domains.values())
            and all(
                self._live_domains.get(handle.name) is handle
                and handle.retain_after_run
                and not handle.released
                and not handle.freed
                and handle._config is not None
                and self._supports_early_domain_use(handle._config)
                for handle in held.values()
            )
        )
        orch._seal_run_resources(
            run_id, list(declared or ()), complete, runtime_resources_retained=runtime_resources_retained
        )

    def _set_comm_execution_fence(self, allocation_id: int, active: bool) -> None:
        orch = self._orch
        assert orch is not None
        orch._set_comm_execution_fence(allocation_id, active)

    def _use_domain(self, handle: CommDomainHandle) -> None:
        handle._require_ready()
        resources = self._building_run_resources if _callback_frame_for(self) is not None else None
        if resources is not None:
            self._record_domain_use(handle, resources)

    def _record_domain_use(self, handle: CommDomainHandle, resources: _RunResources) -> None:
        if handle.released:
            raise RuntimeError(f"domain {handle.name!r} is already released")
        local = not handle._global
        if handle.retain_after_run:
            with handle._run_use_lock:
                if handle.released:
                    raise RuntimeError(f"domain {handle.name!r} is already released")
                # The run owns the retirement path before the domain publishes
                # its use; interruption cannot strand a domain-only reference.
                resources.retained_domain_uses[self._domain_provenance_key(handle)] = handle
                handle._run_uses[id(resources)] = resources
        with resources.domain_lock:
            table = resources.live_domains if local else resources.live_global_domains
            table[handle.name] = handle
            if not handle.retain_after_run:
                resources.requires_ordered_cleanup = True
        release = self._release_domain_handle if local else self._release_global_domain_handle
        handle._release_fn = lambda released, owner=resources: release(released, owner)

    def register_ccu_callable(self, callable_handle):
        """Register a callable's CCU kernels in this Worker's comm context.

        The operation is independent of any communication window.  A later
        ``allocate_domain(..., workspace_engines=("ccu",))`` supplies the
        window used by a particular submission.
        """
        state = self._resolve_handle(callable_handle, expected_namespace="LOCAL_CHIP")
        if self.level != 3 or self._config.get("platform") != "a5":
            raise ValueError("CCU registration requires an L3 A5 Worker")
        if not getattr(state.target, "ccu_module_count", 0):
            raise ValueError("callable has no native CCU kernels")
        if state.eligible_worker_ids and not set(range(len(self._config.get("device_ids", ())))) <= set(
            state.eligible_worker_ids
        ):
            raise ValueError("CCU callable must be registered on every L3 chip worker")
        with self._control_admission("register_ccu_callable"):
            self._ensure_ccu_registration(callable_handle.digest)
        return callable_handle

    def _ensure_ccu_registration(self, digest):
        context_key = (self._worker, digest)
        if context_key not in self._ccu_context_registrations:
            self._ensure_comm_base()
            self._ccu_context_registrations[context_key] = self._ccu_registration_collective(digest)

    def _get_or_register_domain_ccu(self, domain, callable_handle, *, ccu_id, worker):
        from .ccu import CcuRegistrationHandle  # noqa: PLC0415

        with self._operation_lease("get_or_register_ccu", allow_continuation=True):
            if isinstance(ccu_id, bool) or not isinstance(ccu_id, int) or not 0 <= ccu_id < 2**32 - 1:
                raise ValueError("ccu_id must be a uint32 definition id below UINT32_MAX")
            state = self._resolve_handle(callable_handle, expected_namespace="LOCAL_CHIP")
            if self.level != 3 or self._config.get("platform") != "a5":
                raise ValueError("CCU registration requires an L3 A5 Worker")
            if not getattr(state.target, "ccu_module_count", 0):
                raise ValueError("callable has no native CCU kernels")
            domain._require_ready()
            if domain._config is None or "ccu" not in domain._config.workspace_engines:
                raise ValueError("domain must declare workspace_engines=('ccu',)")
            if isinstance(worker, bool) or not isinstance(worker, int) or worker not in domain.workers:
                raise ValueError("CCU registration worker must be a domain member Worker id")
            slot = self._next_level_slot(worker)
            if state.eligible_worker_ids and slot not in state.eligible_worker_ids:
                raise ValueError("CCU callable must be available on the target worker")
            key = (worker, callable_handle.digest, ccu_id)
            with domain._ccu_registration_lock:
                if key in domain._ccu_registrations:
                    binding = domain._ccu_registrations[key]
                    binding.require_live(self)
                    self._use_domain(domain)
                    return binding
            with self._control_admission("get_or_register_ccu"), domain._ccu_registration_lock:
                domain._require_ready()
                if domain._ccu_registration_failed:
                    raise RuntimeError("CCU registration cleanup is unconfirmed; domain cannot be reused")
                if key not in domain._ccu_registrations:
                    registration = self._register_domain_ccu(domain, callable_handle.digest, ccu_id, slot)
                    domain._ccu_registrations[key] = CcuRegistrationHandle(
                        domain,
                        self,
                        callable_handle,
                        ccu_id,
                        worker,
                        registration,
                        domain.allocation_id,
                        domain.generation,
                    )
                self._use_domain(domain)
                return domain._ccu_registrations[key]

    def _register_domain_ccu(self, domain, digest, ccu_id, worker):
        native = self._worker
        if native is None:
            raise RuntimeError("CCU registration requires an initialized Worker")
        self._ensure_comm_base()
        with self._alloc_id_lock:
            registration_context_id = self._next_alloc_id
            self._next_alloc_id += 1
        workers = domain._worker_slots
        payload = _CCU_DOMAIN_REQUEST.pack(domain.allocation_id, domain.generation, 9, digest, 0)
        payload += struct.pack("<QIII", registration_context_id, len(workers), workers.index(worker), ccu_id)
        payload += struct.pack(f"<{len(workers)}I", *workers)
        try:
            reply = native.control_payload(
                WorkerType.NEXT_LEVEL, worker, _CTRL_CCU_DOMAIN, payload, self._py_control_timeout_s
            )
            result = _CCU_DOMAIN_REQUEST.unpack_from(reply)[-1]
            if result != -1 and result <= 0:
                raise RuntimeError("CCU registration returned an invalid handle")
        except BaseException:
            # An unknown RPC outcome may leave a registration on the target.
            domain._ccu_registration_failed = True
            raise
        if result == -1:
            raise RuntimeError(f"CCU registration rejected on worker {self._next_level_id(worker)}; cleanup confirmed")
        return result

    def _prepare_ccu_submission(self, worker_ids, args_list, *, ccu_bindings):
        from .ccu import CcuRegistrationHandle  # noqa: PLC0415

        if self.level != 3 or self._config.get("platform") != "a5":
            raise ValueError("CCU submissions require an L3 A5 Worker")
        if self._building_run_resources is None:
            raise RuntimeError("CCU submission requires an orchestration callback")
        if isinstance(ccu_bindings, dict):
            by_slot = {self._next_level_slot(key): value for key, value in ccu_bindings.items()}
            if len(by_slot) != len(ccu_bindings) or set(by_slot) != set(worker_ids):
                raise ValueError("ccu_bindings must describe exactly the submitted workers")
            plans = [tuple(by_slot[chip]) for chip in worker_ids]
        else:
            common = tuple(ccu_bindings)
            plans = [common] * len(worker_ids)
        encoded_plans = []
        used_domains = {}
        for chip, plan in zip(worker_ids, plans):
            encoded = {}
            for binding in plan:
                if not isinstance(binding, CcuRegistrationHandle):
                    raise TypeError("ccu_bindings entries must be CcuRegistrationHandle objects")
                binding.require_live(self)
                if chip != self._next_level_slot(binding.worker):
                    raise ValueError("CCU binding used on a different worker from its registration")
                key = (binding.allocation_id, binding.ccu_id)
                value = (binding.allocation_id, binding.registration_id, binding.ccu_id)
                if key in encoded and encoded[key] != value:
                    raise ValueError("conflicting CCU definitions for one domain and ccu_id")
                encoded[key] = value
                used_domains[binding.allocation_id] = binding.domain
            encoded_plans.append(list(encoded.values()))
        return [args.with_ccu_bindings(plan) for args, plan in zip(args_list, encoded_plans)], used_domains

    def _ccu_registration_collective(self, digest) -> list[int]:
        """Register a callable once across the full L3/L2 communication context."""
        native = self._worker
        if native is None:
            raise RuntimeError("CCU registration requires an initialized Worker")
        workers = tuple(range(len(self._config.get("device_ids", ()))))
        if len(workers) < 2:
            raise ValueError("CCU registration requires at least two L3 chip workers")
        key = (digest, workers)
        with self._alloc_id_lock:
            if key not in self._ccu_registration_collectives:
                self._ccu_registration_collectives[key] = self._next_alloc_id
                self._next_alloc_id += 1
            collective_id = self._ccu_registration_collectives[key]
        results: list[int] = [0] * len(workers)
        errors: list[BaseException | None] = [None] * len(workers)

        def send(index, chip):
            try:
                payload = _CCU_DOMAIN_REQUEST.pack(8, 0, 5, digest, 0)
                payload += struct.pack("<QII", collective_id, len(workers), index)
                payload += struct.pack(f"<{len(workers)}I", *workers)
                reply = native.control_payload(
                    WorkerType.NEXT_LEVEL, chip, _CTRL_CCU_DOMAIN, payload, self._py_control_timeout_s
                )
                results[index] = _CCU_DOMAIN_REQUEST.unpack_from(reply)[-1]
            except BaseException as error:
                errors[index] = error

        with self._domain_control_mu:
            _start_and_join_threads(enumerate(workers), lambda item: send(*item), name_prefix="ccu-register-")
        for error in errors:
            if error is not None:
                raise error
        return results

    def _stop_run_ccu_domains(self, resources, native_error) -> None:
        if native_error is None or not resources.ccu_domains:
            return
        with self._ccu_terminal_lock:
            if self._ccu_terminal_error is None:
                workers = tuple(range(len(self._config.get("device_ids", ()))))
                pending_producer_confirmations = set(workers)
                pending_mission_stops = set(workers)

                def stop():
                    if not workers:
                        raise RuntimeError("CCU terminal cleanup has no participating chip workers")
                    self._confirm_ccu_terminal(_CCU_CONFIRM_PRODUCERS_STOPPED, pending_producer_confirmations)
                    self._confirm_ccu_terminal(_CCU_STOP_MISSIONS, pending_mission_stops)
                    for chip in workers:
                        buf = self._chip_shms[chip].buf
                        if buf is None:
                            raise RuntimeError("CCU stop confirmation lost its chip mailbox")
                        _mailbox_store_i32(_buffer_field_addr(buf, _OFF_CCU_PEERS_STOPPED), 1)

                self._cleanup_journal.add_once("native", "CCU terminal cleanup", stop)
                self._ccu_terminal_error = native_error
            self._drive_ccu_terminal_cleanup_locked()

    def _finish_ccu_terminal_cleanup(self) -> None:
        with self._ccu_terminal_lock:
            self._drive_ccu_terminal_cleanup_locked()

    def _drive_ccu_terminal_cleanup_locked(self) -> None:
        if self._ccu_terminal_error is not None:
            error = self._cleanup_journal.drive({("native", "CCU terminal cleanup")})
            if error is not None:
                raise error

    def _confirm_ccu_terminal(self, operation: int, pending: set[int]) -> None:
        if not pending:
            return
        native = self._worker
        if native is None:
            raise RuntimeError("CCU terminal cleanup lost its chip transports")
        chips = sorted(pending)
        errors: dict[int, BaseException] = {}

        def send(chip):
            try:
                payload = _CCU_DOMAIN_REQUEST.pack(0, 0, operation, bytes(32), 0)
                reply = native.control_payload(
                    WorkerType.NEXT_LEVEL, chip, _CTRL_CCU_DOMAIN, payload, self._py_control_timeout_s
                )
                if _CCU_DOMAIN_REQUEST.unpack_from(reply)[-1] != 0:
                    raise RuntimeError(f"CCU terminal phase {operation} remains unconfirmed on chip {chip}")
            except BaseException as error:
                errors[chip] = error

        _start_and_join_threads(chips, send, name_prefix="ccu-terminal-")
        pending.intersection_update(errors)
        for chip in chips:
            if chip in errors:
                raise errors[chip]

    def _domain_serialization(self):
        return contextlib.nullcontext() if _callback_frame_for(self) is not None else self._submit_mu.exclusive()

    def _retain_native_domains(self, resources: _RunResources) -> None:
        """Retain native context backing before entering a graph callback.

        Native preparation borrows all eligible domains, including contexts
        passed as scalars. Logical release revokes application access but cannot
        remove a backing from this admission snapshot until physical free.
        This lock is never acquired by per-task provenance validation.
        """
        if self.level != 3:
            return
        with self._domain_lifetime_mu:
            for handle in tuple(self._live_domains.values()):
                if handle.retain_after_run and not handle.freed:
                    self._retained_domain_backings[handle.allocation_id] = handle
            for key, handle in self._retained_domain_backings.items():
                if not handle._global:
                    self._retain_backing(resources, key, handle)

    @staticmethod
    def _retain_backing(resources: _RunResources, key: _DomainAllocationKey, handle: CommDomainHandle) -> None:
        with handle._run_use_lock:
            resources.retained_domain_uses[key] = handle
            handle._run_uses[id(resources)] = resources

    def _retain_mpi_chip_domains(self, worker_id: int) -> None:
        # An L2 refuses unmap while any task is prepared or running, even a
        # task with only Host arguments. This protects the physical window
        # without registering a task binding for the window.
        resources = self._building_run_resources
        if resources is None:
            return
        with self._domain_lifetime_mu:
            for key, handle in self._retained_domain_backings.items():
                if handle._global and worker_id in handle._worker_slots and key not in resources.retained_domain_uses:
                    self._retain_backing(resources, key, handle)

    @contextlib.contextmanager
    def _domain_release_scope(self, handle: CommDomainHandle):
        with self._operation_lease("release_domain", allow_continuation=True), self._domain_serialization():
            with self._hierarchical_start_cv:
                if self._domain_window_has_exports_locked(handle):
                    raise BufferError("external domain window exports must retire before release")
            if not handle.released and not handle._initialization_failed:
                self._use_domain(handle)
            yield

    def _domain_window_has_exports_locked(self, handle: CommDomainHandle) -> bool:
        return any(owner is handle for _, owner in self._domain_window_exports.values())

    def export_comm_domain_window(self, handle: CommDomainHandle, domain_rank: int) -> DomainWindowExport:
        """Retain one local Fabric window for a trusted process on its device's host."""
        pending: list[tuple[DomainWindowExport, CommDomainHandle]] = []
        try:
            return self._export_comm_domain_window_guarded(handle, domain_rank, pending)
        except BaseException:
            if pending:
                with self._hierarchical_start_cv:
                    lease = pending[0]
                    if self._domain_window_exports.get(lease[0].token) is lease:
                        del self._domain_window_exports[lease[0].token]
            raise

    def _export_comm_domain_window_guarded(
        self, handle: CommDomainHandle, domain_rank: int, pending: list[tuple[DomainWindowExport, CommDomainHandle]]
    ) -> DomainWindowExport:
        with (
            self._operation_lease("export_comm_domain_window"),
            self._domain_serialization(),
            self._hierarchical_start_cv,
        ):
            if self._lifecycle is not _Lifecycle.READY:
                raise RuntimeError("export_comm_domain_window requires a ready Worker")
            table = self._live_global_domains if handle._global else self._live_domains
            if table.get(handle.name) is not handle or not handle.retain_after_run:
                raise ValueError("window export requires a live retained communication domain owned by this Worker")
            handle._require_live()
            member = handle.member(operator.index(domain_rank))
            if not handle._fabric_windows:
                raise ValueError("window export requires an A3 Fabric communication domain")
            fabric_handle, mapping_bytes, device_id = handle._fabric_windows[member.domain_rank]
            self._export_sequence += 1
            exported = DomainWindowExport(
                handle.ref.owner_instance_id,
                handle.domain_id,
                handle.generation,
                member.domain_rank,
                self._export_sequence,
                device_id,
                fabric_handle,
                mapping_bytes,
                handle.requested_window_size,
            )
            lease = (exported, handle)
            pending.append(lease)
            self._domain_window_exports[exported.token] = lease
            return exported

    def release_comm_domain_window(self, exported: DomainWindowExport) -> None:
        """Retire a window lease after external accesses, registration and mapping are closed."""
        with self._hierarchical_start_cv:
            lease = self._domain_window_exports.get(exported.token)
            if lease is None or lease[0] != exported:
                raise ValueError("no matching live domain window export")
            del self._domain_window_exports[exported.token]

    def _get_domain(
        self, name: str | CommDomainRef, context_domains: list[CommDomainHandle] | None = None
    ) -> CommDomainHandle:
        with self._operation_lease("get_domain", allow_continuation=True), self._domain_serialization():
            live = self.live_domains
            if isinstance(name, str):
                handle = live.get(name)
                if handle is None:
                    raise KeyError(f"no live communication domain {name!r}")
            else:
                handle = next((handle for handle in live.values() if handle._ref == name), None)
                if handle is None:
                    state = self._global_node_domain_for_ref(name)
                    if state is None or state.phase is not GlobalDomainPhase.COMMIT or state.view is None:
                        raise KeyError("communication domain reference has no live grant on this node")
                    if state.borrowed_handle is None:
                        command = state.command
                        local = {context.domain_rank: context.buffers for context in state.contexts.values()}
                        if len(command.members) != len(state.view.members):
                            raise ValueError("domain member count differs from the granted view")
                        node_ids = {
                            wire.node_worker_id: member.node_worker_id
                            for wire, member in zip(command.members, state.view.members)
                        }
                        state.borrowed_handle = CommDomainHandle(
                            name=command.name,
                            members=tuple(
                                replace(member, buffers=local.get(member.domain_rank, {}))
                                for member in state.view.members
                            ),
                            buffers=command.buffers,
                            contexts=state.view.contexts,
                            _domain_ranks={worker: ctx.domain_rank for worker, ctx in state.contexts.items()},
                            attachments=tuple(
                                replace(row, node_worker_id=node_ids[row.node_worker_id]) for row in command.attachments
                            ),
                            domain_id=command.domain_id,
                            generation=command.generation,
                            mapping_size=state.view.mapping_size,
                            requested_window_size=command.window_size,
                            retain_after_run=command.retain_after_run,
                            ref=name,
                            _release_fn=None,
                        )
                    return state.borrowed_handle
            if context_domains is None:
                self._use_domain(handle)
            else:
                context_domains.append(handle)
            return handle

    def _check_domain_allocation_admission(self) -> None:
        # A different backend can finish a failed release while the caller is
        # waiting for the collective lock. No rank has received this request.
        try:
            self._require_no_ordered_cleanup_failure("allocate_domain")
        except RuntimeError as exc:
            raise _DomainAdmissionStopped(str(exc)) from exc
        with self._alloc_id_lock:
            error = self._comm_domain_error or next(iter(self._comm_domain_alloc_errors.values()), None)
            if error is not None:
                raise _DomainAdmissionStopped("communication domain admission stopped after backend failure") from error

    def _allocate_domain(  # noqa: PLR0912, PLR0915 -- input validation, admission and publication share one ordered transaction
        self,
        *,
        name: str,
        config: DomainConfig,
    ) -> CommDomainHandle:
        workers: tuple[int, ...] = config.members
        window_size = config.window_size
        buffers = config.specs()
        workspace_mask = config.workspace_mask()
        memory_source = config.memory_source
        retain_host = memory_source == AddressSpace.HOST and self._supports_early_domain_use(config)
        urma_config = config.urma_config()
        ccu_mode = ("ms", "sched").index(config.ccu_config().mode)
        rdma_config = config.rdma_config()
        # Admission is the run() lease that the driving orchestrator holds;
        # validation checks resource presence rather than the public lifecycle,
        # so an allocation admitted before concurrent close still drains.
        # Buffer carving is checked before communicator/device side effects.
        resources = _validate_domain_allocation(self, name, workers, window_size, buffers)

        # Lazy base communicator: first orch.allocate_domain on this Worker
        # triggers HCCL RootInfo handshake + EnablePeerAccess on every chip.
        # Cheap enough to do once per Worker; defers cost from init() (which
        # used to pre-bootstrap) to the first DAG that actually needs comm.
        with self._domain_control_mu:
            self._check_domain_allocation_admission()
            self._ensure_comm_base()

        with self._alloc_id_lock:
            allocation_id = self._next_alloc_id
            self._next_alloc_id += 1

        # Stage per-chip request shms (domain_rank differs per chip) and a
        # per-chip reply shm.  We let the chip child write back its own slot.
        buffer_count = len(buffers)
        req_size = _DOMAIN_REQ_HEADER.size + buffer_count * 8 + len(workers) * 4
        host_names = {}
        if memory_source == AddressSpace.HOST:
            # Host windows belong to this startup tree even before allocation replies arrive.
            kind = "a3" if self._config.get("platform") == "a2a3" else "h"
            prefix = f"{kind}-{os.getpgrp():x}-"
            nonce_length = 18 - len(prefix)  # The startup-tree prefix takes 12 bytes.
            for chip in workers:
                host_name = _shm_name(self._shm_token, prefix + uuid.uuid4().hex[:nonce_length])
                assert host_name is not None
                host_names[chip] = host_name
            req_size += _CTRL_SHM_NAME_BYTES
        fabric_offset = _DOMAIN_REPLY_HEADER.size + buffer_count * 8
        reply_size = fabric_offset + _DOMAIN_REPLY_FABRIC.size
        # Precompute worker → dense rank for O(1) lookup in the staging /
        # context loops below (and again in _release_domain_handle).  Without
        # this, `workers.index(chip_idx)` makes the hot path quadratic.
        worker_to_rank = {w: r for r, w in enumerate(workers)}
        device_ids = self._native_comm_workers()
        base_ranks = {worker: rank for rank, worker in enumerate(device_ids)}

        handle: CommDomainHandle | None = None
        contexts: dict[int, ChipDomainContext] = {}
        previous_ordered_cleanup = resources.requires_ordered_cleanup

        def allocate(staged_shms: _SharedMemoryOwner) -> CommDomainHandle:  # noqa: PLR0912 -- ordered allocation and rollback
            nonlocal handle
            request_shms: dict[int, SharedMemory] = {}
            reply_shms: dict[int, SharedMemory] = {}
            dispatch_started = False
            try:
                for chip_idx in workers:
                    req = staged_shms.create(req_size)
                    request_shms[chip_idx] = req
                    req_buf = req.buf
                    assert req_buf is not None
                    _DOMAIN_REQ_HEADER.pack_into(
                        req_buf,
                        0,
                        int(allocation_id),
                        int(len(workers)),
                        int(worker_to_rank[chip_idx]),  # domain_rank
                        int(window_size),
                        int(buffer_count),
                    )
                    struct.pack_into(
                        "<I",
                        req_buf,
                        _DOMAIN_WORKSPACE_MASK_OFFSET,
                        workspace_mask,
                    )
                    _DOMAIN_WORKSPACE_CONFIG.pack_into(
                        req_buf,
                        _DOMAIN_WORKSPACE_CONFIG_OFFSET,
                        urma_config.jetties_per_aiv,
                        urma_config.sq_depth,
                        ccu_mode,
                        rdma_config.qp_num,
                        rdma_config.base_port or 0,
                        rdma_config.roce_ips[worker_to_rank[chip_idx]].encode("ascii") if rdma_config.roce_ips else b"",
                    )
                    nbytes_off = _DOMAIN_REQ_HEADER.size
                    if buffer_count:
                        struct.pack_into(f"<{buffer_count}Q", req_buf, nbytes_off, *[int(b.nbytes) for b in buffers])
                    rank_ids_off = nbytes_off + buffer_count * 8
                    struct.pack_into(f"<{len(workers)}I", req_buf, rank_ids_off, *[base_ranks[w] for w in workers])
                    if chip_idx in host_names:
                        struct.pack_into("<I", req_buf, _DOMAIN_RETAIN_HOST_OFFSET, retain_host)
                        host_name_offset = rank_ids_off + len(workers) * 4
                        struct.pack_into("32s", req_buf, host_name_offset, host_names[chip_idx].encode("ascii"))
                    reply = staged_shms.create(reply_size)
                    reply_shms[chip_idx] = reply

                # Ownership is complete before a chip can commit an allocation.
                # Until the replies are sampled, every requested rank is retained
                # conservatively; an interrupted sampler may cost a failed release,
                # but cannot make an allocated window unreachable.
                handle = CommDomainHandle(
                    name=name,
                    workers=workers,
                    contexts={},
                    allocation_id=allocation_id,
                    _release_fn=lambda released, owner=resources: self._release_domain_handle(released, owner),
                    _release_scope=self._domain_release_scope,
                    requested_window_size=window_size,
                    _domain_size=len(workers),
                    _domain_ranks=worker_to_rank,
                    memory_source=memory_source,
                )
                handle._allocation_pending = True  # noqa: SLF001 -- owner controls publication/rollback
                self._live_domains[name] = handle
                resources.live_domains[name] = handle
                resources.requires_ordered_cleanup = True

                # Every owner reports its cleanup obligation, including failed
                # initialization that must keep exports alive until all peers
                # finish importing. Dispatch joins all requests before the fence
                # sweep aborts these unpublished allocations. RPC success alone
                # cannot identify the ranks that still hold resources.
                if len(workers) > 1:
                    self._set_comm_execution_fence(allocation_id, True)
                dispatch_started = True
                try:
                    references = self._dispatch_control_domain(
                        workers=workers,
                        request_shms=request_shms,
                        reply_shms=reply_shms,
                        op="alloc",
                        allocation_id=allocation_id,
                    )

                    fabric_windows = []
                    identities: set[CanonicalIdentity] = set()
                    for chip_idx in workers:
                        reply_buf = reply_shms[chip_idx].buf
                        assert reply_buf is not None
                        (committed, device_ctx, local_window_base, actual_window_size, reply_buffer_count) = (
                            _DOMAIN_REPLY_HEADER.unpack_from(reply_buf, 0)
                        )
                        if committed != 1:
                            raise RuntimeError(f"allocate_domain: chip {chip_idx} reported success without committing")
                        if reply_buffer_count != buffer_count or actual_window_size < window_size:
                            raise RuntimeError(
                                f"allocate_domain: chip {chip_idx} reply buffer_count={reply_buffer_count}, "
                                f"mapping_size={actual_window_size}; requested {buffer_count}, {window_size}"
                            )
                        ptrs: list[int] = []
                        if buffer_count:
                            ptrs = list(struct.unpack_from(f"<{buffer_count}Q", reply_buf, _DOMAIN_REPLY_HEADER.size))
                        has_fabric, fabric_handle = _DOMAIN_REPLY_FABRIC.unpack_from(reply_buf, fabric_offset)
                        if has_fabric:
                            fabric_windows.append((fabric_handle, int(actual_window_size), int(device_ids[chip_idx])))
                        host_mapping = None
                        if chip_idx in host_names:
                            host_mapping = HostBufferMapping(host_names[chip_idx], int(actual_window_size))
                            handle._host_mappings.append(host_mapping)
                        if self._is_remote_chip(chip_idx):
                            records = self._domain_slice_records(references[chip_idx], buffers, identities, remote=True)
                            named_buffers = {
                                spec.name: buffer_reference(
                                    desc, owner_worker_id=self._next_level_id(chip_idx), remote_ref=(key, generation)
                                )
                                for spec, (desc, key, generation) in zip(buffers, records)
                            }
                        else:
                            named_buffers = {
                                b.name: self._domain_slice(ptrs[i], b.nbytes, chip_idx) for i, b in enumerate(buffers)
                            }
                        if host_mapping is not None:
                            for backing in named_buffers.values():
                                backing.shm = host_mapping
                        contexts[chip_idx] = ChipDomainContext(
                            name=name,
                            domain_rank=worker_to_rank[chip_idx],
                            domain_size=len(workers),
                            device_ctx=int(device_ctx),
                            local_window_base=int(local_window_base),
                            actual_window_size=int(actual_window_size),
                            buffers=named_buffers,
                        )
                    handle.contexts = contexts
                    if len(fabric_windows) == len(workers):
                        handle._fabric_windows = tuple(fabric_windows)
                except _DomainAdmissionStopped:
                    dispatch_started = False
                    raise
                finally:
                    if dispatch_started:
                        if any(_domain_reply_ownership(reply_shms[w]) == 0 for w in workers):
                            with self._alloc_id_lock:
                                if self._comm_domain_error is None:
                                    self._comm_domain_error = RuntimeError("allocation ownership reply is unconfirmed")
                        committed = tuple(w for w in workers if _domain_reply_committed(reply_shms.get(w)))
                        handle._worker_slots = handle.workers = committed
                        if not committed:
                            if all(_domain_reply_ownership(reply_shms[w]) == _DOMAIN_REPLY_REJECTED for w in workers):
                                if len(workers) > 1:
                                    self._set_comm_execution_fence(allocation_id, False)
                                with self._alloc_id_lock:
                                    self._comm_domain_alloc_errors.pop(allocation_id, None)
                            if self._live_domains.get(name) is handle:
                                self._live_domains.pop(name)
                            if resources.live_domains.get(name) is handle:
                                resources.live_domains.pop(name)
                            resources.requires_ordered_cleanup = previous_ordered_cleanup
            except BaseException:  # noqa: BLE001
                if handle is not None and not dispatch_started:
                    if len(workers) > 1:
                        self._set_comm_execution_fence(allocation_id, False)
                    if self._live_domains.get(name) is handle:
                        self._live_domains.pop(name)
                    if resources.live_domains.get(name) is handle:
                        resources.live_domains.pop(name)
                    resources.requires_ordered_cleanup = previous_ordered_cleanup
                raise
            assert handle is not None
            return handle

        def publish_provenance() -> None:
            assert handle is not None
            # The backend windows are now live: record each chip's window base
            # and every carved buffer pointer before the lifecycle publishes
            # success back to the interruptible caller.
            with self._child_prov_lock:
                # Only the carved buffers are registered: the window itself is named by no public
                # Buffer -- `ChipDomainContext` exposes `local_window_base` as a bare address -- so
                # no operand can reach it and nothing would resolve an entry for it.
                for ctx in contexts.values():
                    for buf in ctx.buffers.values():
                        self._record_device_alloc(buf, domain_allocation_id=allocation_id)
                        if buf._remote_ref is not None:
                            self._mpi_native_slices_live.add(buf.identity)
            handle._allocation_pending = False  # noqa: SLF001 -- every member committed before publication

        published_handle = _run_with_owned_shared_memory(
            len(workers) * 2,
            allocate,
            name_prefix="shm-domain-alloc-lifecycle-",
            after_success=publish_provenance,
        )
        assert handle is not None and published_handle is handle
        return handle

    def _release_domain_handle(self, handle: CommDomainHandle, resources: _RunResources) -> None:
        """Mark a handle for release.  Actual backend free is deferred.

        Called by ``CommDomainHandle.release()``.  We do NOT drive
        ``CTRL_RELEASE_DOMAIN`` here because the orch function is allowed
        to have already submitted DAG tasks that capture the handle's
        ``device_ctx`` / ``buffers``.  Those tasks must see live
        memory through execution; the queue is drained by
        ``_execute_pending_domain_releases`` once the owning run's fence fires.

        ``resources`` belongs to the latest accepted use. After it retires,
        reclamation still waits for any earlier consumer with an outstanding fence.
        """
        if self._worker is None:
            return
        seal_host_mappings(handle._host_mappings)
        self._drop_domain_allocs(handle.allocation_id)
        with resources.domain_lock:
            if not resources.retired and not handle._release_deferred:
                # Publish the fence-owned claim before retiring either live
                # registry. If append is interrupted, those registries still
                # make the allocation reachable by the end-of-run/close sweep.
                resources.requires_ordered_cleanup = True
                resources.pending_release_domains.append(handle)
                if resources.live_domains.get(handle.name) is handle:
                    resources.live_domains.pop(handle.name)
                # Pop from _live_domains so a subsequent allocation in this
                # run can reuse the name. The pending claim keeps the old
                # allocation alive until the fence drains it.
                if self._live_domains.get(handle.name) is handle:
                    self._live_domains.pop(handle.name)
                return
        # An earlier consumer can still own the storage after this run retires.
        # Its retained-use record keeps the handle reachable after name removal.
        try:
            if self._free_domain_after_fence(handle):
                self._discard_deferred_domain_release(handle)
        except CommTeardownDeferred:
            self._defer_retryable_domain_release(handle)
            raise
        except _DeferredReleaseInterrupted as interrupted:
            attempt = handle._active_release_attempt  # noqa: SLF001 -- owned by the public release caller
            if attempt is not None and attempt.owner_thread_id == threading.get_ident():
                attempt.join_interrupt = interrupted.interrupt
                raise interrupted.deferred
            raise interrupted.interrupt from interrupted.deferred
        except BaseException:
            self._defer_domain_retirement(handle)
            raise
        with resources.domain_lock:
            if resources.live_domains.get(handle.name) is handle:
                resources.live_domains.pop(handle.name)
            if self._live_domains.get(handle.name) is handle:
                self._live_domains.pop(handle.name)

    def _retire_run_domains(self, resources: _RunResources) -> None:
        """Close this run's deferred-release path and free anything left on it.

        A release that read `retired` as False contends for `domain_lock`, so
        it has either already appended (and is drained here) or observes
        retirement and frees itself.
        """
        with resources.domain_lock:
            resources.domains_fenced = True
            resources.retired = True
            resources.live_global_domains.clear()
            resources.live_domains.clear()
            stragglers = resources.pending_release_domains.copy()
            global_stragglers = resources.pending_release_global_domains.copy()
        if not stragglers and not global_stragglers and not resources.retained_domain_uses:
            return

        straggler_ids = {id(handle) for handle in (*stragglers, *global_stragglers)}

        def retire_use(handle: CommDomainHandle) -> None:
            try:
                # A clean backend deferral belongs to explicit release or close.
                # A later native lifetime hold does not own that retry.
                if (
                    handle.released
                    and not handle._release_deferred
                    and id(handle) not in straggler_ids
                    and id(handle) not in resources.sweep_attempted_domain_ids
                ):
                    self._free_domain_after_fence(handle)
            except CommTeardownDeferred:
                resources.sweep_attempted_domain_ids.add(id(handle))
                self._defer_retryable_domain_release(handle)
                raise
            except _DeferredReleaseInterrupted:
                resources.sweep_attempted_domain_ids.add(id(handle))
                raise
            except BaseException:
                self._defer_domain_retirement(handle)
                raise
            finally:
                with handle._run_use_lock:
                    handle._run_uses.pop(id(resources), None)
                resources.retained_domain_uses.pop(self._domain_provenance_key(handle), None)

        if not stragglers and not global_stragglers:
            _raise_cleanup_first(retire_use, list(resources.retained_domain_uses.values()))
            return

        _raise_cleanup_first(
            lambda drain: drain(),
            (
                lambda: self._drain_pending_domain_snapshot(resources, stragglers),
                lambda: self._drain_pending_global_domain_snapshot(resources, global_stragglers),
                lambda: _raise_cleanup_first(retire_use, list(resources.retained_domain_uses.values())),
            ),
        )

    def _drain_pending_domain_snapshot(self, resources: _RunResources, pending: list[CommDomainHandle]) -> None:
        """Free a snapshot while each source-queue claim stays durable."""

        def _remove_pending(handle: CommDomainHandle) -> None:
            with resources.domain_lock:
                for index, candidate in enumerate(resources.pending_release_domains):
                    if candidate is handle:
                        del resources.pending_release_domains[index]
                        break

        def _release(handle: CommDomainHandle) -> None:
            try:
                if self._free_domain_after_fence(handle) is False:
                    return
            except _DomainReleaseMarkerCleanupError:
                _remove_pending(handle)
                raise
            except CommTeardownDeferred:
                resources.sweep_attempted_domain_ids.add(id(handle))
                self._defer_retryable_domain_release(handle)
                _remove_pending(handle)
                raise
            except _DeferredReleaseInterrupted:
                resources.sweep_attempted_domain_ids.add(id(handle))
                _remove_pending(handle)
                raise
            except BaseException:
                self._defer_domain_retirement(handle)
                raise
            # Retire only after exact-once backend success. An interruption
            # before this deletion leaves a replayable claim; an interruption
            # after it is safe because the allocation is already gone.
            _remove_pending(handle)

        _raise_cleanup_first(_release, pending)

    def _drain_pending_global_domain_snapshot(
        self,
        resources: _RunResources,
        pending: list[GlobalCommDomainHandle],
    ) -> None:
        """Free global-domain claims without dropping unfinished cleanup debt."""

        def _release(handle: GlobalCommDomainHandle) -> None:
            try:
                # Any earlier unfenced consumer owns the next reclamation
                # attempt through its retained-use record, even in reverse wait order.
                self._free_global_domain_after_fence(handle)
            except CommTeardownDeferred:
                resources.sweep_attempted_domain_ids.add(id(handle))
                self._defer_retryable_domain_release(handle)
                with resources.domain_lock:
                    for index, candidate in enumerate(resources.pending_release_global_domains):
                        if candidate is handle:
                            del resources.pending_release_global_domains[index]
                            break
                raise
            except _DeferredReleaseInterrupted:
                resources.sweep_attempted_domain_ids.add(id(handle))
                with resources.domain_lock:
                    for index, candidate in enumerate(resources.pending_release_global_domains):
                        if candidate is handle:
                            del resources.pending_release_global_domains[index]
                            break
                raise
            except BaseException:
                self._defer_domain_retirement(handle)
                raise
            with resources.domain_lock:
                for index, candidate in enumerate(resources.pending_release_global_domains):
                    if candidate is handle:
                        del resources.pending_release_global_domains[index]
                        break

        _raise_cleanup_first(_release, pending)

    @staticmethod
    def _domain_free_reclaimed(results: dict[int, BaseException | None], key: int) -> bool:
        return key in results and (results[key] is None or isinstance(results[key], _DomainReleaseMarkerCleanupError))

    def _defer_domain_retirement(self, handle: CommDomainHandle) -> None:
        local = not handle._global
        allocation_id = handle.allocation_id if local else handle.domain_id
        results = self._domain_free_results if local else self._global_domain_free_results

        def retire() -> None:
            if self._domain_free_reclaimed(results, allocation_id):
                handle._mark_freed()  # noqa: SLF001 -- runtime owns this transition
            if not handle.freed:
                raise RuntimeError(f"domain {handle.name!r}: window reclamation is unconfirmed")

        with self._hierarchical_start_cv:
            handle._mark_release_terminal()  # noqa: SLF001 -- runtime owns this transition
            self._cleanup_journal.discard("domain-deferred", f"{local}:{allocation_id}")
            self._cleanup_journal.add_once("domain-retirement", f"{local}:{allocation_id}", retire)
            if self._ordered_cleanup_error is None and not self._domain_free_reclaimed(results, allocation_id):
                self._ordered_cleanup_error = RuntimeError(
                    f"domain {handle.name!r}: release is unconfirmed; close Worker"
                )
            table = self._live_domains if local else self._live_global_domains
            if table.get(handle.name) is handle:
                table.pop(handle.name)

    def _free_domain_after_fence(self, handle: CommDomainHandle) -> bool:
        # Admission snapshots and physical reclamation are mutually exclusive.
        # Do not use _submit_mu here: a graph callback may be waiting for this
        # run's finalizer while holding that serializer.
        with self._domain_lifetime_mu:
            if not handle._global and handle.retain_after_run and not handle.freed:
                self._retained_domain_backings[handle.allocation_id] = handle
            try:
                return self._free_domain_after_fence_locked(handle)
            finally:
                if handle.freed:
                    self._retained_domain_backings.pop(self._domain_provenance_key(handle), None)

    def _free_domain_after_fence_locked(self, handle: CommDomainHandle) -> bool:
        """Back-end free for a handle whose owning run has retired.

        Tolerates a handle the end-of-run sweep already freed: the sweep works
        from a snapshot, so a release taken after that snapshot reaches here
        for a domain that is already gone.

        A failed release propagates and stops further admission through the
        ordered-cleanup failure path. Already registered users retain the
        backing until their completion fences are confirmed.
        """
        if handle.freed:
            return True
        seal_host_mappings(handle._host_mappings)
        try:
            allocation_id = self._domain_provenance_key(handle)
            self._drop_domain_allocs(allocation_id)
        except BaseException:
            self._defer_domain_retirement(handle)
            raise
        with handle._run_use_lock:
            if any(not use.domains_fenced for use in handle._run_uses.values()):
                return False
        # Release has revoked new use. Backend reclamation takes provenance
        # locks, so it cannot run while holding the per-domain use lock.
        return self._free_domain_without_active_uses(handle)

    def _discard_deferred_domain_release(self, handle: CommDomainHandle) -> None:
        local = not handle._global  # noqa: SLF001 -- runtime owns domain identity
        key = handle.allocation_id if local else handle.domain_id
        with self._hierarchical_start_cv:
            self._cleanup_journal.discard("domain-deferred", f"{local}:{key}")

    def _defer_retryable_domain_release(self, handle: CommDomainHandle) -> None:
        handle._mark_release_deferred()  # noqa: SLF001 -- runtime owns the release state
        local = not handle._global  # noqa: SLF001 -- runtime owns domain identity
        allocation_id = handle.allocation_id if local else handle.domain_id

        def retry() -> None:
            if handle.freed:
                self._discard_deferred_domain_release(handle)
                return
            table = self._live_domains if local else self._live_global_domains
            try:
                freed = self._free_domain_after_fence(handle) if local else self._free_global_domain_after_fence(handle)
            except CommTeardownDeferred:
                raise
            except _DeferredReleaseInterrupted as interrupted:
                raise interrupted.interrupt from interrupted.deferred
            except BaseException:
                if table.get(handle.name) is handle:
                    table.pop(handle.name)
                raise
            if freed or handle.freed:
                self._discard_deferred_domain_release(handle)
                if table.get(handle.name) is handle:
                    table.pop(handle.name)
                return
            raise CommTeardownDeferred(f"domain {handle.name!r}: active uses have not retired")

        with self._hierarchical_start_cv:
            self._cleanup_journal.add_once("domain-deferred", f"{local}:{allocation_id}", retry)

    def _free_domain_without_active_uses(self, handle: CommDomainHandle) -> bool:
        if handle.freed:
            self._discard_deferred_domain_release(handle)
            return True
        try:
            local = not handle._global
            results = self._domain_free_results if local else self._global_domain_free_results
            key = handle.allocation_id if local else handle.domain_id
            if self._worker is None and not self._domain_free_reclaimed(results, key):
                raise RuntimeError(f"domain {handle.name!r}: window reclamation is unconfirmed")
            release = self._release_domain_now if local else self._release_global_domain_now
            release(handle)
        except _DomainReleaseMarkerCleanupError:
            handle._mark_freed()  # noqa: SLF001 -- confirmed physical reclamation
            self._discard_deferred_domain_release(handle)
            raise
        except CommTeardownDeferred:
            raise
        except _DeferredReleaseInterrupted:
            raise
        except BaseException:
            self._defer_domain_retirement(handle)
            raise
        handle._mark_freed()  # noqa: SLF001 -- runtime owns this transition
        self._discard_deferred_domain_release(handle)
        return True

    def _execute_pending_domain_releases(self, resources: _RunResources) -> None:
        """Drive CTRL_RELEASE_DOMAIN for every queued handle.  Must run
        after ``self._orch._wait_run()`` so chip-side tasks have completed
        their use of the domain memory.

        Per-handle best-effort: one failing release never strands the rest, and
        the first error is raised once all are attempted.
        """
        # Snapshot under the same lock release() uses to append. Keep every
        # claim in the source queue while the backend call is in flight: a
        # release appended after this snapshot then remains for retirement's
        # final drain instead of being erased by an unlocked clear().
        with resources.domain_lock:
            pending = list(resources.pending_release_domains)
        self._drain_pending_domain_snapshot(resources, pending)

    def _release_domain_now(self, handle: CommDomainHandle) -> None:
        """Synchronous backend release for one handle, exactly once.

        Used by the deferred-release path and by the abort/close cleanup
        helpers. The first caller drives the release; a second caller for the
        same allocation blocks until that release finishes and then sees its
        outcome, so it never issues a duplicate CTRL_RELEASE_DOMAIN and never
        reports success early. Returning before the owner finished would let a
        caller mark the handle freed, drop it from ``_live_domains`` and — on
        the close() path — tear down the mailboxes the release is still using.

        A failure is replayed to every later caller rather than retried, so the
        sweeps keep the handle in ``_live_domains`` as a detectable residual.
        """
        if self._worker is None:
            return
        with self._hierarchical_start_cv:
            if self._domain_window_has_exports_locked(handle):
                raise BufferError("external domain window exports must retire before release")
        with self._domain_free_mu:
            if handle.allocation_id in self._domain_free_results:
                failure = self._domain_free_results[handle.allocation_id]
                if failure is not None:
                    raise failure
                return
            # Absence means no backend attempt has been claimed. Once the
            # isolated target is admitted it publishes a conservative outcome
            # before the backend call, so even failure to store the real
            # post-RPC result cannot turn a committed free back into an
            # apparently unclaimed allocation that a waiter replays. Publishing
            # inside the target matters: an interruption before admission must
            # leave the allocation retryable because no backend work began.
            unpublished_outcome = RuntimeError(
                "CommDomain backend release outcome publication was interrupted; refusing to replay the free"
            )
            result = _IsolatedCallResult()

            def release_claim() -> None:
                self._domain_free_results[handle.allocation_id] = unpublished_outcome
                try:
                    self._release_domain_claimed(handle)
                except CommTeardownDeferred:
                    self._domain_free_results.pop(handle.allocation_id, None)
                    raise
                except BaseException as exc:
                    self._domain_free_results[handle.allocation_id] = exc
                    raise

            # The operation and its success publication run outside the
            # caller's async-exception boundary while contenders remain behind
            # _domain_free_mu. A KeyboardInterrupt after helper completion can
            # propagate, but a retry already observes the committed outcome.
            try:
                _run_isolated_call(
                    result,
                    release_claim,
                    name_prefix="simpler-domain-free-",
                    after_success=lambda: self._domain_free_results.__setitem__(handle.allocation_id, None),
                )
            except KeyboardInterrupt as interrupt:
                if not isinstance(result.error, CommTeardownDeferred):
                    raise
                self._defer_retryable_domain_release(handle)
                raise _DeferredReleaseInterrupted(interrupt, result.error) from result.error
            if result.error is not None:
                raise result.error
            if not result.completed:
                raise RuntimeError("CommDomain backend release did not publish an outcome")

    def _release_domain_claimed(self, handle: CommDomainHandle) -> None:
        """Drive CTRL_RELEASE_DOMAIN. Caller holds this allocation's claim."""
        backend_release = getattr(handle, "_backend_release", None)
        if backend_release is not None:
            self._drop_domain_allocs(handle.allocation_id)
            backend_release()
            if self._live_domains.get(handle.name) is handle:
                self._live_domains.pop(handle.name)
            return
        workers = handle._worker_slots
        # Release payload is just the fixed header — no rank_ids tail; the
        # backend looked them up from its own per-allocation record at
        # alloc time and doesn't need them again.
        req_size = _DOMAIN_REQ_HEADER.size

        def release(request_owner: _SharedMemoryOwner) -> None:
            # Revoke provenance BEFORE the physical free: once release begins
            # the domain's pointers are no longer dispatchable. Dropping first
            # makes an interrupted/failed release a recoverable leak instead of
            # leaving a use-after-free validation window.
            self._drop_domain_allocs(handle.allocation_id)
            request_shms: dict[int, SharedMemory] = {}
            for chip_idx in workers:
                req = request_owner.create(req_size)
                request_shms[chip_idx] = req
                req_buf = req.buf
                assert req_buf is not None
                _DOMAIN_REQ_HEADER.pack_into(
                    req_buf,
                    0,
                    int(handle.allocation_id),
                    int(handle._domain_size),  # noqa: SLF001 -- backend release identity belongs to the handle
                    int(handle._domain_ranks[chip_idx]),  # noqa: SLF001 -- preserve the allocation-time rank
                    int(handle._allocation_pending),  # noqa: SLF001 -- unpublished rollback skips collective
                    0,  # buffer_count — ignored on release
                )
            self._dispatch_control_domain(
                workers=workers,
                request_shms=request_shms,
                reply_shms=None,
                op="release",
                allocation_id=handle.allocation_id,
            )

        def retire_live_handle() -> None:
            if handle._domain_size > 1:
                self._set_comm_execution_fence(handle.allocation_id, False)
            if handle._allocation_pending:
                with self._alloc_id_lock:
                    self._comm_domain_alloc_errors.pop(handle.allocation_id, None)
            if self._live_domains.get(handle.name) is handle:
                self._live_domains.pop(handle.name)

        try:
            _run_with_owned_shared_memory(
                len(workers),
                release,
                name_prefix="shm-domain-release-lifecycle-",
                after_success=retire_live_handle,
            )
        except _DomainReleaseMarkerCleanupError:
            retire_live_handle()
            raise
        finally:
            # CPU exports are sealed. These borrows can close even if the
            # backend release was unconfirmed and still owes device cleanup.
            for mapping in handle._host_mappings:
                mapping.close()
            handle._host_mappings.clear()

    def _domain_slice(self, ptr: int, size: int, worker_id: int) -> Buffer:
        identity = self._burn_buffer_identity()
        return wrap_vmm_window(
            ptr,
            int(size),
            bytes(identity.owner_instance_id),
            int(identity.buffer_id),
            f"L{self.level}",
            generation=int(identity.generation),
            owner_worker_id=self._next_level_id(worker_id),
        )

    @staticmethod
    def _domain_slice_records(payload, specs, identities, *, remote: bool):
        """Validate sizes and ownership before publishing any member's Buffer references."""
        records = decode_domain_buffer_refs(payload)
        if len(records) != len(specs):
            raise RuntimeError("Global CommDomain commit returned incomplete Buffer references")
        locators = set()
        for (descriptor, reference_id, generation), spec in zip(records, specs):
            if (
                descriptor.backend_kind != BackendKind.REMOTE_SIDECAR
                or descriptor.address_space != AddressSpace.DEVICE
                or descriptor.access != AccessMode.READWRITE
                or descriptor.owner_worker_path_id != 0
                or descriptor.nbytes != spec.nbytes
                or not any(descriptor.identity.owner_instance_id)
                or not descriptor.identity.buffer_id
                or descriptor.identity in identities
                or bool(reference_id) != remote
                or bool(generation) != remote
                or (remote and (reference_id, generation) in locators)
            ):
                raise RuntimeError("Global CommDomain commit returned conflicting Buffer references")
            identities.add(descriptor.identity)
            locators.add((reference_id, generation))
        return records

    def _release_mpi_native_domain(self, chip_idx: int, request: SharedMemory) -> None:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        buf = request.buf
        assert buf is not None
        try:
            reply = self._global_domain_control(chip_idx, ControlName.RELEASE_CHIP_DOMAIN, request.name.encode("ascii"))
        except (RuntimeError, OSError) as exc:
            # Each release has a fresh L3-owned mapping. L2 publishes its
            # outcome before replying, so a lost reply need not replay a free.
            published = struct.unpack_from("<I", buf, _DOMAIN_RELEASE_STATUS_OFFSET)[0]
            if published == _DOMAIN_RELEASE_STATUS_RECLAIMED:
                return
            if published == _DOMAIN_RELEASE_STATUS_RECLAIMED_MARKER_CLEANUP_FAILED:
                raise CommMarkerCleanupError("L2 domain marker cleanup failed") from exc
            raise
        if reply == b"deferred":
            raise CommTeardownDeferred("L2 domain is still in use")
        if reply == b"markers":
            raise CommMarkerCleanupError("L2 domain marker cleanup failed")
        if reply or struct.unpack_from("<I", buf, _DOMAIN_RELEASE_STATUS_OFFSET)[0] != _DOMAIN_RELEASE_STATUS_RECLAIMED:
            raise RuntimeError("L2 domain release unconfirmed")

    def _dispatch_control_domain(
        self,
        *,
        workers: tuple[int, ...],
        request_shms: dict[int, SharedMemory],
        reply_shms: dict[int, SharedMemory] | None,
        op: str,
        allocation_id: int,
    ) -> dict[int, bytes]:
        """Enter every participating rank concurrently so the native collective can converge."""
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        references: dict[int, bytes] = {}
        dw = self._worker
        assert dw is not None
        errors: dict[int, BaseException] = {}
        completed: set[int] = set()

        def dispatch(chip_idx: int) -> None:
            try:
                req_name = request_shms[chip_idx].name
                if self._is_remote_chip(chip_idx):
                    if op == "alloc":
                        assert reply_shms is not None
                        payload = _MPI_DOMAIN_REQUEST.pack(
                            self._owner_instance_id, req_name.encode("ascii"), reply_shms[chip_idx].name.encode("ascii")
                        )
                        references[chip_idx] = self._global_domain_control(
                            chip_idx, ControlName.ALLOC_CHIP_DOMAIN, payload
                        )
                    else:
                        self._release_mpi_native_domain(chip_idx, request_shms[chip_idx])
                elif op == "alloc":
                    assert reply_shms is not None
                    dw.control_alloc_domain(chip_idx, req_name, reply_shms[chip_idx].name)
                else:
                    dw.control_release_domain(chip_idx, req_name)
                completed.add(chip_idx)
            except BaseException as e:  # noqa: BLE001
                errors[chip_idx] = e

        def _release_confirmed(chip_idx: int) -> bool:
            req_buf = getattr(request_shms[chip_idx], "buf", None)
            if req_buf is None or len(req_buf) < _DOMAIN_REQ_HEADER.size:
                return False
            status = struct.unpack_from("<I", req_buf, _DOMAIN_RELEASE_STATUS_OFFSET)[0]
            if chip_idx in completed:
                return status == _DOMAIN_RELEASE_STATUS_RECLAIMED
            return (
                isinstance(errors.get(chip_idx), CommMarkerCleanupError)
                and status == _DOMAIN_RELEASE_STATUS_RECLAIMED_MARKER_CLEANUP_FAILED
            )

        with self._domain_control_mu:
            if op == "alloc":
                self._check_domain_allocation_admission()
            try:
                _start_and_join_threads(workers, dispatch, name_prefix=f"{op}_domain_chip_")
                if errors:
                    ordered = sorted(errors.items())
                    if (
                        op == "release"
                        and len(errors) == len(workers)
                        and all(isinstance(err, CommTeardownDeferred) for err in errors.values())
                    ):
                        first_err = ordered[0][1]
                        raise CommTeardownDeferred(
                            f"{op}_domain(allocation_id={allocation_id}) deferred across "
                            f"{len(errors)}/{len(workers)} chips: {first_err}"
                        ) from first_err
                    terminal_errors = [
                        (chip_idx, err) for chip_idx, err in ordered if not isinstance(err, CommTeardownDeferred)
                    ]
                    primary_chip, primary_err = terminal_errors[0] if terminal_errors else ordered[0]
                    details = "; ".join(f"chip={chip_idx}: {err}" for chip_idx, err in ordered)
                    message = (
                        f"{op}_domain(allocation_id={allocation_id}) failed on "
                        f"{len(errors)}/{len(workers)} chips; primary error chip={primary_chip}: {primary_err} "
                        f"[{details}]"
                    )
                    if op == "release" and workers and all(_release_confirmed(chip_idx) for chip_idx in workers):
                        raise _DomainReleaseMarkerCleanupError(message) from primary_err
                    raise RuntimeError(message) from primary_err
            except CommTeardownDeferred:
                raise
            except BaseException as error:
                # Publish the result before the next collective can pass admission.
                with self._alloc_id_lock:
                    if op == "alloc":
                        self._comm_domain_alloc_errors[allocation_id] = error
                    elif self._comm_domain_error is None or (
                        isinstance(self._comm_domain_error, _DomainReleaseMarkerCleanupError)
                        and not isinstance(error, _DomainReleaseMarkerCleanupError)
                    ):
                        self._comm_domain_error = error
                raise
        return references

    @staticmethod
    def _global_domain_command_identity(command: GlobalDomainCommand) -> tuple[Any, ...]:
        return (
            command.domain_id,
            command.generation,
            command.name,
            command.profile,
            command.window_size,
            command.members,
            command.buffers,
            command.attachments,
            command.owner_instance_id,
            command.retain_after_run,
        )

    def _global_domain_attachment_matrix(
        self,
        members: tuple[GlobalDomainMember, ...],
        receiver_nodes: tuple[int, ...],
        window_size: int,
    ) -> tuple[GlobalDomainAttachment, ...]:
        """Resolve Host attachment rows for L4+ coordination.

        A standalone L3 uses the device descriptor table and returns no Host rows.

        The endpoint planner remains the authority for adapter selection.  A
        relation that the current planner cannot serve is retained as a
        host-consumer attachment with no adapter; the wire therefore preserves
        the complete matrix without claiming that an unavailable remote path
        is usable.  A later access primitive can fill that capability without
        changing rank membership or row cardinality.
        """

        if self.level == 3:
            # Device peer imports come from the descriptor table. This path
            # grants no additional Host consumer mapping or copy adapter.
            return ()
        registry = self._get_endpoint_registry()
        resolver = BackendResolver(registry, self._get_region_access_service())
        root_path = _format_worker_path(int(self.level))
        attachments: list[GlobalDomainAttachment] = []
        for receiver_node_id in sorted({int(node) for node in receiver_nodes}):
            receiver_path = _format_worker_path(
                3,
                parent_path=root_path,
                index=receiver_node_id,
            )
            consumer_selector = at(receiver_path, HOST_CPU)
            for member in members:
                member_path = _format_worker_path(
                    2,
                    parent_path=receiver_path
                    if int(member.node_worker_id) == receiver_node_id
                    else _format_worker_path(
                        3,
                        parent_path=root_path,
                        index=int(member.node_worker_id),
                    ),
                    index=int(member.local_worker_id),
                )
                provider_selector = at(member_path, DEVICE_AICORE)
                resolved = registry.resolve_region_spec(
                    (provider_selector, consumer_selector),
                    SingleOwner(provider=provider_selector),
                )
                plan = resolver.plan(
                    resolved,
                    RegionLayoutSpec(payload_bytes=int(window_size), counter_bytes=0),
                )
                adapter_kind: AdapterKind | None = None
                adapter_profile: AdapterProfile | None = None
                if not isinstance(plan, UnsupportedRegionPlan):
                    consumer = next(
                        attachment
                        for attachment in plan.payload.attachments
                        if attachment.role is AttachmentRole.CONSUMER
                    )
                    adapter_kind = consumer.adapter_kind
                    adapter_profile = consumer.adapter_profile
                attachments.append(
                    GlobalDomainAttachment(
                        node_worker_id=receiver_node_id,
                        address_space=AddressSpace.HOST,
                        role=AttachmentRole.CONSUMER,
                        adapter_kind=adapter_kind,
                        adapter_profile=adapter_profile,
                    )
                )
        return tuple(attachments)

    def _domain_provenance_key(self, handle: CommDomainHandle) -> _DomainAllocationKey:
        if not handle._global:
            return handle.allocation_id
        creator = self._owner_instance_id if handle._ref is None else handle._ref.owner_instance_id
        return creator, handle.domain_id, handle.generation

    def _global_node_domain_for_ref(self, ref: CommDomainRef) -> _GlobalNodeDomainState | None:
        # The L2 control route reserves marked wire IDs for relayed L4 grants.
        wire_ids = (ref.domain_id, ref.domain_id | NESTED_GLOBAL_DOMAIN_ID) if self.level == 2 else (ref.domain_id,)
        for wire_id in wire_ids:
            state = self._global_node_domains.get(wire_id)
            if (
                state is not None
                and state.command.owner_instance_id == ref.owner_instance_id
                and state.command.generation == ref.generation
            ):
                return state
        return None

    def _global_local_members(
        self, command: GlobalDomainCommand, node_worker_id: int
    ) -> tuple[GlobalDomainMember, ...]:
        members = tuple(member for member in command.members if member.node_worker_id == node_worker_id)
        if not members:
            raise ValueError(f"Global CommDomain has no members on node worker {node_worker_id}")
        local_count = (
            1 if self.level == 2 else len(self._config.get("device_ids", ())) + len(self._mpi_direct_worker_specs)
        )
        for member in members:
            if member.local_worker_id < 0 or member.local_worker_id >= local_count:
                raise ValueError(
                    f"Global CommDomain local worker {member.local_worker_id} is outside [0, {local_count})"
                )
        return members

    @staticmethod
    def _nested_global_domain_command(command: GlobalDomainCommand, member: GlobalDomainMember) -> GlobalDomainCommand:
        # Only the target leaf's own member is addressable in its control
        # session. Keep the complete domain-rank order and Fabric descriptors.
        workers = tuple(
            replace(
                peer,
                node_worker_id=member.local_worker_id if peer == member else member.local_worker_id + 1,
                local_worker_id=0 if peer == member else peer.domain_rank,
            )
            for peer in command.members
        )
        return replace(command, domain_id=command.domain_id | NESTED_GLOBAL_DOMAIN_ID, members=workers, attachments=())

    def _nested_global_domain_control(self, command: GlobalDomainCommand, member: GlobalDomainMember) -> bytes:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        projected = self._nested_global_domain_command(command, member)
        worker_id = member.local_worker_id
        if command.phase is GlobalDomainPhase.PREPARE_EXPORT:
            specs = self._mpi_direct_worker_specs
            init = GlobalCommInitCommand(
                cluster_id=self._global_cluster_id,
                topology_hash=hashlib.sha256(repr(projected.members).encode()).hexdigest(),
                profile=command.profile,
                node_rank=worker_id,
                node_count=len(specs),
                members=projected.members,
            )
            result = decode_comm_init_result(
                self._global_domain_control(worker_id, ControlName.COMM_INIT, encode_comm_init(init))
            )
            if (
                result.profile != command.profile
                or result.max_ranks < len(command.members)
                or result.descriptor_bytes != GLOBAL_DOMAIN_DESCRIPTOR_BYTES
                or result.local_device_count != 1
            ):
                raise RuntimeError("nested L2 Global CommDomain capability mismatch")
        return self._global_domain_control(worker_id, ControlName.ALLOC_DOMAIN, encode_domain_command(projected))

    def _import_nested_domain_member(
        self, command: GlobalDomainCommand, member: GlobalDomainMember
    ) -> ChipDomainContext:
        device_ctx, local_base, mapping_size = NESTED_GLOBAL_DOMAIN_CONTEXT.unpack(
            self._nested_global_domain_control(command, member)
        )
        if not device_ctx or not local_base or mapping_size != command.descriptors[member.domain_rank].mapping_size:
            raise RuntimeError("nested L2 Global CommDomain import reply is invalid")
        return ChipDomainContext(
            name=command.name,
            domain_rank=member.domain_rank,
            domain_size=len(command.members),
            device_ctx=device_ctx,
            local_window_base=local_base,
            actual_window_size=mapping_size,
            buffers={},
        )

    def _commit_nested_domain_member(
        self, command: GlobalDomainCommand, member: GlobalDomainMember, context: ChipDomainContext
    ) -> None:
        records = decode_domain_buffer_refs(self._nested_global_domain_control(command, member))
        if len(records) != len(command.buffers):
            raise RuntimeError("nested L2 Global CommDomain commit returned incomplete Buffer references")
        with self._child_prov_lock:
            for spec, (desc, reference_id, generation) in zip(command.buffers, records):
                if (
                    desc.address_space != AddressSpace.DEVICE
                    or desc.backend_kind != BackendKind.REMOTE_SIDECAR
                    or desc.access != AccessMode.READWRITE
                    or desc.nbytes != spec.nbytes
                    or not reference_id
                    or generation != command.generation
                ):
                    raise RuntimeError("nested L2 Global CommDomain commit returned invalid Buffer reference")
                buffer = buffer_reference(
                    desc,
                    owner_worker_id=self._next_level_id(member.local_worker_id),
                    remote_ref=(reference_id, generation),
                )
                self._record_device_alloc(
                    buffer,
                    domain_allocation_id=(command.owner_instance_id, command.domain_id, command.generation),
                )
                context.buffers[spec.name] = buffer

    def _global_chip_control(self, worker_id: int, control: int, payload: bytearray) -> bytes:
        if self.level != 2:
            if self._worker is None:
                raise RuntimeError("Global CommDomain requires a ready chip control tree")
            return bytes(
                self._worker.control_payload(
                    WorkerType.NEXT_LEVEL, worker_id, control, payload, self._py_control_timeout_s
                )
            )
        if worker_id != 0 or self._chip_worker is None:
            raise RuntimeError("Global CommDomain L2 control requires its single local chip")
        cw, store = self._chip_worker, self._chip_global_domain_store
        if control == CTRL_GLOBAL_DOMAIN_PREPARE:
            _handle_ctrl_global_domain_prepare(cw, payload, store, direct=True)
        elif control == CTRL_GLOBAL_DOMAIN_IMPORT:
            _handle_ctrl_global_domain_import(cw, payload, store, direct=True)
        elif control in (CTRL_GLOBAL_DOMAIN_UNMAP, CTRL_GLOBAL_DOMAIN_RELEASE):
            _handle_ctrl_global_domain_release(
                cw, payload, store, direct=True, unmap_only=control == CTRL_GLOBAL_DOMAIN_UNMAP
            )
        elif control in (CTRL_GLOBAL_DOMAIN_COPY_TO, CTRL_GLOBAL_DOMAIN_COPY_FROM):
            _handle_ctrl_global_domain_copy(
                cw, payload, store, direct=True, copy_to_device=control == CTRL_GLOBAL_DOMAIN_COPY_TO
            )
        else:
            raise ValueError("unknown Global CommDomain chip control")
        return bytes(payload)

    def _prepare_global_domain_node(
        self, command: GlobalDomainCommand, node_worker_id: int
    ) -> tuple[GlobalDomainDescriptor, ...]:
        if self.level not in (2, 3) or (self._worker is None and self._chip_worker is None):
            raise RuntimeError("Global CommDomain node prepare requires a ready L2 or L3 Worker")
        # PREPARE_EXPORT is where the row is stored for IMPORT and COMMIT to reuse, so a table this
        # node has no row in is rejected here rather than at the first phase that reads one.
        _ = command.attachments_for_node(node_worker_id)
        prior = self._global_node_domains.get(command.domain_id)
        if prior is not None:
            if self._global_domain_command_identity(prior.command) != self._global_domain_command_identity(command):
                raise RuntimeError("Global CommDomain prepare conflicts with a live domain")
            if prior.phase is GlobalDomainPhase.ABORT:
                raise RuntimeError("Global CommDomain prepare cannot revive an aborted transaction")
            return tuple(prior.descriptors[rank] for rank in sorted(prior.descriptors))

        state = _GlobalNodeDomainState(command=command)
        self._global_node_domains[command.domain_id] = state
        local_members = self._global_local_members(command, node_worker_id)
        capacity = max(LOCAL_PREPARE_REQUEST.size, LOCAL_PREPARE_REPLY.size + GLOBAL_DOMAIN_DESCRIPTOR_BYTES)
        try:
            for member in local_members:
                if self.level == 3 and member.local_worker_id in self._mpi_direct_worker_ids:
                    state.prepared_domain_ranks.add(member.domain_rank)
                    descriptors = decode_descriptor_table(self._nested_global_domain_control(command, member))
                    if len(descriptors) != 1 or descriptors[0].domain_rank != member.domain_rank:
                        raise RuntimeError("nested L2 Global CommDomain prepare reply rank mismatch")
                    state.descriptors[member.domain_rank] = descriptors[0]
                    continue
                payload = bytearray(capacity)
                LOCAL_PREPARE_REQUEST.pack_into(
                    payload,
                    0,
                    LOCAL_DOMAIN_MAGIC,
                    GLOBAL_DOMAIN_VERSION,
                    command.domain_id,
                    command.generation,
                    member.domain_rank,
                    len(command.members),
                    GLOBAL_DOMAIN_PROFILE_IDS[command.profile],
                    command.window_size,
                )
                state.prepared_domain_ranks.add(member.domain_rank)
                reply = bytes(
                    self._global_chip_control(
                        member.local_worker_id,
                        CTRL_GLOBAL_DOMAIN_PREPARE,
                        payload,
                    )
                )
                fields = LOCAL_PREPARE_REPLY.unpack_from(reply, 0)
                magic, version, domain_id, generation, local_base, mapping_size = fields
                _validate_local_global_header(magic, version, domain_id, generation, operation="prepare reply")
                if domain_id != command.domain_id or generation != command.generation:
                    raise RuntimeError("Global CommDomain prepare reply identity mismatch")
                start = LOCAL_PREPARE_REPLY.size
                descriptor = GlobalDomainDescriptor.decode(reply[start : start + GLOBAL_DOMAIN_DESCRIPTOR_BYTES])
                if descriptor.domain_rank != member.domain_rank:
                    raise RuntimeError("Global CommDomain prepare reply rank mismatch")
                state.descriptors[member.domain_rank] = descriptor
                state.local_window_bases[member.local_worker_id] = int(local_base)
                state.mapping_sizes[member.local_worker_id] = int(mapping_size)
            return tuple(state.descriptors[rank] for rank in sorted(state.descriptors))
        except BaseException:
            # Keep the partial transaction for the coordinator's rollback.
            state.phase = GlobalDomainPhase.ABORT
            raise

    def _publish_domain_view(self, view: GlobalCommDomainView) -> None:
        if self.level != 3:
            return
        if self._topology_parent is not None:
            _publish_l4_members(view, self._topology_parent._worker_plan)
        elif (session := self._mpi_direct_session) is not None and session.parent_rank:
            controller = session.topology.executor_for_rank(session.parent_rank).parent_rank
            tree = session.topology.worker_topology(controller)
            _publish_l4_members(view, WorkerPlan.from_topology(tree, {}))

    def _import_global_domain_node(self, command: GlobalDomainCommand, node_worker_id: int) -> None:
        if self.level not in (2, 3) or (self._worker is None and self._chip_worker is None):
            raise RuntimeError("Global CommDomain node import requires a ready L2 or L3 Worker")
        state = self._global_node_domains.get(command.domain_id)
        if state is None or state.command.generation != command.generation:
            raise RuntimeError("Global CommDomain import requires a matching prepared domain")
        if command.attachments:
            if command.attachments != state.command.attachments:
                raise RuntimeError("Global CommDomain import attachments conflict with prepare")
        elif state.command.attachments:
            # Attachments are immutable domain topology. IMPORT carries no
            # second copy; rehydrate the prepared row before comparing the
            # command identity and publishing the node view.
            command = replace(command, attachments=state.command.attachments)
        node_attachments = command.attachments_for_node(node_worker_id)
        if self._global_domain_command_identity(state.command) != self._global_domain_command_identity(command):
            raise RuntimeError("Global CommDomain import command conflicts with prepare")
        validate_descriptor_table(
            command.descriptors,
            rank_count=len(command.members),
            profile=command.profile,
        )
        if state.phase in (GlobalDomainPhase.IMPORT, GlobalDomainPhase.COMMIT):
            if state.command.descriptors != command.descriptors:
                raise RuntimeError("Global CommDomain repeated import changes its descriptor table")
            return
        local_members = self._global_local_members(command, node_worker_id)
        descriptor_bytes = b"".join(descriptor.encode() for descriptor in command.descriptors)
        request_size = LOCAL_IMPORT_REQUEST.size + len(descriptor_bytes)
        capacity = max(request_size, LOCAL_IMPORT_REPLY.size)
        try:
            for member in local_members:
                if self.level == 3 and member.local_worker_id in self._mpi_direct_worker_ids:
                    state.contexts[member.local_worker_id] = self._import_nested_domain_member(command, member)
                    continue
                payload = bytearray(capacity)
                LOCAL_IMPORT_REQUEST.pack_into(
                    payload,
                    0,
                    LOCAL_DOMAIN_MAGIC,
                    GLOBAL_DOMAIN_VERSION,
                    command.domain_id,
                    command.generation,
                    len(command.descriptors),
                )
                payload[LOCAL_IMPORT_REQUEST.size : request_size] = descriptor_bytes
                reply = bytes(
                    self._global_chip_control(
                        member.local_worker_id,
                        CTRL_GLOBAL_DOMAIN_IMPORT,
                        payload,
                    )
                )
                fields = LOCAL_IMPORT_REPLY.unpack_from(reply, 0)
                magic, version, domain_id, generation, device_ctx, local_base, mapping_size = fields
                _validate_local_global_header(magic, version, domain_id, generation, operation="import reply")
                if domain_id != command.domain_id or generation != command.generation:
                    raise RuntimeError("Global CommDomain import reply identity mismatch")
                if mapping_size != command.descriptors[member.domain_rank].mapping_size:
                    raise RuntimeError("Global CommDomain import reply mapping size mismatch")
                offset = 0
                buffer_bases: dict[str, int] = {}
                domain_buffers: dict[str, Buffer] = {}
                for buffer in command.buffers:
                    base = int(local_base) + offset
                    buffer_bases[buffer.name] = base
                    domain_buffers[buffer.name] = self._domain_slice(base, buffer.nbytes, member.local_worker_id)
                    offset += buffer.nbytes
                state.contexts[member.local_worker_id] = ChipDomainContext(
                    name=command.name,
                    domain_rank=member.domain_rank,
                    domain_size=len(command.members),
                    device_ctx=int(device_ctx),
                    local_window_base=int(local_base),
                    actual_window_size=int(mapping_size),
                    buffers=domain_buffers,
                )
                # Basic wire domains can omit a creator. Their empty owner is disjoint from public refs.
                provenance_id = (command.owner_instance_id, command.domain_id, command.generation)
                with self._child_prov_lock:
                    for buffer in command.buffers:
                        self._record_device_alloc(domain_buffers[buffer.name], domain_allocation_id=provenance_id)
            state.command = command
            state.phase = GlobalDomainPhase.IMPORT
            state.view = GlobalCommDomainView(
                name=command.name,
                members=command.members,
                contexts=state.contexts,
                domain_id=command.domain_id,
                generation=command.generation,
                mapping_size=command.descriptors[0].mapping_size,
                attachments=node_attachments,
            )
            self._publish_domain_view(state.view)
        except BaseException:
            # Other nodes may already read this node's exported owner window.
            # Retain it until the coordinator confirms every importer unmapped.
            state.phase = GlobalDomainPhase.ABORT
            raise

    def _commit_global_domain_node(self, command: GlobalDomainCommand) -> tuple[Buffer, ...]:
        state = self._global_node_domains.get(command.domain_id)
        if state is None or state.command.generation != command.generation:
            raise RuntimeError("Global CommDomain commit requires a matching imported domain")
        if command.attachments:
            if command.attachments != state.command.attachments:
                raise RuntimeError("Global CommDomain commit attachments conflict with prepare")
        elif state.command.attachments:
            command = replace(command, attachments=state.command.attachments)
        if state.phase not in (GlobalDomainPhase.IMPORT, GlobalDomainPhase.COMMIT) or state.view is None:
            raise RuntimeError("Global CommDomain commit requires IMPORT completion")
        if (
            self._global_domain_command_identity(state.command) != self._global_domain_command_identity(command)
            or state.command.descriptors != command.descriptors
        ):
            raise RuntimeError("Global CommDomain commit command conflicts with IMPORT")
        backings = []
        if state.phase is GlobalDomainPhase.IMPORT and self.level == 3:
            for member in command.members:
                context = state.contexts.get(member.local_worker_id)
                if (
                    member.local_worker_id not in self._mpi_direct_worker_ids
                    or context is None
                    or context.domain_rank != member.domain_rank
                ):
                    continue
                self._commit_nested_domain_member(command, member, context)
        with self._child_prov_lock:
            for member in command.members:
                context = state.contexts.get(member.local_worker_id)
                if context is None or context.domain_rank != member.domain_rank:
                    continue
                for spec in command.buffers:
                    public = context.buffers[spec.name]
                    backing = self._child_alloc.get(public.identity)
                    if (
                        backing is None
                        or backing._owner_slot != member.local_worker_id
                        or backing.owner_worker_id != self._next_level_id(member.local_worker_id)
                        or backing.to_descriptor() != public.to_descriptor()
                    ):
                        raise ValueError("communication domain slice has no matching registered backing")
                    backings.append(backing)
        state.phase = GlobalDomainPhase.COMMIT
        state.view._committed = True  # noqa: SLF001 -- session owns the transaction
        return tuple(backings)

    def _release_global_domain_node(
        self, command: GlobalDomainReleaseCommand, *, suppress_errors: bool = False, unmap_only: bool = False
    ) -> None:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        state = self._global_node_domains.get(command.domain_id)
        if state is None:
            return
        if state.command.generation != command.generation:
            raise RuntimeError("Global CommDomain release generation mismatch")
        if self.level == 2:
            with self._hierarchical_start_cv:
                if self._accepted_run_handles or self._abandoned_run_handles:
                    if not suppress_errors:
                        raise RuntimeError("Global CommDomain tasks have not confirmed quiescence")
                    return
        # Invalidate the public view before the first destructive child call.
        # If fanout later fails, callers can no longer retrieve or use pointers
        # into windows that may already have been released on some local ranks.
        state.phase = GlobalDomainPhase.ABORT
        if state.borrowed_handle is not None:
            state.borrowed_handle._released = True
        if state.view is not None:
            state.view._committed = False  # noqa: SLF001 -- node session owns the transaction
        self._drop_domain_allocs((state.command.owner_instance_id, command.domain_id, command.generation))
        if self._worker is None and self._chip_worker is None:
            return
        errors: list[BaseException] = []
        local_members = tuple(
            member for member in state.command.members if member.domain_rank in state.prepared_domain_ranks
        )
        for member in local_members:
            if self.level == 3 and member.local_worker_id in self._mpi_direct_worker_ids:
                try:
                    self._global_domain_control(
                        member.local_worker_id,
                        ControlName.UNMAP_DOMAIN if unmap_only else ControlName.RELEASE_DOMAIN,
                        encode_release_command(replace(command, domain_id=command.domain_id | NESTED_GLOBAL_DOMAIN_ID)),
                    )
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                continue
            payload = bytearray(LOCAL_RELEASE_REQUEST.size)
            LOCAL_RELEASE_REQUEST.pack_into(
                payload,
                0,
                LOCAL_DOMAIN_MAGIC,
                GLOBAL_DOMAIN_VERSION,
                command.domain_id,
                command.generation,
            )
            try:
                self._global_chip_control(
                    member.local_worker_id,
                    CTRL_GLOBAL_DOMAIN_UNMAP if unmap_only else CTRL_GLOBAL_DOMAIN_RELEASE,
                    payload,
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        if not errors and not unmap_only:
            if state.borrowed_handle is not None:
                state.borrowed_handle._freed = True
            self._global_node_domains.pop(command.domain_id, None)
        if errors and not suppress_errors:
            raise RuntimeError(f"Global CommDomain node release failed: {errors[0]}") from errors[0]

    def _release_all_global_domain_nodes(self) -> None:
        first_error = None
        for domain_id in tuple(self._global_node_domains):
            error = self._record_unreclaimable(
                f"Global CommDomain {domain_id} still requires coordinated unmap/release",
                RuntimeError("peer unmap acknowledgements are unavailable during local teardown"),
            )
            if first_error is None:
                first_error = error
        if first_error is not None:
            raise first_error

    def _get_global_domain(self, domain_id: int) -> GlobalCommDomainView:
        state = self._global_node_domains.get(int(domain_id))
        if state is None or state.phase is not GlobalDomainPhase.COMMIT or state.view is None:
            raise KeyError(f"Global CommDomain {domain_id} is not committed on this L3 node")
        return state.view

    def _copy_global_domain_node(self, command: GlobalDomainCopyCommand, *, copy_to_device: bool) -> bytes:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        state = self._global_node_domains.get(command.domain_id)
        if (
            state is None
            or state.command.generation != command.generation
            or state.phase is not GlobalDomainPhase.COMMIT
        ):
            raise RuntimeError("Global CommDomain copy requires a committed live domain")
        if command.domain_rank >= len(state.command.members):
            raise ValueError("Global CommDomain copy rank is out of range")
        member = state.command.members[command.domain_rank]
        context = state.contexts.get(member.local_worker_id)
        if context is None or context.domain_rank != member.domain_rank:
            raise RuntimeError("Global CommDomain copy rank is not local to this L3 node")
        if self.level == 3 and member.local_worker_id in self._mpi_direct_worker_ids:
            reply = self._global_domain_control(
                member.local_worker_id,
                ControlName.COPY_TO_DOMAIN if copy_to_device else ControlName.COPY_FROM_DOMAIN,
                encode_copy_command(
                    replace(command, domain_id=command.domain_id | NESTED_GLOBAL_DOMAIN_ID), include_data=copy_to_device
                ),
            )
            return b"" if copy_to_device else decode_copy_result(reply)
        request_size = LOCAL_COPY_REQUEST.size + (command.nbytes if copy_to_device else 0)
        reply_size = LOCAL_COPY_REPLY.size + (command.nbytes if not copy_to_device else 0)
        payload = bytearray(max(request_size, reply_size))
        LOCAL_COPY_REQUEST.pack_into(
            payload,
            0,
            LOCAL_DOMAIN_MAGIC,
            GLOBAL_DOMAIN_VERSION,
            command.domain_id,
            command.generation,
            command.offset,
            command.nbytes,
        )
        if copy_to_device:
            payload[LOCAL_COPY_REQUEST.size : request_size] = command.data
        reply = bytes(
            self._global_chip_control(
                member.local_worker_id,
                CTRL_GLOBAL_DOMAIN_COPY_TO if copy_to_device else CTRL_GLOBAL_DOMAIN_COPY_FROM,
                payload,
            )
        )
        magic, version, domain_id, generation, nbytes = LOCAL_COPY_REPLY.unpack_from(reply, 0)
        _validate_local_global_header(magic, version, domain_id, generation, operation="copy reply")
        if domain_id != command.domain_id or generation != command.generation or nbytes != command.nbytes:
            raise RuntimeError("Global CommDomain copy reply mismatch")
        if copy_to_device:
            return b""
        return reply[LOCAL_COPY_REPLY.size : LOCAL_COPY_REPLY.size + command.nbytes]

    @staticmethod
    def _local_global_domain_response_capacity(control_name: int, payload: bytes) -> int:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        control = ControlName(control_name)
        if control is ControlName.COMM_INIT:
            return struct.calcsize("<III") + 4 + GLOBAL_DOMAIN_MAX_STRING_BYTES
        if control is ControlName.ALLOC_DOMAIN:
            command = decode_domain_command(payload)
            if command.phase is GlobalDomainPhase.PREPARE_EXPORT:
                return 4 + GLOBAL_DOMAIN_MAX_RANKS * GLOBAL_DOMAIN_DESCRIPTOR_BYTES
            if command.phase is GlobalDomainPhase.COMMIT:
                return len(command.members) * len(command.buffers) * GLOBAL_DOMAIN_BUFFER_REF_BYTES
            return 0
        if control is ControlName.COPY_FROM_DOMAIN:
            command = decode_copy_command(payload, include_data=False)
            return 4 + command.nbytes
        return 0

    def _local_global_domain_control(self, worker_id: int, control_name: int, payload: bytes) -> bytes:
        if self._worker is None:
            raise RuntimeError("Global CommDomain control requires a ready hierarchical Worker")
        if worker_id not in self._next_level_worker_ids:
            raise ValueError(f"Global CommDomain worker {worker_id} is not a local L3 worker")
        response_capacity = self._local_global_domain_response_capacity(control_name, payload)
        capacity = max(len(payload), response_capacity)
        staged = bytearray(_LOCAL_GLOBAL_CONTROL_HEADER.size + capacity)
        _LOCAL_GLOBAL_CONTROL_HEADER.pack_into(staged, 0, int(control_name), len(payload), 0)
        start = _LOCAL_GLOBAL_CONTROL_HEADER.size
        staged[start : start + len(payload)] = payload
        reply = bytes(
            self._worker.control_payload(
                WorkerType.NEXT_LEVEL,
                int(worker_id),
                _CTRL_GLOBAL_DOMAIN_NODE,
                staged,
                self._py_control_timeout_s,
            )
        )
        reply_control, reply_request_size, response_size = _LOCAL_GLOBAL_CONTROL_HEADER.unpack_from(reply, 0)
        if reply_control != int(control_name) or reply_request_size != len(payload) or response_size > capacity:
            raise RuntimeError("local Global CommDomain control reply is invalid")
        return reply[start : start + response_size]

    def _global_domain_control(self, worker_id: int, control_name: int, payload: bytes) -> bytes:
        if self._worker is None:
            raise RuntimeError("Global CommDomain control requires a ready hierarchical Worker")
        if worker_id in self._mpi_direct_worker_ids:
            return bytes(self._worker.remote_domain_control(int(worker_id), int(control_name), bytes(payload)))
        if self.level == 3 and worker_id == self._local_domain_node_id():
            return _run_local_global_domain_control(
                self,
                self._resolved_global_nodes()[worker_id],
                self._local_global_comm_inits,
                control_name,
                payload,
            )
        if worker_id in self._next_level_worker_ids:
            return self._local_global_domain_control(worker_id, control_name, payload)
        raise ValueError(f"Global CommDomain worker {worker_id} is not a registered L3 worker")

    def _commit_global_domain_buffers(self, command, involved_nodes) -> dict[int, dict[str, Buffer]]:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        result = {member.domain_rank: {} for member in command.members}
        identities = set()
        for node in involved_nodes:
            payload = self._global_domain_control(node, ControlName.ALLOC_DOMAIN, encode_domain_command(command))
            expected = [
                (member, spec)
                for member in command.members
                if member.node_worker_id == node
                for spec in command.buffers
            ]
            remote = node in self._mpi_direct_worker_ids
            records = self._domain_slice_records(payload, [spec for _, spec in expected], identities, remote=remote)
            for (descriptor, reference_id, generation), (member, spec) in zip(records, expected):
                if self.level == 3 and not remote:
                    backing = self._child_alloc.get(descriptor.identity)
                    if backing is None or buffer_reference(backing).to_descriptor() != descriptor:
                        raise RuntimeError("local Global CommDomain commit lost its registered backing")
                    result[member.domain_rank][spec.name] = replace(backing)
                else:
                    result[member.domain_rank][spec.name] = buffer_reference(
                        descriptor,
                        owner_worker_id=self._next_level_id(node),
                        remote_ref=(reference_id, generation) if remote else None,
                    )
        return result

    def _set_global_execution_fence(
        self, domain_id: int, members: tuple[GlobalDomainMember, ...], active: bool
    ) -> None:
        # A peer can still be reading a rank whose own L2 has already finished.
        # Global windows never qualify for resource-disjoint early execution.
        if len(members) > 1 and self._orch is not None:
            self._set_comm_execution_fence(domain_id, active)

    def _allocate_global_domain(  # noqa: PLR0912 -- transaction validation and prepare/import/commit rollback stay ordered
        self,
        *,
        name: str,
        members: tuple[tuple[int, int], ...],
        window_size: int,
        buffers: list[CommBufferSpec],
        retain_after_run: bool,
    ) -> GlobalCommDomainHandle:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        if self.level < 3 or self._worker is None:
            raise RuntimeError("allocate_global_domain requires a ready L3+ Worker")
        resources = self._building_run_resources
        if resources is None:
            raise RuntimeError("allocate_global_domain is only valid while a run's graph is being built")
        if not name:
            raise ValueError("allocate_global_domain: name must be non-empty")
        if name in self._live_global_domains:
            raise ValueError(f"allocate_global_domain: domain {name!r} is already live")
        if not members or len(members) > GLOBAL_DOMAIN_MAX_RANKS:
            raise ValueError("allocate_global_domain: members must contain between 1 and 64 devices")
        if len(set(members)) != len(members):
            raise ValueError("allocate_global_domain: members contain duplicate node/local devices")
        if window_size <= 0:
            raise ValueError("allocate_global_domain: window_size must be positive")
        if len({buffer.name for buffer in buffers}) != len(buffers):
            raise ValueError("allocate_global_domain: buffer names must be unique")
        if any(not buffer.name or int(buffer.nbytes) <= 0 for buffer in buffers):
            raise ValueError("allocate_global_domain: buffers require a name and positive nbytes")
        if sum(int(buffer.nbytes) for buffer in buffers) > window_size:
            raise ValueError("allocate_global_domain: buffers exceed window_size")

        nodes = self._resolved_global_nodes()
        profiles: set[str] = set()
        domain_members: list[GlobalDomainMember] = []
        for domain_rank, (node_worker_id, local_worker_id) in enumerate(members):
            node = nodes.get(int(node_worker_id))
            if node is None:
                raise ValueError(f"allocate_global_domain: worker {node_worker_id} is not a registered L3")
            if local_worker_id < 0 or local_worker_id >= len(node.device_ids):
                raise ValueError(
                    f"allocate_global_domain: local worker {local_worker_id} is outside "
                    f"worker {node_worker_id}'s device list"
                )
            profiles.add(node.comm_profile)
            domain_members.append(
                GlobalDomainMember(
                    node_worker_id=int(node_worker_id),
                    local_worker_id=int(local_worker_id),
                    global_device_rank=node.global_device_ranks[int(local_worker_id)],
                    domain_rank=domain_rank,
                )
            )
        if len(profiles) != 1:
            raise ValueError("allocate_global_domain: all participating nodes must use the same comm_profile")
        profile = next(iter(profiles))
        global_buffers = tuple(
            GlobalDomainBuffer(
                buffer.name,
                int(buffer.nbytes),
                buffer.dtype,
                int(buffer.count),
                bool(buffer.load_from_host),
                bool(buffer.store_to_host),
            )
            for buffer in buffers
        )
        domain_members_tuple = tuple(domain_members)
        involved_nodes = tuple(dict.fromkeys(member.node_worker_id for member in domain_members_tuple))
        attachment_matrix = self._global_domain_attachment_matrix(
            domain_members_tuple,
            tuple(sorted(involved_nodes)),
            int(window_size),
        )
        for node_worker_id in involved_nodes:
            node = nodes[node_worker_id]
            resolve_global_comm_capability(
                platform=node.platform,
                profile=node.comm_profile,
                local_device_count=len(node.device_ids),
            )
        topology_bytes = repr(
            (
                self._global_cluster_id,
                profile,
                tuple(
                    (
                        member.node_worker_id,
                        member.local_worker_id,
                        member.global_device_rank,
                        member.domain_rank,
                    )
                    for member in domain_members_tuple
                ),
            )
        ).encode()
        topology_hash = hashlib.sha256(topology_bytes).hexdigest()
        with self._alloc_id_lock:
            domain_id = self._next_alloc_id
            self._next_alloc_id += 1
        generation = 1
        base_command = GlobalDomainCommand(
            phase=GlobalDomainPhase.PREPARE_EXPORT,
            domain_id=domain_id,
            generation=generation,
            name=name,
            profile=profile,
            window_size=int(window_size),
            members=domain_members_tuple,
            buffers=global_buffers,
            attachments=attachment_matrix,
            owner_instance_id=self._owner_instance_id,
            retain_after_run=bool(retain_after_run),
        )

        provenance_id = (base_command.owner_instance_id, domain_id, generation)
        prepared_nodes: list[int] = []
        handle: CommDomainHandle | None = None
        try:
            self._set_global_execution_fence(domain_id, domain_members_tuple, True)
            for node_worker_id in involved_nodes:
                node = nodes[node_worker_id]
                init = GlobalCommInitCommand(
                    cluster_id=self._global_cluster_id,
                    topology_hash=topology_hash,
                    profile=profile,
                    node_rank=node.node_rank,
                    node_count=node.node_count,
                    members=domain_members_tuple,
                )
                result = decode_comm_init_result(
                    self._global_domain_control(node_worker_id, ControlName.COMM_INIT, encode_comm_init(init))
                )
                if (
                    result.profile != profile
                    or result.max_ranks < len(domain_members_tuple)
                    or result.descriptor_bytes != GLOBAL_DOMAIN_DESCRIPTOR_BYTES
                    or result.local_device_count != len(node.device_ids)
                ):
                    raise RuntimeError(f"Global CommDomain COMM_INIT capability mismatch on node {node_worker_id}")

            descriptor_by_rank: dict[int, GlobalDomainDescriptor] = {}
            for node_worker_id in involved_nodes:
                prepared_nodes.append(node_worker_id)
                reply = self._global_domain_control(
                    node_worker_id,
                    ControlName.ALLOC_DOMAIN,
                    encode_domain_command(base_command),
                )
                for descriptor in decode_descriptor_table(reply):
                    if descriptor.domain_rank in descriptor_by_rank:
                        raise RuntimeError("Global CommDomain prepare returned a duplicate rank")
                    descriptor_by_rank[descriptor.domain_rank] = descriptor
            descriptors = tuple(descriptor_by_rank[rank] for rank in range(len(domain_members_tuple)))
            validate_descriptor_table(descriptors, rank_count=len(domain_members_tuple), profile=profile)
            if descriptors[0].mapping_size < window_size:
                raise RuntimeError("Global CommDomain backend mapped less than the requested window size")

            import_command = replace(
                base_command, phase=GlobalDomainPhase.IMPORT, descriptors=descriptors, attachments=()
            )
            for node_worker_id in involved_nodes:
                self._global_domain_control(
                    node_worker_id,
                    ControlName.ALLOC_DOMAIN,
                    encode_domain_command(import_command),
                )
            commit_command = replace(import_command, phase=GlobalDomainPhase.COMMIT)
            member_buffers = self._commit_global_domain_buffers(commit_command, involved_nodes)
            handle = CommDomainHandle(
                name=name,
                members=tuple(
                    replace(member, buffers=member_buffers[member.domain_rank]) for member in domain_members_tuple
                ),
                buffers=global_buffers,
                domain_id=domain_id,
                generation=generation,
                mapping_size=descriptors[0].mapping_size,
                retain_after_run=retain_after_run,
                _release_fn=lambda released, owner=resources: self._release_global_domain_handle(released, owner),
                _release_scope=self._domain_release_scope,
                requested_window_size=window_size,
                ref=CommDomainRef(base_command.owner_instance_id, domain_id, generation),
                attachments=attachment_matrix,
            )
            if profile == GLOBAL_DOMAIN_PROFILE_A3_FABRIC:
                handle._fabric_windows = tuple(
                    (
                        descriptors[member.domain_rank].handle,
                        descriptors[member.domain_rank].mapping_size,
                        nodes[member.node_worker_id].device_ids[member.local_worker_id],
                    )
                    for member in domain_members_tuple
                )
            with self._child_prov_lock:
                for member in handle.members:
                    for buffer in member.buffers.values():
                        self._record_device_alloc(buffer, domain_allocation_id=provenance_id)
            resources.requires_ordered_cleanup = True
            self._live_global_domains[name] = handle
        except BaseException:
            if handle is not None and self._live_global_domains.get(name) is handle:
                raise  # The published owner is reclaimed by _comm_domain.
            self._drop_domain_allocs(provenance_id)
            try:
                self._reclaim_global_domain_nodes(GlobalDomainReleaseCommand(domain_id, generation), prepared_nodes)
                self._set_global_execution_fence(domain_id, domain_members_tuple, False)
            except BaseException as abort_error:  # noqa: BLE001
                self._record_unreclaimable(
                    f"Global CommDomain {name!r} rollback failed; owner windows must remain reserved",
                    abort_error,
                )
            raise

        resources.live_global_domains[name] = handle
        return handle

    def _release_global_domain_handle(
        self,
        handle: GlobalCommDomainHandle,
        resources: _RunResources,
    ) -> None:
        if self._worker is None:
            return
        self._drop_domain_allocs(self._domain_provenance_key(handle))
        with resources.domain_lock:
            if not resources.retired and not handle._release_deferred:
                resources.requires_ordered_cleanup = True
                resources.pending_release_global_domains.append(handle)
                if resources.live_global_domains.get(handle.name) is handle:
                    resources.live_global_domains.pop(handle.name)
                if self._live_global_domains.get(handle.name) is handle:
                    self._live_global_domains.pop(handle.name)
                return
        try:
            if self._free_global_domain_after_fence(handle):
                self._discard_deferred_domain_release(handle)
        except CommTeardownDeferred:
            self._defer_retryable_domain_release(handle)
            raise
        except _DeferredReleaseInterrupted as interrupted:
            attempt = handle._active_release_attempt  # noqa: SLF001 -- owned by the public release caller
            if attempt is not None and attempt.owner_thread_id == threading.get_ident():
                attempt.join_interrupt = interrupted.interrupt
                raise interrupted.deferred
            raise interrupted.interrupt from interrupted.deferred
        except BaseException:
            self._defer_domain_retirement(handle)
            raise
        with resources.domain_lock:
            if resources.live_global_domains.get(handle.name) is handle:
                resources.live_global_domains.pop(handle.name)
            if self._live_global_domains.get(handle.name) is handle:
                self._live_global_domains.pop(handle.name)

    def _free_global_domain_after_fence(self, handle: GlobalCommDomainHandle) -> bool:
        return self._free_domain_after_fence(handle)

    def _release_global_domain_now(self, handle: GlobalCommDomainHandle) -> None:
        with self._hierarchical_start_cv:
            if self._domain_window_has_exports_locked(handle):
                raise BufferError("external domain window exports must retire before release")
        with self._global_domain_free_mu:
            if handle.domain_id in self._global_domain_free_results:
                failure = self._global_domain_free_results[handle.domain_id]
                if failure is not None:
                    raise failure
                return
            result = _IsolatedCallResult()

            def release_claim() -> None:
                self._global_domain_free_results[handle.domain_id] = RuntimeError(
                    "Global CommDomain release outcome is unconfirmed; refusing to replay the free"
                )
                try:
                    self._release_global_domain_claimed(handle)
                except CommTeardownDeferred:
                    self._global_domain_free_results.pop(handle.domain_id, None)
                    raise
                except BaseException as exc:
                    self._global_domain_free_results[handle.domain_id] = exc
                    raise

            try:
                _run_isolated_call(
                    result,
                    release_claim,
                    name_prefix="simpler-global-domain-free-",
                    after_success=lambda: self._global_domain_free_results.__setitem__(handle.domain_id, None),
                )
            except KeyboardInterrupt as interrupt:
                if not isinstance(result.error, CommTeardownDeferred):
                    raise
                self._defer_retryable_domain_release(handle)
                raise _DeferredReleaseInterrupted(interrupt, result.error) from result.error
            if result.error is not None:
                raise result.error
            if not result.completed:
                raise RuntimeError("Global CommDomain release did not publish an outcome")

    def _release_global_domain_claimed(self, handle: GlobalCommDomainHandle) -> None:
        involved_nodes = tuple(dict.fromkeys(handle._node_slots))
        with self._domain_control_mu:
            try:
                self._reclaim_global_domain_nodes(
                    GlobalDomainReleaseCommand(handle.domain_id, handle.generation),
                    involved_nodes,
                )
                self._set_global_execution_fence(handle.domain_id, handle.members, False)
            except CommTeardownDeferred:
                raise
            except BaseException as exc:
                # Reverse result order can leave this reclamation to an ordinary
                # consumer. Publish failure before a new transaction can enter.
                self._record_unreclaimable(f"Global CommDomain {handle.name!r} release failed", exc)
                raise
        if self._live_global_domains.get(handle.name) is handle:
            self._live_global_domains.pop(handle.name)

    def _reclaim_global_domain_nodes(self, release_command, involved_nodes) -> None:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        if not involved_nodes:
            return
        command = encode_release_command(release_command)
        for control_name in (ControlName.UNMAP_DOMAIN, ControlName.RELEASE_DOMAIN):
            errors: list[BaseException] = []
            for node_worker_id in involved_nodes:
                try:
                    self._global_domain_control(node_worker_id, control_name, command)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
            if errors:
                raise RuntimeError(f"Global CommDomain {control_name.name} failed: {errors[0]}") from errors[0]

    def _execute_pending_global_domain_releases(self, resources: _RunResources) -> None:
        with resources.domain_lock:
            pending = list(resources.pending_release_global_domains)
        self._drain_pending_global_domain_snapshot(resources, pending)

    def _release_all_live_global_domains(
        self,
        resources: _RunResources | None = None,
        *,
        include_retained: bool = True,
    ) -> None:
        live_domains = self._live_global_domains if resources is None else resources.live_global_domains

        first_terminal_error: BaseException | None = None

        def _release(handle: GlobalCommDomainHandle) -> None:
            nonlocal first_terminal_error
            with self._hierarchical_start_cv:
                if (handle.retain_after_run and not handle.released and not include_retained) or (
                    self._domain_window_has_exports_locked(handle)
                ):
                    return
                if not handle.released:
                    handle._released = True  # noqa: SLF001 -- runtime owns this transition
            try:
                self._free_global_domain_after_fence(handle)
            except CommTeardownDeferred:
                if resources is not None:
                    resources.sweep_attempted_domain_ids.add(id(handle))
                self._defer_retryable_domain_release(handle)
                raise
            except _DeferredReleaseInterrupted as interrupted:
                if resources is not None:
                    resources.sweep_attempted_domain_ids.add(id(handle))
                    raise
                raise interrupted.interrupt from interrupted.deferred
            except BaseException as exc:
                self._defer_domain_retirement(handle)
                if resources is not None:
                    raise
                if first_terminal_error is None:
                    first_terminal_error = exc
                if self._close_sweep_terminal_error is None:
                    self._close_sweep_terminal_error = exc
            if self._live_global_domains.get(handle.name) is handle:
                self._live_global_domains.pop(handle.name)
            if live_domains.get(handle.name) is handle:
                live_domains.pop(handle.name)

        try:
            _raise_cleanup_first(_release, list(live_domains.values())[::-1])
        except BaseException as exc:
            if (
                resources is None
                and first_terminal_error is not None
                and (isinstance(exc, CommTeardownDeferred) or _is_deferred_join_interrupt(exc))
            ):
                raise first_terminal_error from None
            raise

    def _copy_borrowed_domain(self, handle, domain_rank, offset, nbytes, data=None) -> bytes:
        state = self._global_node_domain_for_ref(handle.ref)
        if state is None or state.borrowed_handle is not handle or state.phase is not GlobalDomainPhase.COMMIT:
            raise ValueError("domain copy requires a live grant on this L3")
        command = GlobalDomainCopyCommand(
            state.command.domain_id, state.command.generation, domain_rank, offset, nbytes, data or b""
        )
        return self._copy_global_domain_node(command, copy_to_device=data is not None)

    def _copy_to_global_domain(
        self, handle: GlobalCommDomainHandle, domain_rank: int, data: bytes, offset: int
    ) -> None:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        payload = bytes(data)
        member = handle.member(domain_rank)
        command = GlobalDomainCopyCommand(
            domain_id=handle.domain_id,
            generation=handle.generation,
            domain_rank=int(domain_rank),
            offset=int(offset),
            nbytes=len(payload),
            data=payload,
        )
        self._global_domain_control(
            handle._node_slots[member.domain_rank],
            ControlName.COPY_TO_DOMAIN,
            encode_copy_command(command, include_data=True),
        )

    def _copy_from_global_domain(
        self, handle: GlobalCommDomainHandle, domain_rank: int, nbytes: int, offset: int
    ) -> bytes:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        member = handle.member(domain_rank)
        command = GlobalDomainCopyCommand(
            domain_id=handle.domain_id,
            generation=handle.generation,
            domain_rank=int(domain_rank),
            offset=int(offset),
            nbytes=int(nbytes),
        )
        reply = self._global_domain_control(
            handle._node_slots[member.domain_rank],
            ControlName.COPY_FROM_DOMAIN,
            encode_copy_command(command, include_data=False),
        )
        return decode_copy_result(reply)

    def _seal_domain_cpu_exports(self, *, seal: bool = True) -> None:
        mappings = (mapping for handle in list(self._live_domains.values()) for mapping in handle._host_mappings)
        seal_host_mappings(mappings, seal=seal)

    def _release_all_live_domains(
        self, resources: _RunResources | None = None, *, include_retained: bool = True
    ) -> None:
        """Best-effort release of every still-live domain handle (LIFO).

        Called from the end-of-run sweep (after the owning run's pending
        releases) and from ``Worker.close``.  Skips the deferred-release
        queue because by the time this runs, drain has already happened —
        synchronous release of leftover handles is safe.  Falls back to
        immediate backend free + drop from ``_live_domains`` on each handle.

        Every handle is attempted. Failed frees transfer to the cleanup journal;
        close continues through native teardown before reporting unconfirmed debt.
        """
        live_domains = self._live_domains if resources is None else resources.live_domains
        first_terminal_error: BaseException | None = None

        def _record_sweep_terminal_error(exc: BaseException) -> None:
            nonlocal first_terminal_error
            if first_terminal_error is None:
                first_terminal_error = exc
            if self._close_sweep_terminal_error is None:
                self._close_sweep_terminal_error = exc

        def _release(handle: CommDomainHandle) -> None:
            with self._hierarchical_start_cv:
                if (handle.retain_after_run and not handle.released and not include_retained) or (
                    self._domain_window_has_exports_locked(handle)
                ):
                    return
                seal_host_mappings(handle._host_mappings)
                # The direct release is fenced from new exports by this state transition.
                handle._released = True  # noqa: SLF001 -- runtime owns the transition
            try:
                self._free_domain_after_fence(handle)
            except _DomainReleaseMarkerCleanupError as exc:
                self._defer_domain_retirement(handle)
                if resources is not None:
                    raise
                reported = False

                def _report_marker_error(err: BaseException = exc) -> None:
                    nonlocal reported
                    if not reported:
                        reported = True
                        raise err

                self._cleanup_journal.add_once(
                    "domain-marker-cleanup",
                    f"{not handle._global}:{handle.allocation_id}",
                    _report_marker_error,
                )
                _record_sweep_terminal_error(exc)
            except CommTeardownDeferred:
                if resources is not None:
                    resources.sweep_attempted_domain_ids.add(id(handle))
                self._defer_retryable_domain_release(handle)
                raise
            except _DeferredReleaseInterrupted as interrupted:
                if resources is not None:
                    resources.sweep_attempted_domain_ids.add(id(handle))
                    raise
                raise interrupted.interrupt from interrupted.deferred
            except BaseException as exc:
                self._defer_domain_retirement(handle)
                if resources is not None:
                    raise
                _record_sweep_terminal_error(exc)
            if self._live_domains.get(handle.name) is handle:
                self._live_domains.pop(handle.name)
            if live_domains.get(handle.name) is handle:
                live_domains.pop(handle.name)

        try:
            _raise_cleanup_first(_release, list(live_domains.values())[::-1])
        except BaseException as exc:
            if (
                resources is None
                and first_terminal_error is not None
                and (isinstance(exc, CommTeardownDeferred) or _is_deferred_join_interrupt(exc))
            ):
                raise first_terminal_error from None
            raise

    # ------------------------------------------------------------------
    # memory management — forward to C++ Orchestrator, which holds
    # per-WorkerThread mailbox_mu_ so these are safe to call concurrently
    # with in-flight dispatch on the same chip mailbox.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Child (kind4, device) pointer provenance (guard ②)
    #
    # Every mutator/reader below assumes the caller holds ``_child_prov_lock``,
    # so the enclosing op is atomic. Ordering is safety-first: record after a
    # successful native alloc; revoke before the native free.
    # ------------------------------------------------------------------

    def _child_prov_worker_lock(self, worker_id: int) -> threading.Lock:
        """Return the lock serializing native device ops on *worker_id* alone.

        Acquired *before* ``_child_prov_lock`` wherever both are needed; never the
        other way round, so the two can never deadlock.
        """
        with self._child_prov_lock:
            lock = self._child_prov_worker_locks.get(int(worker_id))
            if lock is None:
                lock = threading.Lock()
                self._child_prov_worker_locks[int(worker_id)] = lock
            return lock

    def _init_device_allocation_tables(self) -> None:
        """The device-allocation tables and the locks that fence them."""
        # Live device allocations, keyed by the identity that names one. Membership authorizes an
        # operand; it does not own the memory. Nothing in this table releases anything -- a malloc'd
        # allocation is freed by `free`, a domain's window by its collective release -- which is the
        # contract `self._buffers` does NOT have, where membership means "close() me".
        # Ordering is safety-first: an entry is recorded only after the native alloc succeeds, and
        # revoked BEFORE the native free (and before a domain's backend release), so an interrupted
        # op never leaves an identity resolving to memory that is already gone. Cleared on close().
        self._child_alloc = _DeviceAllocations()
        self._fixed_windows: dict[tuple[int, int, int], Buffer] = {}
        self._fixed_sram_windows: dict[tuple[int, int], Buffer] = {}
        self._fixed_memory_lock = threading.RLock()
        self._fixed_input_ranges: set[tuple[CanonicalIdentity, int, int]] = set()
        self._fixed_allocations: dict[CanonicalIdentity, tuple[Buffer, CanonicalIdentity, int, int]] = {}
        # First-fit only needs reservations from the same physical window.
        # Its aliases share one identity, even across L3 device mappings.
        self._fixed_by_window: dict[CanonicalIdentity, set[CanonicalIdentity]] = {}
        self._run_local_allocations: dict[CanonicalIdentity, _FixedPlacement] = {}
        self._fixed_memory_chips: set[int] = set()
        self._gm_source_references: dict = {}
        self._vmm_buffers: dict[CanonicalIdentity, _buffer_export._AllocationInfo] = {}
        self._buffer_exports: dict[int, _buffer_export._ExportLease] = {}
        # A Direct MPI L3 session can confirm retirement even after the source allocation was freed.
        self._retired_forwarded_exports: dict[int, bytes] | None = None
        self._forwarded_retirements: dict[tuple[int, int], tuple[BufferExport, bool]] = {}
        self._forwarded_retirement_active: dict[tuple[int, int], object] = {}
        self._export_sequence = _buffer_export._EXTERNAL_BORROW_TOKEN_BASE
        self._device_buffer_source: _DeviceBufferSource | None = None
        self._source_context_failed = False
        self._source_attachments: set[CanonicalIdentity] = set()
        self._chip_source_uses: dict[int, tuple[CanonicalIdentity, ...]] = {}
        self._chip_call_values: dict[int, Any] = {}
        # Which identities each CommDomain allocation minted, so its release revokes them together.
        self._domain_members: dict[_DomainAllocationKey, set[CanonicalIdentity]] = {}
        self._mpi_device_allocations: set[CanonicalIdentity] = set()
        # Local MPI domain slices allow bounded copies but never independent free/export.
        self._mpi_native_slices_live: set[CanonicalIdentity] = set()
        self._mpi_native_contexts: dict[CommDomainRef, tuple[int, int]] = {}
        self._mpi_base_comm = 0
        self._pending_device_frees: dict[CanonicalIdentity, Buffer] = {}
        self._unpublished_mpi_allocations: dict[int, set[tuple[int, int]]] = {}
        # Each L2 issues increasing buffer IDs within its session. None fences
        # further allocations after a reply leaves the new allocation unidentified.
        self._last_mpi_allocation_id: dict[int, int | None] = {}
        # Guards every device-allocation table. Entry points take it (`_require_device_capability`,
        # `_device_worker_for`, `_child_prov_check_dispatch`, `_drop_domain_allocs`); the `_locked`
        # helpers and the record/drop-one helpers assume the caller holds it. It is not reentrant,
        # so an entry point must never be called with it already held -- including indirectly
        # through `_child_prov_worker_lock`, which takes it to reach the per-worker lock table.
        # Authorization is fenced by that per-worker lock, not by this one: an op holds its chip's
        # lock across both the check and the native call, and every revoker of an allocation on
        # that chip takes the same lock before revoking.
        self._child_prov_lock = threading.Lock()
        # Per-worker locks for the *native* half of a provenance-guarded device op.
        # ``_child_prov_lock`` stays the bookkeeping lock (short, process-wide); the
        # long native call (malloc / free / copy) is serialized per worker instead, so
        # ops on different chips overlap while same-worker ordering is unchanged.
        self._child_prov_worker_locks: dict[int, threading.Lock] = {}

    @property
    def device_location(self) -> BufferLocation:
        """The current direct L2 device context, valid only in this process and incarnation.

        This identifies a source context; obtaining it registers no Buffer. It is not
        an allocation-ownership grant; close follows this Worker's owned/borrowed policy.
        """
        if self.level != 2:
            raise TypeError("device_location requires a direct L2 Worker")
        with self._operation_lease("device_location", requires_execution_context=False), self._child_prov_lock:
            if self._source_context_failed:
                raise ValueError("Worker no longer has a live device context for source registration")
            if self._chip_worker is None:
                raise ValueError("Worker no longer has a live device context for source registration")
            environment = self._chip_worker._execution_environment
            if environment is None:
                raise ValueError("Worker no longer has a live device context for source registration")
            if self._device_buffer_source is None:
                owner = weakref.ref(self)
                self._device_buffer_source = _DeviceBufferSource(
                    self._buffer_identity_allocator,
                    environment[3],
                    lambda: (worker := owner()) is not None
                    and worker._lifecycle is _Lifecycle.READY
                    and not worker._source_context_failed
                    and worker._chip_worker is not None
                    and worker._chip_worker._execution_environment == environment,
                )
            self._device_buffer_source._check_context()
            return BufferLocation(self._device_buffer_source)

    def register_device_storage(
        self, owner: object, *, address: int, nbytes: int, access: AccessMode = AccessMode.READWRITE
    ) -> Buffer:
        """Retain a native allocation owner on a borrowed A2/A3 direct L2 Worker.

        Pass a simpler.NativeStorage capsule for the entire allocation, not a
        Tensor view. Close the returned source after the last proven use.
        """
        if self._config.get("platform") == "a5":
            raise NotImplementedError("register_device_storage requires A2/A3 onboard")
        source = self.device_location._source
        registration = _NativeRegistration(self, owner)
        try:
            with self._operation_lease("register_device_storage"):
                return source.wrap(address, nbytes, access, native_owner=registration)
        except BaseException as primary:
            if registration.identity is not None:
                try:
                    source.rollback_registration(registration.identity)
                except BaseException as cleanup:
                    raise primary from cleanup
            raise

    def _attach_source_buffers_locked(self, args: Any) -> tuple[CanonicalIdentity, ...]:
        """Reserve source uses and install consumer snapshots under the chip/provenance locks."""
        source = self._device_buffer_source
        if source is None:
            self._child_prov_check_dispatch_locked(args, 0, api="submit")
            return ()
        for identity in tuple(self._source_attachments):
            if not source.live(identity):
                self._drop_device_alloc(identity)
                self._source_attachments.remove(identity)
        snapshots = source.acquire(args, self._source_attachments)
        identities = tuple(buffer.identity for buffer in snapshots)
        added = []
        try:
            for buffer in snapshots:
                if buffer.identity in self._source_attachments:
                    continue
                for other in self._child_alloc.values():
                    if buffer.base < other.base + other.nbytes and other.base < buffer.base + buffer.nbytes:
                        raise ValueError("source Buffer overlaps a registered allocation; reuse its Tensor views")
                # The marker precedes registration, including an interrupted native table update.
                self._source_attachments.add(buffer.identity)
                added.append(buffer.identity)
                self._record_device_alloc(buffer)
            self._child_prov_check_dispatch_locked(args, 0, api="submit")
        except BaseException:
            for identity in added:
                self._drop_device_alloc(identity)
                self._source_attachments.discard(identity)
            source.release(identities)
            raise
        return identities

    def _release_source_uses(self, run_id: int) -> None:
        with self._registry_lock:
            identities = self._chip_source_uses.pop(run_id, ())
            self._chip_call_values.pop(run_id, None)
        if identities:
            assert self._device_buffer_source is not None
            self._device_buffer_source.release(identities)
        registry = self._chip_import_registry
        if registry is not None and registry.host_mappings is not None:
            registry.host_mappings.release(run_id)

    def _record_device_alloc(self, handle: Buffer, *, domain_allocation_id: _DomainAllocationKey | None = None) -> None:
        """Make ``handle`` a live device allocation operands may name. Caller holds ``_child_prov_lock``.

        ``domain_allocation_id`` ties the identity to the CommDomain allocation that minted it, so
        that domain's release revokes it. A ``malloc``-backed handle has none. The registry keeps a
        private snapshot rather than the mutable object returned to the caller: identity resolves
        every execution field, so changing a public handle can never change the worker id, address,
        extent, access mode, or descriptor used by a later operation.
        """
        snapshot = replace(handle, _owner_slot=self._next_level_slot(handle.owner_worker_id))
        snapshot.freeze_descriptor()
        self._child_alloc.register(snapshot, domain_member=domain_allocation_id is not None)
        if domain_allocation_id is not None:
            self._domain_members.setdefault(domain_allocation_id, set()).add(handle.identity)

    def _drop_device_alloc(self, identity: CanonicalIdentity) -> None:
        """Revoke one allocation. Caller holds ``_child_prov_lock``.

        Called BEFORE the native free (safety-first), so an interrupted free never leaves an
        identity resolvable to an address that is already gone.
        """
        self._gm_source_references.pop(identity, None)
        self._child_alloc.revoke(identity)

    def _drop_domain_allocs(self, allocation_id: _DomainAllocationKey) -> None:
        """Revoke every identity a CommDomain allocation minted. Caller holds neither lock.

        Runs at the start of the domain's physical release, before the backend free (see
        ``_release_domain_now``). The backend release is keyed by allocation id and takes no pointer,
        so revoking by allocation id is the same unit the release itself uses.

        Each chip's identities are revoked under that chip's ``_child_prov_worker_lock``, the same
        fence an authorized copy holds through its native call, so a release can never land between
        a copy's authorization and its commit. The chips are taken one at a time and never nested:
        an identity belongs to exactly one native slot, so per-chip exclusion is the whole
        requirement, and the backend free still runs after every revocation.

        The final pass drops the membership record. Its ``_child_alloc`` sweep is fail-safe rather
        than load-bearing: both tables are written together, and a ``buffer_id`` never repeats
        within an owner incarnation, so a member absent from ``_child_alloc`` during the first pass
        was already revoked and no later pass can resurrect it.
        """
        with self._child_prov_lock:
            worker_ids = sorted(
                {
                    handle._owner_slot
                    for identity in self._domain_members.get(allocation_id, ())
                    if (handle := self._child_alloc.get(identity)) is not None
                }
            )
        for worker_id in worker_ids:
            # Taken outside `_child_prov_lock`: `_child_prov_worker_lock` acquires it to reach the
            # per-worker lock table, and that lock is not reentrant.
            with self._child_prov_worker_lock(worker_id):
                with self._child_prov_lock:
                    for identity in tuple(self._domain_members.get(allocation_id, ())):
                        handle = self._child_alloc.get(identity)
                        if handle is not None and handle._owner_slot == worker_id:
                            self._drop_device_alloc(identity)
        with self._child_prov_lock:
            for identity in self._domain_members.pop(allocation_id, set()):
                self._mpi_native_slices_live.discard(identity)
                self._drop_device_alloc(identity)

    def _require_freeable(self, handle: Buffer, *, api: str) -> Buffer:
        """The registered allocation ``handle`` names, provided ``free`` is what releases it.

        Caller holds ``_child_prov_lock``. A ``VMM_WINDOW`` identity is refused because that memory
        belongs to the comm backend, which reclaims the whole window collectively -- freeing it
        through the device allocator would release memory a different allocator owns.
        """
        registered = self._child_alloc.get(handle.identity)
        if registered is None:
            raise ValueError(
                f"Worker.{api}: {handle.identity} is not a live device allocation on this worker "
                f"(never allocated here, or already freed)"
            )
        if (
            registered.backend_kind is not BackendKind.DEVICE_MALLOC
            and handle.identity not in self._mpi_device_allocations
        ):
            raise ValueError(
                f"Worker.{api}: {handle.identity} is a CommDomain buffer; it is released with its "
                f"domain, never through {api}"
            )
        return registered

    def _owner_endpoint_context(self, *, mailbox: bool = False) -> ImportContext:
        """This Worker as a consumer endpoint: a host process that owns this nonce's chip children.

        ``device_owner_instance_id`` is what separates it from a SUB child, the other host
        endpoint: neither can map a device backing, and only this one can still reach one, by
        driving the control mailbox of the chip that owns it.
        """
        return ImportContext(
            deployment=HOST_CPU,
            device_owner_instance_id=self._owner_instance_id,
            host_owner_instance_id=self._owner_instance_id,
            shared_heap_files=self._shared_heap_files,
            mailbox=mailbox,
        )

    def _device_worker_for(self, identity: CanonicalIdentity, *, api: str) -> int:
        """The next-level worker ``identity``'s device allocation lives on.

        Lock selection only -- ``_require_device_capability`` re-resolves the same identity under
        that lock and is the authorization. Reading the worker off the caller's handle instead
        would let a wrong id serialize this op against another chip's queue.
        """
        with self._child_prov_lock:
            if identity in self._source_attachments:
                raise ValueError(f"Worker.{api}: borrowed source Buffer supports submit; use its allocator for IO/free")
            bound = self._child_alloc.get(identity)
            if bound is None:
                raise ValueError(
                    f"Worker.{api}: {identity} is not a live device allocation on this worker "
                    f"(never allocated here, already freed, or its domain was released)"
                )
            return bound._owner_slot

    def _require_device_capability_locked(
        self,
        identity: CanonicalIdentity,
        capability: BufferCapability,
        nbytes: int,
        *,
        offset: int = 0,
        api: str,
    ) -> Buffer:
        """Authorize ``capability`` over a registered device Buffer. Caller holds
        ``_child_prov_lock``.

        The identity is the input and the pointer is the *result*, which is the whole point: a
        pointer says nothing about which allocation it currently belongs to, so a handle whose
        backing was freed and whose address the allocator then handed to a new allocation passes a
        pointer check and fails this one. ``buffer_id`` never repeats within an owner incarnation and
        ``generation`` separates incarnations, so a stale identity resolves to nothing.

        The mechanism is not assumed here: ``select_adapter`` decides it from the registered
        descriptor and this Worker's own endpoint, the same judgment a consumer endpoint runs. A
        Worker is a host endpoint that owns chip children, so a device backing minted by this Worker
        resolves to ``OWNER_DELEGATED_COPY`` -- it cannot hold a device VA, but it can ask the chip
        that owns the allocation to copy, which is exactly what this authorizes. The rights are that
        adapter's, narrowed by the allocation's own ``AccessMode``, so ``DIRECT_LOAD`` /
        ``DIRECT_STORE`` are absent: they would name a dereference no caller on this side performs.

        The extent is the registered handle's, never the caller's: a copy may cover any range inside
        the allocation, and ``offset`` is measured from the allocation's own base, so naming a
        sub-range never requires naming an address.
        """
        if nbytes < 0:
            raise ValueError(f"Worker.{api}: nbytes must be non-negative, got {nbytes}")
        if offset < 0:
            offset_name = "dst_offset" if capability is BufferCapability.COPY_TO else "src_offset"
            raise ValueError(f"Worker.{api}: {offset_name} must be non-negative, got {offset}")
        handle = self._child_alloc.get(identity)
        if handle is None:
            raise ValueError(
                f"Worker.{api}: {identity} is not a live device allocation on this worker "
                f"(never allocated here, already freed, or its domain was released)"
            )
        self._use_domains_for_identities({identity}, provenance_locked=True)
        if isinstance(handle.shm, HostBufferMapping) and capability in (
            BufferCapability.COPY_TO,
            BufferCapability.COPY_FROM,
        ):
            raise ValueError(f"Worker.{api}: use Buffer.shm.buf for CPU copies of Host-source domain buffers")
        if identity in self._mpi_device_allocations or identity in self._mpi_native_slices_live:
            granted = {BufferCapability.COPY_TO, BufferCapability.COPY_FROM}
        else:
            kind, _profile = select_adapter(
                handle.to_descriptor(), self._owner_endpoint_context(), where=f"Worker.{api}"
            )
            granted = capabilities_for_adapter(kind, handle.access)
        if capability not in granted:
            needed_access = (
                "WRITE"
                if capability in (BufferCapability.COPY_TO, BufferCapability.DIRECT_STORE)
                else "READ"
                if capability in (BufferCapability.COPY_FROM, BufferCapability.DIRECT_LOAD)
                else capability.value
            )
            raise ValueError(
                f"Worker.{api}: {identity} was allocated {handle.access.name}, which grants "
                f"{sorted(c.value for c in granted)} -- not {capability.value}; this direction needs {needed_access}"
            )
        extent = int(handle.nbytes)
        if offset > extent or nbytes > extent - offset:
            raise ValueError(
                f"Worker.{api}: [{offset}, {offset}+{nbytes}) overruns {identity}; the range exceeds "
                f"the {extent}-byte backing"
            )
        resources = self._building_run_resources
        if resources is not None and _callback_frame_for(self) is not None:
            resources.touched_identities.add(identity)
        return handle

    def _require_device_capability(
        self,
        identity: CanonicalIdentity,
        capability: BufferCapability,
        nbytes: int,
        *,
        offset: int = 0,
        api: str,
    ) -> Buffer:
        """Locking entry point for tests and callers that do not already hold provenance."""
        with self._child_prov_lock:
            return self._require_device_capability_locked(identity, capability, nbytes, offset=offset, api=api)

    @staticmethod
    def _names_device_allocation(args: Any) -> bool:
        """Whether any arg names a child device allocation, and so needs authorizing.

        A ``DEVICE_MALLOC`` (worker device malloc) or ``VMM_WINDOW`` (domain-carved) ref names an
        allocation behind a chip boundary, so its identity is what the owner can resolve.
        Host-backed refs (POSIX/fork shm) name nothing the owner allocation table holds and
        contribute nothing.
        """
        return args.has_device_backed_tensor() or args._has_device_reference()

    def _mpi_native_domain_control(self, command, payload, register, revoke) -> bytes:
        """Serve a co-located L3's native collective. Only the L3 owns control mappings."""
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        chip = self._chip_worker
        if self.level != 2 or chip is None:
            raise RuntimeError("native communication requires a ready L2")
        if command == ControlName.INIT_CHIP_COMM:
            self._mpi_base_comm = _init_native_comm(chip, payload.decode("ascii"))
            return b""
        if command == ControlName.ALLOC_CHIP_DOMAIN:
            owner, request, reply = _MPI_DOMAIN_REQUEST.unpack(payload)
            allocation, rank, ctx, slices = _allocate_native_windows(
                chip, _read_shm_name(request, 0), _read_shm_name(reply, 0), self._mpi_base_comm
            )
            ref = CommDomainRef(owner, allocation, 1)
            self._mpi_native_contexts[ref] = (rank, ctx)
            backings = tuple(self._domain_slice(ptr, size, 0) for ptr, size in slices)
            with self._child_prov_lock:
                for backing in backings:
                    self._record_device_alloc(backing, domain_allocation_id=allocation)
            return register(allocation, 1, backings, native=True)
        if command != ControlName.RELEASE_CHIP_DOMAIN:
            raise ValueError("unknown native domain command")

        def retire(allocation):
            # Stop resolving handles before issuing the native collective. A deferred
            # release retries only the backend operation, never the previous grant.
            revoke(allocation, 1)
            self._drop_domain_allocs(allocation)
            for ref in tuple(self._mpi_native_contexts):
                if ref.domain_id == allocation:
                    del self._mpi_native_contexts[ref]

        try:
            _, marker_error = _release_native_windows(chip, payload.decode("ascii"), self._mpi_base_comm, revoke=retire)
        except CommTeardownDeferred:
            return b"deferred"
        return b"markers" if marker_error is not None else b""

    def _resolve_domain_context_scalar(self, binding, node_worker_id: int) -> int:
        ref = CommDomainRef(binding.owner_instance_id, binding.domain_id, binding.generation)
        native = self._mpi_native_contexts.get(ref)
        if native is not None:
            if native[0] != binding.domain_rank:
                raise ValueError("domain context rank does not belong to this L2 session")
            return native[1]
        state = self._global_node_domain_for_ref(ref)
        if (
            self.level != 2
            or state is None
            or state.phase is not GlobalDomainPhase.COMMIT
            or state.command.generation != binding.generation
            or state.command.owner_instance_id != binding.owner_instance_id
            or not 0 <= binding.domain_rank < len(state.command.members)
        ):
            raise ValueError("domain context has no committed grant on this L2 session")
        member = state.command.members[binding.domain_rank]
        context = state.contexts.get(0)
        if (
            member.node_worker_id != node_worker_id
            or member.local_worker_id != 0
            or context is None
            or context.domain_rank != binding.domain_rank
            or not context.device_ctx
        ):
            raise ValueError("domain context rank does not belong to this L2 session")
        return context.device_ctx

    def _bind_domain_contexts(self, args, sidecar, target_worker_id: int, context_domains: list[CommDomainHandle]):
        if sidecar is None or not sidecar.domain_contexts:
            return args, sidecar
        if self.level != 3 or target_worker_id < 0:
            raise ValueError("domain context arguments require an explicit L3-to-L2 target")
        scalars = [args.scalar(index) for index in range(args.scalar_count())]
        remote = self._is_remote_chip(target_worker_id)
        indices = set()
        for binding in sidecar.domain_contexts:
            domain = binding.domain
            ref = CommDomainRef(binding.owner_instance_id, binding.domain_id, binding.generation)
            if domain.released or domain._ref != ref:
                raise ValueError("domain context refers to a stale or foreign domain")
            if binding.scalar_index in indices or not 0 <= binding.scalar_index < len(scalars):
                raise ValueError("domain context scalar index is invalid")
            if domain.borrowed:
                state = self._global_node_domain_for_ref(ref)
                if state is None or state.phase is not GlobalDomainPhase.COMMIT or state.borrowed_handle is not domain:
                    raise ValueError("domain context refers to a stale or foreign domain grant")
                context = state.contexts.get(target_worker_id)
                if context is None or context.domain_rank != binding.domain_rank:
                    raise ValueError("domain context rank does not match the task's target chip")
            else:
                if self.live_domains.get(domain.name) is not domain:
                    raise ValueError("domain context refers to a stale or foreign domain")
                if domain._worker_slots[binding.domain_rank] != target_worker_id:
                    raise ValueError("domain context rank does not match the task's target chip")
                context_domains.append(domain)
                context = None if remote else domain.local_context(binding.domain_rank)
            indices.add(binding.scalar_index)
            scalars[binding.scalar_index] = context.device_ctx if not remote and context is not None else 0
        bound_args = args._with_scalar_values(scalars)
        bound_sidecar = replace(sidecar, domain_contexts=sidecar.domain_contexts if remote else ())
        if not remote and not bound_sidecar.inline_payload and not any(bound_sidecar.tensors):
            bound_sidecar = None
        return bound_args, bound_sidecar

    def _prepare_buffer_references(self, args, sidecar, target_worker_id: int):
        """Authorize registered address-free references under the provenance lock."""
        if not args._has_device_reference():
            return sidecar
        refs = list(sidecar.tensors) if sidecar is not None else [None] * args.tensor_count()
        for index in args._device_reference_slots():
            tensor = args.tensor(index)
            descriptor = tensor.buffer
            bound = self._child_alloc.get(descriptor.identity)
            explicit = refs[index] is not None and refs[index].present
            if explicit and bound is None:
                continue
            if (
                explicit
                or bound is None
                or bound.backend_kind != BackendKind.REMOTE_SIDECAR
                or bound._owner_slot != target_worker_id
                or bound.to_descriptor() != descriptor
            ):
                raise ValueError("Buffer reference is stale, targets another worker, or differs from its registration")
            required = _required_remote_access_for_tag(args.tag(index))
            granted = {AccessMode.READ: 1, AccessMode.WRITE: 2, AccessMode.READWRITE: 3}[bound.access]
            if required & ~granted:
                raise ValueError("Buffer reference does not grant the requested tensor access")
            if sidecar is None:
                if bound._remote_ref is not None:
                    raise ValueError("remote Buffer reference requires a remote task dispatcher")
                continue
            if bound._remote_ref is None:
                raise ValueError("local Buffer reference cannot target a remote task dispatcher")
            reference_id, generation = bound._remote_ref
            refs[index] = _RemoteTensorSidecar(
                True,
                _RemoteTensorDesc(
                    address_space=RemoteAddressSpace.REMOTE_DEVICE,
                    owner_worker_id=target_worker_id,
                    buffer_id=reference_id,
                    generation=generation,
                    offset=tensor.byte_offset,
                    nbytes=bound.nbytes - tensor.byte_offset,
                ),
            )
        return replace(sidecar, tensors=tuple(refs)) if sidecar is not None else None

    @staticmethod
    def _fixed_view_span(view) -> int:
        """Byte span protected by a view, including gaps between strided elements."""
        return _strided_byte_span(view.shapes, view.strides, int(get_element_size(view.dtype)))

    def _bind_fixed_storage_references(self, args, *, window_ranges=None):
        """Attach validated source geometry without changing any operand handle.

        The dispatch provenance lock protects allocation snapshots. The platform
        has already established each fixed window's visibility and identity.
        """
        if not self._fixed_windows and not self._gm_source_references:
            return args
        roots = {window.identity for window in self._fixed_windows.values()}
        references = {}
        for index in range(args.tensor_count()):
            identity = args.tensor(index).buffer.identity
            if identity in self._gm_source_references:
                references[index] = self._gm_source_references[identity]
                continue
            allocation = self._fixed_allocations.get(identity)
            origin = allocation[1] if allocation is not None else identity
            if origin not in roots:
                continue
            if window_ranges is not None and identity == origin:
                view = args.tensor(index)
                begin = view.byte_offset
                span = self._fixed_view_span(view)
                self._check_local_window_access(identity, begin, span)
                window_ranges.setdefault(identity, []).append((begin, begin + span))
            operand = self._child_alloc.get(identity)
            storage = self._child_alloc.get(origin)
            if operand is None or storage is None:
                raise ValueError("fixed storage reference was revoked before submission")
            offset = operand.base - storage.base
            if offset < 0 or offset + operand.nbytes > storage.nbytes:
                raise ValueError("fixed allocation exceeds its registered source storage")
            references[index] = (origin, storage._owner_slot, offset, storage.nbytes)
        return args._with_storage_references(references) if references else args

    @staticmethod
    def _identities_in_args(args: Any) -> set[CanonicalIdentity]:
        """Every tensor arg's identity in ``args``."""
        return set(args.identities())

    def _prepare_local_group_template(self, plan, workers, contexts, context_domains, chip):
        """Authorize a shared template while the callback owns its backing resources."""
        resources = self._building_run_resources
        if resources is None:
            return None
        with self._child_prov_lock:
            # Alias checks need every operand, including identities retained earlier in this run.
            check_aliases = bool(self._fixed_windows or self._gm_source_references)
            touched = _RunBufferUses() if check_aliases else resources.touched_identities
            prepared = self._child_alloc.prepare_group_template(
                plan,
                workers,
                contexts,
                self._shm_token,
                chip,
                touched,
                self._worker.get_orchestrator() if self._worker is not None else None,
            )
            if prepared is None:
                return None
            group, host, pending = prepared
            # TMR registers local POSIX backings even for ordinary Host transfers.
            if self._host_group_mappings is not None and any(
                desc.backend_kind == BackendKind.POSIX_SHM and desc.identity in self._buffers for _, _, desc in host
            ):
                return None
            self._check_group_host_sources(host, workers, plan)
            for target in workers:
                self._require_child_available(target)
            if pending is None:
                # Let the per-member validator report the offending operand.
                return None
            if check_aliases and (
                not pending.isdisjoint(self._gm_source_references)
                or not pending.isdisjoint(self._fixed_allocations)
                or any(window.identity in pending for window in self._fixed_windows.values())
            ):
                return None
            self._record_submission_uses((), context_domains, pending=pending, provenance_locked=True)
        return group

    def _input_heap_identity(self, ring: int) -> CanonicalIdentity:
        # Each heap is one mapping in every child, including exec-mode chips.
        if ring not in self._input_heap_ids:
            self._input_heap_ids[ring] = self._burn_buffer_identity()
        return self._input_heap_ids[ring]

    def _copy_program_input(self, descriptor: BufferDescriptor, offset: int, destination: int, size: int) -> None:
        """Copy one validated external input while its Host backing is pinned."""
        with self._registry_lock:
            owner = self._buffers.get(descriptor.identity)
            if owner is not None and descriptor.backend_kind in (BackendKind.POSIX_SHM, BackendKind.SHARED_FD_SLICE):
                if owner.closed or owner.to_descriptor() != descriptor:
                    raise ValueError("Program input differs from its registered Host buffer")
                with owner._pin_host_mapping() as source:
                    ctypes.memmove(destination, ctypes.addressof(ctypes.c_char.from_buffer(source, offset)), size)
                return
        context = ImportContext(deployment=HOST_CPU, shared_heap_files=self._shared_heap_files)
        with contextlib.closing(ImportRegistry(context)) as imports:
            source = imports.materialize(descriptor)
            ctypes.memmove(destination, source.base + offset, size)

    def _check_group_allocations_locked(self, members: list[TaskArgs], workers: list[int]) -> _RunBufferUses | None:
        resources = self._building_run_resources
        if resources is None:
            return None
        return self._child_alloc.check_group(members, workers, resources.touched_identities)

    def _record_submission_uses(
        self,
        members: Sequence[TaskArgs],
        context_domains: Sequence[CommDomainHandle] = (),
        ccu_domains: dict[int, CommDomainHandle] | None = None,
        *,
        pending: _RunBufferUses | None = None,
        provenance_locked: bool = False,
        local_mappings: Sequence[tuple[TaskArgs, int]] = (),
    ) -> None:
        """Validate the whole submission before adding any of its uses to the run.

        Local Groups supply the identities collected during native validation.
        For other submissions, collect all members after binding their final views.
        Record before admission because a native submit may commit before raising.
        """
        identities = pending if pending is not None else {key for args in members for key in args.identities()}
        if not identities and not context_domains and not ccu_domains and not local_mappings:
            return
        resources = self._building_run_resources
        # Resolve provenance before locking any local Host backing.
        domains = self._domains_for_identities(
            identities, provenance_locked=provenance_locked, context_domains=context_domains, ccu_domains=ccu_domains
        )
        if local_mappings:
            frame = _callback_frame_for(self)
            assert frame is not None and self._host_group_mappings is not None
            with self._host_group_mappings.prepare(frame.run_id, local_mappings):
                self._use_domains(domains)
                if resources is not None:
                    resources.retained_host_run_id = frame.run_id
        else:
            self._use_domains(domains)
        if resources is None:
            return
        if self._fork_builtins:
            with self._registry_lock:
                for identity, handle in self._fork_builtins.items():
                    if identity in identities:
                        self._pin_fork_storage_locked(handle, resources)
        if ccu_domains:
            resources.ccu_domains.update(ccu_domains)
        if isinstance(identities, _RunBufferUses):
            resources.touched_identities.merge(identities)
        else:
            resources.touched_identities.update(identities)

    def _use_domains_for_identities(
        self, identities: set[CanonicalIdentity] | _RunBufferUses, *, provenance_locked: bool = False
    ) -> None:
        self._use_domains(self._domains_for_identities(identities, provenance_locked=provenance_locked))

    def _domains_for_identities(
        self,
        identities: set[CanonicalIdentity] | _RunBufferUses,
        *,
        provenance_locked: bool = False,
        context_domains: Sequence[CommDomainHandle] = (),
        ccu_domains: dict[int, CommDomainHandle] | None = None,
    ) -> dict[CommDomainHandle, None]:
        domains = dict.fromkeys(context_domains)
        if ccu_domains:
            domains.update(dict.fromkeys(ccu_domains.values()))
        if identities:
            # Dispatch and copy authorization may already hold the non-reentrant lock.
            with contextlib.nullcontext() if provenance_locked else self._child_prov_lock:
                used = {key for key, members in self._domain_members.items() if not identities.isdisjoint(members)}
            if used:
                for handle in (*self._live_domains.values(), *self._live_global_domains.values()):
                    if self._domain_provenance_key(handle) in used:
                        domains[handle] = None
        return domains

    def _use_domains(self, domains: dict[CommDomainHandle, None]) -> None:
        if not domains:
            return
        resources = self._building_run_resources if _callback_frame_for(self) is not None else None
        # A failed earlier run can concurrently revoke retained domains at its fence.
        with self._hierarchical_start_cv:
            for handle in domains:
                handle._require_ready()
            if resources is not None:
                for handle in domains:
                    self._record_domain_use(handle, resources)

    def _check_group_host_sources(
        self,
        sources: Iterable[tuple[int, int, BufferDescriptor]],
        workers: list[int],
        template: GroupTaskArgs | None,
    ) -> None:
        # Local release_buffer is serialized against the whole graph callback.
        # Imported shared-memory descriptors remain under the exporter's lease.
        if not sources:
            return
        with self._registry_lock:
            for rank, index, descriptor in sources:
                identity = descriptor.identity
                if bytes(identity.owner_instance_id) != self._owner_instance_id:
                    continue
                owner = self._buffers.get(identity)
                if owner is not None:
                    if not owner.closed and owner.to_descriptor() == descriptor:
                        continue
                elif self._orch is not None and self._orch._local_heap_address(descriptor) is not None:
                    continue
                name = (template._tensor_name(index) if template is not None else None) or f"arg {index}"
                raise ValueError(
                    f"orch.submit_next_level_group: {name}, logical rank {rank}, "
                    f"worker {self._next_level_id(workers[rank])}: released or changed Host buffer"
                )

    def _child_prov_check_dispatch_locked(
        self, args: Any, target_worker_id: int, *, api: str, group_template: tuple[int, GroupTaskArgs] | None = None
    ) -> None:
        """Validate device args against the worker they are dispatched to.

        The caller holds ``_child_prov_lock`` until native submission or an accepted-use
        reservation is published. L2 publishes under the chip's free lock and keeps that
        reservation through finalization; L3 holds the provenance lock through native submit.

        The identity carries which worker owns the allocation, so "wrong worker" is an equality on
        the registered handle rather than a lookup keyed by the pair. The descriptor sent to native
        must also match the private allocation snapshot exactly: authorization and execution consume
        the same Buffer, so a same-identity descriptor with a changed body/backend/extent/access is
        rejected before the submit can commit.

        The walk itself runs in ``ProvenanceTable``: one dispatch names every argument, and reading
        each one's descriptor back into Python costs more than comparing it. Only the refusal
        returns here, where naming the argument is worth an object.
        """
        failure = self._child_alloc.check_dispatch(args, target_worker_id)
        if failure is None:
            return
        arg_index, reason = failure
        target_worker_id = self._next_level_id(target_worker_id)
        identity = args.tensor(arg_index).buffer.identity
        if group_template is not None:
            rank, template = group_template
            name = template._tensor_name(arg_index) or f"arg {arg_index}"
            bound = self._child_alloc.get(identity)
            detail = "stale allocation" if bound is None else f"actual worker {bound.owner_worker_id}"
            if reason != PROV_NOT_LIVE:
                detail = "descriptor differs from the registered allocation"
            raise ValueError(f"orch.{api}: {name}, logical rank {rank}: expected worker {target_worker_id}, {detail}")
        if reason == PROV_NOT_LIVE:
            raise ValueError(
                f"orch.{api}: device argument (arg {arg_index}, {identity}) is not a live "
                f"allocation on target worker {target_worker_id} (wrong worker, or stale)"
            )
        raise ValueError(
            f"orch.{api}: device argument (arg {arg_index}, {identity}) does not match "
            "the descriptor registered for that allocation"
        )

    def _require_local_next_level_target(self, worker_id: int, *, api: str) -> None:
        """Validate NEXT_LEVEL routing for a local-namespace callable.

        Registered remote L2 runners carry the CHIP callable registry and can
        receive CHIP tasks from their L3. Remote L3 dispatcher targets require
        an imported orchestration and cannot receive a local-namespace handle here.
        """
        if worker_id in self._mpi_direct_worker_ids and not self._is_remote_chip(worker_id):
            raise ValueError(
                f"orch.{api}: worker {self._next_level_id(worker_id)} is a remote NEXT_LEVEL worker; "
                "a local callable must target a local child (remote workers only run imported orchestrations)"
            )

    def _clear_child_prov(self) -> None:
        """Drop the whole device-allocation table (close-path hygiene).

        Revoking authorization only: the allocations themselves die with the chip children this
        teardown is already reaping.
        """
        with self._child_prov_lock:
            for window in self._fixed_windows.values():
                window.closed = True
            self._fixed_windows.clear()
            self._fixed_sram_windows.clear()
            for allocation, *_ in self._fixed_allocations.values():
                allocation.closed = True
            self._fixed_allocations.clear()
            self._fixed_by_window.clear()
            self._run_local_allocations.clear()
            self._fixed_input_ranges.clear()
            self._gm_source_references.clear()
            self._child_alloc.clear()
            self._source_attachments.clear()
            self._domain_members.clear()
            self._mpi_device_allocations.clear()
            self._mpi_native_slices_live.clear()

    def _check_chip_worker_id(self, worker_id: int) -> None:
        """Range-check ``worker_id`` against the L3-level chip mailbox set.

        Memory ops are only meaningful at L3 (one chip worker per id).
        At L4+ ``_chip_shms`` is empty and ``next_level_threads_`` holds
        L3 worker children that don't service CTRL_MALLOC / FREE / COPY_*
        — without this guard, ``_Orchestrator.malloc(0)`` would dispatch
        to an L3 child mailbox, get a silent CONTROL_DONE from its
        loop's default branch, and return a garbage pointer.
        """
        if not self._is_remote_chip(worker_id) and not 0 <= worker_id < len(self._chip_shms):
            count = (
                len(self._mpi_direct_worker_ids)
                if self.level == 3 and self._mpi_direct_worker_ids
                else len(self._chip_shms)
            )
            raise IndexError(f"worker_id {worker_id} out of range (have {count} chips)")

    def device_memory(
        self, *, worker_id: int | WorkerTopology | None = None
    ) -> DynamicDeviceMemory | FixedDeviceMemory:
        """Select the memory operations supported by an initialized chip.

        An L2 Worker owns chip 0. An L3 Worker selects a direct child by its
        topology node or logical ID, independently of its physical device ID.
        """
        with self._operation_lease("device_memory"):
            if self.level not in (2, 3):
                raise NotImplementedError("device_memory requires an L2 or L3 chip owner")
            if worker_id is None:
                if self.level == 3:
                    raise TypeError("L3 device_memory requires an explicit worker_id")
                worker_id = 0
            if isinstance(worker_id, bool):
                raise TypeError("worker_id must be an integer chip rank")
            rank = self._next_level_slot(worker_id)
            self._check_device_memory_rank(rank)
            if self._has_fixed_memory_windows(rank):
                return FixedDeviceMemory(self, rank)
            return DynamicDeviceMemory(self, rank)

    def _check_device_memory_rank(self, worker_id: int) -> None:
        if self.level == 2:
            if worker_id != 0:
                raise IndexError("L2 has only chip worker 0")
        else:
            self._check_chip_worker_id(worker_id)

    def _has_fixed_memory_windows(self, worker_id: int) -> bool:
        if self.level == 2:
            return getattr(self._chip_worker, "has_fixed_memory_windows", False) is True
        return worker_id in self._fixed_memory_chips

    def _query_fixed_memory_window(self, worker_id: int, core: int, device: int = -1) -> tuple[int, int]:
        if self.level == 2:
            assert self._chip_worker is not None
            return self._chip_worker.get_fixed_memory_window(core, device)
        assert self._worker is not None
        reply = self._worker.control_payload(
            WorkerType.NEXT_LEVEL,
            worker_id,
            _CTRL_FIXED_MEMORY_WINDOW,
            _FIXED_WINDOW_FRAME.pack(core, device, 0, 0),
            self._py_control_timeout_s,
        )
        status, _, base, nbytes = _FIXED_WINDOW_FRAME.unpack(reply)
        if status == _FIXED_WINDOW_UNAVAILABLE:
            raise NotImplementedError("device has no requested memory window")
        if status == _FIXED_WINDOW_INVALID_CORE:
            raise ValueError(f"invalid memory window Device/Core selector: deviceid={device}, coreid={core}")
        if status:
            raise RuntimeError(f"unknown fixed memory window query status {status}")
        return base, nbytes

    def _get_fixed_memory_address(
        self, worker_id: int, memory: str | None, coreid: int | None, deviceid: int | None = None
    ) -> FixedMemoryAddress:
        memory, core, device = _fixed_window_request(memory, coreid, deviceid)
        worker_id = operator.index(worker_id)
        api = "device_memory().get_base_addr"
        with self._operation_lease(api), self._device_control_admission(api):
            if self.level not in (2, 3):
                raise NotImplementedError("get_base_addr requires an L2 or L3 chip owner")
            self._check_device_memory_rank(worker_id)
            if not self._has_fixed_memory_windows(worker_id):
                raise NotImplementedError("chip runtime does not expose fixed memory windows")
            with self._fixed_memory_lock, self._child_prov_worker_lock(worker_id):
                key = (worker_id, core, device)
                with self._child_prov_lock:
                    window = self._fixed_windows.get(key)
                if window is None:
                    base, nbytes = self._query_fixed_memory_window(worker_id, core, device)
                    if not base or not nbytes:
                        raise ValueError(f"{memory} memory window is unavailable")
                    source = self._fixed_memory_source_device(worker_id, device)
                    if core >= 0:
                        with self._child_prov_lock:
                            window = self._fixed_sram_windows.get((source, core))
                    else:
                        # Native visibility decides domain membership; equal virtual
                        # addresses in unrelated domains do not establish an alias.
                        with self._child_prov_lock:
                            candidates = [
                                (target, candidate)
                                for (target, candidate_core, _), candidate in self._fixed_windows.items()
                                if candidate_core < 0
                            ]
                        for target, candidate in candidates:
                            try:
                                mapped = self._query_fixed_memory_window(target, core, source)
                            except (ValueError, NotImplementedError):
                                continue
                            if mapped == (base, nbytes):
                                window = candidate
                                break
                    if window is not None:
                        if (window.base, window.nbytes) != (base, nbytes):
                            raise RuntimeError("same source storage has inconsistent virtual addresses")
                        with self._child_prov_lock:
                            self._fixed_windows[key] = window
                        return FixedMemoryAddress(window)
                    identity = self._burn_buffer_identity()
                    window = wrap_vmm_window(
                        base,
                        nbytes,
                        bytes(identity.owner_instance_id),
                        int(identity.buffer_id),
                        f"L{self.level}",
                        generation=int(identity.generation),
                        owner_worker_id=self._next_level_id(worker_id),
                    )
                    try:
                        with self._child_prov_lock:
                            self._record_device_alloc(window)
                        self._grant_fixed_mapping(window, worker_id, core, device)
                        with self._child_prov_lock:
                            self._fixed_windows[key] = window
                            if core >= 0:
                                self._fixed_sram_windows[(source, core)] = window
                    except BaseException:
                        with self._child_prov_lock:
                            self._drop_device_alloc(window.identity)
                            self._fixed_windows.pop(key, None)
                            if core >= 0 and self._fixed_sram_windows.get((source, core)) is window:
                                self._fixed_sram_windows.pop((source, core))
                        window.closed = True
                        raise
        return FixedMemoryAddress(window)

    def _fixed_memory_source_device(self, worker_id: int, device: int) -> int:
        if device != -1:
            return device
        return self._config.get("device_id", 0) if self.level == 2 else self._config["device_ids"][worker_id]

    def _grant_fixed_mapping(self, buffer: Buffer, worker_id: int, core: int, device: int) -> None:
        source = self._fixed_memory_source_device(worker_id, device)
        if self.level == 3:
            for target in range(len(self._config.get("device_ids", ()))):
                try:
                    base, nbytes = self._query_fixed_memory_window(target, core, source)
                except (ValueError, NotImplementedError):
                    continue
                if buffer.base < base or buffer.nbytes > nbytes - (buffer.base - base):
                    raise RuntimeError("same-domain SRAM has inconsistent virtual addresses")
                with self._child_prov_lock:
                    self._child_alloc.allow_mapped_worker(buffer.identity, target)

    def _bind_fixed_input(self, worker_id: int, tensor, shape, dtype, strides):
        api = "device_memory().bind_input"
        if tuple(tensor.shapes) != shape or tensor.dtype != getattr(dtype, "value", dtype):
            raise ValueError("input Tensor shape/dtype differs from binding contract")
        if len(shape) != len(strides) or tuple(tensor.strides) != strides:
            raise ValueError("input Tensor strides differ from binding contract")
        if tensor.buffer.access not in (AccessMode.READ, AccessMode.READWRITE):
            raise ValueError("input Tensor is not readable")
        args = TaskArgs()
        args.add_tensor(tensor, TensorArgType.INPUT)
        with self._operation_lease(api), self._device_control_admission(api), self._fixed_memory_lock:
            with self._child_prov_lock:
                self._child_prov_check_dispatch_locked(args, worker_id, api="bind_input")
            identity = tensor.buffer.identity
            if identity in self._fixed_allocations:
                return tensor
            if not any(window.identity == identity for window in self._fixed_windows.values()):
                raise ValueError("input is not an application SRAM/GM allocation in this session")
            width = int(get_element_size(dtype))
            extent = width * (1 + sum((size - 1) * stride for size, stride in zip(shape, strides)))
            offset = int(tensor.byte_offset)
            with self._child_prov_lock:
                window = self._child_alloc.get(identity)
                if window is None:
                    raise ValueError("input allocation was revoked")
                if offset > window.nbytes or extent > window.nbytes - offset:
                    raise ValueError("input Tensor exceeds its live application allocation")
            self._check_local_window_access(identity, offset, extent)
            self._fixed_input_ranges.add((identity, offset, extent))
        return tensor

    def _alloc_fixed_local(
        self,
        worker_id: int,
        cores,
        deviceid,
        shape,
        dtype,
        *,
        owner: _RunLocalMemory | None = None,
    ) -> tuple[FixedMemoryAddress, ...]:
        self._require_fixed_memory_live()
        cores, shape = tuple(cores), tuple(shape)
        if any(isinstance(value, bool) for value in (*cores, *shape)):
            raise ValueError("Core IDs and Tensor dimensions must be integers, not bools")
        cores = tuple(operator.index(core) for core in cores)
        shape = tuple(operator.index(size) for size in shape)
        if not cores or len(set(cores)) != len(cores) or any(core < 0 for core in cores):
            raise ValueError("alloc_local requires distinct non-negative Cores")
        if not shape or len(shape) > 5 or any(size <= 0 or size >= 1 << 32 for size in shape):
            raise ValueError("alloc_local requires a nonempty positive Tensor shape")
        nbytes = int(get_element_size(dtype))
        for size in shape:
            nbytes *= size
        if not nbytes or nbytes >= 1 << 63:
            raise ValueError("invalid local allocation extent")
        reserved = (nbytes + 127) // 128 * 128
        api = "device_memory().alloc_local"
        with self._operation_lease(api), self._device_control_admission(api), self._fixed_memory_lock:
            plans = []
            for core in cores:
                window = self._get_fixed_memory_address(worker_id, "local", core, deviceid)
                cursor = 0
                for begin, end in self._fixed_intervals(window, owner=owner):
                    if cursor + reserved <= begin:
                        break
                    cursor = (max(cursor, end) + 127) // 128 * 128
                if cursor > window.nbytes or reserved > window.nbytes - cursor:
                    raise MemoryError(f"Core {core}: WSE application SRAM capacity exhausted, need {reserved} bytes")
                plans.append(_FixedPlacement(core, window, cursor, nbytes, reserved))
            if owner is None:
                return self._commit_fixed_allocations(plans, worker_id, deviceid)
            with self._child_prov_worker_lock(worker_id):
                self._check_live_window_ranges(plans)
                return self._commit_fixed_allocations(plans, worker_id, deviceid, owner=owner)

    def _check_live_window_ranges(self, plans: list[_FixedPlacement]) -> None:
        """A live slice of a root window protects its byte span, including stride gaps."""
        with self._registry_lock:
            for plan in plans:
                identity = plan.window.identity
                for run_id, touched in self._chip_run_touched_identities.items():
                    if identity not in touched:
                        continue
                    spans = self._chip_window_ranges.get(run_id, {}).get(identity)
                    if not spans or any(
                        plan.offset < end and begin < plan.offset + plan.reserved for begin, end in spans
                    ):
                        raise RuntimeError(f"Core {plan.core}: local allocation overlaps an in-flight L2 run")

    def _fixed_intervals(self, window: FixedMemoryAddress, *, owner: _RunLocalMemory | None = None):
        """Return occupied [begin, end) pairs while holding _fixed_memory_lock."""
        intervals = []
        for identity in tuple(self._fixed_by_window.get(window.identity, ())):
            allocation = self._fixed_allocations.get(identity)
            if allocation is None:
                # An interrupted release can leave a revoked identity in the index.
                self._fixed_by_window[window.identity].discard(identity)
                continue
            _, _, offset, size = allocation
            intervals.append((offset, offset + size))
        intervals.extend(
            (offset, offset + size) for origin, offset, size in self._fixed_input_ranges if origin == window.identity
        )
        if owner is not None:
            intervals.extend(owner.external_ranges.get(window.identity, ()))
        intervals.sort()
        return intervals

    def _require_fixed_memory_live(self) -> None:
        if self._source_context_failed:
            raise RuntimeError("WSE completion is unconfirmed, close the Worker")

    def _check_local_window_access(self, identity: CanonicalIdentity, offset: int, size: int) -> None:
        """Prevent a raw window alias from bypassing a run-owned reservation."""
        self._require_fixed_memory_live()
        for plan in self._run_local_allocations.values():
            if plan.window.identity != identity:
                continue
            if offset < plan.offset + plan.reserved and plan.offset < offset + size:
                raise ValueError(f"Core {plan.core}: root window overlaps a run-local allocation")

    def _check_run_locals_locked(self, touched: set[CanonicalIdentity]) -> None:
        """Keep a run-local allocation exclusive until the L2 completion fence."""
        protected = touched.intersection(self._run_local_allocations)
        if protected and any(not protected.isdisjoint(live) for live in self._chip_run_touched_identities.values()):
            raise RuntimeError("run-local allocation is still referenced by an in-flight L2 run")

    def _commit_fixed_allocations(
        self,
        plans: list[_FixedPlacement],
        worker_id: int,
        deviceid: int | None,
        *,
        owner: _RunLocalMemory | None = None,
    ) -> tuple[FixedMemoryAddress, ...]:
        """Publish a whole checked placement batch under _fixed_memory_lock."""
        created = []
        try:
            for plan in plans:
                identity = self._burn_buffer_identity()
                with self._child_prov_lock:
                    origin = self._child_alloc.get(plan.window.identity)
                    if origin is None:
                        raise ValueError("application window was revoked")
                    owner_id = origin.owner_worker_id
                buffer = wrap_vmm_window(
                    plan.window.base + plan.offset,
                    plan.nbytes,
                    bytes(identity.owner_instance_id),
                    int(identity.buffer_id),
                    f"L{self.level}",
                    generation=int(identity.generation),
                    owner_worker_id=owner_id,
                )
                created.append(buffer)
                with self._child_prov_lock:
                    self._record_device_alloc(buffer)
                self._grant_fixed_mapping(buffer, worker_id, plan.core, -1 if deviceid is None else deviceid)
            # A run on another Core can fail during mapping. Publish under the same
            # registry lock as the failure transition, in L2 submission lock order.
            with self._child_prov_lock, self._registry_lock:
                self._require_fixed_memory_live()
                for index, plan in enumerate(plans):
                    buffer = created[index]
                    self._fixed_allocations[buffer.identity] = (
                        buffer,
                        plan.window.identity,
                        plan.offset,
                        plan.reserved,
                    )
                    self._fixed_by_window.setdefault(plan.window.identity, set()).add(buffer.identity)
                    if owner is not None:
                        self._run_local_allocations[buffer.identity] = plan
            addresses = tuple(FixedMemoryAddress(buffer) for buffer in created)
            if owner is not None:
                owner.blocks.extend(addresses)
            return addresses
        except BaseException:
            with self._child_prov_lock:
                for buffer in created:
                    self._drop_fixed_allocation_locked(buffer)
            raise

    def _free_fixed_local(self, worker_id: int, addresses) -> None:
        self._require_fixed_memory_live()
        addresses = tuple(addresses)
        api = "device_memory().free_local"
        for address in addresses:
            if isinstance(address, FixedMemoryAddress):
                self._refuse_free_while_in_flight(address._window)
        with (
            self._operation_lease(api),
            self._device_control_admission(api),
            self._fixed_memory_lock,
            contextlib.ExitStack() as locks,
        ):
            self._check_device_memory_rank(worker_id)
            # A peer view may free allocations owned by several native queues.
            # Serialize revocation with copy_to/from on the actual owners.
            owners = {
                self._device_worker_for(address.identity, api=api)
                for address in addresses
                if isinstance(address, FixedMemoryAddress)
            }
            for owner in sorted(owners):
                locks.enter_context(self._child_prov_worker_lock(owner))
            records = []
            for address in addresses:
                if not isinstance(address, FixedMemoryAddress) or address._offset:
                    raise ValueError("free_local requires complete local allocations")
                if address.identity in self._run_local_allocations:
                    raise ValueError("a run-local allocation is released by its owning run")
                record = self._fixed_allocations.get(address.identity)
                if record is None or record[0] is not address._window:
                    raise ValueError("local allocation is stale or belongs to another Worker")
                args = TaskArgs()
                args.add_tensor(address.tensor(shapes=(1,), dtype=DataType.UINT8), TensorArgType.INPUT)
                with self._child_prov_lock:
                    self._child_prov_check_dispatch_locked(args, worker_id, api="free_local")
                self._refuse_l2_free_while_in_flight(address.identity)
                self._refuse_l2_free_while_in_flight(record[1])
                records.append(record)
            if len({record[0].identity for record in records}) != len(records):
                raise ValueError("duplicate local allocation release")
            with self._child_prov_lock, self._registry_lock:
                self._require_fixed_memory_live()
                self._revoke_fixed_locked(addresses)

    def _drop_fixed_allocation_locked(self, buffer: Buffer) -> None:
        """Revoke under the fixed-memory and provenance locks, including partial publications."""
        identity = buffer.identity
        self._drop_device_alloc(identity)
        buffer.closed = True
        self._run_local_allocations.pop(identity, None)
        allocation = self._fixed_allocations.pop(identity, None)
        if allocation is None:
            return
        origin = allocation[1]
        identities = self._fixed_by_window.get(origin)
        if identities is not None:
            identities.discard(identity)
            if not identities:
                del self._fixed_by_window[origin]

    def _revoke_fixed_locked(self, addresses) -> None:
        for address in addresses:
            self._drop_fixed_allocation_locked(address._window)

    def _release_run_locals(self, local: _RunLocalMemory, *, success: bool = False) -> None:
        # The completion hook runs before storage is reusable, including when
        # close() drains a run after a user wait timed out.
        try:
            if success and local.on_success is not None:
                local.on_success()
        finally:
            with self._fixed_memory_lock, self._child_prov_worker_lock(0), self._child_prov_lock, self._registry_lock:
                if not self._source_context_failed:
                    self._revoke_fixed_locked(local.blocks)

    def _malloc_device_buffer(
        self, worker_id: int, nbytes: int, *, exportable: bool, require_fabric: bool = False
    ) -> Buffer:
        if isinstance(nbytes, bool):
            raise TypeError("nbytes must be an integer byte count")
        nbytes = operator.index(nbytes)
        if nbytes < 0:
            raise ValueError("nbytes must be nonnegative")
        if nbytes > _MAX_DEVICE_BYTES:
            raise OverflowError("nbytes exceeds the device allocation byte-count range")
        api = "device_memory().malloc"
        with self._operation_lease(api), self._device_control_admission(api):
            self._check_device_memory_rank(worker_id)
            if self._has_fixed_memory_windows(worker_id):
                raise NotImplementedError("chip uses fixed memory windows; use the selected memory's get_base_addr()")
            identity = self._burn_buffer_identity()
            with self._child_prov_worker_lock(worker_id):
                if self._is_remote_chip(worker_id):
                    return self._allocate_mpi_device_buffer(worker_id, nbytes, identity, exportable=exportable)
                if exportable:
                    ptr = self._allocate_exportable(identity, nbytes, worker_id, require_fabric)
                elif self.level == 2:
                    assert self._chip_worker is not None
                    ptr = int(self._chip_worker.malloc(nbytes))
                else:
                    assert self._worker is not None
                    ptr = int(self._worker.malloc(worker_id, nbytes))
                handle = wrap_device_malloc(
                    ptr,
                    nbytes,
                    bytes(identity.owner_instance_id),
                    int(identity.buffer_id),
                    f"L{self.level}",
                    generation=int(identity.generation),
                    owner_worker_id=self._next_level_id(worker_id),
                )
                with self._child_prov_lock:
                    self._record_device_alloc(handle)
        return handle

    def _free_unpublished_mpi_allocation(self, worker_id: int, reference: tuple[int, int]) -> None:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        self._mpi_device_control(worker_id, ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", worker_id, *reference))
        self._unpublished_mpi_allocations[worker_id].remove(reference)

    def _allocate_mpi_device_buffer(
        self, worker_id: int, nbytes: int, identity: CanonicalIdentity, *, exportable: bool
    ) -> Buffer:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        expected_device = None
        same_host = True
        if exportable:
            session = self._mpi_direct_session
            assert session is not None
            spec = next(spec for spec in self._mpi_direct_worker_specs if spec.worker_id == worker_id)
            topology = session.topology
            same_host = topology.deployment_host(session.parent_rank) == topology.deployment_host(spec.rank)
            if spec.platform not in ("a2a3", "a5"):
                raise NotImplementedError("exportable Direct MPI buffers require an onboard chip")
            if nbytes == 0:
                raise ValueError("exportable Direct MPI buffers must be nonempty")
            expected_device = spec.device_ids[0]
            command = ControlName.ALLOC_SHARED_L2_DEVICE_BUFFER
        else:
            command = ControlName.ALLOC_L2_DEVICE_BUFFER

        # The caller holds the owner's device lock.
        last_id = self._last_mpi_allocation_id.get(worker_id, 0)
        if last_id is None:
            raise RuntimeError(
                f"Direct MPI allocation is unconfirmed on worker {self._next_level_id(worker_id)}; close the Worker"
            )

        # Retry an unconfirmed free
        # before allocating again while the command route is healthy. A FREE
        # reply timeout fails the MPI transport and leaves cleanup to teardown.
        unpublished = self._unpublished_mpi_allocations.setdefault(worker_id, set())
        for reference in tuple(unpublished):
            self._free_unpublished_mpi_allocation(worker_id, reference)
        reply = self._mpi_device_control(worker_id, command, struct.pack("<Q", nbytes))
        reply_bytes = _buffer_export._MPI_ALLOCATION_SIZE if exportable else struct.calcsize("<QQ")
        if len(reply) != reply_bytes:
            self._last_mpi_allocation_id[worker_id] = None
            raise RuntimeError("invalid Direct MPI device allocation reply size; allocation is unconfirmed")
        reference = struct.unpack_from("<QQ", reply)
        buffer_id, generation = reference
        if buffer_id <= last_id or not generation:
            self._last_mpi_allocation_id[worker_id] = None
            raise RuntimeError("invalid Direct MPI device allocation reference; allocation is unconfirmed")

        # A validated new reference can be rolled back if its VMM metadata is unusable.
        self._last_mpi_allocation_id[worker_id] = buffer_id
        unpublished.add(reference)
        try:
            allocation = None
            if exportable:
                try:
                    allocation = _buffer_export._unpack_share(reply[_buffer_export._MPI_REFERENCE.size :], nbytes)
                except ValueError as error:
                    raise RuntimeError("invalid Direct MPI shared allocation metadata") from error
                if allocation.device_id != expected_device:
                    raise RuntimeError("Direct MPI shared allocation does not match the selected device")
                if allocation.superpod_id == -1 and not same_host:
                    raise ValueError("Direct MPI IPC allocations require the owner L2 on the same host")
            handle = Buffer(
                identity=identity,
                address_space=AddressSpace.DEVICE,
                access=AccessMode.READWRITE,
                backend_kind=BackendKind.REMOTE_SIDECAR,
                nbytes=nbytes,
                owner_worker_id=self._next_level_id(worker_id),
                _remote_ref=reference,
            )
        except BaseException as error:
            try:
                self._free_unpublished_mpi_allocation(worker_id, reference)
            except Exception as rollback_error:
                raise error from rollback_error
            raise
        with self._child_prov_lock:
            self._record_device_alloc(handle)
            self._mpi_device_allocations.add(identity)
            if allocation is not None:
                self._vmm_buffers[identity] = allocation
        unpublished.remove(reference)
        return handle

    def _mpi_vmm_lease(self, worker_id: int, buffer: Buffer, token: int, *, retain: bool) -> None:
        """Send a lease command while the caller holds admission and the device lock."""
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        assert buffer._remote_ref is not None
        payload = _buffer_export._MPI_LEASE_REQUEST.pack(*buffer._remote_ref, token, int(retain))
        reply = self._mpi_device_control(worker_id, ControlName.LEASE_L2_DEVICE_BUFFER, payload)
        if reply:
            raise RuntimeError("Direct MPI VMM lease reply must be empty")

    def _vmm_request(
        self,
        worker_id: int,
        operation: _buffer_export._ControlOp,
        base: int,
        size: int = 0,
        token: int = 0,
        *,
        retiring: bool = False,
    ) -> bytes:
        """Send a VMM command while the caller holds admission and the device lock."""
        if self._config.get("platform") == "a6":
            raise NotImplementedError("A6 does not support VMM buffer sharing")
        payload = _buffer_export._CONTROL_FRAME.pack(operation, base, size, token)
        if self.level == 2:
            assert self._chip_worker is not None
            reply = _buffer_export._handle_command(self._chip_worker, payload)
        else:
            assert self._worker is not None
            reply = self._worker.control_payload(
                WorkerType.NEXT_LEVEL,
                worker_id,
                _CTRL_BUFFER_EXPORT,
                payload,
                self._py_control_timeout_s,
                retiring=retiring,
            )
        if len(reply) != _buffer_export._CONTROL_FRAME.size:
            raise RuntimeError("invalid VMM mailbox reply size")
        return reply

    def _allocate_exportable(
        self, identity: CanonicalIdentity, nbytes: int, worker_id: int, require_fabric: bool
    ) -> int:
        op = _buffer_export._ControlOp.ALLOCATE_FABRIC if require_fabric else _buffer_export._ControlOp.ALLOCATE
        reply = self._vmm_request(worker_id, op, nbytes)
        (base,) = _buffer_export._BASE.unpack_from(reply)
        share = _buffer_export._unpack_share(reply[_buffer_export._BASE.size :], nbytes)
        allocation = replace(share, base=base)
        self._vmm_buffers[identity] = allocation
        return allocation.base

    def export_buffer(self, buffer: Buffer | FixedMemoryAddress) -> BufferExport:
        """Retain one consumer lease over a live, exportable allocation.

        The handle allows access without PID validation. Send it only to trusted consumers.
        The controller holds this Worker alive and arranges computation/consumer ordering.
        A missing control confirmation retains the pending lease and prevents free/close.

        Args:
            buffer: A complete live Buffer allocated by this Worker with exportable=True.

        Returns:
            IPC or Fabric V2 metadata; the consumer maps its own device VA from the shareable handle.
        """
        if isinstance(buffer, FixedMemoryAddress):
            raise ValueError("fixed memory windows cannot be exported")
        return self._export_buffer(buffer)

    def _export_buffer(self, buffer: Buffer, publish: Callable[[BufferExport], None] | None = None) -> BufferExport:
        api = "export_buffer"
        worker_id = self._device_worker_for(buffer.identity, api=api)
        with self._operation_lease(api), self._device_control_admission(api), self._child_prov_worker_lock(worker_id):
            with self._child_prov_lock:
                registered = self._require_freeable(buffer, api="export_buffer")
                if _encode_buffer_descriptor_wire(buffer.to_descriptor()) != _encode_buffer_descriptor_wire(
                    registered.to_descriptor()
                ):
                    raise ValueError(f"export_buffer: descriptor differs from live allocation {buffer.identity}")
            if buffer.identity not in self._vmm_buffers:
                raise ValueError(f"export_buffer: buffer {buffer.identity} was not allocated with exportable=True")
            allocation = self._vmm_buffers[buffer.identity]
            with self._hierarchical_start_cv:
                if self._lifecycle is not _Lifecycle.READY:
                    raise RuntimeError(f"export_buffer requires a ready Worker, got {self._lifecycle.name}")
                self._export_sequence += 1
                exported = BufferExport(
                    _encode_buffer_descriptor_wire(registered.to_descriptor()),
                    self._export_sequence,
                    allocation.device_id,
                    allocation.shareable_handle,
                    allocation.mapping_bytes,
                    allocation.superpod_id,
                    allocation.fabric_handle,
                )
                # A lost retain reply does not prove that the consumer lease was never established.
                lease = _buffer_export._ExportLease(exported)
                if publish is not None:
                    # Publish the exact identity before an interrupted retain can leave a live lease.
                    publish(exported)
                self._buffer_exports[exported.token] = lease
            try:
                if registered.identity in self._mpi_device_allocations:
                    self._mpi_vmm_lease(worker_id, registered, exported.token, retain=True)
                else:
                    self._vmm_request(
                        worker_id, _buffer_export._ControlOp.RETAIN, registered.base, registered.nbytes, exported.token
                    )
            except Exception as error:
                raise _buffer_export.BufferExportError(exported) from error
            lease.retain_confirmed = True
            return exported

    def release_export(self, exported: BufferExport) -> None:
        """Confirm consumer retirement and release its source lease.

        Call only after external accesses finish, registrations are removed and consumer
        unmapping succeeds. If the control reply is lost, the lease remains outstanding.
        Direct MPI retires the exact token even if the RETAIN reply was lost.
        A timed-out mailbox retains its original payload until the matching reply arrives.
        Retirement reconciles that reply without replay; computation stays poisoned and the
        Worker must be closed before replacing it. A still-unresolved command keeps refusing.
        After an ordered cleanup or delegated region failure, retire the export
        outside the orchestration callback, once outstanding runs have settled.
        """
        descriptor = _decode_buffer_descriptor_wire(exported.descriptor)
        api = "release_export"
        worker_id = self._device_worker_for(descriptor.identity, api=api)
        with (
            self._operation_lease(api, retiring_export=True),
            self._device_control_admission(api, retiring_export=True),
            self._child_prov_worker_lock(worker_id),
        ):
            lease = self._buffer_exports.get(exported.token)
            if lease is None or lease.exported != exported:
                raise ValueError(f"release_export: token {exported.token} does not name a matching live export")
            if descriptor.identity in self._mpi_device_allocations:
                with self._child_prov_lock:
                    registered = self._child_alloc.get(descriptor.identity)
                    if registered is None:
                        raise RuntimeError("release_export: allocation vanished while the lease was open")
                self._mpi_vmm_lease(worker_id, registered, exported.token, retain=False)
            else:
                if not lease.retain_confirmed:
                    allocation = self._vmm_buffers[descriptor.identity]
                    self._vmm_request(
                        worker_id,
                        _buffer_export._ControlOp.RETAIN,
                        allocation.base,
                        descriptor.nbytes,
                        exported.token,
                        retiring=True,
                    )
                    lease.retain_confirmed = True
                self._vmm_request(worker_id, _buffer_export._ControlOp.RELEASE, 0, token=exported.token, retiring=True)
            with self._hierarchical_start_cv:
                if self._retired_forwarded_exports is not None:
                    self._retired_forwarded_exports[exported.token] = exported.descriptor
                del self._buffer_exports[exported.token]

    def retire_remote_device_export(self, worker_id: int | WorkerTopology, exported: BufferExport) -> None:
        """Retire a matching export on a Direct MPI L3 without submitting a run.

        Call outside a run after completing external accesses, deregistering and
        unmapping. The L3 still owns the allocation and may hold it for compute cleanup.
        Retry the same worker and export after a pending reply. Always finish this
        handshake after normal L3 release too, even if its allocation was freed.
        Once this call returns, the acknowledged history is discarded: a later
        retirement attempt cannot use the old token as proof of a live export.
        A pending forwarded reply keeps this controller open until the matching retry
        confirms retirement. A callback that abandons recovery still fails the MPI job.
        """
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        worker_id = self._next_level_slot(worker_id)
        if self.level != 4 or not any(spec.worker_id == worker_id for spec in self._mpi_direct_worker_specs):
            raise ValueError("retire_remote_device_export requires a Direct MPI L3 child")
        if _callback_frame_for(self) is not None:
            raise RuntimeError("retire_remote_device_export must run outside the orchestration callback")
        with (
            self._operation_lease("retire_remote_device_export", retiring_export=True),
            self._control_reservation("retire_remote_device_export", retiring_export=True),
        ):
            self._require_remote_worker_started(worker_id)
            assert self._worker is not None
            # A local encoding error must not leave a retirement awaiting a remote reply.
            retire = _buffer_export._REMOTE_EXPORT_RETIRE.pack(exported.token, 0) + exported.descriptor
            ack = _buffer_export._REMOTE_EXPORT_RETIRE.pack(exported.token, 1) + exported.descriptor
            key, ticket, previous, acknowledging = (worker_id, exported.token), object(), None, False
            try:
                with self._hierarchical_start_cv:
                    if self._lifecycle is not _Lifecycle.READY:
                        raise RuntimeError("forwarded export retirement requires a READY worker")
                    if key in self._forwarded_retirement_active:
                        raise _DeviceLeaseControlNotSent("matching forwarded retirement is already in flight")
                    previous = self._forwarded_retirements.get(key)
                    if previous is not None and previous[0] != exported:
                        raise ValueError("pending forwarded retirement requires the same token and descriptor")
                    acknowledging = previous is not None and previous[1]
                    self._forwarded_retirements[key] = (exported, acknowledging)
                    self._forwarded_retirement_active[key] = ticket
                if not acknowledging:
                    self._worker.remote_domain_control(worker_id, int(ControlName.RETIRE_L3_DEVICE_EXPORT), retire)
                    with self._hierarchical_start_cv:
                        self._forwarded_retirements[key] = (exported, True)
                    acknowledging = True
                self._worker.remote_domain_control(worker_id, int(ControlName.RETIRE_L3_DEVICE_EXPORT), ack)
            except _DeviceLeaseReplyPending:
                raise
            except _DeviceLeaseControlNotSent:
                with self._hierarchical_start_cv:
                    if previous is None and not acknowledging and self._forwarded_retirement_active.get(key) is ticket:
                        self._forwarded_retirements.pop(key, None)
                raise
            except _DeviceLeaseRejected:
                with self._hierarchical_start_cv:
                    if not acknowledging:
                        self._forwarded_retirements.pop(key, None)
                raise
            else:
                with self._hierarchical_start_cv:
                    self._forwarded_retirements.pop(key, None)
            finally:
                with self._hierarchical_start_cv:
                    if self._forwarded_retirement_active.get(key) is ticket:
                        self._forwarded_retirement_active.pop(key, None)

    def _retire_forwarded_device_export(self, token: int, descriptor: bytes, *, acknowledge: bool = False) -> None:
        with self._hierarchical_start_cv:
            if self._retired_forwarded_exports is None:
                raise ValueError("forwarded device export retirement requires a Direct MPI L3 endpoint")
            history = self._retired_forwarded_exports
            lease = self._buffer_exports.get(token)
            if acknowledge:
                if lease is not None or (token in history and history[token] != descriptor):
                    raise ValueError("acknowledgement requires the exact retired export and no active lease")
                history.pop(token, None)
                return
            retired = history.get(token) == descriptor
            if retired and lease is None:
                return
            if lease is None or lease.exported.descriptor != descriptor:
                raise ValueError("forwarded export retirement requires a matching live token and descriptor")
        try:
            if retired:
                with self._hierarchical_start_cv:
                    del self._buffer_exports[token]
            else:
                self.release_export(lease.exported)
        except BaseException as error:
            raise _DeviceLeaseReplyPending("matching forwarded export retirement requires retry") from error

    def check_exports_retired(self, buffer: Buffer | None = None) -> None:
        """Reject release while any export, or an export of the selected buffer, remains live."""
        descriptor = None if buffer is None else _encode_buffer_descriptor_wire(buffer.to_descriptor())
        with self._hierarchical_start_cv:
            if any(
                descriptor is None or item.exported.descriptor == descriptor for item in self._buffer_exports.values()
            ):
                raise RuntimeError("external buffer exports must retire before free/close")

    def _refuse_free_while_in_flight(self, handle: Buffer) -> None:
        """Raise when an in-flight run still names ``handle``'s allocation.

        The same three scans :meth:`release_buffer` runs, over the same sets, because the question
        is the same one: a dispatched task may still be reading or writing these bytes. Only the API
        differs — ``release_buffer`` closes an owner host backing, this releases a device
        allocation — and a device allocation is the one an early-enqueued successor can still be
        holding long after its predecessor finished.

        ``_submit_mu`` is what makes the scan never land mid-callback with a half-populated touched
        set, and it is **not** taken when this thread is already inside one of this Worker's graph
        callbacks: that lock is held for the whole callback and is not reentrant, so taking it here
        is a self-deadlock — and an ``orch.free`` inside a callback is exactly that caller. The
        property the lock provides already holds there, because graph callbacks are serialized
        against each other by that same lock, so no other callback can be running to observe a
        partial set. A free from any other thread takes it as before.

        The run *being built* is deliberately still scanned. Its own touched set is what it has
        declared so far, so freeing a buffer it has already dispatched is refused, while the
        allocate-then-free pattern inside one callback is untouched — that buffer reached no task.

        An abandoned run keeps refusing for the Worker's remaining life, as there it is exactly
        ``_cleanup_published`` that stops describing whether the device is done. That strands
        nothing: ``close()`` reaps the children that own the memory.

        The exemption is scoped to *this* Worker's frame, so a callback of Worker A freeing a
        buffer of Worker B does take B's lock — correctly, since the running frame is A's. Two
        Workers whose callbacks each free the other's buffer therefore deadlock; a caller that must
        cross Workers inside a callback frees after it returns.
        """
        identity = handle.identity
        inside_own_callback = _callback_frame_for(self) is not None

        def scan_hierarchical() -> None:
            with self._hierarchical_start_cv:
                for run_handle in self._accepted_run_handles:
                    if not run_handle._cleanup_published and identity in run_handle._resources.touched_identities:
                        raise RuntimeError(f"free: {identity} is still referenced by an in-flight run")
                for run_handle in self._abandoned_run_handles:
                    if identity in run_handle._resources.touched_identities:
                        raise RuntimeError(
                            f"free: {identity} is still referenced by an abandoned run whose native "
                            f"teardown has not completed"
                        )

        if inside_own_callback:
            scan_hierarchical()
        else:
            with self._submit_mu.exclusive():
                scan_hierarchical()
        self._refuse_l2_free_while_in_flight(identity)

    def _refuse_l2_free_while_in_flight(self, identity: CanonicalIdentity) -> None:
        with self._registry_lock:
            for touched in self._chip_run_touched_identities.values():
                if identity in touched:
                    raise RuntimeError(f"free: {identity} is still referenced by an in-flight L2 run")

    def _device_free_cleanup(self, identity: CanonicalIdentity) -> Buffer | None:
        """Return private release authority for an allocation whose public handle was revoked."""
        allocation = self._vmm_buffers.get(identity)
        return allocation.cleanup if allocation is not None else self._pending_device_frees.get(identity)

    def _revoke_for_device_free_locked(self, handle: Buffer, *, direct_mpi: bool, api: str) -> Buffer:
        """Revoke public access and select the owner's cleanup descriptor under the provenance lock."""
        identity = handle.identity
        cleanup = self._device_free_cleanup(identity)
        if cleanup is not None:
            if handle.to_descriptor() != cleanup.to_descriptor():
                raise ValueError("free: descriptor differs from retired allocation")
            return cleanup
        registered = self._require_freeable(handle, api=api)
        self.check_exports_retired(registered)
        allocation = self._vmm_buffers.get(identity)
        if allocation is not None:
            self._vmm_buffers[identity] = replace(allocation, cleanup=registered)
        if direct_mpi:
            # The child accepts replays of this (buffer_id, generation) until teardown.
            self._pending_device_frees[identity] = registered
        self._drop_device_alloc(identity)
        return registered

    def _free_device_buffer(self, handle: Buffer | FixedMemoryAddress, worker_id: int | None = None) -> None:
        """Release through the registered owner, retaining safely retryable cleanup."""
        if isinstance(handle, FixedMemoryAddress):
            raise NotImplementedError("fixed memory windows belong to the Worker and cannot be freed")
        if handle._source_registration is not None:
            raise ValueError("free: borrowed storage is released by its allocator")
        self._refuse_free_while_in_flight(handle)
        if worker_id is None and self.level != 2 and not self._chip_shms:
            self._check_chip_worker_id(0)
        api = "device_memory().free"
        with self._operation_lease(api):
            # Lock selection comes from the private registration snapshot. A caller may mutate the
            # public handle, but cannot redirect a free to another chip.
            with self._child_prov_lock:
                cleanup = self._device_free_cleanup(handle.identity)
            wid = cleanup._owner_slot if cleanup is not None else self._device_worker_for(handle.identity, api=api)
            if worker_id is not None and wid != worker_id:
                raise ValueError(
                    f"free: buffer belongs to worker_id {self._next_level_id(wid)}, "
                    f"selected worker_id {self._next_level_id(worker_id)}"
                )
            if self.level != 2:
                self._check_chip_worker_id(wid)
            with self._device_control_admission(api), self._child_prov_worker_lock(wid):
                # L2 submission publishes its accepted identities under this same chip lock.
                # The earlier fast refusal may precede that publication.
                if self.level == 2:
                    self._refuse_l2_free_while_in_flight(handle.identity)
                # Safety-first commit barrier: revoke provenance BEFORE the native free so an async unwind
                # after a successful free can never leave a freed address live. The revoke commits under
                # ``_child_prov_lock``; the native call runs under this worker's lock only, so a free on
                # one chip no longer blocks provenance or device ops on another.
                with self._child_prov_lock:
                    direct_mpi = handle.identity in self._mpi_device_allocations
                    registered = self._revoke_for_device_free_locked(handle, direct_mpi=direct_mpi, api=api)
                    if self.level == 2:
                        self._pending_device_frees.pop(handle.identity, None)
                    ptr = int(registered.base)
                if direct_mpi:
                    from .remote_l3_protocol import ControlName  # noqa: PLC0415

                    assert registered._remote_ref is not None
                    self._mpi_device_control(
                        wid, ControlName.FREE_REMOTE_BUFFER, struct.pack("<iQQ", wid, *registered._remote_ref)
                    )
                elif self.level == 2:
                    assert self._chip_worker is not None
                    try:
                        self._chip_worker.free(ptr)
                    except (_DeviceBufferInUse, ExecutionContextRefused):
                        # These pre-release refusals prove the address is still owned. After any
                        # other error only allocator teardown may retire a possibly reused VA.
                        with self._child_prov_lock:
                            self._pending_device_frees[handle.identity] = registered
                        raise
                else:
                    assert self._worker is not None
                    self._worker.free(wid, ptr)
                with self._child_prov_lock:
                    self._pending_device_frees.pop(handle.identity, None)
                    self._mpi_device_allocations.discard(handle.identity)
                    self._vmm_buffers.pop(handle.identity, None)

    def committed_device_memory(self, worker_id: int | WorkerTopology = 0) -> int:
        """Total device HBM (bytes) committed by chip worker *worker_id*'s
        ``MemoryAllocator`` (tensors + pooled arenas + runtime buffers; excludes
        HCCL/VMM comm windows). Useful for downstream
        runtimes to subtract simpler's own HBM from their cache budget.

        Level 2 returns the in-process chip worker's committed bytes directly;
        level 3 forwards an ordered query to chip child *worker_id*
        (sum across worker_ids for a multi-chip total).
        WSE charges a shared GM window to its lowest participating device ID.
        """
        with self._operation_lease("committed_device_memory"):
            if self.level == 2:
                assert self._chip_worker is not None
                return int(self._chip_worker.committed_device_memory)
            if not self._chip_shms and not (self.level == 3 and self._mpi_direct_worker_ids):
                raise NotImplementedError("committed_device_memory requires at least one chip worker")
            self._check_chip_worker_id(self._next_level_slot(worker_id))
            assert self._orch is not None
            return int(self._orch.committed_device_memory(worker_id))

    def device_memory_info(self, worker_id: int | WorkerTopology = 0) -> DeviceMemoryInfo:
        """Return the target device's ACL_HBM_MEM free/total byte snapshot.

        Level 2 queries the in-process chip worker. Level 3 routes by logical
        *worker_id* to the matching chip child. Simulator backends do
        not synthesize device-wide memory and raise ``NotImplementedError``.
        """
        requested = worker_id
        worker_id = self._next_level_slot(requested)
        with self._operation_lease("device_memory_info"):
            if self.level == 2:
                if str(self._config.get("platform", "")).endswith("sim"):
                    raise NotImplementedError("device_memory_info is not supported on simulator backends")
                assert self._chip_worker is not None
                with self._child_prov_worker_lock(0), self._child_prov_lock:
                    return self._chip_worker.device_memory_info()
            if self._mpi_direct_worker_ids and self.level == 3:
                if not self._is_remote_chip(worker_id):
                    raise IndexError(f"worker_id {worker_id} is not a Direct MPI chip worker")
            else:
                if not self._chip_shms:
                    raise NotImplementedError("device_memory_info requires at least one chip worker")
                self._check_chip_worker_id(worker_id)
            if str(self._config.get("platform", "")).endswith("sim"):
                raise NotImplementedError("device_memory_info is not supported on simulator backends")
            assert self._orch is not None
            return self._orch.device_memory_info(requested)

    def flush_diagnostics(self, timeout: float | None = None) -> None:
        """Publish every diagnostic run this worker's chip children have closed.

        Only meaningful with ``collect_across_runs=True``: each chip publishes
        in the background, and this is the barrier that says *the files up
        to here exist now*. Raises ``RuntimeError`` when a promised file is
        missing, when a child reports a failure, or when the wait ran out.

        Ascend Device files for one execution share a directory under the call
        prefix, ``recording_N/execution_M/``. Host files stay at the call prefix.

        Each retaining collector reports completion according to its output format:

        - the **chip swimlane** artifact carries its own verdict, so a
          published partial counts as success — the file says it is partial.
          A fatal collector fails this call even if the writer dies before
          sealing its first execution and leaves no row or file.
        - **A5 Core Swimlane** waits for the raw capture file from each retired
          execution. A rejected cursor range or a publication failure
          fails the flush. A continuous capture uses best-effort ring data.
        - **PMU** writes a CSV, which has nowhere to record that. So a PMU run
          whose records or transport cut could not be proved complete fails
          this call even though its rows were published, and a PMU failure is
          sticky for the device runner's life: once one is recorded, every
          later call raises until the worker is closed. ``pmu.csv`` existing is
          therefore not a success signal — this call's return is. A run proved
          to have produced no records writes no file and is still a success,
          which is why the file's absence does not distinguish an empty run
          from a failed one either.
        - **args dump** publishes ``args_dump/args_dump.json`` after finishing
          the optional payload. Check the manifest for the run's verdict.
          This call fails if the host or device lost a record or the manifest
          reports ``counts_unknown``. Failures persist for the lifetime of the
          device runner, even if the files are deleted.
        - **scope stats** publishes ``scope_stats/scope_stats.jsonl`` per run,
          and is stricter than the swimlane: a lost record, a device fatal or a
          count it cannot know each fail this call even though the file exists.
          A run held in quarantine fails it immediately rather than waiting, as
          no deadline can produce the collector-thread join that run needs.
        - **dep_gen** on a device-orchestrating runtime publishes one
          ``deps.json`` per run from the records the device produced. One whole
          graph or no file: an unflushed device buffer, a dropped record or a
          count it cannot reconcile withholds the file and fails this call,
          because ``deps.json`` has nowhere to say it is partial.
        - the **host-built graph** on ``host_build_graph`` publishes that same
          ``deps.json``, from structure the host builds during ``submit``. What
          authorizes it is a completed host orchestration, not a completed run,
          so the file describes what was going to execute and can exist for a
          run that never launched or that later failed on the device. A graph
          of no tasks is published rather than withheld. A capture that did not
          reach the sealing thread, or a task left open, writes no file and
          fails this call.

        Callable only with no run outstanding, and never from inside a graph
        callback: it seals whole runs, which is not something a run may do to
        itself. The admission order is callback rejection, then the operation
        lease (so a concurrent ``close()`` drains this call instead of tearing
        the tree down under it), then the control reservation (so no run is
        admitted while it runs), then each child's control lane.

        ``timeout`` bounds the waits it is passed to and is re-checked before
        each child; it does **not** bound the untimed acquisitions — the two
        leases and the C++ mailbox mutex — so the call can exceed it. Inside a
        child every retaining collector is served from that child's single
        remaining budget rather than from a fresh copy of it, so the bound does
        not multiply by the number of collectors. Each is attempted even after
        an earlier one fails, and the error names every collector that failed.
        """
        if self.level != 3:
            raise RuntimeError("Worker.flush_diagnostics: only a level-3 worker with chip children supports it")
        if threading.get_ident() in self._run_finalization_depth:
            raise RuntimeError("Worker.flush_diagnostics: cannot be called from within run finalization")
        if _callback_frame_for(self) is not None:
            raise RuntimeError(
                "Worker.flush_diagnostics: cannot be called from inside a graph callback — it seals whole runs, "
                "which is not something a run may do to itself"
            )
        deadline = None if timeout is None else _monotonic() + float(timeout)
        with self._operation_lease("flush_diagnostics"), self._control_reservation("flush_diagnostics"):
            chip_ids = self._mpi_direct_worker_ids or range(len(self._chip_shms))
            if not chip_ids:
                raise NotImplementedError("flush_diagnostics requires at least one chip worker")
            assert self._orch is not None
            errors: list[str] = []
            for worker_id in chip_ids:
                remaining = -1.0 if deadline is None else max(0.0, deadline - _monotonic())
                try:
                    self._orch.flush_diagnostics(self._next_level_id(worker_id), remaining)
                except Exception as e:  # noqa: BLE001
                    errors.append(_format_exc(f"flush_diagnostics chip {self._next_level_id(worker_id)}", e))
            if errors:
                raise RuntimeError("; ".join(errors))

    @staticmethod
    def _copy_extent(
        host_nbytes: int, device_offset: int, host_offset: int, nbytes: int | None, *, host_side: str, api: str
    ) -> tuple[int, int, int]:
        """Normalize a copy's two offsets and its length; returns ``(device_offset, host_offset, nbytes)``.

        ``nbytes`` defaults to the rest of the host backing after ``host_offset``: the length has
        always come from the host side, and an offset only moves where that side starts, so
        ``copy_to(dst, src)`` still means the whole host backing.

        The host end is bounded here because nothing downstream bounds it. The device end is not:
        ``_require_device_capability`` bounds it against the *registered* allocation, whose extent
        is not necessarily the caller's handle's.
        """
        device_offset, host_offset = int(device_offset), int(host_offset)
        if host_offset < 0:
            raise ValueError(f"Worker.{api}: {host_side}_offset must be non-negative, got {host_offset}")
        nbytes = max(0, host_nbytes - host_offset) if nbytes is None else int(nbytes)
        _require_copy_span(host_nbytes, host_offset, nbytes, side=host_side, api=api)
        return device_offset, host_offset, nbytes

    @staticmethod
    def _require_device_end(handle: Buffer, *, api: str) -> None:
        """Reject a host handle on the device end by what it is, before the identity is looked up.

        Address space is a property of the handle the caller passed, so naming it here says
        ``copy_to(host_a, host_b)`` is the wrong API rather than reporting the same mistake as an
        unregistered allocation, which is what the identity lookup alone would call it.
        """
        if handle.address_space != AddressSpace.DEVICE:
            raise ValueError(
                f"Worker.{api}: expected a DEVICE handle, got {handle.address_space.name} "
                f"({handle.backend_kind.name}); host-to-host copies do not go through this API"
            )

    @staticmethod
    def _host_side_of_copy(obj, *, writing: bool, api: str) -> tuple[Buffer | None, int, int]:
        """``(buffer_or_None, address, nbytes)`` for the host end of a control-plane copy.

        A ``Buffer`` carries a self-describing descriptor a consumer resolves for itself, so the
        handle is what travels; a raw host object has only an address, which is meaningful in this
        process alone. The decision is by TYPE, never by matching an address against a range of known
        backings — an address range says nothing reliable about who owns memory.
        """
        if not isinstance(obj, Buffer):
            addr, nbytes = host_ptr_nbytes(obj)
            return None, addr, nbytes
        if obj.address_space != AddressSpace.HOST:
            raise ValueError(f"Worker.{api}: the host side must be a HOST handle, got {obj.address_space.name}")
        needed = AccessMode.WRITE if writing else AccessMode.READ
        if obj.access not in (needed, AccessMode.READWRITE):
            raise ValueError(
                f"Worker.{api}: host backing grants {obj.access.name} but this direction needs {needed.name}"
            )
        return obj, int(obj.base), int(obj.nbytes)

    def _require_buffer_host_side(self, host: Buffer | None, api: str) -> Buffer:
        """The host ``Buffer`` a child resolves for an L3+ control-plane copy.

        A forked child reaches host memory only through a backing its ``ImportRegistry`` can
        materialize, so at L3+ the host end of a copy is a handle, never bare memory.
        """
        if host is None:
            raise TypeError(
                f"Worker.{api}: an L{self.level} host side must be a Buffer from create_buffer "
                "(write the payload into buffer.shm.buf); raw host memory is L2-only"
            )
        return host

    def _mpi_device_control(self, worker_id: int, command: int, payload: bytes) -> bytes:
        assert self._worker is not None
        return bytes(self._worker.remote_l2_memory_control(worker_id, int(command), payload))

    def _copy_mpi_device_buffer(
        self, handle: Buffer, host: Buffer, host_offset: int, device_offset: int, nbytes: int, *, to_device: bool
    ) -> None:
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        assert handle._remote_ref is not None
        worker_id = handle._owner_slot
        with self._registry_lock:
            if self._mpi_host_storage_locked(host.identity) is not host:
                raise ValueError("Direct MPI copy requires a live Host Buffer created by this Worker")
            # Pin before a staging loan can retire. Drop the registry lock before sending.
            view = host._pin_host_mapping()
        with view:
            chunk_bytes = 1024 * 1024
            for start in range(0, nbytes, chunk_bytes):
                size = min(chunk_bytes, nbytes - start)
                payload = struct.pack("<iQQQQ", worker_id, *handle._remote_ref, device_offset + start, size)
                span = slice(host_offset + start, host_offset + start + size)
                if to_device:
                    self._mpi_device_control(worker_id, ControlName.COPY_TO_REMOTE, payload + view[span])
                else:
                    result = self._mpi_device_control(worker_id, ControlName.COPY_FROM_REMOTE, payload)
                    if len(result) != size:
                        raise RuntimeError("Direct MPI device copy reply size mismatch")
                    view[span] = result

    def copy_to(
        self,
        dst: Buffer | FixedMemoryAddress,
        src,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        nbytes: int | None = None,
    ) -> None:
        """H2D: copy ``nbytes`` from ``src_offset`` in host ``src`` to ``dst_offset`` in device ``dst``.

        ``src`` is a host ``Buffer``. Mailbox reads the mapped backing directly.
        Direct MPI pins the backing and sends chunks of up to 1 MiB to the owning chip.
        At L2 the in-process chip worker also accepts a torch tensor or a writable buffer.

        ``nbytes`` defaults to the rest of the host side after ``src_offset``, so a plain
        ``copy_to(dst, src)`` still transfers the whole host backing. An offset names a range of the
        allocation ``dst`` already names; there is no way to name a sub-range with a handle built at
        an interior address, because such a handle names no allocation at all.
        """
        if isinstance(dst, FixedMemoryAddress):
            dst_offset = dst._relative_offset(dst_offset)
            dst = dst._window
        host, src_addr, host_nbytes = self._host_side_of_copy(src, writing=False, api="copy_to")
        dst_offset, src_offset, nbytes = self._copy_extent(
            host_nbytes, dst_offset, src_offset, nbytes, host_side="src", api="copy_to"
        )
        if self.level != 2 and not self._chip_shms:
            self._check_chip_worker_id(0)
        self._require_device_end(dst, api="copy_to")
        # Which per-worker lock to take, resolved from the registry rather than read off the handle:
        # holding the wrong worker's lock would serialize this device op against the wrong queue.
        wid = self._device_worker_for(dst.identity, api="copy_to")
        if self.level != 2:
            self._check_chip_worker_id(wid)
            host = self._require_buffer_host_side(host, "copy_to")
            self._check_host_copy(host, src_offset, nbytes, write=False)
        with self._operation_lease("copy_to", allow_continuation=True), self._device_control_admission("copy_to"):
            # This worker's lock spans authorization and the native call. `free` and a CommDomain
            # release both take it before revoking an allocation on this chip, so neither can retire
            # the identity in between; `_clear_child_prov` does not, and needs not -- close drains
            # every leased op before teardown reaches it.
            with self._child_prov_worker_lock(wid):
                if self._fixed_windows:
                    self._check_local_window_access(dst.identity, dst_offset, nbytes)
                    if dst.identity in self._run_local_allocations:
                        self._refuse_l2_free_while_in_flight(dst.identity)
                with self._child_prov_lock:
                    registered = self._require_device_capability_locked(
                        dst.identity, BufferCapability.COPY_TO, nbytes, offset=dst_offset, api="copy_to"
                    )
                if (
                    registered.identity in self._mpi_device_allocations
                    or registered.identity in self._mpi_native_slices_live
                ):
                    assert host is not None
                    self._copy_mpi_device_buffer(registered, host, src_offset, dst_offset, nbytes, to_device=True)
                elif self.level == 2:
                    # No fork: the chip worker runs in this process, so the host address is valid and
                    # both offsets are applied here.
                    assert self._chip_worker is not None
                    self._chip_worker.copy_to(
                        _copy_span_base(int(registered.base), dst_offset),
                        _copy_span_base(src_addr, src_offset),
                        nbytes,
                    )
                else:
                    assert self._worker is not None
                    assert host is not None
                    self._worker.copy_to(
                        wid,
                        registered.to_descriptor(),
                        host.to_descriptor(),
                        nbytes,
                        dst_offset,
                        src_offset,
                    )

    def copy_from(
        self,
        dst,
        src: Buffer | FixedMemoryAddress,
        *,
        dst_offset: int = 0,
        src_offset: int = 0,
        nbytes: int | None = None,
    ) -> None:
        """D2H: copy ``nbytes`` from ``src_offset`` in device ``src`` to ``dst_offset`` in host ``dst``.

        ``dst`` is a host ``Buffer``. Mailbox writes the mapped backing directly.
        Direct MPI pins the backing and copies replies of up to 1 MiB into it.
        At L2 the in-process chip worker also accepts a torch tensor or a writable buffer.

        ``nbytes`` defaults to the rest of the host side after ``dst_offset``, so a plain
        ``copy_from(dst, src)`` still transfers a whole host backing's worth.
        """
        if isinstance(src, FixedMemoryAddress):
            src_offset = src._relative_offset(src_offset)
            src = src._window
        host, dst_addr, host_nbytes = self._host_side_of_copy(dst, writing=True, api="copy_from")
        src_offset, dst_offset, nbytes = self._copy_extent(
            host_nbytes, src_offset, dst_offset, nbytes, host_side="dst", api="copy_from"
        )
        if self.level != 2 and not self._chip_shms:
            self._check_chip_worker_id(0)
        self._require_device_end(src, api="copy_from")
        # Which per-worker lock to take, resolved from the registry rather than read off the handle:
        # holding the wrong worker's lock would serialize this device op against the wrong queue.
        wid = self._device_worker_for(src.identity, api="copy_from")
        if self.level != 2:
            self._check_chip_worker_id(wid)
            host = self._require_buffer_host_side(host, "copy_from")
            self._check_host_copy(host, dst_offset, nbytes, write=True)
        with self._operation_lease("copy_from", allow_continuation=True), self._device_control_admission("copy_from"):
            # This worker's lock spans authorization and the native call. `free` and a CommDomain
            # release both take it before revoking an allocation on this chip, so neither can retire
            # the identity in between; `_clear_child_prov` does not, and needs not -- close drains
            # every leased op before teardown reaches it.
            with self._child_prov_worker_lock(wid):
                if self._fixed_windows:
                    self._check_local_window_access(src.identity, src_offset, nbytes)
                    if src.identity in self._run_local_allocations:
                        self._refuse_l2_free_while_in_flight(src.identity)
                with self._child_prov_lock:
                    registered = self._require_device_capability_locked(
                        src.identity, BufferCapability.COPY_FROM, nbytes, offset=src_offset, api="copy_from"
                    )
                if (
                    registered.identity in self._mpi_device_allocations
                    or registered.identity in self._mpi_native_slices_live
                ):
                    assert host is not None
                    self._copy_mpi_device_buffer(registered, host, dst_offset, src_offset, nbytes, to_device=False)
                elif self.level == 2:
                    # No fork: the chip worker runs in this process, so the host address is valid and
                    # both offsets are applied here.
                    assert self._chip_worker is not None
                    self._chip_worker.copy_from(
                        _copy_span_base(dst_addr, dst_offset),
                        _copy_span_base(int(registered.base), src_offset),
                        nbytes,
                    )
                else:
                    assert self._worker is not None
                    assert host is not None
                    self._worker.copy_from(
                        wid,
                        host.to_descriptor(),
                        registered.to_descriptor(),
                        nbytes,
                        dst_offset,
                        src_offset,
                    )

    # ------------------------------------------------------------------
    # Post-fork zero-copy host buffers
    # ------------------------------------------------------------------

    def create_buffer(self, nbytes: int) -> Buffer:
        """Allocate ordinary shared Host storage owned by this Worker."""
        if self.level < 2:
            raise TypeError("create_buffer requires a level >= 2 Worker")
        with self._operation_lease("create_buffer", allow_continuation=True):
            return self._create_buffer_locked(int(nbytes))

    def _connect_mpi_host_links(self, deadline: float) -> None:
        """Authenticate one abstract Unix socket per local MPI compute edge."""
        session = self._mpi_direct_session
        if session is None or sys.platform != "linux":
            return
        from .remote_l3_protocol import ControlName  # noqa: PLC0415

        topology = session.topology
        assert self._worker is not None
        for spec in self._mpi_direct_worker_specs:
            if topology.deployment_host(spec.rank) != topology.deployment_host(spec.parent_rank):
                continue
            if spec.level != 2 and not self._mpi_l3_stages_host(spec.worker_id):
                continue
            # The address may be discoverable in /proc/net/unix. Only the child
            # on this MPI session receives the independent one-time challenge.
            address, challenge = os.urandom(20), os.urandom(32)
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
                listener.bind(b"\0" + address)
                listener.listen(1)
                self._worker.local_host_control(spec.worker_id, int(ControlName.CONNECT_HOST_FD), address + challenge)
                listener.settimeout(self._remaining_until(deadline, "Host FD connect"))
                link, _ = listener.accept()
                try:
                    link.settimeout(self._remaining_until(deadline, "Host FD handshake"))
                    if link.recv(33) != challenge:
                        raise RuntimeError("Direct MPI Host FD peer mismatch")
                    link.setblocking(False)
                    self._mpi_host_links[spec.worker_id] = link
                except BaseException:
                    link.close()
                    raise

    def _retire_mpi_host_fd(self, identity: CanonicalIdentity) -> None:
        # Explicit release waits for each actual importer. On whole-tree
        # teardown children own their duplicates until they drain and exit.
        if not self._mpi_host_links or not self._initialized:
            return
        from .remote_l3_protocol import ControlName, host_fd_key  # noqa: PLC0415

        key = host_fd_key(identity)
        native = self._worker
        assert native is not None
        for target in tuple(self._mpi_host_links):
            native.local_host_control(target, int(ControlName.RELEASE_HOST_FD), key)

    def _new_mpi_host_buffer(
        self, nbytes: int, access: AccessMode = AccessMode.READWRITE, fd: int | None = None
    ) -> Buffer:
        # Re-export under this Worker's namespace. Sibling imports are indexed
        # by their parent's full identity, not by a process-local FD number.
        identity = self._burn_buffer_identity()
        buffer = create_host_fd_buffer(identity, nbytes, access, fd)
        if self._mpi_host_links:
            owner = weakref.ref(self)

            def retire(key):
                worker = owner()
                if worker is not None:
                    worker._retire_mpi_host_fd(key)

            buffer._release_mpi_imports = retire
        with self._registry_lock:
            self._buffers[identity] = buffer
        return buffer

    def _l2_import_registry(self) -> ImportRegistry:
        with self._registry_lock:
            if self._chip_import_registry is None:
                registry = ImportRegistry(
                    ImportContext(
                        deployment=DEVICE_AICPU,
                        device_owner_instance_id=self._owner_instance_id,
                        host_owner_instance_id=self._owner_instance_id,
                    )
                )
                owner = weakref.ref(self)
                chip = self._chip_worker
                environment = getattr(chip, "_execution_environment", None)

                def lookup(identity):
                    worker = owner()
                    return None if worker is None else worker._buffers.get(identity)

                registry.host_mappings = HostMappingRegistry(
                    chip,
                    lambda: (worker := owner()) is not None
                    and worker._chip_worker is chip
                    and getattr(chip, "_execution_environment", None) == environment
                    and not worker._source_context_failed,
                    lookup,
                )
                self._chip_import_registry = registry
            return self._chip_import_registry

    @contextlib.contextmanager
    def _host_group_control(self):
        if _callback_frame_for(self) is not None:
            raise RuntimeError("Host mapping cleanup must run outside orchestration callbacks")
        teardown = self._host_group_teardown_thread == threading.get_ident()
        if teardown:
            # Child use proofs still gate cleanup after an unrelated run failure.
            with self._submit_mu.shared():
                yield
            return
        with self._operation_lease("Host mapping", allow_continuation=True), self._control_admission("Host mapping"):
            yield

    def _l3_host_mappings(self) -> ParentHostMappings:
        if self.level != 3 or not _supports_local_host_mappings(
            self._config.get("platform"), self._config.get("runtime")
        ):
            raise RuntimeError("L3 MAP requires local onboard A3 or A5 tensormap_and_ringbuffer children")
        members = tuple(range(len(self._config.get("device_ids", ()))))
        if not members:
            raise ValueError("L3 MAP requires local chip workers")
        assert self._host_buffers is not None
        with self._host_group_mutex:
            if self._host_group_mappings is None:
                native = self._worker
                owner_instance_id = self._owner_instance_id

                def dispatch(member, payload):
                    if native is None or self._worker is not native or self._owner_instance_id != owner_instance_id:
                        raise RuntimeError("Host mapping transport is unavailable")
                    return native.control_payload(
                        WorkerType.NEXT_LEVEL, member, _CTRL_HOST_DDR, payload, self._py_control_timeout_s
                    )

                self._host_group_mappings = ParentHostMappings(
                    owner_instance_id=owner_instance_id,
                    members=members,
                    # CLOSED fences new operations; admitted callbacks retain
                    # this exact context until their operation leases drain.
                    alive=lambda: native is not None
                    and self._worker is native
                    and self._owner_instance_id == owner_instance_id,
                    admission=self._host_group_control,
                    lookup=self._buffers.get,
                    dispatch=dispatch,
                    fanout=lambda items, target: _start_and_join_threads(items, target, name_prefix="host_ddr_chip_"),
                )
        return self._host_group_mappings

    def _require_child_available(self, worker_id: int) -> None:
        if worker_id in self._unavailable_scheduler_children:
            raise RuntimeError(f"Scheduler worker {self._next_level_id(worker_id)} is unavailable for this session")
        session = self._mpi_direct_session
        if session is not None and worker_id in session.unavailable_workers:
            raise RuntimeError(f"Direct MPI worker {self._next_level_id(worker_id)} is unavailable for this session")

    def _prepare_child_resources(self, args, worker_id, local_mappings, *, device_target=True, mpi_chip=False):
        self._require_child_available(worker_id)
        if mpi_chip and self.level == 3:
            self._retain_mpi_chip_domains(worker_id)
        if args is None:
            return
        has_map = args._has_map()
        frame = _callback_frame_for(self)
        if not device_target or self.level != 3 or frame is None:
            if has_map:
                raise ValueError("MAP requires a local L3 chip submission")
            return
        if mpi_chip:
            if has_map:
                session = self._mpi_direct_session
                spec = next((s for s in self._mpi_direct_worker_specs if s.worker_id == worker_id), None)
                if session is None or spec is None or not session.topology.supports_host_map(spec):
                    raise ValueError("Direct MPI MAP requires a same-host A3 or A5 chip target with TMR")
            return
        mappings = self._l3_host_mappings() if has_map else self._host_group_mappings
        if mappings is not None:
            local_mappings.append((args, worker_id))

    @contextlib.contextmanager
    def _prepare_mpi_submission(
        self, sidecars: Iterable[_RemoteTaskArgsSidecar] = ()
    ) -> Iterator[dict[CanonicalIdentity, memoryview]]:
        """Validate the entire submission, then hand its Host pins and remote references to the Run."""
        claims = []
        for sidecar in sidecars:
            for tensor in sidecar.tensors:
                if tensor is not None and tensor.present and tensor.handle is not None:
                    self._require_remote_buffer_owner(tensor.handle)
                    claims.append(_RemoteSlotRefClaim(tensor.handle))

        pending: dict[CanonicalIdentity, memoryview] = {}
        try:
            yield pending
        except BaseException:
            for view in pending.values():
                view.release()
            raise

        # Native submission may commit before raising. From here only Run cleanup
        # may release resources, including an interrupted token acquisition.
        if pending:
            assert self._building_run_resources is not None
            self._building_run_resources.mpi_host_views.update(pending)
        if claims:
            self._adopt_remote_slot_refs(claims)
            with self._remote_import_release_mu:
                for claim in claims:
                    claim.handle._acquire_slot_ref(claim.token)

    def _bind_mpi_host_views(self, args, sidecar, worker_id, *, pending):
        link = self._mpi_host_links.get(worker_id)
        fds = [-1] * args.tensor_count() if link is not None else []
        bound = self._bind_mpi_host_buffers(args, fds, pending=pending)
        if link is not None:
            sidecar = replace(sidecar, host_socket=link.fileno(), host_fds=tuple(fds))
        return bound, sidecar

    def _lend_mpi_host_buffer(self, backing: Buffer) -> Buffer:
        loan = replace(backing, identity=self._burn_buffer_identity())
        with self._registry_lock:
            self._mpi_host_loans[loan.identity] = (loan, backing)
        return loan

    def _retire_mpi_host_loan(self, loan: Buffer) -> Buffer | None:
        # A Run pins its storage through native completion, including cancellation.
        # Serialize the last pin check with binding a subsequent submission.
        with self._registry_lock:
            entry = self._mpi_host_loans.get(loan.identity)
            if entry is None:
                return None
            current, backing = entry
            if current is not loan or backing.closed or not isinstance(backing.shm, HostMemfd):
                raise RuntimeError("invalid Host staging loan")
            seal_host_mappings((backing.shm,), seal=False)
            del self._mpi_host_loans[loan.identity]
            loan.closed = True
            loan.shm = None
            loan.base = 0
            return backing

    def _mpi_host_storage_locked(self, identity: CanonicalIdentity) -> Buffer | None:
        entry = self._mpi_host_loans.get(identity)
        return entry[0] if entry else self._buffers.get(identity)

    def _host_storage_identity(self, descriptor: BufferDescriptor) -> CanonicalIdentity:
        # Peer imports have separate grants but can alias the same owner bytes.
        window = self._mpi_host_windows.get(descriptor.identity)
        return window.origin[0] if window is not None else descriptor.identity

    @staticmethod
    def _matches_host_descriptor(handle: Buffer, descriptor: BufferDescriptor) -> bool:
        return not handle.closed and handle.to_descriptor() == descriptor and Worker._has_fork_storage(handle)

    def _host_view_storage(self, descriptor: BufferDescriptor, *, write: bool = False) -> memoryview:
        """Resolve the backing at its granted origin. Tensor offsets apply to this view."""
        access = AccessMode.WRITE if write else AccessMode.READ
        if descriptor.address_space != AddressSpace.HOST or descriptor.access not in (access, AccessMode.READWRITE):
            permission = "writable" if write else "readable"
            raise ValueError(f"Host tensor access requires a {permission} Host tensor")
        identity = descriptor.identity
        with self._registry_lock:
            storage = self._mpi_host_storage_locked(identity)
            if storage is not None:
                if storage.to_descriptor() != descriptor:
                    raise ValueError("host_view descriptor differs from its registered storage")
                return storage._pin_host_mapping() if write else storage.host_view()

            # A borrowed MPI window belongs to this import only. Pin the live
            # attachment and restrict the export to its grant before indexing.
            if descriptor.backend_kind == BackendKind.FORK_SHM_WINDOW:
                window = self._mpi_host_windows.get(identity)
                if window is None or window.descriptor != descriptor or window.attachment.buf is None:
                    raise ValueError("host_view requires a live Direct MPI Host window")
                start = descriptor.window_origin
                return window.attachment.buf[start : start + descriptor.nbytes]

            if self._orch is not None:
                address = self._orch._local_heap_address(descriptor)
                if address is not None:
                    return memoryview((ctypes.c_char * descriptor.nbytes).from_address(address))

            # A mailbox forwards a descriptor without mapping it. Only resolve
            # addresses received this way or registered by make_tensor_arg.
            frame = _callback_frame_for(self)
            handle = frame.mailbox_inputs.get(identity) if frame is not None and frame.mailbox_inputs else None
            if handle is None:
                handle = self._reexport_by_source.get(identity)
            if handle is None and descriptor.backend_kind in (
                BackendKind.FORK_COW,
                BackendKind.FORK_SHM,
                BackendKind.OWNER_HOST,
            ):
                handle = self._fork_tensor_handles.get(int.from_bytes(descriptor.body[:8], "little"))
            if handle is None or not self._matches_host_descriptor(handle, descriptor):
                raise ValueError("host_view requires a live Host buffer matching the descriptor")
            if handle._fork_owner is not None:
                self._pin_fork_storage_locked(handle, self._building_run_resources)
            if self._host_import_registry is None:
                self._host_import_registry = ImportRegistry(self._owner_endpoint_context(mailbox=True))
            # Tensor.buffer borrows its parent. Cache the equivalent standalone
            # descriptor so materialization does not keep the Tensor alive.
            imported = self._host_import_registry.materialize(handle.to_descriptor())
            capability = BufferCapability.DIRECT_STORE if write else BufferCapability.DIRECT_LOAD
            if capability not in imported.capabilities:
                raise ValueError(f"Host tensor access requires {capability.value}")
            return imported._host_view()

    def _release_mpi_host_window(self, identity: CanonicalIdentity) -> None:
        # The command loop is serial, but a failed Run may still have native writebacks.
        with self._hierarchical_start_cv:
            if any(identity in run._resources.touched_identities for run in self._abandoned_run_handles):
                raise RuntimeError("Direct MPI Host window is still referenced by an abandoned run")
        self._mpi_host_windows[identity].attachment.close()
        del self._mpi_host_windows[identity]

    def _pin_mpi_host_view_locked(
        self, descriptor, resources: _RunResources, pending: dict[CanonicalIdentity, memoryview] | None = None
    ) -> memoryview:
        identity = descriptor.identity
        storage = self._mpi_host_storage_locked(identity)
        if storage is None or storage.shm is None or storage.closed or storage.to_descriptor() != descriptor:
            raise ValueError("Direct MPI Host tensor requires a live Buffer created by this Worker")
        if identity in resources.mpi_host_views:
            return resources.mpi_host_views[identity]
        views = resources.mpi_host_views if pending is None else pending
        if identity not in views:
            views[identity] = storage._pin_host_mapping()
        return views[identity]

    def _bind_mpi_host_buffers(
        self,
        args: TaskArgs,
        fds: list[int] | None = None,
        *,
        pending: dict[CanonicalIdentity, memoryview] | None = None,
    ) -> TaskArgs:
        shared = (BackendKind.POSIX_SHM, BackendKind.SHARED_FD_SLICE)
        origins = {}
        has_shared = False
        for index in range(args.tensor_count()):
            descriptor = args.tensor(index).buffer
            if descriptor.backend_kind in shared:
                has_shared = True
            elif descriptor.backend_kind == BackendKind.OWNER_HOST:
                with self._registry_lock:
                    handle = self._fork_tensor_handles.get(int.from_bytes(descriptor.body, "little"))
                    if handle is None or not self._matches_host_descriptor(handle, descriptor):
                        raise ValueError("Direct MPI requires live owner-local storage registered by this Worker")
            elif descriptor.backend_kind == BackendKind.FORK_SHM_WINDOW:
                window = self._mpi_host_windows.get(descriptor.identity)
                if window is None or window.descriptor != descriptor:
                    raise ValueError("Direct MPI Host window is stale or differs from its registration")
                origins[index] = window.origin
        if origins:
            args = args._with_storage_references(origins)
        if not has_shared:
            return args
        # Caller-owned views keep their DAG identity. Staging loans bind to
        # the private backing only in the downstream submission.
        resources = self._building_run_resources
        if resources is None:
            raise RuntimeError("Direct MPI Host tensor staging requires an active run")
        views = {}
        with self._registry_lock:
            for index in range(args.tensor_count()):
                tensor = args.tensor(index)
                descriptor = tensor.buffer
                if descriptor.backend_kind in shared:
                    identity = descriptor.identity
                    view = self._pin_mpi_host_view_locked(descriptor, resources, pending)
                    if fds and descriptor.backend_kind == BackendKind.SHARED_FD_SLICE:
                        fds[index] = int.from_bytes(descriptor.body[4:8], "little")
                    entry = self._mpi_host_loans.get(identity)
                    # Present the same physical identity on every downstream path,
                    # including MAP and CPU tasks, only after validating the loan.
                    if entry:
                        identity = entry[1].identity
                    if args.transfer(index) == TensorTransfer.MAP:
                        if entry:
                            views[index] = entry[1].tensor(
                                tensor.shapes, tensor.dtype, tensor.strides, tensor.byte_offset
                            )
                        continue
                    alias = wrap_fork_inherited(
                        ctypes.addressof(ctypes.c_char.from_buffer(view)),
                        descriptor.nbytes,
                        bytes(identity.owner_instance_id),
                        int(identity.buffer_id),
                        generation=int(identity.generation),
                        access=descriptor.access,
                        backend_kind=BackendKind.FORK_SHM,
                    )
                    views[index] = alias.tensor(tensor.shapes, tensor.dtype, tensor.strides, tensor.byte_offset)
        return args._with_tensor_views(views)

    def _close_host_group_mappings(self, retained_runs=()):
        if self._host_group_mappings is None:
            return
        self._host_group_teardown_thread = threading.get_ident()
        try:
            if retained_runs:
                if self._worker is not None:
                    self._worker.stop_dispatch_for_close()
                # Each child must still prove last use before unregistering. The
                # parent keeps the abandoned runs' backing until the tree exits.
                self._host_group_mappings.close_all(terminal=True, retained_runs=retained_runs)
            else:
                self._host_group_mappings.close_all(terminal=True)
            self._host_group_mappings.require_closed()
        finally:
            self._host_group_teardown_thread = None

    def alloc_shared_tensor(self, shapes: tuple[int, ...], dtype) -> Buffer:
        """Allocate a runtime-managed intermediate buffer (the ``Tensor`` form of ``orch.alloc``).

        Called inside an orchestration fn. The backing comes from the orchestrator's HeapRing
        and is **auto-reclaimed** once every downstream consumer has completed and the scope ends —
        no manual free. Returns a ``Buffer`` whose
        canonical identity is registered in the tensormap so a view of it (``handle.tensor(shapes, dtype)``)
        dependency-wires to this producer slot. Chip-A→chip-B intermediates: name it as an OUTPUT of the
        producing task and an INPUT of the consumer.
        """
        _check_domain_initializer_context(self, "Worker.alloc_shared_tensor")
        assert self._orch is not None, "alloc_shared_tensor requires an L3+ orchestration context"
        return self._alloc_heap_tensor(self._orch, shapes, dtype)

    def _alloc_heap_tensor(self, orch: Orchestrator, shapes: Sequence[int], dtype) -> Buffer:
        dimensions = [int(s) for s in shapes]
        identity = self._burn_buffer_identity()
        va, descriptor = orch._o._alloc_shared_buffer(dimensions, dtype, identity)
        handle = _wrap_heap_allocation(int(va), descriptor, identity, f"L{self.level}")
        if descriptor is not None and orch._heap_scopes:
            orch._heap_scopes[-1][int(identity.buffer_id)] = (handle, handle.to_descriptor(), int(va))
        return handle

    def _fork_tensor_backend(
        self, tensor, storage, base: int, nbytes: int
    ) -> tuple[BackendKind, tuple[bytes, bytes, int] | None]:
        shared = getattr(tensor, "is_shared", lambda: False)()
        generic = BackendKind.OWNER_HOST if self.level == 2 else BackendKind.FORK_COW
        if storage is None:
            if sys.platform != "linux" or not (
                isinstance(tensor, mmap.mmap) or isinstance(getattr(tensor, "base", None), mmap.mmap)
            ):
                return generic, None
        elif storage.resizable():
            if self.level == 2:
                return BackendKind.OWNER_HOST, None
            return (BackendKind.FORK_SHM if shared else BackendKind.FORK_COW), None
        elif sys.platform != "linux":
            from simpler_setup.torch_interop import _shared_storage_metadata  # noqa: PLC0415

            if self.level == 2:
                return BackendKind.OWNER_HOST, None
            writable = shared and _shared_storage_metadata(storage)
            return (BackendKind.FORK_SHM if writable else BackendKind.FORK_COW), None

        # Torch reports is_shared() for private files too. Linux can also
        # identify a shared file mapped at two distinct virtual addresses.
        mpi = self._mpi_direct_session is not None or self._use_default_l3_mpi
        try:
            with open("/proc/self/maps", "rb") as mappings:
                for line in mappings:
                    bounds, permissions, offset, device, inode, *_ = line.split(None, 5)
                    left, right = bounds.split(b"-")
                    if int(right, 16) <= base:
                        continue
                    if int(left, 16) > base or base + nbytes > int(right, 16):
                        break
                    if permissions.endswith(b"s"):
                        file = (device, inode, int(offset, 16) + base - int(left, 16)) if inode != b"0" else None
                        if storage is None:
                            return generic, file
                        return (BackendKind.FORK_SHM if permissions == b"rw-s" else BackendKind.FORK_COW), file
                    if storage is None:
                        return generic, None
                    # A private Torch file is a valid destination for owner-side
                    # copyback. Ordinary COW inputs keep their read-only grant.
                    if permissions == b"rw-p" and (self.level == 2 or (mpi and inode != b"0")):
                        return BackendKind.OWNER_HOST, None
                    break
        except OSError:
            pass
        return (generic if storage is None else BackendKind.FORK_COW), None

    def _owned_host_range(self, base: int, nbytes: int) -> Buffer | None:
        """Find the live owner of a wrapped Host view under _registry_lock."""
        if not self._buffers and not self._mpi_host_loans:
            return None
        # A staging loan carries the active grant for its backing.
        loans = (loan for loan, _ in self._mpi_host_loans.values())
        for handle in itertools.chain(loans, self._buffers.values()):
            if handle.closed or handle.shm is None:
                continue
            end = handle.base + handle.nbytes
            if base >= end or base + nbytes <= handle.base:
                continue
            if base < handle.base or base + nbytes > end:
                raise ValueError("make_tensor_arg: Host storage crosses a registered Buffer boundary")
            return handle
        return None

    @staticmethod
    def _has_fork_storage(handle: Buffer) -> bool:
        if handle._fork_storages is None or handle._fork_storages:
            return True
        owner = handle._fork_owner
        return owner is not None and host_ptr_nbytes(owner) == (handle.base, handle.nbytes)

    def _pin_fork_args_locked(self, args, resources) -> None:
        for identity in args.identities():
            handle = self._fork_builtins.get(identity)
            if handle is not None:
                self._pin_fork_storage_locked(handle, resources)

    @staticmethod
    def _pin_fork_storage_locked(handle: Buffer, resources) -> None:
        # TaskArgs may be reused after completion. Only the active Run
        # holds a buffer export that prevents the caller from resizing.
        owner = handle._fork_owner
        assert owner is not None
        if handle.identity not in resources.mpi_host_views:
            pin = memoryview(owner)
            if host_ptr_nbytes(pin) != (handle.base, handle.nbytes):
                pin.release()
                raise ValueError("tensor requires live Host storage matching the descriptor")
            resources.mpi_host_views[handle.identity] = pin
            assert handle._fork_storages is not None
            handle._fork_storages[id(pin)] = pin

    def _track_fork_owner(self, handle: Buffer, storage) -> None:
        # NumPy arrays and ctypes exports can be weakly referenced but are unhashable.
        owners = handle._fork_storages
        if owners is None:
            owners = handle._fork_storages = weakref.WeakValueDictionary()
        if handle._fork_owner is not None:
            if storage is handle._fork_owner:
                return
        if id(storage) not in owners:
            try:
                owners[id(storage)] = storage
            except TypeError:
                # A resizable built-in has no weak reference. Its address
                # and extent must be rechecked when reusing the descriptor.
                if self.level == 2:
                    # Direct L2 keeps the caller-managed address only.
                    handle._fork_storages = None
                    return
                handle._fork_owner = storage
                self._fork_builtins[handle.identity] = handle

    def _live_fork_handle(self, base: int, nbytes: int, storage) -> Buffer | None:
        """Look up a live range under _registry_lock. A new wrapper can own the same bytes."""
        handle = self._fork_tensor_handles.get(base)
        if handle is None:
            return None
        owners = handle._fork_storages
        if owners is None:
            return handle if handle.nbytes == nbytes else None
        if not self._has_fork_storage(handle):
            return None
        if handle.nbytes != nbytes:
            raise ValueError("make_tensor_arg: conflicting extent for live Host storage")
        self._track_fork_owner(handle, storage)
        return handle

    @staticmethod
    def _host_tensor_range(tensor: Any) -> tuple[Any, Any, int, int, int, int]:
        # The exported slice limits the request. Its owner establishes storage
        # identity even when an intermediate memoryview obscures a NumPy base.
        owner = tensor
        if hasattr(tensor, "untyped_storage"):
            if tensor.is_contiguous():
                ptr, supplied = host_ptr_nbytes(tensor)
            else:
                ptr = int(tensor.data_ptr())
                supplied = _strided_byte_span(tensor.shape, tensor.stride(), tensor.element_size())
        else:
            ptr, supplied = host_ptr_nbytes(tensor)
            while True:
                if isinstance(owner, memoryview):
                    owner = owner.obj
                elif hasattr(owner, "__array_interface__") and getattr(owner, "base", None) is not None:
                    # NumPy maps an aligned file prefix before its actual array.
                    if isinstance(owner.base, mmap.mmap):
                        break
                    owner = owner.base
                else:
                    break
            if not hasattr(owner, "untyped_storage"):
                try:
                    # A Fortran-ordered array has the same contiguous storage
                    # as its C-ordered transpose. ctypes requires the latter.
                    flags = getattr(owner, "flags", None)
                    if getattr(flags, "f_contiguous", False) and not getattr(flags, "c_contiguous", False):
                        base, nbytes = host_ptr_nbytes(owner.T)
                    else:
                        base, nbytes = host_ptr_nbytes(owner)
                except (TypeError, BufferError):
                    # Only the supplied export has a contiguous writable buffer.
                    return owner, None, ptr, supplied, 0, supplied
                return owner, None, base, nbytes, ptr - base, supplied
        storage = owner.untyped_storage()
        base = int(storage.data_ptr())
        return owner, storage, base, int(storage.nbytes()), ptr - base, supplied

    def _publish_fork_handle(
        self, base: int, nbytes: int, storage, backend: BackendKind, file: tuple[bytes, bytes, int] | None
    ) -> Buffer:
        with self._registry_lock:
            handle = self._live_fork_handle(base, nbytes, storage)
            if handle is not None:
                return handle

            # Neither an opaque subrange nor a second shared mapping can
            # safely introduce an independent identity for live storage.
            expired = []
            for address, other in self._fork_tensor_handles.items():
                if not self._has_fork_storage(other) or (
                    other._fork_owner is not None
                    and not other._fork_storages
                    # The registry owns one reference and getrefcount borrows
                    # one. Caller references and active buffer exports keep it
                    # above two. Tensor descriptors contain no Python owner.
                    and sys.getrefcount(other._fork_owner) == 2
                ):
                    expired.append(address)
                    continue
                if address == base:
                    continue
                start, current = address, base
                if file and other._fork_file and file[:2] == other._fork_file[:2]:
                    start, current = other._fork_file[2], file[2]
                if start < current + nbytes and current < start + other.nbytes:
                    raise ValueError("make_tensor_arg: overlapping extent for live Host storage")
            for address in expired:
                retired = self._fork_tensor_handles.pop(address)
                self._fork_builtins.pop(retired.identity, None)
                if self._host_import_registry is not None:
                    self._host_import_registry.unregister(retired.identity)
            identity = self._burn_buffer_identity()
            handle = wrap_fork_inherited(
                base,
                nbytes,
                bytes(identity.owner_instance_id),
                int(identity.buffer_id),
                f"L{self.level}",
                generation=int(identity.generation),
                access=AccessMode.READ if backend == BackendKind.FORK_COW else AccessMode.READWRITE,
                backend_kind=backend,
            )
            handle.freeze_descriptor()
            handle._fork_file = file
            self._track_fork_owner(handle, storage)
            self._fork_tensor_handles[base] = handle
            return handle

    def make_tensor_arg(self, tensor, shapes: tuple[int, ...], dtype: int, *, strides: tuple[int, ...] | None = None):
        """Name a Host tensor and share its Buffer identity across live aliases.

        A full or sliced ``host_view()`` of this Worker's Buffer keeps its identity.
        The requested tensor must fit the supplied view, including stride gaps.
        Derive aliases from one registered storage. Overlapping live exports
        with incompatible extents or independent shared file mappings are rejected.

        Mailbox children inherit allocations made before ``init()``. Only shared writable
        mappings such as ``share_memory_()`` can carry their outputs. Direct MPI stages
        writable private file views and copies successful outputs back in the owner.
        Direct L2 consumes Host addresses in process. Keep the storage alive through completion.

        After direct A5 L2 initialization, top-level A5 tensormap_and_ringbuffer L3 chip children
        use new interpreters and require an explicit shared Buffer. Direct L2 accepts up to five
        dimensions. L3+ accepts up to eight and can slice a view down to chip rank before dispatch.
        ``dtype`` is the ``DataType`` int value.
        """
        shapes = tuple(map(operator.index, shapes))
        if self.level == 2 and not 1 <= len(shapes) <= MAX_TENSOR_DIMS:
            raise ValueError(f"Tensor ndims must be in [1, {MAX_TENSOR_DIMS}], got {len(shapes)}")
        owner, storage, base, nbytes, offset, supplied = self._host_tensor_range(tensor)
        if offset < 0 or offset + supplied > nbytes:
            raise ValueError("make_tensor_arg: invalid Host view extent")
        width = int(get_element_size(dtype))
        if strides is None:
            requested = math.prod(shapes) * width
        else:
            strides = tuple(map(operator.index, strides))
            requested = _strided_byte_span(shapes, strides, width)
        if requested > supplied:
            raise ValueError("make_tensor_arg: tensor exceeds the supplied Host view")
        with self._registry_lock:
            backing = storage if storage is not None else owner
            owned = self._owned_host_range(base + offset, supplied)
            handle = owned or self._live_fork_handle(base, nbytes, backing)
        if owned is not None:
            return owned.tensor(shapes, dtype, strides=strides, byte_offset=base - owned.base + offset)
        if handle is None:
            # VMA lookup can block. Publish only after checking for a concurrent winner.
            backend, file = self._fork_tensor_backend(owner, storage, base, nbytes)
            handle = self._publish_fork_handle(base, nbytes, backing, backend, file)
        return handle.tensor(shapes=shapes, dtype=dtype, strides=strides, byte_offset=offset)

    def _bind_mpi_subworker_buffers(self, members: list[TaskArgs]) -> list[TaskArgs]:
        if not self._mpi_subworker_specs:
            return members
        bound = []
        with self._prepare_mpi_submission() as pending:
            for args in members:
                member = self._bind_mpi_host_buffers(args, pending=pending)
                member._validate_mpi_subworker()
                bound.append(member)
        return bound

    def _reexport(self, source: BufferDescriptor) -> Buffer:
        """Re-export a received backing for forwarding (per-backing, memoized, no map).

        Explicit local re-exports preserve the descriptor identity until the owner retires it.
        The mailbox receiver keeps borrowed input handles on the callback frame instead.
        Direct MPI Host windows have separate registrations in ``_mpi_host_windows``.
        """
        if source.backend_kind == BackendKind.REMOTE_SIDECAR:
            with self._child_prov_lock:
                backing = self._child_alloc.get(source.identity)
                if backing is None or buffer_reference(backing).to_descriptor() != source:
                    raise ValueError("Buffer reference is stale or differs from its registered backing")
                return backing
        key = source.identity
        handle = self._reexport_by_source.get(key)
        if handle is None:
            handle = re_export(source)
            self._reexport_by_source[key] = handle
        return handle

    def _create_exportable_host_buffer(self, nbytes: int) -> Buffer:
        # Explicit remote handles still support exporting a POSIX name to another session.
        with self._operation_lease("create_buffer", allow_continuation=True):
            return self._create_buffer_locked(nbytes, named=True)

    def _create_buffer_locked(self, nbytes: int, *, named: bool = False) -> Buffer:
        # Forked mailbox consumers still require a named backing.
        if self.level >= 3 and not (
            self._chip_shms or self._sub_shms or self._next_level_shms or self._mpi_subworker_specs
        ):
            mpi_consumers = self._mpi_direct_worker_ids and (
                self.level == 3 or any(self._mpi_l3_stages_host(worker_id) for worker_id in self._mpi_direct_worker_ids)
            )
            if not mpi_consumers:
                raise _NoBufferConsumerError(
                    "create_buffer requires at least one forked chip, sub, or next-level child "
                    "or a Direct MPI child that supports Host buffers"
                )
        if nbytes <= 0:
            raise ValueError("create_buffer: nbytes must be positive")
        if (
            sys.platform == "linux"
            and not (self._chip_shms or self._sub_shms or self._next_level_shms)
            and not named
            and (self._mpi_host_leaf or self._mpi_direct_session is not None)
        ):
            return self._new_mpi_host_buffer(nbytes)
        identity = self._burn_buffer_identity()
        buffer = create_host_shared_buffer(
            nbytes,
            owner_instance_id=bytes(identity.owner_instance_id),
            buffer_id=int(identity.buffer_id),
            owner_worker_path=_format_worker_path(int(self.level)),
            generation=int(identity.generation),
        )
        if self._host_buffers is not None:
            self._host_buffers.register(buffer)
        else:
            with self._registry_lock:
                self._buffers[identity] = buffer
        return buffer

    def _close_host_import_registry(self) -> None:
        if self._host_import_registry is not None:
            self._host_import_registry.close()
            self._host_import_registry = None

    def _close_chip_import_registry(self) -> None:
        """Close the L2 in-process consumer import cache (drops its mapped shm imports)."""
        if self._chip_import_registry is not None:
            self._chip_import_registry.close()
            self._chip_import_registry = None

    def release_buffer(self, buffer: Buffer) -> None:
        """Release a Host Buffer or a direct L2 device source registered with this Worker.

        Host storage is closed and unlinked. A device source drops its registration
        and any retained native reference. Its allocator owns the backing memory.

        Rejects outright if any currently in-flight L3+ run (not yet past ``_cleanup_published``)
        sent this identity as a NEXT_LEVEL or SUB Tensor arg, or any in-flight L2 direct-chip run
        sent it — a Buffer never goes away while a dispatched task still names it. All three
        dispatch paths retain: a SUB task maps the identity into a sub-worker process just as a
        NEXT_LEVEL task maps it into a child, so unlinking the backing under either one faults the
        consumer on a segment that no longer has a name.

        The L3+ check takes ``_submit_mu`` first: a handle is visible in ``_accepted_run_handles``
        before its orchestration callback (where ``touched_identities`` gets populated) has run, and
        that callback is what ``_submit_mu`` already serializes graph construction against, so taking
        it here means the check only ever runs between callbacks, never mid-callback with a
        not-yet-complete touched set. ``_abandoned_run_handles`` is scanned in the same block and
        without the ``_cleanup_published`` test. An abandoned run stays retained until native teardown,
        even after its completion callback has returned and its handle has left the accepted set.
        The flag cannot establish whether the device is done with the backing. Only ``close()``
        can then reclaim it via ``_release_all_buffers`` calling ``Buffer.close()`` directly.

        The L2 check is independent (a separate run-id namespace with no callback to serialize
        against — ``_chip_run_touched_identities`` is published under ``_registry_lock`` when the
        submission is accepted, before it materializes anything, see ``_prepare_l2_args``), so the
        two checks run sequentially rather than under one shared lock. Neither is checked once
        ``buffer`` is already closed, matching ``Buffer.close()``'s own idempotency.

        Owned Host backing has a second fence in ``Buffer.close``: acquisition and close
        share its owner lock, so a first submission cannot register released storage. Busy
        close leaves admission open. Live Python exports also prevent close before teardown.

        The entry survives a failed close, so ``_release_all_buffers`` can retry it. Import-cache
        invalidation happens only after close succeeds. Once exports and native registrations
        retire, unlink is attempted even if local shm close fails. The surviving owner entry
        retains that mapping for cleanup retry; an already successful unlink is not repeated.

        When a child still holds views, release the views and retry with the
        same closed handle. A mailbox timeout requires closing and recreating
        the Worker.

        Only the exact Host handle returned by this Worker's create_buffer can release its backing.
        Other Workers can allocate the same numeric buffer_id independently."""
        _check_domain_initializer_context(self, "Worker.release_buffer")
        identity = buffer.identity
        registration = buffer._source_registration
        host = buffer._host_registration
        if registration is not None:
            source, registered_identity = registration
            if source is not self._device_buffer_source or registered_identity != identity:
                raise ValueError("Worker.release_buffer requires a Buffer created by this Worker")
        elif host is not None or (self._host_buffers is not None and buffer.backend_kind == BackendKind.POSIX_SHM):
            if host is None or self._host_buffers is None or not self._host_buffers.owns(host, buffer, identity):
                raise ValueError("Worker.release_buffer requires a Buffer created by this Worker")
        else:
            with self._registry_lock:
                owner = self._buffers.get(identity)
                if owner is None and buffer.closed and bytes(identity.owner_instance_id) == self._owner_instance_id:
                    return
                if owner is not buffer:
                    raise ValueError("Worker.release_buffer requires a Buffer created by this Worker")
        if not buffer.closed:
            # Exclusive, not shared: `shared()` would already exclude admission and so
            # satisfy the "never mid-callback" argument above, but this keeps the
            # ordering identical to the plain lock this used to be, and buffer release
            # is not on a hot path, so there is nothing to win by weakening it.
            with self._submit_mu.exclusive(), self._hierarchical_start_cv:
                for handle in self._accepted_run_handles:
                    if not handle._cleanup_published and identity in handle._resources.touched_identities:
                        raise RuntimeError(f"release_buffer: {identity} is still referenced by an in-flight run")
                for handle in self._abandoned_run_handles:
                    if identity in handle._resources.touched_identities:
                        raise RuntimeError(
                            f"release_buffer: {identity} is still referenced by an abandoned run "
                            f"whose native teardown has not completed"
                        )
            with self._registry_lock:
                for touched in self._chip_run_touched_identities.values():
                    if identity in touched:
                        raise RuntimeError(f"release_buffer: {identity} is still referenced by an in-flight L2 run")
        self._close_owned_buffer(buffer, identity)

    def _close_owned_buffer(self, buffer: Buffer, identity: CanonicalIdentity) -> None:
        if (host := buffer._host_registration) is None:
            buffer.close()
            if warning := self._release_import_recursive(identity):
                print(warning, file=sys.stderr, flush=True)
            if buffer._source_registration is None:
                with self._registry_lock:
                    self._buffers.pop(identity, None)
            return

        try:
            buffer._close_backing()
        except _WorkerClosedError:
            # A concurrent Buffer.close() can finish the backing while import cleanup is still pending.
            with buffer._host_lock:
                if not buffer.closed or buffer.shm is not None:
                    raise

        attempt = _HostRelease()
        warning = None
        # Both native locks are held before publication. Unwind drops active before
        # waking contenders, even if a signal skips all Python bookkeeping.
        with attempt.wake, attempt.active:
            while True:
                with self._hierarchical_start_mu:
                    if self._teardown_attempted and not host.imports_released:
                        # A failed pre-transport gate leaves the children serving controls.
                        # Never send during teardown or after a partial native close.
                        if self._worker is None:
                            # Deferred owner buffers can outlive the transport.
                            host.imports_released = True
                            break
                        assert self._close_completion is not None
                        if not self._close_completion.done or _NATIVE_WORKER_CLOSE in self._cleanup_journal:
                            raise RuntimeError("release_buffer: transport teardown pending, retry Worker.close()")
                    pending = self._active_host_releases_locked().get(identity)
                    if pending is None:
                        if not host.imports_released:
                            self._host_releases[identity] = attempt
                        break
                    if self._owns_host_release_locked(attempt.tid):
                        raise RuntimeError("release_buffer: cannot wait for nested Host cleanup")
                pending.wait(_CLOSE_JOIN_RECHECK_S)
            if not host.imports_released:
                warning = self._release_import_recursive(identity)
                # An interrupted registry removal needs only a local retry.
                host.imports_released = True
            assert self._host_buffers is not None
            self._host_buffers.retire(buffer, identity)
        if warning:
            print(warning, file=sys.stderr, flush=True)

    def _active_host_releases_locked(self) -> dict[CanonicalIdentity, _HostRelease]:
        # Sweep on admission as well as close, so even interrupted senders cost
        # space proportional to concurrent releases, not historical identities.
        for identity, attempt in tuple(self._host_releases.items()):
            if not attempt.active.locked():
                del self._host_releases[identity]
        return self._host_releases

    def _owns_host_release_locked(self, tid: int) -> bool:
        return any(attempt.tid == tid for attempt in self._active_host_releases_locked().values())

    def teardown_reports(self) -> dict[int, TeardownReport]:
        """What each reaped chip child observed about its own device teardown.

        Keyed by the child's pid; the device it held is a field of the record.
        Valid once ``close()`` has reaped the children — before that the map is
        empty, because the record is copied out of a child's mailbox only after
        that child is reaped and before its shared memory is closed. A child
        that outlives the close deadline is read by the cleanup journal's retry
        at the same two points, so a late publication is still collected.

        Three answers, deliberately distinct. A missing key is a child this
        Worker never reaped. A key whose record has ``committed`` false is a
        child that was reaped but published nothing valid — it died before or
        during the write, or its backend records no teardown. Anything else is
        what that child's teardown did.

        Observation only. A confirmed reset invalidates that device
        generation's allocations rather than making an old device pointer
        reusable, a reset call that returned 0 on the normal path has no probe
        behind it, and an unknown record asserts nothing at all.
        """
        return dict(self._teardown_reports)

    def _release_all_buffers(self) -> None:
        """Close + unlink every owner Buffer (called from close()).

        Children drop their own lazily-mapped imports when their loops exit; the owner unlinks the
        backing shm here. Per-buffer best-effort: one buffer's failure never strands the rest, and the
        first error is raised after all are attempted so close() reports the leak rather than
        swallowing it. A buffer whose close fails keeps its registry entry so the cleanup journal can
        retry it."""
        with self._registry_lock:
            # An abandoned Run can defer its input callback until after this
            # sweep. Detach aliases so it cannot close their storage twice.
            for loan, _ in self._mpi_host_loans.values():
                loan.closed = True
                loan.shm = None
                loan.base = 0
            self._mpi_host_loans.clear()
            entries = list(self._buffers.items())
        errors: list[BaseException] = []
        for identity, window in list(self._mpi_host_windows.items()):
            try:
                window.attachment.close()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            else:
                del self._mpi_host_windows[identity]
        for identity, buffer in entries:
            try:
                buffer.close()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                continue
            with self._registry_lock:
                self._buffers.pop(identity, None)
        if errors:
            raise errors[0]

    # ------------------------------------------------------------------
    # run — uniform entry point
    # ------------------------------------------------------------------

    def submit(
        self,
        callable: CallableHandle,
        args=None,
        config=None,
        *,
        caller_stream: int | None = None,
        success_predecessor: RunHandle | None = None,
        completion_callback: Callable[[BaseException | None], None] | None = None,
    ) -> RunHandle:
        """Submit one task (L2) or one DAG (L3+) and return its completion handle.

        **Caller obligations across asynchronous runs**

        1. Keep backing storage alive and outputs exclusive through release.
           Keep inputs stable too, except that after successful submission
           you can refill a Program's ready Host input bytes if every use
           is a snapshotted read (H2D IN up to 4 MiB per tensor or HBG
           HOST/NONE IN). This includes local chip groups. Aliases of an
           OUT or INOUT destination must wait. Program Host outputs
           can change during execution. Read them only on success. Failure
           leaves their contents unspecified. A wait timeout does not release
           storage. Wait for the previous handle's ``result()`` and any
           external copies before reusing a slot, or use separate slots.
        2. Order conflicting accesses across ranks, including CPU writes to
           Host windows. Local completion cannot prove a peer has stopped
           reading. Share immutable data, use separate windows, or synchronize
           all users before overwriting a window.

        Simpler orders work on each chip and keeps borrowed mappings alive.
        A retained mapping does not protect its contents from other writers.
        A hierarchical successor's graph callback may run even while
        ``success_predecessor`` holds its device execution.

        Dispatch:
          - L2: ``callable`` is a ``CallableHandle`` returned by
            ``Worker.register(chip_callable)``. Routes to the private slot
            carried by the handle and returns a live completion handle.
          - L3+: register the orchestration with ``kind="orch"`` on this root.
            Graph construction completes synchronously. The returned handle
            reports device completion and retains the entry until retirement.

        ``args``  : TaskArgs (optional)
        ``config``: Optional CallConfig for diagnostics and Calendar PGO training.
        The HBG orchestration chooses its outer bucket with rt_set_outer_calendar_hash.
        ``caller_stream``: Direct L2 RTS stream handle, required for a borrowed
        environment. Successful submit enqueues the caller exit dependency before
        returning. The caller keeps the stream and external allocations alive through
        confirmed retirement of every user. Consecutive borrowed Kernel calls
        with DEVICE/NONE tensors and diagnostics off can enqueue external
        storage without registration. If ordered enqueue lacks capacity,
        submit polls for space without waiting for the previous execution.
        On ``simpler.task_interface.RunPreparationRefused`` due to pressure,
        wait for outstanding handles before retrying a replay-safe Host
        orchestration. Other errors may require confirmed cleanup.

        Graph recording uses ``prepare_submission`` with
        a framework adapter that retains the original run through its last model use.

        Graph construction remains serialized. Direct L2 and local L3 roots
        on A2/A3 and A5 acquire workspace as runs prepare. On L3 the smallest
        grant across direct chips bounds the initial FIFO. Subsequent resource
        reports adjust admission as runs retire. Endpoints without workspace
        feedback use their native grant.

        L4 runs targeting independent L3 children can finish out of order
        on Local Mailbox and Direct MPI. Each graph must be closed with one
        ordinary child call. The target must differ from every earlier
        outstanding target. Capacity, domain use, direct control, diagnostics
        and success dependencies can still prevent overlap. Use ``wait_any()``
        to observe the ready handle and ``result()`` to finish it.

        Compatible runs may enqueue early when the backend can order them.
        Device execution stays ordered on each chip. A run
        must not depend on a later Python graph callback entering while admission
        is full. On A5, eligible adjacent local L3 runs can use a shared
        retained domain without ``declare_comm_domains()``. Each chip orders
        the successor behind its own preceding operation. Completion, SDK
        error observation and cleanup stay attached to each handle.

        For a hierarchical run, ``success_predecessor`` explicitly requires a
        prior handle from this Worker to finish successfully before device
        activation. Host graph construction and preparation can proceed early;
        direct device allocation/copy in such a held callback is rejected, so
        prepare those resources first. Waiting on the successor also resolves
        its predecessor, including when handles are waited in reverse order.

        The synchronous ``completion_callback(error)`` runs once before publishing
        the final result. Only a successor with ``success_predecessor`` set to
        this handle waits for that callback before device activation. If the
        callback copies data back, an automatically activated run may already
        be using the same storage. Use separate slots or an explicit dependency.
        The callback runs on the thread resolving the handle (possibly close)
        and receives the preceding error or None after cleanup.
        A ``RunReclamationUnconfirmed`` callback outcome
        means the caller must keep run resources until whole-worker teardown
        succeeds. Its cause records the run error, and ``result()`` still
        reports the underlying run outcome. The callback must return without waiting
        for a run that requires this completion. An exception it raises becomes
        the final error when no earlier error exists. Use it to include outer
        copyback or cleanup in the predecessor-success boundary.
        """
        self._require_application_root()
        submit_options = {}
        if completion_callback is not None:
            if self.level == 2 or not hasattr(completion_callback, "__call__"):
                raise ValueError("completion_callback requires a callable and hierarchical Worker")
            if inspect.iscoroutinefunction(completion_callback) or inspect.iscoroutinefunction(
                completion_callback.__call__
            ):
                raise TypeError("completion_callback must be synchronous")
            submit_options["completion_callback"] = completion_callback
        if success_predecessor is not None:
            if (
                self.level == 2
                or not isinstance(success_predecessor, RunHandle)
                or success_predecessor._worker is not self
            ):
                raise ValueError("success_predecessor requires a handle from this hierarchical Worker")
            submit_options["success_predecessor"] = success_predecessor
        if caller_stream is not None:
            if self.level != 2:
                raise ValueError("caller_stream requires a direct L2 Worker")
            submit_options["caller_stream"] = _nonzero_uint64(caller_stream, "caller_stream")
        with self._submission_lease():
            if self.level >= 3 and not isinstance(callable, CallableHandle):
                raise TypeError("Worker.submit expects a CallableHandle returned by Worker.register")
            return self._submit_locked(callable, args, config, **submit_options)

    @contextlib.contextmanager
    def _submission_lease(self):
        try:
            with self._operation_lease("submit"):
                yield
        except BaseException as primary:
            self._teardown_delegated_fatal_if_safe(primary)
            raise
        self._teardown_delegated_fatal_if_safe()

    def _can_submit_dispatched(self, active: int) -> bool:
        """Keep polling outstanding results while a narrowed grant or ordered cleanup blocks admission."""
        if not active:
            return True
        assert self._orch is not None
        return active < self._orch._o._admissible_depth and self._cleanup_bearing_predecessor() is None

    def _submit_dispatched(self, graph: Callable | CallableHandle, args, config) -> RunHandle:
        """Build one parent dispatch and keep its result owned by the receiving endpoint."""
        with self._submission_lease():
            return self._submit_locked(graph, args, config)

    def _run_dispatched(self, graph: Callable | CallableHandle, args, config) -> None:
        """Run the program selected by the parent and wait for completion."""
        self._submit_dispatched(graph, args, config).wait()

    def prepare_submission(
        self, callable, args=None, config=None, *, caller_stream: int, keepalive: tuple[Any, ...] = ()
    ) -> PreparedSubmission:
        """Reserve a direct L2 submission for a GIL-free native queue callback.

        Preparation snapshots arguments/configuration without device launch or
        waiting for lane capacity. caller_stream and external storage owners must
        remain alive until wait/close; pass their Python owners in keepalive.
        Ordinary native submit establishes the caller exit wait. The stock graph
        adapter registers this same token with the ACL model before submit. The
        ticket keeps its owners until the model destroy notice and checked native
        release. Capture supports Kernels on direct L2 Workers.
        """
        self._require_application_root()
        if self.level != 2:
            raise ValueError("prepare_submission requires a direct L2 Worker")
        stream = _nonzero_uint64(caller_stream, "caller_stream")
        owners = tuple(keepalive)
        with self._operation_lease("prepare_submission"):
            cfg = config if config is not None else CallConfig()
            state = self._resolve_handle(callable, expected_namespace="LOCAL_CHIP")
            if self._local_program_for(callable) is not None:
                raise ValueError("run-local storage requires direct submit")
            if self._config.get("platform") == "wsesim":
                raise NotImplementedError("wsesim does not support caller_stream for prepare_submission")
            self._validate_chip_submit_config(cfg)
            if getattr(cfg, "output_prefix", ""):
                _bind_host_log_session_directory()
            run_id, args, chip_args, values, _ = self._prepare_l2_args(
                state.slot_id, args, caller_stream=stream, original_handle=callable, snapshot_only=True
            )
            assert self._chip_worker is not None
            try:
                native = self._chip_worker._prepare_chip_submission(state.slot_id, values, cfg, caller_stream=stream)
            except BaseException:
                self._discard_l2_reservation(run_id, safe=True)
                raise
            handle = None
            try:
                owners = (state.slot_id, args, cfg, chip_args, values, *owners)
                handle = PreparedSubmission(self, run_id, owners)
                handle._native_submission = native
                handle._framework_caller_stream = stream
                _native_submission_roots[handle] = (self, owners)
                self._accept_l2_run(run_id, native, handle)
            except BaseException:
                self._rollback_unpublished_submission(run_id, native, handle)
                raise
            return handle

    def run(self, callable: CallableHandle, args=None, config=None, *, caller_stream: int | None = None) -> None:
        """Execute one task or DAG synchronously as ``submit(...).wait()``.

        Per-stage run timing (host wall, on-NPU device wall +
        AICPU phase breakdown) is no longer returned — the platform emits it as
        ``[STRACE]`` log markers from each L2 ``simpler_run``, so the L3
        dispatcher and its L2 children are observed uniformly. Parse the markers
        with ``simpler_setup.tools.strace_timing`` (see
        ``docs/dfx/host-trace.md``).
        """
        if caller_stream is None:
            handle = self.submit(callable, args=args, config=config)
        else:
            handle = self.submit(callable, args=args, config=config, caller_stream=caller_stream)
        handle.wait()

    def _submit_cancellable_l2(
        self, callable, args, config, *, cancel_requested: bool, defer_launch: bool = False
    ) -> tuple[RunHandle, Callable[[], None]]:
        """Attach the cancellation flag before direct L2 submission can launch."""
        from _task_interface import _ChipRunCancelFlag  # noqa: PLC0415

        if self.level != 2:
            raise ValueError("cancellable submission requires a direct L2 Worker")
        cancel = _ChipRunCancelFlag()
        if cancel_requested:
            cancel.request()
        with self._operation_lease("submit"):
            options: dict[str, Any] = {"defer_launch": True} if defer_launch else {}
            run = self._submit_locked(callable, args, config, peer_cancel=cancel, **options)
        return run, cancel.request

    def _validate_chip_submit_config(self, cfg: CallConfig) -> None:
        if self._config.get("platform") != "a6":
            return
        if cfg.enable_core_swimlane or cfg.enable_pmu:
            raise ValueError("A6 does not support Core Swimlane or PMU collection")

    def _submit_locked(
        self,
        callable,
        args,
        config,
        *,
        caller_stream: int | None = None,
        peer_cancel=None,
        defer_launch: bool = False,
        before_l2_launch: _L2LaunchHook | None = None,
        success_predecessor: RunHandle | None = None,
        completion_callback: Callable[[BaseException | None], None] | None = None,
    ) -> RunHandle:
        cfg = config if config is not None else CallConfig()

        if self.level == 2:
            assert self._chip_worker is not None
            state = self._resolve_handle(callable, expected_namespace="LOCAL_CHIP")
            self._validate_chip_submit_config(cfg)
            if getattr(cfg, "output_prefix", ""):
                _bind_host_log_session_directory()
            return self._submit_l2_locked(
                state.slot_id,
                args,
                cfg,
                caller_stream=caller_stream,
                original_handle=callable,
                peer_cancel=peer_cancel,
                defer_launch=defer_launch,
                before_l2_launch=before_l2_launch,
            )

        failed_completion: list[BaseException | None] | None = [] if completion_callback is not None else None
        try:
            while True:
                with self._submit_mu.exclusive():
                    predecessor = self._cleanup_bearing_predecessor()
                    if predecessor is not None and threading.get_ident() in self._run_finalization_depth:
                        # A completion callback defers this run's ordered
                        # cleanup until it returns, so waiting for that run
                        # from inside it can never finish.
                        raise RuntimeError(
                            "Worker.submit(): cannot wait for run cleanup from within run finalization on this thread"
                        )
                    if predecessor is None:
                        self._require_no_ordered_cleanup_failure("submit")
                        try:
                            if success_predecessor is not None or completion_callback is not None:
                                return self._submit_l3_locked(
                                    callable,
                                    args,
                                    cfg,
                                    success_predecessor=success_predecessor,
                                    completion_callback=completion_callback,
                                    failed_completion=failed_completion,
                                )
                            return self._submit_l3_locked(callable, args, cfg)
                        except _HeldFifoFull:
                            held = self._held_runs_through()
                            if not held:
                                continue  # Another consumer already resolved the dependency.
                # Finalization can drop keepalives whose destructors acquire this serializer.
                if predecessor is not None:
                    predecessor._wait_for_handoff()
                else:
                    held[0]._resolve_success_predecessor(None)
        except BaseException:
            if failed_completion and completion_callback is not None:
                # The failed run has no public handle. The submit operation
                # still holds its Worker lease while the outer callback runs.
                try:
                    self._invoke_completion_callback(completion_callback, failed_completion[0])
                except BaseException:  # noqa: BLE001
                    # The graph failure remains the synchronous submit outcome.
                    pass
            raise

    def _record_unreclaimable(self, message: str, cause: BaseException | None = None) -> RuntimeError:
        """Refuse all further work on this worker, and return the reason.

        For device state that no cleanup can reach: nothing tracks it, so there
        is no handle for a run's fence to fail on and no sweep that could
        retry it. First-wins, like every other terminal error here.
        """
        leaked = RuntimeError(message)
        if cause is not None:
            leaked.__cause__ = cause
        with self._hierarchical_start_cv:
            if self._ordered_cleanup_error is None:
                self._ordered_cleanup_error = leaked
        return leaked

    def _recover_interrupted_run_finalization(self, handle: RunHandle, error: BaseException) -> BaseException:
        """Retire an accepted handle after its finalizer escaped unexpectedly."""
        poison = RuntimeError(
            "RunHandle finalization escaped before retirement; the run is retained until whole-tree teardown "
            "and no further work is admitted"
        )
        poison.__cause__ = error
        self._publish_abandoned_run(handle, poison)
        return error

    def _publish_abandoned_run(self, handle: RunHandle, poison: BaseException) -> None:
        """Publish poison and abandonment before accepted-set removal."""
        try:
            while True:
                try:
                    with self._hierarchical_start_cv:
                        if handle in self._accepted_run_handles:
                            if self._ordered_cleanup_error is None:
                                self._ordered_cleanup_error = poison
                            handle._finalization_abandoned = True
                            if handle not in self._abandoned_run_handles:
                                self._abandoned_run_handles.append(handle)
                            if handle._completion_callback is None:
                                self._publish_cleanup_locked(handle)
                    return
                except BaseException:  # noqa: BLE001, PERF203
                    # Publication fields are monotonic; repetition never
                    # replays cleanup or a native release.
                    pass
        except BaseException:  # noqa: BLE001
            self._publish_abandoned_run(handle, poison)

    def _defer_abandoned_input_release(self, args, release: Callable[[], BaseException | None]) -> bool:
        """Keep a remote command's inputs until its abandoned run's tree is stopped."""
        with self._hierarchical_start_cv:
            for handle in self._abandoned_run_handles:
                if handle._keepalive is not None and handle._keepalive[1] is args:
                    handle._release_retained_inputs = release
                    return True
        return False

    def _drain_abandoned_run_keepalives(self) -> BaseException | None:
        """Drop retained run references after native teardown has succeeded."""
        cursor = _AbandonedRunKeepaliveCursor(self._abandoned_run_handles)
        cursor.drain()
        return cursor.first_error

    def _abandon_unsettled_run(
        self, handle: RunHandle, message: str, cause: BaseException | None = None
    ) -> RuntimeError:
        """Retire a run whose native cancellation fence could not be settled.

        Waiting would be an unbounded operation because native never promised a
        terminal fence. Retain every run-owned Python reference until whole-tree
        teardown, publish the sticky poison before removing the handle from the
        accepted drain set, and make the otherwise-private handle terminal.
        """
        poison = handle._finalization_error
        try:
            while not handle._terminal:
                try:
                    if poison is None:
                        poison = RuntimeError(message)
                        if cause is not None:
                            poison.__cause__ = cause
                        handle._cache_finalization_error(poison)
                    self._publish_abandoned_run(handle, poison)
                    handle._publish_terminal(poison)
                except BaseException:  # noqa: BLE001, PERF203
                    # Every field above is monotonic. Retrying cannot restore
                    # acceptance or release retained ownership early.
                    pass
            assert isinstance(handle._error, RuntimeError)
            return handle._error
        except BaseException:  # noqa: BLE001
            return self._abandon_unsettled_run(handle, message, cause)

    def _require_no_ordered_cleanup_failure(self, api: str) -> None:
        """Refuse if a prior run's ordered cleanup failed."""
        self._require_no_delegated_session_fatal(api)
        with self._hierarchical_start_cv:
            if getattr(self, "_ccu_terminal_error", None) is not None:
                raise RuntimeError(
                    f"Worker.{api}: a CCU run failed and no further work is admitted; close() it"
                ) from self._ccu_terminal_error
            if self._ordered_cleanup_error is not None:
                raise RuntimeError(
                    f"Worker.{api}: a prior run's ordered cleanup failed, so this worker's device state is "
                    "unreclaimed and no further work is admitted; close() it"
                ) from self._ordered_cleanup_error

    def _require_region_control_context(self, api: str) -> None:
        frame = _callback_frame_for(self)
        if frame is not None:
            self._require_no_ordered_cleanup_failure(api)
            return
        if id(self) in _held_control_reservations():
            self._require_no_ordered_cleanup_failure(api)
            return
        raise RuntimeError(f"Worker.{api}: RegionInstance access requires an active orchestration/control context")

    def _require_region_control_before_submit(self, api: str) -> None:
        # A ready-queue task in the same run has no defined order against
        # a Region control command on either transport.
        self._require_region_control_context(api)
        frame = _callback_frame_for(self)
        if frame is not None and frame.has_submitted_task:
            raise RuntimeError(f"Worker.{api}: RegionInstance access cannot follow a task submission in the same run")

    def _control_admission(self, api: str):
        """The direct-control ordering policy for a Worker-level command.

        Same policy the Orchestrator facade applies: a call inside a graph
        callback belongs to that run and waits for the FIFO head; one that
        belongs to no run reserves the worker for its duration.
        """
        native = self._orch._o if self._orch is not None else None
        return direct_control(self, native, f"Worker.{api}")

    def _device_control_admission(self, api: str, *, retiring_export: bool = False):
        """Ordering for one device-memory command that reaches a child outside any TaskSlot.

        L2 owns its chip in-process and has no orchestrator to be ordered against,
        so only L3+ takes the whole-run fence.
        """
        if self.level == 2:
            return contextlib.nullcontext()
        if retiring_export and _callback_frame_for(self) is None:
            return self._control_reservation(f"Worker.{api}", retiring_export=True)
        return self._control_admission(api)

    @contextlib.contextmanager
    def _control_reservation(self, api: str, *, retiring_export: bool = False):
        """Reserve this worker for one command that belongs to no run.

        A device memory, copy, or remote control operation outside a graph callback
        never becomes a task, so the whole-run FIFO cannot order it against one:
        against a live run it can copy into a buffer that run is reading, or
        free one it still holds. It is ordered only by being alone.

        "Alone" has to cover the command, not just the moment before it. A
        sampled check leaves the caller free to send its mailbox command after a
        submit admitted a run behind its back, so this takes the serializer
        submission itself holds — no run can be admitted between the check and
        the command. It takes it *shared*: what the command needs is that no run
        is admitted while it runs, which two commands on different chips can
        guarantee at the same time. Re-entrant per thread: one control call may be built out of
        others (a queue out of a region), and the second must join the
        reservation rather than deadlock on it.
        """
        held = _held_control_reservations()
        if id(self) in held:
            yield
            return
        with self._submit_mu.shared():
            with self._hierarchical_start_cv:
                if self._ordered_cleanup_error is not None and not retiring_export:
                    raise RuntimeError(
                        f"{api}: a prior run's ordered cleanup failed, so this worker's device state is "
                        "unreclaimed and no further work is admitted; close() it"
                    ) from self._ordered_cleanup_error
                if self._delegated_session_fatal is not None and not retiring_export:
                    raise RuntimeError(
                        f"{api}: delegated-region session is fatal and no further work is admitted; close this Worker"
                    ) from self._delegated_session_fatal
                live = [h for h in self._accepted_run_handles if not h._cleanup_published]
                if live:
                    raise RuntimeError(
                        f"{api}: {len(live)} run(s) still in flight. Device control that belongs to no "
                        "run is only ordered when nothing else is: wait on the outstanding handles first, "
                        "or issue it from inside a run's orchestration callback"
                    )
            held.add(id(self))
            try:
                yield
            finally:
                held.discard(id(self))

    def _read_chip_startup_grants(self) -> tuple[list[int], set[int]]:
        """Read each ready child's run-slot grant and memory capability from its base frame."""
        grants: list[int] = []
        fixed_memory_chips: set[int] = set()
        for worker_id, shm in enumerate(self._chip_shms):
            buf = shm.buf
            assert buf is not None
            granted_sets, capabilities = _CHIP_STARTUP_FMT.unpack_from(buf, _OFF_PIPELINE_LEASE)
            if not 1 <= granted_sets <= self._mailbox_granted_sets:
                raise RuntimeError(
                    f"chip worker {worker_id} published invalid run-slot grant {granted_sets}; "
                    f"this Worker requested {self._mailbox_granted_sets} slots"
                )
            grants.append(granted_sets)
            if capabilities & _CHIP_FIXED_MEMORY_WINDOWS:
                fixed_memory_chips.add(worker_id)
        return grants, fixed_memory_chips

    @property
    def _automatic_admission_requested(self) -> bool:
        """A local L3 startup root owns the FIFO its chip endpoints report to."""
        return (
            self.level == 3
            and self._topology_parent is None
            and self._is_startup_root
            and self._owned_mpi_launch is None
            and bool(self._config.get("device_ids"))
            and self._config.get("platform") in ("a2a3", "a5")
        )

    @property
    def run_identity_capacity(self) -> int:
        """Upper bound on run identities for this Worker's configuration.

        Available before initialization without touching devices. Adapters may
        use this directory bound to cap their own resource budgets. It is not
        a grant of execution slots, a free-slot count, or a memory reservation:
        native admission still enforces the resources each endpoint can hold.
        """
        # MPI L2 ranks own their slot directories. Their negotiated grant can
        # exceed the L3 bootstrap count without enlarging any local mailbox.
        if self.level == 3 and any(spec.platform in ("a2a3", "a5") for spec in self._mpi_direct_worker_specs):
            return _AUTOMATIC_IDENTITY_DIRECTORY_SETS
        return self._chip_directory_size()

    def _chip_directory_size(self) -> int:
        return _AUTOMATIC_IDENTITY_DIRECTORY_SETS if self._automatic_admission_requested else _BOOTSTRAP_SETS

    def _cleanup_bearing_predecessor(self) -> RunHandle | None:
        """A live handle whose ordered cleanup must finish before admission.

        At most one can be outstanding: graph callbacks are serialized, so a
        run only acquires cleanup-bearing resources while it holds
        ``_submit_mu``, and the next submission waits for it here.
        """
        with self._hierarchical_start_cv:
            for handle in self._accepted_run_handles:
                # `done` answers the native fence, which fires before this
                # run's device-touching cleanup runs — keying on it would admit
                # a successor while that cleanup is still outstanding.
                if handle._resources.requires_ordered_cleanup and not handle._cleanup_published:
                    return handle
        return None

    @staticmethod
    def _validate_map_aliases(args):
        if not args._has_map():
            return
        for i in range(args.tensor_count()):
            if args.transfer(i) != TensorTransfer.MAP:
                continue
            mapped = args.tensor(i)
            for j in range(args.tensor_count()):
                if args.transfer(j) != TensorTransfer.H2D:
                    continue
                copied = args.tensor(j)
                if mapped.buffer.identity != copied.buffer.identity:
                    continue
                readonly = all(args.direction(k) == ArgDirection.IN for k in (i, j))
                if readonly:
                    continue

                def extent(tensor):
                    return get_element_size(tensor.dtype) * (
                        1 + sum((size - 1) * stride for size, stride in zip(tensor.shapes, tensor.strides))
                    )

                if mapped.byte_offset < copied.byte_offset + extent(copied) and copied.byte_offset < (
                    mapped.byte_offset + extent(mapped)
                ):
                    raise ValueError("overlapping H2D/MAP arguments with a writer are unsupported")

    def _snapshot_l2_args(self, args, caller_stream, *, snapshot_only):
        _require_data_args(args)
        sidecar = _remote_sidecar_for(args) if isinstance(args, TaskArgs) else None
        if sidecar is not None and sidecar.domain_contexts:
            raise ValueError("domain context arguments must be bound by the submitting L3")
        assert self._chip_worker is not None
        if self._device_buffer_source is not None:
            self._device_buffer_source._check_context()
        environment = self._chip_worker._execution_environment
        borrowed = environment is not None and environment[4]
        if borrowed and caller_stream is None:
            raise ValueError("borrowed submission requires caller_stream")
        if caller_stream is not None and not snapshot_only:
            self._chip_worker._validate_caller_stream(caller_stream)
        args = _snapshot_local_task_args(TaskArgs() if args is None else args)
        return args, borrowed

    def _prepare_l2_args(
        self,
        callable_id: int,
        args,
        *,
        caller_stream: int | None,
        original_handle: CallableHandle | None = None,
        snapshot_only: bool = False,
        config: CallConfig | None = None,
    ):
        """Bind private operands to a snapshot and roll them back on any preparation failure."""
        args, borrowed = self._snapshot_l2_args(args, caller_stream, snapshot_only=snapshot_only)
        local = None
        try:
            program = None if snapshot_only else self._local_program_for(original_handle)
            if program is not None:
                if not self._has_fixed_memory_windows(0):
                    raise ValueError("this program requires fixed local memory")
                self._require_fixed_memory_live()
                local = _RunLocalMemory(self)
                # Direct root slices may describe multiple fields in one external
                # SRAM window. Include their full byte spans in first-fit before
                # binding graph storage. Admission still checks the bound views.
                with self._fixed_memory_lock:
                    windows = {window.identity for window in self._fixed_windows.values()}
                for i in range(args.tensor_count()):
                    view = args.tensor(i)
                    identity = view.buffer.identity
                    if identity in windows:
                        begin = view.byte_offset
                        end = begin + self._fixed_view_span(view)
                        local.external_ranges.setdefault(identity, []).append((begin, end))
                args = program.bind(local, args, config)
            if borrowed and any(args.transfer(i) == TensorTransfer.H2D for i in range(args.tensor_count())):
                raise ValueError("borrowed submission does not copy HOST tensors to DEVICE")
            _validate_chip_directions(self._callable_registry.get(callable_id), args)
            if borrowed and args._has_map():
                raise ValueError("MAP requires an owning direct L2 Worker context")
            self._validate_map_aliases(args)
            return (*self._reserve_l2_args(callable_id, args, original_handle), local)
        except BaseException:
            if local is not None:
                self._release_run_locals(local)
            raise

    def _reserve_l2_args(self, callable_id, args, original_handle):
        """Reserve call values before native execution or queue handoff."""
        touched = self._identities_in_args(args)
        # Device identity validation and accepted-use publication share free's chip lock.
        # After publication, the touched set refuses free through run finalization, including
        # materialization and a native submit that has not returned yet.
        #
        # Publication also precedes materialization, which is what `release_buffer` reads this
        # dict for: `_materialize_l2_args` populates `self._chip_import_registry`, the very cache
        # `release_buffer` pops. Published any later, a release racing that window would see no
        # entry for a run that has already cached the mapping it is about to drop.
        with contextlib.ExitStack() as reservation:
            device_backed = self._names_device_allocation(args)
            window_ranges = None
            if device_backed:
                reservation.enter_context(self._child_prov_worker_lock(0))
                reservation.enter_context(self._child_prov_lock)
                if self._fixed_windows:
                    window_ranges = {}
                    args = _snapshot_local_task_args(
                        self._bind_fixed_storage_references(args, window_ranges=window_ranges)
                    )
            with self._registry_lock:
                if original_handle is not None:
                    # Slots are reusable; the original live handle, not slot presence,
                    # identifies the callable protected by this reservation.
                    state = self._resolve_handle_locked(original_handle, expected_namespace="LOCAL_CHIP")
                    if state.slot_id != callable_id:
                        raise KeyError("callable identity changed before submission reservation")
                # A WSE kernel may receive a raw address in a scalar. Completion
                # must be known even when this call names no device allocations.
                if self._has_fixed_memory_windows(0):
                    self._require_fixed_memory_live()
                if device_backed and self._run_local_allocations:
                    self._check_run_locals_locked(touched)
                sources = self._attach_source_buffers_locked(args) if device_backed else ()
                self._chip_run_seq += 1
                run_id = self._chip_run_seq
                self._chip_run_touched_identities[run_id] = touched
                if window_ranges:
                    self._chip_window_ranges[run_id] = window_ranges
                self._chip_run_callable_ids[run_id] = callable_id
                if sources:
                    self._chip_source_uses[run_id] = sources
        try:
            registry = self._l2_import_registry()
            if registry.host_mappings is not None:
                registry.host_mappings.acquire(run_id, args)

            chip_args = self._materialize_l2_args(args)
            snapshot = _WseCallArgumentSnapshot if self._config.get("platform") == "wsesim" else _CallArgumentSnapshot
            values = snapshot(chip_args)
            chip_args = values.args
            # A native entry can fail without returning a handle or release proof.
            # The existing safe-use retirement boundary also owns these call values.
            with self._registry_lock:
                self._chip_call_values[run_id] = values
        except BaseException:
            self._discard_l2_reservation(run_id, safe=True)
            raise
        return run_id, args, chip_args, values

    def _forget_l2_use_locked(self, run_id: int) -> None:
        self._chip_run_touched_identities.pop(run_id, None)
        self._chip_window_ranges.pop(run_id, None)
        self._chip_run_callable_ids.pop(run_id, None)

    def _discard_l2_reservation(self, run_id: int, *, safe: bool) -> None:
        """Roll back a call that has not published a RunHandle."""
        with self._registry_lock:
            if not safe:
                self._source_context_failed = True
            self._forget_l2_use_locked(run_id)
        if safe:
            self._release_source_uses(run_id)

    def _accept_l2_run(self, run_id: int, native, handle: RunHandle) -> None:
        handle._completion = native
        with self._registry_lock:
            self._chip_runs[run_id] = native
        with self._hierarchical_start_cv:
            # close() may be waiting for this operation's lease; its drain set
            # must include the accepted run before that lease is released.
            self._accepted_run_handles.add(handle)
            self._hierarchical_start_cv.notify_all()

    def _rollback_unpublished_submission(self, run_id: int, native, handle: PreparedSubmission | None) -> None:
        """Withdraw a prepared submission whose handle never reached the caller.

        The capsule has not left prepare_submission, so the pending token can be
        cancelled and nothing native holds the reservation. If the withdrawal itself
        fails, the root and reservation stay for owner close and the caller still
        receives the publication error.
        """
        try:
            native.cancel()
            native._retire()
            with self._registry_lock:
                self._chip_runs.pop(run_id, None)
            if handle is not None:
                with self._hierarchical_start_cv:
                    self._accepted_run_handles.discard(handle)
                _native_submission_roots.pop(handle, None)
            self._discard_l2_reservation(run_id, safe=True)
        except BaseException:  # noqa: BLE001
            pass

    def _retire_native_submission(self, handle: PreparedSubmission) -> None:
        """Release Python roots only after native retirement succeeds."""
        handle._native_submission._retire()
        _native_submission_roots.pop(handle, None)

    def _claim_framework_observation(
        self,
        handle: PreparedSubmission,
        stream_owner: object,
        binding_identity: tuple[int, int, int, int],
        resolve_stream: Callable[[], int],
    ) -> None:
        if not callable(resolve_stream) or stream_owner is None:
            raise ValueError("framework observation requires its original stream owner and resolver")
        identity = tuple(operator.index(value) for value in binding_identity)
        if len(identity) != 4 or any(value < 0 for value in identity):
            raise ValueError("framework stream identity must contain four nonnegative integers")
        environment = self._chip_worker._execution_environment if self._chip_worker is not None else None
        if (
            environment is None
            or not environment[4]
            or identity[:2] != (environment[2], environment[3])
            or identity[3] != handle._framework_caller_stream
            or operator.index(resolve_stream()) != identity[3]
        ):
            raise ExecutionContextRefused("framework stream identity no longer matches its borrowed context")
        with self._registry_lock:
            previous = self._framework_observation_roots.get(identity)
            if previous is not None and previous[0] is not stream_owner:
                raise ExecutionContextRefused("framework stream identity belongs to another stream owner")
            try:
                self._framework_observation_roots[identity] = (stream_owner, resolve_stream)
                handle._framework_binding_identity = identity
                handle._framework_claimed = True
                handle._native_submission._claim_framework()
            except BaseException:
                handle._framework_claimed = handle._native_submission._framework_claimed
                if not handle._framework_claimed:
                    if previous is None:
                        self._framework_observation_roots.pop(identity, None)
                    else:
                        self._framework_observation_roots[identity] = previous
                raise

    def _finish_framework_submission(self, handle: PreparedSubmission) -> None:
        """Commit source cleanup before discarding the per-call ownership record."""
        if handle._framework_source_release_unknown:
            assert handle._error is not None
            raise handle._error
        run_id = handle._run_id
        assert run_id is not None
        with self._registry_lock:
            identities = self._chip_source_uses.get(run_id, ())
        if identities:
            assert self._device_buffer_source is not None
            try:
                self._device_buffer_source.release(identities)
                with self._registry_lock:
                    self._chip_source_uses.pop(run_id, None)
            except BaseException as exc:  # noqa: BLE001
                # This source returns no per-identity receipt: even an ordinary
                # exception may follow an earlier decrement in the same loop.
                # Preserve all roots and never replay an ambiguous decrement.
                if handle._error is None:
                    handle._error = exc
                handle._framework_source_release_unknown = True
                raise handle._error
        # Host release is idempotent by run id. A retry keeps the run records
        # but cannot repeat a Device-source decrement already committed above.
        registry = self._chip_import_registry
        if registry is not None and registry.host_mappings is not None:
            registry.host_mappings.release(run_id)
        handle._native_submission._retire()
        # No fallible source release remains after removing these records.
        with self._registry_lock:
            self._chip_source_uses.pop(run_id, None)
            self._chip_call_values.pop(run_id, None)
            self._chip_runs.pop(run_id, None)
            self._forget_l2_use_locked(run_id)
        with self._hierarchical_start_cv:
            handle._cleanup_published = True
            self._accepted_run_handles.discard(handle)
            self._hierarchical_start_cv.notify_all()
        handle._publish_terminal(handle._error)
        _native_submission_roots.pop(handle, None)

    def _observe_framework_submissions(self) -> None:
        """Observe original bindings, retaining active or unproven roots and the first error."""
        with self._registry_lock:
            roots = tuple(self._framework_observation_roots.items())
            if not roots:
                if self._framework_observation_error is not None:
                    raise self._framework_observation_error
                return
            active_before = {
                item._framework_binding_identity
                for item in tuple(_native_submission_roots)
                if item._worker is self and item._framework_claimed and not item._terminal
            }
        try:
            environment = self._chip_worker._execution_environment if self._chip_worker is not None else None
            for identity, (_, resolve_stream) in roots:
                if (
                    environment is None
                    or identity[:2] != (environment[2], environment[3])
                    or operator.index(resolve_stream()) != identity[3]
                ):
                    raise ExecutionContextRefused("framework original stream mapping changed before observation")
            assert self._chip_worker is not None
            rc, all_observed = self._chip_worker._observe_framework_submissions()
            if all_observed:
                # This is binding-debt proof only, never proof for active tokens.
                with self._registry_lock:
                    for identity, root in roots:
                        # An earlier active ticket may transfer after the native
                        # observation, and a new claim installs a fresh root tuple.
                        if identity not in active_before and self._framework_observation_roots.get(identity) is root:
                            self._framework_observation_roots.pop(identity, None)
            if rc != 0:
                raise RuntimeError(f"framework original stream observation failed: {rc}")
        except BaseException as exc:  # noqa: BLE001
            if self._framework_observation_error is None:
                self._framework_observation_error = exc
            raise self._framework_observation_error
        if self._framework_observation_error is not None:
            raise self._framework_observation_error

    def _submit_l2_locked(
        self,
        callable_id: int,
        args,
        cfg: CallConfig,
        *,
        caller_stream: int | None = None,
        original_handle: CallableHandle | None = None,
        peer_cancel=None,
        defer_launch: bool = False,
        before_l2_launch: _L2LaunchHook | None = None,
    ) -> RunHandle:
        """Submit through the existing lane admission and completion authority."""
        run_id, args, chip_args, values, local = self._prepare_l2_args(
            callable_id, args, caller_stream=caller_stream, original_handle=original_handle, config=cfg
        )
        assert self._chip_worker is not None
        submit_options = {} if caller_stream is None else {"caller_stream": caller_stream}
        if peer_cancel is not None:
            submit_options["peer_cancel"] = peer_cancel
        if defer_launch:
            submit_options["defer_launch"] = True
        launching = False
        try:
            if before_l2_launch is not None:
                # The reservation pins the callable and arguments without holding registry locks.
                before_l2_launch(self._chip_run_touched_identities[run_id], self._chip_window_ranges.get(run_id, {}))
            launching = True
            native = self._chip_worker._submit_chip_run_direct(callable_id, chip_args, cfg, **submit_options)
        except BaseException as error:
            # Arbitrary native failures carry no proof that source uses ended.
            safe = not launching or isinstance(error, RunPreparationRefused)
            self._discard_l2_reservation(run_id, safe=safe)
            if local is not None and safe:
                self._release_run_locals(local)
            raise
        handle = RunHandle(self, run_id, (callable_id, args, cfg, chip_args, values))
        handle._resources.local_memory = local
        self._accept_l2_run(run_id, native, handle)
        return handle

    def _chip_run_for(self, run_id: int) -> Any | None:
        return self._chip_runs.get(run_id)

    def _prepare_l3_host_args(self, args):
        host_args = TaskArgs() if args is None else args
        has_map = host_args._has_map()
        if self.level == 3 and self._mpi_direct_worker_ids:
            if not has_map:
                return host_args, None, []
            session = self._mpi_direct_session
            if session is None or not any(
                session.topology.supports_host_map(spec) for spec in self._mpi_direct_worker_specs
            ):
                raise ValueError("Direct MPI MAP requires a same-host A3 or A5 chip target with TMR")
            # MPI pins outer MAP inputs for the Run. Only actual child submissions
            # select a target and register a device mapping on its L2.
            maps = [
                host_args.tensor(i).buffer
                for i in range(host_args.tensor_count())
                if host_args.transfer(i) == TensorTransfer.MAP
            ]
            return host_args, None, maps
        mappings = self._l3_host_mappings() if has_map or self._host_buffers is not None else self._host_group_mappings
        return host_args, mappings, []

    def _acquire_l3_host_args(self, run_id, resources, host_args, mappings, mpi_maps):
        if self._fork_builtins:
            with self._registry_lock:
                self._pin_fork_args_locked(host_args, resources)
        if mpi_maps:
            with self._registry_lock:
                for descriptor in mpi_maps:
                    if descriptor.backend_kind != BackendKind.SHARED_FD_SLICE:
                        raise ValueError("Direct MPI MAP requires a shared Host FD")
                    self._pin_mpi_host_view_locked(descriptor, resources)
        elif mappings is not None:
            resources.retained_host_run_id = run_id
            mappings.acquire(run_id, host_args)
            resources.touched_identities.update(
                host_args.tensor(i).buffer.identity for i in range(host_args.tensor_count())
            )

    def _cancel_graph_submission(self, task, failure_text: str) -> BaseException | None:
        """Return a cancellation error unless the native run can be finalized."""
        assert self._orch is not None
        cancellation_error: BaseException | None = None
        for _ in range(_RUN_CANCELLATION_ATTEMPTS):
            try:
                self._orch._fail_run_submission(task.id, failure_text)
            except BaseException as exc:  # noqa: BLE001
                cancellation_error = exc
            else:
                return None

        # A cancellation call can raise after the native run became terminal.
        # Only positive fence evidence allows normal finalization in that case.
        try:
            if self._orch._run_done(task):
                return None
        except BaseException:  # noqa: BLE001 - retain ownership and preserve the graph failure
            pass
        return cancellation_error

    def _root_orchestration(self, handle: CallableHandle) -> Callable:
        with self._registry_lock:
            self._resolve_handle_locked(handle)
            registration = self._scoped_handles.get(handle._handle_id)
            if registration is None or registration.entry is None:
                raise TypeError("expected an orchestration registered for this root Worker")
            return registration.entry

    def _submit_l3_locked(
        self,
        callable,
        args,
        cfg: CallConfig,
        *,
        success_predecessor: RunHandle | None = None,
        completion_callback: Callable[[BaseException | None], None] | None = None,
        failed_completion: list[BaseException | None] | None = None,
    ) -> RunHandle:
        prepare_start = time.monotonic_ns() if _host_spans_active() else 0
        graph_end_ns = 0
        entry = callable if isinstance(callable, CallableHandle) else None
        if entry is not None:
            callable = self._root_orchestration(entry)
        host_args, mappings, mpi_maps = self._prepare_l3_host_args(args)
        assert self._orch is not None
        assert self._worker is not None
        if getattr(cfg, "output_prefix", ""):
            _bind_host_log_session_directory()
        if success_predecessor is not None and success_predecessor.finalized and success_predecessor._error is None:
            success_predecessor = None
        callback_thread = _CompletionCallbackThread() if completion_callback is not None else None
        task = (
            self._orch._begin_run(True, True, success_predecessor._completion_callback_thread)
            if success_predecessor is not None
            else self._orch._begin_run()
        )
        if task is None:
            raise _HeldFifoFull
        run_id = task.id
        resources = _RunResources()
        handle = RunHandle(self, run_id, (callable, args, cfg), resources, completion=task)
        handle._completion_callback = completion_callback
        handle._completion_callback_thread = callback_thread
        with self._hierarchical_start_cv:
            self._accepted_run_handles.add(handle)
            self._hierarchical_start_cv.notify_all()

        scope_open = False
        self._building_run_resources = resources
        try:
            if entry is not None:
                # Admission can race with unregister. Recheck the exact acquisition
                # after publishing the run and before executing application code.
                self._retain_task_callable(entry)
            self._retain_native_domains(resources)
            retain_root_arguments(self, args)
            self._acquire_l3_host_args(run_id, resources, host_args, mappings, mpi_maps)
            self._orch._scope_begin()
            scope_open = True
            with _callback_run(run_id, self, host_args), contextlib.ExitStack() as domain_uses:
                domain_uses.callback(self._use_domains_for_identities, resources.touched_identities)
                handle._parent_task = bind_parent_run(self, self._orch, run_id)
                resources.parent_dispatch = handle._parent_task is not None
                if prepare_start:
                    _trace_work(f"{self._host_span_prefix}.prepare_run", prepare_start, run_id)
                    graph_start_ns = time.monotonic_ns()
                    try:
                        result = callable(self._orch, args, cfg)
                    finally:
                        graph_end_ns = time.monotonic_ns()
                        _emit_host_span(
                            f"{self._host_span_prefix}.graph_build",
                            run_id,
                            0,
                            0,
                            graph_start_ns,
                            graph_end_ns - graph_start_ns,
                            f"run_id={run_id} role=facade hz=L{self.level}_Worker hn=Orchestrator",
                        )
                else:
                    result = callable(self._orch, args, cfg)
                check_callback_result(result, "orchestration callback")
            if self._delegated_session_fatal is not None:
                raise RuntimeError(
                    "Worker.submit: delegated-region session is fatal and no further work is admitted"
                ) from self._delegated_session_fatal
            scope_open = False
            self._orch._scope_end()
            self._seal_comm_resources(run_id, resources)
            self._orch._close_run_submission(run_id)
        except BaseException as e:
            try:
                if scope_open:
                    scope_open = False
                    self._orch._scope_end()
            finally:
                failure_text = _format_exc("orchestration", e)
                cancellation_error = self._cancel_graph_submission(task, failure_text)

                # Graph-construction failures remain synchronous, but any
                # tasks already submitted still own their resources until
                # either the run fence fires or whole-tree teardown reclaims an
                # unsettled cancellation.
                self._building_run_resources = None
                # Capture the cleanup result under the serializer. The caller
                # invokes the user callback after releasing it.
                handle._completion_callback = (
                    completion_callback if failed_completion is None else failed_completion.append
                )
                if cancellation_error is None:
                    # Native cancellation detaches every still-open scope of the serialized builder.
                    self._orch._heap_scopes.clear()
                    handle._wait_for_serialization()
                else:
                    self._abandon_unsettled_run(
                        handle,
                        "Worker.submit(): native cancellation did not settle after its bounded retry; "
                        "the run fence is nonterminal and no further work is admitted",
                        cancellation_error,
                    )
            raise
        finally:
            self._building_run_resources = None
        self._attach_success_predecessor(handle, success_predecessor)
        handle._in_hierarchical_fifo = True
        _trace_work(f"{self._host_span_prefix}.close_submission", graph_end_ns, run_id)
        return handle

    def _held_runs_through(self, run_id: int | None = None) -> list[RunHandle]:
        # Run IDs follow submission order. Only explicit success holds need
        # Python progress before a later native wait. Their callbacks may
        # retire handles and must run outside the lifecycle lock.
        with self._hierarchical_start_cv:
            held = {
                current: handle
                for handle in self._accepted_run_handles
                if handle._success_predecessor is not None
                and (current := handle._run_id) is not None
                and (run_id is None or current <= run_id)
            }
        return [held[current] for current in sorted(held)]

    def _attach_success_predecessor(self, handle: RunHandle, predecessor: RunHandle | None) -> None:
        if predecessor is None:
            return
        handle._success_predecessor = predecessor
        run_id = handle._run_id
        assert run_id is not None
        with predecessor._cv:
            terminal = predecessor._terminal
            if not terminal:
                predecessor._success_successors.append(run_id)
        if terminal:
            self._resolve_held_run(run_id, predecessor._error is None)

    def _resolve_held_run(self, run_id: int, success: bool) -> None:
        # Close checks this same accepted set before tearing down the tree.
        # Keep the check and native resolution together. A stale snapshot can
        # reach here after another waiter has retired the last accepted run.
        with self._hierarchical_start_cv:
            orch = self._orch
            if orch is not None and self._accepted_run_handles:
                orch._resolve_held_run(run_id, success)

    def _invoke_completion_callback(self, callback, error: BaseException | None) -> None:
        tid = threading.get_ident()
        self._run_finalization_depth[tid] = self._run_finalization_depth.get(tid, 0) + 1
        try:
            result = callback(error)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError("completion_callback returned an awaitable")
        finally:
            depth = self._run_finalization_depth.get(tid, 0) - 1
            if depth <= 0:
                self._run_finalization_depth.pop(tid, None)
            else:
                self._run_finalization_depth[tid] = depth

    def _complete_outer_callback(self, handle: RunHandle) -> None:
        # close() must see the handle until its outer copyback/cleanup returns.
        with self._hierarchical_start_cv:
            self._publish_cleanup_locked(handle)

    def _publish_cleanup_locked(self, handle: RunHandle) -> None:
        handle._cleanup_published = True
        self._accepted_run_handles.discard(handle)
        self._hierarchical_start_cv.notify_all()

    def wait_any(self, handles: Sequence[RunHandle], timeout: float | None = None) -> RunHandle | None:
        """Wait for any hierarchical native terminal; call result() to finish cleanup.

        Include the pending success predecessor if a held run blocks every
        selected run. Observation alone cannot finalize that predecessor.
        A wake or cancellation returns None so a single completion consumer can
        rebuild its handle snapshot or stop. wake_wait_any is sticky until consumed.
        """
        deadline = RunHandle._deadline(timeout)
        if self.level == 2:
            raise ValueError("wait_any requires a hierarchical Worker")
        selected = tuple(handles)
        by_id = {}
        for handle in selected:
            if not isinstance(handle, RunHandle) or handle._worker is not self:
                raise ValueError("wait_any handles must belong to this Worker")
            with handle._cv:
                if handle._terminal:
                    return handle
                if handle._run_id is not None:
                    by_id[handle._run_id] = handle
        if by_id:
            for held in self._held_runs_through(min(by_id)):
                predecessor = held._success_predecessor
                if predecessor is None or predecessor.finalized:
                    continue
                callback_thread = predecessor._completion_callback_thread
                if callback_thread is not None and callback_thread.is_current:
                    raise RuntimeError("Worker.wait_any() cannot wait for a run held by this completion callback")
                raise ValueError("wait_any must include the pending success predecessor blocking the selected runs")
        # close first cancels this wait, then drains its operation lease before
        # destroying the native Worker/Orchestrator referenced by the call.
        with self._operation_lease("wait_any", requires_execution_context=False, completion_observation=True):
            orch = self._orch
            if orch is None:
                return None
            remaining = -1.0 if deadline is None else max(0.0, deadline - _monotonic())
            ready = orch._wait_any_run(list(by_id), remaining)
        return by_id.get(ready)

    def wake_wait_any(self) -> None:
        """Wake the single completion consumer, including a not-yet-entered wait."""
        orch = self._orch
        if orch is not None:
            orch._wake_wait_any()

    def cancel_wait_any(self) -> None:
        """Permanently cancel completion observation waits; running work is unchanged."""
        orch = self._orch
        if orch is not None:
            orch._cancel_wait_any()

    def _run_handle_done(self, task) -> bool:
        if self.level == 2:
            return task.done()
        assert self._orch is not None
        return self._orch._run_done(task)

    def _wait_run_handle(self, task, timeout: float | None) -> bool:
        try:
            if self.level == 2:
                # The chip binding uses a negative timeout for an unbounded wait.
                return task.wait(-1.0 if timeout is None else max(0.0, timeout))
            assert self._orch is not None
            if timeout is None:
                self._orch._wait_run(task)
                return True
            return self._orch._wait_run_for(task, timeout)
        finally:
            del task

    def _wait_run_handle_accepted(self, task) -> None:
        assert self._orch is not None
        self._orch._wait_run_accepted(task)

    def _finalize_run_handle(
        self,
        handle: RunHandle,
        run_id: int,
        native_error: BaseException | None,
        *,
        _after_step: Any | None = None,
    ) -> BaseException | None:
        """Run fence-owned cleanup exactly once and return the cached result."""
        tid = threading.get_ident()
        self._run_finalization_depth[tid] = self._run_finalization_depth.get(tid, 0) + 1
        try:
            return self._finalize_run_handle_unlocked(handle, run_id, native_error, _after_step=_after_step)
        finally:
            depth = self._run_finalization_depth.get(tid, 0) - 1
            if depth <= 0:
                self._run_finalization_depth.pop(tid, None)
            else:
                self._run_finalization_depth[tid] = depth

    def _retire_l2_resources(self, handle, run_id, native_error):
        """Release accepted uses only after the lane has proved completion."""
        with self._registry_lock:
            self._forget_l2_use_locked(run_id)
        self._release_source_uses(run_id)
        if handle._resources.local_memory is not None:
            local = handle._resources.local_memory
            handle._resources.local_memory = None
            try:
                self._release_run_locals(local, success=native_error is None)
            except BaseException as error:
                if native_error is None:
                    native_error = error
        if isinstance(handle, PreparedSubmission):
            self._retire_native_submission(handle)
        return native_error

    def _run_cleanup_cursor(
        self,
        resources: _RunResources,
        run_id: int,
        orch: Orchestrator | None,
        native_error: BaseException | None,
        l2_draining: bool,
    ) -> _RunFinalizationCursor:
        """Build one-shot cleanup in ownership order after the execution fence."""

        def _release_native_run() -> None:
            if orch is None:
                raise RuntimeError("RunHandle cleanup lost its native Orchestrator")
            orch._release_run(run_id)

        def _release_host_mapping_uses() -> None:
            if self._host_group_mappings is not None:
                self._host_group_mappings.release(run_id)
            resources.retained_host_run_id = None
            resources.release_mpi_host_backings()

        steps: list[tuple[str, Any]] = []
        if native_error is not None:
            steps.append(("endpoint_poison", lambda: self._poison_run_endpoint(native_error, resources, l2_draining)))
        if resources.remote_slot_refs:
            steps.append(("remote_slot_refs", lambda: self._release_active_remote_slot_refs(resources)))
        # Releasing this run's claims can unblock frees from earlier runs.
        steps.append(("remote_frees", self._flush_pending_remote_frees))
        steps.append(("region_instances", lambda: self._region_instance_registry.cleanup_run(resources)))
        if resources.worker_chip_orch_comm_host_buffers:
            steps.append(("worker_chip_host_buffers", resources.worker_chip_orch_comm_host_buffers.clear))
        # Only releases can arrive after the fence. Retirement below always
        # claims late requests, including those enqueued by an earlier step.
        with resources.domain_lock:
            sweep_domains = bool(
                resources.live_domains
                or resources.live_global_domains
                or resources.pending_release_domains
                or resources.pending_release_global_domains
            )
        if sweep_domains:
            steps.extend(
                (
                    (
                        "pending_global_domains",
                        lambda: self._execute_pending_global_domain_releases(resources),
                    ),
                    (
                        "live_global_domains",
                        lambda: self._release_all_live_global_domains(
                            resources,
                            include_retained=native_error is not None,
                        ),
                    ),
                    ("pending_domains", lambda: self._execute_pending_domain_releases(resources)),
                    (
                        "live_domains",
                        lambda: self._release_all_live_domains(resources, include_retained=native_error is not None),
                    ),
                )
            )
        steps.append(("retire_domains", lambda: self._retire_run_domains(resources)))
        steps.append(("native_run", _release_native_run))
        if resources.retained_host_run_id is not None or resources.mpi_host_views:
            steps.append(("host_mapping_uses", _release_host_mapping_uses))
        return _RunFinalizationCursor(steps=tuple(steps))

    def _finalize_run_handle_unlocked(  # noqa: PLR0912 -- one extra branch for the L2 pop-under-lock guard
        self,
        handle: RunHandle,
        run_id: int,
        native_error: BaseException | None,
        *,
        _after_step: Any | None = None,
    ) -> BaseException | None:
        # Only direct L2 registers chip runs. Claim the entry under the
        # registry lock so concurrent close cannot claim it a second time.
        chip_run = None
        if self.level == 2:
            with self._registry_lock:
                chip_run = self._chip_runs.pop(run_id, None)
        if chip_run is not None:
            prepared = isinstance(handle, PreparedSubmission)
            # A failed run ends its native uses only with the lane's recovery proof
            # (native context destroyed and caller last use proven). Without it, the
            # touched identities, callable use and source uses stay until owner close.
            safe = (
                native_error is None
                or isinstance(native_error, RunPreparationRefused)
                or not chip_run._owner_recovery_required
            )
            if safe:
                native_error = self._retire_l2_resources(handle, run_id, native_error)
            else:
                with self._registry_lock:
                    self._source_context_failed = True
            handle._cache_finalization_error(native_error)
            recovery_required = not safe and (prepared or chip_run.lane_poisoned)
            if recovery_required:
                assert native_error is not None
                self._publish_abandoned_run(handle, native_error)
                return native_error
            with self._hierarchical_start_cv:
                handle._cleanup_published = True
                self._accepted_run_handles.discard(handle)
                self._hierarchical_start_cv.notify_all()
            return native_error

        # Two different failures, deliberately not merged. A task that failed is
        # this run's business and says nothing about the worker; a cleanup that
        # failed leaves collective device state nobody can describe, and poisons
        # the worker. Reporting a task failure as a cleanup failure would
        # permanently poison a worker whose cleanup was fine.
        cursor: _RunFinalizationCursor | None = None
        outer_error: BaseException | None = None
        try:
            resources = handle._resources
            orch = self._orch
            # Capture the validated child status before releasing or abandoning the native Run.
            l2_draining = (
                native_error is not None
                and orch is not None
                and self._mpi_direct_session is not None
                and orch._run_l2_draining(run_id)
            )
            if l2_draining and handle._parent_task is not None:
                handle._parent_task.l2_draining = True
            # Constructing the native diagnostic can itself fail. Its type cannot
            # establish that this run has retired or that its mappings can be freed.
            if native_error is not None and orch is not None and orch._run_cancel_cleanup_failed(run_id):
                handle._cache_finalization_error(native_error)
                self._publish_abandoned_run(handle, native_error)
                return native_error
            try:
                self._stop_run_ccu_domains(resources, native_error)
            except BaseException:
                # This is a release barrier, not an independent cursor action:
                # every peer window and run keepalive survives until close retries it.
                assert native_error is not None
                handle._cache_finalization_error(native_error)
                self._publish_abandoned_run(handle, native_error)
                return native_error

            # Another run may reclaim a shared window as soon as this flag is visible.
            resources.domains_fenced = True

            cursor = self._run_cleanup_cursor(resources, run_id, orch, native_error, l2_draining)
            cursor.drain(_after_step)
        except BaseException as exc:  # noqa: BLE001
            # Any escape outside a committed cursor edge has ambiguous cleanup
            # ownership. Native teardown is its only safe reclamation boundary.
            outer_error = exc
            if cursor is not None:
                cursor.remember_boundary_error(exc)
                cursor.incomplete = True

        cleanup_error = None if cursor is None else cursor.cleanup_error
        deferred_error = None if cursor is None else cursor.deferred_error
        deferred_interrupt = None if cursor is None else cursor.deferred_interrupt
        boundary_error = outer_error if cursor is None else cursor.boundary_error
        incomplete = cursor is None or cursor.incomplete or not cursor.exhausted
        abandonment_error: RuntimeError | None = None
        if incomplete:
            abandonment_error = RuntimeError(
                "RunHandle finalization stopped at an ambiguous cleanup boundary; the run is retained until "
                "whole-tree teardown and no further work is admitted"
            )
            abandonment_error.__cause__ = (
                boundary_error
                if boundary_error is not None
                else (cleanup_error or deferred_interrupt or deferred_error)
            )

        # Poison/cleanup publication precedes accepted-set removal under the
        # same lifecycle lock. A successor therefore sees either the accepted
        # predecessor or the sticky poison, including the conservative path
        # whose keepalives stay owned until native teardown succeeds.
        while True:
            try:
                if native_error is not None:
                    result = native_error
                elif cleanup_error is not None:
                    result = cleanup_error
                elif boundary_error is not None:
                    result = boundary_error
                elif abandonment_error is not None:
                    result = abandonment_error
                elif deferred_interrupt is not None:
                    result = deferred_interrupt
                else:
                    result = deferred_error
                handle._cache_finalization_error(result)
                with self._hierarchical_start_cv:
                    if incomplete:
                        assert abandonment_error is not None
                        if self._ordered_cleanup_error is None:
                            self._ordered_cleanup_error = abandonment_error
                        handle._finalization_abandoned = True
                        if handle not in self._abandoned_run_handles:
                            self._abandoned_run_handles.append(handle)
                    elif cleanup_error is not None and self._ordered_cleanup_error is None:
                        self._ordered_cleanup_error = cleanup_error
                    if handle._completion_callback is None:
                        self._publish_cleanup_locked(handle)
                break
            except BaseException as exc:  # noqa: BLE001, PERF203
                if boundary_error is None:
                    boundary_error = exc
        # Precedence: the run's own failure is what its waiters came for. A
        # cleanup failure is reported when the run itself succeeded, since it is
        # the reason the worker is now shut.
        return handle._finalization_error

    def _materialize_l2_args(self, args) -> Any:
        """Resolve an L2 leaf's tensor args to a chip-POD blob in this process.

        The user builds args as ``TaskArgs`` (``Tensor``) at every level; an L2 leaf is the consumer of
        its own args, so it does exactly what a chip child does — resolve each ref's embedded descriptor
        to a local base (map-once, cached in ``_chip_import_registry``) and build the chip blob the
        runtime reads — only without a mailbox, since the args are already in this process.

        ``args`` is a ``TaskArgs`` or ``None`` (no args). The chip-only POD
        ``ChipStorageTaskArgs`` is not accepted here; this boundary requires address-free ``TaskArgs``.
        """
        registry = self._l2_import_registry()
        return _materialize_chip_task_args(
            TaskArgs() if args is None else args, registry, wse=self._config.get("platform") == "wsesim"
        )

    def _run_l2_materialized(self, callable_id: int, args, cfg) -> None:
        """Materialize an L2 leaf's tensor args and run the kernel to completion."""
        if args is not None and args._has_map():
            raise ValueError("MAP requires Worker.run/submit lifetime reservations")
        _validate_chip_directions(self._callable_registry.get(callable_id), TaskArgs() if args is None else args)
        chip_args = self._materialize_l2_args(args)
        assert self._chip_worker is not None
        self._chip_worker.run_materialized(callable_id, chip_args, cfg)

    @property
    def aicpu_dlopen_count(self) -> int:
        """L2 only: number of distinct callable identities the AICPU has dlopened for.

        Used by tests to assert that ``register`` + repeated ``run(handle)``
        calls do not retrigger the AICPU dlopen for an already-seen identity.
        Returns 0 on non-L2 workers.
        """
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.aicpu_dlopen_count

    @property
    def host_dlopen_count(self) -> int:
        """L2 only: number of host-side orch SO dlopens (hbg variants).

        Mirrors ``aicpu_dlopen_count`` for the host_build_graph path. Returns
        0 on non-L2 workers or device-orch variants (trb).
        """
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.host_dlopen_count

    @property
    def run_stream_set_create_count(self) -> int:
        """Cumulative successful AICore stream creations in the L2 runner's pool.

        On A2/A3 and A5, joinable Program runs can retain exclusive stream
        pairs through result observation. Each new pair or replacement of
        a stale or retired AICore stream adds one. Reuse and bootstrap
        streams do not count. Non-L2 workers and simulation report zero.
        """
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.run_stream_set_create_count

    @property
    def scheduler_runtime_mode(self) -> int:
        """L2 only: which device-side scheduler the most recent bind selected.

        A5 ``host_build_graph`` publishes 5 for its AICore calendar.
        A zero value means this runtime has not published a scheduler mode.
        Pair it with `scheduler_mode_publish_count` to identify a fresh
        publication.
        """
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.scheduler_runtime_mode

    @property
    def scheduler_mode_publish_count(self) -> int:
        """L2 only: how many binds have published a scheduler selection."""
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.scheduler_mode_publish_count

    @property
    def unobserved_completed_run_count(self) -> int:
        """L2 only: recorded-complete calls whose result is not yet delivered.

        Each call retains its native carrier until finalization releases it.
        A retired call can return its execution slot while the caller still
        holds the handle, so this count can exceed the pipeline depth.
        The count includes calls undergoing finalization. It only includes
        completions already recorded by a poll or wait.
        """
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.unobserved_completed_run_count

    @property
    def unobserved_completed_run_high_water(self) -> int:
        """L2 only: the largest `unobserved_completed_run_count` sampled.

        Sampled when the backlog is counted -- every run preparation and every
        read of either property -- so a backlog that grows and drains entirely
        between two samples is not recorded. Monotonic, which is what makes it
        readable after a drain that has already emptied the live count.
        """
        if self.level != 2 or self._chip_worker is None:
            return 0
        return self._chip_worker.unobserved_completed_run_high_water

    # ------------------------------------------------------------------
    # close
    # ------------------------------------------------------------------

    def _has_native_tree(self) -> bool:
        """A device-bound native object (ChipWorker / _Worker) is live."""
        return self._worker is not None or self._chip_worker is not None

    def _has_live_resources(self) -> bool:
        """Any teardown-owned resource is still present. Covers the native tree,
        child pids/shms, Worker-Chip regions, live CommDomains, host buffers, and
        pending remote frees/import-releases."""
        return (
            self._has_native_tree()
            or self._comm_generation is not None
            or bool(self._sub_pids or self._chip_pids or self._next_level_pids)
            or bool(self._sub_shms or self._chip_shms or self._next_level_shms)
            or bool(self._region_instance_registry._instances)
            or bool(self._live_domains)
            or bool(self._live_global_domains)
            or bool(self._global_node_domains)
            or bool(self._pending_remote_buffer_frees or self._pending_remote_import_releases)
            or not self._cleanup_journal.empty
        )

    def _describe_live_resources(self) -> str:
        """One-line inventory of the resource categories still present, for the
        terminal-close error synthesized when teardown leaves a residual."""
        parts: list[str] = []
        if self._has_native_tree():
            parts.append("native tree")
        n_pids = len(self._sub_pids) + len(self._chip_pids) + len(self._next_level_pids)
        if n_pids:
            parts.append(f"{n_pids} child pid(s)")
        n_shms = len(self._sub_shms) + len(self._chip_shms) + len(self._next_level_shms)
        if n_shms:
            parts.append(f"{n_shms} child shm(s)")
        n_instances = len(self._region_instance_registry._instances)
        if n_instances:
            parts.append(f"{n_instances} region instance(s)")
        if self._live_domains:
            parts.append(f"{len(self._live_domains)} comm domain(s)")
        if self._live_global_domains:
            parts.append(f"{len(self._live_global_domains)} global comm domain(s)")
        if self._global_node_domains:
            parts.append(f"{len(self._global_node_domains)} imported global comm domain(s)")
        n_remote = len(self._pending_remote_buffer_frees) + len(self._pending_remote_import_releases)
        if n_remote:
            parts.append(f"{n_remote} pending remote free(s)")
        if not self._cleanup_journal.empty:
            parts.append(f"{len(self._cleanup_journal)} cleanup journal item(s)")
        return ", ".join(parts) if parts else "(none)"

    def close(self) -> None:
        """Release this worker's resources. Publicly terminal and retryable.

        A permanent commitment, not a reversible attempt: CLOSED is published
        atomically and never reverts to READY. Local Host import cleanup can
        continue until teardown. Put the call in a ``finally`` — a worker that is
        never closed keeps its device held.

        - Reentrant ``close()`` from inside a leased operation is rejected.
        - Live Host-domain CPU exports reject close with ``BufferError`` before
          the claim. Drop arrays and release memoryviews, then retry. If an
          admitted run leaves a live export during drain, teardown is deferred
          and close remains retryable with the worker CLOSED.
        - ``close()`` during an in-progress ``init()`` on another thread
          cooperatively cancels it: the init epoch unwinds and this call
          proceeds to teardown. Cancellation is observed only at cooperative
          points, so an init blocked inside a native segment is not
          interrupted — this call raises after
          ``_CLOSE_CANCEL_UNWIND_TIMEOUT_S`` rather than blocking forever.
          Closing from the init-owner thread itself is rejected.
        - A concurrent ``close()`` joins the in-flight attempt and observes its
          result; teardown never runs twice at once.
        - A later ``close()`` retries journaled teardown debt. The journal keeps
          each resource until its native free succeeds and preserves the child
          pid/mailbox pair until ``waitpid`` proves the child is gone.
        - Native teardown runs on the ``init()``-owner thread, being device-bound.
        """
        outcome = self._close_impl()
        if outcome.error is not None:
            raise outcome.error

    def _close_framework(self) -> BaseException | None:
        """Return the original error only after this exact close outcome proves cleanup."""
        outcome = self._close_impl()
        if not outcome.cleanup_complete:
            if outcome.error is not None:
                raise outcome.error
            raise RuntimeError("Worker framework cleanup remains unconfirmed")
        return outcome.error

    def _close_impl(self) -> _CloseOutcome:  # noqa: PLR0912, PLR0915 -- one owner linearizes close, drain, teardown and immutable publication
        # close() is a permanent commitment against a resource, not a reversible
        # attempt: CLOSED fences new work and never reverts to READY. Contract:
        #   - reentrant close() (from inside a leased op) is rejected;
        #   - close() while init() is INITIALIZING latches a cancel token and
        #     waits (bounded) for the init thread to unwind the epoch;
        #     closing from the init-owner thread is rejected;
        #   - a concurrent close() joins the in-flight attempt and observes its
        #     result; the same worker's teardown never runs twice at once;
        #   - CLOSED remains absorbing, while journaled teardown debt may be
        #     re-driven by a later close(); a tree with a live op is never torn
        #     down;
        #   - native teardown runs only on the init-owner thread (device-bound).
        # `attempt` is None until the claim installs it. The pre-claim checks
        # raise/return before that, so the finally skips completion for them. From
        # the claim on, the attempt is completed in an innermost resilient finally
        # by one immutable outcome-reference publication followed by a locked
        # `notify_all()`. Every fallible step —
        # drain, teardown, residual synthesis, registry detach — runs before it
        # and folds its error into `result`. `done` is set BEFORE the CV acquire,
        # so an async BaseException in the (interruptible) acquire or the notify
        # cannot strand a joiner — the joiner's bounded re-check recovers a
        # skipped notify. A pre-publication interruption becomes that immutable
        # outcome's error; an interruption after publication cannot retract it.
        deferred_native_cleanup_error: RuntimeError | None = None
        attempt: _CloseAttempt | None = None
        result: BaseException | None = None
        deferred_run_interrupt: BaseException | None = None
        deferred_run_error: CommTeardownDeferred | None = None
        deferred_teardown_exc: BaseException | None = None
        published: _CloseOutcome | None = None
        teardown_tree = False
        teardown_completed = False
        drain_complete = False
        drain_deadline: float | None = None
        drain_deadline_expired = False
        import_timeout: TimeoutError | None = None
        prior_framework_error: BaseException | None = None
        forwarded_retirement_error: RuntimeError | None = None
        handles_to_drain: tuple[RunHandle, ...] = ()
        try:
            with self._hierarchical_start_cv:
                if self._buffer_exports:
                    raise _buffer_export._ExternalExportsActive("external buffer exports must retire before close")
                if self._forwarded_retirements or self._forwarded_retirement_active:
                    session = self._mpi_direct_session
                    if session is None or session.job_failed is None or not session.job_failed():
                        raise _buffer_export._ExternalExportsActive(
                            "forwarded export retirement replies must finish before close"
                        )
                    forwarded_retirement_error = RuntimeError(
                        "forwarded export retirement outcome unknown after MPI job failure: "
                        f"{sorted(self._forwarded_retirements)}"
                    )
                if self._domain_window_exports:
                    raise _buffer_export._ExternalExportsActive(
                        "external domain window exports must retire before close"
                    )
                tid = threading.get_ident()
                if tid in self._lease_depth or self._owns_host_release_locked(tid):
                    raise RuntimeError(
                        "Worker.close(): cannot be called from within a run() / submit() / create_buffer() / "
                        "register() / unregister() / Host import cleanup or other leased operation on this thread"
                    )
                if tid in self._run_finalization_depth:
                    raise RuntimeError("Worker.close(): cannot be called from within run finalization on this thread")
                if self._lifecycle is _Lifecycle.INITIALIZING:
                    if self._init_owner_thread is threading.current_thread():
                        raise RuntimeError("Worker.close(): cannot cancel init() from the init-owner thread")
                    self._cancel_token = True
                    self._hierarchical_start_cv.notify_all()
                    _cancel_deadline = _monotonic() + _CLOSE_CANCEL_UNWIND_TIMEOUT_S
                    while self._lifecycle is _Lifecycle.INITIALIZING:
                        _remaining = _cancel_deadline - _monotonic()
                        if _remaining <= 0:
                            raise RuntimeError(
                                "Worker.close(): cancelled init() did not unwind within "
                                f"{_CLOSE_CANCEL_UNWIND_TIMEOUT_S}s; the init thread is blocked in a "
                                "native segment past every cooperative cancellation point"
                            )
                        self._hierarchical_start_cv.wait(timeout=min(_remaining, _CLOSE_JOIN_RECHECK_S))
                # A caller that WAITS on an in-flight attempt must always resolve
                # against THAT attempt — never re-read _close_completion (a
                # successor may already be installed) and never start a retry
                # (that would race the owner's own retry into a concurrent
                # teardown). Only a fresh entry (below) may retry a drain-timeout.
                joined = self._close_completion
                if joined is not None and not joined.done:
                    # Bounded re-check so a skipped notify (async exception
                    # between publishing `done` and notify_all()) cannot block a
                    # joiner forever — it re-observes `done` within the interval.
                    while not joined.done:
                        self._hierarchical_start_cv.wait(timeout=_CLOSE_JOIN_RECHECK_S)
                    outcome = joined._outcome
                    assert outcome is not None
                    return outcome
                # Fresh entry: the last attempt (if any) is already resolved. A
                # terminal result (teardown ran, or nothing to tear down)
                # replays; only a drain-timeout — teardown un-attempted, tree
                # intact — may be retried by this call.
                prior = self._close_completion
                if (
                    prior is not None
                    and prior.done
                    and self._cleanup_journal.empty
                    and (self._teardown_attempted or prior.error is None)
                ):
                    deferred_native_cleanup_error = self._consume_worker_host_mapped_cleanup_error_locked("close")
                    if deferred_native_cleanup_error is not None:
                        raise prior.error if prior.error is not None else deferred_native_cleanup_error
                    outcome = prior._outcome
                    assert outcome is not None
                    return outcome
                # A device-bound native object must be finalized on the init-owner
                # thread — always, even after that thread has exited (affinity
                # does not transfer). NEW/FAILED/reclaimed-CLOSED have none.
                owner = self._init_owner_thread
                if self._has_native_tree() and owner is not None and owner is not threading.current_thread():
                    raise RuntimeError(
                        "Worker.close(): a worker with a live native tree must be closed on the thread that "
                        "init()'d it (native teardown is thread-bound)"
                    )
                self._validate_chip_execution_context()
                # Admitted callbacks can still borrow Host windows during drain.
                self._seal_domain_cpu_exports(seal=self._active_ops == 0)
                deferred_native_cleanup_error = self._consume_worker_host_mapped_cleanup_error_locked("close")
                # Claim: publish CLOSED (permanent admission fence) and install a
                # fresh teardown attempt.
                self._retire_mpi_direct_session_locked()
                self._lifecycle = _Lifecycle.CLOSED
                self._invalidate_endpoint_registry()
                attempt = _CloseAttempt()
                attempt.framework_run_error = forwarded_retirement_error
                # Teardown may fail before the native journal action captures
                # this fact, so replacement attempts inherit that reporting debt.
                attempt.draining_chip_runs = prior is not None and prior.draining_chip_runs
                if prior is not None:
                    attempt.transferred_run_error = prior.transferred_run_error
                    if prior.error is prior.framework_run_error:
                        prior_framework_error = attempt.framework_run_error = prior.framework_run_error
                self._close_completion = attempt
                self._hierarchical_start_cv.notify_all()
                # One absolute budget covers both kinds of admitted work. A
                # lease that consumes most of it must not be followed by a
                # fresh full-budget wait on an accepted run fence.
                drain_deadline = _monotonic() + _ROLLBACK_GRACEFUL_TIMEOUT_S
                self.cancel_wait_any()
                # Drain in-flight leases before touching the tree. CLOSED already
                # rejects new leases; a tree with a live op is never torn down.
                # If an op outlives the budget, teardown stays UN-attempted and
                # the tree intact so a later close() can retry once it drains —
                # one of the two paths that keep close() retryable (the other is
                # an async interruption leaving an accepted run fence undrained).
                if self._active_ops > 0:
                    while self._active_ops > 0:
                        remaining = drain_deadline - _monotonic()
                        if remaining <= 0:
                            break
                        self._hierarchical_start_cv.wait(timeout=remaining)
                    if self._active_ops > 0:
                        result = TimeoutError(
                            "Worker.close(): operation(s) still in flight after the cleanup budget "
                            f"({_ROLLBACK_GRACEFUL_TIMEOUT_S}s); teardown deferred (worker stays CLOSED)"
                        )
                if result is None:
                    handles_to_drain = tuple(self._accepted_run_handles)
                    attempt.draining_chip_runs = attempt.draining_chip_runs or (
                        self.level == 2 and bool(handles_to_drain)
                    )
                    drain_complete = True
            if drain_complete:
                # CLOSED prevents new submissions. Handle retirement acquires
                # the lifecycle CV, so the wait runs outside it.
                assert drain_deadline is not None
                # An unordered L2 snapshot can put a successor ahead of its
                # predecessor. A finite successor wait cannot finish a failed
                # predecessor's deferred native cleanup. Give each direct run
                # a turn, keeping the original deadline for the entire drain.
                terminal_timeout = None
                pending = deque(handles_to_drain)
                quantum = None
                if self.level == 2 and len(pending) > 1:
                    quantum = (drain_deadline - _monotonic()) / (len(pending) + 1)
                while pending:
                    handle = pending.popleft()
                    now = _monotonic()
                    remaining = drain_deadline - now
                    if remaining <= 0:
                        drain_deadline_expired = True
                        break
                    rotate = quantum is not None and bool(pending)
                    if quantum is not None and pending:
                        remaining = min(remaining, quantum)
                    try:
                        if isinstance(handle, PreparedSubmission) and handle._framework_claimed:
                            # One close operation observes stream debt only at
                            # the final Worker-owned observer, never once per
                            # claimed ticket before that pass.
                            deadline = min(drain_deadline, now + remaining) if rotate else drain_deadline
                            if not handle._drain_framework_for_close(deadline):
                                primary = handle._error
                                if rotate:
                                    pending.append(handle)
                                    if primary is None:
                                        continue
                                if primary is not None:
                                    raise primary
                                raise TimeoutError("framework own-completion wait timed out")
                        else:
                            handle.wait(remaining)
                    except BaseException as exc:  # noqa: BLE001
                        if rotate and isinstance(exc, TimeoutError):
                            # Only retry an expired slice. A terminal TimeoutError
                            # is cached on the handle and must reach the caller.
                            with handle._cv:
                                if handle._error is not exc:
                                    pending.append(handle)
                                    continue
                        if isinstance(exc, CommTeardownDeferred):
                            if deferred_run_error is None:
                                deferred_run_error = exc
                        elif _is_deferred_join_interrupt(exc):
                            if deferred_run_interrupt is None:
                                deferred_run_interrupt = exc
                        elif result is None:
                            result = exc
                            if isinstance(exc, TimeoutError) and self.level == 2:
                                with handle._cv:
                                    if handle._error is exc:
                                        terminal_timeout = exc
                        if (
                            isinstance(handle, PreparedSubmission)
                            and handle._framework_claimed
                            and not handle._framework_source_release_unknown
                            and handle._error is exc
                        ):
                            if result is exc and attempt.framework_run_error is None:
                                attempt.framework_run_error = exc
                            if handle.safe_to_release and handle._native_submission._framework_transferred:
                                attempt.transferred_run_error = True
                        if isinstance(exc, TimeoutError) and _monotonic() >= drain_deadline:
                            drain_deadline_expired = True
                            break
                with self._hierarchical_start_cv:
                    if self._accepted_run_handles:
                        # A timeout or asynchronous interruption left at least
                        # one fence undrained. Keep teardown retryable and the
                        # tree intact.
                        drain_complete = False
                        if drain_deadline_expired and terminal_timeout is not None:
                            if hasattr(terminal_timeout, "add_note"):
                                terminal_timeout.add_note("Worker.close(): cleanup budget exhausted; teardown deferred")
                        elif drain_deadline_expired and (result is None or isinstance(result, TimeoutError)):
                            result = TimeoutError(
                                "Worker.close(): run fence(s) still in flight after the cleanup budget "
                                f"({_ROLLBACK_GRACEFUL_TIMEOUT_S}s); teardown deferred (worker stays CLOSED)"
                            )
                while drain_complete:
                    with self._hierarchical_start_mu:
                        # Teardown and new import senders must make their claims under the same lock.
                        pending_release = next(iter(self._active_host_releases_locked().values()), None)
                        if pending_release is None:
                            # Recheck all mappings after admitted runs finish.
                            self._seal_domain_cpu_exports()
                            teardown_tree = self._has_live_resources()
                            self._teardown_attempted = (
                                teardown_tree or result is not None or deferred_native_cleanup_error is not None
                            )
                            break
                    remaining = drain_deadline - _monotonic()
                    if drain_deadline_expired or remaining <= 0:
                        drain_complete = False
                        import_timeout = TimeoutError("Worker.close(): Host cleanup timed out; teardown deferred")
                        break
                    interval = min(remaining, _CLOSE_JOIN_RECHECK_S)
                    if not pending_release.wait(interval) and interval == remaining:
                        # Recheck ownership once more before reporting a timeout.
                        drain_deadline_expired = True
            if drain_complete:
                # Every accepted fence has drained and CLOSED already rejects
                # admission, so the public lease would only reject this — the
                # endpoint call goes direct. Attempted for every child and
                # aggregated: one child's failure must not skip the others, and
                # none of it may skip teardown below.
                flush_error = self._close_flush_diagnostics()
                if flush_error is not None and result is None:
                    result = flush_error
            if teardown_tree:
                exit_error = self._teardown_ready_tree()
                teardown_completed = True
                if result is None:
                    result = exit_error
            if not teardown_completed and result is None and deferred_run_error is not None:
                result = deferred_run_error
        except BaseException as exc:  # noqa: BLE001
            if result is None:
                if attempt is not None and (isinstance(exc, CommTeardownDeferred) or _is_deferred_join_interrupt(exc)):
                    deferred_teardown_exc = exc
                else:
                    result = exc
        finally:
            if attempt is not None:
                had_live = True  # conservative default if a read below is interrupted
                cleanup_complete = False
                detached_registry: tuple[dict, ...] | None = None
                try:
                    deferred_native_cleanup_error = self._consume_worker_host_mapped_cleanup_error("close")
                    if result is None and deferred_native_cleanup_error is not None:
                        result = deferred_native_cleanup_error
                    # A retained journal action can outlive the attempt whose
                    # local error list it captured. The original stream verdict
                    # therefore belongs to this owner, independently of whether
                    # a later attempt actually discharged its cleanup debt.
                    if prior_framework_error is not None:
                        result = prior_framework_error
                    elif result is None and attempt.framework_run_error is not None:
                        result = attempt.framework_run_error
                    elif self._framework_observation_error is not None and (
                        result is None or not attempt.transferred_run_error
                    ):
                        result = self._framework_observation_error
                    if result is None and import_timeout is not None:
                        result = import_timeout
                    # A successful tree teardown is the reclamation boundary
                    # for abandoned run ownership. Drain it before the residual
                    # inventory: that diagnostic probe is interruptible and an
                    # interruption must not retain already-safe references.
                    if teardown_completed:
                        retained_error = self._drain_abandoned_run_keepalives()
                        if result is None and retained_error is not None:
                            result = retained_error
                    terminal_region_error = self._region_instance_registry.terminal_release_error
                    if result is None:
                        result = terminal_region_error
                    elif terminal_region_error is not None and result is not terminal_region_error:
                        attach_exception_note(result, str(terminal_region_error))
                    had_live = self._has_live_resources()
                    journal_pending = not self._cleanup_journal.empty
                    if (
                        teardown_tree
                        and result is None
                        and deferred_teardown_exc is None
                        and had_live
                        and not journal_pending
                    ):
                        result = RuntimeError(
                            "Worker.close(): teardown left resources un-reclaimed (leaked): "
                            f"{self._describe_live_resources()}"
                        )
                    # Detach the user-callable registries for every terminal close
                    # (including a NEW/FAILED worker with no native tree) — only a
                    # drain-timeout / mid-drain interrupt (teardown un-attempted)
                    # keeps them for the retry. Swap to a local under the lock;
                    # its refs are released after completion, outside the lock. A
                    # detach failure folds into `result` so every observer of this
                    # attempt sees the SAME outcome — never one success + one error.
                    has_pending_outcome = (
                        result is not None or deferred_run_interrupt is not None or deferred_teardown_exc is not None
                    )
                    if not (has_pending_outcome and not self._teardown_attempted):
                        with self._registry_lock:
                            detached_registry = (
                                self._callable_registry,
                                self._identity_registry,
                                self._live_handles,
                                self._local_programs,
                                self._scoped_handles,
                            )
                            self._callable_registry = {}
                            self._identity_registry = {}
                            self._live_handles = {}
                            self._local_programs = {}
                            self._scoped_handles = {}
                            self._failed_subtree_installs.clear()
                            self._direct_registrations.clear()
                    cleanup_complete = (
                        drain_complete and (not teardown_tree or teardown_completed) and self._close_cleanup_complete()
                    )
                except BaseException as exc:  # noqa: BLE001
                    if result is None:
                        result = exc
                finally:
                    # CLOSED prevents new admissions and teardown has quiesced
                    # this Worker's producers. Preserve accepted records before
                    # publishing completion, but never turn a stuck output into
                    # an unbounded wait or a new close failure.
                    _flush_host_log_or_warn("Worker.close()")
                    fallback_error = (
                        deferred_run_interrupt if deferred_run_interrupt is not None else deferred_teardown_exc
                    )
                    # The immutable outcome reference is the completion flag and
                    # result. A reader can therefore never observe completion
                    # without its error/incomplete payload. Publication precedes
                    # notification; bounded re-checks cover a skipped wakeup.
                    published = None
                    incomplete = result is not None or fallback_error is not None or had_live
                    while published is None:
                        try:
                            if fallback_error is None:
                                published = attempt.publish(
                                    result,
                                    incomplete,
                                    cleanup_complete=cleanup_complete,
                                )
                            else:
                                published = attempt.publish(
                                    result,
                                    incomplete,
                                    cleanup_complete=cleanup_complete,
                                    fallback_error=fallback_error,
                                )
                        except BaseException as exc:  # noqa: BLE001, PERF203
                            if attempt.done:
                                raise
                            if result is None:
                                result = exc
                            incomplete = True
                            cleanup_complete = False
                    result = published.error
                    with self._hierarchical_start_cv:
                        self._hierarchical_start_cv.notify_all()
                # Post-completion, lock-free: dropping the last refs may run a
                # callable __del__ (which can reenter close()); the attempt is
                # already done, so the reentrant close() resolves against it
                # instead of self-deadlocking.
                del detached_registry
                if import_timeout is not None and published.error is not import_timeout:
                    with contextlib.suppress(Exception):
                        print(f"{import_timeout}. Retry close()", file=sys.stderr, flush=True)
        if attempt is None:
            # A pre-claim failure is local to this call, not a committed outcome.
            if result is not None:
                raise result
            raise RuntimeError("close did not publish an outcome")
        assert published is not None
        return published

    def _close_cleanup_complete(self) -> bool:
        """Read positive owner-cleanup facts after the original teardown driver finishes."""
        with self._hierarchical_start_cv:
            if (
                self._lifecycle is not _Lifecycle.CLOSED
                or self._active_ops
                or self._active_host_releases_locked()
                or self._accepted_run_handles
                or self._abandoned_run_handles
            ):
                return False
        with self._registry_lock:
            if any(
                (
                    self._buffers,
                    self._chip_runs,
                    self._chip_source_uses,
                    self._chip_call_values,
                    self._chip_run_touched_identities,
                    self._chip_window_ranges,
                    self._chip_run_callable_ids,
                    self._callable_registry,
                    self._identity_registry,
                    self._live_handles,
                    self._local_programs,
                )
            ):
                return False
        if self._has_live_resources() or any(
            (
                self._framework_observation_roots,
                self._active_remote_slot_refs,
                self._pending_remote_import_release_states,
                self._fork_tensor_handles,
                self._reexport_by_source,
                self._chip_import_registry is not None,
                self._host_import_registry is not None,
                getattr(self, "_device_group_directory", None) is not None,
                self._worker_host_mapped_cleanup_error is not None,
                self._region_instance_registry.terminal_release_error is not None,
            )
        ):
            return False
        return not any(handle._worker is self for handle in _native_submission_roots)

    @staticmethod
    def _broadcast_child_shutdown(shms: list[SharedMemory]) -> None:
        """Store the shutdown request into every child mailbox in one group
        (next-level children trigger ``inner_worker.close()``; chip/sub children
        exit their serve loop). The first store error is raised after all are
        attempted.

        The request is a sticky word plus the state word (see
        ``_request_child_shutdown``)."""
        errors: list[BaseException] = []
        for shm in shms:
            try:
                buf = shm.buf
                if buf is not None:
                    _request_child_shutdown(buf)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        if errors:
            raise errors[0]

    @staticmethod
    def _reap_child_groups(  # noqa: PLR0912 -- interleaved reap across groups / bounded poll / conditional shm-free
        groups: list[tuple[list[SharedMemory], list[int]]],
        deadline: float,
        report_pids: set[int] | None = None,
        reports: dict[int, TeardownReport] | None = None,
        core_swimlane_deadline: float | None = None,
        child_deadlines: dict[int, float] | None = None,
    ) -> None:
        """Reap all groups together, allowing extra time for device-specific teardown.

        SHUTDOWN must already have been broadcast to every group (see
        ``_broadcast_child_shutdown``): this polls every still-pending pid from
        every group each round, so a child wedged in one group never starves the
        reap of healthy children in another (the serial-per-group variant let the
        first stuck group burn the whole budget and left later groups as
        one-poll survivors). ``pids[i]`` pairs with ``shms[i]``; a shm is freed
        ONLY once its pid is reaped (freeing a live child's mailbox is a
        use-after-free), so a survivor keeps BOTH for ``_reclaim_child_groups``
        to transfer into the retry journal. An abnormal exit (signal / non-zero
        code) is likewise reported. The first error is raised after every child
        is attempted.

        A pid in ``report_pids`` also has its teardown record copied out of the
        mailbox here — after the child is reaped, so nothing can still be
        writing it, and before the shm is closed, which is the last moment it
        is readable. A reaped child that published nothing valid yields an
        uncommitted record; a child that never reaps yields no entry at all,
        which is a different answer.
        """
        errors: list[BaseException] = []
        bad_exits: list[str] = []
        # Flat (group, index) work-list over the reap-eligible pairs.
        pending: list[tuple[int, int]] = [
            (g, i) for g, (shms, pids) in enumerate(groups) for i in range(min(len(shms), len(pids)))
        ]
        reaped: set[tuple[int, int]] = set()
        while pending:
            still: list[tuple[int, int]] = []
            for g, i in pending:
                _shms, pids = groups[g]
                try:
                    wpid, status = os.waitpid(pids[i], os.WNOHANG)
                except ChildProcessError:
                    reaped.add((g, i))
                    continue
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                    continue  # leave un-reaped (kept below)
                if wpid != 0:
                    reaped.add((g, i))
                    if os.WIFSIGNALED(status):
                        bad_exits.append(f"pid {pids[i]} killed by signal {os.WTERMSIG(status)}")
                    elif os.WIFEXITED(status) and os.WEXITSTATUS(status) != 0:
                        bad_exits.append(f"pid {pids[i]} exited with code {os.WEXITSTATUS(status)}")
                else:
                    still.append((g, i))
            pending = still
            if pending and (now := _monotonic()) > deadline:
                # Leave expired siblings in their groups for the retry journal.
                pending = [
                    (g, i)
                    for g, i in pending
                    if (child_deadlines and now <= child_deadlines.get(groups[g][1][i], deadline))
                    or (
                        core_swimlane_deadline is not None
                        and now <= core_swimlane_deadline
                        and _child_used_a5_core_swimlane(groups[g][0][i])
                    )
                ]
            if pending:
                _sleep(_STARTUP_POLL_INTERVAL_S)
        survivors: list[int] = []
        for g, (shms, pids) in enumerate(groups):
            n = min(len(shms), len(pids))
            keep_pids: list[int] = []
            keep_shms: list[SharedMemory] = []
            for i in range(n):
                if (g, i) not in reaped:
                    survivors.append(pids[i])
                    keep_pids.append(pids[i])
                    keep_shms.append(shms[i])
                    continue
                try:
                    if report_pids is not None and reports is not None and pids[i] in report_pids:
                        reports[pids[i]] = _read_teardown_report(shms[i], pids[i])
                    shms[i].close()
                    try:
                        shms[i].unlink()
                    except FileNotFoundError:
                        pass
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                    keep_shms.append(shms[i])  # shm survives; its pid is already gone
            pids[:] = keep_pids + pids[n:]
            shms[:] = keep_shms + shms[n:]
        if survivors:
            errors.append(TimeoutError(f"child process(es) {survivors} did not exit within the close budget"))
        for msg in bad_exits:
            errors.append(RuntimeError(f"child teardown: {msg}"))
        if errors:
            raise errors[0]

    def _shm_owner_exited(self, token_prefix: str, group: str) -> bool:
        if not re.fullmatch(r"[0-9a-f]{1,8}", group):
            return False
        pgid = int(group, 16)
        if not 0 < pgid <= 0x7FFFFFFF:
            return False
        if pgid == os.getpgrp():
            if self.level != 3 or token_prefix != self._shm_token[:8]:
                return False
            if self._chip_pids or self._cleanup_journal.has_kind("child"):
                raise RuntimeError("Shared memory owner still has unconfirmed L2 child exit")
            return True
        # A reaped nested L3 may have left L2 descendants in its group.
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        raise RuntimeError(f"Shared memory owner process group {pgid} is still alive")

    def _unlink_shm_namespace(self, protected_names: set[str]) -> None:
        """Unlink orphan shared memory belonging to this exact startup tree."""
        shm_dir = "/dev/shm"
        if not self._shm_tree_tokens or not os.path.isdir(shm_dir):
            return
        prefixes = tuple(f"sp-{token[:8]}-" for token in self._shm_tree_tokens)
        errors: list[BaseException] = []
        for entry in os.scandir(shm_dir):
            if entry.name in protected_names or not entry.name.startswith(prefixes):
                continue
            try:
                parts = entry.name.split("-", 4)
                if parts[2] in ("a3", "h", "g"):
                    if len(parts) != 5 or not self._shm_owner_exited(parts[1], parts[3]):
                        continue
                    # Native creators can exit before reserving a window or group template.
                    import _posixshmem  # noqa: PLC0415

                    _posixshmem.shm_unlink(f"/{entry.name}")
                else:
                    orphan = SharedMemory(name=entry.name)
                    try:
                        orphan.unlink()
                    finally:
                        orphan.close()
            except FileNotFoundError:
                pass
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        if errors:
            raise errors[0]

    def _unlink_comm_marker_group(self, token: str, group: str, directory: str) -> None:
        if not self._shm_owner_exited(token[:8], group):
            return
        errors: list[BaseException] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                match = (
                    _COMM_ROOTINFO_RE.fullmatch(entry.name)
                    or _COMM_DESTROY_MARKER_RE.fullmatch(entry.name)
                    or _COMM_BARRIER_MARKER_RE.fullmatch(entry.name)
                )
                if match is None or match.groups() != (token, group):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        os.unlink(entry.path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]
        _remove_empty_comm_directory(directory)

    def _unlink_comm_markers(self) -> None:
        """Retire owned marker directories only after their readers exit."""
        errors: list[BaseException] = []
        for token in self._shm_tree_tokens:
            namespace = _comm_marker_namespace(token)
            try:
                with os.scandir(namespace) as groups:
                    if self._cleanup_journal.has_kind("child"):
                        raise RuntimeError("Comm marker namespace still has unconfirmed child exit")
                    for entry in groups:
                        if not re.fullmatch(r"[0-9a-f]{1,8}", entry.name) or not entry.is_dir(follow_symlinks=False):
                            continue
                        try:
                            self._unlink_comm_marker_group(token, entry.name, entry.path)
                        except FileNotFoundError:
                            pass
                        except (OSError, RuntimeError) as exc:
                            errors.append(exc)
                _remove_empty_comm_directory(namespace)
            except FileNotFoundError:
                pass
            except (OSError, RuntimeError) as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def _close_flush_diagnostics(self) -> BaseException | None:
        """Final diagnostic flush, from inside close(), after the drains.

        Returns the aggregated failure rather than raising: teardown, shutdown
        and reap must run in every case, so this never leaves the close path
        early. A worker with no session, no chip children or no orchestrator
        has nothing deferred and reports nothing.

        One absolute budget covers the whole phase, re-derived per chip, so N
        children cost one budget and not N of them. That budget is this phase's
        own rather than a share of ``drain_deadline``: that one bounds admitted
        work — leases and accepted run fences — and this runs only once all of
        it has drained. So close() is bounded phase by phase and this phase is
        N-independent; the sum over phases is not bounded by anything here, and
        neither are the untimed acquisitions inside each endpoint call.

        A chip whose share is already spent is refused by the endpoint rather
        than given a fresh wait, and the refusal aggregates like any other
        failure.
        """
        chip_ids = self._mpi_direct_worker_ids or range(len(self._chip_shms))
        if self.level != 3 or not chip_ids or self._orch is None:
            return None
        if not bool(self._config.get("collect_across_runs", False)):
            return None
        deadline = _monotonic() + float(_ROLLBACK_GRACEFUL_TIMEOUT_S)
        errors: list[str] = []
        for worker_id in chip_ids:
            remaining = max(0.0, deadline - _monotonic())
            try:
                self._orch.flush_diagnostics(self._next_level_id(worker_id), remaining)
            except Exception as e:  # noqa: BLE001
                errors.append(_format_exc(f"close flush_diagnostics chip {self._next_level_id(worker_id)}", e))
        if not errors:
            return None
        return RuntimeError("Worker.close(): " + "; ".join(errors))

    def _reclaim_child_groups(self, deadline: float | None) -> None:
        """Use the rollback deadline if supplied, or start the normal shutdown grace."""
        core_swimlane_deadline = None
        child_deadlines = None
        if deadline is None:
            shutdown_at = _monotonic()
            deadline = shutdown_at + _CLOSE_CHILD_REAP_TIMEOUT_S
            core_swimlane_deadline = shutdown_at + _CLOSE_A5_CORE_SWIMLANE_REAP_TIMEOUT_S
            child_deadlines = {pid: shutdown_at + grace for pid, grace in self._child_reap_timeouts.items()}
        groups = [
            (self._sub_shms, self._sub_pids),
            (self._chip_shms, self._chip_pids),
            (self._next_level_shms, self._next_level_pids),
        ]
        reap_error: BaseException | None = None
        try:
            # Only chip children run a device teardown, so only their mailboxes
            # carry a record to collect.
            self._reap_child_groups(
                groups, deadline, set(self._chip_pids), self._teardown_reports, core_swimlane_deadline, child_deadlines
            )
        except BaseException as exc:  # noqa: BLE001
            reap_error = exc

        protected_names = {
            shm.name for shms, _pids in groups for shm in shms if isinstance(getattr(shm, "name", None), str)
        }
        _journal_child_survivors(
            self._cleanup_journal,
            self._sub_shms,
            self._sub_pids,
            self._chip_shms,
            self._chip_pids,
            self._next_level_shms,
            self._next_level_pids,
            set(),
            self._teardown_reports,
        )
        self._sub_pids.clear()
        self._chip_pids.clear()
        self._child_reap_timeouts.clear()
        self._next_level_pids.clear()
        self._sub_shms.clear()
        self._chip_shms.clear()
        self._next_level_shms.clear()

        namespace_cleanup = [
            (f"startup namespace {self._shm_token[:8]}", lambda: self._unlink_shm_namespace(protected_names)),
        ]
        if self._cleanup_journal.has_kind("child"):
            self._cleanup_journal.add_once("shm", "comm markers", self._unlink_comm_markers)
        else:
            namespace_cleanup.append(("comm markers", self._unlink_comm_markers))
        for identity, cleanup in namespace_cleanup:
            try:
                cleanup()
            except BaseException as exc:  # noqa: BLE001
                self._cleanup_journal.add_once("shm", identity, cleanup)
                if reap_error is None:
                    reap_error = exc
        if reap_error is not None:
            raise reap_error

    def _teardown_worker_tree(  # noqa: PLR0912, PLR0915 -- one ordered driver for rollback and close resource classes
        self, *, startup_abort: bool, deadline: float | None = None
    ) -> BaseException | None:
        """Drive the one resource sequence used by startup rollback and close.

        Normal close enters after publishing CLOSED and draining leased ops.
        Startup rollback enters before FAILED publication, when the tree may be
        only partially constructed; the same journal actions tolerate absence.

        Every ownership-bearing step is first recorded in the post-success
        journal. Independent pre-transport steps are attempted together; if one
        remains owed, the native transport and children stay alive for a later
        close() retry. The child-reap grace starts only after SHUTDOWN
        has been broadcast to every group (below), not at teardown entry, so the
        (potentially blocking) pre-child cleanup cannot consume it and reduce the
        reap to a single poll.
        """
        errors: list[BaseException] = []
        exit_error: BaseException | None = None

        def _step(fn) -> None:
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        if self.level != 2 and self._worker is not None:
            key = ("native", "pending control payloads")
            self._cleanup_journal.add_once(*key, self._worker.check_control_payloads_retired)
            control_error = self._cleanup_journal.drive({key})
            if control_error is not None:
                raise control_error

        self._finish_ccu_terminal_cleanup()

        if self.level == 2:
            close_drained_chip_runs = self._close_completion is not None and self._close_completion.draining_chip_runs
            recovering_abandoned_runs = bool(self._abandoned_run_handles or self._ordered_cleanup_error is not None)

            def _finalize_chip() -> None:
                if self._chip_worker:
                    undelivered = close_drained_chip_runs or bool(self._chip_runs)
                    lane_error = None
                    try:
                        close_attempt = self._close_completion
                        if close_attempt is not None and close_attempt.transferred_run_error:
                            self._chip_worker._close_chip_run_lane(report_run_error=False)
                        else:
                            self._chip_worker._close_chip_run_lane()
                    except Exception as exc:  # noqa: BLE001
                        if undelivered:
                            if not recovering_abandoned_runs:
                                raise
                            lane_error = exc
                    try:
                        self._observe_framework_submissions()
                    except BaseException as exc:  # noqa: BLE001
                        if self._framework_observation_roots or exc is not self._framework_observation_error:
                            raise
                    registry = self._chip_import_registry
                    if registry is not None and registry.host_mappings is not None:
                        registry.host_mappings.close_idle()
                    # Zero from exceptional owner close proves terminal teardown;
                    # a run error does not supply that proof or block its attempt.
                    self._chip_worker.finalize()
                    for run_id in tuple(self._chip_source_uses.keys() | self._chip_call_values.keys()):
                        self._release_source_uses(run_id)
                    registry = self._chip_import_registry
                    if registry is not None and registry.host_mappings is not None:
                        registry.host_mappings.release_after_context_close()
                    with self._registry_lock:
                        self._chip_runs.clear()
                        self._chip_run_touched_identities.clear()
                        self._chip_window_ranges.clear()
                        self._chip_run_callable_ids.clear()
                    for handle in tuple(_native_submission_roots):
                        if handle._worker is self:
                            self._retire_native_submission(handle)
                    self._chip_worker = None
                    if lane_error is not None:
                        errors.append(lane_error)
                    # Observation errors remain in the original owner's sticky
                    # result. They do not skip the journal's retirement tail
                    # after every native cleanup above actually succeeds.

            # Abandoned run owners keep backing alive until native close. The
            # native owner classifies fatal Program recovery; a borrowed or
            # healthy live context refuses and leaves this entire journal live.
            if self._chip_worker is not None and recovering_abandoned_runs:
                self._cleanup_journal.add_once("native", "ChipWorker", _finalize_chip)
                native_err = self._cleanup_journal.drive({("native", "ChipWorker")})
                if native_err is not None:
                    raise native_err

        # Driven alone, and checked here: the journal below attempts every
        # entry even after one fails, so a workspace consumer that can still be
        # drained has to stop this teardown before the owner Buffers in that
        # batch are released. Both paths raise — a partially-built tree is
        # exempt only on the fact that it never published a block, which
        # _check_workspace_live reads for itself.
        self._cleanup_journal.add_once("native", "workspace live-consumer gate", self._check_workspace_live)
        gate_err = self._cleanup_journal.drive({("native", "workspace live-consumer gate")})
        if gate_err is not None:
            errors.append(gate_err)
            raise gate_err

        # Failed distributed deregistration must retain both the parent backing and
        # its child transports; the following journal attempts independent entries.
        retained_host_runs = (
            {
                h._resources.retained_host_run_id
                for h in self._abandoned_run_handles
                if h._resources.retained_host_run_id is not None
            }
            if self.level == 3 and self._host_group_mappings is not None
            else set()
        )
        defer_host_buffers = bool(retained_host_runs or self._mpi_host_windows) or any(
            h._resources.mpi_host_views or not h._resources.touched_identities.isdisjoint(self._buffers)
            for h in self._abandoned_run_handles
        )
        self._cleanup_journal.add_once(
            "native",
            "Host DDR mappings",
            (lambda: self._close_host_group_mappings(retained_host_runs))
            if retained_host_runs
            else self._close_host_group_mappings,
        )
        host_gate_error = self._cleanup_journal.drive({("native", "Host DDR mappings")})
        if host_gate_error is not None:
            raise host_gate_error

        # Register the whole pre-transport ownership set before driving it. The
        # journal attempts every independent action and removes only successful
        # entries. Any survivor fences the transport teardown below.
        terminal_domain_err: BaseException | None = None
        deferred_domain_err = self._cleanup_journal.drive_kinds({"domain-deferred"})
        if deferred_domain_err is not None and not isinstance(deferred_domain_err, CommTeardownDeferred):
            terminal_domain_err = deferred_domain_err
        if self._cleanup_journal.has_kind("domain-deferred") or (
            deferred_domain_err is not None and isinstance(deferred_domain_err, CommTeardownDeferred)
        ):
            fence_err = terminal_domain_err if terminal_domain_err is not None else deferred_domain_err
            if fence_err is not None:
                errors.append(fence_err)
                if not startup_abort:
                    raise fence_err

        domain_keys: set[tuple[str, str]] = set()
        for kind, identity, cleanup in (
            ("region", "all region instances", self._sweep_region_instances),
            ("domain", "all Global CommDomains", self._release_all_live_global_domains),
            ("domain", "Global CommDomain nodes", self._release_all_global_domain_nodes),
            ("domain", "all CommDomains", self._release_all_live_domains),
        ):
            self._cleanup_journal.add_once(kind, identity, cleanup)
            domain_keys.add((kind, identity))
        self._close_sweep_terminal_error = None
        try:
            domain_err = self._cleanup_journal.drive(domain_keys)
        finally:
            sweep_terminal_err = self._close_sweep_terminal_error
            self._close_sweep_terminal_error = None
        if self._cleanup_journal.has_kind("domain-deferred") or (
            domain_err is not None
            and (isinstance(domain_err, CommTeardownDeferred) or _is_deferred_join_interrupt(domain_err))
        ):
            deferred_terminal_err = terminal_domain_err if terminal_domain_err is not None else sweep_terminal_err
            fence_err = (
                deferred_terminal_err
                if deferred_terminal_err is not None
                else (domain_err if domain_err is not None else RuntimeError("domain teardown deferred"))
            )
            errors.append(fence_err)
            if not startup_abort:
                raise fence_err
        if domain_err is not None:
            errors.append(domain_err)

        pre_transport_keys: set[tuple[str, str]] = set()
        for kind, identity, cleanup in (
            ("provenance", "child allocation provenance", self._clear_child_prov),
            ("remote", "active remote slot references", self._release_active_remote_slot_refs),
            ("remote", "pending remote frees", self._flush_pending_remote_frees),
            ("buffer", "all owner Buffers", self._release_all_buffers),
            ("buffer", "fork-inherited tensor buffers", self._fork_tensor_handles.clear),
            ("buffer", "re-exported forwarding handles", self._reexport_by_source.clear),
            ("buffer", "chip import registry", self._close_chip_import_registry),
            ("buffer", "host import registry", self._close_host_import_registry),
        ):
            self._cleanup_journal.add_once(kind, identity, cleanup)
            if not defer_host_buffers or (kind, identity) != ("buffer", "all owner Buffers"):
                pre_transport_keys.add((kind, identity))
        journal_err = self._cleanup_journal.drive(pre_transport_keys)
        if journal_err is not None:
            errors.append(journal_err)
        pre_transport_err = domain_err if domain_err is not None else journal_err
        if pre_transport_err is not None and not startup_abort:
            raise pre_transport_err

        if self.level == 2:
            self._cleanup_journal.add_once("native", "ChipWorker", _finalize_chip)
            journal_err = self._cleanup_journal.drive({("native", "ChipWorker")})
            if journal_err is not None:
                errors.append(journal_err)
        else:
            terminal_region_error = self._region_instance_registry._terminal_mpi_release_error
            session = self._mpi_direct_session
            if terminal_region_error is not None and session is not None:
                # Fence ordered SHUTDOWN before native teardown. A provider with
                # outstanding regions must enter its unconfirmed failure path.
                session.hub.fail(str(terminal_region_error))

            def _close_worker() -> None:
                if self._worker:
                    try:
                        self._worker.close()
                    except _RunRetirementError as exc:
                        # Native shutdown succeeded. Reap every child before
                        # reporting the error, even across journal retries.
                        self._run_retirement_error = exc
                    self._worker = None
                    self._orch = None
                for link in self._mpi_host_links.values():
                    link.close()
                self._mpi_host_links.clear()

            self._cleanup_journal.add_once(*_NATIVE_WORKER_CLOSE, _close_worker)
            journal_err = self._cleanup_journal.drive({_NATIVE_WORKER_CLOSE})
            if journal_err is not None:
                errors.append(journal_err)
            launch = self._owned_mpi_launch
            if launch is not None and (self._worker is None or startup_abort):
                try:
                    launch.close(startup_abort=startup_abort)
                except RuntimeError as exc:
                    # A missing route receipt remains an error. Once the native
                    # worker and job have exited, finish retiring local pins
                    # before surfacing it. A live supervisor still fences them.
                    if not startup_abort and defer_host_buffers and launch.supervisor_exited:
                        exit_error = exc
                    else:
                        errors.append(exc)
                except BaseException as exc:  # noqa: BLE001 -- reap independent children before propagation
                    errors.append(exc)
            if errors and not startup_abort:
                raise errors[0]
            self._cleanup_journal.add_once(
                "shm", "Worker-Chip orchestration mappings", self._close_worker_chip_orch_comm
            )
            journal_err = self._cleanup_journal.drive({("shm", "Worker-Chip orchestration mappings")})
            if journal_err is not None:
                errors.append(journal_err)
                if not startup_abort:
                    raise errors[0]
            if startup_abort:
                self._abort_hierarchical(deadline=deadline)
                if not self._next_level_pids and not self._next_level_shms:
                    self._next_level_workers.clear()
                    self._next_level_worker_ids.clear()
                if errors:
                    raise errors[0]
                return
            # Two-phase child shutdown: broadcast SHUTDOWN to EVERY group first,
            # then reap all groups together within the shared deadline. Sending
            # SHUTDOWN per-group-then-reap (serial) let a stuck child in the first
            # group burn the whole budget, so later healthy children — SHUTDOWN
            # late — got a single WNOHANG poll and became permanent survivors.
            groups = [
                (self._sub_shms, self._sub_pids),
                (self._chip_shms, self._chip_pids),
                (self._next_level_shms, self._next_level_pids),
            ]
            for shms, _pids in groups:
                _step(lambda shms=shms: self._broadcast_child_shutdown(shms))
            # Grace starts NOW, once SHUTDOWN is delivered to every group — not at
            # teardown entry — so the (blocking) pre-child cleanup above cannot
            # eat it. Reap transfers a surviving pid/shm pair into the journal;
            # a later close() can retry without freeing a live mailbox.
            _step(lambda: self._reclaim_child_groups(None))
            # A prior attempt may already have transferred a surviving child
            # and its mailbox into the journal. Retry those entries only after
            # this attempt has delivered SHUTDOWN and reaped the live groups;
            # otherwise an unreaped child can fence the very work that lets it
            # converge. Namespace/orphan-shm debt belongs to the same phase.
            for kind in ("child", "shm"):
                cleanup_error = self._cleanup_journal.drive_kinds({kind})
                if cleanup_error is not None:
                    errors.append(cleanup_error)
            # Drop next-level worker refs only once their pids/shms are reclaimed.
            if not self._next_level_pids and not self._next_level_shms:
                self._next_level_workers.clear()
                self._next_level_worker_ids.clear()

        if errors and (self._has_native_tree() or defer_host_buffers):
            raise errors[0]

        if retained_host_runs:
            assert self._host_group_mappings is not None
            for run_id in retained_host_runs:
                self._host_group_mappings.release(run_id)
            for handle in self._abandoned_run_handles:
                if handle._resources.retained_host_run_id in retained_host_runs:
                    handle._resources.retained_host_run_id = None
        if defer_host_buffers:
            for handle in self._abandoned_run_handles:
                handle._resources.release_mpi_host_backings()
            buffer_error = self._cleanup_journal.drive({("buffer", "all owner Buffers")})
            if buffer_error is not None:
                raise buffer_error

        if self._comm_generation is not None:
            generation_key = ("comm-generation", "local handshake generation")
            self._cleanup_journal.add_once(*generation_key, self._close_comm_generation)
            generation_error = self._cleanup_journal.drive({generation_key})
            if generation_error is not None:
                errors.append(generation_error)

        # Domain retirement reads the recorded release verdict. A failed child
        # exit must not hide that debt after the native owner has closed.
        retirement_error = self._cleanup_journal.drive_kinds({"domain-retirement", "domain-marker-cleanup"})
        if retirement_error is not None:
            cause = terminal_domain_err if terminal_domain_err is not None else (errors[0] if errors else None)
            if cause is not None:
                raise RuntimeError(f"{retirement_error}; {cause}") from cause
            raise retirement_error
        if terminal_domain_err is not None:
            raise terminal_domain_err
        if errors:
            raise errors[0]

        self._vmm_buffers.clear()
        self._retired_forwarded_exports = None
        self._forwarded_retirements.clear()
        self._forwarded_retirement_active.clear()
        self._pending_device_frees.clear()
        self._unpublished_mpi_allocations.clear()
        self._last_mpi_allocation_id.clear()
        return exit_error

    def _retire_abandoned_domain_uses(self) -> None:
        """Settle retained domains whose native tree has been torn down."""

        def retire_run(run: RunHandle) -> None:
            resources = run._resources

            def retire_domain(handle: CommDomainHandle) -> None:
                # Tree exit retires parent mappings and uses. Only the
                # coordinated release verdict proves global window reclamation.
                _raise_first(lambda mapping: mapping.close(), handle._host_mappings)
                handle._host_mappings.clear()
                with handle._run_use_lock:
                    handle._released = True
                    if not handle._global:
                        handle._mark_freed()  # noqa: SLF001 -- runtime owns this transition
                    handle._run_uses.pop(id(resources), None)
                if handle._global:
                    self._defer_domain_retirement(handle)
                handle._release_fn = None
                key = self._domain_provenance_key(handle)
                self._retained_domain_backings.pop(key, None)
                with resources.domain_lock:
                    live = resources.live_global_domains if handle._global else resources.live_domains
                    pending = (
                        resources.pending_release_global_domains
                        if handle._global
                        else resources.pending_release_domains
                    )
                    if live.get(handle.name) is handle:
                        live.pop(handle.name)
                    pending[:] = [entry for entry in pending if entry is not handle]
                    resources.retained_domain_uses.pop(key, None)

            _raise_first(retire_domain, list(resources.retained_domain_uses.values()))

        _raise_first(retire_run, self._abandoned_run_handles)

    def _teardown_ready_tree(self) -> BaseException | None:
        exit_error = self._teardown_worker_tree(startup_abort=False)
        directory = getattr(self, "_device_group_directory", None)
        if directory is not None:
            directory.cleanup()
            self._device_group_directory = None
        if self._abandoned_run_handles:
            key = ("domain-keepalive", "abandoned run domains")
            self._cleanup_journal.add_once(*key, self._retire_abandoned_domain_uses)
            error = self._cleanup_journal.drive({key})
            if error is not None:
                raise error
            if exit_error is None:
                exit_error = self._cleanup_journal.drive_kinds({"domain-retirement"})
        return exit_error or self._run_retirement_error

    def __enter__(self) -> Worker:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
