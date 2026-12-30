# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Owner leases and ordered setup/retirement for SubWorker communication domains."""

from __future__ import annotations

import struct
from dataclasses import fields, replace

from _task_interface import (
    _decode_buffer_descriptor_wire,
    _DeviceLeaseControlNotSent,
    _DeviceLeaseRejected,
    _DeviceLeaseReplyPending,
)

from .buffer import AddressSpace
from .buffer_export import BufferExport
from .comm_domain import CommDomainRef, DomainConfig
from .global_comm_domain import GLOBAL_DOMAIN_MAX_RANKS, GlobalDomainMember
from .remote_l3_protocol import ControlName
from .subworker_windows import header, pack_export, unpack_export, unpack_header
from .task_interface import CommDomainHandle, CommTeardownDeferred
from .worker_spec import WorkerTopology

_FIRST_TOKEN = struct.Struct("<Q")


def owner_control(worker, payload, *, retiring_only=False):
    """Serialize new consumers against release_export on the actual allocation's chip lock."""
    ref, count, _, data = unpack_header(payload)
    exported = unpack_export(data)
    identity = _decode_buffer_descriptor_wire(exported.descriptor).identity
    if not count:
        with worker._hierarchical_start_cv:
            lease = worker._buffer_exports.get(exported.token)
            if lease is not None and ref in lease.domain_consumers:
                if lease.exported != exported:
                    raise ValueError("cannot return a different export for a live domain")
                del lease.domain_consumers[ref]
        return b""
    if worker.level != 3 or identity.owner_instance_id != worker._owner_instance_id:
        raise ValueError("SubWorker window is not owned by this L3")
    if retiring_only:
        raise RuntimeError("cannot borrow an export after task failure")
    slot = worker._device_worker_for(identity, api="borrow SubWorker window")
    with worker._child_prov_worker_lock(slot), worker._hierarchical_start_cv:
        lease = worker._buffer_exports.get(exported.token)
        if lease is None or lease.exported != exported or not lease.retain_confirmed or lease.retiring:
            raise ValueError("SubWorker window requires an exact confirmed live export")
        prior = lease.domain_consumers.get(ref)
        if prior is not None:
            if len(prior) != count:
                raise ValueError("domain consumer count changed")
            return _FIRST_TOKEN.pack(prior.start)
        if any(
            other.domain_consumers and other.exported.descriptor == exported.descriptor
            for other in worker._buffer_exports.values()
        ):
            raise BufferError("allocation is already borrowed by a SubWorker domain")
        first = worker._export_sequence + 1
        tokens = range(first, first + count)
        if tokens[-1] >= 1 << 64:
            raise OverflowError("export token space exhausted")
        worker._export_sequence = tokens[-1]
        lease.domain_consumers[ref] = tokens
        return _FIRST_TOKEN.pack(first)


def _configuration(worker, members, windows, retain):
    if worker.level != 4 or worker._config.get("platform") != "a5":
        raise ValueError("SubWorker domains require an A5 L4 Worker")
    if not worker._mpi_subworker_specs:
        raise ValueError("SubWorker domains require Direct MPI")
    if not 2 <= len(members) <= GLOBAL_DOMAIN_MAX_RANKS or any(
        not isinstance(node, WorkerTopology) for node in members
    ):
        raise ValueError("expected 2 to 64 direct SubWorker topology members")
    ids = tuple(worker.topology._target_id(node, "sub") for node in members)
    if len(set(ids)) != len(ids) or not isinstance(windows, dict) or set(windows) != set(members):
        raise ValueError("window_buffers must match distinct SubWorker members exactly")
    exports = tuple(windows[node] for node in members)
    if not all(isinstance(item, BufferExport) for item in exports):
        raise TypeError("SubWorker window_buffers require one BufferExport per member")
    chips = {}
    for owner in worker.topology.workers:
        for chip in owner.workers:
            key = (chip.host, chip.device_id)
            if key in chips:
                raise ValueError("ambiguous SubWorker window device")
            chips[key] = (owner, chip)
    routes = []
    for member, exported in zip(members, exports):
        if not isinstance(exported.descriptor, bytes) or not isinstance(exported.fabric_handle, bytes):
            raise TypeError("SubWorker window metadata must be immutable bytes")
        descriptor = _decode_buffer_descriptor_wire(exported.descriptor)
        if descriptor.address_space != AddressSpace.DEVICE or not 0 < descriptor.nbytes <= exported.mapping_bytes:
            raise ValueError("invalid SubWorker Device window extent")
        if exported.handle_type != "fabric" or exported.superpod_id != exports[0].superpod_id:
            raise ValueError("SubWorker windows require Fabric V2 in one SuperPoD")
        key = (member.host, exported.device_id)
        if key not in chips:
            raise ValueError("SubWorker must be on the host of its exported NPU")
        routes.append(chips[key])
    if len(set(routes)) != len(members):
        raise ValueError("SubWorker members require distinct NPUs")
    return DomainConfig(
        members=ids,
        window_size=min(item.logical_bytes for item in exports),
        buffers=(),
        retain_after_run=bool(retain),
        topology=("sub", *routes),
        window_buffers=exports,
    )


class _Transaction:
    """A failed setup owns every attempted mapping until unmap is acknowledged."""

    def __init__(self, worker, ref):
        self.worker = worker
        self.ref = ref
        self.mappings = []
        self.owners = []
        self.pending = None

    def _control(self, name, slot, payload):
        return self.worker._worker.remote_domain_control(slot, int(name), payload)

    def _acquire(self, kind, slot, payload, releases, release):
        releases.append(release)
        self.pending = (kind, slot, payload)
        try:
            result = self._control(kind, slot, payload)
        except _DeviceLeaseControlNotSent:
            releases.pop()
            self.pending = None
            raise
        except _DeviceLeaseReplyPending:
            raise
        except Exception:
            self.pending = None
            raise
        self.pending = None
        return result

    def open(self, config, slots):
        count = len(slots)
        tokens = []
        for (owner, _), exported in zip(config.topology[1:], config.window_buffers):
            slot = self.worker._next_level_slot(owner)
            data = pack_export(exported)
            result = self._acquire(
                ControlName.BORROW_L3_DEVICE_EXPORT,
                slot,
                header(self.ref, count) + data,
                self.owners,
                (slot, header(self.ref, 0) + data),
            )
            tokens.append(_FIRST_TOKEN.unpack(result)[0])
        for rank, slot in enumerate(slots):
            data = b"".join(
                pack_export(replace(exported, token=first + rank))
                for exported, first in zip(config.window_buffers, tokens)
            )
            self._acquire(
                ControlName.SUB_DOMAIN,
                slot,
                header(self.ref, count, rank) + data,
                self.mappings,
                (slot, header(self.ref, 0)),
            )

    def _drain(self, name, releases):
        # Preserve uncertain requests and try every independent route before reporting a broken one.
        terminal = deferred = None
        for i in reversed(range(len(releases))):
            slot, payload = releases[i]
            try:
                if self.pending is not None and self.pending[:2] == (name, slot):
                    try:
                        self._control(*self.pending)
                    except _DeviceLeaseRejected:
                        # A completed rejection can leave a partial import.
                        pass
                    self.pending = None
                self._control(name, slot, payload)
            except (_DeviceLeaseReplyPending, _DeviceLeaseControlNotSent, _DeviceLeaseRejected) as error:
                deferred = error
            except Exception as error:  # noqa: BLE001
                terminal = terminal or error
            else:
                releases.pop(i)
        if terminal is not None:
            raise terminal
        if deferred is not None:
            raise CommTeardownDeferred("SubWorker window retirement requires retry") from deferred

    def close(self):
        self._drain(ControlName.SUB_DOMAIN, self.mappings)
        self._drain(ControlName.BORROW_L3_DEVICE_EXPORT, self.owners)


def allocate(worker, name, members, windows, retain, reuse):
    from .orchestrator import _callback_frame_for, direct_control  # noqa: PLC0415

    resources = worker._building_run_resources
    if _callback_frame_for(worker) is None or resources is None:
        raise RuntimeError("SubWorker domain requires this Worker's orchestration callback")
    if not name or name in worker._live_global_domains:
        raise ValueError("expected a nonempty domain name unused by other topologies")
    config = _configuration(worker, members, windows, retain)
    existing = worker._live_domains.get(name)
    if existing is not None:
        if not reuse or not existing._is_subworker_domain:
            raise ValueError("domain name is already in use")
        for item in fields(config):
            if getattr(existing._config, item.name) != getattr(config, item.name):
                raise ValueError(f"SubWorker domain configuration differs at {item.name}")
        worker._use_domain(existing)
        return existing
    native = worker._orch._o if worker._orch is not None else None
    with direct_control(worker, native, "Worker.allocate_domain", allow_after_submit=True), worker._domain_control_mu:
        worker._check_domain_allocation_admission()
        with worker._alloc_id_lock:
            ref = CommDomainRef(worker._owner_instance_id, worker._next_alloc_id, 1)
            worker._next_alloc_id += 1
        transaction = _Transaction(worker, ref)
        handle = CommDomainHandle(
            name=name,
            workers=config.members,
            members=tuple(
                GlobalDomainMember(owner.worker_id, config.members[rank], chip.global_device_rank, rank)
                for rank, (owner, chip) in enumerate(config.topology[1:])
            ),
            allocation_id=ref.domain_id,
            ref=ref,
            mapping_size=min(exported.mapping_bytes for exported in config.window_buffers),
            requested_window_size=config.window_size,
            retain_after_run=config.retain_after_run,
            _release_fn=lambda released: worker._release_domain_handle(released, resources),
            _release_scope=worker._domain_release_scope,
        )
        handle._worker_slots = tuple(worker._subworker_slot(member) for member in config.members)
        handle._backend_release = transaction.close
        worker._live_domains[name] = handle
        try:
            transaction.open(config, handle._worker_slots)
            worker._use_domain(handle)
            handle._config = config
            return handle
        except BaseException:
            handle._released = True
            worker._release_domain_handle(handle, resources)
            raise
