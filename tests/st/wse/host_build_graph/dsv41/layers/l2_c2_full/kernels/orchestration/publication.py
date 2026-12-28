# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lifetime of an L2 input generation and its eight transferable result frames."""

import json
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np

from .....common import fixed_global_regions as storage
from .....common.c1_cache import allocate_cache
from .....common.deployment import LI_GROUPS, SOURCE_REVISION
from .....common.index_cache_binding import index_target_spans
from .terminals import completed_fields


def _allocation(tensor):
    # The retained object is the whole allocator reservation, including its 128 B tail.
    start, _ = storage.native_span(tensor)
    return storage.Region("L2 allocation", (start - tensor.byte_offset,), (tensor.buffer.nbytes + 127) // 128 * 128)


def _front_operands(front):
    for name in ("query", "window"):
        descriptor = front["outputs"][name]
        if "ranks" in descriptor:
            continue
        for child, cores in enumerate(descriptor["cores"]):
            for core in cores:
                yield descriptor["operands"][child][core]


def tensor_identity(tensor):
    return (
        tensor.buffer.identity,
        storage.native_span(tensor),
        tensor.byte_offset,
        tuple(tensor.shapes),
        tuple(tensor.strides),
        tensor.dtype,
    )


def front_identity(front):
    return tuple((v.device, v.child, v.core, tensor_identity(v.tensor)) for v in _front_operands(front))


def _hold(worker, targets, stack, *, replacing=False, publications=0):
    hold = storage.Reservation(worker, targets, replacing=replacing, publications=publications)
    stack.callback(hold.close)
    return hold


class Sources:
    """Own the layer inputs across planning, initialization, execution and replay."""

    def __init__(self, binding, inputs, memory, main, provenance):
        self.worker = binding.worker
        self.provenance = _serialized(list(provenance))
        self.stack = binding.calls.resources
        self.reader = ExitStack()
        self.stack.callback(self.reader.close)
        index = []
        self.fields = allocate_cache(self.worker, inputs, memory, main, index, self.reader, self.stack)
        storage.preflight(self.worker, (*main, *index), replacing=True, disjoint=True)
        self.main = _hold(self.worker, main, self.reader, replacing=True, publications=2)
        self.index = _hold(self.worker, index, self.stack, replacing=True, publications=2)
        self.retained = [self.main, self.index]
        self.frame_owner = None
        self.published = None
        self.terminals = None
        self.edge = None

    def release(self):
        # SramBinding can start synchronous rollback before the submit error is
        # returned. The caller must settle both writers first in that case.
        if self.main.writing is None and self.index.writing is None:
            self.stack.close()

    def authorize_replay(self, previous_run):
        edge = self.edge
        if (
            previous_run is None
            or edge is None
            or edge.producer is not self.published
            or edge.submitted is not previous_run
            or self.published.last_run is not previous_run
            or edge.terminals is not None
            or edge.receipt is not None
            or edge.exported is not None
        ):
            raise ValueError("only the unexported last completed invocation can replay")
        self.published.require_live()
        storage.renew_updates(self.worker, self.published.versions)

    def update_key(self, pages, start):
        targets = index_target_spans(self.worker, pages, start, 4)
        return self.index.writer(storage.region("K row", e.address, e.nbytes) for row in targets for e in row)

    def require_live(self, worker):
        for owner in self.retained:
            owner.require_published(worker)


@dataclass(frozen=True)
class Frames:
    scan: object
    roots: object
    attention: object

    def require_live(self, worker):
        for owner in (self.scan, self.roots, self.attention):
            owner.require_live(worker)


def hold_frames(sources, scan, attention, tensors):
    """Protect full allocations and their alignment tails, including indirect sources."""
    worker = sources.worker
    roots = {scan.output_addresses["selected_positions"][group[0]].address.identity for group in LI_GROUPS}
    if len(roots) != 8:
        raise ValueError("selection requires eight original allocations")
    scan_ids = {ep.address.identity for ep in scan.arenas.values()}
    attention_ids = {a.identity for group in attention["allocations"] for a in group}
    # Cache replicas already have separate publication and reader lifetimes.
    caches = {a.identity for field in sources.fields.values() for a in field.values()}
    areas = [{}, {}, {}, {}]
    for tensor in tensors:
        identity = tensor.buffer.identity
        if identity in caches:
            continue
        if identity in roots:
            kind = 1
        elif identity in scan_ids:
            kind = 0
        elif identity in attention_ids:
            kind = 2
        else:
            kind = 3
        areas[kind][identity] = _allocation(tensor)
    if set(areas[1]) != roots or set(areas[0]) | roots != scan_ids or set(areas[2]) != attention_ids:
        raise ValueError("missing Scan or attention allocation in the real dispatch")
    sources.frame_owner = _hold(worker, areas[3].values(), sources.stack)
    sources.retained.append(sources.frame_owner)
    return Frames(
        _hold(worker, areas[0].values(), scan.cleanup),
        _hold(worker, areas[1].values(), scan.terminals),
        _hold(worker, areas[2].values(), attention["cleanup"]),
    )


def _serialized(record):
    return json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _roots(binding):
    return tuple(binding.outputs["selected_positions"][group[0]] for group in LI_GROUPS)


def _signature(sources):
    return tuple((e.child, e.device_id, e.core, e.nbytes, e.address.base, e.address.identity) for e in sources)


@dataclass(frozen=True)
class Terminals:
    """Facts captured at the real L2 tail wait, independent of the submitted acceptance."""

    worker: object
    devices: tuple
    stages: tuple
    edge_run: object
    roots: tuple
    owners: tuple
    homes: tuple
    shape: tuple
    page_bytes: bytes
    image: object
    revision: int
    basis: str
    fields: object
    provenance: bytes

    @classmethod
    def completed(cls, binding, edge):
        runs = binding.calls.completed
        if not runs or edge.submitted is not edge.producer.last_run or edge.submitted is not runs[-1]:
            raise ValueError("the selected invocation must complete the actual layer tail")
        main = binding.outputs["main_cache"]
        pool = main["pool"]
        roots = _roots(binding)
        fields = {}
        if "engram_y" not in binding.outputs and not binding.stages["ffn"]["keep_down_shards"]:
            fields = completed_fields(binding)
        return cls(
            binding.worker,
            tuple(binding.device_ids),
            runs,
            edge.submitted,
            roots,
            _signature(roots),
            tuple(pool["home_tensors"]),
            tuple(pool["shape"]),
            main["table"].tobytes(),
            main["pages"]["image"],
            pool["generation"].revision,
            edge.producer.basis,
            fields,
            edge.producer.ownership.provenance,
        )

    def verify(self, binding, edge):
        edge.held.roots.require_live(self.worker)
        edge.producer.ownership.main.require_published(self.worker)
        main = binding.outputs["main_cache"]
        pool = main["pool"]
        if (
            binding.worker is not self.worker
            or edge.terminals is not self
            or edge.producer.ownership.terminals is not self
            or edge.producer.ownership.edge is not edge
            or edge.completed is not self.stages
            or edge.producer.binding is not binding
            or binding.stages["scan_attention"] is not edge
            or binding.calls.completed is not self.stages
            or len(binding.runs) != len(self.stages)
            or any(a is not b for a, b in zip(binding.runs, self.stages, strict=True))
            or edge.submitted is not self.edge_run
            or binding.completion is not self.stages[-1]
            or tuple(binding.device_ids) != self.devices
            or binding.layer_contract["index_cache_basis"] != self.basis
            or _signature(_roots(binding)) != self.owners
            or tuple(pool["home_tensors"]) != self.homes
            or tuple(pool["shape"]) != self.shape
            or main["pages"]["image"] is not self.image
            or main["table"].tobytes() != self.page_bytes
        ):
            raise ValueError("L2 lease no longer names its completed production generation")
        self.image.generation.require(self.worker, self.revision)
        self.image.verify(self.worker, self.devices, main["pages"], words=main["table"])
        if pool["generation"] is not self.image.generation:
            raise ValueError("L2 main pool generation changed")

    def verify_all(self, binding, edge):
        self.verify(binding, edge)
        edge.producer.require_live()
        current = completed_fields(binding)
        if current.keys() != self.fields.keys():
            raise ValueError("terminal field set changed after completion")
        for name, field in self.fields.items():
            other = current[name]
            field.verify(name, other.owners, other.endpoints, other.shape, other.dtype)
            if tuple(map(tensor_identity, field.allocations)) != tuple(map(tensor_identity, other.allocations)):
                raise ValueError(f"{name}: terminal producer allocation changed")


@dataclass(frozen=True)
class Acceptance:
    terminals: Terminals
    manifest: bytes
    run_id: str


def _check_entry(entry, source, owner):
    if (
        entry["owner"],
        entry["child"],
        entry["device_id"],
        entry["core"],
        entry["bytes"],
        entry["address"],
        entry["backing_identity"],
    ) != (
        owner,
        source.child,
        source.device_id,
        source.core,
        source.nbytes,
        source.address.base,
        repr(source.address.identity),
    ):
        raise ValueError("L2 acceptance has a different physical owner or backing")


def prepare_acceptance(binding, manifest):
    """Finish every fallible check while this archive is still private."""
    edge = binding.stages["scan_attention"]
    terms = edge.terminals
    if edge.receipt is not None or edge.remapped or terms is None or not terms.fields:
        raise ValueError("only the completed original L2 deployment can publish an acceptance")
    terms.verify_all(binding, edge)
    outputs = manifest["outputs"]
    if (
        manifest["status"] != "PASS"
        or manifest["backend"] != "simpler-native-wsesim-layer-v1"
        or manifest["layer"] != 2
        or manifest["case"] not in ("l2_c2_full", "l2_c2_full_128k")
        or not manifest["run_id"]
        or manifest["source_revision"] != SOURCE_REVISION
        or manifest["index_cache_basis"] != terms.basis
        or _serialized(manifest["provenance"]) != terms.provenance
        or tuple(row["device_id"] for row in manifest["topology"]) != terms.devices
        or outputs.keys() != manifest["comparisons"].keys()
        or outputs.keys() != terms.fields.keys()
        or not all(test["passed"] for test in manifest["comparisons"].values())
        or len(outputs) != 118
        or sum(len(record["owners"]) for record in outputs.values()) != 350
    ):
        raise ValueError("L2 handoff requires every original numerical comparison and owner")
    for name, field in terms.fields.items():
        for entry, ep, rank in zip(outputs[name]["owners"], field.endpoints, field.owners, strict=True):
            _check_entry(entry, ep, rank)
            if tuple(entry["shape"]) != field.shape or entry["storage_dtype"] != field.dtype:
                raise ValueError(f"{name}[{rank}]: L2 acceptance storage layout changed")
    return Acceptance(terms, _serialized(manifest), manifest["run_id"])


@dataclass(eq=False)
class SelectionLease:
    storage: object
    accepted: Acceptance
    cleanup: ExitStack
    state: str = "ready"
    reader: object = None

    def require_reader(self, batch, devices, pool):
        """Only the receiving layer may consume this loan during its active batch."""
        edge = self.storage.stages["scan_attention"]
        terms = self.accepted.terminals
        if (
            self.state != "reading"
            or self.reader is None
            or self.reader.batch is not batch
            or self.reader.worker is not batch.worker
            or terms.worker is not batch.worker
            or terms.devices != devices
            or self.reader.device_ids != devices
            or edge.exported is not self
            or edge.receipt is not self.accepted
            or pool is not self.storage.outputs["main_cache"]["pool"]
        ):
            raise ValueError("attention requires the active L2 selection lease")
        terms.verify(self.storage, edge)
        return terms, tuple(edge.scan.frames[t, 0].count for t in range(8))

    def verify(self, worker, native):
        terms = self.accepted.terminals
        edge = self.storage.stages["scan_attention"]
        if (
            self.state != "ready"
            or edge.exported is not self
            or edge.receipt is not self.accepted
            or native["lease"] is not self
            or native["storage"] is not self.storage
            or native["worker"] is not worker
            or terms.worker is not worker
            or native["layer"] != 2
            or native["source_revision"] != SOURCE_REVISION
            or tuple(native["device_ids"]) != terms.devices
            or native["completion"] is not terms.stages[-1]
            or native["selection_run_id"] != self.accepted.run_id
            or native["pool_run_id"] != self.accepted.run_id
            or _signature(native["selection_sources"]) != terms.owners
            or tuple(native["home_tensors"]) != terms.homes
            or tuple(native["pool_shape"]) != terms.shape
            or not np.array_equal(native["table"], np.frombuffer(terms.page_bytes, "<u4"))
        ):
            raise ValueError("invalid L2 selection lease")
        terms.verify(self.storage, edge)

    def release(self):
        if self.state != "ready" or self.storage.stages["scan_attention"].exported is not self:
            raise ValueError("L2 selection lease is busy or already released")
        self.state = "released"
        self.cleanup.close()


def require_acceptance(binding, acceptance):
    """Verify the completed generation before either type of L3 handoff."""
    edge = binding.stages["scan_attention"]
    accepted = edge.receipt
    if accepted is None or _serialized(acceptance) != accepted.manifest or edge.exported is not None:
        raise ValueError("L2 resident handoff requires this invocation's unused acceptance")
    edge.producer.require_live()
    terms = accepted.terminals
    terms.verify_all(binding, edge)
    return accepted


def resident_outputs(binding, *, acceptance):
    """Transfer the original allocations only after their complete successful export."""
    accepted = require_acceptance(binding, acceptance)
    edge = binding.stages["scan_attention"]
    terms = accepted.terminals
    lease = SelectionLease(binding, accepted, ExitStack())
    native = dict(
        lease=lease,
        worker=terms.worker,
        device_ids=terms.devices,
        storage=binding,
        completion=terms.stages[-1],
        layer=2,
        source_revision=SOURCE_REVISION,
        selection_run_id=accepted.run_id,
        pool_run_id=accepted.run_id,
        home_tensors=terms.homes,
        pool_shape=terms.shape,
        table=binding.outputs["main_cache"]["table"],
        selection_sources=terms.roots,
    )
    sources = edge.producer.ownership
    sources.main.replaceable = False
    edge.held.roots.replaceable = False
    lease.cleanup.callback(sources.reader.pop_all().close)
    lease.cleanup.callback(edge.scan.terminals.pop_all().close)
    edge.held.roots.record = weakref.ref(lease)
    edge.exported = lease
    return native


@contextmanager
def borrow_selection(binding, native):
    """Keep the selection reader until paged attention and the receiving layer have drained."""
    if native is None:
        yield None
        return
    lease = native["lease"]
    if type(lease) is not SelectionLease:
        raise ValueError("invalid L2 selection lease owner")
    lease.verify(binding.worker, native)
    terms = lease.accepted.terminals
    if terms.devices != binding.device_ids:
        raise ValueError("L2 lease belongs to another physical placement")
    lease.state = "reading"
    lease.reader = binding
    try:
        terms.stages[-1].wait(timeout=1200)
        yield terms
    except BaseException:
        lease.state = "quarantined" if binding.calls.quarantined else "ready"
        raise
    finally:
        lease.reader = None
    lease.state = "ready"
    lease.release()
