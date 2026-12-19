# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Resolve WSE operands at submission and compare active accesses with the handoff plan."""

from collections import defaultdict
from dataclasses import dataclass

from simpler.task_interface import get_element_size

Core = tuple[int, int]


@dataclass(frozen=True)
class Address:
    owner: Core
    allocation: object
    offset: int
    nbytes: int
    dtype: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]


class SramLedger:
    """Snapshot the Worker's physical windows and unpadded allocation extents before launch."""

    def __init__(self, worker):
        self.windows = {}
        self.allocations = defaultdict(list)
        with worker._fixed_memory_lock:
            for owner, window in worker._fixed_sram_windows.items():
                self.windows[window.identity] = owner
            for buffer, origin, offset, _ in worker._fixed_allocations.values():
                if origin in self.windows and not buffer.closed:
                    self.allocations[origin].append((offset, buffer.nbytes, buffer.identity))
                    self.allocations[buffer.identity].append((0, buffer.nbytes, buffer.identity))
                    self.windows[buffer.identity] = self.windows[origin]

    def include_borrowed(self, worker, tensor, width):
        """Admit an exact live fixed range after ruling out overlapping reservations."""
        identity = tensor.buffer.identity
        start = tensor.byte_offset
        with worker._fixed_memory_lock:
            if identity in worker._fixed_allocations:
                return
            if (
                identity not in self.windows
                or width <= 0
                or start < 0
                or start + width > tensor.buffer.nbytes
                or (identity, start, width) not in worker._fixed_input_ranges
            ):
                raise ValueError("unknown or unprotected fixed input")
            for _, origin, offset, reserved in worker._fixed_allocations.values():
                if origin == identity and start < offset + reserved and offset < start + width:
                    raise ValueError("fixed input overlaps a reserved frame")
        interval = (start, width, (identity, start, width))
        if interval not in self.allocations[identity]:
            self.allocations[identity].append(interval)

    def resolve_native(self, arguments, record):
        """Select the window from the submitted TaskArgs in actual ABI order."""
        slot = record["window"]
        if not 0 <= slot < arguments.tensor_count():
            raise ValueError(f"invalid root window slot {slot}")
        return self.resolve(arguments.tensor(slot), record)

    def resolve(self, tensor, record=None):
        """Decode a TaskArgs Tensor or a native field relative to its actual root Tensor."""
        identity = tensor.buffer.identity
        if record is None:
            offset, dtype = tensor.byte_offset, tensor.dtype
            shape, strides = tuple(tensor.shapes), tuple(tensor.strides)
        else:
            offset, dtype = tensor.byte_offset + record["offset"], record["dtype"]
            shape, strides = tuple(record["shapes"]), tuple(record["strides"])
        if not shape or min(shape) <= 0 or len(strides) != len(shape) or min(strides) < 0:
            raise ValueError("invalid SRAM descriptor")
        size = get_element_size(dtype)
        span = size * (1 + sum((n - 1) * s for n, s in zip(shape, strides, strict=True)))
        if offset < tensor.byte_offset or offset % size or offset + span > tensor.buffer.nbytes:
            raise ValueError("misaligned or out-of-window SRAM operand")
        matches = [
            (allocation, offset - start)
            for start, length, allocation in self.allocations.get(identity, ())
            if start <= offset and offset + span <= start + length
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one live SRAM allocation for [{offset}, {offset + span}), got {len(matches)}")
        allocation, relative = matches[0]
        return Address(self.windows[identity], allocation, relative, span, int(dtype), shape, strides)


@dataclass(frozen=True)
class Transfer:
    primitive: str
    members: tuple[Core, ...]
    directory: tuple[int, ...]
    nbytes: int
    # Only populate these from an independent event ledger. Descriptors carry no clock.
    ready: int | None = None
    drain: int | None = None
    complete: int | None = None


@dataclass(frozen=True)
class Access:
    field: str
    rank: int
    executing: Core
    address: Address
    instruction: str
    direction: str
    transfer: Transfer | None = None

    def diagnostic(self, cause):
        return (
            f"{self.field} rank={self.rank} owner={self.address.owner} executing={self.executing} "
            f"{self.instruction} {self.direction}: {cause}"
        )


def physical_counts(accesses):
    """Count distinct compute Cores per field as local, same-Device peer and other Device."""
    counts = defaultdict(lambda: [set(), set(), set()])
    for access in accesses:
        if access.transfer is None:
            owner, core = access.address.owner, access.executing
            category = 0 if owner == core else 1 if owner[0] == core[0] else 2
            counts[access.field][category].add(core)
    return {name: tuple(map(len, groups)) for name, groups in counts.items()}


def check_physical(access):
    if access.direction not in ("read", "write") or not access.instruction:
        raise AssertionError(access.diagnostic("unclassified access"))
    if access.transfer is None and access.address.owner != access.executing:
        raise AssertionError(access.diagnostic("remote computation"))
    transfer = access.transfer
    if transfer is not None and (
        not transfer.primitive
        or not transfer.directory
        or access.executing not in transfer.members
        or access.address.owner not in transfer.members
        or not 0 < transfer.nbytes <= access.address.nbytes
    ):
        raise AssertionError(access.diagnostic("invalid communication"))


@dataclass(frozen=True)
class Payload:
    shard: int
    version: int
    encoding: str


@dataclass(frozen=True)
class Handoff:
    executing: Core
    payload: Payload
    first_use: int
    last_use: int
    transfer: Transfer | None = None


@dataclass(frozen=True)
class Replica:
    payload: Payload
    ready: int
    reuse: int


def validate_handoffs(accesses, plan, replicas):
    """Compare launch accesses with an independent role plan and producer ledger keyed by Address.

    Keys identify one active role. Use stage-qualified fields for distinct instructions or operands.
    Event ordinals describe happens-before order, with reuse exclusive.
    """
    remaining = dict(plan)
    if not remaining:
        raise AssertionError("empty handoff plan")
    for access in accesses:
        expected = remaining.pop((access.field, access.rank, access.direction), None)
        if expected is None:
            raise AssertionError(access.diagnostic("unexpected or duplicate role"))
        if (expected.transfer is None) != (access.transfer is None):
            raise AssertionError(access.diagnostic("wrong access class"))
        check_physical(access)
        if access.executing != expected.executing:
            raise AssertionError(access.diagnostic("wrong execution placement"))
        replica = replicas.get(access.address)
        if replica is None:
            raise AssertionError(access.diagnostic("unknown allocation, range or layout"))
        for field in ("shard", "version", "encoding"):
            if getattr(replica.payload, field) != getattr(expected.payload, field):
                raise AssertionError(access.diagnostic(f"wrong {field}"))
        if not replica.ready <= expected.first_use <= expected.last_use < replica.reuse:
            raise AssertionError(access.diagnostic("outside replica lifetime"))
        transfer = access.transfer
        if transfer is not None:
            if transfer.directory != expected.transfer.directory:
                raise AssertionError(access.diagnostic("wrong directory order"))
            if (
                transfer != expected.transfer
                or not transfer.primitive
                or access.executing not in transfer.members
                or access.address.owner not in transfer.members
                or not 0 < transfer.nbytes <= access.address.nbytes
                or transfer.ready is None
                or transfer.drain is None
                or transfer.complete is None
                or not replica.ready <= transfer.ready <= expected.first_use
                or not expected.last_use <= transfer.drain <= transfer.complete < replica.reuse
            ):
                raise AssertionError(access.diagnostic("invalid communication"))
    if remaining:
        raise AssertionError(f"missing active roles: {list(remaining)}")
