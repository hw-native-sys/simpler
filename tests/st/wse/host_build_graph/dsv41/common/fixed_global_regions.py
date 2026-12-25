# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Hold application-visible ranges through the last confirmed consumer.

The Worker owns and validates storage. A fixed window also admits cooperating
writers at caller-chosen offsets, including writes through a different GM home
or the root alias of a bounded SRAM allocation. Keep those writers out of live
payloads. Raw writes outside the application's exclusive session are not observable.
"""

import threading
import weakref
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

_lock = threading.Lock()
_claims = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class Region:
    """One contiguous physical range, with every valid home address in this Worker."""

    name: str
    starts: tuple
    size: int

    def __post_init__(self):
        if (
            not self.name
            or not self.starts
            or self.size <= 0
            or any(first < 0 or first > (1 << 64) - self.size for first in self.starts)
        ):
            raise ValueError("fixed region needs a bounded positive extent")


def region(name, address, size):
    if size > address.nbytes:
        raise ValueError(f"{name} exceeds its original fixed backing")
    return Region(name, (address.base,), size)


def global_region(name, memories, devices, offset, size):
    """Normalize a domain-relative offset against the participating home mappings."""
    if len(memories) != 1 or len(devices) != 1:
        raise ValueError("DSv4.1 fixed GM regions require one Device")
    if len(set(devices)) != 1:
        raise ValueError("DSv4.1 fixed GM regions require one selected Device")
    starts = []
    for memory, device in zip(memories, devices, strict=True):
        if memory.get_base_addr(coreid=0).identity != memory.get_base_addr(coreid=0, deviceid=device).identity:
            raise ValueError("pool physical Device differs from the selected Device")
        home = memory.get_base_addr(memory="global")
        if type(offset) is not int or offset < 0 or offset > home.nbytes - size:
            raise ValueError(f"{name} exceeds a selected home GM window")
        starts.append(home.base + offset)
    return Region(name, tuple(dict.fromkeys(starts)), size)


def _index(regions):
    intervals = sorted((a, a + r.size, r.name) for r in regions for a in r.starts)
    for left, right in zip(intervals, intervals[1:]):
        if right[0] < left[1]:
            raise ValueError(f"{right[2]} overlaps {left[2]} in one fixed write plan")
    return tuple(x[0] for x in intervals), intervals


def _overlap(index, start, end):
    starts, intervals = index
    i = bisect_right(starts, end - 1) - 1
    return intervals[i] if i >= 0 and start < intervals[i][1] else None


@dataclass
class _Session:
    # Retained allocations live until explicitly released. Discardable images
    # stay indexed only while a plan can still name them.
    retained: set = field(default_factory=set)
    images: weakref.WeakSet = field(default_factory=weakref.WeakSet)
    staged: weakref.WeakSet = field(default_factory=weakref.WeakSet)
    updates: set = field(default_factory=set)
    unsafe: bool = False
    registrations: dict = field(default_factory=dict)

    def require_ready(self):
        if self.unsafe or self.registrations:
            raise RuntimeError("unconfirmed layer call or registration requires Worker teardown")


def _session(worker):
    state = _claims.get(worker)
    if state is None:
        state = _claims[worker] = _Session()
    return state


def quarantine(worker):
    """Unconfirmed device reclamation prevents any further reuse."""
    with _lock:
        _session(worker).unsafe = True


def unresolved_registration(worker, handle, error):
    # An unregister error cannot tell us which side of registry removal failed.
    # Keep the token for teardown without retaining the exception's traceback.
    diagnostic = f"{type(error).__name__}: {error}"
    with _lock:
        _session(worker).registrations[id(handle)] = handle, diagnostic


def quarantined(worker):
    with _lock:
        state = _session(worker)
        return state.unsafe or bool(state.registrations)


def reclamation_pending(worker):
    with _lock:
        return _session(worker).unsafe


def occupied_ranges(worker, window):
    """Return sorted relative [start, end) ranges in window occupied by retained or active fixed regions."""
    base = window.base
    limit = base + window.nbytes
    with _lock:
        state = _claims.get(worker)
        if state is None:
            return ()
        sources = [owner.index[1] for owner in state.retained]
        sources.extend(image.index[1] for image in state.images if image.pending or image._readers)
        sources.extend(image.index[1] for image in state.staged)
        sources.extend(image.index[1] for image in state.updates)
    ranges = []
    for intervals in sources:
        for start, end, _ in intervals:
            if end <= base or start >= limit:
                continue
            ranges.append((max(start, base) - base, min(end, limit) - base))
    return tuple(sorted(ranges))


def publication(worker, address):
    """Look up an existing owner, never infer successful publication from the address."""
    with _lock:
        state = _session(worker)
        state.require_ready()
        for item in state.retained:
            if item.record is not None and _overlap(item.index, address, address + 1):
                return item.record()
    return None


def _validate(worker, writes, permit, replacing):
    state = _session(worker)
    state.require_ready()
    retained = state.retained
    if permit is not None and (permit.holder not in retained or permit.holder.writing is not permit):
        raise ValueError("publication no longer owns its destination")
    for target in writes:
        for a in target.starts:
            end = a + target.size
            if permit is not None:
                permit.check(a, end)
            for owner in retained:
                if replacing and owner.replaceable:
                    continue
                conflict = _overlap(owner.index, a, end)
                if conflict is None:
                    continue
                if permit is not None and permit.holder is owner:
                    continue
                raise ValueError(f"{target.name} overlaps retained {conflict[2]} in this Worker")


def _check_inflight(state, regions):
    if any(_overlap(image.index, a, a + r.size) for image in state.updates for r in regions for a in r.starts):
        raise ValueError("claim overlaps an in-flight update")


class Image:
    """One content generation, including every address that can change it."""

    def __init__(self, worker, regions, *, batch=None, deferred=None):
        self.regions = tuple(regions)
        self.index = _index(self.regions)
        self.worker = weakref.ref(worker)
        self.revision = 0
        self._readers = Counter()
        self.retiring = None
        self.pending = False
        self._credit = None, 0
        self.staged = batch
        self.deferred = deferred
        if batch is None:
            with _lock:
                state = _session(worker)
                state.require_ready()
                _check_inflight(state, self.regions)
                state.images.add(self)
        else:
            if deferred is not None:
                self.full_index = _index((*self.regions, deferred))
            batch.callback(self._retire_batch, weakref.ref(batch))
            with _lock:
                _session(worker).staged.add(self)

    def _check(self, worker, revision, batch=None):
        state = _session(worker)
        state.require_ready()
        local = batch is not None and self.staged is batch
        if (
            self.worker() is not worker
            or revision != self.revision
            or self.pending
            or not local
            and (self not in state.images or self.deferred is not None)
        ):
            raise ValueError("fixed content generation was replaced or is incomplete")

    def require(self, worker, revision, *, batch=None):
        with _lock:
            self._check(worker, revision, batch)

    @property
    def readers(self):
        return sum(self._readers.values())

    def retain(self, worker, stack):
        owner = weakref.ref(stack)
        with _lock:
            self._check(worker, self.revision)
            self._readers[owner] += 1
        try:
            stack.callback(self._release, owner)
        except BaseException:
            self._release(owner)
            raise

    def _retire_batch(self, owner):
        if self.staged is None and owner in self._readers:
            self._release(owner)
        self.close()

    def retire_with(self, batch, *, cleanup=None):
        """Only the reader closed by this native batch can retire on its replacement."""
        owner = weakref.ref(batch if cleanup is None else cleanup)
        with _lock:
            self._check(batch.worker, self.revision)
            if owner not in self._readers:
                raise ValueError("missing original batch reader")
            self.retiring = owner

    def _release(self, owner):
        with _lock:
            self._readers[owner] -= 1
            if not self._readers[owner]:
                del self._readers[owner]
                if self.retiring == owner:
                    self.retiring = None

    def close(self):
        worker = self.worker()
        if worker is not None:
            with _lock:
                if self.pending or self.readers:
                    raise ValueError("cannot close a fixed image during a read or in-flight update")
                self.staged = None
                state = _session(worker)
                state.images.discard(self)
                state.staged.discard(self)

    def publish_pool(self, worker, batch, hold):
        """Adopt the single completed GM copy while its exclusive reservation is still live."""
        with _lock:
            state = _session(worker)
            state.require_ready()
            if (
                self.worker() is not worker
                or self not in state.images
                or self.revision != 0
                or self.pending
                or self.staged is not None
                or not self._readers[weakref.ref(batch)]
                or self.deferred is None
                or hold not in state.retained
                or hold.regions != (self.deferred,)
                or hold.writing is not None
                or hold.remaining != 0
            ):
                raise ValueError("incomplete batch main pool publication")
            self.index = self.full_index
            self.regions = (*self.regions, self.deferred)
            self.deferred = None

    def _updates(self, writes):
        # Canonicalize a single-home write as well as a complete multi-home row.
        by_base = {base: r for r in self.regions for base in r.starts}
        normalized = []
        for target in writes:
            positions = set()
            for start in target.starts:
                end = start + target.size
                hit = _overlap(self.index, start, end)
                if hit is None or start < hit[0] or end > hit[1]:
                    raise ValueError("cache update outside initialized image")
                positions.add(tuple(a + start - hit[0] for a in by_base[hit[0]].starts))
            if len(positions) != 1:
                raise ValueError("one cache update must refer to the same row at every home")
            normalized.append(Region(target.name, positions.pop(), target.size))
        if not normalized:
            raise ValueError("empty cache update")
        _index(normalized)
        return tuple(normalized)

    def complete(self, worker, *, revision=None, error=None):
        """A confirmed callback may retire only its original in-place update."""
        with _lock:
            state = _session(worker)
            if (
                self.worker() is not worker
                or self not in state.updates
                or not self.pending
                or self not in state.images
                or (revision is not None and revision != self.revision)
            ):
                raise ValueError("missing current cache update")
            state.updates.remove(self)
            self.pending = False
            permit, limit = self._credit
            self._credit = None, 0
            if permit is not None:
                if (
                    permit.holder.writing is permit
                    and permit.updating is self
                    and permit.cursor == limit
                    and error is None
                ):
                    permit.updating = None
                    permit.holder._last_update = (self, self.revision + 1, permit.allowed)
                else:
                    state.images.discard(self)
                    if error is None:
                        raise ValueError("incomplete ordered cache update")
                    return
            if error is None:
                self.revision += 1
            else:
                state.images.discard(self)


def _affected(worker, writes, *, replacing=False):
    affected = []
    for image in _session(worker).images:
        if any(_overlap(image.index, a, a + r.size) for r in writes for a in r.starts):
            if image.pending or any(not replacing or key != image.retiring for key in image._readers):
                raise ValueError("write overlaps retained fixed content reader or in-flight update")
            affected.append(image)
    return affected


def activate_batch(batch, images):
    """Commit the fixed SRAM subset at the last planning point before native initialization."""
    staged = [image for image in images if image.staged is batch]
    if not staged:
        return
    writes = tuple(r for image in staged for r in image.regions)
    _index(writes)
    worker = batch.worker
    with _lock:
        _validate(worker, writes, None, False)
        for image in staged:
            image._check(worker, 0, batch)
        state = _session(worker)
        for old in _affected(worker, writes):
            state.images.discard(old)
        for image in staged:
            state.staged.discard(image)
            state.images.add(image)
            image.staged = None
            image._readers[weakref.ref(batch)] += 1


def hold_static(batch, name, operands):
    """Keep a batch's own initial bytes and peer directories stable through its last replay."""
    image = Image(batch.worker, (region(name, v.address, v.nbytes) for v in operands), batch=batch)
    activate_batch(batch, (image,))
    return image


def begin_writes(worker, writes, *, permit=None, update=None):
    """Check every reader first. Keep the authorized updater indexed until its fence."""
    writes = tuple(writes)
    with _lock:
        image = None
        if update is not None:
            image, revision = update
            image._check(worker, revision)
            writes = image._updates(writes)
        _validate(worker, writes, permit, False)
        if permit is not None:
            permit.expect(writes)
        affected = _affected(worker, writes)
        if permit is not None:
            if permit.active is not None or permit.updating is not None:
                raise ValueError("previous publication write is still in-flight")
            permit.active = writes
            permit.updating = image
        state = _session(worker)
        for old in affected:
            if old is not image:
                state.images.discard(old)
        if image is not None:
            state.updates.add(image)
            image.pending = True
            image._credit = permit, permit.cursor + len(writes) if permit is not None else 0
    return writes


def written(permit, writes):
    if permit is not None:
        with _lock:
            permit.expect(writes)
            if permit.active != tuple(writes):
                raise ValueError("publication completed without the original ordered writes")
            permit.active = None
            permit.cursor += len(writes)


def allocated(worker, addresses):
    """A new allocation replaces any old raw content even if later rolled back."""
    begin_writes(worker, (Region("allocation", (a.base,), (a.nbytes + 127) // 128 * 128) for a in addresses))


def preflight(worker, writes, *, permit=None, replacing=False, disjoint=False, update=None):
    """Validate an entire write set before its first upload, then again at delayed use."""
    writes = tuple(writes)
    if disjoint:
        _index(writes)
    with _lock:
        if update is not None:
            image, revision = update
            image._check(worker, revision)
            writes = image._updates(writes)
        _validate(worker, writes, permit, replacing)
        _affected(worker, writes, replacing=replacing)


def check_frame_writes(worker, writes, owner):
    """Verify the exact internal ranges when the enclosing layer has already claimed its frames."""
    if owner is None:
        preflight(worker, writes)
        return
    with _lock:
        state = _session(worker)
        state.require_ready()
        if owner.worker() is not worker or owner not in state.retained:
            raise ValueError("storage generation no longer live in this Worker")
        if owner.writing is not None or owner.remaining != 0:
            raise ValueError("frame publication is incomplete")
        for region in writes:
            for start in region.starts:
                end = start + region.size
                claim = _overlap(owner.index, start, end)
                if claim is None or start < claim[0] or end > claim[1]:
                    raise ValueError("kernel write is outside the owning layer frame")
        _check_inflight(state, writes)
        _affected(worker, writes)


def stable_parts(regions, writes):
    """Keep immutable bytes of packed SRAM uploads, including guards and read-only padding."""
    if not writes:
        return tuple(regions)
    starts, spans = _index(writes)
    parts = []
    for source in regions:
        if len(source.starts) > 1:
            # Only local SRAM has mutable slices. GM directories remain intact.
            if any(_overlap((starts, spans), a, a + source.size) for a in source.starts):
                raise ValueError("runtime write overlaps shared fixed metadata")
            parts.append(source)
            continue
        (start,) = source.starts
        end = start + source.size
        index = max(0, bisect_right(starts, start) - 1)
        while index < len(spans) and spans[index][0] < end:
            left, right, _ = spans[index]
            if start < left:
                parts.append(Region(source.name, (start,), left - start))
            start = max(start, right)
            index += 1
        if start < end:
            parts.append(Region(source.name, (start,), end - start))
    return tuple(parts)


def submit(worker, entry, *, readers, callback=None):
    """Submit a caller-owned root handle and retain inputs through actual retirement."""
    from simpler.worker import RunReclamationUnconfirmed  # noqa: PLC0415

    with ExitStack() as pending:
        for image in dict.fromkeys(readers):
            image.retain(worker, pending)
        held = pending.pop_all()
    retired = False

    def completed(error):
        nonlocal retired
        if retired:
            raise ValueError("raw submission already retired")
        retired = True
        if isinstance(error, RunReclamationUnconfirmed):
            quarantine(worker)
            return
        try:
            if callback is not None:
                callback(error)
        finally:
            held.close()

    try:
        return worker.submit(entry, completion_callback=completed)
    except BaseException:
        if not retired:
            quarantine(worker)
        raise


def check_upload(worker, address, size, *, permit=None):
    return begin_writes(worker, (region("upload", address, size),), permit=permit)


def check_targets(worker, tensors, *, permit=None):
    return begin_writes(
        worker, (Region("runtime destination", (a,), n) for a, n in map(native_span, tensors)), permit=permit
    )


def arguments(args):
    """Freeze the actual task operands and scalar order at plan construction."""
    return (
        tuple((args.tag(i), args.transfer(i), args.tensor(i)) for i in range(args.tensor_count())),
        tuple(args.scalar(i) for i in range(args.scalar_count())),
    )


def check_tasks(worker, tasks):
    """Revalidate delayed fixed-frame destinations against transferred readers."""
    from simpler.task_interface import TensorArgType  # noqa: PLC0415

    check_targets(
        worker,
        (args.tensor(i) for args in tasks for i in range(args.tensor_count()) if args.tag(i) != TensorArgType.INPUT),
    )


class _Writer:
    def __init__(self, holder, allowed):
        self.holder = holder
        self.index = _index(allowed)
        self.allowed = allowed
        self.cursor = 0
        self.active = None
        self.updating = None

    def expect(self, writes):
        if self.holder.writing is not self or self.cursor + len(writes) > len(self.allowed):
            raise ValueError("extra write to closed or exhausted publication")
        for i, actual in enumerate(writes, self.cursor):
            target = self.allowed[i]
            if actual.size != target.size or not set(actual.starts).issubset(target.starts):
                raise ValueError(f"wrong publication destination or order at {i} for {target.name}")

    def check(self, start, end):
        item = _overlap(self.index, start, end)
        if item is None or start < item[0] or end > item[1]:
            raise ValueError("write exceeds its authorized publication range")


class Reservation:
    """One existing binding or transferred reader owns this set, never a raw address."""

    def __init__(self, worker, regions, *, replacing=False, publications=0):
        self.worker = weakref.ref(worker)
        self.regions = tuple(regions)
        self.index = _index(self.regions)
        self.replaceable = False
        self.record = None
        self.writing = None
        self.remaining = publications
        self._last_update = None
        self._replay_targets = None
        with _lock:
            _validate(worker, self.regions, None, replacing)
            state = _session(worker)
            _check_inflight(state, self.regions)
            state.retained.add(self)

    def require_live(self, worker):
        with _lock:
            state = _session(worker)
            state.require_ready()
            if self.worker() is not worker or self not in state.retained:
                raise ValueError("storage generation no longer live in this Worker")

    def require_published(self, worker):
        self.require_live(worker)
        if self.writing is not None or self.remaining != 0:
            raise ValueError("operand publication is incomplete")

    @contextmanager
    def writer(self, ranges):
        """Grant only the scheduled initialization or device update, through its wait."""
        worker = self.worker()
        self.require_live(worker)
        if self.writing is not None or self.remaining <= 0:
            raise ValueError("no further publication is authorized")
        ranges = tuple(ranges)
        for target in ranges:
            for first in target.starts:
                item = _overlap(self.index, first, first + target.size)
                if item is None or first < item[0] or first + target.size > item[1]:
                    raise ValueError("publication target is outside the retained operand")
        permit = _Writer(self, ranges)
        with _lock:
            if self.writing is not None or self.remaining <= 0 or self not in _session(worker).retained:
                raise ValueError("no further publication is authorized")
            if self._replay_targets is not None and ranges != self._replay_targets:
                raise ValueError("replay must use the same ordered update destinations")
            _affected(worker, ranges)
            self.writing = permit
            try:
                _validate(worker, ranges, permit, False)
            except BaseException:
                self.writing = None
                raise
        try:
            yield self.writing
            if self.writing.updating is not None:
                raise ValueError("incomplete publication update fence")
            if self.writing.cursor != len(ranges) or self.writing.active is not None:
                raise ValueError("publication did not write every authorized target")
        except BaseException:
            self.remaining = -1
            raise
        else:
            self.remaining -= 1
        finally:
            self.writing = None

    def close(self):
        worker = self.worker()
        if worker is not None:
            with _lock:
                if self.writing is not None:
                    raise ValueError("cannot release an active writer")
                state = _session(worker)
                if not state.unsafe:
                    state.retained.discard(self)


def renew_updates(worker, versions):
    """Admit one replay of a completed group, with no partial grants."""
    with _lock:
        state = _session(worker)
        state.require_ready()
        updates = []
        for holder, image, revision in versions:
            if (
                holder.worker() is not worker
                or holder not in state.retained
                or holder.replaceable
                or holder.remaining != 0
                or holder.writing is not None
                or holder._last_update is None
                or holder._last_update[:2] != (image, revision)
                or image.readers
            ):
                raise ValueError("replay requires the latest unborrowed cache publication")
            image._check(worker, revision)
            targets = holder._last_update[2]
            _affected(worker, targets)
            updates.append((holder, targets))
        if not updates or len({h for h, _ in updates}) != len(updates):
            raise ValueError("expected distinct replay publications")
        for holder, targets in updates:
            holder._replay_targets = targets
            holder.remaining = 1


@contextmanager
def reservation(worker, regions, *, publications=0):
    held = Reservation(worker, regions, publications=publications)
    try:
        yield held
    finally:
        held.close()


def native_span(tensor):
    """Return a validated fixed-window Tensor's actual strided byte interval."""
    from simpler.buffer import BackendKind  # noqa: PLC0415
    from simpler.task_interface import get_element_size  # noqa: PLC0415

    if tensor.buffer.backend_kind != BackendKind.VMM_WINDOW or len(tensor.buffer.body) != 8:
        raise ValueError("fixed memory input needs a native VMM window descriptor")
    extent = int(get_element_size(tensor.dtype)) * (
        1 + sum((size - 1) * stride for size, stride in zip(tensor.shapes, tensor.strides, strict=True))
    )
    return int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset, extent
