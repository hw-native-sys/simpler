# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Successful C1 header publication from one ordered root per token."""

import weakref
from contextlib import ExitStack, contextmanager

from . import fixed_global_regions as storage
from .index_scan_inputs import CAND_POOL, SELECTION, query_groups
from .tensor_transfer import Endpoint
from .topology import FA_GROUPS

_BYTES = 4 * CAND_POOL


class Publication:
    """The candidate header copies and their originating cache share one lifetime."""

    def __init__(self, binding, scan, main, index, start):
        self.binding = binding
        self.devices = binding.device_ids
        self.start = start
        self.scan = scan
        self.before = binding.calls.completed
        self.completed = None
        self.roots = tuple(scan.output_addresses["candidate_blocks"][g[0]] for g in query_groups(3))
        self.targets = tuple(scan.outputs["cand_pool"][rank] for rank in range(120))
        self.check_plan(scan)
        self.index = index
        self.images = {
            name: index[name]["image"] for name in ("split_k", "split_s", "split_pages", "combined_k", "combined_pages")
        }
        self.stack = ExitStack()
        self.owner = binding
        self.reader = None
        self.pages = {}
        self.selection = None
        self.pool = main["pool"]
        self.generation = self.pool["generation"]
        self.revision = self.generation.revision + 1
        self.shape = tuple(self.pool["shape"])
        self.offset = self.pool["global_offset"]
        self.index_generation = self.images["split_k"].generation
        self.index_revision = self.index_generation.revision + 1
        self.table = main["table"].tobytes()
        self.homes = tuple(self.pool["home_tensors"])
        self.held = storage.Reservation(binding.worker, scan.fixed_regions, publications=1)
        self.stack.callback(self.held.close)
        binding.calls.resources.callback(self.release, binding)
        binding.candidate_publication = self

    def release(self, owner):
        """Release a retired owner, or abandon an unconsumed handoff after a confirmed failure."""
        if self.owner is owner and self.reader is None and not storage.reclamation_pending(owner.worker):
            self.stack.close()
            self.owner = None

    def retire_batch(self):
        """Only the active producer batch can offer its GM pool for replacement."""
        # A loan that survives batch retirement must stay protected until the final reader closes.
        self.binding.indexed.cache.sources.main.replaceable = False
        self.release(self.binding)

    @contextmanager
    def borrow(self, owner, successor):
        if self.owner is not owner or self.reader is not None:
            raise ValueError("the C1 producer already handed off its fixed storage")
        self.reader = successor
        try:
            yield
        except BaseException:
            # The old batch callback may already have run. Keep the real stack
            # here for the original caller's retry or explicit release.
            if not storage.reclamation_pending(successor.worker):
                self.reader = None
            raise
        successor.stages["front"]["cleanup"].callback(self.release, successor)
        successor.candidate_publication = self
        self.owner = successor
        self.reader = None

    def retain_pages(self, table):
        """Retain the completed producer's reader prefixes across both downstream calls."""
        worker = self.binding.worker
        self.held.require_published(worker)
        if self.pages or self.completed is None or table.tobytes() != self.table:
            raise ValueError("external C1 pages differ from the original ordered table")
        indexed = self.binding.indexed
        fa = indexed.attention
        pages = {key: row["pages"] for key, row in fa["endpoints"].items() if "pages" in row}
        required = {
            (token, lane) for token in range(8) for lane in range(1, 1 + min(4, (self.start + token + 128) // 128))
        }
        if len(pages) != len(required) or {(t, lane) for t, _, lane in pages} != required:
            raise ValueError("C1 requires one primary reader per active cache segment")
        self.main_owner = indexed.cache.sources.main
        self.main_owner.require_published(worker)
        shared = {ep.address.base for ep in indexed.cache.main_cache["pages"]["endpoints"].values()}
        regions = []
        for key, ep in pages.items():
            _check_lane(ep, key, self.devices, 4 * ((self.start + key[0] + 128) // 128))
            if ep.address.base not in shared:
                regions.append(storage.region("C1 external pages", ep.address, ep.nbytes))
        self.page_owner = storage.Reservation(worker, regions)
        self.stack.callback(self.page_owner.close)
        self.pages = pages
        return dict(pages)

    def verify_pages(self, worker, inputs):
        self.held.require_published(worker)
        self.generation.require(worker, self.revision)
        if (
            self.pool["generation"] is not self.generation
            or tuple(self.pool["shape"]) != self.shape
            or self.pool["global_offset"] != self.offset
            or self.pool["worker"] is not worker
            or tuple(self.pool["device_ids"]) != self.devices
            or inputs.get("pool", self.pool) is not self.pool
            or tuple(inputs.get("pool_binding", self.homes)) != self.homes
            or inputs.get("pool_slots", self.pool["shape"][0]) != self.pool["shape"][0]
            or tuple(self.pool["home_tensors"]) != self.homes
        ):
            raise ValueError("C1 cache must retain the original pool and four home views")
        table = inputs.get("table")
        if table is not None and table.tobytes() != self.table:
            raise ValueError("C1 cache changed its ordered main page table")
        pages = inputs.get("page_bindings")
        if pages is not None or table is None:
            if (
                not self.pages
                or pages is None
                or inputs.get("page_count") != len(self.table) // 4
                or set(pages) != set(self.pages)
                or any(pages[key] is not ep for key, ep in self.pages.items())
            ):
                raise ValueError("C1 external page bindings differ from their successful publication")
            self.main_owner.require_published(worker)
            self.page_owner.require_published(worker)

    def check_plan(self, scan):
        """Match each physical receiver to its own token's root and the registered output spans."""
        pool = scan.outputs.get("cand_pool", {})
        roots = scan.output_addresses["candidate_blocks"]
        groups = query_groups(3)
        if (
            scan is not self.scan
            or scan.batch is not self.binding.batch
            or scan.device_ids != self.devices
            or set(pool) != set(range(120))
            or set(roots) != {g[0] for g in groups}
        ):
            raise ValueError("C1 publication requires the eight roots and all 120 receivers")
        for token, group in enumerate(groups):
            root = roots[group[0]]
            if root is not self.roots[token] or root is not pool[group[0]]:
                raise ValueError("C1 candidate root differs from the completed selection")
            frames = {scan.frames[token, s].site: scan.frames[token, s] for s in range(len(group))}
            for owner in group:
                destination = pool[owner]
                site = destination.child, destination.core
                frame = frames.get(site)
                if (
                    destination is not self.targets[owner]
                    or destination.nbytes != _BYTES
                    or destination.device_id != self.devices[destination.child]
                    or frame is None
                    or frame.root != (root.child, root.core)
                    or frame.slots["block"][1] != (40 if destination is root else 80)
                ):
                    raise ValueError("C1 candidate copy differs from the ordered root")
        expected = tuple(scan.outputs["selection_fa"].values()) + tuple(pool.values())
        if [(r.starts, r.size) for r in scan.fixed_regions] != [((ep.address.base,), ep.nbytes) for ep in expected]:
            raise ValueError("C1 candidate publication lost a fixed destination")

    def seal(self):
        self.check_plan(self.scan)
        completed = _completed(self.binding, self.before, self.scan)
        if self.completed is not None:
            raise ValueError("C1 candidate publication already sealed")
        worker = self.binding.worker
        self.held.require_published(worker)
        self.generation.require(worker, self.revision)
        self.index_generation.require(worker, self.index_revision)
        for name, image in self.images.items():
            if self.index[name]["image"] is not image or image.generation is not self.index_generation:
                raise ValueError("C1 candidate producer changed its cache generation")
            words = self.index[name.replace("_pages", "_table")] if name.endswith("_pages") else None
            image.verify(worker, self.devices, self.index[name], words=words)
        self.completed = completed
        self.held.record = weakref.ref(self)

    def verify(self, worker, devices, inputs):
        self.held.require_published(worker)
        binding = self.binding
        pool = inputs["cand_pool"]
        if (
            self.completed is None
            or binding.calls.completed is not self.completed
            or tuple(binding.runs) != self.completed
            or binding.completion is not self.completed[-1]
            or inputs.get("completion", binding.completion) is not binding.completion
            or self.devices != tuple(devices)
            or self.start != inputs["start"]
            or inputs["ratio"] != 1
            or tuple(inputs.get("pool_binding", self.homes)) != self.homes
            or inputs.get("table") is not None
            and inputs["table"].tobytes() != self.table
            or set(pool) != set(range(120))
            or any(pool[i] is not ep for i, ep in enumerate(self.targets))
        ):
            raise ValueError("C1 candidate replicas do not share the successful ordered publication")
        self.check_plan(self.scan)
        self.verify_pages(worker, inputs)
        self.index_generation.require(worker, self.index_revision)
        for name, image in self.images.items():
            index = inputs["index_cache"]
            if index[name]["image"] is not image:
                raise ValueError("C1 candidate cache image differs from the producer")
            table = index[name.replace("_pages", "_table")] if name.endswith("_pages") else None
            image.verify(worker, devices, index[name], words=table)


def _completed(binding, before, scan):
    completed = binding.calls.completed
    if (
        len(completed) <= len(before)
        or completed[: len(before)] != before
        or tuple(binding.runs) != completed
        or binding.completion is not completed[-1]
        or not any(stage is scan for stage in binding.stages.values())
        or scan.batch is not binding.batch
        or scan.signature != scan._signature()
    ):
        raise ValueError("C1 publication requires the actual completed Scan invocation")
    return completed


def require_candidates(worker, devices, inputs):
    pool = inputs.get("cand_pool")
    if not isinstance(pool, dict):
        return None
    if set(pool) != set(range(120)) or any(not isinstance(ep, Endpoint) for ep in pool.values()):
        raise ValueError("C1 candidate publication must include every receiver")
    issued = storage.publication(worker, pool[0].address.base)
    if not isinstance(issued, Publication):
        raise ValueError("C1 candidates require a successful resident publication")
    issued.verify(worker, devices, inputs)
    return issued


def _lanes():
    return ((t, half, lane) for t in range(8) for half in range(2) for lane in range(5))


def _check_lane(ep, key, devices, size):
    token, half, lane = key
    child, core = divmod(FA_GROUPS[2 * token + half][lane], 30)
    if not isinstance(ep, Endpoint) or (ep.child, ep.core, ep.device_id, ep.nbytes) != (
        child,
        core,
        devices[child],
        size,
    ):
        raise ValueError("C1 fixed output differs from the actual attention receiver")


class Selection:
    """L24's actual successful rescan and its 80 local attention headers."""

    def __init__(self, binding, scan, *, source=None):
        self.binding = binding
        self.source = scan.candidate_publication if source is None else source
        self.endpoints = dict(scan.outputs["selection_fa"])
        self.stack = ExitStack()
        binding.calls.resources.callback(self.stack.close)
        if set(self.endpoints) != set(_lanes()):
            raise ValueError("C1 selection must cover every receiver")
        for key, ep in self.endpoints.items():
            _check_lane(ep, key, binding.device_ids, 4 * SELECTION)
        regions = tuple(storage.region("C1 selection", e.address, e.nbytes) for e in self.endpoints.values())
        if [(r.starts, r.size) for r in regions] != [(r.starts, r.size) for r in scan.fixed_regions]:
            raise ValueError("C1 selection changed its ordered destination list")
        self.held = storage.Reservation(binding.worker, regions, publications=1)
        self.stack.callback(self.held.close)
        self.scan = scan
        self.before = binding.calls.completed
        self.completed = None

    def seal(self):
        self.held.require_published(self.binding.worker)
        if self.completed is not None or self.source.selection is not None:
            raise ValueError("C1 selection already sealed")
        self.completed = _completed(self.binding, self.before, self.scan)
        self.held.record = weakref.ref(self)
        if self.binding.batch is not self.source.binding.batch:
            self.source.stack.callback(self.stack.pop_all().close)
        self.source.selection = self

    def verify(self, worker, devices, inputs):
        self.held.require_published(worker)
        actual = inputs["selection_fa"]
        if (
            self.completed is None
            or self.binding.calls.completed is not self.completed
            or tuple(self.binding.runs) != self.completed
            or self.binding.completion is not self.completed[-1]
            or inputs.get("completion", self.binding.completion) is not self.binding.completion
            or self.binding.device_ids != tuple(devices)
            or self.source.selection is not self
            or set(actual) != set(self.endpoints)
            or any(actual[k] is not ep for k, ep in self.endpoints.items())
        ):
            raise ValueError("C1 selection differs from the completed L24 publication")
        self.source.verify_pages(worker, inputs)


@contextmanager
def borrow_candidates(binding, incoming, options):
    """Keep L20's original fixed publication across a real L24 batch acquisition."""
    published = require_candidates(
        binding.worker, binding.device_ids, dict(incoming, start=options["index_start"], ratio=options["index_ratio"])
    )
    if published is None:
        yield
        return
    with published.borrow(published.binding, binding):
        yield


@contextmanager
def borrow_selection(binding, incoming):
    if "selection_fa" not in incoming:
        yield None
        return
    root = incoming["selection_fa"].get((0, 0, 0))
    issued = storage.publication(binding.worker, root.address.base) if isinstance(root, Endpoint) else None
    if not isinstance(issued, Selection):
        raise ValueError("C1 reuse requires the actual L24 selection publication")
    issued.verify(binding.worker, binding.device_ids, incoming)
    with issued.source.borrow(issued.binding, binding):
        yield issued
