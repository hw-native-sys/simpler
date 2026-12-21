# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ownership of the two physical cache images from initialization to the last probe."""

import logging
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
from simpler.worker import RunHandle, RunReclamationUnconfirmed

from .... import c1_cache
from .... import fixed_global_regions as storage
from ....exchange.native import upload
from ....index_cache_binding import index_target_spans

INDEX_FIELDS = (*c1_cache.INDEX_LAYOUTS, "split_pages", "combined_pages")
OFFSETS = dict(
    split_k=0xC00000,
    split_s=0xC10000,
    combined_k=0xC20000,
    split_pages=0xC30000,
    combined_pages=0xC30100,
)


def _close_failed(stack, worker, cause):
    try:
        stack.__exit__(type(cause), cause, cause.__traceback__)
    except BaseException:
        storage.quarantine(worker)
        logging.getLogger(__name__).exception("Cache ownership rollback requires Worker teardown")


class Cache:
    """Hold both page layouts, main home aliases and exact ordered writer positions."""

    def __init__(self, batch, inputs, devices, main_sites, replica_sites, *, main_writer, pool_offset):
        worker = batch.worker
        self.batch = batch
        self.devices = devices
        self.main_plan = c1_cache.plan_main_cache(
            worker,
            inputs["pool"],
            inputs["main"],
            owners=tuple(main_sites),
            owner_placement=main_sites,
            offset=pool_offset,
            page_offset=0xC30200,
            batch=batch,
            device_ids=devices,
        )
        self.index_plan = c1_cache.plan_index_cache(
            worker,
            inputs["split"],
            inputs["combined"],
            owners=tuple(replica_sites),
            owner_placement=replica_sites,
            offsets=OFFSETS,
            history=(inputs["keys"], inputs["scales"]),
            batch=batch,
            device_ids=devices,
        )
        self.main = self.main_plan.result
        self.index = self.index_plan.result
        self.pool = self.main_plan.pool[1], np.ascontiguousarray(inputs["pool"]).tobytes()
        self.initial = ExitStack()
        self.updated = ExitStack()
        self.resources = ExitStack()
        self.active = []
        self.images = ()
        self.revisions = ()
        self.run = None
        self.phase = "planning"
        batch.callback(self.release)
        main = (self.main_plan.pool[0], *self._regions(self.main_plan))
        index = self._regions(self.index_plan)
        storage.preflight(worker, (*main, *index), disjoint=True)
        self.main_owner = storage.Reservation(worker, main, publications=1 + int(main_writer))
        self.resources.callback(self.main_owner.close)
        self.index_owner = storage.Reservation(worker, index, publications=2)
        self.resources.callback(self.index_owner.close)
        c1_cache.claim_cache(batch, self.main, self.index)

    @staticmethod
    def _regions(plan):
        return tuple(storage.region("cache", a, len(data)) for a, data, _ in plan.copies)

    @property
    def worker(self):
        return self.batch.worker

    def operands(self):
        for cache, fields in ((self.main, ("pages",)), (self.index, INDEX_FIELDS)):
            for name in fields:
                yield from cache[name]["pending"].values()

    def release(self):
        if self.active or self.phase == "quarantined":
            return
        if self.phase == "planning":
            _close_failed(self.initial, self.worker, RuntimeError("incomplete static initialization"))
        self.resources.close()
        self.phase = "closed"

    def declare(self, compressor, probes):
        if self.phase != "planning":
            raise ValueError("cache is no longer in its planning batch")
        self.pool_updates = () if compressor is None else compressor.pool_updates
        self.probes = tuple(probes)
        rows = tuple(row for probe in probes for row in probe.targets)
        self.targets = tuple(storage.region("K row", e.address, e.nbytes) for row in rows for e in row)
        main = tuple(c1_cache.initial_segments(self.main_plan))
        index = tuple(c1_cache.initial_segments(self.index_plan, rows))
        self.copies = (
            c1_cache.declare_static(self.batch, self.initial, self.main_owner, main, (self.main_plan.pool[0],)),
            c1_cache.declare_static(self.batch, self.initial, self.index_owner, index),
        )
        for row in rows:
            for e in row:
                self.batch.output(self.batch.view(e.tensor(), child=e.child, core=e.core, address=e.address))
        self.original = self._signature()
        self.validate()

    def _signature(self):
        return (
            self.batch,
            self.devices,
            self.main_owner,
            self.index_owner,
            self.pool_updates,
            self.targets,
            tuple((p.start, p.rows, p.targets) for p in self.probes),
            tuple(self.main["pool"]["home_tensors"]),
            tuple(
                (name, tuple(cache[name]["pending"].items()))
                for cache, fields in ((self.main, ("pages",)), (self.index, INDEX_FIELDS))
                for name in fields
            ),
        )

    def validate(self):
        if self.phase not in ("planning", "ready", "completed") or self._signature() != self.original:
            raise ValueError("stale or substituted cache arguments")
        worker = self.worker
        current = c1_cache.index_generation(worker, self.index, batch=self.batch)
        pages = self.main["pages"]
        pages["image"].verify(worker, self.devices, pages, words=self.main["table"], batch=self.batch)
        home = self.main["pool"]["generation"]
        if pages["image"].generation is not home or self.images and self.images != (home, current):
            raise ValueError("cache lost its current pool or index generation")
        if self.images:
            for image, revision in zip(self.images, self.revisions, strict=True):
                image.require(worker, revision)
        for probe in self.probes:
            if probe.targets != index_target_spans(worker, self.index, probe.start, probe.rows):
                raise ValueError("cache target positions or replica order changed")

    def publish_static(self):
        """Only successful complete H2D can establish the launchable generations."""
        if self.phase != "planning":
            raise ValueError("cache initialization has already retired")
        self.validate()
        for permit, sent in self.copies:
            storage.written(permit, sent)
        upload(self.worker, *self.pool, permit=self.copies[0][0])
        self.initial.close()
        images = []
        for owner, cache, fields in (
            (self.main_owner, self.main, ("pages",)),
            (self.index_owner, self.index, INDEX_FIELDS),
        ):
            image = storage.Image(self.worker, owner.regions)
            images.append(image)
            self.resources.callback(image.close)
            for name in fields:
                cache[name]["image"] = replace(cache[name]["image"], generation=image, batch=None)
        self.main["pool"]["generation"] = images[0]
        self.images, self.revisions = tuple(images), (0, 0)
        self.phase = "ready"
        self.pool = self.copies = self.main_plan = self.index_plan = None
        self.validate()

    def begin(self):
        self.validate()
        if self.phase not in ("ready", "completed"):
            raise ValueError("cache initialization incomplete")
        plans = [(self.index_owner, self.images[1], self.revisions[1], self.targets)]
        if self.pool_updates:
            plans.insert(0, (self.main_owner, self.images[0], self.revisions[0], self.pool_updates))
        if self.phase == "completed":
            if self.run is None or not self.run.finalized:
                raise ValueError("previous cache writer is still running")
            storage.renew_updates(self.worker, [item[:3] for item in plans])
        self.phase = "updating"
        try:
            for owner, image, revision, writes in plans:
                permit = self.updated.enter_context(owner.writer(writes))
                storage.preflight(self.worker, writes, permit=permit, update=(image, revision), disjoint=True)
                sent = storage.begin_writes(self.worker, writes, permit=permit, update=(image, revision))
                self.active.append((image, revision, permit, sent))
        except BaseException as error:
            self.abort(error)
            raise

    def submitted(self, run):
        if self.phase != "updating" or run is self.run or not isinstance(run, RunHandle) or run.finalized:
            raise ValueError("cache update requires the current root submission")
        self.run = run
        for _, _, permit, sent in self.active:
            storage.written(permit, sent)
        self.phase = "submitted"

    def abort(self, error):
        if isinstance(error, RunReclamationUnconfirmed):
            self.phase = "quarantined"
            storage.quarantine(self.worker)
            return
        for image, revision, _, _ in self.active:
            if image.pending:
                try:
                    image.complete(self.worker, revision=revision, error=error)
                except BaseException:
                    storage.quarantine(self.worker)
                    logging.getLogger(__name__).exception("Failed cache writer retirement")
        self.active.clear()
        self.phase = "aborted"
        _close_failed(self.updated, self.worker, error)
        self.release()

    def finish(self, run):
        if self.phase != "submitted" or run is not self.run or not run.finalized:
            raise ValueError("cache update requires the same confirmed Run")
        try:
            for image, revision, _, _ in self.active:
                image.complete(self.worker, revision=revision)
            self.updated.close()
            self.main_owner.require_published(self.worker)
            self.index_owner.require_published(self.worker)
        except BaseException as error:
            self.abort(error)
            raise
        self.active.clear()
        self.phase = "completed"
        self.revisions = tuple(image.revision for image in self.images)
        self.validate()
