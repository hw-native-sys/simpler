# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ownership of native calls surrounding a layer's SRAM batches."""

import logging
from contextlib import ExitStack, contextmanager

from simpler.worker import RunReclamationUnconfirmed
from simpler.wse import SramBinding

from ..common.fixed_global_regions import preflight, quarantine
from ..common.host_binding import retire_registrations

_LOG = logging.getLogger(__name__)


class Calls:
    """Release registrations once, after this invocation's actual retirement."""

    def __init__(self, worker):
        self.worker = worker
        self.completed = ()
        self.resources = ExitStack()
        self._owned = {}
        self._attempted = {}
        self._safe = True
        self.cleanup_error = None
        self.quarantined = False

    def keep(self, *handles):
        for handle in handles:
            if id(handle) in self._attempted:
                raise ValueError("cannot reuse a retired registration")
            self._owned[id(handle)] = handle

    def require_registration(self, handle):
        """Check that an originally issued token still belongs to this layer."""
        if self._owned.get(id(handle)) is not handle or handle is None or id(handle) in self._attempted:
            raise ValueError("the layer registration is missing or retired")

    def complete(self, run, *, retry_timeout=False, batch=None):
        """Record a Run only after its terminal wait succeeds."""
        wait = (
            (lambda: batch.wait(run, timeout=1200))
            if isinstance(batch, SramBinding)
            else (lambda: run.wait(timeout=1200))
        )
        try:
            wait()
        except TimeoutError:
            if not retry_timeout or run.finalized:
                raise
            wait()
        self.completed = (*self.completed, run)

    def retire(self, *handles):
        retiring = []
        for handle in handles:
            key = id(handle)
            if key not in self._attempted:
                if self._owned.get(key) is not handle:
                    raise ValueError("unowned layer registration")
                self._attempted[key] = handle
                retiring.append(handle)
        try:
            retire_registrations(self.worker, retiring)
        finally:
            # Unknown outcomes are now held by the session, never retried here.
            for handle in retiring:
                del self._owned[id(handle)]

    def batch_registration(self, batch, handle):
        """SramBinding invokes this only on rollback or confirmed retirement."""
        self.keep(handle)

        def release():
            if self._owned.get(id(handle)) is handle:
                try:
                    self.retire(handle)
                except BaseException as error:
                    if self.cleanup_error is None:
                        self.cleanup_error = error
                    _LOG.exception("SRAM registration cleanup failed")

        batch.callback(release)

    def submitted(self, callback=None):
        """Install on raw Worker.submit only. The SRAM API owns its own callback."""
        if not self._safe:
            raise RuntimeError("previous layer invocation has not retired")
        self._safe = False

        def completed(error):
            self._safe = not isinstance(error, RunReclamationUnconfirmed)
            if callback is not None:
                callback(error)

        return completed

    def submit(self, entry, *, callback=None, readers=()):
        """Keep reader images alive while a caller-owned root handle executes."""
        # Delayed arguments can name physical metadata outside the TaskArgs.
        # Hold those inputs from admission through the actual completion callback.
        with ExitStack() as pending:
            for image in dict.fromkeys(readers):
                image.retain(self.worker, pending)
            complete = self.submitted(callback)
            held = pending.pop_all()

        def completed(error):
            try:
                complete(error)
            finally:
                if self._safe:
                    held.close()
                else:
                    quarantine(self.worker)

        return self.worker.submit(entry, completion_callback=completed)

    def rollback(self, binding):
        # A raw call can lose cancellation before it ever returns a RunHandle.
        if not self._safe:
            self.quarantined = True
            return
        if binding.batch is not None:
            try:
                binding.batch.close()
            except BaseException:
                # In particular, a quarantined SRAM batch refuses retirement. Keep the
                # original exception and every retained input until Worker teardown.
                self.quarantined = True
                _LOG.exception("Layer batch could not retire, Worker teardown required")
                return
        for handle in reversed(tuple(self._owned.values())):
            try:
                self.retire(handle)
            except BaseException:
                _LOG.exception("Layer registration cleanup failed")
        try:
            self.resources.close()
        except BaseException:
            _LOG.exception("Layer fixed resource cleanup failed")
        front = getattr(binding, "stages", {}).get("front")
        if front is not None:
            try:
                front["cleanup"].close()
            except BaseException:
                _LOG.exception("Layer predecessor cleanup failed")


@contextmanager
def deployment(binding):
    """Only public failure has no retry owner. Internal planning errors keep the caller's stack."""
    preflight(binding.worker, ())
    try:
        yield
        if binding.calls.cleanup_error is not None:
            raise binding.calls.cleanup_error
    except BaseException:
        binding.calls.rollback(binding)
        if binding.calls.quarantined:
            quarantine(binding.worker)
        raise
