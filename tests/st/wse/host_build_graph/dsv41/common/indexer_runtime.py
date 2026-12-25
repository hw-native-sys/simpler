# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Precompiled Indexer orchestration with checked runtime SRAM operands."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from simpler.callable_identity import CallableHandle
from simpler.task_interface import TaskArgs, TaskHandle
from simpler.worker import RunHandle, RunReclamationUnconfirmed

from . import fixed_global_regions as storage
from . import host_binding
from .orchestration.native_arguments import NativeBindings
from .topology import device_id


def read_image(batch, regions=(), *, exchanges=(), operands=(), borrowed=()):
    """Freeze exact static SRAM content, including the directories consumed by indirect loads."""
    spans = list(regions)
    seen = set()
    for ep in borrowed:
        # Retain the original address for this batch. An addressless root view
        # would permanently reserve the borrowed offset in the Worker allocator.
        view = batch.view(ep.tensor(), address=ep.address, child=ep.child, core=ep.core)
        batch.input(view)
        if view.device != ep.device_id:
            raise ValueError("Indexer read-only source has the wrong physical Device")
        batch.indirect_input(view)
        seen.add((ep.address.base, ep.nbytes))
    seen.update((ep.address.base, ep.nbytes) for ep in operands)
    seen.update((ep.address.base, ep.nbytes) for plan in exchanges if plan is not None for ep in plan.tables)
    spans.extend(storage.Region("Indexer input", (address,), size) for address, size in sorted(seen))
    image = storage.Image(batch.worker, spans)
    batch.callback(image.close)
    return image


def empty(device_count=1):
    return tuple(TaskArgs() for _ in range(device_count))


def arguments(exchange, device_count=1):
    return exchange.arguments if exchange is not None else empty(device_count)


def local(args, device_count=1):
    return (args, *empty(device_count - 1))


@dataclass(frozen=True)
class Program:
    platform: str
    build_dir: Path
    source: Path
    cores: dict

    def compile(self, binding):
        root = binding.root
        root.validate()
        children = []
        seen = set()
        for role, kernel in root.kernels:
            if type(kernel) is not int or not 0 <= kernel <= 0x7FFFFFFF or kernel in seen or role not in self.cores:
                raise ValueError(f"invalid or duplicate Indexer child {role}")
            seen.add(kernel)
            children.append((kernel, self.cores[role]))
        return root.abi.compile_callable(self.platform, self.source, self.build_dir, children)

    def register(self, binding):
        binary = self.compile(binding)
        worker = binding.root.batch.worker
        with host_binding.registering(worker) as keep:
            handle = keep(worker.register(binary))
            return Registration(binding, binary, handle)


class Root:
    def __init__(
        self,
        batch,
        devices,
        stages,
        kernels,
        *,
        images,
        operands=(),
        dependencies=(),
        children=(0,),
        core_ids=None,
        exchanges=(),
    ):
        self.batch = batch
        device = device_id(batch.worker, devices)
        if core_ids is not None:
            peers = (core for plan in exchanges if plan is not None for core in plan.rows[0])
            core_ids = tuple(dict.fromkeys((*core_ids, *peers)))
        self.abi = NativeBindings(batch.worker, device, core_ids=core_ids)
        self.abi.bind_operands(batch, operands)
        for name, stage in stages.items():
            self.abi.add(name, stage)
        dependencies = tuple(dependencies)
        if any(not isinstance(dep, TaskHandle) for dep in dependencies):
            raise TypeError("Indexer inputs require actual producer TaskHandles")
        self.tasks = self.abi.seal(batch, dependencies=dependencies)
        self.kernels = tuple(kernels.items())
        self.children = tuple(children)
        if self.children != (0,):
            raise ValueError("DSv4.1 Indexer roots require one logical dispatch child")
        self.images = tuple(images)
        self.reader_cleanup = ExitStack()
        batch.callback(self.reader_cleanup.close)
        self._original = self.batch, self.abi, self.kernels, self.children, self.images

    def validate(self):
        if (self.batch, self.abi, self.kernels, self.children, self.images) != self._original:
            raise ValueError("Indexer root changed its batch, child roles or participants")
        self.abi.require_live(self.batch, self.tasks)
        for image in self.images:
            image.require(self.batch.worker, 0)


@dataclass(eq=False)
class Registration:
    binding: object
    binary: object
    handle: CallableHandle
    retired: bool = field(init=False, default=False)
    _lock: object = field(init=False, default_factory=Lock)

    def __post_init__(self):
        self._root = self.binding.root
        self._readers = ExitStack()
        self._root.reader_cleanup.callback(self._readers.close)
        self._identity = self.binding, self.binary, self.handle
        self._issued = self._token()
        self._last = None
        self._completed = None
        self._busy = False

    def _token(self):
        token = self.handle
        if not isinstance(token, CallableHandle) or token.kind != "CHIP_CALLABLE":
            raise ValueError("Indexer requires its registered Chip callable")
        return token.digest, token.hashid, token.kind, token.target_namespace

    @property
    def ledger(self):
        return dict(handle=repr(self.handle), kernels=dict(self._root.kernels), workers=self._root.children)

    def check(self, binding):
        if self.retired:
            raise RuntimeError("Indexer registration is already retired")
        if (
            binding is not self.binding
            or binding.root is not self._root
            or self.binding is not self._identity[0]
            or self.binary is not self._identity[1]
            or self.handle is not self._identity[2]
            or self._token() != self._issued
        ):
            raise ValueError("Indexer requires the original registration, owner and issued token")
        binding.validate()
        self._root.validate()

    def launch(self, binding, config=None, *, before_submit=None):
        with self._lock:
            self.check(binding)
            if self._busy or self._completed is not self._last:
                raise RuntimeError("previous Indexer invocation has not retired")
            self._busy = True
            previous = self._last
        root = self._root

        try:
            # Retain before entering Worker.submit. The same reservation also covers graph construction.
            self._readers.close()
            try:
                for image in root.images:
                    image.retain(root.batch.worker, self._readers)
                    image.require(root.batch.worker, 0)
                root.abi.require_callable(self.handle)
                run = root.batch.launch(self.handle, root.tasks[0], config, before_submit=before_submit)
            except BaseException as error:
                if isinstance(error, RunReclamationUnconfirmed) or root.batch._state == "quarantined":
                    storage.quarantine(root.batch.worker)
                else:
                    self._readers.close()
                raise
            if not isinstance(run, RunHandle) or run is previous:
                raise ValueError("Indexer launch requires its own new RunHandle")
            with self._lock:
                self._last = run
                self._completed = None
            return run
        finally:
            with self._lock:
                self._busy = False

    def _wait(self, completion, timeout):
        batch = self._root.batch
        try:
            batch.wait(completion, timeout=timeout)
        except BaseException as error:
            if isinstance(error, RunReclamationUnconfirmed) or batch._state == "quarantined":
                storage.quarantine(batch.worker)
            elif completion.finalized:
                self._readers.close()
            raise
        self._readers.close()

    def wait(self, completion, timeout=None):
        with self._lock:
            if self._busy or self.retired or completion is not self._last or completion is None:
                raise ValueError("Indexer wait requires the latest issued RunHandle")
            self._busy = True
        try:
            self._wait(completion, timeout)
            with self._lock:
                self._completed = completion
        finally:
            with self._lock:
                self._busy = False

    def retire(self, completion):
        with self._lock:
            if self.retired:
                raise RuntimeError("Indexer registration is already retired")
            if storage.reclamation_pending(self._root.batch.worker):
                raise RuntimeError("Indexer cleanup is unconfirmed, Worker teardown required")
            if self._busy or not isinstance(completion, RunHandle) or self._last is not completion:
                raise ValueError("Indexer retirement requires the latest issued RunHandle")
            if self.handle is not self._identity[2] or self._token() != self._issued:
                raise ValueError("Indexer retirement requires the original issued token")
            self._busy = True
        try:
            if self._completed is not completion:
                self._wait(completion, None)
            with self._lock:
                self.retired = True
            host_binding.retire_registrations(self._root.batch.worker, (self.handle,))
        finally:
            with self._lock:
                self._busy = False
