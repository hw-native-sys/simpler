# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Acquire direct program targets and lend restricted registrations to scheduler children."""

from __future__ import annotations

import ctypes
import hashlib
import json
import secrets
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from _task_interface import WorkerType

from ._registration_scope import child_orchestration_path, validate_child_orchestration, validate_python_signature
from .task_interface import ChipCallable

if TYPE_CHECKING:
    from .worker import Worker, _CallableRegistration
    from .worker_spec import WorkerTopology

# Each component indexes the declaration, which is identical on both sides
# of a scheduler edge even when MPI groups the ranks by host.
Path = tuple[int, ...]
_MpiKey = tuple[int, str, str]
REGISTER_SUBTREE = 34
UNREGISTER_SUBTREE = 35


def _paths(root: WorkerTopology, targets: set[WorkerTopology], prefix: Path = ()):
    for index, node in enumerate(root.children):
        path = (*prefix, index)
        if node in targets:
            yield path
        yield from _paths(node, targets, path)


def _program(worker: Worker, kind: str, target, *, local: bool, disable_pgo: bool):
    from .worker import (  # noqa: PLC0415
        RemoteCallable,
        _build_callable_registration,
        _CallableRegistration,
        _import_registration,
        _load_py_import_target,
    )

    if not isinstance(disable_pgo, bool):
        raise TypeError("disable_pgo must be a bool")
    if kind == "orch" and not disable_pgo:
        if not local:
            remote = RemoteCallable(child_orchestration_path(target))
            return _import_registration(remote, mailbox=worker._mpi_direct_session is None)
        if isinstance(target, str):
            target = _load_py_import_target(target)
            validate_python_signature(target, kind)
        # A root callback can close over live, non-serializable application objects.
        descriptor = b"root-orch" + secrets.token_bytes(16)
        digest = hashlib.sha256(descriptor).digest()
        return _CallableRegistration(
            target, "PYTHON_SERIALIZED", "LOCAL_PYTHON", descriptor, "sha256:" + digest.hex(), digest, descriptor
        )
    return _build_callable_registration(worker, target, disable_pgo=disable_pgo)


@dataclass
class Registration:
    scope: WorkerTopology | None
    kind: str
    program: _CallableRegistration
    direct: tuple[int, ...]
    branches: dict[int, list[Path]]
    targeted: bool
    entry: Callable | None = None
    references: dict[int, bytes] = field(default_factory=dict)
    acquired: list[int] = field(default_factory=list)

    @property
    def root_only(self) -> bool:
        return self.entry is not None and not self.direct and not self.branches

    @classmethod
    def root(cls, worker, scope, target, *, disable_pgo):
        program = _program(worker, "orch", target, local=True, disable_pgo=disable_pgo)
        return cls(scope, "orch", program, (), {}, False, entry=program.target)

    @classmethod
    def create(cls, worker, scope, kind, targets, target, *, targeted, disable_pgo):
        from .worker import _load_py_import_target  # noqa: PLC0415

        if targets == (worker.topology,):
            return cls.root(worker, scope, target, disable_pgo=disable_pgo)
        paths = tuple(_paths(worker.topology, set(targets)))
        program = _program(worker, kind, target, local=False, disable_pgo=disable_pgo)
        registration = cls._route(worker, scope, kind, program, paths, targeted)
        if worker.topology in targets:
            # Child schedulers import the program. The root runs it in the application.
            if isinstance(target, str):
                target = _load_py_import_target(target)
                validate_child_orchestration(target)
            registration.entry = target
        return registration

    @classmethod
    def _route(cls, worker, scope, kind, program, paths, targeted):
        plan = worker._worker_plan
        slots = {child.topology: i for i, child in enumerate(plan.workers)}
        branches = {}
        direct = []
        for first, *tail in paths:
            node = plan.topology.children[first]
            if tail:
                branches.setdefault(slots[node], []).append(tuple(tail))
            else:
                direct.append(node.worker_id if kind == "sub" else slots[node])
        return cls(scope, kind, program, tuple(direct), branches, targeted)

    def _blob(self) -> bytes:
        if self.kind == "chip":
            chip = self.program.target
            return ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
        assert self.program.payload is not None
        return self.program.payload

    def _envelope(self, paths: list[Path]) -> bytes:
        # A loan identifies this acquisition, even if a second registration
        # of the same program has identical targets.
        header = json.dumps([self.kind, self.targeted, paths], separators=(",", ":")).encode()
        return secrets.token_bytes(16) + struct.pack("<I", len(header)) + header + self._blob()

    @classmethod
    def receive(cls, worker: Worker, payload: bytes) -> Registration:
        from .callable_identity import (  # noqa: PLC0415
            build_python_serialized_descriptor,
            compute_callable_hashid,
            hashid_to_digest,
        )
        from .worker import (  # noqa: PLC0415
            _build_callable_registration,
            _CallableRegistration,
            _load_py_callable_from_payload,
        )

        size = struct.unpack_from("<I", payload, 16)[0]
        kind, targeted, paths = json.loads(payload[20 : 20 + size])
        blob = payload[20 + size :]
        if not paths or kind not in ("chip", "orch", "sub") or type(targeted) is not bool:
            raise ValueError("invalid subtree registration")
        for path in paths:
            node = worker.topology
            if not path:
                raise ValueError("expected a descendant registration")
            for index in path:
                if type(index) is not int or not 0 <= index < len(node.children):
                    raise ValueError("invalid subtree registration path")
                node = node.children[index]
            expected = "sub" if node.kind == "sub" else "chip" if node.level == 2 else "orch"
            if kind != expected:
                raise ValueError("program does not match the selected child")
        if kind == "chip":
            program = _build_callable_registration(worker, ChipCallable.from_bytes(blob))
        elif kind == "orch":
            program = _program(worker, kind, blob.decode(), local=False, disable_pgo=False)
        else:
            fn = _load_py_callable_from_payload(blob)
            validate_python_signature(fn, kind)
            descriptor = build_python_serialized_descriptor(blob)
            hashid = compute_callable_hashid(descriptor)
            program = _CallableRegistration(
                fn, "PYTHON_SERIALIZED", "LOCAL_PYTHON", descriptor, hashid, hashid_to_digest(hashid), descriptor, blob
            )
        return cls._route(worker, worker.topology, kind, program, paths, targeted)

    def check_submission(self, api: str, targets: tuple[int, ...]) -> tuple[int, ...]:
        if not self.direct:
            raise ValueError(f"{api}: no authorized direct target for this registration")
        if self.kind == "sub":
            if api == "orch.submit_sub_group" and not self.targeted:
                return ()
            if api != "orch.submit_sub":
                raise ValueError("a targeted Subworker registration requires submit_sub")
            return self.direct if self.targeted else ()
        if not api.endswith((".submit_next_level", ".submit_next_level_group")):
            raise TypeError(f"{api} requires a SubWorker registration")
        if any(target not in self.direct for target in targets):
            raise ValueError(f"{api}: worker outside the authorized registration targets")
        return self.direct if self.program.target_namespace == "REMOTE_TASK_DISPATCHER" else ()

    def _mpi_key(self, worker: Worker, slot: int, token: bytes | None) -> _MpiKey | None:
        if slot not in worker._mpi_direct_worker_ids:
            return None
        if token is not None:
            return slot, "WORKER_SUBTREE", "PYTHON_SERIALIZED"
        if self.kind == "sub":
            return None
        if self.kind == "chip":
            return slot, "REMOTE_CHIP_WORKER", "CHIP_CALLABLE"
        return slot, "REMOTE_TASK_DISPATCHER", "PYTHON_IMPORT"

    def _control(
        self,
        worker: Worker,
        slot: int,
        token: bytes | None,
        *,
        install: bool,
        staged: dict[_MpiKey, bytes],
        envelope: bytes | None = None,
    ) -> None:
        from .worker import (  # noqa: PLC0415
            _CTRL_PY_IMPORT_REGISTER,
            _CTRL_PY_REGISTER,
            _CTRL_PY_UNREGISTER,
            _CTRL_REGISTER,
            _CTRL_UNREGISTER,
        )

        native = worker._worker
        assert native is not None
        digest = token if token is not None else self.program.digest
        key = self._mpi_key(worker, slot, token)
        if key is not None:
            if install:
                # Only a confirmed direct chip commit permits a decrement.
                staged[key] = digest
                payload = envelope if token is not None else self.program.payload
                if key[1] == "REMOTE_CHIP_WORKER":
                    payload = worker._mpi_chip_payload(worker._mpi_direct_worker_specs[slot], digest)
                result = native.remote_prepare_register(*key, payload, digest)
            elif key in staged:
                result = native.remote_abort_register(*key, digest)
            else:
                result = native.remote_unregister(*key, digest)
            if not result.ok:
                raise RuntimeError(f"{key[1]}[{slot}]: {result.error_message}")
            return

        pool = WorkerType.NEXT_LEVEL
        if token is not None:
            command = REGISTER_SUBTREE if install else UNREGISTER_SUBTREE
        elif self.kind == "chip":
            command = _CTRL_REGISTER if install else _CTRL_UNREGISTER
        elif self.kind == "orch":
            command = _CTRL_PY_IMPORT_REGISTER if install else _CTRL_PY_UNREGISTER
        else:
            pool = WorkerType.SUB
            slot = worker._subworker_slot(slot)
            command = _CTRL_PY_REGISTER if install else _CTRL_PY_UNREGISTER
        payload = (envelope if token is not None else self._blob()) if install else None
        results = native.broadcast_control_all(
            pool, command, payload, digest, timeout_s=worker._py_control_timeout_s, workers=[slot]
        )
        if len(results) != 1 or not results[0].ok:
            raise RuntimeError(f"{pool.name}[{slot}]: {results[0].error_message if results else 'no control reply'}")

    def publish(self, worker: Worker) -> None:
        """Each parent prepares every new MPI target before committing any of them."""
        digest = self.program.digest
        counts = worker._direct_registrations
        staged: dict[_MpiKey, bytes] = {}
        try:
            for slot in self.direct:
                if self.kind != "sub":
                    worker._require_child_available(slot)
                key = (self.kind, slot, digest)
                counts[key] = counts.get(key, 0) + 1
                self.acquired.append(slot)
                if counts[key] == 1:
                    self._control(worker, slot, None, install=True, staged=staged)
            for slot, paths in self.branches.items():
                worker._require_child_available(slot)
                payload = self._envelope(paths)
                token = hashlib.sha256(payload).digest()
                # A lost install reply still requires a release for this exact loan.
                self.references[slot] = token
                self._control(worker, slot, token, install=True, staged=staged, envelope=payload)
            if staged:
                self._commit(worker, staged)
        except BaseException as error:
            self.release(worker, staged=staged, rollback=error)
            raise

    def _commit(self, worker: Worker, staged: dict[_MpiKey, bytes]) -> None:
        native = worker._worker
        assert native is not None
        for key, digest in tuple(staged.items()):
            direct_chip = key[1] == "REMOTE_CHIP_WORKER"
            if not direct_chip:
                # A scheduler can release an attempted commit by its unique loan or dispatcher key.
                del staged[key]
            try:
                result = native.remote_commit_register(*key, digest)
                if not result.ok:
                    raise RuntimeError(f"{key[1]}[{key[0]}]: {result.error_message}")
                if direct_chip:
                    del staged[key]
            except BaseException:
                if direct_chip:
                    # A speculative decrement could consume a prior chip registration.
                    with worker._registry_lock:
                        worker._uncertain_hashids.add(self.program.digest)
                raise

    def _releases(self, worker: Worker):
        yield from self.references.items()
        counts = worker._direct_registrations
        for slot in self.acquired:
            key = (self.kind, slot, self.program.digest)
            counts[key] -= 1
            if not counts[key]:
                del counts[key]
                yield slot, None

    def release(
        self,
        worker: Worker,
        *,
        strict: bool = False,
        staged: dict[_MpiKey, bytes] | None = None,
        rollback: BaseException | None = None,
    ) -> None:
        """Finish every release before reporting cleanup failures or propagating an interrupt."""
        digest = self.program.digest
        errors = []
        interrupted = rollback if rollback is not None and not isinstance(rollback, Exception) else None
        if staged is None:
            staged = {}
        for slot, token in self._releases(worker):
            try:
                self._control(worker, slot, token, install=False, staged=staged)
            except BaseException as error:  # noqa: BLE001 -- finish independent releases
                if interrupted is None and not isinstance(error, Exception):
                    interrupted = error
                scheduler = token is not None or self.kind == "orch"
                deferred = worker._isolate_chip_cleanup(digest, (slot,) if scheduler else ())
                if interrupted is None:
                    interrupted = deferred
                target = "subtree" if token is not None else self.kind
                errors.append(f"{target} {slot}: {type(error).__name__}: {error}")
        if errors:
            message = "unconfirmed registration cleanup: " + ", ".join(errors)
            if interrupted is None:
                if rollback is not None:
                    raise RuntimeError(f"{rollback}; {message}") from rollback
                if strict:
                    raise RuntimeError(message)
            print(f"Worker.unregister(hash={self.program.hashid}): {message}", file=sys.stderr, flush=True)
        if interrupted is not None and interrupted is not rollback:
            raise interrupted
