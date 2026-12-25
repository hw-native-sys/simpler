# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate and lend TaskArgs program handles across a scheduler boundary."""

from __future__ import annotations

import secrets
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .callable_identity import CallableHandle
from .task_interface import TaskArgs, _callable_arguments

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from .worker import Worker


def _retain(worker: Worker, handles: Sequence[CallableHandle]) -> None:
    for handle in handles:
        worker._retain_task_callable(handle)


def retain_root_arguments(worker: Worker, args: object) -> None:
    """Validate even arguments that the root callback never forwards."""
    if isinstance(args, TaskArgs):
        _retain(worker, _callable_arguments(args))


def _reference(worker: Worker, child_slot: int, handle: CallableHandle) -> bytes:
    worker._resolve_handle(handle)
    grant = worker._registration_for(handle)
    if grant is not None and child_slot in grant.references:
        return grant.references[child_slot]
    raise ValueError(f"CallableHandle has no authorized target in child subtree {worker._next_level_id(child_slot)}")


def bind_arguments(
    worker: Worker | None,
    child_slots: Sequence[int],
    bound: list[TaskArgs],
    originals: Sequence[TaskArgs],
) -> None:
    """Check all members before retaining uses, adopting buffers or opening admission."""
    handles = []
    for index, (child_slot, original) in enumerate(zip(child_slots, originals)):
        member = _callable_arguments(original)
        if not member:
            continue
        if worker is None or worker.level < 4:
            raise ValueError("L2 tasks cannot receive handle arguments")
        refs = [_reference(worker, child_slot, handle) for handle in member]
        bound[index] = bound[index]._with_callable_refs(refs)
        handles.extend(member)
    if handles and worker is not None:
        _retain(worker, handles)


@contextmanager
def borrow_arguments(
    worker: Worker,
    args: TaskArgs,
    refs: Sequence[bytes],
    installed: Mapping[bytes, CallableHandle],
) -> Iterator[None]:
    """Mint invocation-local aliases without acquiring registration ownership."""
    aliases = []
    try:
        for ref in refs:
            source = installed.get(ref)
            if source is None:
                raise KeyError("unknown callable reference in receiving subtree")
            token = source._handle_id
            with worker._registry_lock:
                digest = worker._live_handles.get(token)
                if digest is None:
                    raise KeyError("callable reference is no longer live")
                worker._require_known_registration_locked(digest)
                state = worker._identity_registry[digest]
                alias = secrets.randbits(128)
                aliases.append(alias)
                worker._borrowed_handles[alias] = token
                args.add_handle(
                    CallableHandle._from_registration(
                        hashid=state.hashid,
                        kind=state.kind,
                        target_namespace=state.target_namespace,
                        handle_id=alias,
                        owner_id=worker._owner_id,
                    )
                )
        yield
    finally:
        for alias in aliases:
            with worker._registry_lock:
                worker._borrowed_handles.pop(alias)
