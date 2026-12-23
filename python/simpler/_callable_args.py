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


def _owner_in_tree(root: Worker, owner_id: str | None) -> Worker | None:
    if root._owner_id == owner_id:
        return root
    for child in root._next_level_workers:
        owner = _owner_in_tree(child, owner_id)
        if owner is not None:
            return owner
    return None


def freeze_descendant_handles(root: Worker, child: Worker) -> None:
    """Only registrations inherited at fork can be named by a local descendant reference."""
    with child._registry_lock:
        child._forked_by = root
        child._inherited_handle_ids = frozenset(child._live_handles)
    for nested in child._next_level_workers:
        freeze_descendant_handles(root, nested)


def _inherited_token(owner: Worker, handle: CallableHandle) -> int:
    owner._resolve_handle_locked(handle)
    token = owner._borrowed_handles.get(handle._handle_id, handle._handle_id)
    if token not in owner._inherited_handle_ids:
        raise KeyError("CallableHandle is not live in the forked subtree")
    return token


def _retain(worker: Worker, handles: Sequence[CallableHandle]) -> None:
    for handle in handles:
        owner = _owner_in_tree(worker, handle._owner_id)
        if owner is None:
            raise KeyError("CallableHandle does not belong to this Worker tree")
        if owner is worker:
            worker._retain_task_callable(handle, ())
        else:
            with owner._registry_lock:
                token = _inherited_token(owner, handle)
                resources = worker._building_run_resources
                if resources is not None:
                    resources.inherited_handle_ids.add(token)


def retain_root_arguments(worker: Worker, args: object) -> None:
    """Validate even arguments that the root callback never forwards."""
    if isinstance(args, TaskArgs):
        _retain(worker, _callable_arguments(args))


def _reference(worker: Worker, child_id: int, handle: CallableHandle) -> bytes:
    if handle._owner_id == worker._owner_id:
        # Only the control channel's own registrations may resolve by digest.
        state = worker._resolve_handle(handle)
        grant = worker._registration_for(handle)
        if grant is not None:
            if child_id not in grant.references:
                raise ValueError(f"CallableHandle has no authorized target in child subtree {child_id}")
            return grant.references[child_id]
        if (state.target_namespace == "LOCAL_CHIP" and child_id in worker._nested_chip_targets) or (
            state.kind == "PYTHON_SERIALIZED"
            and not state.eligible_worker_ids
            and child_id in worker._nested_subworker_targets
        ):
            return state.digest
    else:
        # Local descendants inherit their exact pre-fork acquisition. An equal
        # digest registered in another branch must not grant access to it.
        for worker_id, child in zip(worker._next_level_worker_ids, worker._next_level_workers):
            if worker_id == child_id:
                owner = _owner_in_tree(child, handle._owner_id)
                if owner is not None:
                    with owner._registry_lock:
                        token = _inherited_token(owner, handle)
                        return bytes.fromhex(owner._owner_id) + token.to_bytes(16, "little")
                break
    raise ValueError(f"CallableHandle has no authorized target in child subtree {child_id}")


def bind_arguments(
    worker: Worker | None,
    child_ids: Sequence[int],
    bound: list[TaskArgs],
    originals: Sequence[TaskArgs],
) -> None:
    """Check all members before retaining uses, adopting buffers or opening admission."""
    handles = []
    for index, (child_id, original) in enumerate(zip(child_ids, originals)):
        member = _callable_arguments(original)
        if not member:
            continue
        if worker is None or worker.level < 4:
            raise ValueError("L2 tasks cannot receive handle arguments")
        refs = [_reference(worker, child_id, handle) for handle in member]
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
            if source is not None:
                owner = worker
                token = source._handle_id
            else:
                owner = _owner_in_tree(worker, ref[:16].hex())
                if owner is None:
                    raise KeyError("unknown callable reference in receiving subtree")
                token = int.from_bytes(ref[16:], "little")
            with owner._registry_lock:
                digest = owner._live_handles.get(token)
                if digest is None:
                    raise KeyError("callable reference is no longer live")
                owner._require_known_registration_locked(digest)
                state = owner._identity_registry[digest]
                alias = secrets.randbits(128)
                aliases.append((owner, alias))
                owner._borrowed_handles[alias] = token
                args.add_handle(
                    CallableHandle._from_registration(
                        hashid=state.hashid,
                        kind=state.kind,
                        target_namespace=state.target_namespace,
                        handle_id=alias,
                        owner_id=owner._owner_id,
                    )
                )
        yield
    finally:
        for owner, alias in aliases:
            with owner._registry_lock:
                owner._borrowed_handles.pop(alias)
