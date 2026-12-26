# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select execution nodes within one Worker registration scope."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from types import WrapperDescriptorType
from typing import TYPE_CHECKING

from ._worker_tree import _descendants
from .callable_identity import CallableHandle, parse_python_import_target
from .task_interface import ChipCallable
from .worker_spec import WorkerTopology

if TYPE_CHECKING:
    from .worker import Worker


@dataclass(frozen=True)
class WorkerRef:
    """Registration authority for one node within the root Worker's lifetime."""

    _root: Worker = field(repr=False)
    _node: WorkerTopology

    @property
    def topology(self) -> WorkerTopology:
        self._root._check_scope_open()
        return self._node

    def child(self, key: str | WorkerTopology) -> WorkerRef:
        """Return the reference for a direct child by name or topology node."""
        return child_ref(self._root, self._node, key)

    def register(
        self,
        target,
        *,
        kind: str | None = None,
        level: int | None = None,
        children: Sequence[WorkerRef | WorkerTopology] | None = None,
        disable_pgo: bool = False,
    ) -> CallableHandle:
        """Register a program on this node or selected descendants."""
        return self._root._register_scoped(
            self._node, target, kind=kind, level=level, children=children, disable_pgo=disable_pgo
        )

    def unregister(self, handle: CallableHandle) -> None:
        """Release one registration held at this node."""
        self._root._require_application_root()
        self._root._unregister_scoped(self._node, handle)


def child_ref(root: Worker, scope: WorkerTopology, key: str | WorkerTopology) -> WorkerRef:
    root._check_scope_open()
    if isinstance(key, str):
        key = scope[key]
    elif not isinstance(key, WorkerTopology):
        raise TypeError("child() expects a name or a direct child topology node")
    elif key not in scope.children:
        raise ValueError("expected a direct child of this Worker")
    return WorkerRef(root, key)


def _node_kind(node: WorkerTopology) -> str:
    if node.kind == "sub":
        return "sub"
    return "chip" if node.level == 2 else "orch"


def _explicit_targets(
    root: Worker, scope: WorkerTopology, children: Sequence[WorkerRef | WorkerTopology]
) -> tuple[WorkerTopology, ...]:
    if not isinstance(children, Sequence) or isinstance(children, (str, bytes)):
        raise TypeError("children must be a sequence of Worker references or topology nodes")
    if not children:
        raise ValueError("children must not be empty")
    requested: set[WorkerTopology] = set()
    for item in children:
        if isinstance(item, WorkerRef):
            if item._root is not root:
                raise ValueError("child belongs to a different Worker registration scope")
            item = item._node
        if not isinstance(item, WorkerTopology):
            raise TypeError("each child must be a Worker reference or topology node")
        if item in requested:
            raise ValueError("duplicate registration target in children")
        requested.add(item)
    nodes = tuple(node for node in chain((scope,), _descendants(scope)) if node in requested)
    if len(nodes) != len(requested):
        raise ValueError("child is outside the registration scope")
    return nodes


def require_synchronous_callback(target, context: str) -> None:
    """Reject Python callables whose bodies will not run when called."""
    checks = (inspect.iscoroutinefunction, inspect.isasyncgenfunction, inspect.isgeneratorfunction)
    candidates = [target]
    seen = set()
    while candidates:
        candidate = candidates.pop()
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if any(check(candidate) for check in checks):
            raise TypeError(f"{context} must be synchronous")
        if isinstance(candidate, partial):
            candidates.append(candidate.func)
        if callable(candidate):
            # A callable descriptor can define its own asynchronous __call__.
            call = type(candidate).__call__
            if not isinstance(call, WrapperDescriptorType):
                candidates.append(call)
        wrapped = getattr(candidate, "__wrapped__", None)
        if wrapped is not None:
            candidates.append(wrapped)


def check_callback_result(result, context: str) -> None:
    """A synchronous wrapper can still return an unexecuted callback."""
    if result is None:
        return
    if inspect.isgenerator(result) or inspect.iscoroutine(result):
        result.close()
    elif not (inspect.isasyncgen(result) or inspect.isawaitable(result)):
        return
    raise TypeError(f"{context} must be synchronous, got {type(result).__name__}")


def validate_python_signature(target, kind: str) -> None:
    """Check that the scheduler can invoke the function with its positional arguments."""
    require_synchronous_callback(target, f"{kind} target")
    args = ("orch", "args", "config") if kind == "orch" else ("args",)
    try:
        inspect.signature(target).bind(*args)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{kind} target must accept ({', '.join(args)})") from exc


def child_orchestration_path(target) -> str:
    """Describe a program that every selected child can import independently."""
    error = "child orchestration requires an importable module-level function"
    if isinstance(target, str):
        # A deployment may make the module available only on the target.
        module, name = parse_python_import_target(target)
    else:
        if not inspect.isfunction(target) or target.__closure__:
            raise ValueError(error)
        module, name = target.__module__, target.__qualname__
        if getattr(sys.modules.get(module), name, None) is not target:
            raise ValueError(error)
    if not module or module in ("__main__", "__mp_main__") or not name.isidentifier():
        raise ValueError(error)
    return f"{module}:{name}"


def validate_child_orchestration(target) -> None:
    """Check the resolved object too, including functions reached through a string alias."""
    child_orchestration_path(target)
    validate_python_signature(target, "orch")


def validate_target(target, kind: str) -> None:
    if kind == "chip":
        if not isinstance(target, ChipCallable):
            raise TypeError("L2 Workers require a ChipCallable")
    elif isinstance(target, ChipCallable):
        raise TypeError("a ChipCallable can only run on an L2 Worker")
    elif kind == "orch" and isinstance(target, str):
        parse_python_import_target(target)
    else:
        validate_python_signature(target, kind)


def select_targets(
    root: Worker,
    scope: WorkerTopology,
    target,
    *,
    kind: str | None = None,
    level: int | None = None,
    children: Sequence[WorkerRef | WorkerTopology] | None = None,
) -> tuple[str, tuple[WorkerTopology, ...]]:
    """Validate a whole registration and return targets in declaration order."""
    root._check_scope_open()
    if scope is not root.topology and scope not in _descendants(root.topology):
        raise ValueError("registration scope is outside this Worker tree")
    if kind is not None and kind not in ("chip", "orch", "sub"):
        raise ValueError("kind must be 'chip', 'orch' or 'sub'")
    if children is not None:
        if level is not None:
            raise ValueError("level and children are mutually exclusive")
        nodes = _explicit_targets(root, scope, children)
        kind = kind or _node_kind(nodes[0])
        if any(_node_kind(node) != kind for node in nodes):
            raise ValueError("all children must match the same registration kind")
    else:
        if kind is None:
            if not isinstance(target, ChipCallable):
                raise TypeError("Python targets require kind='orch' or kind='sub' when children is omitted")
            kind = "chip"
        if level is None:
            level = 2 if kind == "chip" else scope.level
            if kind == "sub" and scope.kind != "sub":
                level -= 1
        if not isinstance(level, int) or not 2 <= level <= scope.level:
            raise ValueError(f"level must be an integer from 2 to {scope.level} within this scope")
        nodes = tuple(
            node for node in chain((scope,), _descendants(scope)) if node.level == level and _node_kind(node) == kind
        )
        if not nodes:
            raise ValueError(f"no matching {kind} targets at level {level} in this registration scope")

    validate_target(target, kind)
    return kind, nodes
