# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Confirmation tracking for independent uses of one resource generation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Generic, TypeVar

_T = TypeVar("_T")


def release_pending(pending: dict[int, _T], release: Callable[[int, _T], None]) -> dict[int, BaseException]:
    """Visit every independent owner once. Only a positive return retires its entry.

    The caller owns serialization, the phase barrier and the decision whether
    the protocol permits another attempt on the remaining entries.
    """
    errors = {}
    for key in tuple(pending):
        try:
            release(key, pending[key])
        except BaseException as exc:  # noqa: BLE001
            errors[key] = exc
        else:
            del pending[key]
    return errors


_Phase = TypeVar("_Phase", str, int)
_Fanout = Callable[[tuple[int, ...], Callable[[int], None]], None]


class PhasedReclamation(Generic[_Phase]):
    """One serialized cleanup transaction, with independent owners within each phase.

    The protocol owns the retry policy. The optional fanout must join every
    started call before returning or raising, including on interruption.
    """

    def __init__(self, participants: Iterable[int], phases: tuple[_Phase, ...]) -> None:
        owners = dict.fromkeys(participants)
        self._pending = {phase: owners.copy() for phase in phases}

    def pending(self, phase: _Phase) -> tuple[int, ...]:
        return tuple(self._pending[phase])

    def confirm(
        self, phase: _Phase, send: Callable[[int], None], *, fanout: _Fanout | None = None
    ) -> dict[int, BaseException]:
        pending = self._pending[phase]
        for earlier, remaining in self._pending.items():
            if earlier == phase:
                break
            if remaining:
                raise RuntimeError(f"{phase} before {earlier} confirmation from {list(remaining)}")
        if not pending:
            return {}
        if fanout is None:
            return release_pending(pending, lambda owner, _: send(owner))

        # One writer per owner. A deferred interrupt may arrive *after* the
        # replies. Preserve those confirmations without inferring success
        # for a participant whose thread never ran.
        owners = tuple(pending)
        outcomes: dict[int, BaseException | None] = {}

        def visit(owner: int) -> None:
            try:
                send(owner)
            except BaseException as exc:  # noqa: BLE001
                outcomes[owner] = exc
            else:
                outcomes[owner] = None

        try:
            fanout(owners, visit)
        finally:
            for owner, error in outcomes.items():
                if error is None:
                    del pending[owner]
        return {owner: failure for owner in pending if (failure := outcomes[owner]) is not None}


def raise_first(step, items) -> None:
    """Apply ``step`` to every item, then raise the first error it produced.

    Teardown of a resource set is terminal: one handle that cannot be reclaimed
    must not strand the rest, and it must not be reported as success either —
    an unreclaimed device resource is what poisons the worker for its successor.
    """
    first_error: BaseException | None = None
    for item in items:
        try:
            step(item)
        except BaseException as exc:  # noqa: BLE001
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
