# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""External test work directories and physical device assignment."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

_ACTIVE = ContextVar("dsv41_workspace")


@dataclass(frozen=True)
class Workspace:
    root: Path
    fixtures: Path
    devices: tuple


def current_workspace():
    return _ACTIVE.get()


@contextmanager
def workspace(root, devices, *, fixtures=None):
    root = Path(root).resolve()
    source_tree = Path(__file__).resolve().parents[7]
    if root == source_tree or source_tree in root.parents:
        raise ValueError("Test work directory must be outside the DSv41 source tree")
    devices = tuple(sorted(devices))
    if len(devices) != 4 or devices != tuple(range(devices[0], devices[0] + 4)) or devices[0] % 4:
        raise ValueError("Select one aligned quartet of devices sharing a home GM domain")
    root.mkdir(parents=True, exist_ok=True)
    cache = Path(fixtures).resolve() if fixtures else root / "fixtures" / "generated"
    if cache == source_tree or source_tree in cache.parents:
        raise ValueError("Fixture cache must be outside the checkout")
    cache.mkdir(parents=True, exist_ok=True)
    token = _ACTIVE.set(Workspace(root, cache, devices))
    try:
        yield current_workspace()
    finally:
        _ACTIVE.reset(token)
