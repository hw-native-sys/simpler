# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Startup-only transport for Worker runtime capacities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .task_interface import RuntimeEnv


@dataclass(frozen=True)
class RuntimeEnvFields:
    """Immutable snapshot for a direct MPI executor specification."""

    ring_task_window: tuple[int, ...]
    ring_heap: tuple[int, ...]
    ring_dep_pool: tuple[int, ...]
    sdma_cmo: bool = False

    @classmethod
    def from_env(cls, env: RuntimeEnv) -> RuntimeEnvFields:
        return cls(tuple(env.ring_task_window), tuple(env.ring_heap), tuple(env.ring_dep_pool), env.sdma_cmo)


def pack_runtime_env(env: RuntimeEnv | None) -> dict | None:
    return asdict(RuntimeEnvFields.from_env(env)) if env is not None else None


def unpack_runtime_env(fields: dict | RuntimeEnvFields | None) -> RuntimeEnv | None:
    if fields is None:
        return None
    from .task_interface import RuntimeEnv  # noqa: PLC0415 -- topology imports do not require the native module

    env = RuntimeEnv(**(asdict(fields) if isinstance(fields, RuntimeEnvFields) else fields))
    env.validate()
    return env
