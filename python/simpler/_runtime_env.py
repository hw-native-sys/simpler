# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker runtime settings captured at startup."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .task_interface import RuntimeEnv


def _timeout_override(name: str, default: int, maximum: int) -> int:
    # Match parse_runtime_timeout_uint in host/runtime_timeout_config.h.
    token = os.getenv(name, "").strip(" \t\n\r\v\f").removeprefix("+")
    if not token.isascii() or not token.isdecimal():
        return default
    digits = token.lstrip("0")
    if not digits or len(digits) > len(str(maximum)):
        return default
    value = int(digits)
    return value if value <= maximum else default


@dataclass(frozen=True)
class ChipCapabilities:
    """Backend requirements known before a chip process can load its runtime."""

    direct_admission: bool
    child_admission: bool
    local_host_mappings: bool
    native_storage: bool
    input_pack_plan: bool
    serial_swimlane_close: bool
    needs_clean_interpreter: bool


@lru_cache
def chip_capabilities(platform: str | None, runtime: str | None) -> ChipCapabilities:
    """Describe device features without loading CANN in a parent process."""
    tmr = runtime == "tensormap_and_ringbuffer"
    hbg = runtime == "host_build_graph"
    return ChipCapabilities(
        direct_admission=platform in ("a2a3", "a5", "a6"),
        child_admission=platform in ("a2a3", "a5"),
        local_host_mappings=platform in ("a2a3", "a5") and tmr,
        native_storage=platform == "a2a3",
        input_pack_plan=platform == "a5" and hbg,
        serial_swimlane_close=platform == "a5" and (tmr or hbg),
        needs_clean_interpreter=platform == "a5" and tmr,
    )


def device_cleanup_timeout_s(platform: str | None) -> float | None:
    """Allow for one device drain, reset, probe and cleanup report."""
    if platform not in ("a2a3", "a5"):
        return None
    # Match resolve_onboard_timeout_config before launching a device process.
    # Invalid fields default individually. Invalid ordering resets the whole profile.
    default_op_us, default_sync_ms = 45_000_000, 50_000
    scheduler_ms = _timeout_override("SIMPLER_SCHEDULER_TIMEOUT_MS", 20_000, 2**31 - 1)
    op_us = _timeout_override("SIMPLER_OP_EXECUTE_TIMEOUT_US", default_op_us, 2**64 - 1)
    sync_ms = _timeout_override("SIMPLER_STREAM_SYNC_TIMEOUT_MS", default_sync_ms, 2**31 - 1)
    if not scheduler_ms * 1000 < op_us < sync_ms * 1000 or sync_ms <= scheduler_ms + 1500:
        sync_ms = default_sync_ms

    # An SDMA Worker gets one reset attempt. The reset API has no caller-supplied timeout.
    return sync_ms / 1000 + 30.0


@dataclass(frozen=True)
class RuntimeEnvFields:
    """Immutable snapshot for a direct MPI executor specification."""

    ring_task_window: tuple[int, ...]
    ring_heap: tuple[int, ...]
    ring_dep_pool: tuple[int, ...]

    @classmethod
    def from_env(cls, env: RuntimeEnv) -> RuntimeEnvFields:
        return cls(tuple(env.ring_task_window), tuple(env.ring_heap), tuple(env.ring_dep_pool))


def pack_runtime_env(env: RuntimeEnv | None) -> dict | None:
    return asdict(RuntimeEnvFields.from_env(env)) if env is not None else None


def unpack_runtime_env(fields: dict | RuntimeEnvFields | None) -> RuntimeEnv | None:
    if fields is None:
        return None
    from .task_interface import RuntimeEnv  # noqa: PLC0415 -- topology imports do not require the native module

    env = RuntimeEnv(**(asdict(fields) if isinstance(fields, RuntimeEnvFields) else fields))
    env.validate()
    return env
