# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3-L2 orchestrator communication facade."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .comm_provider import RegionPartLocalView, validate_independent_local_views
from .comm_region import (
    MaterializationError,
    NotifyOp,
    RegionInstanceState,
    SignalTestResult,
    WaitCmp,
    WorkerOwnedRegionReason,
    _RegionControlContextError,
)

WORKER_CHIP_ORCH_COMM_MAGIC = 0x4C334C32
WORKER_CHIP_ORCH_COMM_ABI_MAJOR = 3
WORKER_CHIP_ORCH_COMM_ABI_MINOR = 0
_REGION_MAGIC_VERSION = (
    (WORKER_CHIP_ORCH_COMM_MAGIC << 32) | (WORKER_CHIP_ORCH_COMM_ABI_MAJOR << 16) | WORKER_CHIP_ORCH_COMM_ABI_MINOR
)


@dataclass(frozen=True)
class WorkerChipOrchRegionDesc:
    magic_version: int
    region_id: int
    payload_base: int
    payload_bytes: int
    counter_base: int
    counter_bytes: int

    def scalars(self) -> list[int]:
        return [
            int(self.magic_version),
            int(self.region_id),
            int(self.payload_base),
            int(self.payload_bytes),
            int(self.counter_base),
            int(self.counter_bytes),
        ]


def worker_chip_orch_region_desc_from_local_views(
    provider_resource_id: int, payload_view: RegionPartLocalView, counter_view: RegionPartLocalView
) -> WorkerChipOrchRegionDesc:
    payload_view, counter_view = validate_independent_local_views(payload_view, counter_view)
    return WorkerChipOrchRegionDesc(
        magic_version=_REGION_MAGIC_VERSION,
        region_id=int(provider_resource_id),
        payload_base=int(payload_view.local_base),
        payload_bytes=int(payload_view.logical_bytes),
        counter_base=int(counter_view.local_base),
        counter_bytes=int(counter_view.logical_bytes),
    )


def _counter_value(value: int) -> int:
    value = int(value)
    if not -(1 << 31) <= value < (1 << 31):
        raise ValueError("region counter operand must fit in int32")
    return value


class WorkerChipOrchCounter:
    def __init__(self, region: WorkerChipOrchRegion, offset: int) -> None:
        self._region = region
        self._offset = int(offset)

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def addr(self) -> int:
        return int(self._region.descriptor.counter_base) + self._offset

    def notify(self, value: int, op: NotifyOp = NotifyOp.Set) -> None:
        self._region._cover_dead_peer()
        self._region._ensure_live()
        self._region._direct_counter_notify(self._offset, _counter_value(value), NotifyOp(op))

    def test(self, cmp_value: int, cmp: WaitCmp) -> SignalTestResult:
        self._region._cover_dead_peer()
        self._region._ensure_live()
        return self._region._direct_counter_test(self._offset, _counter_value(cmp_value), WaitCmp(cmp))

    def wait(self, cmp_value: int, cmp: WaitCmp, timeout: float) -> int:
        self._region._cover_dead_peer()
        self._region._ensure_live()
        seconds = float(timeout) if timeout is not None else 0.0
        if not math.isfinite(seconds) or seconds < 1e-9:
            raise ValueError("region counter wait requires a positive timeout of at least 1 ns and a finite duration")
        return self._region._direct_counter_wait(self._offset, _counter_value(cmp_value), WaitCmp(cmp), seconds)


class WorkerChipOrchRegion:
    def __init__(self, owner: Any, instance: Any, desc: WorkerChipOrchRegionDesc) -> None:
        self._owner = owner
        self._instance = instance
        self._worker_id = int(instance.worker_id)
        self._descriptor = desc
        self._released = False
        self._worker_owned = owner._region_instance_registry.is_worker_owned(instance)
        self._owned_release_attempted = False

    @property
    def descriptor(self) -> WorkerChipOrchRegionDesc:
        return self._descriptor

    @property
    def region_id(self) -> int:
        return int(self._descriptor.region_id)

    @property
    def expired(self) -> bool:
        try:
            return self._instance.state is not RegionInstanceState.LIVE
        except MaterializationError:
            return True

    def descriptor_scalars(self) -> list[int]:
        self._ensure_live()
        return self._descriptor.scalars()

    def payload_write(self, offset: int, host_buffer: Any, nbytes: int | None = None) -> None:
        self._cover_dead_peer()
        self._ensure_live()
        self._instance.payload_write(offset, host_buffer, nbytes)

    def payload_read(self, offset: int, host_buffer: Any, nbytes: int | None = None) -> None:
        self._cover_dead_peer()
        self._ensure_live()
        self._instance.payload_read(offset, host_buffer, nbytes)

    def counter(self, offset: int) -> WorkerChipOrchCounter:
        self._ensure_live()
        offset = int(offset)
        self._instance.counter(offset)
        return WorkerChipOrchCounter(self, offset)

    def free(self) -> None:
        if self._released:
            return
        self._released = True

    def _remember_data_plane_error(self, error: BaseException) -> None:
        self._instance.record_data_plane_error(error)

    def _cover_dead_peer(self) -> None:
        # Report-class reasons are already specific. Do not consult /proc for them.
        if not self._worker_owned:
            return
        reason = self._instance.unusable_reason
        if reason is WorkerOwnedRegionReason.PEER_RELEASED or reason is WorkerOwnedRegionReason.FATE_UNKNOWN:
            return
        self._owner._check_region_provider(self._instance)

    def _ensure_live(self) -> None:
        if self._worker_owned:
            reason = self._instance.unusable_reason
            if reason is WorkerOwnedRegionReason.PEER_RELEASED:
                raise RuntimeError(
                    f"L3-L2 worker-owned region {self.region_id} is unusable because the chip process "
                    "released its provider resources; do not use it"
                )
            if reason is WorkerOwnedRegionReason.FATE_UNKNOWN:
                raise RuntimeError(
                    f"L3-L2 worker-owned region {self.region_id} is unusable; the fate of its device memory "
                    "is unknown; you can rebuild the Worker"
                )
        if self.expired:
            if self._worker_owned:
                raise RuntimeError(self._unusable_worker_owned_message())
            raise RuntimeError(f"L3-L2 region {self.region_id} expired after orchestration run")
        if self._released:
            raise RuntimeError(f"L3-L2 region {self.region_id} has been released")
        if self._worker_owned and self._instance.unusable_reason is WorkerOwnedRegionReason.RUN_FAILED:
            raise RuntimeError(
                f"L3-L2 worker-owned region {self.region_id} is unusable because the previous run failed; "
                "release it and create another"
            )
        if self._instance.data_plane_error is not None:
            if self._worker_owned:
                raise RuntimeError(f"L3-L2 worker-owned region {self.region_id} is poisoned")
            raise RuntimeError(f"L3-L2 region {self.region_id} is poisoned")

    def _unusable_worker_owned_message(self) -> str:
        if self._instance.state is RegionInstanceState.CLOSE_FAILED:
            return (
                f"L3-L2 worker-owned region {self.region_id} could not be fully reclaimed; no further work "
                "is admitted on this Worker, which has to be closed"
            )
        if self._owned_release_attempted:
            return f"L3-L2 worker-owned region {self.region_id} has been released; create a new region to continue"
        return (
            f"L3-L2 worker-owned region {self.region_id} was reclaimed when this Worker closed; "
            "create a new region on a new Worker"
        )

    def _direct_counter_notify(self, offset: int, value: int, op: NotifyOp) -> None:
        try:
            self._instance.counter(offset).notify(int(value), NotifyOp(op))
        except _RegionControlContextError:
            raise
        except Exception as exc:
            self._remember_data_plane_error(exc)
            raise

    def _direct_counter_test(self, offset: int, cmp_value: int, cmp: WaitCmp) -> SignalTestResult:
        try:
            return self._instance.counter(offset).test(int(cmp_value), WaitCmp(cmp))
        except _RegionControlContextError:
            raise
        except Exception as exc:
            self._remember_data_plane_error(exc)
            raise

    def _direct_counter_wait(self, offset: int, cmp_value: int, cmp: WaitCmp, timeout: float) -> int:
        try:
            return self._instance.counter(offset).wait(int(cmp_value), WaitCmp(cmp), timeout)
        except TimeoutError:
            raise
        except _RegionControlContextError:
            raise
        except Exception as exc:
            self._remember_data_plane_error(exc)
            raise
