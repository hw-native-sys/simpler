#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Correlate MPI endpoint receipts with the physical chip's native trace."""

from dataclasses import dataclass

from _task_interface import _MpiTaskPhase as TaskPhase
from simpler.remote_l3_protocol import PROTOCOL_VERSION


@dataclass(frozen=True)
class ChipEvidence:
    worker: object
    endpoint: int = 0

    def read(self):
        with self.worker._operation_lease("observe MPI chip", requires_execution_context=False):
            return self.worker._worker._chip_snapshot(self.endpoint)

    def rows(self):
        _, tasks = self.read()
        result = []
        for task in tasks:
            identity = (
                PROTOCOL_VERSION,
                task.parent_run,
                task.slot,
                task.generation,
                task.leaf_dispatch,
                task.task_slot,
                task.group_index,
                task.group_size,
            )
            result.append((identity, task.phase, task.accepted, task.sequence, task.capacity))
        return result

    def held_slots(self):
        _, tasks = self.read()
        return {
            task.slot for task in tasks if task.generation and task.phase in (TaskPhase.PENDING, TaskPhase.LAUNCHED)
        }


def local_chip_pids(worker):
    session = worker._mpi_direct_session
    parent = session.topology.deployment_host(session.parent_rank)
    result = []
    for spec in worker._mpi_direct_worker_specs:
        if spec.level == 2:
            if session.topology.deployment_host(spec.rank) != parent:
                raise ValueError("local trace reader requires the chip rank on its own host")
            pid, _ = ChipEvidence(worker, spec.worker_id).read()
            if pid <= 0:
                raise ValueError("chip rank did not report its process identity")
            result.append(pid)
    return result
