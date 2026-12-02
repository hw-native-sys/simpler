# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Drive staged chip tasks and publish hardware observations on an MPI L2 rank."""

from __future__ import annotations

import json
import os
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .buffer import BackendKind
from .ccu import ChipCcuRunSet
from .host_ddr_l3 import ChildHostMappings
from .remote_l3_protocol import FrameHeader, FrameType, TaskDispatchIdentity, encode_completion


@dataclass(frozen=True)
class ChipDispatch:
    identity: TaskDispatchIdentity
    owner: bytes
    chip_rank: int
    capture_index: int
    capture_prefix: str
    digest: bytes

    def native_options(self):
        identity = self.identity
        return dict(
            run_id=identity.run_id,
            dispatch_id=identity.dispatch_id,
            owner_instance_id=self.owner,
            chip_rank=self.chip_rank,
            capture_index=self.capture_index,
            task_slot=identity.task_slot,
            group_index=identity.group_index,
            group_size=identity.group_size,
        )

    def record(self, native):
        if not self.capture_prefix:
            return
        slot, generation, dispatch = native.lease_identity
        identity = self.identity
        if not generation or dispatch != identity.dispatch_id:
            raise RuntimeError("diagnostic receipt disagrees with chip lease")
        target = Path(self.capture_prefix) / "dispatch_identity.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "run_id": identity.run_id,
                        "task_slot": identity.task_slot,
                        "group_index": identity.group_index,
                        "group_size": identity.group_size,
                        "host_pid": os.getpid(),
                        "owner_instance_id": self.owner.hex(),
                        "chip_rank": self.chip_rank,
                        "local_capture_index": self.capture_index,
                        "endpoint_dispatch_id": dispatch,
                        "pipeline_slot": slot,
                        "pipeline_generation": generation,
                        "callable_digest": self.digest.hex(),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


@dataclass
class _Pending:
    native: Any
    run: Any
    mission: ChipCcuRunSet | None
    imports: frozenset
    backings: list
    on_complete: Callable[[], None] | None = None
    activation_requested: bool = False
    activated: bool = False
    activation_error: BaseException | None = None
    observation_error: BaseException | None = None
    observed: bool = False
    reported_preparation: int = 0
    accepted: bool = False
    ended: bool = False
    cancelled: bool = False


class MpiChipProgress:
    def __init__(self, worker, conn, manifest, resource_sets: int):
        self.worker = worker
        self.conn = conn
        self.session_id = manifest["session_id"]
        self.worker_id = manifest["worker_id"]
        self.resource_sets = resource_sets
        self.tasks: dict[int, _Pending] = {}
        self.import_users: Counter = Counter()
        self.failed = False

    def _send(self, sequence, kind, payload):
        self.conn.send_frame(FrameHeader(kind, self.session_id, self.worker_id, sequence), payload)

    def _progress(self, seq, kind, disposition=0, capacity=0):
        if self.resource_sets > 1:
            native = self.tasks[seq].native
            lease = native.lease_identity
            self._send(seq, FrameType.TASK_PROGRESS, struct.pack("<BBIIQQ", kind, disposition, capacity, *lease))

    def stage(
        self,
        sequence,
        prepared,
        callable_,
        args,
        config,
        tensors,
        backings,
        dispatch,
        ccu_bindings=(),
        on_complete=None,
    ):
        executing = sum(not task.ended for task in self.tasks.values())
        if (
            self.failed
            or sequence in self.tasks
            or executing >= self.resource_sets
            or len(self.tasks) >= self.resource_sets + 2
        ):
            raise RuntimeError("chip task cannot enter this executor's run queue")
        imports = frozenset(
            tensor.buffer.identity
            for tensor in tensors
            if tensor.buffer.backend_kind in (BackendKind.POSIX_SHM, BackendKind.NAMED_SHM_SLICE)
        )
        mission = None
        if ccu_bindings:
            run, native, mission = self.worker._stage_mpi_ccu_task(callable_, args, config, ccu_bindings, dispatch)
        else:
            run, native = self.worker._stage_mpi_chip_task(callable_, args, config, dispatch)
        task = _Pending(native, run, mission, imports, backings, on_complete)
        self.tasks[sequence] = task
        self.import_users.update(imports)
        native.enable_peer_cancel()
        if prepared:
            disposition = int(native.preparation_disposition.value)
            self._progress(sequence, 0, disposition)
            task.reported_preparation = disposition
        else:
            self.activate(sequence)

    def activate(self, sequence):
        task = self.tasks.get(sequence)
        if task is None or task.activated:
            return
        task.activation_requested = True
        if task.cancelled:
            self._abandon(sequence, task, RuntimeError("chip task cancelled before activation"))
            return
        # Each mission owns the domain's active control table until its producer
        # and mission both retire. Ordinary tasks without this ordering may overlap.
        for predecessor_sequence, predecessor in self.tasks.items():
            if predecessor_sequence == sequence:
                break
            if task.mission is not None or predecessor.mission is not None:
                predecessor.observed = True
                return
        try:
            if task.mission is not None:
                task.mission.begin()
            task.native.activate()
            task.activated = True
        except Exception as error:
            if not task.native.launched:
                self._abandon(sequence, task, error)
            else:
                task.activated = True
                task.observed = True
                task.activation_error = error
                self.cancel(sequence)

    def observe(self, sequence):
        task = self.tasks.get(sequence)
        if task is not None:
            task.observed = True

    def cancel(self, sequence):
        task = self.tasks.get(sequence)
        if task is None:
            return False
        task.native.request_peer_cancel()
        task.cancelled = True
        return True

    def _cancel_active(self):
        for sequence in self.tasks:
            self.cancel(sequence)

    def _retire(self, seq, task, error=None, *, reclaimed=False, fence_successors=True):
        if task.mission is not None:
            try:
                if error is None and task.activated:
                    task.mission.finish()
                elif not task.mission.started:
                    task.mission.discard()
                else:
                    self.worker._mpi_ccu_terminal = True
            except Exception as mission_error:
                self.worker._mpi_ccu_terminal = True
                error = mission_error
            if self.worker._mpi_ccu_terminal:
                reclaimed = False
        if error is None or reclaimed:
            try:
                if error is None and task.on_complete is not None:
                    task.on_complete()
                self._release_task_buffers(task)
            except Exception as cleanup_error:
                error = cleanup_error
        if error is not None:
            self.failed = True
        del self.tasks[seq]
        measured = self.worker._chip_worker.admissible_run_resource_sets if self.resource_sets > 1 else 0
        self._send(
            seq, FrameType.COMPLETION, encode_completion(seq, int(error is not None), str(error or ""), measured)
        )

        if error is not None and fence_successors:
            self._fail_successors(seq, error)

    def _release_task_buffers(self, task):
        if task.imports:
            registry = self.worker._l2_import_registry()
            for identity in task.imports:
                self.import_users[identity] -= 1
                if not self.import_users[identity]:
                    del self.import_users[identity]
                    mapping = registry.host_mappings
                    if not isinstance(mapping, ChildHostMappings) or not mapping.retains_import(identity):
                        registry.unregister(identity)
        for backing in task.backings:
            self.worker.release_buffer(backing)

    def _fail_successors(self, failed_sequence, cause):
        for sequence, task in tuple(self.tasks.items()):
            if sequence <= failed_sequence:
                continue
            if task.native.launched:
                # An already launched run owns device resources until its native terminal receipt.
                self.cancel(sequence)
                task.observed = True
                continue
            error = RuntimeError(f"chip predecessor {failed_sequence} failed: {cause}")
            self._abandon(sequence, task, error, fence_successors=False)

    def _abandon(self, sequence, task, error, *, fence_successors=True):
        try:
            task.native.abandon()
            task.run.wait()
        except Exception as cleanup_error:
            error = RuntimeError(f"{error}; chip cleanup: {cleanup_error}")
        reclaimed = task.native._owner_recovery_required is False
        self._retire(sequence, task, error, reclaimed=reclaimed, fence_successors=fence_successors)

    def _advance(self, seq, task):
        done = task.native.done()
        if task.reported_preparation == 1 and not task.accepted:
            disposition = int(task.native.preparation_disposition.value)
            if disposition == 2:
                self._progress(seq, 0, disposition)
                task.reported_preparation = disposition
        if task.native.launched and not task.accepted:
            self._progress(seq, 1)
            task.accepted = True
        if task.observed and task.accepted and not done and not task.native._execution_ended:
            observed = self.conn.wait_for_chip_observation(task.native.wait, self.cancel, self._cancel_active)
            if observed is None:
                # A successor may have arrived during native.done(). Let the owner stage it first.
                return False
            done, task.observation_error = observed
            if not done:
                raise RuntimeError("chip observation returned without a completion")
        if task.accepted and task.native._execution_ended and not task.ended:
            capacity = self.worker._chip_worker.admissible_run_resource_sets
            self._progress(seq, 3, capacity=capacity)
            task.ended = True
        return done

    def poll(self):
        complete = []
        for seq, task in tuple(self.tasks.items()):
            if seq not in self.tasks:
                continue
            if task.cancelled and not task.activated:
                self._abandon(seq, task, RuntimeError("chip task cancelled before activation"))
                continue
            if task.activation_requested and not task.activated:
                self.activate(seq)
                if seq not in self.tasks:
                    continue
            try:
                if self._advance(seq, task):
                    complete.append((seq, task))
            except Exception as error:
                self._retire(seq, task, error, reclaimed=task.native._owner_recovery_required is False)
        for seq, task in complete:
            if seq not in self.tasks:
                continue
            if task.run is not None:
                idle = all(sibling.ended for sibling in self.tasks.values())
                pressure = len(self.tasks) >= self.resource_sets + 2 and all(
                    sibling.activated for sibling in self.tasks.values()
                )
                if self.resource_sets > 1 and not (task.observed or idle or pressure):
                    continue
                try:
                    task.run.wait()
                except Exception as error:
                    reclaimed = task.native._owner_recovery_required is False
                    self._retire(seq, task, error, reclaimed=reclaimed)
                    continue
            self._retire(seq, task, task.activation_error or task.observation_error, reclaimed=True)

    def drain(self):
        for seq, task in tuple(self.tasks.items()):
            if seq not in self.tasks:
                continue
            if not task.activated:
                self._abandon(seq, task, RuntimeError("chip task cancelled during shutdown"))
                continue
            try:
                task.run.wait()
            except Exception as error:
                self._retire(seq, task, error, reclaimed=task.native._owner_recovery_required is False)
            else:
                self._retire(seq, task, task.activation_error, reclaimed=True)
