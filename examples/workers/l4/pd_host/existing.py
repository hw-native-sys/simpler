# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""L3-owned KV storage for the paired Host transfer example."""

import json
from pathlib import Path

from _task_interface import _DeviceLeaseControlNotSent, _DeviceLeaseReplyPending
from simpler.buffer_export import BufferExportError
from simpler.task_interface import DataType

from .main import _TILE, _WINDOW, _execute_compute, _retire_lease, _tile
from .subworker import read_command, window_record

_states = {}


def startup(context):
    global _states  # noqa: PLW0603 -- rank-local owners
    _states = {
        int(local): _KvOwner(context.inner_worker, Path(path), local_worker_id=int(local))
        for local, path in context.parameters["descriptors"].items()
    }


class _KvOwner:
    def __init__(self, worker, descriptor, *, local_worker_id=0):
        self.worker = worker
        self.descriptor = descriptor
        self.buffer = None
        self.exported = None
        self.host = None
        self.local_worker_id = local_worker_id

    def prepare(self, orch, receipt):
        error = None
        try:
            # The L3 Worker owns this staging buffer through close.
            self.host = self.worker.create_buffer(_TILE)
            self.buffer = orch.alloc_child_tensor(
                self.local_worker_id, (_WINDOW // 4,), DataType.FLOAT32, exportable=True
            )
            self.exported = orch.export_child_buffer(self.buffer)
        except BufferExportError as exc:
            self.exported = exc.exported
            error = str(exc)
        except (BufferError, OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
        if self.exported is not None:
            try:
                self.descriptor.write_text(json.dumps(window_record(self.exported)), encoding="utf-8")
            except OSError as exc:
                if error is None:
                    error = str(exc)
        Path(receipt).write_text(
            json.dumps({"error": error, "window": None if self.exported is None else window_record(self.exported)}),
            encoding="utf-8",
        )

    def copy(self, orch, slot, value, *, writing):
        if self.host is None or self.buffer is None:
            raise RuntimeError("the L3 KV buffers are not prepared")
        if writing:
            self.host.shm.buf[:] = _tile(value)
            orch.copy_to(self.buffer, self.host, dst_offset=slot * _TILE)
            return True
        else:
            orch.copy_from(self.host, self.buffer, src_offset=slot * _TILE)
            correct = self.host.shm.buf == _tile(value)
            return correct

    def release(self, orch):
        if self.exported is not None:
            _retire_lease(orch.release_child_export, self.exported)
            self.exported = None
        if self.buffer is not None:
            orch.free(self.buffer)
            self.buffer = None


def existing_task(orch, args, cfg):
    command = read_command(args)
    operation = command.pop("operation")
    if operation == "execute":

        def storage(local):
            return _states[local].buffer

        def copy(local, slot, value, *, writing):
            return _states[local].copy(orch, slot, value, writing=writing)

        _execute_compute(orch, cfg, command, storage, copy)
        return
    state = _states[command.pop("local_worker_id")]
    if operation == "prepare":
        state.prepare(orch, **command)
    elif operation == "release":
        error = None
        try:
            state.release(orch)
        except (_DeviceLeaseControlNotSent, _DeviceLeaseReplyPending) as exc:
            error = str(exc)
        Path(command["receipt"]).write_text(json.dumps(error), encoding="utf-8")
    else:
        raise ValueError(f"unknown L3 KV command {operation!r}")
