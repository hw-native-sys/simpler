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
from contextlib import closing, suppress
from pathlib import Path

from _task_interface import _DeviceLeaseControlNotSent, _DeviceLeaseReplyPending
from simpler.buffer import create_host_shared_buffer, mint_owner_instance_id
from simpler.buffer_export import BufferExportError
from simpler.task_interface import DataType

from .main import _TILE, _WINDOW, _execute_compute, _retire_lease, _tile
from .subworker import read_command, window_record

_states = {}


class _KvOwner:
    def __init__(self, descriptor, *, local_worker_id=0):
        self.descriptor = descriptor
        self.buffer = None
        self.exported = None
        self.window = None
        self.local_worker_id = local_worker_id

    def prepare(self, orch, receipt):
        error = None
        try:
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
            self.window = window_record(self.exported)
            try:
                self.descriptor.write_text(json.dumps(self.window), encoding="utf-8")
            except OSError as exc:
                if error is None:
                    error = str(exc)
        # L4 detects a missing receipt. Keep the L3 callable usable for recovery.
        with suppress(OSError):
            Path(receipt).write_text(json.dumps({"error": error, "window": self.window}), encoding="utf-8")

    def copy(self, orch, slot, value, *, writing):
        if self.buffer is None:
            raise RuntimeError("the L3 KV buffer is not prepared")
        # Only the synchronous check/fill copy needs staging. The exported KV stays on device.
        with (
            closing(create_host_shared_buffer(_TILE, mint_owner_instance_id(), 1)) as host,
            host.host_view() as view,
        ):
            if writing:
                view[:] = _tile(value)
                orch.copy_to(self.buffer, host, dst_offset=slot * _TILE)
                return True
            orch.copy_from(host, self.buffer, src_offset=slot * _TILE)
            return view == _tile(value)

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
    local = command.pop("local_worker_id")
    if operation == "prepare":
        if local in _states:
            raise RuntimeError("KV owner already prepared")
        state = _KvOwner(Path(command.pop("descriptor")), local_worker_id=local)
        _states[local] = state
        state.prepare(orch, **command)
    elif operation == "release":
        error = None
        state = _states[local]
        try:
            state.release(orch)
        except (_DeviceLeaseControlNotSent, _DeviceLeaseReplyPending) as exc:
            error = str(exc)
        # Preserve the exact identity until L4 has a durable copy, even if both prepare writes failed.
        Path(command["receipt"]).write_text(json.dumps({"error": error, "window": state.window}), encoding="utf-8")
        if error is None:
            del _states[local]
    else:
        raise ValueError(f"unknown L3 KV command {operation!r}")
