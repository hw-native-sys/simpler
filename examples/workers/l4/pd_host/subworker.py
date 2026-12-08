# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resident host transfer callable for a paired Direct MPI subworker."""

import ctypes
import json
import os
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns

from simpler.buffer_export import (
    BufferExport,
    BufferImportError,
    BufferMapping,
    DomainWindowExport,
    DomainWindowMapping,
)
from simpler.task_interface import TaskArgs

from .hixl import DeviceEndpoint, HixlDeviceLink

_TAG = "pd-kv"
_session = None


def command_args(operation, **fields):
    encoded = json.dumps({"operation": operation, **fields}, separators=(",", ":")).encode()
    args = TaskArgs()
    args.add_scalar(len(encoded))
    for offset in range(0, len(encoded), 8):
        args.add_scalar(int.from_bytes(encoded[offset : offset + 8], "little"))
    return args


def window_record(lease):
    if isinstance(lease, BufferExport):
        return {**asdict(lease), "descriptor": lease.descriptor.hex()}
    return {
        **asdict(lease),
        "owner_instance_id": lease.owner_instance_id.hex(),
        "fabric_handle": lease.fabric_handle.hex(),
    }


def buffer_export_from_record(window):
    return BufferExport(**{**window, "descriptor": bytes.fromhex(window["descriptor"])})


def read_command(args):
    message = b"".join(args.scalar(index).to_bytes(8, "little") for index in range(1, args.scalar_count()))
    return json.loads(message[: args.scalar(0)])


def _acl_call(acl, operation, *args):
    status = getattr(acl, operation)(*args)
    if status:
        raise RuntimeError(f"{operation} failed with status {status}")


class _Transfer:
    def __init__(self, endpoint, window):
        self.endpoint = DeviceEndpoint(**endpoint)
        self.window = window
        self.acl = ctypes.CDLL("libascendcl.so")
        self.acl.aclInit.argtypes = [ctypes.c_char_p]
        self.acl.aclrtSetDevice.argtypes = [ctypes.c_int32]
        self.acl.aclrtResetDevice.argtypes = [ctypes.c_int32]
        self.device = window["device_id"]
        self.acl_initialized = False
        self.device_selected = False
        self.mapping = None
        self.extent = 0
        self.server = None
        self.routes = {}
        self.uncertain_write = False

    def prepare(self):
        _acl_call(self.acl, "aclInit", None)
        self.acl_initialized = True
        _acl_call(self.acl, "aclrtSetDevice", self.device)
        self.device_selected = True
        try:
            self.map_window()
        except BufferImportError as exc:
            self.mapping = exc.mapping
            raise
        print(f"PD_WINDOW_MAPPED pid={os.getpid()} device={self.device} bytes={self.extent}", flush=True)

    def map_window(self):
        window = self.window
        if "descriptor" in window:
            lease = buffer_export_from_record(window)
            self.mapping = BufferMapping(lease)
            self.extent = self.mapping.descriptor.nbytes
        else:
            lease = DomainWindowExport(
                **{
                    **window,
                    "owner_instance_id": bytes.fromhex(window["owner_instance_id"]),
                    "fabric_handle": bytes.fromhex(window["fabric_handle"]),
                }
            )
            self.mapping = DomainWindowMapping(lease)
            self.extent = lease.nbytes

    def listen(self, host, port):
        self.server = HixlDeviceLink(self.endpoint, host, port)
        self.server.register(_TAG, self.base, self.extent)
        self.server.listen()

    @property
    def base(self):
        if self.mapping is None:
            raise RuntimeError("the device window is not mapped")
        return self.mapping.base

    def connect(self, rank, endpoint, host, port):
        if rank in self.routes:
            raise ValueError("Decode route is already connected")
        link = HixlDeviceLink(self.endpoint, host, port, peer=DeviceEndpoint(**endpoint))
        self.routes[rank] = (link, 0, 0)
        link.register(_TAG, self.base, self.extent)
        link.connect()
        destination, extent = link.remote_region(_TAG)
        self.routes[rank] = (link, destination, extent)

    def put(self, rank, segments, trace):
        if self.uncertain_write:
            raise RuntimeError("the transfer worker has an unconfirmed write")
        if rank not in self.routes:
            raise ValueError("the transfer destination is not connected")
        link, destination, extent = self.routes[rank]
        source = self.base
        batch = []
        for source_offset, destination_offset, size in segments:
            if (
                size <= 0
                or source_offset < 0
                or source_offset + size > self.extent
                or destination_offset < 0
                or destination_offset + size > extent
            ):
                raise ValueError("transfer exceeds a registered window")
            batch.append((source + source_offset, destination + destination_offset, size))
        self.uncertain_write = True
        started = monotonic_ns()
        link.batch_put(batch)
        finished = monotonic_ns()
        self.uncertain_write = False
        request, task = trace
        with suppress(OSError):
            print(
                f"PD_PUT_OK pid={os.getpid()} request={request} task={task} start_ns={started} end_ns={finished}",
                flush=True,
            )

    def close(self):
        if self.uncertain_write:
            raise RuntimeError("cannot retire the mapping after an unconfirmed write")
        for rank, (link, _, _) in list(self.routes.items()):
            link.close()
            del self.routes[rank]
        if self.server is not None:
            self.server.close()
            self.server = None
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
        if self.device_selected:
            _acl_call(self.acl, "aclrtResetDevice", self.device)
            self.device_selected = False
        if self.acl_initialized:
            _acl_call(self.acl, "aclFinalize")
            self.acl_initialized = False


def transfer_task(args):
    """Execute in the paired rank's persistent callback thread."""
    command = read_command(args)
    result_path = command.pop("result_receipt", None)
    if result_path is not None:
        if command["operation"] != "put":
            raise ValueError("a write receipt requires a put operation")
        error = None
        try:
            _dispatch(command)
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc) or type(exc).__name__
        Path(result_path).write_text(
            json.dumps(
                {
                    "error": error,
                    "uncertain": error is not None and (_session is None or _session.uncertain_write),
                }
            ),
            encoding="utf-8",
        )
        return
    receipt_path = command.pop("init_receipt", None)
    if receipt_path is None:
        _dispatch(command)
        return
    error = None
    try:
        _dispatch(command)
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc) or type(exc).__name__
    Path(receipt_path).write_text(json.dumps(error), encoding="utf-8")


def _dispatch(command):
    global _session  # noqa: PLW0603 -- one transfer session owned by the rank
    operation = command.pop("operation")
    if operation == "prepare":
        if _session is not None:
            raise RuntimeError("the transfer worker already has an active window")
        _session = _Transfer(**command)
        _session.prepare()
        return
    if operation == "close":
        if _session is not None:
            _session.close()
            _session = None
        return
    if _session is None:
        raise RuntimeError("the transfer worker needs a prepared window")
    handlers = {"listen": _session.listen, "connect": _session.connect, "put": _session.put}
    handlers[operation](**command)
