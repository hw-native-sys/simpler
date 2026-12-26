# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side HIXL CS operations. Call from the thread bound to the allocation's ACL context."""

import ctypes as ct
import os
from dataclasses import dataclass
from ipaddress import IPv4Address

_HANDLE = ct.c_void_p
_TEXT = ct.c_char_p
_I32 = ct.c_int32
_U64 = ct.c_uint64
_HANDLE_OUT = ct.POINTER(_HANDLE)
_U64_OUT = ct.POINTER(_U64)
_SIGNATURES = {
    "server_create": (_TEXT, _I32, _TEXT, _I32, _HANDLE_OUT),
    "client_create": (_TEXT, _I32, _TEXT, _I32, _TEXT, _I32, _HANDLE_OUT),
    "server_register": (_HANDLE, _TEXT, _U64, _U64, _HANDLE_OUT),
    "client_register": (_HANDLE, _TEXT, _U64, _U64, _HANDLE_OUT),
    "listen": (_HANDLE,),
    "connect": (_HANDLE,),
    "remote_region": (_HANDLE, _TEXT, _U64_OUT, _U64_OUT),
    "write": (_HANDLE, _U64_OUT, _U64_OUT, _U64_OUT, ct.c_uint32),
    "server_unregister": (_HANDLE, _HANDLE),
    "client_unregister": (_HANDLE, _HANDLE),
    "server_destroy": (_HANDLE,),
    "client_destroy": (_HANDLE,),
}


class HixlError(RuntimeError):
    """A native operation failed. Its caller must keep any possibly active buffers alive."""


@dataclass(frozen=True)
class DeviceEndpoint:
    ip: str
    physical_device: int

    def __post_init__(self):
        if IPv4Address(self.ip).is_unspecified or not 0 <= self.physical_device <= 0x7FFF_FFFF:
            raise ValueError("invalid HIXL device endpoint")


class HixlDeviceLink:
    """A client or listener that owns registrations, while the caller owns the memory."""

    @staticmethod
    def library(path=None):
        path = path or os.environ.get("PYPTO_HIXL_BRIDGE")
        if not path:
            raise ValueError("PYPTO_HIXL_BRIDGE must point to the HIXL CS bridge shared library")
        lib = ct.CDLL(path)
        for operation, signature in _SIGNATURES.items():
            fn = getattr(lib, f"hixl_pd_{operation}")
            fn.argtypes = signature
            fn.restype = _I32
        return lib

    def __init__(self, local, host, port, *, peer=None, library=None):
        if IPv4Address(host).is_unspecified or not 0 < port <= 65535:
            raise ValueError("invalid HIXL server address")
        self.library_ref = self.library(library)
        self.handle = _HANDLE()
        self.registrations = {}
        self.side = "server" if peer is None else "client"
        args = (local.ip.encode("ascii"), local.physical_device)
        if peer is not None:
            args += (peer.ip.encode("ascii"), peer.physical_device)
        self._call(f"{self.side}_create", *args, host.encode("ascii"), port, ct.byref(self.handle))

    def _call(self, operation, *args):
        result = getattr(self.library_ref, f"hixl_pd_{operation}")(*args)
        if result:
            raise HixlError(f"HIXL CS {operation} failed with status {result}")

    def register(self, tag, address, extent):
        if tag in self.registrations:
            raise ValueError("duplicate HIXL region tag")
        mr = _HANDLE()
        self._call(f"{self.side}_register", self.handle, tag.encode("ascii"), address, extent, ct.byref(mr))
        self.registrations[tag] = mr

    def listen(self):
        self._call("listen", self.handle)

    def connect(self):
        self._call("connect", self.handle)

    def remote_region(self, tag):
        address, extent = _U64(), _U64()
        self._call("remote_region", self.handle, tag.encode("ascii"), ct.byref(address), ct.byref(extent))
        return address.value, extent.value

    def batch_put(self, segments):
        """Return only when the native synchronous write succeeds for the whole batch."""
        if segments:
            source, destination, lengths = zip(*segments)
            array = _U64 * len(segments)
            self._call("write", self.handle, array(*source), array(*destination), array(*lengths), len(segments))

    def close(self):
        for tag, mr in list(self.registrations.items()):
            self._call(f"{self.side}_unregister", self.handle, mr)
            del self.registrations[tag]
        if self.handle:
            self._call(f"{self.side}_destroy", self.handle)
            self.handle = _HANDLE()
