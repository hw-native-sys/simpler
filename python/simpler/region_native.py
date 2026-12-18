# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host SEND/RECV providers. Only authenticated setup uses the socket."""

from __future__ import annotations

import ctypes as ct
import logging
from ipaddress import IPv6Address
from pathlib import Path

import _task_interface

_ID_SIZE = 28
_MAX_FRAME = (1 << 20) + 64
_PROBE_MS = 1000
_MAX_CANDIDATES = 8


def _devices(root=Path("/sys/class/ubcore")):
    """Prefer the lowest active nonzero EIDs on Linux UB devices."""
    devices = []
    for path in root.glob("*"):
        try:
            if (path / "port0/state").read_text().strip() != "4":
                continue
            address = IPv6Address((path / "eids/eid0").read_text().strip())
            if int(address):
                devices.append((address, path.name))
        except (OSError, ValueError):
            continue
    return [(name, 0) for _, name in sorted(devices)[:_MAX_CANDIDATES]]


def _checked(message):
    if message:
        raise RuntimeError(message.decode(errors="replace"))


class _NativePeer:
    def __init__(self):
        binding = _task_interface.__file__
        if not binding:
            raise RuntimeError("missing native binding location")
        try:
            lib = ct.CDLL(str(Path(binding).with_name("libsimpler_region_urma.so")))
            self._open = lib.region_urma_open
            self._connect = lib.region_urma_connect
            self._send = lib.region_urma_send
            self._recv = lib.region_urma_recv
            self._close = lib.region_urma_close
        except (OSError, AttributeError) as exc:
            raise RuntimeError(f"cannot load URMA Region driver: {exc}") from exc
        ptr, u32 = ct.c_void_p, ct.c_uint32
        self._open.argtypes = [ct.c_char_p, u32, ct.POINTER(ptr), ptr, u32]
        self._connect.argtypes = [ptr, ptr, u32]
        self._send.argtypes = [ptr, ptr, u32, u32]
        self._recv.argtypes = [ptr, ptr, u32, ct.POINTER(u32), u32]
        self._close.argtypes = [ct.POINTER(ptr)]
        for fn in (self._open, self._connect, self._send, self._recv, self._close):
            fn.restype = ct.c_char_p
        self._handle = ptr()
        self._buf = ct.create_string_buffer(_MAX_FRAME)

    def open(self, device, index):
        identity = ct.create_string_buffer(_ID_SIZE)
        _checked(self._open(device.encode("ascii"), index, ct.byref(self._handle), identity, len(identity)))
        if not self._handle.value:
            raise RuntimeError("missing native endpoint")
        return identity.raw

    def probe(self, remote):
        _checked(self._connect(self._handle, remote, len(remote)))
        self.send(b"region", _PROBE_MS)
        if self.receive(_PROBE_MS) != b"region":
            raise RuntimeError("URMA probe failed")

    def close(self):
        if self._handle.value:
            _checked(self._close(ct.byref(self._handle)))

    def send(self, message, timeout_ms):
        if not self._handle.value or not 0 < len(message) <= _MAX_FRAME:
            raise RuntimeError("closed endpoint or invalid Region frame")
        _checked(self._send(self._handle, message, len(message), timeout_ms))

    def receive(self, timeout_ms):
        n = ct.c_uint32()
        _checked(self._recv(self._handle, self._buf, _MAX_FRAME, ct.byref(n), timeout_ms))
        if n.value > _MAX_FRAME:
            raise RuntimeError("oversized native Region frame")
        return self._buf[: n.value]


def _agree(sock, receive, local):
    sock.sendall(bytes([int(local)]))
    other = receive(sock, 1)
    if other not in (b"\x00", b"\x01"):
        raise RuntimeError("invalid URMA negotiation")
    return local and other == b"\x01"


def _try_device(sock, receive, device):
    peer = None
    ready = False
    try:
        try:
            peer = _NativePeer()
            identity = peer.open(*device)
        except RuntimeError as exc:
            logging.getLogger(__name__).info("URMA unavailable on %s: %s", device, exc)
            identity = None
        if _agree(sock, receive, identity is not None) and peer is not None:
            sock.sendall(identity)
            remote = receive(sock, _ID_SIZE)
            try:
                peer.probe(remote)
                connected = True
            except RuntimeError as exc:
                logging.getLogger(__name__).info("URMA link failed on %s: %s", device, exc)
                connected = False
            ready = _agree(sock, receive, connected)
            if ready:
                return peer
    finally:
        if peer is not None and not ready:
            peer.close()
    return None


def negotiate(sock, receive, mode, link, *, server):
    """Both ranks commit the same route before any Region request is admitted."""
    if mode == "tcp":
        return None
    if link is None:
        devices = _devices()
    elif server:
        devices = [(link.target, link.target_index)]
    else:
        devices = [(link.source, link.source_index)]
    sock.sendall(bytes([len(devices)]))
    attempts = min(receive(sock, 1)[0], len(devices))
    for device in devices[:attempts]:
        peer = _try_device(sock, receive, device)
        if peer is not None:
            return peer
    if mode == "urma":
        raise RuntimeError("forced urma transport unavailable: no verified UB peer")
    if not _agree(sock, receive, True):
        raise RuntimeError("Region peers disagree on TCP fallback")
    return None
