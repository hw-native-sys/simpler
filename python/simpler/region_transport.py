# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Region request protocol shared by TLS and native Host URMA channels."""

from __future__ import annotations

import ctypes
import hmac
import math
import secrets
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from enum import IntEnum
from pathlib import Path

from .comm_provider import _require_int32
from .comm_region import NotifyOp, RegionCounter, RegionPartSpan, SignalTestResult, WaitCmp
from .region_native import negotiate

_CHUNK = 1 << 20
_IO_TIMEOUT = 10
# op, offset, length or signed counter value, comparison/notification operation, wait budget in ns
_REQUEST = struct.Struct("!B Q i B Q")
_REPLY = struct.Struct("!B i I")
_OK, _MATCH, _TIMEOUT, _ERROR = range(4)


class _Op(IntEnum):
    WRITE = 1
    READ = 2
    NOTIFY = 3
    TEST = 4
    WAIT = 5


def _server_context():
    """The Direct MPI channel delivers the pinned certificate and the client secret."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    with tempfile.TemporaryDirectory() as directory:
        key = Path(directory) / "key.pem"
        cert = Path(directory) / "cert.pem"
        subprocess.run(
            [
                "/usr/bin/openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=region",
                "-keyout",
                str(key),
                "-out",
                str(cert),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_IO_TIMEOUT,
            check=True,
        )
        context.load_cert_chain(cert, key)
        return context, cert.read_bytes()


def _receive(sock: socket.socket, size: int) -> bytes:
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("Region peer disconnected")
        view = view[n:]
    return bytes(buf)


def _authenticate(sock: socket.socket, key: bytes, *, server: bool) -> None:
    # The control plane gives each allocation a fresh, single-use key.
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(_IO_TIMEOUT)
    nonce = secrets.token_bytes(32)
    sock.sendall(nonce)
    other = _receive(sock, 32)
    transcript = nonce + other if server else other + nonce
    local = b"L2" if server else b"L3"
    peer = b"L3" if server else b"L2"
    sock.sendall(hmac.digest(key, local + transcript, "sha256"))
    if not hmac.compare_digest(_receive(sock, 32), hmac.digest(key, peer + transcript, "sha256")):
        raise RuntimeError("Region peer authentication failed")


class _RegionService:
    def _reply(self, request, read_data):
        try:
            status, observed, data = self._dispatch(read_data, *_REQUEST.unpack(request))
        except TimeoutError as exc:
            if request[0] != _Op.WAIT:
                raise
            status, observed, data = _TIMEOUT, 0, str(exc).encode()[:1024]
        except (ValueError, TypeError, RuntimeError, OSError, OverflowError, struct.error) as exc:
            status, observed, data = _ERROR, 0, str(exc).encode()[:1024]
        return _REPLY.pack(status, observed, len(data)) + data

    def _dispatch(self, read_data, op, offset, value, kind, timeout_ns):
        op = _Op(op)
        is_payload = op in (_Op.WRITE, _Op.READ)
        if not (self._payload if is_payload else self._counter):
            raise ValueError("Region operation on an unselected channel")
        if is_payload:
            if not 0 < value <= _CHUNK:
                raise ValueError("invalid Region transfer size")
            if op is _Op.READ:
                return _OK, 0, self.owner.read(offset, value)
            self.owner.write(offset, read_data(value))
        elif op is _Op.NOTIFY:
            self.owner.notify(offset, value, NotifyOp(kind))
        elif op is _Op.TEST:
            result = self.owner.test(offset, value, WaitCmp(kind))
            return _MATCH if result.matched else _OK, result.observed, b""
        else:
            observed = self.owner.wait(offset, value, WaitCmp(kind), timeout_ns / 1e9, self._stop.is_set)
            return _OK, observed, b""
        return _OK, 0, b""


class RegionServer(_RegionService):
    """One owner thread allocates and releases storage. This thread only performs I/O."""

    def __init__(self, host: str, owner, mode, route):
        self._context, self.certificate = _server_context()
        self._mode = mode
        self._link = route.urma
        self._failure = None
        self._payload = route.payload == mode
        self._counter = route.counter == mode
        self.owner = owner
        self.key = secrets.token_bytes(32)
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
        self._conn = None
        self._thread = threading.Thread(target=self._serve, name="region-l2", daemon=True)
        try:
            self._listener.bind((host, 0))
            self.port = self._listener.getsockname()[1]
            self._listener.listen(1)
            self._listener.settimeout(0.2)
            self._thread.start()
        except BaseException:
            self._listener.close()
            raise

    def _serve(self) -> None:
        try:
            with self._listener:
                while not self._stop.is_set():
                    try:
                        conn, _ = self._listener.accept()
                        break
                    except socket.timeout:
                        continue
                else:
                    return
            with conn:
                conn.settimeout(_IO_TIMEOUT)
                with self._context.wrap_socket(conn, server_side=True) as secure:
                    self._conn = secure
                    if self._stop.is_set():
                        return
                    self.owner.bind_thread()
                    _authenticate(secure, self.key, server=True)
                    peer = negotiate(secure, _receive, self._mode, self._link, server=True)
                    if peer is None:
                        self._handle_connection(secure)
                    else:
                        self._handle_native(peer)
        except (OSError, EOFError, RuntimeError):
            # The initiator treats a stream failure as terminal. Storage stays live until CLOSE.
            return

    def _handle_native(self, peer):
        try:
            while not self._stop.is_set():
                data = peer.receive(100)
                if not data:
                    continue
                if len(data) < _REQUEST.size:
                    raise RuntimeError("truncated request")
                request = data[: _REQUEST.size]
                op, _, length, _, _ = _REQUEST.unpack(request)
                if len(data) != _REQUEST.size + (length if op == _Op.WRITE else 0):
                    raise RuntimeError("invalid request body")
                reply = self._reply(request, lambda n: data[_REQUEST.size :])
                peer.send(reply, 1000 * _IO_TIMEOUT)
                if reply[0] == _ERROR:
                    return
        finally:
            try:
                peer.close()
            except RuntimeError as exc:
                self._failure = exc

    def _handle_connection(self, conn):
        while not self._stop.is_set():
            conn.settimeout(None)
            request = _receive(conn, _REQUEST.size)
            conn.settimeout(_IO_TIMEOUT)
            reply = self._reply(request, lambda n: _receive(conn, n))
            conn.sendall(reply)
            if reply[0] == _ERROR:
                return

    def stop(self) -> None:
        self._stop.set()
        if self._conn is not None:
            try:
                self._conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._thread.join(_IO_TIMEOUT + 1)
        if self._thread.is_alive():
            raise RuntimeError("Region I/O has not drained")
        if self._failure is not None:
            raise RuntimeError("URMA endpoint release failed") from self._failure


class _RegionClient:
    def _request(self, op, offset, value, kind=0, timeout_ns=0, data=b""):
        request = _REQUEST.pack(op, offset, value, kind, timeout_ns)
        with self._lock:
            try:
                header, body = self._exchange(request + data, _IO_TIMEOUT + timeout_ns / 1e9)
                status, observed, size = _REPLY.unpack(header)
                if size > _CHUNK or size != len(body):
                    raise RuntimeError("invalid Region response size")
                if status == _ERROR:
                    raise RuntimeError(f"remote Region operation failed: {body.decode(errors='replace')}")
                if status == _TIMEOUT and op == _Op.WAIT:
                    raise _CounterTimeout(body.decode(errors="replace"))
                if status != _OK and not (op == _Op.TEST and status == _MATCH):
                    raise RuntimeError("invalid Region response status")
                if size != (value if op == _Op.READ else 0):
                    raise RuntimeError("invalid Region response length")
                return status, observed, body
            except _CounterTimeout:
                raise
            except (OSError, EOFError) as exc:
                self._disconnect()
                raise RuntimeError("Region connection failed, operation outcome unknown") from exc
            except BaseException:
                self._disconnect()
                raise

    def write_bytes(self, span: RegionPartSpan, offset: int, host_ptr: int, nbytes: int) -> None:
        span.validate_range(offset, nbytes, "Region write")
        for start in range(0, nbytes, _CHUNK):
            size = min(_CHUNK, nbytes - start)
            self._request(_Op.WRITE, span.offset + offset + start, size, data=ctypes.string_at(host_ptr + start, size))

    def read_bytes(self, span: RegionPartSpan, offset: int, host_ptr: int, nbytes: int) -> None:
        span.validate_range(offset, nbytes, "Region read")
        for start in range(0, nbytes, _CHUNK):
            size = min(_CHUNK, nbytes - start)
            _, _, data = self._request(_Op.READ, span.offset + offset + start, size)
            ctypes.memmove(host_ptr + start, data, size)

    def counter(self, offset: int) -> RegionCounter:
        if offset < 0 or offset % 4 or offset + 4 > self._counter_bytes:
            raise ValueError("region counter offset must be 4-byte aligned and inside the counter range")
        return RegionCounter(self, offset)

    def notify(self, offset, value, op) -> None:
        self._request(_Op.NOTIFY, offset, _require_int32("value", value), NotifyOp(op))

    def test(self, offset, value, cmp) -> SignalTestResult:
        status, observed, _ = self._request(_Op.TEST, offset, _require_int32("value", value), WaitCmp(cmp))
        return SignalTestResult(status == _MATCH, observed)

    def wait(self, offset, value, cmp, timeout) -> int:
        if timeout is None or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("region counter wait requires a positive timeout")
        ns = min(max(1, int(timeout * 1e9)), 2**63 - 1)
        _, observed, _ = self._request(_Op.WAIT, offset, _require_int32("value", value), WaitCmp(cmp), ns)
        return observed


class RegionStream(_RegionClient):
    def __init__(self, host, port, key, counter_bytes, mode, route, certificate):
        self._counter_bytes = counter_bytes
        self._lock = threading.Lock()
        self._peer = None
        self._closed = False
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_verify_locations(cadata=certificate.decode("ascii"))
        source = (route.tcp_source, 0) if route.tcp_source else None
        with socket.create_connection((host, port), timeout=_IO_TIMEOUT, source_address=source) as conn:
            self._sock = context.wrap_socket(conn, server_hostname="region")
        try:
            _authenticate(self._sock, key, server=False)
            self._peer = negotiate(self._sock, _receive, mode, route.urma, server=False)
            self.transport = "urma" if self._peer is not None else "tcp"
        except BaseException:
            self._disconnect()
            raise

    def close(self) -> None:
        with self._lock:
            self._disconnect()

    def _disconnect(self):
        self._closed = True
        self._sock.close()
        if self._peer is not None:
            self._peer.close()

    def _exchange(self, request, timeout):
        if self._closed:
            raise RuntimeError("Region channel closed, operation outcome unknown")
        if self._peer is not None:
            deadline = time.monotonic() + timeout
            self._peer.send(request, 1000 * _IO_TIMEOUT)
            while (remaining := deadline - time.monotonic()) > 0:
                reply = self._peer.receive(min(10000, math.ceil(remaining * 1000)))
                if reply:
                    return reply[: _REPLY.size], reply[_REPLY.size :]
            raise TimeoutError("URMA response timed out")
        self._sock.settimeout(timeout)
        self._sock.sendall(request)
        header = _receive(self._sock, _REPLY.size)
        size = _REPLY.unpack(header)[2]
        if size > _CHUNK:
            raise RuntimeError("invalid Region response size")
        return header, _receive(self._sock, size)


class _CounterTimeout(TimeoutError):
    """Only an acknowledged device wait timeout leaves a stream usable."""
