# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Control peer-read gates on L2s with independent filesystems."""

import ctypes
import select
import socket
import struct
from contextlib import ExitStack, suppress
from dataclasses import dataclass

from simpler.task_interface import RunPreparationRefused
from simpler.worker import Worker

# One control connection per (slot, rank). Only the observer decodes the
# endpoint. The kernel gets the gate and FIFO words as local tensors.
_MARKER = struct.Struct("!4sHB")
_FAIL_PREPARE = 0x80
_LAUNCHED = b"L"
_ENTERED = b"E"
_RELEASE = b"R"
_VERIFIED = b"V"
_REFUSED = b"F"
_ERROR = b"!"
_EVENTS = {_LAUNCHED: "launch", _ENTERED: "entry", _VERIFIED: "verification", _REFUSED: "Prepare refusal"}
PEER_COUNT = 16 * 1024


def payload(slot, rank):
    return struct.pack("<f", 1 + 2 * slot + rank) * PEER_COUNT


class PeerGates(ExitStack):
    def __init__(self, host, submissions):
        super().__init__()
        self.pair = " -> ".join(submissions)
        self.listener = self.enter_context(socket.create_server((host, 0)))
        self.listener.settimeout(6)
        self.channels = {}
        self.released = set()

    def marker(self, slot, rank, *, fail_prepare=False):
        host, port = self.listener.getsockname()
        index = 2 * slot + rank
        if fail_prepare:
            index |= _FAIL_PREPARE
        return int.from_bytes(_MARKER.pack(socket.inet_aton(host), port, index), "big")

    def await_launch(self, slot, ranks=(0, 1)):
        pending = {0, 1}
        while pending:
            context = f"{self.pair} slot={slot} pending ranks={sorted(pending)} waiting for gate connection"
            try:
                channel, _ = self.listener.accept()
                self.enter_context(channel)
                channel.settimeout(6)
                index = channel.recv(1)
            except OSError as exc:
                raise RuntimeError(f"{context}: {exc}") from exc
            if not index or index[0] // 2 != slot or index[0] % 2 not in pending:
                raise RuntimeError(f"{context}: invalid gate identity {index!r}")
            rank = index[0] % 2
            pending.remove(rank)
            key = (slot, rank)
            self.channels[key] = channel
            self.callback(self._unblock, key)
        self._expect(slot, _LAUNCHED, ranks)

    def _unblock(self, key):
        if key not in self.released:
            with suppress(OSError):
                self.channels[key].sendall(_RELEASE)

    def _expect(self, slot, event, ranks):
        for rank in ranks:
            channel = self.channels[slot, rank]
            context = f"{self.pair} slot={slot} rank={rank} waiting for {_EVENTS[event]}"
            try:
                actual = channel.recv(1)
                if actual == _ERROR:
                    with channel.makefile("rb") as stream:
                        detail = stream.readline(1024).decode(errors="replace").strip()
                    raise RuntimeError(f"{context}: {detail}")
            except OSError as exc:
                raise RuntimeError(f"{context}: {exc}") from exc
            if actual != event:
                raise RuntimeError(f"{context}: received {actual!r}")

    def await_entry(self, slot, ranks=(0, 1)):
        self._expect(slot, _ENTERED, ranks)

    def await_verification(self, slot, ranks=(0, 1)):
        self._expect(slot, _VERIFIED, ranks)

    def await_refusal(self, slot, rank):
        self._expect(slot, _REFUSED, (rank,))

    def release(self, slot, ranks=(0, 1)):
        for rank in ranks:
            try:
                self.channels[slot, rank].sendall(_RELEASE)
            except OSError as exc:
                raise RuntimeError(f"{self.pair} slot={slot} rank={rank} sending release: {exc}") from exc
            self.released.add((slot, rank))


def _read_word(chip, address):
    word = ctypes.c_int64()
    chip.copy_from(ctypes.addressof(word), address, 8)
    return word.value


def _report_error(channel, exc):
    with suppress(OSError):
        channel.sendall(_ERROR + str(exc).encode()[:1000] + b"\n")


@dataclass
class _Observation:
    slot: int
    rank: int
    channel: socket.socket
    gate: int
    order: int
    output: int | None
    stage: bytes = b""

    def unblock(self, chip):
        release = ctypes.c_int64(1)
        chip.copy_to(self.gate + 128, ctypes.addressof(release), 8)

    def poll(self, chip, *, draining):
        if not self.stage:
            self.channel.sendall(_LAUNCHED)
            self.stage = _LAUNCHED
        state = _read_word(chip, self.gate)
        if state == 0:
            return
        if state != 1:
            raise ValueError(f"unexpected gate state {state}")
        if self.stage != _ENTERED:
            self.channel.sendall(_ENTERED)
            self.stage = _ENTERED
        # Peer cancellation can replace polling with a final blocking wait.
        # Finish the bounded release handshake before entering that wait.
        if draining or select.select([self.channel], [], [], 0)[0]:
            release = self.channel.recv(1)
            if release != _RELEASE:
                raise ValueError(f"invalid release {release!r}")
            self.unblock(chip)
            self.stage = _RELEASE

    def verify(self, chip):
        # The successor samples the predecessor's completion before its
        # first read. Its sample survives delayed polling by the observer.
        word = _read_word(chip, self.order + 128 * self.slot)
        if word != 1:
            raise ValueError(f"invalid device FIFO word {word}")
        if self.output is not None:
            expected = payload(self.slot, 1 - self.rank)
            actual = ctypes.create_string_buffer(len(expected))
            chip.copy_from(ctypes.addressof(actual), self.output, len(expected))
            if actual.raw != expected:
                raise ValueError("peer output mismatch")
        self.channel.sendall(_VERIFIED)


def _bind(worker, args, slot, rank, channel):
    (state,) = worker._global_node_domains.values()
    context = state.contexts[0]
    if rank != context.domain_rank or args.scalar(0) != context.device_ctx:
        raise ValueError(f"slot={slot} rank={rank} mismatched domain binding")

    def address(index, name):
        identity = args.tensor(index).buffer.identity
        if identity != context.buffers[name].identity:
            raise ValueError(f"slot={slot} rank={rank} mismatched {name} binding")
        return worker._child_alloc.get(identity).base

    with worker._child_prov_lock:
        gate = address(2, f"gate{slot}")
        order = address(3, "order")
        output = address(1, f"result{slot}") if f"result{slot}" in context.buffers else None
    return _Observation(slot, rank, channel, gate, order, output)


def install():
    submit = Worker._submit_cancellable_l2
    wait = Worker._wait_run_handle
    pending = {}
    refused = set()

    def bind_gate(worker, target, args, config, **kwargs):
        marker = args.scalar(1)
        if not marker:
            return submit(worker, target, args, config, **kwargs)
        host, port, index = _MARKER.unpack(marker.to_bytes(_MARKER.size, "big"))
        fail_prepare = bool(index & _FAIL_PREPARE)
        index &= ~_FAIL_PREPARE
        slot, rank = divmod(index, 2)
        local = args._with_scalar_values([args.scalar(0), 3 if fail_prepare else slot + 1])
        if marker in refused:
            # A staged refusal can be retried at ordered activation. Keep the
            # missing hash without waiting for a second controller release.
            return submit(worker, target, local, config, **kwargs)
        channel = socket.create_connection((socket.inet_ntoa(host), port), timeout=6)
        try:
            channel.sendall(bytes([index]))
            probe = _bind(worker, args, slot, rank, channel)
            if fail_prepare and channel.recv(1) != _RELEASE:
                raise ValueError("missing Prepare release")
            run, cancel = submit(worker, target, local, config, **kwargs)
        except BaseException as exc:
            with channel:
                if fail_prepare and isinstance(exc, RunPreparationRefused):
                    refused.add(marker)
                    channel.sendall(_REFUSED)
                else:
                    _report_error(channel, exc)
            raise
        pending[run._completion] = probe
        return run, cancel

    def abort(chip, failed, exc):
        # A probe can fail while another run owns the wait. Report the
        # original slot on both channels so either waiter can drain safely.
        detail = f"slot={failed.slot} rank={failed.rank} {exc}"
        for probe in pending.values():
            _report_error(probe.channel, detail)
            if probe.stage != _RELEASE:
                with suppress(Exception):
                    probe.unblock(chip)
            probe.stage = _ERROR

    def observe(worker, task, timeout):
        chip = worker._chip_worker
        for native, probe in tuple(pending.items()):
            if probe.stage in (_RELEASE, _ERROR):
                continue
            try:
                if native.launched:
                    probe.poll(chip, draining=timeout is None and native is task)
            except Exception as exc:
                abort(chip, probe, exc)
                break
        try:
            done = wait(worker, task, timeout)
        except RunPreparationRefused:
            # The lane can publish a failed native preparation on its handle.
            if task in pending:
                with pending.pop(task).channel as channel:
                    channel.sendall(_REFUSED)
            raise
        if done and task in pending:
            probe = pending[task]
            try:
                if probe.stage != _ERROR:
                    probe.verify(chip)
            except Exception as exc:
                abort(chip, probe, exc)
            finally:
                pending.pop(task)
                with suppress(OSError):
                    probe.channel.close()
        return done

    Worker._submit_cancellable_l2 = bind_gate
    Worker._wait_run_handle = observe
