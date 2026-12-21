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

from simpler.worker import Worker

# One control connection per (slot, rank). Only the test scalar carries
# the listener address. The kernel receives the L2-local gate pointer.
_MARKER = struct.Struct("!4sHB")
_LAUNCHED = b"L"
_ENTERED = b"E"
_RELEASE = b"R"
_VERIFIED = b"V"
PEER_COUNT = 16 * 1024


def payload(slot, rank):
    return struct.pack("<f", 1 + 2 * slot + rank) * PEER_COUNT


class PeerGates(ExitStack):
    def __init__(self, host):
        super().__init__()
        self.listener = self.enter_context(socket.create_server((host, 0)))
        self.listener.settimeout(6)
        self.channels = {}
        self.released = set()

    def marker(self, slot, rank):
        host, port = self.listener.getsockname()
        return int.from_bytes(_MARKER.pack(socket.inet_aton(host), port, 2 * slot + rank), "big")

    def await_launch(self, slot):
        for _ in range(2):
            channel, _ = self.listener.accept()
            self.enter_context(channel)
            channel.settimeout(6)
            rank = channel.recv(1)
            assert rank in (b"\x00", b"\x01"), rank
            key = (slot, rank[0])
            assert key not in self.channels, key
            self.channels[key] = channel
            self.callback(self._unblock, key)
        self._expect(slot, _LAUNCHED)

    def _unblock(self, key):
        if key not in self.released:
            with suppress(OSError):
                self.channels[key].sendall(_RELEASE)

    def _expect(self, slot, event):
        for rank in (0, 1):
            actual = self.channels[slot, rank].recv(1)
            assert actual == event, (slot, rank, event, actual)

    def await_entry(self, slot):
        self._expect(slot, _ENTERED)

    def await_verification(self, slot):
        self._expect(slot, _VERIFIED)

    def release(self, slot):
        for rank in (0, 1):
            self.channels[slot, rank].sendall(_RELEASE)
            self.released.add((slot, rank))


def install():
    submit = Worker._submit_cancellable_l2
    wait = Worker._wait_run_handle
    gates = {}
    results = {}

    def bind_gate(worker, target, args, config, **kwargs):
        marker = args.scalar(1)
        if not marker:
            return submit(worker, target, args, config, **kwargs)
        host, port, index = _MARKER.unpack(marker.to_bytes(_MARKER.size, "big"))
        slot, rank = divmod(index, 2)
        # A scalar sent in logical worker order must reach the matching domain
        # member even when the second group reverses its worker list.
        (state,) = worker._global_node_domains.values()
        context = state.contexts[0]
        assert rank == context.domain_rank
        assert args.scalar(0) == context.device_ctx
        assert args.tensor(2).buffer.identity == context.buffers[f"gate{slot}"].identity
        with worker._child_prov_lock:
            address = worker._child_alloc.get(args.tensor(2).buffer.identity).base
            output = None
            if f"result{slot}" in context.buffers:
                assert args.tensor(1).buffer.identity == context.buffers[f"result{slot}"].identity
                output = worker._child_alloc.get(args.tensor(1).buffer.identity).base
        local = args._with_scalar_values([args.scalar(0), address])
        channel = socket.create_connection((socket.inet_ntoa(host), port), timeout=6)
        try:
            channel.sendall(bytes([rank]))
            run, cancel = submit(worker, target, local, config, **kwargs)
        except BaseException:
            channel.close()
            raise
        gates[slot] = (run._run_id, address, channel)
        results[run._run_id] = (slot, rank, output, channel)
        return run, cancel

    launched = set()
    entered = set()

    def observe(worker, run_id, timeout):
        for slot, (identity, address, channel) in tuple(gates.items()):
            native = worker._chip_run_for(identity)
            if native is None or not native.launched:
                continue
            # Only these control words may be polled during device execution.
            state = ctypes.c_int64()
            worker._chip_worker.copy_from(ctypes.addressof(state), address, 8)
            assert state.value in (0, 1), (slot, "expired gate", state.value)
            if state.value == 1:
                assert slot == 0 or 0 not in gates, "successor entered before predecessor release"
            try:
                if slot not in launched:
                    channel.sendall(_LAUNCHED)
                    launched.add(slot)
                if not state.value:
                    continue
                if slot not in entered:
                    channel.sendall(_ENTERED)
                    entered.add(slot)
                if not select.select([channel], [], [], 0)[0]:
                    continue
                assert channel.recv(1) in (_RELEASE, b"")
            except OSError:
                # An aborted controller may close the listener before accept.
                # Unblock the device even if its notification could not be sent.
                if not state.value:
                    continue
            worker._chip_worker.copy_to(address + 128, ctypes.addressof(state), 8)
            del gates[slot]
        done = wait(worker, run_id, timeout)
        if done and run_id in results:
            slot, rank, output, channel = results.pop(run_id)
            with channel:
                if output is not None:
                    expected = payload(slot, 1 - rank)
                    actual = ctypes.create_string_buffer(len(expected))
                    worker._chip_worker.copy_from(ctypes.addressof(actual), output, len(expected))
                    assert actual.raw == expected, (slot, rank)
                    # Teardown can release a gate after the controller has already failed.
                    # A successful controller still requires a positive acknowledgement.
                    with suppress(ConnectionError):
                        channel.sendall(_VERIFIED)
        return done

    Worker._submit_cancellable_l2 = bind_gate
    Worker._wait_run_handle = observe
