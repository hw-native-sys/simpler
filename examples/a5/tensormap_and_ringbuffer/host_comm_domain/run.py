#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Retained A5 Host-source communication windows with peer URMA reads."""

import argparse
import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # The scene precompiler imports simpler_setup from this checkout and caches kernels under its build directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np
from simpler import WorkerSpec
from simpler.task_interface import AddressSpace, CommBufferSpec, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.hardware import unsupported_reason, verify_l2_transport

if __package__:
    from .host_comm_callable import RUNTIME, build_callable
else:
    from host_comm_callable import RUNTIME, build_callable

ROWS = 64
WIDTH = 128
INDICES = (0, 63, 7, 7, 1, 62, 31, 32)
TABLE_BYTES = ROWS * WIDTH * 4
OUTPUT_BYTES = len(INDICES) * WIDTH * 4
PREFIX_BYTES = 256


def _table(rank, generation, *, device=False):
    values = np.arange(ROWS * WIDTH, dtype=np.float32).reshape(ROWS, WIDTH)
    offset = rank * 10000 + generation * 100000 + (500000 if device else 0)
    return values + np.float32(offset)


def _specs(*, outputs=False, depth=1):
    specs = [
        CommBufferSpec("reserved", "uint8", PREFIX_BYTES, PREFIX_BYTES),
        CommBufferSpec("table", "float32", ROWS * WIDTH, TABLE_BYTES),
    ]
    names = ("host_peer", "host_result", "device_peer", "device_result") if outputs else ()
    specs.extend(CommBufferSpec(name, "float32", depth * len(INDICES) * WIDTH, depth * OUTPUT_BYTES) for name in names)
    return specs


def _allocate(orch, source, *, initializer=None, depth=1, window_buffers=None):
    host = source == "host"
    buffers = _specs(outputs=not host, depth=depth)
    return orch.get_or_allocate_domain(
        name=f"engram_{source}",
        members=[0, 1],
        window_size=sum(spec.nbytes for spec in buffers),
        buffers=buffers,
        memory_source=AddressSpace.HOST if host else AddressSpace.DEVICE,
        workspace_engines=("urma",),
        retain_after_run=True,
        initializer=initializer,
        window_buffers=window_buffers,
    )


def _write_host(domain, generation):
    offset, nbytes = domain.buffer_range("table")
    for rank in range(2):
        with domain.member(rank).buffers["table"].shm.buf[offset : offset + nbytes] as memory:
            memory[:] = _table(rank, generation).tobytes()


def _read_device(worker, buffer, scratch, *, slot=0):
    worker.copy_from(scratch, buffer, src_offset=slot * OUTPUT_BYTES)
    with scratch.shm.buf[:] as memory:
        return np.frombuffer(memory, dtype=np.float32).reshape(len(INDICES), WIDTH).copy()


def run(devices=(0, 1), *, staged=False, aiv_blocks=1, compiled=None):
    run_gathers(
        devices,
        staged=staged,
        aiv_blocks=aiv_blocks,
        compiled=compiled if compiled is not None else build_callable(),
        runtime=RUNTIME,
    )


def _check_live_host_view(host, table_buffer, generation):
    offset, size = host.buffer_range("table")
    with table_buffer.shm.buf[offset : offset + size] as exported:
        try:
            host.release()
        except BufferError:
            pass
        else:
            raise AssertionError("Host domain released while a CPU reader still holds the table")
        assert not host.released and not host.freed
        assert bytes(exported) == _table(0, generation).tobytes()


def _gather_worker(devices, runtime, transport):
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("this example requires two distinct A5 devices")
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="a5",
        runtime=runtime,
        transport=transport,
    )


def _create_windows(worker):
    windows = {rank: worker.create_buffer(PREFIX_BYTES + TABLE_BYTES) for rank in range(2)}
    for rank, source in windows.items():
        with source.host_view() as view:
            view[PREFIX_BYTES:] = _table(rank, 1).tobytes()
    return windows


def run_gathers(devices, *, staged, aiv_blocks, compiled, runtime, transport="mailbox", borrow=False):  # noqa: PLR0915 -- retained-domain lifecycle
    if aiv_blocks not in (1, 4):
        raise ValueError("aiv_blocks must be 1 or 4")
    depth = 2 if staged else 1
    worker = _gather_worker(devices, runtime, transport)
    entry = worker.register(compiled)
    domains = {}
    initialized = []
    try:
        worker.init()
        verify_l2_transport(worker, transport, len(devices))
        scratch = worker.create_buffer(OUTPUT_BYTES)
        windows = _create_windows(worker) if borrow else None

        def initialize_host(domain):
            _write_host(domain, 1)
            initialized.append(domain.domain_id)

        def submit(orch, _args, config, *, sources=("host", "device"), slot=0):
            for source in sources:
                domain = _allocate(
                    orch,
                    source,
                    depth=depth,
                    initializer=initialize_host if source == "host" and not borrow else None,
                    window_buffers=windows if source == "host" else None,
                )
                previous = domains.get(source)
                if previous is None:
                    if source == "device":
                        for rank in range(2):
                            orch.copy_to_domain(domain, rank, _table(rank, 1, device=True).tobytes(), buffer="table")
                    domains[source] = domain
                else:
                    assert domain is previous
            target = domains["device"]
            if slot == 0:
                start, _ = target.buffer_range("host_peer")
                last, size = target.buffer_range("device_result")
                zeros = bytes(last + size - start)
                for rank in range(2):
                    orch.copy_to_domain(target, rank, zeros, offset=start)
            for source in sources:
                domain = domains[source]
                for rank in range(2):
                    args = TaskArgs()
                    args.add_tensor(domain.member(rank).buffers["table"].tensor((ROWS, WIDTH), DataType.FLOAT32))
                    for name in ("peer", "result"):
                        output = target.member(rank).buffers[f"{source}_{name}"]
                        args.add_tensor(
                            output.tensor((len(INDICES), WIDTH), DataType.FLOAT32, byte_offset=slot * OUTPUT_BYTES),
                            TensorArgType.OUTPUT_EXISTING,
                        )
                    args.add_domain_context(domain, rank)
                    args.add_scalar(aiv_blocks)
                    orch.submit_next_level(entry, args, config, worker=rank)

        def verify(generation, *, sources=("host", "device"), slot=0):
            for source in sources:
                is_device = source == "device"
                source_generation = 1 if is_device else generation
                for rank in range(2):
                    peer = _table(1 - rank, source_generation, device=is_device)[list(INDICES)]
                    for name, expected in (("peer", peer), ("result", peer + 1.0)):
                        actual = _read_device(
                            worker, device.member(rank).buffers[f"{source}_{name}"], scratch, slot=slot
                        )
                        np.testing.assert_array_equal(actual, expected)
            print(f"PASS generation={generation} sources={sources} staged={staged} aiv_blocks={aiv_blocks}", flush=True)

        original_host_id = None
        original_host_bases = None
        submit_entry = worker.register(submit, kind="orch")
        second_entry = worker.register(partial(submit, slot=1), kind="orch")
        for generation in (1, 1, 2):
            if generation == 2:
                _write_host(domains["host"], generation)
            pending = worker.submit(submit_entry)
            following = worker.submit(second_entry) if staged else None
            pending.wait()
            if following is not None:
                following.wait()
            host, device = domains["host"], domains["device"]
            if original_host_id is None:
                original_host_id = host.domain_id
                original_host_bases = tuple(host.local_context(rank).local_window_base for rank in range(2))
            assert host.buffer_range("table") == (PREFIX_BYTES, TABLE_BYTES)
            assert initialized == ([] if borrow else [original_host_id])
            for slot in range(depth):
                verify(generation, slot=slot)
            assert host.domain_id == original_host_id and not host.freed
            assert tuple(host.local_context(rank).local_window_base for rank in range(2)) == original_host_bases

        saved_buffer = host.member(0).buffers["table"]
        _check_live_host_view(host, saved_buffer, 2)

        def last_host_read(orch, args, config):
            submit(orch, args, config)
            host.release()
            assert host.released and not host.freed

        last_read_entry = worker.register(last_host_read, kind="orch")
        worker.run(last_read_entry)
        verify(2)
        assert host.released and host.freed
        assert saved_buffer.shm.buf is None
        if windows:
            for rank, source in windows.items():
                with source.host_view() as view:
                    assert view[PREFIX_BYTES:] == _table(rank, 2).tobytes()
                worker.release_buffer(source)
            print(f"PASS borrowed Host buffers preserved on {transport}", flush=True)

        def device_only(orch, args, config):
            submit(orch, args, config, sources=("device",))

        # This slot is invalidated even if the Device-only callback does not run.
        assert scratch.shm is not None and scratch.shm.buf is not None
        with scratch.shm.buf[:] as memory:
            memory[:] = bytes(OUTPUT_BYTES)
        worker.copy_to(device.member(0).buffers["device_result"], scratch)
        device_entry = worker.register(device_only, kind="orch")
        worker.run(device_entry)
        verify(2, sources=("device",))
        assert not device.released
        device.release()
        assert device.freed and worker.live_domains == {}
        print("PASS Host-domain retention, CPU updates, peer URMA and Device-domain coexistence", flush=True)
    finally:
        original = sys.exc_info()[1]
        try:
            worker.close()
        except BaseException as cleanup:
            if original is not None:
                raise original from cleanup
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0,1", help="Comma-separated devices reserved by task-submit")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--aiv-blocks", type=int, choices=(1, 4), default=1)
    parser.add_argument("--prepare", action="store_true", help="Compile kernels without initializing devices")
    options = parser.parse_args()
    if options.prepare:
        build_callable()
    else:
        devices = tuple(int(item) for item in options.devices.split(","))
        if len(devices) != 2:
            parser.error("--devices requires two devices")
        reason = unsupported_reason("host_urma_read", "a5", devices)
        if reason:
            print(f"SKIP: {reason}")
            sys.exit(77)
        run(
            devices,
            staged=options.staged,
            aiv_blocks=options.aiv_blocks,
        )
