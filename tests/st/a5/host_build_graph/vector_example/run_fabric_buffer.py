#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Manual A5 mailbox and Fabric test. Prepare the kernel and data before acquiring devices."""

import argparse
import ctypes as ct
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import asdict
from multiprocessing.connection import Client, Listener
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter_ns, sleep

from simpler import WorkerSpec
from simpler.buffer_export import BufferExport, BufferMapping
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.scene_test import compile_chip_callable_spec

BULK = 8 * 1024**2
SIZE = 2 * BULK + 256
VECTOR = 128 * 128
RANGES = [((94 - i) * 81920 + 96, BULK + i * 81920 + 224, 70080) for i in range(95)]
ACL_MEMCPY_DEFAULT = 4
RUNTIME = "host_build_graph"


def vector_kernel(prepare):
    kernels = Path(__file__).parent / "kernels"
    spec = {
        "orchestration": {
            "source": str(kernels / "orchestration/example_orch.cpp"),
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.IN, D.OUT],
        },
        "incores": [
            {
                "func_id": index,
                "source": str(kernels / f"aiv/kernel_{op}.cpp"),
                "core_type": "aiv",
                "signature": [D.IN, D.OUT] if index == 1 else [D.IN, D.IN, D.OUT],
            }
            for index, op in enumerate(("add", "add_scalar", "mul"))
        ],
    }
    return compile_chip_callable_spec(spec, "a5", RUNTIME, (__file__, "a5", RUNTIME), cache_only=not prepare)


def measure(operation, rounds=10):
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        result = operation()
        samples.append((perf_counter_ns() - start) / 1000)
    return result, median(samples)


def check(status):
    if status:
        raise RuntimeError(f"ACL status {status}")


def allocate(worker, rank, initial, scratch):
    memory = worker.device_memory(worker_id=rank)
    before = worker.committed_device_memory(rank)
    for shared in (False, True):
        samples = []
        for _ in range(5):
            buf, elapsed = measure(lambda: memory.malloc(SIZE, exportable=shared), 1)
            samples.append(elapsed)
            memory.free(buf)
        print(f"rank={rank} exportable={shared} malloc_us={median(samples)}")
        assert worker.committed_device_memory(rank) == before
    buf = memory.malloc(SIZE, exportable=True)
    with scratch.host_view() as view:
        view[:] = initial
    worker.copy_to(buf, scratch)
    exported, elapsed = measure(lambda: worker.export_buffer(buf), 1)
    assert exported.handle_type == "fabric"
    extra = worker.export_buffer(buf)
    assert extra.fabric_handle == exported.fabric_handle and extra.token != exported.token
    worker.release_export(extra)
    try:
        memory.free(buf)
    except RuntimeError as error:
        assert "external" in str(error)
    else:
        raise AssertionError("owner freed an exported buffer")
    assert worker.committed_device_memory(rank) == before + exported.mapping_bytes
    print(f"export_us={elapsed} logical={SIZE} mapped={exported.mapping_bytes} pod={exported.superpod_id}")
    return buf, exported


def verify(worker, scratch, buf, expected):
    worker.copy_from(scratch, buf, nbytes=len(expected))
    with scratch.host_view() as view:
        actual = bytes(view[: len(expected)])
    if actual != expected:
        index = next(i for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b)
        raise AssertionError(f"first mismatch at {index}: {actual[index]} != {expected[index]}")


def compute(worker, entry, buffers):
    def dispatch(orch, _args, config):
        args = TaskArgs()
        for buf, kind in zip(
            buffers, (TensorArgType.INPUT, TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING), strict=True
        ):
            args.add_tensor(buf.tensor((VECTOR,), DataType.FLOAT32), kind)
        orch.submit_next_level(entry, args, config, worker=0)

    worker.run(worker.register(dispatch, kind="orch"), config=CallConfig())


def copy_ranges(acl, source, target, ranges):
    """Use allocation-relative offsets and validate the whole batch before the first write."""
    src_bytes, dst_bytes = source.exported.logical_bytes, target.exported.logical_bytes
    for src, dst, size in ranges:
        if min(src, dst) < 0 or size <= 0 or src + size > src_bytes or dst + size > dst_bytes:
            raise ValueError("copy exceeds logical buffer")
    src_base, dst_base = source.base, target.base
    for src, dst, size in ranges:
        for offset in range(0, size, 512 * 1024):
            count = min(size - offset, 512 * 1024)
            check(
                acl.aclrtMemcpy(
                    ct.c_void_p(dst_base + dst + offset),
                    count,
                    ct.c_void_p(src_base + src + offset),
                    count,
                    ACL_MEMCPY_DEFAULT,
                )
            )


def transfer(src, dst, compute_task, acl):
    context = ct.c_void_p()
    check(acl.aclrtGetCurrentContext(ct.byref(context)))
    for iteration in range(2):
        with ExitStack() as maps:
            source, local_us = measure(lambda: BufferMapping(src), 1)
            maps.callback(source.close)
            target, peer_us = measure(lambda: BufferMapping(dst), 1)
            maps.callback(target.close)
            print(f"local_map_us={local_us} target_map_us={peer_us}")
            try:
                copy_ranges(acl, source, target, [(0, 0, 32), (0, SIZE, 32)])
            except ValueError:
                pass
            else:
                raise AssertionError("copy accepted an overrun")
            for ranges in ([(96, 224, 4096)], [(96, 224, 1024**2)], [(96, 224, BULK - 64)], RANGES):
                _, us = measure(lambda: copy_ranges(acl, source, target, ranges))
                total = sum(n for _, _, n in ranges)
                print(f"segments={len(ranges)} bytes={total} copy_us={us} GBps={total / us / 1000:.3f}")
            if iteration == 0:

                def copy_part(part):
                    check(acl.aclrtSetCurrentContext(context))
                    for _ in range(20):
                        copy_ranges(acl, source, target, part)

                with ThreadPoolExecutor(2) as pool:
                    jobs = [pool.submit(copy_part, RANGES[k::2]) for k in range(2)]
                    compute_task()
                    for job in jobs:
                        job.result()
                copy_ranges(acl, target, source, [(64, 32, 32)])


def run(options, channel):
    devices = options.devices
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform="a5",
        runtime=RUNTIME,
        transport="mailbox",
    )
    entry = worker.register(vector_kernel(False))
    worker.init()
    scratch = worker.create_buffer(SIZE)
    memory = worker.device_memory(worker_id=0)
    vector = [memory.malloc(VECTOR * 4, exportable=True) for _ in range(3)]
    for buf, value in zip(vector, (2.0, 3.0, 0.0), strict=True):
        with scratch.host_view() as view:
            view[: VECTOR * 4] = struct.pack("f", value) * VECTOR
        worker.copy_to(buf, scratch, nbytes=VECTOR * 4)
    compute(worker, entry, vector)
    verify(worker, scratch, vector[2], struct.pack("f", 42.0) * VECTOR)
    baseline = [worker.committed_device_memory(rank) for rank in range(len(devices))]
    allocated = []
    if options.role != "receive":
        source, src = allocate(worker, 0, (options.data / "source").read_bytes(), scratch)
        allocated.append((0, source, src, "source_after"))
    if options.role != "send":
        rank = len(devices) - 1
        target, dst = allocate(worker, rank, (options.data / "target").read_bytes(), scratch)
        allocated.append((rank, target, dst, "target_after"))
    if options.role == "receive":
        # The example owns its control messages. Keep binary fields opaque to the transport.
        channel.send_bytes(json.dumps(asdict(dst), default=bytes.hex).encode())
        if channel.recv_bytes(32) != b"unmapped":
            raise RuntimeError("consumer did not acknowledge retirement")
    else:
        acl = ct.CDLL("libascendcl.so")
        status = acl.aclInit(None)
        if status != 100002:  # ACL_ERROR_REPEAT_INITIALIZE
            check(status)
        acl.aclrtMemcpy.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
        check(acl.aclrtSetDevice(devices[0]))
        try:
            if options.role == "send":
                fields = json.loads(channel.recv_bytes(65536))
                for key in ("descriptor", "fabric_handle"):
                    fields[key] = bytes.fromhex(fields[key])
                dst = BufferExport(**fields)
                if dst.handle_type != "fabric" or dst.logical_bytes != SIZE:
                    raise ValueError("expected a remote Fabric pool of the agreed size")
            with scratch.host_view() as view:
                view[: VECTOR * 4] = bytes(VECTOR * 4)
            worker.copy_to(vector[2], scratch, nbytes=VECTOR * 4)
            transfer(src, dst, lambda: compute(worker, entry, vector), acl)
            if channel:
                channel.send_bytes(b"unmapped")
        finally:
            check(acl.aclrtResetDevice(devices[0]))
    for rank, buf, exported, name in allocated:
        verify(worker, scratch, buf, (options.data / name).read_bytes())
        worker.release_export(exported)
        worker.device_memory(worker_id=rank).free(buf)
    assert [worker.committed_device_memory(rank) for rank in range(len(devices))] == baseline
    verify(worker, scratch, vector[2], struct.pack("f", 42.0) * VECTOR)
    for buf in vector:
        memory.free(buf)
    scratch.close()
    worker.close()
    print("PASS", options.role, devices, "all bytes and guards, committed bytes restored")


def prepare(data):
    vector_kernel(True)
    data.mkdir(parents=True, exist_ok=True)
    source = bytearray((bytes(range(251)) * (SIZE // 251 + 1))[:SIZE])
    target = bytearray([0xA5]) * SIZE
    (data / "source").write_bytes(source)
    (data / "target").write_bytes(target)
    count = BULK - 64
    target[224 : 224 + count] = source[96 : 96 + count]
    for src, dst, size in RANGES:
        target[dst : dst + size] = source[src : src + size]
    source[32:64] = target[64:96]
    (data / "source_after").write_bytes(source)
    (data / "target_after").write_bytes(target)


def connect(address, key):
    """Allow for the two device queues to grant cards at different times."""
    deadline = monotonic() + 90
    while True:
        try:
            return Client(address, authkey=key)
        except ConnectionRefusedError:
            if monotonic() >= deadline:
                raise
            sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["prepare", "local", "send", "receive"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    options = parser.parse_args()
    options.devices = list(map(int, options.device.split(",")))
    if options.role == "prepare":
        prepare(options.data)
    elif options.role == "local":
        run(options, None)
    else:
        address = (options.host, options.port)
        key = options.key_file.read_bytes()
        if options.role == "receive":
            with Listener(address, authkey=key) as listener:
                print("ready for sender", flush=True)
                with closing(listener.accept()) as channel:
                    run(options, channel)
        else:
            with connect(address, key) as channel:
                run(options, channel)


if __name__ == "__main__":
    main()
