#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run real 2-node A5 Global CommDomain (a5-hccl-v1) URMA and CCU verification."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import struct
import time
from pathlib import Path

from simpler.callable_identity import CallableHandle
from simpler.global_comm_domain import GLOBAL_DOMAIN_PROFILE_A5_HCCL
from simpler.remote_l3_protocol import HOST_TCP_TRANSPORT_PROFILE
from simpler.task_interface import (
    ArgDirection,
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CoreCallable,
    DataType,
    GlobalCommDomainHandle,
    TaskArgs,
    Tensor,
    TensorArgType,
)
from simpler.worker import RemoteCallable, RemoteWorkerSpec, Worker

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

REMOTE_URMA_TARGET = "examples.workers.l4.a5_global_comm_demo.main:remote_urma_orch"
REMOTE_CCU_TARGET = "examples.workers.l4.a5_global_comm_demo.main:remote_ccu_orch"

URMA_COUNT = 128 * 128
URMA_FLOAT_NBYTES = 4
URMA_RESERVED_NBYTES = 64 * URMA_FLOAT_NBYTES
URMA_DATA_NBYTES = URMA_COUNT * URMA_FLOAT_NBYTES
URMA_WINDOW_SIZE = 4 * 1024 * 1024

CCU_DATA_NBYTES = 32768
CCU_AUDIT_NBYTES = 64
CCU_WINDOW_SIZE = 4 * 1024 * 1024

_LOCAL_CHIP_HANDLE: CallableHandle | None = None
_LOCAL_KEEPALIVE: list[TaskArgs] = []
_REMOTE_KEEPALIVE: list[TaskArgs] = []


def _digest_from_scalars(args: TaskArgs, start: int) -> bytes:
    return b"".join(int(args.scalar(start + index)).to_bytes(8, "little") for index in range(4))


def _add_digest_scalars(task_args: TaskArgs, digest: bytes) -> None:
    if len(digest) != 32:
        raise ValueError("inner chip callable digest must be 32 bytes")
    for offset in range(0, 32, 8):
        task_args.add_scalar(int.from_bytes(digest[offset : offset + 8], "little"))


def _submit_urma_node(orch, chip_handle: CallableHandle, args: TaskArgs, cfg: CallConfig) -> list[TaskArgs]:
    domain_id = int(args.scalar(0))
    local_chip_count = int(args.scalar(1))
    view = orch.get_global_domain(domain_id)
    keepalive: list[TaskArgs] = []
    for local_worker_id in range(local_chip_count):
        context = view[local_worker_id]
        if context.buffers["input_window"].base - context.local_window_base != URMA_RESERVED_NBYTES:
            raise RuntimeError("URMA input_window offset mismatch")
        chip_args = TaskArgs()
        chip_args.add_tensor(
            Tensor(context.buffers["input_window"], shapes=(URMA_COUNT,), dtype=DataType.FLOAT32),
            TensorArgType.INPUT,
        )
        chip_args.add_tensor(
            Tensor(context.buffers["out_window"], shapes=(URMA_COUNT,), dtype=DataType.FLOAT32),
            TensorArgType.OUTPUT_EXISTING,
        )
        chip_args.add_tensor(
            Tensor(context.buffers["result_window"], shapes=(URMA_COUNT,), dtype=DataType.FLOAT32),
            TensorArgType.OUTPUT_EXISTING,
        )
        chip_args.add_scalar(context.device_ctx)
        orch.submit_next_level(chip_handle, chip_args, cfg, worker=local_worker_id)
        keepalive.append(chip_args)
    return keepalive


def local_urma_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    if _LOCAL_CHIP_HANDLE is None:
        raise RuntimeError("local L3 chip handle was not installed before fork")
    _LOCAL_KEEPALIVE[:] = _submit_urma_node(orch, _LOCAL_CHIP_HANDLE, args, cfg)


def remote_urma_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    chip_handle = get_inner_handle(_digest_from_scalars(args, 2).hex())
    _REMOTE_KEEPALIVE[:] = _submit_urma_node(orch, chip_handle, args, cfg)


def _submit_ccu_node(orch, chip_handle: CallableHandle, args: TaskArgs, cfg: CallConfig) -> list[TaskArgs]:
    domain_id = int(args.scalar(0))
    local_chip_count = int(args.scalar(1))
    generation_word = int(args.scalar(2))
    view = orch.get_global_domain(domain_id)
    # Issue all direct-control CCU registrations before submitting any task in this run.
    bindings = {
        local_worker_id: tuple(
            view.get_or_register_ccu(chip_handle, ccu_id=ccu_id, worker=local_worker_id) for ccu_id in range(2)
        )
        for local_worker_id in range(local_chip_count)
    }
    keepalive: list[TaskArgs] = []
    for local_worker_id in range(local_chip_count):
        context = view[local_worker_id]
        chip_args = TaskArgs()
        chip_args.add_tensor(
            Tensor(context.buffers["audit0"], shapes=(8,), dtype=DataType.UINT64),
            TensorArgType.OUTPUT_EXISTING,
        )
        chip_args.add_tensor(
            Tensor(context.buffers["audit1"], shapes=(8,), dtype=DataType.UINT64),
            TensorArgType.OUTPUT_EXISTING,
        )
        chip_args.add_tensor(
            Tensor(context.buffers["verify_out"], shapes=(4096,), dtype=DataType.UINT64),
            TensorArgType.OUTPUT_EXISTING,
        )
        chip_args.add_scalar(context.device_ctx)
        chip_args.add_scalar(generation_word)
        orch.submit_next_level(
            chip_handle,
            chip_args,
            cfg,
            worker=local_worker_id,
            ccu_bindings=bindings[local_worker_id],
        )
        keepalive.append(chip_args)
    return keepalive


def local_ccu_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    if _LOCAL_CHIP_HANDLE is None:
        raise RuntimeError("local L3 chip handle was not installed before fork")
    _LOCAL_KEEPALIVE[:] = _submit_ccu_node(orch, _LOCAL_CHIP_HANDLE, args, cfg)


def remote_ccu_orch(orch, args: TaskArgs, cfg: CallConfig) -> None:
    from simpler.remote_l3_session import get_inner_handle  # noqa: PLC0415

    chip_handle = get_inner_handle(_digest_from_scalars(args, 3).hex())
    _REMOTE_KEEPALIVE[:] = _submit_ccu_node(orch, chip_handle, args, cfg)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _build_urma_callable(runtime: str) -> ChipCallable:
    kernels = Path(__file__).resolve().parent / "kernels"
    compiler = KernelCompiler(platform="a5")
    include_dirs = list(compiler.get_orchestration_include_dirs(runtime))
    include_dirs.append(str(compiler.project_root / "src" / "common"))
    producer_bin = extract_text_section(
        compiler.compile_incore(
            source_path=str(kernels / "aiv" / "kernel_global_urma_tget.cpp"),
            core_type="aiv",
            pto_isa_root=ensure_pto_isa_root(),
            extra_include_dirs=include_dirs,
        )
    )
    consumer_bin = extract_text_section(
        compiler.compile_incore(
            source_path=str(kernels / "aiv" / "kernel_consumer.cpp"),
            core_type="aiv",
            pto_isa_root=ensure_pto_isa_root(),
            extra_include_dirs=include_dirs,
        )
    )
    orch_bin = compiler.compile_orchestration(
        runtime_name=runtime,
        source_path=str(kernels / "orchestration" / "global_urma_orch.cpp"),
    )
    D = ArgDirection
    return ChipCallable.build(
        signature=[D.IN, D.OUT, D.OUT, D.IN],
        func_name="global_urma_orchestration",
        config_name="global_urma_orchestration_config",
        binary=orch_bin,
        children=[
            (0, CoreCallable.build(signature=[D.IN, D.OUT, D.IN], binary=producer_bin)),
            (1, CoreCallable.build(signature=[D.IN, D.OUT], binary=consumer_bin)),
        ],
    )


def _build_ccu_callable(runtime: str, build_dir: Path) -> ChipCallable:
    source_root = _repo_root() / "tests" / "st" / "a5" / "tensormap_and_ringbuffer" / "ccu_window_transfer"
    native_root = _repo_root() / "tests" / "st" / "a5" / "tensormap_and_ringbuffer" / "ccu_native_domain"
    build_dir.mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler(platform="a5")
    isa_root = Path(ensure_pto_isa_root())
    variant_source = build_dir / "variant.cpp"
    variant_source.write_text("#include <cstdint>\nextern const uint32_t ccu_test_variant = 0;\n", encoding="ascii")
    module = compiler.compile_ccu(
        str(source_root / "kernels/ccu/native_module.cpp"),
        extra_sources=[str(variant_source)],
        build_dir=str(build_dir),
    )
    orch_source = source_root / "kernels/orchestration/ccu_orch.cpp"
    if not orch_source.exists():
        orch_source = native_root / "kernels/orchestration/ccu_orch.cpp"
    orchestration = compiler.compile_orchestration(runtime, str(orch_source))
    D = ArgDirection
    signatures = [[D.OUT, D.IN, D.IN, D.IN], [D.IN, D.OUT, D.IN, D.IN, D.IN], [D.IN, D.IN, D.OUT, D.IN, D.IN]]
    children = []
    for index, name in enumerate(("trigger_b", "trigger_a", "verify")):
        binary = compiler.compile_incore(
            str(source_root / f"kernels/aiv/{name}.cpp"),
            core_type="aiv",
            pto_isa_root=str(isa_root),
            extra_include_dirs=compiler.get_orchestration_include_dirs(runtime),
        )
        children.append((index, CoreCallable.build(signature=signatures[index], binary=extract_text_section(binary))))
    return ChipCallable.build(
        signature=[D.OUT, D.OUT, D.OUT, D.IN, D.IN],
        func_name="ccu_orchestration",
        config_name="ccu_orchestration_config",
        binary=orchestration,
        children=children,
        ccu_modules=[module],
    )


def _serialize_callable(obj: ChipCallable) -> bytes:
    return ctypes.string_at(int(obj.buffer_ptr()), int(obj.buffer_size()))


def _load_or_build_callable(mode: str, runtime: str, cache_dir: Path) -> ChipCallable:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{mode}_{runtime}.callable"
    if cache_file.is_file():
        return ChipCallable.from_bytes(cache_file.read_bytes())
    if mode == "urma":
        obj = _build_urma_callable(runtime)
    elif mode == "ccu":
        obj = _build_ccu_callable(runtime, cache_dir / f"ccu_build_{runtime}")
    else:
        raise ValueError(f"unsupported mode {mode!r}")
    cache_file.write_bytes(_serialize_callable(obj))
    return obj


def _parse_devices(value: str) -> tuple[int, ...]:
    devices = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not devices or any(d < 0 for d in devices):
        raise ValueError(f"invalid device list {value!r}")
    return devices


def _urma_input(rank: int, round_idx: int) -> tuple[float, ...]:
    raw = struct.pack(
        f"<{URMA_COUNT}f",
        *(float((rank + 1) * 1000 + round_idx * 10 + (i % 251)) / 10.0 for i in range(URMA_COUNT)),
    )
    return struct.unpack(f"<{URMA_COUNT}f", raw)


def run_demo(
    *,
    mode: str,
    remote: str,
    local_devices: tuple[int, ...],
    remote_devices: tuple[int, ...],
    runtime: str,
    rounds: int,
    reallocate: bool,
    session_timeout: float,
    session_listen_host: str,
    cache_dir: Path,
) -> int:
    global _LOCAL_CHIP_HANDLE  # noqa: PLW0603

    n_local = len(local_devices)
    n_remote = len(remote_devices)
    nranks = n_local + n_remote
    chip_callable = _load_or_build_callable(mode, runtime, cache_dir)

    local_l3: Worker | None = None
    local_l3_attached = False
    worker: Worker | None = None
    live_domain: GlobalCommDomainHandle | None = None
    parent_keepalive: list[TaskArgs] = []
    try:
        local_l3 = Worker(
            level=3,
            device_ids=list(local_devices),
            num_sub_workers=0,
            platform="a5",
            runtime=runtime,
            comm_profile=GLOBAL_DOMAIN_PROFILE_A5_HCCL,
            global_device_ranks=tuple(range(n_local)),
        )
        _LOCAL_CHIP_HANDLE = local_l3.register(chip_callable)

        worker = Worker(level=4, num_sub_workers=0, remote_session_timeout_s=session_timeout)
        local_node = worker.add_worker(local_l3)
        local_l3_attached = True
        remote_node = worker.add_remote_worker(
            RemoteWorkerSpec(
                endpoint=remote,
                platform="a5",
                runtime=runtime,
                device_ids=remote_devices,
                transport=HOST_TCP_TRANSPORT_PROFILE,
                comm_profile=GLOBAL_DOMAIN_PROFILE_A5_HCCL,
                global_device_ranks=tuple(range(n_local, nranks)),
                session_listen_host=session_listen_host,
                allow_wildcard_session_bind=True,
            )
        )
        chip_handle = worker.register(chip_callable)
        if mode == "urma":
            local_handle = worker.register(local_urma_orch)
            remote_handle = worker.register(RemoteCallable(REMOTE_URMA_TARGET), workers=[remote_node])
        else:
            local_handle = worker.register(local_ccu_orch)
            remote_handle = worker.register(RemoteCallable(REMOTE_CCU_TARGET), workers=[remote_node])
        worker.init()

        members = tuple((local_node, i) for i in range(n_local)) + tuple((remote_node, i) for i in range(n_remote))
        cycles = 2 if reallocate else 1
        for cycle in range(cycles):
            domain_name = f"a5-global-{mode}-c{cycle}"
            t_alloc0 = time.perf_counter()

            def alloc_orch(orch, _args, _cfg):
                nonlocal live_domain
                if mode == "urma":
                    live_domain = orch.allocate_global_domain(
                        name=domain_name,
                        members=members,
                        window_size=URMA_WINDOW_SIZE,
                        buffers=(
                            CommBufferSpec(
                                "urma_reserved",
                                "int32",
                                URMA_RESERVED_NBYTES // URMA_FLOAT_NBYTES,
                                URMA_RESERVED_NBYTES,
                            ),
                            CommBufferSpec("input_window", "float32", URMA_COUNT, URMA_DATA_NBYTES),
                            CommBufferSpec("out_window", "float32", URMA_COUNT, URMA_DATA_NBYTES),
                            CommBufferSpec("result_window", "float32", URMA_COUNT, URMA_DATA_NBYTES),
                        ),
                        workspace_engines=("urma",),
                        retain_after_run=True,
                    )
                else:
                    live_domain = orch.allocate_global_domain(
                        name=domain_name,
                        members=members,
                        window_size=CCU_WINDOW_SIZE,
                        buffers=(
                            CommBufferSpec("data", "uint64", 4096, CCU_DATA_NBYTES),
                            CommBufferSpec("audit0", "uint64", 8, CCU_AUDIT_NBYTES),
                            CommBufferSpec("audit1", "uint64", 8, CCU_AUDIT_NBYTES),
                            CommBufferSpec("verify_out", "uint64", 4096, CCU_DATA_NBYTES),
                        ),
                        workspace_engines=("ccu",),
                        retain_after_run=True,
                    )

            worker.run(alloc_orch, args=None, config=CallConfig())
            alloc_ms = (time.perf_counter() - t_alloc0) * 1000.0
            assert live_domain is not None
            print(
                f"[a5-global-{mode}] cycle={cycle} runtime={runtime} ranks={nranks} "
                f"(local={local_devices}, remote={remote_devices}) domain_id={live_domain.domain_id} "
                f"mapping_size={live_domain.mapping_size} alloc_ms={alloc_ms:.1f}",
                flush=True,
            )

            ccu_masks = (3, 1, 2, 0)
            for round_idx in range(1, rounds + 1):
                if mode == "urma":
                    inputs = [_urma_input(rank, round_idx + cycle * 100) for rank in range(nranks)]
                    t_run0 = time.perf_counter()

                    def exec_urma(orch, _args, cfg):
                        domain = orch.get_domain(domain_name)
                        for rank in range(nranks):
                            orch.copy_to_global_domain(
                                domain,
                                rank,
                                struct.pack(f"<{URMA_COUNT}f", *inputs[rank]),
                                buffer="input_window",
                            )
                        local_args = TaskArgs()
                        local_args.add_scalar(domain.domain_id)
                        local_args.add_scalar(n_local)
                        remote_args = TaskArgs()
                        remote_args.add_scalar(domain.domain_id)
                        remote_args.add_scalar(n_remote)
                        _add_digest_scalars(remote_args, chip_handle.digest)
                        parent_keepalive[:] = [local_args, remote_args]
                        orch.submit_next_level(local_handle, local_args, cfg, worker=local_node)
                        orch.submit_next_level(remote_handle, remote_args, cfg, worker=remote_node)

                    worker.run(exec_urma, args=None, config=CallConfig())
                    run_ms = (time.perf_counter() - t_run0) * 1000.0

                    observed_out: list[tuple[float, ...]] = []
                    observed_res: list[tuple[float, ...]] = []

                    def read_urma(orch, _args, _cfg):
                        domain = orch.get_domain(domain_name)
                        for rank in range(nranks):
                            raw_out = orch.copy_from_global_domain(
                                domain, rank, URMA_DATA_NBYTES, buffer="out_window"
                            )
                            raw_res = orch.copy_from_global_domain(
                                domain, rank, URMA_DATA_NBYTES, buffer="result_window"
                            )
                            observed_out.append(struct.unpack(f"<{URMA_COUNT}f", raw_out))
                            observed_res.append(struct.unpack(f"<{URMA_COUNT}f", raw_res))

                    worker.run(read_urma, args=None, config=CallConfig())
                    max_out_err = 0.0
                    max_res_err = 0.0
                    for rank in range(nranks):
                        peer = (rank + 1) % nranks
                        expected_out = inputs[peer]
                        expected_res = struct.unpack(
                            f"<{URMA_COUNT}f",
                            struct.pack(f"<{URMA_COUNT}f", *(v + 1.0 for v in expected_out)),
                        )
                        max_out_err = max(
                            max_out_err, max(abs(a - b) for a, b in zip(observed_out[rank], expected_out))
                        )
                        max_res_err = max(
                            max_res_err, max(abs(a - b) for a, b in zip(observed_res[rank], expected_res))
                        )
                    if max_out_err > 0.0 or max_res_err > 0.0:
                        raise AssertionError(
                            f"URMA mismatch cycle={cycle} round={round_idx}: "
                            f"max_out_err={max_out_err} max_res_err={max_res_err}"
                        )
                    print(
                        f"[a5-global-urma] cycle={cycle} round={round_idx}/{rounds} "
                        f"run_ms={run_ms:.2f} max_out_err={max_out_err:.1e} max_res_err={max_res_err:.1e} PASS",
                        flush=True,
                    )
                else:
                    generation = cycle * rounds + round_idx
                    mask = ccu_masks[(round_idx - 1) % len(ccu_masks)]
                    payloads = [
                        bytes((i * 17 + rank * 73 + generation * 11) % 256 for i in range(16384))
                        + bytes([0xA5]) * 16384
                        for rank in range(nranks)
                    ]
                    generation_word = generation | ((mask + 1) << 32)
                    t_run0 = time.perf_counter()

                    def exec_ccu(orch, _args, cfg):
                        domain = orch.get_domain(domain_name)
                        for rank in range(nranks):
                            orch.copy_to_global_domain(domain, rank, payloads[rank], buffer="data")
                        local_args = TaskArgs()
                        local_args.add_scalar(domain.domain_id)
                        local_args.add_scalar(n_local)
                        local_args.add_scalar(generation_word)
                        remote_args = TaskArgs()
                        remote_args.add_scalar(domain.domain_id)
                        remote_args.add_scalar(n_remote)
                        remote_args.add_scalar(generation_word)
                        _add_digest_scalars(remote_args, chip_handle.digest)
                        parent_keepalive[:] = [local_args, remote_args]
                        orch.submit_next_level(local_handle, local_args, cfg, worker=local_node)
                        orch.submit_next_level(remote_handle, remote_args, cfg, worker=remote_node)

                    worker.run(exec_ccu, args=None, config=CallConfig())
                    run_ms = (time.perf_counter() - t_run0) * 1000.0

                    observed_audits: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
                    observed_data: list[bytes] = []
                    observed_verify: list[bytes] = []

                    def read_ccu(orch, _args, _cfg):
                        domain = orch.get_domain(domain_name)
                        for rank in range(nranks):
                            a0 = struct.unpack("<8Q", orch.copy_from_global_domain(domain, rank, 64, buffer="audit0"))
                            a1 = struct.unpack("<8Q", orch.copy_from_global_domain(domain, rank, 64, buffer="audit1"))
                            observed_audits.append((a0, a1))
                            observed_data.append(
                                orch.copy_from_global_domain(domain, rank, CCU_DATA_NBYTES, buffer="data")
                            )
                            observed_verify.append(
                                orch.copy_from_global_domain(domain, rank, CCU_DATA_NBYTES, buffer="verify_out")
                            )

                    worker.run(read_ccu, args=None, config=CallConfig())
                    displacement = (generation % 8) * 64
                    length = ((generation % 16) + 1) * 64
                    for rank in range(nranks):
                        for index in range(2):
                            if (mask & (1 << (1 - index))) == 0:
                                continue
                            audit = observed_audits[rank][index]
                            expected_tail = (length, (rank - 1) % nranks, (rank + 1) % nranks, 1)
                            if audit[4:] != expected_tail:
                                raise AssertionError(
                                    f"CCU audit mismatch cycle={cycle} round={round_idx} rank={rank} "
                                    f"idx={index}: got={audit[4:]} expected={expected_tail}"
                                )
                        expected = bytearray(payloads[rank])
                        for ccu_id in range(2):
                            if (mask & (1 << ccu_id)) == 0:
                                continue
                            src = ccu_id * 8192 + displacement
                            dst = 16384 + src
                            expected[dst : dst + length] = payloads[(rank + 1) % nranks][src : src + length]
                        if observed_verify[rank] != expected:
                            raise AssertionError(f"CCU verify_out mismatch cycle={cycle} round={round_idx} rank={rank}")
                        if observed_data[rank] != expected:
                            raise AssertionError(
                                f"CCU window data mismatch cycle={cycle} round={round_idx} rank={rank}"
                            )
                    print(
                        f"[a5-global-ccu] cycle={cycle} round={round_idx}/{rounds} mask={mask} "
                        f"len={length}B run_ms={run_ms:.2f} PASS",
                        flush=True,
                    )

            t_rel0 = time.perf_counter()
            live_domain.release()
            if not live_domain.freed:
                raise AssertionError(f"domain {domain_name!r} was not freed on synchronous release")
            rel_ms = (time.perf_counter() - t_rel0) * 1000.0
            print(f"[a5-global-{mode}] cycle={cycle} release_ms={rel_ms:.1f} FREED", flush=True)
            live_domain = None

        print(f"a5_global_comm_demo ({mode}, runtime={runtime}, ranks={nranks}) PASSED", flush=True)
        return 0
    finally:
        parent_keepalive.clear()
        _LOCAL_KEEPALIVE.clear()
        _REMOTE_KEEPALIVE.clear()
        if live_domain is not None and not live_domain.freed:
            with contextlib.suppress(Exception):
                live_domain.release()
        try:
            if worker is not None:
                worker.close()
        finally:
            if local_l3 is not None and not local_l3_attached:
                with contextlib.suppress(Exception):
                    local_l3.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("urma", "ccu"), default="urma")
    parser.add_argument("--remote", default="", help="remote L3 daemon endpoint HOST:PORT")
    parser.add_argument("--local-devices", default="0")
    parser.add_argument("--remote-devices", default="0")
    parser.add_argument(
        "--runtime",
        choices=("tensormap_and_ringbuffer", "host_build_graph"),
        default="tensormap_and_ringbuffer",
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--reallocate", action="store_true")
    parser.add_argument("--session-timeout", type=float, default=120.0)
    parser.add_argument("--session-listen-host", default="0.0.0.0")
    parser.add_argument("--cache-dir", default=str(_repo_root() / "build" / "tmp" / "a5_global_comm_cache"))
    parser.add_argument("--precompile-only", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    if args.precompile_only:
        for mode, runtime in (
            ("urma", "tensormap_and_ringbuffer"),
            ("ccu", "tensormap_and_ringbuffer"),
            ("ccu", "host_build_graph"),
        ):
            t0 = time.perf_counter()
            obj = _load_or_build_callable(mode, runtime, cache_dir)
            elapsed = time.perf_counter() - t0
            print(
                f"precompiled {mode}/{runtime}: {len(_serialize_callable(obj))} bytes in {elapsed:.2f}s",
                flush=True,
            )
        return 0

    if not args.remote:
        raise ValueError("--remote HOST:PORT is required unless --precompile-only is set")
    return run_demo(
        mode=args.mode,
        remote=args.remote,
        local_devices=_parse_devices(args.local_devices),
        remote_devices=_parse_devices(args.remote_devices),
        runtime=args.runtime,
        rounds=args.rounds,
        reallocate=args.reallocate,
        session_timeout=args.session_timeout,
        session_listen_host=args.session_listen_host,
        cache_dir=cache_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
