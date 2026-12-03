#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Scene test for A5 percounter (host_build_graph) persistent AICPU/AICore loop over L3-L2 MQ."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest
import torch
from simpler.task_interface import (
    ArgDirection as D,
)
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
)
from simpler.worker import Worker
from simpler.worker_chip_message_queue import WorkerChipQueueOpcode

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root

_RUNTIME = "host_build_graph"
_REPO_ROOT = Path(__file__).resolve().parents[5]
_BGEMM_KERNELS = _REPO_ROOT / "examples" / "a5" / "host_build_graph" / "benchmark_bgemm" / "kernels"

_PATCH_MAGIC = 0x50434D5150415443  # "PCMQPATC"
_PATCH_HDR_FMT = "<QQQQQQ2Q"  # 64 bytes: magic, step_id, dst_gm_addr, copy_bytes, src_d2h_addr, d2h_bytes, rsv[2]
_ACK_HDR_FMT = "<QqQQQQ2Q"  # 64 bytes: step_id, status, reset_cyc, exec_cyc, total_cyc, iteration, rsv[2]
_ACK_HDR_BYTES = struct.calcsize(_ACK_HDR_FMT)
_TIMEOUT_S = 15.0
_NUM_GROUPS = 4
_GRID_K = 2
_INCORE_LOOP = 2
_TILE_SIZE = 128


def _pack_patch(
    step_id: int,
    dst_gm_addr: int = 0,
    payload: bytes = b"",
    src_d2h_addr: int = 0,
    d2h_bytes: int = 0,
) -> bytes:
    header = struct.pack(
        _PATCH_HDR_FMT,
        _PATCH_MAGIC,
        step_id,
        dst_gm_addr,
        len(payload),
        src_d2h_addr,
        d2h_bytes,
        0,
        0,
    )
    return header + payload


def _unpack_ack(raw: bytes) -> dict[str, object]:
    step_id, status, reset_cyc, exec_cyc, total_cyc, iteration, _, _ = struct.unpack_from(_ACK_HDR_FMT, raw, 0)
    return {
        "step_id": step_id,
        "status": status,
        "reset_cycles": reset_cyc,
        "exec_cycles": exec_cyc,
        "total_cycles": total_cyc,
        "iteration": iteration,
        "payload": raw[_ACK_HDR_BYTES:],
    }


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.contiguous().clone().untyped_storage())


def _build_bgemm_callable(platform: str) -> ChipCallable:
    compiler = KernelCompiler(platform=platform)
    pto_isa_root = ensure_pto_isa_root()
    inc_dirs = compiler.get_orchestration_include_dirs(_RUNTIME)

    aic = compiler.compile_incore(
        str(_BGEMM_KERNELS / "aic" / "kernel_gemm_tile.cpp"),
        core_type="aic",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=inc_dirs,
    )
    aiv = compiler.compile_incore(
        str(_BGEMM_KERNELS / "aiv" / "kernel_tile_add.cpp"),
        core_type="aiv",
        pto_isa_root=pto_isa_root,
        extra_include_dirs=inc_dirs,
    )
    if not platform.endswith("sim"):
        aic = extract_text_section(aic)
        aiv = extract_text_section(aiv)

    orch = compiler.compile_orchestration(
        runtime_name=_RUNTIME,
        source_path=str(_BGEMM_KERNELS / "orchestration" / "bgemm_orch.cpp"),
    )
    return ChipCallable.build(
        signature=[D.IN, D.IN, D.INOUT],
        func_name="aicpu_orchestration_entry",
        binary=orch,
        children=[
            (0, CoreCallable.build(signature=[D.IN, D.IN, D.OUT], binary=aic)),
            (1, CoreCallable.build(signature=[D.INOUT, D.IN], binary=aiv)),
        ],
    )


def _assert_all_outputs_close(
    worker: Worker,
    host_c,
    dev_cs: list,
    expected: torch.Tensor,
    tol: float,
) -> None:
    for dev_c in dev_cs:
        worker.copy_from(host_c, dev_c)
        out_c = torch.frombuffer(host_c.host_view(), dtype=torch.float32).reshape_as(expected).clone()
        assert (out_c - expected).abs().max().item() < tol


def _make_bgemm_task_args(t_a, t_b, t_c, extra_scalars: list[int] | None = None) -> TaskArgs:
    ta = TaskArgs()
    ta.add_tensor(t_a)
    ta.add_tensor(t_b)
    ta.add_tensor(t_c)
    ta.add_scalar(_TILE_SIZE)
    ta.add_scalar(_GRID_K)
    ta.add_scalar(_NUM_GROUPS)
    ta.add_scalar(_INCORE_LOOP)
    if extra_scalars is not None:
        for scalar in extra_scalars:
            ta.add_scalar(int(scalar))
    return ta


def _run_resident_session(
    worker: Worker,
    handle,
    cfg: CallConfig,
    dev_as: list,
    dev_cs: list,
    tensors: tuple[list, list, list],
    payloads: tuple[bytes, bytes],
    expected_tile0: tuple[torch.Tensor, torch.Tensor],
    prior_counts: tuple[int, int],
    n_plain_steps: int,
) -> None:
    t_as, t_bs, t_cs = tensors
    patch_tile_payload, orig_tile_payload = payloads
    expected_one_c0, extra_a0b0 = expected_tile0
    steps_before, doubled_before = prior_counts
    n_dev = len(dev_as)

    def resident_orch(orch_handle, _args, _cfg):
        queues = [
            orch_handle.create_worker_chip_queue(
                worker_id=wid,
                depth=8,
                input_arena_bytes=256 * 1024,
                output_arena_bytes=256 * 1024,
            )
            for wid in range(n_dev)
        ]
        for wid in range(n_dev):
            ta = _make_bgemm_task_args(t_as[wid], t_bs[wid], t_cs[wid], queues[wid].chip_task_arg_scalars())
            orch_handle.submit_next_level(handle, ta, cfg, worker=wid)

        ack_buf = bytearray(_ACK_HDR_BYTES)
        for step in range(1, n_plain_steps + 1):
            for wid in range(n_dev):
                queues[wid].input.enqueue(None, 0, timeout=_TIMEOUT_S)
            for wid in range(n_dev):
                msg = queues[wid].output.dequeue_into(ack_buf, timeout=_TIMEOUT_S)
                assert msg.opcode == WorkerChipQueueOpcode.DATA
                ack = _unpack_ack(bytes(ack_buf))
                assert ack["status"] == 0
                assert ack["iteration"] == step

        # Dynamic H2D parameter patch + D2H readback.
        d2h_buf = bytearray(_ACK_HDR_BYTES + 256)
        for wid in range(n_dev):
            patch_msg = _pack_patch(
                step_id=999,
                dst_gm_addr=int(dev_as[wid].base),
                payload=patch_tile_payload,
                src_d2h_addr=int(dev_cs[wid].base),
                d2h_bytes=256,
            )
            queues[wid].input.enqueue(patch_msg, len(patch_msg), timeout=_TIMEOUT_S)
        expected_c0 = (steps_before + n_plain_steps + 1) * expected_one_c0 + (doubled_before + 1) * extra_a0b0
        for wid in range(n_dev):
            msg = queues[wid].output.dequeue_into(d2h_buf, timeout=_TIMEOUT_S)
            assert msg.opcode == WorkerChipQueueOpcode.DATA
            ack = _unpack_ack(bytes(d2h_buf))
            assert ack["status"] == 0
            assert ack["step_id"] == 999
            payload_bytes = ack["payload"]
            assert isinstance(payload_bytes, bytes)
            got_head = torch.frombuffer(bytearray(payload_bytes), dtype=torch.float32)
            assert (got_head - expected_c0.flatten()[:64]).abs().max().item() < 1e-3

        # Restore original tile A[0, 0, 0].
        for wid in range(n_dev):
            restore_msg = _pack_patch(
                step_id=1000,
                dst_gm_addr=int(dev_as[wid].base),
                payload=orig_tile_payload,
            )
            queues[wid].input.enqueue(restore_msg, len(restore_msg), timeout=_TIMEOUT_S)
        for wid in range(n_dev):
            msg = queues[wid].output.dequeue_into(ack_buf, timeout=_TIMEOUT_S)
            assert msg.opcode == WorkerChipQueueOpcode.DATA
            ack = _unpack_ack(bytes(ack_buf))
            assert ack["status"] == 0
            assert ack["step_id"] == 1000

        for wid in range(n_dev):
            queues[wid].request_stop(timeout=_TIMEOUT_S)
        for wid in range(n_dev):
            queues[wid].free()

    worker.run(resident_orch, TaskArgs(), cfg)


def run_percounter_resident_mq_test(platform: str, device_ids: list[int]) -> None:
    """Verify multi-step replay, H2D patch + D2H readback, STOP retirement, and post-resident reuse."""
    torch.manual_seed(42)
    mat_a = (
        torch.randn(_NUM_GROUPS, _GRID_K, _INCORE_LOOP, _TILE_SIZE, _TILE_SIZE, dtype=torch.float32) * 0.01
    ).contiguous()
    mat_b = (
        torch.randn(_NUM_GROUPS, _GRID_K, _INCORE_LOOP, _TILE_SIZE, _TILE_SIZE, dtype=torch.float32) * 0.01
    ).contiguous()
    mat_c_zero = torch.zeros(_INCORE_LOOP * _NUM_GROUPS, _TILE_SIZE, _TILE_SIZE, dtype=torch.float32).contiguous()

    expected_one = torch.zeros_like(mat_c_zero)
    for g in range(_NUM_GROUPS):
        for k in range(_GRID_K):
            for i in range(_INCORE_LOOP):
                expected_one[g * _INCORE_LOOP + i] += torch.matmul(mat_a[g, k, i], mat_b[g, k, i])
    extra_a0b0 = torch.matmul(mat_a[0, 0, 0], mat_b[0, 0, 0])

    n_dev = len(device_ids)
    worker = Worker(
        level=3,
        device_ids=[int(d) for d in device_ids],
        num_sub_workers=0,
        platform=platform,
        runtime=_RUNTIME,
    )
    handle = worker.register(_build_bgemm_callable(platform))
    worker.init()
    try:
        shape_ab = (mat_a.numel(),)
        shape_c = (mat_c_zero.numel(),)
        host_a = worker.create_buffer(mat_a.numel() * 4)
        host_b = worker.create_buffer(mat_b.numel() * 4)
        host_c = worker.create_buffer(mat_c_zero.numel() * 4)
        torch.frombuffer(host_a.host_view(), dtype=torch.float32).copy_(mat_a.flatten())
        torch.frombuffer(host_b.host_view(), dtype=torch.float32).copy_(mat_b.flatten())
        torch.frombuffer(host_c.host_view(), dtype=torch.float32).zero_()

        dev_as, dev_cs = [], []
        t_as, t_bs, t_cs = [], [], []
        for wid in range(n_dev):
            da = worker.alloc_child_tensor(wid, shape_ab, DataType.FLOAT32)
            db = worker.alloc_child_tensor(wid, shape_ab, DataType.FLOAT32)
            dc = worker.alloc_child_tensor(wid, shape_c, DataType.FLOAT32)
            worker.copy_to(da, host_a)
            worker.copy_to(db, host_b)
            worker.copy_to(dc, host_c)
            dev_as.append(da)
            dev_cs.append(dc)
            t_as.append(da.tensor(shape_ab, DataType.FLOAT32))
            t_bs.append(db.tensor(shape_ab, DataType.FLOAT32))
            t_cs.append(dc.tensor(shape_c, DataType.FLOAT32))

        cfg = CallConfig()
        cfg.aicpu_thread_num = 2

        def baseline_orch(orch_handle, _args, _cfg):
            for wid in range(n_dev):
                ta = _make_bgemm_task_args(t_as[wid], t_bs[wid], t_cs[wid])
                orch_handle.submit_next_level(handle, ta, cfg, worker=wid)

        # 1. Non-resident baseline run.
        worker.run(baseline_orch, TaskArgs(), cfg)
        _assert_all_outputs_close(worker, host_c, dev_cs, expected_one, tol=1e-3)

        # Reset C to zero before resident MQ sessions.
        torch.frombuffer(host_c.host_view(), dtype=torch.float32).zero_()
        for wid in range(n_dev):
            worker.copy_to(dev_cs[wid], host_c)

        mat_a_mod = mat_a[0, 0, 0] * 2.0
        payloads = (_tensor_to_bytes(mat_a_mod), _tensor_to_bytes(mat_a[0, 0, 0]))
        n_plain_steps = 5

        # 2. Consecutive resident MQ sessions (default path + fast path).
        prev_fast_path = os.environ.get("SIMPLER_SPSC_FAST_PATH")
        total_resident_steps = 0
        extra_doubled_tile0 = 0
        try:
            for fast_path in ("0", "1"):
                os.environ["SIMPLER_SPSC_FAST_PATH"] = fast_path
                _run_resident_session(
                    worker,
                    handle,
                    cfg,
                    dev_as,
                    dev_cs,
                    (t_as, t_bs, t_cs),
                    payloads,
                    (expected_one[0], extra_a0b0),
                    (total_resident_steps, extra_doubled_tile0),
                    n_plain_steps,
                )
                total_resident_steps += n_plain_steps + 2
                extra_doubled_tile0 += 1
        finally:
            if prev_fast_path is None:
                os.environ.pop("SIMPLER_SPSC_FAST_PATH", None)
            else:
                os.environ["SIMPLER_SPSC_FAST_PATH"] = prev_fast_path

        expected_total = total_resident_steps * expected_one
        expected_total[0] += extra_doubled_tile0 * extra_a0b0
        _assert_all_outputs_close(worker, host_c, dev_cs, expected_total, tol=1e-2)

        # 3. Verify normal non-resident percounter invocation works cleanly after STOP.
        worker.run(baseline_orch, TaskArgs(), cfg)
        expected_after = (total_resident_steps + 1) * expected_one
        expected_after[0] += extra_doubled_tile0 * extra_a0b0
        _assert_all_outputs_close(worker, host_c, dev_cs, expected_after, tol=1e-2)
    finally:
        worker.close()


@pytest.mark.platforms(["a5sim", "a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime("host_build_graph")
def test_a5_percounter_resident_mq(st_platform, st_device_ids):
    run_percounter_resident_mq_test(st_platform, [int(st_device_ids[0])])
