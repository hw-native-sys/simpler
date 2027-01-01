#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared end-to-end verification for demand-driven HBG GM heap sizing."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from simpler import WorkerSpec
from simpler.task_interface import DataType, RuntimeEnv, TaskArgs, TensorArgType
from simpler.worker import Worker

_SMALL_ELEMS = 128 * 128  # 64 KiB per intermediate (~192 KiB total)
_LARGE_ELEMS = 8 * 128 * 128  # 512 KiB per intermediate (~1.5 MiB total)


def _run_once(
    worker: Worker,
    handle,
    elems: int,
    cleanup_errors: list[Exception] | None = None,
) -> torch.Tensor:
    mem = worker.device_memory()
    a = torch.full((elems,), 2.0, dtype=torch.float32)
    b = torch.full((elems,), 3.0, dtype=torch.float32)
    out = torch.zeros((elems,), dtype=torch.float32)
    bufs = []
    try:
        buf_a = mem.malloc(elems * 4)
        bufs.append(buf_a)
        buf_b = mem.malloc(elems * 4)
        bufs.append(buf_b)
        buf_f = mem.malloc(elems * 4)
        bufs.append(buf_f)
        worker.copy_to(buf_a, a)
        worker.copy_to(buf_b, b)
        worker.copy_to(buf_f, out)
        args = TaskArgs()
        args.add_tensor(buf_a.tensor(shapes=(elems,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        args.add_tensor(buf_b.tensor(shapes=(elems,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
        args.add_tensor(buf_f.tensor(shapes=(elems,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        worker.run(handle, args)
        worker.copy_from(out, buf_f)
        return out
    finally:
        first_free_err = None
        for buf in reversed(bufs):
            try:
                mem.free(buf)
            except Exception as err:
                if cleanup_errors is not None:
                    cleanup_errors.append(err)
                if first_free_err is None:
                    first_free_err = err
        if first_free_err is not None and sys.exc_info()[0] is None:
            raise first_free_err


def _verify_growth_and_reuse(callable_obj, st_platform: str, device: int, expected_tile: torch.Tensor) -> None:
    is_sim = st_platform.endswith("sim")
    cap_bytes = 64 << 20
    worker = Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph")
    try:
        handle = worker.register(callable_obj)
        worker.init(runtime_env=RuntimeEnv(ring_heap=cap_bytes))
        cw = worker._chip_worker

        if is_sim:
            assert cw.arena_bank_gm_heap_base(0) == 0

        # Run 1 (small): commits far below the 64 MiB cap.
        f1 = _run_once(worker, handle, _SMALL_ELEMS)
        assert torch.allclose(f1[:_SMALL_ELEMS], expected_tile, rtol=1e-5, atol=1e-5)
        if is_sim:
            base_small = cw.arena_bank_gm_heap_base(0)
            assert base_small != 0
        else:
            status, rep1 = cw.workspace_report()
            assert status == "available"
            assert rep1["reserved_bytes"] < 16 << 20
            assert rep1["blocks_published"] >= 1

        # Run 2 (same small size): reuses the committed heap with zero reallocation.
        f2 = _run_once(worker, handle, _SMALL_ELEMS)
        assert torch.allclose(f2[:_SMALL_ELEMS], expected_tile, rtol=1e-5, atol=1e-5)
        if is_sim:
            assert cw.arena_bank_gm_heap_base(0) == base_small
        else:
            status, rep2 = cw.workspace_report()
            assert status == "available"
            assert rep2["reserved_bytes"] <= rep1["reserved_bytes"]
            assert rep2["blocks_published"] == rep1["blocks_published"]

        # Run 3 (larger): grows monotonically within the 64 MiB cap. The AIV
        # kernels operate on a single 128x128 tile (`_SMALL_ELEMS`) while
        # `example_orch.cpp` allocates full `_LARGE_ELEMS` intermediate tensors.
        f3 = _run_once(worker, handle, _LARGE_ELEMS)
        assert torch.allclose(f3[:_SMALL_ELEMS], expected_tile, rtol=1e-5, atol=1e-5)
        if is_sim:
            base_large = cw.arena_bank_gm_heap_base(0)
            assert base_large != 0
            assert base_large != base_small
        else:
            status, rep3 = cw.workspace_report()
            assert status == "available"
            assert rep3["reserved_bytes"] > rep2["reserved_bytes"]
            assert rep3["reserved_bytes"] < 16 << 20
            assert rep3["blocks_published"] > rep2["blocks_published"]

        # Run 4 (smaller again): reuses the high-water backing without reallocating.
        f4 = _run_once(worker, handle, _SMALL_ELEMS)
        assert torch.allclose(f4[:_SMALL_ELEMS], expected_tile, rtol=1e-5, atol=1e-5)
        if is_sim:
            assert cw.arena_bank_gm_heap_base(0) == base_large
        else:
            status, rep4 = cw.workspace_report()
            assert status == "available"
            assert rep4["reserved_bytes"] <= rep3["reserved_bytes"]
            assert rep4["blocks_published"] == rep3["blocks_published"]
    finally:
        worker.close()


def _verify_tight_cap_refusal(callable_obj, st_platform: str, device: int, expected_tile: torch.Tensor) -> None:
    is_sim = st_platform.endswith("sim")
    tight_cap = 512 << 10
    worker = Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph")
    try:
        handle = worker.register(callable_obj)
        worker.init(runtime_env=RuntimeEnv(ring_heap=tight_cap))
        cw = worker._chip_worker

        rep_before = None
        if not is_sim:
            status, rep_before = cw.workspace_report()
            assert status == "available"

        cleanup_errors: list[Exception] = []
        with pytest.raises(RuntimeError, match=r"prepare_native_run failed with code -1004\b"):
            _run_once(worker, handle, _LARGE_ELEMS, cleanup_errors=cleanup_errors)
        assert not cleanup_errors, f"device buffer cleanup failed after cap refusal: {cleanup_errors!r}"

        if is_sim:
            assert cw.arena_bank_gm_heap_base(0) == 0
        else:
            status, rep_refused = cw.workspace_report()
            assert status == "available"
            assert rep_refused["reserved_bytes"] <= rep_before["reserved_bytes"]
            assert rep_refused["blocks_published"] == rep_before["blocks_published"]

        f_ok = _run_once(worker, handle, _SMALL_ELEMS)
        assert torch.allclose(f_ok[:_SMALL_ELEMS], expected_tile, rtol=1e-5, atol=1e-5)
        if is_sim:
            assert cw.arena_bank_gm_heap_base(0) != 0
        else:
            status, rep_after = cw.workspace_report()
            assert status == "available"
            assert rep_after["blocks_published"] > rep_refused["blocks_published"]
            assert rep_after["reserved_bytes"] > rep_refused["reserved_bytes"]
    finally:
        worker.close()


def load_vector_example_callable(st_platform: str):
    """Load and build the canonical vector_example HBG callable for `st_platform`."""
    arch = st_platform.removesuffix("sim")
    if arch not in ("a2a3", "a5"):
        raise ValueError(f"Unsupported platform for HBG heap sizing test: {st_platform!r}")
    module_name = f"_hbg_vector_example_{arch}"
    module = sys.modules.get(module_name)
    if module is None:
        module_path = (
            Path(__file__).resolve().parent / arch / "host_build_graph" / "vector_example" / "test_vector_example.py"
        )
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
    scene_cls_name = "TestVectorExampleHostBuildGraphA5" if arch == "a5" else "TestVectorExampleHostBuildGraph"
    return getattr(module, scene_cls_name)().build_callable(st_platform)


def verify_demand_driven_heap_growth_reuse_and_cap_enforcement(
    callable_obj,
    st_platform: str,
    device: int,
) -> None:
    """Verify monotonic demand-driven HBG heap growth, reuse, and cap refusal."""
    expected_tile = torch.full((_SMALL_ELEMS,), 42.0)
    _verify_growth_and_reuse(callable_obj, st_platform, device, expected_tile)
    _verify_tight_cap_refusal(callable_obj, st_platform, device, expected_tile)
