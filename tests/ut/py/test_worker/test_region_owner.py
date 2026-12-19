# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Chip-local remote Region storage and signal semantics."""

import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest
from simpler.comm_region import NotifyOp, SignalTestResult, WaitCmp
from simpler.region_owner import RegionOwner


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_owner_payload_is_chip_storage(platform):
    with closing(RegionOwner(platform, 0, 13, 8)) as owner:
        owner.bind_thread()
        owner.write(9, b"ab\0c")
        assert ctypes.string_at(owner.payload_view.local_base + 9, 4) == b"ab\0c"
        ctypes.memmove(owner.payload_view.local_base, b"back", 4)
        assert owner.read(0, 4) == b"back"
        assert owner.counter_view.local_base % 64 == 0
        assert ctypes.string_at(owner.counter_view.local_base, 8) == bytes(8)
    owner.close()
    with pytest.raises(RuntimeError, match="closed"):
        owner.read(0, 1)


def test_owner_observes_signed_counters_and_add_wraps():
    with closing(RegionOwner("a5sim", 0, 1, 68)) as owner:
        owner.notify(64, 2**31 - 1, NotifyOp.Set)
        owner.notify(64, 1, NotifyOp.Add)
        assert ctypes.c_int32.from_address(owner.counter_view.local_base + 64).value == -(2**31)
        assert owner.test(0, 0, WaitCmp.EQ) == SignalTestResult(True, 0)
        for cmp in WaitCmp:
            assert owner.test(64, -1, cmp) == SignalTestResult(cmp in (WaitCmp.LT, WaitCmp.LE, WaitCmp.NE), -(2**31))
        owner.notify(64, -1, NotifyOp.Add)
        assert owner.wait(64, 1, WaitCmp.GT, 1, lambda: False) == 2**31 - 1


def test_timeout_can_be_retried_and_wait_can_be_cancelled():
    with closing(RegionOwner("a2a3sim", 0, 1, 4)) as owner:
        with pytest.raises(TimeoutError, match="observed=0"):
            owner.wait(0, 1, WaitCmp.GE, 1e-6, lambda: False)
        with pytest.raises(RuntimeError, match="cancelled"):
            owner.wait(0, 1, WaitCmp.GE, 1, lambda: True)
        owner.notify(0, 2, NotifyOp.Set)
        assert owner.wait(0, 1, WaitCmp.GE, 1, lambda: False) == 2


def test_owner_rejects_out_of_range_access():
    with closing(RegionOwner("a2a3sim", 0, 8, 8)) as owner:
        for offset, nbytes in [(-1, 1), (0, 0), (8, 1), (7, 2)]:
            with pytest.raises(ValueError):
                owner.read(offset, nbytes)
            with pytest.raises(ValueError):
                owner.write(offset, bytes(nbytes))
        for offset in (-4, 1, 8):
            with pytest.raises(ValueError):
                owner.notify(offset, 0, NotifyOp.Set)
            with pytest.raises(ValueError):
                owner.test(offset, 0, WaitCmp.EQ)
        with pytest.raises(ValueError):
            owner.notify(0, 2**31, NotifyOp.Set)
        with pytest.raises(ValueError):
            owner.test(0, -(2**31) - 1, WaitCmp.EQ)
        for timeout in (float("nan"), float("inf"), -1.0, 0.0):
            with pytest.raises(ValueError):
                owner.wait(0, 1, WaitCmp.EQ, timeout, lambda: False)


@pytest.fixture
def vmm():
    import _task_interface as ti  # noqa: PLC0415

    ti._region_vmm_test_use_fake_driver()
    ti._region_vmm_test_reset_hooks()
    before = set(ti._region_vmm_test_live_handles())
    try:
        yield ti
    finally:
        ti._region_vmm_test_reset_hooks()
        assert set(ti._region_vmm_test_live_handles()) == before


def test_failed_vmm_initialization_rolls_back_allocation(vmm):
    vmm._region_vmm_test_fail_stage("zero_bytes", "after")
    with pytest.raises(RuntimeError, match="zero_bytes"):
        RegionOwner("a2a3", 0, 64, 4)


@pytest.fixture
def acl(monkeypatch):
    context = 1 << 43
    local = threading.local()
    memory = {}
    ptr, size = ctypes.c_void_p, ctypes.c_size_t

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ptr))
    def current(out):
        out[0] = context
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int, ptr)
    def bind(ctx):
        local.context = ctx
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int, ptr, size, ptr, size, ctypes.c_int)
    def copy(dst, capacity, src, nbytes, kind):
        if getattr(local, "context", None) != context or capacity < nbytes:
            return 1
        if kind == 1:
            memory[dst] = ctypes.string_at(src, nbytes)
        elif kind == 2 and len(memory.get(src, b"")) == nbytes:
            ctypes.memmove(dst, memory[src], nbytes)
        else:
            return 2
        return 0

    acl = SimpleNamespace(aclrtGetCurrentContext=current, aclrtSetCurrentContext=bind, aclrtMemcpy=copy)
    monkeypatch.setattr(ctypes, "CDLL", lambda _: acl)
    return memory


def test_owner_attaches_acl_context_and_copies_on_serving_thread(vmm, acl):
    with closing(RegionOwner("a2a3", 0, 37, 4)) as owner, ThreadPoolExecutor(max_workers=1) as thread:
        thread.submit(owner.bind_thread).result()
        thread.submit(owner.write, 33, b"abc\0").result()
        assert acl[owner.payload_view.local_base + 33] == b"abc\0"
        assert thread.submit(owner.read, 33, 4).result() == b"abc\0"
        thread.submit(owner.notify, 0, -2, NotifyOp.Set).result()
        assert acl[owner.counter_view.local_base] == b"\xfe\xff\xff\xff"
        assert thread.submit(owner.test, 0, 4, WaitCmp.LE).result() == SignalTestResult(True, -2)
