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
from contextlib import closing
from types import SimpleNamespace

import pytest
from simpler.comm_region import NotifyOp, SignalTestResult, WaitCmp
from simpler.region_owner import RegionOwner


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_owner_payload_is_chip_storage(platform):
    with closing(RegionOwner(platform, 0, 13, 8)) as owner:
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
        assert owner.test(64, 1, WaitCmp.GT).observed == 2**31 - 1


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


@pytest.fixture
def vmm():
    import _task_interface as ti  # noqa: PLC0415

    before = set(ti._region_vmm_test_live_handles())
    previous = ti._region_vmm_test_use_fake_driver()
    try:
        ti._region_vmm_test_reset_hooks()
        yield ti
    finally:
        ti._region_vmm_test_use_fake_driver(previous)
        ti._region_vmm_test_reset_hooks()
        assert set(ti._region_vmm_test_live_handles()) == before


def test_failed_vmm_initialization_rolls_back_allocation(vmm):
    vmm._region_vmm_test_fail_stage("zero_bytes", "after")
    with pytest.raises(RuntimeError, match="zero_bytes"):
        RegionOwner("a2a3", 0, 64, 4)


@pytest.fixture
def acl(monkeypatch):
    monkeypatch.setattr("simpler.region_owner._worker_host_counter_map_supported", lambda device: False)
    context = 1 << 43
    memory = {}
    ptr, size = ctypes.c_void_p, ctypes.c_size_t

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ptr))
    def current(out):
        out[0] = context
        return 0

    @ctypes.CFUNCTYPE(ctypes.c_int, ptr, size, ptr, size, ctypes.c_int)
    def copy(dst, capacity, src, nbytes, kind):
        if capacity < nbytes:
            return 1
        if kind == 1:
            memory[dst] = ctypes.string_at(src, nbytes)
        elif kind == 2 and len(memory.get(src, b"")) == nbytes:
            ctypes.memmove(dst, memory[src], nbytes)
        else:
            return 2
        return 0

    acl = SimpleNamespace(aclrtGetCurrentContext=current, aclrtMemcpy=copy)
    monkeypatch.setattr(ctypes, "CDLL", lambda _: acl)
    return memory


def test_owner_uses_current_acl_context_for_copies(vmm, acl):
    with closing(RegionOwner("a2a3", 0, 37, 4)) as owner:
        owner.write(33, b"abc\0")
        assert acl[owner.payload_view.local_base + 33] == b"abc\0"
        assert owner.read(33, 4) == b"abc\0"
        owner.notify(0, -2, NotifyOp.Set)
        assert acl[owner.counter_view.local_base] == b"\xfe\xff\xff\xff"
        assert owner.test(0, 4, WaitCmp.LE) == SignalTestResult(True, -2)
        result = bytearray(3)
        owner.copy_host(1, memoryview(bytearray(b"abc")), to_device=True)
        owner.copy_host(1, memoryview(result), to_device=False)
        assert result == b"abc"


def test_close_retries_only_the_unfinished_vmm_allocation(vmm, acl):
    owner = RegionOwner("a2a3", 0, 37, 4)
    handles = set(owner._pending_release)
    assert len(handles) == 2
    vmm._region_vmm_test_fail_stage("unmap", "before")
    with pytest.raises(RuntimeError, match="unmap"):
        owner.close()
    assert len(handles.intersection(vmm._region_vmm_test_live_handles())) == 1
    with pytest.raises(RuntimeError, match="closed"):
        owner.read(0, 1)
    owner.close()
    assert not handles.intersection(vmm._region_vmm_test_live_handles())


def test_release_retry_is_always_safe_only(monkeypatch):
    attempts = []

    def release(handle, *, retry_safe_only):
        attempts.append((handle, retry_safe_only))
        if handle == 2:
            raise RuntimeError("physical free unconfirmed")

    monkeypatch.setattr("simpler.region_owner._region_vmm_release", release)
    owner = RegionOwner("a5sim", 0, 64, 4)
    owner._pending_release = {1: False, 2: False}
    for _ in range(2):
        with pytest.raises(RuntimeError, match="unconfirmed"):
            owner.close()
    assert attempts == [(2, False), (1, False), (2, True)]
