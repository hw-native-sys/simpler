# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for ``simpler.causal_sim``."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from dataclasses import replace

import pytest
import simpler
from simpler.buffer import AccessMode, AddressSpace, BackendKind, Buffer, wrap_device_malloc
from simpler.causal_sim import CausalTimeline, VirtualPlaceholderAllocator


def _run_python(code: str) -> str:
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def test_package_surface_advertises_causal_sim_lazily():
    assert "causal_sim" in simpler.__all__
    assert "causal_sim" in dir(simpler)

    out = _run_python(
        "import simpler, sys; print('simpler.causal_sim' in sys.modules, 'simpler.buffer' in sys.modules)"
    )
    assert out == "False False"

    assert simpler.causal_sim is importlib.import_module("simpler.causal_sim")


def test_causal_sim_imports_and_runs_without_task_interface():
    code = (
        "import sys; sys.modules['_task_interface'] = None; "
        "import simpler.causal_sim as cs; "
        "tl = cs.CausalTimeline(); "
        "a = tl.record('a', lane='aic', duration_ns=100); "
        "tl.record('b', lane='comm', duration_ns=50, depends_on=[a]); "
        "print('simpler.buffer' in sys.modules, tl.now_ns, list(tl.critical_path()))"
    )
    out = _run_python(code)
    assert out == "False 150 ['t0', 't1']"


def test_allocator_alignment_identity_and_descriptor():
    owner = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    alloc = VirtualPlaceholderAllocator(alignment=512, base_address=0x200000, owner_instance_id=owner)

    b1 = alloc.allocate(1, tag="tiny")
    b2 = alloc.allocate(512, tag="exact")
    b3 = alloc.allocate(513, tag="spill")

    assert isinstance(b1, Buffer)
    assert b1.base == 0x200000
    assert b1.nbytes == 1
    assert b2.base == 0x200000 + 512
    assert b2.nbytes == 512
    assert b3.base == 0x200000 + 1024
    assert b3.nbytes == 513

    assert [int(b.identity.buffer_id) for b in (b1, b2, b3)] == [1, 2, 3]
    assert [int(b.identity.generation) for b in (b1, b2, b3)] == [1, 1, 1]
    assert all(bytes(b.identity.owner_instance_id) == owner for b in (b1, b2, b3))

    for buf, expected_size in ((b1, 1), (b2, 512), (b3, 513)):
        desc = buf.to_descriptor()
        assert desc.identity == buf.identity
        assert desc.nbytes == expected_size
        assert desc.address_space == AddressSpace.DEVICE
        assert desc.backend_kind == BackendKind.DEVICE_MALLOC
        assert desc.access == AccessMode.READWRITE
        assert int.from_bytes(desc.body, "little") == buf.base

    assert alloc.live_bytes == 512 + 512 + 1024
    assert alloc.peak_bytes == 2048
    assert alloc.high_water_address == 0x200000 + 2048


@pytest.mark.parametrize(
    ("address_space", "backend_kind", "access", "exp_space", "exp_backend", "exp_access", "empty_body"),
    [
        (
            "device",
            "device_malloc",
            "readwrite",
            AddressSpace.DEVICE,
            BackendKind.DEVICE_MALLOC,
            AccessMode.READWRITE,
            False,
        ),
        (
            "device",
            "vmm_window",
            "write",
            AddressSpace.DEVICE,
            BackendKind.VMM_WINDOW,
            AccessMode.WRITE,
            False,
        ),
        ("host", "fork_shm", "readwrite", AddressSpace.HOST, BackendKind.FORK_SHM, AccessMode.READWRITE, False),
        ("host", "fork_cow", "read", AddressSpace.HOST, BackendKind.FORK_COW, AccessMode.READ, False),
        (
            "device",
            "remote_sidecar",
            "readwrite",
            AddressSpace.DEVICE,
            BackendKind.REMOTE_SIDECAR,
            AccessMode.READWRITE,
            True,
        ),
        (
            "host",
            "remote_sidecar",
            "read",
            AddressSpace.HOST,
            BackendKind.REMOTE_SIDECAR,
            AccessMode.READ,
            True,
        ),
    ],
)
def test_allocator_supported_descriptor_modes(
    address_space, backend_kind, access, exp_space, exp_backend, exp_access, empty_body
):
    alloc = VirtualPlaceholderAllocator(address_space=address_space, backend_kind=backend_kind, access=access)
    buf = alloc.allocate(256, tag="mode")
    desc = buf.to_descriptor()
    assert desc.address_space == exp_space
    assert desc.backend_kind == exp_backend
    assert desc.access == exp_access
    if empty_body:
        assert desc.body == b""
    else:
        assert int.from_bytes(desc.body, "little") == buf.base
    alloc.free(buf)


def test_allocator_reuse_coalescing_and_tail_retraction():
    alloc = VirtualPlaceholderAllocator(alignment=256, base_address=0x10000)

    a = alloc.allocate(256, tag="a")
    b = alloc.allocate(256, tag="b")
    c = alloc.allocate(256, tag="c")
    d = alloc.allocate(256, tag="d")
    assert [x.base for x in (a, b, c, d)] == [0x10000, 0x10100, 0x10200, 0x10300]

    # Free b then c -> should coalesce into a single 512-byte free interval at 0x10100.
    alloc.free(b)
    alloc.free(c)
    merged = alloc.allocate(512, tag="merged")
    assert merged.base == 0x10100

    # Free a, then free merged and d -> coalesces and retracts high_water_address to base.
    alloc.free(a)
    alloc.free(merged)
    alloc.free(d)
    assert alloc.live_bytes == 0
    assert alloc.live_allocations == 0
    assert alloc.high_water_address == 0x10000
    assert alloc.peak_bytes == 1024

    # First-fit reuse splits larger holes cleanly.
    x = alloc.allocate(512, tag="x")
    y = alloc.allocate(256, tag="y")
    alloc.free(x)
    s1 = alloc.allocate(256, tag="s1")
    s2 = alloc.allocate(256, tag="s2")
    assert s1.base == 0x10000
    assert s2.base == 0x10100
    alloc.free(s1)
    alloc.free(s2)
    alloc.free(y)
    assert alloc.high_water_address == 0x10000


def test_allocator_capacity_and_ring_heap_limits():
    alloc = VirtualPlaceholderAllocator(
        alignment=512,
        capacity_bytes=1536,
        ring_heap_capacity_bytes=1024,
    )

    r1 = alloc.allocate(300, tag="ring1", ring_heap=True)  # aligned: 512
    assert alloc.live_bytes == 512
    assert alloc.ring_heap_live_bytes == 512

    r2 = alloc.allocate(512, tag="ring2", ring_heap=True)  # aligned: 512
    assert alloc.live_bytes == 1024
    assert alloc.ring_heap_live_bytes == 1024

    # Ring heap cap hit even though total capacity still has 512 bytes left.
    with pytest.raises(MemoryError, match="ring-heap capacity exceeded"):
        alloc.allocate(1, tag="ring3", ring_heap=True)

    # Regular allocation still fits in the remaining 512 bytes.
    g1 = alloc.allocate(400, tag="global1")
    assert alloc.live_bytes == 1536
    assert alloc.peak_bytes == 1536
    assert alloc.ring_heap_peak_bytes == 1024

    with pytest.raises(MemoryError, match=r"requested 512 bytes.*live 1536.*capacity 1536"):
        alloc.allocate(1, tag="overflow")

    alloc.free(r1)
    assert alloc.live_bytes == 1024
    assert alloc.ring_heap_live_bytes == 512
    r3 = alloc.allocate(512, tag="ring3", ring_heap=True)
    assert r3.base == r1.base
    alloc.free(r2)
    alloc.free(r3)
    alloc.free(g1)


def test_allocator_rejects_double_free_foreign_and_forged_buffers():
    alloc_a = VirtualPlaceholderAllocator(alignment=256, base_address=0x10000)
    alloc_b = VirtualPlaceholderAllocator(alignment=256, base_address=0x20000)

    buf_a = alloc_a.allocate(256, tag="a")
    buf_b = alloc_b.allocate(256, tag="b")
    forged = replace(buf_a)
    external = wrap_device_malloc(0x30000, 256, b"\xaa" * 8, 99)

    with pytest.raises(ValueError, match="does not belong"):
        alloc_a.free(buf_b)
    with pytest.raises(ValueError, match="does not belong"):
        alloc_a.free(external)
    with pytest.raises(ValueError, match="does not match"):
        alloc_a.free(forged)
    with pytest.raises(TypeError, match="Buffer"):
        alloc_a.free("not-a-buffer")  # type: ignore[arg-type]

    alloc_a.free(buf_a)
    assert buf_a.closed is True
    with pytest.raises(ValueError, match="released buffer"):
        buf_a.to_descriptor()
    with pytest.raises(ValueError, match="already freed"):
        alloc_a.free(buf_a)

    alloc_b.free(buf_b)


def test_allocator_free_rejects_mutated_descriptor_fields():
    alloc = VirtualPlaceholderAllocator(alignment=256, base_address=0x10000)
    buf = alloc.allocate(256, tag="checked")

    mutations = (
        ("access", AccessMode.READ),
        ("address_space", AddressSpace.HOST),
        ("body", (0x20000).to_bytes(8, "little")),
        ("body", b"short"),
        ("owner_worker_path_id", 7),
    )
    for field_name, bad_value in mutations:
        original = getattr(buf, field_name)
        setattr(buf, field_name, bad_value)
        try:
            with pytest.raises(ValueError, match="descriptor"):
                alloc.free(buf)
            assert buf.closed is False
            assert alloc.live_allocations == 1
        finally:
            setattr(buf, field_name, original)

    alloc.free(buf)
    assert buf.closed is True
    assert alloc.live_allocations == 0


def test_allocator_snapshot_reports_leaks_and_json_round_trip():
    alloc = VirtualPlaceholderAllocator(
        alignment=512,
        capacity_bytes=4096,
        ring_heap_capacity_bytes=2048,
    )
    b1 = alloc.allocate(100, tag="z_leak")
    b2 = alloc.allocate(600, tag="a_leak", ring_heap=True)
    b3 = alloc.allocate(200, tag="freed")
    alloc.free(b3)

    snap = alloc.snapshot()
    assert snap == {
        "alignment": 512,
        "capacity_bytes": 4096,
        "ring_heap_capacity_bytes": 2048,
        "live_bytes": 1536,
        "peak_bytes": 2048,
        "ring_heap_live_bytes": 1024,
        "ring_heap_peak_bytes": 1024,
        "total_allocations": 3,
        "total_frees": 1,
        "live_allocations": 2,
        "leaked_tags": ["a_leak", "z_leak"],
    }
    assert json.loads(json.dumps(snap, sort_keys=True)) == snap

    alloc.free(b1)
    alloc.free(b2)
    assert alloc.snapshot()["leaked_tags"] == []
    assert alloc.snapshot()["live_allocations"] == 0


def test_allocator_validation_errors():
    for bad_align in (0, -512, 300, 1000):
        with pytest.raises(ValueError, match="alignment"):
            VirtualPlaceholderAllocator(alignment=bad_align)
    with pytest.raises(TypeError, match="alignment"):
        VirtualPlaceholderAllocator(alignment=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="base_address"):
        VirtualPlaceholderAllocator(base_address=0)
    with pytest.raises(ValueError, match="aligned"):
        VirtualPlaceholderAllocator(alignment=512, base_address=0x1001)
    with pytest.raises(ValueError, match="overflows uint64"):
        VirtualPlaceholderAllocator(alignment=512, base_address=(1 << 64) - 512, capacity_bytes=1024)
    with pytest.raises(ValueError, match="capacity_bytes"):
        VirtualPlaceholderAllocator(capacity_bytes=0)
    with pytest.raises(ValueError, match="ring_heap_capacity_bytes"):
        VirtualPlaceholderAllocator(ring_heap_capacity_bytes=-1)
    with pytest.raises(TypeError, match="capacity_bytes"):
        VirtualPlaceholderAllocator(capacity_bytes=False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="owner_instance_id"):
        VirtualPlaceholderAllocator(owner_instance_id=b"\x00" * 8)
    with pytest.raises(ValueError, match="owner_instance_id"):
        VirtualPlaceholderAllocator(owner_instance_id=b"\x01\x02")
    with pytest.raises(ValueError, match="address_space"):
        VirtualPlaceholderAllocator(address_space="unknown")
    with pytest.raises(ValueError, match="backend_kind"):
        VirtualPlaceholderAllocator(backend_kind="posix_shm")
    with pytest.raises(ValueError, match="requires address_space='host'"):
        VirtualPlaceholderAllocator(address_space="device", backend_kind="fork_shm")
    with pytest.raises(ValueError, match="requires access='read'"):
        VirtualPlaceholderAllocator(address_space="host", backend_kind="fork_cow", access="readwrite")

    alloc = VirtualPlaceholderAllocator(alignment=512, base_address=(1 << 64) - 512)
    b1 = alloc.allocate(512)
    with pytest.raises(MemoryError, match="address space exhausted"):
        alloc.allocate(512)
    alloc.free(b1)

    with pytest.raises(TypeError, match="nbytes"):
        alloc.allocate(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nbytes"):
        alloc.allocate(0)
    with pytest.raises(TypeError, match="tag"):
        alloc.allocate(64, tag=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ring_heap"):
        alloc.allocate(64, ring_heap=1)  # type: ignore[arg-type]


def test_timeline_empty_state():
    tl = CausalTimeline()
    assert tl.now_ns == 0
    assert tl.events == ()
    assert tl.critical_path() == ()
    assert tl.lane_summary() == {}
    assert tl.overlap_ns("compute", "comm") == 0


def test_timeline_diamond_dag_overlap_and_wait_accounting():
    tl = CausalTimeline()
    root = tl.record("embed", lane="compute", duration_ns=100, task_id="root", phase="prefill")
    comm = tl.record("allgather", lane="comm", duration_ns=120, depends_on=[root], task_id="comm", phase="prefill")
    local = tl.record("mlp", lane="compute", duration_ns=60, depends_on=[root], task_id="local", phase="prefill")
    join = tl.record("out", lane="compute", duration_ns=40, depends_on=[comm, local], task_id="join", phase="decode")

    assert tl.now_ns == 260
    assert tl.critical_path() == ("root", "comm", "join")

    by_id = {e.task_id: e for e in tl.events}
    assert (by_id[root].start_ns, by_id[root].end_ns, by_id[root].wait_ns) == (0, 100, 0)
    assert by_id[root].critical_predecessor is None

    assert (by_id[comm].start_ns, by_id[comm].end_ns, by_id[comm].wait_ns) == (100, 220, 100)
    assert by_id[comm].critical_predecessor == "root"

    assert (by_id[local].start_ns, by_id[local].end_ns, by_id[local].wait_ns) == (100, 160, 0)
    assert by_id[local].critical_predecessor == "root"

    assert (by_id[join].start_ns, by_id[join].end_ns, by_id[join].wait_ns) == (220, 260, 60)
    assert by_id[join].critical_predecessor == "comm"

    # compute runs [100, 160] concurrently with comm [100, 220] -> 60 ns overlap.
    assert tl.overlap_ns("compute", "comm") == 60
    assert tl.overlap_ns("comm", "compute") == 60
    assert tl.overlap_ns("compute", "compute") == 200
    assert tl.overlap_ns("compute", "missing") == 0

    lanes = tl.lane_summary()
    assert lanes["compute"] == {
        "busy_ns": 200,
        "wait_ns": 60,
        "span_ns": 260,
        "utilization": pytest.approx(200 / 260),
        "task_count": 3,
    }
    assert lanes["comm"] == {
        "busy_ns": 120,
        "wait_ns": 100,
        "span_ns": 120,
        "utilization": pytest.approx(120 / 260),
        "task_count": 1,
    }


def test_timeline_critical_predecessor_tie_breaking():
    # Tie: dep_ready == lane_ready > 0 prefers the explicit dependency.
    tl_dep = CausalTimeline()
    tl_dep.record("a", lane="c0", duration_ns=100, task_id="a")
    tl_dep.record("b", lane="c1", duration_ns=100, task_id="b")
    tl_dep.record("c", lane="c0", duration_ns=50, depends_on=["b"], task_id="c")
    assert tl_dep.critical_path() == ("b", "c")

    # Lane-dominated: lane_ready > dep_ready chooses the previous lane task.
    tl_lane = CausalTimeline()
    tl_lane.record("a", lane="c0", duration_ns=100, task_id="a")
    tl_lane.record("b", lane="c1", duration_ns=40, task_id="b")
    tl_lane.record("c", lane="c0", duration_ns=50, depends_on=["b"], task_id="c")
    assert tl_lane.critical_path() == ("a", "c")


def test_timeline_zero_duration_markers_auto_ids_and_validation():
    tl = CausalTimeline()
    m0 = tl.record("start_marker", lane="ctrl", duration_ns=0, task_id="t0")
    t1 = tl.record("work", lane="compute", duration_ns=80, depends_on=[m0])
    m1 = tl.record("end_marker", lane="compute", duration_ns=0, depends_on=[t1])

    # Auto ID skipped already-claimed "t0".
    assert t1 == "t1"
    assert m1 == "t2"
    assert tl.now_ns == 80
    assert tl.critical_path() == ("t1",)
    assert tl.events[1].critical_predecessor is None
    assert tl.events[2].critical_predecessor == "t1"

    with pytest.raises(ValueError, match="duplicate task_id"):
        tl.record("dup", lane="compute", duration_ns=10, task_id="t0")
    with pytest.raises(ValueError, match="unknown dependency"):
        tl.record("bad_dep", lane="compute", duration_ns=10, depends_on=["nope"])
    with pytest.raises(TypeError, match="bare str"):
        tl.record("bad_seq", lane="compute", duration_ns=10, depends_on="t0")
    with pytest.raises(ValueError, match="name"):
        tl.record("", lane="compute", duration_ns=10)
    with pytest.raises(ValueError, match="lane"):
        tl.record("x", lane="", duration_ns=10)
    with pytest.raises(ValueError, match="duration_ns"):
        tl.record("x", lane="compute", duration_ns=-1)
    with pytest.raises(TypeError, match="duration_ns"):
        tl.record("x", lane="compute", duration_ns=True)  # type: ignore[arg-type]


def test_timeline_metadata_copy_reset_and_export_profile():
    alloc = VirtualPlaceholderAllocator(alignment=512, capacity_bytes=2048)
    buf = alloc.allocate(128, tag="kv")

    tl = CausalTimeline()
    meta = {"layer": 0}
    a = tl.record("attn", lane="compute", duration_ns=100, phase="prefill", metadata=meta)
    meta["layer"] = 999
    tl.record("reduce", lane="comm", duration_ns=40, depends_on=[a], phase="decode")

    profile_without_alloc = tl.export_timing_profile(step_name="step-0")
    assert profile_without_alloc["allocator"] is None
    assert profile_without_alloc["schema_version"] == 1
    assert profile_without_alloc["step_name"] == "step-0"
    assert profile_without_alloc["makespan_ns"] == 140
    assert profile_without_alloc["total_busy_ns"] == 140
    assert profile_without_alloc["total_wait_ns"] == 100
    assert profile_without_alloc["critical_path"] == ["t0", "t1"]
    assert profile_without_alloc["events"][0]["metadata"] == {"layer": 0}
    assert profile_without_alloc["phases"] == {
        "decode": {"task_count": 1, "start_ns": 100, "end_ns": 140, "makespan_ns": 40, "busy_ns": 40},
        "prefill": {"task_count": 1, "start_ns": 0, "end_ns": 100, "makespan_ns": 100, "busy_ns": 100},
    }

    profile_with_alloc = tl.export_timing_profile(allocator=alloc, step_name="step-0")
    assert profile_with_alloc["allocator"] == alloc.snapshot()
    serialized = json.dumps(profile_with_alloc, sort_keys=True)
    assert json.loads(serialized) == profile_with_alloc
    assert json.dumps(tl.export_timing_profile(allocator=alloc, step_name="step-0"), sort_keys=True) == serialized

    alloc.free(buf)
    tl.reset()
    assert tl.now_ns == 0
    assert tl.events == ()
    assert tl.critical_path() == ()
    assert tl.record("fresh", lane="compute", duration_ns=25) == "t0"


def test_timeline_metadata_deep_isolation_and_json_validation():
    tl = CausalTimeline()
    nested = {"shape": [1, 2], "flags": {"cached": False}}
    tl.record("attn", lane="compute", duration_ns=50, metadata=nested)

    # Mutating nested input objects after record() must not alter stored metadata.
    nested["shape"].append(3)
    nested["flags"]["cached"] = True
    assert tl.events[0].metadata == {"shape": [1, 2], "flags": {"cached": False}}

    # Mutating exported profile metadata must not alter stored metadata either.
    profile = tl.export_timing_profile()
    profile["events"][0]["metadata"]["shape"].append(99)
    profile["events"][0]["metadata"]["flags"]["cached"] = True
    assert tl.events[0].metadata == {"shape": [1, 2], "flags": {"cached": False}}

    # Non-JSON-serializable values, NaN/Inf, and non-string keys are rejected.
    with pytest.raises(TypeError):
        tl.record("bad_obj", lane="compute", duration_ns=10, metadata={"x": object()})
    with pytest.raises(ValueError, match="Out of range float"):
        tl.record("bad_nan", lane="compute", duration_ns=10, metadata={"x": float("nan")})
    with pytest.raises(ValueError, match="Out of range float"):
        tl.record("bad_inf", lane="compute", duration_ns=10, metadata={"x": float("inf")})
    with pytest.raises(TypeError, match="metadata keys must be str"):
        tl.record("bad_key", lane="compute", duration_ns=10, metadata={1: "a"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="metadata keys must be str"):
        tl.record("bad_nested_key", lane="compute", duration_ns=10, metadata={"outer": [{2: "b"}]})


def test_timeline_rejected_record_does_not_advance_auto_id():
    tl = CausalTimeline()
    with pytest.raises(ValueError, match="unknown dependency"):
        tl.record("missing_dep", lane="compute", duration_ns=10, depends_on=["missing"])
    with pytest.raises(TypeError, match="bare str"):
        tl.record("bare_dep", lane="compute", duration_ns=10, depends_on="t0")
    with pytest.raises(ValueError, match="Out of range float"):
        tl.record("bad_meta", lane="compute", duration_ns=10, metadata={"x": float("nan")})
    with pytest.raises(TypeError, match="metadata keys must be str"):
        tl.record("bad_key", lane="compute", duration_ns=10, metadata={1: "a"})  # type: ignore[dict-item]

    assert tl.record("first_valid", lane="compute", duration_ns=20) == "t0"
    assert tl.record("second_valid", lane="compute", duration_ns=30) == "t1"
