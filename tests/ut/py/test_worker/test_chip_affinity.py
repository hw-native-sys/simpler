# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host CPU and NUMA placement for local A5 HBG workers."""

from __future__ import annotations

import ctypes
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import Worker, WorkerSpec
from simpler import _chip_affinity as affinity


@pytest.fixture(autouse=True)
def _clear_device_mapping(monkeypatch):
    monkeypatch.delenv("ASCEND_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")


def _topology(monkeypatch, tmp_path, nodes, allowed=None, siblings=None, devices=None):
    root = tmp_path / "devices/system"
    siblings = siblings or {}
    cpus = set()
    for node, group in nodes.items():
        _write(root / f"node/node{node}/cpulist", ",".join(map(str, group)))
        for cpu in group:
            _write(root / f"cpu/cpu{cpu}/topology/thread_siblings_list", siblings.get(cpu, str(cpu)))
        cpus.update(group)
    monkeypatch.setattr(affinity, "_SYSTEM", root)
    if devices is None:
        monkeypatch.setattr(affinity, "_device_node", lambda device: None)
    else:
        _device_files(monkeypatch, tmp_path, devices)
    monkeypatch.setattr(affinity.sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: cpus if allowed is None else allowed, raising=False)
    return root


def _plan(devices):
    placements = affinity.plan_chip_affinity("a5", "host_build_graph", devices)
    assert all(placement.memory_node is None for placement in placements)
    return tuple(placement.cpus for placement in placements)


def _l3(root, *groups):
    for group in groups:
        for cpu in group:
            cache = root / f"cpu/cpu{cpu}/cache"
            _write(cache / "index3/level", "2")
            _write(cache / "index5/level", "3")
            _write(cache / "index5/type", "Unified")
            _write(cache / "index5/shared_cpu_list", ",".join(map(str, group)))


def test_ep8_restricted_to_two_of_four_nodes(monkeypatch, tmp_path):
    allowed = {*range(48, 96), *range(144, 192)}
    _topology(monkeypatch, tmp_path, {i: range(48 * i, 48 * i + 48) for i in range(4)}, allowed)
    masks = _plan([7, 5, 3, 1, 6, 4, 2, 0])
    assert masks == tuple(frozenset(range(i, i + 12)) for i in [48, 60, 72, 84, 144, 156, 168, 180])
    assert set().union(*masks) == allowed


def test_ep8_prefers_whole_l3_within_each_numa_mask(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {1: range(48, 96), 3: range(144, 192)})
    _l3(root, *(range(i, i + 8) for start in (48, 144) for i in range(start, start + 48, 8)))
    masks = _plan(range(8))
    assert masks == tuple(frozenset(range(i, i + 8)) for i in (48, 64, 72, 88, 144, 160, 168, 184))


@pytest.mark.parametrize("rank_count", [2, 4, 8, 16, 64])
def test_l3_locality_across_rank_counts(monkeypatch, tmp_path, rank_count):
    # Four NUMA nodes with six 8-core caches each. The device list is local to this Worker.
    root = _topology(monkeypatch, tmp_path, {n: range(n * 48, (n + 1) * 48) for n in range(4)})
    _l3(root, *(range(i, i + 8) for i in range(0, 192, 8)))
    masks = _plan(range(rank_count))
    assert len(masks) == rank_count
    width = 8 if rank_count <= 16 else 3
    assert {len(m) for m in masks} == {width}
    assert len(set().union(*masks)) == rank_count * width
    assert all(len({cpu // 48 for cpu in m}) == 1 for m in masks)
    caches = [{cpu // 8 for cpu in m} for m in masks]
    # At 64 local ranks a cache can fit only two independent triples.
    assert sum(len(c) == 1 for c in caches) == min(rank_count, 48)
    assert all(len(c) <= 2 for c in caches)


def test_l3_selects_largest_width_common_to_all_ranks(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(36)})
    # The two 18-core masks contain groups of 3, 5, 10 and 3, 5, 4, 6 cores respectively.
    _l3(root, range(3), range(3, 8), range(8, 18), range(18, 21), range(21, 26), range(26, 30), range(30, 36))
    assert _plan([0, 1]) == (frozenset(range(3, 8)), frozenset(range(21, 26)))


def test_l3_deterministic_choice_with_multiple_complete_groups(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(32), 1: range(32, 64)})
    _l3(root, *(range(i, i + 8) for i in range(0, 64, 8)))
    monkeypatch.setattr(affinity, "_device_node", lambda d: d % 2)
    plan = affinity.plan_chip_affinity("a5", "host_build_graph", [7, 2], bind_numa_memory=True)
    assert plan == (affinity.ChipAffinity(frozenset(range(32, 40)), 1), affinity.ChipAffinity(frozenset(range(8)), 0))


def test_l3_interleaved_cores_pack_full_slices_before_tails(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(24)})
    _l3(root, *(range(i, 24, 3) for i in range(3)))
    masks = _plan(range(8))
    assert len(masks) == 8 and all(len(mask) == 3 for mask in masks)
    assert set().union(*masks) == set(range(24))
    assert sorted(len({c % 3 for c in mask}) for mask in masks) == [1] * 6 + [2] * 2


def test_l3_repacking_preserves_device_numa_and_allowed_cpus(monkeypatch, tmp_path):
    allowed = {*range(16, 32), *range(48, 64)}
    root = _topology(monkeypatch, tmp_path, {0: range(32), 1: range(32, 64)}, allowed)
    _l3(root, *(range(i, i + 8) for i in (16, 24, 48, 56)))
    monkeypatch.setattr(affinity, "_device_node", lambda d: d % 2)
    devices = [5, 2, 3, 1, 4, 0]
    plan = affinity.plan_chip_affinity("a5", "host_build_graph", devices, bind_numa_memory=True)
    assert len(plan) == len(devices)
    assert len(set().union(*(p.cpus for p in plan))) == 24
    for device, placement in zip(devices, plan):
        assert placement.memory_node == device % 2
        assert len(placement.cpus) == 4 and placement.cpus <= allowed
        assert {cpu // 32 for cpu in placement.cpus} == {device % 2}
        assert len({cpu // 8 for cpu in placement.cpus}) == 1


def test_l3_half_share_is_eligible(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(12)})
    _l3(root, range(3), range(3, 9), range(9, 12))
    assert _plan([0, 1]) == (frozenset(range(3)), frozenset(range(9, 12)))


def test_l3_shared_by_ranks_with_disjoint_smt_cores(monkeypatch, tmp_path):
    # 16 local ranks across 12 caches. A rank may use one half of a cache.
    siblings = {i: f"{i % 96},{96 + i % 96}" for i in range(192)}
    root = _topology(monkeypatch, tmp_path, {0: range(192)}, siblings=siblings)
    _l3(root, *({j + k for j in range(i, i + 8) for k in (0, 96)} for i in range(0, 96, 8)))
    masks = _plan(range(16))
    assert len(masks) == 16
    assert len(set().union(*masks)) == 16 * 4 * 2
    for cpus in masks:
        assert len(cpus) == 8 and len({(c % 96) // 8 for c in cpus}) == 1
        assert all((c + 96) % 192 in cpus for c in cpus)


@pytest.mark.parametrize(("allowed_cpus", "cpus_with_l3"), [(24, 24), (32, 32), (32, 24)])
def test_unused_numa_node_does_not_disable_shared_l3(monkeypatch, tmp_path, allowed_cpus, cpus_with_l3):
    # Both ranks get 12 cores on node 0. Node 1 cannot offer that many.
    root = _topology(monkeypatch, tmp_path, {0: range(24), 1: range(24, 32)}, allowed=set(range(allowed_cpus)))
    _l3(root, *(range(i, i + 8) for i in range(0, cpus_with_l3, 8)))
    assert _plan([0, 1]) == (frozenset(range(8)), frozenset(range(16, 24)))


def test_l3_groups_nonconsecutive_cpus_and_keeps_smt(monkeypatch, tmp_path):
    siblings = {i: f"{i % 10},{i % 10 + 10}" for i in range(20)}
    root = _topology(monkeypatch, tmp_path, {2: range(20)}, siblings=siblings)
    groups = [{0, 2, 4, 10, 12, 14}, {5, 7, 9, 15, 17, 19}]
    _l3(root, *groups, {1, 3, 6, 8, 11, 13, 16, 18})
    assert _plan([0, 1]) == tuple(groups)


@pytest.mark.parametrize("fault", ["missing", "malformed", "overlap", "partial", "duplicate", "instruction"])
def test_unreliable_l3_keeps_all_numa_masks(monkeypatch, tmp_path, fault):
    root = _topology(monkeypatch, tmp_path, {0: range(12)})
    _l3(root, range(4), range(4, 8), range(8, 12))
    cache = root / "cpu/cpu11/cache/index5"
    if fault == "missing":
        (cache / "shared_cpu_list").unlink()
    elif fault == "malformed":
        _write(cache / "shared_cpu_list", "8-")
    elif fault == "overlap":
        _write(root / "cpu/cpu7/cache/index5/shared_cpu_list", "4-8")
    elif fault == "partial":
        for cpu in range(8, 12):
            _write(root / f"cpu/cpu{cpu}/cache/index5/shared_cpu_list", "8-12")
    elif fault == "duplicate":
        _write(cache.parent / "index6/level", "3")
        _write(cache.parent / "index6/type", "Unified")
        _write(cache.parent / "index6/shared_cpu_list", "8-11")
    else:
        _write(cache / "type", "Instruction")
    assert _plan([0, 1]) == (frozenset(range(6)), frozenset(range(6, 12)))


@pytest.mark.parametrize(
    "groups",
    [
        (range(4), range(4, 7), range(7, 12)),  # Unequal physical core counts.
        (range(4), range(4, 12)),  # Only one rank can host an entire L3.
    ],
)
def test_l3_keeps_balanced_capacity(monkeypatch, tmp_path, groups):
    root = _topology(monkeypatch, tmp_path, {0: range(12)})
    _l3(root, *groups)
    assert _plan([0, 1]) == (frozenset(range(6)), frozenset(range(6, 12)))


def test_l3_minimum_counts_physical_cores(monkeypatch, tmp_path):
    siblings = {i: f"{i % 6},{i % 6 + 6}" for i in range(12)}
    root = _topology(monkeypatch, tmp_path, {0: range(12)}, siblings=siblings)
    _l3(root, {0, 1, 6, 7}, {2, 3, 8, 9}, {4, 5, 10, 11})
    assert _plan([0, 1]) == ({0, 1, 2, 6, 7, 8}, {3, 4, 5, 9, 10, 11})


def test_l3_must_not_separate_siblings(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(14)}, siblings={0: "0,6", 6: "0,6", 7: "7,13", 13: "7,13"})
    _l3(root, range(5), range(5, 9), range(9, 14))
    assert _plan([0, 1]) == (frozenset(range(7)), frozenset(range(7, 14)))


def test_single_chip_memory_binding_uses_allowed_cores(monkeypatch, tmp_path):
    allowed = {8, 9, 11, 12}
    _topology(monkeypatch, tmp_path, {0: range(8), 3: range(8, 16)}, allowed)
    with monkeypatch.context() as default:
        default.setattr(os, "sched_getaffinity", lambda pid: pytest.fail("unexpected affinity read"))
        assert not _plan([5])
    placements = affinity.plan_chip_affinity("a5", "host_build_graph", [5], bind_numa_memory=True)
    assert placements == (affinity.ChipAffinity(frozenset(allowed), memory_node=3),)


def test_device_order_and_nearest_allowed_node(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(8), 1: range(8, 16), 3: range(16, 24)}, set(range(8, 24)))
    _write(root / "node/node0/distance", "10 24 13")
    monkeypatch.setattr(affinity, "_device_node", {43: 0, 10: 1, 20: 3, 60: None}.get)
    devices = [60, 43, 10, 20]
    masks = _plan(devices)
    assert [min(group) // 8 for group in masks] == [1, 2, 1, 2]
    assert all(len(group) == 4 for group in masks)
    assert len(set().union(*masks)) == 16
    placements = affinity.plan_chip_affinity("a5", "host_build_graph", devices, bind_numa_memory=True)
    assert tuple(placement.cpus for placement in placements) == masks
    assert [placement.memory_node for placement in placements] == [1, 3, 1, 3]


@pytest.mark.parametrize("homes", [(0, 0, 1), (0, 1, 0), (1, 0, 0)])
def test_overflow_cannot_claim_another_ranks_local_slot(monkeypatch, tmp_path, homes):
    root = _topology(monkeypatch, tmp_path, {n: range(4 * n, 4 * n + 4) for n in range(3)})
    _write(root / "node/node0/distance", "10 15 25")
    monkeypatch.setattr(affinity, "_device_node", dict(enumerate(homes)).get)
    masks = _plan([0, 1, 2])
    destinations = [min(group) // 4 for group in masks]
    assert destinations[homes.index(0)] == 0
    assert destinations[homes.index(1)] == 1
    assert sorted(destinations) == [0, 1, 2]
    assert all(len(group) == 4 for group in masks)
    assert len(set().union(*masks)) == 12


def test_unequal_nodes_and_remainder(monkeypatch, tmp_path):
    _topology(monkeypatch, tmp_path, {0: range(7), 2: range(8, 22)})
    masks = _plan([6, 2, 4, 7, 9, 0])
    assert [len(group) for group in masks] == [4, 3, 4, 4, 3, 3]
    assert set().union(*masks) == {*range(7), *range(8, 22)}


def test_never_split_smt_siblings_or_expand_mask(monkeypatch, tmp_path):
    siblings = {i: f"{i % 8},{i % 8 + 8}" for i in range(16)}
    allowed = set(range(1, 15))
    _topology(monkeypatch, tmp_path, {3: range(16)}, allowed, siblings)
    masks = _plan([21, 6])
    assert len(masks) == 2
    assert not masks[0] & masks[1]
    assert masks[0] | masks[1] == allowed
    for i in range(1, 7):
        assert (i in masks[0]) == (i + 8 in masks[0])


def test_too_few_physical_cores_keep_shared_mask(monkeypatch, tmp_path):
    siblings = {i: f"{i % 4},{i % 4 + 4}" for i in range(8)}
    _topology(monkeypatch, tmp_path, {0: range(8)}, siblings=siblings)
    assert not _plan([0, 1])


@pytest.mark.parametrize("fault", ["empty", "overlap", "malformed", "missing"])
def test_inconsistent_topology_keeps_shared_mask(monkeypatch, tmp_path, fault):
    root = _topology(monkeypatch, tmp_path, {0: range(8), 1: range(8, 16)})
    path = root / "node/node1/cpulist"
    if fault == "missing":
        path.unlink()
    else:
        path.write_text({"empty": "", "overlap": "7-15", "malformed": "8-12,13-"}[fault])
    assert not _plan([0, 1])


@pytest.mark.parametrize(
    ("system", "platform", "runtime", "ids"),
    [
        ("darwin", "a5", "host_build_graph", [1, 2]),
        ("linux", "a5sim", "host_build_graph", [1, 2]),
        ("linux", "a2a3", "host_build_graph", [1, 2]),
        ("linux", "a5", "tensormap_and_ringbuffer", [0, 1]),
        ("linux", "a5", "host_build_graph", []),
    ],
)
def test_other_paths_skip_discovery(monkeypatch, system, platform, runtime, ids):
    monkeypatch.setattr(affinity.sys, "platform", system)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: pytest.fail("unexpected affinity read"), raising=False)
    assert not affinity.plan_chip_affinity(platform, runtime, ids)
    assert not affinity.plan_chip_affinity(platform, runtime, ids, bind_numa_memory=True)


def test_denied_or_narrowed_mask_is_nonfatal(monkeypatch):
    applied = []

    def deny(pid, mask):
        applied.append((pid, mask))
        raise PermissionError

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 3, 5, 7}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", deny, raising=False)
    memory = Mock()
    monkeypatch.setattr(affinity, "_bind_numa_memory", memory)
    affinity.bind_chip_affinity(affinity.ChipAffinity(frozenset({1, 2, 3}), memory_node=0))
    assert not applied
    affinity.bind_chip_affinity(affinity.ChipAffinity(frozenset({1, 3, 5}), memory_node=0))
    assert applied == [(0, {1, 3, 5})]
    memory.assert_not_called()


def test_kernel_narrowed_cpu_mask_skips_memory_binding(monkeypatch):
    cpus = frozenset({1, 3, 5})
    bind = Mock()
    memory = Mock()
    monkeypatch.setattr(os, "sched_getaffinity", Mock(side_effect=[{1, 3, 5, 7}, {1, 3}]), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", bind, raising=False)
    monkeypatch.setattr(affinity, "_bind_numa_memory", memory)
    affinity.bind_chip_affinity(affinity.ChipAffinity(cpus, memory_node=3))
    bind.assert_called_once_with(0, cpus)
    memory.assert_not_called()


@pytest.mark.parametrize("node", [0, 63, 64, 130])
def test_bind_memory_selects_one_node_even_at_word_boundaries(monkeypatch, node):
    numa = Mock()
    numa.get_mempolicy.return_value = 0
    numa.set_mempolicy.return_value = 0
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=numa))
    affinity._bind_numa_memory(node)
    mode, mask, maxnode = numa.set_mempolicy.call_args.args
    assert mode == 2  # MPOL_BIND without automatic balancing
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    assert maxnode == len(mask) * bits + 1
    assert sum(value << (i * bits) for i, value in enumerate(mask)) == 1 << node


@pytest.mark.parametrize("inherited", [1, 2, 3, 4])
def test_explicit_memory_policy_takes_precedence(monkeypatch, inherited):
    def get_policy(mode, *_args):
        ctypes.cast(mode, ctypes.POINTER(ctypes.c_int))[0] = inherited
        return 0

    numa = Mock()
    numa.get_mempolicy.side_effect = get_policy
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=numa))
    affinity._bind_numa_memory(0)
    numa.set_mempolicy.assert_not_called()


@pytest.mark.parametrize("failure", ["load", "get", "set"])
def test_unavailable_memory_binding_keeps_cpu_placement(monkeypatch, failure, caplog):
    numa = Mock()
    numa.get_mempolicy.return_value = -1 if failure == "get" else 0
    numa.set_mempolicy.return_value = -1
    monkeypatch.setattr(ctypes, "CDLL", Mock(side_effect=OSError if failure == "load" else None, return_value=numa))
    cpus = frozenset({1, 2, 3})
    bind = Mock()
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: cpus, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", bind, raising=False)
    affinity.bind_chip_affinity(affinity.ChipAffinity(cpus, memory_node=0))
    bind.assert_called_once_with(0, cpus)
    assert numa.set_mempolicy.called == (failure == "set")
    assert "NUMA node 0" in caplog.text


def _device_files(monkeypatch, tmp_path, devices):
    for device, node in devices.items():
        _write(tmp_path / f"sys/dev/char/99:{device}/device/numa_node", node)
    device_files = {tmp_path / f"dev/davinci{device}": device for device in devices}
    real_stat = Path.stat

    def mock_stat(path, *args, **kwargs):
        if path in device_files:
            return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(99, device_files[path]))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", mock_stat)
    monkeypatch.setattr(affinity, "Path", lambda path: tmp_path / path.lstrip("/"))


@pytest.mark.parametrize(("hint", "expected"), [("3", 3), ("-1", None), ("invalid", None)])
def test_kernel_char_device_numa_hint(monkeypatch, tmp_path, hint, expected):
    _device_files(monkeypatch, tmp_path, {23: hint})
    assert affinity._device_node(23) == expected
    assert affinity._device_node(31) is None


@pytest.mark.parametrize("visible", ["1,0", " 1 ,, 0 "])
def test_device_node_follows_visible_order(monkeypatch, tmp_path, visible):
    _device_files(monkeypatch, tmp_path, {0: "2", 1: "5"})
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    assert affinity._device_node(0) == 5
    assert affinity._device_node(1) == 2


@pytest.mark.parametrize(
    ("visible", "container", "logical"),
    [("1,0x", "", 0), ("1,2147483648", "", 0), ("1", "", 1), ("1,0", "7,6", 0), ("", "7,6", 1)],
)
def test_unresolved_device_mapping_does_not_guess(monkeypatch, tmp_path, visible, container, logical):
    _device_files(monkeypatch, tmp_path, {0: "2", 1: "5"})
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", container)
    assert affinity._device_node(logical) is None


def test_memory_binding_requires_bool():
    with pytest.raises(TypeError, match="bind_numa_memory"):
        Worker(WorkerSpec(2, device_id=0), bind_numa_memory="false")


def test_spec_propagates_memory_binding_to_local_device_parent():
    stage = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
    spec = WorkerSpec(4, children=[stage])
    with Worker(spec, platform="a5", runtime="host_build_graph", bind_numa_memory=True) as root:
        assert root._next_level_workers[0]._config["bind_numa_memory"] is True


@pytest.mark.parametrize("options", [{}, {"bind_numa_memory": True}], ids=["default", "bind-memory"])
def test_local_children_apply_their_affinity_before_runtime_init(monkeypatch, tmp_path, options):
    from simpler import worker as worker_module  # noqa: PLC0415

    from simpler_setup.runtime_builder import RuntimeBinaries  # noqa: PLC0415

    from ._harness import install_fake_chip  # noqa: PLC0415

    install_fake_chip(monkeypatch)
    bins = RuntimeBinaries(
        host_path=tmp_path / "host.so", aicpu_path=tmp_path / "aicpu.so", aicore_path=tmp_path / "core.o"
    )
    # A real A5 builder needs the toolkit before it ever gets to get_binaries().
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.setattr(
        "simpler_setup.runtime_builder.RuntimeBuilder", lambda _platform: Mock(get_binaries=Mock(return_value=bins))
    )
    # CPU placement must follow driver devices 2 and 0, while initialization
    # must still receive the original logical indices 5 and 1.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,0,4,1,5,2")
    root = _topology(monkeypatch, tmp_path, {0: range(6), 2: range(6, 12)}, devices={2: "2", 0: "0"})
    _l3(root, range(4), range(4, 6), range(6, 8), range(8, 12))
    selected = []
    memory_nodes = []

    def bind(pid, mask):
        assert pid == 0
        selected.extend(sorted(mask))

    def bind_memory(node):
        assert selected
        memory_nodes.append(node)

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(selected or range(12)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", bind, raising=False)
    monkeypatch.setattr(affinity, "_bind_numa_memory", bind_memory)
    original_init = worker_module._initialize_chip_runtime

    def observed_init(chip, device, binaries, **kwargs):
        (tmp_path / f"chip-{device}").write_text(str((selected, memory_nodes)))
        return original_init(chip, device, binaries, **kwargs)

    monkeypatch.setattr(worker_module, "_initialize_chip_runtime", observed_init)
    worker = worker_module.Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=i) for i in [5, 1]]),
        transport="mailbox",
        platform="a5",
        runtime="host_build_graph",
        **options,
    )
    try:
        worker.init()
        assert (tmp_path / "chip-5").read_text() == str(([8, 9, 10, 11], [2] if options else []))
        assert (tmp_path / "chip-1").read_text() == str(([0, 1, 2, 3], [0] if options else []))
        assert not selected
        assert not memory_nodes
    finally:
        worker.close()
