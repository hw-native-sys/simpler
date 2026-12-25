# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host CPU assignment for local multi-chip A5 HBG workers."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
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
    return affinity.plan_chip_cpus("a5", "host_build_graph", devices)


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
        (range(3), range(3, 9), range(9, 12)),  # Half of each rank's cores.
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


def test_device_order_and_nearest_allowed_node(monkeypatch, tmp_path):
    root = _topology(monkeypatch, tmp_path, {0: range(8), 1: range(8, 16), 3: range(16, 24)}, set(range(8, 24)))
    _write(root / "node/node0/distance", "10 24 13")
    monkeypatch.setattr(affinity, "_device_node", {43: 0, 10: 1, 20: 3, 60: None}.get)
    masks = _plan([60, 43, 10, 20])
    assert [min(group) // 8 for group in masks] == [1, 2, 1, 2]
    assert all(len(group) == 4 for group in masks)
    assert len(set().union(*masks)) == 16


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
    ("platform", "runtime", "ids"),
    [
        ("a5sim", "host_build_graph", [1, 2]),
        ("a2a3", "host_build_graph", [1, 2]),
        ("a5", "tensormap_and_ringbuffer", [0, 1]),
        ("a5", "host_build_graph", [1]),
        ("a5", "host_build_graph", []),
    ],
)
def test_other_paths_skip_discovery(monkeypatch, platform, runtime, ids):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: pytest.fail("unexpected affinity read"), raising=False)
    assert not affinity.plan_chip_cpus(platform, runtime, ids)


def test_denied_or_narrowed_mask_is_nonfatal(monkeypatch):
    applied = []

    def deny(pid, mask):
        applied.append((pid, mask))
        raise PermissionError

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 3, 5, 7}, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", deny, raising=False)
    affinity.bind_chip_cpus(frozenset({1, 2, 3}))
    assert not applied
    affinity.bind_chip_cpus(frozenset({1, 3, 5}))
    assert applied == [(0, {1, 3, 5})]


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


def test_local_children_apply_their_masks_before_runtime_init(monkeypatch, tmp_path):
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

    def bind(pid, mask):
        assert pid == 0
        selected.extend(sorted(mask))

    monkeypatch.setattr(os, "sched_setaffinity", bind, raising=False)
    original_init = worker_module._initialize_chip_runtime

    def observed_init(chip, device, binaries, **kwargs):
        (tmp_path / f"chip-{device}").write_text(str(selected))
        return original_init(chip, device, binaries, **kwargs)

    monkeypatch.setattr(worker_module, "_initialize_chip_runtime", observed_init)
    worker = worker_module.Worker(
        worker_module.WorkerSpec(3, children=[worker_module.WorkerSpec(2, device_id=i) for i in [5, 1]]),
        transport="mailbox",
        platform="a5",
        runtime="host_build_graph",
    )
    try:
        worker.init()
        assert (tmp_path / "chip-5").read_text() == "[8, 9, 10, 11]"
        assert (tmp_path / "chip-1").read_text() == "[0, 1, 2, 3]"
        assert not selected
    finally:
        worker.close()
