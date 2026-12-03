# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Write one KV page on one simulated device and consume it on another."""

import argparse
import json
import os
import tempfile
from array import array
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup import environment
from tests.st.wse.host_build_graph.scene_helpers import build_callable

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]
KV_OFFSET = 4096
WORDS = 1024
KV_BYTES = WORDS * 4


def hardware_spec():
    config = environment.PROJECT_ROOT / "src/wse/platform/config/default_simulation.json"
    return json.loads(config.read_text())["hardware"]


def shared_devices():
    width = hardware_spec()["devices_per_gm_domain"]
    if width == 1:
        pytest.skip("This WSE configuration has only one device per GM domain")
    return width + 1, width


def make_worker(platform, devices):
    return Worker(level=3, platform=platform, runtime="host_build_graph", device_ids=list(devices), num_sub_workers=0)


def run_case(output, devices, platform="wsesim"):
    output.mkdir(parents=True, exist_ok=True)
    signature = [D.IN, D.OUT]
    chip_callable = build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [*signature, D.SCALAR],
        [("write_kv.cpp", signature), ("read_kv.cpp", signature)],
    )
    hardware = hardware_spec()
    width = hardware["devices_per_gm_domain"]
    domains = [device // width for device in devices]
    shared = domains[0] == domains[1]
    seeds = (17, 7001)
    worker = make_worker(platform, devices)
    handle = worker.register(chip_callable)
    try:
        worker.init()
        kv = [worker.get_base_addr(memory="global", worker_id=i) + KV_OFFSET for i in range(2)]
        assert kv[0].identity != kv[1].identity
        local = [worker.get_base_addr(coreid=2, worker_id=i) for i in range(2)]
        staging = worker.create_buffer(KV_BYTES)
        config = CallConfig()
        config.enable_chip_swimlane = 1
        config.output_prefix = str(output)

        def run_kernel(rank, func_id, source, count, destination):
            args = TaskArgs()
            args.add_tensor(source.tensor(shapes=(count,), dtype=DataType.INT32), TensorArgType.INPUT)
            args.add_tensor(destination.tensor(shapes=(WORDS,), dtype=DataType.INT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(func_id)

            def submit(orch, _args, _config):
                orch.submit_next_level(handle, args, config, worker=rank)

            worker.submit(submit).wait(timeout=120)

        # Complete all producers first. Only a four-byte seed is uploaded for each.
        for rank in [0] if shared else [0, 1]:
            seed = worker.create_buffer(4)
            seed.shm.buf[:] = array("i", [seeds[rank]]).tobytes()
            worker.copy_to(local[rank], seed)
            worker.release_buffer(seed)
            run_kernel(rank, 0, local[rank], 1, kv[rank])

        # Reads occur after both writes in the boundary case, catching accidental aliasing.
        for rank in [1] if shared else [0, 1]:
            run_kernel(rank, 1, kv[rank], WORDS, local[rank])
            worker.copy_from(staging, local[rank])
            seed_value = seeds[0] if shared else seeds[rank]
            actual = array("i", bytes(staging.shm.buf))
            assert actual.tolist() == [seed_value + 3 * i + 1 for i in range(WORDS)]
        worker.release_buffer(staging)
        layouts = [json.loads(path.read_text()) for path in output.rglob("wse_sram.json")]
        gm_bytes = hardware["global_memory_bytes"]
        assert {
            (layout["device_id"], layout["global_memory"]["gm_domain_id"], layout["global_memory"]["bytes"])
            for layout in layouts
        } == {(device, domain, gm_bytes) for device, domain in zip(devices, domains, strict=True)}
        private_bytes = sum(core["capacity"] for core in layouts[0]["cores"]) + layouts[0]["sync_memory"]["bytes"]
        committed = [worker.committed_device_memory(worker_id=i) for i in range(2)]
        for rank, device in enumerate(devices):
            members = [member for member in devices if member // width == domains[rank]]
            assert committed[rank] == private_bytes + (gm_bytes if device == min(members) else 0)
    finally:
        worker.close()

    regions = [
        {
            "name": "KV",
            "kind": "kv_cache",
            "memory": "global",
            "gm_domain_id": domain,
            "offset": KV_OFFSET,
            "bytes": KV_BYTES,
        }
        for domain in sorted(set(domains))
    ]
    (output / "memory_annotations.json").write_text(json.dumps({"regions": regions}, indent=2) + "\n")


def verify_report(output, devices):
    hardware = hardware_spec()
    width = hardware["devices_per_gm_domain"]
    layout = json.loads((output / "wse_gm_layout.json").read_text())
    windows = [json.loads(path.read_text())["global_memory"] for path in output.rglob("wse_sram.json")]
    assert windows
    window_capacity = hardware["global_memory_bytes"]
    assert all(window["bytes"] == window_capacity for window in windows)
    domains = {domain["gm_domain_id"]: domain for domain in layout["domains"]}
    assert len(layout["domains"]) == len(domains)
    assert domains.keys() == {device // width for device in devices}
    for index, domain in domains.items():
        members = [device for device in devices if device // width == index]
        assert sorted(domain["device_ids"]) == sorted(members)
        assert domain["declared_bytes"] == KV_BYTES
        assert domain["capacity_bytes"] == window_capacity
        assert domain["regions"] == [{"name": "KV", "kind": "kv_cache", "offset": KV_OFFSET, "bytes": KV_BYTES}]
        rows = domain["traffic"]
        for row in rows:
            assert (row["core_id"], row["pe_id"]) == (2, 2)
            for operation in ("read", "write"):
                expected = [[KV_OFFSET, KV_OFFSET + KV_BYTES]] if row[f"{operation}_bytes"] else []
                assert row[f"{operation}_ranges"] == expected
        assert {row["device_id"]: (row["read_bytes"], row["write_bytes"]) for row in rows} == {
            device: (
                KV_BYTES if len(members) == 1 or device == devices[1] else 0,
                KV_BYTES if len(members) == 1 or device == devices[0] else 0,
            )
            for device in members
        }


@pytest.mark.parametrize("same_domain", [True, False], ids=["reversed-shared-kv", "domain-boundary"])
def test_kv_across_devices(tmp_path, same_domain, st_platform):
    width = hardware_spec()["devices_per_gm_domain"]
    devices = shared_devices() if same_domain else (width - 1, width)
    run_case(tmp_path, devices, st_platform)


def test_shared_domain_is_private_to_each_worker(st_platform):
    devices = shared_devices()
    with make_worker(st_platform, devices) as first, make_worker(st_platform, devices) as second:
        first.init()
        second.init()
        staged = []
        for worker, pattern in ((first, b"one!"), (second, b"two!")):
            host = worker.create_buffer(4)
            host.shm.buf[:] = pattern
            worker.copy_to(worker.get_base_addr(memory="global", worker_id=0) + KV_OFFSET, host)
            staged.append((worker, host, pattern))
        for worker, host, expected in staged:
            host.shm.buf[:] = bytes(4)
            worker.copy_from(host, worker.get_base_addr(memory="global", worker_id=1) + KV_OFFSET)
            assert bytes(host.shm.buf) == expected
            worker.release_buffer(host)


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="requires Linux process mappings")
def test_overlapping_fork_does_not_retain_another_workers_gm(monkeypatch, st_platform):
    fork = os.fork
    with make_worker(st_platform, [0]) as other:

        def fork_with_other_worker_ready():
            # Fork the unrelated child while the first Worker still owns its startup resources.
            monkeypatch.setattr(os, "fork", fork)
            other.init()
            return fork()

        with make_worker(st_platform, [0]) as first:
            monkeypatch.setattr(os, "fork", fork_with_other_worker_ready)
            first.init()
            gm = first.get_base_addr(memory="global", worker_id=0)
            gm_identity = mapped_file_identity(first._chip_pids[0], gm.base)

        for entry in Path(f"/proc/{other._chip_pids[0]}/fd").iterdir():
            try:
                info = entry.stat()
            except FileNotFoundError:
                continue
            assert (info.st_dev, info.st_ino) != gm_identity, f"unrelated child retained GM via {entry}"


def mapped_file_identity(pid, address):
    for row in Path(f"/proc/{pid}/maps").read_text().splitlines():
        bounds, _, _, dev, inode, *_ = row.split()
        begin, end = (int(part, 16) for part in bounds.split("-"))
        if begin <= address < end:
            assert int(inode) != 0, "shared GM must have a file backing"
            return os.makedev(*(int(part, 16) for part in dev.split(":"))), int(inode)
    pytest.fail(f"no mapping at the global memory address {address:#x}")


@pytest.mark.parametrize("failure", ["second-fork", "missing-group-directory"])
def test_startup_failure_releases_domains(tmp_path, monkeypatch, st_platform, failure):
    fork = os.fork
    children = []
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def faulty_fork():
        if failure == "second-fork" and children:
            raise OSError("injected second child launch failure")
        if failure == "missing-group-directory" and not children:
            (directory,) = tmp_path.iterdir()
            directory.rmdir()
        pid = fork()
        if pid:
            children.append(pid)
        return pid

    width = hardware_spec()["devices_per_gm_domain"]
    devices = (width - 1, width)
    with make_worker(st_platform, devices) as failed, monkeypatch.context() as patch:
        patch.setattr(os, "fork", faulty_fork)
        if failure == "second-fork":
            with pytest.raises(OSError, match="second child launch failure"):
                failed.init()
        else:
            errors = (f"WSE device {device}, GM domain {device // width}" for device in devices)
            with pytest.raises(RuntimeError, match="|".join(errors)):
                failed.init()
        assert children
        for child in children:
            with pytest.raises(ChildProcessError):
                os.waitpid(child, os.WNOHANG)
        assert not list(tmp_path.iterdir())

    with make_worker(st_platform, devices) as fresh:
        fresh.init()
        assert not list(tmp_path.iterdir())
        for rank in (0, 1):
            assert fresh.get_base_addr(memory="global", worker_id=rank).nbytes > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--devices", type=int, nargs=2, default=(0, 1))
    parser.add_argument("--verify-report", action="store_true")
    options = parser.parse_args()
    if options.verify_report:
        verify_report(options.output, options.devices)
    else:
        run_case(options.output, options.devices)
