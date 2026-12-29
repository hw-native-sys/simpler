# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read shared and peer GM pages with ordinary TLOADs on the consuming Device."""

import argparse
import json
import os
import tempfile
from array import array
from pathlib import Path

import pytest
from simpler import WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup import environment
from simpler_setup.tools.wse import traffic_bytes
from tests.st.wse.host_build_graph.scene_helpers import build_callable, requested_chip_level

pytestmark = [pytest.mark.platforms(["wsesim"]), pytest.mark.runtime("host_build_graph")]
KV_OFFSET = 4096
WORDS = 1024
KV_BYTES = WORDS * 4


def hardware_spec():
    config = environment.PROJECT_ROOT / "src/wse/platform/config/default_simulation.json"
    return json.loads(config.read_text())["hardware"]


@pytest.fixture
def shared_devices(shared_domain_profile, st_device_ids):
    assert shared_domain_profile["hardware"]["devices_per_gm_domain"] == len(st_device_ids)
    return st_device_ids[1], st_device_ids[0]


def make_worker(platform, devices):
    return Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=platform,
        runtime="host_build_graph",
    )


def build_reader(platform, kernel="read_kv.cpp", *, bound=False):
    return build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "read_bound_orch.cpp" if bound else "read_orch.cpp",
        [D.IN, D.IN, D.OUT] if bound else [D.IN, D.OUT, D.SCALAR, D.SCALAR],
        [(kernel, [D.IN, D.IN, D.OUT])],
    )


def kernel_args(source, source_words, destination, result_words, *scalars):
    args = TaskArgs()
    args.add_tensor(source.tensor(shapes=(source_words,), dtype=DataType.INT32), TensorArgType.INPUT)
    args.add_tensor(destination.tensor(shapes=(result_words,), dtype=DataType.INT32), TensorArgType.OUTPUT_EXISTING)
    for scalar in scalars:
        args.add_scalar(scalar)
    return args


def submit_kernel(worker, rank, handle, source, source_words, destination, result_words, config, *scalars):
    args = kernel_args(source, source_words, destination, result_words, *scalars)

    def submit(orch, _args, _config):
        orch.submit_next_level(handle, args, config, worker=rank)

    worker.submit(worker.register(submit, kind="orch")).wait(timeout=120)


def run_case(output, devices, platform="wsesim", *, chip_level=1, hardware=None):
    output.mkdir(parents=True, exist_ok=True)
    writer = build_callable(
        platform,
        Path(__file__).parent / "kernels",
        "orchestration.cpp",
        [D.IN, D.OUT],
        [("write_kv.cpp", [D.IN, D.OUT])],
    )
    if hardware is None:
        hardware = hardware_spec()
    width = hardware["devices_per_gm_domain"]
    domains = [device // width for device in devices]
    shared = domains[0] == domains[1]
    seeds = (17, 7001)
    worker = make_worker(platform, devices)
    write = worker.register(writer)
    read = worker.register(build_reader(platform, bound=True))
    try:
        worker.init()
        memory = [worker.device_memory(worker_id=rank) for rank in range(2)]
        kv = [chip.get_base_addr(memory="global") + KV_OFFSET for chip in memory]
        assert (kv[0].identity == kv[1].identity) == shared
        local = [chip.get_base_addr(coreid=2) for chip in memory]
        result_words = WORDS if shared else 2 * WORDS
        staging = worker.create_buffer(result_words * 4)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(output)

        # Complete all producers first. Only a four-byte seed is uploaded for each.
        for rank in [0] if shared else [0, 1]:
            seed = worker.create_buffer(4)
            seed.shm.buf[:] = array("i", [seeds[rank]]).tobytes()
            worker.copy_to(local[rank], seed)
            worker.release_buffer(seed)
            submit_kernel(worker, rank, write, local[rank], 1, kv[rank], WORDS, config)

        # The second device consumes the first domain's KV and, across the boundary, its own distinct KV.
        def consume(orch, _args, _config):
            source = kv[1].tensor(shapes=(WORDS,), dtype=DataType.INT32)
            if not shared:
                grant = orch.allocate_domain(
                    name="published-kv",
                    members=[0, 1],
                    bindings={
                        "kv": {"source": kv[0].tensor(shapes=(WORDS,), dtype=DataType.INT32), "reader_ranks": [1]}
                    },
                )
                source = grant.member(1).buffers["kv"].tensor(shapes=(WORDS,), dtype=DataType.INT32)
            args = TaskArgs()
            args.add_tensor(source, TensorArgType.INPUT)
            args.add_tensor(kv[1].tensor(shapes=(WORDS,), dtype=DataType.INT32), TensorArgType.INPUT)
            args.add_tensor(
                local[1].tensor(shapes=(result_words,), dtype=DataType.INT32), TensorArgType.OUTPUT_EXISTING
            )
            orch.submit_next_level(read, args, config, worker=1)

        worker.submit(worker.register(consume, kind="orch")).wait(timeout=120)
        worker.copy_from(staging, local[1])
        expected = [seed + 3 * i for seed in (seeds[:1] if shared else seeds) for i in range(WORDS)]
        assert array("i", bytes(staging.shm.buf)).tolist() == expected
        worker.release_buffer(staging)
        gm_bytes = hardware["global_memory_bytes"]
        assert all(chip.get_base_addr(memory="global").nbytes == gm_bytes for chip in memory)
        if chip_level:
            layouts = [json.loads(path.read_text()) for path in output.rglob("wse_sram.json")]
            assert {
                (layout["device_id"], layout["global_memory"]["gm_domain_id"], layout["global_memory"]["bytes"])
                for layout in layouts
            } == {(device, domain, gm_bytes) for device, domain in zip(devices, domains, strict=True)}
        capacities = hardware["sram_bytes_per_core"]
        local_bytes = capacities * hardware["core_count"] if isinstance(capacities, int) else sum(capacities)
        batcher_bytes = hardware.get("batcher_gm_bytes", 0) if width == 1 else 0
        private_bytes = (
            local_bytes + hardware["kernel_sync_sram_bytes"] + hardware["calendar_sync_sram_bytes"] + batcher_bytes
        )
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
    assert all(window["bytes"] == window_capacity for window in windows if not window.get("mapping_id"))
    domains = {domain["gm_domain_id"]: domain for domain in layout["domains"]}
    assert len(layout["domains"]) == len(domains)
    assert domains.keys() == {device // width for device in devices}
    capture = json.loads((output / "memory_accesses.json").read_text())
    reader_stream = next(stream for stream in capture["devices"] if stream["device_id"] == devices[1])
    loads = [
        access
        for access in reader_stream["accesses"]
        if access["memory"] == "global" and access.get("instruction") == "TLOAD"
    ]
    home_domain = devices[1] // width
    assert [(load["gm_domain_id"], load["locality"], load["offset"], traffic_bytes(load)) for load in loads] == [
        (domain, "global" if domain == home_domain else "remote", KV_OFFSET, KV_BYTES)
        for domain in dict.fromkeys(device // width for device in devices)
    ]
    assert any(
        scope["begin_ns"] <= loads[0]["monotonic_ns"] and loads[-1]["end_ns"] <= scope["end_ns"]
        for scope in reader_stream["kernel_scopes"]
    )
    for index, domain in domains.items():
        members = [device for device in devices if device // width == index]
        assert sorted(domain["device_ids"]) == sorted(members)
        expected_mapped = set(members)
        if index == devices[0] // width:
            expected_mapped.add(devices[1])
        assert sorted(domain["mapped_device_ids"]) == sorted(expected_mapped)
        assert domain["declared_bytes"] == KV_BYTES
        assert domain["capacity_bytes"] == window_capacity
        assert domain["regions"] == [{"name": "KV", "kind": "kv_cache", "offset": KV_OFFSET, "bytes": KV_BYTES}]
        rows = domain["traffic"]
        for row in rows:
            assert (row["core_id"], row["pe_id"]) == (2, 2)
            for operation in ("read", "write"):
                expected = [[KV_OFFSET, KV_OFFSET + KV_BYTES]] if row[f"{operation}_bytes"] else []
                assert row[f"{operation}_ranges"] == expected
        writer, reader = members[0], devices[1]
        assert {row["device_id"]: (row["read_bytes"], row["write_bytes"]) for row in rows} == {
            device: (KV_BYTES if device == reader else 0, KV_BYTES if device == writer else 0)
            for device in {writer, reader}
        }


def run_dma_prefetch(output, platform="wsesim", *, chip_level=2):
    output.mkdir(parents=True, exist_ok=True)
    domain = 1
    device = domain * hardware_spec()["devices_per_gm_domain"]
    expected = array("i", (7001 + 3 * i for i in range(WORDS)))
    with Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph") as worker:
        worker.init()
        memory = worker.device_memory()
        page = memory.get_base_addr(memory="global") + KV_OFFSET
        local = memory.get_base_addr(coreid=2)
        worker.copy_to(page, expected)
        args = kernel_args(page, WORDS, local, 3 * WORDS, domain, KV_OFFSET)
        config = CallConfig()
        config.enable_chip_swimlane = chip_level
        config.output_prefix = str(output)
        worker.run(worker.register(build_reader(platform, "prefetch_kv.cpp")), args, config)
        results = array("i", [0]) * (3 * WORDS)
        worker.copy_from(results, local)
        staged, direct, consumed = (results[i : i + WORDS] for i in range(0, len(results), WORDS))
        assert staged == expected
        assert direct == expected
        assert consumed == direct

    regions = [
        {
            "name": "KV page",
            "kind": "kv_cache",
            "memory": "global",
            "gm_domain_id": domain,
            "offset": KV_OFFSET,
            "bytes": KV_BYTES,
        },
    ]
    for i, name in enumerate(("DMA staging", "Direct TLOAD output", "Prefetched TLOAD output")):
        regions.append(
            {
                "name": name,
                "kind": "kv_cache",
                "memory": "local",
                "core_id": 2,
                "offset": i * KV_BYTES,
                "bytes": KV_BYTES,
            }
        )
    (output / "memory_annotations.json").write_text(json.dumps({"regions": regions}, indent=2) + "\n")
    if not chip_level:
        return
    raw = json.loads((output / "chip_swimlane_records.json").read_text())
    phases = sorted(raw["dma_records"], key=lambda record: record["monotonic_ns"])
    assert [r["phase"] for r in phases] == ["submit", "begin", "complete"]
    request = phases[0]
    assert (
        request["core_id"],
        request["pe_id"],
        request["src_gm_domain_id"],
        request["src_offset"],
        request["dst_offset"],
        request["rows"],
        request["row_bytes"],
    ) == (2, 2, domain, KV_OFFSET, 0, 1, KV_BYTES)


def test_dma_prefetch_home_kv(tmp_path, st_platform, request):
    run_dma_prefetch(tmp_path, st_platform, chip_level=requested_chip_level(request, 2))


def test_dma_rejects_mapped_peer_kv(st_platform, capfd):
    width = hardware_spec()["devices_per_gm_domain"]
    with make_worker(st_platform, [width - 1, width]) as worker:
        reader = worker.register(build_reader(st_platform, "prefetch_kv.cpp", bound=True))
        worker.init()
        memory = worker.device_memory(worker_id=1)
        home = memory.get_base_addr(memory="global") + KV_OFFSET
        local = memory.get_base_addr(coreid=2)
        source = worker.device_memory(worker_id=0).get_base_addr(memory="global") + KV_OFFSET

        def consume(orch, _args, _config):
            grant = orch.allocate_domain(
                name="dma-denied",
                members=[0, 1],
                bindings={"kv": {"source": source.tensor(shapes=(WORDS,), dtype=DataType.INT32), "reader_ranks": [1]}},
            )
            args = TaskArgs()
            args.add_tensor(
                grant.member(1).buffers["kv"].tensor(shapes=(WORDS,), dtype=DataType.INT32), TensorArgType.INPUT
            )
            args.add_tensor(home.tensor(shapes=(WORDS,), dtype=DataType.INT32), TensorArgType.INPUT)
            args.add_tensor(local.tensor(shapes=(3 * WORDS,), dtype=DataType.INT32), TensorArgType.OUTPUT_EXISTING)
            orch.submit_next_level(reader, args, CallConfig(), worker=1)

        with pytest.raises(RuntimeError):
            worker.submit(worker.register(consume, kind="orch")).wait(timeout=120)
        assert "DMA source must fit in home GM" in capfd.readouterr().err


@pytest.mark.device_count(2)
def test_kv_across_devices(tmp_path, st_device_ids, st_platform, request):
    assert hardware_spec()["devices_per_gm_domain"] == 1
    run_case(tmp_path, st_device_ids, st_platform, chip_level=requested_chip_level(request, 1))


@pytest.mark.device_count(4, aligned=True)
def test_reversed_shared_kv(tmp_path, shared_domain_profile, shared_devices, st_platform, request):
    run_case(
        tmp_path,
        shared_devices,
        st_platform,
        chip_level=requested_chip_level(request, 1),
        hardware=shared_domain_profile["hardware"],
    )


@pytest.mark.manual(["wsesim"])
@pytest.mark.parametrize("missing_domain", [True, False], ids=["unmapped-domain", "range-exceeds-capacity"])
def test_read_requires_mapped_gm_range(st_platform, missing_domain):
    width = hardware_spec()["devices_per_gm_domain"]
    with make_worker(st_platform, [width]) as worker:
        reader = worker.register(build_reader(st_platform))
        worker.init()
        memory = worker.device_memory(worker_id=0)
        home = memory.get_base_addr(memory="global")
        local = memory.get_base_addr(coreid=2)
        domain, offset = (0, KV_OFFSET) if missing_domain else (1, home.nbytes - 4)
        with pytest.raises(RuntimeError, match=r"RunPreparationRefused: prepare_native_run failed with code -5\b"):
            submit_kernel(worker, 0, reader, home, WORDS, local, WORDS, CallConfig(), domain, offset)


@pytest.mark.manual(["wsesim"])
@pytest.mark.device_count(4, aligned=True)
def test_shared_domain_is_private_to_each_worker(shared_devices, st_platform):
    with make_worker(st_platform, shared_devices) as first, make_worker(st_platform, shared_devices) as second:
        first.init()
        second.init()
        staged = []
        for worker, pattern in ((first, b"one!"), (second, b"two!")):
            host = worker.create_buffer(4)
            host.shm.buf[:] = pattern
            worker.copy_to(worker.device_memory(worker_id=0).get_base_addr(memory="global") + KV_OFFSET, host)
            staged.append((worker, host, pattern))
        for worker, host, expected in staged:
            host.shm.buf[:] = bytes(4)
            worker.copy_from(host, worker.device_memory(worker_id=1).get_base_addr(memory="global") + KV_OFFSET)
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
            gm = first.device_memory(worker_id=0).get_base_addr(memory="global")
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


@pytest.mark.parametrize(
    "failure", ["second-fork", pytest.param("missing-group-directory", marks=pytest.mark.manual(["wsesim"]))]
)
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
        (directory,) = tmp_path.iterdir()
        assert directory.name.startswith("simpler-device-group-")
        domains = {device // width for device in devices}
        expected = {"gm", "address-space"} | {f"{kind}-{domain}" for kind in ("sram", "sync") for domain in domains}
        if width == 1 and hardware_spec().get("batcher_gm_bytes", 0):
            expected |= {"batcher-space", *(f"batcher-{device}" for device in devices)}
        assert {path.name for path in directory.iterdir()} == expected
        for rank in (0, 1):
            assert fresh.device_memory(worker_id=rank).get_base_addr(memory="global").nbytes > 0
    assert not list(tmp_path.iterdir())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--devices", type=int, nargs=2, default=(0, 1))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-report", action="store_true")
    mode.add_argument("--dma-prefetch", action="store_true", help="Compare home GM DMA against a direct TLOAD")
    options = parser.parse_args()
    if options.dma_prefetch:
        run_dma_prefetch(options.output)
    elif options.verify_report:
        verify_report(options.output, options.devices)
    else:
        run_case(options.output, options.devices)
