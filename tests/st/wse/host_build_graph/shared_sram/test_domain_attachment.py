# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Domain attachment, isolation and startup failures through real native contexts."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType

from simpler_setup.runtime_builder import RuntimeBuilder
from tests.st.wse.build_profile import L25_CONFIG, build_profile
from tests.st.wse.host_build_graph.scene_helpers import build_callable
from tests.st.wse.host_build_graph.shared_gm.test_shared_gm import hardware_spec
from tests.st.wse.host_build_graph.shared_sram.program import upload
from tests.st.wse.host_build_graph.shared_sram.test_shared_sram import _download, _tensor

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
    pytest.mark.manual(["wsesim"]),
]

_AUXILIARY = r"""
import ctypes
import json
import mmap
import os
import struct
import sys
from pathlib import Path
from simpler.task_interface import _ChipWorker, _initialize_chip_runtime
from simpler_setup.runtime_builder import RuntimeBuilder

options = json.loads(sys.argv[1])
RuntimeBuilder._LIB_DIR = Path(options["lib_dir"])
bins = RuntimeBuilder(options["platform"]).get_binaries("host_build_graph")
occupied = None
if options["fault"] == "address":
    metadata = Path(options["directory"], "address-space")
    address, size, layout = struct.unpack_from("<QQQ", metadata.read_bytes())
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    occupied = libc.mmap(address, size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
    assert occupied != ctypes.c_void_p(-1).value, ctypes.get_errno()
cw = _ChipWorker._for_device_group(options["directory"], options["devices"], owner=options["owner"])
try:
    try:
        _initialize_chip_runtime(cw, options["device"], bins, log_level=40)
    except RuntimeError as error:
        if not options["fault"]:
            raise
        print(json.dumps({"refused": True, "error": str(error)}))
    else:
        assert not options["fault"], "faulted native attachment unexpectedly initialized"
        addresses = {}
        width = options["width"]
        first = options["device"] // width * width
        for source in range(first, first + width):
            if source not in options["devices"]:
                try:
                    cw.get_fixed_memory_window(0, source)
                except (ValueError, RuntimeError):
                    continue
                raise AssertionError("absent Device SRAM was exposed")
            addresses[str(source)] = [cw.get_fixed_memory_window(core, source)[0] for core in (0, 29)]
        sample = ctypes.c_float()
        cw.copy_from(ctypes.addressof(sample), addresses[str(options["source"])][0], 4)
        gm_sample = ctypes.c_float()
        gm, _ = cw.get_fixed_memory_window(-1)
        cw.copy_from(ctypes.addressof(gm_sample), gm, 4)
        try:
            base, size = cw.get_fixed_memory_window(0, options["source"])
            cw.copy_from(ctypes.addressof(sample), base + size, 4)
        except RuntimeError:
            protected = True
        else:
            raise AssertionError("native copy admitted runtime reserve")
        if options.get("exit_after_write"):
            values = (ctypes.c_float * 512)(*(index + 371 for index in range(512)))
            cw.copy_to(addresses[str(options["source"])][0], ctypes.addressof(values), ctypes.sizeof(values))
            print(json.dumps({"addresses": addresses, "written": 512, "exited_before_finalize": True}), flush=True)
            os._exit(0)
        print(json.dumps({"addresses": addresses, "sample": sample.value, "gm_sample": gm_sample.value,
                          "protected": protected, "committed": cw.committed_device_memory}))
finally:
    cw.finalize()
"""


def _attach(directory, profile, devices, platform, *, fault="", exit_after_write=False, owner=False):
    width = profile["hardware"]["devices_per_gm_domain"]
    home = [device for device in devices if device // width == devices[0] // width]
    command = dict(
        directory=str(directory),
        lib_dir=profile["lib_dir"],
        devices=devices,
        device=devices[0],
        source=min(home),
        width=width,
        fault=fault,
        platform=platform,
        exit_after_write=exit_after_write,
        owner=owner,
    )
    result = subprocess.run(
        [sys.executable, "-c", _AUXILIARY, json.dumps(command)], capture_output=True, text=True, timeout=90, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_batcher_owner_and_native_attachment_are_independent(st_device_ids, st_platform):
    hardware = hardware_spec()
    profile = {"lib_dir": str(RuntimeBuilder._LIB_DIR), "hardware": hardware}
    assert hardware["devices_per_gm_domain"] == 1 and hardware["batcher_gm_bytes"] > 0
    devices = list(st_device_ids[:2])
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        sram = memory.get_base_addr(coreid=0)
        gm = memory.get_base_addr(memory="global")
        upload(worker, sram, np.array([271], dtype=np.float32))
        upload(worker, gm, np.array([919], dtype=np.float32))
        directory = Path(worker._device_group_directory.name)
        attached = _attach(directory, profile, devices, st_platform)
        assert attached["sample"] == 271 and attached["gm_sample"] == 919 and attached["protected"]
        assert attached["addresses"][str(devices[0])][0] == sram.base
        assert worker.committed_device_memory(worker_id=0) - attached["committed"] == hardware["batcher_gm_bytes"]
        assert _attach(directory, profile, devices, st_platform, owner=True, fault="owner")["refused"]
        # A refused duplicate owner has no effect on the original group's backing.
        assert _download(worker, sram, (1,)).tolist() == [271]
        assert _download(worker, gm, (1,)).tolist() == [919]


def test_sparse_domain_native_attachment_and_conflict(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    domain = st_device_ids[0] // 4
    devices = [domain * 4 + 3, domain * 4 + 1]
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memory = worker.device_memory(worker_id=0)
        # The legacy shared-GM domain still supports native storage, but
        # neither its GM nor SRAM may be returned as URMA logical storage.
        assert not worker._fixed_global_windows
        initial_windows = dict(worker._fixed_windows)
        for operands in ({"memory": "local", "coreid": 0}, {"memory": "global", "offset": 128}):
            with pytest.raises(ValueError, match="WSE global address region is not available"):
                memory.urma_alloc(shape=(1,), dtype=DataType.FLOAT32, **operands)
            assert worker._fixed_windows == initial_windows
            assert not worker._fixed_allocations
            assert not worker._fixed_by_window
        local = memory.alloc_local([0], shape=(1,), dtype=DataType.FLOAT32)[0]
        try:
            upload(worker, local, np.array([173], dtype=np.float32))
            assert _download(worker, local, (1,)).tolist() == [173]
        finally:
            memory.free_local([local])
        source = memory.get_base_addr(deviceid=devices[1], coreid=0)
        upload(worker, source, np.array([271], dtype=np.float32))
        directory = Path(worker._device_group_directory.name)
        attached = _attach(directory, profile, devices, st_platform)
        assert attached["sample"] == 271
        assert set(attached["addresses"]) == {str(device) for device in devices}
        for device in range(domain * 4, domain * 4 + 4):
            if device not in devices:
                with pytest.raises(ValueError):
                    memory.get_base_addr(deviceid=device, coreid=0)
                with pytest.raises(ValueError):
                    memory.alloc_local([0], deviceid=device, shape=(1,), dtype=DataType.FLOAT32)
                continue
            assert attached["addresses"][str(device)] == [
                memory.get_base_addr(deviceid=device, coreid=core).base for core in (0, 29)
            ]
        gm = memory.get_base_addr(memory="global")
        upload(worker, gm, np.array([919], dtype=np.float32))
        conflict = _attach(directory, profile, devices, st_platform, fault="address")
        assert conflict["refused"]
        assert _download(worker, gm, (1,)).tolist() == [919]
        sram_file = directory / "address-space"
        original = sram_file.read_bytes()
        try:
            damaged = bytearray(original)
            damaged[16] ^= 1
            sram_file.write_bytes(damaged)
            assert _attach(directory, profile, devices, st_platform, fault="layout")["refused"]
        finally:
            sram_file.write_bytes(original)
        for name in ("gm", f"sram-{domain}", f"sync-{domain}"):
            backing = directory / name
            saved = backing.rename(directory / "saved")
            try:
                with backing.open("wb") as replacement:
                    replacement.truncate(saved.stat().st_size)
                assert _attach(directory, profile, devices, st_platform, fault="replaced")["refused"]
            finally:
                saved.replace(backing)
        assert _attach(directory, profile, devices, st_platform)["sample"] == 271
    finally:
        worker.close()
    assert not directory.exists()


@pytest.mark.device_count(8, aligned=True)
def test_unrelated_workers_and_cross_domain_sram_are_isolated(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    domain = st_device_ids[0] // 4
    first = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in [domain * 4 + 3]]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    second = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in [domain * 4 + 3, st_device_ids[4]]]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    directory = Path(__file__).parent / "kernels"
    producer = build_callable(
        st_platform,
        directory,
        "producer_orch.cpp",
        [D.IN, D.OUT, D.OUT, D.SCALAR, D.SCALAR],
        [("producer.cpp", [D.IN, D.OUT, D.OUT, D.SCALAR])],
    )
    handle = second.register(producer)
    try:
        first.init()
        second.init()
        a = first.device_memory(worker_id=0).get_base_addr(coreid=0)
        b = second.device_memory(worker_id=0).get_base_addr(coreid=0)
        upload(first, a, np.array([341], dtype=np.float32))
        assert _download(second, b, (1,)).tolist() == [0]
        for child, foreign in ((0, st_device_ids[4]), (1, domain * 4 + 3)):
            with pytest.raises(ValueError):
                second.device_memory(worker_id=child).get_base_addr(deviceid=foreign, coreid=0)
        source = b.tensor(shapes=(4, 128), dtype=DataType.FLOAT32)
        target = second.device_memory(worker_id=1).get_base_addr(coreid=0)
        gm = second.device_memory(worker_id=1).get_base_addr(memory="global")
        upload(second, gm, np.full(512, 551, dtype=np.float32))
        args = TaskArgs()
        args.add_tensor(source, TensorArgType.INPUT)
        args.add_tensor(target.tensor(shapes=(4, 128), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        args.add_tensor(gm.tensor(shapes=(4, 128), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        args.add_scalar(99)
        args.add_scalar(0)
        config = CallConfig()
        config.enable_chip_swimlane = 1
        config.output_prefix = str(tmp_path / "must_not_launch")

        def invalid(orch, _args, _config):
            orch.submit_next_level(handle, args, config, worker=1)

        with pytest.raises(ValueError, match="not a live"):
            second.submit(second.register(invalid, kind="orch")).wait(timeout=30)
        np.testing.assert_array_equal(_download(second, gm, (512,)), np.full(512, 551, dtype=np.float32))
        assert not list((tmp_path / "must_not_launch").rglob("wse_events.jsonl"))
        with pytest.raises(ValueError):
            second.device_memory(worker_id=0).bind_input(
                a.tensor(shapes=(1,), dtype=DataType.FLOAT32), shape=(1,), dtype=DataType.FLOAT32
            )
        first.close()
        assert _download(second, b, (1,)).tolist() == [0]
    finally:
        first.close()
        second.close()


def test_peer_sram_survives_native_producer_process_exit(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    directory = Path(__file__).parent / "kernels"
    callable_ = build_callable(
        st_platform,
        directory,
        "exchange_orch.cpp",
        [D.IN] * 9 + [D.OUT] * 2,
        [("exchange.cpp", [D.IN] * 9 + [D.OUT] * 2)],
    )
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    handle = worker.register(callable_)
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in range(4)]
        auxiliary = _attach(
            Path(worker._device_group_directory.name), profile, st_device_ids, st_platform, exit_after_write=True
        )
        assert auxiliary["exited_before_finalize"] and auxiliary["written"] == 512
        args = TaskArgs()
        for core in (0, 29):
            for device in st_device_ids:
                args.add_tensor(
                    memories[1]
                    .get_base_addr(deviceid=device, coreid=core)
                    .tensor(shapes=(4, 128), dtype=DataType.FLOAT32),
                    TensorArgType.INPUT,
                )
        args.add_tensor(
            memories[1].get_base_addr(memory="global").tensor(shapes=(4, 4, 128), dtype=DataType.FLOAT32),
            TensorArgType.INPUT,
        )
        result = memories[1].get_base_addr(coreid=29) + 16384
        observed = memories[1].get_base_addr(coreid=29) + 131072
        args.add_tensor(result.tensor(shapes=(12, 4, 128), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
        args.add_tensor(observed.tensor(shapes=(4, 10), dtype=DataType.UINT64), TensorArgType.OUTPUT_EXISTING)

        def consume(orch, _args, _config):
            orch.submit_next_level(handle, args, worker=1)

        worker.submit(worker.register(consume, kind="orch")).wait(timeout=60)
        actual = _download(worker, result, (12, 4, 128))
        np.testing.assert_array_equal(actual[0], (np.arange(512, dtype=np.float32) + 371).reshape(4, 128))
        np.testing.assert_array_equal(actual[1:], np.zeros((11, 4, 128), dtype=np.float32))
    finally:
        worker.close()


@pytest.mark.device_count(8, aligned=True)
def test_one_worker_keeps_domain_addresses_and_identities_distinct(tmp_path, st_device_ids, st_platform, monkeypatch):
    profile = build_profile(L25_CONFIG, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    base = st_device_ids[0] // 4 * 4
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in [base, st_device_ids[4]]]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        memories = [worker.device_memory(worker_id=i) for i in (0, 1)]
        addresses = [memory.get_base_addr(coreid=0) for memory in memories]
        assert addresses[0].identity != addresses[1].identity
        assert addresses[0].base != addresses[1].base
        for memory, value in zip(memories, (113, 227), strict=True):
            upload(worker, memory.get_base_addr(coreid=0), np.array([value], dtype=np.float32))
        for memory, value in zip(memories, (113, 227), strict=True):
            assert _download(worker, memory.get_base_addr(coreid=0), (1,)).tolist() == [value]
        allocation = [memory.alloc_local([1], shape=(128,), dtype=DataType.FLOAT32) for memory in memories]
        assert allocation[0][0].identity != allocation[1][0].identity
        for memory, other in zip(memories, reversed(allocation), strict=True):
            with pytest.raises(ValueError):
                memory.bind_input(
                    other[0].tensor(shapes=(128,), dtype=DataType.FLOAT32), shape=(128,), dtype=DataType.FLOAT32
                )
        for memory, own in zip(memories, allocation, strict=True):
            memory.free_local(own)
    finally:
        worker.close()


@pytest.mark.device_count(8, aligned=True)
def test_eight_device_domain_admits_288_windows_and_reads_each_device(
    tmp_path, st_device_ids, st_platform, monkeypatch
):
    spec = json.loads(L25_CONFIG.read_text())
    spec["hardware"].update(core_count=36, devices_per_gm_domain=8)
    config = tmp_path / "eight.json"
    config.write_text(json.dumps(spec))
    profile = build_profile(config, tmp_path / "runtime")
    monkeypatch.setattr(RuntimeBuilder, "_LIB_DIR", Path(profile["lib_dir"]))
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        entry = worker.register(
            build_callable(
                st_platform,
                Path(__file__).parent / "kernels",
                "exchange_orch.cpp",
                [D.IN] * 9 + [D.OUT] * 2,
                [("exchange.cpp", [D.IN] * 9 + [D.OUT] * 2)],
            )
        )
        worker.init()
        memory = worker.device_memory(worker_id=0)
        args = TaskArgs()
        expected = np.arange(8 * 512, dtype=np.float32).reshape(8, 4, 128)
        for rank, device in enumerate(st_device_ids):
            source = memory.get_base_addr(deviceid=device, coreid=35)
            upload(worker, source, expected[rank])
            _tensor(args, source, (4, 128))
        _tensor(args, memory.get_base_addr(memory="global"), (4, 4, 128))
        result = memory.get_base_addr(coreid=29) + 16384
        _tensor(args, result, (12, 4, 128), output=True)
        _tensor(args, memory.get_base_addr(coreid=29) + 131072, (4, 10), output=True, dtype=DataType.UINT64)

        def consume(orch, _args, _config):
            orch.submit_next_level(entry, args, worker=0)

        worker.submit(worker.register(consume, kind="orch")).wait(timeout=90)
        np.testing.assert_array_equal(_download(worker, result, (8, 4, 128)), expected)
    finally:
        worker.close()
