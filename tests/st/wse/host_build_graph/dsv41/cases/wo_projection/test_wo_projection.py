# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Full-size original WO callbacks, native input identities and repeated reuse."""

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from simpler.task_interface import CallConfig, DataType, Tensor
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.pto_isa import ensure_pto_isa_root
from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.scene_test_cache import compile_artifact_key, get_or_compile
from tests.st.wse.build_profile import L25_CONFIG, build_profile, digest
from tests.st.wse.host_build_graph.dsv41.cases.wo_projection import application, golden
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection.kernels.orchestration import deploy

pytestmark = [
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def read(worker, address, nbytes):
    host = worker.create_buffer(nbytes)
    try:
        worker.copy_from(host, address)
        return bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)


def native_inputs(worker, source, devices, *, peer):
    encoded = program.encode_inputs(source)
    memory = worker.device_memory(worker_id=3)
    tensors = dict(source)
    cursor = 64
    for field, values in encoded.items():
        if peer and field not in ("codes", "scales"):
            continue
        shape = tuple(values.shape)
        pitch = shape[-1] + 32
        strides = [pitch, 1]
        for _dimension in reversed(shape[:-2]):
            strides.insert(0, strides[0] * shape[len(shape) - len(strides)])
        extent = 1 + sum((size - 1) * stride for size, stride in zip(shape, strides, strict=True))
        if peer:
            address = memory.alloc_local([29], shape=(extent + 64,), dtype=DataType.UINT8)[0] + 64
        else:
            address = memory.get_base_addr(memory="global") + cursor
            cursor += (extent + 127) // 64 * 64
        payload = bytearray(extent)
        destination = np.ndarray(shape, dtype="u1", buffer=payload, strides=tuple(strides))
        destination[:] = values
        program.upload(worker, address, payload)
        tensors[field] = address.tensor(shape, DataType.UINT8, strides=tuple(strides))
    return tensors, (0 if peer else cursor)


def executable(platform, build_dir):
    compiler = KernelCompiler(platform)
    pto = Path(ensure_pto_isa_root())
    includes, support_sources = compiler.get_orchestration_cache_inputs("host_build_graph")
    directory = Path(program.__file__).parent
    incore = (
        includes
        + compiler.get_incore_include_dirs()
        + [str(pto / "include"), str(pto / "include/pto"), str(pto / "pkg_inc")]
    )
    units = [
        (directory / "kernels/incore/kernel.cpp", incore),
        (directory.parents[1] / "common/domain_fence.cpp", incore),
        (directory / "kernels/orchestration/orchestration.cpp", includes),
    ]
    units.extend((Path(source), includes) for source in support_sources)
    key = compile_artifact_key(
        dict(
            platform=platform,
            compiler=compiler.compile_cache_token("host_build_graph", [""]),
            source_contract="3523b69f-WO101",
            signature=str(program.CHIP_SIGNATURE),
        ),
        units,
    )
    return get_or_compile(key, lambda: program.build(platform, build_dir=str(build_dir)))


def observations(binding):
    """Check actual C++ views and PTO direct-SRAM loads after whole-run completion."""
    worker = binding["worker"]
    devices = binding["device_ids"]
    views, bits, ledger = {}, {}, []
    for child, row in enumerate(binding["windows"]):
        for core, address in enumerate(row):
            if core >= 20:
                continue
            rank = 4 * core + child
            raw = read(worker, address + deploy.OBSERVATION_OFFSET, deploy.OBSERVATION_BYTES)
            for pe in range(4):
                header = struct.unpack_from("<32Q", raw, 256 * pe)
                assert header[:5] == (rank, devices[child], core, pe, 1)
                if rank < 64:
                    group, part = divmod(rank, 8)
                    offsets = (
                        group * binding["inputs"][child]["codes"].strides[1],
                        group * binding["inputs"][child]["scales"].strides[1],
                        group * binding["inputs"][child]["wa"].strides[0] + part * 128,
                        group * binding["inputs"][child]["sa"].strides[0]
                        + part * 128 * binding["inputs"][child]["sa"].strides[1],
                        (1024 * group + 128 * part) * binding["inputs"][child]["wb"].strides[0],
                        32 * group + 4 * part,
                    )
                    for index, field in enumerate(deploy.FIELDS):
                        tensor = binding["inputs"][child][field]
                        base = int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset
                        assert header[5 + index] == base + offsets[index]
                        assert header[11 + index] == tensor.strides[0 if index < 2 or index >= 4 else 1]
                for source in range(64):
                    record = struct.unpack_from("<6Q4I", raw, 1024 + (pe * 64 + source) * 64)
                    if pe >> 1 != rank & 1:
                        assert not any(record)
                        continue
                    source_child, source_core = source % 4, source // 4
                    source_base = binding["windows"][source_child][source_core].base
                    relative = 32 * (2 * rank + (pe & 1)) * 4
                    assert record == (
                        source_base,
                        deploy.PARTIAL_BYTES,
                        relative,
                        source_base + relative,
                        1,
                        8 * 128,
                        devices[source_child],
                        source_core,
                        devices[child],
                        0,
                    )
            output = read(worker, address + deploy.PARTIAL_BYTES, deploy.OUTPUT_BYTES)
            bits[rank] = output
            views[rank] = (np.frombuffer(output, "<u2").astype("<u4") << 16).view("<f4").reshape(8, 64)
            ledger.append(
                dict(
                    rank=rank,
                    device=devices[child],
                    core=core,
                    producer=rank < 64,
                    output_address=address.base + deploy.PARTIAL_BYTES,
                )
            )
    assert len(views) == 80
    assert [sum(row["producer"] and row["device"] == d for row in ledger) for d in devices] == [16] * 4
    assert [sum(row["device"] == d for row in ledger) for d in devices] == [20] * 4
    control = struct.unpack("<3Q", read(worker, binding["control_address"], 24))
    assert control == (4 * binding["generation"], 4 * binding["generation"], 0)
    return {"attention_out": views}, bits, ledger


@pytest.mark.parametrize(
    "case,mode",
    [
        ("fixed_batch", "host"),
        ("native_grouped_projection", "host"),
        ("fixed_batch", "native-peer"),
        ("fixed_batch", "native-gm"),
    ],
)
def test_wo_projection(case, mode, tmp_path, st_platform, st_device_ids, monkeypatch):
    """Execute unchanged application.example/final_checks twice on one binding."""
    devices = tuple(st_device_ids)
    assert len(devices) == 4 and len({device // 4 for device in devices}) == 1
    root = tmp_path
    monkeypatch.setenv("DSV41_FIXTURES", os.environ.get("DSV41_FIXTURES", str(root / "fixtures")))
    supplied = os.environ.get("DSV41_PROFILE")
    manifest = json.loads(Path(supplied).read_text()) if supplied else build_profile(L25_CONFIG, root / "profile")
    assert manifest["config_sha256"] == digest(L25_CONFIG)
    assert manifest["hardware"]["core_count"] == 30 and manifest["hardware"]["pe_per_core"] == 4
    for filename, expected in manifest["binaries"].items():
        assert digest(filename) == expected
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(manifest["lib_dir"])
    try:
        chip = executable(st_platform, root / "build")
        with Worker(
            level=3, platform=st_platform, runtime="host_build_graph", device_ids=list(devices), num_sub_workers=0
        ) as worker:
            worker.init()
            handle = worker.register(chip)
            source = golden.make_inputs(case)
            native = mode.startswith("native")
            inputs, offset = (
                native_inputs(worker, source, devices, peer=mode == "native-peer") if native else (source, 0)
            )
            binding = program.prepare(worker, inputs, device_ids=devices, global_offset=(offset + 63) // 64 * 64)
            if native:
                assert all(
                    binding["inputs"][child][field] is inputs[field]
                    for child in range(4)
                    for field in deploy.FIELDS
                    if isinstance(inputs[field], Tensor)
                )
            config = CallConfig()
            config.enable_chip_swimlane = 2
            config.output_prefix = str(root / "trace")
            first = None
            for repetition in range(2):
                result = {}

                def run(_original_inputs):
                    program.launch(binding, handle, config)
                    program.complete(binding)
                    actual, bits, ledger = observations(binding)
                    result.update(actual=actual, bits=bits, ledger=ledger)
                    return actual

                def compare(_actual, *, final_check):
                    errors, elements = application.final_checks[final_check](case, result["actual"])
                    assert not errors, "\n".join(errors)
                    assert elements == 40960

                application.example(case, run, compare)
                if first is not None:
                    assert first == result["bits"]
                first = result["bits"]
                (root / f"placement-{repetition}.json").write_text(json.dumps(result["ledger"], indent=2) + "\n")
    finally:
        RuntimeBuilder._LIB_DIR = previous
