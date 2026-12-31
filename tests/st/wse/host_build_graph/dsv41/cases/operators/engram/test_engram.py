# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify the K104 request, collective tables and residual inside the full L14 graph."""

import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.common.golden.tolerances import layer_measure as measure
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    interleaved_owner,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.cases.layers.l2_c2_full.inputs import make_inputs
from tests.st.wse.host_build_graph.dsv41.cases.operators.engram import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.engram import inputs as fixtures
from tests.st.wse.host_build_graph.dsv41.cases.operators.engram.golden import apply_to_layer, hash_rows
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program
from tests.st.wse.host_build_graph.dsv41.operators.engram import program as engram

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


def _root(binding, name, rank):
    core = 30 * (rank % 4) + rank // 4
    slot = 30 * (rank % 4) + rank // 4 if name in ("layer_workspace", "ModelWeights") else rank
    return tensor_endpoint(
        binding.roots[name][slot], binding.worker.device_memory(), child=0, core=core, device_id=binding.device_ids[0]
    )


def _segment(binding, name, rank, expected):
    root = _root(binding, name, rank)
    [(offset, size)] = [(o, n) for key, o, n in binding.layout[name][root.core] if key == "engram"]
    assert size == expected and offset % 128 == 0
    return root.slice(offset, size)


def _check_tables(binding):
    worker = binding.worker
    work = [_segment(binding, "layer_workspace", r, 124416 if r < 4 else 73216) for r in range(80)]
    bases = [ep.address.base - worker.device_memory().get_base_addr(coreid=ep.core).base for ep in work]

    def table(raw, offset, members, local, kind):
        assert struct.unpack_from("<I", raw, offset)[0] == local
        for i, r in enumerate(members):
            assert struct.unpack_from("<I", raw, offset + 4 + 4 * i) == (work[r].core,)
            src, n, dst, m, scratch, size, notify, count = struct.unpack_from(
                "<8I", raw, offset + 4 + 4 * len(members) + 32 * i
            )
            base = bases[r]
            if kind == "statistics":
                assert (src, n, dst, m) == (base + 13248, 768, base + 14016, 768)
                assert scratch == base + 14784 and scratch + size <= base + 17344
                assert count and notify == base + 17408
            elif kind == "lookup":
                assert (src, n, dst, m) == (base + 384, 12672, base + 68544, 50688)
                assert count and notify == base + 17344
            else:
                assert (src, n) == ((base + 68544, 50688) if i == 0 else (0, 0))
                assert (dst, m) == (base + 17856, 50688)
                if i:
                    assert count and notify == base + 17376
            if count:
                assert notify + 8 * count <= base + 17856

    for rank, ep in enumerate(work):
        raw = read(worker, ep.slice(ep.nbytes - 4608, 4608), "u1", (4608,)).tobytes()
        assert raw[:64] == b"\x01" + bytes(63)
        table(raw, 64, range(80), rank, "statistics")
        if rank < 4:
            table(raw, 2948, range(4), rank, "lookup")
        else:
            assert raw[2948:3096] == bytes(148)
        table(raw, 3096, range(rank % 4, 80, 4), rank // 4, "broadcast")
        assert raw[4236:4400] == bytes(164)


def _check_models(binding, data):
    rows = hash_rows(data["windows"], data["multipliers"], data["buckets"])
    buckets = data["buckets"].reshape(-1)
    offsets = np.cumsum(buckets, dtype=np.int64) - buckets
    for rank in range(80):
        ep = _segment(binding, "ModelWeights", rank, 2041216 if rank < 4 else 2028544)
        raw = read(binding.worker, ep, "u1", (ep.nbytes,)).tobytes()
        columns = np.arange(5)[:, None] * 5120 + 64 * rank + np.arange(64)
        assert raw[:1966080] == data["wkv_codes"][columns.ravel()].T.tobytes()
        assert raw[1966080:2027520] == data["wkv_scales"][columns.ravel()].tobytes()
        assert raw[2027520:2028544] == data["gate_weight"][:, 64 * rank : 64 * (rank + 1)].astype("<f4").tobytes()
        mask = read(binding.worker, _root(binding, "Engram.image_mask", rank), "u1", (8,))
        np.testing.assert_array_equal(mask, data["image_mask"])
        if rank < 4:
            ids = np.unique(rows[2 * rank : 2 * rank + 2])
            # Equal-sized slots can be exchanged without changing the Entry signature.
            for name, dtype, expected in (
                ("windows", "<i4", data["windows"][2 * rank : 2 * rank + 2]),
                ("multipliers", "<i8", data["multipliers"]),
                ("buckets", "<i4", data["buckets"]),
                ("offsets", "<i4", offsets),
                ("count", "<u4", np.array([48])),
                ("table_ids", "<i4", ids),
            ):
                actual = read(binding.worker, _root(binding, "Engram." + name, rank), dtype, expected.shape)
                np.testing.assert_array_equal(actual, expected, err_msg=f"rank {rank} {name}")
            slots = np.searchsorted(data["table_ids"], ids)
            assert raw[2028544:] == data["table_codes"][slots].tobytes() + data["table_scales"][slots].tobytes()


@pytest.mark.parametrize("mask", [np.zeros(7, dtype=bool), np.zeros(8, dtype=np.uint8)])
def test_invalid_image_mask(mask):
    with pytest.raises(ValueError, match="boolean image mask"):
        engram.active({"image_mask": mask})


def test_missing_lookup_slot():
    # With unit buckets the two tokens need IDs 0..23. Slot 7 contains ID 8 instead.
    request = dict(
        image_mask=np.zeros(8, dtype=bool),
        windows=np.zeros((8, 4), dtype=np.int32),
        multipliers=np.ones(4, dtype=np.int64),
        buckets=np.ones((3, 8), dtype=np.int32),
        table_ids=np.delete(np.arange(24, dtype=np.int32), 7),
    )
    with pytest.raises(ValueError, match="missing a requested row"):
        engram.bind_engram_fields(None, request)


def test_l14_engram(tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    inputs = make_inputs("with_engram")
    _, expected = apply_to_layer(inputs)
    build = tmp_path / "build"
    built = program.build_full(build_dir=build, with_engram=True)
    config = CallConfig()
    config.enable_dep_gen = True
    config.output_prefix = str(tmp_path / "capture")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit:
            binding = program.deploy_full(worker, inputs, built=built, build_dir=build, config=config)
        try:
            submit.assert_called_once()
            _check_tables(binding)
            _check_models(binding, inputs.engram)
            values = []
            for r, ep in enumerate(binding.outputs["engram_y"]):
                assert ep.address.base == _root(binding, "HCQA.work", r).address.base
                values.append(read(worker, ep, "bf16", (8, 256)))
            actual = np.stack(values)
            masked = inputs.engram["image_mask"]
            np.testing.assert_array_equal(actual[:, masked].view("<u4"), expected[:, masked].view("<u4"))
            result = measure("engram_y", actual, expected)
            assert result["passed"], result
        finally:
            binding.batch.close()


cases = ("fixed_batch", "masked", "remapped", "all_masked")


def deploy(worker, inputs, *, case, owners=None, **kwargs):
    if case == "remapped" and owners is None:
        raise ValueError("Engram remapped requires an explicit owners mapping")
    binding = engram.deploy(worker, inputs, owners=owners, lookup_outputs=True, **kwargs)
    residual = binding.outputs["y"]
    row_bytes = golden.STREAMS * golden.SHARD * 2
    if case in golden.LOW_AMPLITUDE_CASES:
        binding.outputs["low_amplitude_y"] = tuple(
            e.slice(golden.LOW_AMPLITUDE_TOKEN * row_bytes, row_bytes) for e in residual
        )
    for token, masked in enumerate(inputs["image_mask"]):
        if masked:
            binding.outputs[f"masked_y_{token}"] = tuple(e.slice(token * row_bytes, row_bytes) for e in residual)
    return binding


def example(case, run, compare):
    inputs = fixtures.make_inputs(case)
    expected = golden.reference(inputs)
    actual = run(inputs)
    if case != "all_masked":
        for name in ("rows", "codes", "scales"):
            compare(actual[name], expected[name])
        compare(actual["kv"], expected["kv"], atol=0.002, rtol=0.016, max_nrms=0.008)
    compare(actual["y"], expected["y"], atol=0.002, rtol=0.016, max_nrms=0.008)
    if case in golden.LOW_AMPLITUDE_CASES:
        token = golden.LOW_AMPLITUDE_TOKEN
        recipes_y = golden.low_amplitude_reference(inputs)
        np.testing.assert_array_equal(expected["y"][:, token : token + 1], recipes_y)
        compare(actual["low_amplitude_y"], recipes_y, exact=True)
    for name, value in golden.masked_rows(inputs).items():
        compare(actual[name], value)


@pytest.fixture
def worker(st_platform, st_device_ids):
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as runtime:
        runtime.init()
        yield runtime


@pytest.mark.parametrize("case", cases)
def test_whole_operator(worker, case, tmp_path, st_platform):
    def run(inputs):
        owners = (*range(1, CORES), 0) if case == "remapped" else None
        placement = None
        if owners is not None:
            placement = list(physical_core_id(i) for i in range(CORES))
            placement[30], placement[119] = placement[119], placement[30]
            placement = tuple(placement)
        binding = deploy(worker, inputs, case=case, owners=owners, placement=placement)
        if not binding.all_masked:
            handle = worker.register(engram.build(st_platform, build_dir=tmp_path))
            binding.batch.wait(binding.launch(handle), timeout=300)
        try:
            assert binding.all_masked == (case == "all_masked")
            observed = {
                name: np.stack(
                    [
                        read(
                            worker,
                            endpoint,
                            "bf16" if name in ("kv", "y", "low_amplitude_y") else "u1",
                            (1 if name.startswith("masked_y_") or name == "low_amplitude_y" else 8, -1),
                        )
                        for endpoint in endpoints
                    ]
                )
                for name, endpoints in binding.outputs.items()
            }
            if case == "remapped":
                cores = tuple(placement[interleaved_owner(owner)] for owner in owners[:80])
                assert tuple(y.core for y in binding.outputs["y"]) == cores and 119 in cores
            if not binding.all_masked:
                quiet = engram.deploy(worker, inputs, owners=owners, placement=placement, lookup_outputs=False)
                try:
                    quiet.batch.wait(quiet.launch(handle), timeout=300)

                    assert tuple(quiet.outputs) == ("y",)
                    quiet_y = np.stack([read(worker, endpoint, "bf16", (8, -1)) for endpoint in quiet.outputs["y"]])
                    np.testing.assert_array_equal(quiet_y.view("<u4"), observed["y"].view("<u4"))
                finally:
                    quiet.batch.close()
            return observed
        finally:
            binding.batch.close()
            if not binding.all_masked:
                worker.unregister(handle)

    def compare(actual, expected, *, exact=False, atol=0, rtol=0, max_nrms=None):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if exact and actual.dtype == np.float32:
            np.testing.assert_array_equal(actual.view("<u4"), expected.view("<u4"))
            return
        if exact or max_nrms is None:
            np.testing.assert_array_equal(actual, expected)
            return
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
        for observed, reference in zip(actual, expected, strict=True):
            assert np.linalg.norm(observed - reference) <= max_nrms * np.linalg.norm(reference)

    example(case, run, compare)


def test_second_lookup_row_alignment(tmp_path, st_platform):
    """Validate L14's real scalar offsets and reject an unaligned row or misplaced panel."""
    source = r"""
    #include "orchestration.h"
    struct Window { uint64_t base, bytes; };
    int main() {
        using namespace dsv41::engram;
        Window win{0x100000, 4096};
        constexpr unsigned sizes[] = {32, 32, 96, 96, 4, 192};
        for (unsigned slot = 5; slot <= 10; ++slot) {
            Tensor view{};
            view.buffer.addr = win.base;
            view.address_space = decltype(view.address_space)::DEVICE;
            view.dtype = DataType::UINT8;
            view.is_contiguous = true;
            view.ndims = 1;
            const auto size = sizes[slot-5];
            view.shapes[0] = size;
            for (unsigned delta : {0u, 1u, 4u}) {
                view.start_offset = size + delta;
                const bool expected = delta == 0 || (slot != 6 && delta == 4);
                try {
                    checked_offset(win, view, size, DataType::UINT8, field_alignment(0, slot));
                    if (!expected) return 1;
                } catch (const std::invalid_argument &) {
                    if (expected) return 2;
                }
            }
            if (field_alignment(4, slot) != 64) return 3;
        }
    }
    """
    include = KernelCompiler(st_platform).get_orchestration_include_dirs("host_build_graph")
    header = Path(engram.__file__).parent / "kernels/orchestration"
    binary = tmp_path / "lookup_alignment"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-ffunction-sections",
            "-Wl,--gc-sections",
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
            "-I" + str(header),
            *("-I" + str(path) for path in include),
        ],
        input=source,
        text=True,
        check=True,
    )
    subprocess.run([str(binary)], check=True)
