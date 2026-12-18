# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original numerical acceptance plus executed endpoint and reuse checks."""

import json
import os
import struct
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import CallConfig

from simpler_setup.runtime_builder import RuntimeBuilder

from ...common.exchange.native import upload
from ...operators.wo_projection import program
from ...operators.wo_projection.kernels.orchestration import layout
from ..common.golden.numerics import bf16
from . import application


def _read(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _outputs(worker, deployment):
    result = {}
    for name, views in program.output_bindings(worker, deployment).items():
        values = []
        for endpoint in views:
            raw = _read(worker, endpoint.address, endpoint.nbytes)
            if name in ("codes", "scales"):
                value = np.frombuffer(raw, "u1").reshape(8, -1)
            elif name == "ffn_coeff":
                value = np.frombuffer(raw, "<f4").reshape(8, 24)
            else:
                value = (
                    (np.frombuffer(raw, "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(32 if name == "post_z" else 8, 64)
                )
            values.append(value)
        result[name] = np.stack(values)
    return result


def _invalidate_previous_result(worker, deployment):
    """Poison each reused producer and final shard before resubmission."""
    partial = np.full((8, 5120), np.nan, dtype="<f4").tobytes()
    for rank in range(64):
        upload(worker, deployment["windows"][rank % 4][rank // 4] + layout.PARTIAL, partial)
    for endpoint in program.output_bindings(worker, deployment)["attention_out"]:
        upload(worker, endpoint.address, b"\xff" * endpoint.nbytes)


def _check_reduce_scatter(worker, deployment, shards):
    """Check actual native peer directories and the complete FP32 producer order."""
    assert np.isfinite(shards).all(), "WO output was not refreshed"
    assert shards.shape == (80, 8, 64)
    total = np.zeros((8, 5120), dtype="<f4")
    tables = tuple(
        _read(worker, row[core] + layout.ARENA, 64 * 40) for row in deployment["windows"] for core in range(20)
    )
    for rank in range(64):
        child, core = deployment["placement"][rank]
        source = deployment["windows"][child][rank // 4] + layout.PARTIAL
        for table in tables:
            entry = struct.unpack_from("<QQQIIII", table, rank * struct.calcsize("<QQQIIII"))
            assert entry == (source.base, 0, total.nbytes, deployment["device_ids"][child], core, 1, 0)
        payload = _read(worker, source, total.nbytes)
        partial = np.frombuffer(payload, dtype="<f4").reshape(total.shape)
        assert np.isfinite(partial).all(), f"WO partial {rank} was not refreshed"
        total += partial
    expected = bf16(total).reshape(8, 80, 64).transpose(1, 0, 2)
    np.testing.assert_array_equal(shards, expected)


def _save_fields(worker, deployment, inputs, path):
    """Save complete copied operands and real source descriptors for numerical diagnosis."""
    fields = {}
    sizes = dict(codes=32768, scales=1024, wa=524288, sa=16384, wb=655360, sb=20480, partial=163840, out=1024)
    offsets = dict(
        codes=layout.CODES,
        scales=layout.SCALES,
        wa=layout.WA,
        sa=layout.SA,
        wb=layout.WB,
        sb=layout.SB,
        partial=layout.PARTIAL,
        out=layout.OUT,
    )
    for name, size in sizes.items():
        fields[f"device_{name}"] = np.frombuffer(_read(worker, deployment["windows"][0][0] + offsets[name], size), "u1")
    fields["host_codes"] = np.asarray(inputs["codes"]).reshape(8, 8, 4096)[:, 0].copy().view("u1").reshape(-1)
    fields["host_scales"] = np.asarray(inputs["scales"]).reshape(8, 8, 128)[:, 0].copy().view("u1").reshape(-1)
    fields["host_wa"] = np.asarray(inputs["wa"])[0, :4].transpose(1, 0, 2).copy().reshape(-1)
    fields["host_sa"] = np.asarray(inputs["sa"])[0, :, :128, :].transpose(1, 0, 2).copy().reshape(-1)
    fields["host_wb"] = np.asarray(inputs["wb"])[:, :128, :].transpose(1, 0, 2).copy().reshape(-1)
    fields["host_sb"] = np.asarray(inputs["sb"])[:2].transpose(1, 0, 2).copy().reshape(-1)
    from ...common.fixed_global_regions import native_span  # noqa: PLC0415

    fields["source_spans"] = np.asarray(
        [native_span(deployment["inputs"][0][name]) for name in ("wa", "sa", "wb", "sb")], dtype="<u8"
    )
    fields["destination_spans"] = np.asarray(
        [(deployment["windows"][0][0].base + offsets[name], size) for name, size in sizes.items()], dtype="<u8"
    )
    np.savez_compressed(path, **fields)


def run_case(case, work, *, platform="wsesim", chip_level=0, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(os.environ["DSV41_PROFILE"]).read_text())
    previous = RuntimeBuilder._LIB_DIR
    RuntimeBuilder._LIB_DIR = Path(profile["lib_dir"])
    worker = Worker(
        level=3,
        platform=platform,
        runtime="host_build_graph",
        transport="local",
        device_ids=device_ids,
        num_sub_workers=0,
    )
    try:
        compiled = program.build(platform, build_dir=work / "build", pto_isa_root=None)
        worker.init()

        deployment = None

        def run(inputs):
            nonlocal deployment
            if deployment is None:
                deployment = program.prepare(
                    worker,
                    inputs,
                    device_ids=device_ids,
                )
            config = CallConfig()
            config.enable_chip_swimlane = chip_level
            config.output_prefix = str(work / "capture")
            if repetition:
                _invalidate_previous_result(worker, deployment)
            run_handle, registrations = program.launch(worker, compiled, deployment, config=config, group_id=0)
            try:
                run_handle.wait(timeout=600)
            finally:
                for registration in reversed(registrations):
                    worker.unregister(registration)
            values = _outputs(worker, deployment)
            if not np.any(values["attention_out"]):
                _save_fields(worker, deployment, inputs, work / "wo-projection-fields.npz")
            _check_reduce_scatter(worker, deployment, values["attention_out"])
            return values

        def compare(actual, expected=None, *, final_check=None):
            if final_check is None:
                np.testing.assert_array_equal(actual, expected)
            else:
                views = {name: {rank: shard for rank, shard in enumerate(array)} for name, array in outputs.items()}
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)

        # The same SRAM/GM region is reused only after all consumers complete.
        for repetition in range(2):
            outputs = {}

            def collect(inputs):
                nonlocal outputs
                outputs = run(inputs)
                return outputs

            application.example(case, collect, compare)
        return dict(case=case, status="PASS", repetitions=2)
    finally:
        worker.close()
        RuntimeBuilder._LIB_DIR = previous
