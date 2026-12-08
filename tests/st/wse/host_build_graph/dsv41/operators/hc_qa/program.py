# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native HC/QA source contract; outputs are computed on actual WSE PE Workers."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path, device_ids
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.reference.operators import hc_qa as golden

SOURCE_DIR = Path(__file__).resolve().parent

LAYOUT = json.loads((SOURCE_DIR / "kernels" / "layout.json").read_text())

STAGES = ["prepare_local", "reduce_stats", "finish_sharded", "project_qa_columns", "reduce_qa", "finalize"]


def phases(stage):
    return [stage + 6 * part for part in range(3 if stage in (1, 4) else 1)]


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    c = ExactCompiler("wsesim")
    include = c.get_orchestration_include_dirs("host_build_graph")
    children = []
    for i, name in enumerate(STAGES):
        binary = c.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=include,
            build_dir=str(artifact_path(__file__, "build")),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR], binary=binary)))
    orchestration = c.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/hc_qa.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 21 + [D.SCALAR],
        func_name="hcqa_entry",
        config_name="hcqa_config",
        binary=orchestration,
        children=children,
    )


def encode_fn(fn):
    bits = fn.copy().view("<u4")
    packed = bits + np.uint32(4096) & np.uint32(4294959104)
    weights = np.where(bits & 2139095040 == 2139095040, bits, packed).view("<f4")
    high = (weights.view("<u4") >> 16).astype("<u2")
    high_value = (high.astype("<u4") << 16).view("<f4")
    low = ((weights - high_value).view("<u4") >> 16).astype("<u2")
    assert np.array_equal(high_value + (low.astype("<u4") << 16).view("<f4"), weights)
    return np.stack((high, low), axis=-1).transpose(1, 2, 0, 3).copy()


def arena(inputs, rank):
    x, pre, fn, gamma, scales, bias, w, ws = inputs
    first = rank * 64
    data = bytearray(LAYOUT["ArenaBytes"])

    def put(name, value):
        raw = value if isinstance(value, bytes) else np.ascontiguousarray(value).tobytes()
        entry = LAYOUT[name]
        assert len(raw) == entry["bytes"], (name, len(raw), entry["bytes"])
        data[entry["offset"] : entry["offset"] + len(raw)] = raw

    put("X", bf16_bytes(x[:, :, first : first + 64]))
    put("PreMix", pre)
    put("Fn", encode_fn(fn[:, :, first : first + 64]))
    put("Gamma", bf16_bytes(gamma[first : first + 64]))
    put("Scales", scales)
    put("Bias", bias)
    put("Wqa", w[:, first : first + 64].T.reshape(64, 40, 32).transpose(1, 0, 2))
    put("Wscale", ws[:, rank * 2 : rank * 2 + 2])
    put("CubeAs", bytes([127]) * LAYOUT["CubeAs"]["bytes"])
    return data


def metrics(actual, expected, coefficient=False):
    delta = actual.astype("f8") - expected.astype("f8")
    atol, rtol = (1e-05, 0.0001) if coefficient else (0.002, 0.016)
    per_owner = [
        float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        for a, b in zip(actual.astype("f8"), expected.astype("f8"))
    ]
    return {
        "pass": bool(
            np.all(np.isfinite(delta))
            and np.all(np.abs(delta) <= atol + rtol * np.abs(expected))
            and (max(per_owner) <= 0.008)
        ),
        "max_abs": float(np.max(np.abs(delta))),
        "max_owner_nrms": max(per_owner),
        "exact": bool(np.array_equal(actual, expected)),
        "shape": list(actual.shape),
    }


def run(cases, out, build_only=False):
    entry = build()
    if build_only:
        print("BUILD_OK", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    worker = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
    )
    handle = worker.register(entry)
    results = []

    def upload(address, raw):
        b = worker.create_buffer(len(raw))
        b.shm.buf[:] = raw
        worker.copy_to(address, b)
        worker.release_buffer(b)

    def download(address, n):
        b = worker.create_buffer(n)
        worker.copy_from(b, address)
        value = bytes(b.shm.buf)
        worker.release_buffer(b)
        return value

    try:
        worker.init()
        memory = [worker.device_memory(worker_id=d) for d in range(4)]
        bases = [[memory[d].get_base_addr(coreid=c) for c in range(20)] for d in range(4)]
        gm = [memory[d].get_base_addr(memory="global") + (80 << 20) for d in range(4)]
        bindings = []
        for d in range(4):
            a = TaskArgs()
            for p in bases[d]:
                a.add_tensor(p.tensor(shapes=(LAYOUT["ArenaBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT)
            a.add_tensor(gm[d].tensor(shapes=(2 * 80 * 8 * 1280 * 4,), dtype=DataType.UINT8), TensorArgType.INOUT)
            bindings.append(a)
        for generation, case in enumerate(cases):
            inputs, label = golden.make_inputs("boundary" if case == "boundary" else "sharded")
            if case in ("second", "zero"):
                inputs = list(inputs)
                inputs[0] = inputs[0].copy()
                inputs[0][:] = -inputs[0] * 0.5 if case == "second" else 0
                inputs = tuple(inputs)
            expected = golden.reference((inputs, label))
            artifact_path(__file__, "fixtures").mkdir(exist_ok=True)
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.expected.npz", **expected)
            for rank in range(80):
                upload(bases[rank % 4][rank // 4], arena(inputs, rank))
            elapsed = {}
            for stage, name in enumerate(STAGES):
                begin = time.monotonic()
                for part, control in enumerate(phases(stage)):
                    args = []
                    for a in bindings:
                        b = TaskArgs()
                        d = len(args)
                        for p in bases[d]:
                            b.add_tensor(
                                p.tensor(shapes=(LAYOUT["ArenaBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT
                            )
                        b.add_tensor(
                            gm[d].tensor(shapes=(2 * 80 * 8 * 1280 * 4,), dtype=DataType.UINT8), TensorArgType.INOUT
                        )
                        b.add_scalar(control)
                        args.append(b)
                    cfg = CallConfig()
                    cfg.enable_chip_swimlane = 2
                    cfg.output_prefix = str(out / f"{generation}_{case}" / name / f"phase{part}")

                    def submit(orch, _args, _config):
                        orch.submit_next_level_group(handle, args, cfg, workers=[0, 1, 2, 3])

                    worker.submit(submit).wait(timeout=float(os.environ.get("HCQA_TIMEOUT", "600")))
                elapsed[name] = time.monotonic() - begin
            actual = {name: [] for name in ["y", "norm", "qa", "coefficients", "q", "qscale", "cube_a", "cube_as"]}
            fields = {
                "y": ("Y", "<u2", (8, 64)),
                "norm": ("Norm", "<u2", (8, 64)),
                "qa": ("Qa", "<u2", (8, 1280)),
                "coefficients": ("Coefficients", "<f4", (8, 24)),
                "q": ("Q", "u1", (8, 64)),
                "qscale": ("Qscale", "u1", (8, 2)),
                "cube_a": ("CubeA", "u1", (1, 17408)),
                "cube_as": ("CubeAs", "u1", (1, 544)),
            }
            for rank in range(80):
                data = download(bases[rank % 4][rank // 4], LAYOUT["ArenaBytes"])
                for name, (field, dtype, shape) in fields.items():
                    f = LAYOUT[field]
                    array = (
                        np.frombuffer(data, dtype, offset=f["offset"], count=int(np.prod(shape))).copy().reshape(shape)
                    )
                    if dtype == "<u2":
                        array = (array.astype("<u4") << 16).view("<f4")
                    actual[name].append(array)
            actual = {k: np.stack(v) for k, v in actual.items()}
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.actual.npz", **actual)
            scores = {name: metrics(actual[name], target, name == "coefficients") for name, target in expected.items()}
            views = {
                name: {rank: actual[name][rank] for rank in range(80)}
                for name in ("norm", "q", "qscale", "cube_a", "cube_as")
            }
            errors, checked = golden.check_mx_panels("boundary" if case == "boundary" else "sharded", views)
            result = {
                "case": case,
                "generation": generation,
                "metrics": scores,
                "mx_panel_errors": errors,
                "checked_mx_values": checked,
                "pass": all(v["pass"] for v in scores.values()) and (not errors),
                "stage_seconds": elapsed,
                "input_sha256": [hashlib.sha256(v.tobytes()).hexdigest() for v in inputs],
            }
            results.append(result)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(result), flush=True)
            if not result["pass"]:
                raise AssertionError("original HC/QA comparison failed")
    finally:
        worker.close()
