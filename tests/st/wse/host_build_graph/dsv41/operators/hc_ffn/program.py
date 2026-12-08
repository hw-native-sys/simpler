# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original HC_FFN inputs/reference; all candidate computations execute in WSE."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path, device_ids
from tests.st.wse.host_build_graph.dsv41.reference.operators import hc_ffn as golden

SOURCE_DIR = Path(__file__).resolve().parent

L = json.loads((SOURCE_DIR / "kernels" / "layout.json").read_text())

STAGES = ["post_and_mix_ffn", "reduce_ffn_stats", "normalize_ffn_owner"]

EXCHANGE = 2 * 80 * 8 * 32 * 4


def phases(stage):
    return [stage + 3 * part for part in range(3 if stage in (1,) else 1)]


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    compiler = ExactCompiler("wsesim")
    include = compiler.get_orchestration_include_dirs("host_build_graph")
    children = []
    for i, name in enumerate(STAGES):
        binary = compiler.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=include,
            build_dir=str(artifact_path(__file__, "build")),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR], binary=binary)))
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/native.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 21 + [D.SCALAR],
        func_name="hcffn_entry",
        config_name="hcffn_config",
        binary=orch,
        children=children,
    )


def inputs(case):
    data = golden.make_inputs("fixed_batch")
    if case == "second":
        data = dict(data)
        data["residual"] = data["residual"].copy() ^ np.uint16(32768)
        data["attention"] = data["attention"].copy() ^ np.uint16(32768)
    if case == "zero":
        data = dict(data, residual=np.zeros_like(data["residual"]), attention=np.zeros_like(data["attention"]))
    return data


def arena(data, rank):
    a = bytearray(L["ArenaBytes"])
    root = Path(data["native_root"])
    pre = root / "ffn-hc-950"
    fn = np.fromfile(pre / "fn.bin", "<f4").reshape(24, 4, 5120)[:, :, 64 * rank : 64 * (rank + 1)].copy()
    bits = fn.view("<u4")
    rounded = bits + np.uint32(4096) & np.uint32(4294959104)
    fn = np.where(bits & 2139095040 == 2139095040, bits, rounded).view("<f4")
    weight = np.zeros((4, 64, 32), "<f4")
    weight[:, :, :24] = fn.transpose(1, 2, 0)

    def put(name, value):
        raw = np.ascontiguousarray(value).tobytes()
        assert len(raw) == L[name]["bytes"], (name, len(raw), L[name])
        o = L[name]["offset"]
        a[o : o + len(raw)] = raw

    put("Residual", data["residual"][:, :, 64 * rank : 64 * (rank + 1)])
    put("Attention", data["attention"][:, 64 * rank : 64 * (rank + 1)])
    put("Previous", data["coeff"])
    put("Fn", weight)
    put("Gamma", np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2")[64 * rank : 64 * (rank + 1)])
    put("Scales", np.fromfile(pre / "scales.bin", "<f4"))
    put("Bias", np.fromfile(pre / "base.bin", "<f4"))
    return a


def compare(actual, expected, coef):
    d = actual.astype("f8") - expected.astype("f8")
    atol, rtol = (1e-05, 0.0001) if coef else (0.002, 0.016)
    nrms = max(
        (
            float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
            for a, b in zip(actual.astype("f8"), expected.astype("f8"))
        )
    )
    return {
        "pass": bool(np.isfinite(d).all() and np.all(np.abs(d) <= atol + rtol * np.abs(expected)) and (nrms <= 0.008)),
        "max_abs": float(np.max(np.abs(d))),
        "max_owner_nrms": nrms,
        "exact": bool(np.array_equal(actual, expected)),
        "shape": list(actual.shape),
    }


def run(cases, out, build_only):
    program = build()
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
    handle = worker.register(program)
    results = []

    def upload(address, raw):
        b = worker.create_buffer(len(raw))
        b.shm.buf[:] = raw
        worker.copy_to(address, b)
        worker.release_buffer(b)

    def read(address, size):
        b = worker.create_buffer(size)
        worker.copy_from(b, address)
        raw = bytes(b.shm.buf)
        worker.release_buffer(b)
        return raw

    try:
        worker.init()
        mem = [worker.device_memory(worker_id=d) for d in range(4)]
        bases = [[m.get_base_addr(coreid=c) for c in range(20)] for m in mem]
        gm = [m.get_base_addr(memory="global") + (80 << 20) for m in mem]
        for generation, case in enumerate(cases):
            data = inputs(case)
            expected = golden.reference(data)
            artifact_path(__file__, "fixtures").mkdir(exist_ok=True)
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.expected.npz", **expected)
            for rank in range(80):
                upload(bases[rank % 4][rank // 4], arena(data, rank))
            elapsed = {}
            for stage, name in enumerate(STAGES):
                begin = time.monotonic()
                for part, control in enumerate(phases(stage)):
                    args = []
                    for d in range(4):
                        a = TaskArgs()
                        for b in bases[d]:
                            a.add_tensor(b.tensor(shapes=(L["ArenaBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_tensor(gm[d].tensor(shapes=(EXCHANGE,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_scalar(control)
                        args.append(a)
                    cfg = CallConfig()
                    cfg.enable_chip_swimlane = 2
                    cfg.output_prefix = str(out / f"{generation}_{case}" / name / f"phase{part}")

                    def launch(orch, _a, _cfg):
                        orch.submit_next_level_group(handle, args, cfg, workers=[0, 1, 2, 3])

                    worker.submit(launch).wait(timeout=600)
                elapsed[name] = time.monotonic() - begin
            actual = {k: [] for k in ["post_z", "xffn", "ffn_coeff"]}
            for rank in range(80):
                raw = read(bases[rank % 4][rank // 4], L["ArenaBytes"])
                for key, field, dtype, shape in [
                    ("post_z", "PostZ", "<u2", (32, 64)),
                    ("xffn", "Norm", "<u2", (8, 64)),
                    ("ffn_coeff", "Coefficients", "<f4", (8, 24)),
                ]:
                    value = (
                        np.frombuffer(raw, dtype=dtype, offset=L[field]["offset"], count=int(np.prod(shape)))
                        .reshape(shape)
                        .copy()
                    )
                    if dtype == "<u2":
                        value = (value.astype("<u4") << 16).view("<f4")
                    actual[key].append(value)
            actual = {k: np.stack(v) for k, v in actual.items()}
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.actual.npz", **actual)
            metrics = {name: compare(actual[name], value, name == "ffn_coeff") for name, value in expected.items()}
            result = {
                "case": case,
                "generation": generation,
                "metrics": metrics,
                "pass": all(x["pass"] for x in metrics.values()),
                "stage_seconds": elapsed,
                "input_sha256": {
                    k: hashlib.sha256(data[k].tobytes()).hexdigest() for k in ["attention", "residual", "coeff"]
                },
            }
            results.append(result)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(result), flush=True)
            if not result["pass"]:
                raise AssertionError("original HC_FFN golden mismatch")
    finally:
        worker.close()
