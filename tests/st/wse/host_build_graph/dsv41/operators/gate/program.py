# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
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
from tests.st.wse.host_build_graph.dsv41.reference.contracts import EXPERT_UP
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.reference.operators import gate as golden
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize

SOURCE_DIR = Path(__file__).resolve().parent

L = json.loads((SOURCE_DIR / "kernels" / "layout.json").read_text())

P = json.loads((SOURCE_DIR / "kernels" / "placement.json").read_text())

STAGES = [
    "gate_partial",
    "gate_sum",
    "gate_select",
    "gate_to_roots",
    "gate_route",
    "pack_routed_input",
    "gate_dispatch",
    "pack_shared_input",
]

EXCHANGE = 2 * 80 * 8 * 384 * 4


def phases(stage):
    return [stage + 8 * part for part in range(3 if stage == 1 else 2 if stage in (3, 6) else 1)]


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    c = ExactCompiler("wsesim")
    inc = c.get_orchestration_include_dirs("host_build_graph")
    children = []
    for i, name in enumerate(STAGES):
        b = c.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=inc,
            build_dir=str(artifact_path(__file__, "build")),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR], binary=b)))
    orch = c.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/native.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 31 + [D.SCALAR],
        func_name="gate_entry",
        config_name="gate_config",
        binary=orch,
        children=children,
    )


def make_inputs(case):
    d = golden.make_inputs("fixed_batch")
    if case == "second":
        d = dict(d, local=-d["local"] * 0.5, external=-d["external"] * 2)
    if case == "zero":
        d = dict(d, local=np.zeros_like(d["local"]), external=np.zeros_like(d["external"]))
    d["external_mx"] = quantize(d["external"], "ocp_e4m3")
    return d


def initialize(d, rank):
    a = bytearray(L["ArenaBytes"])

    def put(n, v):
        raw = v if isinstance(v, bytes) else np.ascontiguousarray(v).tobytes()
        assert len(raw) <= L[n]["bytes"], (n, len(raw))
        offset = L[n]["offset"]
        a[offset : offset + len(raw)] = raw

    if rank < 80:
        put("X", bf16_bytes(d["local"][:, rank * 64 : (rank + 1) * 64]))
        put("Weight", bf16_bytes(d["weights"][:, rank * 64 : (rank + 1) * 64].T))
    if rank < 8:
        put("Bias", d["bias"])
    for slot, members in enumerate(EXPERT_UP):
        if rank not in members:
            continue
        lane = members.index(rank)
        rows = d["options"]["slot_rows"][slot]
        put("Meta", np.array([slot + 1, lane, len(rows), len(d["external"])], "<u4"))
        if lane == 0:
            put("Requests", np.asarray(rows, "<u4").reshape(-1, 2))
            if slot < 3:
                put("ExternalQ", d["external_mx"][0])
                put("ExternalS", d["external_mx"][1])
    return a


def compare(a, b, floating):
    assert a.shape == b.shape, (a.shape, b.shape)
    if floating:
        delta = a.astype("f8") - b.astype("f8")
        nrms = float(np.linalg.norm(delta) / max(np.linalg.norm(b.astype("f8")), 1e-30))
        return (
            bool(np.isfinite(delta).all() and np.all(np.abs(delta) <= 1e-05 + 0.0001 * np.abs(b)) and (nrms <= 0.008)),
            {"max_abs": float(np.max(np.abs(delta))), "nrms": nrms},
        )
    return (bool(np.array_equal(a, b)), {"mismatches": int(np.count_nonzero(a != b))})


def run(cases, out, build_only):
    program = build()
    if build_only:
        print("BUILD_OK", flush=True)
        return
    worker = Worker(
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
        transport="local",
    )
    handle = worker.register(program)
    results = []
    out.mkdir(parents=True, exist_ok=True)

    def upload(address, raw):
        b = worker.create_buffer(len(raw))
        b.shm.buf[:] = raw
        worker.copy_to(address, b)
        worker.release_buffer(b)

    def read(address, n):
        b = worker.create_buffer(n)
        worker.copy_from(b, address)
        value = bytes(b.shm.buf)
        worker.release_buffer(b)
        return value

    try:
        worker.init()
        m = [worker.device_memory(worker_id=d) for d in range(4)]
        base = [[v.get_base_addr(coreid=c) for c in range(30)] for v in m]
        gm = [v.get_base_addr(memory="global") + (80 << 20) for v in m]

        def addr(rank):
            d, c = P[rank]
            return base[d][c]

        for generation, case in enumerate(cases):
            d = make_inputs(case)
            expected = golden.reference(d)
            for rank in range(120):
                upload(addr(rank), initialize(d, rank))
            seconds = {}
            for stage, name in enumerate(STAGES):
                begin = time.monotonic()
                for part, control in enumerate(phases(stage)):
                    args = []
                    for dev in range(4):
                        a = TaskArgs()
                        for b in base[dev]:
                            a.add_tensor(b.tensor(shapes=(L["ArenaBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_tensor(gm[dev].tensor(shapes=(EXCHANGE,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_scalar(control)
                        args.append(a)
                    cfg = CallConfig()
                    cfg.enable_chip_swimlane = 2
                    cfg.output_prefix = str(out / f"{generation}_{case}" / name / f"phase{part}")

                    def submit(orch, _a, _c):
                        orch.submit_next_level_group(handle, args, cfg, workers=[0, 1, 2, 3])

                    worker.submit(submit).wait(timeout=600)

                seconds[name] = time.monotonic() - begin
            raw = [read(addr(r), L["ArenaBytes"]) for r in range(120)]

            def field(r, n, dtype, shape):
                return (
                    np.frombuffer(raw[r], dtype=dtype, offset=L[n]["offset"], count=int(np.prod(shape)))
                    .reshape(shape)
                    .copy()
                )

            selection = np.stack([field(r, "Selection", "u1", (48,)) for r in range(8)])
            actual = {
                "selected": selection[:, :24].copy().reshape(8, 1, 24),
                "weights": selection[:, 24:].copy().view("<f4").reshape(8, 1, 6),
            }
            for slot, members in enumerate(EXPERT_UP):
                prefix = f"slot{slot}_"
                root = members[0]
                actual[prefix + "slot_count"] = np.stack([field(r, "Count", "u1", (1, 8)) for r in members])
                actual[prefix + "expert_input_q"] = np.stack([field(r, "InputQ", "u1", (16, 5120)) for r in members])
                actual[prefix + "expert_input_s"] = np.stack([field(r, "InputS", "u1", (16, 160)) for r in members])
                if slot < 3:
                    actual[prefix + "map"] = field(root, "Map", "u1", (1, 16, 8))
                    pair = field(root, "Pair", "u1", (16, 8))
                    for row in range(16):
                        actual[prefix + f"index_{row}"] = pair[row, :4].copy().reshape(1, 1, 4)
                        actual[prefix + f"weight_{row}"] = pair[row, 4:].copy().view("<f4").reshape(1, 1, 1)
            metrics = {}
            for name, value in expected.items():
                ok, metric = compare(actual[name], value, name == "weights" or "_weight_" in name)
                metrics[name] = {"pass": ok, **metric}
            artifact_path(__file__, "fixtures").mkdir(exist_ok=True)
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.actual.npz", **actual)
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.expected.npz", **expected)
            result = {
                "case": case,
                "generation": generation,
                "pass": all(v["pass"] for v in metrics.values()),
                "metrics": metrics,
                "stage_seconds": seconds,
                "input_sha256": {
                    k: hashlib.sha256(d[k].tobytes()).hexdigest() for k in ["local", "external", "weights", "bias"]
                },
            }
            results.append(result)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(
                "RESULT",
                json.dumps(
                    {
                        "case": case,
                        "pass": result["pass"],
                        "failed": {k: v for k, v in metrics.items() if not v["pass"]},
                    }
                ),
                flush=True,
            )
            if not result["pass"]:
                raise AssertionError("original gate golden failed")
    finally:
        worker.close()
