# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import time
from pathlib import Path

import numpy as np
from simpler import Worker
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path, device_ids
from tests.st.wse.host_build_graph.dsv41.reference import ffn_weights as source
from tests.st.wse.host_build_graph.dsv41.reference.operators import ffn as golden

SOURCE_DIR = Path(__file__).resolve().parent

L = json.loads((SOURCE_DIR / "kernels" / "layout.json").read_text())

P = json.loads((SOURCE_DIR / "kernels" / "placement.json").read_text())

PHASES = (
    "ffn_counts",
    "ffn_up",
    "ffn_gather_publish",
    "ffn_gather_consume",
    "ffn_down",
    "ffn_publish_partial",
    "ffn_gather_output",
)

EXCHANGE = 4096 + 120 * 1536 + 120 * 48 + 4 * 120 * 4096


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    c = ExactCompiler("wsesim")
    inc = c.get_orchestration_include_dirs("host_build_graph")
    children = []
    for index, name in enumerate(PHASES):
        binary = c.compile_incore(
            str(SOURCE_DIR / f"kernels/incore/{name}.cpp"),
            core_type="",
            extra_include_dirs=inc,
            build_dir=str(artifact_path(__file__, "build")),
        )
        core = CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR, D.SCALAR], binary=binary)
        children.append((index, core))
    orch = c.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/native.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 31 + [D.SCALAR, D.SCALAR],
        func_name="ffn_orchestration",
        config_name="ffn_config",
        binary=orch,
        children=children,
    )


def initialize(data, rank):
    a = bytearray(L["ArenaBytes"])
    seed = data["options"].get("seed", 41112)
    weights = data["expert_weights"]

    def put(name, value, offset=0):
        raw = value if isinstance(value, bytes) else np.ascontiguousarray(value).tobytes()
        assert offset + len(raw) <= L[name]["bytes"], (name, len(raw), offset)
        start = L[name]["offset"] + offset
        a[start : start + len(raw)] = raw

    for slot, up in enumerate(source.EXPERT_UP):
        if rank in up:
            lane = up.index(rank)
            q, s = data["shards"][slot]
            put("InputCount", np.array([len(q)], "<u8"))
            put("InputQ", q)
            put("InputS", s)
            for part, prefix in [(0, "Gate"), (1, "Up")]:
                w, ws = source.up_weight_bytes(seed, slot, lane, part, weights, data.get("shared_weights"))
                put(prefix + "W", w)
                put(prefix + "S", ws)
        down = source.DOWN_GROUPS[slot]
        if rank in down:
            lane = down.index(rank)
            width = source.DOWN_WIDTHS[slot]
            w, ws = source.down_weight_bytes(seed, slot, lane * width, (lane + 1) * width, weights)
            put("DownW", w, slot * 294912)
            put("DownS", ws, slot * 9216)
    return a


def run(cases, out, build_only):
    program = build()
    if build_only:
        print("BUILD_OK", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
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

    def upload(address, raw):
        b = worker.create_buffer(len(raw))
        b.shm.buf[:] = raw
        worker.copy_to(address, b)
        worker.release_buffer(b)

    def read(address, size):
        b = worker.create_buffer(size)
        worker.copy_from(b, address)
        value = bytes(b.shm.buf)
        worker.release_buffer(b)
        return value

    try:
        worker.init()
        mem = [worker.device_memory(worker_id=d) for d in range(4)]
        bases = [[m.get_base_addr(coreid=c) for c in range(30)] for m in mem]
        gm = [m.get_base_addr(memory="global") + (80 << 20) for m in mem]
        for generation, case in enumerate(cases):
            begin = time.monotonic()
            data = golden.make_inputs(case)
            cap = 8 * max(1, (max((len(q) for q, s in data["shards"])) + 7) // 8)
            expected = golden.reference(data)
            remapped = data["options"].get("remapped", False)

            def addr(r):
                d, c = P[119 - r if remapped else r]
                return bases[d][c]

            for r in range(120):
                upload(addr(r), initialize(data, r))
            started = time.monotonic()
            for phase_index, phase_name in enumerate(PHASES):
                args = []
                for d in range(4):
                    a = TaskArgs()
                    for base in bases[d]:
                        a.add_tensor(base.tensor(shapes=(L["ArenaBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT)
                    a.add_tensor(gm[d].tensor(shapes=(EXCHANGE,), dtype=DataType.UINT8), TensorArgType.INOUT)
                    a.add_scalar(cap)
                    a.add_scalar(2 * phase_index + int(remapped))
                    args.append(a)
                cfg = CallConfig()
                cfg.enable_chip_swimlane = 2
                cfg.output_prefix = str(out / f"{generation}_{case}" / phase_name)

                def launch(orch, _args, _config):
                    orch.submit_next_level_group(handle, args, cfg, workers=[0, 1, 2, 3])

                worker.submit(launch).wait(timeout=1200)
            elapsed = time.monotonic() - started
            raw = [read(addr(r), L["ArenaBytes"]) for r in range(120)]
            actual = {}
            extra = {}
            for slot, (up, down) in enumerate(zip(source.EXPERT_UP, source.DOWN_GROUPS)):
                group = up + tuple(r for r in down if r not in up)
                for name, width, field, stride in [("q", 2304, "FullQ", 16 * 2304), ("s", 72, "FullS", 16 * 72)]:
                    replicas = np.stack(
                        [
                            np.frombuffer(raw[r], "u1", offset=L[field]["offset"] + slot * stride, count=cap * width)
                            .reshape(cap, width)
                            .copy()
                            for r in group
                        ]
                    )
                    actual[f"slot{slot}_expert_full_{name}"] = replicas[:20]
                    extra[f"slot{slot}_{name}_all_{len(group)}_replicas_equal"] = bool(
                        np.array_equal(replicas, np.broadcast_to(replicas[0], replicas.shape))
                    )
                bits = (
                    np.frombuffer(raw[down[0]], "<u2", offset=L["Output"]["offset"] + slot * 163840, count=cap * 5120)
                    .reshape(1, cap, 5120)
                    .copy()
                )
                actual[f"slot{slot}_result"] = (bits.astype("<u4") << 16).view("<f4")
            actual["ffn_sync"] = np.stack(
                [np.frombuffer(r, "u1", offset=L["Phases"]["offset"], count=32).reshape(1, 32).copy() for r in raw]
            )
            metrics = {}
            for name, ref in expected.items():
                a = actual[name]
                assert a.shape == ref.shape
                if name.endswith("_result"):
                    delta = a.astype("f8") - ref.astype("f8")
                    nrms = float(np.linalg.norm(delta) / max(np.linalg.norm(ref.astype("f8")), 1e-30))
                    ok = bool(
                        np.isfinite(delta).all()
                        and np.all(np.abs(delta) <= 0.002 + 0.016 * np.abs(ref))
                        and (nrms <= 0.008)
                    )
                    metrics[name] = {"pass": ok, "max_abs": float(np.max(np.abs(delta))), "nrms": nrms}
                else:
                    metrics[name] = {
                        "pass": bool(np.array_equal(a, ref)),
                        "mismatches": int(np.count_nonzero(a != ref)),
                    }
            artifact_path(__file__, "fixtures").mkdir(exist_ok=True)
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.actual.npz", **actual)
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.expected.npz", **expected)
            result = {
                "case": case,
                "generation": generation,
                "capacity": cap,
                "rows": [len(q) for q, s in data["shards"]],
                "remapped": remapped,
                "pass": all(v["pass"] for v in metrics.values()) and all(extra.values()),
                "metrics": metrics,
                "replica_checks": extra,
                "host_elapsed_seconds": elapsed,
                "total_seconds": time.monotonic() - begin,
            }
            results.append(result)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(result), flush=True)
            if not result["pass"]:
                raise AssertionError("original FFN golden mismatch")
    finally:
        worker.close()
