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
from tests.st.wse.host_build_graph.dsv41.reference.operators import wo_input as golden
from tests.st.wse.host_build_graph.dsv41.reference.values import Tensor

SOURCE_DIR = Path(__file__).resolve().parent

BYTES = 110848

GM_BYTES = 794624

OFF = dict(Fa=0, Heads=32768, Rotation=40960, Packet=43008, Codes=76800, Scales=109568, Prefix=110592, Observe=110720)

ROOTS = [0, 1, 3, 4, 30, 31, 33, 34, 60, 61, 63, 64, 90, 91, 93, 94]

STAGES = ["gather_segments", "pack_wo_head", "collect_wo_heads"]


def phases(stage):
    return [stage + 3 * part for part in range(1 if stage == 1 else 2)]


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return super()._sim_incore_compile_flags(core_type) + ["-ffp-contract=off"]


def compile_all():
    compiler = ExactCompiler("wsesim")
    includes = compiler.get_orchestration_include_dirs("host_build_graph") + [str(SOURCE_DIR / "kernels" / "incore")]
    token = compiler.incore_compile_cache_token("")
    assert "-ffp-contract=off" in token["flags"]
    children = []
    for i, name in enumerate(STAGES):
        binary = compiler.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=includes,
            build_dir=str(artifact_path(__file__, "build")),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR], binary=binary)))
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/native.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return [
        ChipCallable.build(
            signature=[D.INOUT] * (25 if i == 0 else 17) + [D.SCALAR],
            func_name="wo_input_orchestration",
            config_name="wo_input_config",
            binary=orch,
            children=children,
        )
        for i in range(3)
    ]


def make_inputs(case):
    inputs = golden.make_inputs("fixed_batch")
    root = Path(inputs["capture_root"])
    bits = inputs["fa"].data.copy()
    if case == "generation2":
        bits ^= np.uint16(32768)
    elif case == "zero":
        bits[:] = 0
        bits[1, 0, :32] = np.uint16(32768)
    elif case == "boundaries":
        patterns = np.array([0, 32768, 1, 32769, 128, 32896, 32639, 65407, 16256, 49024], dtype="<u2")
        bits[:] = np.resize(patterns, bits.size).reshape(bits.shape)
        bits[7, 63, 32] = 32705
        bits[7, 63, 64] = 32640
        bits[0, 1, 96] = 65408
        bits[0, 1, 128] = 32641

        ties = np.array(
            [
                0.0,
                -0.0,
                3.5,
                -3.5,
                2.125,
                -2.125,
                2.375,
                -2.375,
                2.625,
                -2.625,
                2.875,
                -2.875,
                3.125,
                -3.125,
                3.375,
                -3.375,
            ]
            * 2,
            np.float32,
        )
        bits[0, 0, :32] = np.frombuffer(bf16_bytes(ties), "<u2")
        bits[0, 7, 32:64] = np.uint16(1)
        bits[0, 8, 32:64] = np.uint16(32769)
    elif case != "fixed_batch":
        raise ValueError(case)
    inputs = dict(inputs, fa=Tensor(("token", "head", "feature"), bits, "bf16"))
    cos, sin = [np.fromfile(root / "D96" / (n + ".bin"), "<f4").reshape(8, 64)[:, ::2] for n in ["cos", "sin"]]
    rotation = np.stack((cos, -sin), axis=2).astype("<f4")
    return (inputs, rotation, golden)


def upload(worker, address, value):
    raw = np.ascontiguousarray(value).view(np.uint8).ravel()
    buf = worker.create_buffer(raw.nbytes)
    buf.shm.buf[:] = raw.tobytes()
    worker.copy_to(address, buf)
    worker.release_buffer(buf)


def download(worker, address, size):
    buf = worker.create_buffer(size)
    worker.copy_from(buf, address)
    out = np.frombuffer(bytes(buf.shm.buf), np.uint8).copy()
    worker.release_buffer(buf)
    return out


def initialize(rank, inputs, rotation):
    arena = np.zeros(BYTES, np.uint8)

    def put(off, value):
        raw = np.ascontiguousarray(value).view(np.uint8).ravel()
        arena[off : off + len(raw)] = raw

    if rank in ROOTS:
        t, half = divmod(ROOTS.index(rank), 2)
        put(OFF["Fa"], inputs["fa"].data[t, 32 * half : 32 * (half + 1)])
    if rank < 64:
        put(OFF["Rotation"], rotation)
        put(OFF["Prefix"], np.arange(9, dtype="<u4") * 4224)
    return arena


def sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def run(cases, out):
    programs = compile_all()
    if cases == ["compile"]:
        return
    worker = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
    )
    handles = [worker.register(p) for p in programs]
    results = []
    try:
        worker.init()
        mem = [worker.device_memory(worker_id=i) for i in range(4)]
        local = [[m.get_base_addr(coreid=c) for c in range(24)] for m in mem]
        gm = [m.get_base_addr(memory="global") + 4096 for m in mem]
        for ci, case in enumerate(cases):
            inputs, rotation, golden = make_inputs(case)
            expected = golden.reference(inputs)
            start = time.monotonic()
            print("INPUT", case, flush=True)
            for rank in range(95):
                upload(worker, local[rank % 4][rank // 4], initialize(rank, inputs, rotation))
            times = {}
            for stage, name in enumerate(STAGES):
                begin = time.monotonic()
                for part, control in enumerate(phases(stage)):
                    count = 24 if stage == 0 else 16
                    args = []
                    for d in range(4):
                        a = TaskArgs()
                        for c in range(count):
                            a.add_tensor(local[d][c].tensor(shapes=(BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_tensor(gm[d].tensor(shapes=(GM_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_scalar(control)
                        args.append(a)
                    cfg = CallConfig()
                    cfg.enable_chip_swimlane = 2
                    path = out / f"{ci}_{case}" / name / f"phase{part}"
                    path.mkdir(parents=True, exist_ok=True)
                    cfg.output_prefix = str(path)

                    def launch(orch, _a, _c):
                        orch.submit_next_level_group(handles[stage], args, cfg, workers=[0, 1, 2, 3])

                    worker.submit(launch).wait(timeout=int(os.environ.get("WO_INPUT_TIMEOUT", "180")))

                times[name] = time.monotonic() - begin
            actual_codes = []
            actual_scales = []
            heads = []
            observations = []
            for rank in range(95):
                base = local[rank % 4][rank // 4]
                observations.append(download(worker, base + OFF["Observe"], 128).view("<u4").reshape(4, 8).tolist())
                if rank < 64:
                    actual_codes.append(download(worker, base + OFF["Codes"], 32768).reshape(8, 4096))
                    actual_scales.append(download(worker, base + OFF["Scales"], 1024).reshape(8, 128))
                    heads.append(download(worker, base + OFF["Heads"], 8192).view("<u2").reshape(8, 512))
            actual_codes = np.stack(actual_codes)
            actual_scales = np.stack(actual_scales)
            heads = np.stack(heads)
            ce = int(np.count_nonzero(actual_codes != expected["codes"]))
            se = int(np.count_nonzero(actual_scales != expected["scales"]))
            he = int(np.count_nonzero(heads != inputs["fa"].data.transpose(1, 0, 2)))
            placement = all(
                (
                    row[p][:3] == [r // 4, p, r] and row[p][3] == (7 if r < 64 else 1)
                    for r, row in enumerate(observations)
                    for p in range(4)
                )
            )
            stats = {
                "case": case,
                "codes_exact": ce == 0,
                "scales_exact": se == 0,
                "heads_exact": he == 0,
                "codes_mismatches": ce,
                "scales_mismatches": se,
                "heads_mismatches": he,
                "placement_pass": placement,
                "input_fa_sha256": sha(inputs["fa"].data),
                "rotation_sha256": sha(rotation),
                "codes_sha256": sha(actual_codes),
                "scales_sha256": sha(actual_scales),
                "expected_codes_sha256": sha(expected["codes"]),
                "expected_scales_sha256": sha(expected["scales"]),
                "special_scale_255_count": int(np.sum(actual_scales == 255)),
                "nan_code_127_count": int(np.sum(actual_codes == 127)),
                "stage_seconds": times,
                "elapsed": time.monotonic() - start,
                "observed": observations,
            }
            np.savez(
                artifact_path(__file__, "fixtures") / f"{case}.actual.npz",
                codes=actual_codes,
                scales=actual_scales,
                heads=heads,
            )
            np.savez(artifact_path(__file__, "fixtures") / f"{case}.expected.npz", **expected)
            results.append(stats)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print("RESULT", json.dumps({k: v for k, v in stats.items() if k != "observed"}), flush=True)
            if ce or se or he or (not placement):
                raise AssertionError("WO_input acceptance failed")
    finally:
        worker.close()
