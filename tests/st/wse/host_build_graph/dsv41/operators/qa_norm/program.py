# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Original-input QA norm standalone and fused-entry validation."""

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
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.reference.operators import qa_norm as golden

SOURCE_DIR = Path(__file__).resolve().parent

N = 512128

PACKET = 483648

WIRE = 27904

PREFIX = 511616

OBSERVE = 512000

STAGES = ["prepare_qr_packet", "gather_qr_packet", "prepare_window_packet"]

OFF = [0, 20480, 20736, 24832, 25856, 26368, 26496, 27264, WIRE, PREFIX, OBSERVE]

EXT = [20480, 256, 4096, 1024, 512, 16, 768, 528, PACKET, 324, 128]


def phases(stage):
    return [stage + 3 * part for part in range(1 if stage == 0 else 2)]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def compile_all():
    compiler = KernelCompiler("wsesim")
    inc = compiler.get_orchestration_include_dirs("host_build_graph") + [str(SOURCE_DIR / "kernels" / "incore")]
    children = []
    for i, name in enumerate(STAGES):
        binary = compiler.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=inc,
            build_dir=str(artifact_path(__file__, "build")),
        )
        children.append((i, CoreCallable.build(signature=[D.INOUT] * 12 + [D.SCALAR, D.SCALAR], binary=binary)))
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/qa_norm.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    return ChipCallable.build(
        signature=[D.INOUT] * 21 + [D.SCALAR],
        func_name="qa_norm_orchestration",
        config_name="qa_norm_config",
        binary=orch,
        children=children,
    )


def upload(w, address, data):
    b = np.ascontiguousarray(data).view("u1").ravel()
    h = w.create_buffer(b.nbytes)
    h.shm.buf[:] = b.tobytes()
    w.copy_to(address, h)
    w.release_buffer(h)


def download(w, address, size):
    h = w.create_buffer(size)
    w.copy_from(h, address)
    b = np.frombuffer(bytes(h.shm.buf), "u1").copy()
    w.release_buffer(h)
    return b


def arena(rank, inputs):
    a = np.zeros(N, "u1")
    row, lane = divmod(rank, 10)
    h = slice(64 * rank, 64 * (rank + 1))
    data = [
        bf16_bytes(inputs["qa"]),
        bf16_bytes(inputs["gamma"][128 * lane : 128 * (lane + 1)]),
        bf16_bytes(inputs["residual"][:, :, h]),
        bf16_bytes(inputs["norm"][:, h]),
        inputs["q"][:, h].tobytes(),
        inputs["qscale"][:, 2 * rank : 2 * rank + 2].tobytes(),
        inputs["coefficients"].tobytes(),
    ]
    for start, value in zip(OFF, data):
        a[start : start + len(value)] = np.frombuffer(value, "u1")
    prefix = np.array([0] + [6036 * i + 768 for i in range(1, 81)], "<u4")
    a[PREFIX : PREFIX + 324] = prefix.view("u1")
    return a


def validate(case, packets, inputs):
    views = {"packet": {i: p.reshape(1, -1) for i, p in enumerate(packets)}}
    original = golden.make_inputs
    golden.make_inputs = lambda unused: inputs
    try:
        errors, checked = golden.check_packet(case, views)
    finally:
        golden.make_inputs = original
    if case == "fixed_batch":
        expected = golden.reference(inputs)["packet"][0].ravel()
        exact = bool(all(np.array_equal(p, expected) for p in packets))
        if not exact:
            errors.append("fixed_batch original byte exact compare failed")
    actual = golden.unpack_qr(packets[0])
    x = inputs["qa"]
    inv = 1 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(1e-20))
    expected = np.frombuffer(bf16_bytes(x * inv * inputs["gamma"]), "<u2").reshape(actual.shape)
    return {
        "errors": errors,
        "checked_bytes": checked,
        "replicas": 80,
        "max_bf16_ulp": int(golden.bf16_ulp(actual, expected).max()),
        "packet_sha256": sha(packets[0]),
        "all_replicas_equal": bool(all(np.array_equal(p, packets[0]) for p in packets)),
    }


def run(cases, out, fused=False, negative=False):
    artifact_path(__file__, "fixtures").mkdir(exist_ok=True)
    program = compile_all()
    if cases == ["compile"]:
        return
    w = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
    )
    handle = w.register(program)
    results = []
    try:
        w.init()
        memory = [w.device_memory(worker_id=d) for d in range(4)]
        local = [[m.get_base_addr(coreid=c) for c in range(30)] for m in memory]
        gm = [m.get_base_addr(memory="global") + 4096 for m in memory]
        for ci, case in enumerate(cases):
            data = golden.make_inputs("random" if case == "generation2" else case)
            if case == "generation2":
                data = dict(data, qa=-data["qa"], norm=-data["norm"], residual=-data["residual"])
            for rank in range(80):
                upload(w, local[rank % 4][rank // 4], arena(rank, data))
            timings = {}
            for stage in [2] if fused else [0, 1]:
                for part, control in enumerate(phases(stage)):
                    taskargs = []
                    for d in range(4):
                        a = TaskArgs()
                        for c in range(20):
                            a.add_tensor(
                                local[d][29 if negative and c == 0 else c].tensor(shapes=(N,), dtype=DataType.UINT8),
                                TensorArgType.INOUT,
                            )
                        a.add_tensor(gm[d].tensor(shapes=(PACKET,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_scalar(control)
                        taskargs.append(a)
                    directory = out / f"{ci}_{case}" / STAGES[stage] / f"phase{part}"
                    directory.mkdir(parents=True, exist_ok=True)
                    config = CallConfig()
                    config.output_prefix = str(directory)
                    config.enable_chip_swimlane = 2

                    def launch(orch, _a, _c):
                        orch.submit_next_level_group(handle, taskargs, config, workers=[0, 1, 2, 3])

                    tick = time.monotonic()
                    try:
                        w.submit(launch).wait(timeout=1200)
                    except (ValueError, RuntimeError) as error:
                        if not negative:
                            raise
                        result = {"negative_rejected": True, "error": str(error)}
                        (out / "negative.json").write_text(json.dumps(result, indent=2))
                        print(result, flush=True)
                        return
                    timings[STAGES[stage]] = timings.get(STAGES[stage], 0) + time.monotonic() - tick
                    print("STAGE", case, STAGES[stage], timings[STAGES[stage]], flush=True)
            if negative:
                raise AssertionError("foreign Core binding accepted")
            packets = [download(w, local[r % 4][r // 4] + WIRE, PACKET) for r in range(80)]
            observed = [
                download(w, local[r % 4][r // 4] + OBSERVE, 128).view("<u4").reshape(4, 8).tolist() for r in range(80)
            ]
            stats = validate(case, packets, data)
            stats.update(
                case=case,
                mode="fused" if fused else "standalone",
                stage_seconds=timings,
                input_hashes={k: sha(v) for k, v in data.items()},
                observed=observed,
                observed_pass=all((o[p][:4] == [r // 4, p, r, 3] for r, o in enumerate(observed) for p in range(4))),
                owners_per_device=[20] * 4,
            )
            np.savez_compressed(
                artifact_path(__file__, "fixtures") / (f"{case}-" + ("fused" if fused else "standalone") + ".npz"),
                packet=packets[0],
            )
            results.append(stats)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(
                "RESULT",
                json.dumps({k: v for k, v in stats.items() if k not in ["observed", "input_hashes"]}),
                flush=True,
            )
            assert not stats["errors"] and stats["observed_pass"]
    finally:
        w.close()
