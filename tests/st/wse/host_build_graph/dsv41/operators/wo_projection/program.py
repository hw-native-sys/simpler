# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent original-input WO migration runner; no deploykit transformation."""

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
from tests.st.wse.host_build_graph.dsv41.common.layout import read_layout
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path, device_ids
from tests.st.wse.host_build_graph.dsv41.reference.attention import grouped_wo
from tests.st.wse.host_build_graph.dsv41.reference.numerics import mx_decode
from tests.st.wse.host_build_graph.dsv41.reference.operators import wo_projection as golden
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize

SOURCE_DIR = Path(__file__).resolve().parent

LAYOUT = read_layout(SOURCE_DIR / "kernels" / "incore/layout.h")

BYTES = 1682688

SHARED_BYTES = 64 * 8 * 5120 * 4 * 2 + 64 * 8 * 5120 * 2

STAGES = ["project_wo_a", "project_wo_b", "reduce_wo", "gather_segments"]


def phases(stage):
    """Encode native publication/reduction/readout boundaries without changing logical stage IDs."""
    return tuple(stage + 4 * phase for phase in range(4 if stage == 2 else 1))


def sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def compile_all():
    compiler = KernelCompiler("wsesim")
    inc = compiler.get_orchestration_include_dirs("host_build_graph") + [str(SOURCE_DIR / "kernels" / "incore")]
    children = []
    for i, stage in enumerate(STAGES):
        binary = compiler.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{stage}.cpp"),
            core_type="",
            extra_include_dirs=inc,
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
            signature=[D.INOUT] * (21 if i == 3 else 17) + [D.SCALAR],
            func_name="wo_orchestration",
            config_name="wo_config",
            binary=orch,
            children=children,
        )
        for i in range(4)
    ]


def inputs(case):
    data = golden.make_inputs("native_grouped_projection" if case == "native_grouped_projection" else "fixed_batch")
    if case == "zero":
        data = dict(data, codes=np.zeros_like(data["codes"]), scales=np.zeros_like(data["scales"]))
    elif case == "generation2":
        data = dict(data, codes=np.bitwise_xor(data["codes"], np.uint8(128)))
    return (data, golden)


def arena(rank, data):
    a = np.zeros(BYTES, np.uint8)
    g, j = divmod(rank, 8)

    def put(name, value):
        b = np.ascontiguousarray(value).view(np.uint8).ravel()
        start = LAYOUT[name]
        a[start : start + len(b)] = b

    put("Codes", data["codes"].reshape(8, 8, 4096)[:, g])
    put("Scales", data["scales"].reshape(8, 8, 128)[:, g])
    put("Wa", data["wa"][g, 4 * j : 4 * j + 4].transpose(1, 0, 2).reshape(4096, 128))
    put("Sa", data["sa"][g, :, 128 * j : 128 * j + 128, :].transpose(1, 0, 2).reshape(128, 128))
    k = rank * 128
    put("Wb", data["wb"][:, k : k + 128, :].transpose(1, 0, 2).reshape(128, 5120))
    put("Sb", data["sb"][2 * rank : 2 * rank + 2].transpose(1, 0, 2).reshape(5120, 4))
    return a


def upload(worker, address, data):
    view = np.ascontiguousarray(data).view(np.uint8).ravel()
    handle = worker.create_buffer(view.nbytes)
    handle.shm.buf[:] = view.tobytes()
    worker.copy_to(address, handle)
    worker.release_buffer(handle)


def download(worker, address, size):
    handle = worker.create_buffer(size)
    worker.copy_from(handle, address)
    result = np.frombuffer(bytes(handle.shm.buf), np.uint8).copy()
    worker.release_buffer(handle)
    return result


def bf(b):
    return (b.view("<u2").astype("<u4") << 16).view("<f4")


def check(actual, expected):
    diff = np.abs(actual - expected)
    tol = 0.002 + 0.016 * np.abs(expected)
    nrms = float(np.sqrt(np.mean((actual - expected) ** 2)) / max(float(np.sqrt(np.mean(expected**2))), 1e-30))
    return dict(
        max_abs=float(diff.max()),
        nrms=nrms,
        tolerance_bad=int(np.sum(diff > tol)),
        pass_original_tolerance=bool((diff <= tol).all() and nrms <= 0.008),
    )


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
        memory = [worker.device_memory(worker_id=d) for d in range(4)]
        local = [[memory[d].get_base_addr(coreid=c) for c in range(20)] for d in range(4)]
        gm = [m.get_base_addr(memory="global") + 4096 for m in memory]
        for ci, case in enumerate(cases):
            started = time.monotonic()
            data, golden = inputs(case)
            print("INPUT", case, flush=True)
            expected = golden.reference(data)["attention_out"]
            np.save(artifact_path(__file__, "fixtures") / f"{case}.expected.npy", expected)
            for rank in range(80):
                value = arena(rank, data) if rank < 64 else np.zeros(BYTES, np.uint8)
                upload(worker, local[rank % 4][rank // 4], value)
            stage_times = {}
            for stage in range(4):
                for phase, code in enumerate(phases(stage)):
                    taskargs = []
                    count = 20 if stage == 3 else 16
                    for d in range(4):
                        a = TaskArgs()
                        for c in range(count):
                            a.add_tensor(local[d][c].tensor(shapes=(BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_tensor(gm[d].tensor(shapes=(SHARED_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
                        a.add_scalar(code)
                        taskargs.append(a)
                    config = CallConfig()
                    config.enable_chip_swimlane = 2
                    directory = out / f"{ci}_{case}" / STAGES[stage] / f"phase{phase}"
                    directory.mkdir(parents=True, exist_ok=True)
                    config.output_prefix = str(directory)

                    def launch(orch, _a, _c):
                        orch.submit_next_level_group(handles[stage], taskargs, config, workers=[0, 1, 2, 3])

                    tick = time.monotonic()
                    worker.submit(launch).wait(timeout=int(os.environ.get("WO_TASK_TIMEOUT", "300")))
                    stage_times[STAGES[stage]] = stage_times.get(STAGES[stage], 0) + time.monotonic() - tick
                    print("STAGE", case, STAGES[stage], stage_times[STAGES[stage]], flush=True)
            outputs = []
            complete = []
            fp32 = []
            observed = []
            quant_codes = []
            quant_scales = []
            for rank in range(80):
                address = local[rank % 4][rank // 4]
                outputs.append(bf(download(worker, address + LAYOUT["Output"], 1024)).reshape(8, 64))
                observed.append(download(worker, address + LAYOUT["Observe"], 128).view("<u4").reshape(4, 8).tolist())
                if rank < 64:
                    quant_codes.append(download(worker, address + LAYOUT["Q"], 1024).reshape(8, 128))
                    quant_scales.append(download(worker, address + LAYOUT["S"], 32).reshape(8, 4))
                    complete.append(bf(download(worker, address + LAYOUT["Complete"], 81920)).reshape(8, 5120))
                    fp32.append(download(worker, address + LAYOUT["Partial"], 163840).view("<f4").reshape(8, 5120))
            actual = np.stack(outputs)
            full = expected.transpose(1, 0, 2).reshape(8, 5120)
            replicas = np.stack(complete)
            partials = np.stack(fp32)

            _, midpoint = grouped_wo(
                mx_decode(data["codes"], data["scales"]).reshape(8, 8, 4096),
                data["wa"],
                data["sa"],
                data["wb"],
                data["sb"],
                widths=(128,) * 8,
            )
            qc, qs = quantize(midpoint, "ocp_e4m3")
            stats = check(actual, expected)
            stats["quant_codes_exact"] = bool(
                all(np.array_equal(quant_codes[r], qc[r // 8, :, 128 * (r % 8) : 128 * (r % 8 + 1)]) for r in range(64))
            )
            stats["quant_scales_exact"] = bool(
                all(np.array_equal(quant_scales[r], qs[r // 8, :, 4 * (r % 8) : 4 * (r % 8 + 1)]) for r in range(64))
            )
            stats["replicas"] = check(replicas, np.broadcast_to(full, replicas.shape))
            stats["replica_bits_equal"] = bool(np.all(replicas.view("<u4") == replicas[0].view("<u4")))
            stats["fp32_replica_bits_equal"] = bool(np.all(partials.view("<u4") == partials[0].view("<u4")))
            stats["observed_placement_pass"] = all(
                (
                    o[pe][:3] == [r // 4, pe, r] and o[pe][3] == (15 if r < 64 else 8)
                    for r, o in enumerate(observed)
                    for pe in range(4)
                )
            )
            stats["compute_counts"] = [16] * 4
            stats["gather_counts"] = [20] * 4
            stats.update(
                case=case,
                input_hashes={k: sha(v) for k, v in data.items()},
                actual_sha=sha(actual),
                expected_sha=sha(expected),
                elapsed=time.monotonic() - started,
                stage_seconds=stage_times,
                observed=observed,
            )
            np.savez(
                artifact_path(__file__, "fixtures") / f"{case}.actual.npz",
                attention_out=actual,
                complete=replicas,
                partial=partials,
            )
            results.append(stats)
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print(
                "RESULT",
                case,
                json.dumps({k: v for k, v in stats.items() if k not in ["observed", "input_hashes"]}),
                flush=True,
            )
            if (
                not stats["pass_original_tolerance"]
                or not stats["replicas"]["pass_original_tolerance"]
                or (not stats["observed_placement_pass"])
                or (not stats["quant_codes_exact"])
                or (not stats["quant_scales_exact"])
            ):
                raise AssertionError("full WO acceptance failed; inspect results.json")
    finally:
        worker.close()
