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
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path, device_ids
from tests.st.wse.host_build_graph.dsv41.reference.numerics import F4, bf16, decode_fp8
from tests.st.wse.host_build_graph.dsv41.reference.operators import c1_reuse_fa as golden

SOURCE_DIR = Path(__file__).resolve().parent

ARENA = 1441792

OFF = {
    "source_selection": 1405312,
    "q": 0,
    "window": 32768,
    "visible": 172032,
    "selection": 172544,
    "table": 174720,
    "sink": 553088,
}


class Compiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return super()._sim_incore_compile_flags(core_type) + ["-ffp-contract=off", "-DPTO_CPU_MAX_THREADS=1"]


def build():
    c = Compiler("wsesim")
    inc = c.get_orchestration_include_dirs("host_build_graph")
    children = []
    for i, name in enumerate(["gather", "fetch", "attention"]):
        p = artifact_path(__file__, "build") / f"{name}.so"
        binary = c.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=inc,
            build_dir=str(artifact_path(__file__, "build")),
        )
        p.write_bytes(binary)
        children.append((i, CoreCallable.build(signature=[D.INOUT, D.IN, D.INOUT] + [D.SCALAR] * 4, binary=binary)))
    binary = c.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/entry.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    artifact_path(__file__, "build/orchestration.so").write_bytes(binary)
    return ChipCallable.build(
        signature=[D.IN, D.INOUT] + [D.INOUT] * 30 + [D.SCALAR] * 3,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


def upload(worker, dst, data):
    data = bytes(data)
    b = worker.create_buffer(len(data))
    b.shm.buf[:] = data
    worker.copy_to(dst, b)
    worker.release_buffer(b)


def download(worker, src, n):
    if not n:
        return b""
    b = worker.create_buffer(n)
    worker.copy_from(b, src)
    v = bytes(b.shm.buf)
    worker.release_buffer(b)
    return v


def execute(cases, output, fault=None):  # noqa: PLR0912, PLR0915 - one complete multi-stage protocol case
    output.mkdir(parents=True, exist_ok=True)
    program = build()
    results = []
    worker = Worker(
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
        transport="local",
    )
    handle = worker.register(program)
    try:
        worker.init()
        mem = [worker.device_memory(worker_id=d) for d in range(4)]
        arenas = [[mem[d].get_base_addr(coreid=core) for core in range(30)] for d in range(4)]
        pool = mem[0].get_base_addr(memory="global") + 16777216
        mail = mem[0].get_base_addr(memory="global") + 33554432
        for iteration, case in enumerate(cases):
            inputs = golden.make_inputs("full_640" if case in ["full_640", "generation2"] else "fixed_batch")
            if case == "generation2":
                inputs["q"] = inputs["q"] ^ np.uint16(32768)
                inputs["sink"] = inputs["sink"] + 0.125
            if case == "zero":
                inputs["visible"][:] = -1
                inputs["ids"] = [np.empty(0, "<i4") for _ in range(8)]
            expected = golden.reference(inputs)["attention"]
            digest = hashlib.sha256()
            upload(worker, pool, inputs["pool"].tobytes())
            upload(worker, mail, bytes(10512416))
            for d in range(4):
                for core in range(30):
                    upload(worker, arenas[d][core], bytes(ARENA))
                for local in range(4):
                    group = 4 * d + local
                    token = group // 2
                    half = group % 2
                    header = np.full(513, -1, "<i4")
                    ids = inputs["ids"][token]
                    header[0] = len(ids)
                    header[1 : len(ids) + 1] = ids
                    if fault == "page":
                        header[1] = 128 * len(inputs["table"])
                    arena = np.zeros(ARENA, "u1")
                    for key, array in [
                        ("q", inputs["q"][token, half * 32 : (half + 1) * 32]),
                        ("window", inputs["window"]),
                        ("visible", inputs["visible"][token]),
                        ("table", inputs["table"]),
                        ("sink", inputs["sink"][half * 32 : (half + 1) * 32]),
                    ]:
                        blob = np.ascontiguousarray(array).tobytes()
                        arena[OFF[key] : OFF[key] + len(blob)] = np.frombuffer(blob, "u1")
                        digest.update(blob)
                    for lane in range(5):
                        image = arena.copy()
                        if lane == 0 and local % 2 == 0:
                            image[1405312 : 1405312 + 2052] = header.view("u1")
                        upload(worker, arenas[d][6 * lane + (local if local < 2 else local + 1)], image.tobytes())
            t = time.monotonic()
            run = output / f"{iteration}_{case}"
            run.mkdir(exist_ok=True)

            def arguments(phase):
                all_args = []
                for d in range(4):
                    a = TaskArgs()
                    a.add_tensor(
                        (mem[d].get_base_addr(memory="global") + 16777216).tensor(
                            shapes=(inputs["pool"].nbytes,), dtype=DataType.UINT8
                        ),
                        TensorArgType.INPUT,
                    )
                    a.add_tensor(
                        (mem[d].get_base_addr(memory="global") + 33554432).tensor(
                            shapes=(10512416,), dtype=DataType.UINT8
                        ),
                        TensorArgType.INOUT,
                    )
                    for i, address in enumerate(arenas[d]):
                        if fault == "foreign" and d == 0 and (i == 0):
                            address = mem[d].get_base_addr(coreid=29)
                        a.add_tensor(address.tensor(shapes=(ARENA,), dtype=DataType.UINT8), TensorArgType.INOUT)
                    for scalar in [phase, len(inputs["table"]), len(inputs["pool"])]:
                        a.add_scalar(scalar)
                    all_args.append(a)
                return all_args

            for stage, phase in enumerate([0, 1, 2]):
                cfg = CallConfig()
                cfg.enable_chip_swimlane = 2
                cfg.output_prefix = str(
                    run / f"{stage}_{['gather_segments', 'fetch_sparse_shard', 'execute_sparse_attn'][phase]}"
                )
                all_args = arguments(phase)

                def submit(orch, _args, _config):
                    orch.submit_next_level_group(handle, all_args, cfg, workers=list(range(4)))

                worker.submit(submit).wait(timeout=600)
            actual = []
            observed = []
            fetch_exact = True
            selection_exact = True
            lengths_exact = True
            placement_exact = True
            decoded_exact = True
            for d in range(4):
                for local in range(4):
                    raw = download(worker, arenas[d][local if local < 2 else local + 1] + 520192, 32768)
                    actual.append(np.frombuffer(raw, "<u2").reshape(32, 512))
                    for lane in range(5):
                        core_address = arenas[d][6 * lane + (local if local < 2 else local + 1)]
                        selected = inputs["ids"][(4 * d + local) // 2]
                        header = np.full(513, -1, "<i4")
                        header[0] = len(selected)
                        header[1 : 1 + len(selected)] = selected
                        selection_exact &= download(worker, core_address + OFF["selection"], 2052) == header.tobytes()
                        count = min(128, max(0, len(selected) - 128 * (lane - 1))) if lane else 0
                        lengths = np.frombuffer(download(worker, core_address + 216192, 8), "<u4")
                        lengths_exact &= np.array_equal(lengths, [0 if lane else 128, count])
                        obs = np.frombuffer(
                            download(worker, arenas[d][6 * lane + (local if local < 2 else local + 1)] + 552960, 64),
                            "<u4",
                        ).reshape(4, 4)
                        observed.append(obs.tolist())
                        placement_exact &= bool(
                            np.array_equal(
                                obs[:, :3],
                                np.array(
                                    [
                                        [6 * lane + (local if local < 2 else local + 1), pe, 4 * d + local]
                                        for pe in range(4)
                                    ]
                                ),
                            )
                        )
                        if lane:
                            ids = inputs["ids"][(4 * d + local) // 2][128 * (lane - 1) : 128 * lane]
                            slots = 128 * inputs["table"][ids // 128].astype("int64") + ids % 128
                            got = download(
                                worker,
                                arenas[d][6 * lane + (local if local < 2 else local + 1)] + 175232,
                                len(ids) * 320,
                            )
                            fetch_exact &= got == np.ascontiguousarray(inputs["pool"][slots]).tobytes()
                        reference_kv = np.zeros((128, 512), "f4")
                        if lane:
                            packed = inputs["pool"][slots]
                            codes = packed[:, :256]
                            nib = np.stack((codes & 15, codes >> 4), axis=-1)
                            scales = (packed[:, 256:].copy().view("<u2").astype("<u4") << 16).view("<f4")
                            if len(packed):
                                reference_kv[: len(packed)] = bf16(
                                    F4[nib].reshape(-1, 32, 16) * scales[:, :, None]
                                ).reshape(-1, 512)
                        else:
                            vis = inputs["visible"][(4 * d + local) // 2]
                            valid = vis >= 0
                            packed = inputs["window"][vis[valid]]
                            scales = (packed[:, 512:].copy().view("<u2").astype("<u4") << 16).view("<f4")
                            reference_kv[valid] = bf16(
                                decode_fp8(packed[:, :512]).reshape(-1, 16, 32) * scales[:, :, None]
                            ).reshape(-1, 512)
                        decoded = np.frombuffer(
                            download(
                                worker, arenas[d][6 * lane + (local if local < 2 else local + 1)] + 216320, 131072
                            ),
                            "<u2",
                        )
                        expected_bits = (reference_kv.view("<u4") >> 16).astype("<u2").ravel()
                        match = np.array_equal(decoded, expected_bits)
                        if not match and decoded_exact:
                            np.savez(
                                run / "decoded-first-mismatch.npz",
                                actual=decoded,
                                expected=expected_bits,
                                owner=np.array([d, local, lane]),
                            )
                        decoded_exact &= match
            actual = (np.stack(actual).astype("<u4") << 16).view("<f4")
            diff = np.abs(actual - expected)
            tol = 0.002 + 0.016 * np.abs(expected)
            nrms = (
                float(np.sqrt(np.mean((actual - expected) ** 2)) / np.sqrt(np.mean(expected**2)))
                if np.any(expected)
                else 0
            )
            ok = bool(
                np.all(diff <= tol)
                and nrms <= 0.008
                and fetch_exact
                and selection_exact
                and lengths_exact
                and placement_exact
                and decoded_exact
            )
            result = {
                "case": case,
                "pass": ok,
                "max_abs": float(diff.max()),
                "nrms": nrms,
                "elapsed": time.monotonic() - t,
                "input_sha256": digest.hexdigest(),
                "shape": list(actual.shape),
                "decoded_kv_exact": bool(decoded_exact),
                "fetch_records_exact": fetch_exact,
                "selection_replicas_exact": selection_exact,
                "fetch_lengths_exact": bool(lengths_exact),
                "placement_exact": placement_exact,
                "observed": observed,
            }
            np.savez(run / "actual-expected.npz", actual=actual, expected=expected)
            results.append(result)
            (output / "results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps({k: v for k, v in result.items() if k != "observed"}), flush=True)
            if not ok:
                raise RuntimeError("original tolerance failed")
    finally:
        worker.close()
