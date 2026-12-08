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
from tests.st.wse.host_build_graph.dsv41.common.layout import read_layout
from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path, device_ids
from tests.st.wse.host_build_graph.dsv41.reference.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.reference.operators import window_qkv as golden
from tests.st.wse.host_build_graph.dsv41.reference.quant import quantize

SOURCE_DIR = Path(__file__).resolve().parent

LAYOUT = read_layout(SOURCE_DIR / "kernels" / "incore/layout.h")


KV_PHASES = ("project_window_kv", "sum_window_kv", "gather_window_kv")


def phases(stage):
    return range(len(KV_PHASES) if stage == "project_window_kv" else 1)


class ExactKernelCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    compiler = ExactKernelCompiler("wsesim")
    includes = compiler.get_orchestration_include_dirs("host_build_graph") + [str(SOURCE_DIR / "kernels" / "incore")]
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/window_qkv.cpp"),
        build_dir=str(artifact_path(__file__, "build")),
    )
    callables = {}
    for stage, index, count in [("project_window_q", 17, 16), ("project_window_kv", 18, 10)]:
        children = []
        for phase, source in enumerate(KV_PHASES if index == 18 else (stage,)):
            binary = compiler.compile_incore(
                str(SOURCE_DIR / "kernels" / "incore" / f"{source}.cpp"),
                core_type="",
                extra_include_dirs=includes,
                build_dir=str(artifact_path(__file__, "build")),
            )
            (artifact_path(__file__, "build") / f"{source}.so").write_bytes(binary)
            child = CoreCallable.build(
                signature=[D.INOUT, D.SCALAR] if index == 17 else [D.INOUT, D.INOUT, D.SCALAR], binary=binary
            )
            children.append((index + phase, child))
        signature = [D.INOUT] * (count + (index == 18)) + ([D.SCALAR] if index == 18 else [])
        callables[stage] = ChipCallable.build(
            signature=signature, func_name=stage, config_name=stage + "_config", binary=orch, children=children
        )
    return callables


def packet(inputs):
    q, qs = quantize(inputs["qr"], "ocp_e4m3")
    records = []
    for r in range(80):
        t, lane = divmod(r, 10)
        records.append(
            bytes(5904)
            + q[t, lane * 128 : (lane + 1) * 128].tobytes()
            + qs[t, lane * 4 : (lane + 1) * 4].tobytes()
            + (bytes(768) if r == 0 else b"")
        )
    return b"".join(records)


def compare(actual, expected):
    metrics = {}
    for name, reference in expected.items():
        value = actual[name]
        delta = value.astype("f8") - reference.astype("f8")
        nrms = float(np.linalg.norm(delta) / max(np.linalg.norm(reference.astype("f8")), 1e-30))
        exact = bool(np.array_equal(value, reference))
        if name in ("kv_codes", "kv_scales"):
            passed = exact
        else:
            atol, rtol = (1e-05, 0.0001) if name == "kv_sum" else (0.002, 0.016)
            owner_nrms = [
                float(np.linalg.norm(d) / max(np.linalg.norm(r.astype("f8")), 1e-30)) for d, r in zip(delta, reference)
            ]
            passed = (
                bool(np.isfinite(delta).all() and np.all(np.abs(delta) <= atol + rtol * np.abs(reference)))
                and max(owner_nrms) <= 0.008
            )
        metrics[name] = {
            "max_owner_nrms": max(owner_nrms) if name not in ("kv_codes", "kv_scales") else 0.0,
            "shape": list(value.shape),
            "exact": exact,
            "max_abs": float(np.max(np.abs(delta))),
            "nrms": nrms,
            "pass": passed,
        }
    return metrics


def run(case_names, capture=False, reject=False, run_id="normal"):  # noqa: PLR0912, PLR0915 - one complete multi-stage protocol case
    callables = build()
    worker = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
    )
    entries = {name: worker.register(value) for name, value in callables.items()}
    results = []
    try:
        worker.init()
        bases = [[worker.device_memory(worker_id=d).get_base_addr(coreid=c) for c in range(16)] for d in range(4)]
        foreign = worker.device_memory(worker_id=0).get_base_addr(coreid=20)
        gm = [worker.device_memory(worker_id=d).get_base_addr(memory="global") + 4096 for d in range(4)]

        def upload(address, raw):
            buffer = worker.create_buffer(len(raw))
            buffer.shm.buf[: len(raw)] = raw
            worker.copy_to(address, buffer)
            worker.release_buffer(buffer)

        def download(address, nbytes):
            buffer = worker.create_buffer(nbytes)
            worker.copy_from(buffer, address)
            raw = bytes(buffer.shm.buf)
            worker.release_buffer(buffer)
            return raw

        allocations = []
        for rank in range(64):
            d, c = (rank % 4, rank // 4)
            allocations.append(
                {
                    "logical_owner": rank,
                    "device_id": device_ids()[d],
                    "worker_id": d,
                    "local_core": c,
                    "arena_bytes": LAYOUT["ArenaBytes"],
                    "kv": rank < 40,
                }
            )
        artifact_path(__file__, "allocations.json").write_text(json.dumps(allocations, indent=2))
        for generation, case in enumerate(case_names):
            fixture = artifact_path(__file__, "fixtures") / run_id / f"{generation}_{case}"
            fixture.mkdir(parents=True, exist_ok=True)
            inputs = golden.make_inputs("synthetic" if case in ("zero", "second") else case, fixture_dir=fixture)
            if case == "second":
                inputs["qr"] = -inputs["qr"] * 0.5
                inputs["hidden"] = -inputs["hidden"] * 2
                inputs["packet"] = packet(inputs)
            if case == "zero":
                inputs["qr"].fill(0)
                inputs["hidden"].fill(0)
                inputs["packet"] = packet(inputs)
            started = time.monotonic()
            expected = golden.reference(inputs)
            weights = {k: Path(inputs["options"][k]) for k in ("projection", "kv_projection", "rotation")}
            wq = np.fromfile(weights["projection"] / "w_nz.bin", "u1").reshape(1024, 1280, 32)
            sq = np.fromfile(weights["projection"] / "w_scale.bin", "u1").reshape(20, 32768, 2)
            wkv = np.fromfile(weights["kv_projection"] / "w_nz.bin", "u1").reshape(16, 5120, 32)
            skv = (
                np.fromfile(weights["kv_projection"] / "w_scale.bin", "u1")
                .reshape(80, 512, 2)
                .transpose(1, 0, 2)
                .reshape(512, 160)
            )
            rotation = np.stack(
                [np.fromfile(weights["rotation"] / (n + ".bin"), "<f4").reshape(8, 64)[:, ::2] for n in ("cos", "sin")],
                axis=2,
            )
            prefix = np.asarray([0, *np.cumsum([6036 + 768 * (i == 0) for i in range(80)])], dtype="<u4")
            hidden = bf16_bytes(inputs["hidden"].reshape(8, 80, 64).transpose(1, 0, 2))
            weight_hashes = {
                key: json.loads((path / "source.json").read_text())["sha256"] for key, path in weights.items()
            }
            for key, path in weights.items():
                for tensor, expected_hash in weight_hashes[key].items():
                    if hashlib.sha256((path / (tensor + ".bin")).read_bytes()).hexdigest() != expected_hash:
                        raise ValueError("original input checksum mismatch " + key + "/" + tensor)
            hashes = {
                "qr": hashlib.sha256(inputs["qr"].tobytes()).hexdigest(),
                "hidden": hashlib.sha256(inputs["hidden"].tobytes()).hexdigest(),
                "packet": hashlib.sha256(inputs["packet"]).hexdigest(),
            }
            for rank in range(64):
                address = bases[rank % 4][rank // 4]
                arena = bytearray(LAYOUT["ArenaBytes"])

                def put(name, raw):
                    offset = LAYOUT[name]
                    arena[offset : offset + len(raw)] = raw

                put("Packet", inputs["packet"])
                put("Prefix", prefix.tobytes())
                put("Rotation", rotation.tobytes())
                put("Wq", wq[rank * 16 : (rank + 1) * 16].transpose(1, 0, 2).tobytes())
                put("Sq", sq[:, rank * 512 : (rank + 1) * 512].transpose(1, 0, 2).tobytes())
                if rank < 40:
                    put("Norm", hidden)
                    put("Wkv", wkv[:, rank * 128 : (rank + 1) * 128].transpose(1, 0, 2).tobytes())
                    put("Skv", skv[:, rank * 4 : (rank + 1) * 4].tobytes())
                upload(address, arena)
            for stage, count in [("project_window_q", 16), ("project_window_kv", 10)]:
                for phase in phases(stage):
                    args = []
                    for d in range(4):
                        a = TaskArgs()
                        for c in range(count):
                            address = bases[d][c]
                            if reject and d == 0 and (c == 0) and (stage == "project_window_q"):
                                address = foreign
                            a.add_tensor(
                                address.tensor(shapes=(LAYOUT["ArenaBytes"],), dtype=DataType.UINT8),
                                TensorArgType.INOUT,
                            )
                        if stage == "project_window_kv":
                            a.add_tensor(gm[d].tensor(shapes=(40, 8, 512), dtype=DataType.FLOAT32), TensorArgType.INOUT)
                        if stage == "project_window_kv":
                            a.add_scalar(phase)
                        args.append(a)
                    config = CallConfig()
                    config.enable_chip_swimlane = 2
                    config.output_prefix = str(
                        artifact_path(__file__, "runs") / run_id / f"{generation}_{case}" / stage / str(phase)
                    )

                    def launch(orch, _args, _config):
                        orch.submit_next_level_group(entries[stage], args, config, workers=[0, 1, 2, 3])

                    worker.submit(launch).wait(timeout=600)
            query = []
            codes = []
            scales = []
            sums = []
            for rank in range(64):
                address = bases[rank % 4][rank // 4]
                query.append(
                    (np.frombuffer(download(address + LAYOUT["Query"], 8192), "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .reshape(8, 512)
                )
                if rank < 40:
                    codes.append(np.frombuffer(download(address + LAYOUT["X"], 1024), "u1").reshape(8, 128))
                    scales.append(np.frombuffer(download(address + LAYOUT["Xs"], 32), "u1").reshape(8, 4))
                    sums.append(np.frombuffer(download(address + LAYOUT["Partial"], 16384), "<f4").reshape(8, 512))
            actual = dict(
                query=np.stack(query), kv_codes=np.stack(codes), kv_scales=np.stack(scales), kv_sum=np.stack(sums)
            )
            metrics = compare(actual, expected)
            result = {
                "generation": generation,
                "case": case,
                "metrics": metrics,
                "hashes": hashes,
                "weight_hashes": weight_hashes,
                "input_options": {k: str(v) for k, v in weights.items()},
                "host_elapsed_seconds": time.monotonic() - started,
                "pass": all(x["pass"] for x in metrics.values()),
            }
            results.append(result)
            artifact_path(__file__, f"results.{run_id}.json").write_text(json.dumps(results, indent=2))
            np.savez(artifact_path(__file__, "fixtures") / run_id / f"{generation}_{case}_actual.npz", **actual)
            print(json.dumps(result), flush=True)
            if not result["pass"]:
                raise AssertionError("independent golden comparison failed")
    finally:
        worker.close()
    return results
