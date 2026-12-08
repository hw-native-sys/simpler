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
from tests.st.wse.host_build_graph.dsv41.reference.operators import window_cache as golden

SOURCE_DIR = Path(__file__).resolve().parent

L = read_layout(SOURCE_DIR / "kernels" / "incore/layout.h")

PLACEMENT = json.loads((SOURCE_DIR / "kernels" / "placement.json").read_text())["owners"]

FA = [x["logical_owner"] for x in PLACEMENT if x["fa_token"] is not None]

STAGES = [
    ("prepare_cache_shard", 20, "prepare_cache_config"),
    ("gather_segments", 120, "gather_cache_config"),
    ("publish_cache_slots", 22, "publish_cache_config"),
]


class ExactCompiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [*super()._sim_incore_compile_flags(core_type), "-ffp-contract=off"]


def build():
    assert len({(p["device_id"], p["local_core"]) for p in PLACEMENT}) == 120
    compiler = ExactCompiler("wsesim")
    inc = compiler.get_orchestration_include_dirs("host_build_graph") + [str(SOURCE_DIR / "kernels" / "incore")]
    orch = compiler.compile_orchestration(
        "host_build_graph",
        str(SOURCE_DIR / "kernels" / "orchestration/window_cache.cpp"),
        extra_include_dirs=[str(SOURCE_DIR / "kernels" / "orchestration")],
        build_dir=str(artifact_path(__file__, "build")),
    )
    calls = {}
    for name, kernel_id, config in STAGES:
        binary = compiler.compile_incore(
            str(SOURCE_DIR / "kernels" / "incore" / f"{name}.cpp"),
            core_type="",
            extra_include_dirs=inc,
            build_dir=str(artifact_path(__file__, "build")),
        )
        (artifact_path(__file__, "build") / f"{name}.so").write_bytes(binary)
        core_sig = [D.INOUT, D.INOUT, D.SCALAR] if kernel_id == 22 else [D.INOUT, D.INOUT, D.IN, D.SCALAR]
        chip_sig = [D.INOUT] * 31 + ([] if kernel_id == 22 else [D.IN] * 30)
        if kernel_id == 120:
            core_sig.append(D.SCALAR)
            chip_sig.append(D.SCALAR)
        calls[name] = ChipCallable.build(
            signature=chip_sig,
            func_name=name,
            config_name=config,
            binary=orch,
            children=[(kernel_id, CoreCallable.build(signature=core_sig, binary=binary))],
        )
    return calls


def run(runid, cases, reject=None):  # noqa: PLR0912, PLR0915 - one complete multi-stage protocol case
    calls = build()
    worker = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=device_ids(),
        num_sub_workers=0,
    )
    entries = {name: worker.register(call) for name, call in calls.items()}
    results = []
    oracle_window = None
    try:
        worker.init()
        base = [[worker.device_memory(worker_id=d).get_base_addr(coreid=c) for c in range(30)] for d in range(4)]
        gm = [worker.device_memory(worker_id=d).get_base_addr(memory="global") + 4096 for d in range(4)]

        def upload(address, raw):
            b = worker.create_buffer(len(raw))
            b.shm.buf[:] = raw
            worker.copy_to(address, b)
            worker.release_buffer(b)

        def read(address, nbytes):
            b = worker.create_buffer(nbytes)
            worker.copy_from(b, address)
            raw = bytes(b.shm.buf)
            worker.release_buffer(b)
            return raw

        def address(owner):
            p = PLACEMENT[owner]
            return base[p["device_id"]][p["local_core"]]

        for generation, case in enumerate(cases):
            started = time.monotonic()
            inputs = golden.make_inputs("fixed_batch")
            original_paths = {k: Path(v) for k, v in inputs["paths"].items()}
            gamma = np.fromfile(original_paths["kv_norm"] / "gamma.bin", "<u2")
            initial = np.fromfile(original_paths["cache_capture"] / "initial.bin", "u1").reshape(256, 544)
            slots = np.fromfile(original_paths["cache_capture"] / "slots.bin", "<u4")
            if case == "second":
                q = (inputs["q"].astype("<u4") << 16).view("<f4")
                inputs["q"] = np.frombuffer(bf16_bytes(-q * 0.5), "<u2").reshape(8, 32768)
                inputs["kv"] = -inputs["kv"] * 2
                slots = np.arange(12, 20, dtype="<u4")
            if case == "boundary":
                inputs["q"] = np.zeros_like(inputs["q"])
                inputs["kv"] = np.zeros_like(inputs["kv"])
                slots = np.array([0, 255, 1, 254, 2, 253, 3, 252], "<u4")
            if reject == "slot":
                slots[0] = 256
            oracle_dir = artifact_path(__file__, "fixtures") / runid / f"{generation}_{case}" / "oracle-state"
            oracle_dir.mkdir(parents=True)
            (oracle_dir / "initial.bin").write_bytes((initial if oracle_window is None else oracle_window).tobytes())
            (oracle_dir / "slots.bin").write_bytes(slots.tobytes())
            inputs["paths"] = dict(cache_capture=str(oracle_dir), kv_norm=str(original_paths["kv_norm"]))
            expected = None if reject else golden.reference(inputs)
            hashes = {
                "q": hashlib.sha256(inputs["q"].tobytes()).hexdigest(),
                "kv": hashlib.sha256(inputs["kv"].tobytes()).hexdigest(),
                "rotation": hashlib.sha256(inputs["rotation"].tobytes()).hexdigest(),
                "gamma": hashlib.sha256(gamma.tobytes()).hexdigest(),
                "slots": hashlib.sha256(slots.tobytes()).hexdigest(),
                "initial_window": hashlib.sha256(initial.tobytes()).hexdigest(),
            }
            for owner in range(120):
                arena = bytearray(L["ArenaBytes"])
                if owner in FA:
                    arena[L["Active"] : L["Active"] + 8] = (1).to_bytes(8, "little")
                    arena[L["Slots"] : L["Slots"] + 32] = slots.tobytes()
                    if generation == 0:
                        arena[L["Window"] : L["Window"] + initial.nbytes] = initial.tobytes()
                if 80 <= owner < 112:
                    shard = (owner - 80) % 4
                    arena[L["Gamma"] : L["Gamma"] + 256] = gamma[128 * shard : 128 * (shard + 1)].tobytes()
                    arena[L["Rotation"] : L["Rotation"] + 2048] = inputs["rotation"].astype("<f4").tobytes()
                    upload(address(owner) + L["InputPartial"], inputs["kv"].astype("<f4").tobytes())
                if owner < 64:
                    upload(address(owner) + L["InputQuery"], inputs["q"].reshape(8, 64, 512)[:, owner].copy().tobytes())
                upload(address(owner), arena if generation == 0 else arena[: L["Window"]])
            for name, kernel_id, _ in STAGES:
                for part in range(2 if kernel_id == 120 else 1):
                    tasks = []
                    for d in range(4):
                        task = TaskArgs()
                        for core in range(30):
                            task.add_tensor(
                                base[d][core].tensor(shapes=(L["ArenaBytes"],), dtype=DataType.UINT8),
                                TensorArgType.INOUT,
                            )
                        task.add_tensor(gm[d].tensor(shapes=(L["GmBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT)
                        if kernel_id != 22:
                            for core in range(30):
                                source = base[d][core]
                                if reject == "owner" and kernel_id == 20 and (d == 0) and (core == 20):
                                    source = base[0][29]
                                if kernel_id == 20:
                                    source = source + L["InputPartial"]
                                    shape = (8, 512)
                                    dtype = DataType.FLOAT32
                                else:
                                    source = source + L["InputQuery"]
                                    shape = (8, 512)
                                    dtype = DataType.BFLOAT16
                                task.add_tensor(source.tensor(shapes=shape, dtype=dtype), TensorArgType.INPUT)
                        if kernel_id == 120:
                            task.add_scalar(part)
                        tasks.append(task)
                    config = CallConfig()
                    config.enable_chip_swimlane = 2
                    config.output_prefix = str(
                        artifact_path(__file__, "runs") / runid / f"{generation}_{case}" / name / f"phase{part}"
                    )

                    def launch(orch, _args, _cfg):
                        orch.submit_next_level_group(entries[name], tasks, config, workers=[0, 1, 2, 3])

                    worker.submit(launch).wait(timeout=600)
            if reject:
                raise AssertionError("expected native rejection did not happen")
            actual_window = np.stack(
                [np.frombuffer(read(address(o) + L["Window"], 139264), "u1").reshape(256, 544) for o in FA]
            )
            query_bits = np.stack(
                [np.frombuffer(read(address(o) + L["Query"], 32768), "<u2").reshape(32, 512) for o in FA]
            )
            actual_query = (query_bits.astype("<u4") << 16).view("<f4")
            window_equal = np.array_equal(actual_window, expected["window"])
            query_equal = np.array_equal(actual_query.view("<u4"), expected["query"].view("<u4"))
            result = {
                "generation": generation,
                "case": case,
                "pass": bool(window_equal and query_equal),
                "window_exact": bool(window_equal),
                "query_bitwise_exact": bool(query_equal),
                "window_mismatch_bytes": int(np.count_nonzero(actual_window != expected["window"])),
                "query_mismatch_words": int(
                    np.count_nonzero(actual_query.view("<u4") != expected["query"].view("<u4"))
                ),
                "hashes": hashes,
                "slots": slots.tolist(),
                "window_host_initialized": generation == 0,
                "host_elapsed_seconds": time.monotonic() - started,
                "output_owners": FA,
            }
            results.append(result)
            artifact_path(__file__, f"results.{runid}.json").write_text(json.dumps(results, indent=2))
            np.savez(
                artifact_path(__file__, "fixtures") / runid / f"{generation}_{case}_actual.npz",
                window=actual_window,
                query=actual_query,
            )
            print(json.dumps(result), flush=True)
            if not result["pass"]:
                raise AssertionError("original golden mismatch")
            oracle_window = expected["window"][0].copy()
    finally:
        worker.close()
    return results
