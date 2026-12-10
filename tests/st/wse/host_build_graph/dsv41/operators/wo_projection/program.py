# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415 -- Native bindings load only when building or executing.
"""Original WO group/K128 shards with native four-Device bindings."""

from pathlib import Path

import numpy as np

from . import application

STAGES = ("project_wo",)
LAYOUT = dict(
    Codes=0,
    Scales=32768,
    Wa=33792,
    Sa=558080,
    Wb=574464,
    Sb=1229824,
    Partial=1250304,
    Output=1414144,
    ClippedMail=1415168,
    ScaleMail=1419264,
    Staging=1419776,
)
BYTES = 1441792
SHARED_BYTES = 64 * 8 * 5120 * 4
CORE_COUNTS = (20,)
SOURCE_REVISION = "905c503cf3446ca451de3b11add676dc61c4757e"


def phases(stage):
    if stage != 0:
        raise ValueError("WO has one original entry")
    return (0, 1)


def placement(owner):
    if not 0 <= owner < 80:
        raise ValueError("WO has eighty logical output owners")
    return owner % 4, owner // 4


def arena(owner, inputs):
    """Pack deploy.py's group -> out_tile/K partitions into executing-Core SRAM."""
    if not 0 <= owner < 120:
        raise ValueError("WO requires a 120-Core physical die")
    result = np.zeros(BYTES, np.uint8)
    if owner >= 64:
        return result
    group, rank = divmod(owner, 8)

    def put(name, value, size):
        raw = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
        if raw.size != size:
            raise ValueError(f"WO field {name} requires {size} bytes, got {raw.size}")
        result[LAYOUT[name] : LAYOUT[name] + size] = raw

    codes = np.asarray(inputs["codes"]).reshape(8, 8, 4096)
    scales = np.asarray(inputs["scales"]).reshape(8, 8, 128)
    put("Codes", codes[:, group], 32768)
    put("Scales", scales[:, group], 1024)
    # group_scope owns Wa N1024 and Wb K1024; its eight column scopes own N128/K128.
    group_wa = inputs["wa"][group]
    group_sa = inputs["sa"][group]
    group_wb = inputs["wb"][:, group * 1024 : (group + 1) * 1024]
    group_sb = inputs["sb"][group * 16 : (group + 1) * 16]
    wa = group_wa[rank * 4 : (rank + 1) * 4]
    sa = group_sa[:, rank * 128 : (rank + 1) * 128]
    wb = group_wb[:, rank * 128 : (rank + 1) * 128]
    sb = group_sb[rank * 2 : (rank + 1) * 2]
    put("Wa", wa.transpose(1, 0, 2), 524288)
    put("Sa", sa.transpose(1, 0, 2), 16384)
    put("Wb", wb.transpose(1, 0, 2), 655360)
    put("Sb", sb.transpose(1, 0, 2), 20480)
    return result


def compile_all(build_root=None, *, pto_isa_root=None):
    from simpler.task_interface import ArgDirection as D
    from simpler.task_interface import ChipCallable, CoreCallable

    from simpler_setup.kernel_compiler import KernelCompiler

    spec = application.build_spec(dict(build_root=build_root, pto_isa_root=pto_isa_root))
    compiler = KernelCompiler(spec["platform"])
    includes = compiler.get_orchestration_include_dirs(spec["runtime"])
    directories = {}
    for kind in ("incore", "orchestration"):
        path = Path(build_root) / kind if build_root is not None else None
        if path is not None:
            path.mkdir(parents=True, exist_ok=True)
        directories[kind] = str(path) if path is not None else None
    incore = compiler.compile_incore(
        str(spec["incore"]),
        core_type="",
        pto_isa_root=spec["pto_isa_root"],
        extra_include_dirs=includes,
        build_dir=directories["incore"],
    )
    child = CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR, D.SCALAR], binary=incore)
    orchestration = compiler.compile_orchestration(
        spec["runtime"],
        str(spec["orchestration"]),
        build_dir=directories["orchestration"],
    )
    return [
        ChipCallable.build(
            signature=[D.INOUT] * 21 + [D.SCALAR],
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=orchestration,
            children=[(0, child)],
        )
    ]


def task_args(local, shared, phase):
    from simpler.task_interface import DataType, TaskArgs, TensorArgType

    if len(local) != 20 or phase not in phases(0):
        raise ValueError("WO binds twenty resident Cores and one declared phase")
    args = TaskArgs()
    for base in local:
        args.add_tensor(base.tensor(shapes=(BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
    args.add_tensor(shared.tensor(shapes=(SHARED_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
    args.add_scalar(phase)
    return args


def check_outputs(case, actual, *, final_check, application_module=application):
    """Adapt native owner views to the original registered final-check interface."""
    errors, elements = application_module.final_checks[final_check](case, {"attention_out": actual})
    if errors:
        raise AssertionError("\n".join(errors))
    return dict(passed=True, elements=elements, final_check=final_check)


def run(case, work, repeats=2, *, pto_isa_root=None, application_module=application):
    from simpler.task_interface import CallConfig
    from simpler.worker import Worker

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    worker = Worker(
        level=3,
        transport="local",
        platform="wsesim",
        runtime="host_build_graph",
        device_ids=[0, 1, 2, 3],
        num_sub_workers=0,
    )
    handle = worker.register(compile_all(work / "build", pto_isa_root=pto_isa_root)[0])
    try:
        worker.init()
        memory = [worker.device_memory(worker_id=d) for d in range(4)]
        local = [[m.get_base_addr(coreid=c) for c in range(20)] for m in memory]
        shared = [m.get_base_addr(memory="global") + 32 * 1024 * 1024 for m in memory]

        def upload(address, raw):
            buffer = worker.create_buffer(len(raw))
            try:
                buffer.shm.buf[:] = raw
                worker.copy_to(address, buffer)
            finally:
                worker.release_buffer(buffer)

        def download(address, size):
            buffer = worker.create_buffer(size)
            try:
                worker.copy_from(buffer, address)
                return bytes(buffer.shm.buf)
            finally:
                worker.release_buffer(buffer)

        results = []

        def execute(inputs):
            for group in range(8):
                for rank in range(8):
                    owner = 8 * group + rank
                    d, c = placement(owner)
                    raw = arena(owner, inputs)
                    # Later generations refresh only inputs/weights, retaining prior intermediates.
                    upload(local[d][c], raw[: LAYOUT["Partial"]].tobytes() if iteration else raw.tobytes())
            if iteration == 0:
                for owner in range(64, 80):
                    d, c = placement(owner)
                    upload(local[d][c], arena(owner, inputs).tobytes())
            for phase in phases(0):
                tasks = [task_args(local[d], shared[d], phase) for d in range(4)]
                config = CallConfig()
                config.output_prefix = str(work / f"reuse{iteration}" / f"project_wo.phase{phase}")

                def launch(orch, _args, _config):
                    orch.submit_next_level_group(handle, tasks, config, workers=[0, 1, 2, 3])

                worker.submit(launch).wait(timeout=1800)
            shards = {}
            for owner in range(80):
                d, c = placement(owner)
                bits = np.frombuffer(download(local[d][c] + LAYOUT["Output"], 1024), "<u2").reshape(8, 64)
                shards[owner] = (bits.astype("<u4") << 16).view("<f4")
            for owner in range(64):
                d, c = placement(owner)
                assert download(local[d][c] + LAYOUT["Partial"], 163840) == download(
                    shared[0] + owner * 163840, 163840
                ), ("partial publication", owner)
            return {"attention_out": shards}

        def compare(actual, *, final_check):
            results.append(check_outputs(case, actual, final_check=final_check, application_module=application_module))

        for iteration in range(repeats):
            application_module.example(case, execute, compare)
        return results
    finally:
        worker.close()
