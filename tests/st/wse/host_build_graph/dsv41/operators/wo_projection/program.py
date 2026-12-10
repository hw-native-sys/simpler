# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: PLC0415 -- Source-only binding checks must not load runtime binaries.
"""Original WO deployment partitions and native registration/binding entry points."""

from pathlib import Path

from tests.st.wse.host_build_graph.dsv41.common.layout import read_layout

HERE = Path(__file__).parent
LAYOUT = read_layout(HERE / "kernels/incore/layout.h")
ENTRIES = (
    (101, "project_wo_a", 16),
    (103, "project_wo_b", 16),
    (104, "reduce_wo", 16),
    (120, "gather_segments", 20),
)
CASES = ("fixed_batch", "native_grouped_projection")
STAGES = tuple(name for _, name, _ in ENTRIES)
BYTES = LAYOUT["ArenaBytes"]
SHARED_BYTES = LAYOUT["GmBytes"]


def phases(stage):
    return (0, 1) if STAGES[stage] == "reduce_wo" else (0,)


def owner_endpoint(rank, devices=(0, 1, 2, 3)):
    """Return physical Device/Core; the configured-list index is separate."""
    if not 0 <= rank < 80 or len(devices) != 4:
        raise ValueError("WO requires 80 logical owners on four reticles")
    return devices[rank % 4], rank // 4


def compile_sources(compiler, *, build_root, pto_isa_root):
    """Compile only; no Worker, fixture generation or numerical execution."""
    build_root = Path(build_root).resolve()
    if HERE in build_root.parents or build_root == HERE:
        raise ValueError("Build artifacts must be outside the operator source directory")
    build_root.mkdir(parents=True, exist_ok=True)
    includes = compiler.get_orchestration_include_dirs("host_build_graph")
    result = {}
    for kernel_id, name, cores in ENTRIES:
        directory = build_root / name
        directory.mkdir(exist_ok=True)
        children = [
            (
                kernel_id,
                compiler.compile_incore(
                    str(HERE / f"kernels/incore/{name}.cpp"),
                    core_type="",
                    pto_isa_root=str(pto_isa_root),
                    extra_include_dirs=includes,
                    build_dir=str(directory),
                ),
            )
        ]
        if name == "reduce_wo":
            children.append(
                (
                    105,
                    compiler.compile_incore(
                        str(HERE / "kernels/incore/replicate_wo.cpp"),
                        core_type="",
                        pto_isa_root=str(pto_isa_root),
                        extra_include_dirs=includes,
                        build_dir=str(directory),
                    ),
                )
            )
        result[name] = (
            kernel_id,
            cores,
            children,
            compiler.compile_orchestration(
                "host_build_graph", str(HERE / f"kernels/orchestration/{name}.cpp"), build_dir=str(directory)
            ),
        )
    return result


def build(*, build_root, pto_isa_root, platform="wsesim"):
    from simpler.task_interface import ArgDirection as D
    from simpler.task_interface import ChipCallable, CoreCallable

    from simpler_setup.kernel_compiler import KernelCompiler

    binaries = compile_sources(KernelCompiler(platform), build_root=build_root, pto_isa_root=pto_isa_root)
    return {
        name: ChipCallable.build(
            signature=[D.INOUT] * (cores + 1) + [D.SCALAR],
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=orchestration,
            children=[
                (child_id, CoreCallable.build(signature=[D.INOUT, D.INOUT, D.SCALAR], binary=incore))
                for child_id, incore in children
            ],
        )
        for name, (kernel_id, cores, children, orchestration) in binaries.items()
    }


def compile_all():
    from simpler_setup.pto_isa import ensure_pto_isa_root
    from tests.st.wse.host_build_graph.dsv41.common.workspace import artifact_path

    programs = build(build_root=artifact_path(__file__, "build"), pto_isa_root=ensure_pto_isa_root())
    return [programs[name] for name in STAGES]


def arena(rank, inputs):
    """Original per-owner K-major weights and N-major scales, plus optional encoded input."""
    import numpy as np

    if not 0 <= rank < 64:
        raise ValueError("Only compute owners hold projection weights")
    group, column = divmod(rank, 8)
    result = np.zeros(BYTES, dtype="u1")
    fields = {
        "Wa": inputs["wa"][group, 4 * column : 4 * (column + 1)].transpose(1, 0, 2),
        "Sa": inputs["sa"][group, :, 128 * column : 128 * (column + 1)].transpose(1, 0, 2),
        "Wb": inputs["wb"][:, 128 * rank : 128 * (rank + 1)].transpose(1, 0, 2),
        "Sb": inputs["sb"][2 * rank : 2 * (rank + 1)].transpose(1, 0, 2),
    }
    if "codes" in inputs:
        fields["Codes"] = np.asarray(inputs["codes"]).reshape(8, 8, 4096)[:, group]
    if "scales" in inputs:
        fields["Scales"] = np.asarray(inputs["scales"]).reshape(8, 8, 128)[:, group]
    for name, value in fields.items():
        data = np.ascontiguousarray(value, dtype="u1").reshape(-1)
        result[LAYOUT[name] : LAYOUT[name] + len(data)] = data
    return result


def make_worker(devices=(0, 1, 2, 3)):
    from simpler.worker import Worker

    if len(devices) != 4 or sorted(devices) != list(range(min(devices), min(devices) + 4)) or min(devices) % 4:
        raise ValueError("Select one aligned quartet sharing home GM")
    return Worker(
        level=3,
        platform="wsesim",
        runtime="host_build_graph",
        transport="local",
        device_ids=list(devices),
        num_sub_workers=0,
    )


def register(worker, programs):
    return {name: worker.register(program) for name, program in programs.items()}


def bind_inputs(worker, inputs, *, devices=(0, 1, 2, 3), local_offset=0, gm_offset=4096):
    """Bind original encoded inputs and weights; all intermediate payloads stay on device."""
    import numpy as np

    if local_offset < 0 or gm_offset < 0 or local_offset % 128 or gm_offset % 128:
        raise ValueError("Arena offsets must be nonnegative and 128-byte aligned")
    memory = [worker.device_memory(worker_id=child) for child in range(4)]
    arenas = []
    for rank in range(80):
        physical_device, core = owner_endpoint(rank, sorted(devices))
        base = memory[devices.index(physical_device)].get_base_addr(coreid=core)
        if local_offset > base.nbytes or LAYOUT["ArenaBytes"] > base.nbytes - local_offset:
            raise ValueError("WO local arena exceeds application SRAM")
        arenas.append(base + local_offset)
    gm = []
    for child in range(4):
        base = memory[child].get_base_addr(memory="global")
        if gm_offset > base.nbytes or LAYOUT["GmBytes"] > base.nbytes - gm_offset:
            raise ValueError("WO exchange arena exceeds home GM")
        gm.append(base + gm_offset)

    def upload(address, data):
        payload = np.ascontiguousarray(data, dtype="u1").tobytes()
        buffer = worker.create_buffer(len(payload))
        try:
            buffer.shm.buf[:] = payload
            worker.copy_to(address, buffer)
        finally:
            worker.release_buffer(buffer)

    # Match deploy.py's group partition, followed by out_tile/n/K partitions.
    for group in range(8):
        for column in range(8):
            rank = 8 * group + column
            upload(arenas[rank], arena(rank, inputs))
    return {"arenas": arenas, "gm": gm, "devices": tuple(devices)}


def task_args(binding, cores, phase=0):
    from simpler.task_interface import DataType, TaskArgs, TensorArgType

    result = []
    for child in range(4):
        ordinal = binding["devices"][child] % 4
        args = TaskArgs()
        for core in range(cores):
            args.add_tensor(
                binding["arenas"][4 * core + ordinal].tensor(shapes=(LAYOUT["ArenaBytes"],), dtype=DataType.UINT8),
                TensorArgType.INOUT,
            )
        args.add_tensor(
            binding["gm"][child].tensor(shapes=(LAYOUT["GmBytes"],), dtype=DataType.UINT8), TensorArgType.INOUT
        )
        args.add_scalar(phase)
        result.append(args)
    return result


def run(worker, handles, binding, config=None):
    """Complete each real dependency before consuming or reusing its shared-GM payload."""
    bindings = {(16, 0): task_args(binding, 16), (16, 1): task_args(binding, 16, 1), (20, 0): task_args(binding, 20)}

    def grouped(name, cores, phase=0):
        def submit(orch, _args, _config):
            return orch.submit_next_level_group(handles[name], bindings[cores, phase], config, workers=[0, 1, 2, 3])

        worker.submit(submit).wait()

    grouped("project_wo_a", 16)
    grouped("project_wo_b", 16)
    grouped("reduce_wo", 16)
    grouped("reduce_wo", 16, 1)
    grouped("gather_segments", 20)


def download(worker, binding):
    import numpy as np

    result = np.empty((80, 8, 64), dtype="<u2")
    buffer = worker.create_buffer(1024)
    try:
        for rank in range(80):
            worker.copy_from(buffer, binding["arenas"][rank] + LAYOUT["Output"])
            result[rank] = np.frombuffer(buffer.shm.buf, dtype="<u2").reshape(8, 64)
    finally:
        worker.release_buffer(buffer)
    return {"attention_out": (result.astype("<u4") << 16).view("<f4")}


def download_contract(worker, binding):
    """Read all retained quantization fields and complete replicas without device writes."""
    import numpy as np

    result = {}
    for name, field, dtype, shape in (
        ("codes", "Q", "u1", (8, 128)),
        ("scales", "S", "u1", (8, 4)),
        ("partial_bits", "Partial", "<u4", (8, 5120)),
        ("complete_bits", "Complete", "<u2", (8, 5120)),
    ):
        values = np.empty((64, *shape), dtype=dtype)
        nbytes = values[0].nbytes
        buffer = worker.create_buffer(nbytes)
        try:
            for rank in range(64):
                worker.copy_from(buffer, binding["arenas"][rank] + LAYOUT[field])
                values[rank] = np.frombuffer(buffer.shm.buf, dtype=dtype).reshape(shape)
        finally:
            worker.release_buffer(buffer)
        result[name] = values
    return result
