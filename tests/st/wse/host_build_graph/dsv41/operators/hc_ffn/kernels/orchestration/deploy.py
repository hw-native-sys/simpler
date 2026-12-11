# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native HC_FFN deployment: H64 owners, local SRAM and a shared-GM collective."""
import numpy as np

OFFSETS = dict(
    Residual=0,
    Attention=8192,
    Previous=9216,
    Fn=9984,
    Gamma=42752,
    Scales=42880,
    Bias=43008,
    PostZ=43136,
    Norm=47232,
    Statistics=48256,
    Coefficients=49280,
    CubeOutput=58240,
    Scratch=62336,
    DmaStage=62848,
)
ARENA_BYTES = 103808
STAGES = ["post_and_mix_ffn", "reduce_ffn_stats", "normalize_ffn_owner"]
OWNER_COUNT = 80
RETICLE_COUNT = 4
CORES_PER_RETICLE = OWNER_COUNT // RETICLE_COUNT
EXCHANGE = 2 * OWNER_COUNT * 8 * 32 * 4
GM_OFFSET = 80 << 20


def phases(stage):
    return [stage + len(STAGES) * part for part in range(3 if stage == 1 else 1)]


PHASES = tuple(control for stage in range(len(STAGES)) for control in phases(stage))


def placement(owner):
    return owner % RETICLE_COUNT, owner // RETICLE_COUNT


def pack_inputs(owner, inputs):
    a = bytearray(ARENA_BYTES)
    hidden = slice(64 * owner, 64 * (owner + 1))
    fn = inputs["ffn_fn"][:, :, hidden].copy()
    bits = fn.view("<u4")
    rounded = bits + np.uint32(4096) & np.uint32(4294959104)
    fn = np.where(bits & 2139095040 == 2139095040, bits, rounded).view("<f4")
    weight = np.zeros((4, 64, 32), "<f4")
    weight[:, :, :24] = fn.transpose(1, 2, 0)

    def put(name, value, size):
        raw = np.ascontiguousarray(value).tobytes()
        if len(raw) != size:
            raise ValueError(f"HC_FFN field {name} requires {size} bytes, got {len(raw)}")
        o = OFFSETS[name]
        a[o : o + len(raw)] = raw

    put("Residual", inputs["residual"][:, :, hidden], 4096)
    put("Attention", inputs["attention"][:, hidden], 1024)
    put("Previous", inputs["coeff"], 768)
    put("Fn", weight, 32768)
    put("Gamma", inputs["ffn_gamma"][hidden], 128)
    put("Scales", inputs["ffn_scale"], 12)
    put("Bias", inputs["ffn_bias"], 96)
    return a


def bind(memory, devices, *, arena_offset=0, shared_offset=GM_OFFSET):
    devices = tuple(devices)
    if len(memory) != 4 or len(devices) != 4 or devices[0] % 4 or devices != tuple(range(devices[0], devices[0] + 4)):
        raise ValueError("HC_FFN needs one ordered aligned quartet sharing home GM")
    if arena_offset < 0 or shared_offset < 0:
        raise ValueError("HC_FFN offsets must be nonnegative")
    return dict(
        devices=devices,
        local=[[m.get_base_addr(coreid=c) + arena_offset for c in range(CORES_PER_RETICLE)] for m in memory],
        shared=[m.get_base_addr(memory="global") + shared_offset for m in memory],
    )


def upload_inputs(worker, bindings, inputs):
    for owner in range(OWNER_COUNT):
        child, core = placement(owner)
        payload = pack_inputs(owner, inputs)
        buffer = worker.create_buffer(len(payload))
        try:
            buffer.shm.buf[:] = payload
            worker.copy_to(bindings["local"][child][core], buffer)
        finally:
            worker.release_buffer(buffer)


def task_args(local, shared, phase):
    from simpler.task_interface import DataType, TaskArgs, TensorArgType

    if len(local) != CORES_PER_RETICLE or phase not in PHASES:
        raise ValueError("HC_FFN binds twenty resident Cores and one declared phase")
    args = TaskArgs()
    for address in local:
        args.add_tensor(address.tensor(shapes=(ARENA_BYTES,), dtype=DataType.UINT8), TensorArgType.INOUT)
    args.add_tensor(shared.tensor(shapes=(EXCHANGE,), dtype=DataType.UINT8), TensorArgType.INOUT)
    args.add_scalar(phase)
    return args


def launch(worker, handle, bindings, *, configs=None, timeout=600):
    from simpler.task_interface import CallConfig

    if configs is not None and len(configs) != len(PHASES):
        raise ValueError("Provide one launch configuration for each HC_FFN phase")
    completion = None
    for index, phase in enumerate(PHASES):
        arguments = [task_args(bindings["local"][d], bindings["shared"][d], phase) for d in range(RETICLE_COUNT)]
        config = CallConfig() if configs is None else configs[index]

        def submit(orch, _args, _config):
            orch.submit_next_level_group(handle, arguments, config, workers=list(range(RETICLE_COUNT)))

        completion = worker.submit(submit)
        completion.wait(timeout=timeout)
    return completion
