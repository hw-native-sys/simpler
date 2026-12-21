# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Public compilation, registration and resident deployment interface."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.deployment import CORE_LIST_WORDS, pack_core_list

# These ABI inputs identify exact Core windows; named sources retain their live payload spans.
WINDOW_SLOTS = tuple(range(120))


@dataclass
class Program:
    core: object
    orchestration: bytes
    directory: object

    @property
    def children(self):
        return [(234, self.core), (219, self.directory)]

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.IN] * 120 + [D.INOUT] * 80 + [D.IN, D.INOUT] + [D.SCALAR] * (10 + 4 * CORE_LIST_WORDS),
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=self.children,
            )
        )


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    from ...common.orchestration.transport import build_directory  # noqa: PLC0415

    compiler = KernelCompiler(platform)
    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 8 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return Program(
        core,
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        build_directory(platform, build_dir=Path(build_dir) / "directory", pto_isa_root=pto_isa_root),
    )


def encode(inputs):
    """Encode complete logical Host operands; source-owner slicing occurs in C++."""
    import numpy as np  # noqa: PLC0415

    from ...common.host_binding import encode_bf16  # noqa: PLC0415

    values = dict(inputs)
    if "native_root" in values:
        root = Path(values["native_root"])
        values.update(
            fn=np.fromfile(root / "ffn-hc-950/fn.bin", "<f4").reshape(24, 4, 5120),
            scale=np.fromfile(root / "ffn-hc-950/scales.bin", "<f4"),
            bias=np.fromfile(root / "ffn-hc-950/base.bin", "<f4"),
            gamma=np.fromfile(root / "norm-a3-D105/gamma.bin", "<u2"),
        )
    fn = np.asarray(values["fn"], "<f4").view("<u4")
    rounded = np.where((fn & 0x7F800000) == 0x7F800000, fn, (fn + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(
        "<f4"
    )
    padded = np.zeros((4, 5120, 32), "<f4")
    padded[:, :, :24] = rounded.transpose(1, 2, 0)
    return b"".join(
        (
            encode_bf16(values["residual"]) if "residual" in values else bytes(8 * 4 * 5120 * 2),
            encode_bf16(values["attention"]) if "attention" in values else bytes(8 * 5120 * 2),
            np.asarray(values["coeff"], "<f4").tobytes() if "coeff" in values else bytes(768),
            padded.tobytes(),
            np.asarray(values["scale"], "<f4").tobytes(),
            np.asarray(values["bias"], "<f4").tobytes(),
            encode_bf16(values["gamma"]),
        )
    )


def prepare(  # noqa: PLR0912 -- validates complete and resident named operands.
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    owners=None,
    placement=None,
    global_offset=0,
    frames=None,
    front_offsets=(0, 0),
    attention_offset=0,
):
    import numpy as np  # noqa: PLC0415
    from simpler.task_interface import DataType, Tensor  # noqa: PLC0415

    from ...common import fixed_global_regions  # noqa: PLC0415
    from ...common.exchange.native import upload  # noqa: PLC0415
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415
    from .kernels.orchestration.deploy import prepare as prepare_binding  # noqa: PLC0415

    memory = worker.device_memory(worker_id=0)
    source_windows = tuple(
        memory.get_base_addr(deviceid=device, coreid=core) for device in device_ids for core in range(30)
    )
    if isinstance(front_offsets, dict):
        front_offsets = (front_offsets["residual"], front_offsets["coefficients"])
    offsets = [front_offsets[0], attention_offset, front_offsets[1]]
    collections = [inputs.get("front_frames"), inputs.get("attention_frames"), inputs.get("front_frames")]
    live, source_records, sources = [], [], []
    normalized = dict(inputs)
    mode = 0
    for field, name in enumerate(("residual", "attention", "coeff")):
        value = inputs.get(name)
        if isinstance(value, dict) and "endpoints" in value:
            value = value["endpoints"]
        if isinstance(value, Endpoint):
            value = (value,) * 80
        direct = isinstance(value, (tuple, list)) and value and isinstance(value[0], Endpoint)
        if direct:
            if len(value) != 80:
                raise ValueError(f"{name}: expected 80 logical owner descriptors")
            collection = value
            offsets[field] = 0
            normalized.pop(name, None)
        else:
            collection = collections[field]
        records = np.zeros((120, 3), "<u8")
        if collection is not None:
            mode |= 1 << field
            if direct:
                indexed = ((30 * (rank % 4) + rank // 4, ep.tensor()) for rank, ep in enumerate(collection))
            else:
                rows = tuple(tuple(row) for row in collection["windows"])
                if len(rows) != 4 or any(len(row) not in (20, 30) for row in rows):
                    raise ValueError("HC requires all 20 source Blocks on each Device")
                indices = collection.get("cores", (range(20),) * 4)
                indexed = (
                    (30 * child + block, row[core])
                    for child, row in enumerate(rows)
                    for block, core in enumerate(indices[child])
                )
            for index, value in indexed:
                tensor = value if isinstance(value, Tensor) else value.tensor((value.nbytes,), DataType.UINT8)
                address, extent = fixed_global_regions.native_span(tensor)
                matches = [
                    (owner, window)
                    for owner, window in enumerate(source_windows)
                    if window.base <= address and extent <= window.nbytes - (address - window.base)
                ]
                if len(matches) != 1:
                    raise ValueError("HC source allocation outside one physical Core")
                owner, window = matches[0]
                records[index] = owner, address - window.base, extent
                live.append((f"HC {name}", address, extent))
                sources.append(tensor)
        source_records.append(records)
    front_offsets = (offsets[0], offsets[2])
    attention_offset = offsets[1]
    weights = inputs.get("weights")
    cursor = global_offset
    if not isinstance(weights, Tensor):
        payload = encode(normalized)
        address = memory.get_base_addr(memory="global") + cursor
        fixed_global_regions.claim(worker, [("HC complete operands", address.base, len(payload))], live=live)
        weights = address.tensor((len(payload),), DataType.UINT8)
        cursor += len(payload)
    result = prepare_binding(
        worker,
        dict(sources=tuple(sources), source_windows=source_windows, weights=weights),
        device_ids=device_ids,
        frames=frames,
        owners=owners,
        placement=placement,
    )
    if cursor != global_offset:
        upload(worker, address, payload)
    control = np.zeros((4, 2048), "<u8")
    control[:, :80] = [child for child, _ in result["placement"]]
    control[:, 768:1128] = source_records[0].reshape(-1)
    control[:, 1128:1488] = source_records[1].reshape(-1)
    control[:, 1488:1848] = source_records[2].reshape(-1)
    routing = worker.create_buffer(control.nbytes)
    routing.host_view()[:] = control.tobytes()
    result.update(
        worker=worker,
        routing=routing,
        mode=mode,
        front_offsets=tuple(front_offsets),
        attention_offset=attention_offset,
        next_global_offset=cursor,
    )
    return result


def arguments(binding, child, *, group_id):
    from simpler.task_interface import DataType, TaskArgs, TensorTransfer  # noqa: PLC0415
    from simpler.task_interface import TensorArgType as T  # noqa: PLC0415

    if type(group_id) is not int or group_id not in range(8):
        raise ValueError("HC FFN requires its 80-owner Group ID")
    args = TaskArgs()
    # Window descriptors carry addresses; only this Device's physical frames are writable.
    for value in binding["source_windows"]:
        args.add_tensor(value, T.INPUT)
    for (owner, _), frame in zip(binding["placement"], binding["rank_frames"], strict=True):
        args.add_tensor(frame, T.INOUT if owner == child else T.INPUT)
    args.add_tensor(binding["weights"], T.INPUT)
    args.add_tensor(
        binding["routing"].tensor((2048,), DataType.UINT64, byte_offset=child * 16384),
        T.INOUT,
        transfer=TensorTransfer.NONE,
    )
    for value in (
        child,
        *binding["device_ids"],
        group_id,
        binding["mode"],
        *binding["front_offsets"],
        binding["attention_offset"],
    ):
        args.add_scalar(value)
    for row in binding["cores"]:
        for word in pack_core_list(row):
            args.add_scalar(word)
    return args


def output_bindings(worker, binding):
    """Return ordered genuine output descriptors from the C++ deployment directory."""
    import numpy as np  # noqa: PLC0415

    from ...common.fixed_global_regions import native_span  # noqa: PLC0415
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415

    records = np.frombuffer(binding["routing"].host_view(), "<u8").reshape(4, 2048)
    result = {name: [] for name in ("post_z", "xffn", "ffn_coeff")}
    for rank in range(80):
        declared = [row[128 + 8 * rank : 128 + 8 * (rank + 1)] for row in records]
        record = next((record for record in declared if record[3] == 4096), None)
        if record is None:
            raise ValueError("HC output directory is pending; observe the root completion first")
        child, core = map(int, record[:2])
        if (child, core) != binding["placement"][rank]:
            raise ValueError("HC output record differs from its prepared physical placement")
        tensor = binding["rank_frames"][rank]
        base, _ = native_span(tensor)
        window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
        for index, name in enumerate(result):
            offset, size = map(int, record[2 + 2 * index : 4 + 2 * index])
            result[name].append(
                Endpoint(window + (base - window.base) + offset, size, child, core, binding["device_ids"][child])
            )
    return {name: tuple(values) for name, values in result.items()}


def launch(worker, program, binding, *, group_id, config=None):
    """Submit the four native Device calls once; the caller owns the outer wait."""
    from simpler.task_interface import CallConfig  # noqa: PLC0415

    handle = program.register(worker)
    calls = [arguments(binding, child, group_id=group_id) for child in range(4)]
    config = CallConfig() if config is None else config

    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, calls, config, workers=list(range(4)))

    return worker.submit(root), (handle,)


def resident_outputs(binding, completion=None):
    return {
        name: dict(endpoints=values, completion=completion)
        for name, values in output_bindings(binding["worker"], binding).items()
    }
