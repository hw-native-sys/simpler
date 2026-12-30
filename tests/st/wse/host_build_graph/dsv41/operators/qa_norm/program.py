# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""QA normalization for standalone requests and the C2 MLA front.

MLA packs gamma into the layer model and schedules K14 in its own Run.
Standalone callers register once and wait on the batch before reading packets or releasing SRAM."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    ChipCallable,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
    get_element_size,
)

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import (
    DEVICE_CORES,
    allocate_frames,
    device_id,
    encode_bf16,
    flash_norm_compiler,
    interleaved_owner,
    physical_core_id,
    physical_core_words,
    placement_override,
    preparation,
)

OWNERS = 80
FIELDS = {
    "gamma": (0, 256),
    "qr": (0, 256),
    "qr_codes": (0, 128),
    "qr_scales": (128, 4),
}
KERNEL_ID = 14
LOGICAL_OWNERS_PER_REGION = OWNERS // 4


__all__ = [
    "prepare",
    "arguments",
    "build_core",
    "build",
    "register",
    "children",
    "launch",
]


# ── Program Build ─────────────────────


def build_core(platform="wsesim", *, flash_norm=False, build_dir=None, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)

    compiler = flash_norm_compiler(platform, flash_norm=flash_norm)
    return CoreCallable.build(
        signature=[D.IN, D.OUT, D.IN] + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(Path(__file__).parent / "kernels/incore/t14_qa_norm.cpp"),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
        ),
    )


def children(platform="wsesim", *, build_dir=None, pto_isa_root=None, flash_norm=False):
    return [
        (
            KERNEL_ID,
            build_core(
                platform,
                flash_norm=flash_norm,
                build_dir=build_dir,
                pto_isa_root=pto_isa_root,
            ),
        )
    ]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None, token_count=8):
    """Compile the direct Chip ABI for the requested token count."""
    if type(token_count) is not int or not 1 <= token_count <= 8:
        raise ValueError("QA normalization requires one to eight tokens")
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    count = 10 * token_count
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    binary = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return ChipCallable.build(
        platform=platform,
        signature=[D.OUT] * count + [D.IN] * (2 * count) + [D.SCALAR] * (2 + (count + 7) // 8),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root),
    )


def register(worker, platform="wsesim", **kwargs):
    return worker.register(build(platform, **kwargs))


# ── Resource Planning ─────────────────


def qa_weights(gamma):
    """Return the ten BF16 lanes in interleaved HC rank order."""
    packed = encode_bf16(gamma)
    if len(packed) != 2560:
        raise ValueError("expected 1280 QA normalization coefficients")
    return {36 * (rank % 4) + rank // 4: packed[256 * (rank % 10) : 256 * (rank % 10 + 1)] for rank in range(80)}


# ── Request Preparation ───────────────


def prepare(
    worker,
    inputs,
    *,
    batch=None,
    device_ids=None,
    cores=None,
    token_count=8,
    publish_bf16=True,
    upstream=None,
):
    device = device_id(worker, device_ids)
    encoded = {}
    for name, shape in (("qa", (8, 1280)), ("gamma", (1280,))):
        value = inputs[name]
        if name == "qa" and isinstance(value, dict):
            encoded[name] = value
        else:
            if np.shape(value) != shape:
                raise ValueError(f"QA {name} requires {shape}")
            encoded[name] = encode_bf16(value)
    # A separate batch must observe the upstream publication before it borrows QA.
    if batch is None and upstream is not None:
        publication = upstream.get("norm_publication")
        if publication is not None:
            publication.require(worker)
            upstream["batch"].wait(publication.completion)
    with preparation(worker, batch, upstream) as active:
        return _bind(
            active,
            encoded,
            device_ids=device,
            cores=cores,
            token_count=token_count,
            publish_bf16=publish_bf16,
        )


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config):
    if worker is not binding["batch"].worker:
        raise ValueError("SRAM binding belongs to another Worker")
    return binding["batch"].launch(handle, arguments(binding, 0), config)


# ── Private Implementation ────────────


def _placement(qa, devices, cores, token_count):
    """Interleave the HC logical shards while looking up replicas by physical Core."""
    source_windows = None
    if isinstance(qa, dict) and "windows" in qa:
        source_windows = {core: tensor for row in qa["windows"] for core, tensor in row.items()}
        if len(source_windows) != sum(map(len, qa["windows"])) or tuple(qa.get("device_ids", devices)) != devices:
            raise ValueError("QA replicas must have distinct physical Cores on the executing Device")
        if cores is None and qa.get("layout") == "hc_rank_4local_plus_child":
            cores = qa["cores"]
    cores = tuple(cores) if cores is not None else None
    if cores is not None and len(cores) == 4 and all(isinstance(row, (tuple, list)) for row in cores):
        physical = tuple(core for row in cores for core in row)
        counts = (len(range(shard, 10 * token_count, 4)) for shard in range(4))
        if (
            any(len(row) not in (count, 20) for row, count in zip(cores, counts, strict=True))
            or any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in physical)
            or len(set(physical)) != len(physical)
        ):
            raise ValueError("QA requires distinct physical Core IDs for each token's HC shards")
        row = tuple(cores[rank % 4][rank // 4] for rank in range(10 * token_count))
    else:
        core_ids = placement_override(cores)
        row = tuple(physical_core_id(interleaved_owner(rank), core_ids) for rank in range(10 * token_count))
    if source_windows is not None and not set(row) <= source_windows.keys():
        raise ValueError("QA requires local BF16 replicas on every selected Core")
    return (row,), source_windows


def _bind(batch, inputs, *, device_ids=(0,), cores=None, token_count=8, publish_bf16=True):
    """Bind a complete QA or a physical directory of pending QA replicas."""
    if type(token_count) is not int or not 1 <= token_count <= 8:
        raise ValueError("QA normalization requires one to eight tokens")
    if type(publish_bf16) is not bool:
        raise TypeError("publish_bf16 must be bool")
    worker = batch.worker
    devices = (device_id(worker, device_ids),)
    qa, gamma = inputs["qa"], inputs["gamma"]
    distributed = isinstance(qa, dict)
    placement, source_windows = _placement(qa, devices, cores, token_count)
    memories = (worker.device_memory(),)
    for child, memory in enumerate(memories):
        actual = memory.get_base_addr(coreid=0)
        declared = memory.get_base_addr(coreid=0, deviceid=devices[child])
        if actual.identity != declared.identity or actual.base != declared.base:
            raise ValueError("physical Device ID differs from the Worker's selected Device")
    packet_start = 256 if publish_bf16 else 0
    length = packet_start + 132
    host_offset = (length + 63) // 64 * 64
    allocated, cleanup = allocate_frames(batch, placement[0], length if distributed else host_offset + 20480)
    records, model_cleanup = allocate_frames(batch, placement[0], 256)
    cleanup.callback(model_cleanup.pop_all().close)
    weights = dict(zip(placement[0], records, strict=True))
    allocations = (dict(zip(placement[0], allocated, strict=True)),)
    windows = []
    bound = []
    for child, row in enumerate(placement):
        replicas = {}
        targets = {}
        for local, core in enumerate(row):
            rank = len(devices) * local + child
            base = allocations[child][core]

            def view(offset, n, c=child, k=core, a=base):
                start = a + offset
                return batch.view(start.tensor((n,), DataType.UINT8), address=start, child=c, core=k)

            targets[core] = base.tensor((length,), DataType.UINT8)
            batch.input(
                weights[core].tensor((256,), DataType.UINT8),
                address=weights[core],
                core=core,
                child=child,
                data=gamma[256 * (rank % 10) : 256 * (rank % 10 + 1)],
            )
            if publish_bf16:
                batch.output(view(*FIELDS["qr"]))
            batch.output(view(packet_start, 132))
            if distributed:
                source = (
                    source_windows[core]
                    if source_windows is not None
                    else qa["endpoints"][rank].tensor(shapes=(8, 1280), dtype=DataType.BFLOAT16)
                )
                operand = batch.input(source, child=child, core=core)
                if (
                    not operand.contiguous
                    or operand.nbytes != 20480
                    or tuple(source.shapes) != (8, 1280)
                    or DataType(source.dtype) != DataType.BFLOAT16
                ):
                    raise ValueError("QA requires local BF16 replicas")
                replicas[core] = source
            else:
                start = base + host_offset
                replicas[core] = start.tensor((8, 1280), DataType.BFLOAT16)
                batch.input(
                    batch.view(replicas[core], address=start, child=child, core=core),
                    data=qa,
                )
        windows.append(targets)
        bound.append(dict(qa=replicas))
    specs = {
        "qr": ((1, 128), DataType.BFLOAT16),
        "qr_codes": ((1, 128), DataType.UINT8),
        "qr_scales": ((1, 4), DataType.UINT8),
    }
    outputs = {
        name: dict(
            windows=tuple(
                {
                    core: (address + FIELDS[name][0] + (0 if name == "qr" else packet_start)).tensor(shape, dtype)
                    for core, address in row.items()
                }
                for row in allocations
            ),
            cores=placement,
            device_ids=devices,
            token_count=token_count,
            layout="token_then_k128",
            pending=True,
        )
        for name, (shape, dtype) in specs.items()
        if name != "qr" or publish_bf16
    }
    return Binding(
        worker=worker,
        device_ids=devices,
        cores=placement,
        batch=batch,
        cleanup=cleanup,
        allocations=tuple(allocations),
        weights=weights,
        borrowed={ep.core: ep for ep in qa.get("endpoints", ())} if distributed else {},
        windows=windows,
        inputs=tuple(bound),
        outputs=outputs,
        token_count=token_count,
        publish_bf16=publish_bf16,
    )


class Binding(dict):
    """Pending native fields with explicit Endpoint views for existing consumers."""

    @property
    def args(self):
        return arguments(self, 0)

    def site(self, rank):
        local, child = divmod(rank, len(self["device_ids"]))
        return child, self["cores"][child][local]

    @property
    def arenas(self):
        return tuple(self["allocations"][child][core] for child, core in self.sites())

    def sites(self):
        return (self.site(rank) for rank in range(10 * self["token_count"]))

    @property
    def cores(self):
        return self["cores"]

    @property
    def input_endpoints(self):
        result = {"qa": {}, "gamma": {}}
        for rank, (child, core) in enumerate(self.sites()):
            for name, endpoints in result.items():
                if name == "qa":
                    tensor = self["inputs"][child]["qa"][core]
                    if core in self["borrowed"]:
                        ep = self["borrowed"][core]
                        if ep.tensor(shapes=(8, 1280), dtype=DataType.BFLOAT16) != tensor:
                            raise ValueError("QA descriptor differs from the borrowed replica")
                        endpoints[rank] = ep
                        continue
                else:
                    size = FIELDS[name][1]
                    tensor = self["weights"][core].tensor((size,), DataType.UINT8)
                endpoints[rank] = endpoint(
                    tensor,
                    self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
                )
        return result

    @property
    def output_endpoints(self):
        return {
            name: {
                rank: endpoint(
                    descriptor["windows"][child][core],
                    memory=self["worker"].device_memory(worker_id=child),
                    child=child,
                    core=core,
                    device_id=self["device_ids"][child],
                )
                for rank, (child, core) in enumerate(self.sites())
            }
            for name, descriptor in self["outputs"].items()
        }

    @property
    def outputs(self):
        return self.output_endpoints

    @property
    def inputs(self):
        return self.input_endpoints


def arguments(binding, child):
    args = TaskArgs()
    cores = binding["cores"][child]
    for row, tag in (
        (binding["windows"][child], TensorArgType.OUTPUT_EXISTING),
        (binding["inputs"][child]["qa"], TensorArgType.INPUT),
    ):
        for core in cores:
            args.add_tensor(row[core], tag)
    for core in cores:
        args.add_tensor(binding["weights"][core].tensor((256,), DataType.UINT8), TensorArgType.INPUT)
    words = physical_core_words(cores)
    scalars = (int(binding["publish_bf16"]), binding["token_count"], *words)
    for scalar in scalars:
        args.add_scalar(scalar)
    return args


def endpoint(tensor, memory, *, child, core, device_id):
    base = memory.get_base_addr(coreid=core, deviceid=device_id)
    size = get_element_size(DataType(tensor.dtype))
    offset = int.from_bytes(tensor.buffer.body, "little") + tensor.byte_offset - base.base
    n = int(np.prod(tensor.shapes)) * size
    if offset < 0 or offset + n > base.nbytes:
        raise ValueError("nonlocal QA field")
    return Endpoint(base + offset, n, child, core, device_id)
