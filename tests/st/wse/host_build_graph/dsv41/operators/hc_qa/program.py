# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native build, registration and resident deployment interface."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, Tensor, TensorArgType
from simpler.worker import RunHandle
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint

OPERANDS = ("x", "pre_mix", "fn", "gamma", "scales", "base", "wqa", "wscale")
SPECS = {
    "x": ((8, 4, 5120), DataType.BFLOAT16, (8, 4, 64)),
    "pre_mix": ((8, 4), DataType.FLOAT32, (8, 4)),
    "fn": ((4, 5120, 48), DataType.UINT16, (4, 64, 48)),
    "gamma": ((5120,), DataType.BFLOAT16, (64,)),
    "scales": ((3,), DataType.FLOAT32, (3,)),
    "base": ((24,), DataType.FLOAT32, (24,)),
    "wqa": ((40, 5120, 32), DataType.UINT8, (40, 64, 32)),
    "wscale": ((1280, 160), DataType.UINT8, (1280, 2)),
}

FIELDS = {
    "x": (0, 4096),
    "pre_mix": (4096, 128),
    "y": (4224, 1024),
    "norm": (5248, 1024),
    "q": (48256, 512),
    "qscale": (48768, 16),
    "coefficients": (48832, 768),
    "qa": (49600, 20480),
}
_ORCHESTRATION = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"


WEIGHT_BYTES = 193920
FRAME_BYTES = 215040


# ── Program Build ─────────────────────


def build(binding=None, *, build_dir):
    """Registerable sharded entry with writable frames and three read-only columns."""
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.INOUT] * 80 + [D.IN] * 240 + [D.SCALAR] * 13,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler("wsesim").compile_orchestration(
            "host_build_graph", str(_ORCHESTRATION), build_dir=str(build_dir)
        ),
        children=kernel_needs(build_dir),
    )


def kernel_needs(build_dir):
    """Build the separate-weight K201 and K1 used by both field and C2 entries."""
    compiler = KernelCompiler("wsesim")
    root = Path(__file__).parent / "kernels/incore"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    result = []
    for kernel_id, source, signature in (
        (1, "t1_qa_projection.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 4),
        (201, "t201_hc_norm.cpp", [D.INOUT, D.IN, D.IN, D.IN] + [D.SCALAR] * 6),
    ):
        binary = compiler.compile_incore(
            str(root / source),
            core_type="",
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
            build_dir=str(build_dir),
        )
        result.append((kernel_id, CoreCallable.build(signature=signature, binary=binary)))
    return result


def head_children(build_dir):
    """Output HC normalization and replication onto all vocabulary ranks."""
    compiler = flash_norm_compiler(flash_norm=True)
    root = Path(__file__).parent / "kernels/incore"
    children = []
    for kernel_id, source, signature in (
        (253, "t253_head.cpp", [D.IN, D.IN, D.IN, D.OUT, D.OUT, D.INOUT, D.SCALAR]),
        (255, "t255_distribute.cpp", [D.IN, D.INOUT, D.OUT]),
    ):
        children.append(
            (
                kernel_id,
                CoreCallable.build(
                    signature=signature,
                    binary=compiler.compile_incore(
                        str(root / source),
                        core_type="",
                        build_dir=str(build_dir),
                        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
                    ),
                ),
            )
        )
    return children


# ── Resource Planning ─────────────────


def hc_qa_plan(inputs, placement=None):
    """Pack each QA rank's model record in projection panel order."""
    data = encode_inputs(inputs)
    for name in ("fn", "gamma", "scales", "base", "wqa", "wscale"):
        if data[name].shape != SPECS[name][0]:
            raise ValueError(f"HC {name} has invalid shape")
    records = {}
    for rank, core in enumerate(cores_for(80, placement)):
        col = slice(64 * rank, 64 * (rank + 1))
        panels = np.pad(data["wqa"][:, col].reshape(4, 10, 64, 32), ((0, 0), (0, 0), (0, 64), (0, 0)))
        scales = np.pad(data["wscale"][:, 2 * rank : 2 * rank + 2], ((0, 0), (0, 2)), constant_values=127)
        record = bytearray(WEIGHT_BYTES)
        record[:24576] = data["fn"][:, col].tobytes()
        record[24576:24704] = data["gamma"][col].tobytes()
        projection = memoryview(record)[24704:]
        projection[:12] = data["scales"].tobytes()
        projection[64:160] = data["base"].tobytes()
        # Each PE reads nine adjacent 4096-byte panels and one panel after the 40 scale rows.
        projection[192:147648] = panels[:, :9].tobytes()
        projection[147648:152768] = scales.tobytes()
        projection[152768:169152] = panels[:, 9].tobytes()
        records[core] = bytes(record)
    return records, {}


# ── Request Preparation ───────────────


def prepare(worker, inputs, *, cores=None, device_ids=None, rms_epsilon=1e-6, group_id=0):
    placement = cores
    """Prepare one independent invocation with rank-ordered fixed SRAM columns."""
    if not np.isfinite(rms_epsilon) or rms_epsilon <= 0 or type(group_id) is not int or group_id not in range(8):
        raise ValueError("invalid HC QA epsilon or group")
    if isinstance(inputs, tuple):
        inputs = dict(zip(OPERANDS, inputs[0], strict=True))
    sources = bind_resident_inputs(inputs)
    device = device_id(worker, device_ids)
    cores = cores_for(80, placement)
    weights, _ = hc_qa_plan(inputs, placement)
    x, pre_mix = hc_qa_request(inputs, placement)
    args = TaskArgs()
    locations = {}
    # The caller retains producer endpoints through completion and closes this batch after readback.
    with preparation(worker) as batch:
        cleanup = ExitStack()
        batch.callback(cleanup.close)
        for name, data, shape, dtype in (
            ("frame", None, (FRAME_BYTES,), DataType.UINT8),
            ("weights", weights, (WEIGHT_BYTES,), DataType.UINT8),
            ("x", x, (8, 4, 64), DataType.BFLOAT16),
            ("pre_mix", pre_mix, (8, 4), DataType.FLOAT32),
        ):
            if name in sources:
                for ep in sources[name]:
                    if ep.device_id != device or ep.core not in cores:
                        raise ValueError("HC QA resident input outside selected ranks")
                    view = batch.input(ep.tensor(shapes=shape, dtype=dtype), child=ep.child, core=ep.core)
                    args.add_tensor(view.tensor, TensorArgType.INPUT)
                locations[name] = sources[name]
                continue
            size = FRAME_BYTES if data is None else len(data[cores[0]])
            addresses, owned = allocate_frames(batch, cores, size)
            cleanup.callback(owned.pop_all().close)
            locations[name] = tuple(
                Endpoint(address, size, 0, core, device) for address, core in zip(addresses, cores, strict=True)
            )
            register = batch.workspace if name == "frame" else batch.input
            for ep in locations[name]:
                view = register(
                    ep.address.tensor(shape, dtype),
                    child=0,
                    core=ep.core,
                    address=ep.address,
                    data=None if data is None else data[ep.core],
                )
                args.add_tensor(view.tensor, TensorArgType.INOUT if name == "frame" else TensorArgType.INPUT)
        # Mask bits select resident x and pre_mix. The ten placement words follow the FP32 epsilon bits and mask.
        mask = int("x" in sources) + 2 * int("pre_mix" in sources)
        epsilon = np.asarray(rms_epsilon, dtype="<f4").view("<u4").item()
        for word in (group_id, epsilon, mask, *physical_core_words(cores)):
            args.add_scalar(word)
        binding = Binding(
            worker=worker,
            batch=batch,
            args=args,
            locations=locations,
            cleanup=cleanup,
            cores=tuple(cores[i::4] for i in range(4)),
        )
        qa = binding.output_endpoints["qa"]
        binding["outputs"] = {
            "qa": dict(
                endpoints=tuple(qa.values()),
                windows=({ep.core: ep.tensor(shapes=(8, 1280), dtype=DataType.BFLOAT16) for ep in qa.values()},),
                layout="hc_rank_4local_plus_child",
                cores=binding["cores"],
                device_ids=(device,),
            )
        }
        cleanup.callback(binding.pop, "norm_publication", None)
    return binding


def hc_qa_request(inputs, placement=None):
    """Return the two local input columns in physical core order."""
    if isinstance(inputs, tuple):
        inputs = dict(zip(OPERANDS, inputs[0], strict=True))
    cores = cores_for(80, placement)
    columns = []
    for name in ("x", "pre_mix"):
        if isinstance(inputs[name], dict):
            columns.append({})
            continue
        value = np.asarray(inputs[name])
        if value.shape != SPECS[name][0]:
            raise ValueError(f"HC {name} has invalid shape")
        if name == "x":
            x = np.frombuffer(encode_bf16(value), dtype="<u2").reshape(value.shape)
            columns.append({core: x[:, :, 64 * r : 64 * (r + 1)].tobytes() for r, core in enumerate(cores)})
        else:
            columns.append(dict.fromkeys(cores, value.astype("<f4").tobytes()))
    return tuple(columns)


def encode_inputs(inputs, *, pending_x=False):
    """Encode whole Host operands once, without selecting mathematical owners."""

    if isinstance(inputs, tuple):
        inputs = dict(zip(OPERANDS, inputs[0], strict=True))
    if inputs.get("input_layout", "sharded") != "sharded":
        raise ValueError("HC requires the original sharded input layout")
    encoded = {}
    for name in OPERANDS:
        if pending_x and name == "x":
            # The layer's incoming task is the only writer of the HC residual.
            encoded[name] = None
            continue
        value = inputs[name]
        if isinstance(value, Tensor) or (isinstance(value, dict) and name not in ("x", "pre_mix")):
            raise TypeError(f"HC Host encoding requires an array for {name}")
        if isinstance(value, dict):
            encoded[name] = value
            continue
        value = np.asarray(value)
        if name in ("x", "pre_mix") and value.shape != SPECS[name][0]:
            raise ValueError(f"HC {name} has invalid shape")
        if name in ("x", "gamma"):
            encoded[name] = np.frombuffer(encode_bf16(value), dtype="<u2").reshape(value.shape)
        elif name == "fn":
            bits = np.ascontiguousarray(value, dtype="<f4").view("<u4")
            rounded = (bits + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
            weights = np.where((bits & 0x7F800000) == 0x7F800000, bits, rounded).view("<f4")
            high = (weights.view("<u4") >> 16).astype("<u2")
            high_value = (high.astype("<u4") << 16).view("<f4")
            low = ((weights - high_value).view("<u4") >> 16).astype("<u2")
            if not np.array_equal(high_value + (low.astype("<u4") << 16).view("<f4"), weights):
                raise ValueError("coefficient weights cannot be represented exactly by two BF16 operands")
            encoded[name] = (
                np.stack((high, low)).reshape(2, 3, 8, 4, 5120).transpose(3, 4, 1, 0, 2).reshape(4, 5120, 48)
            )
        elif name == "wqa":
            encoded[name] = value.T.reshape(5120, 40, 32).transpose(1, 0, 2).astype("u1")
        elif name == "wscale":
            encoded[name] = value.astype("u1")
        else:
            encoded[name] = value.astype("<f4")
    return encoded


# ── Execution ─────────────────────────


def launch(worker, handle, binding, config):
    if binding["worker"] is not worker:
        raise ValueError("wrong HC worker")
    binding.pop("norm_publication", None)
    run = binding["batch"].launch(handle, binding["args"], config)
    binding["norm_publication"] = NormPublication(binding, run, tuple(binding.output_endpoints["norm"].values()))
    return run


# ── Results ───────────────────────────


class Binding(dict):
    @property
    def output_endpoints(self):
        return {
            name: {r: ep.slice(start, n) for r, ep in enumerate(self["locations"]["frame"])}
            for name, (start, n) in FIELDS.items()
            if name not in ("x", "pre_mix")
        }

    @property
    def input_endpoints(self):
        return {name: dict(enumerate(self["locations"][name])) for name in ("x", "pre_mix")}


@dataclass(frozen=True, eq=False)
class NormPublication:
    producer: object
    completion: RunHandle
    endpoints: tuple

    def require(self, worker):
        if self.producer["worker"] is not worker or self.producer.get("norm_publication") is not self:
            raise ValueError("HC norm producer or generation was replaced")

    def inputs(self, worker, source):
        self.require(worker)
        if (
            source.get("worker") is not worker
            or source.get("completion") is not self.completion
            or tuple(source.get("shape", ())) != (8, 5120)
            or source.get("dtype") != "bf16"
        ):
            raise ValueError("resident HC norm requires the original Worker, completion and BF16 [8,5120]")
        shards = source.get("shards", ())
        if len(shards) != 80:
            raise ValueError("requires eighty HC norm shards")
        for rank, (shard, ep) in enumerate(zip(shards, self.endpoints, strict=True)):
            if (
                shard.get("endpoint") is not ep
                or shard.get("column") != 64 * rank
                or type(shard.get("row_stride_bytes")) is not int
                or shard["row_stride_bytes"] != 128
                or self.producer.output_endpoints["norm"][rank] != ep
            ):
                raise ValueError("resident HC norm shard differs from its producer")
        return tuple((ep, 128) for ep in self.endpoints)


def resident_norm(binding, completion):
    """Export the actual pending Run. Consumption must still wait it successfully."""
    publication = binding.get("norm_publication")
    if publication is None or publication.completion is not completion:
        raise ValueError("requires the current HC norm completion")
    worker = binding["worker"]
    publication.require(worker)
    return dict(
        worker=worker,
        shape=[8, 5120],
        dtype="bf16",
        completion=completion,
        publication=publication,
        shards=[dict(column=64 * r, endpoint=e, row_stride_bytes=128) for r, e in enumerate(publication.endpoints)],
    )


# ── Private Implementation ────────────


def resident_endpoints(inputs):
    """Resolve HC input shards independently of the Host operands."""
    sources = {}
    for name in ("x", "pre_mix"):
        descriptor = inputs[name]
        if not isinstance(descriptor, dict):
            continue
        fields = {"endpoints", "completion"}
        if name == "x" and descriptor.get("host_initialized") is True and descriptor.get("completion") is None:
            fields.add("host_initialized")
        if set(descriptor) != fields:
            raise ValueError(f"resident HC {name} requires endpoints and a completion descriptor")
        endpoints = descriptor["endpoints"]
        if not isinstance(endpoints, tuple) or len(endpoints) != 80:
            raise ValueError(f"resident HC {name} requires eighty rank-ordered Endpoint objects")
        if any(not isinstance(endpoint, Endpoint) or endpoint.nbytes != FIELDS[name][1] for endpoint in endpoints):
            raise ValueError(f"resident HC {name} endpoint extent differs from its source shard")
        sources[name] = endpoints
    return sources


def bind_resident_inputs(inputs):
    sources = resident_endpoints(inputs)
    # A synchronous Host upload for an all-masked residual has no producer task.
    producers = {name: inputs[name] for name in sources if "host_initialized" not in inputs[name]}
    wait_for_resident_inputs(producers)
    return sources


def wait_for_resident_inputs(inputs):
    """Standalone Chip submissions can only wait on an upstream Run."""
    resident_dependencies(inputs, allow_tasks=False)


def resident_dependencies(inputs, *, allow_tasks=True):
    """Wait submitted producers and retain genuine native task dependencies.

    Call before querying Device memory or performing any initialization upload.
    Confirm a producing SRAM batch's current Run before handing off its views.
    Even a handle reporting done must be waited. The native scheduler validates
    TaskHandle scope and lifetime.
    """

    from simpler.task_interface import TaskHandle  # noqa: PLC0415
    from simpler.worker import RunHandle  # noqa: PLC0415
    from simpler.wse.sram_init import _wait_for_sram_run  # noqa: PLC0415

    completions = []
    for name, value in inputs.items():
        if not isinstance(value, dict) or not ("endpoints" in value or "windows" in value):
            continue
        completion = value["completion"]
        if not allow_tasks and not isinstance(completion, RunHandle):
            raise TypeError("standalone resident inputs require a RunHandle")
        if not isinstance(completion, (RunHandle, TaskHandle)):
            raise TypeError(f"{name}: resident completion must be RunHandle or native TaskHandle")
        if not any(completion is previous for previous in completions):
            completions.append(completion)
    for completion in completions:
        if isinstance(completion, RunHandle):
            _wait_for_sram_run(completion)
    return tuple(completion for completion in completions if isinstance(completion, TaskHandle))


@contextmanager
def preparation(worker, batch=None, *sources):
    """Join the caller's batch or adopt the frames of completed upstream calls."""

    sources = [source for source in sources if source is not None]
    if batch is not None:
        if batch.worker is not worker or any(source["batch"] is not batch for source in sources):
            raise ValueError("pending operands require their producing batch")
        yield batch
        return
    if any(source["batch"].worker is not worker for source in sources):
        raise ValueError("resident operands belong to another Worker")
    retained = []
    try:
        for source in sources:
            cleanup = source["cleanup"]
            retained.append((cleanup, cleanup.pop_all()))
        with SramBinding(worker) as active:
            for cleanup, frames in retained:
                cleanup.callback(frames.close)
                active.callback(cleanup.close)
            retained.clear()
            yield active
    finally:
        # A rejected acquisition leaves the previous, possibly running, owner intact.
        for cleanup, frames in retained:
            cleanup.callback(frames.close)


def physical_core_words(cores, *, capacity=None, distinct=True):
    """Pack eight physical Core IDs into each scalar for direct Chip calls."""
    values = tuple(cores)
    if capacity is not None and len(values) > capacity:
        raise ValueError("physical Core list exceeds its logical capacity")
    if any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in values):
        raise ValueError(f"physical Core IDs must be distinct values in [0, {DEVICE_CORES - 1}]")
    if distinct and len(set(values)) != len(values):
        raise ValueError("physical Core IDs must be distinct")
    if capacity is None:
        capacity = len(values)
    data = bytes(values) + bytes(capacity - len(values))
    return tuple(int.from_bytes(data[start : start + 8], "little") for start in range(0, capacity, 8))


def bf16_bytes(values):
    """Pack logical floats as little-endian, nearest-even BF16, preserving Inf/NaN."""
    bits = np.asarray(values, dtype="<f4").view("<u4")
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    special = (bits & 0x7F800000) == 0x7F800000
    return np.where(special, bits >> 16, rounded).astype("<u2").tobytes()


def encode_bf16(values):
    values = np.asarray(values)
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        return values.astype("<u2", copy=False).tobytes()
    return bf16_bytes(values)


RETICLES = 4
ROWS = 5
COLUMNS = 6
CORES = RETICLES * ROWS * COLUMNS
REGION_CORES = 30
DEVICE_CORES = RETICLES * REGION_CORES
LOGICAL_OWNERS_PER_REGION = 30
CORES_PER_DEVICE = LOGICAL_OWNERS_PER_REGION
# Single-device deployment places each logical Reticle in one 30-Core synchronization region.
DEFAULT_CORE_IDS = tuple(
    REGION_CORES * (owner // LOGICAL_OWNERS_PER_REGION) + owner % LOGICAL_OWNERS_PER_REGION for owner in range(CORES)
)


def placement_override(core_ids):
    """Validate optional physical Core IDs in logical owner order."""
    if core_ids is None:
        return None
    cores = tuple(core_ids)
    if (
        len(cores) != CORES
        or any(type(core) is not int or not 0 <= core < DEVICE_CORES for core in cores)
        or len(set(cores)) != CORES
    ):
        raise ValueError(f"placement requires {CORES} distinct physical Core IDs in [0, {DEVICE_CORES - 1}]")
    return cores


def region_owner(region, local):
    """Map a reticle-local logical coordinate to its [0, 119] logical owner."""
    return LOGICAL_OWNERS_PER_REGION * region + local


def interleaved_owner(rank):
    """Map a reticle-interleaved logical rank to its [0, 119] logical owner."""
    return region_owner(rank % RETICLES, rank // RETICLES)


def physical_core_id(owner, core_ids=None):
    if type(owner) is not int or not 0 <= owner < CORES:
        raise ValueError(f"logical owner outside [0, {CORES - 1}]")
    if core_ids is not None:
        return core_ids[owner]
    region, local = divmod(owner, LOGICAL_OWNERS_PER_REGION)
    return REGION_CORES * region + local


def cores_for(count, placement):
    mapping = placement_override(placement)
    return tuple(physical_core_id(interleaved_owner(rank), mapping) for rank in range(count))


def device_id(worker, selected=None):
    """Validate the single Device selected by the L2 Worker."""
    if worker.level != 2:
        raise ValueError("DSv4.1 deployment requires an L2 Worker")
    if isinstance(selected, (tuple, list)):
        if len(selected) != 1:
            raise ValueError("DSv4.1 accepts exactly one Device")
        selected = selected[0]
    actual = worker._config.get("device_id", 0)
    if selected is not None and int(selected) != actual:
        raise ValueError("DSv4.1 placement must use the L2 Worker's executing Device")
    return actual


def allocate_frames(batch, cores, sizes):
    cores = tuple(cores)
    counts = (sizes,) * len(cores) if isinstance(sizes, int) else tuple(sizes)
    physical_core_words(cores)
    memory = batch.worker.device_memory()
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    groups = {}
    for core, count in zip(cores, counts, strict=True):
        if count <= 0:
            raise ValueError("empty front record")
        groups.setdefault(count, []).append(core)
    records = {}
    for count, owners in groups.items():
        addresses = memory.alloc_local(tuple(owners), shape=(count,), dtype=DataType.UINT8)
        cleanup.callback(memory.free_local, addresses)
        records.update(zip(owners, addresses, strict=True))
    return tuple(records[c] for c in cores), cleanup


def bind_column(batch, args, cores, size, direction, payload=None, shape=None, dtype=DataType.UINT8, cleanup=None):
    cores = tuple(cores)
    addresses, owned = allocate_frames(batch, cores, size)
    if cleanup is not None:
        cleanup.callback(owned.pop_all().close)
    register = {
        TensorArgType.INPUT: batch.input,
        TensorArgType.OUTPUT_EXISTING: batch.output,
        TensorArgType.INOUT: batch.workspace,
    }[direction]
    endpoints = []
    for i, (core, address) in enumerate(zip(cores, addresses, strict=True)):
        ep = Endpoint(address, size, 0, core, device_id(batch.worker))
        tensor = ep.tensor(shapes=shape, dtype=dtype)
        register(tensor, address=address, child=0, core=core, data=payload(i) if callable(payload) else payload)
        args.add_tensor(tensor, direction)
        endpoints.append(ep)
    return tuple(endpoints)


FLASH_NORM_FLAG = "-DDSV41_LAYER_RMS_NORM_EPS=1e-20f"


def compiler_with_flags(platform="wsesim", *extra_flags):
    """Return a KernelCompiler configured with extra simulator in-core flags."""
    if not extra_flags:
        return KernelCompiler(platform)

    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), *extra_flags]

    return Compiler(platform)


def flash_norm_compiler(platform="wsesim", *, flash_norm=False):
    """Select the Flash checkpoint RMSNorm epsilon when building layer operators."""
    return compiler_with_flags(platform, FLASH_NORM_FLAG) if flash_norm else KernelCompiler(platform)
