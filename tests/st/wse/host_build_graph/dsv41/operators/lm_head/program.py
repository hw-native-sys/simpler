# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One K2 per full vocabulary projection, standalone or after K255."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType, TensorTransfer
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint

VOCAB = 129280
HIDDEN = 5120
CORES = 120
X_BYTES = 8 * HIDDEN * 2
BOUNDARIES = tuple(16 * (r * (VOCAB // 16) // CORES) for r in range(CORES + 1))
WIDTHS = tuple(end - start for start, end in zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True))


KERNELS = Path(__file__).parent / "kernels"

# ── Program Build ─────────────────────


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    # Only the standalone chip declares partial as INOUT. K2 overwrites its full range.
    fields = [D.IN, D.INOUT, D.IN]
    binary = _compile_projection(platform, build_dir, pto_isa_root, "-ffp-contract=off")
    kernel = CoreCallable.build(signature=[*fields, D.SCALAR], binary=binary)
    entry = KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(KERNELS / "orchestration/orchestration.cpp"), build_dir=str(build_dir)
    )
    return ChipCallable.build(
        platform=platform,
        signature=fields * CORES + [D.SCALAR] * 15,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=entry,
        children=[(2, kernel)],
    )


def head_child(build_dir):
    """K255 supplies eight local rows for both Draft and Target."""
    binary = _compile_projection("wsesim", build_dir, None, "-ffp-contract=off", "-DDSV41_LOCAL_HEAD")
    return 2, CoreCallable.build(signature=[D.IN, D.OUT, D.IN, D.SCALAR], binary=binary)


# ── Resource Planning ─────────────────


@dataclass(frozen=True)
class Binding:
    batch: SramBinding
    root_args: TaskArgs
    fields: MappingProxyType
    placement: tuple
    widths = WIDTHS

    def __enter__(self):
        _require_available(self.batch.worker)
        return self

    def __exit__(self, exc_type, exc, tb):
        worker = self.batch.worker
        if getattr(worker, "_dsv41_pending", None) is not None:
            return
        try:
            self.batch.close()
        except BaseException:
            worker._dsv41_pending = (self.batch, None)
            if exc_type is None:
                raise


@dataclass
class _Weights:
    batch: SramBinding
    cleanup: ExitStack
    shards: tuple = ()
    live: bool = True

    def retire(self):
        self.live = False


@dataclass(frozen=True)
class Weight(Endpoint):
    owner: _Weights = field(repr=False, compare=False)


def positions(worker, device_ids=None, placement=None):
    """Resolve logical owner order to vocabulary rank order on the executing device."""
    _require_available(worker)
    if worker.level != 2:
        raise ValueError("LM projection requires an L2 Worker")
    device = worker._config.get("device_id", 0)
    if device_ids is not None:
        selected = tuple(device_ids) if isinstance(device_ids, (list, tuple)) else (device_ids,)
        if len(selected) != 1 or int(selected[0]) != device:
            raise ValueError("expected only the executing Device")
    if placement is None:
        cores = tuple(36 * (r % 4) + r // 4 for r in range(CORES))
    else:
        owners = tuple(placement)
        _check_cores(owners)
        cores = tuple(owners[30 * (r % 4) + r // 4] for r in range(CORES))
    return (worker.device_memory(),), tuple((0, core, device) for core in cores)


def weight_payloads(weight):
    """Encode contiguous vocabulary rows in rank order, independent of physical placement."""
    weight = np.asarray(weight)
    if weight.shape != (VOCAB, HIDDEN):
        raise ValueError("expected BF16 [vocab,hidden] weight")
    return (encode_bf16(weight[a:b]) for a, b in zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True))


# ── Request Preparation ───────────────


def prepare(worker, inputs, *, device_ids=None, placement=None):
    memories, sites = positions(worker, device_ids, placement)
    if np.asarray(inputs["x"]).shape != (8, HIDDEN):
        raise ValueError("expected X[8,5120]")
    x = encode_bf16(inputs["x"])
    source = _weight_source(worker, inputs["w"], sites)
    payloads = weight_payloads(inputs["w"]) if source is None else ()

    # Retire X and partial only after the previous run has drained. Hold W across batch acquisition.
    with ExitStack() as pending:
        if source is not None:
            weights = source.cleanup.pop_all()
            try:
                source.batch.close()
            except BaseException:
                source.cleanup.callback(weights.close)
                raise
            pending.callback(weights.close)

        with SramBinding(worker) as batch:
            if source is None:
                owner = _upload_weights(batch, memories[0], sites, payloads)
            else:
                owner = source
                owner.batch = batch
                owner.cleanup = weights
                batch.callback(weights.close)
                pending.pop_all()
                for ep in owner.shards:
                    batch.input(ep.tensor(), child=ep.child, core=ep.core)

            # E[3r:3r+3] names local X, its adjacent partial and the independent read-only W.
            frames = _allocate(memories[0], batch, sites, tuple(X_BYTES + 16 * d for d in WIDTHS))
            args = TaskArgs()
            fields = {}
            for rank, (address, site) in enumerate(zip(frames, sites, strict=True)):
                src = fields[rank, "source"] = Endpoint(address, X_BYTES, *site)
                out = fields[rank, "partial"] = Endpoint(address + X_BYTES, 16 * WIDTHS[rank], *site)
                weight = fields[rank, "w"] = owner.shards[rank]
                batch.input(src.tensor(), child=0, core=src.core, address=address, data=x)
                batch.output(out.tensor(), child=0, core=out.core, address=out.address)
                args.add_tensor(src.tensor(), TensorArgType.INPUT)
                args.add_tensor(out.tensor(), TensorArgType.INOUT)
                args.add_tensor(weight.tensor(), TensorArgType.INPUT)
            for word in physical_core_words(core for _, core, _ in sites):
                args.add_scalar(word)
    return Binding(batch, args, MappingProxyType(fields), sites)


def prepare_projection(batch, w, cores):
    """Keep the projection weights read-only and bind one full-write score view per owner."""
    worker = batch.worker
    _require_available(worker)
    _check_cores(cores)
    device = worker._config.get("device_id", 0)
    memory = worker.device_memory()
    payloads = weight_payloads(w)
    weights, logits = [], []
    for core, width, data in zip(cores, WIDTHS, payloads, strict=True):
        for name, size in (("w", width * 5120 * 2), ("logits", width * 8 * 2)):
            local = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
            batch.callback(memory.free_local, local)
            ep = Endpoint(local[0], size, 0, core, device)
            if name == "w":
                batch.input(ep.tensor(), address=ep.address, child=0, core=core, data=data)
                weights.append(ep)
            else:
                batch.output(ep.tensor(), address=ep.address, child=0, core=core)
                logits.append(ep)
    return tuple(weights), tuple(logits)


# ── Execution ─────────────────────────


def run(binding, chip, config):
    """Submit once and wait for K2 before reading any shard. The caller owns the batch."""
    batch = binding.batch
    worker = batch.worker
    _require_available(worker)
    _check_arguments(binding)
    handle = worker.register(chip)
    execution = None
    try:
        execution = batch.launch(handle, binding.root_args, config)
        batch.wait(execution, timeout=1200)
        result = read_partials(binding)
    except BaseException:
        # A rejected launch can still leave an older replay running. Only the current Run owns this handle.
        if batch._state == "quarantined" or (execution is not None and not execution.finalized):
            worker._dsv41_pending = (batch, handle)
        else:
            _retire_projection(worker, handle, failed=True)
        raise
    _retire_projection(worker, handle)
    return result


# ── Results ───────────────────────────


def read_partials(binding):
    """Preserve rank order within each width even when owner 0 moves to core 143."""
    partials = {1072: [], 1088: []}
    for rank, width in enumerate(WIDTHS):
        ep = binding.fields[rank, "partial"]
        raw = read_bytes(binding.batch.worker, ep.address, ep.nbytes)
        partials[width].append(decode_bf16(raw).reshape(8, width))
    return {f"partial_{width}": np.stack(parts) for width, parts in partials.items()}


# ── Private Implementation ────────────


def _require_available(worker):
    """Both unconfirmed device reclamation and lost registration acknowledgements prevent reuse."""
    if getattr(worker, "_dsv41_pending", None) is not None:
        raise RuntimeError("unconfirmed device reclamation requires Worker teardown")
    if getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("unconfirmed registration requires Worker teardown")


def _retire_projection(worker, handle, *, failed=False):
    """Record the uncertain registration once and keep the original execution error visible."""
    try:
        worker.unregister(handle)
    except BaseException as error:
        lost = getattr(worker, "_dsv41_lost_registration", [])
        lost.append((handle, type(error).__name__, str(error)))
        worker._dsv41_lost_registration = lost
        if not failed:
            raise


def _compile_projection(platform, build_dir, pto_isa_root, *flags):
    class Compiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), *flags]

    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = Compiler(platform)
    return compiler.compile_incore(
        str(KERNELS / "incore/t2_lm_head.cpp"),
        core_type="",
        build_dir=str(build_dir),
        pto_isa_root=pto_isa_root,
        extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
    )


def _check_cores(cores):
    if len(cores) != CORES or len(set(cores)) != CORES or any(type(c) is not int or not 0 <= c < 144 for c in cores):
        raise ValueError("expected 120 distinct physical Core IDs in [0, 143]")


def _weight_source(worker, weights, sites):
    if not isinstance(weights, dict):
        return None
    if set(weights) != set(range(CORES)) or not isinstance(weights[0], Weight):
        raise ValueError("LM weight binding requires all 120 initialized shards")
    owner = weights[0].owner
    if not owner.live or owner.batch.worker is not worker:
        raise ValueError("LM weights expired or from a different Worker")
    for rank, site in enumerate(sites):
        ep = weights[rank]
        if (
            ep is not owner.shards[rank]
            or (ep.child, ep.core, ep.device_id) != site
            or ep.nbytes != 2 * HIDDEN * WIDTHS[rank]
        ):
            raise ValueError("LM weight binding differs from the initialized rank or physical owner")
    return owner


def _allocate(memory, cleanup, sites, sizes):
    # Equal-size allocations share one allocator request, never a tensor or a logical rank.
    groups = {}
    for (_, core, _), size in zip(sites, sizes, strict=True):
        groups.setdefault(size, []).append(core)
    by_core = {}
    for size, cores in groups.items():
        addresses = memory.alloc_local(tuple(cores), shape=(size,), dtype=DataType.UINT8)
        cleanup.callback(memory.free_local, addresses)
        by_core.update(zip(cores, addresses, strict=True))
    return tuple(by_core[core] for _, core, _ in sites)


def _upload_weights(batch, memory, sites, payloads):
    owner = _Weights(batch, ExitStack())
    batch.callback(owner.cleanup.close)
    lengths = tuple(width * HIDDEN * 2 for width in WIDTHS)
    bases = _allocate(memory, owner.cleanup, sites, lengths)
    owner.cleanup.callback(owner.retire)
    owner.shards = tuple(Weight(bases[i], lengths[i], *sites[i], owner) for i in range(CORES))
    for ep, data in zip(owner.shards, payloads, strict=True):
        batch.input(ep.tensor(), child=0, core=ep.core, address=ep.address, data=data)
    return owner


def _check_arguments(binding):
    args = binding.root_args
    if args.tensor_count() != 3 * CORES or args.scalar_count() != 15:
        raise ValueError("invalid LM root arguments")
    for rank in range(CORES):
        for slot, name in enumerate(("source", "partial", "w")):
            index = 3 * rank + slot
            tag = TensorArgType.INOUT if slot == 1 else TensorArgType.INPUT
            if (
                args.tag(index) != tag
                or args.transfer(index) != TensorTransfer.NONE
                or args.no_dep(index)
                or args.tensor(index) != binding.fields[rank, name].tensor()
            ):
                raise ValueError("LM operands changed after preparation")
    for index, word in enumerate(physical_core_words(core for _, core, _ in binding.placement)):
        if args.scalar(index) != word:
            raise ValueError("LM placement changed after preparation")


def physical_core_words(cores, *, capacity=None, distinct=True):
    """Pack eight physical Core IDs into each scalar for direct Chip calls."""
    values = tuple(cores)
    if capacity is not None and len(values) > capacity:
        raise ValueError("physical Core list exceeds its logical capacity")
    if any(type(core) is not int or not 0 <= core < 144 for core in values):
        raise ValueError("physical Core IDs must be distinct values in [0, 143]")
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


def read_bytes(worker, address, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, address, nbytes=size)
        return bytes(host.host_view()[:size])
    finally:
        worker.release_buffer(host)


def decode_bf16(packed):
    return (np.frombuffer(packed, "<u2").astype("<u4") << 16).view("<f4")


def encode_bf16(values):
    values = np.asarray(values)
    if values.dtype.kind == "u" and values.dtype.itemsize == 2:
        return values.astype("<u2", copy=False).tobytes()
    return bf16_bytes(values)
