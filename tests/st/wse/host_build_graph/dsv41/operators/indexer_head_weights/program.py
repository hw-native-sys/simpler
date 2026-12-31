# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the same rank-ordered weight projection for a root or a caller."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication import indexer_exchange
from ...common.communication.tensor_transfer import Endpoint

# ── Program Build ─────────────────────


def build(binding, platform="wsesim", *, build_dir, pto_isa_root=None):
    root = Path(build_dir)
    root.mkdir(parents=True, exist_ok=True)
    children = [(binding.kernel, build_core(platform, build_dir=root / "weights", pto_isa_root=pto_isa_root))]
    if binding.transfers:
        children.append(
            (
                binding.transfers.kernel,
                indexer_exchange.build_core(platform, build_dir=root / "exchange", pto_isa_root=pto_isa_root, slots=5),
            )
        )
    binary = KernelCompiler(platform).compile_orchestration(
        "host_build_graph", str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"), build_dir=root
    )
    args = binding.args
    directions = {TensorArgType.INPUT: D.IN, TensorArgType.INOUT: D.INOUT, TensorArgType.OUTPUT_EXISTING: D.OUT}
    return ChipCallable.build(
        platform=platform,
        signature=[directions[args.tag(i)] for i in range(args.tensor_count())] + [D.SCALAR] * args.scalar_count(),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=children,
    )


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels/incore/t131_indexer_weights.cpp"
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.IN, D.IN] + [D.INOUT] * 6 + [D.SCALAR] * 2,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


# ── Resource Planning ─────────────────


def index_weights(ww):
    """Pack one BF16 column shard per normalization rank for the layer model."""

    values = np.asarray(ww)
    if values.shape != (32, 5120):
        raise ValueError("Expected index weights [32,5120]")
    if values.dtype != np.uint16:
        bits = np.asarray(values, dtype="<f4").view("<u4")
        values = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    values = np.ascontiguousarray(values, dtype="<u2")
    return {30 * (r % 4) + r // 4: values[:, 64 * r : 64 * (r + 1)].tobytes() for r in range(80)}


# ── Request Preparation ───────────────


def prepare(worker, inputs, *, device_ids=None, placement=None, upstream=None):
    devices = (worker._config.get("device_id", 0),)
    if device_ids is not None and tuple(device_ids) != devices:
        raise ValueError("Expected the executing Device")
    source = inputs.get("input_source")
    if source:
        pub = source["publication"]
        if upstream is not None and pub.producer is not upstream:
            raise ValueError("Expected the original HC producer")
        pub.inputs(worker, source)
        pub.producer["batch"].wait(pub.completion)
    _require_idle(worker)
    with ExitStack() as pending:
        if source:
            retained = pub.producer["cleanup"]
            pending.callback(retained.pop_all().close)
        with SramBinding(worker) as batch:
            if source:
                batch.callback(pending.pop_all().close)
            binding = prepare_in_graph(worker, inputs, batch=batch, device_ids=devices, placement=placement)
    return binding


def prepare_in_graph(worker, inputs, *, batch, device_ids, placement=None, norm_operands=None, group_id=3):
    projection = inputs["mode"] == "projection_pipeline"
    if (
        batch.worker is not worker
        or len(device_ids) != 1
        or inputs["mode"] not in ("projection_pipeline", "sum_fixture")
    ):
        raise ValueError("Invalid weights request")
    source = inputs.get("input_source")
    members, home, cores = _placement(inputs, placement, norm_operands)
    if source and (not projection or norm_operands is not None):
        raise ValueError("Conflicting weights inputs")
    _require_norm(batch, device_ids, norm_operands, projection)
    kernel = inputs.get("kernel_id", 0)
    if not 0 <= kernel <= 0x7FFFFFFF or not 0 <= group_id < 8:
        raise ValueError("Invalid weights kernel or group")
    body = TaskArgs()
    work = []
    sources = []
    moves = []
    for r, (core, data) in enumerate(zip(cores, inputs["fixtures"], strict=True)):
        size = 16384 + 1024 * (projection + (r == home))
        ws = _allocate(batch, core, size, device_ids[0])
        batch.workspace(indexer_exchange.operand(batch, ws), data=0)
        body.add_tensor(ws.tensor(), TensorArgType.INOUT)
        work.append(ws)
        ep, operand = _norm_operand(batch, r, core, device_ids[0], data, norm_operands, source, moves, projection)
        sources.append(ep)
        body.add_tensor(operand, TensorArgType.INOUT if moves and moves[-1][1] is ep else TensorArgType.INPUT)
        if projection:
            w = np.asarray(data["w"], dtype="<u2")
            if w.shape != (64, 32):
                raise ValueError("Expected a K64 W shard")
            panel = _allocate(batch, core, 4096, device_ids[0])
            batch.input(indexer_exchange.operand(batch, panel), data=w.T.tobytes())
            body.add_tensor(panel.tensor(), TensorArgType.INPUT)
    result = _allocate(batch, cores[home], 512, device_ids[0])
    batch.output(indexer_exchange.operand(batch, result))
    body.add_tensor(result.tensor(), TensorArgType.OUTPUT_EXISTING)
    exchange = indexer_exchange.prepare(
        batch,
        moves,
        device_ids=device_ids,
        kernel=inputs.get("gather_kernel_id", 1),
        group=4,
        destinations=tuple(sources),
        dtype=DataType.BFLOAT16,
    )
    args = TaskArgs()
    for i in range(body.tensor_count()):
        args.add_tensor(body.tensor(i), body.tag(i))
    if exchange:
        task = exchange.arguments[0]
        for i in range(task.tensor_count()):
            args.add_tensor(task.tensor(i), task.tag(i))
    args.add_scalar(int(exchange is not None))
    for word in (kernel, group_id, home, int(projection)):
        args.add_scalar(word)
    for i in range(0, 80, 8):
        args.add_scalar(int.from_bytes(bytes(cores[i : i + 8]), "little"))
    if exchange:
        for i in range(task.scalar_count()):
            args.add_scalar(task.scalar(i))
    return Deployment(batch, args, kernel, tuple(sources), result, tuple(work), home, exchange, source)


# ── Execution ─────────────────────────


@dataclass(frozen=True)
class Deployment:
    batch: object
    args: TaskArgs
    kernel: int
    inputs: tuple
    weight: Endpoint
    allocations: tuple
    owner: int
    transfers: object
    source: object

    def validate(self):
        if self.source:
            self.source["publication"].inputs(self.batch.worker, self.source)

    def before_write(self, target):
        """Retire HC publication before an owner overwrites any live normalization row."""
        if not self.source:
            return
        publication = self.source["publication"]
        publication.require(self.batch.worker)
        for shard in self.source["shards"]:
            for row in _live_rows(shard):
                if (
                    row.device_id == target.device_id
                    and row.core == target.core
                    and target.address.base < row.address.base + row.nbytes
                    and row.address.base < target.address.base + target.nbytes
                ):
                    publication.producer.pop("norm_publication")
                    return

    def launch(self, handle, config=None):
        _require_idle(self.batch.worker)
        self.validate()
        return self.batch.launch(handle, self.args, config)


# ── Private Implementation ────────────


def _allocate(batch, core, size, device):
    memory = batch.worker.device_memory()
    addresses = memory.alloc_local((core,), shape=(size,), dtype=DataType.UINT8)
    batch.callback(memory.free_local, addresses)
    return Endpoint(addresses[0], size, 0, core, device)


def _placement(inputs, placement, norm):
    members = tuple(inputs.get("weight_members", range(80)))
    home = inputs.get("weight_owner", 37)
    count = inputs.get("resident_cores", 120)
    if (
        len(set(members)) != 80
        or len(members) != 80
        or home not in members
        or not 80 <= count <= 120
        or any(type(i) is not int or not 0 <= i < count for i in members)
    ):
        raise ValueError("Invalid W rank or owner")
    if placement is None:
        placement = tuple(30 * (o // 30) + o % 30 for o in range(120))
    if (
        len(placement) != 120
        or len(set(placement)) != 120
        or any(type(k) is not int or not 0 <= k < 120 for k in placement)
    ):
        raise ValueError("Invalid W placement")
    cores = tuple(placement[30 * (r % 4) + r // 4] for r in members)
    if norm is not None:
        cores = tuple(v.core for v in norm)
        if len(set(cores)) != 80 or not set(cores) <= set(placement):
            raise ValueError("Expected local normalized-X on distinct ranks")
    return members, members.index(home), cores


def _live_rows(shard):
    stride = shard.get("row_stride_bytes", 128)
    ep = shard["endpoint"]
    if type(stride) is not int or stride < 128 or stride % 2 or ep.address.base % 2 or ep.nbytes < 7 * stride + 128:
        raise ValueError("Invalid BF16 norm shard")
    if stride == 128:
        yield ep.slice(0, 1024)
    else:
        for i in range(8):
            yield ep.slice(i * stride, 128)


def _norm_operand(batch, r, core, device, data, norm_operands, source, moves, projection):
    if norm_operands is not None:
        v = norm_operands[r]
        ep = Endpoint(v.address, 1024, 0, core, v.device)
        operand = v.tensor
    elif source:
        original = source["shards"][r]["endpoint"]
        if original.core == core:
            ep = original
            ep.protected_input(batch, shapes=(8, 64), dtype=DataType.BFLOAT16)
        else:
            ep = _allocate(batch, core, 1024, device)
            moves.append((original, ep))
        operand = ep.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16)
    else:
        values = np.asarray(data["x"] if projection else data, dtype="<u2" if projection else "<f4")
        if values.shape != (8, 64 if projection else 32):
            raise ValueError("Invalid rank input")
        ep = _allocate(batch, core, 1024, device)
        operand = ep.tensor(shapes=values.shape, dtype=DataType.BFLOAT16 if projection else DataType.FLOAT32)
        batch.input(operand, address=ep.address, child=0, core=core, data=values.tobytes())
    return ep, operand


def _require_norm(batch, device_ids, norm_operands, projection):
    if norm_operands is not None:
        if len(norm_operands) != 80 or not projection:
            raise ValueError("Expected eighty normalized inputs")
        for v in norm_operands:
            if (
                v.child
                or v.device != device_ids[0]
                or not v.contiguous
                or tuple(v.tensor.shapes) != (8, 64)
                or DataType(v.tensor.dtype) != DataType.BFLOAT16
            ):
                raise ValueError("Expected BF16 norm on the producing Device")
            batch.indirect_input(v)


def _require_idle(worker):
    if getattr(worker, "_dsv41_pending", None) is not None or getattr(worker, "_dsv41_lost_registration", ()):
        raise RuntimeError("Worker requires teardown before another Indexer invocation")
