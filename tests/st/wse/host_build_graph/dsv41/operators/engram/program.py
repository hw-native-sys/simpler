# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the Engram entry and join a layer batch or launch a standalone Run."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.communication.tensor_transfer import Endpoint
from ..hc_qa.program import (
    allocate_frames,
    bind_column,
    device_id,
    encode_bf16,
    interleaved_owner,
    physical_core_id,
    physical_core_words,
    placement_override,
    preparation,
    resident_dependencies,
)

TOKENS = 8
STREAMS = 4
HIDDEN = 5120
OWNERS = 80
LOOKUP_OWNERS = 4
LOOKUP_TOKENS = TOKENS // LOOKUP_OWNERS
SHARD = HIDDEN // OWNERS
HASH_COLS = 24
ROW_WIDTH = 256
INPUT_WIDTH = HASH_COLS * ROW_WIDTH
OUTPUT_WIDTH = (STREAMS + 1) * HIDDEN
LOCAL_OUTPUT = (STREAMS + 1) * SHARD
MX_GROUP = 32
LOOKUP_ROW_BYTES = INPUT_WIDTH + INPUT_WIDTH // MX_GROUP


# ── Program Build ─────────────────────


def engram_children(*, build_dir):
    """Supply the 12-tensor K104 child for the active layer. The layer builds the only Entry."""
    compiler = KernelCompiler("wsesim")
    source = Path(__file__).parent / "kernels/incore/t104_engram.cpp"
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.INOUT] + [D.IN] * 8 + [D.SCALAR] * 3,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(104, core)]


def build(platform="wsesim", *, build_dir):
    return ChipCallable.build(
        platform=platform,
        signature=[D.IN] * 80 + [D.INOUT] * 80 + [D.IN] * 80 + [D.INOUT] * 80 + [D.IN] * 104 + [D.SCALAR] * 12,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler(platform).compile_orchestration(
            "host_build_graph",
            str(Path(__file__).parent / "kernels/orchestration/orchestration.cpp"),
            build_dir=build_dir,
        ),
        children=engram_children(build_dir=build_dir),
    )


# ── Resource Planning ─────────────────

_LAYER_CORES = tuple(30 * (r % 4) + r // 4 for r in range(80))


def engram_plan(inputs, *, resident=False):
    """Pack one L14 generation of model data on its 80 HC owners."""
    codes, scales, gate = _prepare_weights(inputs)
    rows = tuple(_layer_rows(inputs))
    weights, sizes = {}, {}
    # Each rank owns the same 64 columns across five projections. Only ranks 0..3 hold lookup rows.
    columns = np.arange(5)[:, None] * 5120 + np.arange(64)
    for rank, core in enumerate(_LAYER_CORES):
        start = 64 * rank
        indices = (columns + start).reshape(-1)
        parts = [codes[indices].T.tobytes(), scales[indices].tobytes(), gate[:, start : start + 64].tobytes()]
        if rank < 4:
            parts.extend(field.tobytes() for field in rows[rank][1:])
        weights[core] = b"".join(parts)
        sizes[core] = (122 if rank < 4 else 72) * 1024 if resident else (124416 if rank < 4 else 73216)
    return weights, sizes


# ── Request Preparation ───────────────


def active(inputs):
    """An all-masked request forwards x without a producer task."""
    return not image_mask(inputs).all()


def graph_fields(inputs, *, resident=False):
    columns = zip(*(row[0] for row in _layer_rows(inputs)), strict=True)
    fields = {"Engram.image_mask": dict.fromkeys(_LAYER_CORES, image_mask(inputs).astype("u1").tobytes())}
    for name, column in zip(
        ("windows", "multipliers", "buckets", "offsets", "count", "table_ids"), columns, strict=True
    ):
        if resident and name in ("count", "offsets"):
            continue
        fields["Engram." + name] = {core: data.tobytes() for core, data in zip(_LAYER_CORES[:4], column, strict=True)}
    return fields


def bind_engram_fields(batch, inputs):
    """Bind the active layer's request in field-major order."""
    mask = image_mask(inputs).astype("u1")
    # The layer lends its batch through terminal readback. The mask precedes six four-rank columns.
    fields = tuple(row[0] for row in _layer_rows(inputs))
    args = TaskArgs()
    for column in ((mask,) * 80, *zip(*fields, strict=True)):
        cores = _LAYER_CORES[: len(column)]
        size = column[0].nbytes
        addresses, _ = allocate_frames(batch, cores, size)
        for core, address, data in zip(cores, addresses, column, strict=True):
            tensor = address.tensor((size,), DataType.UINT8)
            view = batch.view(tensor, child=0, core=core, address=address)
            batch.input(view, data=data.tobytes())
            args.add_tensor(tensor, TensorArgType.INPUT)
    return {"args": args}


def deploy(worker, inputs, *, owners=None, placement=None, lookup_outputs=False, group_id=0, device_ids=None):  # noqa: PLR0912
    device_id(worker, device_ids)
    mapping = placement_override(placement)
    owners = tuple(range(120)) if owners is None else tuple(owners)
    if sorted(owners) != list(range(120)):
        raise ValueError("expected a permutation of logical owners")
    cores = tuple(physical_core_id(interleaved_owner(r), mapping) for r in owners[:80])
    enabled = active(inputs)
    if enabled:
        weights, sizes = engram_plan(inputs)
        fields = graph_fields(inputs)
    source = inputs["x"]
    args = TaskArgs()
    with preparation(worker) as batch:
        if isinstance(source, dict):
            x = source["endpoints"]
            if not source.get("host_initialized"):
                deps = resident_dependencies({"x": source})
                if deps:
                    args.add_dep(*deps)
            for ep, c in zip(x, cores, strict=True):
                if ep.core != c or ep.nbytes != 4096:
                    raise ValueError("Engram requires a local residual")
                t = ep.tensor(shapes=(8, 4, 64), dtype=DataType.BFLOAT16)
                batch.input(t, child=0, core=c)
                args.add_tensor(t, TensorArgType.INPUT)
        else:
            values = np.frombuffer(encode_bf16(source), "<u2").reshape(8, 4, 5120)
            x = bind_column(
                batch,
                args,
                cores,
                4096,
                TensorArgType.INPUT,
                lambda r: values[:, :, 64 * r : 64 * (r + 1)].tobytes(),
                (8, 4, 64),
                DataType.BFLOAT16,
            )
        if not enabled:
            return Deployment(batch, None, {"y": x})
        y = bind_column(batch, args, cores, 4096, TensorArgType.INOUT)
        work = []
        for model in (True, False):
            lengths = [
                len(weights[c]) if model else sizes[c] + ((56576 if r == 0 else 5120) if lookup_outputs else 0)
                for r, c in enumerate(_LAYER_CORES)
            ]
            addresses, _ = allocate_frames(batch, cores, lengths)
            for r, (core, address, n) in enumerate(zip(cores, addresses, lengths, strict=True)):
                tensor = address.tensor((n,), DataType.UINT8)
                if model:
                    batch.input(tensor, child=0, core=core, address=address, data=weights[_LAYER_CORES[r]])
                    args.add_tensor(tensor, TensorArgType.INPUT)
                else:
                    batch.workspace(tensor, child=0, core=core, address=address, data=0)
                    args.add_tensor(tensor, TensorArgType.INOUT)
                    work.append(address)
        for entries in fields.values():
            data = tuple(entries.values())
            bind_column(
                batch, args, cores[: len(data)], len(data[0]), TensorArgType.INPUT, lambda r, payload=data: payload[r]
            )
        for scalar in (group_id, int(lookup_outputs), *physical_core_words(cores)):
            args.add_scalar(scalar)
        outputs = {"y": y}
        if lookup_outputs:

            def view(r, start, n):
                return Endpoint(work[r] + start, n, 0, cores[r], device_id(worker))

            outputs["kv"] = tuple(view(r, 119744 if r < 4 else 68544, 5120) for r in range(80))
            for name, start, n in (("rows", 124864, 768), ("codes", 125632, 49152), ("scales", 174784, 1536)):
                outputs[name] = (view(0, start, n),)
        return Deployment(batch, args, outputs)


# ── Execution ─────────────────────────


@dataclass
class Deployment:
    batch: object
    args: object
    outputs: dict

    @property
    def all_masked(self):
        return self.args is None

    def launch(self, entry, *, config=None):
        if self.all_masked:
            return None
        return self.batch.launch(entry, self.args, config)

    def resident_output(self, completion):
        out = dict(endpoints=self.outputs["y"], completion=completion)
        if self.all_masked:
            out["host_initialized"] = True
        return out


# ── Private Implementation ────────────


def _layer_rows(inputs):
    windows, multipliers, buckets, offsets, ids, slots = prepare_lookup(inputs)
    codes = np.asarray(inputs["table_codes"])
    scales = np.asarray(inputs["table_scales"])
    if codes.dtype != np.uint8 or codes.shape != (ids.size, 256):
        raise ValueError("Expected Engram UINT8 table codes [rows,256]")
    if scales.dtype != np.uint8 or scales.shape != (ids.size, 8):
        raise ValueError("Expected Engram UINT8 table scales [rows,8]")
    for rank in range(4):
        tokens = slice(2 * rank, 2 * rank + 2)
        # IDs and both model arrays share this sorted slot order for the entire request.
        selected = np.unique(slots[tokens])
        if selected.size != 48:
            raise ValueError("L14 requires 48 distinct resident rows per lookup rank")
        yield (
            (windows[tokens], multipliers, buckets, offsets, np.array([selected.size], dtype="<u4"), ids[selected]),
            codes[selected],
            scales[selected],
        )


def prepare_lookup(inputs):
    windows = np.asarray(inputs["windows"])
    multipliers = np.asarray(inputs["multipliers"])
    buckets = np.asarray(inputs["buckets"])
    table_ids = np.asarray(inputs["table_ids"])
    if windows.shape != (TOKENS, 4) or windows.dtype != np.int32 or np.any(windows < 0):
        raise ValueError("Engram windows must be nonnegative INT32 [8,4]")
    if multipliers.shape != (4,) or multipliers.dtype != np.int64 or np.any(multipliers <= 0):
        raise ValueError("Engram multipliers must be positive INT64 [4]")
    if any(
        int(token) * int(multiplier) > np.iinfo(np.int64).max
        for token, multiplier in zip(windows.max(axis=0), multipliers, strict=True)
    ):
        raise ValueError("Engram hash product exceeds INT64")
    if buckets.shape != (3, 8) or buckets.dtype != np.int32 or np.any(buckets <= 0):
        raise ValueError("Engram buckets must be positive INT32 [3,8]")
    sizes = buckets.reshape(-1)
    total = sizes.sum(dtype=np.int64)
    if total > np.iinfo(np.int32).max + 1:
        raise ValueError("Engram bucket offsets exceed INT32")
    offsets = (np.cumsum(sizes, dtype=np.int64) - sizes).astype("<i4")
    if (
        table_ids.ndim != 1
        or table_ids.dtype != np.int32
        or table_ids.size == 0
        or table_ids[0] < 0
        or table_ids[-1] >= total
        or np.any(table_ids[:-1] >= table_ids[1:])
    ):
        raise ValueError("Engram resident row IDs must be sorted, distinct INT32 IDs within the table")

    # The standalone input supplies the resident subset. Check coverage before
    # launch, while the device computes its own row IDs and performs the lookup.
    mixed = np.bitwise_xor.accumulate(windows.astype(np.int64) * multipliers, axis=1)[:, 1:]
    rows = (mixed[..., None] % buckets).reshape(TOKENS, HASH_COLS) + offsets
    slots = np.searchsorted(table_ids, rows)
    if np.any(slots == table_ids.size) or np.any(table_ids[slots] != rows):
        raise ValueError("Engram resident table is missing a requested row")
    return windows, multipliers, buckets, offsets, table_ids, slots


def _prepare_weights(inputs):
    codes = np.asarray(inputs["wkv_codes"])
    scales = np.asarray(inputs["wkv_scales"])
    weight = np.asarray(inputs["gate_weight"], dtype=np.float32)
    if codes.shape != (OUTPUT_WIDTH, INPUT_WIDTH) or codes.dtype != np.uint8:
        raise ValueError("Expected WKV codes uint8 [25600,6144]")
    if scales.shape != (OUTPUT_WIDTH, INPUT_WIDTH // MX_GROUP) or scales.dtype != np.uint8:
        raise ValueError("Expected WKV scales uint8 [25600,192]")
    if weight.shape != (STREAMS, HIDDEN):
        raise ValueError("Expected fused gate weight [4,5120]")
    return codes, scales, weight


def image_mask(inputs):
    mask = np.asarray(inputs["image_mask"])
    if mask.shape != (TOKENS,) or mask.dtype != np.bool_:
        raise ValueError("Expected boolean image mask [8]")
    return mask
