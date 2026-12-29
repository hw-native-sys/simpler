# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose independent Indexer projections and supply local scan inputs."""

import hashlib
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType
from simpler.wse import SramBinding

from ..operators.q.kernels.orchestration import deploy as query
from ..operators.weights.kernels.orchestration import deploy as weights
from . import fixed_global_regions as storage
from . import indexer_runtime
from .deployment import allocate_frames
from .topology import CORES, LI_GROUPS, device_id, physical_core_id, placement_override, region_owner

QW_IDS = dict(q=130, weights=131)
KERNEL_IDS = dict(QW_IDS, k=132)
HADAMARD_SCALE = np.float32(1 / np.sqrt(128))


def bf16(values):
    values = np.asarray(values)
    if values.dtype == np.uint16:
        return np.ascontiguousarray(values, dtype="<u2")
    bits = np.asarray(values, dtype="<f4").view("<u4")
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def hadamard(options):
    if "li_hadamard_transpose" in options:
        ht = np.asarray(options["li_hadamard_transpose"])
        if ht.shape != (128, 128) or ht.dtype != np.uint16:
            raise ValueError("li_hadamard_transpose requires BF16 uint16 [128,128]")
        return bf16(ht)
    h = np.ones((1, 1), np.float32)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return bf16(h.T)


def index_quant_mode(options):
    """2: direct post-RoPE MXFP4. 0: explicit normalized-Hadamard experiment."""
    return 0 if "li_hadamard_transpose" in options or options.get("index_transform") == "hadamard" else 2


def index_transform_operand(options):
    return hadamard(options) if index_quant_mode(options) == 0 else np.zeros((128, 128), "<u2")


def index_cache_basis(options):
    """Version the on-device representation, independently of page placement."""
    if index_quant_mode(options) == 2:
        return "rope-mxfp4-fused-k-v1" if options.get("index_ratio") == 2 else "rope-mxfp4-rne-v1"
    return "normalized-hadamard-fp4-v1:" + hashlib.sha256(hadamard(options).tobytes()).hexdigest()


def require_index_cache_basis(basis, options):
    expected = index_cache_basis(options)
    if basis != expected:
        raise ValueError(f"index K history must be rebuilt for {expected} (received {basis!r})")


def projection_fields(inputs):
    """Encode the immutable Q weights, packed angles and quantization profile."""
    cos_sin = np.asarray(inputs["cs"], dtype="<f4").reshape(8, 32, 2)
    sine = np.zeros((64, 64), "<f4")
    cosine = np.zeros_like(sine)
    sine[:8] = np.repeat(cos_sin[:, :, 1], 2, axis=1)
    cosine[:8] = np.repeat(cos_sin[:, :, 0], 2, axis=1)
    options = inputs.get("options", {})
    mode = index_quant_mode(options)
    sine[8, 0] = HADAMARD_SCALE if mode == 0 else 1
    weights, scales = zip(*inputs["qweights"], strict=True)
    if len(weights) != 32 or any(
        np.asarray(v).shape != shape or np.asarray(v).dtype != np.uint8
        for group, shape in ((weights, (128, 1280)), (scales, (128, 40)))
        for v in group
    ):
        raise ValueError("Indexer Q needs 32 heads of K1280 B-major code and scale panels")
    return dict(
        quant_mode=mode,
        weight_payload=np.concatenate(weights),
        weight_scales=np.concatenate(scales),
        sine=sine,
        cosine=cosine,
        hadamard_transpose=index_transform_operand(options),
    )


def weight_shards(ww):
    w = bf16(ww)
    if w.shape != (32, 5120):
        raise ValueError("Indexer weights require [32,5120]")
    return [dict(w=w[:, k : k + 64].T) for k in range(0, 5120, 64)]


def _owners(groups):
    tokens = {owner: (token, stripe) for token, group in enumerate(groups) for stripe, owner in enumerate(group)}
    if (
        len(groups) != 8
        or any(not group for group in groups)
        or set(tokens) != set(range(CORES))
        or sum(map(len, groups)) != CORES
    ):
        raise ValueError("scan groups must partition 120 owners into eight nonempty token groups")
    return tuple(tokens[owner] for owner in range(CORES))


def local_scan_q(records, groups=LI_GROUPS):
    """Expose the one live token row on every logical owner without moving payloads."""
    return tuple(records[key] for key in _owners(groups))


def local_scan_weights(weights, groups=LI_GROUPS):
    return tuple(weights[key] for key in _owners(groups))


@dataclass
class Prepared:
    batch: object
    front: object
    scan_plan: object
    arguments: dict
    projection: object
    delivery: object
    scan_inputs: dict
    scan_operands: dict
    allocations: tuple
    cleanup: ExitStack
    image: storage.Image
    signature: tuple = field(init=False, repr=False)

    def _signature(self):
        qr = self.projection
        front = self.front
        return (
            self.batch,
            tuple(qr.inputs),
            tuple(
                (
                    name,
                    storage.arguments(tasks)
                    if hasattr(tasks, "tensor_count")
                    else tuple(map(storage.arguments, tasks)),
                )
                for name, tasks in self.arguments.items()
            ),
            self.projection,
            self.image,
            self.delivery,
            self.allocations,
            tuple((key, tuple(value.items())) for key, value in self.scan_operands.items()),
            tuple((key, tuple(self.scan_inputs[key].items())) for key in self.scan_operands),
            self.scan_inputs["query_rows"],
            tuple(qr.tables.items()),
            tuple(
                (
                    site,
                    f.arena,
                    f.rank,
                    f.query,
                    tuple(f.offsets.items()),
                    tuple(f.sizes.items()),
                    tuple(f.outputs.items()),
                )
                for site, f in qr.frames.items()
            ),
        ) + self._sources(front)

    def _sources(self, front):
        if front is None:
            return ()
        return (
            front["batch"],
            front["worker"],
            tuple(front["device_ids"]),
            tuple((tuple(t), tuple(n)) for t, n in zip(self.scan_plan.sites, self.scan_plan.rows, strict=True)),
            tuple(tuple(tensors) for tensors in front["delivery"]["qr"]),
            tuple(
                (c, k, front["outputs"]["norm"]["windows"][c][k])
                for c, row in enumerate(front["hc"]["cores"])
                for k in row
            ),
            tuple(
                (name, 0, k, front["outputs"][name]["operands"][0][k])
                for name in ("qr_input", "qr_scales")
                if front["qkv"]["activations"]["qr_input"]
                for k in front["qkv"]["query_cores"]
            ),
            tuple((c, k, front["hc"]["allocations"][c][k]) for c, row in enumerate(front["hc"]["cores"]) for k in row),
        )

    def __post_init__(self):
        self.signature = self._signature()

    def validate(self, *, frame_owner=None):
        if self.signature != self._signature():
            raise ValueError("Indexer Q/W operands, allocation or active Scan roles changed")
        self.image.require(self.batch.worker, 0)
        self.delivery.validate(frame_owner=frame_owner)


def prepare_rows(batch, inputs, *, device_ids, active, qr, norm, front, scan_plan, group_ids, initial=()):
    if tuple(group_ids) != (3, 4):
        raise ValueError("Indexer requires the HC and full-die Group leases")
    devices = tuple(device_ids)
    encoded = projection_fields(inputs)
    shards = weight_shards(inputs["ww"])
    if norm is None:
        owner = weights.OWNER
        x = bf16(inputs["x"])
        if x.shape != (8, 5120):
            raise ValueError("Indexer X requires BF16[8,5120]")
        for rank, shard in enumerate(shards):
            shard["x"] = x[:, 64 * rank : 64 * (rank + 1)]
    else:
        owner = next((r for r, e in enumerate(norm) if (e.child, e.core) in active.values()), 0)
    w = weights.prepare(
        batch.worker,
        dict(mode="projection_pipeline", fixtures=shards, weight_owner=owner, kernel_id=QW_IDS["weights"]),
        device_ids=devices,
        batch=batch,
        norm_operands=norm,
        group_id=group_ids[0],
    )
    q = query.prepare_rows(
        batch,
        dict(encoded, kernel_id=QW_IDS["q"]),
        fused_q=inputs.get("fused_q", False),
        device_ids=devices,
        qr=qr,
        qr_cores=front["qkv"]["query_cores"] if front is not None else (),
        active=active,
        weights=w,
        post_group=group_ids[1] if front is None else None,
    )
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    for child in (w, q):
        cleanup.callback(child.cleanup.pop_all().close)
    arguments = dict(idx_weights=w.arguments, idx_qblock=q.arguments[0], idx_postblock=q.arguments[1])
    allocations = (*initial, *(ep.tensor() for child in (w, q) for ep in child.allocations))
    initial_regions = (storage.Region("QR input", (base,), size) for base, size in map(storage.native_span, initial))
    image = indexer_runtime.read_image(batch, initial_regions, operands=q.readonly)
    return Prepared(
        batch,
        front,
        scan_plan,
        arguments,
        q,
        w,
        dict(q.endpoints, query_rows=1),
        q.operands,
        allocations,
        cleanup,
        image,
    )


def prepare_host(
    batch, query, *, device_ids, scope_owners=range(120), q_placement=None, group_ids=(3, 4), fused_q=False
):
    """The public 120-row output includes every stripe, including empty Scan stripes."""
    devices = tuple(device_ids)
    owners = tuple(scope_owners)
    if len(owners) != CORES or any(type(o) is not int for o in owners) or set(owners) != set(range(CORES)):
        raise ValueError("Indexer requires a permutation of 120 physical owners")
    mapping = placement_override(q_placement)
    rows = tuple(tuple(physical_core_id(region_owner(c, k), mapping) for k in range(30)) for c in range(4))

    def site(rank):
        c, i = divmod(owners[rank], 30)
        return (0), rows[c][i]

    active = {(t, s): site(rank) for t, group in enumerate(LI_GROUPS) for s, rank in enumerate(group)}
    code, scale = (np.asarray(query[name]) for name in ("qr", "qs"))
    if code.shape != (8, 1280) or scale.shape != (8, 40) or code.dtype != np.uint8 or scale.dtype != np.uint8:
        raise ValueError("Indexer requires prequantized QR codes[8,1280] and scales[8,40]")
    selected = tuple(row[:16] for row in rows)
    flat, _ = allocate_frames(batch, tuple(k for row in selected for k in row), 10560)
    allocations = tuple(flat[i : i + 16] for i in range(0, 64, 16))
    qr = []
    initial = []
    for rank in range(64):
        c, i = rank % 4, rank // 4
        base, core = allocations[c][i], selected[c][i]
        initial.append(base.tensor((10560,), DataType.UINT8))
        pair = []
        for address, data in ((base, code), (base + 10240, scale)):
            tensor = address.tensor(data.shape, DataType.UINT8)
            view = batch.view(tensor, child=(0), core=core, address=address)
            batch.input(view, data=data.tobytes())
            pair.append(view)
        qr.append(tuple(pair))
    return prepare_rows(
        batch,
        dict(query, fused_q=fused_q),
        device_ids=devices,
        active=active,
        qr=tuple(qr),
        norm=None,
        front=None,
        scan_plan=None,
        group_ids=group_ids,
        initial=tuple(initial),
    )


def prepare(worker, inputs, *, device_ids=None, q_placement=None, scope_owners=range(120)):
    device_ids = (device_id(worker, device_ids),)
    with SramBinding(worker) as batch:
        prepared = prepare_host(
            batch, inputs, device_ids=device_ids, scope_owners=scope_owners, q_placement=q_placement
        )
        stages = prepared.arguments
        options = {}
        stages = {
            "idx_weights": stages["idx_weights"],
            "idx_qblock": prepared.arguments["idx_qblock"],
            "idx_postblock": prepared.arguments["idx_postblock"],
        }
        mapping = placement_override(q_placement)
        # Weights can still run on their default Cores when Q and the Scan
        # receivers use a different physical placement.
        cores = tuple(dict.fromkeys(physical_core_id(o, layout) for layout in (None, mapping) for o in range(CORES)))
        options = dict(core_ids=cores, children=(0,))
        prepared.root = indexer_runtime.Root(
            batch, device_ids, stages, QW_IDS, images=(prepared.image, prepared.delivery.image), **options
        )
    return prepared
