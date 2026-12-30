# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pure DSv4.1 topology. Core IDs are reticle-major, then row-major."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import read_bf16

RETICLES = 4
ROWS = 5
COLUMNS = 6
CORES = RETICLES * ROWS * COLUMNS
REGION_CORES = 36
DEVICE_CORES = RETICLES * REGION_CORES
LOGICAL_OWNERS_PER_REGION = 30
CORES_PER_DEVICE = LOGICAL_OWNERS_PER_REGION
# Single-device deployment places each logical Reticle in one 36-Core synchronization region.
DEFAULT_CORE_IDS = tuple(
    REGION_CORES * (owner // LOGICAL_OWNERS_PER_REGION) + owner % LOGICAL_OWNERS_PER_REGION for owner in range(CORES)
)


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


def core_id(reticle, row, column):
    if not (0 <= reticle < RETICLES and 0 <= row < ROWS and 0 <= column < COLUMNS):
        raise ValueError("invalid reticle coordinate")
    return (reticle * ROWS + row) * COLUMNS + column


def coordinate(owner):
    if not 0 <= owner < CORES:
        raise ValueError("physical owner outside 120-core die")
    reticle, local = divmod(owner, ROWS * COLUMNS)
    row, column = divmod(local, COLUMNS)
    return reticle, row, column


# Each query owns three adjacent columns on one reticle. Stripe rank counts
# down a column before advancing to the next column.
LI_GROUPS = tuple(
    tuple(core_id(query // 2, row, (query % 2) * 3 + column) for column in range(3) for row in range(ROWS))
    for query in range(8)
)
# The first two columns of each query hold its two 32-head groups.
FA_GROUPS = tuple(group[5 * half : 5 * (half + 1)] for group in LI_GROUPS for half in range(2))


SOURCE_REVISION = "1e53e700343148eaa3e2558e289881e531afcf97"
PHYSICAL_CORE_WORDS = 15
ROUTED_UP = tuple(tuple(range(region_owner(r, 0), region_owner(r, 24))) for r in range(3))
SHARED_UP = tuple(range(region_owner(3, 0), CORES)) + tuple(
    region_owner(r, lane) for r in range(3) for lane in (24, 25)
)
EXPERT_UP = (*ROUTED_UP, SHARED_UP)
EXPERT_DOWN = tuple(tuple(range(region_owner(r, 0), region_owner(r, 20))) for r in range(RETICLES))


def logical_core_rows(placement, counts, *, first_core=0):
    """Validate ordered logical Core rows inside the one-device placement."""
    counts = (counts,) * 4 if isinstance(counts, int) else tuple(counts)
    if len(counts) != 4 or any(type(n) is not int or n < 0 or n > 30 for n in counts):
        raise ValueError("expected four ordered logical Core row counts")
    if placement is None:
        return tuple(tuple(range(first_core, first_core + count)) for count in counts)
    rows = tuple(tuple(row) for row in placement)
    if len(rows) != 4 or any(len(row) != count for row, count in zip(rows, counts, strict=True)):
        raise ValueError("placement row lengths differ from the expected logical layout")
    if any(type(core) is not int or not 0 <= core < 30 for row in rows for core in row):
        raise ValueError("placement contains an invalid logical Core")
    if any(len(set(row)) != len(row) for row in rows):
        raise ValueError("placement contains duplicate logical Cores within a row")
    return rows


def expert_owners(*, placement=None, remapped=False):
    """Map source ranks to balanced Core owners, keeping four expert roots apart.

    This Host binding has no source mathematical counterpart. Source rank order
    stays unchanged: 0..79 occupy twenty Cores per logical region and 80..119 ten more.
    The optional remap reverses all 120 physical Core owners, including roots.
    """
    selected = {0: 0, 30: 1, 60: 2, 90: 3}
    counts = [1, 1, 1, 0]
    for rank in range(80):
        if rank not in selected:
            region = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = region
            counts[region] += 1
    counts[3] += 1
    for rank in range(80, 120):
        if rank not in selected:
            region = min(range(4), key=lambda value: (counts[value], value))
            selected[rank] = region
            counts[region] += 1
    next_core = [1] * 4
    result = []
    for rank in range(120):
        region = selected[rank]
        core = 0 if rank in (0, 30, 60, 90) else next_core[region]
        if core:
            next_core[region] += 1
        if remapped:
            core = 29 - core
        result.append(physical_core_id(region_owner(region, core), placement))
    return tuple(result)


Inputs = dict


@dataclass
class Tensor:
    axes: tuple
    data: np.ndarray
    dtype: str

    @property
    def shape(self):
        return self.data.shape

    def read(self, index):
        return self.data[index]


def expert_inputs(inputs):
    """Expert operands of the fixture: the seed and the expert weights."""
    return dict(options=dict(seed=inputs.options.get("expert_seed", 41112)), expert_weights=inputs.expert_weights)


def read_mx_weights(root, n, k, *, groups=()):
    """Read one MX projection as [N, K] codes and [N, K/32] scales."""
    codes = np.fromfile(root / "w_nz.bin", "u1").reshape(*groups, n // 32, k, 32)
    scales = np.fromfile(root / "w_scale.bin", "u1").reshape(*groups, k // 64, n, 2)
    return (
        codes.swapaxes(-1, -2).reshape(*groups, n, k),
        scales.swapaxes(-2, -3).reshape(*groups, n, k // 32),
    )


def front_inputs(sample):
    """Read the operands of the attention and FFN front that L24 and L25 share.

    The selection of the compressed cache is specific to each layer and is
    added by the caller.
    """
    opts, incoming = sample.options, sample.incoming
    (hidden, pre, fn, gamma, scale, base, wqa, wqa_scale), qr_gamma = sample.front
    window = Path(opts.get("rotated_cache_by_layer", {}).get(str(opts["layer"]), opts["cache_capture"]))
    native = Path(opts["native_root"])
    ffn = native / "ffn-hc-950"
    wo = Path(opts["capture_root"])

    operands = dict(
        hidden_states=hidden,
        pre_mix=pre,
        hc_attn_fn=fn,
        attn_gamma=gamma,
        hc_attn_scale=scale,
        hc_attn_base=base,
        wqa=wqa,
        wqa_scale=wqa_scale,
        qr_gamma=qr_gamma,
        kv_gamma=read_bf16(Path(opts["kv_norm"]) / "gamma.bin", 512),
        hc_ffn_fn=np.fromfile(ffn / "fn.bin", "<f4").reshape(24, 4, 5120),
        hc_ffn_scale=np.fromfile(ffn / "scales.bin", "<f4"),
        hc_ffn_base=np.fromfile(ffn / "base.bin", "<f4"),
        ffn_gamma=read_bf16(native / "norm-a3-D105/gamma.bin", 5120),
        gate_weight=sample.gate[0],
        gate_bias=sample.gate[1],
        window=np.fromfile(window / "initial.bin", "u1").reshape(256, 544),
        window_slots=np.fromfile(window / "slots.bin", "<u4"),
        window_visible=sample.attention["visible"],
        sink=sample.attention["sink"],
        compressed_pool=incoming["pool"],
        compressed_pages=incoming["table"],
    )
    for name in ("cos", "sin"):
        angles = Path(opts["rotation"]) / f"{name}.bin"
        operands[f"rope_{name}"] = np.fromfile(angles, "<f4").reshape(8, 64)[:, ::2]
    for name, directory, n, k, groups in (
        ("wqb", Path(opts["projection"]), 32768, 1280, ()),
        ("wkv", Path(opts["kv_projection"]), 512, 5120, ()),
        ("wo_a", wo / "D99", 1024, 4096, (8,)),
        ("wo_b", wo / "D102", 5120, 8192, ()),
    ):
        operands[name], operands[f"{name}_scale"] = read_mx_weights(directory, n, k, groups=groups)
    return operands
