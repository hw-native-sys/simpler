# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One EP128 Draft rank with a local routed expert, shared expert and unweighted EP returns."""

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType, TaskArgs, TensorArgType

from ...common import fixed_global_regions as storage
from ...common.host_binding import (
    core_words,
    decode_bf16,
    encode_bf16,
    physical_core_words,
    preparation,
    read_bytes,
    rollback_batch,
    validate_root_budget,
)
from ...common.tensor_transfer import Endpoint
from ...common.topology import cores_for, device_id
from ...operators.ffn import program as ffn
from ...operators.gate import program as gate
from ..retirement import Calls

ROWS, QUERIES, SHARDS, HIDDEN = 8, 7, 80, 5120
FIELDS = (
    "post_z",
    "xffn",
    "ffn_coeff",
    "gate_w",
    "bias",
    "external",
    "up_w",
    "down_w",
    "remote",
    "remote_ids",
    "selected",
    "dispatch",
    "packed",
    "hidden",
    "down",
    "x",
    "pre_mix",
    "gate_workspace",
    "ffn_workspace",
)


def children(*, build_dir):
    return gate.draft_children(build_dir=build_dir) + ffn.draft_children(build_dir=build_dir)


def build(*, build_dir):
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.OUT] * (4 * SHARDS)
        + [D.INOUT] * (2 * SHARDS)
        + [D.IN] * (6 * SHARDS)
        + [D.SCALAR] * (core_words(SHARDS) + 2),
        children=children(build_dir=build_dir),
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=ffn.draft_orchestration(build_dir=build_dir),
    )


def _bind_shards(batch, binding, root):
    worker = batch.worker
    device = device_id(worker)
    memory = worker.device_memory()
    cores = binding["cores"]

    # Adjacent public operands share one standalone Root argument. Each block receives
    # its exact slice, also used directly when this segment is part of a larger graph.
    def bind(names, sizes, role, payload=None):
        parts = []
        for first, last in ((0, 24), (24, 60), (60, SHARDS)):
            lengths = sizes(first) if callable(sizes) else sizes
            total = sum(lengths)
            addresses = memory.alloc_local(cores[first:last], shape=(total,), dtype=DataType.UINT8)
            batch.callback(memory.free_local, addresses)
            storage.allocated(worker, addresses)
            for rank, address in enumerate(addresses, first):
                ep = Endpoint(address, total, 0, cores[rank], device)
                data = payload(rank) if callable(payload) else payload
                role(ep.tensor(), address=address, child=0, core=ep.core, data=data)
                parts.append(ep)
                offset = 0
                for name, length in zip(names, lengths, strict=True):
                    binding.setdefault(name, []).append(ep.slice(offset, length))
                    offset += length
        root.append(tuple(parts))
        for name in names:
            binding[name] = tuple(binding[name])

    return bind


def prepare_inputs(batch, inputs, *, placement=None):
    """Bind immutable weight and EP inputs before allocating any output workspace."""
    local = inputs["local_expert"]
    q, s = inputs["external"]
    ids = inputs["remote_ids"]
    if (
        type(local) is not int
        or not 0 <= local < 128
        or len(q) > ROWS - QUERIES
        or q.shape != (len(q), HIDDEN)
        or s.shape != (len(q), 160)
        or q.dtype != np.uint8
        or s.dtype != np.uint8
    ):
        raise ValueError("Draft EP rank or MX32 request exceeds dispatch capacity")
    if (
        inputs["gate_weight"].shape != (128, HIDDEN)
        or inputs["bias"].shape != (128,)
        or inputs["remote"].shape != (ROWS, 3, HIDDEN)
        or ids.shape != (ROWS, 3)
    ):
        raise ValueError("Draft MoE layer shape")
    if (
        ids.dtype != np.int32
        or np.any(ids < -1)
        or np.any(ids >= 128)
        or np.any(ids == local)
        or np.any(ids[QUERIES:] != -1)
    ):
        raise ValueError("Draft remote expert IDs")
    for row in ids[:QUERIES]:
        if len(np.unique(row[row >= 0])) != np.count_nonzero(row >= 0):
            raise ValueError("duplicate remote expert for a Draft token")
    cores = cores_for(SHARDS, placement)
    binding = dict(cores=cores, local=local, requests=len(q), _ids=ids)
    root = []
    bind = _bind_shards(batch, binding, root)
    bias = inputs["bias"].astype("<f4", copy=False).tobytes()
    external = q.tobytes() + s.tobytes() if len(q) else bytes(5280)
    bind(
        ("gate_w", "bias", "external"),
        (64 * 128 * 2, 512, 5280),
        batch.input,
        lambda r: encode_bf16(inputs["gate_weight"][:, r * 64 : (r + 1) * 64].T) + bias + external,
    )
    weights = ffn.draft_weight_shards(inputs)
    bind(("up_w", "down_w"), lambda r: tuple(map(len, weights[r])), batch.input, lambda r: b"".join(weights[r]))
    bind(
        ("remote", "remote_ids"),
        (3 * 1024, 96),
        batch.input,
        lambda r: encode_bf16(inputs["remote"][:, :, r * 64 : (r + 1) * 64]) + ids.tobytes(),
    )
    binding["inputs"] = tuple(root)
    return binding


def prepare(batch, post_z, xffn, ffn_coeff, binding):
    """Join public HC outputs to this layer's Gate and FFN workspaces."""
    cores = binding["cores"]
    device = device_id(batch.worker)
    root = []
    bind = _bind_shards(batch, binding, root)
    bind(("selected", "dispatch"), (8 * 24, 40), batch.output)
    bind(("packed",), lambda r: (8 * 5280 if r < 60 else 64,), batch.output)
    bind(("hidden", "down"), (2 * 8 * (2304 + 72), 2 * 1024), batch.output)
    bind(("x", "pre_mix"), (4096, 128), batch.output)
    bind(("gate_workspace",), (128 * 1024,), batch.workspace, 0)
    bind(("ffn_workspace",), (64 * 1024,), batch.workspace, 0)
    for name, value, shape, size in (
        ("post_z", post_z, (8, 4, HIDDEN), 4096),
        ("xffn", xffn, (8, HIDDEN), 1024),
        ("ffn_coeff", ffn_coeff, (8, 24), 768),
    ):
        if isinstance(value, tuple):
            if len(value) != SHARDS or any(
                ep.nbytes != size or ep.child or ep.core != core or ep.device_id != device
                for ep, core in zip(value, cores, strict=True)
            ):
                raise ValueError(f"Draft MoE invalid resident {name} shard")
            binding[name] = value
            root.append(value)
        elif value.shape != shape:
            raise ValueError(f"Draft MoE invalid {name} shape")
        elif name == "ffn_coeff":
            bind((name,), (size,), batch.input, value.astype("<f4", copy=False).tobytes())
        else:
            bind((name,), (size,), batch.input, lambda r, v=value: encode_bf16(v[..., 64 * r : 64 * (r + 1)]))
    binding["root"] = (*root, *binding["inputs"])
    return binding


def collect(worker, binding, *, observe=False, boundary=True):
    def read(field, rank=0):
        ep = binding[field][rank]
        return read_bytes(worker, ep.address, ep.nbytes)

    selected = read("selected")
    choices = np.frombuffer(selected, "<i4").reshape(8, 6)[:, :3]
    weights = np.frombuffer(selected, "<f4").reshape(8, 6)[:, 3:]
    for chosen, returned in zip(choices[:QUERIES], binding["_ids"][:QUERIES], strict=True):
        if sorted(chosen[chosen != binding["local"]]) != sorted(returned[returned >= 0]):
            raise ValueError("Draft Gate selection differs from unweighted EP returns")
    result = dict(choices=choices, weights=weights)
    if boundary:
        result["x"] = np.concatenate([decode_bf16(read("x", r)).reshape(8, 4, 64) for r in range(SHARDS)], axis=-1)
        result["pre_mix"] = np.frombuffer(read("pre_mix"), "<f4").reshape(8, 4)
    if observe:
        dispatch = read("dispatch")
        count = int.from_bytes(dispatch[:8], "little")
        result["rows"] = np.frombuffer(dispatch, "<i4", 8, 8)
        hidden = read("hidden")
        down = np.concatenate([decode_bf16(read("down", r)).reshape(2, 8, 64) for r in range(SHARDS)], axis=-1)
        for i, (name, rank, rows) in enumerate((("local", 0, count), ("shared", 24, QUERIES))):
            packed = read("packed", rank)
            result[name + "_input"] = (
                np.frombuffer(packed, "u1", ROWS * HIDDEN).reshape(ROWS, HIDDEN)[:rows],
                np.frombuffer(packed, "u1", 8 * 160, ROWS * HIDDEN).reshape(8, 160)[:rows],
            )
            offset = i * 8 * (2304 + 72)
            result[name + "_hidden"] = (
                np.frombuffer(hidden, "u1", 8 * 2304, offset).reshape(8, 2304)[:rows],
                np.frombuffer(hidden, "u1", 8 * 72, offset + 8 * 2304).reshape(8, 72)[:rows],
            )
            result[name] = down[i, :rows]
    return result


def arguments(binding):
    args = TaskArgs()
    directions = (TensorArgType.OUTPUT_EXISTING,) * 4 + (TensorArgType.INOUT,) * 2 + (TensorArgType.INPUT,) * 6
    for group, tag in zip(binding["root"], directions, strict=True):
        for ep in group:
            args.add_tensor(ep.tensor(), tag)
    for word in physical_core_words(binding["cores"]):
        args.add_scalar(word)
    args.add_scalar(binding["local"])
    args.add_scalar(binding["requests"])
    validate_root_budget(args, physical_windows=binding["cores"], check_direction_order=True)
    return args


def run(worker, program, post_z, xffn, ffn_coeff, *, inputs, observe=False, config=None, placement=None):
    calls = Calls(worker)
    with preparation(worker) as batch:
        binding = prepare(batch, post_z, xffn, ffn_coeff, prepare_inputs(batch, inputs, placement=placement))
        args = arguments(binding)
        handle = worker.register(program)
        calls.batch_registration(batch, handle)
    try:
        calls.complete(batch.launch(handle, args, config), retry_timeout=True, batch=batch)
        result = collect(worker, binding, observe=observe)
    except BaseException:
        rollback_batch(batch)
        raise
    batch.close()
    if calls.cleanup_error is not None:
        raise calls.cleanup_error
    return result
