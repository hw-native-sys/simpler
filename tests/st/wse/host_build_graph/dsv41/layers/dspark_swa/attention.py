# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Layer-private history and the resident MLA, attention, WO and HC FFN stages."""

from pathlib import Path

import numpy as np
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, DataType

from simpler_setup.kernel_compiler import KernelCompiler

from ...common.host_binding import decode_bf16, read_bytes
from ...common.topology import DEFAULT_CORE_IDS, interleaved_owner, placement_override
from ...operators.hc_ffn import program as hc_ffn
from ...operators.mla_prolog import program as mla
from ...operators.sparse_attn import program as sparse
from ...operators.wo_input import program as wo_input
from ...operators.wo_projection import program as wo
from .program import valid_length


def children(*, build_dir, platform="wsesim"):
    root = Path(build_dir)
    return [
        *mla.children(platform, build_dir=root / "front", flash_norm=True),
        *mla.history_children(platform, root / "front"),
        *sparse.children(platform, build_dir=root / "swa"),
        (26, wo_input.build_core(platform, build_dir=root / "packets")),
        (101, wo.build_core(platform, build_dir=root / "wo")),
        (234, hc_ffn.build_core(platform, build_dir=root / "ffn", flash_norm=True)),
    ]


def _legacy_tail(batch, front, params, visible, placement):
    worker = batch.worker
    outputs = front["outputs"]
    attention = sparse.prepare(
        worker,
        dict(query=outputs["query"], window=outputs["window"], visible=visible, sink=params["sink"]),
        batch=batch,
        group_id=2,
        publish=True,
        placement=placement,
    )
    packed = wo_input.prepare(
        worker,
        dict(attention=attention.output_endpoints, rotation=outputs["rotation"]),
        batch=batch,
        placement=placement,
    )
    projected = wo.prepare(worker, params["wo"], pending=packed, batch=batch, placement=placement)
    frames = dict(front["hc_frames"], windows=front["hc"]["allocations"])
    mixed = hc_ffn.prepare(
        worker,
        dict(params["ffn"], front_frames=frames, projection=projected),
        batch=batch,
        placement=placement,
        front_offsets=(front["front_offsets"]["residual"], front["front_offsets"]["coefficients"]),
    )
    memory = worker.device_memory()
    for stage in (packed, mixed):
        cores = tuple(core for _, core in stage["workspace_cores"])
        buffers = memory.alloc_local(cores, shape=(64 * 1024,), dtype=DataType.UINT8)
        batch.callback(memory.free_local, buffers)
        stage["workspace"] = {
            (0, core): batch.workspace(
                buf.tensor((buf.nbytes,), DataType.UINT8), child=0, core=core, address=buf, data=0
            )
            for core, buf in zip(cores, buffers, strict=True)
        }
    abi = front["bindings"]
    abi.add("swa", attention["tasks"])
    abi.add("packets", wo_input.arguments(packed, group_id=0))
    abi.add("wo", wo.arguments(projected, group_id=5))
    abi.add("ffn", hc_ffn.arguments(mixed, group_id=6))
    abi.seal(batch)
    return attention, mixed


def prepare_tables(batch, cores, *, layers):
    """Group writable delivery buffers before read-only slot indices across Draft layers."""
    tables = [mla.deployment.delivery_storage(batch, cores) for _ in range(layers)]
    memory = batch.worker.device_memory()
    for table in tables:
        owners = tuple(table["query"])
        slots = memory.alloc_local(owners, shape=(16,), dtype=DataType.UINT32)
        batch.callback(memory.free_local, slots)
        table["slots"] = dict(zip(owners, slots, strict=True))
    return tables


def prepare(batch, x, pre_mix, c, n, params, *, rows, placement=None, tables=None):
    """Bind the current layer's cache once. Both branches reference the same 80 windows."""
    n = valid_length(n)
    cores = placement_override(placement) or DEFAULT_CORE_IDS
    for field, size in ((x, 4096), (pre_mix, 128), (c, 1024)):
        if len(field) != 80 or any(
            ep.nbytes != size or ep.core != cores[interleaved_owner(i)] for i, ep in enumerate(field)
        ):
            raise ValueError("invalid Draft activation layout")
    slots = np.asarray(params["slots"])
    if (
        slots.shape != (23,)
        or slots.dtype.kind not in "iu"
        or len(np.unique(slots)) != 23
        or np.any(slots < 0)
        or np.any(slots >= 256)
    ):
        raise ValueError("Draft requires 23 distinct physical window slots")
    if tables is None:
        (tables,) = prepare_tables(batch, cores, layers=1)
    physical = np.concatenate((slots[: 8 + n], slots[16:]))
    visible = sparse.draft_visibility(rows.visible, physical)

    def projection(positions):
        return dict(params["qkv"], rotation=params["rotation"][np.maximum(positions, 0)])

    def cache(positions, offset):
        return dict(
            gamma=params["kv_gamma"],
            window=params["initial"],
            slots=physical[np.maximum(positions, 0)].astype("<u4"),
            slot_storage={core: address + offset for core, address in tables["slots"].items()},
        )

    history = mla.prepare_context_kv(
        batch, projection(rows.history), cache(rows.history, 0), valid_rows=n, core_ids=cores
    )
    current = cache(rows.query, 32)
    current["shared_window"] = history["cache"]["outputs"]["window"]
    incoming = tuple(dict(endpoints=tuple(field), completion=None) for field in (x, pre_mix))
    inputs = dict(
        front=((*incoming, *params["hc"]), params["qa_gamma"]),
        resident_batch=batch,
        qkv=projection(rows.query),
        cache=current,
        delivery_tables=tables,
        valid_rows=7,
    )
    front = mla.prepare(
        batch.worker,
        inputs,
        batch=batch,
        core_ids=cores,
        group_ids=(1, 4, 7),
        rms_epsilon=1e-20,
        window_rms_epsilon=1e-20,
        seal=False,
    )
    attention, mixed = _legacy_tail(batch, front, params, visible, cores)
    return dict(
        history=history,
        front=front,
        attention=attention,
        cores=cores,
        history_slots=slots[: 8 + n],
        **hc_ffn.output_bindings(batch.worker, mixed),
    )


def _read(worker, endpoint, dtype, shape):
    data = read_bytes(worker, endpoint.address, endpoint.nbytes)
    if dtype == "bf16":
        return decode_bf16(data).reshape(shape)
    return np.frombuffer(data, dtype).reshape(shape)


def collect(worker, binding, *, diagnostics=False):
    """Read only retained observations after the complete graph has retired."""
    window = next(iter(binding["front"]["cache"].output_endpoints["window"].values()))
    result = _read(worker, window, "u1", (256, 544))
    output = dict(window=result, history=result[binding["history_slots"]])
    if diagnostics:

        def shards(key, shape):
            return np.concatenate([_read(worker, ep, "bf16", shape) for ep in binding[key]], axis=-1)

        heads = binding["attention"].output_endpoints
        output.update(
            swa=np.stack([_read(worker, ep, "bf16", (32, 512)) for ep in heads]).reshape(8, 64, 512),
            post_z=shards("post_z", (8, 4, 64)),
            xffn=shards("xffn", (8, 64)),
            ffn_coeff=_read(worker, binding["ffn_coeff"][0], "<f4", (8, 24)),
        )
    return output


def _static_scalars(name, record):
    scalars = record["scalars"]
    # The last window-cache scalar is supplied by the outer entry at run time.
    return scalars[:-1] if name == "history_cache" else scalars


def layout_signature(binding):
    """Compare the stationary legacy operands without retaining the retired batch."""
    return (
        tuple((item.core, item.offset, item.nbytes) for item in binding["history"]["workspace"]),
        tuple(
            (name, record["tensors"], _static_scalars(name, record))
            for stage in ("history", "front")
            for name, record in binding[stage]["bindings"].records.items()
        ),
    )


def generate(binding, folder, index, *, regions=None):
    """Emit the adapter for the legacy operators' immutable, preflighted views."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"legacy{index}"
    prefix = f"dsv41::dspark_swa::{name}"
    includes = []
    decode = []
    captures = []

    def rebase(key, record):
        fields = []
        for tensor in record["tensors"]:
            core = binding["cores"][tensor["window"]]
            slot, offset = regions(core, tensor["offset"])
            fields.append(dict(tensor, window=slot, offset=offset))
        return dict(tensors=fields, scalars=_static_scalars(key, record))

    for stage in ("history", "front"):
        abi = binding[stage]["bindings"]
        header = abi.generate(folder, namespace=prefix, bind_record=rebase if regions is not None else None)
        includes.append(f'#include "{header.relative_to(folder)}"')
        for key in abi.records:
            decode.append(f"auto {key}={name}::{key}(root);")
            if key == "history_cache" and regions is not None:
                decode.append("history_cache->value.add_scalar(n);")
            captures.append(f"{key}=std::move({key})")
    workspace = binding["history"]["workspace"]
    locations = (
        [regions(item.core, item.offset, item.nbytes) for item in workspace]
        if regions is not None
        else [(interleaved_owner(r), item.offset) for r, item in enumerate(workspace)]
    )
    slots = ",".join(str(slot) for slot, _ in locations)
    starts = ",".join(str(offset) for _, offset in locations)
    length_arg = ", unsigned n" if regions is not None else ""
    cores = ",".join(str(item.core) for item in workspace)
    size = workspace[0].nbytes
    path = folder / f"attention{index}.h"
    path.write_text(f"""#pragma once
#include "{Path(__file__).with_suffix(".h").resolve()}"
{chr(10).join(includes)}
namespace dsv41::dspark_swa {{
inline auto preflight{index}(const ChipTaskArgs &root,const Activations &x,
    const Activations &pre_mix,const Activations &c,
    const Activations &post_z,const Activations &xffn,const Activations &ffn_coeff{length_arg}){{
    {chr(10).join(decode)}
    constexpr std::array<unsigned,120> slots={{{slots}}};
    constexpr std::array<unsigned,120> offsets={{{starts}}};
    constexpr std::array<unsigned,120> placement={{{cores}}};
    std::array<Tensor,120> workspace;
    for (unsigned r=0;r<120;++r)
        workspace[r]=root.tensor(slots[r]).ref().slice(0,offsets[r],offsets[r]+{size});
    const auto output=hidden_outputs(history_qkv->value);
    validate_activations(x,pre_mix,c,placement);
    mla_prolog::preflight_context(c,output,workspace,placement);
    window_cache::prepare_exchange(history_cache->value);
    window_cache::prepare_exchange(cache->value);
    return [x,pre_mix,c,post_z,xffn,ffn_coeff,workspace,output,placement,{",".join(captures)}]
        (orchestration::Composition &legacy) {{
        mla_prolog::deliver_context(c,output,workspace,placement);
        legacy_attention(legacy,x,pre_mix,post_z,xffn,ffn_coeff,history_qkv->value,history_cache->value,
            {{hc->value,qa->value,qkv->value,cache->value,hidden->value,qr->value,query->value}},
            swa->value,packets->value,wo->value,ffn->value);
    }};
}}
}}
""")
    return path


def build(binding, x, pre_mix, c, *, kernels, build_dir):
    """Compile the standalone one-layer entry with the same attention body used by the three-layer graph."""
    root = Path(build_dir)
    generate(binding, root, 0)
    memory = binding["front"]["worker"].device_memory()
    lines = ["namespace dsv41::dspark_swa {"]
    for name, endpoints in (
        ("x", x),
        ("pre_mix", pre_mix),
        ("c", c),
        *((key, binding[key]) for key in ("post_z", "xffn", "ffn_coeff")),
    ):
        size = endpoints[0].nbytes
        offsets = ",".join(str(ep.address.base - memory.get_base_addr(coreid=ep.core).base) for ep in endpoints)
        lines.extend(
            [
                f"inline Activations inputs_{name}(const ChipTaskArgs &root) {{",
                f"constexpr std::array<unsigned,80> starts={{{offsets}}};",
                "Activations views;",
                "for(unsigned r=0;r<80;++r)",
                f"views[r]=root.tensor(interleaved_owner(r)).ref().slice(0,starts[r],starts[r]+{size});",
                "return views; }",
            ]
        )
    (root / "inputs.h").write_text("\n".join([*lines, "}"]) + "\n")
    binary = KernelCompiler("wsesim").compile_orchestration(
        "host_build_graph", str(Path(__file__).with_suffix(".cpp")), build_dir=root, extra_include_dirs=[str(root)]
    )
    return ChipCallable.build(
        platform="wsesim",
        signature=[D.INOUT] * 120,
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=binary,
        children=kernels,
    )
