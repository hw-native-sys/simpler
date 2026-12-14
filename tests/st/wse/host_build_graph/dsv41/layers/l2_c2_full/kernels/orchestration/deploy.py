# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source C2 production layer composed from public resident operator interfaces.

Stage completion fences acknowledge every consumer before another stage binds
private storage. They are native whole-run boundaries, not one fused graph.
"""

import numpy as np
from simpler.task_interface import DataType

from .....common import host_binding, tensor_transfer
from .....common.c1_cache import bind_index_cache, bind_main_cache
from .....common.deployment import LI_GROUPS, coordinate, require_die
from .....operators.c2_compressor import program as compressor
from .....operators.c2_index_qw import program as index_qw
from .....operators.c2_retrieval.kernels.orchestration.deploy import (
    bind_resident as retrieve,
)
from .....operators.sparse_attn.kernels.orchestration.deploy import bind_chained, upload
from .....operators.sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES
from ....l0_swa.kernels.orchestration.deploy import (
    create_binding,
    index_projection,
    input_window,
    output_ffn,
)

MIB = 1024 * 1024
OFFSETS = dict(
    compressor=8 * MIB,
    index=9 * MIB,
    scan_inputs=10 * MIB,
    retrieval=10 * MIB + MIB // 4,
    attention=11 * MIB,
)
CACHE_OFFSETS = dict(
    split_k=32 * MIB,
    split_s=40 * MIB,
    combined_k=41 * MIB,
    main_pages=50 * MIB,
    split_pages=50 * MIB + 4096,
    combined_pages=50 * MIB + 8192,
)


def resident(worker, device_ids, endpoints, shape, dtype, completion):
    """Describe actual producer fields without changing their placement or data."""
    return dict(
        worker=worker,
        memory="sram",
        device_ids=tuple(device_ids),
        owners=tuple(endpoints),
        shape=shape,
        dtype=dtype,
        addresses={r: e.address for r, e in endpoints.items()},
        endpoints=dict(endpoints),
        completion=completion,
    )


def _transfer(binding, name, edges, memories):
    host_binding.validate(
        memories,
        binding.device_ids,
        live=[(f"{name}.source[{r}]", edge.source) for r, edge in enumerate(edges)],
        writes=[(f"{name}.target[{r}]", edge.target) for r, edge in enumerate(edges)],
    )
    plan = tensor_transfer.prepare(
        binding.worker,
        edges,
        memories,
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
    )
    binding.next_global_offset = plan.next_global_offset
    handles = binding.built["transfer"].register(binding.worker, plan.counts)
    config = binding.config_for(name)
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: plan.launch(orch, handles, config)),
        registrations=tuple(handles.values()),
    )
    binding.stages[name] = plan
    return plan


def _cache(binding, inputs, front, memories):
    sparse = inputs["attention"]
    sp, cp, _, _, _, keys, scales = inputs["index"]["history"]
    placement = {owner: (0, owner) for owner in range(8)}
    live = [(f"front.{name}[{owner}]", e) for name, fields in front.outputs.items() for owner, e in fields.items()]
    writes = []
    sizes = dict(
        split_k=128 * len(sp) * 64,
        split_s=128 * len(sp) * 4,
        combined_k=16 * len(cp) * 544,
        main_pages=np.asarray(sparse["table"]).size * 4,
        split_pages=len(sp) * 4,
        combined_pages=len(cp) * 4,
    )
    for name, size in sizes.items():
        for owner in range(4 if name == "main_pages" else 8):
            writes.append(
                (
                    f"cache.{name}[{owner}]",
                    tensor_transfer.Endpoint(
                        memories[0].get_base_addr(coreid=owner) + CACHE_OFFSETS[name],
                        size,
                        0,
                        owner,
                        binding.device_ids[0],
                    ),
                )
            )
    host_binding.validate(memories, binding.device_ids, live=live, writes=writes)
    pool_offset = sparse.get("pool_offset", inputs["options"].get("compressed_pool_offset", 2 * 1024 * MIB))
    main = bind_main_cache(
        binding.worker,
        sparse["pool"],
        sparse["table"],
        owners=range(4),
        offset=pool_offset,
        page_offset=CACHE_OFFSETS["main_pages"],
        device_ids=binding.device_ids,
        owner_placement={r: placement[r] for r in range(4)},
    )
    pages = bind_index_cache(
        binding.worker,
        sp,
        cp,
        owners=range(8),
        offsets=CACHE_OFFSETS,
        history=(keys, scales),
        device_ids=binding.device_ids,
        owner_placement=placement,
    )
    binding.next_global_offset = max(
        binding.next_global_offset,
        (pool_offset + main["pool"]["nbytes"] + 63) // 64 * 64,
    )
    binding.stages.update(main_cache=main, index_cache=pages)
    return main, pages


def _scan_geometry(binding, index, memories):
    fields, edges = {"scan_q": {}, "scan_weights": {}}, []
    for token, group in enumerate(LI_GROUPS):
        for stripe, owner in enumerate(group):
            child, row, column = coordinate(owner)
            core = 6 * row + column
            for name, offset, size in (("scan_q", 0, 2176), ("scan_weights", 2176, 64)):
                source = index["outputs"][name]["endpoints"][owner]
                target = tensor_transfer.Endpoint(
                    memories[child].get_base_addr(coreid=core) + OFFSETS["scan_inputs"] + offset,
                    size,
                    child,
                    core,
                    binding.device_ids[child],
                )
                fields[name][token, stripe] = target
                edges.append(tensor_transfer.Edge(source.slice(0, size), target))
    _transfer(binding, "index_to_scan", edges, memories)
    return fields


def _attention(binding, inputs, front, scan, main, memories):
    bindings, workspaces, edges = {}, {}, []
    table = np.asarray(inputs["attention"]["table"], "<u4")
    live = [(f"front.{name}[{owner}]", e) for name, members in front.outputs.items() for owner, e in members.items()]
    live.extend((f"selected[{owner}]", e) for owner, e in scan.output_addresses["selected_positions"].items())
    writes = []
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                core = 6 * lane + 3 * (token % 2) + half
                child = token // 2
                writes.append(
                    (
                        f"attention[{token},{half},{lane}]",
                        tensor_transfer.Endpoint(
                            memories[child].get_base_addr(coreid=core) + OFFSETS["attention"],
                            WORKSPACE_BYTES + 4096 + table.nbytes,
                            child,
                            core,
                            binding.device_ids[child],
                        ),
                    )
                )
    host_binding.validate(memories, binding.device_ids, live=live, writes=writes)
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                owner = 30 * (token // 2) + 6 * lane + 3 * (token % 2) + half
                child, row, column = coordinate(owner)
                core = 6 * row + column
                key = token, half, lane
                base = memories[child].get_base_addr(coreid=core) + OFFSETS["attention"]
                workspaces[key] = base
                cursor = WORKSPACE_BYTES
                fields = {}
                for name, values, dtype in (
                    (
                        "sink",
                        np.asarray(inputs["attention"]["sink"], "<f4")[32 * half : 32 * (half + 1)],
                        DataType.FLOAT32,
                    ),
                    (
                        "visible",
                        np.asarray(inputs["attention"]["visible"], "<i4")[token],
                        DataType.INT32,
                    ),
                    ("pages", table, DataType.UINT32),
                ):
                    values = np.ascontiguousarray(values)
                    address = base + cursor
                    fields[name] = address.tensor(shapes=values.shape, dtype=dtype)
                    upload(binding.worker, address, values)
                    cursor += (values.nbytes + 63) // 64 * 64
                selection = tensor_transfer.Endpoint(base + cursor, 2052, child, core, binding.device_ids[child])
                root = LI_GROUPS[token][0]
                edges.append(tensor_transfer.Edge(scan.output_addresses["selected_positions"][root], selection))
                fields.update(
                    query=front.outputs["query"][owner].tensor(shapes=(32, 512), dtype=DataType.BFLOAT16),
                    query_compact=True,
                    chained=True,
                    has_selection=2,
                    window=front.outputs["window"][owner].tensor(shapes=(256, 544)),
                    selection=selection.tensor(shapes=(513,), dtype=DataType.INT32),
                    cache=main["pool"]["home_tensors"][child],
                    cache_rows=main["pool"]["shape"][0],
                    page_count=len(table),
                )
                bindings[key] = fields
    _transfer(binding, "selection_to_attention", edges, memories)
    attention = bind_chained(
        binding.worker,
        bindings,
        workspaces=workspaces,
        device_ids=binding.device_ids,
        online=False,
    )
    handle = binding.worker.register(binding.built["attention"])
    config = binding.config_for("attention")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: attention.launch(orch, handle, config)),
        registrations=(handle,),
    )
    binding.stages["attention"] = attention
    return tuple(
        tensor_transfer.Endpoint(
            attention.output_addresses[t, h],
            32768,
            t // 2,
            3 * (t % 2) + h,
            binding.device_ids[t // 2],
        )
        for t in range(8)
        for h in range(2)
    )


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    pto_isa_root=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    binding = create_binding(
        worker,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
    )
    memories = require_die(worker, device_ids)
    front = input_window(binding, inputs)
    main, pages = _cache(binding, inputs, front, memories)
    projection = index_projection(inputs)
    norm = resident(worker, device_ids, front.outputs["norm"], (8, 64), "bf16", binding.completion)
    compressor_norm = dict(
        norm,
        shape=(8, 5120),
        shards=[dict(endpoint=norm["endpoints"][r], column=64 * r, row_stride_bytes=128) for r in range(80)],
    )
    _, _, wk, gamma, angles, _, _ = inputs["index"]["history"]
    key_projection = inputs["attention"].get("index_projection", (wk, gamma, angles))
    compressed = compressor.prepare(
        worker,
        dict(
            projection,
            norm=compressor_norm,
            main_cache=main,
            main_rotation=np.asarray(key_projection[2]).reshape(-1, 32, 2)[:4],
        ),
        device_ids=device_ids,
        arena_offset=OFFSETS["compressor"],
        global_offset=binding.next_global_offset,
        build_dir=binding.build_dir / "compressor",
        pto_isa_root=pto_isa_root,
    )
    binding.stages["compressor"] = compressed
    handle = built["compressor"].register(worker)
    compressor_run = compressed.launch(handle, config=binding.config_for("compressor"))
    binding.complete(compressor_run, registrations=(handle, *compressed.metadata["transfer_registrations"]))
    binding.next_global_offset = compressed.metadata["next_global_offset"]
    produced = compressed.resident_outputs(binding.completion)
    qr = front.qkv.input_endpoints
    index = index_qw.deploy(
        worker,
        dict(
            projection,
            **produced,
            norm=norm,
            main_cache=main,
            index_cache=pages,
            qr_input=resident(worker, device_ids, qr["qr_input"], (8, 1280), "u8", binding.completion),
            qr_scales=resident(worker, device_ids, qr["qr_scales"], (8, 40), "u8", binding.completion),
            key_projection=key_projection,
        ),
        device_ids=device_ids,
        workspace_offset=OFFSETS["index"],
        transport_offset=binding.next_global_offset,
    )
    binding.stages["index"] = index
    index_handle = worker.register(built["index"])
    index_run = index_qw.launch(
        worker,
        index_handle,
        index,
        binding.config_for("index"),
        build_dir=binding.build_dir / "index",
        pto_isa_root=pto_isa_root,
    )
    binding.complete(
        index_run,
        registrations=(index_handle, *index["resident_transfer_registrations"], *index["write_registrations"]),
    )
    binding.next_global_offset = max(
        [index["mixed"].next_global_offset]
        + [p.next_global_offset for p in index["write_plans"]]
        + ([index["resident_transfer_plan"].next_global_offset] if index["resident_transfer_plan"] else [])
    )
    scan = retrieve(
        worker,
        dict(
            _scan_geometry(binding, index, memories),
            main_cache=main,
            index_cache=pages,
            ratio=inputs["options"]["index_ratio"],
            start=inputs["options"]["index_start"],
            publish_pages=True,
            history=inputs["index"]["history"],
        ),
        device_ids=device_ids,
        workspace_offset=OFFSETS["retrieval"],
        global_offset=binding.next_global_offset,
    )
    handles = built["retrieval"].register(worker, scan)
    config = binding.config_for("retrieval")
    binding.complete(
        worker.submit(lambda orch, _args, _config: scan.launch(orch, handles, config)),
        registrations=(handles["scan"], *handles["exchange"].values()),
    )
    binding.stages["retrieval"] = scan
    binding.next_global_offset = scan.next_global_offset
    attention = _attention(binding, inputs, front, scan, main, memories)
    output_ffn(binding, dict(inputs, front=front, attention=attention))
    binding.outputs.update(
        index_cache=pages,
        main_cache=main,
        c2_state=produced["c2_state"],
        selected_positions=scan.output_addresses["selected_positions"],
        window=tuple(front.outputs["window"][r] for r in sorted(front.outputs["window"])),
    )
    return binding


def resident_outputs(binding, *, acceptance):
    """Retain real L2 storage for a successor after complete numerical acceptance."""
    if (
        acceptance["backend"] != "simpler-native-wsesim-layer-v1"
        or acceptance["layer"] != 2
        or acceptance["status"] != "PASS"
    ):
        raise ValueError("L2 resident handoff requires its complete native layer acceptance")
    if any(not value["passed"] for value in acceptance["comparisons"].values()):
        raise ValueError("L2 resident handoff contains failed original golden checks")
    pool = binding.outputs["main_cache"]["pool"]
    recorded_pool = acceptance["outputs"]["compressed_pool"]["owners"][0]
    if recorded_pool["address"] != pool["addresses"][0].base or recorded_pool["backing_identity"] != repr(
        pool["addresses"][0].identity
    ):
        raise ValueError("L2 acceptance refers to another live pool backing")
    selected = acceptance["outputs"]["selected_positions"]["owners"]
    for entry, group in zip(selected, LI_GROUPS, strict=True):
        endpoint = binding.outputs["selected_positions"][group[0]]
        if (
            entry["owner"] != group[0]
            or entry["address"] != endpoint.address.base
            or entry["backing_identity"] != repr(endpoint.address.identity)
        ):
            raise ValueError("L2 acceptance refers to another selected-position backing")
    return dict(
        worker=binding.worker,
        device_ids=binding.device_ids,
        storage=binding,
        completion=binding.completion,
        layer=2,
        source_revision="905c503cf3446ca451de3b11add676dc61c4757e",
        selection_run_id=acceptance["run_id"],
        pool_run_id=acceptance["run_id"],
        home_tensors=pool["home_tensors"],
        pool_shape=pool["shape"],
        table=binding.outputs["main_cache"]["table"],
        selection_sources=tuple(binding.outputs["selected_positions"][group[0]] for group in LI_GROUPS),
    )
