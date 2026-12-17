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

from .....common import host_binding, indexer_qw, tensor_transfer
from .....common.c1_cache import bind_index_cache, bind_main_cache
from .....common.deployment import LI_GROUPS, SOURCE_REVISION, require_die
from .....common.exchange import native as exchange
from .....common.index_scan_inputs import SELECTION
from .....common.peer_binding import Region
from .....operators.c2_compressor import program as compressor
from .....operators.c2_compressor.kernels.orchestration import layout as compressor_layout
from .....operators.k import program as index_key
from .....operators.retrieval.kernels.orchestration import layout as scan_layout
from .....operators.retrieval.kernels.orchestration.deploy import (
    RetrievalMode,
    scan_geometry,
)
from .....operators.retrieval.kernels.orchestration.deploy import (
    deploy as retrieve,
)
from .....operators.sparse_attn.kernels.orchestration.deploy import bind_chained, placement, upload
from .....operators.sparse_attn.kernels.orchestration.layout import WORKSPACE_BYTES
from .....operators.weights.kernels.orchestration import layout as weights_layout
from ....index_project import project, projection_inputs
from ....l0_swa.kernels.orchestration.deploy import (
    create_binding,
    index_projection,
    input_window,
    output_ffn,
)

MIB = 1024 * 1024
OFFSETS = dict(
    compressor=8 * MIB,
    q=6 * MIB,
    weights=9 * MIB,
    k=9 * MIB + MIB // 4,
    scan=10 * MIB,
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


def _gather_selection(binding, regions, receivers, memories):
    plan = exchange.prepare_regions(
        binding.worker,
        regions,
        receivers,
        memories,
        members=len(receivers),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        local_barriers=True,
    )
    binding.next_global_offset = plan.next_global_offset
    handles = binding.built["retrieval"].exchange.register(binding.worker, plan.counts)
    config = binding.config_for("selection_to_attention")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: plan.launch(orch, handles, config)),
        registrations=tuple(handles.values()),
    )
    binding.stages["selection_to_attention"] = plan


def _cache_sizes(inputs):
    sp, cp = inputs["index"]["history"][:2]
    sparse = inputs["attention"]
    return dict(
        split_k=128 * len(sp) * 64,
        split_s=128 * len(sp) * 4,
        combined_k=16 * len(cp) * 544,
        main_pages=np.asarray(sparse["table"]).size * 4,
        split_pages=len(sp) * 4,
        combined_pages=len(cp) * 4,
    )


def _c2_frames(binding, inputs, child, core):
    yield "compressor", OFFSETS["compressor"], compressor_layout.ARENA
    yield "q", binding.offset("q"), 2 * MIB
    if core < 20:
        yield "weights", binding.offset("weights"), weights_layout.ARENA
    if child == 0 and core < 8:
        yield "k", binding.offset("k"), MIB // 4
    yield "scan", binding.offset("scan"), 64
    sizes = _cache_sizes(inputs)
    if child == 0:
        for name, size in sizes.items():
            if core < (4 if name == "main_pages" else 8):
                yield name, CACHE_OFFSETS[name], size
    opts = inputs["options"]
    padded, capacity, local_k, local_b = scan_geometry(opts["index_start"], opts["index_ratio"])
    # Stripe zero keeps the received rows and the selection header.
    extent = scan_layout.workspace_bytes if core in (0, 3) else scan_layout.received_offset
    scan = extent(padded, capacity, local_k, local_b)
    scan = scan_layout.align(scan + sizes["split_pages"]) + sizes["combined_pages"]
    yield "retrieval", OFFSETS["retrieval"], scan
    if core % 3 != 2:
        yield "attention", OFFSETS["attention"], WORKSPACE_BYTES + 4096 + sizes["main_pages"]


def _cache(binding, inputs, front, memories):
    sparse = inputs["attention"]
    sp, cp, _, _, _, keys, scales = inputs["index"]["history"]
    placement = {owner: (0, owner) for owner in range(8)}
    live = [(f"front.{name}[{owner}]", e) for name, fields in front.outputs.items() for owner, e in fields.items()]
    writes = []
    for name, size in _cache_sizes(inputs).items():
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


def _publish_key(binding, projection, latent, pages, options):
    key = index_key.index_key_arguments(
        projection, indexer_qw.index_transform_operand(options), rows=4, quant_mode=indexer_qw.index_quant_mode(options)
    )
    worker = binding.worker
    stage = index_key.prepare(
        worker,
        dict(
            key,
            latent_k64=latent,
            index_cache=pages,
            start=options["index_start"] // 2,
            kernel_id=indexer_qw.KERNEL_IDS["k"],
            gather_kernel_id=indexer_qw.QW_IDS["gather"],
        ),
        device_ids=binding.device_ids,
        workspace_offset=binding.offset("k"),
        global_offset=binding.next_global_offset,
    )
    handles = binding.built["index_project"].k.register(
        worker, (len(stage.members),), kernel_id=indexer_qw.KERNEL_IDS["k"]
    )
    delivery, writeback = stage.register_transport(
        worker, build_dir=binding.build_dir / "key", pto_isa_root=binding.pto_isa_root
    )
    config = binding.config_for("key")
    run = worker.submit(
        lambda orch, _args, _config: stage.launch(
            orch, handles, config, delivery_handles=delivery, writeback_handles=writeback
        )
    )
    binding.complete(run, registrations=(*handles.values(), *delivery.values(), *writeback.values()))
    binding.stages["key"] = stage
    binding.next_global_offset = stage.next_global_offset


def _attention(binding, inputs, front, scan, main, memories):
    bindings, workspaces, regions, receivers = {}, {}, [], []
    table = np.asarray(inputs["attention"]["table"], "<u4")
    live = [(f"front.{name}[{owner}]", e) for name, members in front.outputs.items() for owner, e in members.items()]
    live.extend((f"selected[{owner}]", e) for owner, e in scan.output_addresses["selected_positions"].items())
    writes = []
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                _, core = placement(token, half, lane, binding.device_ids)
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
    for token, group in enumerate(LI_GROUPS):
        source = scan.output_addresses["selected_positions"][group[0]]
        origin = memories[source.child].get_base_addr(coreid=source.core)
        region = Region(len(receivers), source.address.base - origin.base, source)
        regions.append(region)
        child = token // 2
        for half in range(2):
            for lane in range(5):
                owner = group[5 * half + lane]
                key = token, half, lane
                _, core = placement(*key, binding.device_ids)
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
                selection = tensor_transfer.Endpoint(
                    base + cursor, SELECTION * 4, child, core, binding.device_ids[child]
                )
                spans = ((region.member, region.offset, 0, selection.nbytes),)
                receivers.append((len(receivers), selection, selection, spans))
                fields.update(
                    query=front.outputs["query"][owner].tensor(shapes=(32, 512), dtype=DataType.BFLOAT16),
                    query_compact=True,
                    chained=True,
                    has_selection=2,
                    window=front.outputs["window"][owner].tensor(shapes=(256, 544)),
                    selection=selection.tensor(shapes=(SELECTION,), dtype=DataType.INT32),
                    cache=main["pool"]["home_tensors"][child],
                    cache_rows=main["pool"]["shape"][0],
                    page_count=len(table),
                )
                bindings[key] = fields
    _gather_selection(binding, regions, receivers, memories)
    attention = bind_chained(
        binding.worker,
        bindings,
        workspaces=workspaces,
        device_ids=binding.device_ids,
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
    opts = inputs["options"]
    if opts["index_ratio"] != 2:
        raise ValueError("L2 cache production requires C2 pooling")
    if len(inputs["index"]["history"][-2]):
        indexer_qw.require_index_cache_basis(opts.get("index_history_basis"), opts)
    binding = create_binding(
        worker,
        stage_offsets=OFFSETS,
        built=built,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
    )
    binding.layer_contract = dict(index_cache_basis=indexer_qw.index_cache_basis(opts))
    front = input_window(binding, dict(inputs, compensated_wq_b=True), attention_frames=_c2_frames)
    memories = require_die(worker, device_ids)
    main, pages = _cache(binding, inputs, front, memories)
    projection = index_projection(inputs)
    sources = projection_inputs(front, binding.completion)
    _, _, wk, gamma, angles, _, _ = inputs["index"]["history"]
    key_projection = inputs["attention"].get("index_projection", (wk, gamma, angles))
    compressed = compressor.prepare(
        worker,
        dict(
            projection,
            norm=sources["weight_source"],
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
    operands = indexer_qw.make_qw_inputs(indexer_qw.linked_inputs(projection, sources, opts), 120, fused_q=True)
    index = project(binding, operands)
    scan_inputs = indexer_qw.scan_inputs(binding, index, built=built["index_project"])
    _publish_key(binding, key_projection, produced["latent_k64"], pages, opts)
    scan = retrieve(
        worker,
        dict(
            scan_inputs,
            main_cache=main,
            index_cache=pages,
            ratio=inputs["options"]["index_ratio"],
            start=inputs["options"]["index_start"],
            publish_pages=True,
            history=inputs["index"]["history"],
        ),
        mode=RetrievalMode.C2,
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
    output_ffn(binding, dict(inputs, front=front, attention=attention), observe_wo=True)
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
    terminals = binding.outputs.keys() - {"main_cache", "index_cache"}
    terminals.update(("compressed_pool", "compressed_pages", "split_k", "split_s", "combined_k", "combined_pages"))
    if (
        acceptance["backend"] != "simpler-native-wsesim-layer-v1"
        or acceptance["layer"] != 2
        or acceptance.get("case") != "l2_c2_full"
        or "engram_y" in binding.outputs
        or acceptance["source_revision"] != SOURCE_REVISION
        or acceptance.get("index_cache_basis") != binding.layer_contract["index_cache_basis"]
        or not acceptance["run_id"]
        or acceptance["outputs"].keys() != terminals
        or acceptance["comparisons"].keys() != terminals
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
        source_revision=acceptance["source_revision"],
        selection_run_id=acceptance["run_id"],
        pool_run_id=acceptance["run_id"],
        home_tensors=pool["home_tensors"],
        pool_shape=pool["shape"],
        table=binding.outputs["main_cache"]["table"],
        selection_sources=tuple(binding.outputs["selected_positions"][group[0]] for group in LI_GROUPS),
    )
