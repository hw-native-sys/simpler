# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original L20 compressor, LI publication, retrieval, attention and output sequence."""

from types import SimpleNamespace

from .....common import host_binding, tensor_transfer
from .....common.c1_cache import bind_index_cache, bind_main_cache
from .....common.deployment import LI_GROUPS
from .....common.deployment import require_die as require_native_die
from .....common.exchange import native as exchange
from .....common.index_scan_inputs import CAND_POOL, query_groups
from .....common.indexer_qw import KERNEL_IDS, index_cache_basis, require_index_cache_basis, scan_inputs
from .....common.peer_binding import Region
from .....common.sparse_attn.fetch import fetch_attention
from .....operators.c1_compressor import program as compressor
from .....operators.mla_prolog.kernels.orchestration.deploy import norm_source
from .....operators.retrieval.kernels.orchestration.deploy import RetrievalMode
from .....operators.retrieval.kernels.orchestration.deploy import deploy as retrieve
from ....index_project import project, projection_inputs
from ....l0_swa.kernels.orchestration.deploy import index_projection
from ....l0_swa.program import create_binding, input_window, output_ffn
from ...index_inputs import make_inputs

CORES = 120
MIB = 1024 * 1024
CACHE_OFFSETS = dict(
    split_k=50 * MIB, split_s=60 * MIB, combined_k=61 * MIB, split_pages=70 * MIB, combined_pages=70 * MIB + 4096
)


def require_die(worker, device_ids=(0, 1, 2, 3)):
    return require_native_die(worker, device_ids)


def _attention_endpoints(stage, device_ids):
    return tuple(
        tensor_transfer.Endpoint(
            stage.output_addresses[token, half], 32768, token // 2, 3 * (token % 2) + half, device_ids[token // 2]
        )
        for token in range(8)
        for half in range(2)
    )


def gen_cand_pool(binding, candidate_blocks, *, live):
    """Gather one complete candidate header onto each scan Core."""
    memories = require_die(binding.worker, binding.device_ids)
    offset = binding.offset("cand_pool", 48 * MIB)
    pool, regions, receivers = {}, [], {}
    nbytes = CAND_POOL * 4
    for group in query_groups(3):
        root = group[0]
        source = candidate_blocks[root]
        if source.nbytes != nbytes or (source.child, source.core) != divmod(root, 30):
            raise ValueError("candidate header must reside on its complete scan root")
        base = memories[source.child].get_base_addr(coreid=source.core)
        start = source.address.base - base.base
        regions.append(Region(root, start, source))
        for owner in group:
            child, core = divmod(owner, 30)
            address = memories[child].get_base_addr(coreid=core) + offset
            destination = tensor_transfer.Endpoint(address, nbytes, child, core, binding.device_ids[child])
            pool[owner] = destination
            receivers[owner] = (owner, destination, destination, ((root, start, 0, nbytes),))

    host_binding.validate(memories, binding.device_ids, live=live, writes=pool.items())
    plan = exchange.prepare_regions(
        binding.worker,
        regions,
        [receivers[owner] for owner in range(CORES)],
        memories,
        members=CORES,
        device_ids=binding.device_ids,
        global_offset=binding.next_global_offset,
        kernel_id=120,
    )
    handles = binding.built["retrieve"].exchange.register(binding.worker, plan.counts)
    config = binding.config_for("gen_cand_pool")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: plan.launch(orch, handles, config)),
        registrations=tuple(handles.values()),
    )
    binding.stages["gen_cand_pool"] = plan
    binding.next_global_offset = plan.next_global_offset
    return pool


def index_and_retrieve(binding, inputs, sparse, k_source, main_cache, index_cache):
    config = dict(cores=[None] * 120, blocks=120, owners=list(range(120)))
    for name in ("li_groups", "li_frontend_plan"):
        if name in inputs:
            config[name] = inputs[name]
    adapted = make_inputs(config, SimpleNamespace(**inputs))
    front = sparse["cache_bindings"]
    resident = projection_inputs(front, sparse["front_completion"])
    adapted["q_inputs"] = dict(adapted["q_inputs"], qr_source=resident["qr_source"])
    adapted["weight_source"] = resident["weight_source"]
    adapted["k_inputs"] = dict(adapted["k_inputs"], index_cache=index_cache, start=sparse["start"])
    upstream = project(binding, dict(adapted, k_source=k_source, kernel_ids=KERNEL_IDS))
    scan = scan_inputs(binding, upstream, built=binding.built["index_project"], q_receivers=upstream.q_receivers)
    selected = retrieve(
        binding.worker,
        dict(
            scan,
            main_cache=main_cache,
            index_cache=index_cache,
            start=sparse["start"],
            ratio=sparse["ratio"],
            publish_pages=True,
        ),
        mode=RetrievalMode.C1,
        device_ids=binding.device_ids,
        workspace_offset=binding.offset("retrieve", 42 * MIB),
        global_offset=binding.next_global_offset,
    )
    handles = binding.built["retrieve"].register(binding.worker, selected)
    config = binding.config_for("retrieve")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: selected.launch(orch, handles, config)),
        registrations=(handles["scan"], *handles["exchange"].values()),
    )
    binding.stages["retrieve"] = selected
    binding.next_global_offset = selected.next_global_offset
    live = []
    for name in ("x", "coefficients", "rotation", "query", "window"):
        live.extend((f"{name}[{owner}]", endpoint) for owner, endpoint in front.outputs[name].items())
    for name in ("candidate_blocks", "selected_positions"):
        live.extend((f"{name}[{owner}]", endpoint) for owner, endpoint in selected.output_addresses[name].items())
    live.extend((f"selection_fa{key}", endpoint) for key, endpoint in selected.outputs["selection_fa"].items())
    for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages"):
        live.extend((f"{name}[{owner}]", endpoint) for owner, endpoint in index_cache[name]["endpoints"].items())
    live.extend((f"main_pages[{owner}]", endpoint) for owner, endpoint in main_cache["pages"]["endpoints"].items())
    binding.outputs["cand_pool"] = gen_cand_pool(binding, selected.output_addresses["candidate_blocks"], live=live)
    live.extend((f"cand_pool[{owner}]", endpoint) for owner, endpoint in binding.outputs["cand_pool"].items())
    cache = {}
    for token, group in enumerate(query_groups(2)):
        for stripe, owner in enumerate(group):
            half, lane = divmod(stripe, 5)
            cache[token, half, lane] = dict(
                query=front.outputs["query"][owner], window=front.outputs["window"][owner], query_compact=True
            )
    pool = main_cache["pool"]
    attended = fetch_attention(
        binding.worker,
        dict(
            sparse,
            cache_bindings=cache,
            pool=pool,
            pool_binding=pool["home_tensors"],
            pool_slots=pool["shape"][0],
            table=main_cache["table"],
        ),
        selected.outputs["selection_fa"],
        device_ids=binding.device_ids,
        workspace_offset=binding.offset("attention", 40 * MIB),
        extra_live=live,
        global_offset=binding.next_global_offset,
    )
    handles = binding.built["indexed_attention"].register(binding.worker, attended)
    config = binding.config_for("indexed_attention")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: attended.launch(orch, handles, config)),
        registrations=(handles["fetch"], handles["attention"]),
    )
    binding.next_global_offset = attended.next_global_offset
    binding.stages["indexed_attention"] = attended
    return selected, _attention_endpoints(attended, binding.device_ids)


def deploy(  # noqa: PLR0913
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    pto_isa_root=None,
    stage_offsets=None,
    cache_offsets=None,
    main_page_offset=None,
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
        stage_offsets=stage_offsets,
    )
    opts = inputs["options"]
    history_basis = opts.get("index_history_basis")
    if len(inputs["index"]["history"][-2]) or history_basis is not None:
        require_index_cache_basis(history_basis, opts)
    binding.layer_contract = dict(
        index_cache_basis=index_cache_basis(opts),
        dsv41_layer=inputs["options"]["layer"],
        predecessor_outputs=inputs.get("incoming", {}).get("provenance", []),
        task_traffic_peer_bytes=True,
        max_steps=inputs["options"].get("step_budget", 2_000_000_000),
    )
    cache = input_window(binding, dict(inputs, compensated_wq_b=True))
    sparse = dict(
        inputs["attention"],
        cache_bindings=cache,
        front_completion=binding.completion,
        ratio=opts["index_ratio"],
        start=opts["index_start"],
        history=inputs["index"]["history"],
    )
    owners = tuple(range(8))
    placement = {r: (0, r) for r in owners}
    selected_cache_offsets = {name: binding.offset(name, default) for name, default in CACHE_OFFSETS.items()}
    if cache_offsets is not None:
        if set(cache_offsets) != set(CACHE_OFFSETS):
            raise ValueError("cache offsets must retain every original index-cache field")
        selected_cache_offsets.update(cache_offsets)
    selected_page_offset = (
        binding.offset("main_pages", 70 * MIB + 8192) if main_page_offset is None else main_page_offset
    )
    if any(
        type(value) is not int or value < 0 or value % 512
        for value in (*selected_cache_offsets.values(), selected_page_offset)
    ):
        raise ValueError("cache bases must be nonnegative 512-byte SRAM offsets")
    pool_offset = sparse.get("pool_offset")
    if pool_offset is None:
        pool_offset = binding.next_global_offset
    if type(pool_offset) is not int or pool_offset < 0:
        raise ValueError("L20 pool_offset must be a nonnegative GM byte offset")
    main = bind_main_cache(
        worker,
        sparse["pool"],
        sparse["table"],
        owners=owners,
        offset=pool_offset,
        page_offset=selected_page_offset,
        device_ids=device_ids,
        owner_placement=placement,
    )
    binding.next_global_offset = max(binding.next_global_offset, (pool_offset + main["pool"]["nbytes"] + 63) // 64 * 64)
    split, combined, _, _, rotation, keys, scales = sparse["history"]
    index = bind_index_cache(
        worker,
        split,
        combined,
        owners=owners,
        offsets=selected_cache_offsets,
        history=(keys, scales),
        device_ids=device_ids,
        owner_placement=placement,
    )
    if "index_projection" in sparse:
        _, _, rotation = sparse["index_projection"]
    projected = dict(
        index_projection(inputs),
        norm=norm_source(cache.outputs["norm"], binding.completion),
        main_cache=main,
        start=sparse["start"],
        rotation=rotation,
    )
    compressed = compressor.prepare(
        worker,
        projected,
        device_ids=device_ids,
        arena_offset=binding.offset("compressor", 32 * MIB),
        global_offset=binding.next_global_offset,
        build_dir=binding.build_dir / "compressor_input",
        pto_isa_root=pto_isa_root,
    )
    handle = built["compressor"].register(worker)
    run = compressed.launch(handle, config=binding.config_for("compressor"))
    binding.complete(run, registrations=(handle, *compressed.metadata["transfer_registrations"]))
    binding.stages["compressor"] = compressed
    binding.next_global_offset = compressed.binding.next_global_offset
    if compressed.transfers is not None:
        binding.next_global_offset = max(binding.next_global_offset, compressed.transfers.next_global_offset)
    selected, attention = index_and_retrieve(
        binding, inputs, sparse, compressed.resident_outputs(binding.completion)["k_source"], main, index
    )
    output_ffn(binding, dict(inputs, front=cache, attention=attention))
    binding.outputs.update(selected.outputs)
    binding.outputs["window"] = tuple(cache.outputs["window"][r] for r in sorted(cache.outputs["window"]))
    binding.outputs["main_cache"] = main
    binding.outputs["index_cache"] = index
    binding.outputs["selected_records"] = tuple(
        selected.output_addresses["selected_positions"][g[0]] for g in LI_GROUPS
    )
    binding.outputs["provenance"] = inputs.get("incoming", {}).get("provenance", [])
    return binding
