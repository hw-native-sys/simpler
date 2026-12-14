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

import numpy as np
from simpler.task_interface import DataType

from .....common import host_binding, tensor_transfer
from .....common.c1_cache import bind_index_cache, bind_main_cache
from .....common.deployment import LI_GROUPS
from .....common.deployment import require_die as require_native_die
from .....common.index_qw import upload
from .....operators.c1_compressor import program as compressor
from .....operators.c1_retrieval.kernels.orchestration.deploy import bind_resident as retrieve
from .....operators.mla_prolog.kernels.orchestration.deploy import norm_source, qr_source
from .....operators.sparse_attn.kernels.orchestration.deploy import bind_chained as sparse_attention
from ....l0_swa.kernels.orchestration.deploy import index_projection
from ....l0_swa.program import create_binding, input_window, output_ffn
from ....li_frontend.kernels.orchestration.layer_inputs import _transfer, distribute_scan_inputs
from ....li_frontend.l20_inputs import make_inputs
from ....li_frontend.program import deploy_projections

CORES = 120
MIB = 1024 * 1024
KERNEL_IDS = dict(q=130, gather=120, weights=131, k=132)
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


def _attention_inputs(binding, front, selected, main, sparse):
    memories = require_die(binding.worker, binding.device_ids)
    inputs, workspaces, edges = {}, {}, []
    live, writes = [], []
    uploads = []
    for token in range(8):
        for half in range(2):
            for lane in range(5):
                key = token, half, lane
                child = token // 2
                core = 6 * lane + 3 * (token % 2) + half
                owner = 30 * child + core
                base = memories[child].get_base_addr(coreid=core)
                local = base + binding.offset("attention_selection", 48 * MIB)
                selection = tensor_transfer.Endpoint(local, 2052, child, core, binding.device_ids[child])
                source = selected.output_addresses["selected_positions"][LI_GROUPS[token][0]]
                edges.append(tensor_transfer.Edge(source, selection))
                sink = np.asarray(sparse["sink"], "<f4")[32 * half : 32 * (half + 1)]
                visible = np.asarray(sparse["visible"], "<i4")[token]
                pages = np.asarray(main["table"], "<u4")
                for name, offset, payload in (("sink", 4096, sink), ("visible", 4224, visible), ("pages", 5120, pages)):
                    endpoint = tensor_transfer.Endpoint(
                        local + offset, payload.nbytes, child, core, binding.device_ids[child]
                    )
                    writes.append((f"{name}{key}", endpoint))
                    uploads.append((endpoint.address, payload.tobytes()))
                for name in ("query", "window"):
                    live.append((f"{name}{key}", front.outputs[name][owner]))
                live.append((f"selection{key}", source))
                writes.append((f"selection{key}", selection))
                workspaces[key] = base + binding.offset("attention", 40 * MIB)
                inputs[key] = dict(
                    query=front.outputs["query"][owner].tensor(shapes=(32, 512), dtype=DataType.BFLOAT16),
                    query_compact=True,
                    chained=True,
                    window=front.outputs["window"][owner].tensor(shapes=(256, 544)),
                    sink=(local + 4096).tensor(shapes=(32,), dtype=DataType.FLOAT32),
                    selection=selection.tensor(shapes=(513,), dtype=DataType.INT32),
                    visible=(local + 4224).tensor(shapes=visible.shape, dtype=DataType.INT32),
                    pages=(local + 5120).tensor(shapes=pages.shape, dtype=DataType.UINT32),
                    cache=main["pool"]["home_tensors"][child],
                    has_selection=2,
                    page_count=len(pages),
                    cache_rows=main["pool"]["shape"][0],
                )
    host_binding.validate(memories, binding.device_ids, live=live, writes=writes)
    for address, payload in uploads:
        upload(binding.worker, address, payload)
    _transfer(binding, "indexed_attention.selection", edges)
    return inputs, workspaces


def index_and_retrieve(binding, inputs, sparse, k_source, main_cache, index_cache):
    config = dict(cores=[None] * 120, blocks=120, owners=list(range(120)))
    adapted = make_inputs(config, SimpleNamespace(**inputs))
    front = sparse["cache_bindings"]
    adapted["q_inputs"] = dict(
        adapted["q_inputs"],
        qr_source=qr_source(
            front.qa.output_endpoints["qr_codes"], front.qa.output_endpoints["qr_scales"], binding.completion
        ),
    )
    adapted["weight_source"] = norm_source(front.outputs["norm"], binding.completion)
    adapted["k_inputs"] = dict(adapted["k_inputs"], index_cache=index_cache, start=sparse["start"])
    upstream = deploy_projections(
        binding.worker,
        dict(adapted, k_source=k_source, kernel_ids=KERNEL_IDS),
        built=binding.built["li"],
        resident_cores=120,
        scope_owners=range(120),
        offsets=dict(
            q=binding.offset("q", 34 * MIB),
            weights=binding.offset("weights", 36 * MIB),
            k=binding.offset("k", 38 * MIB),
            scan=binding.offset("scan", 39 * MIB),
        ),
        global_offset=binding.next_global_offset,
        device_ids=binding.device_ids,
        build_dir=binding.build_dir / "li_frontend",
        pto_isa_root=binding.pto_isa_root,
    )
    registration = upstream.register(
        binding.built["li"],
        build_dir=binding.build_dir / "li_frontend_transport",
        pto_isa_root=binding.pto_isa_root,
    )
    config = binding.config_for("li_frontend")
    run = binding.worker.submit(lambda orch, _args, _config: upstream.launch_into(orch, registration, config))
    binding.complete(run)
    registration.retire(run)
    binding.stages["li_frontend"] = upstream
    binding.stages["li_registration"] = registration
    binding.next_global_offset = upstream.next_global_offset
    scan = distribute_scan_inputs(binding, upstream)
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
    fields, workspaces = _attention_inputs(binding, front, selected, main_cache, sparse)
    attended = sparse_attention(
        binding.worker, fields, workspaces=workspaces, device_ids=binding.device_ids, online=False
    )
    handle = binding.worker.register(binding.built["indexed_attention"])
    config = binding.config_for("indexed_attention")
    binding.complete(
        binding.worker.submit(lambda orch, _args, _config: attended.launch(orch, handle, config)),
        registrations=(handle,),
    )
    binding.stages["indexed_attention"] = attended
    binding.outputs["hadamard_contract"] = adapted["hadamard_contract"]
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
    binding.layer_contract = dict(
        dsv41_layer=inputs["options"]["layer"],
        predecessor_outputs=inputs.get("incoming", {}).get("provenance", []),
        task_traffic_peer_bytes=True,
        max_steps=inputs["options"].get("step_budget", 2_000_000_000),
    )
    cache = input_window(binding, inputs)
    opts = inputs["options"]
    sparse = dict(
        inputs["attention"],
        cache_bindings=cache,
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
    pool_offset = binding.next_global_offset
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
    binding.next_global_offset = (pool_offset + main["pool"]["nbytes"] + 63) // 64 * 64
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
    binding.outputs["candidate_records"] = tuple(selected.output_addresses["candidate_blocks"][g[0]] for g in LI_GROUPS)
    binding.outputs["provenance"] = inputs.get("incoming", {}).get("provenance", [])
    return binding
