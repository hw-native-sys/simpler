# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source C2 cache writeback deployment over native public producer interfaces."""

from pathlib import Path

import numpy as np
from simpler.task_interface import CallConfig

from .....common import c1_cache, tensor_transfer
from .....common.deployment import require_die
from .....common.exchange import native as exchange
from .....common.index_cache_binding import index_target_spans
from .....common.peer_binding import Region
from ....c2_compressor import program as compressor
from .deploy import deploy as prepare_index
from .deploy import launch as launch_index

CACHE_OWNERS = (2, 5, 18, 26, 44, 65, 89, 110)
PROBE_BLOCK = 114


def _named_config(config, name):
    selected = CallConfig()
    for field in (
        "aicpu_thread_num",
        "enable_chip_swimlane",
        "enable_core_swimlane",
        "core_swimlane_ring_size_mib",
        "enable_dep_gen",
        "enable_dump_args",
        "enable_pmu",
        "enable_scope_stats",
        "runtime_env",
    ):
        setattr(selected, field, getattr(config, field))
    if config.output_prefix:
        selected.output_prefix = str(Path(config.output_prefix) / name)
    return selected


def read_latest(worker, index, pos, memories, *, global_offset, workspace_offset, device_ids=(0, 1, 2, 3)):
    spans = index_target_spans(worker, index, pos, 1)[0]
    regions, data = [], []
    for replica, owner in enumerate(index["split_k"]["owners"]):
        for field, endpoint in enumerate(spans[4 * replica : 4 * (replica + 1)]):
            offset = endpoint.address.base - memories[endpoint.child].get_base_addr(coreid=endpoint.core).base
            regions.append(Region(owner, offset, endpoint))
            target = replica * 136 + (0, 64, 68, 132)[field]
            data.append((owner, offset, target, endpoint.nbytes))
    receivers = []
    for owner in range(120):
        child, core = owner % 4, owner // 4
        address = memories[child].get_base_addr(coreid=core) + workspace_offset
        extent = 16 * 68 if owner == PROBE_BLOCK else 64
        endpoint = tensor_transfer.Endpoint(address, extent, child, core, device_ids[child])
        receivers.append((owner, endpoint, endpoint, data if owner == PROBE_BLOCK else ()))
    plan = exchange.prepare_regions(
        worker,
        regions,
        receivers,
        memories,
        members=120,
        global_offset=global_offset,
        local_barriers=True,
        device_ids=device_ids,
    )
    probe = receivers[PROBE_BLOCK][2]
    return plan, probe


def run_cache_writeback(
    worker, inputs, *, comp_entry, idx_entry, gather, work, pin=None, config=None, device_ids=(0, 1, 2, 3)
):
    """Execute source producer order and return resident outputs with protocol plans."""
    work = Path(work)
    config = CallConfig() if config is None else config
    device_ids = tuple(device_ids)
    memories = require_die(worker, device_ids)
    main = c1_cache.bind_main_cache(
        worker,
        inputs["pool"],
        inputs["main"],
        owners=tuple(range(4)),
        offset=0,
        page_offset=1024 * 1024,
        device_ids=device_ids,
    )
    offsets = dict(
        split_k=1024 * 1024, split_s=1100000, combined_k=1200000, split_pages=1300000, combined_pages=1304096
    )
    index = c1_cache.bind_index_cache(
        worker,
        inputs["split"],
        inputs["combined"],
        owners=CACHE_OWNERS,
        offsets=offsets,
        history=(inputs["keys"], inputs["scales"]),
        owner_placement={owner: divmod(owner, 30) for owner in CACHE_OWNERS},
        device_ids=device_ids,
    )
    batches = inputs["batches"]
    latents = []
    if "latent" not in inputs:
        first = dict(inputs["compressor"], x=batches[0]["x"], start=batches[0]["start"])
        compressed = dict(
            first, main_cache=main, main_rotation=np.concatenate([batch["rotation"] for batch in batches])
        )
        if len(batches) == 2:
            compressed["following"] = batches[1]["x"]
            initial = compressor.prepare(
                worker,
                first,
                arena_offset=8 * 1024 * 1024,
                global_offset=4 * 1024 * 1024,
                build_dir=work / "build-first-transfer",
                pto_isa_root=pin,
                device_ids=device_ids,
            )
            done = initial.launch(comp_entry, config=_named_config(config, "first_latent"))
            done.wait(timeout=600)
            latents.append(initial.resident_outputs(done)["latent_k64"])
        produced = compressor.prepare(
            worker,
            compressed,
            arena_offset=16 * 1024 * 1024,
            global_offset=64 * 1024 * 1024,
            build_dir=work / "build-compressor-transfer",
            pto_isa_root=pin,
            device_ids=device_ids,
        )
        done = produced.launch(comp_entry, config=_named_config(config, "compressor"))
        done.wait(timeout=600)
        latents.append(produced.resident_outputs(done)["latent_k64"])
    outputs, runs = {}, []
    for batch, data in enumerate(batches):
        key_inputs = dict(
            inputs["query"],
            index_cache=index,
            start=data["start"],
            key_projection=(*inputs["key_parameters"], data["rotation"]),
        )
        key_inputs["latent_k64" if latents else "latent"] = latents[batch] if latents else inputs["latent"]
        deployment = prepare_index(
            worker,
            key_inputs,
            workspace_offset=batch * 256 * 1024,
            transport_offset=(128 + batch * 64) * 1024 * 1024,
            device_ids=device_ids,
        )
        done = launch_index(
            worker,
            idx_entry,
            deployment,
            _named_config(config, f"batch_{batch}/prepare"),
            build_dir=str(work / "build-index-transfer"),
            pto_isa_root=pin,
        )
        done.wait(timeout=600)
        outputs[f"records_{batch}"] = deployment["outputs"]["key_records"]
        plan, probe = read_latest(
            worker,
            index,
            data["start"] // 2 + 3,
            memories,
            global_offset=(256 + batch * 16) * 1024 * 1024,
            workspace_offset=2 * 1024 * 1024 + batch * 65536,
            device_ids=device_ids,
        )
        handles = gather.register(worker, plan.counts)

        def consume(orch, _args, _config):
            plan.launch(orch, handles, _named_config(config, f"batch_{batch}/read_latest"))

        worker.submit(consume).wait(timeout=600)
        outputs[f"latest_{batch}"] = dict(
            worker=worker,
            memory="sram",
            owners=(PROBE_BLOCK,),
            dtype="u8",
            shape=(16, 68),
            addresses={PROBE_BLOCK: probe.address},
            nbytes=probe.nbytes,
        )
        runs.append(dict(batch=batch, index=deployment, latest=plan))
    outputs.update(c1_cache.cache_outputs(main, index, page_tables=False))
    outputs["compressed_pool"] = dict(outputs["compressed_pool"], owners=(0,))
    return outputs, runs
