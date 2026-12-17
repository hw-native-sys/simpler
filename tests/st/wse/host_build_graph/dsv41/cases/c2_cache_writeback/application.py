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

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import verify_full_scan
from tests.st.wse.host_build_graph.dsv41.common import c1_cache, indexer_qw, tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.deployment import require_die
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.common.index_cache_binding import index_target_spans
from tests.st.wse.host_build_graph.dsv41.common.indexer_build import add_qw
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import Region
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as compressor
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k
from tests.st.wse.host_build_graph.dsv41.operators.retrieval import program as retrieval
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import RetrievalMode
from tests.st.wse.host_build_graph.dsv41.operators.retrieval.kernels.orchestration.deploy import deploy as retrieve

from . import golden

INTERFACE_VERSION = 2
cases = ("single_page", "cross_page_two_batches", "key_midpoints", "scan_top512", "delayed_index_writer")
final_checks = {"selection": golden.check_selection}

CACHE_OWNERS = (2, 5, 18, 26, 44, 65, 89, 110)
PROBE_BLOCK = 114


def _named_config(config, name):
    selected = CallConfig()
    for field in (
        "enable_chip_swimlane",
        "enable_core_swimlane",
        "core_swimlane_ring_size_mib",
        "enable_dep_gen",
        "enable_dump_args",
        "enable_pmu",
        "enable_scope_stats",
    ):
        setattr(selected, field, getattr(config, field))
    if config.output_prefix:
        selected.output_prefix = str(Path(config.output_prefix) / name)
    return selected


def read_latest(
    worker, index, pos, memories, *, global_offset, workspace_offset, scope_owners, device_ids=(0, 1, 2, 3)
):
    spans = index_target_spans(worker, index, pos, 1)[0]
    regions, data = [], []
    for replica, owner in enumerate(index["split_k"]["owners"]):
        for field, endpoint in enumerate(spans[4 * replica : 4 * (replica + 1)]):
            offset = endpoint.address.base - memories[endpoint.child].get_base_addr(coreid=endpoint.core).base
            regions.append(Region(owner, offset, endpoint))
            target = replica * 136 + (0, 64, 68, 132)[field]
            data.append((owner, offset, target, endpoint.nbytes))
    receivers = []
    for block, owner in enumerate(scope_owners):
        child, core = divmod(owner, 30)
        address = memories[child].get_base_addr(coreid=core) + workspace_offset
        extent = 16 * 68 if block == PROBE_BLOCK else 64
        endpoint = tensor_transfer.Endpoint(address, extent, child, core, device_ids[child])
        receivers.append((block, endpoint, endpoint, data if block == PROBE_BLOCK else ()))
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


def build_spec(platform, work, *, pin=None, k_postprocess="single_pe_sram"):
    return dict(
        compressor=compressor.build(platform, build_dir=work / "build-compressor", pto_isa_root=pin),
        indexer=add_qw(
            platform, with_k=True, k_postprocess=k_postprocess, build_dir=work / "build-indexer", pto_isa_root=pin
        ),
        scan=retrieval.build_program(work / "build-retrieval", pto_isa_root=pin),
    )


def _scan(worker, inputs, programs, work, memories, main, index, config, scope_owners, *, publish_key=None):
    device_ids = index["split_k"]["device_ids"]
    built = programs["indexer"]
    projection = indexer_qw.prepare(
        worker,
        indexer_qw.make_qw_inputs(inputs["query"], 120),
        built=built,
        scope_owners=scope_owners,
        global_offset=320 * 1024**2,
        device_ids=device_ids,
        build_dir=work / "qw",
    )
    reg = projection.register(built, build_dir=work / "qw")
    scan, delivery = indexer_qw.prepare_scan(
        worker, projection, memories, device_ids=device_ids, global_offset=projection.next_global_offset
    )
    delivery_handles = built.exchange.register(worker, delivery.counts, kernel_id=indexer_qw.QW_IDS["gather"])
    consumer = retrieve(
        worker,
        dict(
            scan, main_cache=main, index_cache=index, start=inputs["batches"][0]["start"], ratio=2, observe_scores=True
        ),
        mode=RetrievalMode.C2,
        device_ids=device_ids,
        workspace_offset=40 * 1024**2,
        global_offset=delivery.next_global_offset,
    )
    handles = programs["scan"].register(worker, consumer)

    projection_config = _named_config(config, "scan")
    scan_config = _named_config(config, "retrieve") if publish_key is not None else projection_config

    def launch(orch, _args, _config):
        ready = projection.launch_into(orch, reg, projection_config)
        inputs_ready = delivery.launch(orch, delivery_handles, projection_config, dependencies=ready)
        if publish_key is not None:
            # This single Run orders Scan by the final cache writes, including both codes and scales.
            inputs_ready = publish_key(orch, inputs_ready)
        consumer.launch(orch, handles, scan_config, dependencies=inputs_ready)

    completion = worker.submit(launch)
    reg.retire(completion)
    outputs = dict(
        scan_q=dict(endpoints=indexer_qw.local_scan_q(scan["scan_q"]), dtype="u1", shape=(1, 2176)),
        scan_weights=dict(endpoints=indexer_qw.local_scan_weights(scan["scan_weights"]), dtype="bf16", shape=(1, 32)),
        selected_positions=consumer.output_addresses["selected_positions"],
        scan_scores=consumer.output_addresses["scan_scores"],
    )
    return outputs, dict(
        query_gathers=len(projection.q_binding.gathers),
        delivery_members=delivery.members,
        retrieval=verify_full_scan(worker, consumer),
    )


def _latent_source(producer, completion, owners):
    """Preserve the compressor's actual SRAM slices in the enclosing scope's owner order."""
    latent = producer.resident_outputs(completion)["latent_k64"]
    return dict(
        latent,
        owners=owners,
        **{
            name: {owner: latent[name][member] for owner, member in zip(owners, latent["owners"], strict=True)}
            for name in ("addresses", "endpoints")
        },
    )


def deploy(worker, inputs, *, programs, work, pin=None, config=None, device_ids=(0, 1, 2, 3), scope_owners=None):
    """Execute source producer order and return resident outputs with protocol plans."""
    work = Path(work)
    config = CallConfig() if config is None else config
    device_ids = tuple(device_ids)
    scope_owners = tuple(range(120)) if scope_owners is None else tuple(scope_owners)
    if (
        len(scope_owners) != 120
        or any(type(o) is not int for o in scope_owners)
        or set(scope_owners) != set(range(120))
    ):
        raise ValueError("C2 writeback requires a permutation of all 120 owners")
    # The 80-Core compressor uses 20 dense slots per Device. Rank selects the K64 columns.
    slots = {owner: slot for slot, owner in enumerate(sorted(scope_owners[:80]))}
    members = tuple(slots[owner] for owner in scope_owners[:80])
    memories = require_die(worker, device_ids)
    comp_entry = programs["compressor"].register(worker)
    built = programs["indexer"]
    k_handles = built.k.register(worker, (8,), kernel_id=indexer_qw.KERNEL_IDS["k"])
    main = c1_cache.bind_main_cache(
        worker,
        inputs["pool"],
        inputs["main"],
        owners=tuple(range(4)),
        owner_placement={block: (slot % 4, slot // 4) for block, slot in enumerate(members[:4])},
        offset=0,
        page_offset=1536 * 1024,
        device_ids=device_ids,
    )
    offsets = dict(
        split_k=1024 * 1024, split_s=1100000, combined_k=1200000, split_pages=1300000, combined_pages=1304096
    )
    owners = tuple(range(8)) if "query" in inputs else CACHE_OWNERS
    index = c1_cache.bind_index_cache(
        worker,
        inputs["split"],
        inputs["combined"],
        owners=owners,
        offsets=offsets,
        history=(inputs["keys"], inputs["scales"]),
        owner_placement={block: divmod(scope_owners[block], 30) for block in owners},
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
                members=members,
                arena_offset=8 * 1024 * 1024,
                global_offset=4 * 1024 * 1024,
                build_dir=work / "build-first-transfer",
                pto_isa_root=pin,
                device_ids=device_ids,
            )
            done = initial.launch(comp_entry, config=_named_config(config, "first_latent"))
            done.wait(timeout=600)
            latents.append(_latent_source(initial, done, scope_owners[:8]))
        produced = compressor.prepare(
            worker,
            compressed,
            members=members,
            arena_offset=16 * 1024 * 1024,
            global_offset=64 * 1024 * 1024,
            build_dir=work / "build-compressor-transfer",
            pto_isa_root=pin,
            device_ids=device_ids,
        )
        done = produced.launch(comp_entry, config=_named_config(config, "compressor"))
        done.wait(timeout=600)
        latents.append(_latent_source(produced, done, scope_owners[:8]))
    outputs, runs = {}, []
    delay = inputs.get("publish_delay_iters", 0)
    if delay and (len(batches) != 1 or "query" not in inputs):
        raise ValueError("delayed_index_writer expects a single batch with a query")
    scan_report = None

    def scan(publish_key=None):
        scan_outputs, report = _scan(
            worker,
            inputs,
            programs,
            work,
            memories,
            main,
            index,
            config,
            scope_owners,
            publish_key=publish_key,
        )
        outputs.update(scan_outputs)
        return report

    k_members = tuple(scope_owners[b] for b in inputs.get("k_members", range(8)))
    for batch, data in enumerate(batches):
        key_inputs = k.index_key_arguments(
            (*inputs["key_parameters"], data["rotation"]), indexer_qw.index_transform_operand({}), rows=4
        )
        if latents:
            key_inputs["latent_k64"] = latents[batch]
        else:
            key_inputs["x"] = indexer_qw.bf16(inputs["latent"])
        key = k.prepare(
            worker,
            dict(
                key_inputs,
                index_cache=index,
                start=data["start"] // 2,
                kernel_id=indexer_qw.KERNEL_IDS["k"],
                gather_kernel_id=indexer_qw.QW_IDS["gather"],
                observe_input=True,
                k_members=k_members,
                k_owner=scope_owners[inputs["k_owner"]] if "k_owner" in inputs else k_members[0],
                publish_delay_iters=delay,
            ),
            memories=memories,
            placement=inputs.get("k_placement"),
            workspace_offset=batch * 256 * 1024,
            global_offset=(128 + batch * 64) * 1024**2,
            device_ids=device_ids,
        )
        delivery, writeback = key.register_transport(worker, build_dir=work / "build-index-transfer", pto_isa_root=pin)

        def publish_key(orch, dependencies):
            return key.launch(
                orch,
                k_handles,
                _named_config(config, f"batch_{batch}/prepare"),
                dependencies=dependencies,
                delivery_handles=delivery,
                writeback_handles=writeback,
            )

        if delay:
            scan_report = scan(publish_key)
        else:
            worker.submit(lambda orch, _args, _config: publish_key(orch, ())).wait(timeout=600)
        outputs[f"records_{batch}"] = dict(endpoints=(key.outputs["records"],), dtype="u1", shape=(4, 68))
        outputs[f"k_input_{batch}"] = dict(endpoints=key.outputs["input_k64"], dtype="bf16", shape=(128, 64))
        if not latents:
            outputs[f"key_rope_{batch}"] = dict(endpoints=(key.outputs["rope"],), dtype="bf16", shape=(4, 128))
        plan, probe = read_latest(
            worker,
            index,
            data["start"] // 2 + 3,
            memories,
            scope_owners=scope_owners,
            global_offset=(256 + batch * 16) * 1024 * 1024,
            workspace_offset=3 * 512 * 1024 + 65536 + batch * 65536,
            device_ids=device_ids,
        )
        handles = built.exchange.register(worker, plan.counts)

        def consume(orch, _args, _config):
            plan.launch(orch, handles, _named_config(config, f"batch_{batch}/read_latest"))

        worker.submit(consume).wait(timeout=600)
        outputs[f"latest_{batch}"] = dict(
            owners=(scope_owners[PROBE_BLOCK],), endpoints=(probe,), dtype="u1", shape=(16, 68)
        )
        runs.append(dict(batch=batch, index=key, latest=plan))
    outputs.update(c1_cache.cache_outputs(main, index, page_tables=False))
    outputs["compressed_pool"] = dict(outputs["compressed_pool"], owners=(0,))
    if "query" in inputs and not delay:
        scan_report = scan()
    return outputs, runs, scan_report


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected, exact=True)
    if "query" in inputs:
        errors, count = final_checks["selection"](
            case, {name: actual[name] for name in ("selected_positions", "scan_scores")}
        )
        if errors or not count:
            raise AssertionError(errors or "missing selection observations")
