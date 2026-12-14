# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise both C1 writers and immediately read each published index replica."""

from pathlib import Path

from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.common import c1_cache, peer_binding, tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program as compressor
from tests.st.wse.host_build_graph.dsv41.operators.c1_index_qw import program as index_qw
from tests.st.wse.host_build_graph.dsv41.operators.k import program as k

from . import golden

INTERFACE_VERSION = 2
cases = ("single_page", "cross_page_two_batches")
CACHE_OWNERS = (2, 5, 18, 26, 44, 65, 89, 110)
PROBE_OWNER = 114
INDEX_OFFSETS = dict(
    split_k=0xC00000, split_s=0xC10000, combined_k=0xC20000, split_pages=0xC30000, combined_pages=0xC30100
)


def build_spec(platform="wsesim", *, build_dir, pto_isa_root=None):
    build_dir = Path(build_dir)
    return dict(
        compressor=compressor.build(platform, build_dir=build_dir / "compressor", pto_isa_root=pto_isa_root),
        k=k.build(platform, build_dir=build_dir / "k", pto_isa_root=pto_isa_root),
        index_qw=index_qw.build(platform, build_dir=build_dir / "index_qw", pto_isa_root=pto_isa_root),
        exchange=exchange.build(platform, build_dir=build_dir / "exchange", pto_isa_root=pto_isa_root),
        transfer=tensor_transfer.build(platform, build_dir=build_dir / "transfer", pto_isa_root=pto_isa_root),
    )


def read_latest(worker, index, pos, memories, *, global_offset, workspace_offset, device_ids=(0, 1, 2, 3)):
    child, core = PROBE_OWNER % 4, PROBE_OWNER // 4
    result = tensor_transfer.Endpoint(
        memories[child].get_base_addr(coreid=core) + workspace_offset, 16 * 68, child, core, device_ids[child]
    )
    split = 128 * int(index["split_table"][pos // 128]) + pos % 128
    combined = 128 * int(index["combined_table"][pos // 128]) + pos % 128
    regions = [
        peer_binding.Region(owner, INDEX_OFFSETS[name], index[name]["endpoints"][owner])
        for name in ("split_k", "split_s", "combined_k")
        for owner in CACHE_OWNERS
    ]
    transfers = []
    for rank, owner in enumerate(CACHE_OWNERS):
        dst = rank * 136
        block, row = divmod(combined, 8)
        transfers.extend(
            (
                (owner, INDEX_OFFSETS["split_k"] + 64 * split, dst, 64),
                (owner, INDEX_OFFSETS["split_s"] + 4 * split, dst + 64, 4),
                (owner, INDEX_OFFSETS["combined_k"] + 544 * block + 64 * row, dst + 68, 64),
                (owner, INDEX_OFFSETS["combined_k"] + 544 * block + 512 + 4 * row, dst + 132, 4),
            )
        )
    receivers = []
    for owner in range(120):
        endpoint = (
            result
            if owner == PROBE_OWNER
            else tensor_transfer.Endpoint(
                memories[owner % 4].get_base_addr(coreid=owner // 4) + workspace_offset,
                16 * 68,
                owner % 4,
                owner // 4,
                device_ids[owner % 4],
            )
        )
        receivers.append((owner, endpoint, endpoint, transfers if owner == PROBE_OWNER else []))
    plan = exchange.prepare_regions(
        worker, regions, receivers, memories, members=120, device_ids=device_ids, global_offset=global_offset
    )
    return result, plan


def deploy_cache_chain(worker, inputs, programs, *, work, pto_isa_root=None, capture=False, device_ids=(0, 1, 2, 3)):
    work = Path(work)
    memories = tuple(worker.device_memory(worker_id=child) for child in range(4))
    main = c1_cache.bind_main_cache(
        worker,
        inputs["pool"],
        inputs["main"],
        owners=range(8),
        offset=0x100000,
        page_offset=0xC30200,
        device_ids=device_ids,
    )
    index = c1_cache.bind_index_cache(
        worker,
        inputs["split"],
        inputs["combined"],
        owners=CACHE_OWNERS,
        offsets=INDEX_OFFSETS,
        history=(inputs["keys"], inputs["scales"]),
        device_ids=device_ids,
    )
    outputs = c1_cache.cache_outputs(main, index, page_tables=False)
    compressor_entry = programs["compressor"].register(worker)
    k_handles = programs["k"].register(worker, (8,))
    index_entry = worker.register(programs["index_qw"])
    for batch, data in enumerate(inputs["batches"]):
        batch_work = work / f"batch_{batch}"
        batch_work.mkdir(parents=True, exist_ok=True)
        config = CallConfig()
        config.enable_chip_swimlane = 2 if capture else 0
        config.output_prefix = str(batch_work / "capture")
        produced = compressor.prepare(
            worker,
            dict(data, wk=inputs["wk"], gamma=inputs["gamma"], main_cache=main),
            arena_offset=batch * 0x40000,
            global_offset=0x1000000,
            build_dir=batch_work / "compressor-transfer",
            pto_isa_root=pto_isa_root,
            device_ids=device_ids,
        )
        completion = produced.launch(compressor_entry, config=config)
        resident = produced.resident_outputs(completion)
        arguments = dict(
            inputs["k"],
            latent_source=resident["k_source"],
            index_cache=index,
            start=data["start"],
            k_members=(7, 9, 14, 3, 20, 25, 28, 31),
            k_owner=3,
        )
        if batch == 0:
            try:
                k.prepare(worker, arguments, device_ids=device_ids)
            except ValueError as error:
                if "overlaps a live resident Endpoint" not in str(error):
                    raise
            else:
                raise AssertionError("K must reject overlapping C1 normalized source before uploading private fields")
        key = k.prepare(worker, arguments, workspace_offset=0x400000 + batch * 0x40000, device_ids=device_ids)
        delivery_handles, writeback_handles = key.register_transport(
            worker, build_dir=batch_work / "k-transport", pto_isa_root=pto_isa_root
        )

        def launch_k(
            orch,
            _args,
            _config,
            key=key,
            config=config,
            delivery_handles=delivery_handles,
            writeback_handles=writeback_handles,
        ):
            return key.launch(
                orch, k_handles, config, delivery_handles=delivery_handles, writeback_handles=writeback_handles
            )

        worker.submit(launch_k).wait(timeout=600)
        latest, reader = read_latest(
            worker,
            index,
            data["start"] + 7,
            memories,
            global_offset=0x70000000,
            workspace_offset=0xF00000 + batch * 2048,
            device_ids=device_ids,
        )
        reader_handles = programs["exchange"].register(worker, reader.counts)

        def launch_reader(orch, _args, _config, reader=reader, reader_handles=reader_handles, config=config):
            return reader.launch(orch, reader_handles, config)

        worker.submit(launch_reader).wait(timeout=600)
        # Replay the deterministic producer to exercise Task 69's public completion fence.
        completion = produced.launch(compressor_entry, config=config)
        resident = produced.resident_outputs(completion)
        baseline = index_qw.prepare_latent(
            worker,
            dict(gamma=inputs["gamma"], latent=resident["compressor_k"]),
            workspace_offset=0x800000 + batch * 0x40000,
            transport_offset=0x80000000,
            device_ids=device_ids,
        )
        index_qw.launch(
            worker, index_entry, baseline, config, build_dir=batch_work / "baseline-transfer", pto_isa_root=pto_isa_root
        ).wait(timeout=600)
        outputs[f"latest_{batch}"] = dict(endpoint=latest, shape=(1, 16, 68))
        outputs[f"normalized_{batch}"] = dict(
            endpoints=[record["endpoint"] for record in resident["k_source"]["row_records"]], shape=(8, 1, 1024)
        )
        outputs[f"baseline_norm_{batch}"] = dict(
            endpoints=list(baseline["outputs"]["normalized"]["endpoints"].values()), shape=(8, 1, 1024)
        )
        outputs[f"records_{batch}"] = dict(endpoint=key.outputs["records"], shape=(1, 8, 68))
        yield (
            outputs,
            dict(
                batch=batch,
                start=data["start"],
                compressor_devices=list(device_ids),
                k_compute_device=device_ids[0],
                k_logical_members=list(key.members),
                k_physical_placement=key.placement,
                cache_owners=list(CACHE_OWNERS),
                reader_members=120,
                reader_owner=PROBE_OWNER,
                delivery=key.delivery.verify(worker),
                writeback=key.writeback.verify(worker),
                reader=reader.verify(worker),
                baseline_producer_waited_by_consumer_prepare=True,
                baseline_delivery=baseline["resident_transfer_plan"].verify(worker),
                source=[
                    dict(
                        owner=record["owner"],
                        device=record["endpoint"].device_id,
                        core=record["endpoint"].core,
                        address=record["endpoint"].address.base,
                    )
                    for record in resident["k_source"]["row_records"]
                ],
            ),
        )
        completion.wait()


def example(case, run, compare):
    inputs = golden.make_inputs(case)
    actual = run(inputs)
    for name, expected in golden.reference(inputs).items():
        compare(actual[name], expected, exact=True)
