# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the original whole-chain case on the caller's serialized WSE resource."""

import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.layer_outputs import measure_owner
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25 import context_1k
from tests.st.wse.host_build_graph.dsv41.cases.multilayers.l20_l24_l25.runner import (
    run_with_worker,
    selection_source,
    verify_selection,
)
from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.deployment import LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.layers.l20_c1_full import program as l20
from tests.st.wse.host_build_graph.dsv41.layers.l24_c1_reindex import program as l24
from tests.st.wse.host_build_graph.dsv41.layers.l25_c1_reuse import program as l25
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25 import program
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25.kernels.orchestration import layout
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def check_history(inputs, expected):
    for sample in inputs.values():
        assert sample.options["index_start"] == 1016
        assert sample.attention["pool"].shape == (1024, 320)
        split, combined, *_, keys, scales = sample.index["history"]
        assert (keys.shape, scales.shape) == ((1016, 64), (1016, 4))
        for pages in (sample.attention["table"], split, combined):
            np.testing.assert_array_equal(np.sort(pages), np.arange(8))
        slots = np.fromfile(Path(sample.options["cache_capture"]) / "slots.bin", "<u4")
        for token, row in enumerate(sample.attention["visible"]):
            np.testing.assert_array_equal(row, np.arange(889 + token, 1017 + token) % 256)
            np.testing.assert_array_equal(row[-(token + 1) :], slots[: token + 1])

    blocks = expected["l20_candidate_blocks"].view("<i4")[:, 0]
    assert np.all(blocks[:, 0] == 128)
    np.testing.assert_array_equal(blocks[:, 1:129], np.tile(np.arange(128), (8, 1)))
    assert np.all(blocks[:, 129:] == -1)
    selections = []
    for layer in (20, 24):
        rows = expected[f"l{layer}_selected_positions"].view("<i4")[:, 0]
        for token, row in enumerate(rows):
            assert row[0] == 512 and len(set(row[1:])) == 512
            assert np.all((row[1:] >= 0) & (row[1:] < 1017 + token))
        selections.append([set(row[1:]) for row in rows])
    assert selections[0] != selections[1]


def check_misbound_source(chain):
    worker = chain.worker
    assert chain.completion.finalized
    peer = selection_source(worker, chain.layers[24].stages["reindex"].arenas[0, 1])
    key = (0, 0, 0)
    earlier = chain.layers[20].outputs["selection_fa"]
    latest = chain.layers[24].outputs["selection_fa"]
    # The shared batch keeps the real directory immutable through the final read.
    with pytest.raises(ValueError, match="overlaps retained"):
        upload(worker, peer.address, int(earlier[key].address.base).to_bytes(8, "little"))
    # Reverse the expected producer labels while reading the original device pointer.
    first, second = earlier[key], latest[key]
    with (
        patch.dict(earlier, {key: second}),
        patch.dict(latest, {key: first}),
        pytest.raises(AssertionError, match="wrong L24 selection source"),
    ):
        verify_selection(chain, 0, 1)
    verify_selection(chain, 0, 1)


def _check_release(chain):
    worker = chain.worker
    proof = chain.layers[20].candidate_publication
    regions = (*proof.held.regions, *proof.selection.held.regions, *proof.page_owner.regions)
    assert worker._fixed_allocations
    chain.close()
    assert not worker._fixed_allocations
    storage.preflight(worker, regions)
    for owner in (proof.held, proof.selection.held):
        assert storage.publication(worker, owner.regions[0].starts[0]) is None
        with pytest.raises(ValueError, match="no longer live"):
            owner.require_published(worker)


def _check_failed_preparation(chain, inputs, work):
    """A malformed L25 Combine input must not launch or leave earlier layers resident."""
    worker = chain.worker
    malformed = replace(inputs[25], remote_expert_outputs=inputs[25].remote_expert_outputs[:, :2])
    with (
        patch.object(worker, "submit", side_effect=AssertionError("partial chain reached submission")),
        pytest.raises(ValueError, match="Combine requires remote expert outputs"),
    ):
        program.deploy(
            worker,
            {**inputs, 25: malformed},
            built={n: layer.built for n, layer in chain.layers.items()},
            build_dir=work / "rejected",
            device_ids=chain.device_ids,
        )
    assert not worker._fixed_allocations and not storage.quarantined(worker)
    proof = chain.layers[20].candidate_publication
    storage.preflight(worker, (*proof.held.regions, *proof.selection.held.regions, *proof.page_owner.regions))


def _check_candidates(producer, consumer, inputs, foreign):
    worker = producer.worker
    incoming = consumer.resident_inputs
    rows = incoming["cand_pool"]
    last = LI_GROUPS[0][-1]
    proof = producer.candidate_publication
    scan = producer.stages["retrieve"]
    proof.check_plan(scan)
    with (
        patch.dict(scan.outputs["cand_pool"], {last: replace(rows[last], nbytes=rows[last].nbytes - 4)}),
        pytest.raises(ValueError, match="ordered root"),
    ):
        proof.check_plan(scan)
    with (
        patch.object(worker, "copy_to", side_effect=AssertionError("candidate conflict reached upload")),
        patch.object(worker, "submit", side_effect=AssertionError("candidate conflict reached submit")),
    ):
        for ids in ((), (0,), (1,), (0, 1), (1, 0)):
            header = np.full(2049, -1, "<i4")
            header[0] = len(ids)
            header[1 : 1 + len(ids)] = ids
            with pytest.raises(ValueError, match="overlaps retained"):
                upload(worker, rows[last].address, header.tobytes())
        mixed = dict(rows)
        mixed[last] = replace(rows[last])
        for bad, reason in (
            (dict(cand_pool=mixed), "successful ordered publication"),
            (dict(completion=foreign), "successful ordered publication"),
            (dict(completion=None), "actual native whole-run completion"),
        ):
            with pytest.raises(ValueError, match=reason):
                l24.deploy(
                    worker,
                    dict(vars(inputs), incoming=dict(incoming, **bad)),
                    built=consumer.built,
                    build_dir=consumer.build_dir,
                    device_ids=producer.device_ids,
                )
    proof.verify(
        worker,
        producer.device_ids,
        dict(incoming, start=inputs.options["index_start"], ratio=inputs.options["index_ratio"]),
    )


def _check_page_and_selection_lifetime(chain, inputs, foreign):
    worker = chain.worker
    published = chain.layers[20].candidate_publication
    producer, consumer = chain.layers[24], chain.layers[25]
    prior, incoming = producer.resident_inputs, consumer.resident_inputs
    key = 7, 1, 4
    pages = prior["page_bindings"]
    selection = incoming["selection_fa"]
    changed = dict(pages)
    page_key = next(key for key in pages if key[0] == 7 and key[2] == 1)
    changed[page_key] = replace(pages[page_key])
    with (
        patch.object(worker, "copy_to", side_effect=AssertionError("unexpected C1 upload")),
        patch.object(worker, "submit", side_effect=AssertionError("unexpected C1 submission")),
    ):
        full_table = chain.layers[20].outputs["main_cache"]["pages"]["endpoints"][7]
        assert len(pages) == 32 and full_table.nbytes == pages[page_key].nbytes == 32
        for row in (range(8), range(7, -1, -1)):
            payload = np.asarray(row, "<u4").tobytes()
            with pytest.raises(ValueError, match="overlaps retained"):
                upload(worker, full_table.address, payload)
            with pytest.raises(ValueError, match="overlaps retained"):
                upload(worker, pages[page_key].address, payload)
            with pytest.raises(ValueError, match="exceeds its original fixed backing"):
                upload(worker, pages[page_key].address, payload + bytes(4))
        with pytest.raises(ValueError, match="overlaps retained"):
            upload(worker, selection[key].address, bytes(2052))
        with pytest.raises(ValueError, match="external page bindings"):
            l24.deploy(
                worker,
                dict(vars(inputs[24]), incoming=dict(prior, page_bindings=changed)),
                built=producer.built,
                build_dir=producer.build_dir,
                device_ids=producer.device_ids,
            )
        replaced = dict(selection)
        replaced[key] = replace(selection[key])
        for bad, reason in (
            (dict(page_bindings=changed), "external page bindings"),
            (dict(selection_fa=replaced), "completed L24 publication"),
            (dict(completion=foreign), "completed L24 publication"),
            (dict(completion=None), "actual native whole-run completion"),
        ):
            with pytest.raises(ValueError, match=reason):
                l25.deploy(
                    worker,
                    dict(vars(inputs[25]), incoming=dict(incoming, **bad)),
                    built=consumer.built,
                    build_dir=consumer.build_dir,
                    device_ids=consumer.device_ids,
                )
    published.selection.verify(worker, producer.device_ids, incoming)


def test_l20_l24_l25(request, wse_layer_worker, st_device_ids):
    work = Path(os.environ["DSV41_MULTI_WORK"]) / "l20_l24_l25"
    with run_with_worker(
        wse_layer_worker,
        "l20_l24_l25",
        work,
        chip_level=requested_chip_level(request),
        pto_isa_root=None,
        device_ids=st_device_ids,
    ) as (chain, inputs, expected):
        check_history(inputs, expected)
        # An invalid replacement must leave the original chain readable by all three layers.
        live = set(wse_layer_worker._fixed_allocations)
        end = wse_layer_worker.device_memory(worker_id=0).get_base_addr(memory="global").nbytes
        invalid = replace(inputs[20], attention=dict(inputs[20].attention, pool_offset=end))
        with pytest.raises(ValueError, match="exceeds a selected home GM window"):
            program.deploy(
                wse_layer_worker,
                {**inputs, 20: invalid},
                built={n: layer.built for n, layer in chain.layers.items()},
                build_dir=work / "rejected_pool",
                device_ids=chain.device_ids,
            )
        assert set(wse_layer_worker._fixed_allocations) == live
        _check_controls(chain, inputs)
        _check_release(chain)
        _check_failed_preparation(chain, inputs, work)


def _check_controls(chain, inputs):
    producer, consumer = chain.layers[20], chain.layers[24]
    check_misbound_source(chain)
    # Every layer shares the same successful completion. A host-only control supplies an unrelated one.
    handle = chain.worker.register(lambda *_: None, kind="orch")
    try:
        foreign = chain.worker.submit(handle)
        foreign.wait(timeout=1200)
    finally:
        chain.worker.unregister(handle)
    assert foreign.finalized and foreign is not chain.completion
    _check_candidates(producer, consumer, inputs[24], foreign)
    _check_page_and_selection_lifetime(chain, inputs, foreign)
    assert consumer.resident_inputs["index_cache_basis"] == producer.layer_contract["index_cache_basis"]
    options = dict(inputs[20].options)
    del options["index_history_basis"]
    with pytest.raises(ValueError, match="index K history"):
        l20.deploy(
            chain.worker,
            dict(vars(inputs[20]), options=options),
            built=producer.built,
            build_dir=producer.build_dir,
            device_ids=chain.device_ids,
        )
    changed = dict(inputs[24].options, li_hadamard_transpose=np.zeros((128, 128), "<u2"))
    with pytest.raises(ValueError, match="index K history"):
        l24.deploy(
            chain.worker,
            dict(vars(inputs[24]), options=changed, incoming=consumer.resident_inputs),
            built=consumer.built,
            build_dir=consumer.build_dir,
            device_ids=chain.device_ids,
        )

    zeros = np.zeros((1, 1), dtype=np.float32)
    for atol, rtol in ((0.002, 0.016), (1e-5, 1e-4)):
        assert measure_owner(zeros, zeros, atol=atol, rtol=rtol, max_nrms=0.008)["passed"]
        for difference in (1e-16, np.inf, np.nan):
            changed = np.full_like(zeros, difference)
            assert not measure_owner(changed, zeros, atol=atol, rtol=rtol, max_nrms=0.008)["passed"]


def test_remapped_multilayer_outputs(request, wse_layer_worker, st_device_ids):
    placements = {
        layer: {
            "wo_projection": tuple(tuple((layer + child + 7 * b) % 30 for b in range(20)) for child in range(4)),
            "gate": tuple(tuple((layer + child + 7 * b) % 30 for b in range(30)) for child in range(4)),
            "ffn": tuple(tuple((layer + child - b) % 30 for b in range(30)) for child in range(4)),
        }
        for layer in (20, 24, 25)
    }
    with run_with_worker(
        wse_layer_worker,
        "l20_l24_l25",
        Path(os.environ["DSV41_MULTI_WORK"]) / "remapped",
        device_ids=st_device_ids,
        chip_level=requested_chip_level(request),
        stage_placements=placements,
    ) as (chain, _, _):
        for layer, rows in placements.items():
            stages = chain.layers[layer].stages
            for child in range(4):
                assert (
                    tuple(core for c, core in stages["wo_projection"]["placement"] if c == child)
                    == rows["wo_projection"][child]
                )
                for stage in ("gate", "ffn"):
                    owners = stages[stage]["owners"]
                    assert tuple(owner % 30 for owner in owners if owner // 30 == child) == rows[stage][child]
        _check_release(chain)


def test_rejected_sram_plan_releases_chain(wse_layer_worker, st_device_ids, tmp_path):
    worker = wse_layer_worker
    initial = set(worker._fixed_allocations)
    inputs = context_1k.make_inputs("l20_l24_l25")
    _, remote = context_1k.evaluate_chain(inputs)
    inputs = {i: replace(sample, remote_expert_outputs=remote[i]) for i, sample in inputs.items()}
    built = program.build(build_dir=tmp_path)
    with (
        patch.object(layout, "CODE_OFFSET", 0),
        patch.object(worker, "submit", side_effect=AssertionError("invalid SRAM plan reached launch")),
        pytest.raises(ValueError, match="exceeds the application boundary"),
    ):
        program.deploy(worker, inputs, built=built, build_dir=tmp_path, device_ids=st_device_ids)
    assert set(worker._fixed_allocations) == initial
