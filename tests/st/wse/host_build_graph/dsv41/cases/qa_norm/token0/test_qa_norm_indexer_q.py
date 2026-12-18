# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run the source's ten QA producers and sixteen-owner Q application on Simpler."""

import numpy as np
import pytest
from simpler import WorkerSpec
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.q.runner import compare_exact
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.operators.mla_prolog.program import qr_source
from tests.st.wse.host_build_graph.dsv41.operators.q import program as q
from tests.st.wse.host_build_graph.dsv41.operators.qa_norm import program as qa_norm
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]
Q_FIELDS = (
    "header",
    "tasks",
    "qb_weights",
    "qb_scales",
    "sine",
    "cosine",
    "hadamard",
    "source",
    "destination",
    "records",
)


def check_corruptions(case, views):
    # Source check_negative.py probes the same view offsets after readback.
    for name, index, offset in (
        ("producer_qa", 0, 0),
        ("producer_gamma", 0, 0),
        ("producer_payload", 0, 0),
        ("producer_payload", 9, 127),
        ("producer_scale", 0, 0),
        ("producer_scale", 9, 3),
        ("qb_input_payload", 0, 0),
        ("qb_input_scale", 1, 39),
        ("records", 12, 64),
        ("records", 13, 0),
        ("source", 0, 64),
    ):
        corrupted = views[name].copy()
        corrupted[index, 0, offset] ^= 1
        damaged_views = dict(views, **{name: corrupted})
        with pytest.raises(AssertionError, match="Mismatched elements"):
            application.example(case, lambda _inputs: damaged_views, compare_exact)


@pytest.mark.parametrize("case", application.cases)
def test_qa_norm_indexer_q(request, case, tmp_path, st_platform, st_device_ids):
    with Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    ) as worker:
        qa_handles = qa_norm.register(worker, st_platform, counts=(2, 3), build_dir=tmp_path / "qa-build")
        compiled_q = q.build(st_platform, build_dir=tmp_path / "q-build")
        compiled_exchange = exchange.build(st_platform, build_dir=tmp_path / "exchange-build")
        worker.init()
        actual = {}

        def run(inputs):
            qa = qa_norm.deploy(
                worker,
                {"qa": inputs["producer_qa"], "gamma": inputs["producer_gamma"]},
                device_ids=st_device_ids,
                token_count=1,
            )
            config = CallConfig()
            config.enable_chip_swimlane = requested_chip_level(request)
            config.output_prefix = str(tmp_path / "qa")
            assert len(qa.arenas) == 10
            outputs = qa.output_endpoints
            with pytest.raises(KeyError, match=r"Core counts \[2\]"):
                qa.launch(None, {3: qa_handles[3]}, config)
            ready = qa_norm.launch(worker, qa_handles, qa, config)
            source = qr_source(outputs["qr_codes"], outputs["qr_scales"], ready)
            binding = q.prepare(worker, dict(inputs, qr_source=source), device_ids=st_device_ids)
            q_handles = compiled_q.register(worker, binding.counts)
            exchange_handles = compiled_exchange.register(
                worker, set.union(*(plan.counts for plan in binding.gathers)), kernel_id=inputs["gather_kernel_id"]
            )
            q_config = CallConfig()
            q_config.enable_chip_swimlane = requested_chip_level(request)
            q_config.output_prefix = str(tmp_path / "indexer")
            worker.submit(
                lambda orch, _args, _config: binding.launch(orch, q_handles, exchange_handles, q_config)
            ).wait(timeout=1800)

            gather = binding.gathers[0]
            assert gather.members == 16 and len(gather.region_binding.regions) == 20
            # Both same-device and published shards must reach each QB input.
            for _, _, destination, transfers in gather.receivers:
                if not transfers:
                    continue
                sources = {member for member, _, _, _ in transfers}
                paths = {
                    region.endpoint.device_id == destination.device_id
                    for region in gather.region_binding.regions
                    if region.member in sources
                }
                assert paths == {True, False}
            actual.update(
                {
                    name: np.stack(
                        [
                            read(worker, binding.fields[owner, name], "u1", (1, -1))
                            for owner in range(inputs["resident_cores"])
                        ]
                    )
                    for name in Q_FIELDS
                }
            )
            for name, offset, width in (("qb_input_payload", 64, 1280), ("qb_input_scale", 64 + 64 * 1280, 40)):
                actual[name] = np.stack(
                    [
                        read(worker, binding.fields[owner, "destination"].slice(offset, width), "u1", (1, width))
                        for owner in (10, 11)
                    ]
                )
            qa_fields = {
                "producer_qa": qa.input_endpoints["qa"],
                "producer_gamma": qa.input_endpoints["gamma"],
                "producer_payload": outputs["qr_codes"],
                "producer_scale": outputs["qr_scales"],
            }
            for name, shards in qa_fields.items():
                actual[name] = np.stack([read(worker, shard, "u1", (1, -1)) for shard in shards.values()])
            return actual

        application.example(case, run, compare_exact)
        check_corruptions(case, actual)
