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
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_projection
from tests.st.wse.host_build_graph.dsv41.cases.q.runner import compare_exact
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
        compiled_q = q.build(st_platform, build_dir=tmp_path / "q-build", with_qa=True)
        worker.init()
        actual = {}

        def run(inputs):
            binding = q.prepare(
                worker,
                inputs,
                qa_inputs={"qa": inputs["producer_qa"], "gamma": inputs["producer_gamma"]},
                device_ids=st_device_ids,
                token_count=1,
            )
            config = CallConfig()
            config.enable_chip_swimlane = requested_chip_level(request)
            config.enable_dep_gen = True
            config.output_prefix = str(tmp_path / "indexer")
            qa = binding.qa
            assert len(qa.arenas) == 10
            outputs = qa.output_endpoints
            with pytest.raises(KeyError, match=r"Core counts \[2\]"):
                qa_norm.invoke(None, {3: qa_handles[3]}, qa, config)
            registration = compiled_q.register(binding)
            completion = registration.launch(binding, config)
            registration.wait(completion, timeout=1800)
            check_projection(config.output_prefix, st_device_ids, binding=binding, entry=registration.handle)
            registration.retire(completion)
            gather = binding.transfers[0]
            assert gather.members == 16
            assert len(gather.transfers) == 40
            for owner in (10, 11):
                receptor = binding.fields[owner, "destination"]
                sources = [
                    src for src, dst in gather.transfers if (dst.child, dst.core) == (receptor.child, receptor.core)
                ]
                assert len(sources) == 20 and len({e.address.base for e in sources}) == 20
                assert {e.device_id == receptor.device_id for e in sources} == {True, False}
                assert [(src.address.base, src.nbytes) for src in sources] == [
                    (outputs[name][rank].address.base, outputs[name][rank].nbytes)
                    for rank in range(10)
                    for name in ("qr_codes", "qr_scales")
                ]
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
            binding.batch.close()
            return actual

        application.example(case, run, compare_exact)
        check_corruptions(case, actual)
        worker.unregister(qa_handles[3])
