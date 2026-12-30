# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original two-case exact validation with fresh bindings on a reused Worker."""

from collections import defaultdict

import numpy as np

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_directory
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read, tensor_endpoint
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.li_chain.deploy import outputs as chain_outputs


def compare(actual, expected, *, exact=False):
    assert exact
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)


def _read_outputs(worker, binding, producer):
    _check_delivery(worker, binding, producer)
    outputs = {}
    formats = dict(
        chain_q_records=("u1", (32, 68)),
        chain_weights=("bf16", (8, 32)),
        k_pipeline_partial=("<f4", (8, 128)),
        k_pipeline_rope=("bf16", (8, 128)),
        k_pipeline_output=("bf16", (8, 128)),
        k_pipeline_records=("u1", (8, 68)),
        bound_qr_payload=("u1", (1, 128)),
        bound_qr_scale=("u1", (1, 4)),
        bound_normalized_x=("bf16", (8, 64)),
        bound_latent_output=("bf16", (8, 512)),
    )
    endpoints = chain_outputs(binding) | (producer.outputs if producer is not None else {})
    for name, endpoints_for_name in endpoints.items():
        dtype, shape = formats[name]
        outputs[name] = np.stack([read(worker, endpoint, dtype, shape) for endpoint in endpoints_for_name])
    return outputs


def _check_exchange(worker, exchange, sources, destinations):
    (args,) = exchange.arguments
    expected = defaultdict(list)
    for record in exchange.transfers:
        expected[record[1].core].append(record)
    active = sorted(expected)
    assert [args.scalar(i) for i in range(7)] == [
        1,
        exchange.group,
        2,
        len(exchange.rows[0]),
        len(sources),
        len(destinations),
        len(active),
    ]
    cores = (*exchange.rows[0], *(ep.core for ep in sources), *(ep.core for ep in destinations), *active)
    positions = b"".join(int(args.scalar(i)).to_bytes(8, "little") for i in range(7, args.scalar_count()))
    assert positions == bytes(cores) + bytes(-len(cores) % 8)
    start = args.tensor_count() - len(active)
    for i, core in enumerate(active):
        records = expected[core]
        tensor = args.tensor(start + i)
        assert tuple(tensor.shapes) == (len(records), 5)
        ep = tensor_endpoint(tensor, worker.device_memory(), child=0, core=core, device_id=records[0][1].device_id)
        check_directory(read(worker, ep, "u1", (ep.nbytes,)).tobytes(), records, sources, destinations)


def _check_delivery(worker, binding, producer):
    q = binding.q_binding
    key = binding.k_binding
    qr, rope, _, _ = q.transfers
    panels = [ep for (_, name), ep in q.fields.items() if name == "qr"]
    receivers = [q.fields[rank, "rope"] for rank in q.inputs["plan"].li_receivers[0]]
    assert len(panels) == 32 and len(receivers) == 3
    if producer is not None:
        shards = producer.qr_source["shards"][:10]
        packets = [shard[name] for shard in shards for name in ("payload", "scale")]
        targets = [part for panel in panels for part in (panel.slice(0, 10240), panel.slice(10240, 320))]
        _check_exchange(worker, qr, packets, targets)
        _check_exchange(
            worker, key.delivery, [producer.latent["endpoint"]], [key.fields[i, "x"].slice(0, 1024) for i in range(8)]
        )
    else:
        assert qr is None and key.delivery is None

    # A local head is written directly into the receiver's RoPE row.
    local = {ep.core: ep for ep in receivers}
    outputs = []
    slot = 5 * len(receivers)
    for panel in panels:
        if panel.core in local:
            outputs.append(local[panel.core])
        else:
            outputs.append(
                tensor_endpoint(
                    q.args.tensor(slot), worker.device_memory(), child=0, core=panel.core, device_id=panel.device_id
                )
            )
            slot += 1
        slot += 4
    assert len(rope.transfers) == 32 * 3 - len(local)
    _check_exchange(worker, rope, outputs, receivers)
