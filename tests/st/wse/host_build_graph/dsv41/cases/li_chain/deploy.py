# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Deploy the LI projection chain with its own build exports."""

from tests.st.wse.host_build_graph.dsv41.common.indexer_qw import prepare


def deploy(worker, inputs, **kwargs):
    owners = kwargs.get("scope_owners")
    if owners is not None and tuple(owners) != tuple(range(len(inputs["q_inputs"]["sources"]))):
        raise ValueError("LI chain requires identity block owners")
    ids = dict(q=0, gather=1, weights=2, k=3)
    ids.update(inputs.get("kernel_ids", {}))
    return prepare(worker, dict(inputs, kernel_ids=ids), **kwargs)


def outputs(binding):
    return {
        "chain_q_records": binding.q["queries"],
        "chain_weights": (binding.weight,),
        **{"k_pipeline_" + name: (endpoint,) for name, endpoint in binding.k_binding.outputs.items()},
    }
