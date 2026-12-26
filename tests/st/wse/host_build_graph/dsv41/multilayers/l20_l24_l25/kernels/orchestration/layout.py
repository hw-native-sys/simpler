# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Record actual SRAM endpoints retained across the C1 layers."""

from .....common.topology import CORES, physical_core_id

CODE_OFFSET = 0x6000000
STACK_OFFSET = 0x6200000
STACK_BYTES = 0x10000
CONTEXT = 1024
PAGES = CONTEXT // 128


def resident_ledger(binding):
    """Use physical owner positions, including different offsets on different Cores."""
    memory = binding.worker.device_memory()
    core_to_owner = {physical_core_id(owner): owner for owner in range(CORES)}
    outputs = binding.layers[20].outputs
    fields = [(20, "main_pages", outputs["main_cache"]["pages"]["endpoints"])]
    for name in ("split_k", "split_s", "combined_k", "split_pages", "combined_pages"):
        fields.append((20, name, outputs["index_cache"][name]["endpoints"]))
    fields.append((20, "cand_pool", outputs["cand_pool"]))
    for layer in (20, 24):
        fields.append((layer, "retrieve", binding.layers[layer].outputs["selection_fa"]))
    for layer, name, endpoints in fields:
        for ep in endpoints.values():
            window = memory.get_base_addr(coreid=ep.core)
            start = ep.address.base - window.base
            end = start + ep.nbytes
            if start < 0 or end > min(window.nbytes, CODE_OFFSET):
                raise ValueError("resident multi-layer data exceeds the application boundary")
            yield dict(
                layer=layer,
                stage=name,
                offset=start,
                nbytes=ep.nbytes,
                end=end,
                owners=(core_to_owner.get(ep.core, ep.core),),
            )
