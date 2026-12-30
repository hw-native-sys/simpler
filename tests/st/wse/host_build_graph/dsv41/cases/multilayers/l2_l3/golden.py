# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Observe the completed producer and reader while the shared batch is live."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler.task_interface import DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import FA_GROUPS, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.layer_outputs import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    read,
    tensor_endpoint,
)
from tests.st.wse.host_build_graph.dsv41.cases.layers.l3_c2_reuse import golden
from tests.st.wse.host_build_graph.dsv41.layers.l2_c2_full import program as full

# ── Results ───────────────────────────


def _local(binding, tensor, core):
    return tensor_endpoint(tensor, binding.worker.device_memory(), child=0, core=core, device_id=binding.device_ids[0])


def _selection(binding):
    roots = binding.roots["C2.root"]
    heads = binding.roots["C2.fa"]
    cores = sorted(physical_core_id(owner) for group in FA_GROUPS for owner in group)
    local = dict(zip(cores, heads, strict=True))
    assert len(roots) == 8 and len(local) == 80
    for token, root in enumerate(roots):
        yield token, physical_core_id(LI_GROUPS[token][0]), root
        for group in FA_GROUPS[2 * token : 2 * token + 2]:
            for owner in group:
                core = physical_core_id(owner)
                yield token, core, local[core]


def selection(binding, expected):
    rows = expected["selected_positions"].view("<i4").reshape(8, 513)
    endpoints = []
    for token, core, tensor in _selection(binding):
        count = (token + 2) // 2
        assert rows[token, 0] == count
        assert tensor.dtype == DataType.UINT8.value and tuple(tensor.shapes) == (2052,)
        assert tuple(tensor.strides) == (1,) and tensor.byte_offset == 0
        ep = _local(binding, tensor, core)
        assert ep.nbytes == 2052
        words = read(binding.worker, ep, "<i4", (513,))
        np.testing.assert_array_equal(words[: count + 1], rows[token, : count + 1])
        np.testing.assert_array_equal(words[count + 1 :], -1)
        endpoints.append((tensor.buffer.identity, ep.address.base, core))
    assert len({address for _, address, _ in endpoints}) == 88
    assert len({identity for identity, _, _ in endpoints}) == 88
    return endpoints


def check_reader(worker, result, target):
    actual = collect(worker, result, target, specs=golden.fields(result, target))
    checks = golden.check(actual, target)
    assert checks and all(test["passed"] for test in checks.values())


def handoff_regions(producer):
    """Resolve every held physical range while the producer is live."""
    (pool,) = producer.roots["L2.compressed_pool"]
    gm = producer.worker.device_memory().get_base_addr(memory="global")
    start, size = native_span(pool)
    pages = producer.roots["Cache.main_pages"]
    assert len(pages) == 4
    endpoints = [_local(producer, page, core) for core, page in enumerate(pages)]
    endpoints.extend(_local(producer, tensor, core) for _, core, tensor in _selection(producer))
    assert len(endpoints) == 92
    return ((gm + (start - gm.base), size), *((ep.address, ep.nbytes) for ep in endpoints))


def check_entries(producer, reader, submitted):
    """Compare actual short Entry operands with the original live allocations."""
    source, target = submitted
    assert (source.tensor_count(), target.tensor_count()) == (2157, 1983)
    assert source.scalar_count() == target.scalar_count() == 0

    def column(args, binding, first, name, count, direction=TensorArgType.INPUT):
        values = binding.roots[name]
        assert len(values) == count
        for i, value in enumerate(values, first):
            assert args.tensor(i) == value and args.tag(i) == direction, (name, i)
        return tuple(values)

    for args, layer in ((source, producer), (target, reader)):
        column(args, layer, 80, "layer_workspace", 120, TensorArgType.INOUT)
        column(args, layer, 1521, "ModelWeights", 120)

    pool = column(source, producer, 360, "L2.compressed_pool", 1, TensorArgType.INOUT)
    assert column(target, reader, 360, "L2.compressed_pool", 1) == pool
    pages = column(source, producer, 1859, "Cache.main_pages", 4)
    assert column(target, reader, 1963, "Cache.main_pages", 4) == pages
    column(source, producer, 2069, "C2.root", 8, TensorArgType.INOUT)
    column(source, producer, 2077, "C2.fa", 80, TensorArgType.INOUT)
    first_pages = column(source, producer, 2055, "FA.pages.C2", 8)
    second_pages = column(target, reader, 1967, "FA.pages.C2", 8)
    prefixes = column(target, reader, 1975, "Reuse.headers", 8)
    headers = {core: tensor for _, core, tensor in _selection(producer)}
    for token, header in enumerate(prefixes):
        core = physical_core_id(FA_GROUPS[2 * token][1])
        local = headers[core]
        words = 1 + (token + 2) // 2
        assert header.buffer.identity == local.buffer.identity
        assert header.dtype == DataType.UINT8.value and tuple(header.shapes) == (4 * words,)
        assert tuple(header.strides) == (1,)
        assert native_span(header) == (native_span(local)[0], words * 4)
        assert first_pages[token].buffer.identity != second_pages[token].buffer.identity
        for layer, page in ((producer, first_pages[token]), (reader, second_pages[token])):
            assert page.dtype == DataType.UINT8.value and tuple(page.shapes) == (4,)
            values = read(layer.worker, _local(layer, page, core), "<u4", (1,))
            np.testing.assert_array_equal(values, producer.table[:1])


def reject_overwrite(worker, regions):
    """Check both boundaries through the public writer without permitting an actual H2D."""
    # Test the half-open bounds through both the allocation and the physical home window.
    memory = worker.device_memory()
    windows = [memory.get_base_addr(memory="global"), *(memory.get_base_addr(coreid=core) for core in range(120))]
    with patch.object(worker, "copy_to", side_effect=AssertionError("write reached retained pair data")):
        for address, size in regions:
            window = next(w for w in windows if 0 <= address.base - w.base <= w.nbytes - size)
            home = window + (address.base - window.base)
            for offset in (0, size - 1):
                for alias in (address, home):
                    with pytest.raises(ValueError, match="overlaps retained"):
                        full.upload(worker, alias + offset, b"\x01")
            if home.nbytes > size and all(not (a.base <= home.base + size < a.base + n) for a, n in regions):
                full.preflight(worker, [(home + size, 1)])


def check_released(worker, regions):
    assert not worker._fixed_allocations
    full.preflight(worker, regions)
