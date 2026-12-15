# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-only native Tensor collection and executed route checks; no source math."""

import struct

import numpy as np


def read(worker, endpoint, dtype, shape):
    host = worker.create_buffer(endpoint.nbytes)
    try:
        worker.copy_from(host, endpoint.address)
        raw = bytes(host.shm.buf)
    finally:
        worker.release_buffer(host)
    if dtype == "bf16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
    return np.frombuffer(raw, dtype).copy().reshape(shape)


def peer_routes(worker, binding, members):
    evidence = []
    for rank, endpoint in binding.observations.items():
        if rank >= members:
            continue
        raw = read(worker, endpoint, "u1", (endpoint.nbytes,)).tobytes()
        observed = 0
        child = rank % 4
        table = binding.peers.payloads[child]
        for pe in range(4):
            for source in range(members):
                values = struct.unpack_from("<QQQQQIIII", raw, (pe * members + source) * 56)
                if not any(values):
                    continue
                base, extent, relative, address, count, device, core, consumer, foreign = values
                sram, published, size, source_device, source_core = struct.unpack_from("<QQQII", table, source * 32)
                assert (base, extent, device, core, consumer) == (
                    sram,
                    size,
                    source_device,
                    source_core,
                    binding.device_ids[child],
                )
                assert count == 128 and relative + count <= extent
                assert foreign == int(device != consumer)
                assert address == (published if foreign else sram) + relative
                observed += 1
        assert observed > 0
        evidence.append(dict(rank=rank, records=observed))
    return evidence


def directed_routes(worker, endpoints, published, write_offset, completion_offset, *, pes):
    """Check executed directed writes and foreign-only inbox completion against actual owners."""
    counts = dict(local_writes=0, foreign_writes=0, local_completion_skips=0, foreign_completions=0)
    for owner, endpoint in enumerate(endpoints):
        for completion, offset in ((False, write_offset), (True, completion_offset)):
            span = endpoint.slice(offset, pes * len(endpoints) * 56)
            raw = read(worker, span, "u1", (span.nbytes,)).tobytes()
            for pe in range(pes):
                for peer in range(len(endpoints)):
                    record = struct.unpack_from("<5Q4I", raw, (pe * len(endpoints) + peer) * 56)
                    if not any(record):
                        continue
                    source, target = (endpoints[peer], endpoint) if completion else (endpoint, endpoints[peer])
                    base, extent, relative, address, size, source_device, source_core, device, core = record
                    foreign = source.device_id != target.device_id
                    assert (base, extent, source_device, source_core, device, core) == (
                        target.address.base,
                        target.nbytes,
                        source.device_id,
                        source.core,
                        target.device_id,
                        target.core,
                    )
                    assert relative <= extent and 128 <= extent - relative
                    child = target.child if completion else source.child
                    target_owner = owner if completion else peer
                    expected = published(target_owner, child) if foreign else target.address.base
                    assert address == expected + relative
                    assert size == (0 if completion and not foreign else 128)
                    key = (
                        ("foreign_completions" if foreign else "local_completion_skips")
                        if completion
                        else ("foreign_writes" if foreign else "local_writes")
                    )
                    counts[key] += 1
    assert all(counts.values()), counts
    return counts


def check_groups(case, final_checks, groups, views, **kwargs):
    """Apply each application check once to just the fields registered for that tag."""
    results = []
    for tag, names in groups.items():
        tensors = {name: views[name] for name in names}
        errors, count = final_checks[tag](case, tensors, **kwargs)
        if not isinstance(errors, list) or not all(isinstance(error, str) for error in errors):
            raise ValueError(f"{tag}: invalid final check errors")
        if not isinstance(count, int) or count <= 0:
            raise ValueError(f"{tag}: invalid final check element count")
        results.append(dict(outputs=list(tensors), check=tag, elements=count, errors=errors))
        assert not errors, "\n".join(errors)
    return results
