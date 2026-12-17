# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Record actual native Indexer source and scan view ranges."""


def track_transfers(**bindings):
    return {
        name: [
            dict(child=e.child, core=e.core, device=e.device_id, address=e.address.base, bytes=e.nbytes)
            for e in endpoints
        ]
        for name, endpoints in bindings.items()
    }


def trace_handoff(traces, label, endpoints, producer, consumer):
    """Record a required-written edge for each original logical owner."""
    for owner, endpoint in endpoints.items():
        traces.append(
            dict(
                name=f"{label}-{owner}",
                owner=owner,
                address=endpoint.address.base,
                bytes=endpoint.nbytes,
                child=endpoint.child,
                core=endpoint.core,
                device_id=endpoint.device_id,
                producer=producer,
                consumer=consumer,
                require_written=True,
            )
        )
