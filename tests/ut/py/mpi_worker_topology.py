# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Direct MPI trees for tests that exercise admission and control before startup."""

import contextlib
from types import SimpleNamespace

from simpler.mpi_direct_topology import MpiDirectTopology, load_runtime_manifest_data
from simpler.worker import Worker, _MpiDirectSessionRuntime, _MpiDirectTransportHub


def configure_mpi_children(worker: Worker, *, hosts=("localhost",), devices=None, platform="a2a3sim", profile="sim"):
    """Bind L3 workers and their chip ranks in child-ID order to an unstarted MPI hub."""
    if devices is None:
        devices = [()] * len(hosts)
    ranks = []
    for worker_id, (host, chips) in enumerate(zip(hosts, devices, strict=True)):
        parent_rank = len(ranks) + 1
        ranks.append(
            {"rank": parent_rank, "worker_id": worker_id, "host": host, "platform": platform, "comm_profile": profile}
        )
        for chip_id, device in enumerate(chips):
            ranks.append(
                {
                    "rank": len(ranks) + 1,
                    "level": 2,
                    "worker_id": chip_id,
                    "parent_rank": parent_rank,
                    "host": host,
                    "platform": platform,
                    "comm_profile": profile,
                    "device_ids": [device],
                }
            )
    topology = MpiDirectTopology.from_dict(
        {"controller_host": hosts[0] if len(set(hosts)) == 1 else "192.0.2.1", "executor_ranks": ranks}
    )
    hub = _MpiDirectTransportHub(topology.max_pending_frame_bytes)
    for child in topology.children_of(0):
        hub.register_route(child.worker_id, child.rank, 1, child.comm_profile)
    worker._configure_mpi_direct(topology, 1, hub)
    return tuple(spec.worker_id for spec in topology.children_of(0))


def bind_region_ranks(worker, devices, *, host="localhost"):
    """Install the live MPI placement and owner identities for a mocked control transport."""

    nodes = []
    if worker.level == 4:
        nodes.append(dict(rank=1, parent_rank=0, worker_id=0, host=host, level=3, platform="a2a3sim"))
    parent = len(nodes)
    for child, device in enumerate(devices):
        nodes.append(
            dict(
                rank=len(nodes) + 1,
                parent_rank=parent,
                worker_id=child,
                host=host,
                level=2,
                platform="a2a3sim",
                device_ids=[device],
            )
        )
    topology = MpiDirectTopology.from_dict(
        dict(
            controller_level=worker.level,
            controller_host="192.0.2.1" if host != "localhost" else host,
            controller_platform="a2a3sim",
            executor_ranks=nodes,
        )
    )
    manifest = topology.runtime_manifest(1)
    manifest["endpoint_owners"][0][0] = worker._owner_instance_id.hex()
    topology, session_id = load_runtime_manifest_data(manifest)
    hub = _MpiDirectTransportHub(topology.max_pending_frame_bytes)
    worker._mpi_direct_session = _MpiDirectSessionRuntime(topology, session_id, hub, active=True)
    worker._mpi_direct_worker_ids = [spec.worker_id for spec in worker._mpi_direct_worker_specs]
    worker._next_level_worker_id_count = len(worker._mpi_direct_worker_ids)
    for spec in worker._mpi_direct_worker_specs:
        hub.register_route(spec.worker_id, spec.rank, session_id, spec.comm_profile)
    worker._config["device_ids"] = []
    return topology


def receipt_worker(pids, rows=None, **attrs):
    """Expose synthetic rank replies through the same read-only endpoint surface as a live Worker."""

    specs = tuple(SimpleNamespace(rank=i + 1, worker_id=i, level=2) for i in range(len(pids)))
    return SimpleNamespace(
        _mpi_direct_worker_specs=specs,
        _mpi_direct_session=SimpleNamespace(parent_rank=0, topology=SimpleNamespace(deployment_host=lambda _: "local")),
        _operation_lease=lambda *args, **kwargs: contextlib.nullcontext(),
        _worker=SimpleNamespace(_chip_snapshot=lambda endpoint: (pids[endpoint], tuple(rows() if rows else ()))),
        **attrs,
    )
