# Communication-Domain Scene Tests

Cross-architecture regression tests for communication-domain orchestration and
deferred completion under `tensormap_and_ringbuffer` and `host_build_graph`.

| Test | Platforms | Contract under test |
| ---- | --------- | ------------------- |
| [`test_a2a3_mpi_device.py`](test_a2a3_mpi_device.py) | a2a3 | Two co-located Direct MPI L2s read peer data on TMR and HBG, reuse the domain, release it with submitted tasks and rebuild it. The test runs without an A3 Fabric prerequisite. |
| [`test_unified_domain.py`](test_unified_domain.py) | L3: a2a3sim, a5sim, a2a3, a5; L4: a2a3sim, a5sim | Cached/explicit L3 lookup and exact L4 reuse across runs, with deferred release until the submitted chip kernel completes. |
| [`test_domain_tensor_remote.py`](test_domain_tensor_remote.py) | a2a3sim, a5sim | Local and Direct MPI logical views, cached reuse, revocation and explicit peer context. |
| [`Network1 domain tensors`](../../a2a3/tensormap_and_ringbuffer/l4_network1/test_domain_tensor_network1.py) | a2a3 | The same kernel contract on local and two-host Direct MPI topologies. |
| [`async_notify/`](async_notify/) | a2a3, a5 | A notification-counter producer releases its dependent consumers only after deferred completion. |
| [`deferred_notify/`](deferred_notify/) | a2a3, a2a3sim, a5sim | A peer notification publishes the remote rank's mailbox contents before the consumer reads them. |
| [`Network1 SDMA peer fetch`](../../a2a3/tensormap_and_ringbuffer/sdma_network1/test_sdma_remote_l2.py) | a2a3 | One L3 dispatches to a local and a remote L2. Worker-provided SDMA fetches 64 KiB of peer Device-domain data in both directions; dependent consumers and domain release are checked. |
| [`L4 local SDMA peer fetch`](../../a2a3/tensormap_and_ringbuffer/sdma_l4_local/test_sdma_l4_local.py) | a2a3 | One L4 coordinates two local L3s, each owning one L2. SDMA fetches 64 KiB of peer Device-domain data in both directions; dependent consumers and domain release are checked. |

The isolated `sdma` partition includes [Direct MPI Host SDMA](test_a3_mpi_workspaces.py).
It uses two local chips in reverse order and checks two runs on the same domain.
The `host_sdma_mapping` requirement skips this transfer if either chip reports
zero Host SDMA mapping support. It is independent of A3 Fabric. The
[Host-domain test](test_a3_host_source_domain.py) still checks rejection on
unsupported devices, including through its mailbox control.
The [MPI RDMA example](../../../../examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo/test_rdma_async_completion_demo.py)
requires one unique RoCE IPv4 address per chip and runs only by explicit selection.
With Linux, matching MPICH and mpi4py, and two allocated devices, run each case separately.

```bash
python -m pytest tests/st/worker/comm_domain/test_a3_mpi_workspaces.py::test_mpi_host_sdma --platform a2a3 --device "$TASK_DEVICE" --require-direct-mpi
python -m pytest examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo/test_rdma_async_completion_demo.py::test_mpi_rdma --platform a2a3 --device "$TASK_DEVICE" --manual only --require-direct-mpi
```

The L4 local SDMA test is a `NODE` scene because all participants run on one
Host. Its `sdma` marker selects the single-Host SDMA CI partition. It requires
Fabric V2 handle export even on one Host. The framework skips the case
on confirmed A2 hardware before starting Workers. Export and execution
failures on a qualified allocation fail the case.

These are runtime-mechanism tests rather than public communication-API
tutorials. For a direct `Worker` communication-domain walkthrough, see
[`examples/workers/l3/allreduce/`](../../../../examples/workers/l3/allreduce/).

SDMA and URMA completion tests remain architecture-local because their
workspace provisioning and availability gates differ.
