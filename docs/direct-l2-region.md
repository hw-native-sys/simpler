# Host routing for Direct L2 Regions

An L3 Host Orchestrator creates a [Region](l3-l2-orch-comm.md) on one Direct
MPI L2 before submitting its tasks. The remote L2 owns both HBM allocations.
The Host sends each operation to the L2 Host, which binds the device context
and completes the ACL copy before replying. Reading follows the reverse path.
This requires no source NPU or dedicated communication kernel.

## Select a route

An unconfigured Direct L2 uses `auto` for both parts. An L3 can set defaults
by worker ID with the `region_routes` argument to `Worker`. For example, pass
the following mapping to a worker whose Direct L2 has ID 0.

```python
from simpler.region_route import RegionRoute

routes = {0: RegionRoute(payload="auto", counter="tcp")}
```

The orchestration callback can override either choice for one allocation.

```python
region = orch.create_worker_chip_region(
    worker_id=0, payload_bytes=8 << 20, counter_bytes=128, remote_counter="auto"
)
paths = region.payload_transport, region.counter_transport
```

| Requested mode | During creation | If unavailable |
| -------------- | --------------- | -------------- |
| `auto` | Both peers open a UB endpoint and complete a bidirectional native URMA probe. | Agree on TCP before admitting data. |
| `tcp` | Use TLS over the selected TCP route. Skip UB discovery. | Fail creation. |
| `urma` | Require a successful native UB probe. | Fail creation and close the allocation. |

A3 and A5 use the same decision. An IP route over UB still reports `tcp`.
Equal requested modes share a serialized stream. Different modes allocate
separate streams, even if both end up using TCP. Wait for the write to return
before publishing a counter. Each counter has one writer. Add performs a
read and write on the owner and cannot arbitrate concurrent device writers.

## Deployment

- Use a trusted MPI job and an isolated UB fabric. MPI carries setup secrets.
  Native SEND/RECV is unencrypted. Use forced TCP for encrypted data transfer.
- Both modes need TCP access to ephemeral ports on the L2 Host and
  `/usr/bin/openssl` on that Host. The L3 pins a fresh certificate received
  through MPI. Both peers authenticate the stream with a fresh shared secret.
  Set both `tcp_source` and `tcp_target` to numeric unicast IP addresses of the
  same family to override the default route.
- Linux builds with the UMDK header and liburma install the optional driver
  alongside the Python binding. Discovery pairs up to eight active port 0
  devices by ascending nonzero EID 0 on each side. If device ordering differs
  or another EID is needed, pass `urma=HostLink(source, target, source_index,
  target_index)` from `simpler.region_route`. Verify the reported transports.
  A failed native probe can add startup time.

## Delivery and shutdown

The L2 returns its local addresses in the existing six-scalar descriptor.
The [SPSC queue](l3-l2-message-queue.md) retains its ten scalars. Payloads
are bounded by the Region allocation and transferred in chunks up to 1 MiB.
A successful write acknowledges every chunk in HBM. An interrupted write
can leave a partial result. A lost reply can mean an Add already completed.

A transport failure closes that stream. No operation is replayed or migrated.
An acknowledged counter wait timeout leaves the stream usable. Create a new
Region to negotiate again. Free defers device release until submitted work
drains. The executor shuts down I/O before releasing storage. Unconfirmed
cleanup fails the session. See the [control protocol](remote-l3-worker-design/protocol.md#direct-l2-region-controls).
