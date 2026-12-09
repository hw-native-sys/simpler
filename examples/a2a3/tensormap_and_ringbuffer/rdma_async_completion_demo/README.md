# Two-card A3 RDMA with TMR L3

The [two-rank scene](test_rdma_async_completion_demo.py) allocates the RDMA domain,
stages each rank's PUT and GET sources, and clears both destinations per rank.
The [chip orchestration](kernels/orchestration/rdma_async_completion_orch.cpp)
launches one AIV per rank to post both transfers on QP 0. Each transfer carries
64 float32 elements (256 bytes).

| Operation | Source | Destination |
| --------- | ------ | ----------- |
| PUT | Local `put_src` | Peer `put_dst` |
| GET | Peer `get_src` | Local `get_dst` |

The [A3 AIV kernel](kernels/aiv/rdma_transfer.cpp) reads the RDMA workspace
once from its domain context. It uses `RdmaPeerTensor` to map each peer slot
and the same [request constructors](../../../../src/common/platform_comm/async/backends/rdma/request.h)
as A5. Both take the destination, source, scratch, workspace, peer rank and
local rank in that order. The source determines the transfer size. IN_DIE
checks destination capacity, registered window bounds and 64-byte alignment.

After `Worker.run()` completes on both ranks, the host reads each local
`put_dst` and `get_dst` directly from the retained domain and compares them
with the peer's `put_src` and `get_src`, respectively.

## Run on an A3 RoCE pair

Use a Linux CANN installation with A3 IN_DIE support, the HCCP/verbs development
headers, and a runtime built for `a2a3` with the repository's pinned PTO-ISA.
When HCCP is distributed separately, point `PTO_HCCP_INCLUDE_DIR` at its network
header directory during the build.

```bash
source /path/to/ascend-toolkit/set_env.sh
export PTO_ROCE_IPS=192.0.2.1,192.0.2.2
python -m pytest examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo \
    --platform a2a3 --device 0,1 --manual only
```

Replace the example IPs with the **device RoCE** addresses in domain member
order. Omit `PTO_ROCE_IPS` when the provider can discover an unambiguous
address on each device. Set `HCCL_SOCKET_IFNAME` if communicator bootstrap
needs a particular Host interface. The A3 scene requires a RoCE-enabled pair
and is selected explicitly with `--manual only`.
