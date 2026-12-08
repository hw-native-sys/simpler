# Serving commands over Host RDMA

This integration example requires the directed task, completion and export-lease
APIs from [Simpler #3482](https://github.com/hw-native-sys/simpler/pull/3482).
Use a checkout containing that change before building or running this example.
For a small CPU-only introduction to independent commands, see
[`direct_mpi_tasks`](../direct_mpi_tasks/README.md) in that change.

The Direct MPI L4 is a command dispatcher. Serving sends independent compute
or transfer tasks; L4 submits them and returns receipts carrying the original
`request_id` and `task_id`. L4 has no Prefill/transfer/Decode state machine,
chunk counter, `depends_on`, or `KV_READY` command.

Serving owns business ordering. It submits a transfer after the corresponding
P calculation completes and D authorizes the destination pages. It submits
Decode after all required writes are confirmed, KV is committed and its batch
is assembled. A Decode calculation received by L4 goes straight to the target
L3 using the same path as any other calculation.

## Topology and task flow

The application maps each card to its own Host communication process.
L4 uses `Worker(level=4, platform="a2a3", deployment=...)` to launch the compute
instances followed by one `role: "subworker"` child per card. With two L3s
and two cards each, IDs 0 and 1 select compute and IDs 2 through 5 select
communication. The example registers the Python function directly using
`worker.register(transfer_task, workers=[2, 3, 4, 5])`. Each L3 has its own
child ID space. The two-device local example uses IDs 2 and 3 for communication.
`_communication_workers(config)` maps each instance and local rank to a
Subworker ID. HIXL moves the KV bytes between registered device windows.
A blocked rank does not hold another rank's completion observer.

```mermaid
flowchart LR
    Serving["Serving client: owns business order"] --> L4["L4 command dispatcher"]
    L4 --> P["P L3: local ranks 0 and 1"]
    L4 --> D["D L3: local ranks 0 and 1"]
    L4 --> S0["P communication subworker: rank 0"]
    L4 --> S1["P communication subworker: rank 1"]
    P -. "export descriptors" .-> S0
    P -. "export descriptors" .-> S1
    S0 == "HIXL KV write" ==> W0["D registered window: rank 0"]
    S1 == "HIXL KV write" ==> W1["D registered window: rank 1"]
    W0 -. "confirmed writes" .-> D
    W1 -. "confirmed writes" .-> D
```

The client waits for P completion and destination authorization before sending
a write. It may submit the next independent P calculation while that write is
pending. Only the client decides when every required write and KV check has
completed and Decode can be submitted. A failed required write prevents that
request's Decode; an unknown result also prevents reusing its storage.

## Command interface

Use newline-delimited JSON objects on `request_socket`. Every command has
exactly these five fields:

```json
{
  "request_id": "request-7",
  "task_id": "next-P-calculation",
  "task_type": "compute",
  "target_instance": 0,
  "parameters": {
    "operation": "add",
    "ranks": [{"rank": 0, "slots": [1, 2, 4]}]
  }
}
```

`target_instance` is the configured L3 worker ID. P instances come first, then
D instances. Consecutive devices in each list form an instance of
`ranks_per_instance` devices (default 1). Devices in one instance must share a
host. One two-card P and one two-card D therefore have instance IDs 0 and 1,
and local ranks 0 and 1 on each.

Both Prefill and Decode use `task_type: "compute"`. L4 forwards `parameters`
to that L3 without interpreting the application stage. The reference L3 handler
supports `add` with three tile `slots`, and `fill`/`check` with a list of
`[tile, value]` pairs under `tiles`. Each entry in `ranks` selects a local rank.
A null tile value denotes the guard-byte pattern. The handler validates all
entries before execution and submits all local-card additions before waiting.
Replace this reference handler with the model's L3 callable when integrating.

A KV transfer targets its source P instance and names its destination D instance:

```json
{
  "request_id": "request-7",
  "task_id": "KV-write-0",
  "task_type": "transfer",
  "target_instance": 0,
  "parameters": {
    "destination_instance": 1,
    "ranks": [
      {"source_rank": 0, "destination_rank": 0, "segments": [[196608, 393216, 65536]]},
      {"source_rank": 1, "destination_rank": 1, "segments": [[196608, 393216, 65536]]}
    ]
  }
}
```

Each segment is `[source_byte_offset, destination_byte_offset, byte_count]`.
The current reference connects matching local ranks; a different source and
destination local rank is rejected before any rank is submitted. Each source
rank appears at most once per command. L4 submits the selected rank writes to
the source instance's Host communication workers selected by that application mapping.

After all targets are successfully submitted, L4 sends `accepted` and continues
reading commands. It sends `completed` or `failed` when execution is observed.
Every response echoes the four identity fields. Transfers also publish
`rank-complete`, `rank-failed`, `rank-uncertain` or `rank-not-submitted`, with a
local `rank` and the same original task identity. The aggregate completion
follows all rank receipts. An unknown outcome reports `uncertain: true`.

```json
{"request_id":"request-7","task_id":"KV-write-0","task_type":"transfer","target_instance":0,"status":"accepted"}
```

Use unique task identities on a connection. This is not a disconnect-replay
protocol. A partial submission reports failure, drains the accepted prefix and
keeps a potentially submitted rank uncertain. Serving must not retry it as if
the entire command were unsent. `max_inflight_tasks` (default 32) bounds active
work. A completed task frees capacity for other commands while its identity
stays reserved through terminal receipt publication. Uncertain tasks retain
their capacity and resource protection.

Completion observers are persistent per compute-instance or transfer-rank lane.
They only wait and report; all orchestration submissions stay on the L4 callback
thread. A slow rank cannot hold the next P calculation or another rank's
independent transfer receipt behind it.

## Prepare and run

Before reserving devices, build the HIXL bridge and reference callable. Use a
CANN SDK with `cs/hixl_cs.h` and `hcomm/hcomm_res.h` and install Simpler with
Direct MPI, MPICH on PATH and the A3 `tensormap_and_ringbuffer` runtime.

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -fPIC -shared \
    -I"$ASCEND_HOME_PATH/include" examples/workers/l4/pd_host/bridge.cpp \
    -L"$ASCEND_HOME_PATH/lib64" -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" \
    -lcann_hixl -lhcomm -lascendcl -lc_sec -o /shared/libpd_bridge.so
python -m examples.workers.l4.pd_host.main prepare /shared/pd_chip.bin
```

Provide a configuration for the devices allocated on each host. `host` is the
MPI launcher/listener IPv4 address; `ip` is the device RoCE IPv4. `device` is the
logical ACL ID and `physical_device` is the endpoint ID used by HIXL. Each D
listener needs its own free TCP port. Keep the artifact and receipt directory
on a private filesystem shared by all ranks.

```json
{
  "artifact": "/shared/pd_chip.bin",
  "request_socket": "/shared/private/serving.sock",
  "ranks_per_instance": 1,
  "prefill": [{"host":"192.0.2.10","device":0,"physical_device":0,"ip":"198.51.100.10"}],
  "decode": [{"host":"192.0.2.20","device":0,"physical_device":0,"ip":"198.51.100.20","port":24000}]
}
```

Add a second device to both lists and set `ranks_per_instance: 2` for one
multi-card P and D instance. Compute, KV ownership, domain membership and
communication use the same `(L3 worker ID, local L2 worker ID)` mapping.

Run only the prepared device stage through the task queue on the allocated
hosts, following the repository's Network1 submission workflow:

```bash
export PYPTO_HIXL_BRIDGE=/shared/libpd_bridge.so
python -m examples.workers.l4.pd_host.main run /shared/pd.json \
    --python /shared/venv/bin/python
```

Run the example Serving client alongside it on the controller host:

```bash
python -m examples.workers.l4.pd_host.main client /shared/pd.json
```

The client owns vector initialization, two chunks, required-write confirmation,
KV checks and two Decode calculations. It submits the next P calculation
before waiting for the previous transfer and correlates out-of-order replies.
A required-write failure prevents that request's Decode. Known failures drain
other accepted tasks before a subsequent request reuses storage; an uncertain
outcome stops reuse. Look for `PD_CLIENT_OK` and per-task/rank receipts.
If `request_socket` is omitted, `run` starts this same client in a separate
thread using the socket protocol; the L4 dispatcher still has no built-in order.

The application submits and waits for HIXL from Host. On A3 with CANN 9.1,
HIXL uses Device RoCE and its vendor `HixlBatchPut` kernel on AICPU. This is not
an acceptance claim for a communication path without AICPU or for real-model
Serving latency.

## Storage lifetime and validation

Add `existing_kv_descriptors` with a new private shared directory to use L3-owned
exportable KV storage. Each L3 creates its rank-local KV owner when it receives
the prepare command with the descriptor path. Otherwise the reference retains Device CommDomain Fabric
windows. Connections, registrations and imports are reused across requests.
L4 transports descriptors and commands, not KV payloads.

On EOF, disconnect or an interrupted dispatch, L4 drains accepted compute and
transfer observations before cleanup. Every unknown access keeps its affected
windows protected; a completed task cannot retire another task's pending use of
the same window. A notification error cannot turn a known write into an unknown
one. A Decode listener stays registered until all its Prefill clients have
closed. Other listeners can retire independently. Close, deregistration and
unmapping must succeed before retiring a lease.

For existing KV, L3 keeps a copy of the export identity and includes it in the
release receipt so L4 can recover even if both prepare files were lost. An
explicit null window confirms there was no export. A missing receipt alone
does not. Ranks sharing an L3 let an outstanding retirement reply drain before
using that control lane for another rank. For each export L4 finishes
`retire_remote_device_export`: RETIRE confirms the exact token/descriptor and
ACK reclaims its history. The recovery phase persists across lost replies;
a lost ACK retries ACK alone. Successful acknowledgement removes that rank
from cleanup ownership, so it is not retired again with an expired replay token.
The live-session export recovery contract is described in the
[buffer leasing API](../../../../docs/user/reference/python-api.md#execution)
and [MPI protocol](../../../../docs/remote-l3-worker-design/protocol.md).

`pytest tests/ut/py/test_host_pd_dispatch.py tests/ut/py/test_host_pd_commands.py`
checks independent dispatch, cross-command parallel completion, reply identity,
caller-side Decode policy and safe cleanup without hardware. The A3 Network1
entry requires `SIMPLER_PD_HOST_CONFIG`, `NETWORK1_MPI_PYTHON` and the prepared
HIXL environment. Production Serving integration needs its own acceptance run.

The separate ordinary L3 reference still supports one P and one D device on the
same host with mailbox children and retained Fabric windows:

```bash
python -m examples.workers.l4.pd_host.main run-l3 /shared/pd-local.json
```
