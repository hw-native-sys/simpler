# Remote L3 Protocol

This document defines the remote wire protocol used by
`RemoteL3Endpoint`. The local fork/shm path keeps the existing mailbox layout
behind `LocalMailboxEndpoint`.

The bootstrap socket carries only setup and HCOMM bring-up frames. After HCOMM
RPC is ready, steady-state TASK, CONTROL, CONTROL_REPLY, COMPLETION, and
SHUTDOWN frames travel through the HCOMM RPC adapter. ChipTensor data moves through
the HCOMM data adapter and is referenced from TASK frames by descriptors, not
by host pointers.

## Frames

Remote transport must not reuse the raw fixed-size mailbox format. Define a
versioned frame header:

```text
FrameHeader:
  magic = "SLR3"
  version = 10
  frame_type =
    HELLO | TASK | CONTROL | CONTROL_REPLY | COMPLETION | HEALTH | SHUTDOWN | PEER_CANCEL
    TASK_IMPORT_FD | TASK_STAGE | TASK_STAGE_ACK | TASK_PROGRESS | TASK_PREPARE | TASK_LAUNCH | TASK_ACTIVATE | TASK_CANCEL
  session_id
  worker_id
  sequence
  payload_bytes
  flags
```

Rules:

- `magic` and `version` are validated before reading payload fields.
- `session_id` protects against stale frames from prior sessions.
- `worker_id` must match the logical endpoint selected by the parent scheduler.
  In Direct MPI, each CPU SubWorker of an L3 or L4 has a level-0 rank and
  its own command lane. Python maps a declared `subworker_id` to a dense
  `worker_id` slot for registration and submission. Control errors and
  cleanup reports identify the SubWorker by its declared ID.
- For parent-to-runner command requests, `sequence` is monotonic per endpoint
  on the ordered command lane. This includes `TASK`, state-changing `CONTROL`,
  and `SHUTDOWN`.
- `HEALTH` frames travel on an independent health lane, or use an equivalent
  transport-level health signal. They carry their own health sequence and must
  not be queued behind long-running TASK execution.
- Reply frames such as `COMPLETION` and `CONTROL_REPLY` carry the sequence of
  the request they answer. They do not allocate a new command sequence.
- `payload_bytes` is bounds-checked before allocation or decode.
- Unknown frame types, versions, flags, or oversized payloads fail the
  session instead of falling back to best-effort parsing.

## Wire Encoding

Remote frames use canonical field encoding. They do not memcpy C++ POD structs
such as `CallConfig` or `ChipTensor` onto the wire. The local fork/shm
mailbox may continue to use the raw POD layout because both endpoints are
fork-related processes running the same binary; remote endpoints must treat the
wire schema below as the compatibility contract.

Encoding rules:

- Multi-byte integers are little-endian.
- Boolean values are encoded as `uint8`, where `0` is false and `1` is true.
- Enum values are encoded as fixed-width integers. Unknown enum values reject
  the frame.
- Strings are `uint32 byte_len` followed by UTF-8 bytes, with per-field maximum
  lengths.
- Bounded byte blobs are `uint32 byte_len` followed by raw bytes, with
  per-field maximum lengths.
- Repeated fields are `uint32 count` followed by that many elements, with
  configured maximum counts.
- Reserved fields must be written as zero and rejected when non-zero unless a
  later protocol version assigns them.

SLR3 v10 encodes the following `CallConfigWire` fields in order.
Every TASK carries the L0 switch, the per-physical-subcore ring size, the
per-dispatch A5 HBG Calendar PGO mode (`0 = default`, `1 = graph_only`,
`2 = disabled`), and the top-level outer calendar bucket (`has_outer_calendar_hash`
in `{0, 1}` plus `outer_calendar_hash`, which must be `0` when unset). A ring size
of zero leaves the size unspecified; positive sizes are expressed in MiB.

```text
enable_chip_swimlane: int32
enable_core_swimlane: int32
enable_dump_args: int32
enable_pmu: int32
enable_dep_gen: int32
enable_scope_stats: int32
core_swimlane_ring_size_mib: int32
calendar_pgo_mode: int32
has_outer_calendar_hash: int32
outer_calendar_hash: uint64
output_prefix: string(max=1024)
```

The remote codec in `src/common/hierarchical/remote_wire.*` writes the nine
`int32` fields and `outer_calendar_hash` (`uint64`) followed by a
length-prefixed `output_prefix`. Workers receive capacity settings at initialization.

The local fork/shm mailbox (task protocol v12) copies all 1,072 bytes of
`CallConfig` directly (`=10iQ1024s` in Python). The nine `int32` fields occupy bytes 0–35 followed by
a reserved alignment word at offset 36 and `outer_calendar_hash` at offset
40. Writers must zero all four reserved bytes. C++ admission and the Python
mailbox reader reject nonzero values. SLR3 v10 omits this word. `enable_core_swimlane` starts at offset 4, `core_swimlane_ring_size_mib` at
24, `calendar_pgo_mode` at 28, and `has_outer_calendar_hash` at 32. The
1,024-byte `output_prefix` starts at offset 48. The [local run-state entry](../worker-manager.md#34-frame-layout)
holds dispatch identity separately from the request frame.

A remote TASK argument is a `TensorWire`, defined with the rest of the TASK
payload below.

The session runner decodes these wire records into a local `CallConfig` and a
wire `TaskArgs` before calling `inner_worker.run()`. Each tensor becomes a
`Tensor` over a backing the runner holds: the validated descriptor selects the
entry in its buffer/import registry, and an interior range becomes the view's
`byte_offset` over that whole backing rather than a second identity. An
orchestration function therefore receives the same container at a remote L3 as
at any other level and forwards its args to a child unchanged; the
`ChipTensor` conversion happens where it does everywhere else, at the L2 leaf.

## HELLO Payload

`HELLO` is a post-prestart command-lane handshake. The session runner sends or
accepts it only after it has read the bootstrap manifest from the daemon
handoff, constructed `Worker(level=3)`, performed an explicit prestart that
forks local chip/sub children, started the inner scheduler, installed bootstrap
registries, initialized the buffer/import registry, and brought up the command
and health lanes. `HELLO` does not carry the bootstrap manifest.

```text
session_id
worker_id
protocol_version
comm profile
feature flags
ready_state
```

The parent treats the endpoint as schedulable only after the `HELLO` exchange
confirms `ready_state=READY`, matching `session_id`, matching `worker_id`,
protocol version 10 in both the frame header and the HELLO payload, and
compatible feature sets.

`READY` is a scheduling barrier. A session that can answer liveness probes but
has not completed prestart reports a non-ready state and must not receive TASK
frames.

For A3 Direct MPI L2 routes under a standalone or nested L3, bit 3 of the HELLO feature flags
advertises task staging. Bits 32–63 carry the unsigned resource grant,
including the running task. The controller caps it by its own per-route
budget. A grant of one permits serial execution. A negotiated positive
grant enables capacity reporting on successful completions. A staging route
requires both the capability bit and a positive grant. Both fields must be
zero on routes that did not request staging.

## TASK Payload

```text
callable_hash_digest: uint8[32]
config: CallConfigWire
args: RemoteTaskArgsWire
```

The TASK payload has exactly these top-level fields: callable digest,
`CallConfigWire`, and `RemoteTaskArgsWire`. `RemoteTaskArgsWire` then carries
the argument tensors, remote tensor descriptors, scalars, domain context
bindings, and optional inline bytes.

TASK frames carry the raw digest from the submitted parent-facing
`CallableHandle.hashid`. Parent-side dependency inference has already consumed
`TaskArgs` tags. For a staged Host argument sent to a nested Direct MPI L3,
`HOST_INLINE_L3_ARGS` also carries the tag so the receiver can restore it for
inner orchestration.

Local and remote Direct MPI CPU SubWorkers use the standard TASK payload with
inline Host staging. The parent Scheduler copies readable views at dispatch, once
their dependencies are ready. Views of the same backing share one staged byte
range and keep their byte offsets. On success, the completion carries writable
views back to the parent, which applies them before releasing dependent tasks.
A failed task returns an error without Host writes. The staged arena and the
writeback payload each have a 1 MiB per-task limit. The arena counts each
backing through its highest referenced byte.
The ordered `MPI_SUB_CONTROL` command carries the Python callable registration or
unregistration before dispatch. CPU ranks may run on a different host from
their direct parent. They own no devices and do not participate in Fabric domains.

A remote L3 TASK frame resolves `callable_hash_digest` in the remote TASK
dispatcher registry. The dispatcher is not a Worker: it resolves the digest to
its private orchestration callable slot, materializes the remote arguments, and
then invokes the embedded `inner_worker = Worker(level=3)`. The endpoint uses
the sidecar descriptors captured at submit time to name, on the session runner,
the local backings the wire `TaskArgs` views.

The current `RemoteL3Endpoint` implementation builds this payload from
`TaskSlotState`, carrying each argument's `Tensor` verbatim, and submits the
encoded frame through `RemoteL3Transport`. The simulation session runner
resolves the digest in its dispatcher registry, materializes the sidecar
descriptors, and calls `inner_worker.run()`.

`RemoteTaskArgsWire` contains the following fields.

```text
tensor_count: uint32
scalar_count: uint32
tensors: TensorWire[tensor_count]
remote_desc: OptionalRemoteTensorDescWire[tensor_count]
scalars: uint64[scalar_count]
domain_count: uint32
domain_contexts: DomainContextBindingWire[domain_count]
inline_payload_bytes_len: uint32
inline_payload_bytes: uint8[inline_payload_bytes_len]
```

Each domain context binding occupies 32 bytes. Integer fields use little-endian
encoding.

```text
owner_instance_id: uint8[8]
domain_id: uint64
generation: uint64
domain_rank: uint32
scalar_index: uint32
```

`domain_count` is present even when there are zero bindings and cannot exceed
`scalar_count`. Each binding requires a non-zero owner identity, domain ID, and
generation. `domain_rank` is in `[0, 64)`. Every `scalar_index` must fall within
the scalar array, must occur once at most, and must reference a zero scalar. The
target L2 resolves that placeholder to its device-local communication context.

For an unbound scalar `7` with no inline bytes, the bytes following the scalar
array are `00 00 00 00` for `domain_count` and `00 00 00 00` for the inline
length. To bind a single zero scalar, the same tail decodes as follows.

```text
01 00 00 00              domain_count = 1
01 02 03 04 05 06 07 08  owner_instance_id
09 00 00 00 00 00 00 00  domain_id = 9
02 00 00 00 00 00 00 00  generation = 2
01 00 00 00              domain_rank = 1
00 00 00 00              scalar_index = 0
00 00 00 00              inline_payload_bytes_len = 0
```

`TensorWire` is the wire `Tensor` of `src/common/task_interface/buffer.h`: the
embedded `BufferDescriptor` (identity nonce, `buffer_id`, `generation`,
`address_space`, `access`, `backend_kind`, `nbytes`, `owner_worker_path_id`, a
length-delimited backend body) followed by the view (`byte_offset`, `ndims`,
`ndims`-many `shapes` and `strides`, `dtype`). The wire rank ranges from one
to eight. Chip arguments must have at most five axes. Shapes and strides travel as
`ndims`-many entries, so the slots past `ndims` that `validate_tensor` requires
zero are never on the wire.

Every argument's `remote_desc[i]` is present and names a remote buffer,
imported peer buffer, UB mapping, or allowed small `HOST_INLINE` payload. That
sidecar is the sole authority for the argument's backing, so `tensors[i]` must
carry no materialized backing of its own: its `backend_kind` is
`REMOTE_SIDECAR` and its body is empty. The Tensor still follows the ordinary
local ABI: `BufferDescriptor.nbytes` is the whole wire backing and
`byte_offset` is the view origin within that backing; a non-zero offset is
valid when the common Tensor validator and the session's sidecar range check
accept it. Bare host pointers are rejected for remote endpoints unless an
explicit staging API has produced a remote handle and sidecar descriptor.

Direct MPI selects a Host transport on each L4-to-L3 and L3-to-L2 hop.
On Linux, each Worker-created Host Buffer uses an anonymous memory file.
The scheduler retains the backing through completion and imports it only
on children that need it. A forwarding L3 can pass its duplicate to L2.
The ordered CONTROL lane synchronizes descriptor imports with TASK.
For early imports, a same-host L2 with `HELLO_FEATURE_STAGE_FD` acknowledges
`TASK_IMPORT_FD` with `TASK_STAGE_ACK` before the scheduler sends `TASK_STAGE`.

- `CONNECT_HOST_FD` (47) establishes one Unix sequence-packet socket per
  same-host edge during initialization. The child connects to the abstract
  address and returns the parent's one-time challenge.
- `IMPORT_HOST_FD` (48) pairs one `SCM_RIGHTS` descriptor with the owner's
  eight-byte instance ID, uint64 buffer ID and uint32 generation. The
  control payload repeats the key and adds the backing size and access.
  The child verifies the key and size and acknowledges its `MAP_SHARED`
  mapping before TASK. Subsequent views reuse that mapping in this session.
  A rank draining failed work consumes each refused packet and closes its
  descriptor. If pairing fails, the receiver closes the descriptor socket.
  Existing keys remain releasable through MPI CONTROL.
- `RELEASE_HOST_FD` (49) retires the key after outstanding uses finish.
  Only children that imported it receive the command. On process exit
  the kernel drops that process's references. The file lives until the
  last descriptor and mapping are gone.

Across hosts, or for ordinary inputs without an exportable descriptor,
the scheduler stages views after dependencies are ready. For strided
HOST/NONE views it copies only addressed elements, zeroes holes on upload
and skips holes on writeback. Both inline and chunked copies expose only
the access required by the L3 argument tag or L2 CHIP signature, within
the original Buffer grant.

A nested L3 with a local MPI child can retain private staging buffers for
forwarded Host copies. Each task sees a fresh identity. After validating that
identity, L3 binds the stable backing for downstream dispatch so a local L2
can reuse its FD mapping. Only equal sizes and access modes share a slot.
Inline slots retire after output capture, chunked slots on ordered stage close.
Failed tasks discard their slots, and uncertain native uses remain pinned
through teardown. The session retains at most 32 slots and 16 MiB. Excess
views use per-task storage. Caller-owned buffers and imported FDs keep their
original lifetimes.

The 1 MiB inline budget covers existing inline payload bytes and copied
view extents. Descriptors and CallConfig are encoded separately. Larger transfers
use the ordered chunk protocol. A mixed group waits for both descriptor
imports and uploads before posting any TASK.
Explicit inline sidecars and CPU SubWorker
arguments retain their 1 MiB limits. DAG dependencies still use the original
Buffer identities. The scheduler admits up to 512 MiB of logical views per
endpoint task and 2 GiB across active staged tasks per Worker. A group
reserves its aggregate budget before preparation. Every member must finish
input preparation before the first TASK can be posted.

The scheduler progresses these ordered CONTROL commands on the task lane.
Each command starts with a little-endian uint64 stage token scoped to this
endpoint. One generation is active at a time.

- `OPEN_HOST_STAGE` (43) declares the tensor indices, byte extents,
  and read/write directions. The receiver allocates private scratch.
  Error 2 means the token was refused. Return the budget without CLOSE.
  Error 3 means the receiver adopted the token and may hold partial
  allocations. Send CLOSE for that generation before returning the budget.
  Unknown ownership keeps the budget reserved until teardown. A stale
  or busy OPEN never replaces the active token. TASK must match both
  direction bits and provide every required input byte before execution.
- `WRITE_HOST_STAGE` (44) uploads remote input chunks of at most 4 MiB
  in order. Each carries a uint32 tensor index, uint64 offset and uint32
  length. The receiver checks all required input bytes before TASK.
- `READ_HOST_STAGE` (45) uses the same coordinates after a successful TASK.
- `CLOSE_HOST_STAGE` (46) retires the generation after download or failure.
  An empty success result confirms release. If CLOSE fails partway through,
  repeating CLOSE with the same token resumes at the first unreleased view.
  A one-byte result of 0x01 means an abandoned execution still holds
  the views. The parent keeps their bytes charged until teardown and
  fails the task without publishing outputs. Only confirmed release after
  complete readback permits publication.

## RemoteTensorDesc

```text
RemoteTensorDescWire:
  address_space:
    HOST_INLINE
    REMOTE_DEVICE
    REMOTE_WINDOW
    UB_LDST
  owner_worker_id
  buffer_id
  offset
  nbytes
  remote_addr
  rkey_or_token
  generation
  inline_payload_offset
  inline_payload_len
  flags
```

Rules:

- `ChipTensor` remains the L2 ABI. The session runner rebuilds each incoming
  `TensorWire`'s view over the local backing its descriptor names, immediately
  before `inner_worker.run()`; the L2 leaf under it materializes those into
  `ChipTensor` as it does on every path.
- The incoming `TensorWire` carries no address and no local backing. The
  session runner derives the executable local address only from the validated
  descriptor and its live buffer/import registry.
- Parent-side dependency keys use a stable logical start-address key derived at
  submit time:
  `(address_kind, owner_worker_id, buffer_id, generation, offset)`.
  `nbytes` bounds the descriptor and is kept for validation and future overlap
  detection, but it is not part of the first implementation's TensorMap lookup.
- `offset + nbytes` must fit inside the referenced handle.
- `generation` must match the parent registry entry and the remote daemon's
  live handle entry.
- For `HOST_INLINE`, `inline_payload_offset + inline_payload_len` must fit
  inside `inline_payload_bytes_len`. Ordinary staged views require
  `inline_payload_len == nbytes`. Remote handle fields (`owner_worker_id`, `buffer_id`,
  `remote_addr`, `rkey_or_token`, `generation`) are reserved and must be zero.
  Bit 8 (`HOST_STAGED`) instead identifies an out-of-line view by its TASK
  tensor index and nonzero stage token in `generation`. Both inline fields
  are zero. The declared direction and extent must match the open stage.
  Bit 0 (`HOST_INLINE_WRITEBACK`) requests a Host writeback on successful
  completion. Direct MPI sets this bit for writable staged arguments.
  For staged Host arguments on a nested Direct MPI L3 route, bit 1 indicates
  that bits 2–3 carry `TensorTransfer` (`NONE` or `H2D`) and bits 4–6 carry
  `TensorArgType`. The receiving L3 advertises this support in HELLO and
  restores both values before invoking its orchestration.
  A Direct MPI A2/A3 `host_build_graph` L2 also accepts this metadata with
  `NONE` so its Host graph can read a staged control tensor. The CHIP
  signature supplies the copy direction and the corresponding wire tag.
  TMR device orchestration requires an uploaded or mapped view.
- Bit 7 (`HOST_FD`) references an imported backing by identity. The TASK
  carries the view offset, shape, strides, tag and transfer mode without
  inline data. Host writes are directly visible, including writes made
  before failure. Device transfer (`H2D`, `NONE` or `MAP`) is independent
  of Host sharing and subject to the target runtime's checks.
- For non-`HOST_INLINE` descriptors, `inline_payload_len` must be zero.
- A tensor owned by endpoint 3 cannot be submitted to endpoint 5 unless the
  parent has first created an imported peer handle through `IMPORT_BUFFER`.
  The descriptor sent to endpoint 5 still keeps `owner_worker_id=3` and the
  original `(buffer_id, generation, offset, nbytes)` identity; endpoint 5
  resolves it through its live importer-local registry entry.
- `child_memory=1` keeps its local meaning: the data is managed by a
  next-level worker. For remote workers, ownership is resolved through the
  remote sidecar, not through a local pointer alone.

## Direct MPI L2 staging

An A3 L3 rank with an upstream MPI parent handles one parent request at
a time. Once graph submission closes, independent ready tasks within that
Run can share a device queue. Each route promotes its oldest dispatch token
after its predecessor completes. Early launch requires both the predecessor's
launch receipt and the head's native preparation receipt. The L4 request
completes after all of its child tasks and writebacks drain.

Groups, domain bindings, chunked transfers and overlapping writable Host
views keep their ordinary dispatch order. The per-route window accounts for
the subtree grant and current device capacity. Each L3 budgets Host memory
across colocated controllers and tracks receipts on its own hub.

The controller sends staging frames on the command request tag. Their
header sequence is the dispatch token, except for `TASK_ACTIVATE`, which
uses the next ordered command sequence. Tokens belong to a single route.
Progress reports use the active command sequence on the reply tag.

| Frame | Value | Payload and ordering |
| ----- | ----- | -------------------- |
| `TASK_STAGE` | 12 | TASK payload for a ready successor. The executor returns a staging receipt. |
| `TASK_STAGE_ACK` | 13 | One byte on the reply tag. 1 means no native preparation, 2 means natively prepared, 3 confirms cancellation, 4 means queued for promotion, 5 confirms an FD import and 6 rejects it. |
| `TASK_PROGRESS` | 16 | Empty for actual native launch of the active task. A little-endian `uint64` token reports a validated successor promoted to native preparation. |
| `TASK_PREPARE` | 15 | Empty. Promote the queued head after its predecessor's activation and return another receipt. |
| `TASK_IMPORT_FD` | 17 | One to eight 29-byte `IMPORT_HOST_FD` records. Pair each record with one socket packet in order. A rejected batch rolls back new mappings. |
| `TASK_LAUNCH` | 14 | Empty. Authorize early submission of the natively prepared head in device order. No separate reply. |
| `TASK_ACTIVATE` | 9 | Little-endian `uint64` dispatch token. The head returns its result and writeback via the ordered COMPLETION. |
| `TASK_CANCEL` | 10 | Empty. Retire the token without writeback and acknowledge only after safe retirement. |

Each device reports launch independently, including devices without a
successor. Completion also confirms acceptance for a fast task. Progress
and staging receipts leave the ordered completion deadline unchanged.
An executor that negotiated staging may report the current launch even
when the controller limits the route to one slot. Only a validated head
can report promotion. A cancelled head may have one promotion in flight
for an already posted command. The hub preserves the order between
staging receipts and promotions on the reply tag. A promotion before
validation or after cancellation confirmation fails the route.
When cancelling an active L2 task and its staged successors in the same
Run, the controller queues `PEER_CANCEL` before any `TASK_CANCEL` on that
route. It retries on exhausted send credit while polling existing receipts.
This lets the active task retire even when a launched successor waits on
its device event. A late successful completion confirms retirement without
publishing cancelled Host writebacks.
After posting a cancellation the controller waits
for its receipt before staging another successor, while continuing to poll
the active task. Unknown, duplicate and out-of-order tokens fail
the endpoint.

Before early launch the executor checks for an already queued cancellation
of the same token. A queued activation hands the decision to the ordered
handler, which checks for peer cancellation by command sequence before
launch. A deferred launch consumes its authorization, so a second
LAUNCH for the same token is invalid. The executor consumes commands
and acknowledges retirement in order.

For [ordered A3 Direct MPI domain activation](../comm-domain.md#declaring-domains-for-early-enqueue),
the controller checks that both adjacent runs pin the same domain generation
and target the same chips. It waits for all predecessor acceptances and
all successor native preparations before sending `TASK_LAUNCH`. A receipt
alone proves neither launch nor completion. Each L2 borrows its imported
context and all mapped windows through native retirement. Launch follows
local device order. Each completion and its output still belong to the
corresponding command sequence, even while the next task is queued.

Explicit groups and SPMD templates share the same per-target frames. The
controller checks all targets before claiming a group for staging. Every
required Host FD must already have a successful import acknowledgement
on its own L2. A cold FD keeps the whole group on the ordered preparation
barrier. The controller sends the domain identity, domain rank and scalar
position for each context. Each L2 resolves its own device pointer.

If a staged member fails local encoding, the controller rejects the
successor and keeps the route open for the preceding run. It cancels
published peers and accounts for unsent members locally. Every published
member still owns its terminal reply before the group can retire.

A successor can use `TASK_STAGE` with inline arguments or already imported
Host FDs. For an individual submission, a same-host L2 advertising
`HELLO_FEATURE_STAGE_FD` (bit 4) can import first-use Host FDs while its
predecessor runs. The scheduler reserves send credit before passing each
descriptor. It consumes one import receipt at a time before reusing the token
for another import or `TASK_STAGE`. Cancellation also waits for an outstanding
receipt so accepted mappings can be retired.
The ordered import path handles remaining descriptors at activation and
peers without this feature.

Chunked Host transfers reserve their staging budget and open
the per-endpoint stage when their run reaches the head of the FIFO.
A budget or preparation stall keeps the task at the head of its Worker
queue. Independent Workers can still advance.

Staging requires a negotiated grant above one. Invalid command phases,
tokens and payload lengths fail the endpoint. If successor processing
fails during execution, the executor requests cancellation and waits for
up to the configured session timeout for the active run to drain.
The controller retains unconfirmed run resources
until teardown.

## COMPLETION Payload

```text
sequence
error_code
error_message_len
error_message bytes
admissible_sets (uint32, negotiated success only)
host_writeback bytes (success only)
```

Rules:

- `sequence` must match the request being waited on.
- `error_code=0` means task success.
- The fixed header is 16 bytes: little-endian `uint64` sequence, `int32` error
  code, and `uint32` error-message length. When capacity reporting is
  negotiated, success carries a positive little-endian `uint32` count of
  admissible run resource sets immediately after the message. Optional
  Host writeback follows this field or, on other routes, the message.
  The tail concatenates the views marked
  `HOST_INLINE_WRITEBACK` without `HOST_STAGED` or `HOST_FD` in TASK tensor order. There is no
  separate tail length field. The receiver requires exactly the sum of those
  views' `nbytes`, bounded by the 1 MiB inline limit, before copying any output.
  With an empty message and no writeback, success is 20 bytes with
  capacity reporting and 16 bytes otherwise. A four-byte writeback
  increases those sizes to 24 and 20 bytes respectively.
- Non-zero error means task failure. The parent marks the slot failed/poisoned
  and does not dispatch downstream consumers. Error replies carry no writeback.
- `error_message` is bounded UTF-8. It should include remote host,
  `worker_id`, callable hashid, and `sequence`.
- If health expires or the process exits, the parent fabricates an endpoint
  failure completion for every in-flight sequence.

## CONTROL Payload

```text
control_name
control_version
command-specific bytes
```

Remote control frames use typed names and versioned payloads. Local mailbox
sub-command ids remain local-only and must not leak into the remote protocol.
Every `CONTROL` request produces exactly one `CONTROL_REPLY` frame with the
same `sequence`.

Required remote controls:

- `UNREGISTER_CALLABLE`
- `PREPARE_REGISTER_CALLABLE`
- `COMMIT_REGISTER_CALLABLE`
- `ABORT_REGISTER_CALLABLE`
- `PREPARE_CALLABLE`
- `ALLOC_REMOTE_BUFFER`
- `FREE_REMOTE_BUFFER`
- `COPY_TO_REMOTE`
- `COPY_FROM_REMOTE`
- `EXPORT_BUFFER`
- `IMPORT_BUFFER`
- `RELEASE_IMPORT`

Co-located Direct MPI chip controls use L3-owned shared memory for native
domain requests and results. L2 borrows the mappings while serving a command.

- `INIT_CHIP_COMM` (40) initializes the local base communicator.
- `ALLOC_CHIP_DOMAIN` (41) allocates member windows and returns slice references.
- `RELEASE_CHIP_DOMAIN` (42) revokes the references before backend release.
  If the reply is lost, L3 checks the release status in that request's mapping.

Direct MPI sends `DELEGATED_REGION` (29) to a single endpoint with
`control_version = 1` and no frame flags. The command carries a DRCT v2
allocation or release request. An intermediate L3 forwards it to the
provider's L2 rank.

Required Global CommDomain controls:

- `COMM_INIT`
- `ALLOC_DOMAIN`
- `RELEASE_DOMAIN`
- `COPY_TO_DOMAIN`
- `COPY_FROM_DOMAIN`

`COMM_INIT` validates the cluster id, node identity, communication profile,
global device ranks, and dense domain-rank table. `ALLOC_DOMAIN` is a
transaction with `PREPARE_EXPORT`, `IMPORT`, `COMMIT`, and `ABORT` phases.
Each L2 exports its local transport descriptor during prepare. L4 assembles
the complete rank-ordered table and sends it to every L3; each L3 forwards it
to its L2 children for import. No domain becomes visible to a remote task
before every node acknowledges `COMMIT`.

`RELEASE_DOMAIN` is idempotent and normally runs after the L4 DAG drain.
An allocation marked `retain_after_run` may remain live for a later L4 run
that reads kernel results; explicit release or session shutdown then performs
the same teardown.
`COPY_TO_DOMAIN` and `COPY_FROM_DOMAIN` are bounded smoke/control data
operations for a committed local window. They do not replace kernel data
movement through `CommContext`.

The register-family controls are registry-scope-aware.
`PREPARE_REGISTER_CALLABLE` carries:

```text
target_registry:
  REMOTE_TASK_DISPATCHER
  INNER_L3_WORKER
callable_kind:
  PYTHON_IMPORT
  CHIP_CALLABLE
  PYTHON_SERIALIZED  # optional negotiated extension
callable_hash_digest: uint8[32]
payload_version: uint32
payload bytes
```

Valid target/kind combinations in protocol v1:

| Target registry | Callable kind | Status |
| --------------- | ------------- | ------ |
| `REMOTE_TASK_DISPATCHER` | `PYTHON_IMPORT` | Required baseline. |
| `REMOTE_TASK_DISPATCHER` | `PYTHON_SERIALIZED` | Optional negotiated extension. |
| `REMOTE_TASK_DISPATCHER` | `CHIP_CALLABLE` | Invalid. |
| `INNER_L3_WORKER` | `PYTHON_IMPORT` | Required for inner Python callables. |
| `INNER_L3_WORKER` | `PYTHON_SERIALIZED` | Optional negotiated extension. |
| `INNER_L3_WORKER` | `CHIP_CALLABLE` | Required for inner chip callables. |

Unsupported target/kind combinations are rejected during prepare and must not
create a prepared hashid entry.

Rules:

- `REMOTE_TASK_DISPATCHER` registers callables that can be selected by future
  parent TASK frames. Only Python callable kinds are valid in this parent-facing
  registry.
- `INNER_L3_WORKER` registers callables on the session runner's
  `inner_worker = Worker(level=3)`. It is a remote-internal install target, not
  a parent-facing `CallableHandle` resolver scope. Python callables become
  valid targets for inner `submit_sub` / recursive orchestration;
  `CHIP_CALLABLE` follows the existing prepare/register path for chip workers.
  A successful inner registration never makes the hashid valid for parent TASK
  frames.
- Remote orchestration code resolves committed inner handles through the
  session-runner-local `simpler.remote_l3_session.get_inner_handle(hashid)`
  helper. The returned handle is owned by `inner_worker` and is valid only
  inside that session process.
- `PYTHON_IMPORT` payloads carry a bounded UTF-8 `module:qualname` string.
  The payload parser trims surrounding ASCII whitespace, splits on exactly one
  colon, rejects empty parts, rejects relative module names, and rejects
  `<locals>`. Module and qualname components must be Python identifiers joined
  by dots. `PYTHON_IMPORT` uses callable kind value `3`, extending the PR #891
  values `1 = CHIP_CALLABLE` and `2 = PYTHON_SERIALIZED`.

  The canonical descriptor uses the PR #891 descriptor primitive encoding:
  `uint32` fields are unsigned little-endian, and strings are encoded as
  `uint32 byte_len` followed by UTF-8 bytes. It stores:

  ```text
  REMOTE_PYTHON_IMPORT:
    uint32 descriptor_schema_version = 1
    uint32 callable_kind = 3  # PYTHON_IMPORT
    string module
    string qualname
  ```

  PR866 adds `PYTHON_IMPORT` as a stable callable kind in the PR #891 identity
  model. The parent and endpoint rebuild the same descriptor, compute
  `sha256(descriptor)`, and compare it with `callable_hash_digest` before
  staging the import.
- `PYTHON_SERIALIZED` payloads follow
  [../python-callable-serialization.md](../python-callable-serialization.md).
  They are rejected in remote protocol v1 unless parent and session explicitly
  negotiate serializer version, payload limits, Python ABI/runtime
  compatibility, and dependency/runtime compatibility. Support is optional;
  `PYTHON_IMPORT` remains the required baseline. Rejection happens before any
  staged entry is published.
- A session that does not advertise a requested callable kind rejects the
  control request before installing the hashid.
- The endpoint recomputes the canonical descriptor hashid from the staged
  descriptor/payload and rejects the control if it does not match
  `callable_hash_digest`.
- `CHIP_CALLABLE` is valid only for `INNER_L3_WORKER`. The remote frame never
  embeds a local POSIX shm name from the parent process. The endpoint validates
  the payload against the PR #891 `CHIP_CALLABLE` canonical descriptor before
  installing the hashid.
- `COMMIT_REGISTER_CALLABLE` and `ABORT_REGISTER_CALLABLE` carry
  `target_registry`, `callable_kind`, and `callable_hash_digest`.
- `UNREGISTER_CALLABLE` carries the same `target_registry`, `callable_kind`,
  and `callable_hash_digest` so cleanup is scoped to the intended registry.

`CHIP_CALLABLE` remote payload version 1 uses either inline bytes for the
simulation/small-payload path or a session-local staged blob reference for
large hardware payloads:

```text
RemoteChipCallablePayloadWire v1:
  descriptor_bytes: bytes(max=4096)
  blob_location:
    INLINE_BLOB
    STAGED_BLOB
  blob_size: uint64
  blob_sha256: uint8[32]
  inline_blob: bytes(max=control_payload_max)
  staged_blob_token: bytes(max=1024)
  reserved: uint32 = 0
```

Rules:

- `descriptor_bytes` must decode as the PR #891 `CHIP_CALLABLE` canonical
  descriptor and hash to `callable_hash_digest`.
- The descriptor's `callable_blob_sha256` must equal `blob_sha256`.
- For `INLINE_BLOB`, `inline_blob` is present, `staged_blob_token` is empty,
  `inline_blob.size == blob_size`, and the full CONTROL payload fits within
  the endpoint's negotiated payload limit.
- For `STAGED_BLOB`, `staged_blob_token` names bytes already staged in this
  session by the selected data-plane adapter, `inline_blob` is empty, and the
  staged byte length must equal `blob_size`.
- The endpoint computes SHA-256 over the executable blob bytes before install
  and rejects the prepare if it does not match `blob_sha256`.
- The descriptor's target architecture, platform, runtime, and signature hash
  are validated by the inner worker path before the hashid is committed.
- Staged bytes are owned by the prepare transaction. They are released after
  commit succeeds or after abort/cleanup confirms the hashid was not published.

The current simulation implementation supports `INLINE_BLOB`. `STAGED_BLOB`
is rejected unless a staged-blob adapter has been negotiated for the session.

Bootstrap manifest entries use the same validation model as
`PREPARE_REGISTER_CALLABLE`; the manifest only changes transport of the
already-defined fields, not callable identity semantics:

```text
inner_l3_worker[]:
  hashid: lowercase hex sha256 digest, with or without "sha256:" prefix
  target_registry: "INNER_L3_WORKER"
  kind: "PYTHON_IMPORT" | "CHIP_CALLABLE" | negotiated future kind
  payload_version: uint32 = 1

  # PYTHON_IMPORT
  target: "module:qualname"

  # CHIP_CALLABLE
  payload_hex: hex(RemoteChipCallablePayloadWire v1)
```

The runner rebuilds the register command from each manifest entry, applies the
same descriptor/hash/platform/runtime checks as post-bootstrap controls, and
installs successful entries into `inner_worker` before `HELLO READY`.
Unsupported negotiated extensions, including `PYTHON_SERIALIZED` and
`STAGED_BLOB`, are rejected rather than partially installed.

Multi-endpoint parent registration uses two-phase visibility:

1. The parent sends `PREPARE_REGISTER_CALLABLE` to every selected worker.
   Each endpoint validates the descriptor/payload, checks feature gates, stages
   any callable bytes, and records the hashid as prepared but not visible to
   TASK.
2. If every prepare succeeds, the parent sends `COMMIT_REGISTER_CALLABLE` to
   every selected worker. A successful commit makes the hashid visible to
   later TASK frames on that endpoint.
3. If any prepare or commit fails, the parent sends `ABORT_REGISTER_CALLABLE`
   to endpoints with prepared or uncertain state, keeps the hashid invisible,
   and marks workers failed when their final registry state cannot be proven.

Partial failure outcomes:

- Prepare failure on an endpoint means that endpoint did not publish the
  hashid. The parent aborts endpoints that prepared successfully and does not
  publish the handle.
- Commit failure or timeout means the parent cannot assume all endpoints have
  the same visible state. It keeps the handle unpublished, sends cleanup to any
  endpoint that may have prepared or committed, and removes endpoints with
  uncertain cleanup from eligibility for that worker/hashid pair.
- Abort or cleanup failure leaves only the affected worker/hashid pair in a
  cleanup-uncertain state. Other worker/hashid pairs remain usable if their
  state is confirmed.
- Final unregister failure leaves the worker/hashid tombstone in place. The
  same worker/hashid pair cannot be re-registered or dispatched until cleanup
  is confirmed or the endpoint is failed for the session.

Final unregister creates a parent-side tombstone for the selected
worker/hashid pairs. The hashid remains dispatchable through any other live
handle that still owns a reference. Once the final reference is dropped for an
worker, that worker/hashid pair cannot be dispatched or published by a new
handle until cleanup is confirmed, or until any non-responsive endpoint has
been removed from eligibility and marked failed. If register rollback cleanup
cannot be confirmed, that worker/hashid pair enters a cleanup-uncertain state
and is unusable for the current session.

### Remote Buffer Export and Import Controls

Direct MPI can share an L2 device allocation with a trusted consumer:

- `ALLOC_SHARED_L2_DEVICE_BUFFER` (50) takes a `uint64` logical size. Peers reject
  unknown commands before allocation. The L2 checks its deployment topology.
  A controller on another host requires Fabric V2. Only a local controller
  can receive an IPC fallback.
- The packed little-endian reply is 173 bytes. It contains two `uint64` fields
  (buffer ID and generation), a `uint8` kind (1 IPC, 2 Fabric), a `uint32`
  device ID, an `int64` SuperPoD ID (-1 for IPC), two `uint64` sizes (logical
  and mapped), and 128 handle bytes. IPC uses the first eight bytes and
  zeroes the rest. Keep the entire reply confidential.
- `LEASE_L2_DEVICE_BUFFER` takes `uint64` buffer id, generation and token, then a
  byte (1 for retain, 0 for release). L2 validates the allocation and token.
  On timeout the transport discards the late L2 reply. Release the exact token
  after consumer access and unmapping finish, even when retain was unconfirmed.
  An unconfirmed release keeps the allocation pinned until the release succeeds.

`RETIRE_L3_DEVICE_EXPORT` carries a `uint64` token, `uint8` operation (RETIRE=0,
ACK=1), then the exact buffer descriptor. L3 relays retirement to L2 without a run;
allocation teardown stays with L3. Unlike L2 release, a timed-out forwarded
command keeps its original sequence and reply until an identical retry drains it.
A terminal MPI session cannot supply missing proof. L4 retains worker/token/descriptor and phase
through pending replies; `close()` keeps the route available for matching retry.
A confirmed rejection consumes the command. Only one call per identity is in flight;
matched cleanup needing bookkeeping returns retry, and job failure reports unknown.
Successful RETIRE persists ACK with that identity before sending it. Normal L3 releases
must complete this handshake too. ACK discards only matching history with no active
lease. Lost ACK replies retry ACK alone. Repeated ACK can confirm history is absent,
not that a stranger token was retired. API return ends replay eligibility and keeps
acknowledged history bounded; unknown results retain their records.

Remote buffer export/import uses owner-stable identity plus importer-local
mapping ids. Public Python handles remain opaque; raw transport keys, HCOMM
descriptors, and UB addresses are protocol/session data, not user-visible
integers.

`EXPORT_BUFFER` is sent to the endpoint that owns the allocation:

```text
ExportBufferRequestWire v1:
  owner_worker_id: int32
  buffer_id: uint64
  generation: uint64
  offset: uint64
  nbytes: uint64
  access_flags: uint32  # bit 0 = read, bit 1 = write
  transport_profile: string(max=128)
  reserved: uint32 = 0
```

Rules:

- `owner_worker_id` must match the endpoint that receives the control.
- `buffer_id` and `generation` must name a live owner allocation.
- `offset + nbytes` must fit inside that allocation and `nbytes` must be
  non-zero.
- `access_flags` must request at least one supported access bit and no unknown
  bits.
- `transport_profile` must match a profile advertised by the owner worker
  for this session.
- The control may create or reuse a transport registration for the same
  `(buffer_id, generation, offset, nbytes, access_flags, transport_profile)`.
  There is no separate public release-export command in v1; the owner worker
  releases export registrations when the owner allocation is physically freed
  after all imports and slot refs have drained.

On success, `EXPORT_BUFFER` returns:

```text
ExportBufferResultWire v1:
  owner_worker_id: int32
  buffer_id: uint64
  generation: uint64
  address_space: uint32  # REMOTE_WINDOW or UB_LDST
  offset: uint64
  nbytes: uint64
  export_id: uint64
  remote_addr: uint64
  rkey_or_token: uint64
  ub_ldst_va: uint64
  access_flags: uint32
  transport_profile: string(max=128)
  transport_descriptor: bytes(max=4096)
  reserved: uint32 = 0
```

`export_id` is an opaque session-local capability issued by the owner worker.
For the simulation profile it may be the only meaningful token. For RoCE/HCCS
it identifies the HCOMM/RDMA memory registration described by
`rkey_or_token` and `transport_descriptor`. For UB it may also carry a
validated `ub_ldst_va`. `REMOTE_DEVICE` is not a valid export result address
space because peer workers consume the export through a window or UB mapping,
not by dereferencing the owner's local device pointer.

`IMPORT_BUFFER` is sent to the worker that will consume the peer buffer. Its
payload carries the owner-produced export descriptor plus the importer target:

```text
ImportBufferRequestWire v1:
  importer_worker_id: int32
  requested_access_flags: uint32
  export_desc: ExportBufferResultWire v1
  reserved: uint32 = 0
```

Rules:

- `importer_worker_id` must match the worker that receives the control.
- `requested_access_flags` must be a non-empty subset of
  `export_desc.access_flags`.
- The importer must advertise the same `transport_profile` and support
  `export_desc.address_space`.
- The importer validates `owner_worker_id`, `buffer_id`, `generation`,
  `offset`, `nbytes`, `export_id`, transport metadata, and access flags before
  publishing a mapping in its local import registry.
- A live import makes the buffer range data-eligible on the importer worker.
  Without a live import, non-owner workers remain ineligible for descriptors
  that name the owner's allocation.
- The dependency key for an imported handle remains the owner identity
  `(address_kind, owner_worker_id, buffer_id, generation, offset)`. The
  importer worker id and `import_id` are mapping details, not producer/consumer
  identity. This keeps tasks on different endpoints ordered when they touch the
  same physical remote buffer at the same logical start offset.

On success, `IMPORT_BUFFER` returns:

```text
ImportBufferResultWire v1:
  importer_worker_id: int32
  owner_worker_id: int32
  buffer_id: uint64
  generation: uint64
  import_id: uint64
  address_space: uint32  # REMOTE_WINDOW or UB_LDST
  offset: uint64
  nbytes: uint64
  remote_addr: uint64
  rkey_or_token: uint64
  ub_ldst_va: uint64
  access_flags: uint32
  transport_profile: string(max=128)
  import_descriptor: bytes(max=4096)
  reserved: uint32 = 0
```

`import_id` is opaque and unique within
`(session_id, importer_worker_id)`. The parent stores it inside the imported
`RemoteBufferHandle`; user code does not inspect it. TASK descriptors built
from the imported handle carry the original owner identity and the importer
mapping metadata from `ImportBufferResultWire`. The session runner rejects a
TASK descriptor if the corresponding importer-local mapping is no longer live.

`RELEASE_IMPORT` is sent to the importer worker:

```text
ReleaseImportRequestWire v1:
  importer_worker_id: int32
  owner_worker_id: int32
  buffer_id: uint64
  generation: uint64
  import_id: uint64
  reserved: uint32 = 0
```

Rules:

- `importer_worker_id` must match the endpoint that receives the control.
- The request releases only the importer-local mapping. It never frees the
  owner allocation and never invalidates imports on other endpoints.
- The parent sends `RELEASE_IMPORT` only after all slot refs captured from the
  imported handle have drained. If user code requests release earlier, the
  parent marks the imported handle released and defers the control.
- The endpoint may treat release of an already-released matching import as
  idempotent success. A mismatched owner, buffer, generation, or import id is a
  control failure.
- The reply has empty `result_bytes`.

Multi-endpoint import setup is owner-first and rollback-aware:

1. The parent sends `EXPORT_BUFFER` to the owner worker.
2. The parent sends `IMPORT_BUFFER` to each selected importer worker.
3. If any import fails, the parent sends `RELEASE_IMPORT` to importers that
   succeeded. If cleanup cannot be confirmed, those importer mappings enter an
   import-cleanup-uncertain state and the affected endpoint/buffer pair is
   unusable for new TASK dispatch in the current session.
4. `FREE_REMOTE_BUFFER` on the owner marks the owner handle released but
   defers physical free while exports, imports, or slot refs are live.
5. All three controls are state-changing command-lane controls and serialize
   with TASK on their target endpoint.

## CONTROL_REPLY Payload

```text
sequence
control_name
control_version
error_code
error_message_len
error_message bytes
result_bytes_len
result_bytes
```

Rules:

- `sequence` must match one in-flight `CONTROL` request on the same endpoint.
- `control_name` and `control_version` must match the request being answered.
- `error_code=0` means the control succeeded and `result_bytes` contains the
  command-specific result, if any.
- Non-zero `error_code` means the remote session did not apply the requested
  state change, except where the versioned command contract explicitly permits
  partial state changes. For example, `OPEN_HOST_STAGE` can accept a token and
  allocate some views before failing. `CLOSE_HOST_STAGE` can release a subset
  of views before failing. Both cases require cleanup with the original token.
- `error_message` is bounded UTF-8. It should include remote host,
  `worker_id`, `control_name`, and `sequence`.
- `result_bytes` uses the same canonical encoding rules as other remote
  payloads. For example, `ALLOC_REMOTE_BUFFER` returns a buffer id,
  generation, address space, size, and transport-specific export metadata.
- If health expires or the process exits, the parent fabricates a failed
  `CONTROL_REPLY` for every in-flight control sequence.

Control waits follow the task timeout policy by default. Direct MPI has
command-specific recovery for [buffer leases and export retirement](#remote-buffer-export-and-import-controls)
and [delegated Region control](../l3-l2-orch-comm.md#3-control-path).
For `DELEGATED_REGION`, an allocation timeout fails the transport. A release
timeout retires the reply sequence so a late reply is discarded. While the
route remains available, the Host can retry release with the same session,
transaction and provider path on a new sequence.

## Ordering

Each endpoint has one ordered command lane. Runtime state-changing requests use
this lane even when their bulk bytes are staged through a separate data plane.
The remote session observes parent-to-runner requests in increasing `sequence`
order, and state changes caused by a request happen-before later requests on
the same endpoint. Reply frames carry the answered request sequence and become
visible only after the corresponding request side effects.

The baseline endpoint admits at most one TASK in flight. State-changing CONTROL
frames serialize with that TASK and are not applied concurrently with
`inner_worker.run()`. This keeps callable registry visibility, buffer release,
import release, and domain lifetime consistent with the local one-mailbox
model.

A Direct MPI controller can send a header-only `PEER_CANCEL` with the in-flight
L2 task's sequence on the command request tag. Before submission or ordered
activation, the executor checks queued cancellations and buffers successor
frames in FIFO order. It forwards cancellation to its native run. When the
lane confirms cancellation before launch and the run retires safely, the
executor sends one failed `COMPLETION` without output and keeps the command
lane open. Unconfirmed retirement fails the endpoint without acknowledging
the task. Completion or a cancellation request alone carries no Fabric
reclamation proof. A global domain owner releases its window only after
every participant confirms unmap.

`HEALTH` frames are not state-changing command-lane requests. The parent uses a
separate health lane, RDMA completion health signal, or transport-native
keepalive so a long-running TASK does not block liveness observation. Health
success does not imply task completion; task completion is only a matching
`COMPLETION` frame.

Health expiry is an endpoint failure for the current session:

- If a TASK or CONTROL is in flight, the parent fabricates the matching failed
  `COMPLETION` or `CONTROL_REPLY` with bounded endpoint-failure text.
- If no command is in flight, the endpoint is removed from the schedulable set
  before new work can be assigned to it.
- Later health frames from the same endpoint do not automatically make it
  schedulable again. Recovery requires creating a new remote session or an
  explicit future reconnect protocol.
- Pending slots whose final eligible set becomes empty after health expiry are
  failed rather than dispatched to an ineligible endpoint.

All transports must provide the following visibility rules:

- Task payload writes are visible before the task doorbell.
- Remote output writes are complete before the completion frame is visible.
- Parent completion reads happen before dependent task dispatch.
- Control request payload writes are visible before the control doorbell.
- Control side effects are visible before the matching `CONTROL_REPLY`.
- Register-family controls and `UNREGISTER_CALLABLE` serialize with TASK
  dispatch on the same endpoint. A successful commit reply happens-before later
  TASK frames that use the hashid. A successful final-unregister reply
  happens-before later same-hashid re-registration or dispatch on the affected
  endpoint.
- Health messages may be observed while a TASK is running, but they must not
  expose or mutate task, callable, buffer, or domain state.

RoCE and HCCS can satisfy this with SEND/RECV ordering plus explicit flush or
completion requirements. UB LD/ST paths require explicit memory fences around
doorbell and completion state transitions.

## Bounds and Fuzz Tests

The frame codec must reject:

- bad magic or unsupported version;
- payload length larger than configured maximum;
- truncated frame headers or payloads;
- tensor/scalar counts that overflow decoded payload size;
- descriptor offsets outside the referenced handle;
- `HOST_INLINE` payload offsets or lengths outside the inline byte arena;
- non-`HOST_INLINE` descriptors with non-zero inline payload lengths;
- a remote TASK argument that carries a local backing (any `backend_kind` other
  than `REMOTE_SIDECAR`), or a Tensor whose `byte_offset + extent` exceeds its
  whole backing;
- stale generations;
- unknown control names or control versions;
- completion sequence mismatch;
- control reply sequence or control-name mismatch.
