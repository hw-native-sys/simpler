# Direct MPI protocol

[Direct MPI](../direct-mpi.md) routes frames between each scheduler and
its children. The parent uses `RemoteL3Endpoint` and `MpiDirectTransport`.
MPI tags separate requests, replies, health and lifecycle events. Local
mailboxes use `LocalMailboxEndpoint` and the [local frame layout](../worker-manager.md#34-frame-layout).

## Frames

All ranks must run the same version of Simpler. Each MPI message carries a
36-byte frame header followed by the payload.

```text
FrameHeader:
  magic = "SLR3"
  frame_type =
    HELLO | TASK | CONTROL | CONTROL_REPLY | COMPLETION | HEALTH | SHUTDOWN | CANCEL_TASK | PEER_CANCEL
    TASK_IMPORT_FD | TASK_STAGE | TASK_STAGE_ACK | TASK_PROGRESS | TASK_PREPARE | TASK_LAUNCH | TASK_ACTIVATE | TASK_CANCEL
  session_id
  worker_id
  sequence
  payload_bytes
  flags
```

Rules:

- The receiver validates `magic` before reading payload fields.
- `session_id` protects against stale frames from prior sessions.
- `worker_id` must match the logical endpoint selected by the parent scheduler.
  In Direct MPI, each CPU SubWorker of an L3 or L4 has a level-0 rank and
  its own command lane. Python maps a declared `subworker_id` to a dense
  `worker_id` slot for registration and submission. Control errors and
  cleanup reports identify the SubWorker by its declared ID.
- `TASK` and state-changing `CONTROL` requests use the ordered command
  lane with a monotonic `sequence` per endpoint. `HELLO` and `SHUTDOWN`
  use the lifecycle tag.
- Each executor runs a heartbeat thread that sends empty `HEALTH` frames on
  the MPI health tag with its own sequence counter. The parent checks the
  time since the last heartbeat even when the route is idle. A nested L3
  receives `CANCEL_TASK` (8) on the same health tag from its parent.
- An L2 receives `PEER_CANCEL` (11) for an active task on the ordered
  `COMMAND_REQUEST` tag. `TASK_CANCEL` (10) uses that tag to retire a staged
  successor by token.
- Reply frames such as `COMPLETION` and `CONTROL_REPLY` carry the sequence of
  the request they answer. They do not allocate a new command sequence.
- `payload_bytes` is bounds-checked before allocation or decode.
- Unknown frame types, unsupported flags and oversized payloads fail the session.

## Wire Encoding

Remote frames encode `CallConfig`, address-free tensor views and their remote
descriptors using the wire layout below. The [local mailbox](../task-flow.md#mailbox-argument-layout)
uses fixed-size tensor slots.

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
- Writers set reserved fields to zero. Readers reject nonzero values.

SLR3 encodes the following `CallConfigWire` fields in order. The Calendar
PGO mode selects training on a miss (`0 = default`, `1 = graph_only`,
`2 = disabled`). Each chip's HBG orchestration selects its own outer bucket.
A zero ring size leaves the size unspecified. Positive sizes are in MiB.

```text
enable_chip_swimlane: int32
enable_core_swimlane: int32
enable_dump_args: int32
enable_pmu: int32
enable_dep_gen: int32
enable_scope_stats: int32
core_swimlane_ring_size_mib: int32
calendar_pgo_mode: int32
output_prefix: string(max=1024)
```

Use the same build for both peers. The remote codec writes eight `int32` fields and a length-prefixed
`output_prefix`. Workers receive capacity settings at initialization.

The [local mailbox](../worker-manager.md#34-frame-layout) copies all 1,056 bytes of
`CallConfig` directly (`=8i1024s` in Python). The ring size starts at offset
24, the PGO mode at 28 and the 1,024-byte output directory at 32.
The [local run-state entry](../worker-manager.md#34-frame-layout)
holds dispatch identity separately from the request frame.

A remote TASK argument is a `TensorWire`, defined with the rest of the TASK
payload below.

The session runner decodes these wire records into a local `CallConfig` and a
wire `TaskArgs` before starting the inner Worker run. Each tensor becomes a
`Tensor` over the allocation or import window selected by the validated
descriptor. Its `byte_offset` is relative to that allocation or window.
An imported buffer keeps the window origin, length and access granted
at import. Dependencies use the original allocation identity. L3 can
forward this tensor to a child. Conversion to `ChipTensor` happens at
the L2 leaf.

## HELLO Payload

Before the HELLO exchange, the supervisor bounds each rank's startup
time at the admission gate. The application sends its monotonic
`startup_deadline` to the same-host supervisor in `joined`. The supervisor
subtracts the time it received each rank's `ready` from the earlier of the
application and supervisor deadlines. It sends the resulting nonnegative
duration as `startup_budget_s` in `initialize_l2`. The rank adds this duration
to the local time it **sent** `ready` and shortens its deadline if necessary.
This charges the outbound delay conservatively and avoids comparing clocks
across hosts.

The application resolves the Worker tree and root settings before launch.
Its supervisor starts the executor ranks through MPICH. Each executor
uses its assigned rank, subtree and settings. Before sending `ready` to
the supervisor, non-root schedulers verify and install the source archives
provided in `startup_artifacts`. The application joins as
rank 0. The supervisor admits executors after the join.

An executor sends `HELLO` on the lifecycle tag after local initialization
and preparation of its child routes. The root publishes pending programs
through the [registration controls](#control-payload) once the routes are
ready. A successful `Worker.init()` confirms installation on all selected
targets.

```text
session_id
worker_id
comm profile
feature flags
ready_state
```

The parent treats the endpoint as schedulable only after the `HELLO` exchange
confirms `ready_state=READY`, matching `session_id` and `worker_id`, and
compatible feature sets.

Both peers must agree on the
owner-relative offsets of imported windows and the explicit L2 drain
status in task completions. Every TASK includes the callable
reference count, even when zero.

`READY` is a scheduling barrier. A session that can answer liveness probes but
has not completed prestart reports a non-ready state and must not receive TASK
frames.

For A2/A3 and A5 Direct MPI L2 routes under a standalone or nested L3, bit 3 of the HELLO feature flags
advertises task staging. Bits 32–63 carry the unsigned resource grant,
including the running task. The controller caps it by its own per-route
budget. A grant of one permits serial execution. A negotiated positive
grant enables capacity reporting on successful completions. A staging route
requires both the capability bit and a positive grant. Both fields must be
zero on routes that did not request staging.

An L4 and its child L3 use the same bit and grant to negotiate
[callback staging](#two-l4-requests-to-the-same-l3). The L3 grant
includes the active request and is capped at two. It is local to that route.
Each L2 continues to report its own device capacity to its L3.

## TASK Payload

```text
callable_hash_digest: uint8[32]
config: CallConfigWire
args: RemoteTaskArgsWire
```

`RemoteTaskArgsWire` carries the argument tensors, remote tensor descriptors,
scalars, domain context bindings, callable references and optional inline bytes.

TASK frames carry the raw digest from the submitted parent-facing
`CallableHandle.hashid`. Every submitted tensor carries the caller's tag and
transfer request in its [descriptor flags](#remotetensordesc). The receiver
restores both for execution or forwarding. Explicit task dependencies and
`no_dep` stay with the submitting scheduler.

Direct MPI CPU SubWorkers use the same Host transport planner as NEXT_LEVEL.
Each hop selects the transport independently, including in a nested L3.
A Worker cannot mix MPI and Mailbox endpoints in one SUB pool. It can mix
same-host and remote MPI ranks. The callable signature and target IDs do
not depend on the transport.

For a same-host endpoint with a connected descriptor socket, eligible
Host views use the original backing. The parent sends its descriptor with
`IMPORT_HOST_FD` once per endpoint, storage identity and generation.
Only an acknowledged import can be reused. TASK then carries view metadata
including bounds, offset, shape, strides and access. `RELEASE_HOST_FD`
retires the mapping after use. These views incur no upload, writeback or
staging charge, including for small tensors and large offsets.

Both paths check INPUT against writable elements in owner coordinates
before pinning. Stride gaps do not count as elements. Use only declared
elements and release callback views before returning. The planner keeps
aliases together. If a writable span could expose INPUT through a gap,
or an alias lacks an exportable FD, that storage uses copies. A task can
mix shared and copied storage.

Only copied views count toward the 512 MiB limits on arena and writeback
per task. The arena includes each mapping through its last referenced byte,
counts overlapping prefixes once and omits gaps between disjoint mappings.
Writeback counts each writable extent. When both totals fit in 1 MiB,
TASK carries the inline arena and COMPLETION returns writable views in
argument order. Otherwise the copied views use `HOST_STAGED`. OPEN names
each connected set of mapping prefixes by its first copied tensor index,
with the union of its directions. The stage covers the lowest view offset
through the last referenced byte. Each descriptor supplies its view extent,
stage token and mapping origin in the arena (`inline_payload_offset`).
The receiver validates this layout and restores omitted prefixes privately.

Before pinning, admission checks every member and whether the pool can fit
the entire request. Dispatch accounts for the chosen endpoints against
the Worker's 2 GiB in-flight staging budget. A temporary shortage waits.
A group that cannot fit even in an idle pool is rejected. After dependencies
retire, the parent uploads readable elements only. Keep pinned sources
stable through preparation, including any wait for send credit. A retry
reuses the encoded frame. For staged dense input the parent can encode
directly from the source in chunks of at most 4 MiB. No group member starts
until all required imports and uploads have succeeded.

For all staged Host views, the parent merges adjacent and overlapping element
intervals separately for upload and readback within each region. Skipping
an output-only prefix or suffix advances the upload cursor without sending
its contents when the receiver guarantees fresh zeros. Otherwise the sender
fills holes with zeros in bounded frames. Each progress turn uploads at most one chunk
or advances over one hole. Readback can jump directly to the next interval.
Holes remain private zeros, even when restoring an omitted leading prefix.
The planning budget is 4096 runs per task before merging, reserving one
entry per tensor. A view that exceeds the remaining budget uses its full span in the
declared direction and an element mask. One helper per active endpoint builds
these masks and gathers data after OPEN while other routes can progress.
Both paths retain the full logical reservation and group preparation barrier.

After success, result validation and any required CLOSE acknowledgment,
the parent publishes only writable elements of copied views. Failure or
cancellation discards unpublished copies. Already successful group members
are not rolled back. Shared writes can be visible even on failure. A failed
producer blocks pending dependents and invalidates dependent results.
Drain running accesses before release. If completion cannot be confirmed,
retain the backing until teardown. Restore or overwrite any affected shared
data before reusing it in a later Run.

On the copy path, SUB images up to 4 MiB use fresh heap storage initialized
from the incoming data or zero-filled. Larger images use lazy private mappings. At 128 MiB or above the SUB can use its own
memfd, never exported to the parent, to release consumed pages in place.
If unavailable, anonymous storage retains the full image until CLOSE. The
parent endpoint can retain one empty vector of up to 4 MiB for a single
backing. For a larger single backing it can retain a private scratch memfd
and mapping up to 512 MiB. On the MPI path this file stays in the parent. Truncation
to zero releases the pages on success, failure or cancellation. If allocation
or truncation fails the endpoint drops the mapping. Hosts without a runtime
`memfd_create` symbol also use ordinary private storage. Each new image
starts zeroed, including gaps.

Native MPI can have up to four matched receives in flight, each bounded by
the wire frame limit. Replies from independent ranks can progress separately.
Each slot keeps a separate buffer for frames up to 4096 bytes so that
short acknowledgments do not shrink the larger chunk buffer.
For large CONTROL replies the native receiver transfers ownership of the
completed frame to the route. Only after validation and use can the endpoint
return its buffer. One idle receive allocation bounded by the frame limit
may be retained across routes. When a single dense INOUT range of at
least 128 MiB uses MPI chunks, a private result mapping and the receiver
advertises page reclamation, the parent uses
`TAKE_HOST_CHUNK` (53) with the same coordinates as `READ_HOST_STAGE`.
Each request consumes the next contiguous range. Its arrival acknowledges
the preceding synchronous send. The SUB can punch holes in the private
file for whole pages before the new range. Its size and virtual addresses
do not change. If reclamation fails, CLOSE still releases the image. Replaying consumed bytes is invalid. Ordinary reads
without a consuming transfer remain repeatable.

On this MPI readback path, the parent allocates result pages only as
validated chunks arrive. Each
mapping can have one outstanding private copy of at most 4 MiB while the
next request is in flight. The parent polls for completion before consuming
the next reply or committing. After the final outcome, truncation can also
run off the scheduler. It holds the mapping and reservation until retirement.
One task reuses its helper across chunks and truncation. A readback helper
never accesses MPI or the caller's buffer. The 2 GiB Worker budget permits
at most 16 concurrent readback helpers. If the readback helper cannot
start, the parent copies the validated chunk inline. Failure to start a
fragmented-view preparation helper aborts preparation and triggers release.
Frames from a given source are dispatched in probe order across all tags.
Each ordered command retains its original completion deadline.

Native MPI may reuse a completed send allocation on its own route. Only
frames larger than 1 MiB and allocations no larger than a full 4 MiB
WRITE_HOST_STAGE including its frame, control and chunk headers qualify.
Each route retains at most one such allocation. The hub caps total idle
send capacity at the configured pending frame byte limit, separately
from the wire credit for queued and in-flight frames.

Each CPU SUB reuses one frame buffer on its serialized command lane. The buffer
grows to the largest observed frame within the wire limit. Uploads borrow a
read-only slice until the stage copy completes. Readback copies the requested
range into the frame before sending. Heartbeats use separate storage.
During coordinated job failure a SUB stops polling a pending MPI request,
drops its private stages and reports local cleanup. The isolated rank keeps
the unfinished request and its wire storage alive until supervisor teardown.
A cleanup report does not confirm task completion or authorize writeback.

The ordered `MPI_SUB_CONTROL` command carries the Python callable registration or
unregistration before dispatch. CPU ranks may run on a different host from
their direct parent. They own no devices and do not participate in Fabric domains.

For a nested L3, `RemoteL3Endpoint` builds the payload from `TaskSlotState`
and sends it through `MpiDirectTransport`. The receiving dispatcher resolves
the digest in its registry, materializes the tensor views from their sidecar
descriptors and starts the inner Worker run with the resolved program.

`RemoteTaskArgsWire` contains the following fields.

```text
tensor_count: uint32
scalar_count: uint32
tensors: TensorWire[tensor_count]
remote_desc: OptionalRemoteTensorDescWire[tensor_count]
scalars: uint64[scalar_count]
domain_count: uint32
domain_contexts: DomainContextBindingWire[domain_count]
reference_count: uint32
references: CallableRefWire[count] or CcuBindingWire[count]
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

The low 31 bits of `reference_count` give the entry count. With bit 31 clear,
each entry is a `CallableRefWire` (32 bytes). With bit 31 set, the list holds
1 to 4,096 CCU bindings for a co-located A5 L2. Each `CcuBindingWire` is 20
bytes packed in little-endian order, with a nonzero uint64 allocation ID,
a nonzero uint64 registration ID and a uint32 definition ID below UINT32_MAX.
L3 checks the registration handles and records their domains before submission.
L2 checks each binding against its live registrations. Each (allocation ID,
definition ID) pair occurs at most once.

Each `TaskArgs.add_handle()` contributes one opaque 32-byte reference in
insertion order. A nested scheduler resolves each reference against its
live registrations and exposes the borrowed handle through `args.handle(i)`.
The target set stays within the receiving subtree and the sender's grant.
Repeated references retain their positions. The maximum is 4,096 references
per task. Only scheduler tasks carry callable references. CPU SubWorker tasks
require `reference_count = 0`.

With no domain bindings, callable references or inline bytes, three zero
`uint32` words follow the scalars. Binding one zero scalar gives this tail.

```text
01 00 00 00              domain_count = 1
01 02 03 04 05 06 07 08  owner_instance_id
09 00 00 00 00 00 00 00  domain_id = 9
02 00 00 00 00 00 00 00  generation = 2
01 00 00 00              domain_rank = 1
00 00 00 00              scalar_index = 0
00 00 00 00              reference_count = 0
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

Each tensor's `remote_desc[i]` identifies a Host transfer, a registered
allocation or an imported window. A `REMOTE_SIDECAR` placeholder has an empty body. The
executor uses the descriptor to find the live backing. The tensor carries
the upper bound of the permitted range and the view geometry, including its byte offset. The view
extent must fit both the backing and the descriptor range. A process-local
pointer cannot identify storage in another rank.

Direct MPI selects a Host transport on each L4-to-L3 and L3-to-L2 hop,
including hops to CPU SubWorkers.
On Linux, ordinary `Worker.create_buffer()` arguments use anonymous memory
files. [Explicit remote allocations](#resident-buffer-controls) have a
separate registry and support named peer imports.
The scheduler retains the backing through completion and imports it only
on children that need it. A forwarding L3 can pass its duplicate to L2.
The ordered CONTROL lane synchronizes descriptor imports with TASK.
For early imports, a same-host L2 with `HELLO_FEATURE_STAGE_FD` acknowledges
`TASK_IMPORT_FD` with `TASK_STAGE_ACK` before the scheduler sends `TASK_STAGE`.
A refused batch consumes its remaining packets and undoes only new mappings,
in reverse order. For both single and batched imports, failed rollback
terminates the route after attempting each independent release. Earlier
imports remain registered for teardown.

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
and skips holes on writeback. Both inline and chunked transfers check the
invocation tag against the original Buffer grant. Private input copies are
read-only. A pure output skips upload and uses a separate read-write buffer
so the callee can consume its own results. Only writeback touches the
destination. Shared FD mappings retain their original grants. A declared
CHIP direction must match the invocation tag.

A nested L3 with a local MPI child can retain private staging buffers for
forwarded Host copies. Each task sees a fresh identity. After validating that
identity, L3 binds the stable backing for downstream dispatch so a local L2
can reuse its FD mapping. Only equal sizes and access modes share a slot.
Inline slots retire after output capture, chunked slots on ordered stage close.
Failed tasks discard their slots, and uncertain native uses remain pinned
through teardown. The session retains at most 32 slots and 16 MiB. Excess
views use per-task storage. Caller-owned buffers and imported FDs keep their
original lifetimes.

NEXT_LEVEL and SUB use one planner for preflight and dispatch. For each
storage identity, count the union of overlapping copied ranges once. Count
each writable extent separately for writeback. A task stays inline when
the arena plus existing inline bytes and the total writeback each fit in
1 MiB. For example, two identical zero-offset 768 KiB inputs take 768 KiB
inline. Two identical 300 MiB inputs reserve one 300 MiB stage.
Descriptors and CallConfig are encoded separately.

SUB callbacks retain mapping prefixes and original offsets. Ordinary Worker
copies use compact regions. Overlapping read-only views bind to a single
Buffer with relative offsets and any required element alignment padding.
A read-only H2D snapshot that overlaps a Host control writer gets a separate
copy. Program inputs already bound to a snapshot use their heap offsets
for admission. Exact repeats share a slot, while separate snapshots are
charged separately even when their original views overlap. Other overlapping
writable Worker copies remain invalid. A mixed
group waits for both descriptor imports and uploads before posting any TASK.
Explicit inline sidecars retain their 1 MiB limit. DAG dependencies still
use the original Buffer identities. The scheduler admits up to 512 MiB of
logical copies per endpoint task and 2 GiB across active staged tasks per Worker. A group
reserves its aggregate budget before preparation. Every member must finish
input preparation before the first TASK can be posted.

The scheduler progresses these ordered CONTROL commands on the task lane.
Each command starts with a little-endian uint64 stage token scoped to this
endpoint. One generation is active at a time.

- `OPEN_HOST_STAGE` (43) declares the tensor indices, byte extents,
  and read/write directions. Each region uses its first tensor index.
  The receiver allocates private scratch. Empty success enables ordinary
  chunks. A one-byte result advertises optional capabilities for this
  allocation. Bit 0 guarantees zeroed gaps. Bit 1 allows consuming reads
  with page reclamation. All other bits are reserved.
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
  repeating CLOSE with the same token visits only the remaining views.
  A one-byte result of 0x01 means an abandoned execution still holds
  the views. The parent keeps their bytes charged until teardown and
  fails the task without publishing outputs. Only confirmed release after
  complete readback permits publication.

`ZERO_HOST_RANGE` (55) uses the same token, index, offset and byte count as
`WRITE_HOST_STAGE` with no trailing data. A positive count can span the
remaining region, including holes larger than 4 MiB. Only a stage advertising
zeroed gaps accepts it, at its exact input cursor before TASK.
The command advances that cursor and returns an empty acknowledgment.
Reusable Worker buffers and single-chunk INOUT reject it.

For one dense, MPI-staged Host tensor with both read and write access and an
extent of at most 4 MiB, the ordered lane combines each pair of controls.
The same preparation barrier and writeback rules apply.

- `OPEN_HOST_INOUT` (51) carries the token followed by 1 byte to 4 MiB of
  input. It creates a private copy for tensor zero. The length is the
  declared extent. OPEN errors have the
  same ownership semantics as command 43.
- `CLOSE_HOST_INOUT` (52) carries just the token. After successful TASK
  completion the receiver retires the stage and returns its full byte range.
  Only a successful reply with the exact expected length confirms the
  result and release. The parent keeps the private reply until the final
  writeback check. Failure or cancellation before readback uses command
  46 to discard the stage. A late result cannot commit a cancelled task.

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
  before the inner Worker run. The L2 leaf materializes those views into
  `ChipTensor` as it does on every path.
- The incoming `TensorWire` carries no address and no local backing. The
  session runner derives the executable local address only from the validated
  descriptor and its live registry.
- Every `RemoteTensorDesc.flags` sets bit 1 (`TENSOR_ARG_PRESENT`).
  Bits 2–3 encode `TensorTransfer` and bits 4–6 encode `TensorArgType`,
  including on resident allocations and imported windows. The receiver
  rejects missing metadata, invalid tags and unsupported transfers.
  Device arguments require `NONE`.
- A remote buffer dependency key uses the address kind, `owner_worker_id`,
  `buffer_id` and `generation`. Its offset field is zero. The scheduler
  compares view footprints in owner coordinates using the descriptor offset,
  shape, strides and element size. Overlapping reads and writes can depend
  on one another even when their starting offsets differ. Only `HOST_INLINE`
  sidecars include the descriptor offset in the key.
- An owner or imported descriptor must match a live generation on the
  target worker. Its range must fit the handle. The sender adds the window
  origin to the handle-relative view offset. Both the wire tensor and the
  sidecar carry this absolute offset so overlap checks use owner coordinates.
  The executor checks that the two offsets agree and subtracts the window
  origin when constructing the local view. For a window starting at byte
  2048, wire byte 2052 becomes byte 4 in the receiving orchestration.
- For `HOST_INLINE` without `HOST_STAGED` or `HOST_FD`, the range
  `inline_payload_offset + inline_payload_len` must fit inside
  `inline_payload_bytes_len` and `inline_payload_len == nbytes`.
  Remote handle fields (`owner_worker_id`, `buffer_id`,
  `remote_addr`, `rkey_or_token`, `generation`) are reserved and must be zero.
  Bit 8 (`HOST_STAGED`) instead identifies an out-of-line view by its TASK
  tensor index and nonzero stage token in `generation`. Its inline length is
  zero. The inline offset locates the copied mapping in the logical arena.
  Worker views in one region use the same origin and backing size. Validate directions and extents against
  the open stage, combining overlapping prefixes as described above.
  Bit 0 (`HOST_INLINE_WRITEBACK`) must match whether the invocation tag
  permits writes. Writable staged arguments copy back on success.
  A Direct MPI `host_build_graph` L2 on A2/A3 or A5 accepts `NONE` so
  its Host graph can read a staged control tensor.
  TMR device orchestration requires an uploaded or mapped view.
- Bit 7 (`HOST_FD`) references an imported backing by identity. The TASK
  carries the view offset, shape, strides, tag and transfer mode without
  inline data. Both inline fields are zero. Host writes are directly visible,
  including writes made before failure. Device transfer (`H2D`, `NONE` or `MAP`) is independent
  of Host sharing and subject to the target runtime's checks.
- For non-`HOST_INLINE` descriptors, `inline_payload_len` and bits 0, 7
  and 8 must be zero.
- A `REMOTE_DEVICE` descriptor names the targeted owner. The tensor's
  buffer descriptor specifies its memory space. A `remote_malloc` allocation
  uses `HOST` and defaults to `H2D` for a CHIP call. A borrowed Device view
  uses `DEVICE/NONE` and must match its registered buffer descriptor.
- For a peer window, the target is the importer. The descriptor retains
  the original owner, buffer ID and generation. The importer uses those
  fields and the mapping token to find its live mapping. Direct MPI exports
  `REMOTE_WINDOW` for this path.
- `child_memory=1` keeps its local meaning: the data is managed by a
  next-level worker. For remote workers, ownership is resolved through the
  remote sidecar, not through a local pointer alone.

## Two L4 requests to the same L3

An L3 with staging-capable L2 children can negotiate up to two parent
requests. Both L4 graphs must close with one ordinary call to the same
child. A single slot, direct control, diagnostics or a chunked parent
transfer keeps the calls ordered through completion.

The L3 builds graphs serially. After submitting the first graph it sends
`TASK_PROGRESS` and continues receiving staging commands while waiting for
the result. A `TASK_STAGE` receipt on this route covers the callback frame
only. `TASK_LAUNCH` may build the next graph if capacity still permits it.
Only L2 can attest native preparation and device submission.

The staging token owns the child Run, its callable arguments and cancellation
binding. `TASK_ACTIVATE` takes over that Run for ordered reply and writeback.
If the grant narrowed or cleanup intervened, activation submits the deferred
graph once. A cancellation signals its Run immediately. Retirement that
depends on the front Run waits until the front result has been published.
The parent can receive the first result while the second kernel is executing.
If the second callback still holds the graph lock, writeback completes
before replying and the second submission takes ownership of a single
pending cleanup for the first request's private Host copies. Activation
or cancellation joins that submission and runs the cleanup. Cleanup errors
retain the original sequence number.

## Direct MPI L2 staging

Once graph submission closes, independent ready tasks within that
Run can share a device queue. Each route promotes its oldest dispatch token
after its predecessor completes. Early launch requires both the predecessor's
launch receipt and the head's native preparation receipt. The L4 request
completes after all of its child tasks and writebacks drain.

Within a single graph, groups, domain bindings, chunked transfers and
overlapping writable Host views keep their ordinary dispatch order. The per-route window accounts for
the subtree grant and current device capacity. Each L3 budgets Host memory
across colocated controllers and tracks receipts on its own hub.

The controller sends staging frames on the command request tag. Their
header sequence is the dispatch token, except for `TASK_ACTIVATE`, which
uses the next ordered command sequence. Tokens belong to a single route.
Progress reports use the active command sequence on the reply tag.

| Frame | Value | Payload and ordering |
| ----- | ----- | -------------------- |
| `TASK_STAGE` | 12 | TASK payload for a ready successor. The executor returns a staging receipt. |
| `TASK_STAGE_ACK` | 13 | One byte on the reply tag. 1 means no native preparation, 2 means ready for launch (native preparation on L2, callback admission on L3), 3 confirms cancellation and retirement, 4 means queued for promotion, 5 confirms an FD import, 6 rejects it and 7 reports a retained L2 preparation. |
| `TASK_PROGRESS` | 16 | Empty for native launch on L2 or graph submission on L3. A little-endian `uint64` token reports a validated successor promoted to native preparation. |
| `TASK_PREPARE` | 15 | Empty. Promote the queued head after its predecessor's activation and return another receipt. |
| `TASK_IMPORT_FD` | 17 | One to eight 29-byte `IMPORT_HOST_FD` records. Pair each record with one socket packet in order. A rejected batch rolls back new mappings. |
| `TASK_LAUNCH` | 14 | Empty. Authorize the prepared L2 task or the next L3 graph in FIFO order. No separate reply. |
| `TASK_ACTIVATE` | 9 | Little-endian `uint64` dispatch token. The head returns its result and writeback via the ordered COMPLETION. |
| `TASK_CANCEL` | 10 | Empty. Prevent writeback. Reply with `CANCELLED` after safe retirement or `RETAINED` for an unlaunched L2 task held for CCU cleanup. |

Only an L2 that has closed admission may return `RETAINED`. The controller
fails the task and can coordinate the CCU stop over the same route. The
executor keeps the token, run and Host mappings until reclamation control
13 succeeds. A retained receipt never confirms resource release.

When an ordinary Run precedes a CCU task on one L2, staging can validate
the successor, but native CCU preparation waits for activation after the
ordinary Run retires. This keeps rollback and the stop barrier with the
Run that owns the CCU bindings, regardless of which handle L3 waits on first.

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
For separate runs, a successor's `TASK_CANCEL` may arrive first. An L2
still polling the active task signals cancellation to the launched
successor and keeps polling for `PEER_CANCEL` on the active task.
When the active task succeeds, the L2 sends its completion before waiting
for the successor to retire. A cancellation request cannot force a running
kernel to exit. The L2 must confirm retirement before acknowledging it.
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

For [ordered A3 and A5 Direct MPI domain activation](../comm-domain.md#declaring-domains-for-early-enqueue),
the controller checks that both adjacent runs pin the same domain generation
and target the same chips. Once the predecessor closes submission and
all its tasks reach acceptance without a known error, each L2 can receive
`TASK_LAUNCH` independently. The controller requires that L2's native
preparation receipt even if FIFO permission predates `TASK_STAGE`.
Other L2s may still be preparing. A receipt alone proves neither launch
nor completion. Each L2 borrows its imported
context and all mapped windows through native retirement. Launch follows
local device order. Each completion and its output still belong to the
corresponding command sequence, even while the next task is queued.

Groups submitted with a list of `TaskArgs` or a `GroupTaskArgs` template
use the same per-target frames. The controller checks all targets before
claiming a group for staging. Every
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
  separate tail length field. The receiver checks the exact sum of writable
  view extents against the tail and the 1 MiB inline limit before copying any
  output. For NEXT_LEVEL this is the sum of the descriptors' `nbytes`.
  A SUB inline descriptor counts a mapping prefix in `nbytes`, but its
  writeback starts at the tensor offset and includes only the view extent,
  including any stride gaps. Only writable elements are committed.
  With an empty message and no writeback, success is 20 bytes with
  capacity reporting and 16 bytes otherwise. A four-byte writeback
  increases those sizes to 24 and 20 bytes respectively.
- Non-zero error means task failure. The parent marks the slot failed/poisoned
  and does not dispatch downstream consumers. Error replies carry no writeback.
- A Direct MPI L2 reports `error_code=2` when it stops accepting tasks
  while holding Region resources. A nested L3 relays a validated child
  drain on the current Run to L4 with `error_code=3`. The receiver accepts
  code 2 only from L2 and code 3 only from L3. The owning Host blocks
  further work but still allows Region release. Diagnostic text does not
  determine admission.
- A nested L3 reports code 4 when it retains an abandoned Run's inputs,
  including a shared FD or borrowed domain with no inline bytes. Code 5
  carries the same obligation together with the child drain of code 3.
  The parent records both facts before processing any Host close reply.
  Neither code establishes physical END. The Worker stops dispatch and
  keeps the nonterminal Runs that can still depend on that queue alive
  through tree teardown. Already terminal Runs keep their original result.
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
- [Resident buffer controls](#resident-buffer-controls) allocate Host storage
  on a selected child and share windows between co-located ranks.
- `ALLOC_L2_DEVICE_BUFFER` (34) allocates the requested byte count on L2.
  Its reply contains the buffer ID and generation as two `uint64` values.
- `FREE_REMOTE_BUFFER` (7), `COPY_TO_REMOTE` (8) and `COPY_FROM_REMOTE` (9)
  implement release and transfers for both kinds of allocation. Each request
  identifies the worker, buffer and generation. Copies also specify the
  offset and length.

Co-located Direct MPI chip controls use L3-owned shared memory for native
domain requests and results. L2 borrows the mappings while serving a command.

- `INIT_CHIP_COMM` (40) initializes the local base communicator.
- `ALLOC_CHIP_DOMAIN` (41) allocates member windows and returns slice references.
- `RELEASE_CHIP_DOMAIN` (42) revokes the references before backend release.
  If the reply is lost, L3 checks the release status in that request's mapping.
- `CHIP_CCU` (56) carries a 56-byte header (allocation and generation as
  uint64, operation as uint32, 32-byte callable digest, int32 result).
  Operations 5 and 9 register a callable with the base communicator and
  a definition with a specific domain, respectively. Both include a uint64
  registration context, a uint32 member count and a uint32 member index.
  Operation 9 adds a uint32 definition ID. A list of uint32 communicator
  ranks follows in domain order.
  Operations 11, 12 and 13 confirm producer stop, stop missions and reclaim
  owners, respectively. These requests contain only the header with all
  other fields zero. L3 collects every participant's acknowledgement before
  advancing. A timed-out barrier can be replayed on a healthy route using a
  new command sequence. A registration timeout leaves the outcome unknown.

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

The application registers a program on the root Worker or a child
reference. A child reference selects the registration scope in the
application process. The root routes the installation down the selected
branches. Registration before `init()` and live registration after
`init()` use the same commands.

`PREPARE_REGISTER_CALLABLE` contains these fields in wire order.

```text
target_registry: uint32
callable_kind: uint32
callable_hash_digest: uint8[32]
payload_version: uint32 = 1
payload_length: uint32
payload: uint8[payload_length]
```

Each target registry accepts one wire kind. Other combinations fail
during prepare, before a prepared entry becomes visible.

| Target registry | Callable kind | Destination |
| --------------- | ------------- | ----------- |
| `REMOTE_TASK_DISPATCHER` (1) | `PYTHON_IMPORT` (3) | An orchestration run on the receiving scheduler. |
| `REMOTE_CHIP_WORKER` (3) | `CHIP_CALLABLE` (1) | A chip program run on the receiving L2. |
| `WORKER_SUBTREE` (4) | `PYTHON_SERIALIZED` (2) | An installation for selected descendants of the receiving scheduler. |

A direct SubWorker receives its serialized callback through
`MPI_SUB_CONTROL`. For example, an L4 registering an L3 orchestration
targets that L3's dispatcher. Registering a chip or SubWorker program
below that L3 sends a subtree request to the same scheduler. The L3
then issues the appropriate direct control to its own L2 or SubWorker.

```text
L4 root                         L3 scheduler                  leaves
kind="orch", level=3  --------> REMOTE_TASK_DISPATCHER
kind="chip"           --------> WORKER_SUBTREE -------------> REMOTE_CHIP_WORKER
kind="sub", level=2   --------> WORKER_SUBTREE -------------> MPI_SUB_CONTROL
```

`WORKER_SUBTREE` carries a registration envelope. Its wire kind describes
the envelope, while the enclosed program may be a chip program, imported
orchestration or [serialized SubWorker callback](../python-callable-serialization.md).

```text
acquisition_token: uint8[16]
header_bytes: uint32
header: UTF-8 JSON [kind, targeted, paths, remaining_seconds]
program: remaining bytes
```

Each acquisition gets a fresh token. The header identifies the program
kind (`chip`, `orch` or `sub`) and whether selection was explicit.
Each path lists zero-based positions in the declared child sequences,
relative to the receiver. The receiver verifies every path and the
execution role at its end. The program bytes hold the chip image, UTF-8
import path or serialized Python payload respectively.

The sender includes its remaining startup budget, or JSON `null` for a
live registration. The receiver measures the interval from prepare
receipt and caps it at its own startup deadline. Prepare verifies
`sha256(payload)` against `callable_hash_digest`. Commit installs the
program recursively and records the handle under the envelope digest.
A parent can pass this digest in `TaskArgs`. The receiver exposes the
borrowed handle through `args.handle(i)` for that invocation. Only the
dispatcher digest can select the scheduler's own TASK entry.

Direct registration follows these validation rules.

- `PYTHON_IMPORT` payloads carry a bounded UTF-8 `module:qualname` string.
  The payload parser trims surrounding ASCII whitespace, splits on exactly one
  colon, rejects empty parts, rejects relative module names, and rejects
  `<locals>`. Module and qualname components must be Python identifiers joined
  by dots. `PYTHON_IMPORT` uses callable kind value `3`, alongside
  values `1 = CHIP_CALLABLE` and `2 = PYTHON_SERIALIZED`.

  The canonical descriptor uses the standard primitive encoding.
  `uint32` fields are unsigned little-endian, and strings are encoded as
  `uint32 byte_len` followed by UTF-8 bytes. It stores:

  ```text
  REMOTE_PYTHON_IMPORT:
    uint32 descriptor_schema_version = 1
    uint32 callable_kind = 3  # PYTHON_IMPORT
    string module
    string qualname
  ```

  The parent and endpoint rebuild the same descriptor, compute
  `sha256(descriptor)`, and compare it with `callable_hash_digest` before
  staging the import.
- For direct registrations the endpoint recomputes the canonical descriptor
  hashid from the staged descriptor or payload and rejects the control if it
  does not match `callable_hash_digest`.
- `REMOTE_CHIP_WORKER` checks that the receiver is an L2 and validates
  the executable against the canonical `CHIP_CALLABLE` descriptor.
  The parent sends the executable bytes directly.
- `COMMIT_REGISTER_CALLABLE` and `ABORT_REGISTER_CALLABLE` carry
  `target_registry`, `callable_kind`, and `callable_hash_digest`.
- `UNREGISTER_CALLABLE` carries the same `target_registry`, `callable_kind`,
  and `callable_hash_digest` so cleanup is scoped to the intended registry.

Direct MPI uses `INLINE_BLOB` for a version 1 remote chip payload.
The wire codec recognizes `STAGED_BLOB`, which the executor rejects at
prepare time.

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

- `descriptor_bytes` must decode as the `CHIP_CALLABLE` canonical
  descriptor and hash to `callable_hash_digest`.
- The descriptor's `callable_blob_sha256` must equal `blob_sha256`.
- For `INLINE_BLOB`, `inline_blob` is present, `staged_blob_token` is empty,
  `inline_blob.size == blob_size`, and the full CONTROL payload fits within
  the endpoint's negotiated payload limit.
- The endpoint computes SHA-256 over the executable blob bytes before install
  and rejects the prepare if it does not match `blob_sha256`.
- The descriptor's target architecture, platform, runtime, and signature hash
  are validated by the inner worker path before the hashid is committed.

Each parent applies two-phase registration to the new MPI registry entries
for one registration. An existing direct installation only acquires another
local reference. Each scheduler repeats the procedure for its own children
when committing a subtree.

1. The parent sends `PREPARE_REGISTER_CALLABLE` to every selected worker.
   Each endpoint validates the descriptor/payload, checks feature gates, stages
   any callable bytes, and records the hashid as prepared but not visible to
   TASK.
2. If every prepare succeeds, the parent sends `COMMIT_REGISTER_CALLABLE` to
   every selected worker. A successful commit makes the registration available
   to later TASK frames in the requested scope.
3. If any prepare or commit fails, the parent withholds the handle. It uses
   `ABORT_REGISTER_CALLABLE` to discard staged entries and
   `UNREGISTER_CALLABLE` to release installed references. Aborting a staged
   entry cannot remove a committed reference.

The parent serializes registration and release of the same digest through
the last control reply and any rollback. After a successful final release,
a new registration installs the callable again. It never revives an old
handle.

For `WORKER_SUBTREE`, each acquisition has a separate envelope digest.
The parent aborts a prepare if it never attempted commit. Once it attempts
commit, it sends unregister on rollback, including after a lost reply.
The receiving scheduler releases the handle installed for that envelope
or discards the staged envelope if commit did not finish. If recursive
installation failed and rollback was unconfirmed, the scheduler reports
that failure on unregister even when it has no handle. The parent blocks
the program digest and isolates that scheduler. Registrations of the same
program in overlapping subtrees have independent release obligations.

A direct L2 registration has one release per confirmed installation.
The parent unregisters confirmed commits and aborts other attempted
prepares. If a chip commit is unconfirmed, decrementing a reference could
consume an earlier registration. The parent blocks the digest even if
abort succeeds.

Unconfirmed rollback or final release blocks reuse of the affected
program digest for the session. When the affected child is a scheduler,
its parent rejects single and group submissions that include that child.
The control channel stays open for cleanup. Other live handles can still
run on healthy children. Close and rebuild the session to recover.

### Resident buffer controls

A parent uses the ordered command lane for [resident remote buffers](buffers.md#resident-remote-buffers).
The allocation identity consists of the owner worker ID (`int32`), buffer ID
and generation (both `uint64`). The parent binds the original handle to its
Worker instance and MPI session. It checks this binding before issuing
a control or publishing a task.

| Control | Request | Successful result |
| ------- | ------- | ----------------- |
| `ALLOC_REMOTE_BUFFER` (6) | Positive byte count (`uint64`) | Allocation identity, address space, size, address, token and UB address. The executor owns the Host allocation. |
| `FREE_REMOTE_BUFFER` (7) | Allocation identity | Empty |
| `COPY_TO_REMOTE` (8) | Allocation identity, offset and length (both `uint64`), then the bytes | Empty |
| `COPY_FROM_REMOTE` (9) | Allocation identity, offset and length | Requested bytes |
| `EXPORT_BUFFER` (10) | Allocation identity, offset, length, access flags and profile | Export descriptor with the owner identity, range, export ID, access and transport metadata |
| `IMPORT_BUFFER` (11) | Importer worker ID, requested access flags and export descriptor | Importer and owner identities, import ID, mapped range, access and transport metadata |
| `RELEASE_IMPORT` (12) | Importer worker ID, allocation identity and import ID | Empty |

The three window requests and the export and import descriptors end with a
zero `uint32` reserved field. The access mask uses bit 0 for read and bit 1
for write. Both export and import require a nonempty subset of the original
grant. The `direct_mpi` profile carries the owner's POSIX shared memory name
in the export descriptor. The importer must share the owner's namespace.
It attaches the mapping without taking responsibility for unlinking it.

Each importer assigns strictly increasing, nonzero import IDs within a
session. The parent checks that the TASK mapping token equals the import
ID and that the reply matches the requested importer, allocation, range
and access. Only a confirmed reply permits the parent to publish a handle
or send `RELEASE_IMPORT` if local handle creation fails. An unconfirmed
import or release stops further work and keeps the owner reference until
session teardown.

The parent can retire an owner handle while existing imports are live.
It defers `RELEASE_IMPORT` until the last task using that mapping retires.
It defers `FREE_REMOTE_BUFFER` until all imports and all accepted uses of
the allocation have retired. A peer mapping has its own import ID and
lifetime. Each local mapping has a distinct descriptor so imports can differ
in range and access. On child submission the scheduler tracks dependencies
using the original allocation identity and the window's byte origin.
If the executor cannot confirm that child tasks have stopped, it keeps
their mappings alive until native teardown completes.

### Device buffer leases and export retirement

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
  payloads. The command determines the result layout.
- If health expires or the process exits, the parent fabricates a failed
  `CONTROL_REPLY` for every in-flight control sequence.

Control waits follow the task timeout policy by default. Direct MPI has
command-specific recovery for [buffer leases and export retirement](#device-buffer-leases-and-export-retirement)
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
frames serialize with that TASK. Callable registration, buffer release and
domain lifetime changes wait for the inner Worker run to finish.

A Direct MPI controller can send a header-only `PEER_CANCEL` with the in-flight
L2 task's sequence on the `COMMAND_REQUEST` tag. Before submission or ordered
activation, the executor checks queued cancellations and buffers successor
frames in FIFO order. It forwards cancellation to its native run. When the
lane confirms cancellation before launch and the run retires safely, the
executor sends one failed `COMPLETION` without output and keeps the command
lane open. Unconfirmed retirement fails the endpoint without acknowledging
the task. Completion or a cancellation request alone carries no Fabric
reclamation proof. A global domain owner releases its window only after
every participant confirms unmap.

### Recovery by resource

Each Worker records the pending owners for the current session and generation.
A reply can retire one use without returning the underlying allocation.
These decisions require no new coordination with unrelated endpoints.

| Resource | Responsible party and confirmation | On failure |
| -------- | ---------------------------------- | ---------- |
| Host argument or device loan | The submitting Run keeps its references through last use. Group binding rolls back newly acquired references in reverse order. | An explicit refusal leaves ownership local. An ambiguous TASK or staging send retains the dispatch until confirmed retirement or teardown. |
| Execution slot and prepared objects | The executor cancels pending members and drains launched work. A wait timeout leaves execution unchanged. | An L2 that cannot prove retirement fails the route. A nested L3 can report failure before draining successors. A cancellation receipt still requires their retirement. |
| Chunked copy | The receiver owns each view under the OPEN token. The sender keeps the reservation through the last private copy and CLOSE. | Release independent views even if one fails. Retry an answered partial CLOSE on the same token. A missing ordered reply leaves the reservation charged. Never replay TASK or consumed chunks. |
| Device export | The importer returns the lease and acknowledges the retired export by token and descriptor. | After confirmed retirement retry only the outstanding ACK. An unresolved registration without an identity-safe inverse remains quarantined. |
| Fabric window | Every node tracks its prepared ranks. The coordinator waits for UNMAP from all involved nodes before RELEASE. | An empty result confirms the phase. A single byte `01` defers it while a use is active. Resume only pending participants. A malformed reply, lost route or uncertain native free leaves the owner quarantined. |
| CCU terminal cleanup | Confirm all producers stopped (11), stop all missions (12), then reclaim the stopped owners (13). | Peers in one phase progress concurrently. Retry only outstanding participants on the same live session using the idempotent CCU controls. |

Fabric and CCU share a per-transaction record of pending participants.
Every participant must confirm the current phase before the next one starts.
An interruption while joining the peers preserves the confirmations already
received. Each Run retains its own Host mappings until its last use, even
when the application waits for a failed successor first.

If allocation fails before a global domain is published, the coordinator
keeps the same generation and execution fence. When a participant explicitly
defers unmap or release, Worker close resumes the outstanding steps before
transport teardown. An unknown Fabric release stays unconfirmed and is never replayed.

The original failure remains associated with the task. A cleanup error names
the outstanding step and participants. Session failure travels on the independent
failure channel. Missing or mismatched rank reports cannot certify cleanup.
A recovered heartbeat grants no right to reuse storage.

The parent monitors `HEALTH` frames independently of the ordered command
lane, including while a task runs. Only a matching `COMPLETION` frame
confirms task completion.

The progress engine treats health expiry as a transport failure. It
wakes blocked waiters and starts coordinated failure handling. A later
heartbeat cannot revive the session.

The following visibility rules apply to Direct MPI.

- The executor receives the full task payload before dispatch.
- The executor completes output writes before publishing completion.
- The parent consumes a completion before dispatching dependent tasks.
- Control side effects are visible before the matching `CONTROL_REPLY`.
- Register-family controls and `UNREGISTER_CALLABLE` serialize with TASK
  dispatch on the same endpoint. A successful commit reply happens-before later
  TASK frames that use the hashid. A successful final-unregister reply
  happens-before later same-hashid re-registration or dispatch on the affected
  endpoint.
- Health messages may be observed while a TASK is running, but they must not
  expose or mutate task, callable, buffer, or domain state.

## Bounds and Fuzz Tests

The frame codec must reject:

- bad magic or unsupported version;
- payload length larger than configured maximum;
- truncated frame headers or payloads;
- tensor, scalar or callable reference counts that exceed limits or available bytes
- descriptor offsets outside the referenced handle;
- ordinary inline payload ranges outside the inline byte arena, or
  `HOST_STAGED` views outside the corresponding logical stage arena;
- non-`HOST_INLINE` descriptors with non-zero inline payload lengths;
- a remote TASK argument that carries a local backing (any `backend_kind` other
  than `REMOTE_SIDECAR`), or a Tensor whose `byte_offset + extent` exceeds
  the upper bound in `buffer.nbytes`;
- stale generations;
- unknown control names or control versions;
- completion sequence mismatch;
- control reply sequence or control-name mismatch.
