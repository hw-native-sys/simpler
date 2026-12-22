# Callable Identity Registration

This document defines callable identity for local hierarchical workers and
chip registration across nested Local Mailbox and Direct MPI workers.
`hashid` is the stable identity across the parent process and its local child
worker processes. Integer execution slots are target-worker internals and are
not exposed through public APIs, task slots, or mailbox task frames.

Related background:

- [python-callable-serialization.md](python-callable-serialization.md)
- [callable-ipc-dynamic-register.md](callable-ipc-dynamic-register.md)

`callable-ipc-dynamic-register.md` is a historical note for the earlier
cid-based IPC design; the hashid identity contract in this document is the
source of truth. For remote dispatch, see the [Direct MPI protocol](direct-mpi/protocol.md).

See the [Chinese lifecycle guide](zh-cn/design/callable-identity-registration.md) for a nested registration example.

## Overview

Hierarchical callable registration needs to handle two cases that a public
integer callable id cannot model safely:

1. A higher-level task may depend on lower-level callables that are only known
   at run time. For example, a parent orchestration callable may depend on a
   child `ChipCallable`.
2. Worker-local execution slots may differ across child workers. A parent or
   orchestration function must not depend on those slot values being inherited
   or consistent.

The local worker design is register-before-dispatch:

```text
bootstrap workers
register callable identities
install target-local digest -> slot mappings
prewarm chip executable state when applicable
dispatch tasks by callable handle
target worker resolves handle hashid to its local slot
```

Runtime demand-fetch is not part of the local worker contract. A child never
pauses task execution to ask its parent for a missing callable binary;
registration must materialize the target-local identity mapping before
dispatch. For chip targets, the local implementation also prewarms executable
state before first use when startup or dynamic register control reaches the
child before dispatch.

The chip child loop requires a prewarmed callable slot at dispatch:
`TASK_READY` and `PREPARE_READY` consume only a slot staged via `_CTRL_PREPARE`
(dynamic register) or via the startup snapshot (initial callables, prepared
before `INIT_READY`). Reaching either task state for an unprepared callable slot
is a control-flow error and fails loudly rather than lazily materializing the
callable in the dispatch path. This registration prewarm is distinct from
two-frame endpoint `FRAME_STAGED` and from runtime-native run preparation. The
child never fetches missing callable bytes from the parent.

### Chip Executable Prewarm

Chip callable registration separates identity installation from executable
materialization. A successful registration installs the target-local
`hashid -> local_slot` mapping. For runtimes that need device-side executable
state before the first dispatch, `register_callable()` also prewarms that state
before returning success.

For `tensormap_and_ringbuffer`, this prepare-ahead step runs a private AICPU
entry, `simpler_aicpu_register_callable`, after the orchestration SO bytes and
child kernel addresses have already been staged. The host passes a small
`RegisterCallableArgs` descriptor (callable id, orch-SO device address/size,
entry/config symbol names) extracted from the staged `CallableState` — not a
full `Runtime`. The AICPU entry may materialize the orchestration SO into a
temporary file, `dlopen` it, resolve the entry/config/bind symbols, and
populate `orch_so_table_[callable_id]`. It must
stop before any real task execution: it does not call the orchestration entry,
does not configure runtime arguments from user task inputs, does not create a
`RuntimeContext`, does not enter runtime scopes, and does not submit scheduler or
AICore work. `dlopen` may still run ELF or C++ static constructors; the
contract is that prewarm does not explicitly invoke orchestration logic.

`host_build_graph` does not support AICPU callable prewarm. Its orchestration
SO is resolved on the host during prepare, so there is no AICPU
`orch_so_table_` entry to populate and no AICPU dlopen accounting to update.
The internal prewarm hook for that runtime is a no-op success.

Host-visible cache-hit state is committed only after the device-side SO load
has succeeded. Until that commit happens, the next real run must treat the
callable as load-required rather than advertising an AICPU cache hit. If
prewarm fails, `register_callable()` fails and rolls back the callable
registration it just created. If a first real run performs the same load as a
fallback, it follows the same success-before-commit rule. Reusing a
`callable_id` slot after unregister forces the next prewarm or real run to
reload and replace the AICPU table entry for that slot.

`aicpu_dlopen_count` is host telemetry, not proof that the AICPU completed
`dlopen`. Validation must also rely on an AICPU-side signal, such as a log from
the SO-load helper, or on a follow-up real run that reuses a non-empty
`orch_so_table_[callable_id]` with reload disabled.

Introduce `hashid` as the stable callable identity:

```text
hashid = sha256:<64 lowercase hex characters>
```

### Target Namespace

`target_namespace` names the target registry domain that can resolve a
`CallableHandle`. It is scoped to the `Worker` instance that returned the
handle. It is not globally unique, not user-supplied, and not part of
`hashid`.

The namespace answers "which resolver owns this handle?" It is not a raw
worker id, not an affinity selector, and not by itself a platform/runtime
identity. Platform and runtime compatibility for chip callables is encoded in
the `CHIP_CALLABLE` descriptor fields and revalidated by the target.

Local namespace values:

| Namespace | Callable kind | Resolver domain |
| --------- | ------------- | --------------- |
| `LOCAL_CHIP` | `CHIP_CALLABLE` | Chip execution registry. |
| `LOCAL_PYTHON` | `PYTHON_SERIALIZED` | Python dispatch registry. |

`LOCAL_CHIP` is used for an L2 `ChipWorker`, direct L3 chip children created
from `device_ids`, and descendant chip registries reached by the existing
recursive `ChipCallable` cascade. All targets in one `LOCAL_CHIP` install must
accept the descriptor's `target_arch`, `platform`, and `runtime`. If a future
Worker supports heterogeneous chip targets, incompatible groups must use
separate namespaces or fail registration.

`LOCAL_PYTHON` is used for Python-capable child loops owned by this Worker:
SUB children and next-level Worker-child dispatch loops. It updates the
parent-owned Python dispatch registry for those children. It does not populate
an inner Worker's own `_callable_registry`; callables owned by an inner Worker
are registered on that inner Worker separately.

`Worker.register` derives `target_namespace` from the target object and the
Worker topology:

- `ChipCallable` targets produce `LOCAL_CHIP`.
- Python callable targets produce `LOCAL_PYTHON`.

Submit APIs validate that the selected execution path can resolve the handle's
namespace. For example, `submit_next_level` on an L3 Worker with chip children
requires `LOCAL_CHIP`, while `submit_next_level` on an L4 Worker child path
requires a Python dispatch handle. The receiving child mailbox derives its
resolver namespace from the selected child path: chip child loops resolve
against `LOCAL_CHIP`, and SUB children plus next-level Worker-child Python loops
resolve against `LOCAL_PYTHON`. Local task frames carry only the raw `sha256`
digest because each current child path has exactly one resolver domain.

Each target namespace owns a private mapping:

```text
identity_table:
  hashid -> local_slot

slot_table:
  local_slot -> executable callable state
```

Rules:

- `hashid` is valid across the parent and local child workers.
- `local_slot` is valid only inside the target namespace that allocated it.
- Public APIs and task records carry `CallableHandle`, not local slots.
- Local mailbox task frames carry the raw 32-byte digest, not `hashid` strings
  or slots.
- A parent, scheduler, `Orchestrator`, or user orchestration function must not
  know a child worker's `hashid -> local_slot` mapping.
- Registering the same `hashid` with a different descriptor or payload digest
  is an error.
- Public `Worker.register` calls are not deduplicated. Repeated calls may
  return distinct `CallableHandle` objects with the same `hashid`.
- A target may deduplicate executable state by `hashid` internally, but it must
  preserve independent public handle lifetimes with a target-local refcount.

## Canonical Descriptor

`hashid` is computed over canonical descriptor bytes:

```text
hashid = sha256(canonical_descriptor_bytes)
```

The canonical byte stream is versioned and deterministic:

- All integers are unsigned little-endian.
- Strings are UTF-8 encoded as `uint32 byte_len` followed by bytes.
- Byte arrays are encoded as `uint32 byte_len` followed by bytes.
- Lists are encoded as `uint32 count` followed by items in descriptor order.
- Map-like data is not allowed in descriptors.
- Optional fields use `uint8 present` followed by the value when present.
- Enum fields use fixed `uint32` values defined by the descriptor schema.
- Every descriptor starts with `uint32 descriptor_schema_version` and
  `uint32 callable_kind`.

Descriptor enum values:

| Field | Value | Meaning |
| ----- | ----- | ------- |
| `callable_kind` | `1` | `CHIP_CALLABLE` |
| `callable_kind` | `2` | `PYTHON_SERIALIZED` |

The implementation uses internal helpers for descriptor construction and
hashing:

```python
chip_descriptor = build_chip_callable_descriptor(
    target=chip_callable,
    platform=platform,
    runtime=runtime,
)

python_descriptor = build_python_serialized_descriptor(serialized_payload)

chip_hashid = compute_callable_hashid(chip_descriptor)
python_hashid = compute_callable_hashid(python_descriptor)
```

`Worker.register` computes the descriptor and `hashid`. User code does not
provide a hashid override.

Canonical descriptor schemas:

```text
CHIP_CALLABLE:
  descriptor_schema_version
  callable_kind
  target_arch
  platform
  runtime
  callable_blob_sha256: uint8[32]
  signature_schema_hash: uint8[32]

PYTHON_SERIALIZED:
  descriptor_schema_version
  callable_kind
  payload_format_version
  serializer_id
  payload_sha256: uint8[32]
```

For `CHIP_CALLABLE`:

- `target_arch` is the architecture directory selected from the platform,
  such as `a2a3` or `a5`.
- `platform` is the Worker's configured platform id, such as `a2a3sim`,
  `a2a3`, `a5sim`, or `a5`.
- `runtime` is the Worker's configured runtime name.
- `callable_blob_sha256` is computed over the exact contiguous
  `ChipCallable` bytes addressed by `buffer_ptr()` and `buffer_size()`.
- `signature_schema_hash` is the semantic digest of the public chip entry
  signature, defined below.

`CHIP_CALLABLE` identity deliberately excludes build provenance and component
digests from the canonical descriptor:

- `callable_blob_sha256` covers the contiguous `ChipCallable` payload,
  including fixed header fields, the public signature, the orchestration
  binary, and embedded child kernel binaries. Separate `orch_so_sha256` and
  `kernel_binary_sha256[]` values would be redundant for identity. They may be
  recorded as diagnostic or cache metadata outside the canonical hash.
- `compiler_id` and `compiler_version` describe how bytes were produced, not
  the bytes that will execute. Including them would make byte-identical
  callables produce different hashids.
- `runtime_abi_version` is not part of this schema because the repository does
  not define a stable runtime ABI version constant that targets can validate.
  `target_arch`, `platform`, `runtime`, and payload validation are the local
  execution gates.

Any schema change must use a new `descriptor_schema_version` rather than
changing this schema in place.

`signature_schema_hash` is encoded as the raw 32-byte SHA-256 digest in the
descriptor. Logs and diagnostics may render it as `sha256:<64 hex>`. The
digest input uses the same canonical primitive rules as descriptors:

```text
CHIP_SIGNATURE_SCHEMA_V1:
  uint32 signature_schema_version = 1
  uint32 sig_count
  uint32 arg_direction[sig_count]
```

`arg_direction` values are the stable `ArgDirection` enum values:

| Value | Meaning |
| ----- | ------- |
| `0` | `SCALAR` |
| `1` | `IN` |
| `2` | `OUT` |
| `3` | `INOUT` |

The signature hash covers `ChipCallable.signature_[0:sig_count_]` and
`sig_count_` only. It does not cover task-time tensor shapes, data types,
runtime `CallConfig`, child `CoreCallable` signatures, function names, or
executable bytes. Those executable and structural bytes are covered by
`callable_blob_sha256`. Targets must reject a descriptor whose
`signature_schema_hash` does not match the signature decoded from the
`ChipCallable` blob.

`PYTHON_SERIALIZED` covers the existing serialized Python callable route,
including importable functions, lambdas, closures, nested functions, and
callable objects supported by the serializer. Its identity is the serialized
payload identity:

- `payload_format_version` and `serializer_id` identify the existing Python
  callable payload envelope and serializer.
- `payload_sha256` is computed over the exact serializer output bytes. For
  `CLOUDPICKLE`, these are the bytes returned by `cloudpickle.dumps(target)`,
  not the `SPYC` envelope header.

`payload_format_version` is the Python callable wire payload version from
[python-callable-serialization.md](python-callable-serialization.md). The
current value is `1`, matching the `SPYC` header version. Targets validate that
the staged payload header agrees with the descriptor fields before installing
the callable.

`serializer_id` uses the same value space as the `serializer` field in the
`SPYC` Python callable payload header defined by
[python-callable-serialization.md](python-callable-serialization.md):

| Value | Name | Serializer output |
| ----- | ---- | ----------------- |
| `1` | `CLOUDPICKLE` | `cloudpickle.dumps(target)` bytes |

This document does not define a separate serializer registry.

`PYTHON_SERIALIZED` hashids are not semantic Python-code identities. Recreating
an equivalent lambda or closure and serializing it again may produce different
payload bytes and therefore a different hashid. This is acceptable: the handle
identifies the concrete serialized callable payload that was registered.

## Runtime Contracts

Registration returns a callable handle, not an integer child slot:

```python
handle = Worker.register(callable)
```

Every eligible endpoint in a registration's scope must install the callable
before dispatch. A chip registration covers the Worker's chip-bearing
subtrees. For a Python SubWorker function or a remote dispatcher, `workers`
can restrict the registration to selected children.
`orch.submit_next_level(..., worker=...)` and
`orch.submit_next_level_group(..., workers=...)` require exact submit-time
placement; they do not define registration scope. NEXT_LEVEL placement uses
stable worker ids. For a local child, use the ID returned by `add_worker(...)`.
For an L3 chip, use the chip index. For a [Direct MPI L4](direct-mpi.md),
use the L3 index in the deployment's `children` list.

`CallableHandle` is the public callable token returned by registration:

```python
CallableHandle(
    hashid: str,
    kind: Literal["CHIP_CALLABLE", "PYTHON_SERIALIZED"],
    target_namespace: str,
)
```

The handle is an opaque parent-side registration object. Its `hashid` is the
stable callable identity used in task frames. Repeated registrations with
the same descriptor return distinct handles with the same `hashid`. For
serialized Python functions, the selected SubWorker IDs are part of the
descriptor, so changing the selection changes the `hashid`.
Unregistering one handle must not invalidate another live handle that shares
the same `hashid`.

The parent Worker tracks live handle ids separately from the target-local
`ref_count`. This keeps public handle lifetime independent from target-side
deduplication: unregistering one live handle consumes exactly that handle and
only releases target-local state when the `ref_count` reaches zero.

Constructing a `CallableHandle` directly from its public fields does not create
a live registration. Submit and unregister paths must validate that the handle
belongs to the `Worker` that returned it and that its public fields still match
the parent-side live registration record.

Submit APIs accept only `CallableHandle`:

```python
matmul = worker.register(chip_callable)
postprocess = worker.register(py_callable)

def parent_orch(orch, args, config):
    orch.submit_next_level(matmul, args, config, worker=0)
    orch.submit_sub(postprocess, args)
```

They do not accept bare strings or raw callables. Direct string hashids are
registration internals, not submit arguments.

This contract covers the `Worker`, `Orchestrator`, and public `ChipWorker`
wrapper APIs. Manual `callable_id` slots are private implementation details
inside the worker and the underscore `_ChipWorker` binding ABI. They are not
valid `CallableHandle` values, orchestration submit arguments, task slots, or
mailbox task callable references.

Top-level `Worker.run` keeps the current behavior:

- L2 runs a registered `CallableHandle`.
- L3+ runs the raw Python orchestration function in the parent process.

The L3+ orchestration function captures `CallableHandle` values and passes
them to `orch.submit_next_level` or `orch.submit_sub`. Hashid does not add a
new top-level registration requirement for `Worker.run`.

### Registry Contract

Each target namespace records local identity state. In the current local
mailbox implementation this state is intentionally compact:

```text
identity_table:
  hashid -> local_slot

identity_refs:
  hashid -> ref_count

slot_table:
  local_slot -> {
    hashid,
    callable_kind,
    executable_state,
  }
```

`local_slot` is private to the target process. It may appear in local debug
logs, but it must not appear in public handles, parent-side task slots, or
control replies.

`hashid` itself is content-derived and is not reused for a different callable.
Registering the same hashid with a different descriptor or payload is always a
mismatch error.

Repeated public registrations of the same descriptor increment the owning
Worker's `ref_count` for that `hashid`. Unregistering one handle drops one
reference. The target removes local resolution and frees executable state only
when its last reference is gone.

A parent owns one chip registration per digest on each scheduler child
with devices in its subtree. This applies recursively to Local Mailbox and
to both declared and attached Direct MPI L4 trees. CPU-only branches take
no chip references. Each L3 passes its individual acquisitions and releases
to its L2s, including independent registrations of the same kernel.

In a Local Mailbox tree, the forked child acquires the parent's handle
before its own `init()`. The child keeps this handle separate from those
acquired locally. A registration made on the original child object after
fork belongs to that object alone. In Direct MPI, the corresponding L3
registration lives in `INNER_L3_WORKER` and the L2 registrations live in
`REMOTE_CHIP_WORKER`.

For example, given a kernel and a chip-backed L3 child, the parent's last
release leaves the child's registration usable.

```python
local = child.register(kernel)
with Worker(level=4) as parent:
    parent.add_worker(child)
    first = parent.register(kernel)
    parent.init()
    second = parent.register(kernel)
    parent.unregister(first)
    parent.unregister(second)
    # The L3 orchestration can still submit local.
    replacement = parent.register(kernel)
    parent.unregister(replacement)
```

Reversing the release order also preserves the outstanding reference.
After all uses retire and the final release is confirmed, a new registration
of the same kernel returns a fresh handle. The old handle remains invalid
even though the digest matches.

Current local slot reuse rule:

- A child resolves `hashid -> local_slot` immediately before execution.
- A chip child may retain several resolved task snapshots. Each active or
  staged dispatch keeps its callable registration alive through retirement.
- The base control frame is separate from the two task frames. Control commands
  serialize with other control commands. Device-registry mutation waits until
  the current native run is finalized, and final unregister also waits until no
  published task frame still references that digest. Other controls may be
  serviced while a task frame is active or staged.
- Wait for runs that may use a handle before unregistering it. An attempted
  final release during an unretired use raises `RuntimeError` and leaves the
  handle live. Python validation must succeed for the entire submission
  before the run retains its callable. Once native submission begins, the
  run retains it even if the call raises after dispatch.
- A scheduler child can look up any chip program it inherited. Dispatch to
  a chip-backed child therefore retains all such programs. Dispatch to a
  Direct MPI L3 with SubWorkers also retains the unscoped Python functions
  published to that L3. Functions restricted to the parent's own SubWorkers
  remain independent. Direct L2 prepared submissions retain their registration.

This rule prevents stale slot reuse without exposing any extra public field.
A future multi-flight control channel must add explicit
`INSTALLED` / `TOMBSTONED` / `FAILED` target states, sequence numbers, and
in-flight user draining before it can reuse private slots safely.

### Registration Failure Contract

Post-start registration is synchronous across all eligible endpoints in the
selected scope. Registrations made before startup are installed during
`init()`. Once the Worker is ready, it serializes registration and release
of the same digest through publication or rollback. An in-progress duplicate
cannot stand in for the last live reference of a queued run. While a local
Python unregister is pending, a competing registration raises
`REGISTER_TOMBSTONE_ACTIVE` and a competing release raises
`UNREGISTER_TOMBSTONE_ACTIVE`. Retry after the release completes.

1. Parent builds the canonical descriptor and computes the `hashid`.
2. Parent allocates an unpublished parent-side registration entry and handle
   id, but does not expose it to user code yet.
3. Parent sends `REGISTER_CALLABLE` to every target that needs a reference.
   Repeated chip registrations share the parent's existing reference on
   each scheduler child. Only the final release sends its matching unregister.
4. Target validates descriptor bytes, payload digest, feature gates, and
   namespace.
5. Target installs `hashid -> local_slot`, or increments `ref_count` when the
   same descriptor and payload are already installed.
6. Parent returns the `CallableHandle` only after every target in the scope
   reports success.

If any target fails or times out:

- The parent does not return the handle.
- The parent removes the unpublished handle entry.
- L3 reverses only confirmed local L2 acquisitions when a broadcast returns
  per-target results. Each scheduler child reports its own cleanup outcome
  even when its registration failed. Only a child holding a handle for this
  parent releases a reference. A child without that handle reports whether
  its own rollback completed.
- If cleanup is unconfirmed during rollback or final release, each parent
  blocks that digest and stops single and group submissions to the affected
  scheduler child. Other live handles can still dispatch to healthy children.
  If a child becomes unavailable during argument preparation, the parent
  rejects the entire submission. Once the parent admits a task, it finishes
  the native submission attempt before marking the child unavailable.
  Public `unregister` consumes the handle and warns on a child release error.
  An interrupted release also blocks reuse of the digest if any child
  failed to confirm cleanup. The parent finishes isolating failed children
  and attempting the remaining releases before propagating the interrupt.
  Rollback diagnostics identify every target with unconfirmed cleanup.
  Close and rebuild the session to recover. A retry cannot release an
  already acknowledged reference a second time.

### Passing programs to nested schedulers

`TaskArgs.add_handle(h)` appends a program that an orchestration can use or
forward. `args.handle(i)` reads the zero-based index in insertion order.
Programs, tensors and scalars each start at index zero. The first argument
to a submit call still selects the program that runs on that hop. L2 and
SubWorker tasks receive data only.

The root validates arguments against its tree. At each scheduler boundary
the sender intersects the registration's targets with the destination
subtree. An empty intersection rejects the submission. A group checks every
member before dispatch. A receiver can forward a borrowed handle further
within that subtree. It cannot unregister the borrowed handle or reuse it
after the invocation. Keep the owning registration live until the run retires.

The example uses a local L3 and a simulator kernel that takes one scalar.
The L4 forwards only the chip program. The L3 receives it at index zero,
independently of the scalar at the same index.

```python
def dispatch_l3(orch, args, config):
    program = args.handle(0)
    data = TaskArgs()
    data.add_scalar(args.scalar(0))
    orch.submit_next_level(program, data, config, worker=0)


def dispatch_l4(orch, args, config):
    request = TaskArgs()
    request.add_handle(args.handle(1))
    request.add_scalar(42)
    orch.submit_next_level(args.handle(0), request, config, worker=0)


with Worker(level=4) as root:
    root.add_worker(Worker(level=3, device_ids=[0], l2_transport="mailbox", platform="a2a3sim"))
    entry = root.register(dispatch_l3)
    program = root.register(kernel)
    root.init()
    args = TaskArgs()
    args.add_handle(entry)
    args.add_handle(program)
    root.run(dispatch_l4, args)
```

The control channel resolves a propagated program through the receiving
scheduler's parent-owned registrations. A pre-fork local registration
instead identifies one descendant instance and one acquisition inherited
at fork. An identical program in a sibling or a later registration on the
application's copy of a child cannot extend that scope. The wire format
carries one 32-byte reference per program. The [Direct MPI example](../examples/workers/l4/vector_add_mpi_direct_l3/main.py)
uses the same argument API for a remote orchestration.

### Dispatch Contract

Parent-side scheduling requires the handle's `hashid` on the submitted exact
target. The Orchestrator validates the handle namespace and tensor/buffer
accessibility for that target before committing the slot. The target identity
is then fixed in `TaskSlotState` through dispatch. Callers must not
concurrently unregister a handle while `Worker.run()` or any in-flight task may
submit or use that handle; wait for the relevant run/drain to return before
unregistering it.

Parent-side `TaskSlotState` stores the submitted callable's stable identity:
the 32-byte `sha256` digest plus parent-side scheduling metadata such as
callable kind and target namespace. It never stores a child-local slot, `cid`,
local handle id, or any other integer callable identity. Local mailbox task
frames carry the fixed `sha256` digest.

On a local chip endpoint the parent associates each payload with a
generation-safe dispatch identity. `WorkerThread` assigns `dispatch_id`
under the lane lock before endpoint submission. The request names a
run-state entry by index and generation. Parent and child check this
identity on activation, acceptance and completion, including after the
payload frame has been reused. `FRAME_STAGED` confirms that the child
validated and retained the snapshot. Its preparation disposition records
whether the child prepared native work.

The target child loop owns the final execution resolve:

```text
TASK(target_namespace, hashid, args)
target namespace identity_table[hashid] -> local_slot
execution engine run(local_slot, args)
```

`ChipWorker` may keep an integer slot API internally, but that integer is an
implementation detail of the target child process.

If a required handle namespace or hashid mapping is missing, fail before
dispatching work to lower-level children. Runtime demand-fetch is not part of
the local worker contract.

Required error codes:

```text
HASHID_FORMAT_INVALID
HASHID_DESCRIPTOR_MISMATCH
CALLABLE_KIND_UNSUPPORTED
LOCAL_SLOT_EXHAUSTED
REGISTER_PARTIAL_FAILURE
REGISTER_CLEANUP_UNCERTAIN
REGISTER_TOMBSTONE_ACTIVE
UNREGISTER_TOMBSTONE_ACTIVE
```

Error messages should include worker id, namespace, `hashid`, and operation.
Two-frame task traffic carries `dispatch_id`, but the base control protocol has
no separate sequence field and remains single-flight under its control mutex. A
future multi-flight control channel must add an explicit sequence. Messages
must not include user-specific local absolute paths.

### Local Control Contract

Register-family controls carry identity and materialization data, not slots.
The current local IPC encoding is compact because targets can reconstruct the
canonical descriptor from the staged materialization payload and their local
execution context:

```text
callable_hash_digest: uint8[32]
payload:
  staged POSIX shm reference for register
  absent for unregister
```

Rules:

- Register requests never carry a requested slot.
- Register replies never expose target-local slots.
- `target_namespace` and `callable_kind` are determined by the selected worker
  pool and control sub-command, not by a user-provided slot.
- Targets reconstruct or parse the staged payload and recompute the canonical
  descriptor digest locally before install. If a future callable kind cannot
  reconstruct its canonical descriptor from the staged payload and local
  context, its control request must carry descriptor bytes explicitly.
- `REGISTER_CALLABLE` for an already-installed matching hashid increments the
  target-local `ref_count`.
- `REGISTER_CALLABLE` for an already-installed hashid with different
  descriptor or payload digest fails with `HASHID_DESCRIPTOR_MISMATCH`.
- `UNREGISTER_CALLABLE` identifies entries by `target_namespace` and `hashid`
  and decrements the target-local `ref_count`.
- A reply that returns a different `hashid` than requested is invalid.

Local mailbox task callable reference (offsets are relative to the selected
task frame):

```text
MAILBOX_OFF_CALLABLE:
  reserved uint64 = 0

MAILBOX_OFF_ARGS:
  callable_hash_digest: uint8[32]
  task_args_blob: bytes

task-frame trailer:
  protocol, run_id, pipeline_slot, generation, dispatch_id
```

The local mailbox task frame is fixed to `sha256` and carries only the raw
32-byte digest. It does not carry `target_namespace`; the receiving child
mailbox determines the target namespace and resolves the digest in its own
`identity_table`. Local chip mailboxes use a separate base control frame,
two reusable request frames and a run-state table sized for the resource
grant and handoffs. A request-frame index is independent of the lease slot.
Only the native launch marker sets the sticky acceptance word in the
run-state entry. See [staged progress](worker-manager.md#32-staged-progress-path).

This task frame layout is a clean-break wire-format change from the prior
integer callable-id layout where `MAILBOX_OFF_CALLABLE` carried the callable
id. Parent and child processes must use the same mailbox layout version. There
is no compatibility migration path in the current local fork model. The
task-args capacity is computed after the digest prefix, so `task_args_blob`
capacity is reduced by 32 bytes relative to a layout without the prefix.

Unregister uses `hashid` as the target-local primary key:

```text
UNREGISTER_CALLABLE(target_namespace, hashid)
```

Target unregister sequence:

1. Decrement the target-local refcount for `hashid`.
2. If the refcount remains nonzero, keep the mapping installed.
3. If the refcount reaches zero, wait for any active native run and published
   task frame using `hashid` to retire.
4. Clear executable state. If this fails, retain the resolver and prepared-slot
   bookkeeping unchanged.
5. Remove the local `hashid -> private slot` resolver.
6. Release the private slot for reuse.

The public rule still forbids unregister racing a run that may newly submit the
handle. The chip endpoint also protects already-published
active and staged dispatches, so a concurrent final unregister cannot invalidate
their resolved callable before launch or completion.

If failed-register cleanup cannot be confirmed, the parent must not dispatch
that hashid to the uncertain target again during the current Worker lifetime.
This protects target-local slot cleanup only; it does not allow the same
hashid to name a different descriptor or payload.

## Implementation Notes

The implementation provides canonical descriptor and hash helpers:

- `build_chip_callable_descriptor` and `build_python_serialized_descriptor`
  produce canonical descriptor bytes for `ChipCallable` and
  `PYTHON_SERIALIZED`.
- `compute_callable_hashid` returns the public `sha256:<hex>` identity.
- Descriptor mismatch and malformed descriptor paths are covered by tests.

The public API is handle-based:

- `Worker.register` returns `CallableHandle`.
- `CallableHandle` validation rejects forged, stale, mutated, or
  wrong-namespace handles.
- L3+ `Worker.run(raw_orch_fn, ...)` behavior is unchanged.
- Integer execution slots remain private to the target child process.

Each target owns identity state:

- The target-local `identity_table` maps `hashid -> local_slot`.
- Target child processes install `hashid -> local_slot` mappings.
- Duplicate public registrations increment the owning Worker's refcount.
  Scheduler children hold one chip reference per parent and digest.
- Control replies do not expose slots.

Submit and task records carry identities, not slots:

- Python `Orchestrator` submit APIs accept only `CallableHandle`.
- Nanobind and C++ `Orchestrator` signatures carry digest, callable kind, and
  target namespace.
- `TaskSlotState` stores the 32-byte digest plus scheduling metadata
  instead of integer callable ids.

Local mailbox task frames are hashid-based:

- The local mailbox task payload is prefixed with the 32-byte `sha256` digest.
- The existing `TaskArgs` blob follows the digest prefix.
- Chip and sub child loops resolve `hashid -> local_slot` immediately before
  execution.
- A chip child retains the resolved slot and immutable payload at
  `FRAME_STAGED`. TMR and HBG both require native preparation and FIFO
  authorization for early activation.
- Protocol/run/lease-generation/dispatch identity guards task-frame reuse, and
  a separate sticky word records only real native launch acceptance.
- `ChipWorker.run(local_slot)` remains private to the child process.

Register failure cleanup is conservative:

- Handles are not published until every target in scope installed the hashid.
- Failed register removes the unpublished parent handle entry.
- Targets that may have installed the hashid receive reverse cleanup.
- Cleanup uncertainty marks the hashid unavailable for the Worker lifetime.

## Validation

Required tests:

| Test | Expected result |
| ---- | --------------- |
| Stable descriptor hash | Same descriptor bytes produce same hashid. |
| Descriptor mismatch | Rejected with `HASHID_DESCRIPTOR_MISMATCH`. |
| No public slot | Public APIs never return child-local slots. |
| L3 run unchanged | `Worker.run(raw_orch_fn, ...)` still works at L3+. |
| Submit handle only | Submit rejects bare strings and raw callables. |
| Task frame digest | Local mailbox task frames carry the raw 32-byte digest. |
| Staged-frame digest | A staged successor retains the digest resolution and cannot be activated under a reused frame identity. |
| Real launch ACK | `FRAME_STAGED` never sets the sticky native-launch marker. |
| Private slot resolve | Child loop resolves hashid to private slot. |
| Slot independence | Same hashid runs with different private slots. |
| Duplicate register | Repeated register returns independent handles. |
| Target refcount | Duplicate same-hashid installs share target state safely. |
| Whole-scope register | All active targets in scope installed. |
| Post-start register | Run-time register succeeds after child start. |
| Pre-start register | Startup hashid mappings are visible after ready. |
| Partial register failure | No public handle is returned. |
| Cleanup uncertainty | Unconfirmed cleanup blocks that target/hashid pair. |
| Unregister cleanup | Hashid resolution stops before final slot cleanup. |
| Unsupported kind | Target rejects unsupported kind before install. |
| Hashid format fuzz | Bad prefix, length, or hex encoding is rejected. |
| No slot consistency | Workers do not need matching private slots. |
