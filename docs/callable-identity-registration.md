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

For the public API, see [registration on a Worker tree](#registration-on-a-worker-tree)
or the [Chinese registration guide](zh-cn/design/callable-identity-registration.md).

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

Resolver namespaces:

| Namespace | Callable kind | Resolver domain |
| --------- | ------------- | --------------- |
| `LOCAL_CHIP` | `CHIP_CALLABLE` | Chip execution registry. |
| `LOCAL_PYTHON` | `PYTHON_SERIALIZED` | Local Python entries and serialized SubWorker programs. |
| `LOCAL_PYTHON` | `PYTHON_IMPORT` | Mailbox child orchestration imported by name. |
| `REMOTE_TASK_DISPATCHER` | `PYTHON_IMPORT` | Direct MPI child orchestration imported by name. |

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

The program kind and the selected execution path determine the resolver.
Local chip and Python dispatch use `LOCAL_CHIP` and `LOCAL_PYTHON` respectively.
Direct MPI can also resolve imported orchestrations through its remote dispatcher.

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
| `callable_kind` | `3` | `PYTHON_IMPORT` |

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

PYTHON_IMPORT:
  descriptor_schema_version
  callable_kind
  module
  qualname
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

### Registration on a Worker tree

On a [declared tree](worker-topology.md), the root Worker or a child reference
owns each registration. The owner selects execution targets from its own
subtree, including itself, and releases the resulting `CallableHandle`.
Registering a program runs no tasks.

```text
scope.child(name_or_direct_topology_node)
scope.register(target, *, kind=None, level=None, children=None, disable_pgo=False)
scope.unregister(handle)
```

`child()` selects a direct child by name or topology node. Chain calls to
reach a descendant. The reference exposes the child's `topology` and
registration operations. The root manages startup, execution and shutdown
for the whole tree. Looking up the same path again gives access to the
same registrations.

```python
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs

def stage(name, device):
    return WorkerSpec(3, name=name, children=[
        WorkerSpec(2, name="chip", device_id=device),
        WorkerSpec(kind="sub", name="cpu"),
    ])

pod = WorkerSpec(4, children=[
    stage("prefill", 0),
    stage("decode", 1),
    WorkerSpec(kind="sub", name="notify"),
])
```

**Choose the program and its level.** `WorkerSpec.kind` describes the node.
The `kind` in `register` describes what the program does. Without `children`,
supply `kind` for Python functions and import paths. A `ChipCallable` implies
`"chip"`. An explicit `level` selects all matching nodes at that absolute
level within the owner's subtree, including the owner where applicable.

| `kind` | `target` | Execution nodes | Default selection |
| ------ | -------- | --------------- | ----------------- |
| `"chip"` | `ChipCallable` | L2 Workers | All devices in scope, including the owner on L2 |
| `"orch"` | `fn(orch, args, config)` or `"module:qualname"` | L3 through L6 Workers | The scheduling Worker itself |
| `"sub"` | `fn(args)` | SubWorkers | Direct SubWorkers, or the SubWorker itself on a leaf reference |

Here `kernel` is a chip program for the selected runtime. The application
supplies `stage_orch` and `cpu_task` with the signatures above. A SubWorker
takes its parent's level minus one, so `notify` is L3 and both `cpu` nodes
are L2.

**Choose where the function can run.** A root-only orchestration runs in
the application process and can close over live objects. If any target is
a child scheduler, both Local Mailbox and Direct MPI require an importable
module-level function. This includes `l4.child("decode").register(..., kind="orch")`.
Pass the function or its import path, such as `"programs:stage_orch"`.
The target processes must be able to import that module when the program
is installed. Lambdas, nested functions, closures and functions defined in
`__main__` cannot serve as child orchestrations. Pass task data and program
handles through `TaskArgs`. SubWorker functions still support serialization.

Python orchestration and SubWorker callbacks must be synchronous. Registration
checks the callable, including its `__call__` method, nested `functools.partial`
objects and decorators that expose `__wrapped__`. It rejects coroutine functions,
generator functions and async generator functions. The target checks imported functions
when it loads the program. If a callback returns an awaitable, generator or async
generator at execution time, the run fails. Ordinary return values are ignored.

```python
with Worker(pod, platform="a2a3sim", transport="mailbox") as l4:
    stages = l4.register(stage_orch, kind="orch", level=3)
    chips = l4.register(kernel)
    cpus = l4.register(cpu_task, kind="sub", level=2)
    notify = l4.register(cpu_task, kind="sub")
    l4.init()
```

`disable_pgo=True` opts a supported A5 `host_build_graph` chip program out
of Calendar PGO. Other targets reject it. A registration cannot enable PGO
when the root disabled it.

**Choose individual targets.** `children` accepts references and topology
nodes from this tree. Only the listed nodes are selected. Their execution
roles determine `kind` when omitted. An explicit `kind` must match them all.

```python
with Worker(pod, platform="a2a3sim", transport="mailbox") as l4:
    decode = l4.child(l4.topology["decode"])
    local = decode.register(stage_orch, kind="orch")
    one_chip = l4.register(kernel, children=[decode.child("chip")])
    pair = l4.register(cpu_task, children=[l4.topology["notify"], decode.child("cpu")])
    l4.init()
    l4.unregister(pair)
    decode.unregister(local)
```

`pair` covers two levels and excludes `prefill.cpu`. Schedulers at different
levels may likewise share an orchestration. Mixing device, scheduler or
SubWorker roles fails. For example, `decode.register(kernel)` selects the
devices under `decode`, while `l4.register(kernel, children=[decode])` fails
because the L3 scheduler cannot execute a chip program.

`level` and `children` are mutually exclusive. All targets are checked
before installation. Empty selections, duplicate nodes (including a reference and
its own topology), ancestors, siblings outside the scope, and nodes from
another tree or a separate resolution are invalid. Ordering the same set
differently leaves the authorization unchanged.

**Manage the registration.** Before `init()`, registration and release
update the pending programs. After startup a registration returns only when
all selected targets confirm installation. A child reference works at both
times. Closing the root invalidates references and handles for the session.

Each successful call returns a distinct opaque handle. Two handles may
share program content and a `hashid` while carrying different rights.
The public fields `hashid`, `kind` and `target_namespace` describe the
registered program. Constructing another handle from those fields grants
no rights. Only the original scope may release a handle. A modified,
stale or foreign handle fails validation without consuming a valid registration.
Orchestrator submits require handles. Their `worker` or `workers` arguments
choose where to run each task within its registration's authorized targets.

**Registration capacity.** Each scheduler in a declared tree has
`MAX_REGISTERED_CALLABLE_IDS` (64) slots for distinct programs targeting
its direct children. For example, L2 chip programs and SubWorker functions
under one L3 share those 64 slots. Two L3s can independently install 33 and
32 programs. An L4 that only forwards those registrations uses no slots for
them. The same rule applies at L5 and L6 on both transports.

A root orchestration uses no child slot. Multiple handles for the same
program share a slot until the last handle targeting a direct child is
released, even if the program remains registered deeper in the tree.
Each scheduler checks capacity when it receives a registration. For
forwarded programs this happens during `init()` or a live `register()`.
If one branch is full, a failed live registration rolls back its acquisitions
in other branches and preserves earlier handles.

With `Worker(level=...)`, the registration's `workers` argument selects
direct SubWorkers or remote dispatchers by ID. The serialized Python
descriptor includes the selected SubWorker IDs. For these Workers,
`add_worker()` returns a local child ID, L3 chips use their indices, and
[Direct MPI](direct-mpi.md) deployments identify L3s by child index.

### Running a registered program at the root

`worker.run(entry, args, config)` and `worker.submit(entry, args, config)`
take a live `CallableHandle` that selects this root. Register a `ChipCallable`
on an L2 root. At L3 through L6, use `entry = worker.register(fn, kind="orch")`
for the root's Python callback. This also works on a level-based Worker.
A registration limited to descendants cannot start a root run. Both calls
reject a bare function, a foreign handle or a released registration.

To use one orchestration at two levels, select both execution nodes with
`l4.register(fn, children=[l4.topology, l4.child("decode")])`. The root
invokes the function locally and the L3 imports it by name. This mixed
selection requires an importable function even when both run on one host.

`run(...)` is equivalent to `submit(...).wait()`. Each `submit` builds the
graph synchronously at L3 and above, so graph construction errors reach
the caller immediately. Its `RunHandle` reports completion or an execution
error through `wait()`. Reuse the program handle across submissions and
keep it registered until all runs that use it retire. The
[standalone and nested L3 examples](#passing-programs-to-nested-schedulers)
show both calls with the same L3 function.

Local `callable_id` slots remain private to the Worker and the
`_ChipWorker` binding.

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

`hashid` identifies the registered descriptor. A root-only orchestration's
identity is local to its registration and requires no child installation.
Registering the same hashid with a different descriptor or payload is always a
mismatch error.

Repeated public registrations of the same descriptor increment the owning
Worker's `ref_count` for that `hashid`. Unregistering one handle drops one
reference. The target removes local resolution and frees executable state only
when its last reference is gone.

Chip registration reaches the selected devices through their scheduler
ancestors. CPU-only branches acquire no chip references. Local Mailbox and
Direct MPI keep parent and child acquisitions independent. With
`Worker(spec)`, each Direct MPI scheduler uses `WORKER_SUBTREE` to
register a program below a scheduler child. Each branch receives a
distinct reference even when registrations overlap. The last hop to
an L2 uses `REMOTE_CHIP_WORKER`. With `Worker(level=4)`, the L3 holds
the parent's chip registration in `INNER_L3_WORKER`.

In this example, releasing both L4 handles leaves the registration owned
by `decode` usable on its device.

```python
with Worker(pod, platform="a2a3sim", transport="mailbox") as l4:
    decode = l4.child("decode")
    first = l4.register(kernel)
    local = decode.register(kernel)
    l4.init()
    second = l4.register(kernel)
    l4.unregister(first)
    l4.unregister(second)
    decode.unregister(local)
    replacement = decode.register(kernel)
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
- Direct L2 prepared submissions retain their registration.
- With `Worker(spec)`, a run retains the individual handles it uses as
  task entries or receives as arguments. A run submitted to `prefill`
  alone does not prevent release of an unused `decode` registration.
- With `Worker(level=...)`, dispatch to a chip-backed scheduler child retains
  all chip programs that child inherited. Dispatch to a
  Direct MPI L3 with SubWorkers also retains the unscoped Python functions
  published to that L3. Functions restricted to the parent's own SubWorkers
  remain independent.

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
3. The parent installs each new direct target and forwards the selected
   paths to scheduler children. Direct MPI prepares all new registry
   entries at this parent before committing any of them. Overlapping
   registrations share direct installations until their last release.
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
  its own rollback completed. For a scoped registration the child records
  an unconfirmed rollback under the branch reference, so the parent can
  retrieve that outcome even if installation failed before returning a handle.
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
subtree. An empty intersection rejects the submission and reports the destination
child's logical worker ID. A group checks every member before dispatch. A receiver can forward a borrowed handle further
within that subtree. It cannot unregister the borrowed handle or reuse it
after the invocation. Keep the owning registration live until the run retires.

The same `dispatch_l3` runs first as a standalone L3 entry, then as the
`prefill` child of an L4. The L3 reads the chip handle at index zero in
both runs. The Host Build Graph simulator kernel takes one scalar, 42,
also at index zero.

```python
# programs.py
from simpler.task_interface import TaskArgs


def dispatch_l3(orch, args, config):
    program = args.handle(0)
    data = TaskArgs()
    data.add_scalar(args.scalar(0))
    orch.submit_next_level(program, data, config, worker=0)
```

In the application, the L4 root closes over the two handles. The L3 receives the chip handle and scalar through `TaskArgs`.

```python
from programs import dispatch_l3


with Worker(stage("prefill", 0), platform="a2a3sim", runtime="host_build_graph", transport="mailbox") as root:
    entry = root.register(dispatch_l3, kind="orch")
    program = root.register(kernel)
    root.init()
    args = TaskArgs()
    args.add_handle(program)
    args.add_scalar(42)
    root.run(entry, args)


def run_pod(pod, kernel, transport):
    with Worker(pod, platform="a2a3sim", runtime="host_build_graph", transport=transport) as root:
        stage_handle = root.register(dispatch_l3, kind="orch", level=3)
        program = root.register(kernel)

        def dispatch_l4(orch, args, config):
            request = TaskArgs()
            request.add_handle(program)
            request.add_scalar(args.scalar(0))
            orch.submit_next_level(stage_handle, request, config, worker=0)

        entry = root.register(dispatch_l4, kind="orch")
        root.init()
        args = TaskArgs()
        args.add_scalar(42)
        root.submit(entry, args).wait()


run_pod(pod, kernel, "mailbox")
```

The control channel resolves a propagated program through the receiving
scheduler's parent-owned registrations. For a local child attached with
`add_worker()`, a pre-fork registration identifies one descendant instance
and one inherited acquisition. A later registration on the application's
copy of that object stays local to that copy. The wire format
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

A [local task frame](worker-manager.md#34-frame-layout) carries the raw
32-byte `sha256` digest before the inline arguments or shared CHIP template
reference. The receiving mailbox determines the target namespace and
resolves the digest in its own `identity_table`. The task frame contains
neither a target namespace nor a child-local slot.

Local chip mailboxes use a separate base control frame, two reusable request
frames and a run-state table sized for the resource grant and handoffs.
The request-frame index is independent of the lease slot. Only the native
launch marker sets the sticky acceptance word in the run-state entry.
See [staged progress](worker-manager.md#32-staged-progress-path).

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
- L3+ `Worker.run` and `Worker.submit` require a registered orchestration targeting the root.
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

- Both [local request forms](worker-manager.md#34-frame-layout) use the
  same 32-byte `sha256` digest.
- Chip and SUB children resolve `hashid -> local_slot` in their own process.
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
| Root entry | L3+ accepts a root orchestration handle and rejects a descendant-only registration. |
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
