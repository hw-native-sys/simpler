# Buffer / Tensor — the L3+ memory model

At L3 and above, tasks name their data with typed, self-describing **buffer
handles and views**, not raw pointers. This replaces the legacy "raw pointer +
`child_memory` bool" mechanism with an ABI that carries a canonical identity, a
backend descriptor, and a strided view — so a buffer can be resolved exactly
across the L3→L2 (and L4→L3) boundaries without a side table.

This page is the user-facing how-to. The byte layout itself is pinned by the
`static_assert`s in [`src/common/task_interface/buffer.h`](../src/common/task_interface/buffer.h)
— sizes, field offsets, and enum values all fail the build if they drift, and
[`tests/ut/cpp/common/task_interface/test_buffer.cpp`](../tests/ut/cpp/common/task_interface/test_buffer.cpp)
pins them again from the outside.

All three types are that header's C++ structs bound directly, so Python and C++
name one definition of the layout with no encode step between them. Everything
that is host-side by nature — the `Buffer` that owns a POSIX shm, the consumer's
`ImportRegistry` — lives in [`python/simpler/buffer.py`](../python/simpler/buffer.py)
and composes them.

**No bytes cross that binding in either direction.** You build a `Tensor` from its
fields and receive one already decoded; turning wire bytes into a `Tensor` happens
only inside C++, where `validate_tensor` runs on the way out. That is what makes
the validator a gate rather than a convention — there is no second way in to
forget it on.

## Three types

| Type | What it is | Where it lives |
| ---- | ---------- | -------------- |
| **`Buffer`** | An owned backing (POSIX shm / fork-COW / device malloc) with a canonical identity + lifecycle. Stays with the Worker that created it. | owner side (L3+) |
| **`Tensor`** | A **self-describing task argument**: the full buffer descriptor embedded + a strided view `(byte_offset, shapes, strides, dtype)`. The wire element of `TaskArgs`. Carries no materialized address. | `simpler.task_interface` (public import) |
| **`ChipTensor`** | A resolved address, strided view, location, transfer request and invocation tag at the chip runtime boundary. | L2 leaf |
| **`simpler::{hbg,tmr}::Tensor`** | One runtime's working form — a `ChipTensor`'s geometry plus what that runtime decided about it (producing task, overlap version, dependency treatment, derived caches). `Runtime::set_orch_args` adopts each argument into it, on the host. | inside one runtime |

**You never build a `ChipTensor` for the L3+ submit path.** Name a `Tensor` over a buffer and submit it;
the address is resolved on the consuming endpoint, and the C++ orchestration on
the chip receives the resolved form.

**A kernel or orchestration translation unit sees only the last two rows.** A
`#include "tensor.h"` on a runtime's include path supplies `ChipTensor` and that
runtime's own tensor **under the unqualified name `Tensor`**, and neither it nor
`orchestration_api.h` reaches the wire `Tensor` in `task_interface/buffer.h`. Two
headers keep that true: the runtime's entry-arg storage, which needs the argument
template, sits in `entry_args.h` beside `tensor.h` rather than inside it; and
`task_args.h` carries only the template and the L2 ABI alias, while the L3+
`TaskArgs`, the blob codec and the submit checks — the parts whose element *is* the
wire `Tensor` — sit in `task_args_wire.h`.

That separation is what makes the unqualified spelling legal, so it is enforced
rather than assumed: `tests/lint/check_kernel_wire_isolation.py` fails pre-commit on
any new includer of `buffer.h` or `task_args_wire.h` outside the allowlist of places
that genuinely handle the L3+ form. Without it, one added include turns a runtime's
`using Tensor = …` into a redeclaration, and the error surfaces in whichever kernel
happens to pick the header up rather than in the file that added the edge.

> **Status.** `TaskArgs.add_tensor` takes a `Tensor`, and `simpler.task_interface`
> re-exports it: the public submit surface names the type its own submit call accepts.
> The Scope / status section at the end of this page says what is and is not connected.

## Why `Tensor` and `ChipTensor` are two types

The two sit on opposite sides of one resolution step. A `Tensor` *cannot* carry an
address: at submit time none exists — a `POSIX_SHM` backing maps to a different VA
in every process, and a `DEVICE_MALLOC` one is only valid on its owner chip. A
`ChipTensor` *must* carry one; it is what the kernel dereferences. Two ways to
collapse that into a single type were considered and dropped.

### Rejected: merge `Tensor` into `ChipTensor`

Drop `buffer.addr`, add the buffer descriptor, and have the H2D copy-in step
rewrite the backend tag and body (and mint a fresh identity for the device copy).
That is self-consistent, but it charges the device for host-side fields:

- **Device cost.** The payload embeds its tensors **by value** in the device task
  ring, and the AICPU scheduler strides it with `TASKPAYLOAD_TENSOR_STRIDE`, so the
  runtime's working tensor is pinned at **128 B** (2 cache lines). A merged struct is
  ~192–216 B, taking `TaskPayload` from 4864 B to 6912–7680 B — **+42% to +58% per
  task slot**.
- **Zero return for that cost.** Most of what a merge would add has no reader on
  the far side. The field-by-field split is below.

#### What each type carries, and what the other has no use for

Materialization resolves storage while preserving the view geometry and
the caller's directions. A mapping can change where the chip sees the
storage and which transfer it performs.

Both types have a member called `buffer`, and they are not the same thing: on the
wire it is the `BufferDescriptor` that says how to find the backing, on the device
it is the resolved `addr` + `size`.

| `Tensor` (168 B, wire) | rel | `ChipTensor` (72 B, L2 argument) |
| ---------------------- | --- | -------------------------------- |
| `buffer.magic` | ⟂ | — |
| `buffer.identity` (32 B) | ⟂ | — |
| `buffer.backend_kind` | ⟂ | — |
| `buffer.body[32]` + `body_len` | ⟂ | — |
| `buffer.nbytes` | ≈ | `buffer.size` |
| `buffer.access` | ⟂ | — |
| `buffer.owner_worker_path_id` | ⟂ | — |
| — | ⟂ | `buffer.addr` |
| `byte_offset` (bytes) | ≈ | `start_offset` (elements) |
| `shapes[8]` / `strides[8]` / `ndims` / `dtype` | ≈ | `shapes[5]` / `strides[5]` / `ndims` / `dtype` |
| `buffer.address_space` | ≈ | `address_space` |
| `TaskArgs.transfer(i)` (per-call metadata) | ≈ | `PlatformChipArgs.tensor(i).transfer` |
| `TaskArgs.tag(i)` (per-call metadata) | = | `PlatformChipArgs.tensor(i).tag` |

`AddressSpace` describes the backing's physical HOST/DEVICE location. `Tensor` holds
only the backing descriptor and view geometry. `TensorTransfer` belongs to each
TaskArgs entry: `NONE` borrows storage, `H2D` requests Program-managed device storage,
`MAP` requests local direct Device access to Host storage, and `D2H` is reserved
and rejected. The [caller's tag](user/reference/python-api.md#tensor-argument-directions)
controls input copies and output copy-back. An `OUT` argument skips the input copy. The caller
lends the full `OUT` or `INOUT` destination exclusively through release and can
consume it only on success. See [Program Host outputs](execution-model.md#program-host-outputs)
for failure and timeout rules. Buffer identity, import grants and
`TensorArgType` access checks apply throughout the borrow.

`Worker.create_buffer(nbytes)` retains ordinary shared Host backing and its native
grant. A direct A3 or A5 L2 Worker accepts an explicit per-call mapping request:

```python
buffer = l2.create_buffer(nbytes)
tensor = buffer.tensor(shape, DataType.BFLOAT16)
args.add_tensor(tensor, TensorArgType.INPUT, transfer=TensorTransfer.MAP)
l2.submit(entry, args).wait()  # entry declares IN; MTE finishes before completion
l2.release_buffer(buffer)
```

`add_tensor` records MAP without registering memory or changing the Tensor. During
submission the owning L2 Worker validates the source grant, retains the Buffer,
and registers its whole POSIX_SHM backing in the current device context. The A3
backend obtains the mapped address from `aclrtHostRegister`; the A5 backend uses
`aclrtHostRegisterV2` and `aclrtHostGetDevicePointer`. Registration is cached
until Buffer release. Subsequent calls and views reuse the registration while
preserving their own offsets and geometry. MAP uses the Host backing directly.

For A3 and A5 registration and unregistration, an unbound calling thread becomes
bound to the Worker's device context. If the calling thread already has a
different context, the operation restores it before returning. A restoration
failure after successful registration refuses the submission and keeps the
registration tracked for cleanup. After successful unregistration, a
restoration failure is reported and a retry can finish releasing the Buffer
without unregistering it again.

The ImportRegistry resolves each argument separately as `(base, address_space,
execution_transfer)`. MAP lowers to the mapped Device base with DEVICE/NONE;
native NONE and H2D entries keep their own address and transfer. Canonical Buffer
identity remains common for grants, aliasing and dependency tracking. Overlapping
H2D/MAP arguments with a callable writer are rejected before preparation.

For both individual tasks and Group members, the chip child decodes the
arguments into owned storage and returns the request frame before resolving
addresses. Each invocation binds its current views, directions, transfers and
scalars. The native reader compares the incoming descriptor with the live
registration, so replacing or removing a registration takes effect on the next
lookup. New imports still check the concrete owner and any required file
attachment before reusing an adapter decision for the same endpoint relation.

For a mailbox endpoint with an inherited-address adapter, a `FORK_SHM` address
comes from the current descriptor. Native binding and the import resolver
share a loan table for the duration of that argument batch. Reusing an identity
with a conflicting descriptor fails within the batch. The table is cleared on
success and on error, allowing a different address in the next batch.

A `Tensor` occupies 168 bytes, including the 88-byte `BufferDescriptor`.
In a mailbox tensor slot, byte 165 carries `TensorTransfer`, byte 166 carries
`TensorArgType`, and byte 167 is reserved. No mapping reference is stored in
a Tensor or transmitted on the wire. Mapping ownership stays in the consumer's
registry. For a local A3 or A5 TMR L3 Worker, each consuming child establishes or reuses
its mapping while preparing its MAP arguments, alongside native H2D handling.
Outer arguments need no MAP declaration. Callback-created views of owned shared
Host backing are supported; each child resolves its own Device address. Multiple
backings and overlapping calls are supported, including first-time mappings,
with parent-owned lifetime and coordinated cleanup. Direct MPI supports MAP on
a same-host A3 or A5 TMR L3-to-L2 edge with an imported shared FD. Locality is
relative to the immediate parent, including a nested L3. Cross-host edges,
L3 HBG, L4-to-L3, Host compute leaves, borrowed L2 contexts and unresolved
native ChipWorker execution reject MAP. L3 HBG accepts HOST/NONE control
views. TMR requires H2D or an eligible MAP for Host inputs. See the
[L3 shared-table contract](design/a5-host-ddr.md#l3-shared-tables).

MAP supports IN / OUT / INOUT and ordinary TensorArgType grant checks.
Device writes go directly to Host backing without a D2H copy. Finish CPU writes
before submission; wait for Device writers before reading their results on CPU,
and for all Device uses before modifying or releasing Host storage. Successful
completion releases the call's uses but keeps the cached registration. Failed
direct and queued calls also release uses when native last-use and cleanup proofs
permit it. Framework completion also retires owned HOST/NONE uses on borrowed
contexts before publishing terminal state; unknown completion retains those uses.
Exceptional owner teardown unregisters idle cache entries before
finalizing the device context, while retaining mappings with unproven uses. Busy
release refuses without revoking admission. Once unregister begins, failed cleanup
retains backing/context and rejects new uses until cleanup succeeds. Unknown
completion retains resources. Python memoryviews and derived NumPy arrays must
also be released before closing backing. See the [example](../examples/a5/tensormap_and_ringbuffer/host_ddr_gather/README.md).

L3 terminal close can request a native owner drain while retaining Host backing.
Only proven last use permits child use retirement; mappings are then explicitly
unregistered before recovered owners finalize. Failed drain, unregistration or
owner finalization retains cleanup records for retry. Child task errors and child
exit alone do not supply this proof. A3 can retire uses when the native run
reports safe cleanup. When this proof is unavailable, A3 retains the mapping
and backing because it has no terminal device drain for Host MAP. See the
[L3 recovery ordering](design/a5-host-ddr.md#l3-shared-tables).

```python
view = Tensor(buffer, shapes=(16,), dtype=DataType.FLOAT32)
args.add_tensor(view, transfer=TensorTransfer.NONE)
args.add_tensor(view, transfer=TensorTransfer.H2D)
```

The two entries above share one view and independently request transfer; neither
changes `view`. Both `TaskArgs.add_tensor` and L2
`ChipStorageTaskArgs.add_tensor` default to `INPUT`, with HOST/H2D or DEVICE/NONE
when the transfer is omitted. The L2
`ChipTensor.make(..., address_space=...)` constructor selects location only;
`child_memory` remains a compatibility spelling and cannot be combined with
`address_space`. Both spellings use the same add-time defaults.

Standalone Tensor values carry neither the tag nor the transfer request.
Re-export preserves both alongside the view. L2 materialization lowers MAP
to DEVICE/NONE and preserves native requests.
Program chip binders accept HOST/H2D and DEVICE/NONE. Kernel submissions reject
implicit Host transfers. For Program HOST/H2D the invocation direction selects
upload for IN, writeback for OUT, and both for INOUT. A declared callable
direction must match. An absent signature leaves the caller's tag in force.
For read-only HOST/H2D inputs, HBG and TMR copy the tensor bytes into device
staging. They stage those bytes in the pipeline slot's retained temporary
buffer, except on A2/A3 HBG Program runs with a managed workspace and
diagnostics disabled, where each call stages read-only inputs in a separate
workspace block. That block remains charged to the workspace budget and can be
reused across pipeline slots once device execution retirement is proved.
Device readers use the staged address. This lets repeated small inputs reuse
storage without creating an RTS capture stream and model for each bind.
Direct Program submission snapshots readable HOST/H2D tensors up to 4 MiB
each, including INOUT initial values. The accepted descriptors retain their
original addresses for overlap checks and D2H. Eligible inputs are packed once
in IN then INOUT order, with gaps matching the aligned device slices.
Input packing can use a copy pool starting at 512 KiB. Onboard Program preparation
records H2D spans backed by retained pinned snapshots for upload at launch on the
Run's AICPU stream. Borrowed sources and temporary packing buffers still copy
synchronously during preparation: HBG during bind and TMR just after bind.
A successful prepare does not establish that device inputs are ready; launch
orders upload completion before either AICPU or AICore consumption. Larger H2D
tensors keep the existing transfer path.

Onboard A5 HBG can copy staged OUT and INOUT data in parallel starting at
512 KiB of tensor bytes per Program per chip, excluding padding and timing
data. Small outputs, limited CPU availability and a busy pool use serial
copies. Direct D2H bypasses this copy.

Each shared library owns its copy pool. Temporary input packing and staged
output copies in `libhost_runtime` share one pool. Direct input snapshots in
`_task_interface` use a separate pool. Each pool can keep up to three helper
threads alongside the calling thread. A direct submission with two 256 KiB
INOUT tensors can therefore leave six helpers alive across the two libraries.

After [physical completion](design/run-completion-fence.md#program-host-output-transfers),
the runtime skips staged copies for partial launches and cancelled execution
gates. Otherwise it may write outputs in any order before finalization.
Keep output buffers alive and exclusive until release. Read them only after
`run()`, `wait()` or `result()` succeeds. Other failures leave output contents
unspecified.

The caller can refill a range after a successful submit only if all of its
uses are snapshotted reads. This includes ready external inputs of local L3
chip groups, whose shared values are saved before dispatch. Local A5 HBG
Program workers register a separate 32 MiB shared input pool per chip at
startup. The Worker owns this mapping independently of the request frames.
The parent can snapshot ready H2D reads directly into that chip's aligned
IN band. Each eligible rank gets one copy of each input, including broadcasts.
L2 fills pending reads and INOUT values at preparation, retaining their
original descriptors. Each rank receives the offset of its reservation,
including when L2 must fill every slice after its producers finish.
When every rank has finished, the scheduler releases successful ranks'
ranges before waking the submitter. A mailbox acknowledgement alone cannot
recycle a range. A failed member's range stays reserved until Worker shutdown
because its completion report cannot confirm that DMA has stopped. Other
ranges remain usable. The runner unregisters the pool after draining uploads.

Other ready inputs use one shared heap allocation per task, with identical
ranges shared across ranks. This includes Host controls and packs that cannot
acquire a registered range or exceed the 16 MiB coalescing limit. Resource
exhaustion and unavailable pinning allow fallback. Other registration
errors fail Worker startup. A5 HBG
mailbox fallback uploads these compact snapshots directly during bind.
Direct MPI sends saved bytes through inline or chunked staging and charges
the usual staging budget. A producer's output remains dependency ordered.
Keep the backing registered and alive through release even after refilling.
To reuse unchanged data, upload once
and pass DEVICE/NONE as long as that device copy remains valid.
HBG also accepts HOST/NONE with a declared IN/OUT/INOUT direction; TMR device
orchestration returns UNSUPPORTED for it. Invalid location/transfer pairs return
INVALID_ARGUMENT before tensor content copying or device allocation. HOST/H2D also requires
contiguous storage and zero `ChipTensor.start_offset`, including for OUT arguments.
Any positive stride on a size-one dimension describes the same packed bytes.
The binders allocate and copy `numel * element_size` bytes from `buffer.addr`
without packing strided views or rebasing an element offset. Unsupported HOST
layouts return UNSUPPORTED in the same whole-call preflight. Overlapping HOST/H2D
views are also rejected when either callable parameter may write: independent
device copies cannot preserve writable aliasing. Read-only copies may overlap;
use explicit device storage to preserve device-side writable aliases. Public `Tensor.byte_offset`
is folded into the imported address during L2 materialization and remains supported
for contiguous views. DEVICE/NONE views retain their strides and offsets without
transport. Host-only leaves can use HOST/NONE.
HBG registers HOST/NONE view bounds before device staging. `get_tensor_data`
reads only HOST/NONE IN/INOUT, and `set_tensor_data` writes only HOST/NONE
OUT/INOUT. Before importing a public HOST/NONE argument, each chip entry
checks that its Buffer grant covers the invocation direction.
Strided HOST/NONE views retain their strides. Direct MPI transfers only
the addressed elements when staging a copy and skips gaps on writeback. Overlapping
HOST/NONE views with a writer are rejected. Empty views bind but have no readable
or writable elements. Bind does not create a device allocation for these views.

After H2D binding, the orchestration argument is DEVICE/NONE. Device tasks,
Graph boundaries and dispatch predicates reject HOST arguments. HBG host access
rejects DEVICE arguments regardless of producer readiness: it performs no hidden
D2H/H2D, no device mapping, and no mid-call wait for a producer. If both sides need
a control tensor, pass two entries as above. H2D input values are fixed before
host orchestration, either in an accepted snapshot or by a synchronous copy.
A host-only write therefore changes only the host backing; it does not update
the separate device argument, even when a retained pinned snapshot uploads later
at launch. To read a prior device result on the host, wait and explicitly copy it
before submitting the next call. The caller retains host backing through completion;
argument registration does not transfer its ownership.

[Direct MPI](direct-mpi/protocol.md#remotetensordesc) carries the tag and
transfer in each remote descriptor's flags. The encoder rejects requests the
selected endpoint cannot represent. The 72-byte `ChipTensor` uses byte 70 for
the execution transfer and byte 71 for the invocation tag. Local endpoints
must use the same build.

**Dead on the device** (`Tensor`-only): `magic` discriminates untrusted bytes at
a decode boundary the device does not have. `identity` / `backend_kind` / `body`
/ `body_len` are the *recipe* for finding the backing — spent once at
materialization, never consulted again; what a body may contain is fixed per
backend, see [Backends](#backends). `access` has no device enforcement point
(it is checked at submit). `owner_worker_path_id` is diagnostic.

**Meaningless before materialization** (`ChipTensor`-only): `buffer.addr` is the
resolved address, which by definition does not exist while the argument is still
crossing processes.

Neither column carries the L2 OverlapMap state — the producing task, the overlap
version, whether dependency tracking is creator-only. Those are *decided by* the
chip runtime, so neither an L3 builder nor an L2 caller has anything to put there;
they live on `simpler::{hbg,tmr}::Tensor`, which `Runtime::set_orch_args` adopts
each argument into. The same goes for `is_contiguous` and `extent_elem_cache`:
derived from `shapes`/`strides`, and cached only where a hot path reads them per
task. Contiguity follows PyTorch's rule for nonempty tensors: dimensions of
size one do not constrain their stride. For example, shape `(64, 1)` with
strides `(1, 64)` is contiguous and permits a zero-copy runtime reshape;
strides `(2, 64)` still describe gapped storage. The boundary descriptor and
runtime caches use the same rule. HBG graph images, TMR tensor copies, and
TensorMap entries preserve the original strides and element extent. An explicit
reshape computes row-major strides for the new shape.

So a merged struct would carry ~70 B that the AICore never reads, in a type whose
size is pinned at two cache lines precisely because the scheduler walks it per
task.

> The one row with a plausible future device reader is `identity`: keying the L2
> OverlapMap by it rather than by `buffer.addr` would make two views of one
> backing bucket together by construction. That needs 32 B — which fits the
> existing `_pad_cl2[36]` at `sizeof == 128`, i.e. **without** merging anything
> else. If it is ever done, the H2D copy-in step must mint a *new* identity for
> each copy, because the device buffer is a distinct backing from the host
> one it was copied from.

### Rejected: keep the wire type transport-only, use `ChipTensor` in the L3 orch

This keeps one user-visible type but pays a conversion at every hop: the orch
builds a `ChipTensor`, the mailbox needs the self-describing form, and the
consumer needs a `ChipTensor` again. Each conversion has to **rewrite the
address** — and the sender cannot know the receiver's, so the receiver ends up
guessing. That is the pre-P1-B mechanism: `_rewrite_blob_host_addrs` rewrote
addresses by **numeric range** and mis-rewrote device pointers that happened to
fall inside a registered host range, patched by adding a `child_memory` skip
whose own comment records the hazard.

### Shipped instead: each named for what it is

Both are called what they are, and by the **same** name in both languages, which
is what [codestyle rule 13](../.claude/rules/codestyle.md) requires of a public
type. The L3+ wire type is `Tensor` — `simpler.buffer.Tensor` in Python (it joins
`simpler.task_interface`), the
global `Tensor` of `src/common/task_interface/buffer.h` in C++. The device
POD is `ChipTensor` in both, from `src/common/task_interface/tensor.h`.

Rule 13 is what makes the plain names available: the device POD held the global
`Tensor` name until #1681 moved it to `ChipTensor`, prefixing it for the chip
context it belongs to. Neither type needs a namespace to disambiguate it, and
a Python module that imports the wrong one now names a type that exists and
behaves differently — so the mismatch surfaces where it is used.

**So the split costs the user nothing to know.** You name a `Tensor`, submit it,
and the chip's C++ orchestration receives it resolved. Build the view with
`Tensor(buffer, shapes=shapes, dtype=dtype)` and submit it with
`args.add_tensor(t, tag)`. Resolving the address in between is the framework's
job, and keeping the two forms as separate types is what makes that boundary a
type change rather than a silently wrong address.

## Allocating buffers

Select an initialized Device with `worker.device_memory()` at L2, or
`worker.device_memory(worker_id=rank)` at L3. The rank indexes the configured
Device list. Applications that support both kinds of Device can use
`isinstance(memory, FixedDeviceMemory)` after importing the type from
`simpler.device_memory`.

| Storage | How to obtain it | Who releases it |
| ------- | ---------------- | --------------- |
| Shared Host staging | `host = worker.create_buffer(nbytes)` | The caller uses `worker.release_buffer(host)` after its users finish. |
| Orchestration intermediate | `tmp = orch.alloc(shape, dtype)` inside the orchestration function | The runtime reclaims the HeapRing allocation after the scope and its consumers finish. |
| Dynamically allocated device buffer | `buf = memory.malloc(nbytes)` | The caller uses `memory.free(buf)` on the selected Device. |
| Fixed WSE window | `addr = memory.get_base_addr(coreid=2)` or `memory.get_base_addr(memory="global")` | The Worker owns the window until close. Use a byte offset to locate the application object. |

`worker.copy_to` and `worker.copy_from` use the registered owner and bounds.
A Tensor view for a chip task inherits the device buffer or window's identity.
At L3, submit it to the child that owns the handle. Two WSE children sharing
physical GM each query their own handle for that GM.

On Linux, an initialized Direct MPI Worker creates ordinary Host Buffers
with anonymous `memfd` storage (`SHARED_FD_SLICE`). A same-host child
imports the descriptor on demand. Across hosts, each task carries a copy
with the requested access. Explicit named Host exports and ordinary POSIX
shared-memory allocations on the local path use `POSIX_SHM`.

After direct A5 L2 initialization,
a top-level A5 `tensormap_and_ringbuffer` L3 Worker starts chip children in
new interpreters and uses explicit shared inputs. Managed intermediates use
`SHARED_FD_SLICE` for these children, and `FORK_SHM` for forked chip children.
`orch.alloc` and `worker.alloc_shared_tensor` share the HeapRing allocator.
`orch.alloc` also registers the intermediate as an orchestration queue payload.

## Naming a view

`Tensor(buffer, shapes=..., dtype=...)` names a view over the backing:

```python
from simpler.task_interface import Tensor

v = Tensor(h, shapes=(M, N), dtype=dtype)                     # contiguous
v = Tensor(h, shapes=(N, M), dtype=dtype, strides=(1, M))     # transposed
v = Tensor(h, shapes=(M, K), dtype=dtype, byte_offset=off)    # sub-region
```

Construction copies the descriptor and validates the view; it neither allocates
backing storage nor reads or transfers its contents. All views keep the same
Buffer identity. A Tensor snapshot does not retain allocation ownership or prevent
explicit Buffer close; submission still validates live registration. Constructing
a new view from a closed Buffer is rejected.

Domains expose the same Buffer/Tensor interface through `domain.member(rank).buffers[name]`.
Across nodes, existing `REMOTE_SIDECAR` entries locate VMM backings while preserving canonical
identity, access, extent and view geometry. Sender and receiver revalidate private registration,
target chip and the complete descriptor; release or name reuse invalidates old references.
The domain owns its windows; session entries only borrow them, so ordinary remote free/copy/export
rejects these entries. Pass domain ref/rank explicitly for context, without inferring it from a Tensor.

`buffer.tensor(shapes, dtype, ...)` is a compatibility forwarding method to this
constructor. The existing descriptor-based constructor remains available for
internal wire callers. Both use the same geometry validator.

`strides` are **element** strides and are strictly > 0 — broadcast (stride 0) and
negative step are unsupported, and a singleton dimension's stride is never
normalized away. `byte_offset` is a **byte** offset and must be a multiple of the
dtype size.

HBG and TMR argument dumps preserve the original strides and record
`is_contiguous` as a required JSON boolean for each tensor. Core Swimlane reads
both fields from the manifest. Its replay generator uses the TMR descriptor
layout, where the flag is at byte 42. The HBG descriptor has the flag at byte 39.
The HBG tests cover the exported metadata and payload, and the TMR tests also
check the generated replay descriptor arguments.

A HOST `Tensor` can describe one to eight axes (`MAX_WIRE_TENSOR_DIMS`).
A `ChipTensor` accepts one to five (`MAX_TENSOR_DIMS`). Slice higher-rank
inputs before chip dispatch. For example, `x[1, 0, 0, 0]` selects a
`(1, 32)` view of a `(2, 1, 1, 1, 1, 32)` tensor.

Index a Tensor with integers, positive-step slices or one ellipsis to get
another descriptor over the same Buffer. For example, `x[r]` drops the leading
axis and `x[r, :, 2:10]` also narrows the last one. Both preserve the source
offset and strides when computing the new geometry. Indexing never maps or
copies storage. Integer indices may be negative. Empty views, scalar results,
new axes and strides outside the positive uint32 range are unsupported.

## Submitting a task

```python
ta = TaskArgs()
ta.add_tensor(Tensor(a_h, shapes=(SIZE,), dtype=DataType.FLOAT32), TensorArgType.INPUT)
ta.add_tensor(Tensor(out_h, shapes=(SIZE,), dtype=DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
orch.submit_next_level(chip_handle, ta, cfg, worker=0)
```

`TaskArgs` carries `Tensor`s. By default the scheduler looks up prior writers
for `INPUT` and `INOUT` and publishes every writable view. A pure output
only publishes. Use explicit dependencies to order conflicting overwrites
and [writes after reads](orchestrator.md#semantics). The scheduler
groups views by the identity of the underlying allocation. For an imported
window it adds the window's byte origin to the view offset exactly once.
It checks for conflicts in allocation coordinates in two stages:

1. **Bounding range.** `[byte_offset, byte_offset + extent)` on each side.
   Disjoint boxes are disjoint views, answered in O(1).
2. **Per-dimension intersection**, when the boxes do overlap. Each origin is
   decomposed into per-axis coordinates and the axes are intersected one by
   one; disjoint on any single axis makes the views disjoint.

So two disjoint slices of one buffer carry no edge and run concurrently —
`x[0]` and `x[1]` of a rank-major tensor by stage 1, and `x[:, 0:4]` versus
`x[:, 8:12]` of a matrix by stage 2, whose bounding boxes interleave because
every row of one sits between two rows of the other.

This is the host-side counterpart of the L2 OverlapMap cascade, and carries the
same limits. Stage 2 models only pairs sharing one canonical row-major layout —
same dtype and `ndims`, identical `strides` descending as exact multiples down
to 1, origins on that layout's lattice. A transposed pair, a stepped slice, or
two views of different rank over one backing fall through as *overlapping*, as
does a producer a later write only partly covers. Every fallback is in that one
direction: an extra edge is possible where the truth is subtler, and a real
dependency is never dropped.

An extra edge is normally just lost concurrency. It is not always: where two
tasks rendezvous with each other, a spurious edge holds back the dispatch that
would release the other, and the run deadlocks. That is why the disjointness
above is answered precisely rather than conservatively.

## Reading and writing Host elements in orchestration

An L3 or higher callback can read one ready Host element or write one
element by its logical coordinates. The Worker resolves the live backing
for the current callback and reuses its mappings. Neither operation exports
a view, copies the whole tensor or transfers data from a device.

```python
def graph(orch, args, cfg):
    counts = args.tensor(0)  # ready INT32 INPUT
    blocks = args.tensor(1)  # INT32 OUTPUT of length nranks
    for rank in range(blocks.shapes[0]):
        count = orch.get_tensor_data(counts, (rank,))
        orch.set_tensor_data(blocks, (rank,), (count + 127) // 128)
    # The callback can now read blocks or pass it to a child as INPUT.
```

Use one integer per axis in a tuple, including the trailing comma for
a vector. Negative indices count from the end of their axes. A slice
retains its byte offset and element strides, so `matrix[row]` at
`(column,)` addresses the same element as `matrix` at `(row, column)`.

Both methods support signed and unsigned 8-, 16-, 32- and 64-bit integers
and `FLOAT32`. Reads return a Python `int` or `float`. Integer writes require
an integer and never wrap. `FLOAT32` accepts an `int` or `float` and rounds
to single precision. Booleans are invalid as indices and values.
Invalid argument types raise `TypeError`, a wrong index count or an
out-of-bounds index raises `IndexError`, and a value outside the numeric
range raises `OverflowError`. An unsupported dtype, a Device tensor,
expired storage or insufficient access raises `ValueError`. Access outside
the owning Worker's callback thread raises `RuntimeError`.

The Buffer grant and the caller's directions both apply. Reading requires
`READ` or `READWRITE`, and writing requires `WRITE` or `READWRITE`.
For Host storage passed in `TaskArgs`, the caller's declarations are fixed
at callback entry. An element, a complete `orch.host_view`, a managed copy
range or a forwarded child view must fit a declaration for that window.
Writes require a writable declaration. A strided declaration covers only
the bytes of its elements. A dense alias cannot fill in the gaps. When
the runtime cannot prove coverage or disjointness for an interleaved
layout within its bitmap budget (8,388,608 bits per mask), it raises
`ValueError`. Regular slices can cover much larger spans without a mask.

`worker.make_tensor_arg` preserves the storage identity and offset of a
slice of the Worker's `Buffer.host_view()` or a recognized external alias,
including a Torch tensor exported through NumPy and a memoryview. The
requested span, including stride gaps, must fit the supplied view. Register
external storage once and derive views from it. The Worker rejects ambiguous
overlapping registrations it can identify, including separate mappings of
overlapping bytes of a shared file on Linux. Callers must retain the storage
and avoid independent registrations of aliases with unknown provenance.
Keep the array that owns a NumPy column alive. A temporary contiguous
column can go out of scope after registration, including for a Fortran-order
array. For a resizable buffer such as `bytearray`, wait for every use to
complete before resizing. After resizing, call `make_tensor_arg` again and
replace the old tensor in any reusable `TaskArgs`.

Forward shared storage explicitly through each level. Code that uses a
raw pointer, an external tensor or a SubWorker's underlying mapping must
observe the same byte limits itself.

`INOUT` can depend on the original contents. `OUTPUT` and `OUTPUT_EXISTING` must
produce the declared results independently of old contents. A callee can
read its own results or forward them as child inputs as soon as it produces
them on a readable backing.
The runtime does not track which elements have been initialized.

These operations add no DAG edge and perform no wait. Before reading an
asynchronous result in the callback, wait for its producer to succeed with
`TaskCompletion.wait()`. Before a direct overwrite, wait for every
conflicting reader and writer. For a later task overwriting an earlier
reader's input, use `task_args.add_dep(reader_handle)` to order the write.
Keep local temporaries within their allocating scope. A completed write
is visible to later submissions from the callback. With
[Direct MPI](direct-mpi/buffers.md) the
callback operates on the local window or staging buffer. Successful task
completion includes any required writeback to the caller.

## Reading Host input metadata in orchestration

An L3 or higher callback can read a ready Host input to choose task arguments.
For example, read the first `nranks` entries of a counts tensor that may have
extra capacity.

```python
def graph(orch, args, cfg):
    nranks = args.scalar(0)
    with orch.host_view(args.tensor(0)) as counts:
        if len(counts) < nranks:
            raise ValueError("missing rank counts")
        sizes = counts[:nranks].tolist()
    # Use sizes[rank] as a Python scalar when building each task.
```

`orch.host_view(tensor)` applies the tensor's offset, shape and strides to
the local backing without copying the data. A vector returns a read-only
Python `memoryview`. Higher dimensions return a `HostTensorView` that uses
Tensor slicing to select rows. Both expose `shape`, byte `strides`,
`tolist()` and `release()`.
Indexing supports signed and unsigned 8-, 16-, 32- and 64-bit integers
and `FLOAT32`. For multidimensional tensors use `view[row, column]`.
Device tensors, write-only grants and unsupported dtypes raise `ValueError`.
Keep the input alive and stable through the read. Release the view and any
slices within the callback. A local view of an `orch.alloc()` or
`worker.alloc_shared_tensor()` buffer must also end before its allocating
scope exits. Reading a view adds no dependency and does not wait for a
producer. To read an intermediate in a nested callback, submit the producer
first and pass the tensor as an `INPUT` to the child task. The task dependency
orders the callback after the producer.

HeapRing reclaims storage when the scope and its consumers release it.
A mailbox receiver borrows an inherited shared address or a registered
HeapRing file slice for the invocation. It keeps at most one mapping per
registered heap file until the endpoint closes. It does not retain an
identity or forwarding handle for each allocation. Finishing a run needs
no heap eviction request to a child that may already be executing another run.

## Reading and writing data — torch only at the boundaries

Computing on data in the callback would be invisible to dependency inference.
Use **torch only outside `run()`** (fill inputs,
read outputs) or **inside a Python sub-worker** (a compute leaf):

```python
h = worker.create_buffer(n * 4)
torch.frombuffer(h.host_view(), dtype=torch.float32, count=n).fill_(5.0)  # before run()
entry = worker.register(my_orch, kind="orch")
worker.run(entry, args)
result = torch.frombuffer(out_h.host_view(), dtype=torch.float32, count=n)  # after run()
```

Use `buffer.host_view()` to export a local Host memoryview independently of its
backing implementation. Device or closed Buffers reject this operation. Release
the export and any derived views before closing storage; a live buffer-protocol
export prevents the underlying mapping from closing. Existing `.shm.buf` callers
remain supported. Libraries that extract raw pointers must keep the export alive
for the duration of their use. CPU writes are not synchronized with device readers.

## How a tensor reaches its consumer (three-way split)

Chip consumers share the private `_materialize_chip_task_args` conversion in
`simpler.task_interface`. It resolves this invocation's descriptors through the
caller's `ImportRegistry` and builds a fresh snapshot of type `wse::ChipArgs`
on WSE or `ChipStorageTaskArgs` on other platforms. Direct L2,
serial/staged chip-child dispatch, and the compatibility `ChipWorker` use it.
Endpoint/callable checks and accepted backing references precede conversion;
import-cache closure stays with each caller, including after a failed conversion.
This conversion resolves addresses and lowers MAP to DEVICE/NONE. It
preserves views, directions, other transfers and scalar bits. It does not
copy tensor contents or authorize external allocations.

A `Tensor` on the wire is materialized differently by each consumer:

| Consumer | What it does |
| -------- | ------------ |
| **Chip leaf (L2 runtime)** | Decode the POD blob with `read_args_from_blob`. Under the import registry lock, bind each current view, including **strided** views, to its live backing in argument order. Only the operands needing import, descriptor diagnostics, or mapping resolution call the Python resolver. Import errors take precedence over chip conversion errors. Submit the resulting `ChipTensor` values with `_submit_chip_run_materialized`. |
| **Python sub-worker** (compute) | Map each one into a `MappedArg`; the callable computes with `torch.frombuffer(arg.buffer, ...)`. No `ChipTensor`. |
| **Nested L4→L3 orch** (forwarding) | Re-export local backings or forward a Direct MPI import within its granted window. |

**Local re-export.** On the mailbox path, L3 creates one forwarding handle
per backing and preserves the source descriptor's canonical identity.
Forwarding alone needs no mapping. Reading a Host view materializes its
backing locally. Borrowed descriptors only authorize reads during the
receiving callback. Explicit buffers remain cached until release.

**Direct MPI Host windows.** Each [import](direct-mpi/buffers.md#share-a-window-between-two-l3-ranks-on-one-host)
has its own lifetime, bounds and permissions. An L3 that stages these windows
for children gives each local mapping a distinct descriptor identity. It also
retains the original allocation identity and byte origin for scheduling.
For example, a write at offset 1 in a window starting at byte 2 touches the
same first byte as a read at offset 2 in a window starting at byte 1.

## Canonical identity

Every backing carries a fixed-length 32-byte identity — an opaque per-incarnation
`owner_instance_id`, a `buffer_id` unique within that incarnation, and a `generation` that starts at
1 and increments whenever a `buffer_id` slot is reused (so a stale descriptor for a recycled slot is
rejected rather than silently resolving).

The import cache keys on the descriptor identity. Dependency inference uses
the original allocation identity when a mapping has a separate storage
reference. This lets two imports have independent lifetimes while ordering
conflicting accesses to the same bytes, even at different virtual addresses.

Nothing inside the identity bounds a read: it has no length field. Hashing and comparison are
therefore in-bounds for any bytes that arrive, structurally rather than by validation. The owning
worker's tree path is deliberately **not** part of it — a path is reused across restarts and
contributes no uniqueness, so it is interned to a diagnostic `owner_worker_path_id` whose table lives
only in the owning process. An id another process minted renders as `<path#N>`; nothing routes,
gates, or keys on it.

## Backends

| Backend | Materializes to | `body` must be | Used for |
| ------- | --------------- | -------------- | -------- |
| `POSIX_SHM` | a named shm mapped into the consumer | the shm name: 1–32 bytes of printable ASCII, no `/` | named Host exports and local POSIX buffers |
| `POSIX_SHM_WINDOW` | a window in a named mapping | a 1–24 byte shm name followed by the window's byte origin (u64 LE) | a peer import on a Direct MPI L3 |
| `FORK_SHM_WINDOW` | the local address of the window | the nonzero window base and the byte origin in the owner allocation (two u64 LE values) | a Direct MPI L3 staging a peer window for a child |
| `SHARED_FD_SLICE` | a view of an anonymous memory file or a shared heap mapping | producer PID (u32), inherited fd (u32), slab offset (u64), all LE | Linux Direct MPI `create_buffer` and `Orchestrator.alloc` / `alloc_shared_tensor` in an L3 Worker with exec chip children |
| `OWNER_HOST` | address in the owner process only | exactly 8 bytes, a non-zero u64 LE base | direct L2 access or Direct MPI staging and copyback. A child cannot import this address |
| `FORK_SHM` | the same VA, no map | exactly 8 bytes, a non-zero u64 LE base | a pre-fork `MAP_SHARED` host buffer (e.g. `share_memory_()`), writable from the child |
| `FORK_COW` | the same VA, no map | exactly 8 bytes, a non-zero u64 LE base | a pre-fork plain host buffer: copy-on-write, so **READ only** |
| `VMM_WINDOW` | the device VA of the window carved by `allocate_domain`, no map | exactly 8 bytes, a non-zero u64 LE base | communication-domain window / buffer |
| `DEVICE_MALLOC` | the device pointer, no map (chip-local) | exactly 8 bytes, a non-zero u64 LE base | `memory.malloc` or `orch.alloc_child_tensor` |
| `REMOTE_SIDECAR` | (P2) resolved via the remote transport | empty | an arg to a remote L3; the descriptor rides in the sidecar |

**The body rule is enforced, not advisory.** `backend_kind` is what selects how a
consumer reads `body`, so a body that does not fit that reading is not a smaller
backing — it is a different value, and a short address body reads as a truncated
pointer indistinguishable from a real one. Construction and every decode run the
same check, so a descriptor that breaks the table above cannot be built or
received. Two consequences worth knowing:

- **Bytes past `body_len` must be zero**, as must a `Tensor`'s `shapes` /
  `strides` slots past `ndims`. Both are regions a producer chose not to fill,
  and the whole struct crosses the process boundary, so whatever the owner's
  memory held there would cross with it. The `_pad` fields are *not* covered:
  they are alignment slack, and `CanonicalIdentity`'s is deliberately tolerated
  so two decodes of one backing still key alike.
- **A POSIX shm object smaller than the descriptor's `nbytes` is refused at
  import.** Every view bound check is `byte_offset + extent <= nbytes`, so an
  unverified `nbytes` makes all of them vacuous.

For both Host window descriptors, `nbytes` is the window length and
`Tensor.byte_offset` is relative to the window. The scheduler adds the
window origin when comparing views of the same allocation. A consumer
that maps the allocation by name checks that the entire window fits the
mapping, including when reusing a mapping for another window.

## What a submit checks

Every submitted argument list must satisfy the following conditions.

- **`access ⊆ granted`.** A tag may only request what the backing grants.
  `INPUT` needs READ, `OUTPUT` and `OUTPUT_EXISTING` need WRITE, and `INOUT`
  needs READWRITE. Python checks the grant in `add_tensor`. Changing a tag or replacing a view forces a
  new check at submit. A child writing through a read-only copy-on-write
  backing would otherwise silently lose its writes.
- **Host inputs in L3+ callbacks and CPU SubWorker tasks.** No byte of
  an `INPUT` may be written by this call or its descendants. Binding rejects
  an `INPUT` overlapping an `OUTPUT`, `OUTPUT_EXISTING` or `INOUT` in either
  argument order, before the callback runs or the child task is published.
  This applies in both builds, including with `no_dep=True`. Disjoint even
  and odd elements can share a backing. For an in-place update that uses
  old values, declare the updated elements as `INOUT` and exclude them
  from any `INPUT`. Each Group member must satisfy the rule separately.
- **Other write overlap within one task.** Each `OUTPUT`, `OUTPUT_EXISTING` or
  `INOUT` must be disjoint from every later argument on the same backing,
  including `INPUT`. A read-only H2D input may overlap a
  HOST/NONE writer because staging snapshots it before host orchestration.
  Two HOST/NONE views with a writer must be disjoint in either order.
  Reordering other arguments can change the result of this check.
  Separate device copies of a host backing can hide the overlap from the
  L2 dependency map.
- **Signature agreement.** At every declared tensor position, the
  invocation direction must match the chip callable's signature. Setting
  `no_dep=True` skips only the submitting scheduler's TensorMap processing.

The host binding's build type controls repeated validation. In Release
(`NDEBUG` defined), chip submissions still reject overlapping HOST/NONE
views with a writer before snapshots detach the input addresses. Outside
this check and the Host input rule above, L3 trusts the caller to satisfy
the within-task overlap rule. Violations
can silently corrupt results. L3 reuses the
grant and transfer checks from construction for unchanged arguments. It
rechecks invalidated grants and transfers even when overlap diagnostics
are disabled. Both builds compare views across tasks to infer dependencies.

Debug builds (`NDEBUG` undefined) recheck the view at `add_tensor` and always
perform the full grant, transfer and overlap checks at submission. Build the
Python extension with `pip install --no-build-isolation -e . --config-settings=cmake.build-type=Debug`
to enable these checks. PMU, swimlane capture and other `CallConfig` diagnostics
leave this choice unchanged. Both builds validate received mailbox views and
check the lifetime and ownership of device allocations on each submission.

Group members are not compared against each other: a group is one node, and
naming one buffer as every member's output is how it publishes a single
completion token for a downstream task to depend on.

## Scope / status

`TaskArgs` carries each Tensor view to the consumer. Every submission must
satisfy the [argument rules](#what-a-submit-checks) above. The build mode
determines which checks L3 repeats. A device backing resolved by
`materialize` yields a pointer meaningful only on its owner chip.
The submit path enforces this endpoint and `address_space` check.

For [local mailbox requests](worker-manager.md#34-frame-layout), a shared
CHIP template supplies the selected rank's sources. L2 checks each view
after applying its offsets. The [inline blob](task-flow.md#mailbox-argument-layout)
carries `Tensor` records with either header. `TaskArgsView::tensors` in
[`task_args_wire.h`](../src/common/task_interface/task_args_wire.h) validates
each view as the receiver decodes it. Callable references and CCU bindings
have separate arrays after the scalars. Direct MPI decodes each
`TensorWire` and resolves its descriptor on the receiving rank.
At L2, the worker materializes the views into the `ChipTensor` records in
`PlatformChipArgs` before calling the chip runtime.

Buffer lifecycle robustness is partly in place, and which guarantee applies
depends on the API that releases the storage. `DynamicDeviceMemory.free` is atomic with a
direct L2 submission's accepted-use registration — see
[Direct L2 invocation binding](#direct-l2-invocation-binding). `release_buffer`
and deferred physical free are still P2.

## Direct L2 invocation binding

`submit() on an L2 Worker` snapshots the TaskArgs views, tags, transfer requests and
scalar values before binding. This copies descriptors and scalar values, not tensor
payloads. Changing the caller's TaskArgs after that boundary cannot redirect the
accepted call or change its retained Buffer identities.

Direct L2 snapshots enforce grants and check write overlap in both builds.
Every DEVICE_MALLOC or VMM_WINDOW argument must match a live allocation's complete
descriptor on the target chip, including its identity and generation. A cached
import does not authorize a revoked allocation. Rejection precedes import and
native submission.

Validation and in-flight identity registration share the chip lock `DynamicDeviceMemory.free`
holds across its own revoke, which makes the two orderings exhaustive: a
submission that registers first makes a later free refuse, and a free that
revokes first makes the submission reject. The reservation then protects
materialization, native submission and execution through run finalization; a
failed bind or rejected submission drops it. This retains the existing fail-fast
in-flight free contract, without adding deferred physical free.

`release_buffer` is **not** inside that fence. It samples the same in-flight set
and then closes the backing, so a submission accepted between the sample and the
close can still map an identity that release is about to unlink. Bringing host
backing release inside the fence is part of the P2 lifecycle work above.

This registration boundary covers `Worker` TaskArgs submission, including
[borrowed device sources](#borrowed-device-sources-at-direct-l2).
`ChipWorker.run(handle, args)` also accepts `TaskArgs`, using the same snapshot,
import registry and POD conversion for scalars, contiguous HOST/H2D arguments and explicit HOST/NONE views. It rejects
DEVICE descriptors before any import: device provenance and source retention
belong to `submit() on an L2 Worker`. The resolved `ChipStorageTaskArgs` entry
remains a compatibility path with caller-managed addresses.

A synchronous ChipWorker call owns its imported host mappings through native
return, including output copies. A binding failure releases those mappings.
`RunPreparationRefused` releases this call's imported host mappings; later calls
still require a usable context. Other native-call exceptions leave completion
unproven, so the imports remain alive,
further public `run` calls are refused, and only successful `finalize` releases
them. Failed teardown preserves them for retry. Public `run` and `finalize` are
serialized. Descriptors do not retain the caller's allocation: callers must keep
host storage valid through successful return or successful teardown after an
error; no Buffer ownership transfers to ChipWorker. HOST/NONE is consumed by HBG host orchestration; it provides no cross-side mapping.
Explicit task dependencies stay an L3 orchestration concept: a direct L2
submission is one task, so no `TaskArgs` dependency entry reaches the chip
through this path.

## Borrowed device sources at direct L2

```python
from simpler.buffer import Buffer
from simpler.task_interface import DataType, TaskArgs, Tensor

# worker is initialized and owns the device context containing ptr.
source = Buffer.wrap(address=ptr, nbytes=capacity, location=worker.device_location)
args = TaskArgs()
args.add_tensor(Tensor(source, shapes=(count,), dtype=DataType.FLOAT32))
run = worker.submit(callable_handle, args)
run.result()
source.close()  # revokes the registration; does not free ptr
```

`BufferLocation` identifies one native environment binding, not just a device
ordinal or a Python Worker's READY state. The binding records the process,
a non-repeating native incarnation, context generation, device and ownership
policy. Source wrapping, descriptor validation and submission compare against
the same binding. Successful native teardown invalidates it even if a facade
still says READY; failed rollback or teardown retains it for cleanup retry.
The binding's generation is independent of Buffer and pipeline generations.

The public provider is an initialized direct L2 `Worker` with owned or borrowed
RTS initialization.
Another Worker, a forked process, or a closed context cannot use that location.
Reading this descriptor does not require a current RTS context. Device execution
separately checks the runner's adopted RTS context; the logical identity is not
an RTS reset detector or a check of the external pointer's actual allocation.
`Worker.init(borrowed_context_generation=...)` attaches a borrowed RTS context;
source wrapping does not perform that attachment and does not support HOST/remote
wrapping.
No new wire placement field or cross-Worker grant is introduced.

Wrapping creates a source registration, without adding a consumer allocation
or mapping. Submission checks the complete descriptor and source liveness,
then installs a private consumer snapshot and reserves the source through run
finalization. The existing geometry, direction/grant, transfer, exact-worker
and import checks still apply. Live source ranges cannot overlap; overlap with
Worker-owned allocations is rejected on attachment. Derive multiple views
from the existing Buffer rather than wrapping its address again.

`source.close()` refuses in-flight use and revokes an idle registration under
the same source lock that reserves submissions. Cached consumer metadata
cannot revive it. Rewrapping a released address mints a different identity.
`DynamicDeviceMemory.free` never frees source storage. Worker copy operations currently
accept owned buffers only; use the external allocator's IO for source storage.

The caller guarantees the actual device, capacity, address stability and
physical lifetime, including recovery from failed execution. Neither Buffer
nor Tensor retains a Python allocation owner. A materialization failure
releases its reservation. A proven `RunPreparationRefused` also releases
only that invocation's reservation. On any unresolved failure, keep the
allocation alive through confirmed cleanup of every user. Discarding a handle
or resetting the device provides no release evidence to this API. Worker close
drains unawaited successful runs, but may also reset the device it owns.

### Native storage owners

`Worker.register_device_storage` adds a native lifetime to a direct L2 source
on borrowed A2/A3 onboard contexts. Build the adapter against the same
`src/common/worker/native_storage.h` as the extension. Supply a named
`simpler.NativeStorage` capsule pointing to an immutable `SimplerNativeStorage`.
The producer holds one live reference while the capsule exists. It guarantees
the actual allocation, stable address, callback code lifetime and a unique
context generation matching `Worker.init`. The Worker checks the process,
device, generation, exact base and full byte count. Derive views from the
returned Buffer; do not register an interior pointer or resize the backing.

Registration retains an independent native reference. Rejected adoption drops
that reference. Retain and release are infallible, thread-safe native operations;
they must not call Python, take the GIL or reenter the allocator. The allocator
counts the registered capacity in committed bytes. Device-only eager Kernel
calls without diagnostics can also join with caller-kept external allocations.
The full backing range must be either covered by one known allocation or
disjoint from all tracked allocations. Communication views still need native loans.

Close the source in the current borrowed context after its last run retires,
before closing the Worker. A busy release leaves the same registration available
for retry. Successful release drops the Worker's reference. If it is the last
reference, the producer's release callback may free the allocation. Retain a
separate owner reference if the allocation must survive close.
Each registration has a native receipt independent of its address. An interrupted
registration rolls back by identity even if the source lock or operation lease
exits before the caller receives the Buffer. If rollback is busy, the Worker holds
the range without admitting uses and retries cleanup on overlapping registration.
Release revokes submission before calling the allocator. Only a confirmed busy
or context refusal restores use. After interruption, retry `close()` on the same
handle: a completed release never frees the address again. An unconfirmed release
blocks use and reuse until the native release callback confirms cleanup.
Normal Worker teardown drains outstanding runs and sweeps remaining owners.
Fatal device abandonment is not a release receipt; it can strand references
rather than invoke callbacks on an unsafe device.
