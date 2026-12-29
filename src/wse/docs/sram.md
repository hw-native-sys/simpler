# Fixed device memory

WSE establishes its memory windows when the Worker initializes. The platform
provides one local application window per Core, a shared sync SRAM window on
each Device, and an optional global memory (GM) window. Addresses and lengths belong to the
device context and stay valid until it closes.

The simulation configures each Core's total SRAM capacity and runtime
reservation in bytes. In the simulated address space each Core occupies one
contiguous block, starting with Core 0. Its application area starts at the
beginning of the block and its private runtime area occupies the tail.
A Core's block starts after the **full capacities** of preceding Cores.
Applications query each window so their layouts also work on platforms that
map the windows at different device addresses.

Each of the 144 Cores can address all application SRAM windows on its Device.
The default `hardware.devices_per_gm_domain` is 1. Each L3 child owns
an independent 64 GiB GM window. Equal offsets on different Devices name
different storage. An explicit read-only grant imports a page from another
Device without a second capacity charge.

The [shared-domain test model](../../../tests/st/wse/configs/README.md)
groups four consecutive physical Device IDs into one GM domain.
An L3 Worker may start any subset in any order. Each domain belongs to that
Worker. Its lowest participating Device ID accounts for the full GM capacity
in `committed_device_memory`. The spec sets the capacity of **one domain** with
`hardware.global_memory_bytes`. Zero disables its window. Each standalone L2
Worker and each new L3 Worker initializes its own storage.

During local L3 startup the parent creates a private directory and passes its
path and the physical Device list to each child. After fork, the WSE runtime
uses its compiled spec to reserve one agreed address space for the participating
domains. A child maps only its home GM and same-domain application SRAM/Kernel Sync;
foreign domains remain inaccessible reservation holes. GM domains occupy distinct
offsets in the group's sparse backing file. An `address-space` agreement records
the common base, extent and model/topology fingerprint. An occupied address or
incompatible model fails attachment without replacing unrelated mappings.
The parent retains the directory through
Worker execution for lazily created collective control and failure records,
then removes it after child teardown. Startup rollback also removes it after
reaping the children. Their GM mappings remain valid
until their native contexts are destroyed, including across device
finalization and reinitialization on the same context. A child that cannot
attach fails Worker initialization and reports its Device and the reason.

Host copies can populate both local and global windows. Moving data from
global memory to a Core during execution requires a separate transfer.

The fixed device specification sets two capacities, `hardware.kernel_sync_sram_bytes`
and `hardware.calendar_sync_sram_bytes`. Each executing Core receives the same
kernel base and extent in its GlobalContext. The Host planner assigns dependency
words from the start of the calendar region. Its tail holds one DMA completion
word per submission slot, separately from application notification words. The platform initializes the memory when
creating the Worker. Kernel words persist between submissions until their owners
reset them at a safe synchronization point.

See [same-domain SRAM addressing](sram-domain.md) for active Device mappings and reserved slots,
physical Device selectors, allocation, input binding and lifetime rules.

## Worker usage

```python
import torch
from simpler import Worker, WorkerSpec
from simpler.task_interface import DataType

worker = Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph")
worker.init()
try:
    memory = worker.device_memory()
    core3 = memory.get_base_addr(coreid=3)
    data = torch.arange(16, dtype=torch.float32)
    address = core3 + 128
    worker.copy_to(address, data)
    tensor = address.tensor(shapes=(16,), dtype=DataType.FLOAT32)

    global_memory = memory.get_base_addr(memory="global")
    worker.copy_to(global_memory + 128, data)
finally:
    worker.close()
```

`get_base_addr(coreid=0)` also selects local SRAM. The explicit form is
`get_base_addr(memory="local", coreid=0)`. Global memory takes no Core ID. When global memory is disabled, querying it reports that
the window is unavailable.

At L3, select a child explicitly with `worker.device_memory(worker_id=...)`.
The rank indexes the configured Device list. For `device_ids=[0, 1]`,
child 0 owns GM 0 and child 1 owns GM 1. To read a page from GM 0 on
Device 1, grant access before the first task submission in the L3 root:

```python
# Host preparation: reserve and populate an exclusive page in child 0's home GM.
source = (worker.device_memory(worker_id=0).get_base_addr(memory="global") + 4096).tensor(
    shapes=(1024,), dtype=DataType.INT32,
)

def root(orch, _args, _config):
    grant = orch.allocate_domain(
        name="kv", members=[0, 1],
        bindings={"kv": {"source": source, "reader_ranks": [1]}},
    )
    kv = grant.member(1).buffers["kv"].tensor(shapes=(1024,), dtype=DataType.INT32)
    args = TaskArgs()
    args.add_tensor(kv, TensorArgType.INPUT)
    # Add the consumer's other operands before this single root's submission.
    orch.submit_next_level(read_handle, args, worker=1)
```

The grant maps the actual existing pages read-only, without clearing, copying
or charging GM capacity again. Source and extent must be page-aligned; callers
reserve exclusive complete pages instead of rounding a small payload outward.
Only selected reader ranks receive a Buffer. Local import addresses may differ,
but dependency inference uses the original storage identity and byte origin.
Mapping permits access; producer completion still orders when data can be read.
Bind every candidate of an indirect address table and keep its domain alive
through the last consumer. A raw scalar pointer does not declare a dependency.

`retain_after_run=True` permits exact-configuration reuse. Release immediately
rejects new views/submissions and revokes mappings only after accepted readers
drain. Source GM remains valid. A grant does not enable remote SRAM, Kernel Sync,
Group synchronization or cross-Device DMA. `rt_global_tensor` resolves only
home GM even while a foreign grant is active. Native Block admission rejects
writable operands backed by imported read-only pages before launching kernels.
The ordinary Host-copy API accepts the granted member Buffer; this binding mode
does not allocate symmetric communication contexts or workspaces.

Capture records distinguish each grant's source domain, original byte origin,
mapping identity, permission and map/unmap times. Access offsets name the source
storage; `mapping_offset` is relative to the imported range. Retired mappings
remain in report history, and multiple aliases never add physical GM capacity.

Address arithmetic and copy offsets are in bytes. A derived address retains
its original window identity and available length. Copies must fit in that
window, including when the adjacent address belongs to another Core.
Application copies cannot write the runtime reservation. Layouts that need
object-level overlap checks must also track the offset and length of each
object placed within a window.

### Allocate local SRAM

Use `memory.alloc_local` for application data and scratch space. Each
request takes the first available interval with 128-byte alignment and
padding. The returned address exposes the requested byte length. A raw
address from the window alone reserves no space.

```python
memory = worker.device_memory()
(state,) = memory.alloc_local([72], shape=(3072,), dtype=DataType.UINT8)
(scratch,) = memory.alloc_local([72], shape=(1024,), dtype=DataType.UINT8)
# Use the allocations in your program and wait for their last consumer.
memory.free_local([scratch, state])
```

A request across several Cores succeeds or fails as a unit. Workspace
consumes space only when requested. Use `bind_input` for an existing
input Tensor whose range must remain protected for the Worker lifetime.
A submitted window view protects its byte span, including stride gaps.
Other runs may use disjoint space on the same Core. For example, a bound
input at bytes `[1024, 1152)` leaves room for two outstanding 512-byte
allocations at `[0, 512)` and `[512, 1024)`.

The runtime uses the same allocator for storage owned by a direct L2 run.
Each submission has separate storage. Completion releases it automatically.
A wait timeout leaves the reservation in place until a later wait or Worker
shutdown drains the run. A clean `RunPreparationRefused` releases the
temporary storage immediately. If execution may still be in progress after
a native failure, close the Worker. It blocks further allocations, copies,
releases and submissions, including calls with only scalar addresses.

### Schedule compute and transfers on one Device

The [five-task example](../../../tests/st/wse/host_build_graph/write_notify/test_write_notify.py)
submits two inputs, one output and a receiver ID. The WSE deployment
specifies the private pool sizes and Core selectors for its
[orchestration](../../../tests/st/wse/host_build_graph/write_notify/kernels/orchestration.cpp).
The receiver can change on each call. The following excerpt assumes
that `args` contains the three external Tensors and that
`config.output_prefix` names a directory dedicated to this run.

```python
handle = worker.register(program)
args.add_scalar(72)
run = worker.submit(handle, args, config)
run.wait(timeout=60)
```

At direct L2 submission, WSE allocates a private pool on each selected
Core and inserts its INOUT byte Tensor into the native argument snapshot.
The caller's arguments stay unchanged. Pool sizes are positive multiples
of four bytes and include room for notification counters. The allocator
preserves the usual 128-byte alignment and padding. For a 3080-byte pool,
the report lists `pool_bytes` as 3080 and `pool_reserved` as 3200. Only
the requested 3080 bytes are available to the graph. Scratch buffers use ordinary
`alloc_local` and `free_local` calls and can outlive a single run.

Call `rt_wse_bind_sram` once before submitting tasks. Count all application
tensors, including any INOUT workspace. Exclude scalars and private pools.
The WSE deployment records the number of pools in the registered program.
The Host rejects a missing bind or an inconsistent split before dispatch,
even when diagnostics are disabled. A byte tensor with the same shape and
direction as a pool remains an application tensor.

The following fragment copies one contiguous input into a logical Tensor
on Core 72. Submit its consumer with `add_input(x)`.

```cpp
rt_wse_bind_sram(3);
const uint32_t shape[]{2048};
auto x = rt_wse_tensor(72, TensorCreateInfo(shape, 1, DataType::UINT8));
if (rt_is_fatal()) return;
CoreTaskArgs transfer;
transfer.add_input(args.tensor(0).ref());
transfer.add_output(x);
auto sent = rt_submit_wse_comm_task(transfer);
```

Use `Tensor::view` on an existing logical root for partial writes. A
single-Block compute producer can also call `add_output(TensorCreateInfo)`
and obtain its logical output with `get_ref`. The Host checks the required
byte ranges and packs each Core separately. A same-address alias publishes a
dependency, a local copy needs no counter and a remote push contributes
`rows * row_bytes` on the destination. Byte pitches exclude padding from
the count. The source PE can execute independent work after submission.
The graph keeps the source live through destination visibility.

For managed graphs, the Host checks the declared access direction of both
SRAM and GM arguments. A task can read an `OUT` argument only after earlier
tasks have written all the bytes it reads. For a manual view, the submitted
dependencies must already order the read after those writes. The Host
checks that path without adding an edge. Independent GM views created
with `rt_global_tensor` still require a valid mapping and access grant.
Manual ordering does not grant permission to overwrite an `IN` argument.
For pitched local copies, each source row must be disjoint from every
destination row. The unused gaps can overlap.

Memory capture records the issuing PE, interval and occupied rows of a
`LOCAL_COPY` as one read and one write. An alias moves no bytes. Remote
transfers use the existing DMA engine records. After a successful drain,
the runtime reports the expected kernel invocations, local copies and DMA
payload for the dispatch. This lets a transfer-only graph export without
inventing a kernel interval. Both detailed and summary exports check each
dispatch separately. Missing expected observations fail coverage.

An unrolled repeat into the same destination slice may set
`WseCommSpec::previous_round` to the previous transfer's `task_id()`.
This continues the counter and waits for prior readers. Independent remote
transfers use separate counters and disjoint destination runs. The Host
checks the actual rows of pitched copies, including fixed application
destinations. Even a one-byte intersection requires a different layout.
To write another round into a slot, keep the original slice and geometry
and name its previous transfer. Use an ordinary tracked view for each
managed endpoint. Private DMA uses separate counters. A kernel must release its DMA
tickets before managed DMA uses the same PE and finish producing its data
before the kernel returns. A kernel's first DMA submission or
collective preflight drains that PE's managed tickets. The collective
requires an idle PE and can use both slots. The owner consumes each
ticket once through `wait_source`. Compute without DMA can proceed
while managed requests are outstanding.

The [mixed AllToAllV example](../../../tests/st/wse/host_build_graph/write_notify/progress/kernels/mixed.cpp)
declares its scratch space as a graph tensor. The planner places the
64-byte payload and two private counter words inside the same pool as
the scheduler's independent notification word. A deployment that already
reserved all remaining SRAM cannot also allocate a separate pool there.

At swimlane level 2 or higher, each remote transfer has a single visibility
event on the destination Core's Receiver track. Each source DMA engine
links its final payload write to that event, which then links to the Core
executor that dispatches the consumer. In the five-task example, four requests share one
1024-byte threshold and another request satisfies a 2048-byte threshold.
Only PEs 2 and 3 run the consumer. Source ticket release is a separate event.

Use `calendar.json` to check bound views and waits. Join the events in
`wse_events.jsonl` to the DMA swimlane by issuing Core and request ID within
one dispatch. The simulator records the final counter values in ascending
address order in `wse_sram.json` after DMA drains. On successful completion,
WSE matches the native pool locations to the allocations held by this run.
It writes the pool identities and the reservations present at submission
in `hbg_layout` before releasing the pools. Application scratch buffers
appear in `fixed_ranges` alongside other local allocations.

### Per-Core notification counters

Each destination Core issues its own counter IDs for a submission.
`DATA_DRIVEN` kernel outputs and managed WriteWithNotify transfers draw
from the same pool on that Core. For example, two outputs on Cores 2 and
3 can both use ID 0. A subsequent transfer to Core 2 gets ID 1.
An explicit `previous_round` keeps the original Core and ID and advances
its generation and byte threshold. Private DMA counters remain caller-owned.

Set `hardware.notify_counters_per_core` in the simulation configuration
to a single count or an array of `core_count` counts. Each entry accepts
0 through 4096. The default is 4096, the limit of the 12-bit encoding.
A count of zero disables managed notifications on that Core. Exhaustion
fails submission even if another Core has free counters. A run must
also provide four bytes of backing SRAM for each issued ID.

The graph identifies a counter by `(core, counter_id)`. During admission
WSEsim maps ID 0 to the first word in the reserved tail of that Core's
graph pool. ID 0 is valid. A raw DMA address of zero disables notification.
In `calendar.json`, use `core` (or `dst_core` on a transfer) and
`counter_id` for identity. The `counter` field reports the bound address.
Each `hbg_pools` entry in `wse_sram.json` reports `counter_capacity`,
`counter_count` and the final `counter_values` indexed by local ID.
Counters are released with the submission's pool.

### Data-driven kernel outputs

Use `DepMode::DATA_DRIVEN` for a managed SRAM Tensor written through DMA
by one or more InCore kernels. Before dispatch, the runtime waits for
every output view that intersects the bytes read. A partial read of one
view still waits for that entire view.

After all readers are known, the Host assigns IDs in submission order.
Output views can share a counter when they land on the same Core, have
the same nonempty set of consuming Task and Block pairs, and their total
fits in 32 bits. Each managed transfer keeps its own counter across
its explicit rounds. Sharing a counter leaves the payload slots disjoint.

```cpp
// Host. Bind the pools once before submitting tasks.
rt_wse_bind_sram(2);
const uint32_t shape[]{1024};
TensorCreateInfo info(shape, 1, DataType::UINT8);
auto x = rt_wse_tensor(2, info, DepMode::DATA_DRIVEN);
CoreTaskArgs writer, reader;
writer.add_input(args.tensor(0).ref());
writer.add_output(x);
rt_submit_wse_task(0, writer, {.placement = {{6}}});
reader.add_input(x);
reader.add_output(args.tensor(1).ref());
rt_submit_wse_task(1, reader, {.placement = {{2}}});
```

```cpp
// Producer on Core 6. The source and destination are UINT8 in this example.
const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
const auto src = input.buffer.addr + input.start_offset;
auto first = wse::write_with_notify(args, output, src, 512);
auto second = wse::write_with_notify(args, output, src + 512, 512, 512);
wse::dma_wait_source(args, first);
wse::dma_wait_source(args, second);
```

Include `<wse/dma.h>`. Pass the original output argument by reference.
The fourth argument is the byte count and the optional fifth argument
is the byte offset from the start of the output view, defaulting to zero.
Each call returns a DMA ticket. Consume it once and keep the source
stable until then.
The usual DMA endpoint and per-PE ticket limits apply.

Different tasks can write disjoint contiguous views of the same Tensor.
For example, two writers can each produce 512 bytes of `x` using
`add_output(left)` and `add_output(right)`. A task with `add_input(x)`
can wait on one 1024-byte threshold. Adding a second reader with
`add_input(right)` splits the counters. The second reader can then start
as soon as the right 512 bytes arrive. The Host rejects overlapping outputs and
reads with uncovered bytes. It never substitutes writer completion for
a missing notification.

With `WseLaunchSpec::block_args`, each ordinary Block waits only for
deliveries intersecting its own inputs. Blocks on different Cores can
start independently. Blocks on one Core check their own inputs and run in
calendar order, even when they use different PEs. If Block 0
reads the right half above and Block 1 reads all of `x`, the right write
alone can release Block 0. Repeated uses of one delivery count once per
Block. A shared argument list or `set_require_sync_start(true)` gives
all Blocks the same set of input waits. An explicit task dependency or
an ordinary input still gates the entire task.

For a launch with explicit Groups, the Host orders the required writer rows
before the first Block of the launch. A Group round can span several Tasks.
When the graph has Tensor waits or storage releases, the Host matches the
nth placement of each local member and schedules external prerequisites
ahead of the participants.
A Task waiting for a member's completion is scheduled after all local
participants in that round so it cannot block a peer at the head of a
Core queue. A Tensor reader can still consume data published before the
barrier. These calendar constraints add no runtime completion waits and
do not require a synchronized start.

Each output view has one producing Block. Its final writes must cover
each byte of the view exactly once. Use the helper for every such write
and exclude intermediate operations. A total byte count
alone cannot detect a repeated range hiding a hole. For shared counters,
WSEsim checks the submitted bytes per output argument across all PEs.
It rejects excess bytes before issue and checks for missing bytes and
outstanding DMA tickets at Block exit. Use a separate logical Tensor
for another round. Each submission initializes its own counters.

With the default `DepMode::AUTO`, the same helper submits an ordinary DMA
and readers wait for writer completion. In either mode explicit controls
and other ordinary dependencies still apply. The Calendar orders the
writer before readers. A blocked Core cannot skip to a later row. An early
arrival permits reads of the delivered range. The writer may still be
using other operands. Group reuse still requires completion.

#### Landing slots and reusable storage

Each Core reserves disjoint landing slots for the lifetime of this graph.
The Host pins the entire root of each `DATA_DRIVEN` Tensor, each managed
cross-Core push destination and each `AUTO` Tensor written by a kernel on
another Core. Several disjoint output views may share their own root.
Neither another root nor a temporary can occupy its bytes. For example,
two 512 B landing slots on one Core start at offsets 0 and 1024. With
two 4 B counters the pool needs 1544 B. A 640 B pool fails preparation
even if a Task dependency orders the two writers.

The Host first packs ordinary storage using Task completion dependencies.
It can then reserve a per-Core output ring for local single-Block kernel
outputs that each feed exactly one managed cross-Core send and have no
other users. The Host assigns aligned slot offsets in submission order.
No allocation runs on the Device. The ring has enough slots to cover all
simultaneously live outputs and uses two slots for overlap when the budget
permits. Ring space cannot increase the original peak or exceed the pool.
If multiple Tasks bind the same Group declaration, each Core whose Task
layout fits keeps that layout. A wrap could otherwise make a barrier
member wait for a send that depends on its peer leaving the barrier.
When a ring is needed to fit the pool, its handoffs participate in Group
ordering even if the graph has no Tensor waits.

The source PE issues the transfer and can run the next computation in
a different slot. Before the next writer wraps to a busy slot it waits
for delivery and the Core reclaims that send's outstanding source tickets.
The receiver can consume its own landing slot independently. Kernels
that issue their own DMA still consume their tickets. In `wse_sram.json`,
`output_ring_slot` identifies an output position on its Core.

In a graph with Tensor input waits, a Core that still exceeds its pool
budget gets a second plan. The Host visits
allocations in order of first use and reuses the smallest available
whole slot that fits. The previous allocation's last Task must precede the
new allocation's first Task in submission order. Both plans preserve landing
slots. If neither fits, preparation fails before kernel execution.

Ready counts incoming bytes for one or more output views. Release protects a working
slot until every Block using its old allocation has finished its accesses.
For example, a Block can publish B before it finishes reading A. Waiting
for B permits reading B. Overwriting A also requires A's Release.

The Host removes requirements covered by existing dependencies. Task
completion covers every Block of the predecessor. Once the calendar is
fixed, each Core retires its rows in sequence. A Ready wait carries the
completed prefix before its exact producer Block, including through
multiple relays. It never proves that the producer itself has exited.
Ticks on different Cores do not establish execution order. An asynchronous
push can outlive its issuing row.

For a replacement writer with no outstanding users the executor adds no
wait. Remaining writers share the union of the outstanding requirements.

1. If only one managed push remains, use its existing destination arrival
   as credit. Its latch requires both Block exit and delivery. Kernel
   `write_with_notify` can publish earlier and cannot supply that credit.
2. If the remaining Blocks cover exactly one compute Task, use its
   completion word when present. For a distributed Task or a Task with
   a completion successor, the handoff can allocate that word even if
   row order covers all existing waits. A subset cannot use this path.
3. Otherwise allocate one 32-bit word in chip calendar sync SRAM. Each
   remaining Block contributes once across all its views. Shared arguments
   still represent distinct executing Blocks.

DMA retirement checks remain active even when all extra signals are
eliminated. A kernel must consume its DMA tickets before returning. A
compute-only Block can retire with an unrelated managed transfer pending on
its PE. Outside the output ring a managed transfer using an old slot
waits for its own DMA before retirement. Kernel DMA submission and
collective preflight still require
exclusive ownership of the PE's tickets.

The Host orders the contributing rows before the writers through a join
that occupies no Core row. Group and synchronized launches retain their
admission constraints. A cycle prevents launch. No extra Task completion
edge or operator-side release call is required. Release waits can reduce
overlap under memory pressure. A kernel must not hold a reused buffer while
waiting privately for the next writer of the same slot.

The [storage tests](../../../tests/st/wse/host_build_graph/write_notify/test_sram_lifetime.py)
cover shared views, gated readers, repeated reuse, DMA completion and a
fitting Task layout. For each remaining handoff, `calendar.json` reports
the old `storage_id`, `contributors`, `waiters` and the word in `releases`.
The `arrival` role identifies the transfer, destination counter and byte
target. Match `completion` and `release` word offsets against `calendar_sync`
operations in the swimlane. Fully covered handoffs have no entry.
In `wse_sram.json`, each intermediate reports `landing` and `reused_from`.
A landing slot always has an empty reuse list.

The descriptor stores consecutive output indices as ranges. Blocks of a
Task with identical ordered input lists share one list. In `calendar.json`,
`tensor_wait_bytes` reports the packed table size. Each row's `tensor_waits`
retains the original order, per-view `bytes` and physical counter `target`.
Only the first use of each counter per Core checks its arrival. The
`ready_checks` field counts these conditions, excluding retries, completion
and storage waits. The
[notification test](../../../tests/st/wse/host_build_graph/write_notify/test_tensor_notify.py)
covers independent writers of two halves, whole and partial reads, and
a producer with both ordinary and data-driven outputs.

### Initialize local SRAM before submission

A local L2 or L3 `wsesim` Worker running `host_build_graph` can prepare static inputs
in `simpler.wse.SramBinding`. Enter the context inside program preparation.
Exiting it validates the entire batch and performs synchronous Host copies.
The resulting binding is ready for one native `submit` per launch.

This L3 example uses an existing allocation on child 0, Core 3 and a registered
reader. Its native argument and the upload name the same four bytes.

```python
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.wse import SramBinding

with SramBinding(worker) as binding:
    address = allocation + 12
    field = binding.input(address.tensor((4,), DataType.UINT8), child=0, core=3, address=address, data=b"data")


def root(orch, _args, _config):
    args = TaskArgs()
    args.add_tensor(field.tensor, TensorArgType.INPUT)
    orch.submit_next_level(read_handle, args, worker=field.child)


run = binding.launch(root)
run.wait()
binding.close()
```

On an L2 Worker, use child 0 for the local Device. Pass the registered
Chip handle and arguments directly.
Use `binding.wait(run)` so the binding can confirm reclamation before reuse.

```python
with SramBinding(worker) as binding:
    address = allocation + 12
    field = binding.input(address.tensor((4,), DataType.UINT8), child=0, core=3, address=address, data=b"data")

args = TaskArgs()
args.add_tensor(field.tensor, TensorArgType.INPUT)
run = binding.launch(read_handle, args)
binding.wait(run)
binding.close()
```

The optional L2 `before_submit` callback runs after the Worker reserves
the callable, arguments and graph pools, outside the registration lock.
Preparation errors skip the callback. If the callback raises, the Worker
rolls back the reservation before any native submission. If the native
submission outcome is unknown, keep resources alive until Worker teardown.

Assign at most one role per operand during preparation. The role methods return
an `SramOperand` that preserves the original Tensor.

- `input` protects existing data from initialization unless you provide
  `data` to initialize it. Pass the original writable `address` for
  batch-local protection. Omitting it borrows the Tensor through native
  `bind_input`, which reserves root ranges for the Worker's lifetime.
- `output` declares a writable result. `workspace` declares writable scratch
  storage. Both require the original `FixedMemoryAddress` at the Tensor's
  exact first byte.
- Each method accepts a Tensor with `child`, `core` and the applicable
  `address`. To inspect placement before choosing a role, call
  `operand = binding.view(tensor, child=child, core=core, address=address)`
  with the original writable address. This checks the allocation, access,
  session and Core without assigning a role. Pass the operand to a role
  method on the same binding, for example `binding.input(operand, data=payload)`.
  The operand already carries its placement. Omit `child`, `core` and `address`
  when passing it to a role method.
  Its `device` is the physical Device. `base` includes the offset once.
  `offset` is relative to the Core application window. `nbytes` counts
  logical bytes and `span` includes stride gaps. Protection covers that
  entire span, so initialization in a gap between rows is rejected.
  Declare separate row views if those gaps must remain available.
- On L3, `indirect_input(operand)` pins an indirectly referenced operand
  before the root callback without adding a graph argument. On L2, the
  arguments must retain the operand's allocation or its root window.
  For a root view with an explicit `address`, the submitted views must
  cover its entire byte span, including stride gaps. A disjoint slice
  of the same window does not protect those bytes.
  It can precede a role declaration. Call `indirect_input` on a neutral view
  to pin a whole allocation while separate slices declare their own roles.
  This alone does not protect the data from initialization. The application
  still orders producers and consumers.

All three role methods accept `data`. The default `None` leaves the bytes
untouched. Integer `0` clears the slice. A `bytes` value supplies exactly
`nbytes` packed bytes. Initialization requires a writable contiguous slice.
Split strided targets into contiguous rows. Initialization runs once when
preparation ends. Replay does not reset outputs or scratch space. A task that
reads an initialized result before updating it must declare that use as
`TensorArgType.INOUT` in its task arguments.

Initialization cannot overlap another initialization, a protected input
or another operand's runtime write. Root writes must also avoid live
suballocations and their alignment padding. A batch with initialization
requests reuses one Host buffer sized for its largest write. A failed
transfer stops the batch and may leave earlier writes visible. Prepare the
entire batch again.

Register cleanup only for resources owned by this binding, for example
`binding.callback(memory.free_local, [scratch])`. The binding runs callbacks
in reverse order on preparation failure, confirmed submission failure,
close or replacement. Borrowed allocations remain the caller's responsibility.

All programs using this Worker must participate in the same exclusion scheme.
Use `with simpler.wse.exclusive(worker):` for other operations such as freeing
memory or closing the Worker. Complete any native work inside that context.
Direct concurrent access bypasses this protection. Build a batch on one
thread. Launch, wait and close can run on different threads.

Keep the binding alive until cleanup. Call `binding.close()` to discard
a prepared binding or release it after a Run. Starting another binding or
exclusive operation after confirmed cleanup retires the old binding.

- After a successful wait, call `binding.launch(...)` again only if the
  allocations, contents and layout are unchanged. A failed Run requires
  fresh preparation even if cleanup succeeded. A replay attempt reports
  the previous failure and closes the binding.
- On timeout, wait again on the same handle. `done` alone does not authorize reuse.
- On L3, if `launch` is interrupted after submission but before returning the
  handle, including during cancellation, the binding retains the outstanding
  Run and blocks handoff. Call
  `binding.close()` to finish waiting and release resources. This can block
  until the Run drains. Retry `close()` if the wait is interrupted again.
- If the completion callback receives `RunReclamationUnconfirmed`, the
  caller may see only the original error. If cleanup or the next WSE
  operation reports unconfirmed reclamation, keep resources alive and
  call `worker.close()` directly for teardown.

## Asynchronous DMA pulls and pushes

At Worker initialization wsesim starts one DMA thread per configured Core.
All four PEs submit to their Core's engine. Each PE owns two descriptor slots
in the Core's runtime reserve. The SRAM report lists each pool as
`dma_descriptors` and gives the offset and size of the completion slots
in `sync_memory`. Engines sleep while idle and are joined before the Worker
releases its memory.

A kernel includes `wse/dma.h`. Exactly one endpoint must be in the issuing
Core's application SRAM. The same `DmaTransfer{dst, src, ...}` describes both
directions. The runtime resolves both addresses against the admitted windows.

| Issuer | Source | Destination | Operation |
| ------ | ------ | ----------- | --------- |
| Producer | Local SRAM | Peer SRAM | Push |
| Consumer | Peer SRAM | Local SRAM | Pull |
| Consumer | Home GM | Local SRAM | Prefetch |

Push and pull can access active peer Cores on any Device in the issuing
Device's GM domain. One SRAM endpoint must belong to the issuing Core.
The optional counter must reside in the destination Core's application SRAM.
Kernel sync SRAM, runtime reserves and SRAM in other domains are excluded. Mapped foreign GM remains
accessible to direct `TLOAD` only. Trace records identify the issuer and both
endpoints, with offsets relative to their respective windows. Export Push
recordings with the matching simulator tools. A reader that assumes every
destination is local can reject the capture or mislabel the write. Keep the
raw recording to re-export it with a reader that uses the recorded destination.

Bind the actual source and destination Tensors and preserve their lifetimes.
The issuer keeps the source stable until `dma_wait_source(args, ticket)`
returns. This call consumes the ticket and frees its descriptor under the
engine lock. WSESim conservatively waits for the entire transfer, including
any counter update. A pull or prefetch destination is readable on return.
A push can
signal the consumer directly through a counter in the destination Core's
application SRAM. The receiver can consume the data before the issuer waits
for its event.

This example reads three 64-byte rows starting 256 bytes apart into three
adjacent local rows.

```cpp
wse::DmaTransfer copy{dst, src, 3, 64, 256, 64};
auto event = wse::dma_submit(args, copy);
// The issuing PE can compute on other data here.
wse::dma_wait_source(args, event);
```

Use one row for a contiguous transfer. All strides are in bytes between row
starts. Destination rows must be disjoint. The runtime checks both windows
before accepting a request. Each event identifies one transfer, and later
requests can finish first. Call
`dma_wait_source` exactly once per ticket, even after a successful `dma_test`.
Testing or waiting on a consumed ticket raises an error.
Trying to submit with both of the issuing PE's slots occupied reports an error.

### Write with notify and receiver subscriptions

Set `DmaTransfer::notify_address` to the absolute address of a naturally
aligned `uint32_t` in the same application SRAM window as `dst`. Zero disables
notification. The counter must be disjoint from all payload rows. A stride
gap can hold a counter if all four bytes fit. Push, pull and GM prefetch
use the same rule. The tag-free submission path needs only a `DmaTransfer`.

After each copy the engine atomically adds the number of bytes just written
to the counter with release ordering. Each request contributes exactly
`rows * row_bytes`, excluding stride gaps. A short final copy contributes only
its actual size. Four rows of 128 bytes with a 160-byte stride add 512 bytes.
The engine samples Complete after the final addition and then publishes the
issuer's event.

Requests can complete out of order. An intermediate count gives no guarantee
about which bytes are ready. The absolute threshold is the initial counter
value plus the sum of each request's payload bytes. For example, three Cores
sending 1024 bytes each to a zero-initialized counter use a threshold of 3072.
Compute the sum in a wide type. Both the threshold and the accumulated byte
count must fit in a `uint32_t`. Producers must write disjoint ranges.

In the code below, two producers each send `bytes` bytes to separate ranges. The
receiver initializes their shared counter to zero before either submission.

```cpp
// Each producer uses its own dst, src and destination counter mapping.
wse::DmaTransfer transfer{dst, src, 1, bytes, 0, 0, remote_counter_addr};
auto event = wse::dma_submit(args, transfer);
wse::dma_wait_source(args, event);
```

```cpp
// Destination Core
auto ready = wse::dma_subscribe(args, local_counter_addr, 2ULL * bytes);
// Independent work may run here.
wse::dma_wait_notify(args, ready);
// Both payloads are now visible.
```

`dma_subscribe(args, address, expect_cnt)` takes an absolute cumulative byte
count. Subscribing again to the same threshold leaves the counter unchanged.
The [collective library](collectives.md#resource-lifetime) maintains its own
expected counts across rounds. For two rounds of 192 bytes it passes 192
and then 384, even if some writes arrived before subscription.

The nonblocking subscription holds a local counter address and an absolute
threshold. `dma_test(args, ready)` uses an acquire load and returns true at
`counter >= threshold`. `dma_wait_notify` checks the same condition before sleeping,
so late subscribers also observe completion. Linux uses a process-shared
futex so a remote Device process can wake the receiver. Waiters recheck
cancellation periodically. Other hosts yield between checks. Collective waits and waits in tasks bound
to a Group fail after 15 seconds if the threshold remains unmet. The deadline
starts at the wait and leaves nonblocking subscriptions and tests unaffected.
Several PEs can wait on the same word. A subscription consumes no event slot
and needs no release. It neither resets the counter nor reserves the buffer.
Keep the counter and payloads alive through consumption. Prevent wraparound
and future rounds from satisfying earlier waits. Reset only after all producers
and consumers have finished, or use distinct counters for overlapping rounds.

The [DMA exchange scene](../../../tests/st/wse/host_build_graph/dma/test_dma_exchange.py)
exercises two PEs on Core 6 reading Core 2. Chip swimlane capture shows the
submitting PE and the executing DMA. Memory capture records the transferred
rows and the subsequent local Tile reads separately. These CPU timestamps
describe the observed run; chip bandwidth and latency require a timing model.

To capture a home-GM prefetch, run the [KV page scene](../../../tests/st/wse/host_build_graph/shared_gm/test_shared_gm.py)
with `--dma-prefetch` under the [access capture launcher](#trace-application-and-runtime-memory-in-wsesim) in `--mode all`.
Device 1, Core 2, PE 2 submits a 4 KiB DMA from GM 1 and issues a direct `TLOAD`
of the same page. After `dma_wait_source`, it loads the staged page from local SRAM.
The scene checks both outputs against the original KV values. In the report,
the DMA and direct `TLOAD` each account for one 4 KiB GM read.

## Cross-Device URMA reads and writes

With one Device per Die, the local L3 Worker establishes the global address
directory and attaches each Device's independent Batcher GM to the
communication backend at initialization (default 100 MiB per Device).
Ordinary business memory is not registered per Task. The canonical grouped
Device owns one resident URMA progress thread and its Batcher DMA worker;
run-local request state and bindings retire independently. An auxiliary
context can still attach ordinary GM/SRAM without becoming a Batcher owner.
Unencodable Device IDs disable this optional capability, not ordinary L2
memory or DMA. Both Write and Read
stage into the destination Batcher GM, then use the destination URMA
service's internal DMA to commit to the final application SRAM or GM.
Staging allocation, release and internal control are invisible to operators. The receive DMA is a separate simulated
worker with eight internal outstanding slots; it does not use the public
per-Core DMA worker or model shared hardware bandwidth. The operator owns the source and final destination
business buffers; the destination URMA service owns the temporary range.
Initialization maps/registers communication backing, not individual
application buffers. Logical address lookup does not replace ordinary
Tensor bindings or reference lifetime.

Use the ordinary GM fixed-address model, SRAM allocation ledger and
Tensor interfaces. `urma_alloc("global", offset=..., shape=..., dtype=...)`
selects and validates an ordinary home-GM view at an explicit byte offset
(including zero); the existing GM backing and root identity are unchanged.
It does not allocate, reserve, or cap a new region, and the caller plans GM
placements and lifetime. `urma_alloc("local", coreid=..., shape=..., dtype=...)`
delegates to the original `alloc_local([coreid], ...)`. `urma_free` delegates
SRAM to `free_local`; for a live home-GM view it performs a known-use check
and is a no-op, not a fence. The caller must drain all related uses before
reusing a GM range. Existing native Tensor, DMA, GM grant/import and SRAM
allocation behavior are unchanged.

Public URMA addressing is **peer rank + owning-Device L2 PA for both
endpoints and Notify**. L2 PA is the local WSE simulated byte address;
L3 VA is the flattened WSE global address. A fixed-memory address exposes
the original `base` (native mapping for ordinary Tensor/DMA use),
`l2_addr` (L2 PA), and separate `global_addr` (L3 VA). The internal protocol
encodes the physical Device ID in the high 16 bits and the L2 PA in the
low 48 bits. Two Devices may use the same L2 PA; the Device prefix
distinguishes their L3 VAs. A group rank selects the remote Device, not
its physical ID. The owning L2 resolves PA to its native mapping only
inside the simulator; the operator does not compute L3 VA or use native
pointers as URMA operands. Public DMA and ordinary Tensor compute retain
their original address semantics. `get_l2_addr` can query an L2 PA
region base without importing remote data or taking a run fence. Obtain
actual allocated/sliced addresses from their owner rather than assuming
equal offsets on all Devices.
`urma_alloc` checks the owning GM/SRAM region's logical address before
selecting a GM view or allocating SRAM. If the directory or region is
unavailable (e.g. legacy shared-GM topology or an unencodable standalone
Device ID), it raises ValueError without creating any native window mapping
or SRAM allocation. This directory lookup is independent of Batcher
capacity and requires neither mailbox access nor a run fence. A valid
logical directory with Batcher disabled still allows these business
memory operations; actual communication requires URMA capability.
Ordinary native memory interfaces remain available.

```python
# Suppose the group is submitted in Worker slots [0, 1] order.
source_memory = worker.device_memory(worker_id=0)
destination_memory = worker.device_memory(worker_id=1)
local = source_memory.urma_alloc("global", offset=0x2000, shape=(4096,), dtype=DataType.UINT8)
destination = destination_memory.urma_alloc("local", coreid=8, shape=(4096,), dtype=DataType.UINT8)
ready = destination_memory.urma_alloc("local", coreid=8, shape=(1,), dtype=DataType.UINT32)
peer_rank = 1  # group_index, not physical Device ID
src_l2, dst_l2, ready_l2 = local.l2_addr, destination.l2_addr, ready.l2_addr
# Initialize ready, bind ordinary tensors on both owning Devices and run the group.
# Pass peer_rank and both endpoints' actual L2 logical addresses as scalars.
# After the group and all references have drained:
source_memory.urma_free(local)  # checked no-op for GM
destination_memory.urma_free(destination)
destination_memory.urma_free(ready)
```

Use `submit_next_level_group` within one Worker. Rank is the order of actual
participants in that submission, including reordered or sparse subgroups.
Both endpoints must belong to the admitted group. Read source bindings
must be entry-readable (IN/INOUT). A PE issuing Write may also use a
locally produced OUT buffer as the source, provided normal producer
ordering guarantees it is ready. Independent home-GM operands and actual
Graph invocation boundaries contribute their ordinary roles in task order:
a later local consumer of an output-only range does not make it readable
on entry to the run. Replayed Graphs use the invocation's real GM address,
not the recording template's original address. The ordinary binding must permit
destination/Notify writes (OUT/INOUT), including actual occupied bytes of
strided views. A single ordinary view must cover each whole transfer
endpoint: adjacent independent bindings are not implicitly combined.
Private graph pools are not URMA targets. Keep application
notification words disjoint from all in-flight data ranges, aligned to four
bytes and explicitly initialized. Only PE workers in a MULTI_THREAD Block
can issue URMA. Each endpoint may independently be application SRAM or
home GM. SRAM's Core is inferred from its address, and the issuing
endpoint's SRAM must be on the issuing Core.

Write on the sending PE (Device 3 Core 2 to Device 7 Core 8):

```cpp
// src_l2 and dst_l2 are the actual owning Devices' L2 logical byte addresses.
auto event = wse::urma_write(args, src_l2, peer_rank, dst_l2, 4096,
                             remote_ready_l2, 1);
wse::urma_wait(args, event);
wse::urma_release(args, event);
```

The receiver uses `wse::urma_wait_notify(args, local_ready_l2, 1)` to
observe application Notify after final destination DMA, with its own
L2 logical Notify address.

Read on the destination PE uses the same source/destination data direction.
The source URMA service handles the request and sends the source data to
the requester's Batcher GM; no matching source PE submission is required.

```cpp
auto event = wse::urma_read(args, peer_rank, src_l2, dst_l2, 4096);
wse::urma_wait(args, event);
wse::urma_release(args, event);
```

For pitched rows, use `urma_submit(args, UrmaTransfer{...})` with field
order: src_addr, dst_addr, peer_rank, rows, row_bytes, src_stride_bytes,
dst_stride_bytes, notify_addr, notify_value, operation. For both Write and Read, source, destination and optional Notify are
L2 logical addresses on their respective owning Devices. Notify is always
on the destination Device. No native pointers or L3 encoded addresses
are required as URMA operands.

| Operation | Contract |
| --------- | -------- |
| `urma_submit` | Two outstanding tickets per PE. Write is issued by the source Core; Read by the destination Core. Supply peer rank, local and remote L2 business addresses, rows, row bytes and byte strides. |
| `urma_write` / `urma_read` | Contiguous payload convenience wrappers around the same asynchronous submission. |
| `urma_test` / `urma_wait` | Success includes final destination completion and optional application Notify, not just Batcher arrival. Wait defaults to 30 seconds. |
| `urma_release` | The issuing PE releases each completed ticket once before kernel return. Batcher space is reclaimed after final DMA or rollback, independently of PE ticket release. |
| `urma_wait_notify` | The destination PE acquires the exact nonzero epoch from a local aligned 32-bit SRAM word addressed by L2 PA. The application initializes the word and coordinates reuse. Default timeout is 30 seconds. |

The application publishes source readiness before a Read, protects source
until completion and destination until the consumer finishes. Source rows
may overlap (including zero stride); destination rows must be disjoint.
Omit both Notify fields for no Notify. Notification-only transfers use zero
rows and row bytes with a valid Notify. Events can complete out of order
across peers: wait for and release each Event. Read acts as a barrier for
later requests in the same initiating-Device-to-peer direction. Requests
are limited to 256 KiB of payload. Run failure stops admissions and drains
in-flight resources; a peer that retires before quiescing is still checked
for liveness. Successful retirement requires explicit quiescence of every
participant; a failed drain that cannot prove safe cessation prevents
reuse and fails the affected Device process. Cancellation prevents uncommitted requests from publishing
success; already committed requests are not rolled back. Batcher allocation
uses per-peer FIFO queues, round-robin selection and bounded bypass to
prevent starvation of the oldest large request.

The [KV page example](../../../tests/st/wse/host_build_graph/urma/kernels/kv_exchange.cpp)
reuses ordinary Device GM pools over repeated ready, three pulls, validation
and acknowledgement phases with no per-round registration.

### Optional URMA event log

Set `SIMPLER_WSE_URMA_TRACE` to a local JSON Lines file before starting
the Worker. Participating Devices append events with `monotonic_ns`.
Join ticket records by (run, engine, ticket) and transport records by
(run, op, src, dst, seq). Transfer records contain the global `src_addr`
and `dst_addr`, endpoint Device/Core IDs and row layout. Join Notify
and consume by (run, dst, dst_core, notify, epoch). Events include
submit, ipc_ready, grant, read_response, stage_ready, dma_submit,
dma_complete, rx_write, notify, commit, wait_done and release.
Timeout and cancel indicate failures. No payload content is logged.
These are simulator wall-clock timestamps, not hardware cycle counts.

## Lifetime

The Worker owns the fixed physical windows. The original `alloc_local` /
`free_local` reserve and revoke application SRAM subranges; GM uses
explicit fixed-window views, without a new allocator or physical release. Window identity and the existing run-borrowing rules protect
in-flight device work. Closing the Worker invalidates its addresses after
execution drains. Device contexts have independent windows and ownership
registries. The kernel and calendar sync areas are zero on Worker initialization and
persist across submissions. Kernels may reuse their offsets after consumers
finish, or after an explicit acknowledgment. Once the preceding execution
drains, the Host binds a calendar word to its current value plus the number
of required publications. Each consuming Core compares against that bound
target, including when the 32-bit count wraps.

## Runtime reservation

Each Core stores its own `core_control` record with one cursor and row count,
and its DMA descriptors. A Core with work also stores
its Block records in `block_queue`, the `local_task` record
for each distinct task it executes, and that task's `dependencies`. Each Block's
Tensor and scalar descriptors reside with the Core that executes it. When
`block_args` is empty, the invocation arguments are relocated once per Task
and Core and shared read-only by its Blocks. Explicit per-Block descriptors
remain independent. Task records reference predecessor completion signals.

The 72-byte Block row references its data-driven conditions in the Core's
`dependencies` section. Within one Task and Core, Blocks with the same
set of notifications, release waits and release contributions share a
read-only condition array even when their input order or output views differ. Only the lookup key is sorted. The
first Block determines the runtime check order, and each calendar row retains
its original input order. Each distinct set costs 16 bytes per condition in
64-bit WSEsim. These arrays count against the Runtime reserve.

Core executors publish one contribution per retired Block to the task's
completion word in the chip-shared runtime sync range when one is allocated.
Worker return counts and wakeups live in the simulator, outside SRAM.
Runtime `sync_start`, in-kernel Block barriers and explicit
Device Groups share a reusable per-member epoch protocol; callers do not allocate
a sync word per barrier round. The start cohort includes all selected PEs across
the task's placed Blocks and does not consume a public Group ID. Kernel authors can publish a value in the application sync
range with a release store, observe it with an acquire load, or use an atomic
read-modify-write for multiple producers. Use a payload's local or global
address separately from its synchronization address.

Every Core executing a kernel holds a `region_map` of the fixed SRAM windows
and the `allocations` admitted for this run's Tensor arguments. A kernel can
resolve an address in another Core's admitted window, including an address
passed as a scalar. Preparing these lookup tables does not copy Tensor data.

Set `CallConfig.output_prefix` to obtain `wse_sram.json`. In `sections`, each
entry gives its `name`, numeric `kind`, owning Core, address and byte length.
In `cores`, compare each `runtime_used` with its `reserve`. The valid runtime
address interval is `[runtime_base, runtime_base + reserve)`.
The `sync_memory` entry gives the chip-wide base and capacity, application
size, runtime offset and size, and each allocated calendar word's offset,
width, initial value, target and role. `global_memory` gives the Device's mapped GM
base and domain capacity. The simulator reserves
virtual memory at init and the OS backs pages as they are touched. The
committed-memory count describes modeled capacity, and `application_used`
includes the whole registered local application window. Tracking written bytes
requires observing individual transfers and stores.

As an example, place one SS on Core 6, its synchronized Group on Cores 2 and
6, and a final SS on Core 3. Each of the three participating Cores holds its
own task records. The startup barrier tracks the selected PEs on Cores 2 and 6.
Adding SS tasks on Core 6 grows Core 6's task state. Core 0 remains at its fixed
control-record size. The same rules apply when the caller assigns work to Core 0.

Admission checks each Core against its own reservation before GO. On overflow,
`wse_prepare_error.txt` identifies the Core and section, the requested bytes,
remaining bytes and configured reservation. Releasing the rejected run's state
allows a later valid submission on the same Worker.

All runs use the configured Core count. Tensor ownership remains fixed when
task placement changes.

## Trace Application and Runtime memory in wsesim

The Linux AArch64 collector follows one standalone Worker or the local Device
children of an L3 Worker. Each Core has one contiguous SRAM window. The application
owns the first `bytes` bytes and the Runtime owns the following `runtime_bytes`.
Both use offsets from the same Core base.

| Data | What the collector records | Where to inspect it |
| ---- | -------------------------- | ------------------- |
| Application | Host copies, DMA payloads, PTO transfers and C++ operands. Local and remote refer to the issuing Core. GM has its own category. | `accesses`, application replay and the issuing PE or DMA lane |
| Runtime | One Host deployment per published section, then Core executor and PE accesses to the reserve, including descriptors read inside a kernel. | `runtime_accesses`, Runtime section totals and the WSE Runtime tracks |
| Synchronization | Calendar words at chip levels 2 and above. The Sync switch adds application sync words and startup, Block and Group barriers. | Calendar records and sync tracks, excluded from both memory totals |

A Host deployment counts the payload once when preparation succeeds. Its timestamp
marks publication. PE operands have their own timestamps and can precede the first
kernel or follow the last one. Even an idle PE can read its Core control record.
Compare a Runtime section's offset and size with `wse_sram.json`. The application's
`remote_bytes` and annotation checks exclude all Runtime traffic.

At calendar entry each executor and PE snapshots the registered address windows.
The executor has a Core ID and a null `pe_id`, distinct from physical PE 0. For fixed-width
loads and stores up to 64 bytes, the collector can skip the callback when the
entire operand falls outside the span of those windows. Potential hits, including
accesses across a boundary, still undergo exact window checks. Atomic and
predicated accesses retain their instruction-specific decoding.

With the AArch64 DynamoRIO SDK installed, use the same run switches as other WSE cases.
The runner builds the client, compiles PE kernels with their ordinary PTO calls instrumented,
and exports both artifacts from a single execution. Select `--enable-memory-trace` alone for
a memory trace or include a swimlane level for calendar execution. For example:

```bash
python -m pytest tests/st/wse/host_build_graph/memory_access/test_memory_access.py \
    --platform wsesim --manual include --device 0 --enable-memory-trace --enable-chip-swimlane 2
```

| Output | How to use it |
| ------ | ------------- |
| `memory_access_records.jsonl` and `memory_accesses.json` | Raw records and decoded Tile, scalar and DMA accesses give the physical issuer, target window, byte ranges and traffic. The decoded data can be consumed independently. |
| `merged_swimlane.json` | Open in Perfetto. Inspect PE instructions on the issuing kernel lane and DMA requests on the Core's DMA lane. Swimlane and access records use the same capture ID and monotonic clock. |
| `wse_memory_report.html` | Open locally. Filter replay by access path, adjust playback speed, and inspect the full window or zoom in on touched offsets. Earlier writes stay visible in the placement view. Compare captured remote traffic with declared expectations. |

For a large run, pass `--decode summary` to the launcher, or run
`python -m simpler_setup.tools.wse.memory_capture --decode summary "$run_dir"`
on an existing recording. Both paths validate the same records and footer as
the default `--decode events`. The summary discards individual events after
validation and writes `memory_summary.json`. With `--tile-detail operands`, the
summary tracks the disjoint address ranges of each active Tile. Repeated accesses
to the same range add to the measured byte count without growing that range set.
In a mixed dispatch, the calendar counts scheduled DMA and kernels may issue
additional requests. A raw summary leaves `dispatches_verified` false for
these dispatches. With chip recording enabled, automatic export compares
each dispatch's DMA completions by issuing Core, PE, request ID, completion
time and byte count before publishing a verified summary.

The summary splits application traffic into `measured_bytes` by actor and
`logical_tile_bytes` by locality and direction when semantic transfers are present.
`remote_bytes` includes both sources. Runtime bytes, PE invocations and kernel
sync accesses have separate counters.
A disabled sync collector gives `null`, an enabled collector with zero accesses
gives `0`, and Tile-only capture gives `null` for measured PE bytes. L3 summaries
retain these fields per Device. Correlating individual events with the swimlane
requires decoding events.

Record all calendar tasks in one launch. To inspect a kernel or local copy,
use its task ID from the recorded calendar and export a view offline. The
example exports task 1.

```bash
python -m simpler_setup.tools.wse.memory_capture --task 1 "$run_dir"
view="${run_dir}-task-1"
```

The decoder verifies every raw record and writes whole-run totals to
`$run_dir/memory_summary.json`. The new sibling directory contains
`memory_accesses.json` with that task's PE traffic and kernel sync accesses,
all recorded Host transfers, whole-run Runtime context and `projected_tasks`
identifying the selection. The collector does not assign a task to a Runtime operand.
The PE timeline and capture ID are shared across views. Run the command with a
different ID for a separate view, or repeat `--task` in one command for a joint
view at `$run_dir-tasks`. Use `--output-dir` to choose a different fresh
destination. DMA completions carry no task ID, so recordings containing them
require a whole-run export. Use that export to check whole-run expected byte
counts and synchronization protocols.

For a single Device, generate its Perfetto trace and memory replay in the view
root. The HTML replay requires an all-access capture.

```bash
python -m simpler_setup.tools.swimlane_converter "$view/chip_swimlane_records.json"
python -m simpler_setup.tools.wse.memory_report "$view"
```

For a local L3 Worker, the view root reports SRAM and shared GM traffic. Each
`rankN/dN` directory contains one dispatch's execution records. Run the
converter on each file to generate `merged_swimlane.json` beside it. The
converter finds the view's decoded memory file two levels up and overlays the
events for that Device and dispatch. Host transfers have process-wide scope.
The detailed root report requires an all-access capture with PE traffic totals.

```bash
for records in "$view"/rank*/d*/chip_swimlane_records.json; do
    python -m simpler_setup.tools.swimlane_converter "$records"
done
python -m simpler_setup.tools.wse.memory_report "$view"
```

Use `--decode none` during launch to keep the raw streams and defer decoding.
A successful workload with complete stream envelopes writes `wse_capture_run.json`
with its capture ID and sync setting. Failed or interrupted launches keep a pending
marker and the decoder rejects their records. Earlier captures without a receipt can
still be decoded. Receipt checks establish run identity, while decoding validates
each record and reconciles the counters. A successful launch can be decoded again
if a later export fails.

The single-device report opens with the Host and the captured memory windows in a fixed grid.
Selecting a read or write draws an arrow in the direction the data moves. A local access
highlights its Core. The adjacent event details show the issuing PE, byte ranges and matched
kernel interval, with a link to the Perfetto trace from the same capture.
The detailed Runtime view groups PE observations by issuer, target Core, section
and direction within 50 ms intervals. Each marker gives the count, bytes and first
and last observations. Its address bounds can include gaps. Raw records retain each
operand. The compact view of a large capture aggregates across the run.
The Application overlap counter uses measured PTO call and DMA engine intervals in the selected
view. **Jump to peak** selects the first maximum and lists its participants.
Each call or request counts once on the half-open interval from begin to end,
including a transfer with several windows, two endpoints or disjoint rows.
Scalar accesses and Host copies have a single recording timestamp and contribute
no duration. A completed write appears in the placement view at the end of its
interval. The peak describes overlapping simulator operations; bus utilization
requires a timed interconnect model.

To inspect one PE within the exported task, run
`python -m simpler_setup.tools.wse.memory_report "$view" --core 6 --pe 3`.
Open `$view/wse_memory_report-core6-pe3.html` to replay that PE's accesses and
sync words alongside the recorded Host transfers. Placement reflects the writes
in this display. The underlying event file and Perfetto trace still cover the
exported task. For DMA, apply the Core/PE filter to the whole-run report to
inspect requests submitted by that PE.

For DMA, the collector observes a completed engine request. Its source read and destination write
share a request ID and completion timestamp. Row ranges exclude stride gaps, and transferred bytes
include every row. A home-GM source contributes to its GM domain's read traffic. A source in
another Core's SRAM contributes to remote reads. A push contributes a local read and a remote write.
The replay shows each DMA request from its measured engine start through completion and highlights the exact row ranges in both windows.
For an example with two issuers and a strided request, run
`tests.st.wse.host_build_graph.dma.test_dma_exchange` under the same launcher with `--sync`.
DMA records identify the destination Core and Device. The issuer's
`completion_sync_offset` identifies the event slot relative to its chip sync SRAM base. For a notified transfer,
`notify_op` is `add_bytes` and `dst_counter_offset` is relative to the destination
Core's application SRAM base. `notify_bytes` reports the total contribution of
the request across all copies. Kernel sync words have a separate address space.

The example submits an SS on Core 2 and a synchronized Group on Cores 2 and 6.
Core 6 / PE 3 reads X on Core 2 with a 32-byte TLOAD and a 4-byte scalar
read. Core 2 / PE 2 writes the other Core's output with a strided TSTORE and
a scalar write. Both remote totals are 36 B. Check the byte ranges,
the untouched eight-byte gap and the issuing PE tracks with the workload's
acceptance commands.

```bash
python -m tests.st.wse.host_build_graph.memory_access.test_memory_access --verify-capture "$run_dir"
python -m tests.st.wse.host_build_graph.memory_access.test_memory_access --verify-operations "$run_dir"
```

Capture both Devices in the same L3 run. Each Device writes its own KV
page at offset 4096. Device 1 reads both pages after importing Device 0's
page through an explicit GM grant. For this
low-level launcher, set `DYNAMORIO_ROOT` to the unpacked AArch64 SDK and build
the client from the repository root:

```bash
cmake -S src/wse/platform/sim/memory_trace -B build/wse-memory-client \
    -DDynamoRIO_DIR="$DYNAMORIO_ROOT/cmake"
cmake --build build/wse-memory-client
run_dir=build/shared-gm-kv
case_module=tests.st.wse.host_build_graph.shared_gm.test_shared_gm
python -m simpler_setup.tools.wse.memory_capture \
    --drrun "$DYNAMORIO_ROOT/bin64/drrun" \
    --client build/wse-memory-client/libwse_memory_trace.so "$run_dir" -- \
    "$VIRTUAL_ENV/bin/python" -m "$case_module" "$run_dir" --devices 0 1
python -m simpler_setup.tools.wse.memory_report "$run_dir"
python -m "$case_module" "$run_dir" --devices 0 1 --verify-report
```

Open `wse_memory_report.html` for each domain's capacity, declared objects
and reads and writes by Host, PE or DMA engine. DMA traffic retains its requesting PE.
The SRAM table identifies the physical target Device and Core separately from
the issuer. Traffic counts repeated accesses, while touched ranges
show their union. `wse_gm_layout.json` records these tables under
`sram_traffic` and `domains`. Declare each KV page with its `gm_domain_id`,
offset and length. For `--devices 0 1`, Device 1, Core 2, PE 2 issues a
4096-byte `TLOAD` from each of GM 0 and GM 1. Total capacity is 128 GiB.
The grant contributes no additional capacity.

Use `--mode remote` for inter-Core SRAM and peer-domain GM reads and writes. Use `--mode all` to
include local, global and Host traffic and see how storage was populated.
The collector groups LINX `TLOAD`, `TSTORE`, `MGATHER` and `MSCATTER` transfers.
Masked and atomic indexed operations retain their instruction names, such as
`MGATHER_MASK` and `MSCATTER_ADD`. Other executed window accesses appear under **C++**.
Offline tools can also read `TSTORE_FP` from older WSE captures.

The default `--tile-detail semantic` snapshots arguments at entry and emits
one `pto` record at completion. Its `monotonic_ns` and `end_ns` use the chip
swimlane clock. Each call carries a `layout`, active `indexed` offsets or
observed `groups`. An empty `groups` list keeps calls with no visible data.
Pure Tile arithmetic contributes no SRAM or GM accesses.

| Instruction | Recorded during execution | Reconstructed offline |
| ----------- | ------------------------- | --------------------- |
| `TLOAD`, `TSTORE` | A single `layout` with base, valid rows and columns, element width in bits, byte strides and order. Non-producers contribute no data. | Packed lines, strides, overlapping rows, touched ranges and traffic. |
| `MGATHER`, `MSCATTER` and variants | The `indexed` entry for each window holds its base, element size and effective byte offsets after masking. Duplicates stay in the list. | Union of active ranges, traffic with repeats and read/write directions for atomics. |

For example, a row-major FP4 `TLOAD` with 32 rows, 128 columns and 68 B row
stride reads 32 × 64 B. The four padding bytes after each row stay untouched.
The raw record needs one descriptor even when the CPU implementation reads
each packed byte twice.

During capture, the client skips address calculations inside LINX vector
and matrix helpers when their operands and fragment parents lie outside all
WSE windows. The same fast path applies to transfers once the collector has
validated their layout or active offsets. A per-PE guard remains in the
instrumented code. A descriptor in Runtime Reserve, a transfer touching sync
SRAM or an unrecognized operand keeps CPU observation active. Peer moves
also keep address checks because the issuing PE cannot bound the peer's
destination. Scalar accesses before and after a helper remain visible.

The decoded data has a separate group per window and direction, joined by `pto_call`.

| Field | Meaning |
| ----- | ------- |
| `ranges` and `bytes` | Union of touched addresses in this window and direction. Gaps stay visible. |
| `footprint_source: semantic` | `logical_bytes` counts each active transfer. Three reads of the same 4 B word count as 12 B over a 4 B footprint. Indexed atomics count one read and one write per active lane. `measured_bytes` and `operand_count` are null. |
| `footprint_source: observed` | The client follows CPU memory instructions. `measured_bytes` includes repeated accesses. |

Weight-layout loads, shared write-view assembly, custom GM views and transfers
that require control-region or boundary checks use CPU observation for the
entire call.
Ordinary C++ memory accesses, Runtime accesses and sync words retain their
existing collection paths. Use `--tile-detail operands` to observe all Tile
operations and retain individual CPU operands with PC and timestamp.
Nested CPU operands and sync words stream before the completed call.
The first such record carries `pto_start_ns` so the decoder can associate
the observations with the correct interval on this PE. Offline decoding
also accepts paired `pto_begin` and `pto_end` records.
`tile_only` omits ordinary PE accesses, Runtime traffic and measured totals.
Timestamps describe the instrumented CPU run. Logical bytes describe requests
at the PTO interface and do not predict physical bus traffic.

For a workload that exercises dense, indexed and atomic transfers, replace the example
module in the capture command with
`tests.st.wse.host_build_graph.memory_access.test_mixed_access`.
Run its `--verify-capture` option against the output directory to check
local, remote and global attribution, repeated indices and ordinary traffic.

The caller can supply `memory_annotations.json` beside the capture. Each
region specifies `name`, `kind` (weight, activation, kv_cache or runtime_sync),
`memory` (local or global), byte `offset` and `bytes`; local regions include
`core_id`. Use `host_origin` for objects initially on the Host.
Optional `expected_remote_read_bytes` and `expected_remote_write_bytes` specify
application expectations. Without annotations, access classification and
measurement use the recorded windows directly.

The native collector handles scalar and NEON operands, atomic operations and
supported predicated SVE loads and stores. Unknown operand semantics, faults in
PE execution and incomplete raw records invalidate the capture. Instruction
fetches, Tile storage, PE temporaries and Host RAM outside the registered
windows are outside its coverage. The observed order alone does not establish data readiness.
