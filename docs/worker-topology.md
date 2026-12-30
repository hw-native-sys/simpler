# Worker topology

[Chinese](zh-cn/worker-topology.md)

`WorkerSpec` is an immutable declaration. Call `spec.resolve()` to check the tree and get a read-only `WorkerTopology` for each node. Resolution starts no processes, opens no MPI session and allocates no devices. Pass the declaration to [Worker](user/reference/python-api.md#worker) to start the tree.

## Declare a node

| Argument | Meaning |
| -------- | ------- |
| `level` | Required for Workers. L2 owns one chip. L3 through L6 schedule children one level below. Omit for a SubWorker, which takes its parent's level minus one. |
| `kind` | `"worker"` by default. `"sub"` declares a CPU leaf for Python tasks. Only a Worker can be the root. |
| `name` | Optional nonempty name chosen by the application to select a child. Unique among all direct siblings of either kind. |
| `worker_id` | Optional non-negative int32 logical ID, unique within a parent and kind. Omit at the root. |
| `host` | Unicast IPv4 address in dotted decimal notation without leading zeros. A child inherits its direct parent's address only when `host` is omitted. |
| `device_id` | Non-negative int32 device number, required only on L2 Workers. Each host and device pair has one owner. |
| `children` | Ordered sequence of declarations. Schedulers can mix both kinds or have only SubWorkers. L2 Workers and SubWorkers are leaves. |

Only `level` can be positional. All nodes in a plan share a read-only snapshot of the root settings. Changes to the caller's lists and mappings leave that snapshot unchanged. A reused subtree takes the configuration of its new root.

```python
from simpler import WorkerSpec

chip = WorkerSpec(2, device_id=0)
assert chip.resolve().global_device_rank == 0
```

## Resolve L3 IDs and placement

Workers and SubWorkers have separate ID spaces. Within each, explicit IDs are reserved first. Remaining siblings take the lowest free IDs in declaration order. Here both remote children reserve 0.

```python
A, B = "192.0.2.10", "192.0.2.20"

def make_l3(name, home, peer, device, worker_id=None):
    return WorkerSpec(3, name=name, host=home, worker_id=worker_id, children=[
        WorkerSpec(2, name="chip", device_id=device),
        WorkerSpec(kind="sub", name="cpu"),
        WorkerSpec(2, name="peer_chip", host=peer, device_id=device + 1, worker_id=0),
        WorkerSpec(kind="sub", name="peer_cpu", host=peer, worker_id=0),
    ])

standalone = make_l3("l3_a", A, B, 0).resolve()
assert [node.worker_id for node in standalone.children] == [1, 1, 0, 0]
assert standalone["cpu"].level == standalone["chip"].level == 2
```

`spec.resolve()` preserves every explicit address. With an explicit root address, it skips local interface checks so you can resolve a tree offline.

If you omit the root address, a local tree uses its single declared address. It defaults to `127.0.0.1` only when the entire tree omits `host`. For a cross-host tree, the OS routing table supplies the source address for the remote hosts without sending packets. Specify the root address if a route is missing or routes disagree.

Use one IPv4 address per physical host throughout a Worker tree. Omit `host` on a child that runs on its parent's machine. For a child on another machine, specify that machine's address. Each `(host, device_id)` pair must be unique, so different machines can use the same device number.

`Worker(spec)` checks the tree against the IPv4 addresses assigned to the application host before checking device ownership or choosing a transport. Any one of the host's addresses can serve as the root, including a secondary address. Using two addresses for that host is an error even if the device numbers differ.

During startup, each Direct MPI rank checks that its declared IPv4 address is assigned to its machine and that the entire tree uses only one address for that machine. A misplaced rank reports its rank number and the declared address. If two subtrees use different addresses for the same remote host, the rank reports both addresses. Either error stops startup before the MPI join. Each process can check only the network interfaces visible to it.

## Host CPUs for local A5 chip processes

On Linux, an L3 Worker starting multiple local A5 `host_build_graph` chip
children by fork plans CPU affinity once before starting them. It uses the
launching thread's allowed CPUs, groups hardware threads of the same physical
core, and keeps each rank within one NUMA node. The initial plan maximizes the
minimum number of physical cores per rank. It reserves local slots for
all ranks first, then places displaced ranks on the nearest available
nodes. Ranks without hints share the remaining capacity in local
L2 slot order. A node's ranks share its cores as evenly as possible.

The planner then reads the unified L3 sharing lists for the assigned CPUs.
Each local L3 Worker plans for the chip processes it forks. For example,
an EP64 job can start one independent local L3 Worker on each of eight
hosts. If each Worker forks eight chip processes, each plans for eight ranks.
Two L3 Workers on one host that each fork four chip processes plan separately
for four ranks each. Their CPU masks can overlap.

A single Worker tree spanning multiple hosts uses Direct MPI. Its L2
executors start as MPI ranks and bypass this fork-time planner.

When each initial mask contains a complete L3 group, the planner picks the
largest group size available to every rank, with at least three physical
cores. Ties go to the group with the lowest CPU number. A 48-core rank on
a node with six 8-core caches therefore uses one 8-core group.

If the initial masks cut through cache groups, a complete, uniform L3
topology allows the planner to redistribute cores within each NUMA node.
Ranks use distinct caches first, then disjoint sets of physical cores in
each cache. When fewer than three cores would fit, the planner assigns
cache-local triples first and combines the remaining cores on the same
node. For example, 64 local ranks on four 48-core nodes with 8-core caches
get three physical cores each. Of those ranks, 48 fit in a single cache.
Missing or inconsistent cache information keeps the original NUMA plan.

Only the device file lookup translates logical indices through
`ASCEND_RT_VISIBLE_DEVICES`. Each child still initializes the original
logical device. An invalid mapping, an out-of-range index or a container
mapping via `ASCEND_VISIBLE_DEVICES` leaves the rank without a locality hint.

Each child narrows its own mask before runtime initialization. The parent,
SubWorkers and the caller's memory policy stay unchanged. These masks do
not reserve CPUs against other processes. If topology is incomplete or
there are fewer than three physical cores per rank on this basis, the
children keep their inherited masks. A denied affinity change also leaves
that child on its inherited mask.

Set `bind_numa_memory=True` on the root Worker for a `WorkerSpec` tree.
This extends CPU placement to a single chip and requests that each chip
child allocate new host memory on its CPU node. This can reduce latency
spikes from automatic NUMA balancing. The option defaults to `False`.
It applies only to forked local A5 HBG chip workers on Linux.

The child checks its CPU mask before requesting `MPOL_BIND` through
`libnuma.so.1`. An explicit inherited memory policy takes precedence.
A missing library or denied request leaves the memory policy unchanged.
Binding limits available host memory to one node for affected allocations.
It does not move existing pages or reserve memory.

## Inspect an L4 tree

This L4 has two sibling L3 schedulers. The application names them `l3_a` and `l3_b`. It can register the same orchestration on both or choose a different one for each.

`children`, `workers` and `subworkers` are tuples in declaration order. An index selects a position. Use `tree["name"]` for a direct child. `global_device_rank` counts only L2 Workers, starting at zero in depth-first order by ascending logical ID at each parent. All other nodes report `None`.

```python
pod = WorkerSpec(4, name="pod", host=A, children=[
    make_l3("l3_a", A, B, 0, worker_id=25),
    make_l3("l3_b", B, A, 2, worker_id=7),
    WorkerSpec(kind="sub", name="notify"),
    WorkerSpec(kind="sub", name="peer_notify", host=B),
])
tree = pod.resolve()
print(tree)
assert [node.worker_id for node in tree.workers] == [25, 7]
assert tree["notify"].level == tree["l3_b"].level == 3
assert tree["l3_b"]["chip"].host == B
assert tree["l3_b"]["peer_chip"].host == A
assert tree["l3_b"]["peer_chip"].global_device_rank == 0
assert tree["l3_a"]["chip"].global_device_rank == 3
```

`l3_b` runs on host B, with a local chip on B and a peer chip on A. Global device numbering visits `l3_b` (ID 7) before `l3_a` (ID 25). Under each L3, the peer chip (ID 0) precedes the local chip (ID 1).

## Reuse the declaration at L5 and L6

Every resolution creates distinct nodes. The declaration keeps the original values.

```python
cluster = WorkerSpec(5, name="cluster", host=A, children=[pod])
site = WorkerSpec(6, host=A, children=[cluster])
nested = site.resolve()["cluster"]["pod"]
assert nested.worker_id == 0 and tree.worker_id is None
assert nested["l3_b"] is not tree["l3_b"]
```

## Start and close a tree

`Worker(spec)` resolves the declaration once. The application owns the root, so an explicit root address must be local. `worker.spec` retains the original declaration and `worker.topology` shows the resolved placement before startup. A declared tree is fixed. To change it, create another Worker with a new declaration.

```python
from simpler import Worker, WorkerSpec

l3_spec = WorkerSpec(3, name="l3", children=[
    WorkerSpec(2, name="chip", device_id=0),
    WorkerSpec(kind="sub", name="cpu"),
])
pod = WorkerSpec(4, children=[l3_spec])

with Worker(pod, platform="a2a3sim", transport="mailbox") as worker:
    assert worker.spec is pod
    assert worker.topology["l3"]["chip"].global_device_rank == 0
    worker.init()
```

Entering the block leaves startup explicit. `init()` waits for the whole tree and applies one startup deadline across all levels. A synchronous native initialization call can run past the deadline. The Worker checks the deadline again before publishing readiness, so a late return triggers rollback. If startup fails, the root rolls back acquired resources and rejects work. Check any cleanup errors before reusing the resources. Exiting the block calls `close()`, which stops admission, drains accepted work and shuts down the tree.

| Deployment | Transport |
| ---------- | --------- |
| Standalone L2 | Runs in process. Only `transport="auto"` applies. |
| Single host, L3 to L6 | `"mailbox"` uses local child processes. `"mpi"` uses [Direct MPI](direct-mpi.md) on supported platforms. |
| Single host, `"auto"` | On Linux, an A2/A3 L3 with devices defaults to MPI for either supported runtime. A CPU-only L3 uses that default when the A2/A3 platform is explicit. Other local trees use Mailbox. |
| Multiple hosts, nonempty `startup_artifacts` or `mpi_python_executable` | Requires Direct MPI for the entire tree. `"auto"` selects it. |

Set options once on the root. The defaults are `platform="a2a3"`, `runtime="tensormap_and_ringbuffer"`, `transport="auto"`, `startup_timeout_s=120` and `session_timeout_s=30`. The session timeout applies to MPI. The platform supplies the default `comm_profile`, which Direct MPI requires. Schedulers inherit `heap_ring_size` and `py_control_timeout_s` from the root. Chip startup inherits `collect_across_runs`, `disable_pgo` for A5 host-built graphs, and the `runtime_env` passed to `init()`. Each owned onboard A2/A3 or A5 chip prepares its [SDMA workspace](comm-domain.md#sdma-workspace-and-peer-access).

For Direct MPI, `health_timeout_s` limits how long a peer may go without a heartbeat. It defaults to `session_timeout_s`. The default `heartbeat_interval_s` is the smaller of one second and half the health timeout. Both values must be positive and finite, and the interval must be shorter than the health timeout. For example, `Worker(pod, transport="mpi", session_timeout_s=120, health_timeout_s=10, heartbeat_interval_s=0.25)` allows a 120-second session operation while detecting a lost heartbeat after 10 seconds.

The application registers programs on the root or a reference returned by
`worker.child(name)`. The startup deadline covers L2 uploads and all programs
registered before `init()`. Direct MPI bounds each rank's local deadline during
the startup handshake. The bound can expire early by the time it takes the rank's
ready message to reach the supervisor. Each scheduler also forwards the remaining
time to its children. Transport, queueing and the wait between prepare and commit
consume the startup budget. Once it expires, each scheduler stops issuing
registration and commit requests. In-flight synchronous requests can finish
later, but the root cannot enter READY after the deadline. Rollback remains
available and uses its own timeout, as do dynamic registrations after `init()`.

`py_control_timeout_s` limits the wait for a Mailbox or MPI SubWorker callable control
reply to a positive, finite number of seconds (default 30). During startup,
Mailbox registrations use the shorter of this limit and the remaining startup
time. Once a scheduler sends a registration to an MPI SubWorker, it waits up
to `py_control_timeout_s` for the reply. A reply timeout would close the shared
MPI channel needed for rollback.

[SubWorker Fabric windows](comm-domain.md#subworker-fabric-windows-on-a5)
use Direct MPI lease controls. Waiting for the command lane uses
`session_timeout_s`. Each attempt to observe a lease reply waits up to
one sixth of that interval (5 seconds by default). An overdue reply during
creation causes rollback. Cleanup waits for the original reply before
sending another command on the same route.

For Direct MPI, `startup_artifacts` takes a sequence of `StartupArtifactSpec` objects from `simpler.startup_artifacts`. Only non-root schedulers install these [source archives](direct-mpi.md). The tree must contain at least one such scheduler.

With Direct MPI, `worker.init()` starts an internal supervisor that launches all non-root ranks. The application keeps the root Worker and joins the merged communicator as rank 0. The supervisor coordinates startup and cleanup. The root resolves IDs, hosts, global device ranks, settings and routes once. Each rank receives its assigned subtree and prepares local resources within that session. Every non-root scheduler, chip and SubWorker occupies one rank.

### Register a program for a subtree

The application can target all schedulers at a level or select individual
nodes. `level` and `children` are mutually exclusive. Each registration owns a
separate handle. Release it through the same scope after all uses retire.

Inside the L4 `with` block above, register these programs before `worker.init()`.

```python
l3 = worker.child("l3")
chip = worker.register(program)
entry_l3 = l3.register(l3_orch, kind="orch")
cpu = worker.register(postprocess, kind="sub", level=2)
```

In the L4 orchestration, add `chip` and `cpu` to a `TaskArgs` with
`add_handle()` and submit `entry_l3` to the selected L3. Its importable
`l3_orch` reads the handles with `args.handle(0)` and `args.handle(1)`
and dispatches tasks to its own L2 and SubWorker. The L3 can create a
domain with `orch.allocate_domain(..., retain_after_run=True)`, reuse it
across runs with `orch.get_domain(name)` and release it with
`orch.release_domain(domain)`. The root orders conflicting accesses to
shared buffers.

## Queue two requests on one L3

Use two L4 `submit()` calls with one directed call to the same L3 in each
graph. With two available slots, the child can build its second graph while
the first is executing. Each request has its own handle, arguments, error
and output. Graph callbacks still run one at a time. Mailbox and Direct MPI
both honor child capacity, pending cleanup and explicit success dependencies.

An L3 that builds a graph while a previous Run drains uses one lazy
builder thread. A callback can wait on its own `TaskCompletion` without
delaying the previous result. Keep shared state on the Worker or in the
arguments. Consecutive callbacks can run on different threads.

Child admission alone says nothing about device launch. The L3 applies
[per-chip ordering and domain lifetime rules](comm-domain.md) to its L2s.
Use separate output slots and order conflicting reads and writes across
ranks. Pass `success_predecessor=first` when the next request needs the
first to succeed.

## Select a child and reuse its resources

A logical ID belongs to one parent and one kind of child. Use the direct child from `worker.topology` or its ID to select memory and submit tasks. Inside the callback, `orch.topology` describes that scheduler's own subtree. A node from a separate resolution, a sibling tree or a different parent is invalid even if its number matches. Group submissions pair targets and arguments in the supplied order.

### Independent L4 requests

The L4 submits `first` to `l3_a`, then an independent request `second` to `l3_b`. With either Local Mailbox or Direct MPI, `second` can finish and release its execution capacity while `first` is still running. In that case, `root.wait_any([first, second])` returns `second`. Call `second.result()` before reading its output.

The root still builds one graph at a time. For independent dispatch, the candidate and all earlier outstanding runs must have closed their graphs, each with one ordinary L3 call. The candidate must target a different child from every earlier run and have capacity to execute. Groups, direct control, implicit or explicit communication domain use, diagnostics and unresolved success dependencies exclude this optimization. Calls to the same child stay ordered.

Use independent buffers or [order conflicting accesses across runs](execution-model.md#who-establishes-ordering). If the second request needs the first to succeed on the device, pass `success_predecessor=first`. If its Host callback reads the first result, wait for `first.result()` to succeed before submitting the second request.

### Select a device by its Buffer owner

`Buffer.owner_worker_id` identifies the allocating chip under this L3. Here ID 25 selects device 3, the first child declared. ID 7 selects device 1. Neither 0 nor 1 names a child.

```python
local_stage = WorkerSpec(3, children=[
    WorkerSpec(2, name="first", worker_id=25, device_id=3),
    WorkerSpec(2, name="second", worker_id=7, device_id=1),
])
with Worker(local_stage, platform="a2a3sim", transport="mailbox") as l3:
    l3.init()
    buf = l3.device_memory(worker_id=l3.topology["first"]).malloc(64)
    try:
        assert buf.owner_worker_id == 25
    finally:
        l3.device_memory(worker_id=buf.owner_worker_id).free(buf)
```

For [Direct MPI imports](direct-mpi/buffers.md#share-a-window-between-two-l3-ranks-on-one-host), the consumer and owner may differ. The import's `worker_id` selects the child that can use the mapping. Its `owner_worker_id` still names the original allocator. A logical ID alone grants no access to another Worker's allocation.

### Choose the rank order of a communication domain

Pass logical IDs to [`orch.allocate_domain()`](comm-domain.md). An L3 uses `members=[25, 7]` for the two devices above. Rank 0 selects device 3 and rank 1 selects device 1. An L4 uses pairs of L3 and L2 IDs. In the earlier two-host example, `members=[(25, 1), (7, 1)]` selects global device ranks 3 and 1 in that order. Domain rank follows the supplied list across runs, regardless of the MPI launch order.
