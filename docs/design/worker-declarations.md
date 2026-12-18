# Declaring a Worker tree

[Chinese version](../zh-cn/design/worker-declarations.md)

A [scheduler](../hierarchical-level-runtime.md) manages its direct children.
A child can be a Worker one level below its parent, or a Python SubWorker
at that parent. Both go into the same `children` sequence. A remote child
has the same declaration as a local one, with its own `host`.

| Object | What it does |
| ------ | ------------ |
| `WorkerSpec` | Describes only the topology of one node and its subtree. The immutable declaration can be reused without starting a process or reserving a device. |
| `Worker` | Takes the root spec and shared runtime options, resolves the tree and owns startup and shutdown. `worker.spec` returns the original declaration. |
| `WorkerTopology` | Shows resolved hosts, IDs and children. Inspect the whole tree through `worker.topology` before startup and the current scheduler's subtree through `orch.topology` during a run. |

## Declare a node

```text
WorkerSpec(level=None, *, kind="worker", name=None, worker_id=None,
           host=None, device_id=None, children=None)
```

| Parameter | Meaning |
| --------- | ------- |
| `level` | Required for a Worker. L2 owns one chip and L3 through L6 schedule children. L0 and L1 have no user-declared Worker. Omit the level for a SubWorker. |
| `kind` | `"worker"` creates a NEXT_LEVEL target under a parent. `"sub"` creates a SUB target for Python tasks. |
| `name` | Optional nonempty string for lookup. Named siblings must have distinct names, even across kinds. |
| `worker_id` | Optional logical ID in the parent's pool for this kind. Constructing a `Worker` with an ID on the root raises an error. IDs and device numbers are non-negative signed 32-bit integers. |
| `host` | IPv4 address of the process. An omitted or loopback child address inherits the immediate parent's host. The root runs in the application process. Before allocating resources, `init()` checks that an explicit root address is local. |
| `device_id` | Physical device number on that host. Required only on L2. Each `(host, device_id)` pair must be unique in a declared tree. |
| `children` | Sequence of `WorkerSpec` objects copied to a tuple in declaration order. A compute child must be exactly one level below its parent. L2 and SubWorkers are leaves. |

### L2 binds a chip

Device 4 can run alone or appear under an L3. The name identifies this
child when an orchestration function looks it up.

```python
from simpler import Worker, WorkerSpec

chip = WorkerSpec(2, name="chip", device_id=4)
```

### A SubWorker runs Python tasks

A SubWorker belongs to the scheduler that declares it. It takes no device,
level or children. A scheduler can contain just SubWorkers.
A SubWorker cannot be the root of a tree.

```python
notify = WorkerSpec(kind="sub", name="notify")
cpu_pool = WorkerSpec(3, children=[notify])
```

### Automatic and explicit IDs

Each parent reserves explicit IDs first. It then assigns the lowest free
ID to each remaining child in declaration order, separately for each kind.
Here the second chip reserves 0. The first chip gets 1 and the SubWorker gets 0.

```python
local = WorkerSpec(3, children=[
    chip,
    notify,
    WorkerSpec(2, name="second", worker_id=0, device_id=5),
])
worker = Worker(local, platform="a2a3sim", transport="mailbox")
try:
    tree = worker.topology
    assert [child.worker_id for child in tree.children] == [1, 0, 0]
    assert tree["chip"].device_id == 4
    assert tree.workers == (tree["chip"], tree["second"])
    assert tree.subworkers == (tree["notify"],)
finally:
    worker.close()
```

On a topology node, `children`, `workers` and `subworkers` preserve declaration order.
`tree["chip"]` looks up a named direct child. For an unnamed node, use
the appropriate tuple to find it. A tuple index indicates position and
can differ from `worker_id`.

## Compose local and remote children

You can inspect the topology before connecting to either host. The examples use two hosts. Replace A and B with reachable IPv4 addresses
before launching. At the root, an omitted `host` selects the local route
to the peers, or loopback for a local tree. Supply the root address when
routes to different peers use different local addresses.

### L3 schedules local and remote chips and SubWorkers

`node_a` is a complete standalone L3. Device 4 and the Python task named
`notify` inherit host A. Device 5 and the second Python process run on B.

```python
A, B = "192.0.2.10", "192.0.2.20"

def node(name, home, peer):
    return WorkerSpec(3, name=name, host=home, children=[
        chip,
        notify,
        WorkerSpec(2, name="peer_chip", worker_id=7, host=peer, device_id=5),
        WorkerSpec(kind="sub", name="peer_notify", worker_id=7, host=peer),
    ])

node_a = node("node_a", A, B)
```

### L4 schedules local and remote L3 subtrees and its own SubWorkers

Reuse `node_a` directly. For `node_b`, local means B, so its inherited
`chip` runs on B and its `peer_chip` runs on A. Both L3s own a
`notify` process. L4 owns another one.

```python
node_b = node("node_b", B, A)
pod = WorkerSpec(4, host=A, children=[
    node_a,
    node_b,
    notify,
    WorkerSpec(kind="sub", name="peer_notify", host=B),
])
```

With `pod` as the root, `print(worker.topology)` shows how the same ID can occur under several parents.

```text
L4 @ 192.0.2.10
|-- node_a L3 id=0 @ 192.0.2.10
|   |-- chip L2 id=0 @ 192.0.2.10 device=4
|   |-- notify SUB id=0 @ 192.0.2.10
|   |-- peer_chip L2 id=7 @ 192.0.2.20 device=5
|   `-- peer_notify SUB id=7 @ 192.0.2.20
|-- node_b L3 id=1 @ 192.0.2.20
|   |-- chip L2 id=0 @ 192.0.2.20 device=4
|   |-- notify SUB id=0 @ 192.0.2.20
|   |-- peer_chip L2 id=7 @ 192.0.2.10 device=5
|   `-- peer_notify SUB id=7 @ 192.0.2.10
|-- notify SUB id=0 @ 192.0.2.10
`-- peer_notify SUB id=1 @ 192.0.2.20
```

### L5 and L6 add one parent at a time

The same `children` rule applies at both levels.

```python
supernode = WorkerSpec(5, host=A, children=[pod, notify])
cluster = WorkerSpec(6, host=A, children=[supernode, notify])
```

## Configure and launch the tree from the root

Each child inherits its parent's runtime settings. When you pass `node_a`
to `Worker` on its own, it uses the settings you supply for that launch.
Under `pod`, both `node_a` and `node_b` inherit the settings from L4.

```text
Worker(spec, *, platform="a2a3", runtime="tensormap_and_ringbuffer",
       transport="auto", startup_timeout_s=120, session_timeout_s=30,
       disable_pgo=False, enable_sdma=None, collect_across_runs=None,
       comm_profile=None, startup_hook=None, startup_artifacts=(), **config)
```

| Parameter | Meaning |
| --------- | ------- |
| `spec` | Root declaration. `init()` starts its descendants and `close()` releases the tree. |
| `platform` | Target for the tree. Use `a2a3` or `a5` for Ascend devices, `a2a3sim` or `a5sim` for simulation. |
| `runtime` | Chip execution runtime. Direct MPI supports `tensormap_and_ringbuffer` on A2/A3 and A5, and `host_build_graph` on A2/A3, including simulation. |
| `transport` | `"mailbox"` runs local children. `"mpi"` selects Direct MPI. `"auto"` selects MPI for remote descendants, startup hooks or archives, a custom `mpi_python_executable`, or a standalone A2/A3 L3 with chips, including simulation. Other local scheduler trees use mailboxes. A standalone L2 runs in-process and takes only `"auto"`. |
| `startup_timeout_s` | Startup budget in seconds, including child readiness. |
| `session_timeout_s` | Remote session timeout in seconds. Also bounds the MPI supervisor's wait for cleanup reports after a fatal error. |
| `disable_pgo` | Set to `True` to disable calendar PGO for diagnostics on an A5 L2 or L3 with `host_build_graph`, including simulation. |
| `enable_sdma` | Set to `True` to provision the SDMA workspace on supported A2/A3 runtimes. Off by default. |
| `collect_across_runs` | Set to `True` to retain profiling records across runs. Off by default. |
| `comm_profile` | Shared communication profile. Defaults to `a3-fabric-v1` on physical A2/A3 and `sim` elsewhere. Direct MPI requires the platform default. |
| `startup_hook` | A `NodeStartupHook` names an importable function and its parameters. Every Direct MPI scheduler below the root calls the function once. |
| `startup_artifacts` | Sequence of `StartupArtifactSpec` archives. Every Direct MPI scheduler below the root installs the same archives before running the hook. |
| `heap_ring_size` | Heap ring size in bytes for each scheduler. |
| `**config` | Additional [runtime options](../user/reference/python-api.md), such as `mpi_python_executable` to select MPI with a particular interpreter. |

### Look up global device ranks

Each L2 gets a `global_device_rank` during tree resolution. Other nodes
have `None`. Both transports use the same plan. Ranks start at zero and
follow a depth-first traversal in ascending logical Worker ID order at
each level, skipping SubWorkers. The displayed tree keeps declaration order.

In `pod`, ranks 0 through 3 identify device 4 on A, device 5 on B,
device 4 on B and device 5 on A, respectively. Look up the rank by name.

```python
with Worker(pod, platform="a2a3sim") as worker:
    tree = worker.topology
    assert tree["node_a"]["chip"].global_device_rank == 0
    assert tree["node_b"]["chip"].global_device_rank == 2
```

### Prepare all Direct MPI schedulers below the root

A hook or archive requires at least one scheduler below the root.
`transport="auto"` selects Direct MPI and `"mailbox"` rejects these options.
Here both `node_a` and `node_b` install the archive and call `prepare` once
each. The root, chips and SubWorkers skip this step.

Pass the path to a gzip-compressed USTAR archive on the application host,
its expected SHA-256 digest and the Python module prefix it supplies.
`NodeStartupHook` takes a `module:qualname` and a JSON object. The function
receives the object's contents as `context.parameters`, alongside `rank`,
`inner_worker`, `chip_handles` and `artifact_roots`. It returns `None` or an
object with `close()`.

`context.rank` is the scheduler's logical Worker ID under its parent.
Two schedulers with different parents can have the same ID. Use a
process-specific path when hooks on the same host write separate files.

```python
from simpler.startup_artifacts import StartupArtifactSpec
from simpler.startup_preparation import NodeStartupHook

def with_startup(path, sha256):
    return Worker(
        pod, platform="a2a3sim",
        startup_hook=NodeStartupHook("my_app.tasks:prepare", {"batch": 2}),
        startup_artifacts=[StartupArtifactSpec(path, sha256, "my_app")],
    )
```

### Start the selected root

`print(worker.topology)` displays the resolved tree before initialization.
Run this startup check from host A. Use `launch(node_a)` for just the L3
subtree or `launch(pod)` for L4. The same function takes `chip`, `cpu_pool`,
`supernode` or `cluster`.

```python
def launch(spec):
    worker = Worker(spec, platform="a2a3sim")
    try:
        print(worker.topology)
        worker.init()
    finally:
        worker.close()

if __name__ == "__main__":
    launch(pod)
```

Direct MPI needs Linux with matching MPICH, mpi4py, Simpler and Python
environments on every host. Each MPI scheduler needs at least one child.
Start the first MPI Worker on the main thread.
See [Building with MPI](../developer-guide.md#building-with-mpi).

## Select targets for registration and submission

```text
worker.register(target, *, workers=None, subtree=None, disable_pgo=False)
worker.unregister(handle, *, subtree=None)
```

| Parameter | Meaning |
| --------- | ------- |
| `target` | Chip callable, Python function or orchestration function import path `"module:qualname"`. |
| `workers` | Restrict execution to the listed direct children by topology node or logical ID. Omit for chip registration. |
| `subtree` | Before `init()`, select a descendant scheduler for registration or removal. Omit to use the root registry. |
| `disable_pgo` | Disable calendar PGO for a single chip registration on A5 `host_build_graph`. |
| `handle` | Use the handle returned by `register` and select the same scheduler to remove the registration. |

By default, `fn(args)` targets all direct SubWorkers. An orchestration
function `fn(orch, args, config)` targets all direct child schedulers.
`workers=` selects children of the scheduler whose registry you chose.
When kinds are mixed, IDs overlap or a signature is ambiguous, pass
explicit topology nodes of one kind.

### Register and submit a Python task

Pass a direct SubWorker node or its integer ID to restrict registration.
Inside the callback, look up the same child on the current scheduler.
Pass the resolved node to `worker=`. Strings are only for lookup.

```python
def report(args):
    print("done")

worker = Worker(cpu_pool, platform="a2a3sim")
try:
    handle = worker.register(report, workers=[worker.topology["notify"]])

    def dispatch(orch, args, config):
        orch.submit_sub(handle, worker=orch.topology["notify"])

    worker.init()
    worker.run(dispatch)
finally:
    worker.close()
```

### Register on a descendant scheduler

Before `init()`, `subtree=` selects the descendant whose registry to edit.
Here a local L4 installs a Python function in the L3 registry and then
removes it. Keep the handle registered if the task will run.

```python
with Worker(WorkerSpec(4, children=[cpu_pool]), transport="mailbox") as parent:
    child = parent.topology.workers[0]
    handle = parent.register(report, subtree=child, workers=[child["notify"]])
    parent.unregister(handle, subtree=child)
```

### Pass a task handle from L4 to L3

L4 registers `report` on `node_b` and passes its handle to the L3 callback.
`TaskArgs.add_handle(task)` appends a handle reference. In L3,
`args.handle(0)` resolves a local handle to submit to `notify`. Handle and
scalar indices are independent. Adding a handle leaves `args.scalar(0)`
unchanged. Register the handle on the receiving scheduler with `subtree=`.
A submission rejects handles from the root or another subtree.
Register the same orchestration function on different child sets to get
independent scopes. Reordering a set keeps the same scope.

Save this function in `my_app/tasks.py`. Direct MPI requires an importable
orchestration function on the executor. Local Mailbox also accepts local closures.

```python
def run_report(orch, args, config):
    orch.submit_sub(args.handle(0), worker=orch.topology["notify"])
```

Both transports accept a function directly or an import path such as
`worker.register("my_app.tasks:run_report", workers=[node])`.
Here `submit` runs in the application process and `run_report` runs on L3.

```python
from simpler.task_interface import TaskArgs

def schedule_report(worker):
    from my_app.tasks import run_report

    node = worker.topology["node_b"]
    task = worker.register(report, subtree=node, workers=[node["notify"]])
    dispatch = worker.register(run_report, workers=[node])
    args = TaskArgs()
    args.add_handle(task)

    def submit(orch, values, config):
        orch.submit_next_level(dispatch, values, config, worker=orch.topology["node_b"])

    worker.init()
    worker.run(submit, args)
```

To use `pod`, pass its uninitialized L4 Worker to `schedule_report`.
The smaller tree below uses the same registration and submission code.
Call `run_on()` for Local Mailbox, `run_on(transport="mpi")` for MPI on
one host or `run_on(host=B)` to place L3 on B.

```python
def run_on(host=None, transport="auto"):
    child = WorkerSpec(3, name="node_b", host=host, children=[notify])
    with Worker(WorkerSpec(4, children=[child]), platform="a2a3sim", transport=transport) as worker:
        schedule_report(worker)
```

### Submit to one chip or a group

For this example each L2 program takes one scalar. L4 registers the
program on `node_a` with `subtree=` and passes its handle with
`args.add_handle(task)`. Add one scalar for a single submission, or
one per chip in declaration order for a group.

```python
from simpler.task_interface import TaskArgs

def chip_args(value):
    request = TaskArgs()
    request.add_scalar(value)
    return request

def run_one(orch, args, config):
    child = orch.topology["peer_chip"]
    orch.submit_next_level(args.handle(0), chip_args(args.scalar(0)), config, worker=child)

def run_both(orch, args, config):
    children = list(orch.topology.workers)
    requests = [chip_args(args.scalar(i)) for i in range(len(children))]
    orch.submit_next_level_group(args.handle(0), requests, config, workers=children)
```

At L4, `worker.topology["node_b"]["peer_chip"]` lets the application inspect
a grandchild. Only `node_b` can submit directly to that chip. A node used
as a target must belong to the submitting parent and match the target kind.

### Select communication domain members from the topology

Call [`orch.allocate_domain`](../comm-domain.md) inside an orchestration function.
At L3, pass L2 logical IDs in `members`. At L4, pass pairs of L3 and L2 logical IDs.
The list assigns domain ranks starting at zero, independently of physical device IDs,
MPI process ranks and global device ranks. This L4 function selects the chip named
`chip` under each L3 in `pod`. Domain rank 1 selects device 4 on `node_b`.
`window_size` specifies the bytes per member. Each entry in `buffers` names a
region and specifies its element type, element count and size in bytes.

```python
from simpler.task_interface import CommBufferSpec

def exchange(orch, args, config):
    members = [(node.worker_id, node["chip"].worker_id) for node in orch.topology.workers]
    with orch.allocate_domain(
        name="pair", members=members, window_size=4096,
        buffers=[CommBufferSpec("payload", "uint8", 64, 64)],
    ) as domain:
        orch.copy_to_domain(domain, 1, b"data", buffer="payload")
        assert orch.copy_from_domain(domain, 1, 4, buffer="payload") == b"data"
```

### Select a device again by logical ID

On an initialized L3 for `node_a`, the logical ID of `peer_chip` is 7 and
its device number is 5. Pass `Buffer.owner_worker_id` back to
`device_memory` on the same Worker. Copies and frees still check the
registered owner of the allocation.

```python
def allocate_on_peer(worker):
    buf = worker.device_memory(worker_id=7).malloc(64)
    try:
        assert buf.owner_worker_id == 7
    finally:
        worker.device_memory(worker_id=buf.owner_worker_id).free(buf)
```

### Allocate and import a buffer on specific children

After `init()`, `remote_malloc` and `remote_import` accept a direct Worker
node or its logical ID, including a sparse ID. Here the L3 with ID 25
owns the allocation. Its peer with ID 7 shares the same POSIX shared memory
namespace and imports it for reading. Release
the import before freeing the allocation. See [Direct MPI buffers](../direct-mpi/buffers.md).

```python
children = [
    WorkerSpec(3, name="owner", worker_id=25, children=[notify]),
    WorkerSpec(3, name="peer", worker_id=7, children=[notify]),
]
with Worker(WorkerSpec(4, children=children), platform="a2a3sim", transport="mpi") as worker:
    worker.init()
    buf = worker.remote_malloc(worker=worker.topology["owner"], nbytes=4096)
    try:
        exported = worker.remote_export(buf, access="read")
        peer = worker.remote_import(exported, worker=7)
        assert (peer.worker_id, peer.owner_worker_id) == (7, 25)
        worker.remote_release_import(peer)
    finally:
        worker.remote_free(buf)
```

## Migrating callers

The constructor takes a `WorkerSpec`. Preserve an existing directed submission
by setting the child's `worker_id` to the integer that submission uses.

| Existing input | Equivalent declaration |
| -------------- | ---------------------- |
| `level`, `controller_host` | `WorkerSpec(level, host=...)` at the root |
| `device_id` | `WorkerSpec(2, device_id=...)` for a single chip |
| `device_ids`, `device_ips` | One L2 spec per device, each with its own `host`. Keep list order for automatic IDs. |
| `subworker_ids`, `subworker_ips` | One `WorkerSpec(kind="sub", worker_id=..., host=...)` per Python process |
| `num_sub_workers=N` | Add N SubWorkers to `children`. If the old pool followed M chips, use explicit IDs M through M+N-1 to preserve directed submissions. |
| Manual global device numbering | Read the generated `global_device_rank` on the L2 topology node. |
| Transport-specific dispatcher wrappers | Register an importable function with `register(fn, workers=[node])`. |
| Encoding handles as scalars | Send `args.add_handle(task)` and read `args.handle(0)` in the destination callback. |
| Dynamic child attachment | Declare each node before constructing the root. For independent registrations, select the descendant with `subtree=`. |
| `deployment["children"]` | Recursively declare each L3 and its children. Put the L4's own Python processes in the L4 sequence. |
| `l2_transport`, `remote_session_timeout_s` | `transport`, `session_timeout_s` on the root Worker |

The scheduler uses dense internal slots in ascending ID order for each
kind. The launcher groups MPI process ranks by host and reserves rank 0
for the application. Submit using the logical ID or topology node even
when the launcher changes rank placement.

### Verify the migration

From the repository root, activate a project environment with Simpler,
MPICH and mpi4py. The command below checks tree resolution, nested
calls and buffer ownership with Local Mailbox and Direct MPI on one host.
For two hosts, configure the addresses and devices in the
[multi-host examples](../../examples/workers/README.md#examples-that-span-two-machines).

```bash
python -m pytest -q --ut-arches a2a3,a5 --require-direct-mpi \
    tests/ut/py/test_worker_spec.py \
    tests/ut/py/test_mpi_direct.py::test_nested_callable_api \
    tests/ut/py/test_worker/test_committed_memory_sim.py
```
