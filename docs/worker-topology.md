# Worker topology

[Chinese](zh-cn/worker-topology.md)

`WorkerSpec` is an immutable declaration. Call `spec.resolve()` to check the tree and get a read-only `WorkerTopology` for each node. Resolution starts no processes, opens no MPI session and allocates no devices. The [execution API](user/reference/python-api.md) takes its own arguments.

## Declare a node

| Argument | Meaning |
| -------- | ------- |
| `level` | Required for Workers. L2 owns one chip. L3 through L6 schedule children one level below. Omit for a SubWorker, which takes its parent's level minus one. |
| `kind` | `"worker"` by default. `"sub"` declares a CPU leaf for Python tasks. Only a Worker can be the root. |
| `name` | Optional nonempty string unique among all direct siblings, across both kinds. |
| `worker_id` | Optional non-negative int32 logical ID, unique within a parent and kind. Omit at the root. |
| `host` | Unicast IPv4 address in dotted decimal notation without leading zeros. An omitted or loopback child address inherits its direct parent's address. |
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

def stage(name, home, peer, device, worker_id=None):
    return WorkerSpec(3, name=name, host=home, worker_id=worker_id, children=[
        WorkerSpec(2, name="chip", device_id=device),
        WorkerSpec(kind="sub", name="cpu"),
        WorkerSpec(2, name="peer_chip", host=peer, device_id=device + 1, worker_id=0),
        WorkerSpec(kind="sub", name="peer_cpu", host=peer, worker_id=0),
    ])

standalone = stage("prefill", A, B, 0).resolve()
assert [node.worker_id for node in standalone.children] == [1, 1, 0, 0]
assert standalone["cpu"].level == standalone["chip"].level == 2
```

With an explicit root address, resolution accepts example addresses without checking local network interfaces. With no root address, a local tree uses `127.0.0.1`. For a cross-host tree the OS routing table supplies the local source address without sending packets. Specify the root address if a route is missing or routes disagree.

Device ownership is checked by resolved IPv4 address and device number. Use one address per physical host throughout the tree. Offline resolution cannot tell whether different addresses belong to the same machine.

## Inspect an L4 tree

`children`, `workers` and `subworkers` are tuples in declaration order. An index selects a position. Use `tree["name"]` for a direct child. `global_device_rank` counts only L2 Workers, starting at zero in depth-first order by ascending logical ID at each parent. All other nodes report `None`.

```python
pod = WorkerSpec(4, name="pod", host=A, children=[
    stage("prefill", A, B, 0, worker_id=25),
    stage("decode", B, A, 2, worker_id=7),
    WorkerSpec(kind="sub", name="notify"),
    WorkerSpec(kind="sub", name="peer_notify", host=B),
])
tree = pod.resolve()
print(tree)
assert [node.worker_id for node in tree.workers] == [25, 7]
assert tree["notify"].level == tree["decode"].level == 3
assert tree["decode"]["chip"].host == B
assert tree["decode"]["peer_chip"].host == A
assert tree["decode"]["peer_chip"].global_device_rank == 0
assert tree["prefill"]["chip"].global_device_rank == 3
```

Decode runs on B, so its local chip is on B and its peer on A. Decode (7) precedes prefill (25) in device order. Within each stage the peer (0) precedes the local chip (1).

## Reuse the declaration at L5 and L6

Every resolution creates distinct nodes. The declaration keeps the original values.

```python
cluster = WorkerSpec(5, name="cluster", host=A, children=[pod])
site = WorkerSpec(6, host=A, children=[cluster])
nested = site.resolve()["cluster"]["pod"]
assert nested.worker_id == 0 and tree.worker_id is None
assert nested["decode"] is not tree["decode"]
```
