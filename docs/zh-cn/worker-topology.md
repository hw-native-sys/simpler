# Worker 拓扑

[English](../worker-topology.md)

`WorkerSpec` 是不可变的节点声明。`spec.resolve()` 校验整棵树，为每个节点生成只读的 `WorkerTopology`。解析过程不启动进程、建立 MPI 会话或分配设备。[Worker 执行接口](../user/reference/python-api.md)仍使用独立的构造参数。

## 声明节点

| 参数 | 含义 |
| ---- | ---- |
| `level` | Worker 必填。L2 拥有一张设备，L3 至 L6 调度低一层的子节点。SubWorker 省略，解析后的层级为父层级减一。 |
| `kind` | 默认 `"worker"`。`"sub"` 表示执行 Python 任务的 CPU 叶子。只有 Worker 能作根。 |
| `name` | 可选非空名称。同一父节点下的两类子节点共享名称空间，不能重名。 |
| `worker_id` | 可选的非负 int32 逻辑 ID，在同一父节点的同类子节点内唯一。根节点省略。 |
| `host` | 使用点分十进制的单播 IPv4 地址，各段不能有前导零。子节点省略或写回环地址时继承直接父节点的地址。 |
| `device_id` | 非负 int32 设备号，仅 L2 Worker 必填。每台主机上的每张设备只能声明一次。 |
| `children` | 有序的直属子节点声明。调度节点可以混排两类子节点，也可以只管理 SubWorker。L2 Worker 和 SubWorker 均为叶子。 |

只有 `level` 可按位置传入。整棵树共享一份只读的根配置快照。调用方修改原来的列表或映射不会影响已有快照。复用一棵子树时，子树继承新根的配置。

```python
from simpler import WorkerSpec

chip = WorkerSpec(2, device_id=0)
assert chip.resolve().global_device_rank == 0
```

## 解析 L3 编号和放置

Worker 和 SubWorker 独立编号。每一类先预留全部显式 ID，再按声明顺序分配最小的空闲 ID。下面两个远端子节点各自预留了 0。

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

显式指定根地址时，离线解析不会检查本机网卡，可以使用示例地址。省略根地址时，纯本地树使用 `127.0.0.1`，跨机树查询本机路由表确定出口地址，不发送数据包。路由缺失或出口不唯一时需显式指定根地址。

框架按解析后的 IPv4 地址和设备号检查设备归属。请为同一台物理主机统一使用一个地址，离线解析无法判断不同地址是否属于同一台主机。

## 查询 L4 拓扑

`children`、`workers` 和 `subworkers` 均为按声明顺序排列的元组，下标表示位置。`tree["名称"]` 按名称查询直属子节点。框架按各层逻辑 ID 升序深度优先遍历，仅对 L2 Worker 从 0 起分配 `global_device_rank`，其他节点该字段为 `None`。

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

decode 位于 B，所以它的本地设备在 B，远端设备在 A。计算全局设备序号时，decode 的 ID 为 7，排在 ID 为 25 的 prefill 之前。每个 L3 下，远端设备的 ID 为 0，排在本地设备 1 之前。

## 在 L5 和 L6 复用声明

每次解析都生成独立节点，原始声明中的字段保持不变。

```python
cluster = WorkerSpec(5, name="cluster", host=A, children=[pod])
site = WorkerSpec(6, host=A, children=[cluster])
nested = site.resolve()["cluster"]["pod"]
assert nested.worker_id == 0 and tree.worker_id is None
assert nested["decode"] is not tree["decode"]
```
