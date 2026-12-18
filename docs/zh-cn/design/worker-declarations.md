# Worker 树的统一声明

[English](../../design/worker-declarations.md)

[分层运行时](../../hierarchical-level-runtime.md)中的调度节点只管理自己的直接子节点。
它可以调度下一层的 Worker，也可以把 Python 任务交给本层的 SubWorker。
两类子节点都写在一个 `children` 列表中。要让某个子节点在远端运行，给它指定 `host` 即可。

| 对象 | 能力 |
| ---- | ---- |
| `WorkerSpec` | 只描述节点及其子树的拓扑。声明不可变，可以复用，构造时不启动进程、不占用设备。 |
| `Worker` | 接收根节点声明和全树共用的运行参数，负责解析、启动与关闭整棵树。`worker.spec` 保留原始声明。 |
| `WorkerTopology` | 提供解析后的主机、逻辑 ID 和子节点。启动前通过 `worker.topology` 查看整棵树，在编排函数中通过 `orch.topology` 查看当前调度节点的子树。 |

## 声明一个节点

```text
WorkerSpec(level=None, *, kind="worker", name=None, worker_id=None,
           host=None, device_id=None, children=None)
```

| 参数 | 含义 |
| ---- | ---- |
| `level` | Worker 必填。L2 管理一张卡，L3 到 L6 负责调度子节点。L0、L1 无需用户声明 Worker。SubWorker 省略此参数。 |
| `kind` | 默认 `"worker"`，作为子节点时接收 NEXT_LEVEL 任务。`"sub"` 表示执行 Python 任务的 SUB 子节点。 |
| `name` | 可选的非空字符串，用于按名称查找。同一父节点下的名称不能重复，两类子节点也不能重名。 |
| `worker_id` | 可选的逻辑 ID，仅在直接父节点的同类子节点中唯一。构造 `Worker` 时，根节点设置此字段会报错。逻辑 ID 和设备号均为非负的 32 位有符号整数。 |
| `host` | 进程所在主机的 IPv4 地址。子节点省略地址或填写回环地址时，继承直接父节点的主机。根节点在应用进程中运行，`init()` 会在分配资源前检查显式根地址是否属于本机。 |
| `device_id` | 所在主机上的物理设备号。仅 L2 必填，其他节点不能传。整棵树中每个 `(host, device_id)` 组合只能出现一次。 |
| `children` | 由 `WorkerSpec` 组成的序列，按声明顺序保存为元组。计算子节点必须恰好比父节点低一层。L2 和 SubWorker 都是叶子节点。 |

### L2 绑定设备

4 号卡可以独立运行，也可以作为 L3 的子节点。通过 `name`，编排函数可以按名称找到这个子节点。

```python
from simpler import Worker, WorkerSpec

chip = WorkerSpec(2, name="chip", device_id=4)
```

### SubWorker 执行 Python 任务

SubWorker 归声明它的调度节点管理，没有层级、设备或子节点。调度节点可以只包含 SubWorker。SubWorker 不能充当树的根节点。

```python
notify = WorkerSpec(kind="sub", name="notify")
cpu_pool = WorkerSpec(3, children=[notify])
```

### 自动分配与手动指定 ID

每个父节点先预留所有显式指定的 ID，再按声明顺序为其余子节点分配当前最小的空闲 ID，两类子节点分别计数。
下面的第二个 L2 显式占用 0，第一个 L2 自动得到 1，SubWorker 自动得到 0。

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

拓扑节点的 `children`、`workers` 和 `subworkers` 分别列出全部、计算和 Python 子节点，均保留声明顺序。
`tree["chip"]` 按名字查找直接子节点。未命名节点可以通过相应的元组访问。
元组下标表示顺序，可能与 `worker_id` 不同。

## 组合本地和远端节点

声明和查看拓扑时无需连接目标主机。下面的示例使用两台主机。跨机启动前，请把 A 和 B 换成实际可达的 IPv4 地址。
根节点省略 `host` 时，跨机树默认使用通往远端的本机出口地址，纯本地树默认使用回环地址。
如果访问不同远端使用不同的出口地址，需要显式指定所有主机均能访问的根节点地址。

### L3 同时调度本地和远端的 L2 与 SubWorker

`node_a` 是可以独立启动的 L3。4 号卡和名为 `notify` 的 Python 进程继承主机 A。
5 号卡和另一个 Python 进程运行在 B。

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

### L4 调度本地和远端的 L3 子树及自己的 SubWorker

直接复用 `node_a`。对 `node_b` 而言，本地是 B，所以 `chip` 继承 B，`peer_chip` 运行在 A。
两个 L3 各自拥有一个 `notify`，L4 也有自己的 `notify`。

```python
node_b = node("node_b", B, A)
pod = WorkerSpec(4, host=A, children=[
    node_a,
    node_b,
    notify,
    WorkerSpec(kind="sub", name="peer_notify", host=B),
])
```

以 `pod` 为根节点时，启动前打印 `worker.topology` 就能看到这棵树。同一个 ID 可以出现在不同父节点下。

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

### L5 和 L6 每次增加一层父节点

两层都沿用相同的 `children` 规则。

```python
supernode = WorkerSpec(5, host=A, children=[pod, notify])
cluster = WorkerSpec(6, host=A, children=[supernode, notify])
```

## 在根 Worker 配置和启动整棵树

每个子节点都沿用父节点的运行配置。把同一个 `node_a` 单独交给 `Worker` 时，
它使用这次传入的配置。把它放进 `pod` 时，它和 `node_b` 一起继承 L4 的配置。

```text
Worker(spec, *, platform="a2a3", runtime="tensormap_and_ringbuffer",
       transport="auto", startup_timeout_s=120, session_timeout_s=30,
       disable_pgo=False, enable_sdma=None, collect_across_runs=None,
       comm_profile=None, startup_hook=None, startup_artifacts=(), **config)
```

| 参数 | 含义 |
| ---- | ---- |
| `spec` | 根节点声明。调用 `init()` 启动整棵树，调用 `close()` 统一释放资源。 |
| `platform` | 整棵树的目标平台。昇腾真机用 `a2a3` 或 `a5`，仿真用 `a2a3sim` 或 `a5sim`。 |
| `runtime` | 芯片运行时。Direct MPI 在 A2/A3 和 A5 上支持 `tensormap_and_ringbuffer`，在 A2/A3 上还支持 `host_build_graph`，仿真同样适用。 |
| `transport` | `"mailbox"` 用于本地子进程，`"mpi"` 启用 Direct MPI。默认 `"auto"` 对跨机树、配置了启动函数、归档或 `mpi_python_executable` 的树，以及带芯片的独立 A2/A3 L3 选择 MPI，仿真同样适用。其余本地调度树使用 mailbox。独立 L2 在当前进程中运行，只接受 `"auto"`。 |
| `startup_timeout_s` | 启动超时秒数，包含等待子节点就绪的时间。 |
| `session_timeout_s` | 远端会话超时秒数，也限制致命错误后 MPI 监督进程等待清理报告的时间。 |
| `disable_pgo` | A5 诊断选项。在 L2 或 L3 使用 `host_build_graph` 时，设为 `True` 可关闭日历 PGO，仿真同样适用。 |
| `enable_sdma` | 设为 `True` 可在支持的 A2/A3 运行时上为 SDMA 分配工作区。默认关闭。 |
| `collect_across_runs` | 设为 `True` 可跨多次运行保留性能分析记录。默认关闭。 |
| `comm_profile` | 全树共用的通信配置。A2/A3 真机默认使用 `a3-fabric-v1`，其他平台默认使用 `sim`。Direct MPI 要求使用平台默认值。 |
| `startup_hook` | `NodeStartupHook` 指定可导入的启动函数和参数。每个非根 Direct MPI 调度节点各调用一次。 |
| `startup_artifacts` | `StartupArtifactSpec` 序列。每个非根 Direct MPI 调度节点在调用启动函数前安装同一组归档。 |
| `heap_ring_size` | 每个调度节点的堆环形缓冲区大小，单位为字节。 |
| `**config` | 附加的[运行时选项](../../user/reference/python-api.md)，例如指定 `mpi_python_executable` 可用特定的 Python 解释器启动 MPI。 |

### 查询全局设备序号

`Worker` 在解析整棵树时自动为每个 L2 生成 `global_device_rank`。其他节点该字段为 `None`。
从根开始深度优先遍历，每层按计算子节点的逻辑 ID 升序访问，跳过 SubWorker，遇到 L2 就从 0 起连续编号。
两种执行路径都使用这份解析结果，节点在拓扑中的展示顺序仍与声明一致。

在 `pod` 中，序号 0、1、2、3 依次对应 A 的 4 号卡、B 的 5 号卡、B 的 4 号卡和 A 的 5 号卡。
应用可以按名称查询，无需自行计算遍历顺序。

```python
with Worker(pod, platform="a2a3sim") as worker:
    tree = worker.topology
    assert tree["node_a"]["chip"].global_device_rank == 0
    assert tree["node_b"]["chip"].global_device_rank == 2
```

### 为所有下级 Direct MPI 调度节点准备运行环境

传入启动函数或归档时，树中必须至少有一个非根调度节点。
`transport="auto"` 会选择 Direct MPI，显式指定 `"mailbox"` 会报错。
这里 `node_a` 和 `node_b` 都会安装归档，然后各执行一次 `prepare`。
根节点、L2 和 SubWorker 都不执行该函数。

传入应用主机上用 gzip 压缩的 USTAR 归档路径、预期 SHA-256 摘要和归档提供的模块前缀。
`NodeStartupHook` 接收 `module:qualname` 格式的函数路径和一个 JSON 对象。
启动函数通过 `context.parameters` 读取这个对象，还可以从上下文中取得 `rank`、`inner_worker`、`chip_handles` 和 `artifact_roots`。
函数返回 `None` 或带 `close()` 的对象。

`context.rank` 是当前调度节点在其父节点下的逻辑 Worker ID。
不同父节点下的调度节点可能有相同的 ID。如果同一主机上的启动函数要分别写文件，文件路径中应包含进程标识。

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

### 从选定的根节点启动

`print(worker.topology)` 可以在初始化前显示解析后的树。
从 A 启动时，`launch(node_a)` 单独拉起 L3 子树，`launch(pod)` 从 L4 拉起整棵树。
同一个函数也可以传入 `chip`、`cpu_pool`、`supernode` 或 `cluster`。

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

使用 Direct MPI 时，各台 Linux 主机需要匹配的 MPICH、mpi4py、Simpler 和 Python 环境。
每个 MPI 调度节点都需要至少一个子节点。在主线程初始化第一个 MPI Worker。构建要求见 [Building with MPI](../../developer-guide.md#building-with-mpi)。

## 注册与提交任务时选择目标

```text
worker.register(target, *, workers=None, subtree=None, disable_pgo=False)
worker.unregister(handle, *, subtree=None)
```

| 参数 | 含义 |
| ---- | ---- |
| `target` | 芯片任务、Python 函数或编排函数的导入路径 `"module:qualname"`。 |
| `workers` | 限定可以执行该任务的直接子节点，填写拓扑节点或逻辑 ID。注册芯片任务时省略。 |
| `subtree` | 指定在哪个下级调度节点上注册或取消注册，只能在 `init()` 前使用。省略时操作根节点的注册表。 |
| `disable_pgo` | 单独关闭某个 A5 `host_build_graph` 芯片任务的日历 PGO。 |
| `handle` | 传入 `register` 返回的句柄，在相同的调度节点上取消注册。 |

默认情况下，单参函数 `fn(args)` 面向所有直接 SubWorker，三参编排函数 `fn(orch, args, config)` 面向所有直接下级调度节点。
`workers=` 只在当前注册位置的直接子节点中选择目标。两类子节点混排、ID 重号或函数签名有歧义时，显式传入同一类拓扑节点。

### 定向注册并提交 Python 任务

通过直接子节点或整数 ID 限定注册范围。在编排函数内，从当前调度节点的拓扑中按名字查找同一个 SubWorker。
传给 `worker=` 的是查到的节点，字符串仅用于查找。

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

### 在下级调度节点注册任务

下面的本地 L4 在 L3 注册一个 Python 函数，最后一行演示取消注册。
如果后续需要执行这个任务，请保留注册。

```python
with Worker(WorkerSpec(4, children=[cpu_pool]), transport="mailbox") as parent:
    child = parent.topology.workers[0]
    handle = parent.register(report, subtree=child, workers=[child["notify"]])
    parent.unregister(handle, subtree=child)
```

### 从 L4 向 L3 传递任务句柄

L4 在 `node_b` 上注册 `report`，再给 L3 编排函数传入这个句柄。
`TaskArgs.add_handle(task)` 追加句柄引用。L3 通过 `args.handle(0)` 取得当前进程可用的句柄，交给自己的 `notify` 执行。
句柄和标量独立编号，添加句柄不会改变 `args.scalar(0)` 的含义。
传给下级的句柄必须通过 `subtree=` 注册在接收方。根节点或其他子树的句柄会在提交时被拒绝。
同一编排函数可以分别限定到不同的子节点集合。每个集合独立注册，列表顺序不影响范围。

把下面的函数保存在 `my_app/tasks.py`。Direct MPI 要求执行端能导入该函数。本地闭包可以在 Local Mailbox 下用作编排函数。

```python
def run_report(orch, args, config):
    orch.submit_sub(args.handle(0), worker=orch.topology["notify"])
```

两种执行路径都可以直接注册函数，也可以写成 `worker.register("my_app.tasks:run_report", workers=[node])`。
下面的 `submit` 在应用进程内执行，`run_report` 在目标 L3 上执行。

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

从 `pod` 启动时，把尚未初始化的 L4 Worker 传入 `schedule_report`。
也可以用下面的最小树切换部署。调用 `run_on()` 使用本地 Mailbox，`run_on(transport="mpi")` 使用同机 MPI，`run_on(host=B)` 将 L3 放到主机 B。三种部署共用同一套注册和提交代码。

```python
def run_on(host=None, transport="auto"):
    child = WorkerSpec(3, name="node_b", host=host, children=[notify])
    with Worker(WorkerSpec(4, children=[child]), platform="a2a3sim", transport=transport) as worker:
        schedule_report(worker)
```

### 单卡提交和分组提交

下面的 L2 程序接收一个标量。L4 通过 `subtree=` 在 `node_a` 注册芯片程序，再用 `args.add_handle(task)` 传入句柄。
单发时追加一个标量，组发时按芯片的声明顺序为每张卡追加一个标量。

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

L4 可以通过 `worker.topology["node_b"]["peer_chip"]` 查看孙节点。
只有 `node_b` 能直接向这张卡提交任务。用作提交目标的节点必须是当前父节点下类型匹配的直接子节点。

### 从拓扑选择通信域成员

在编排函数中调用 [`orch.allocate_domain`](../../comm-domain.md) 创建通信域。L3 的 `members` 填 L2 逻辑 ID，L4 填 `(L3 逻辑 ID, L2 逻辑 ID)`。
列表顺序决定域内的 rank，起点为 0。设备号、MPI 进程 rank 和全局设备序号各自独立。
下面的 L4 编排函数选取 `pod` 下每个 L3 名为 `chip` 的 L2。域内 rank 1 对应 `node_b` 的 4 号卡。
`window_size` 是每个成员的窗口字节数，`buffers` 为窗口内的命名缓冲区指定类型、元素数和字节数。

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

### 按逻辑 ID 重新选择设备

在已初始化的 L3 `node_a` 上，`peer_chip` 的逻辑 ID 为 7，设备号为 5。
`Buffer.owner_worker_id` 返回逻辑 ID，可以传回同一个 Worker 的 `device_memory`。
复制和释放仍会校验缓冲区的实际归属。

```python
def allocate_on_peer(worker):
    buf = worker.device_memory(worker_id=7).malloc(64)
    try:
        assert buf.owner_worker_id == 7
    finally:
        worker.device_memory(worker_id=buf.owner_worker_id).free(buf)
```

### 指定子节点分配和导入缓冲区

`init()` 完成后，`remote_malloc` 和 `remote_import` 的 `worker=` 都可以传入直接子 Worker 节点或其逻辑 ID，支持稀疏编号。
下面的两个 L3 共享同一台主机的 POSIX 共享内存命名空间。ID 为 25 的 L3 分配缓冲区，ID 为 7 的 L3 只读导入。释放时先解除导入，再释放原始缓冲区。
详见 [Direct MPI 缓冲区](../../direct-mpi/buffers.md)。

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

## 调用方迁移

`Worker` 构造函数接收 `WorkerSpec`。如果已有代码通过整数定向提交任务，可以把原来使用的整数写到子节点的 `worker_id`。

| 原入参 | 迁移方式 |
| ------ | -------- |
| `level`、`controller_host` | 根节点写成 `WorkerSpec(level, host=...)`。 |
| `device_id` | 单卡写成 `WorkerSpec(2, device_id=...)`。 |
| `device_ids`、`device_ips` | 每张卡对应一个带 `host` 的 L2 声明。沿用设备列表顺序即可保留按下标分配的 ID。 |
| `subworker_ids`、`subworker_ips` | 每个 Python 进程写为一个 `WorkerSpec(kind="sub", worker_id=..., host=...)`。 |
| `num_sub_workers=N` | 在 `children` 中加入 N 个 SubWorker。如果原有自动编号池排在 M 张卡之后，显式指定 M 到 M+N-1 作为 ID 即可保留定向提交行为。 |
| 手动指定全局设备序号 | 从 L2 的拓扑节点读取自动生成的 `global_device_rank`。 |
| 按后端选择编排函数封装 | 用 `register(fn, workers=[node])` 注册可导入的函数。 |
| 将句柄编码为标量 | 发送端用 `args.add_handle(task)`，接收端用 `args.handle(0)`。 |
| 动态挂载子节点 | 在构造根 Worker 前声明所有子节点。需要独立注册时，用 `subtree=` 选择下级调度节点。 |
| `deployment["children"]` | 递归声明每个 L3 和它的子节点。属于 L4 的 Python 进程放在 L4 的 `children` 序列中。 |
| `l2_transport`、`remote_session_timeout_s` | 根 Worker 的 `transport`、`session_timeout_s`。 |

调度器按两类子节点各自的 ID 升序分配连续的内部槽位。
启动器按主机对 MPI 进程 rank 分组，应用进程为 rank 0。
无论进程 rank 如何变化，提交任务都使用逻辑 ID 或拓扑节点。

### 验证迁移

在已安装 Simpler、MPICH 和 mpi4py 的项目虚拟环境中，从仓库根目录验证树解析、嵌套调用和设备缓冲区归属。
以下命令在同一主机上覆盖 Local Mailbox 和 Direct MPI。双机运行还需按[跨机示例](../../../examples/workers/README.md#examples-that-span-two-machines)配置真实地址和设备。

```bash
python -m pytest -q --ut-arches a2a3,a5 --require-direct-mpi \
    tests/ut/py/test_worker_spec.py \
    tests/ut/py/test_mpi_direct.py::test_nested_callable_api \
    tests/ut/py/test_worker/test_committed_memory_sim.py
```
