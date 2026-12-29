# Worker 拓扑

[English](../worker-topology.md)

`WorkerSpec` 是不可变的节点声明。`spec.resolve()` 校验整棵树，为每个节点生成只读的 `WorkerTopology`。解析过程不启动进程、建立 MPI 会话或分配设备。将声明传给 [Worker](../user/reference/python-api.md#worker) 即可启动整棵树。

## 声明节点

| 参数 | 含义 |
| ---- | ---- |
| `level` | Worker 必填。L2 拥有一张设备，L3 至 L6 调度低一层的子节点。SubWorker 省略，解析后的层级为父层级减一。 |
| `kind` | 默认 `"worker"`。`"sub"` 表示执行 Python 任务的 CPU 叶子。只有 Worker 能作根。 |
| `name` | 可选非空名称。由应用指定，用于选择直属子节点。同一父节点下的所有子节点不能重名。 |
| `worker_id` | 可选的非负 int32 逻辑 ID，在同一父节点的同类子节点内唯一。根节点省略。 |
| `host` | 使用点分十进制的单播 IPv4 地址，各段不能有前导零。子节点仅在省略 `host` 时继承直接父节点的地址。 |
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

`spec.resolve()` 保留每个显式指定的地址。显式指定根地址时，解析过程不检查本机网卡，可以离线解析整棵树。

省略根地址时，纯本地树使用树中唯一声明的本机地址。只有整棵树都省略 `host` 时，才默认使用 `127.0.0.1`。跨机树通过查询到远端机器的路由确定本机出口地址，不发送数据包。路由缺失或出口不唯一时需显式指定根地址。

一棵 Worker 树中，每台物理机统一使用一个 IPv4 地址。同机子节点可省略 `host`，默认继承父节点的地址。跨机子节点须显式指定目标机器的地址。每个 `(host, device_id)` 组合只能出现一次，不同机器可以使用相同的设备号。

构造 `Worker(spec)` 时，框架先对照应用所在机器的 IPv4 地址检查整棵树，再检查设备归属并选择传输方式。根节点可以选用本机的任一地址，包括辅助地址。即使设备号不同，树中同时使用本机的两个地址也会报错。

每个 Direct MPI 进程启动时都会检查自己声明的 IPv4 地址是否属于所在机器，并确认整棵树只为这台机器使用一个地址。如果声明的地址不属于本机，进程会报告 rank 编号和声明的地址。如果两棵子树为同一台远端机器指定了不同地址，进程会报告两个冲突地址。任一检查失败，启动流程都会在加入 MPI 通信域前终止。每个进程只能检查自身可见的网络接口。

## 本地 A5 芯片进程的主机 CPU 分配

在 Linux 上，L3 Worker 通过 fork 启动多个本地 A5 `host_build_graph` 芯片子进程时，会在启动前统一规划 CPU 亲和性。规划范围限于启动线程允许使用的 CPU。同一物理核的硬件线程分在一起，每个 rank 的核来自同一 NUMA 节点。规划先让核数最少的 rank 也能分到尽可能多的物理核。在此前提下，先为所有 rank 保留设备所在节点的可用名额，再把未能留在本地的 rank 分到距离最近且有容量的节点。最后，按本地 L2 槽位顺序为没有设备位置提示的 rank 分配剩余名额。每个节点的物理核由分到该节点的 rank 均分，余数按顺序分配。

规划器只读取已分配 CPU 的统一 L3 缓存共享列表。每个本地 L3 Worker 只为自己通过 fork 启动的芯片子进程规划绑核。例如，EP64 作业在 8 台机器上各启动一个独立的本地 L3 Worker，每个 Worker 通过 fork 启动 8 个芯片子进程，就各自按 8 个 rank 规划。同一台机器上若有两个 L3 Worker 各自通过 fork 启动 4 个芯片子进程，则分别按 4 个 rank 规划，两组 CPU 掩码可能重叠。

一棵跨主机的 Worker 树使用 Direct MPI，L2 执行进程作为 MPI rank 启动，跳过这个绑核规划器。

当每个 rank 的初始分区都包含完整的 L3 组时，规划器选取所有 rank 都能获得的最大相同组宽，每组至少 3 个物理核。多个组符合条件时，优先选 CPU 编号最小的组。例如，48 核分区包含 6 个独立的 8 核 L3 组，编排和录制线程可以在其中一个 8 核组内运行。

当初始分区切开缓存组，且 L3 拓扑完整、组宽一致时，规划器可以在同一 NUMA 节点内重新分配物理核。优先让各 rank 独占不同的 L3 组，组数不足时在组内划分互不重叠的物理核。如果每个 rank 将分不到 3 个核，则先在各组内分配完整的 3 核组合，再用同节点剩余核组成其余分区。例如单机 4 个 48 核节点、每 8 核共享一个 L3，64 个本地 rank 各分 3 核，其中 48 个 rank 能在单个 L3 内运行。缓存拓扑缺失或互相矛盾时，保留初始 NUMA 分区。

仅查询设备文件时，规划器才按 `ASCEND_RT_VISIBLE_DEVICES` 转换逻辑编号。子进程仍使用原逻辑编号初始化设备。映射无效、索引越界或存在 `ASCEND_VISIBLE_DEVICES` 容器映射时，规划器放弃对应的位置提示。

子进程在运行时初始化前收窄自身的 CPU 范围。父进程、SubWorker 及调用者的内存策略保持不变。其他进程仍能使用这些核。如果拓扑信息不完整，或无法为每个 rank 在单个节点内分配至少 3 个物理核，则保留原有的 CPU 范围。系统拒绝设置亲和性时，受影响的子进程也沿用原来的范围。

在根 Worker 上设置 `bind_numa_memory=True`。开启后，单卡也会参与上述规划。每个芯片子进程会尝试把后续主机内存分配绑定到所分配的 CPU 节点，减少自动 NUMA 平衡引起的延迟尖峰。该选项默认关闭，仅作用于 Linux 上通过 fork 启动的本地 A5 HBG 芯片子进程。

子进程回读 CPU 范围确认一致后，通过 `libnuma.so.1` 请求 `MPOL_BIND`。调用者显式设置的内存策略优先。缺少该库或系统拒绝绑定时，保留原有内存策略。绑定会把受影响的分配限制在单节点的可用内存内，不迁移已有页面，也不预留内存。

## 查询 L4 拓扑

下面的 L4 有两个同级的 L3 调度节点。应用将它们命名为 `l3_a` 和 `l3_b`，可以给两者注册同一份编排，也可以分别注册不同的编排。

`children`、`workers` 和 `subworkers` 均为按声明顺序排列的元组，下标表示位置。`tree["名称"]` 按名称查询直属子节点。框架按各层逻辑 ID 升序深度优先遍历，仅对 L2 Worker 从 0 起分配 `global_device_rank`，其他节点该字段为 `None`。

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

`l3_b` 在主机 B 上运行，它的本地设备在 B，远端设备在 A。分配全局设备序号时，框架先遍历 `l3_b`（ID 7），再遍历 `l3_a`（ID 25）。每个 L3 下，远端设备（ID 0）排在本地设备（ID 1）之前。

## 在 L5 和 L6 复用声明

每次解析都生成独立节点，原始声明中的字段保持不变。

```python
cluster = WorkerSpec(5, name="cluster", host=A, children=[pod])
site = WorkerSpec(6, host=A, children=[cluster])
nested = site.resolve()["cluster"]["pod"]
assert nested.worker_id == 0 and tree.worker_id is None
assert nested["l3_b"] is not tree["l3_b"]
```

## 启动和关闭整棵树

`Worker(spec)` 只解析一次声明。根节点运行在应用进程中，显式填写的根地址必须属于本机。启动前就能从 `worker.spec` 读取原始声明，从 `worker.topology` 查询实际放置。构造后拓扑固定。需要调整树结构时，用新声明创建另一个 Worker。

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

进入 `with` 后仍需显式调用 `init()`。它等待整棵树就绪，各层共享同一个启动截止时间。同步的原生初始化调用无法中途打断，可能在截止时间后才返回。Worker 在宣布就绪前会再次检查时间，超时则回滚。启动失败时，根节点回收已取得的资源并拒绝执行任务。复用资源前应检查清理错误。退出 `with` 时自动调用 `close()`，停止接收任务、等待已接收的工作完成并关闭整棵树。

| 部署方式 | 传输选择 |
| -------- | -------- |
| 独立 L2 | 在当前进程运行，只接受 `transport="auto"`。 |
| 单机 L3 至 L6 | `"mailbox"` 使用本地子进程。支持的平台也可以用 `"mpi"` 选择 [Direct MPI](direct-mpi.md)。 |
| 单机 `"auto"` | 在 Linux 上，带设备的 A2/A3 L3 在两种受支持的运行时均默认使用 MPI。纯 CPU 的 L3 仅在显式指定 A2/A3 平台时采用该默认值。其他本地树使用 Mailbox。 |
| 跨机、非空 `startup_artifacts`或指定 `mpi_python_executable` | 整棵树必须使用 Direct MPI，`"auto"` 会选择它。 |

根节点统一配置，默认值为 `platform="a2a3"`、`runtime="tensormap_and_ringbuffer"`、`transport="auto"`、`startup_timeout_s=120` 和 `session_timeout_s=30`。超时以秒为单位，会话超时适用于 MPI。Direct MPI 使用平台默认的 `comm_profile`。各级调度节点继承根节点的 `heap_ring_size` 和 `py_control_timeout_s`。芯片启动时继承 `collect_across_runs`、适用于 A5 host_build_graph 的 `disable_pgo` 和传给 `init()` 的 `runtime_env`。在 A2/A3 和 A5 真机上，每个自主管理上下文的设备节点都会准备 [SDMA 工作区](../comm-domain.md#sdma-workspace-and-peer-access)。

Direct MPI 用 `health_timeout_s` 限制等待对端心跳的时间，默认沿用 `session_timeout_s`。`heartbeat_interval_s` 默认为 1 秒和失联时限一半中的较小值。两个参数都必须是有限正数，心跳间隔必须小于失联时限。例如，`Worker(pod, transport="mpi", session_timeout_s=120, health_timeout_s=10, heartbeat_interval_s=0.25)` 允许会话操作等待 120 秒，同时在 10 秒未收到心跳时判定失联。

应用在根 Worker 或 `worker.child(name)` 返回的引用上注册程序。启动时限覆盖 L2 预加载和 `init()` 前注册的全部程序。Direct MPI 在启动握手时为每个 rank 设置本地截止时间。这个时间可能比根节点的截止时间略早，提前量为该 rank 的就绪消息到达 Supervisor 所用的时间。调度器还会逐层向子节点传递剩余时间。消息传输、排队和从准备到提交之间的等待都会消耗启动时间。

时限耗尽后，各级调度器停止下发新的注册请求和提交请求。已下发的同步请求可以稍后完成，但根 Worker 不能在超时后进入 READY 状态。超时后仍可回滚。回滚和 `init()` 成功后的动态注册各自使用独立的超时设置。

`py_control_timeout_s` 限制等待 Mailbox 或 MPI SubWorker 控制回复的时间，单位为秒，默认为 30，必须是有限正数。启动时，Mailbox 注册取该值和剩余启动时间中的较小值。调度器向 MPI SubWorker 发出注册请求后，仍按 `py_control_timeout_s` 等待回复，因为等待超时会关闭回滚所需的共享 MPI 通道。

使用 Direct MPI 时，`startup_artifacts` 接收 `simpler.startup_artifacts` 中的 `StartupArtifactSpec` 对象序列。只有非根调度节点会安装这些[源码归档](direct-mpi.md)，树中必须至少有一个这样的节点。

使用 Direct MPI 时，`worker.init()` 启动内部 Supervisor，由它拉起所有非根 rank 并协调启动和清理。应用进程持有根 Worker，在合并后的通信域中担任 rank 0。根进程一次性确定逻辑 ID、主机、全局设备序号、配置和路由。每个非根调度节点、芯片和 SubWorker 各占一个 rank，按根下发的子树在本次会话中准备本地资源。

### 为子树注册程序

应用可以按层批量注册，也可以选定具体节点。`level` 和 `children` 互斥。每次注册都获得独立句柄。所有使用该句柄的运行结束后，在原注册作用域内注销。

在上面 L4 示例的 `with` 代码块内，调用 `worker.init()` 前注册以下程序。

```python
l3 = worker.child("l3")
chip = worker.register(program)
entry_l3 = l3.register(l3_orch, kind="orch")
cpu = worker.register(postprocess, kind="sub", level=2)
```

L4 编排通过 `TaskArgs.add_handle()` 依次传入 `chip` 和 `cpu`，将 `entry_l3` 派发到选定的 L3。L3 执行可导入的 `l3_orch`，用 `args.handle(0)` 和 `args.handle(1)` 取出句柄，分别向直属 L2 和 SubWorker 派发任务。L3 可通过 `orch.allocate_domain(..., retain_after_run=True)` 建域，在后续 Run 中通过 `orch.get_domain(name)` 复用，最后调用 `orch.release_domain(domain)` 释放。根负责安排共享缓冲区上冲突读写的执行顺序。

## 向同一个 L3 连续提交两次

在 L4 调用两次 `submit()`，每轮只向同一个 L3 定向派发一次。有两个可用槽位时，子节点可在第一轮执行期间构建第二轮图。两轮各有自己的句柄、参数、错误和输出。构图回调仍按顺序执行。Mailbox 和 Direct MPI 都遵守子节点容量、待清理资源和显式成功依赖的限制。

子 L3 首次在前轮执行期间构建后轮图时，按需启动一个构图线程，之后复用。即使后轮回调等待自己的 `TaskCompletion`，前轮结果仍可独立返回。相邻回调可能运行在不同线程上，跨轮状态应保存在 Worker 或参数中。

L3 接受请求后，还要根据[每卡执行顺序和域的生命周期](../comm-domain.md)决定 L2 能否提前入队。应用要分开两轮输出槽位，并协调跨卡冲突读写。若第二轮依赖第一轮成功，传入 `success_predecessor=first`。

## 选择子节点和复用资源

逻辑 ID 的作用范围是同一父节点下的同类子节点。选择设备、分配远端内存或提交任务时，可以传入 `worker.topology` 中的直属子节点或它的逻辑 ID。编排函数内用 `orch.topology` 查询当前调度节点的子树。来自另一次解析、另一棵树或其他父节点的节点对象即使编号相同也不能混用。组发时目标与参数按传入顺序逐项配对。

### 独立的 L4 请求

L4 先向 `l3_a` 提交请求 `first`，再向 `l3_b` 提交独立请求 `second`。在 Local Mailbox 和 Direct MPI 下，`second` 都可能先完成并释放执行容量。此时 `root.wait_any([first, second])` 返回 `second`。调用 `second.result()` 成功后即可读取其输出。

根节点仍串行构图。独立派发要求后轮和所有在先的在途轮次都已结束构图，每轮仅包含一次普通 L3 调用。后轮的目标子节点必须与所有在先轮次的目标不同，且有足够的执行资源。涉及组发、直接控制、隐式或显式通信域访问、诊断任务或未解除的成功依赖时，不启用这项优化。同一子节点的调用保持有序。

使用独立缓冲区，或[安排跨轮冲突访问的先后顺序](../execution-model.md#who-establishes-ordering)。如果第二次请求的设备任务依赖第一次请求成功，提交时传入 `success_predecessor=first`。如果第二次请求的 Host 编排要读取第一次请求的输出，先等待 `first.result()` 成功返回，再提交第二次请求。

### 根据 Buffer 的所有者重新选卡

`Buffer.owner_worker_id` 给出分配设备在当前 L3 下的逻辑 ID。示例中第一个声明的节点 ID 为 25，对应 3 号卡。ID 为 7 的节点对应 1 号卡。传入 0 或 1 都会被拒绝。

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

[Direct MPI 导入窗口](direct-mpi.md#l3-buffer)的使用者和所有者可以不同。导入句柄的 `worker_id` 指向使用映射的子节点，`owner_worker_id` 仍指向原始分配者。知道逻辑 ID 不会获得访问另一棵树中分配的权限。

### 指定通信域内的 rank 顺序

[`orch.allocate_domain()`](../comm-domain.md) 沿用编排接口。L3 使用 L2 逻辑 ID，上例传入 `members=[25, 7]` 时，域内 rank 0 对应 3 号卡，rank 1 对应 1 号卡。L4 使用 L3 与 L2 的逻辑 ID 对。前面的双机示例传入 `members=[(25, 1), (7, 1)]` 时，依次对应全局设备序号 3 和 1。跨次运行复用通信域时，域内 rank 保持传入顺序，不受 MPI 启动顺序影响。
