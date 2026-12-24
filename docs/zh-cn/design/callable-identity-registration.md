# 嵌套 Worker 的程序注册与注销

在 [Worker 拓扑](../worker-topology.md)中，根 Worker 和子节点引用都可以注册程序。调用 `register()` 的节点持有这份注册，可以选择自身或下级节点作为执行目标。每次注册返回一个独立的 `CallableHandle`，只有原注册位置可以注销。注册本身不会执行任务。

```text
scope.child(name_or_direct_topology_node)
scope.register(target, *, kind=None, level=None, children=None, disable_pgo=False)
scope.unregister(handle)
```

## 选择注册位置和执行目标

`child()` 接受直属子节点的名称或拓扑节点。返回的引用可以查询 `topology`、注册、注销，也可以继续调用 `child()` 访问下级。重复访问同一路径对应同一注册位置。根 Worker 统一管理整棵树的启动、运行和关闭。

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

### 按程序类型和层级批量注册

`WorkerSpec.kind` 描述节点角色，`register(kind=...)` 描述程序类型。省略 `children` 时，Python 函数和编排导入路径必须显式填写 `kind`，`ChipCallable` 可以省略。指定 `level` 时，选择注册位置及其子树内该绝对层级的全部匹配节点。

| `kind` | `target` | 执行节点 | 省略 `level` 和 `children` 时的范围 |
| ------ | -------- | -------- | ----------------------------------- |
| `"chip"` | `ChipCallable` | L2 Worker | 范围内全部设备，在 L2 上选自己 |
| `"orch"` | `fn(orch, args, config)` 或 `"module:qualname"` | L3 至 L6 Worker | 当前调度 Worker 自己 |
| `"sub"` | `fn(args)` | SubWorker | 直属 SubWorker，在 SubWorker 引用上选自己 |

下面的 `kernel` 是匹配运行时的芯片程序，应用提供符合上表签名的 `stage_orch` 和 `cpu_task`。SubWorker 的层级等于父层级减一，所以 L4 直属的 `notify` 是 L3，两个 L3 直属的 `cpu` 都是 L2。

**根据执行目标选择函数。** 仅供根节点执行的编排在应用进程运行，可以通过闭包直接引用本地对象。只要目标包含子调度节点，Local Mailbox 和 Direct MPI 都要求使用可导入的模块级函数。通过 `l4.child("decode").register(..., kind="orch")` 注册也遵循这条规则。

可以传入函数本身或导入路径，例如 `"programs:stage_orch"`。安装程序时，各目标进程必须能导入这个模块。子编排不能使用 lambda、嵌套函数、闭包或定义在 `__main__` 中的函数。通过 `TaskArgs` 传递任务数据和程序句柄。SubWorker 仍然支持可序列化的 Python 函数。

Python 编排和 SubWorker 回调必须同步执行。注册时会检查可调用对象的 `__call__`、嵌套的 `functools.partial` 及装饰器通过 `__wrapped__` 暴露的函数，拒绝协程函数、生成器函数和异步生成器函数。使用导入路径时，由目标节点在加载程序时检查。执行时如果回调返回可等待对象、生成器或异步生成器，本次运行会报错。普通返回值会被忽略。

```python
with Worker(pod, platform="a2a3sim", transport="mailbox") as l4:
    stages = l4.register(stage_orch, kind="orch", level=3)
    chips = l4.register(kernel)
    cpus = l4.register(cpu_task, kind="sub", level=2)
    notify = l4.register(cpu_task, kind="sub")
    l4.init()
```

`disable_pgo=True` 只对支持该选项的 A5 `host_build_graph` 芯片程序关闭 Calendar PGO，其他目标会拒绝该选项。单次注册不能开启根配置已关闭的优化。

### 精确指定同层或跨层节点

`children` 接受当前树中的子节点引用和拓扑节点。只有列出的节点可以执行这份程序。框架根据所选节点的执行角色推导 `kind`，显式填写时必须和每个目标匹配。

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

`pair` 授权 `notify` 和 `decode.cpu`，不包含 `prefill.cpu`。不同层级的调度 Worker 也可以共用一个编排。设备、调度 Worker 和 SubWorker 三类目标不能混选。例如，`decode.register(kernel)` 为 decode 下的设备注册程序，`l4.register(kernel, children=[decode])` 要求 L3 自己执行芯片程序，因此会失败。

`level` 与 `children` 互斥。框架先校验全部目标，再安装程序。没有匹配目标、列表为空、节点重复或超出当前子树，都会使整次注册失败。来自另一棵树或另一次解析的节点同样会被拒绝。同一节点的引用和拓扑视图算作重复，调整顺序不改变授权范围。

## 父子分别注册同一个芯片程序

启动前可以注册或撤销待安装的程序，`init()` 完成全部预注册后才能执行。启动后，根和子节点引用均可动态注册和注销。动态注册等全部目标确认安装后才返回。根关闭后，当前会话的子节点引用和句柄均失效。

程序摘要标识可复用的程序内容，句柄标识一次注册的使用权。Local Mailbox 和 Direct MPI 都按实际选中的设备取得引用，纯 CPU 分支跳过芯片注册。下例中，L4 注销 `first` 和 `second` 后，decode 的 `local` 仍可使用。反过来先注销 `local` 也不会使 L4 的句柄失效。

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

重新注册产生新句柄，旧句柄仍然无效。伪造、篡改、已注销或其他树的句柄均被拒绝，校验失败不会消耗有效注册。

### 注册容量按调度器计算

每个调度器为直属子节点的程序提供 `MAX_REGISTERED_CALLABLE_IDS`（64）个槽位。同一个 L3 下，L2 芯片程序和 SubWorker 函数共用这 64 个槽位。两个独立的 L3 可以分别安装 33 个和 32 个程序。L4 仅向它们转发注册时，这些程序不占 L4 的槽位。L5 和 L6 也遵循这一规则，Local Mailbox 和 Direct MPI 行为一致。

根编排不占子节点的槽位。同一程序的多个句柄共用一个槽位。最后一个指向直属子节点的句柄注销后，调度器释放该槽位，即使更深层的子树仍在使用这个程序。

每个调度器在收到注册时检查容量。启动前登记的转发请求在 `init()` 时到达下层，启动后则在 `register()` 时到达。动态批量注册遇到某个分支已满时，其他分支回滚本次新增的引用，已有句柄仍然有效。

## 用注册句柄执行根任务

`worker.run(entry, args, config)` 和 `worker.submit(entry, args, config)` 的第一个参数都是当前根 Worker 持有、且执行目标包含根节点的 `CallableHandle`。L2 根节点注册 `ChipCallable`，L3 至 L6 根节点用 `entry = worker.register(fn, kind="orch")` 注册 Python 编排。按层级构造的 Worker 也使用这个根编排入口。直接传入函数、仅授权子节点的句柄、其他实例的句柄或已注销的句柄，都会被拒绝。子节点引用只管理注册，任务由父编排提交。

要让同一个编排在两层运行，可以用 `l4.register(fn, children=[l4.topology, l4.child("decode")])` 同时选中根节点和 decode。根节点直接调用原函数，L3 按名称导入。即使两个节点在同一台机器上，这种混合选择也要求函数可导入。

`run(...)` 等价于 `submit(...).wait()`。L3 至 L6 的 `submit()` 在返回前完成构图，构图错误会直接抛出。每次提交返回独立的 `RunHandle`，调用 `wait()` 等待执行完成并取得错误。同一份程序注册可以重复使用，等所有使用它的运行退役后再注销。

## 向下级编排传递程序

`TaskArgs.add_handle(h)` 按添加顺序放入一个程序句柄。编排函数用 `args.handle(i)` 按下标取回，句柄、标量和张量各自从 0 编号。提交接口的第一个参数决定本次执行的程序。L2 和 SubWorker 的任务参数只能包含数据。

根节点先检查句柄是否属于自己的树。每向下传递一层，接收方只能使用原授权范围与本次目标子树的交集。交集为空时，发送方拒绝提交，并在报错中给出目标子节点的逻辑 Worker ID。组发时先检查所有成员，再整组提交。接收方可在该范围内继续转交，不能注销借用的句柄。借用随本次编排结束而失效，原注册需保留到运行退役。

下面先让 `dispatch_l3` 作为独立 L3 的根编排运行，再让它在 L4 下的 prefill（Worker 0）执行。两次运行的 L3 都用 `handle(0)` 读取芯片句柄，用 `scalar(0)` 读取 42，提交给接收一个标量的 `kernel`。

```python
# programs.py
from simpler.task_interface import TaskArgs


def dispatch_l3(orch, args, config):
    program = args.handle(0)
    data = TaskArgs()
    data.add_scalar(args.scalar(0))
    orch.submit_next_level(program, data, config, worker=0)
```

在应用中，L4 根编排用闭包引用两个句柄。L3 通过 `TaskArgs` 接收芯片句柄和标量。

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

使用 `Worker(level=...)` 和 `add_worker()` 挂载本地子节点时，派生进程前取得的注册同时标识子节点实例和当时的那份引用。派生后在应用进程中向原来的子 Worker 对象追加注册，只对该对象生效。每个程序在线上传递一个 32 字节的引用。[Direct MPI 示例](../../../examples/workers/l4/vector_add_mpi_direct_l3/main.py) 通过同一套参数接口向远端编排传递程序。

## 等待任务退役后再注销

整次提交通过 Python 校验后，运行才开始持有所用程序。组发中有一个成员未通过校验，整组都不会占用程序。进入原生提交后，即使调用抛出异常，也可能已有任务发出，需要等运行退役。提前注销最后一份引用会抛出 `RuntimeError`，原句柄仍然有效。

直接 L2 的预备提交也保留所用程序。使用 `Worker(spec)` 时，运行按句柄保留作为任务入口或参数传入的注册。只向 prefill 提交任务时，仍可注销本次运行未使用的 decode 注册。

使用 `Worker(level=...)` 时，向带设备的调度子节点提交编排会保留该子节点从父节点继承的芯片程序。向带 SubWorker 的 Direct MPI L3 提交编排时，还会保留下发给它的、未指定 `workers` 的 Python 函数。只指定父节点直属 SubWorker 的函数不受这次编排影响。

下面的 `worker` 是已经启动的 L3，编号为 `0` 的芯片子节点可以执行 `kernel`，`args` 是与内核匹配的 `TaskArgs`。

```python
handle = worker.register(kernel)
entry = worker.register(
    lambda orch, args, cfg: orch.submit_next_level(handle, args, cfg, worker=0),
    kind="orch",
)
run = worker.submit(entry, args)
run.wait()
worker.unregister(entry)
worker.unregister(handle)
fresh = worker.register(kernel)
```

Worker 启动后，同一摘要的注册和注销按顺序完成。排队任务仍在使用程序时，尚未完成的重复注册不能替代最后一份有效引用。本地 Python 程序正在注销时，同一程序的注册会抛出 `REGISTER_TOMBSTONE_ACTIVE`，同时发起的另一次注销会抛出 `UNREGISTER_TOMBSTONE_ACTIVE`。可以等本次注销完成后重试。最后一份引用成功释放后可以在原会话重载，旧句柄不会恢复有效。

## 回滚与隔离

部分安装失败时不返回句柄。使用 `Worker(spec)` 时，Direct MPI 通过 `WORKER_SUBTREE` 向调度子节点下发注册，每次下发都有独立的引用。直连 L2 使用 `REMOTE_CHIP_WORKER`。使用 `Worker(level=4)` 时，L3 通过 `INNER_L3_WORKER` 持有父节点的芯片注册。

每个父节点先准备本次需要新安装的所有 MPI 注册项，全部准备成功后才开始提交。回滚时，父节点向仅执行过准备的调度子节点发送 `ABORT`，向已尝试提交的调度子节点发送 `UNREGISTER`，包括提交回复丢失的节点。子节点只释放为父节点取得的引用。如果下级回滚未确认，子节点按本次子树引用记录失败，即使没有取得句柄也要在注销时向上报告。直连 L2 只扣减已确认提交的引用，提交结果不明时封锁该摘要，避免误删原有引用。

回滚诊断会列出所有未确认清理的目标。即使在等待隔离时收到中断，父节点也会先封锁该摘要、隔离受影响的调度子树并尝试释放其余目标，再将中断传给调用者。

例如，L4 管理 prefill 和 decode 两棵 L3 子树。注销时 prefill 释放成功，decode 的一个 L2 未确认。此时 L4 发出警告，旧句柄失效，本会话拒绝再次注册该程序，也拒绝向 decode 单发和包含 decode 的组发。其他有效句柄仍可向 prefill 提交。关闭并重建会话即可恢复，已经确认的释放不会再扣减一次。

如果父节点在准备参数期间发现目标已被隔离，就会拒绝整次提交。如果任务已通过最终检查，父节点会等本次原生提交调用结束后再标记该目标不可用。

[英文注册协议](../../callable-identity-registration.md#registry-contract)
