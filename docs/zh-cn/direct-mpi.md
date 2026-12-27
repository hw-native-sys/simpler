# Worker 的本地执行与 Direct MPI 部署

[English](../direct-mpi.md)

应用在根节点所在的主机上用 [WorkerSpec](worker-topology.md) 声明整棵树，给根 Worker 设置运行配置，在应用进程中通过根 Worker 或[子节点引用](design/callable-identity-registration.md)注册程序，再调用一次 `Worker.init()` 完成启动。整棵树的父子边使用同一种传输方式。

- **本地 Mailbox** 通过共享内存连接同机的子进程。
- **Direct MPI** 给每个非根节点分配一个 MPI rank。跨机树只支持 Direct MPI，默认的 `transport="auto"` 会自动选择它。跨机时显式设置 `"mailbox"` 会报错。

## 组装本地树

L3 继承 L4 的主机地址，L2 使用该主机的 0 号设备。将 `transport` 设为 `"mpi"` 即可让同一份声明使用 Direct MPI。

```python
from simpler import Worker, WorkerSpec

l3 = WorkerSpec(3, children=[WorkerSpec(2, device_id=0)])
pod = WorkerSpec(4, children=[l3])
with Worker(pod, platform="a2a3sim", transport="mailbox") as worker:
    worker.init()
```

## 在两台机器上各部署一个 L3

在第一台主机上启动 Python 应用。将图中的两个地址替换为两台主机互通的 IPv4 地址。每个 L3 都使用所在主机的 0 号设备。

```text
L4 @ 192.0.2.10
|-- L3 name=l3_a id=0 @ 192.0.2.10
|   `-- L2 id=0 device=0
`-- L3 name=l3_b id=1 @ 192.0.2.20
    `-- L2 id=0 device=0
```

两台机器都要能导入 `my_app.dispatch(orch, args, cfg)`。示例假定这个函数接受空的任务参数。L4 向两个 L3 注册同一份编排，再按名称向 `l3_b` 定向提交。逻辑 ID 由父节点下的声明决定，MPI 启动时的 rank 分配不会改变它。

```python
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs

pod = WorkerSpec(4, host="192.0.2.10", children=[
    WorkerSpec(3, name="l3_a", children=[WorkerSpec(2, device_id=0)]),
    WorkerSpec(3, name="l3_b", host="192.0.2.20", children=[WorkerSpec(2, device_id=0)]),
])

with Worker(pod, platform="a2a3sim") as worker:
    dispatch = worker.register("my_app:dispatch", kind="orch", level=3)

    def route(orch, args, cfg):
        orch.submit_next_level(dispatch, args, cfg, worker=orch.topology["l3_b"])

    entry = worker.register(route, kind="orch")
    worker.init()
    worker.run(entry, TaskArgs())
```

## 启动、数据传递与关闭

只在根主机上启动一次应用。Direct MPI 要求使用 Linux，所有主机安装[匹配的 MPICH、mpi4py 和原生扩展](../developer-guide.md#building-with-mpi)，并在 `PATH` 中提供 MPICH 的 `mpirun`。首次调用 MPI Worker 的 `init()` 要在应用主线程上进行。使用 SSH 时，根主机需要能免交互登录对端，各主机需要能连接根主机的启动和清理监听地址。

各主机的工作目录可以不同。在根 Worker 上将 `mpi_python_executable` 设为各主机相同的绝对路径，启动脚本在各自的主机上切换到本机代码目录并调用本机解释器。执行编排的调度节点都需要能导入对应的 Python 模块。

应用进程持有 rank 0。根 Worker 统一解析拓扑、编号和配置，内部 Supervisor 通过 MPICH 启动所有非根节点，包括同机子节点。各 rank 根据分配到的拓扑初始化本进程的资源。以上面的双机树为例，启动顺序如下。

```text
Application              Supervisor             L3, L2 ranks
Worker(pod)
register(...)            (programs pending in application)
init()  ----------------> mpirun --------------> validate placement
                          <--------------------- ready
        <---------------- prepared
join as rank 0 <-------------------------------> join as executor ranks
                          allow initialization -> prepare child routes
publish registrations -------------------------> install on selected targets
init() returns <-------------------------------- acknowledge
```

如果调度节点在加入 MPI 前需要加载 Python 模块或准备进程资源，可以在根 Worker 上设置 `startup_artifacts` 或 `startup_hook`。Supervisor 读取归档，所有非根调度节点在报告就绪前安装同一组归档，再各自调用一次钩子。根、L2 和 SubWorker 跳过这一步。例如，在两个 L3 都能导入的模块里定义 `my_app.prepare`。

```python
# my_app.py
def prepare(context):
    stage = context.inner_worker.topology
    print(context.parameters["job"], stage.name, context.rank)
```

```python
from simpler.startup_preparation import NodeStartupHook

hook = NodeStartupHook("my_app:prepare", {"job": "demo"})
with Worker(pod, platform="a2a3sim", startup_hook=hook) as worker:
    dispatch = worker.register("my_app:dispatch", kind="orch", level=3)
    worker.init()
```

`context.rank` 是调度节点在父节点下的逻辑 ID，`context.artifact_roots` 将归档摘要映射到安装目录。钩子可以返回带 `close()` 的资源对象。执行进程确认 Worker 已完成清理后，才会关闭该对象。程序由应用进程调用 `register()` 统一登记，启动时和运行时都使用相同的 [MPI 控制协议](../direct-mpi/protocol.md#control-payload)逐层下发。

`close()` 停止接收新任务，等待在途任务结束，再关闭各进程。每个执行进程都要确认收到关闭命令，所有 rank 都要确认清理成功。缺少最终报告或清理失败时，即使启动器正常退出，`close()` 也会报错。如果 Supervisor 在关闭期间以非零状态退出，即使本地 MPI 已成功断开，也要先检查各 rank 的清理报告并重启应用，才能再次启动 MPI Worker。

- 同机 Host 张量通过文件描述符共享映射。跨机传递连续视图时，调度器在依赖满足后发送输入，成功完成后回写输出。设备常驻数据可使用[设备缓冲区或通信域](../direct-mpi/buffers.md)。
- Direct MPI 的 `copy_to` 和 `copy_from` 要求 Host 缓冲区与设备分配来自同一个 Worker。即使两棵树的芯片和缓冲区编号相同，也不能混用句柄。最后一次使用结束后，由创建者用原句柄调用 `release_buffer` 释放 Host 缓冲区。
- 单发和组发都会检查实际目标是否能执行该程序并使用对应的张量。组发中任一成员检查失败，整组都不会提交。
- 提交 NEXT_LEVEL 或 SUB 任务时，Worker 先检查远端句柄，再绑定整组 Host 参数。绑定失败时，只释放本次提交新增的映射，包括前面成员新增的映射。调用原生调度器前，Worker 将映射和远端引用交给 Run。此后即使原生提交报错，也由 Run 统一清理。若无法确认任务已经结束，资源会保留到 Worker 树关闭。
- 设备间访问对端窗口需要[通信域](../comm-domain.md)。用 `args.add_domain_context(domain, rank)` 传递域和域内编号，由目标 L2 解析本地设备上下文。
- A2/A3、A5 及其模拟器的 Direct MPI 均支持 `tensormap_and_ringbuffer` 和 `host_build_graph`。独立的 A5 和 A5Sim L3 默认使用 mailbox，可通过 `transport="mpi"` 启用 Direct MPI。默认后端及 CPU SubWorker 放置方式见 [Worker 拓扑](worker-topology.md)。

使用 Direct MPI 时，可以省略 `comm_profile`。显式指定时，A5 真机须使用 `"a5-fabric-v1"`，A5Sim 须使用 `"sim"`。配置不匹配会在构造 Worker 时直接报错。

同一超节点内的 A5 真机通过 Fabric V2 映射[全局通信域](../comm-domain.md)的显存窗口。本机 mailbox 通信域仍使用 IPC 映射对端窗口。全局域正常释放和建域失败回滚都要先解除对端映射，所有参与方确认后才能释放本地窗口。未确认的窗口会保留，禁止直接复用或重复释放。

## 让指定的 L3 持有远端 Buffer

L4 可以用 `remote_malloc(worker=...)` 让指定的 L3 在本机分配 Host 内存，跨多次 `run()` 复用。即使 L3 没有 L2 设备，也可以分配。L4 可以位于另一台机器上，通过 `remote_copy_to()` 写入、`remote_copy_from()` 读回。复制操作只接受原始分配句柄。

如果两个 L3 位于同一台机器并共享 POSIX 共享内存命名空间，L4 还可以把一个 L3 持有的窗口导入另一个 L3。下面的例子假设 `l4` 已初始化，两个 L3 分别为 `l3_a`（逻辑 ID 25）和 `l3_b`（逻辑 ID 7）。在 `l3_b` 上注册可导入的 Python 函数 `read_float`，用它从窗口读取一个浮点数。

```python
import ctypes

from simpler.task_interface import DataType, RemoteTensorRef, TaskArgs, TensorArgType

reader = l4.child("l3_b").register(read_float, kind="orch")
buf = l4.remote_malloc(worker=l4.topology["l3_a"], nbytes=4096)
try:
    l4.remote_copy_to(buf, ctypes.c_float(42), 4, offset=2052)
    window = l4.remote_export(buf, offset=2048, nbytes=2048, access="read")
    peer = l4.remote_import(window, worker=l4.topology["l3_b"])
    try:
        assert (peer.worker_id, peer.owner_worker_id) == (7, 25)
        args = TaskArgs()
        view = RemoteTensorRef(peer, offset=4, shape=(1,), dtype=DataType.FLOAT32)
        args.add_tensor(view, TensorArgType.INPUT)

        def submit(orch, _args, cfg):
            orch.submit_next_level(reader, args, cfg, worker=peer.worker_id)

        entry = l4.register(submit, kind="orch")
        l4.run(entry)
        l4.run(entry)
    finally:
        l4.remote_release_import(peer)
finally:
    l4.remote_free(buf)
```

`view` 从窗口起点偏移 4 字节，对应原始分配的第 2052 字节（从 0 计数）。两个偏移都要按元素大小对齐。调度器按原始分配和绝对偏移判断不同窗口是否重叠。导入者按名称映射窗口，只有分配者 25 负责删除共享内存对象。普通 Host 任务参数仍通过文件描述符共享。更多示例见[远端 Buffer 使用指南](../direct-mpi/buffers.md#resident-remote-buffers)。

L3 将同一分配的多个窗口转给同一个 MPI SubWorker 任务时，重叠部分共享暂存空间。回调通过一个窗口写入后，能立即从另一个可读窗口看到对应字节的变化。各窗口仍保留自己的边界和访问权限。

每个远端张量描述符都携带调用方声明的[读写方向](../user/reference/python-api.md#tensor-argument-directions)和传输方式。纯覆盖使用 `OUTPUT_EXISTING`，需要旧值且可能写回时使用 `INOUT`。若 CHIP 签名声明了该位置的方向，两者必须一致。`no_dep=True` 只跳过当前调度器的自动依赖推导，仍需校验权限。

芯片任务会为每个 H2D 参数单独创建设备副本。两个 H2D 视图只有在都只读时才允许重叠。即使分别导入了两个窗口，提交时也会按原始分配中的字节范围检查重叠。

在 L3 上，`args.tensor(0).buffer` 的长度为 2048 字节，从偏移 0 重新切片对应原始分配的第 2048 字节。重新切片和向下转发时仍遵守导入时的权限。创建超出窗口的视图，或把只读张量作为 `INOUT` 参数传递，都会触发 `ValueError`。

`RemoteTensorRef` 默认根据 `shape` 和 `dtype` 计算字节数。显式指定的 `nbytes` 可以更大，但范围必须落在句柄内。如果字节数不足以容纳视图，构造时就会抛出 `ValueError`。

每个句柄只在创建它的父 Worker 和原 MPI 会话中有效。父 Worker 会核对分配 ID、代次、所有者、使用者、窗口范围和访问权限。调用 `remote_free()` 后，原始句柄失效，已有导入仍可使用。`remote_release_import()` 只解除指定的导入。所有导入和在途任务都释放引用后，分配者才回收底层存储。

如果父 Worker 无法确认导入结果，它会保留对原始分配的引用并停止接受新任务。此时应关闭整棵 Worker 树，再创建新会话。

## 示例

- [双机向量加法](../../examples/workers/l4/vector_add_mixed_l3/README.md) 在两个 L3 上都使用 Host 张量。
- [跨机 TLOAD](../../examples/workers/l4/global_tload_mixed_l3/README.md) 在两棵 L3 子树之间建立通信域。
- [双机 Vector Add](../../examples/workers/l4/vector_add_mpi_direct_l3/README.md) 在两个 L3 上分别分配和读写远端 Buffer，检查计算结果及各进程的清理报告。
