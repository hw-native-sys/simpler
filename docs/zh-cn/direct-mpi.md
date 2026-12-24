# Worker 的本地执行与 Direct MPI 部署

[English](../direct-mpi.md)

用 [WorkerSpec 声明的树](worker-topology.md)在各层使用同一种传输方式。给 `Worker(spec)` 传入 `transport="mailbox"` 或 `"mpi"` 可显式选择后端，`"auto"` 会为跨机树选择 MPI。下面的示例使用按层级构造 Worker 的方式。

- **本地 Mailbox** 用共享内存连接同一台机器上由父进程 fork 出来的子进程。L4 及以上的父节点在初始化前调用 `add_worker()` 组装本地树。
- **Direct MPI** 把子节点部署成 MPI 进程，支持单机和多机。只有一个 L3 调度器时，用 `device_ids` 和 `device_ips` 为每个 L2 指定设备和主机。需要多个 L3 调度器时，用 L4 的 `deployment` 一次声明所有子节点。和控制器同机的 L3 也写在部署中，同一个 L4 不能再调用 `add_worker()`。

接入显式 MPI 拓扑时，注册程序的 `workers=` 和任务提交的目标都使用子节点的 `logical_id`。例如，槽位 0、1 的逻辑 ID 分别为 1、0 时，`worker=0` 选中第二个节点。要继续选中第一个节点，传入 `worker=1` 或对应的拓扑节点。省略 `logical_id` 时，默认使用执行进程的 `worker_id`。

## 组装本地树

`add_worker()` 接收尚未初始化的子 Worker，返回用于定向提交的编号。父节点调用 `init()` 后，子进程负责初始化自己的 L3 和下一级设备。

```python
from simpler import Worker

with Worker(level=4) as parent:
    child = Worker(level=3, platform="a2a3sim", runtime="tensormap_and_ringbuffer",
                   device_ids=[0], l2_transport="mailbox")
    worker_id = parent.add_worker(child)
    parent.init()
```

## 在两台机器上各部署一个 L3

`deployment` 描述整棵树。`controller_host` 指向应用进程所在的机器，`children` 的下标是 L4 看到的子节点编号。省略某个 L3 的 `host` 时，它跟控制器在同一台机器上。设备号只在各自的主机上有意义。

```text
L4 应用进程 @ 192.0.2.10
|-- L3 worker 0 @ 192.0.2.10
|   `-- L2 worker 0 @ 192.0.2.10 device 0
`-- L3 worker 1 @ 192.0.2.20
    `-- L2 worker 0 @ 192.0.2.20 device 0
```

将示例中的地址换成两台机器之间可达的 IPv4 地址。`RemoteCallable` 用模块名和函数名指定各个 L3 进程可以导入的 Python 编排函数。应用提供 `my_app:dispatch` 需要的 `TaskArgs` 作为 `args`。L4 用 `entry` 在本地执行 `route`，再用 `handle` 向 L3 提交任务。

```python
from simpler import Worker
from simpler.worker import RemoteCallable

deployment = {
    "controller_host": "192.0.2.10",
    "children": [
        {"device_ids": [0]},
        {"host": "192.0.2.20", "device_ids": [0]},
    ],
}
with Worker(level=4, deployment=deployment, platform="a2a3sim") as worker:
    handle = worker.register(RemoteCallable("my_app:dispatch"), workers=[0, 1])

    def route(orch, args, cfg):
        orch.submit_next_level(handle, args, cfg, worker=1)

    entry = worker.register(route, kind="orch")
    worker.init()
    worker.run(entry, args)
```

在 `worker.run()` 执行的编排函数里，`orch.submit_next_level(handle, args, cfg, worker=1)` 会选中第二台机器上的 L3。它执行 `my_app:dispatch` 时，自己的 L2 编号仍为 0。MPI 启动器可以按主机重排进程，提交任务时始终使用父节点下的逻辑编号。

## 启动、数据传递与关闭

自动部署要求 Linux，两台机器都要安装[匹配的 MPICH、mpi4py 和原生扩展](../developer-guide.md#building-with-mpi)。使用 SSH 启动时，先确认控制器能免交互登录对端。两台机器的工作目录可以不同。将 `mpi_python_executable` 设为两端相同的绝对路径，各自的启动脚本切换到本机代码目录并调用本机解释器。

应用主线程调用第一个 MPI Worker 的 `init()`。Supervisor 启动执行进程并等待就绪，应用进程作为 rank 0 继续运行。启动和清理报告需要各主机能连接控制器的监听地址。任务和控制请求通过 [MPI 协议](../direct-mpi/protocol.md) 传输。心跳超时可能触发协调退出。

`close()` 停止接收新任务，等待在途任务结束，再关闭各进程。由 Worker 启动时，每个执行进程都要确认收到关闭命令，所有 rank 都要确认清理成功。缺少最终报告或清理失败时，即使启动器正常退出，`close()` 也会报错。如果 Supervisor 在关闭期间以非零状态退出，即使本地 MPI 已成功断开，也要先检查各 rank 的清理报告并重启应用，才能再次启动 MPI Worker。

- 同机 Host 张量通过文件描述符共享映射。跨机传递连续视图时，调度器在依赖满足后发送输入，成功完成后回写输出。设备常驻数据可使用[设备缓冲区或通信域](../direct-mpi/buffers.md)。
- Direct MPI 的 `copy_to` 和 `copy_from` 要求 Host 缓冲区与设备分配来自同一个 Worker。即使两棵树的芯片和缓冲区编号相同，也不能混用句柄。最后一次使用结束后，由创建者用原句柄调用 `release_buffer` 释放 Host 缓冲区。
- 单发和组发都会检查实际目标是否能执行该程序并使用对应的张量。组发中任一成员检查失败，整组都不会提交。
- 提交 NEXT_LEVEL 或 SUB 任务时，Worker 先检查远端句柄，再绑定整组 Host 参数。绑定失败时，只释放本次提交新增的映射，包括前面成员新增的映射。调用原生调度器前，Worker 将映射和远端引用交给 Run。此后即使原生提交报错，也由 Run 统一清理。若无法确认任务已经结束，资源会保留到 Worker 树关闭。
- 设备间访问对端窗口需要[通信域](../comm-domain.md)。用 `args.add_domain_context(domain, rank)` 传递域和域内编号，由目标 L2 解析本地设备上下文。
- A2/A3、A5 及其模拟器的 Direct MPI 均支持 `tensormap_and_ringbuffer` 和 `host_build_graph`。独立的 A5 和 A5Sim L3 默认使用 mailbox，可通过 `l2_transport="mpi"` 启用 Direct MPI。默认后端及 CPU SubWorker 放置方式见 [Python API](../user/reference/python-api.md#l4-direct-mpi-deployment)。

独立 L3 和 L4 使用 Direct MPI 时，可以省略 `comm_profile`。显式指定时，A5 真机须使用 `"a5-fabric-v1"`，A5Sim 须使用 `"sim"`。配置不匹配会在构造 Worker 时直接报错。L4 从子节点推导平台时也会检查。

同一超节点内的 A5 真机通过 Fabric V2 映射[全局通信域](../comm-domain.md)的显存窗口。本机 mailbox 通信域仍使用 IPC 映射对端窗口。全局域正常释放和建域失败回滚都要先解除对端映射，所有参与方确认后才能释放本地窗口。未确认的窗口会保留，禁止直接复用或重复释放。

## 让指定的 L3 持有远端 Buffer

L4 可以用 `remote_malloc(worker=...)` 让指定的 L3 在本机分配 Host 内存，跨多次 `run()` 复用。即使 L3 没有 L2 设备，也可以分配。L4 可以位于另一台机器上，通过 `remote_copy_to()` 写入、`remote_copy_from()` 读回。复制操作只接受原始分配句柄。

如果两个 L3 位于同一台机器并共享 POSIX 共享内存命名空间，L4 还可以把一个 L3 持有的窗口导入另一个 L3。下面的例子假设 `l4` 已初始化，两个 L3 分别为 `prefill`（逻辑 ID 25）和 `decode`（逻辑 ID 7）。在 `decode` 上注册可导入的 Python 函数 `read_float`，用它从窗口读取一个浮点数。

```python
import ctypes

from simpler.task_interface import DataType, RemoteTensorRef, TaskArgs, TensorArgType

reader = l4.child("decode").register(read_float, kind="orch")
buf = l4.remote_malloc(worker=l4.topology["prefill"], nbytes=4096)
try:
    l4.remote_copy_to(buf, ctypes.c_float(42), 4, offset=2052)
    window = l4.remote_export(buf, offset=2048, nbytes=2048, access="read")
    peer = l4.remote_import(window, worker=l4.topology["decode"])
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

芯片任务会为每个 H2D 参数单独创建设备副本。两个 H2D 视图只有在都只读时才允许重叠。即使分别导入了两个窗口，提交时也会按原始分配中的字节范围检查重叠。

在 L3 上，`args.tensor(0).buffer` 的长度为 2048 字节，从偏移 0 重新切片对应原始分配的第 2048 字节。重新切片和向下转发时仍遵守导入时的权限。创建超出窗口的视图，或把只读张量作为 `INOUT` 参数传递，都会触发 `ValueError`。

`RemoteTensorRef` 默认根据 `shape` 和 `dtype` 计算字节数。显式指定的 `nbytes` 可以更大，但范围必须落在句柄内。如果字节数不足以容纳视图，构造时就会抛出 `ValueError`。

每个句柄只在创建它的父 Worker 和原 MPI 会话中有效。父 Worker 会核对分配 ID、代次、所有者、使用者、窗口范围和访问权限。调用 `remote_free()` 后，原始句柄失效，已有导入仍可使用。`remote_release_import()` 只解除指定的导入。所有导入和在途任务都释放引用后，分配者才回收底层存储。

如果父 Worker 无法确认导入结果，它会保留对原始分配的引用并停止接受新任务。此时应关闭整棵 Worker 树，再创建新会话。

## 示例

- [双机向量加法](../../examples/workers/l4/vector_add_mixed_l3/README.md) 在两个 L3 上都使用 Host 张量。
- [跨机 TLOAD](../../examples/workers/l4/global_tload_mixed_l3/README.md) 在两棵 L3 子树之间建立通信域。
- [Supervisor 启动](../../examples/workers/l4/vector_add_mpi_direct_l3/README.md) 在两个 L3 上分别分配和读写远端 Buffer，检查计算结果及各进程的清理报告。
