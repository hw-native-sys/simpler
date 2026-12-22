# 嵌套 Worker 的程序注册与注销

`Worker.register()` 每次返回一个独立的 `CallableHandle`，由取得它的 Worker 注销。程序摘要标识可复用的程序内容，句柄标识这次注册的使用权。多次注册相同程序可以共用设备上的可执行资源，每个句柄仍需单独注销。

## 父子分别注册同一个芯片程序

Local Mailbox 和 Direct MPI 使用相同的归属规则。父节点为每棵包含设备的直接子树持有一份芯片程序引用。相同摘要的多次父级注册共享这一份引用，最后一次注销才归还它。子树自行注册的引用独立保留。纯 CPU 分支跳过芯片注册。

以下示例假设 `child` 是已配置设备的 L3 Worker，`kernel` 是匹配其平台和运行时的 `ChipCallable`。

```python
local = child.register(kernel)
with Worker(level=4) as parent:
    parent.add_worker(child)
    first = parent.register(kernel)
    parent.init()
    second = parent.register(kernel)
    parent.unregister(first)
    parent.unregister(second)
    # L3 编排仍可用 local 提交到设备
    replacement = parent.register(kernel)
    parent.unregister(replacement)
```

`init()` 前注册的程序随子树启动一起安装。Local Mailbox 在派生的子进程内取得父节点的引用，再启动下一级。此后在父进程原有的 `child` 对象上新注册的句柄只属于原对象。运行中注册须等所选目标全部确认，才会返回可用句柄。

## 等待任务退役后再注销

整次提交通过 Python 校验后，运行才开始持有所用程序。组发中有一个成员未通过校验，整组都不会占用程序。进入原生提交后，即使调用抛出异常，也可能已有任务发出，需要等运行退役。提前注销最后一份引用会抛出 `RuntimeError`，原句柄仍然有效。

向带设备的调度子节点提交编排时，运行会保留该子节点从父节点继承的所有芯片程序。向带 SubWorker 的 Direct MPI L3 提交编排时，运行还会保留下发给它的、未指定 `workers` 的 Python 函数。只指定父节点直属 SubWorker 的函数不受这次编排影响。直接 L2 的预备提交也保留所用程序。

下面的 `worker` 是已经启动的 L3，编号为 `0` 的芯片子节点可以执行 `kernel`，`args` 是与内核匹配的 `TaskArgs`。

```python
handle = worker.register(kernel)
run = worker.submit(lambda orch, args, cfg: orch.submit_next_level(handle, args, cfg, worker=0), args)
run.wait()
worker.unregister(handle)
fresh = worker.register(kernel)
```

Worker 启动后，同一摘要的注册和注销按顺序完成。排队任务仍在使用程序时，尚未完成的重复注册不能替代最后一份有效引用。本地 Python 程序正在注销时，同一程序的注册会抛出 `REGISTER_TOMBSTONE_ACTIVE`，同时发起的另一次注销会抛出 `UNREGISTER_TOMBSTONE_ACTIVE`。可以等本次注销完成后重试。最后一份引用成功释放后可以在原会话重载，旧句柄不会恢复有效。

## 回滚与隔离

部分安装失败时不返回句柄。Direct MPI 的 L4 向仅执行过准备的子节点发送 `ABORT`，向已尝试提交的 L3 发送 `UNREGISTER`，包括提交回复丢失的 L3。每个 L3 只释放为父节点取得的引用，未取得句柄也要上报自身回滚是否完成。直连 L2 只扣减已确认提交的引用，提交结果不明时封锁该摘要，避免误删原有引用。

回滚诊断会列出所有未确认清理的目标。即使在等待隔离时收到中断，父节点也会先封锁该摘要、隔离受影响的调度子树并尝试释放其余目标，再将中断传给调用者。

例如，L4 管理 prefill 和 decode 两棵 L3 子树。注销时 prefill 释放成功，decode 的一个 L2 未确认。此时 L4 发出警告，旧句柄失效，本会话拒绝再次注册该程序，也拒绝向 decode 单发和包含 decode 的组发。其他有效句柄仍可向 prefill 提交。关闭并重建会话即可恢复，已经确认的释放不会再扣减一次。

如果父节点在准备参数期间发现目标已被隔离，就会拒绝整次提交。如果任务已通过最终检查，父节点会等本次原生提交调用结束后再标记该目标不可用。

[英文注册协议](../../callable-identity-registration.md#registry-contract)
