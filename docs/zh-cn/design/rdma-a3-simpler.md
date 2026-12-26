# A3 通用 RDMA 后端：设计与接口

本文约定 simpler 的 A3 RDMA 资源、SDK 调用、AIV 提交和 AICPU 完成路径。在 `platform="a2a3"` 上，`tensormap_and_ringbuffer`（TMR）和 `host_build_graph`（HBG）支持同机双 rank L3 的 Device 窗口和连续字节 PUT/GET。lib/PyPTO、跨机、L4 建域、Host DDR 窗口、通知及任意 Tensor 自动注册不在本后端范围。

实现依赖 PTO 的 `IN_DIE` 自动建链及公开 Host-safe 队列布局，来源为 [PTO-ISA PR 2155](https://gitcode.com/cann/pto-isa/pull/2155/diffs)。A5 [PR 2157](https://github.com/hw-native-sys/simpler/pull/2157) 仅供接入模式参考；A3 不解析 A5 HNS1825 CQE。PTO 升级必须独立验证现有 A3/A5 和 Grid 调用，合入 main 后再更新本特性基线。构建只使用 `pto_isa.pin` 指定的完整提交，不能将不同分支的头文件混装。

构建、模拟、实机记录及待验收项统一跟踪于 [#3311](https://github.com/hw-native-sys/simpler/issues/3311) 与 [#3335](https://github.com/hw-native-sys/simpler/issues/3335)，不在设计中保存逐次运行历史。

## 1. 调用流程与数据路径

```text
TMR L3 场景声明每个 rank 执行的 ChipCallable
  框架编译 AICPU 编排与 AIV 内核 → Worker.register → Worker.init
entry = worker.register(rdma_host_orchestration, kind="orch")
worker.run(entry, ...)
  HostOrchestrator.get_or_allocate_domain / allocate_domain
    Worker._allocate_domain → 原生 comm_alloc_domain_windows
      domain_alloc_via_rdma
        端口协调 → ACL 分配本地 HBM 窗口
        domain_host_all_gather → 交换成员 IP / 物理设备 ID / 窗口地址
        PtoCommGetWorkspaceSize → ACL 分配 workspace
        CreateWorkspace(RDMA) → HCCP MR / AI QP 建链
        检查 RdmaInfo → 上传 simpler CommContext（本地窗口 + workspace）
        成员 ready 交换成功后发布域
  worker_id = domain.member(rank).local_worker_id
  args.add_domain_context(domain, rank) → 目标 L2 解析本地 context
  orch.submit_next_level(芯片任务，四个命名窗口张量、域 context、peer，worker=worker_id)
    AicpuExecutor → aicpu_orchestration_entry
      rt_submit_aiv_task → AIV kernel_entry
        RdmaTput / RdmaTget → send_request_entry
          BuildAsyncSession<RDMA> → try_submit_in_die → StageWqe（PUT/GET opcode）
          writer：reserve → commit → finish → publish；未提交为 SubmitState::BUSY
    AICPU AsyncWaitList
      completion type 5 → poll_completion → CQ 成功前缀
      AIV FIN + 全部传输成功 → TaskId 完成 → 释放后继依赖
所有业务阶段结束 → domain.release → provider 销毁 → 外部 GM 释放
```

TMR 示例的 Host 编排 `rdma_host_orchestration()` 创建或复用双卡域，给每个 rank 下发一个芯片任务。TMR 在 AICPU 上编排芯片任务，HBG 在 Host 上构图。两者都由 AIV 内核构造并提交实际传输请求。

业务数据走 `本 rank NPU HBM ↔ A3 板载 RoCE ↔ 对端 NPU HBM`。Host 文件交换仅传连接记录，不代理 payload。远端 VA 是 RDMA MR 寻址信息，不是本地映射，不能对它直接执行普通 load/store。

## 2. SDK、配置与 Host 接口

### 复用的公开接口

| 接口 | 功能与约束 |
| ---- | ---------- |
| `KernelCompiler.compile_orchestration/compile_incore` | 编译普通 AICPU/AIV 产物；缓存包含源码、PTO revision、架构、工具链和特性配置 |
| `CoreCallable.build / ChipCallable.build` | 框架用它们将场景声明的 AIV 内核和 AICPU 编排装配成可注册的芯片任务 |
| `Worker.register / init / run / close` | 注册、启动、提交与收尾，沿用现有执行与错误协议 |
| `HostOrchestrator.allocate_domain` | 每次创建独立的域及资源，公开签名不变 |
| `HostOrchestrator.get_or_allocate_domain` | 按名字和完整不可变配置复用域；配置不匹配报错，不静默重建 |
| `args.add_domain_context(domain, rank)` | Direct MPI 按域内 rank 绑定 context，提交时由目标 L2 解析。mailbox 也支持此方式 |
| `domain.device_context(worker_id, workspace_engines=("rdma",))` | 本地 mailbox 可按 Worker ID 显式检查 RDMA 引擎并取得 GM context |
| `orch.submit_next_level` | 以普通任务参数及依赖提交已注册的 callable |
| `domain.release` | 在本地任务及远端业务阶段均静默后集体释放 |

[用户 AIV 内核](../../../examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo/kernels/aiv/rdma_transfer.cpp) 从本域 `CommContext` 取一次 RDMA workspace 和本地 rank。A3、A5 都用 `RdmaPeerTensor(slot, workspace, peer_rank, local_rank)` 取得对端注册窗口中对应槽位的张量，并通过[公共接口](../../../src/common/platform_comm/async/backends/rdma/request.h)构造请求。

```cpp
if (!send_request_entry(async, RdmaTput(peer_dst, local_src, scratch, workspace, peer_rank, local_rank)) ||
    !send_request_entry(async, RdmaTget(local_dst, peer_src, scratch, workspace, peer_rank, local_rank))) {
    simpler::rdma::fail_request(async);
    return;
}
```

第六个参数是本地 rank，可选的第七个参数是同步事件 ID，默认为 0。普通张量请求使用 QP 0。A3 的 IN_DIE 后端检查本次请求的 rank、张量布局和两端注册范围。两个张量须为元素类型和布局相同的一维紧凑 PTO 张量，传输字节数由源张量决定，目的张量容量可以更大。[独立 PUT/GET builtin](../../../src/a2a3/runtime/tensormap_and_ringbuffer/builtins/rdma) 通过下文的六标量 ABI 选择 QP。

基础用例使用两张卡和一个 QP。自动构造和复用模式分别执行相同的 256 B PUT 和 GET。每个 rank 检查每次提交新增一条完成记录，记录的队列号为 `peer_rank * qpNum`，`backend_cookie` 指向本域 workspace。两张卡都完成后，Host 读取本地 `put_dst` 和 `get_dst`，分别与对端的 `put_src` 和 `get_src` 比较。

### 扩展已有 RdmaConfig

```python
RdmaConfig(qp_num=1, base_port=None, roce_ips=())
```

| 字段 | 合同 |
| ---- | ---- |
| `qp_num` | 每 peer 的 QP 数，整数 1～8；所有参与者一致，不接受 bool |
| `base_port` | None 自动协调；显式值为 1～65535，所有参与者一致；冲突在建链前失败 |
| `roce_ips` | 空序列采用 PTO 自动发现；非空时按 domain members 顺序一 rank 一项，必须互不相同、同属 IPv4 或同属 IPv6 |

地址必须是 IP literal，每项少于 64 个 ASCII 字节，不含 NUL 或 IPv6 scope（如 `%eth0`）。同地址族、重复地址、长度及列表完整性均在父进程集体派发前校验，拒绝配置后同一 Worker 仍可接收合法配置。不能把普通 Host 网卡 IP 当作设备 RoCE 地址；自动发现遇到歧义保留 provider 错误。

`workspace_engines={"rdma": RdmaConfig(...)}` 请求专用 RDMA 域，不能与 SDMA/URMA/CCU 混用。A5 不接受 A3 的非默认 QP/端口/IP 配置。未请求 RDMA 的域不探测或初始化 RoCE 资源。

### 原生边界及私有适配

`CommWorkspaceConfig` 是 Host 控制请求的 POD：84 B，`rdma_qp_num`、`rdma_base_port`、`rdma_local_ip[64]` 的偏移分别为 12、16、20。控制请求头为 120 B；Python/native 必须共同重建。原生三字段初始化 `{1, 0, COMM_CCU_MODE_SCHED}` 的新增字段为零；未使用 RDMA 时必须保留普通 sim/A3/A5 建域行为，RDMA 域自身仍要求有效 QP 配额。

| 原生函数/类型 | 职责 |
| ------------- | ---- |
| `comm_alloc_domain_windows` | 复用公开 C 边界；A3 新增 RDMA-only 资源分支，普通 DEVICE 域保留 Fabric/IPC 实现 |
| `DomainAllocation` | 既有 owner 保存 PTO Workspace、业务窗口/workspace/simpler context 三块 GM、自动 IP 发现的设备引导租约、端口 fd、交换轮次及截止时间 |
| `domain_alloc_via_rdma` | 私有 helper：设备校验、端口协商、内存分配、PTO 初始化、布局检查和 context 上传 |
| `domain_host_all_gather(void*, const void*, size_t, void*)` | 私有 Host 交换，按 dense domain rank 收集端口投票及成员元数据 |
| `comm_release_domain_windows / comm_abort_domain_windows` | 复用既有正常释放/初始化回滚协议，失败保留可诊断 owner |
| `PtoCommGetWorkspaceSize / CreateWorkspace / DestroyWorkspace` | 复用 A5 同类 workspace 接口，由 PTO 管理 MR/QP；simpler 管理窗口和 GM 分配 |

SDMA 的 Worker 级 workspace provision 不接收 domain members 或业务 MR，不能代替 RDMA 域准备。基础 HCCL communicator 延迟初始化并复用，但不直接用于任意子集的 RDMA all-gather，避免参与者或 rank 顺序不一致；不为每域新建 HCCL communicator，也不引入 MPI。

## 3. 请求 ABI 与 AIV 提交 {#aiv-request-interfaces}

独立 builtin 用六个有序的 uint64 表示传输参数。用户 AIV 的张量请求由 IN_DIE 后端在提交时换算为相同的窗口偏移和字节数。结构定义见 [request.h](../../../src/a2a3/platform/include/comm/async/backends/rdma/detail/request.h)。

```cpp
struct RdmaTransferArgsV1 {
    uint64_t comm_context;
    uint64_t peer_rank;
    uint64_t local_offset;
    uint64_t remote_offset;
    uint64_t nbytes;
    uint64_t qp_index;
};
```

结构大小 48 B、对齐 8 B、字段偏移依次为 0/8/16/24/32/40，以 static_assert 固定。它没有 Host 指针、QP 句柄、lkey 或 rkey。PUT/GET 由入口区分，不增加 opcode。

独立 builtin 的 `TaskArgs` 和 `CoreTaskArgs` 通过已有 scalar 接口携带这些逻辑值。AICPU 薄层转发六个 scalar，运行时按既有 kernel 参数协议交给 `kernel_entry()`。

| 参数 | PUT | GET |
| ---- | --- | --- |
| `comm_context` | 本 rank 的 simpler GM context | 相同 |
| `peer_rank` | 远端目标 dense rank | 远端源 dense rank |
| `local_offset` | 本地源偏移 | 本地目标偏移 |
| `remote_offset` | 对端目标偏移 | 对端源偏移 |
| `nbytes` | 传输字节数 | 相同 |
| `qp_index` | peer 对应的 QP 下标 | 相同 |

### AICPU 薄层 {#aicpu-orchestration}

独立 callable 提供普通 `aicpu_orchestration_config()`，声明 `expected_arg_count=6`，以及 `aicpu_orchestration_entry()`，复用 `rt_submit_aiv_task()`。不新增 RDMA 专用 executor、`rdma_orchestration_config()` 或公共编排 ABI。

### 提交与登记 {#aiv-submission}

#### 两种张量入口

单次提交用上文的 `send_request_entry(ctx, request)`。连续提交时，调用方可以直接用 PTO-ISA 构造一个不绑定 peer 的原生 session，检查返回值后通过[三参数入口](../../../src/a2a3/runtime/backend/rdma/rdma_completion_kernel.h)复用。以下示例没有重试机制，任何一次未提交都会显式报告失败。

```cpp
pto::Tile<pto::TileType::Vec, uint8_t, 1, pto::comm::rdma::kRdmaScratchBytes> scratch;
pto::TASSIGN(scratch, 0x100);  // This kernel reserves the UB range and event 3.
pto::comm::AsyncSession session{};
if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(scratch, workspace, local_rank, session, 3) ||
    !send_request_entry(ctx, RdmaTput(peer_dst, local_src, workspace, peer_rank), session) ||
    !send_request_entry(ctx, RdmaTget(local_dst, peer_src, workspace, peer_rank), session)) {
    simpler::rdma::fail_request(ctx);
    return;
}
```

- 复用请求只包含操作、源和目的张量、workspace、peer。scratch、同步事件 ID 和本地 rank 均取自 session。调用方须保证该 AIV 的 UB 区间和事件直到最后一次提交或重试结束都独占有效，不能把同一片 UB 提前交给其他计算。示例中的地址和事件仅适用于该内核。
- 普通张量入口固定使用 QP 0。即使 PTO-ISA 能创建 QP 1 的 session，传给此入口也会在预留完成槽前被拒绝。独立 builtin 仍按六标量参数选择 QP，每次自动构造 session。
- 同一 session 可以切换 peer。每次须用对应 peer 的注册窗口构造远端张量，workspace 必须与 session 一致。每个 peer 的队列进度保存在 workspace 中。session 不能跨域、跨 workspace 重建或跨 AIV 使用。

#### 共享提交路径

两个张量入口和 builtin 的 `submit_checked<Put>()` 共用 `post_transfer` 和完成登记协议。

1. 检查 TMR 或 HBG 的 deferred AsyncCtx、已有错误和完成 slab 指针。每个 wrapper 最多登记一个 event；槽位由 writer 的 reserve 在真正提交前占用。
2. 检查 context、rank/peer/QP、workspace 范围、magic/version/IN_DIE、Queue/MR 布局、已注册窗口地址及长度。远端基址来自 workspace 中 peer 对应的 MR。张量请求按 PUT/GET 的方向分别以本地和对端基址计算偏移，两个端点都必须落在相应的注册窗口内。peer 不得为自身。
3. 要求 `0<nbytes<=0x7fffffff`，偏移及长度为 64 B 倍数；以 `offset<=size && nbytes<=size-offset` 防止溢出。这是 simpler 的保守合同，不代表硬件最小对齐。
4. 自动路径用 `BuildAsyncSession<DmaEngine::RDMA>()` 构造 session。复用路径校验已有 session 的有效位、引擎、workspace 和 QP。两条路径均检查 IN_DIE 后端、rank、非空 UB 地址、至少 64 B 的 WQE 暂存空间及 0～7 范围内的 `sync_id`。实际分配使用 PTO 公共预算 `kRdmaScratchBytes`。
5. 使用 `try_submit_in_die()` 的只提交路径：复用当前 PTO pin 的 QP 锁、`StageWqe()` 和 `Store()` 原语，PUT/GET 分别使用 IN_DIE Write/Read opcode。在锁内检查 SQ/CQ 容量，写 WQE，发布 SQ head 并敲 SQ 提交门铃。此路径不调用会隐式消费 CQ 的高层 `TPUT_ASYNC/TGET_ASYNC`、`Reserve/Progress` 或事件 `Wait/Test`。
6. 检查 postFailed、完整 handle、单个 completion record 的 kind/address/expected，与目标 queue、CQ slot 和 owner 交叉核对。
7. 经 writer 协议登记（reserve → commit → finish → publish），未提交返回 `SubmitState::BUSY`。

#### 连续提交与 BUSY

在有效的 deferred `AsyncCtx` 上，返回 `false` 且 `*ctx.completion_error_code == SIMPLER_ERROR_NONE` 表示 BUSY。获取 QP 锁超时或队列容量不足时，只撤销本次预留，已有完成记录保持不变，本次不写 WQE、SQ head 或门铃。只有 AICPU 推进 CQ 和释放队列容量。

例如前两个请求成功，第三个返回 BUSY。调用方须保留前两个请求，只在消费端释放容量后重试第三个请求。重试成功只新增一条完成记录。没有重试机制或重试预算用尽时，必须调用 `simpler::rdma::fail_request(ctx)` 并退出，避免仅凭前两条完成记录和 FIN 放行后继任务。不要在 AIV 上无限等待或调用 `Progress/Wait/Test` 回收 CQ。若已有错误码，立即停止提交，保留原错误，不能重发可能已写入的请求。

## 4. 完成观察与依赖释放 {#completion-observer}

事件高 32 位是 `queueIndex=peer*qpNum+qp_index`，低 32 位是提交后的目标 SQ head。高字 0xffffffff 为错误，目标为零无效；32 位计数耗尽由 PTO 报错，不自行解释为无限回绕。completion type 为 5（`RDMA_IN_DIE_EVENT_HANDLE`），engine id 仍是 ROCE（1）。

条件保存完整 handle、workspace cookie 和任务身份。域的真实所有权由既有 run lease 保护；TaskId 派生值不是跨 run 的 domain generation。源文件为 [cursor.h](../../../src/a2a3/platform/include/comm/async/backends/rdma/detail/cursor.h)、[aicpu_device.h](../../../src/a2a3/platform/include/comm/async/backends/rdma/detail/aicpu_device.h)、[completion.h](../../../src/a2a3/platform/include/comm/async/backends/rdma/completion.h) 与 [async_wait.h](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/async_wait.h)。

### HBG 的任务依赖

[HBG 双卡用例](../../../tests/st/a2a3/host_build_graph/rdma_defer_wait/test_rdma_defer_wait.py) 用 `WorkerSpec` 和 Direct MPI 启动 L3。用例按 `members=[25, 7]` 建域，域内 rank 0 对应 Worker 25。第一个任务用 `args.add_domain_context(domain, 0)` 绑定 context。两个任务按 `workers=[25, 7]` 的顺序分发。Host 编排为传输任务设置 `launch_spec.set_may_defer(true)`，并将 GET 的输出作为后继 AIV 的输入。

两个运行时共用 [AIV 提交入口和 AICPU 轮询环境](../../../src/a2a3/runtime/backend/rdma/)，平台层负责 IN_DIE 队列。HBG 的 [AsyncWaitList](../../../src/a2a3/runtime/host_build_graph/runtime/async_wait.h) 为每个条件保存一个完成令牌和一个满足标志。各任务共享本轮的轮询上下文，[CompletionPoller](../../../src/a2a3/runtime/backend/completion_poller.h) 按令牌类型分发，只有 RDMA 后端查询队列游标。

调度器等待任务正常结束及全部完成条件，二者到达顺序不限。CQE 报错时调度器终止执行，保留未完成的依赖。每次绑定图时清空轮询缓存的索引，复用域时保留真实队列的进度。释放域前仍由 Host 检查各队列是否排空。

### AICPU 独占 CQ 消费与回收

1. 校验公开布局、队列范围、depth 为合法二次幂、stride=32，要求 `target<=sq.head`、`cq.tail<=sq.head`。
2. AICPU invalidate 对应 cache line 后 acquire 读取 CQ 数据。只有 AICPU 发布的连续成功前缀可以推进 tail，`tail>=target` 才能证明本事件完成。
3. 从 CQ tail 扫描，每次 poll 最多 32 项。地址为 `buffer+(position & (depth-1))*32`。
4. 同一个 word0 快照中，owner=`(word>>7)&1`，预期值由绝对位置与 depth 决定；ready 后 status=`(word>>8)&0xff` 必须为零。
5. 对本次扫描确认的成功前缀，按 IN_DIE 编码写 64 bit CQ 回收门铃，再发布 CQ tail 和 SQ tail。GM tail 做完成的 cache writeback，控制字段遵守已有 AICore/AICPU 一致性约束；NIC 门铃按 Device MMIO 处理，不做原子操作或 cache flush。工作区和计数器地址来自同一 pin 的 provider，不能跨设备或跨后端混用。
6. 未 ready 返回 Pending；错误缓存其绝对位置并返回 Failed，允许回收失败位置之前的成功前缀，但不越过失败 CQE。新条件仍能重新读到未回收的失败项，不能把槽位回收当作失败请求成功。只有完整目标前缀成功才返回 Ready。

AIV 只更新 SQ producer 状态，不消费 CQ；AICPU 独占 CQ 门铃及 CQ/SQ tail 更新。正常消费在设备 scheduler 的既有 wait-list 锁内串行执行。TMR 取消排空在生产者和调度器停止后接管。同一 QP 不允许另一个 AICPU consumer 或外部 PTO `Progress/Wait/Test` 并行回收。本后端不写与 AIV 锁同区的 `Queue.error`，失败保留在 cursor、运行时错误状态及未回收 CQE 中。

`AsyncWaitList` 的 64 项 cache 仅保存本次 run 的扫描描述和失败位置；`reset_for_reuse()` 仍清空该 scratch，不增加跨 run 私有完成记录或改变域/QP 寿命。已成功回收的进度体现在真实队列 tail，不能在 run 边界单独重置仍在使用的队列。独立取消排空条件使用私有 cursor。

### FIN、取消与可见性

成功条件是 `normal_done && all_conditions_ready && no_error`。AIV FIN、Host submit 返回或单个 owner bit 都不能代替传输完成。CQ 早于 FIN 时继续等待内核正常结束；FIN 早于 CQ 时继续等待真实 CQ。

TMR 的 `SchedulerContext::drain_cancelled_run()` 先证明生产者停止，再排空 wait-list/mailbox/slab 中已登记的事件。HBG 遇到完成错误时通过 `fail_scheduler()` 终止本轮调度，不放行后继任务。Host 释放域时若无法确认队列已排空，会返回 `COMM_RECLAMATION_UNCONFIRMED` 并保留资源。

本算法依赖 A3 CQ GM 对 AICPU 可见及 IN_DIE 的有序完成语义。cache maintenance 遵守 [缓存一致性约束](../../hardware/cache-coherency.md)，不把 A5 的缓存策略直接套到 A3。模拟测试不能证明真实 NIC 可见性、硬件绕圈或并发性质。

## 5. 建链、窗口租约与回收

### 初始化事务

`simpler` 分配并清零本地 HBM 窗口，解析显式 RoCE IP；未指定 IP 时复用 PTO 的 `in_die::AcquireDevice()` 打开或借用 HCCP 服务并发现设备地址，引导租约由 domain owner 持有，与 workspace manager 共享同一设备。按 domain rank 收集 IP、物理设备 ID、窗口地址、大小、QP 数及协调端口；拒绝地址族、窗口大小、QP 或端口不一致。将结果组成 `RdmaTransportConfig` 和 `WorkspaceRequest`，用 `PtoCommGetWorkspaceSize()` 确定 workspace 大小后分配 GM，再调用 `CreateWorkspace(DmaEngine::RDMA, ..., Retain)`。不创建 PTO domain 或额外的 PTO device context，不转抄窗口表。Host 在发布前核对 workspace 的 rank 数、QP 表和各 rank 的注册窗口地址与长度，再将本地窗口及 RDMA workspace 的地址和大小写入 GM CommContext。未发布前失败返回 `COMM_INITIALIZATION_ABORT_REQUIRED`，由 parent join 所有 initializer 后统一 abort。

Host 交换以 rootinfo/run token/allocation id/轮次/rank 唯一命名。外层是带版本、rank 数、长度的文本头，payload 为定长十六进制；按 rank 校验并无损解码。记录只用于同 Host、同构建 ABI 的成员交换，不宣称其内部 padding 为跨架构 wire ABI。

任一 RDMA 初始化失败，包括 ACL 分配/清零和异常退出，都发布该 allocation 专属 `rdma_failed` 标记。context 上传后仍需成员 ready 交换成功才发布域，覆盖对端最后一次 GM 分配失败。所有轮次的等待复用 abort-aware `wait_for_path()`，对端能及时退出后续交换，避免等满整个 120 秒截止时间。失败标记不毒化其他 allocation 或整个 Worker；仍须按既有 abort owner 协议处理残留资源。

端口在 QP 建链前按全 rank 协调：自动模式选候选端口并投票；租约冲突时仅在尚未建链阶段尝试下一候选。显式端口冲突直接失败。每 UID/物理设备/端口用带 inode/owner 校验的 flock 排他，fd 归 DomainAllocation；不 unlink 活跃锁文件。外部应用或不同 UID 的实际冲突仍由 provider 报告，不能把文件锁当作 NIC 端口探测。

### 资源所有权

| 资源 | 所有者与寿命 |
| ---- | ------------ |
| 本地业务 GM 窗口 | simpler 分配，provider 注册；MR/QP 销毁且业务阶段静默后释放 |
| RDMA workspace | simpler 外部分配，PTO Workspace 持有 manager；正常销毁 manager 后释放 GM |
| MR、AI QP、SQ/CQ、doorbell | PTO/HCCP 创建与销毁，不由 simpler 手工重置队列 |
| simpler GM CommContext | 保存该 rank 的窗口和 workspaces[RDMA]，由域 owner 管理 |
| AIV UB scratch | 每次内核独立使用，内核退出可复用 |
| completion slab | 既有 runtime 按 TaskId/FIN/移交协议管理 |
| observer cache | 既有 AsyncWaitList/run 管理，和业务 GM 窗口分离 |

每个 rank 有自己一份 context/workspace。对称窗口要求逻辑布局相同，不要求各进程 VA 数值相等。window buffer 的偏移和长度可逐次变化，不重新注册 MR/QP；保留内容须显式满足现有 persistent/reset 策略。

每次 run 都需要持有域引用。Direct MPI 提交时用 `args.add_domain_context(domain, rank)` 绑定域。本地 mailbox 若需显式检查引擎，先取 `worker_id = domain.member(rank).local_worker_id`，再调用 `domain.device_context(worker_id, workspace_engines=("rdma",))`。两种方式都能让本轮持有域引用，不能跨轮复用裸 GM 指针。

PUT 完成不表示远端业务已经消费。GET 期间源必须稳定，下一轮覆盖许可由应用阶段协议表达。

### 正常释放与失败处理边界

停止新请求、本地生产者结束、远端业务访问结束、所有控制操作 join 后，正常 release 在成员 barrier **之前**检查本 rank 每个对端、每个 QP 的真实队列状态。必须确认 workspace/队列布局有效、无队列错误，且所有 QP 的 `SQ head == SQ tail == CQ tail`。workspace 和 Queue 元数据从自有 HBM 通过 ACL D2H 读取；HCCP 提供的计数器地址属于设备数据面，通过 HAL `halMemcpy` 的显式 D2H 接口读取，设备号使用已有 ACL→HAL 映射，不能在 Host 上直接解引用。任一 QP 未排空、字段无效、设备号无法确定或读取失败，返回 `COMM_RECLAMATION_UNCONFIRMED`，不发布本 rank 的释放 barrier 标记，不销毁 workspace、不注销 MR、不释放 HBM/context/端口租约，owner 继续保存在通信器中。S6 超时或 run 已退出不能代替 NIC 排空证明。Host 只读取 AICPU 已回收的完成前缀，不消费 CQE 或推进 tail；每个成员均通过检查并完成 barrier 后才允许拆除窗口，避免对端仍有在途请求。`comm_destroy()` 对仍持有 RDMA domain 的通信器也返回资源保留状态，不绕过该检查。

获得上述证明后，释放调用 `DestroyWorkspace()`，归还自动 IP 发现时持有的设备引导租约，再释放 GM、context 和端口 fd。只有所有 rank 完成 release 读侧并发布 consumed 后，rank 0 才清理本 allocation 的固定阶段及所有数字 `rdma_<round>` 文件。删除范围精确限定 rootinfo、run token、allocation 和成员 rank；其他域、run、非成员或非协议文件保留。

当前 ISA pin 的 `DestroyWorkspace()` 返回 void，无法证明 MR/QP 注销是否成功。本特性沿用已有 workspace 正常释放接口，不宣称支持 provider 清理失败后的安全回收或重试；ISA 清理状态传播、失败 owner 保留与恢复统一由 [#2823](https://github.com/hw-native-sys/simpler/issues/2823) 跟踪。可检查的 ACL free 失败仍沿用现有 terminal release failure 保护，不再次 free 同一地址。初始化 abort 只能在 parent 确认所有 initializer 已结束后执行，未完成读侧退出证明时保留握手证据。

## 6. 构建与验证合同

A3 onboard 默认编译 IN_DIE RDMA provider；域通过 `workspace_engines` 显式请求后才初始化资源。A3 Host 使用普通 C++ 编译器和 `PTO_NPU_ARCH_A2A3` workspace 声明，不需要 domain 头文件或整文件 CCEC 编译特例。PTO 编译宏、Host 声明、AICPU observer 和 AIV session 必须来自同一 pin。

验证分三层：CPU 测请求/队列/FIN/错误与缓存隔离；SDK 测真实 Host 源在替换外部 provider 后的双 rank、资源和故障协议；队列独占的 A3 实机测实际 PUT/GET、保护区及 retained 域复用。CANN/驱动组合、准确提交和硬件验收缺口记录在关联 Issue，编译成功不能替代设备验证。

HBG 双卡用例需要一对已配置 RoCE 的设备，默认 Per-PR 和 Daily 都会排除此用例。申请设备前，在项目虚拟环境中执行以下命令，完成编译并生成两轮输入。

```bash
python -m simpler_setup.tools.scene_test_compile tests/st/a2a3/host_build_graph/rdma_defer_wait \
    --platform a2a3 --manual include --require-pto-isa
```

在已通过架构检查的双卡任务内执行以下命令。用例只加载缓存产物，逐轮核对两个 rank 的 PUT、GET 和 GET 后继结果，检查源数据和各缓冲区前后 64 字节的保护区，并验证域复用与显式释放。Direct MPI 前置条件不满足时，验收必须失败。用例的实际执行结果记录在 JUnit 回执中。

```bash
SIMPLER_REQUIRE_CACHED_CALLABLES=1 python -m pytest -q \
    tests/st/a2a3/host_build_graph/rdma_defer_wait/test_rdma_defer_wait.py::test_mpi_rdma_defer_wait \
    --platform a2a3 --manual include --device "$TASK_DEVICE" --require-direct-mpi \
    --environment-receipts --junitxml build/rdma_defer_wait/results.xml
```
