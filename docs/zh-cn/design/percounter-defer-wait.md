# percounter defer completion

**共同前提：** 本页的 A5 调度设计遵守 [A5 硬件与调度统一原则](a5-hbg-graph-task/build-execute-separation.md#a5-hardware-principles)。与本原则冲突的旧设计按此修订；当前实现、拟修改布局和未来 STARS 后端分别标明。

A5 `percounter` 的 kernel 可以登记完成条件后返回。物理 lane 继续执行其他任务；
逻辑任务及 Graph shell 的完成计数器，等待所有条件满足后才发布。
用户接口沿用 `get_async_ctx`、`save_expected_notification_counter` 和
`register_completion_condition`。在 HBG 编排中，对可能登记条件的任务设置
`launch_spec.set_may_defer(true)`，日历据此准备登记槽。

## 支持范围

| 项目 | 合同 |
| ---- | ---- |
| 任务形状 | 普通 AIC/AIV、SPMD、MIX 掩码 3/5/6/7、sync-start cohort、Graph body、dispatch predicate |
| 每次 kernel 调用的条件数 | 0 到 64；超出时返回 `ASYNC_WAIT_OVERFLOW` |
| COUNTER | 对齐的 int32 通知，非负阈值；负样本（含 `INT32_MIN`）保持 pending |
| 其他可观察 token | SDMA event record 的单调阈值、CCU event 的消费式检查、URMA 队列的 BB/CQE 目标 |
| 检查者 | 到达依赖边界的 Core 可以领取完成记录；phase 退出也会检查剩余登记 |
| 用户要求 | kernel 返回后不再修改本次登记；通知必须有可推进的实际生产者 |

CPU 和设备共用当前记录格式。A5 上每个物理 AIV 使用自己的 SDMA 队列。
ISA 按 `get_block_idx() * get_subblockdim() + get_subblockid()` 选组。
同簇两个 AIV 可以同时提交，队尾和 post ID 保存在 Worker 的 ISA 工作区中。
[双卡队列测试](../../../tests/st/a5/host_build_graph/sdma_queue_reuse/)按物理 AIV 核对完成地址，
分三轮各提交 33、33、1 次，检查复用 64 个槽后序号依然连续。
[同簇测试](../../../tests/st/a5/host_build_graph/sdma_shared_channel/)还检查了同核
[本地预取](../../comm-domain.md#a5-local-l2-prefetch)结束后 GET 能接续它的序号。

## 数据与资源

每个 lane 有一份固定的 `AsyncGroupData` 注册区，容纳 64 个 `DeferredCompletionEntry`。
Host 在每份 prepared payload 的 `GlobalContext` 中预填同一个 lane 的注册区地址、
边界和 run epoch；设备启动时初始化注册区并写回。正常 dispatch 不改这些地址。

kernel 返回后，lane 检查注册区。没有条件时直接完成。后面还有任务时，lane 把通过校验的待处理条件
复制到独立的 `PercounterAsyncCompletion`，写回记录并复位注册区。下一次调用可以立即复用注册区，
不需要等通信完成。

最后一行的 AIV 如果有 DONE 命令，且没有后续派发、完成屏障、退出等待或 Graph 退场计数责任，
可以独自结算单笔独占 URMA 请求。kernel 返回后，调度器校验令牌和队列，记录恢复所需的目标，
复位注册区，在本行保留轮询信息。此时不发布公共记录，也不置 defer 位。
发送核持续检查完成队列。就绪时，先更新队尾，再发出一次 DONE。
完成项出错时保留恢复信息。等待期间收到退出信号时，队尾尚未推进，发送核清除独占标记，
由停核后的排空流程处理剩余请求。两条异常路径都不发 DONE。
详见[独占请求的完成条件](../../../src/a5/runtime/host_build_graph/README.md#completion-and-defer)。

完成记录按日历中可能延迟完成的 `(task, block, subtask)` 调用数预留。
每次调用至多产生一条记录，因此即使所有调用都 defer，也不会因固定 per-lane 槽数耗尽而等待。
Graph 的调用数来自每个实例的 body 形状；MIX 的每个活跃 subtask 单独计数。
Host 上传前缀不包含这些记录。每次调用只在实际发生 defer 时初始化并发布记录。

普通任务只有一个 AIV 角色且不超过 64 个 block 时，Host 从记录数组末尾为各 block 预留固定位置。
每个 block 写回记录后，原子加上自己唯一的位。没有待完成条件的 block 不置位。
观察核每次读到非空新位图后执行一次 DSB，再从各自的起始位置检查记录。遍历完本地快照后再读取新位图。
Graph body、AIC、多角色和更宽的任务仍使用链表，记录从同一数组前端分配。
同时使用两种方式时，链表分配游标只覆盖未预留的前缀。

每条 GM 记录保存尚未满足的条件位图和条件副本。观察核通过 CAS 领取记录，只有持有者能检查并发布完成。
正在独占轮询 URMA 的核最多让出两次领取新位图记录的机会，空闲核可直接领取。
切换未完成的轮询目标不重置次数，只有一个观察核时也能继续推进。

同一条记录中，按位图顺序连续落在同一通信工作区、同一物理队列行的 URMA 请求只领取一次行锁。
观察核按顺序逐笔校验，在本地更新已确认的发送队列和完成队列尾指针。释放行锁前统一写回已确认的进度。
本次持锁期间，观察核记住第一条未就绪的完成记录（CQE）。后续目标仍做一致性检查，依赖这条 CQE 的目标留到下次持锁时重新核对，避免跳过尚未校验的发送队列基本块边界。
持锁前已回收的目标仍按队尾判断，因为原槽位可能已被复用。
如果后续请求出错，之前验证通过的进度仍会写回。尚未就绪的请求保留在位图中，其他队列仍可继续推进。
只剩一笔未就绪的 URMA 请求时，观察核仍可直接探测它等待的完成记录。

## 执行与发布

1. 参数准备、fanin 检查及谓词求值继续使用 prepared payload 协议。
2. kernel 使用既有接口向固定注册区登记；kernel 返回的 store barrier 先于状态读取。
3. 有条件时校验类型、对齐、阈值、保留字段、登记错误及未结束的 reservation。
4. 本核直接结算的请求跳到第 6 步。需要共享时，写入完成记录、复制条件和发布目标、复位注册区，完成相关 cache writeback 后才发布索引或位图。
5. 观察依赖的 Core 领取待结算记录。phase 退出检查尚未结算的记录。
6. 条件全部满足后补上本调用的完成份额；若是 body sink，同时补上 shell 的份额。

COUNTER 的 pending 检查只做一次 GM 样本读取和有符号范围/阈值比较。
结构和 token 合法性在登记返回时校验一次，轮询时不重复校验。
同一个 group 的条件可逐个完成，不必每次重新检查已满足的条件。
不同 group 可乱序结算。

普通调用直接扣住自己的发布份额。MIX 沿用 rendezvous 的整块发布：
登记了条件的 subtask 在报告 finished 前先减去自己的份额，条件完成时再补回。
cohort 的物理 block 完成与逻辑条件完成分开计数，因此后续 cohort 可以继续。

GM 同址观察和通知仍有并发串行代价，不能仅由一次检查很短推断全核开销很低。轮询复用已经确认的条件，检查请求率及实际发现延迟；单写者通知可用 st_dev，但跨核份额合并和 task 动态领取保留 atomic。必要 claim 分地址时按 128B 隔离，不能将相邻 uint64 或相邻64B行算作独立竞争单元。相关发布/消费、计数与后续判断的时序依赖都显式 DSB。

上述为后续修改要求，不代表当前 percounter 的共享计数和紧凑链接已经拆散。STARS event/notify 是后续 Wait 的优先方案，空轮询用 nop 限流，并保留 early-notify、epoch、资源分配/释放和 payload 可见性；不把它或无通用分配方案的 SPR 当作 atomic claim 的替代。

## 满候选窗口的进度

仅按 b-level 排序并保留有限候选，不能保证 defer 图的执行进度。例如一个 waiter 后面
有许多依赖它的消费者，而独立 notifier 排在消费者之后；所有窗口都被消费者占满后，
notifier 仍未领取。

窗口阻塞且已经观察到本次图使用 defer 时，lane 把一个阻塞位置放到自己的 GM 停放链表，
释放其 prepared payload 槽，继续领取后面的普通任务。停止领取新位置后，lane 重查停放位置，
只恢复已经满足 fanin 的任务。位置始终由原领取 lane 持有，不重复执行；恢复时重新准备参数。

停放链接按实际普通 order 位置预留，每个位置一个 uint64，不上传、不预清零。
相邻位置可能属于不同 lane，链接以原子交换写入，避免 cache line 写回覆盖邻居。
普通图只在原有的周期检查点探测是否出现 defer；没有每次阻塞轮询都读取两个共享计数器。

## 进度、退出与错误

`async_registered` 统计实际登记，包含发送核自行处理的请求。`async_settled` 在成功结算后递增。
这两个计数让 AICPU 在封存和结算时分别看到进展。反复检查未就绪的完成项不会延长超时期限。
只使用链表时，发送核自行处理的请求也占用一个索引，后继从表头遍历时只会看到公开的记录。
任务和 shell 自身的计数器仍按现有发布规则更新。

AICPU 观察全部顶层 sink 的完成组件，再检查异步计数。
完成组件随本轮上传镜像预置，因此读到正值即属于本轮。
只有全部顶层 sink 已发布且 `async_registered == async_settled` 才允许结束。
登记分配发生在对应完成发布之前，因此末尾任务的条件不会漏查。
lane 自身不判断整图完成：拥有 pending 的 lane 继续留在 checkpoint，所有 lane 都服务候选、记录与 defer，
直到观察到 EXIT 或错误。
看门狗的快路径是 sink 进度与异步计数；两者同时停滞时扫描全图完成组件确认是否真的没有进展，
条件永不满足时报告运行时超时。

登记错误、非法 token、条件溢出沿现有错误通道返回，不能发布为成功。
异常终止不代表外部通信引擎已经完成；通信资源仍遵守平台的 teardown 证明。

HBG 在 bind 时发布 Graph。AICPU 根据本次调用准备参数，日历 lane 执行已就绪的 Graph 行。

## 验收

`tests/st/a5/host_build_graph/defer_wait_shapes` 验证普通/SPMD/MIX/cohort/Graph/谓词形状。
`tests/st/a5/host_build_graph/async_completion` 验证 64 条条件的容量、Counter 通知和 SDMA 完成。
URMA 设备侧单测验证发送者与队列行匹配，以及 CQ 结算时的回绕和错误处理。
Host 发布日历时将本次 Run 的 URMA 通信域写入绑定表，设备据此提交请求。没有 URMA 域时绑定表为空。
Host 源 URMA 传输已在 DT 的 UB 链路验证，A5 HCCS 链路仍待实机验证。
CPU 测试还验证末尾 defer 的退出门槛和 group 乱序结算。

性能比较分别报告无 defer 的主线 percounter 与当前实现，以及含 defer 的对应工作负载。
构建版本、设备、预热、轮数和时延层次必须匹配；历史测量不代替当前主线验证。
