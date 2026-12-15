# A5 HBG Graph 日历全展开与硬件边界设计

以复现选定的 Simpler 基线为起点。**AICPU 全展开后，AICore 拿到的就是无 Graph 的连续日历。** 每条 lane 用基线的无 Graph 逐行执行器消费这条日历。原 Graph 的进出口是日历中的通用 `sync_all` 控制行。

- **AICore 的改动以删除 Graph 专用逻辑为主。** 删除 Graph shell 的派发和完成记账、等待展开完成、按 Graph 切换 range，以及 Graph 首行特判。普通业务行的推进、依赖处理和后继预取复用基线无 Graph 路径。执行器只接入已展开的连续日历和通用 `sync_all` 控制行。
- **Host 按统一副本跨距上传紧凑源表与首个 `START` 后 Graph 入口前的短前缀，AICPU 在 `START` 前仅拷贝短前缀并按需准备首相位，在 `START` 后与 AICore 流水拼装后续行段及展开后续实例。** Host 为全图各相位分配统一 `dispatch_replica_stride` 的 4 副本派发绑定表，并在首个 `START` 后 Graph 入口边界（或无后续 Graph 入口时的全表）总行数不超过紧凑阈值时将该短前缀预解析内嵌于 `[0, source_bytes)` 紧凑源镜像，避免整表预拼装扩大每轮 H2D 体积；AICPU 在握手期完成拓扑收集与校验、`HEAD` 通知计数器（普通相位含尾随相位、可选 Phase 0 Graph 首次分配槽及 `progress_notify`，同时保留全表非空地址校验）与 cluster 就绪 sector 清零、短前缀向各 lane 连续行区起始位置的顺序拷贝，并仅在 Phase 0 为 Graph 时提前物化首帧 Graph，无需在 `START` 前拼装全表 `CalendarExecutionRow`（业务行固定记录副本 0 偏移，由 AICore 在进入 lane 时按 `dispatch_replica` 选择副本基址）；仅在相邻相位之间插入 `sync_all` 控制行（Phase 0 为 Graph 时免除首帧前置 `sync_all`；末尾相位为 Graph 时复用 `lane.exit_wait` 结算未观测 defer，免除尾随 `sync_all`）。leader 完成拓扑配置与首帧门禁确认后立即发布 `START`，随后全部 AICPU 线程按相位边界游标惰性初始化并分段拼装后续连续日历行区、按相位执行顺序并发物化余下 Graph 实例，由末位绑定线程在发布 `MATERIALIZED` 前原子清零该实例首次分配的延迟通知槽区间并通过逐槽 SET 回读、`rmb()` 与 `wmb()` 排空写队列，随后更新每 cluster 独立的 128 B 就绪 sector（看门狗扫描分阶段日历时仅统计 `HEAD`、`progress_notify` 及已 `MATERIALIZED` 实例的槽位，跳过未清零的延迟槽）；AICore 始终沿单一不变的 `lane.rows_offset` 连续行区推进，在每个 Graph 入口 `sync_all` 前查询就绪后直接发起硬件会合并准备首行绑定。

## 基线与执行合同

复现的无 Graph 组在编译期展开显式 Graph，整轮只有一个普通日历相位。同一 lane 在原逐行循环中用 `row + 1` 推进，并按业务行处理 DONE、MIX、`sync_start` 和延迟完成。日历全展开以这条普通执行路径为起点，在同一个循环中处理业务行和通用交接控制行。 [归档基线的逐行执行器](https://github.com/hw-native-sys/simpler/blob/2006a7bba8fdc3d6793ad8c6f1419ed9913641e2/src/a5/runtime/host_build_graph/aicore/calendar_loop.h#L1267)。EP8 对照使用相同冻结输入、业务 kernel 和 L0 统计口径，参见 [DSV4.1 benchmark](../../../.claude/skills/dsv41-scheduler-benchmark/SKILL.md)。

在归档基线 `2006a7bba` 上，DSpark 每轮调用 91 次 Graph。有 Graph 与无 Graph 的热态 AICore wall P50 在 EP2 为 12.047 与 10.761 ms，在 EP8 为 11.923 与 10.523 ms。EP2 单独采集的 L3 泳道显示约 0.92 ms 的全核空窗与 range 入场重合。AICPU 启动准备、硬件交接和 AICore 行推进分别计量。

Graph body 的全部业务行属于同一个相位。任何 lane 启动 Graph 内的第一条业务行前，前一相位的所有业务与逻辑完成条件必须结束。Graph 退出前，同样要求该 Graph 的业务与逻辑完成条件结束。相邻两个 Graph 可共用一次会合，作为前一个 Graph 的退出和后一个 Graph 的进入。

Host 依据外层 DAG 定相位顺序，将 Graph 的外部生产者放在进入边界之前，将外部后继放在退出边界之后。边界同步覆盖这些跨相位依赖，日历只需编码相位内的逐行依赖。Graph 的边界 tensor 绑定到调用方提供的实际地址。AICPU 展开参数时写入各实例独占的执行存储。业务 kernel 对共享 packed heap 的访问限定在对应 Graph 的进入和退出之间，因此不同实例可以复用这片内存。 [现行 Graph 边界](../../../src/a5/runtime/host_build_graph/README.md#graph-boundaries) · [Graph heap 生命周期](a5-hbg-calendar-graph-heap-reuse.md)

Host 复用基线的外层 DAG 规划和已有排布缓存，按合法顺序拼接普通任务与 Graph 的业务行。相位是 Host 的规划单位，用于决定硬件控制行的插入位置。AICore 从 lane 起点读到 lane 末尾，逐行处理业务和交接。AICore 的 task ID、dispatch 槽位和完成通知都按业务行分配。Graph 实例描述和展开进度留在 Host 与 AICPU。 [基线的相位规划](https://github.com/hw-native-sys/simpler/blob/2006a7bba8fdc3d6793ad8c6f1419ed9913641e2/src/a5/runtime/host_build_graph/host/calendar_phases.h#L159)

Graph invocation 描述符由 Host 和 AICPU 使用，保存 Definition、实例实参、相位和诊断身份。Host 用日历行和边界编号关联 Graph 诊断信息。最后一条物理 lane 在发起每个边界后发出一个进度 credit，各 lane 越过最后一个边界并完成本地工作后再发一个 credit。Supervisor 用同一个计数器观察运行进度，等计数达到边界数与 lane 数之和且异步操作全部结算后发起退场。Host 和 AICPU 启动阶段均校验总数能装入 SoC SRAM 的 24 位计数。

```mermaid
flowchart LR
    host["Host 排相位、统一副本跨距并上传紧凑源表"] --> boot["AICPU 握手期清零 HEAD 计数器、准备启动前缀并按需预物化 Phase-0 Graph"]
    boot --> start["leader 发布 START"]
    start --> args["AICPU 分段拼装后续行段、清零对应延迟通知槽并按相位顺序流水物化后续 Graph 实例"]
    subgraph lane["每条 lane 的连续日历"]
        before["首段业务行（含已就绪 Phase-0 Graph）"] --> enter["后续 Graph 入口控制行（查就绪 + 会合）"]
        enter --> body["业务行"]
        body --> leave["相邻相位交接控制行"]
        leave --> after["后继业务行"]
    end
    start --> before
    args -. "128B cluster sector" .-> enter
```

## Host 预分配与 AICPU 并行展开

Host 按每条 lane 的业务行和交接控制行计算最终容量和起始偏移，计入 MIX/SPMD 多 block、多角色行及诊断记录。Host 在 GM 中预留每条 lane 的连续执行区、dispatch binding、参数和依赖存储，在 bind 时校验长度、对齐、偏移溢出及 SoC SRAM 资源配额。 [基线 Host 布局与分配](../../../src/a5/runtime/host_build_graph/host/state.h#L458)

使用同一排布模板的 Graph 实例共享只读源行和本地 MIX 表，各实例保留独立的参数、dispatch 绑定和计时数据。Host 复用已有模板和排布缓存，按统一 `dispatch_replica_stride` 排布全部相位派发槽位，仅上传紧凑源镜像、Definition、实参及绑定描述，在 GM 中预留 `[source_bytes, execution_bytes)` 供设备侧拷贝启动前缀并在 `START` 后分段流式拼装连续执行行区。普通任务的已绑定行装入同一条 lane 日历。纯普通任务的日历沿用基线的生成路径。 [Graph 实例与缓存](a5-graph-calendar-pgo-cache.md)

1. **握手期轻量启动准备与按需首实例物化。** 各相位共用统一的 `dispatch_replica_stride`（动态物化 Graph 相位前留出独立 `CalendarDispatchLine` 隔离行），业务行固定记录副本 0 偏移，由 AICore 在进入 lane 时叠加本 worker 的副本跨距；仅在相邻相位之间生成 `sync_all` 控制行（Phase 0 为 Graph 时不设前置 `sync_all`，末尾相位为 Graph 时不追加尾随 `sync_all`）。当首个 `START` 后 Graph 入口边界之前的总行数在紧凑上限内时，Host 直接在 `[0, source_bytes)` 内嵌预解析的短前缀行与 `CalendarLaneBootstrap` 描述。设备启动时，AICore 在采样生命周期代次并完成簇内 `V0` `ssbuf->mix` 清零后立即刷出握手报告，再与 AICPU 握手收集并行完成首次全量 Scalar DCache 失效与私有异步上下文绑定（在收到 `START` 前不访问 `[source_bytes, execution_bytes)` 或待物化的首帧 Graph 派发槽位）；leader 先开放握手收集使非 leader 线程快速完成分片握手上报，再在拓扑配置期间与非 leader 线程并行推进连续分块的布局/屏障表校验、短前缀向 `lane.rows_offset` 的拷贝、`HEAD` 通知计数器（`0-Graph` 保持全表清零）与就绪 sector 清零及按需首帧 Graph 物化，就绪后立即发布 `START`。
2. **后续行段与实例按序流水展开及并行退场排空。** `START` 后，AICore 直接沿单一 `lane.rows_offset` 连续行区消费已拷贝到位的首段业务行（免除二次全量 DCache 失效、新增旁路读与循环内行基址切换）；全部 AICPU 线程在首次分段拼装时按 `CalendarLaneBootstrap` 惰性播种相位游标，分段补齐后续连续行区并按相位执行顺序协同领取后续 Graph 实例与任务块，填充实例独占的参数槽位、reader-group 参数副本、dispatch 绑定和谓词引用；每个延迟 Graph 实例的末位绑定线程在发布 `MATERIALIZED` 前原子清零该实例首次分配的 `[notify_reset_begin, notify_reset_end)` 通知槽并通过逐槽 SET 回读、`rmb()` 与 `wmb()` 排空 `Device-nGnRE` 写（跨相位复用的既有计数链仅由首次分配相位清零一次，保留累计目标与 sticky defer 位）。AICore 全部证明退场后，活跃 AICPU 线程按连续队列分片并行完成 URMA 停止队列检查与尾指针修复，再由末位线程确定性归并发布。
3. **按 cluster 独立 sector 发布就绪水位。** 对应 Graph 实例完成物化后，AICPU 经写屏障向各物理 cluster 独占的 128 B L2 sector 发布单调就绪水位（最多 3 条同 cluster lane 共享同一 sector，避免跨 die 同址读取串行化）。数据依赖决定的 predicate 在相应输入就绪后求值。

## AICore 逐行推进与预取

AICore 通过物理 lane 索引取得连续行区，普通任务和 Graph 内任务使用相同的业务行派发路径。控制行携带边界序号以及发起前必须完成的异步结算信息。验收时以 AICore 的实际执行格式和热循环为准，检查每条 lane 的业务与交接是否在同一个行序列中推进。

在前一条业务 kernel 启动前，定位同一 lane 的下一条可预取业务行，提前发起指令、只读派发绑定和参数描述预取。定位后继时可以越过普通交接控制行，但在 Graph 入口 `sync_all` 前停止跨边界预取，防止未物化的派发绑定提前进入非一致 Scalar DCache；Graph 入口 `sync_all` 确认对应实例就绪并发起会合后，立即在等待会合接收期间预取并准备首条 Graph 业务行。修改当前 lane 的 block 上下文要等前一个 kernel 返回。后继 kernel 的启动和实际输入读取须等硬件交接接收并完成内存排序。 [基线的后继预取](https://github.com/hw-native-sys/simpler/blob/2006a7bba8fdc3d6793ad8c6f1419ed9913641e2/src/a5/runtime/host_build_graph/aicore/calendar_loop.h#L1349)

## 硬件边界与空 lane

每个边界绑定一次硬件 `sync_all`，覆盖同一 launch 内的全部参与 lane。AIC/AIV 混合拓扑使用相同参与域和顺序的 MIX 会合。每条 lane 对每个边界恰好发起和接收一次，即使它在两侧都没有业务行。Host 在生成日历时校验参与者和边界次序，并选择与业务 kernel 同步标志隔离的运行时资源。A5sim 使用同一边界次序和参与集合的仿真同步。 [现有 AIC/AIV 硬件会合](../../../src/a5/runtime/host_build_graph/aicore/calendar_loop.h#L490) · [#3454 硬件交接](https://github.com/hw-native-sys/simpler/pull/3454)

空 lane 连续推进硬件交接。GM 内存排序在进入下一段业务和发出最终完成通知前执行。带诊断的执行在每次接收后执行内存排序。该条件由当前 lane 的日历行决定，对 Cube 和 Vector 使用同一规则。

Host 根据相位内依赖给任务分配完成通知。硬件交接覆盖跨边界依赖。需要通知的相位内依赖继续按日历执行业务行绑定的 DONE 或局部硬件同步。

- **上一相位有业务行**：在该 lane 最后一条业务行的完成路径发起。下一相位的首条业务行在接收后启动。
- **上一相位为空，更早有业务行**：由该 lane 更前的业务完成路径取得边界推进责任，按边界顺序处理到下一条业务行。
- **边界前一直为空**：从 lane 启动段取得边界推进责任，在 run `START` 后发起第一轮会合。
- **边界后一直为空**：继续处理余下边界，全部会合结束后进入退场。

沿用 #3454 的提前发起和后继接收方式。连续空段对应连续的交接控制行，lane 先接收上一轮，再发起下一轮。predicate 跳过业务行时，lane 仍执行其后的交接控制行。 [#3454 硬件交接](https://github.com/hw-native-sys/simpler/pull/3454)

硬件会合之前，每条 lane 必须完成本地业务的输出 fence。相位内登记的异步操作由日历指定的责任 lane 在进入会合前服务到逻辑完成，包含原本没有轮询后继的登记。完成条件的生产者必须位于当前相位或更早的相位。之后的业务行按已有内存可见性合同读取输入。使用缓存标量读取的 kernel 在访问复用地址前完成所需的 cache maintenance。 [任务完成合同](../../../src/a5/runtime/host_build_graph/README.md#task-completion)

## 失败与清退

容量或布局检查失败时在 bind 阶段返回；握手期拓扑/屏障表校验、启动短前缀拷贝或 Phase-0 首帧 Graph 预物化失败在 `START` 前拦截并直接清退。`START` 后的分段日历行拼装或流水 Graph 物化线程遇到错误时记录首个错误（及对应的 Graph 实例）并停止领取新工作，各 cluster 就绪 sector 在保留已成功发布实例水位的同时置失败位：尚未越过已就绪实例的慢 lane 仍可正常走完既有硬件边界，而到达未就绪实例入口 `sync_all` 的全部 lane 在发起硬件会合前统一退出；随后 supervisor 经现有 `EXIT` 路径清退 AICore 并锁存错误码。若设备执行期间有前序参与 lane 报错（`lane_error`）或触发调度超时，supervisor 在发起 `EXIT` 清退前同样中止未完成的流水准备并向全部 cluster 就绪 sector 广播 `(published_step << 1) | PERCOUNTER_GRAPH_READY_FAILED`，唤醒已进入后续未就绪 Graph 入口等待的快 lane 与空 lane，再通过设备退场证明决定预分配区何时可回收。 [启动失败处理](../../../src/a5/runtime/host_build_graph/aicpu/aicpu_executor.cpp#L264) · [退场和失败合同](../../../src/a5/runtime/host_build_graph/README.md#soc-sram-capacity)

## 验证与性能验收

- **流水展开与预分配**：核验每条 lane 单一连续行区的分段流式装配与整表装配逐字节一致，且各 Graph 入口 `sync_all` 越过前对应实例与行段均已完成绑定与发布。覆盖零 Graph、多个不同大小的 Definition、重复 Definition 使用不同实参，以及 GM 正好足够和容量不足。
- **AICore 执行器**：以基线无 Graph 逐行循环核对改动。删除 Graph shell、展开等待、Graph 切段和首行特判。普通业务行共用原执行路径，硬件交接通过日历内的通用控制行推进。
- **后继预取**：分别用 Cube→Vector 和 Vector→Cube 验证指令与只读绑定预取的发起时点早于前序业务 kernel 启动，并核对实际输入读取和 kernel 启动发生在交接接收后。
- **AICPU 并行度**：比较 A5 支持的最小 2 线程与全部已分配线程，记录每线程的 task 数、日历复制字节数与耗时。单个大型实例也有多线程参与。
- **硬边界**：覆盖首段为空、连续空段和整轮无业务的 lane，相邻 Graph、MIX、谓词跳过和 `defer_wait`。验证参与 lane 按同一边界序号各发起和接收一次，并且本卡上一相位的最后逻辑完成早于下一相位的首个 kernel。
- **恢复**：注入单实例展开失败和设备执行失败，分别核对 `START` 发布条件、清退结果、内存回收及后续 run 的恢复。
- **EP2 与 EP8**：分别自动分配 2 卡和 8 卡。各组用同一启动门协议，沿用对应归档的冻结输入和预编译业务 kernel 匹配口径，校验五项输出与 kernel 指纹。每组预热 10 轮、采样 100 轮，每轮取最慢 rank。

以 L0 AICore wall P50 为主指标，以 P95 观察波动。分别比较冷态和热态 Host bind、调度元数据 H2D 字节数、`START` 前 AICPU 准备时间及 GM 峰值。原 EP2 的 L3 泳道中，最后一次物化比首个 kernel 晚约 140–159 µs。用独立区间核对原来重叠的物化耗时、边界成本和前置展开后的调度收益。

补充 EP8 L2 采集中，Rank 2 的 `t394` 写出了 `g395t2` 读取的 `ffn_input`，设备通过 `Boundary 139 · SyncAll` 保证顺序。从 `t394` 最后一块 kernel 返回到 `g395t2` 最早启动是 4.257 µs，其中该 lane 收到交接后仍花了 2.635 µs。`Read row and wait for inputs` 包含读行、准备调用及可能的依赖等待。用 `dep_gen` 核对依赖，用独立 L3 区分行解析和调用准备，整轮性能以 L0 对照为准。

## 多 rank 共同相位评分

普通相位的合法候选由本地依赖窗口和 PGO 实测成本生成，Graph 定义及顺序保持不变。单任务前移与双任务移动之后，Host 在依赖窗口内重新检查单任务的前移和后移：相位成员的变化可能释放目标相位的 lane，或使先前的前移不再有收益。每次移动必须降低预测耗时。三个本地搜索阶段各最多重算日历 1,024 次，原相位与目标相位的重算都计入预算；没有合法目标的任务或任务对直接跳过。调用方可以通过 Host 侧的 `CalendarPhaseGroup` 显式声明本次 bind 的通信参与集合，以及有超时的等长 allgather 回调。不根据设备号、kernel 名称或固定 EP 数推断通信关系。没有参与集合的调用仍独立排布。

有共同参与集合时，所有 rank 先核对任务形状、依赖、初始相位和采样就绪状态，再交换候选成员关系并各自评估全部合法候选。保留单任务重新搜索前后的两个本地候选，避免本地改进排布排除共同评分更优的原候选。候选总分为各相位最慢 rank 的估计耗时之和，即 `sum_phase(max_rank(cost))`。选择的只是共同相位成员关系，各 rank 的 lane 排布、kernel 成本和本地 PGO 日历仍保持独立。未全部采样时保留初始成员关系，形状不匹配时各自排布，交换失败时 bind 失败而非让不同 rank 无声选取不同方案。独立成员关系按调用签名单独缓存；共同评分的成员关系按调用签名和参与集合 ID 缓存，仅在所有 rank 已选定同一成员关系时复用，不覆盖独立结果。

对声明了多 rank 参与集合、且含有同步启动任务的日历，PGO 在同一初始排布上收集三次有效观测后再训练。对无谓词、无异步完成的 `sync_start` 任务，按整个 cohort 的最大完成成本（相同则比较总成本）选择等待较少的一次完整观测；其他任务保留首次观测，不拼接不同观测中的单个 block。该规则只估计低等待条件下的执行成本，不假定 Host 已知具体跨卡通信边。候选仍以整张日历的依赖、lane 占用及交接事件重放评分，并须在三份原始完整观测上均不劣于初始排布，才可安装。普通日历和 Graph 内部日历使用同一规则；未声明多 rank 参与集合或没有上述同步任务时仍使用单次采样。
