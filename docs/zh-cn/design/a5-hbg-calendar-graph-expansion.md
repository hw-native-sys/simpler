# A5 HBG Graph 日历全展开与硬件边界设计

以复现选定的 Simpler 基线为起点。**AICPU 全展开后，AICore 拿到的就是无 Graph 的连续日历。** 每条 lane 用基线的无 Graph 逐行执行器消费这条日历。原 Graph 的进出口是日历中的通用 `sync_all` 控制行。

- **AICore 的改动以删除 Graph 专用逻辑为主。** 删除 Graph shell 的派发和完成记账、等待展开完成、按 Graph 切换 range，以及 Graph 首行特判。普通业务行的推进、依赖处理和后继预取复用基线无 Graph 路径。执行器只接入已展开的连续日历和通用 `sync_all` 控制行。
- **AICPU 负责在 `START` 前把整轮日历全展开。** 在 Host 预分配的 GM 中，各 AICPU 线程并行展开所有 Graph Definition 的实例，将 Graph 内任务、普通任务和交接控制行写到每条 lane 的同一条连续日历。发布时，业务行的 kernel 入口、实参和同步引用都已绑定，AICore 可以直接执行。

## 基线与执行合同

复现的无 Graph 组在编译期展开显式 Graph，整轮只有一个普通日历相位。同一 lane 在原逐行循环中用 `row + 1` 推进，并按业务行处理 DONE、MIX、`sync_start` 和延迟完成。日历全展开以这条普通执行路径为起点，在同一个循环中处理业务行和通用交接控制行。 [归档基线的逐行执行器](https://github.com/hw-native-sys/simpler/blob/2006a7bba8fdc3d6793ad8c6f1419ed9913641e2/src/a5/runtime/host_build_graph/aicore/calendar_loop.h#L1267)。EP8 对照使用相同冻结输入、业务 kernel 和 L0 统计口径，参见 [DSV4.1 benchmark](../../../.claude/skills/dsv41-scheduler-benchmark/SKILL.md)。

在归档基线 `2006a7bba` 上，DSpark 每轮调用 91 次 Graph。有 Graph 与无 Graph 的热态 AICore wall P50 在 EP2 为 12.047 与 10.761 ms，在 EP8 为 11.923 与 10.523 ms。EP2 单独采集的 L3 泳道显示约 0.92 ms 的全核空窗与 range 入场重合。AICPU 启动准备、硬件交接和 AICore 行推进分别计量。

Graph body 的全部业务行属于同一个相位。任何 lane 启动 Graph 内的第一条业务行前，前一相位的所有业务与逻辑完成条件必须结束。Graph 退出前，同样要求该 Graph 的业务与逻辑完成条件结束。相邻两个 Graph 可共用一次会合，作为前一个 Graph 的退出和后一个 Graph 的进入。

Host 依据外层 DAG 定相位顺序，将 Graph 的外部生产者放在进入边界之前，将外部后继放在退出边界之后。边界同步覆盖这些跨相位依赖，日历只需编码相位内的逐行依赖。Graph 的边界 tensor 绑定到调用方提供的实际地址。AICPU 展开参数时写入各实例独占的执行存储。业务 kernel 对共享 packed heap 的访问限定在对应 Graph 的进入和退出之间，因此不同实例可以复用这片内存。 [现行 Graph 边界](../../../src/a5/runtime/host_build_graph/README.md#graph-boundaries) · [Graph heap 生命周期](a5-hbg-calendar-graph-heap-reuse.md)

Host 复用基线的外层 DAG 规划和已有排布缓存，按合法顺序拼接普通任务与 Graph 的业务行。相位是 Host 的规划单位，用于决定硬件控制行的插入位置。AICore 从 lane 起点读到 lane 末尾，逐行处理业务和交接。AICore 的 task ID、dispatch 槽位和完成通知都按业务行分配。Graph 实例描述和展开进度留在 Host 与 AICPU。 [基线的相位规划](https://github.com/hw-native-sys/simpler/blob/2006a7bba8fdc3d6793ad8c6f1419ed9913641e2/src/a5/runtime/host_build_graph/host/calendar_phases.h#L159)

Graph invocation 描述符由 Host 和 AICPU 使用，保存 Definition、实例实参、相位和诊断身份。Host 用日历行和边界编号关联 Graph 诊断信息。最后一条物理 lane 在发起每个边界后发出一个进度 credit，各 lane 越过最后一个边界并完成本地工作后再发一个 credit。Supervisor 用同一个计数器观察运行进度，等计数达到边界数与 lane 数之和且异步操作全部结算后发起退场。Host 和 AICPU 启动阶段均校验总数能装入 SoC SRAM 的 24 位计数。

```mermaid
flowchart LR
    host["Host 排相位并预分配 GM"] --> args["AICPU 并行展开所有实例参数"]
    args --> rows["AICPU 并行写完最终日历行"]
    rows --> start["leader 发布 START"]
    subgraph lane["每条 lane 的连续日历"]
        before["前序业务行"] --> enter["交接控制行"]
        enter --> body["业务行"]
        body --> leave["交接控制行"]
        leave --> after["后继业务行"]
    end
    start --> before
```

## Host 预分配与 AICPU 并行展开

Host 按每条 lane 的业务行和交接控制行计算最终容量和起始偏移，计入 MIX/SPMD 多 block、多角色行及诊断记录。Host 在 GM 中预留每条 lane 的连续执行区、dispatch binding、参数和依赖存储，在 bind 时校验长度、对齐、偏移溢出及 SoC SRAM 资源配额。 [基线 Host 布局与分配](../../../src/a5/runtime/host_build_graph/host/state.h#L458)

使用同一排布模板的 Graph 实例共享只读源行和本地 MIX 表，各实例保留独立的参数、dispatch 绑定和计时数据。Host 复用已有模板和排布缓存，上传 Definition、实参、绑定及装配描述。预分配的最终 lane 执行区由 AICPU 写入。普通任务的已绑定行也装入同一条 lane 日历。纯普通任务的日历沿用基线的生成路径。 [Graph 实例与缓存](a5-graph-calendar-pgo-cache.md)

1. **初始化与绑定实例。** 各参与 AICPU 线程，包括 leader，领取 Graph 实例并填充实例独占的参数槽位和谓词引用。大实例可以分成不重叠的任务块并行处理。
2. **写出最终日历。** 按 lane 或互不重叠的行区分派写入，将普通行、Graph body 行和交接控制行写入最终位置。行内 binding、MIX 和同步引用按最终布局确定。
3. **统一发布。** 所有工作线程完成绑定和写入并汇合后，leader 发布一次 `START`。最终行区和绑定保留到设备退场。数据依赖决定的 predicate 在相应输入就绪后求值。

## AICore 逐行推进与预取

AICore 通过物理 lane 索引取得连续行区，普通任务和 Graph 内任务使用相同的业务行派发路径。控制行携带边界序号以及发起前必须完成的异步结算信息。验收时以 AICore 的实际执行格式和热循环为准，检查每条 lane 的业务与交接是否在同一个行序列中推进。

在前一条业务 kernel 启动前，定位同一 lane 的下一条可预取业务行，提前发起指令、只读派发绑定和参数描述预取。定位后继时可以越过交接控制行。预取规则适用于进入 Graph、离开 Graph、相邻 Graph 以及 Cube 或 Vector 的不同执行顺序。修改当前 lane 的 block 上下文要等前一个 kernel 返回。后继 kernel 的启动和实际输入读取须等硬件交接接收并完成内存排序。 [基线的后继预取](https://github.com/hw-native-sys/simpler/blob/2006a7bba8fdc3d6793ad8c6f1419ed9913641e2/src/a5/runtime/host_build_graph/aicore/calendar_loop.h#L1349)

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

容量或布局检查失败时在 bind 阶段返回。展开线程遇到错误时记录首个错误和对应的 Graph 实例，停止领取新工作。已领取的写入者退出并汇合后，leader 经现有 `EXIT` 路径清退 AICore。整轮 `START` 只在所有阶段成功后发布。若设备执行期间有参与 lane 失效，沿用现有 abort 与 watchdog 清退协议，通过设备退场证明决定预分配区何时可回收。 [启动失败处理](../../../src/a5/runtime/host_build_graph/aicpu/aicpu_executor.cpp#L264) · [退场和失败合同](../../../src/a5/runtime/host_build_graph/README.md#soc-sram-capacity)

## 验证与性能验收

- **AICPU 全展开与预分配**：核验 `START` 前每条 lane 已有一条完整、连续、绑定完成的日历。覆盖零 Graph、多个不同大小的 Definition、重复 Definition 使用不同实参，以及 GM 正好足够和容量不足。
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
