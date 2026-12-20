# PerCounter 2.0 相对 A5 Calendar 改了什么

**Host 仍为每个物理核排一张日历，再把允许换核的工作放入同卡共享池。** 空闲核能提前执行别的任务的就绪 block。原日历行保留，负责兜底执行和本核的同步。相同的 block 只计算一次。

- 看实现，先读[一个例子](#example)、[Host 建池](#host)、[票池布局](#layout)和[单核主循环](#loop)。
- 看并发正确性，读[普通票](#ordinary)、[MIX](#mix)、[cohort](#cohort)、[两者结合](#both)和[保证范围](#limits)。
- 看改动范围，读[版本口径](#versions)、[实测与覆盖](#evidence)和[逐文件清单](#files)。文中伪代码省略了地址、越界和错误码检查。

<a id="versions"></a>
## 1. 对照版本

| 对象 | 固定版本 | 用途 |
| --- | --- | --- |
| 官方 `upstream/main` | [c28282ee2](https://github.com/hw-native-sys/simpler/tree/c28282ee2a6c8d7341279b8f5f2eefb7f809541a/src/a5/runtime) | 写文档时最新主线，A5 下没有独立的 `percounter` 目录 |
| 集成分支 `integrate/percounter-v2` | [1bdfe1412](https://github.com/deciding/simpler-percounter/tree/1bdfe14122383ab5e472eef91e552d94a216fa0b/src/a5/runtime/percounter) | 本文说明的全部代码，含此前的多次提交 |
| 双方共同基点 | [629031137](https://github.com/hw-native-sys/simpler/tree/6290311379dfec7d96c477d34d27e8c5f09a3b8b/src/a5/runtime/host_build_graph) | 用来分离本分支引入的变化和分支分开后的主线更新 |

两个版本直接对比有 **764 个文件**不同。双方分开后主线有 22 个独有提交，本分支有 24 个。本分支相对共同基点共改动 **36 个文件，新增 12,056 行、删除 88 行**，不含本文。这个数字包含复用的 Calendar 实现、测试和工具。

主线另有 [Calendar 缓存拆分](https://github.com/hw-native-sys/simpler/commit/83676f168)、[启动准备优化](https://github.com/hw-native-sys/simpler/commit/453b27aa6)、[将启动参数预取推迟到 START](https://github.com/hw-native-sys/simpler/commit/c28282ee2) 等变化。本分支使用自己树中的 HBG（`host_build_graph`），没有自动获取这些更新。下文不把主线独有的变更计为动态池改动。

```bash
# 在含上述提交的仓库内复核，固定散列可避免新提交改变结果
git diff --stat c28282ee2 1bdfe1412
git diff --stat c28282ee2...1bdfe1412
# 在 1bdfe1412 的工作树里，只看 AICore 相对同版 Calendar 的逻辑增量
git diff --no-index src/a5/runtime/{host_build_graph,percounter}/aicore/calendar_loop.h
```

<a id="example"></a>
## 2. 一个 block 换核后，谁负责什么

| 执行环节 | 主线 HBG Calendar | PerCounter 2.0 |
| --- | --- | --- |
| 排序与放置 | Host 生成每个核的工作顺序，可按 PGO 实测时长改计划 | 沿用集成版 Calendar 的计划，另给部分行发可领取的票 |
| 选下一个任务 | 按本核的计划推进 | 安全位置可先做共享池中其他任务的 block |
| 确认输入 | 可利用固定前后次序、本地交接、屏障或计数 | 原行保持原协议，帮忙核要能独立读到所有必要前驱的完成信号 |
| 多核协作 | 参与者由日历指定 | 可移动的 MIX 在同一 cluster 内临时凑齐角色，非全宽 cohort 可临时凑齐整组 |
| 完成与退出 | 执行核按本行协议发布完成和进度，完成退出等待 | 执行者发布计算完成，原核负责物理交接，空闲核退出前还能探票 |

假设任务 B 依赖 A，B 的第 3 个 block 原来排在 AIV 7 上。AIV 7 正在做 X，AIV 12 的下一行 Y 还缺输入。下面的例子假定两条 AIV 都允许在此处帮忙。

```text
Calendar
    AIV 7     做 X ───────────────→ 等 A 完成 → 做 B[3] → 通知后继 → 原核交接
    AIV 12    等 Y 的输入 ───────────────────────────────────────→ 做 Y

PerCounter
    AIV 7     做 X ───────────────→ 到达 B[3] → 读到已完成 → 原核交接
    AIV 12    等 Y → 查到 A 已完成 → 抢到 B[3] → 做 B[3] → 写 DONE 和完成标记 → 再查 Y
```

- **任务和 block 都能换。** 一张普通票指定 `(task, block_index, block_count)`。核可以接到来自不同任务的票。没有重新切 tile，也不把整个任务一次性交给一条核。
- **原核和帮忙核共用一张票。** 两者同时到达时，原子操作选一个执行者。无人抢走时，原核照常处理。抢走后，原核仍按日历经过这一行。
- **计算完成与物理交接分开。** DONE 表示给依赖此任务的计数器贡献一次完成量。某些等待者还在等原 cluster 的信号，例如原 AIC 的 `cube_progress`，只有原核能发。

这个例子也说明了代价。若 AIV 12 开始做 B[3] 后 Y 立刻就绪，Y 会被推迟到 B[3] 返回。设备没有抢占正在运行的 kernel，换核次数多也不保证整图更快。

<a id="host"></a>
## 3. Host 怎么决定哪些任务入池

### 3.1 先按调用筛选，再检查整图

入口在 [state.h](../../../src/a5/runtime/percounter/host/state.h#L413)，判据在 [calendar_call_is_movable](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L28) 和 [建表前的整图检查](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L658)。一次调用是图中的一个任务，同一个 kernel 出现十次就判十次。

```text
phases = Calendar 根据原始依赖图划分阶段
if phases 只有一个且没有嵌套 Graph 调用
    for 每次调用 t
        movable[t] = t.active_mask 非零
                     且未开启 slot.task_attrs.allow_early_resolve()
                     且没有条件执行 has_predicate、延迟完成 may_defer
                     且不是阶段锚点 phase_anchor、没有 inline_completed
    如果没有候选，清空候选表

plan = 沿用 Calendar 的初始计划或 PGO 缓存计划
dynamic = 候选表非空 且只有一个输入阶段 且无嵌套 Graph
          且本次不采集计划训练样本 且没有开启 PMU
          且阶段内每个任务都有活跃角色、都没有条件执行和延迟完成
if !dynamic
    本次不建票，沿用固定行
```

`early_resolve` 等标记只会排除对应的调用。阶段中哪怕只有一个 `may_defer` 或 `has_predicate`，也会关掉整阶段建池。PGO 训练采样轮不建池，命中缓存或关闭 PGO 时仍需逐项检查。

**没有新增打包步骤。** Host 在运行时读取原有的调用属性和依赖边。无需修改 PyPTO、为 kernel 写可换核声明或提供离线名单。`tools/benchmarks/percounter_admission.py` 只用于独立诊断，它的判断不控制运行时。

### 3.2 看角色和宽度

[claimable_shape](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L42) 使用实际 cluster 数 N。一个 cluster 有 AIC、AIV0、AIV1 三个角色，占掩码的第 0、1、2 位。纯 AIV 工作可在两条 AIV 上运行。

| 工作 | 掩码 `active_mask` | 不要求整组到齐 | 要求整组到齐 `sync_start` |
| --- | --- | --- | --- |
| 纯 AIC | 1 | 可继续检查 | 1 < block 数 < N |
| 纯 AIV | 2 | 可继续检查 | 1 < block 数 < 2N |
| MIX，多角色同 cluster | 3、5、6、7 | 可继续检查 | 1 < block 数 < N |

```text
if !movable[t] 或角色组合不支持
    保留原日历
if t.sync_start 且 (宽度 <= 1 或 宽度 >= 对应容量)
    保留原日历
否则检查前驱
```

例子取 N = 32。64 个普通 AIV block 可继续检查，64 个要求整组启动的 AIV block 固定。掩码 6 是 AIV0 与 AIV1 在同一 cluster 协作，也走 MIX 协议。

### 3.3 换核后，怎么知道数据已经就绪

[Host 补齐可读信号](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L665) 和 [add_claim_tables](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L70) 分两次处理。原日历有时只靠两个物理核间的屏障传递完成信息，第三个核无法直接看到该屏障。

```text
for 每个通过上述检查的任务 T
    必查前驱 = T 的直接前驱，去掉其他直接前驱已经依赖的祖先
    标记这些前驱需要可读的 DONE
生成完成计数表时，保留原物理屏障
对需要被读的前驱，取消“只有屏障就可以省掉 DONE”的优化

for 每个候选 T
    waits = []
    for P in 必查前驱
        if P 有独立完成槽
            加入 P 的完成计数阈值
        else if 有包含 P 的合并完成组，组内无延迟完成，且所有成员都是 T 的祖先
            加入全组完成阈值，相同组只检查一次
        else
            放弃 T 的所有动态票
    所有前驱都能检查时，为 T 保存 waits
```

例如 A → B → T 还有 A → T，只需读 B。若 A、B 共用完成槽，T 只依赖 A，等待整组会额外要求 B 先结束。特别是 B 又依赖 T 时会成环，因此这个合并槽不能用来放行 T。

[原有 calendar_bind.cpp](../../../src/a5/runtime/host_build_graph/host/calendar_bind.cpp#L81) 把等待项转换为通知地址和目标值。票的归属放在全局内存 GM，前驱是否完成通过通知计数器判断，两者用途不同。

### 3.4 哪些 block 最终发票

[逐行建表](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L151) 保留原行，在旁边建索引。普通池按日历行遍历顺序写入，MIX 按任务和 block 编号建表，纯 cohort 按任务建组。

```text
for 原日历里的每一行 r
    如果任务没通过，保留固定行
    如果是 MIX，把这一角色的执行参数填进该 block 的共用票
    否则如果是 cohort，把行接到整组的 block 记录
    否则如果是本核第一行、无前驱、无等待、无本地汇合且无需输入交接
        保留给本核作为起步工作，不放入普通池
    否则
        生成普通票和只含计算参数的副本，去掉原核专属的交接信息
    把票地址和类型记在原行旁边
核对 MIX 每个 block 的角色齐全、无重复、原 cluster 一致
把共享池地址和本核原行索引交给对应的核
```

因此同一任务可能只有部分 block 入池。首行保留和设备启动时优先检查本核首行是两条规则，后者也能用于有前驱但输入已经就绪的普通首行。

[批量派发](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L538) 由开发常量 `enable_batch_dispatch = false` 关闭。PerCounter 在本次执行表副本上清除批量窗口，不改缓存模板。即使空池，PerCounter 配置也可能和 HBG Calendar 有差异。

<a id="layout"></a>
## 4. 谁共享什么，数据放在哪

每个 rank（这里是一张卡上的一次执行）最多有五份共享表。32 个 cluster 时，32 条 AIC 共享一个普通 AIC 池，64 条 AIV 共享一个普通 AIV 池。没有按 cluster 再切小池，也没有跨卡领票。

| 共享表 | 谁读 | 领取单位 | 如何定执行权 |
| --- | --- | --- | --- |
| 普通 AIC、普通 AIV 各一份 | 对应类型的核 | 一个逻辑 block | 抢 `CalendarBlockClaim.state` |
| 纯 AIC cohort、纯 AIV cohort 各一份 | 对应类型的核 | 同一任务的整组 block | `CalendarCohort.enrollment` 决定整组动态或整组原位 |
| MIX 一份，含 MIX cohort | 同一 cluster 内的参与角色 | 每个 block 一个 cluster | 独立 MIX 抢 `owner`，MIX cohort 先整组决策 |

[calendar_wire.h](../../../src/a5/runtime/percounter/runtime/scheduler/calendar_wire.h#L130) 定义 Host 写、设备读的布局。下表列出理解协议需要的字段。

| 位置 | 字段 | 用途 |
| --- | --- | --- |
| GM 的 `CalendarLane` | `helper_range_offset`、`cohort_pool_offset`、`mix_pool_offset` | 指向本核可访问的三类表，缺省为 0 |
| GM 的原行索引 | `claim_offsets_offset` → 每行一项 | 值 0 表示固定。非零时低两位 0、1、2、3 依次代表普通、MIX、纯 cohort、MIX cohort |
| GM 的普通票 | `state, waits_offset, wait_count` | 所有权和完整的输入检查表。对应执行行给出参数位置与 block 编号 |
| GM 的 MIX 票 | `home, owner, mask, dispatch[3], finished[3], credit_mask, cohort` | 原 cluster、获胜 cluster、角色、各角色执行参数、完成标记、谁写 DONE、所属组 |
| GM 的整组记录 | `enrollment, width, blocks_offset, completed` | 第几次报名、需要几人、各 block 记录、已完成多少 block |
| cluster 内的 SSBUF | `CalendarMixHandshake.proposal, index, ack[3]` | 两条本地邀请通道，分别由 AIC 或 AIV0 主持 |
| 每条核自己的局部变量 | `cursor`、`mix.cursor`、`cohort.cursor` | 下次查哪张票。普通池和 MIX 可绕回，纯 cohort 按组向前 |

<a id="loop"></a>
## 5. 一条核什么时候查池，什么时候执行日历

[打开各池](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L1939) → [首行与逐行检查](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L2040) → [等待输入时帮忙](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L2351) → [尾扫和退出](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L2969)。

```text
如果本核没有池和原行票索引，走 Calendar 的固定执行路径
普通池存在时，cursor = 物理 worker 编号 % 普通票数
如果本核没有日历行，启动时顺扫一次普通池

for 本核下一行 r
    可帮忙 = 存在可探的池 且没有预绑定的调用、已发出的边界、
             待释放的 MIX 或已发出的入口屏障
    if 可帮忙 且有普通池 且不是已就绪的普通首行
        探一次普通池，默认只看一张票
    如果 r 属于 cohort，先确定整组由谁执行
    if 此处可帮忙，且 r 只需读取可安全轮询的输入阈值
        while 该阈值还没满足
            尝试当前纯 cohort
            探普通池
            若本次普通池没做成工作且输入仍未就绪，尝试 MIX
    继续 Calendar 原本的绑定、输入检查和同步
    根据 r 的票决定本核执行或等待其他核完成
    完成本核应发的物理信号，推进到下一行

日历走完且完成交接后
    处理剩下的纯 cohort，直到各组都已决定
    继续帮助 MIX，直到各票都有 owner
    有普通池、有原行且没有阶段边界时，从当前 cursor 最多再绕一圈
        每段至多 16 张，段间按 EXIT 轮询间隔检查是否停扫
    继续原来的退出等待和退休流程
```

- 普通池探测预算由 `PERCOUNTER_DYNAMIC_PROBES_PER_CALENDAR_CHECK` 控制，默认 1。看了第 i 张，无论成功、未就绪还是被抢走，下次都从 i+1 开始，到末尾绕回。未就绪的票没有被删除。
- 等输入时帮忙只开放给满足条件的等待点。同步启动、控制行、条件行、输入协作、屏障接收、本地汇合等路径保留原协议。MIX 邀请检查不会在每条日历行上无条件执行。
- [Host 保留空闲核](../../../src/a5/runtime/percounter/host/state.h#L1035) 参与领票。普通尾扫借用原有 EXIT 检查，按 384 个设备计时 tick 限频。收到 EXIT 可提前停扫，仍须走退出流程。

<a id="ordinary"></a>
## 6. 普通 AIC 和 AIV 怎么保证只做一次

[帮忙核](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L1532) 先查输入再领票。[原核](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L2834) 走到对应行时也要争同一个状态字。CAS 是原子比较并交换，只有状态仍等于预期值的核能改写成功。

```text
帮忙核检查票 B[3]
    如果 state != 0 或任一输入计数还没到目标，跳过
    如果 CAS(state, 0 → 1) 失败，跳过
    用原 block_index 和 block_count 调用 kernel
    按 dispatch.done_add_cmd 发布完成量
    写 state = 2 + 实际 worker 编号

原核走到 B[3]
    如果 CAS(state, 0 → 1) 成功
        按 Calendar 执行，发布完成量和原核信号，写 state = 2 + 本核编号
    否则
        完成本行输入交接，等 state >= 2，做内存屏障
        跳过计算和重复 DONE，补齐原核进度与应发的屏障
```

[signal_home_progress](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L2662) 处理本核的 Cube 到 Vector 通知和 `cube_progress`。曾经远端 DONE 已发布，原核却漏发本地信号，导致 EP2 超时。[d67f62474](https://github.com/deciding/simpler-percounter/commit/d67f62474) 把这两个职责分开。

<a id="mix"></a>
## 7. 非 cohort 的 MIX 怎么换 cluster

[初始化和邀请](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L1717) 在 cluster 的 SSBUF 中进行，[抢票和完成](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L1819) 使用 GM。最低活跃角色是代表，有 AIC 时由 AIC 主持，掩码 6 由 AIV0 主持。AIV1 只响应邀请。

```text
初始化
    各角色清自己写的 proposal 或 ack，做内存屏障，再写本轮 GM initialized
    首次看到对方 initialized 后做内存屏障，才读取对方 SSBUF

代表
    从 cluster 编号 % 票数起轮转，跳过自己不主持、原地、已被领或输入未齐的票
    等所需角色都已初始化才发邀请，编号耗尽则停止发新邀请
    offer = 4 × 下一代编号
    先写 index，再用 release 发布 proposal = offer
    最多检查 64 轮本次邀请的 ACK
    只有收齐才尝试 CAS(owner, 0 → 本 cluster 编号 + 1)
    用 release 发布成功 offer + 1 或取消 offer + 2

参与者
    用 acquire 读邀请，读 index，确认自己在 mask 内并再次核对邀请号
    用 release 写自己的 ACK = offer，此后等决定，不能改做其他事
    只有用 acquire 读到恰好 offer + 1 才执行

获胜 cluster
    每个参与角色执行同一 block 的对应子核，按 credit_mask 写 DONE
    各自写 finished[角色]，代表等所有同伴完成后才复用通道
原 cluster
    每个参与角色在原行尝试把 owner 从 0 改成本 cluster 编号 + 1
    抢到或读到自己 cluster 已获胜就按原协议执行
    否则等远端对应角色 finished，再完成本地交接
```

`release/acquire` 用来保证看到新邀请时也能看到此前写入的索引。代号区分同一轮执行里的新旧邀请，初始化标记隔离不同启动残留。64 轮只限制代表收集 ACK 的时间，已确认参与的核不能自行超时离队。

<a id="cohort"></a>
## 8. 非全宽纯 cohort 怎么防止只领走半组

[报名和撤销](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L1600) 把代号放在 64 位 `enrollment` 的高 32 位，把人数或最终决定放在低 32 位。以宽度 4 为例，前三个报名者不能提前跑 kernel，否则第四个核还没空出来时可能相互等待。

```text
帮忙核
    只看当前组，组已有最终决定就推进游标，输入未齐就返回
    读 (epoch, k)，自己计划执行 block k
    CAS 到 (epoch, k + 1)，最后一人直接 CAS 到 (epoch, DYNAMIC)
    报名成功后，只有读到同一 epoch 的 DYNAMIC 才能开跑
    等待达到 128 次后可尝试 CAS 撤销这一轮，改为 (epoch + 1, 0)
        若代号耗尽则决定 HOME，若 CAS 输给成功提交则服从最终决定
    看到换代或 HOME 就退出此次报名，不计算
    成功时执行 block k，按需写 DONE，写 finished，屏障后 completed 加一

原日历行
    若尚未决定，用 CAS 决定 HOME
    HOME     → 所有 block 留在原位，走原 Calendar 的整组启动协议
    DYNAMIC  → 做原行输入交接，等 completed == width，补发原核信号
```

`HOME` 和 `DYNAMIC` 一旦写入就不能反转。撤销只针对尚未凑齐的一次报名，不能撤销已提交的工作。旧报名者即使延迟到下一轮才醒来，也不能拿旧 block 编号执行。

<a id="both"></a>
## 9. 非全宽 MIX cohort 怎么合并两层握手

[calendar_mix_cohort_reserve](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L1703) 把一个凑齐角色的 cluster 当成一名报名者。宽度 4 的 1C2V 需要四个 cluster，每个含三个角色。整组人数只数到 4。

```text
先用 MIX 邀请凑齐本 cluster 的全部角色
代表代替整个 cluster 参加 cohort 报名
如果报名撤销或转为 HOME，代表取消本地邀请
如果整组决定 DYNAMIC
    最终票号 = 本任务第一张票号 + 报名得到的 block 编号
    代表写最终票的 owner，更新 SSBUF index，然后发布成功
    各参与者重读最终 index，再执行对应角色并写各自的 finished
    代表等本 cluster 全部完成后，只给组的 completed 加一次
原日历行按组的 HOME 或 DYNAMIC 决定执行或等整组完成
```

这里不能先独占一个 MIX block 再等整组，否则原位和动态可能各拿半组。也不能沿用邀请时的票号，因为最终 block 编号由整组报名顺序决定。

<a id="limits"></a>
## 10. 正确性边界与额外开销

| 风险 | 当前处理 | 代价或限制 |
| --- | --- | --- |
| 多个核同时看到输入就绪 | 普通票用一次原子抢占，MIX 由整 cluster 获得执行权 | 多核可能重复读状态、查同一组输入、争同一个 GM 字 |
| 只在原核看得见前驱完成 | 为动态消费者保留可读计数，原日历交接仍执行 | 某些 Calendar 能省掉的 DONE 需要恢复 |
| 核已经欠下本地握手却去帮忙 | 只在允许的位置探票，参与者确认邀请后不能离开 | 可能错过空档，原核也可能要等实际执行者返回 |
| 部分参与者互相占住资源 | MIX 未收齐则取消，cohort 未凑齐可撤销，原行可决定 HOME | 报名、撤销和跨核可见性都需要额外读写 |
| 读到上一轮的邀请或报名 | 初始化标志、内存屏障、代号、精确匹配决定 | 增加初始化和通道复用等待 |
| 无人再次探到未就绪的票 | 保留原行，按原协议兜底 | 原日历遍历、输入交接以及部分等待仍在 |

**前提** 是提交方已把影响进度的依赖表达完整，允许移动的工作能在兼容核上独立执行。运行时不会分析 kernel 内部隐藏的等待，不会重新推断未声明的读后写依赖，也不在不同 rank 之间构建全局等待图。

例如某个 kernel 内部忙等另一张卡的信号，但图上没有声明这个等待，Host 就无法通过上述判据排除环。这里的保护针对协议自身的重复执行、半组占用和旧信号，不能据此承诺任意多卡程序都无死锁。

[calendar_completion_guards_orderable](../../../src/a5/runtime/percounter/host/calendar_image.cpp#L1134) 可以把行顺序、已声明的输入、本地汇合、整组报到和额外等待放到同一张图中检查环。当前调用方在单测里，线上建池没有逐票调用它。

```text
测试中检查额外等待
    创建事件图，添加原日历和候选等待边
    反复取出没有未满足前驱的事件，释放其后继
    所有事件都能取出才通过
```

<a id="evidence"></a>
## 11. 如何确认发生了动态执行

[审计代码](../../../src/a5/runtime/percounter/host/state.h#L895) 在 `SIMPLER_CALENDAR_CLAIM_AUDIT` 存在时启用。审计与性能计时分开跑，避免回读 GM 和输出日志影响计时。

```text
Host 判定时按每 128 次调用打印一段候选位图
任务执行结束后，回读本次创建的票和组
普通或纯 cohort    实际 worker = 完成标记 - 2
MIX 或 MIX cohort  实际 cluster = owner - 1，核对各参与角色是否完成
按票统计 block，按 task 去重统计调用
实际位置与原位置不同才算换核，非法状态单列
```

[2026-12-18 A5 双卡记录](percounter-v2-integration-plan.md#L23) 对照的是**本集成分支内的 HBG Calendar**。这组数据没有测 `c28282ee2` 上新主线的速度，也不能单独测出某一项握手的成本。

| 用例 | 每 rank 初筛候选调用 | 入池调用 / 总调用 | 入池逻辑 block / 总数 | 入池 AIC / AIV / MIX | 每 rank 每轮实际换核 block |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSV4.1 HT | 553 | 288 / 559 | 7,732 / 16,338（47.33%） | 453 / 7,087 / 192 | 5–11，平均 7.17 |
| DSV4.1 LL | 146 | 135 / 1,159 | 2,467 / 22,932（10.76%） | 238 / 1,958 / 271 | 15–21，平均 18 |

| 设备时延，毫秒 | Calendar P50 | PerCounter P50 | P50 差值 | Calendar P90 | PerCounter P90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HT | 10.867 | 11.195 | +0.328（+3.02%） | 10.903 | 11.237 |
| LL | 7.614 | 7.823 | +0.209（+2.74%） | 7.698 | 7.883 |

HT 开 PGO，预热 4 轮后计时 100 轮，每轮取较晚发射的 rank。LL 关闭 PGO，31 轮去掉首轮，每轮取两卡较大值。HT、LL 分别另跑 6、3 轮审计。

两组通过原生校验，审计没有无效领取。**观察到的换核全是普通 AIC 和 AIV**，没有 MIX 换核，也没有 cohort 入池。这两组整图不能证明后两种协议的性能，相关正确性用定向小图和并发单测检查。

[设备端入口](../../../src/a5/runtime/percounter/aicore/calendar_loop.h#L3081) 对带票路径要求普通同步调用，遇到不支持的诊断或 profiling 编译配置会报 `INVALID_ARGUMENTS`。有实际票时，Host 不导出固定放置分析用的 `placement_tasks`，不可用原日历冒充实际执行的泳道图。

<a id="files"></a>
## 12. 逐文件清单与伪代码

以下 36 个文件按职责归类。表中伪代码概括各文件相对共同基点的工作，运行时具体分支见第 3 至 9 节。文件名均可点击。

### 12.1 独立运行时的 7 个文件

`SIMPLER_BUILD_PERCOUNTER=1` 控制是否纳入默认构建。运行时另用 `runtime="percounter"` 选择。没有为调度增加独立的 AICPU 代领线程，仍使用 HBG 的启动、监控和退出机制。

| 文件 | 改动 | 伪代码或文档用途 |
| --- | --- | --- |
| [src/a5/runtime/percounter/build_config.py](../../../src/a5/runtime/percounter/build_config.py) | 构建时叠加私有文件 | 收集 HBG 的 .cpp 和 .h → 同路径优先用私有文件 → 建符号链接树 → 重映射构建路径 |
| [src/a5/runtime/percounter/runtime/tensor.h](../../../src/a5/runtime/percounter/runtime/tensor.h) | 沿用 Tensor 定义 | 直接包含 HBG 的 tensor.h |
| [src/a5/runtime/percounter/host/state.h](../../../src/a5/runtime/percounter/host/state.h) | Host 判断、下发和回读 | 取每次调用的属性 → 生成 movable → 交给原计划 → 有票时保留空闲核 → 可选回读执行者 |
| [src/a5/runtime/percounter/host/calendar_image.h](../../../src/a5/runtime/percounter/host/calendar_image.h) | 扩展 Host 侧输入和结果 | RangeCalendarInput 增加 movable_tasks → RangeCalendarImage 保存 claims 和原位置，声明额外等待检查接口 |
| [src/a5/runtime/percounter/host/calendar_image.cpp](../../../src/a5/runtime/percounter/host/calendar_image.cpp) | 建票、补齐可读输入、处理窗口 | 筛形状 → 标记要读的 DONE → 查独立或合并计数 → 分配票和原行索引 → 写各核入口 |
| [src/a5/runtime/percounter/runtime/scheduler/calendar_wire.h](../../../src/a5/runtime/percounter/runtime/scheduler/calendar_wire.h) | 定义 Host 与核共享的数据结构 | 扩展 CalendarLane → 按低两位解码票类型 → 寻址普通票、MIX 票或组记录 |
| [src/a5/runtime/percounter/aicore/calendar_loop.h](../../../src/a5/runtime/percounter/aicore/calendar_loop.h) | AICore 实际选择和执行 | 首行检查 → 安全点探池 → 抢票或整组决定 → 执行一次 → 原位交接 → 尾扫 |

在这个快照内，把私有文件与同路径 HBG 文件直接比较，`calendar_loop.h` 为 +697/−9，`calendar_image.cpp` 为 +358/−1，`state.h` 为 +133/−2，`calendar_image.h` 为 +29/−0，`calendar_wire.h` 为 +47/−1。读代码时用这五组同名文件比较，能跳过大量共用逻辑。

### 12.2 构建、运行时接入和 HBG 公共代码的 10 个文件

| 文件 | 改动 | 伪代码或文档用途 |
| --- | --- | --- |
| [python/simpler/worker.py](../../../python/simpler/worker.py) | 认可 PerCounter 配置 | A5 L2/L3 Worker 和 ChipCallable 允许 disable_pgo → Host-source 与 URMA 域接受 percounter |
| [simpler_setup/kernel_compiler.py](../../../simpler_setup/kernel_compiler.py) | 选择编排编译器 | 若是 A5 或 A5Sim 的 percounter，返回 host_gxx |
| [src/a5/platform/onboard/aicore/CMakeLists.txt](../../../src/a5/platform/onboard/aicore/CMakeLists.txt) | 兼容符号链接源码树 | 解析 task_profiled 的真实路径 → 两套运行时的 Cube 派发都加 -fno-jump-tables |
| [src/a5/platform/onboard/host/comm_hccl.cpp](../../../src/a5/platform/onboard/host/comm_hccl.cpp) | 复用通信初始化 | runtime 为 HBG 或 PerCounter 时走同一 hbg_urma 路径 |
| [src/common/platform/onboard/host/device_runner_base.cpp](../../../src/common/platform/onboard/host/device_runner_base.cpp) | 绑定已有输入缓存信息 | 若是两种运行时之一，调用 bind_registered_input_cache_proofs |
| [src/common/platform/shared/host/chip_swimlane_collector.cpp](../../../src/common/platform/shared/host/chip_swimlane_collector.cpp) | 识别泳道图类型 | A5 或 A5Sim 且运行时为两者之一 → 按 Calendar 格式导出 |
| [src/a5/runtime/host_build_graph/host/calendar_barriers.cpp](../../../src/a5/runtime/host_build_graph/host/calendar_barriers.cpp) | 复用事件图 | 移出文件内的 CalendarCutGraph 定义 → 引入公共头，原屏障规划继续使用 |
| [src/a5/runtime/host_build_graph/host/calendar_cut_graph.h](../../../src/a5/runtime/host_build_graph/host/calendar_cut_graph.h) | 提取事件图实现 | 加边并计入度 → 拓扑排序 → 检查是否所有事件可排 |
| [src/a5/runtime/host_build_graph/host/profiling.h](../../../src/a5/runtime/host_build_graph/host/profiling.h) | 扩展采集接口 | retain_profile_state 可选接收 placement_tasks，缺省为空 |
| [src/a5/runtime/host_build_graph/host/profiling.cpp](../../../src/a5/runtime/host_build_graph/host/profiling.cpp) | 导出固定放置模型所需信息 | L2、无嵌套、提供输入且无条件或延迟任务 → 写 mask、blocks、sync_start、fanin |

### 12.3 验证、离线分析和交接的 19 个文件

这里的离线报告和固定核下界工具都不参与线上抢票。固定核工具保持每条核上实测的先后顺序，用原始 tick 计算依赖允许的最早结束时刻。

| 文件 | 改动 | 伪代码或文档用途 |
| --- | --- | --- |
| [tests/st/a5/percounter/partial_cohort/kernel.cpp](../../../tests/st/a5/percounter/partial_cohort/kernel.cpp) | 真机测试 kernel | 按角色记录物理核、次数、时间 → 带上限地等同组参与者 → 写回结果 |
| [tests/st/a5/percounter/partial_cohort/orch.cpp](../../../tests/st/a5/percounter/partial_cohort/orch.cpp) | 构造定向小图 | 提交全宽前缀 → 提交 8 个宽度 4 的组，输出互不重叠 |
| [tests/st/a5/percounter/partial_cohort/test_partial_cohort.py](../../../tests/st/a5/percounter/partial_cohort/test_partial_cohort.py) | 检查整组语义 | 切换纯 AIC、AIV 和 MIX 掩码及慢核分布 → 验次数、物理核、角色和输出 |
| [tests/ut/cpp/a5/runtime/CMakeLists.txt](../../../tests/ut/cpp/a5/runtime/CMakeLists.txt) | 控制单测构建 | SIMPLER_BUILD_PERCOUNTER=1 才加入 percounter 测试目录 |
| [tests/ut/cpp/a5/runtime/percounter/CMakeLists.txt](../../../tests/ut/cpp/a5/runtime/percounter/CMakeLists.txt) | 单测复用生产文件选择规则 | 逐文件优先私有实现 → 其余拷贝 HBG → 编译模拟测试 |
| [tests/ut/cpp/a5/runtime/percounter/test_hbg_calendar_execution.cpp](../../../tests/ut/cpp/a5/runtime/percounter/test_hbg_calendar_execution.cpp) | 覆盖执行和竞态 | 构造冲突顺序、原核与远端竞争、旧邀请、撤销与最后报名并发、尾扫退出 → 断言唯一决定与进度 |
| [tests/ut/py/test_chip_worker_args.py](../../../tests/ut/py/test_chip_worker_args.py) | 验证 PGO 配置与注册 | 两级 Worker 分别注册默认和关闭 PGO 的 callable → 核对身份和重复注册 |
| [tools/benchmarks/percounter_admission.py](../../../tools/benchmarks/percounter_admission.py) | 可选离线诊断 | 读取图、提交点、源码和 IR → 对照角色、特殊调用、无序重叠 → 只输出 decisions.json 和统计 |
| [tests/ut/py/test_percounter_cohort_admission.py](../../../tests/ut/py/test_percounter_cohort_admission.py) | 纯 cohort 诊断用例 | 构造不同角色的同步提交 → 核对解析出的槽位 |
| [tests/ut/py/test_percounter_mix_admission.py](../../../tests/ut/py/test_percounter_mix_admission.py) | MIX 诊断用例 | 遍历掩码 → 检查每个活跃角色的诊断结果 |
| [tests/ut/py/test_percounter_schedule_admission.py](../../../tests/ut/py/test_percounter_schedule_admission.py) | 表驱动提交诊断用例 | 比较直接提交和表驱动提交 → 检查不同 rank 形状冲突及缺失 IR |
| [.claude/skills/dsv41-scheduler-benchmark/SKILL.md](../../../.claude/skills/dsv41-scheduler-benchmark/SKILL.md) | 增加分析入口 | 指向单 rank、L2、固定放置下界的操作说明 |
| [.claude/skills/dsv41-scheduler-benchmark/references/placement-bound.md](../../../.claude/skills/dsv41-scheduler-benchmark/references/placement-bound.md) | 下界方法说明 | 先采集并校验 → 关联物理核和原始 tick → 解释两种时间下界口径 |
| [.claude/skills/dsv41-scheduler-benchmark/references/pypto-lib.md](../../../.claude/skills/dsv41-scheduler-benchmark/references/pypto-lib.md) | 回放方法说明 | 准备时记录 callable 身份 → 回放时指定预期运行时并核对 |
| [.claude/skills/dsv41-scheduler-benchmark/scripts/lib_b8_replay.py](../../../.claude/skills/dsv41-scheduler-benchmark/scripts/lib_b8_replay.py) | 固定测试输入身份 | 保存所有 chip callable 的身份 → 派发前逐个核对 → 可选采集固定放置数据 |
| [.claude/skills/dsv41-scheduler-benchmark/scripts/placement_bound.py](../../../.claude/skills/dsv41-scheduler-benchmark/scripts/placement_bound.py) | 计算固定核与固定顺序的时间 | 连接核内顺序和依赖边 → 分别保留或放宽同时开跑约束 → 求最长路径 |
| [tests/ut/py/a5/nohardware/test_percounter_placement_bound.py](../../../tests/ut/py/a5/nohardware/test_percounter_placement_bound.py) | 下界模型单测 | 构造完整、缺失或矛盾的泳道 → 检查时长及拒绝条件 |
| [tests/ut/py/test_dsv41_benchmark.py](../../../tests/ut/py/test_dsv41_benchmark.py) | 回放单测 | 替换 MoE callable 或指定错误运行时 → 派发前拒绝 |
| [docs/zh-cn/investigations/percounter-v2-integration-plan.md](../../../docs/zh-cn/investigations/percounter-v2-integration-plan.md) | 集成计划和实验记录 | 保留历史配置、超时修复和当前 Host 判定结果，按日期与配置区分 |

<a id="order-and-floor"></a>
## 13. 为什么 PerCounter 2.0 不再靠全局顺序防死锁

**给任务排序并不必然需要 floor。** 排序可以帮助核挑选值得先做的工作。如果调度器还靠这个顺序防止核互相等待，就必须保证各核不会漏掉更早、且需要自己参与的协作任务。

### 13.1 每个核都优先选最小编号，为什么还会互等

[旧版 PerCounter](https://github.com/hw-native-sys/simpler/blob/5ae08bc2a62c372c1278e8f1b495c06153b492bc/src/a5/runtime/percounter/README.md#L1-L23) 给每个任务分配一个 `global_order_id`，下文简称 rank。同一任务的所有 block 共用一个 rank。Host 把这份顺序拆成 AIC 和 AIV + MIX 两张领取表，AIC 自己领纯 AIC 任务，AIV0 领 MIX 后通过本 cluster 的 SSBUF 通知其他角色。

假设有两个 cluster，T 和 U 的输入都已就绪，两个任务都要求整组到齐才能开跑。

| 任务 | rank | 需要的资源 |
| --- | --- | --- |
| T，MIX cohort | 10 | 两个 cluster 各提供一个 AIC 和一个 AIV0 |
| U，纯 AIC cohort | 20 | 两个 cluster 各提供一个 AIC |

假设去掉 floor，只比较每个 AIC 当前看到的候选。两个 AIC 都已经领到 U，但只有 cluster 0 的 AIV0 发布了 T。

| 物理核 | 看得见的候选 | 选择最小 rank 后作出的承诺 | 还缺谁 |
| --- | --- | --- | --- |
| cluster 0 的 AIC | T、U | 参加 T | cluster 1 的 AIC 参加 T |
| cluster 1 的 AIC | U | 参加 U | cluster 0 的 AIC 参加 U |

两个核都遵守了排序规则，却作出了相反的选择。如果承诺不能撤销，即使 T 随后出现，两个 AIC 也无法兑现各自的承诺。这个例子展示了旧版检查要排除的情况。

### 13.2 floor 补上了哪条信息

`global_order_id` 回答“已看到的任务谁排在前面”。`floor` 给出一个下界，回答“从这个来源还可能发现多早的协作任务”。它不表示任务的输入已就绪或计算已完成。

| 旧版检查 | 谁维护 | 要排除的情况 |
| --- | --- | --- |
| `mix_floor` | AIV0 推进 MIX 领取位置，将下界发布到 SSBUF 的 `mix_floor_rank` | 本 cluster 可能还有更早的 MIX 尚未被当前核发现 |
| `cohort_floor` | 每个核跟踪自己领取表中纯 AIC 或纯 AIV 的同步任务 | 自己仍可能领到更早的纯 cohort |

在上例中，cluster 1 的 AIC 即使只看到 U，仍会因为 `mix_floor = 10 < 20` 暂缓承诺。旧版先读 MIX 下界，再检查该下界对应的已发布记录，防止错过刚刚发布的 T。

```text
取已发现的协作任务中 rank 最小的候选 t
如果 t 输入已就绪，且没有应当先执行的普通任务
    如果 mix_floor >= t.rank 且 cohort_floor >= t.rank
        承诺参加 t
```

这里简化了已承诺任务的处理。可对照旧版的[下界计算与发布](https://github.com/hw-native-sys/simpler/blob/5ae08bc2a62c372c1278e8f1b495c06153b492bc/src/a5/runtime/percounter/aicore/lane_loop.h#L1306-L1354)和[候选选择与承诺](https://github.com/hw-native-sys/simpler/blob/5ae08bc2a62c372c1278e8f1b495c06153b492bc/src/a5/runtime/percounter/aicore/lane_loop.h#L1504-L1617)。

即使改成单队列，先领到 T、后领到 U，也不保证所有核先承诺 T。如果派发方已经保证冲突任务按序获得所需资源，或参与者事先知道完整的协作顺序，就可以省去各核对未知候选的检查。

### 13.3 同步协议为什么复杂

AICore 进入 kernel 后，碰到等待也无法暂停它去执行另一个 kernel。如果两个协作任务都需要 AIV0 和 AIV1，AIV0 先进入一个任务、AIV1 先进入另一个任务，双方又在 kernel 内等对方，就会互相卡住。

旧版还希望用普通计算掩盖汇合等待。它把领取、承诺参加和真正进入 kernel 分成了三个时刻，每次提前做决定都需要保留相应的状态。

| 希望提前做什么 | 因此需要解决什么 | 旧版机制 |
| --- | --- | --- |
| 输入未齐就领票 | 记住多个候选各自还在等谁 | 本核的待执行槽（pending slots） |
| 其他领取来源尚未扫完就承诺参与 | 排除尚未发现的更早协作任务 | 全局 rank 和两个 floor |
| 承诺参加 MIX 后继续做普通工作 | 区分“答应参加”和“已经空闲，可以开跑” | `enter_ready` 和 `enter_idle` |
| 多个 block 分别报到 | 确认每个 block 只报到一次，整组到齐再放行 | START 计数和 MIX 的 `start_arrived`、`start_ready` |

### 13.4 PerCounter 2.0 如何把排序和防死锁分开

2.0 保留 Calendar 的原执行计划。动态池只尝试输入已就绪的工作，协作任务在凑齐资源前允许整次尝试取消。参与者确认后必须等本轮决定，不能自行离队或同时承诺另一项独立的协作工作。

| 路径 | 资源没凑齐时 | 什么时候可以动态执行 |
| --- | --- | --- |
| [独立 MIX](#mix) | 代表收不齐 ACK 就取消邀请 | 本 cluster 角色齐全且抢到该 block 的 `owner` |
| [纯 cohort](#cohort) | 可撤销本轮报名。原日历到达也可以决定整组走 `HOME` | 最后一名参与者将整组提交为 `DYNAMIC` |
| [MIX cohort](#both) | 整组报名撤销或转为 `HOME` 后，代表取消本地邀请 | 每个 cluster 先凑齐角色，再由足够多的 cluster 一起提交 |

上例的 T 和 U 都是全宽 cohort，按[当前宽度判据](#host)直接保留在日历里。对于可入池的非全宽组，即使两组各凑到一半，也可以撤销报名并释放资源。已提交的整组不能撤销。

**今后仍可用排序改善性能。** 例如在已就绪的候选中优先尝试关键路径上的任务，凑不齐就释放资源、尝试其他工作。只要晚发现高优先级任务也能保证所有任务继续推进，就无需为排序重新维护 floor。这是可选策略，当前没有新增按全局 rank 选票的逻辑。

上述保证仍依赖[第 10 节的前提](#limits)，包括原日历能推进、影响进度的依赖已声明，以及 kernel 能在分配给它的资源上完成。
