# A5 HBG 日历缓存与 Calendar Hash

**日历缓存唯一的 Key 是调用方提供的 `calendar_hash`。** 顶层日历和每个子 Graph 的日历独立查找、独立训练、独立复用。Host 每轮照常执行编排。只有 DFX 模式检查缓存命中后的 Task 调度结构。

## 1. 缓存作用域和命中条件

先选定缓存，再在该缓存内查找一个 `uint64_t` 键。每个 Worker 的 Callable 注册项持有自己的缓存。

| 日历 | 如何选择缓存 | 缓存内唯一的 Key | 复用的调度决策 |
| ---- | ------------ | ---------------- | -------------- |
| 顶层 | Callable ID | 顶层 Calendar Hash | 普通任务的阶段归属、排核、核内顺序、Graph Task 在顶层日历中的阶段位置，以及顶层和 Graph 之间的依赖与同步安排 |
| 子 Graph | Callable ID → Graph Hash（含 Config 判等） | 本次 Graph Task 的 Calendar Hash | Graph 内部的排核、核内顺序、Barrier、Wait 和轮询策略 |

```text
Callable ID
├── 顶层日历缓存
│   └── Calendar Hash 7 → 顶层计划 P
└── Graph Hash G
    └── Graph 日历缓存
        ├── Calendar Hash 7 → 子计划 Q
        └── Calendar Hash 9 → 子计划 R
```

即使两个桶号都为 7，P 和 Q 也互相独立。同一作用域内，一个桶号只对应一份当前生效的计划。
不会再将参数、拓扑、依赖或核数拼到桶号后生成第二个键，也不会在同一个桶里按结构挑选多份计划。

- **Callable ID** 来自 Worker 的注册身份。注销时释放该注册项的缓存，重新注册不沿用旧计划。
- **Graph Hash** 沿用 Graph Definition 的构造身份与命中规则：先由 `Graph ID + Config::hash()` 定位哈希桶，
  再通过 `Config` 类型及 `Config::operator==` 核对配置相等以消解哈希碰撞，见
  [`retain_config`](../../../src/common/host_build_graph/host/orchestration/graph_config.h)。
  实现必须使用 `callable_config_registry()` 经碰撞消解后分配的跨 bind 稳定身份定位子 Graph 缓存，
  不得仅按裸 `graph_id` 查找（会导致不同 Config 撞桶），也不得把单次 bind 临时的 `graph_key` 序号当成跨轮身份。
- **Calendar Hash** 由用户决定哪些调用可以使用同一份调度结果。零是有效值。
  用户需要保证同桶调用的任务、并行度、依赖、Graph 调用位置和同步约束与该计划兼容。结构相同但工作量差异较大时也可以主动分桶。

### 顶层与子 Graph 分别换桶的示例

同一个 Callable 的编排顺序为 A、B、A，两个 A 都使用相同的 Graph Hash 和 Calendar Hash。
假设首轮训练完成，相关条目仍驻留。

| 调用 | 顶层桶号 | 子 Graph 桶号，按调用顺序 | 顶层计划 | 子 Graph 计划 | 执行表处理 |
| ---- | -------- | ------------------------- | -------- | ------------- | ---------- |
| 第 1 轮 | 7 | 1、2、1 | MISS | A 和 B 首次建计划，同轮重复的 A 可以共享 | 生成本轮执行表 |
| 第 2 轮 | 7 | 1、2、1 | HIT | A、B、A 均 HIT | 稳定模板就绪后直接复用，Barrier 重新规划 0 次 |
| 第 3 轮 | 7 | 1、9、1 | **HIT** | A 命中，B 的 9 号桶首次 MISS | 只为 B 的新桶建计划，按新组合组装执行表 |
| 第 4 轮 | 8 | 1、9、1 | MISS | 若 B 的新计划已发布，则子 Graph 均 HIT | 只训练新顶层计划，复用子 Graph 内部等待策略 |
| 第 5 轮 | 7 | 1、2、1 | HIT | A、B、A 均 HIT | 原组合的镜像仍驻留时可直接复用 |

**顶层 HIT 只说明顶层计划可用。** 它不要求子 Graph 全部命中。子 Graph 换桶也不会让顶层重新排核。
如果换桶的同时改变了顶层任务或 Graph 之间的依赖，用户需要为变化的顶层编排选择相应的顶层桶号。

## 2. 用户接口

### 2.1 顶层由调用方在提交前显式设置

在交给 ChipWorker 的 [`CallConfig`](../../../src/common/task_interface/call_config.h) 上提供
`outer_calendar_hash` 及显式设置标记（区分显式 `0` 和漏传）。业务调用方可直接填写固定值或使用业务策略产生的桶号。
编排入口无需读取参数来推导这个值。以下为 C++ 用法（Python 侧对应 `config.outer_calendar_hash = 7` / `None`）：

```cpp
CallConfig config{};
config.set_outer_calendar_hash(7);
worker.run(decode_id, &step_1_args, config);
worker.run(decode_id, &step_2_args, config);

config.set_outer_calendar_hash(8);
worker.run(decode_id, &step_3_args, config);
```

L3 调用方在每次向下提交芯片任务前决定桶号并透传到对应的 ChipWorker。
异步提交时快照化，每个在途调用持有自己的值。C++ 和 Python 接口、本地 mailbox、
远端协议、编解码和布局测试同步更新。

**漏传校验规则**：当提交目标为 **A5（含 `a5sim`）`host_build_graph` 的 `ChipCallable`**，
且 Worker 与该 Callable 均未设置 `disable_pgo=True` 时，所有模式都必须显式设置 `outer_calendar_hash`。
漏传在绑定目标 Callable 的提交入口直接报错拒绝（不在无目标上下文的 `CallConfig::validate()` 中拦截 A2/A3、WSE、TMR 或 L3 Python 编排入口）。
`SceneTestCase` 优先使用用例配置中的 `outer_calendar_hash`。未指定时，有名称的用例使用名称的 UTF-8 字节生成 8 字节 BLAKE2b 摘要，按小端解释为桶号。无名称时使用 `0`。
同一用例内若多次调用的任务拓扑不同，提交方仍需按拓扑分别设置桶号。

### 2.2 每次提交 Graph Task 显式传入 Calendar Hash（仅 A5 与 WSE，与 A2/A3 分离）

支持 `calendar_hash` 的 Graph 提交接口仅由 **A5** 与 **WSE** 使用；**A2/A3** 无日历调度器，不使用也不暴露 `GraphSubmitOptions`。
通过按架构分离 `src/{a2a3,a5,wse}/runtime/host_build_graph/common/orchestration_api.h` 实现编译期隔离：

- **A2/A3** 的 `rt_submit_graph` 保持无 `GraphSubmitOptions` 的签名，A2/A3 示例与测试无需传入桶号。
- **A5 与 WSE** 的 `rt_submit_graph`（带 Config、无 Config、显式 Graph ID 和函数推导身份的全部重载）强制要求提供 `GraphSubmitOptions{calendar_hash}`：

```cpp
rt_submit_graph(graph_a_id, &body_a, args_a, config_a, simpler::hbg::GraphSubmitOptions{1});
rt_submit_graph(graph_b_id, &body_b, args_b, config_b, simpler::hbg::GraphSubmitOptions{9});
rt_submit_graph(graph_a_id, &body_a, args_c, config_a, simpler::hbg::GraphSubmitOptions{1});
```

禁用 `GraphSubmitOptions` 默认构造并删除 `rt_submit_graph` 省略选项的默认参数，统一使用 `GraphSubmitOptions{hash}` 构造。
A5 与 WSE 的手写 Orch、PyPTO 生成器、示例、测试与基准脚本一起迁移。
禁止漏传时自动填零、继承顶层桶号或根据 Graph 镜像和实参回退到 `GRAPH_ARGS` 精确键。

### 2.3 与 PGO 开关的关系

同一张卡上，同一个注册的 Callable 在三种模式下共用顶层和子 Graph 的缓存。
六种组合都先查缓存，命中就复用。只有未命中时，`calendar_pgo_mode` 才决定该层是否训练。

| 模式 | 顶层 | 子 Graph |
| ---- | ---- | -------- |
| `default` | 先查缓存，未命中则训练并写入 | 先查缓存，未命中则训练并写入 |
| `graph_only` | 先查缓存，未命中则写入静态计划 | 先查缓存，未命中则训练并写入 |
| `disabled` | 先查缓存，未命中则写入静态计划 | 先查缓存，未命中则写入静态计划 |
| `frozen` | 要求 PGO 开启、显式 `outer_calendar_hash`、单普通阶段、`dump_args=0` 且 `chip_swimlane<=1`，仅复用已发布顶层计划并记录 `FROZEN_HIT`；未命中或不满足条件时失败退出 | 不支持子 Graph（存在子 Graph 时失败退出） |

例如，第一次用 `disabled` 提交时，两层都未命中，绑定时就会把两份静态计划写入缓存。
第二次用相同的桶号和 Graph Config 提交，只要条目仍在缓存中，即使切换到 `default`，
两层也都直接复用，不再采样或训练。需要训练某一层时，可以为该层选一个新桶。

Worker 或 Callable 注册时设置 `disable_pgo=True` 会同时跳过两层缓存和训练，此时无需设置 `outer_calendar_hash`。
A5 和 WSE 的 Graph 提交始终要求显式传入 `GraphSubmitOptions`。

### 2.4 多卡独立排布

A5 和 a5sim 的 HBG Worker 在每张卡上独立生成、训练和复用日历。
`submit_next_level_group` 与逐卡提交都遵循这一规则。设备启动门只同步执行起点。
每张卡根据本地依赖和实测开销优化普通任务的跨阶段位置，各卡之间不交换日历或候选分数。

## 3. 每次编排如何执行

1. **执行 Host 编排。** 生成当轮普通任务、Graph Task 及参数，按现有要求完成 Graph 录制、依赖处理和内存规划。
2. **独立查表。** 顶层直接查 `callable.outer_calendars[outer_calendar_hash]`，
   每次 Graph 提交查 `callable.graphs[graph_hash].calendars[calendar_hash]`。
3. **选择计划。** 命中时直接复用，开启 DFX 时先按第 4 节校验。未命中的作用域按第 2.3 节独立训练或写入静态计划。
   训练中的临时计划沿用现有 `REUSE` 语义，单独统计。
4. **组合执行表。** 取本轮顶层计划和每次子 Graph 调用的计划，按调用位置组装。
   同一子计划可以出现多次，每次调用保留自己的任务映射和实参。
5. **绑定并执行。** 本轮独立处理任务镜像、Kernel 入口、参数和副本地址、谓词、Heap 和 Counter 租约。
   保持已有的设备启动顺序。Depth-2 两个在途调用分别使用私有可写镜像。

### 3.1 一份顶层计划包含完整的顶层阶段骨架（多个普通 Phase 与 Graph Task 位置）

一个顶层桶条目（`OuterCalendarPlan`）保存完整的顶层排布骨架，包括：

- **阶段序列结构**：总阶段数、各 Graph Task 调用槽位在顶层日历中的固定阶段位置与边界同步关系，以及各普通任务经跨阶段移动后的阶段成员归属（`positions`）；
- **普通阶段子计划**：按普通阶段槽位顺序排列的 `CalendarPlan` 列表（各自持有排核与阶段内同步决策，不得再用 `phase.task_ids` 和 `phase.fanins` 生成独立的日历查找键）。子 Graph 内部的排核与等待策略仍由子 Graph 计划独立持有，在组合执行表时填入顶层计划对应的 Graph 阶段槽位。

#### 顶层训练规则

- 纯 Graph 编排在首次未命中时直接发布顶层阶段骨架，无需设备采样。
- 编排含有普通任务时，`graph_only` 和 `disabled` 直接缓存初始排布。`default` 在顶层未命中时采集本地普通阶段的耗时。后台回读完成后，调度器在保持 Graph Task 顺序的前提下搜索普通任务的跨阶段位置，优化各普通阶段的 `CalendarPlan`，再一次性发布完整顶层计划。后续顶层命中时，即使某个子 Graph 换桶，也无需重新搜索。

### 3.2 日历命中和完整镜像复用分开判断

沿用 [#3527](https://github.com/hw-native-sys/simpler/pull/3527) 的未绑定模板和镜像复用能力。
每份新建或发布的计划（`OuterCalendarPlan` 及其普通 Phase 子计划、各子 Graph `CalendarPlan`）分配单调唯一的计划身份（`plan_uid`）。
计划保存与地址无关的执行行、Join、Barrier、Wait、分散轮询策略和补丁位置，生命周期跟随 Worker 中的缓存条目。

- **同一组合再次执行。** 运行时内部使用 `plan_uid` 序列与少量 O(1) 运行期环境标量（核簇数 `clusters`、跨组握手模式 `allow_cross_group_handoffs`、`pmu_enabled`）匹配完整未绑定镜像，已有镜像可用时将字节一次复制到本轮上传缓冲区并原地绑定，无需执行 `plan_calendar_barriers()`。这些运行期诊断/硬件环境标量由运行时内部自动识别，**调用方无需将其编码进 `calendar_hash`**（例如开启 `CallConfig.enable_pmu` 时日历查表依然 `HIT`，仅在内部按需重新编码带 PMU 表的镜像字节）。
- **组合变化或完整镜像被淘汰。** 用已选的各份计划重新组装，按 `(plan_uid, clusters, allow_cross_group_handoffs, phase_exit_sync, is_graph)` O(1) 复用未变化的 Phase 模板。只为缺失或更新的部分生成同步安排；只要所有同步模板都仍可用，重新组装也无需重复规划 Barrier。
- **计划替换。** 新计划发布或旧计划被 LRU 淘汰时，按旧 `plan_uid` 清理依赖旧版本的完整镜像与 Phase 模板，不能被新调用继续使用；已经取得旧版本的在途调用可继续完成。缓存按现有容量策略回收，不持有上一轮的设备地址和资源租约。

含 Graph 和无 Graph 的非空编排都能复用完整镜像。只有顶层计划已发布、所有阶段均可缓存且不采样时，才允许写入完整镜像缓存。
无 Graph 时跳过阶段模板池。空提交、借用在途训练计划和临时计划均不占用完整镜像缓存。
Host 在选择已发布计划的锁内记录 `plan_eviction_generation`。若锁外组装期间发生计划淘汰，本次调用仍可使用已取得的镜像，但跳过完整镜像和阶段模板的回写。
每次绑定只在本轮上传缓冲区写入实参副本地址、通知租约等动态信息，共享镜像保持只读。

执行镜像的版本、调用位置和运行期诊断布局只决定能否直接使用已有字节，不改变日历查表的 `HIT`/`MISS`。
非 DFX 路径不得在镜像或模板查询中重新执行 `append_phase_shape` 或遍历 Graph 模板任务来替代已删除的结构键。

## 4. Task 结构仅用于 DFX 校验

环境变量 **`SIMPLER_HBG_CALENDAR_DFX_ENABLE`**（默认未设置或 `0` 表示非 DFX，`1` 表示开启 DFX 校验），
用于核对启用缓存的作用域。三种模式都校验顶层和子 Graph。
Worker 或 Callable 禁用缓存后，DFX 仍核对同一 Graph Config 的图体结构。校验失败时停止绑定，保留原计划和桶号。
诊断开关默认关闭，避免在正常绑定时逐字段遍历结构。

| 操作 | 非 DFX（默认，`SIMPLER_HBG_CALENDAR_DFX_ENABLE=0`） | DFX（`SIMPLER_HBG_CALENDAR_DFX_ENABLE=1`） |
| ---- | --------------------------------------------------- | ------------------------------------------ |
| 日历查找 | 仅使用用户桶号 | 使用相同的用户桶号 |
| 首次建计划 | 不生成诊断签名，不保存参考结构 | 随顶层/子 Graph 计划及 Config 注册项保存精确参考结构 |
| 命中后 | 核对必要的表长后复用，调用方保证结构兼容 | 将本轮顶层与子 Graph 结构与参考信息逐项比较 |
| 结构不一致 | 用户负责同桶兼容性 | 指明作用域、桶号（及 Graph ID/Config ID）、Task、字段、期望值和实际值，拒绝本次绑定 |

**顶层校验**覆盖核拓扑、顶层任务总数与顺序、`inline_completed` 状态、普通任务 Kernel ID、核类型、Block 和子任务数、依赖边、
**各 Graph Task 在顶层日历中的调用位置（阶段槽位与 shell 顺序）及边界依赖**、同步启动、条件执行形式、延迟完成、阶段锚点和计时槽位 `timing_slot`。
在不改变 Graph 调用位置与边界依赖的前提下，切换子 Graph 自身的 `calendar_hash` 不构成顶层结构变化。

**子 Graph 校验**同时覆盖同 `(Graph ID, Config)` 跨轮结构不变性与同 `(Graph Hash + Config 判等, calendar_hash)` 桶内结构一致性，
逐项比较任务数量与内部依赖、Kernel ID、核类型与执行形态、结束任务、同步约束、计时槽位 `timing_slot` 以及子任务参数预取布局字 `prefetch`。
同一 Config 的各个桶共享一份不可变的参考结构。每个桶单独记录建档状态，逐字段比较可避免哈希碰撞漏检。
地址、动态标量和谓词的实际值照常绑定，不因数值变化报错。

**在途训练**　顶层和子 Graph 分别在训练期间保留不可变的参考结构。相同桶再次绑定时先校验结构，校验失败不影响原有训练和计划发布。

**跨模式行为**　开启 DFX 后命中未建档的计划或在途训练时，绑定失败并报告缺少参考结构的作用域与桶号。
此时需要在 DFX 下重新建档，其他桶的参考结构不能为这个条目补档。
普通非 DFX 执行仍保留 Graph 帧解码边界、内存边界、资源有效性、通信协议和执行安全检查。
构造阶段时，按每个任务的 block 数与参与角色数的乘积累计本轮执行行数，跳过内联完成的任务。
复用在途计划、已发布计划、模板或镜像前，按本轮阶段的执行行数和任务数核对计划行表和等待表长度。
完整镜像在复制前还要核对任务总数，包含内联完成的顶层任务与每次 Graph 调用的图体任务。
即使阶段内任务数和执行行数都相同，仍可能存在单任务 block 数、依赖关系或内核的变化，调用方仍须保证同桶兼容。

## 5. 验收要点

- **接口。** A5/WSE 拒绝漏传桶号或传空选项的 Graph 提交，A2/A3 保持原接口。覆盖顶层桶号缺失、零和最大值，
  以及本地、远端和异步在途调用的隔离。
- **独立命中。** 按第 1 节逐轮核对命中事件和计划身份，包括 Config 哈希碰撞、同轮重复调用和在途复用。
  子 Graph 换桶时，其他子计划、顶层计划和跨阶段搜索次数保持不变。
- **结构校验。** 按第 4 节验证字段差异、跨桶共享和缺失参考。关闭 DFX 时，参考结构的构建与比较次数均为零。
- **同步与绑定。** 普通和 Graph 阶段稳定命中后，`plan_calendar_barriers()` 与 `plan_paced_waits()` 调用次数均为零。
  改变地址或 Counter 租约时，核对复用与重新组装的执行表以及设备输出。
- **性能。** 固定输入、动态实参、子 Graph 换桶和多卡部分命中分别测量命中率、训练次数、
  bind P50/P95/P99、Device wall 和端到端耗时。
