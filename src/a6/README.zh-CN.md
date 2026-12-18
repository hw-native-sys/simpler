# A6 单卡日历调度

[构建、运行与采集泳道图](../../docs/zh-cn/a6-swimlane.md) · [Graph 示例](../../docs/zh-cn/a6-swimlane.md#graph) · [DS4.1 lowlat 适配与采集](../../docs/zh-cn/a6-swimlane.md#ds41-lowlat) · [日历规划单测](../../tests/ut/cpp/a6/runtime/host_build_graph/test_hbg_calendar_groups.cpp)

A6 使用现有 `platform="a6"`、`runtime="host_build_graph"` 入口。Host 将依赖图排成每个核的执行顺序，AICPU 负责启动、Graph 参数准备和收尾，AICore 按日历执行。跨核任务依赖默认用 HSCB 的硬件计数和等待，满足全核同步条件的交接沿用 HWTS 屏障。调用者无需配置通知后端或给普通算子新增完成标记。

## 平台差异如何影响调度

| 项目 | A5 | A6 | 设计原因 |
| --- | --- | --- | ---- |
| 每簇组成 | 1C2V | 1C1V，最多 54 簇 | 排布、MIX 成员、每波容量和泳道编号都按一个 V 计算 |
| 业务核目标 | `dav-c310` 系列 | `dav-920r1-cube` 和 `dav-920r1-vec` | C/V 使用各自的指令和命令端口，目标也参与编译缓存身份 |
| 每簇寄存器映射 | 3 个核窗口 | 2 个 1 MiB 的窗口 | HAL 返回簇基址，C 使用起点，V 偏移 1 MiB |
| AICPU 下发、AICore 回报 | DATA_MAIN_BASE `0xD0`、COND `0x5108` | IPC0 `0x5500`、IPC4 `0x5520` | 握手寄存器使用 64 位读写，其他寄存器保持各自宽度 |
| 簇内 SSBUF | 3 KiB | 2 KiB | 保留两条 lane 所需的共享状态，按实际容量检查布局 |
| CntNotify | ADD 为 SET + `0x08` | 槽大小 `0x80`，ADD 为 SET + `0x20` | 轮次控制和 Graph 进度使用独立通知槽 |
| 普通跨核依赖 | CntNotify 累加与查数 | HSCB Record、普通 Wait、WaitSpr | 后继在本核等硬件应答，不循环读取任务计数 |

**物理编号与日历编号分开。** 每个 die 的编号空间预留 35 个簇位置，包含不可用位置。两个 die 各有 C、V 两组编号，因此物理映射表和核号去重检查覆盖 140 个编号。运行时按实际发现的核建立映射。满配日历最多有 108 个 worker，先排 54 个 C，再排 54 个 V。若实际使用 N 簇，簇 i 上的 C 和 V 分别对应 worker i 和 N+i。硬件端口按编译角色和 `get_only_coreid()` 选择，不能把 worker 编号当物理核号。

普通 SPMD 的 block 数可以超过某类核的数量，由同一核分多次执行。要求同时启动的任务必须满足并发容量。MIX 的一个 1C1V block 含两个执行成员，需要计数时二者各报告一次。

入口见 [平台参数](platform/include/common/platform_config.h)、[寄存器映射](platform/onboard/host/host_regs.cpp)、[分核与屏障选择](runtime/host_build_graph/host/calendar_plan.h) 和 [编译工具链](../../simpler_setup/toolchain.py)。

## 外层日历和 Graph 如何复用

默认开启在线日历优化时，调用方用 `CallConfig.outer_calendar_hash` 标识外层任务布局。提交 Graph 时，最后一个参数 `simpler::hbg::GraphSubmitOptions{hash}` 与 Graph 的配置一起标识内部布局。两层分别缓存，固定布局可用显式的 `0`。输入数值变化但布局不变时复用原值，任务数、依赖或分核发生变化时要为对应层换值。

[Graph 用例](../../tests/st/a6/host_build_graph/pypto_graph/test_pypto_graph.py)的两组输入共用外层值 `0`，内部两次加法也用 `0`。重绑时检查新输入产生的输出。静态回放若在注册时设置 `disable_pgo=True`，该调用不要求外层值。HSCB 的完成组和等待阈值仍由日历规划。

## 一轮执行如何推进

| 时机 | 参与方与通路 | 放行条件 |
| --- | ------ | ---- |
| 构建计划 | Host 计算分核、依赖、屏障和完成槽 | 任务形状可排布，所有依赖都能绑定，资源足够 |
| 入口握手 | AICPU 经 IPC0 下发，AICore 经 IPC4 回报 | 核号、角色和握手状态有效 |
| 整轮启动 | AICPU 发布独立的 CntNotify 生命周期字 | AICore 观察到新一轮 START，旧代际不能放行 |
| 初始化计数 | worker 0 重置本轮使用的 HSCB 组，通过 GM 的 `groups_ready` 发布队列号加一 | 其他核确认自己使用同一个 ACSQ 后才发出本轮 Record |
| 普通任务交接 | AICore 经 HSCB 等待各前驱 | 全部依赖达到各自的累计目标 |
| 全核对齐 | 日历选中的 HWTS 屏障及簇内 flag | 屏障要求的成员全部到达，同簇成员按协议放行 |
| Graph 参数与进度 | AICPU 在 GM 发布 `cluster_ready`，AICore 经独立 CntNotify 槽回报阶段进度 | 参数已就绪且任务依赖满足。阶段回报与 START/EXIT 互不覆盖 |
| 区间收尾 | 负责区间退出的核确认组阈值后用 GM `atomicMax` 发布进度 | AICPU 确认所需进度及 Graph 边界，完成整轮退出 |

GM 仍承载日历、参数、初始化和收尾信息。后继业务任务不查询 GM 收尾字，执行路径没有逐任务 GM 镜像计数或心跳。IPC0/IPC4 是启动握手通路，HSCB 的 SCB0 是等待应答的本核寄存器，两者用途不同。

### HSCB 如何做多前驱和多后继同步

1. Host 复用日历的完成槽分配算法。对确定有先后顺序的任务，可以使用同一个组和递增阈值。独立的并行前驱需要分别证明完成，不能只等一个合计数。
2. 例如两个串行任务分别有 4 和 6 个成员，若共用一组，两个阈值分别是 4 和 10。多个后继可以等同一个阈值。若两个任务并行，汇合任务分别等两组的 4 和 6。
3. 生产者在业务核返回后按协议执行内存屏障，再发一次 Record。消费者发普通 Wait(group, target)，执行 `__wait_ast_scb` 等本核应答，清理 SCB0，再执行内存屏障。普通 Wait 保留累计值，后到的消费者也能确认已完成的前驱。
4. 每轮只由初始化核发带清零位的 WaitClr，再补一笔 Record 并等应答。等本轮各组重置完成后再允许业务 Record。清理本核 SCB0 与清空组计数是两个操作。
5. 运行时按 `77824 + 160 × acsqId + group` 区分队列和组。当前实现检查队列号在 0 到 127 之间，每份计划最多绑定 32 组。组数是独立完成槽的数量，任务总数可以更大。无法绑定时返回错误，不转用 GM 轮询。

可从 [组分配](runtime/host_build_graph/host/calendar_completion.h) → [绑定](runtime/host_build_graph/host/calendar_bind.cpp) → [运行时同步](runtime/host_build_graph/aicore/calendar_sync.h) → [命令编码](platform/include/common/hscb_group.h) 和 [设备指令](platform/onboard/aicore/hscb.h) 顺序阅读。

### 为什么有的任务看不到 HSCB 等待

日历会消除已由核上执行顺序保证的依赖，也会检查全核交接能否安全使用 HWTS。满核只是候选条件，仍需检查依赖与执行顺序。完全由屏障覆盖的任务跳过多余的 Record。MIX 全核屏障中，V 先用簇内 flag 向 C 报到，各簇的 C 参加全局同步，随后由 C 放行本簇 V。簇内放行与全局同步的结束时间可以不同。

条件为假时，跳过业务计算仍须让后继观察到该任务已解决。Graph 调用还需要 AICPU 准备实参和推进阶段，见 [Graph 参数准备](runtime/host_build_graph/aicpu/graph_prepare.h) 与 [进度检查](runtime/host_build_graph/aicpu/supervisor.h)。

## 支持边界和故障处理

- 当前面向单卡 `host_build_graph`。不提供 `a6sim` 或 A6 的 `tensormap_and_ringbuffer`。A6 不启用 PTO-ISA RDMA 后端，Global CommDomain 不支持。不能从单卡用例推断多卡 HCCL、RDMA 已验证。
- 普通算子必须遵守[业务核写出约定](../../docs/aicore-kernel-programming.md)，返回前完成需要的流水同步和缓存维护。调度器的内存屏障无法代替算子内部的数据搬运完成。A6 不为每个算子追加通用的 `PIPE_ALL`。
- 可能在返回后继续完成的任务需要专门的完成协议。对需调度且标记 `may_defer` 的任务，[Host 构建](runtime/host_build_graph/host/state.h)会报错。不得为绕过检查而关闭真实异步任务的声明。
- AICPU 沿用调度超时检查。长时间没有可见的区间收尾或 Graph 进度时需要排查长任务与漏报。前驱异常或少发 Record 时，等待中的 WaitSpr 无法通过软件 EXIT 强行唤醒，可能一直等到设备超时。保留设备日志、Host 日志和第一个错误。设备流的 task ID 不能直接当成日历任务号。
- PMU 的核号记录覆盖高位物理编号。具体事件、计数器含义和性能数据仍需实机核实。

## 验证范围

| 验证 | 覆盖内容 | 判据 |
| --- | ---- | --- |
| [平台单测](../../tests/ut/cpp/a6/platform/test_calendar_platform.cpp) | 物理编号、寄存器偏移和宽度 | 两个 die 的边界和命令、回报地址互不覆盖 |
| [日历单测](../../tests/ut/cpp/a6/runtime/host_build_graph/test_hbg_calendar_groups.cpp) | 核编号与分核、多前驱汇合、串行累计、条件执行、Graph、组容量 | 绑定与目标值符合计划，最多 32 个独立组各用不同的编号 |
| [Graph ST](../../tests/st/a6/host_build_graph/pypto_graph/test_pypto_graph.py) | 初始输入和换值重绑 | 两次输出均等于 `2*x + 3*y` |
| [DS4.1 lowlat 单卡回放](../../docs/zh-cn/a6-swimlane.md#ds41-lowlat) | 从主线 A5 单卡用例适配，A6 整网用例需另备 | 核对模型状态、单卡通信和 43 次投影交接 |
| 泳道、实机性能 | 1C1V、事件来源、空窗和设备耗时 | 独立记录无诊断运行与单轮 L2，按[采集指南](../../docs/zh-cn/a6-swimlane.md)核对 |

平台和日历 C++ 单测均在主机 CPU 上运行，无需 A6 设备。实机同步行为需通过上板测试确认。实机记录应包含提交、工具链、卡型、用例、轮数、数值结果和泳道路径。
