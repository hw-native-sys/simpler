# A5 HBG resident：按执行顺序走读

初始化章节和下表描述当前 A5 HBG 日历。其余走读章节保留早期 resident 实现的结构和设计背景。现行任务、依赖与执行协议见 [A5 HBG 日历调度](../../../src/a5/runtime/host_build_graph/README.md)。

## 阅读顺序

1. [结构与生命周期](00-data-structure-scopes.md)：输入、GM backing、核内状态及各自所有者。
2. [初始化](01-initialization.md)：设备入口、物理报告、CntNotify START/EXIT 和握手行清退。
3. [发现与执行](02-ready-execution.md)：fanin、自取位置、MIX 成员位置与函数调用。
4. [协作、完成与退出](03-cooperative-completion.md)：MIX/sync_start、canonical debt、trace 和退休。
5. [Graph 与 async](04-native-async.md)：实例展开、边界参数和延迟逻辑完成。

精确字段和尺寸统一以[数据布局](../design/a5-hbg-graph-task/data-layout.md)为准，
调度不变量见[执行协议](../design/a5-hbg-graph-task/protocol.md)。

## 端到端执行链

| 顺序 | 执行者 | 动作 |
| ---- | ------ | ---- |
| 1 | Host | 完成 orchestration，构建日历镜像，绑定 Call、完成计数和生命周期 CntNotify |
| 2 | 各 AIC/AIV | 采样生命周期旧值，准备本核绑定，所需的 MIX 初始化完成后上报物理身份 |
| 3 | AICPU | 接受本轮报告，校验拓扑及寄存器窗口，准备依赖计数和诊断配置 |
| 4 | AICPU leader | 向生命周期 CntNotify 的 SET 地址发布下一偶数代 START |
| 5 | 各 AIC/AIV | 观察 START，按本核日历行等待依赖、完成会合并调用 kernel |
| 6 | 各 AIC/AIV | 直接完成时发布 credit，延迟完成时在条件结算后发布 credit |
| 7 | AICPU 与各核 | 正常 `Start` 核自推 `EXIT`、自清握手标记并经 `Handshake::retired_lifecycle` 一次刷行自退役（`OneshotMonitor` 在故障/超时时按需补发 `EXIT`，`args_dump`/swimlane 保持监督后发 `EXIT`），各分区仅对已应答核开放 `post_close_release` |

代码入口见 [AICore 日历循环](../../../src/a5/runtime/host_build_graph/aicore/lane_loop.h) 和 [AICPU 生命周期](../../../src/a5/runtime/host_build_graph/aicpu/aicore_lifecycle.cpp)。
