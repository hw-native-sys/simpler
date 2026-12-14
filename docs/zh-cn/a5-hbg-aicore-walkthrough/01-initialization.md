# 1. 初始化与启动数据

[总索引](README.md) · [结构总览](00-data-structure-scopes.md) · [下一段：发现与执行](02-ready-execution.md)

## 设备入口与物理报告

Host 在启动前绑定日历镜像、Call 参数、完成计数和本轮生命周期 CntNotify。普通任务与 native Graph 共用这条启动路径。

每个 AIC/AIV 在上报前先读生命周期字，记住上一代。有 MIX 时，本簇的 AIV0 在上报前清理 SSBUF 的 MIX 信号。随后各核清空 `Handshake::retired_lifecycle` 与工作时间窗口端点（`{0, 0}`），写入物理身份，通过 `OUT_OF_ORDER_STORE_BARRIER()` 保证清零和身份写入先于 `aicore_done` 的发布，再单次刷行（`dcci + dsb(0)`）。

上报后，各核可根据日历控制区准备本核的绑定。每次重放都重新发布 `aicore_done`，AICPU 看到这个标记后才能读取本次报告。

## 放行与首个 kernel

AICPU 接收各分区的报告，检查拓扑和寄存器归属。所有报告、依赖计数和诊断配置就绪后，leader 向同一个 SoC SRAM CntNotify SET 地址写入下一偶数代 START。观察到新 START 的核重新读取控制区，将本核 COND 置为空闲，再执行自己的日历行。首个业务 kernel 仍需满足该行的输入依赖和会合条件。

## EXIT 与清退

已进入 `Start` 的活跃核在业务结束后、等待 `EXIT` 前，就会将非零 `work_start_cycle`/`work_end_cycle` 端点写入并刷回 GM（空闲核沿用启动时已刷回的 `{0, 0}` 端点）。运行结束或失败时，AICPU 在同一生命周期字上置本代的 EXIT 位；已接纳的核观察到 `EXIT` 后，直接将带代际的 `EXIT` 字写入共享内存 `Handshake::retired_lifecycle` 并单次刷回，随后自旋等待自己的 `post_close_release`。非日历及 TMR 路径继续走逐核 `COND` nonce 握手。

各 AICPU 分区通过 `platform_retire_calendar_handshake_group` 轮询本分区核的 `Handshake::retired_lifecycle`，直到全部匹配本轮 `EXIT` 代或到达截止时间。AICPU 只向应答完全匹配的核发布 `post_close_release`，再清除这些核的启动标记和 `retired_lifecycle`。若拓扑发现失败，缺少寄存器窗口的核通过本核拒绝槽应答相应的 `EXIT` 代，并在返回前自行清零 `aicore_done`、刷回报告行。缺失窗口或应答时，运行报告清退失败，保留仍可能被访问的 backing。

[日历启动入口](../../../src/a5/runtime/host_build_graph/aicore/lane_loop.h) · [AICPU 生命周期](../../../src/a5/runtime/host_build_graph/aicpu/aicore_lifecycle.cpp) · [逐核握手应答与释放](../../../src/a5/platform/shared/aicpu/platform_regs.cpp)
