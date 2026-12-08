# 1. 初始化与启动数据

[总索引](README.md) · [结构总览](00-data-structure-scopes.md) · [下一段：发现与执行](02-ready-execution.md)

## 设备入口与物理报告

Host 在启动前绑定日历镜像、Call 参数、完成计数和本轮生命周期 CntNotify。普通任务与 native Graph 共用这条启动路径。

每个 AIC/AIV 在上报前先读生命周期字，记住上一代。核根据日历控制区准备本核的绑定。有 MIX 时，本簇的 AIV0 在上报前清理 SSBUF 的 MIX 信号。随后各核发布物理核号、类型和本轮报告，写回握手行。这个顺序保证 AICPU 接受报告时，该核已经采样了旧值，连续重放也能识别本轮 START。

## 放行与首个 kernel

AICPU 接收各分区的报告，检查拓扑和寄存器归属。所有报告、依赖计数和诊断配置就绪后，leader 向同一个 SoC SRAM CntNotify SET 地址写入下一偶数代 START。观察到新 START 的核重新读取控制区，将本核 COND 置为空闲，再执行自己的日历行。首个业务 kernel 仍需满足该行的输入依赖和会合条件。

## EXIT 与清退

运行结束或失败时，AICPU 在同一生命周期字上置本代的 EXIT 位。每个已接纳的核有独立的退出应答。AICPU 根据该核 COND 的旧值选择一个不同的 nonce，写入该核的 teardown 请求。核退出日历执行后将 nonce 回写 COND，等待自己的 post-close release。

各 AICPU 分区轮询本分区的应答，直到全部收齐或到达截止时间。只有应答匹配的核能收到释放。若拓扑发现失败，缺少寄存器窗口的核通过本核拒绝槽应答相应的 EXIT 代。缺失窗口或应答时，运行报告清退失败，保留仍可能被访问的 backing。

[日历启动入口](../../../src/a5/runtime/host_build_graph/aicore/lane_loop.h) · [AICPU 生命周期](../../../src/a5/runtime/host_build_graph/aicpu/aicore_lifecycle.cpp) · [逐核 COND 应答与释放](../../../src/a5/platform/shared/aicpu/platform_regs.cpp)
