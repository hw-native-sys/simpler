# A5 Graph task 调度与发布协议

> **历史文档。** 本页保留旧版A5 HBG resident 调度设计及其测量。文中的“当前”指当时的版本。现行协议见 [A5 HBG 日历调度](../../../../src/a5/runtime/host_build_graph/README.md)。

**共同前提：** 本页的 A5 调度设计遵守 [A5 硬件与调度统一原则](build-execute-separation.md#a5-hardware-principles)。与本原则冲突的旧设计按此修订；当前 DONE 使用 CntNotify SRAM，其他拟修改后端分别标明。

本文描述当前 resident 执行合同。节点、布局和 Host 地址来源见[数据布局](data-layout.md)；
[目录与 token](ready-queue-design.md)说明工作发现，[canonical gate](dependency-counters.md)说明依赖完成。
所有参与者在一次 run 中使用同一 epoch、worker 身份和稳定 backing。

## GM 操作与时序边界

按统一硬件工作模型，`ld_dev/st_dev` 经 L2，atomic 走 HBM；两类请求在 SoC 总线上均不保序。
发布者完成数据写入/缓存维护后，须在通知发布前执行相应 DSB；消费者读到合法通知后，
须在依赖它的数据读取或下一状态操作前完成相应 DSB 与必要缓存获取。
成功 atomic 只证明该次竞争结果，不自动发布此前其他地址的数据。
可合并没有中间依赖的一批操作的屏障，不能将有中间消费者的排序推迟到 run 末尾。

唯一 owner 的通知可按字段合同采用 `st_dev`；多写者 claim、完成汇合和交权仍由 atomic 裁定。
独立竞争单元按 128B 隔离，64B 仅描述 Scalar DCache 维护。
GM 同址读取也有争用，故同一次推进中的合法观察值应带身份传递，不在下层重复读或 FAA(0)确认。
CntNotify DONE 与后续其他 STARS Wait 均须保持本页的 epoch、MIX/sync_start、defer_wait 与退休语义，
加 `nop` 限制空轮询入口带宽；当前 SPR 握手不构成通用 event 分配机制。

## 现行日历的启动与退出

1. Host 绑定日历镜像、Call、依赖计数和本轮生命周期 CntNotify。每个 AIC/AIV 在上报物理身份前采样生命周期字。有 MIX 时，AIV0 先完成本簇 SSBUF 信号初始化。
2. AICPU 收齐并校验报告，准备就绪后由 leader 向生命周期 CntNotify 的 SET 地址写入下一偶数代 START。各核观察到新代后按各自日历执行，逐行满足依赖和会合条件。
3. 已进入 `Start` 的核在全部工作与屏障正常完成后直接由 `START` 推导本代 `EXIT`，自清 `aicore_done`/`aicpu_ready` 并将非零工作时间窗口（空闲核 `{0, 0}`）与 `Handshake::retired_lifecycle` 合并单次刷回，随即等待 `post_close_release`；`Retire` 早退核将观察到的 `EXIT` 与清零握手标记一同刷回并等待 `post_close_release`。`args_dump`、chip swimlane 和 Core Swimlane 增量拷贝均关闭时，AICPU 跳过监督轮询，同步监视 `lane_error`、Graph 准备错与进度 watchdog，仅在故障或超时时按需广播 `EXIT`（`args_dump`/swimlane 仍由 supervisor 监督后发 `EXIT`，非日历与 TMR 走 COND nonce）。分区收齐应答或到达截止时间后，逐核仅对已匹配核释放 `post_close_release`，仅当握手标记非零时由 AICPU 兜底清零；缺失窗口或应答时保留仍可能被使用的 backing。

[现行启动与失败清退](../../a5-hbg-aicore-walkthrough/01-initialization.md)

## Graph 展开与控制进展

shell 在 Host 展开成 ENTER、children、EXIT：外部 fanin 指向 ENTER，root 依赖 ENTER，
child 依赖映射到实例内 ref，EXIT 等待所有 sink，外部消费者把 shell 引用映射到 EXIT。
Graph 运行时不动态增添 topology，也不在设备构建 child 参数。

ENTER、EXIT 和 inline node 没有 business Call、计算成员责任或 kernel 执行记录。
控制切片每次最多检查八个 ref，观察全部 producer 的 canonical gate 后以唯一 CAS 完成节点。
完成者累计 logical completion，消费者后续 scan 观察其 gate；不存在 control inbox 或后继通知链。
即使自取与 MIX 执行记录都在等待，也要继续服务控制切片。

## 参数观察与执行

Host 每个真实 block/lane 生成一个 immutable Call：函数地址、完整 args、任务身份、epoch 和 Binding 地址。
Binding 的 LocalContext 与 GlobalContext 分占 cache line；逻辑 block geometry 和 async group 地址在 launch 前绑定。
默认的一个自取 token 可以提前取得 Call；依赖满足后原地发布最终 payload。

kernel 最终入口前仍需验证自己的 epoch、Claim 固定 owner 和跨来源排序条件及实际资源承诺。
predicate 在支持的单 block/lane 形状下按依赖顺序求值；false 跳过函数并保留正常的贡献与退休责任。
损坏参数、非法 predicate 和不支持的 shape 在 Host 拒绝或进入设备首错处理，不能降级成普通完成。

业务输入的 async 观察发生在实际 consumer，并在依赖满足后执行。
已发布 Call 的接收与业务输入可读性是两个独立的证明，不能从前者推导后者。
完整的 cache 观察与参数唯一写者规则见[build/execute 合同](build-execute-separation.md)。

## MIX 与 sync_start

每簇 AIV0 代领 MIX 并发布本代 SSBUF 描述符。活动 lane 先确认 fanin 和本核的早序任务。若任一活动 lane 有更早纯核 sync-start 的排序门槛，成员须发布并观察本代所有活动 lane 的 ARRIVED，随后发布 payload。其余组在本核到达后即可发布 payload。CntNotify 路径由每个成功成员在自己的返回路径发布一个 P。

需要记账回执时（GM 组信用或协议采集），记账成员收齐本代全部活动成员的成功 FIN，完成所需记账并发布 `accounted_generation`。AIV0 观察到本代回执后推进 `armed_generation`，复用 bank。常规无回执路径由 AIV0 在复用或退出时直接检查活动成员的本代 FIN，全部成功即可推进 `armed_generation`。失败 FIN 进入错误清退。

`sync_start` 的每个 block 使用不同执行位置。不可撤销的承诺检查 Host 生成的每 lane 排序阈值和未退休的冲突责任；较早返回的成员可先服务独立工作。实际依赖仍等 TaskDone，描述符复用仍等前代退休。

## 完成、诊断与清退

真实执行返回后 seal async registration，并按固定 owner 退休执行责任。
普通 TICKET_OWNED 记录由 owner 按数据发布合同维护；最后成功返回可复用同次完成贡献证明退休，
不要求额外的 RETURNED 原子。MIX/cohort 仍按其协作状态与 ACK 合同发布返回。
GM 完成门在物理贡献时同时扣减 computation 和 compute debt，内联 FINISH 清除最后一个异步门闩。
后继读取 CntNotify 阈值、独占 SET 通知或 GM 零门判断 DONE。AICPU 在所有终点完成后开始清退。
trace 和 MIX/group retirement 仍由拥有者完成后，slot 才可复用。

每执行的任务 trace 为 256 B：publication、kernel timing、dispatch/completion、execution identity 四行。
核内 staged trace 为三个时间戳、共 24 B。没有 completion inbox ID、旧 refill 或未写入的 resolver timing 行。
有效计时行写回并完成 barrier 后才原子发布 valid；atomic valid 所在行不能被后续 cached 整行回写。

L4 因果诊断使用 `schema: "hbg-native-protocol"` 和整数 `version: 3`。native Graph 额外携带独立的 graph source/node map；
共同记录 worker 身份、真实贡献、Call publication、最终 permit 和 trace retirement。
ready_source 只接受目录发现 0 和 cooperative/group 3，不接受已无生产者的 direct-resolve/refill 事实。
解析器只接受当前格式；历史 JSON 不能用默认值伪装成一份当前协议证明。

AICPU 监督汇总完成、首错、dump service 和退出，不派发 kernel。
首错禁止新的成功执行；未执行责任可取消，在途工作保持失败清退所需所有权。
每个寄存器窗口只有一个清退 owner，缺失报告/ACK 都不是已经退出的证明。
所有参与核完成 EXIT、ACK 及 post-close release 后，Host 才能回收本轮 GM backing。
