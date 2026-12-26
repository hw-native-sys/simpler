# A5 HBG 单个 Core Task 的变长参数下发设计

[功能需求 #3918](https://github.com/hw-native-sys/simpler/issues/3918) 适用于 A5 和 a5sim 的 `host_build_graph`。

**每次运行在 Scheduler State 的 GM 区域中分配一个 Args Pool。** 普通任务和 Graph 子任务共用这个池。[CalendarDispatch.args_address](../../../src/a5/runtime/host_build_graph/runtime/scheduler/calendar_wire.h) 直接保存本任务参数数组的设备首地址。AICore 无需判断任务来源，Kernel 仍通过 `args[i]` 取参。

[TP8 Attention](https://github.com/hw-native-sys/pypto-lib/blob/fec02a5deadf34c364877ed4d044b2c9532b77a3/models/deepseek_v4_1_flash_lowlat/kernels/mega_mesh_reuse_attn_tp8.cpp#L15-L23) 已用满 32 个 Tensor 槽，再加一个预取权重就会被拒绝。为支持更大的融合任务，解除 32 个 Tensor、16 个 Scalar 的独立限制，同时由[参数池](../../../src/a5/runtime/host_build_graph/runtime/dispatch_payload.h)按实际长度分配，取消原有 48 槽步长。`TaskPayload` 保留现有参数引用结构。

## 一个池，一套寻址规则

```text
Scheduler State 中的 Args Pool
pool_base ──► [任务 0 的 args][任务 1 的 args] … [任务 N 的 args][可选副本区]
                              ▲
任务 1 的 args_address ───────┘

每个数组的布局  [T 个 Tensor 描述符地址][S 个 Scalar 位模式][对齐填充]
```

T 和 S 是本任务的实际参数个数。每槽 8 B，主数组按 64 B 对齐。33+5 时新增权重放在 `args[32]`，标量移到 `args[33..37]`，有效数据 304 B，占用 320 B。主数组只存描述符地址和标量，权重数据留在原处。

## Host 何时算出总大小

**Host 编排结束、[graph_commit()](../../../src/common/host_build_graph/host/graph_submit.cpp) 收齐异步录制结果后，所有任务的参数个数和 Graph 调用次数已知。** Host 在[申请 Scheduler State](../../../src/a5/runtime/host_build_graph/host/state.h) 前汇总本轮主数组和副本所需的字节数，随调度状态一次分配。实际设备地址可以稍后绑定。

1. 每个下发 Kernel 的任务占 `V(T,S) = max(64, align_up(8 × (T + S), 64))` 字节。零参调用保留有效地址。Graph 外壳和纯控制行不占槽，同一任务的多个 Block 共用参数。
2. [录制 Graph](../../../src/common/host_build_graph/host/graph_recording.cpp) 时按 V 的前缀和记录子任务的 `kernel_args_offset` 和整张图的 `kernel_args_bytes`。两者均为字节数，分别利用 [GraphSubTask 和 Graph](../../../src/common/host_build_graph/graph.h) 的 4 B 填充。缓存命中时复用这些数值。
3. Host 按提交顺序推进游标。普通任务加 V，遇到 Graph 调用就加一次该图的 `kernel_args_bytes`。子任务的池内偏移等于本次调用的起点加录制偏移。相同 Graph 调用两次占两段，子任务不再重复计数。

例如先提交一个 3+2 的普通任务，再调用同一张 Graph 两次。图内两个任务分别为 33+5、48+17，每次调用占 896 B。

| 任务 | 池内起点 | 占用字节 |
| ---- | -------- | -------- |
| 普通任务 | 0 | 64 |
| 第一次调用的两个子任务 | 64、384 | 320、576 |
| 第二次调用的两个子任务 | 960、1280 | 320、576 |

主数组总长 `M = 64 + 2 × 896 = 1856 B`。池首按 128 B 对齐。沿用现有副本策略，令 R 为所有额外副本字节数之和，每份占 `128 × T + align_up(8 × (T + S), 128)`，含本副本的描述符。零参不建副本。

**无副本时池大小为 M，有副本时为 `align_up(M, 128) + R`。** 例如上表仅图内任务各有三份额外副本时，R 为 `2 × 3 × (4608 + 6784) = 68352 B`，整个池占 `1920 + 68352 = 70272 B`。以上不含池外的原始描述符和业务数据。

## 直接写入最终位置

- **规划。** Host 为每个任务或 Graph 调用分配互不重叠的区间，将池基址和区间传给绑定方。每轮刷新设备地址，模板只缓存相对布局。池随本轮调度状态保留到所有读者退出。
- **填充。** 设备地址已知时，Host 按最终布局生成并随调度数据上传。依赖启动包实际地址的参数由 [AICPU](../../../src/a5/runtime/host_build_graph/aicpu/aicpu_executor.cpp) 在 START 前直接写入池中。Graph 子任务由[物化线程](../../../src/a5/runtime/host_build_graph/aicpu/graph_prepare.h)在该次调用发布就绪前直接写入预留区间。启动包和 GraphExecution 都无需再保存一份完整下发数组。
- **消费。** 主数组首地址为 `pool_base + args_offset`。副本按 `[描述符][参数数组][填充]` 排列，派发地址指向数组，前 T 项指向本副本的描述符。[AICore](../../../src/a5/runtime/host_build_graph/aicore/lane_loop.h) 预取和调用均直接使用该地址，不再加启动包基址。谓词保留原寻址规则，SPMD 上下文仍从 SSBUF 读取。

## 开发与验收清单

| 改动位置 | 完成条件 |
| -------- | -------- |
| [参数构造](../../../src/common/host_build_graph/types.h)和[签名](../../../src/common/task_interface/callable.h) | 小任务沿用内联存储，宽任务按需扩展。Host 镜像和录制池扩容时保持已借出引用有效。CoreCallable 采用 64 B 头、代码和变长方向表的顺序，保持代码起点固定。协议升级至第 4 版，旧产物须重建。 |
| [池布局](../../../src/a5/runtime/host_build_graph/host/calendar_image.cpp)和[物化](../../../src/common/host_build_graph/device/graph_execution.cpp) | A5 GraphExecution 借用本轮池中的区间，移除按子任务数乘 48 的独立分配。用 64 位计算并检查长度、偏移和终点。描述符与参数数组分区校验，跨区距离放不进 32 位时用 `args[0]` 定位首个描述符。 |
| [副本](../../../src/a5/runtime/host_build_graph/runtime/scheduler/argument_replicas.h)和[预取](../../../src/a5/runtime/host_build_graph/runtime/scheduler/argument_metadata.h) | 规划、写入和校验共用同一长度函数。保留两个 16 位预取字节数字段时，编码上界为 T ≤ 511 且 T + S ≤ 8184。超限在下发前报告请求数与支持范围。 |
| [依赖登记](../../../src/common/host_build_graph/host/orchestrator.cpp)、[转储](../../../src/a5/runtime/host_build_graph/aicpu/args_dump_service.cpp)和[缓存分析](../../../simpler_setup/a5_input_cache.py) | 宽任务使用多字位图，扩展标量类型表。A5 HBG 的 48、49 槽可存普通参数，其他后端保留原有契约。 |

- [布局单测](../../../tests/ut/cpp/a5/runtime/host_build_graph/test_hbg_task_image.cpp)核对上表各偏移和两种总长，覆盖空池、零参、容量不足、512+0 和 0+8185。验证所有派发地址落在本轮池内。
- 对 33+5、1+17、41+5、48+17、65+5 各组签名，将对应 Kernel 分别作为普通任务和 [Graph 子任务](../../../tests/st/a5/host_build_graph/graph_execution/)运行。换基址与继承值重放，逐槽核对指针、标量、输出、SPMD 信息和副本。将 `args[64]` 设为 INOUT，检查后继依赖及转储。
- 在 A5 上使用 DSpark EP2、每卡 B8、S4、128K 前缀，同卡交替运行基线和候选，分别验收 Host、Device Wall 和 AICore Wall。另用小任务检查启动开销。
