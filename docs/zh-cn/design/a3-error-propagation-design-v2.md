# Simpler A2/A3 本地 L2 Program 错误传递方案

**一次运行只向调用方报告一个主错误。** 本阶段解决已知的 AICPU 通用异常 `507018` 遮蔽设备失败码的问题。例如，Lane 先收到本次完成事件的 `507018`，随后 finalize 确认设备已发布 `-200302`，调用方最终看到 `-200302`。Lane 已保存的 `507000`、`507046` 等其他等待异常保持不变。

沿用主线的完成槽、设备终态、流上输出拷贝和运行生命周期。变更限于首错记录和调用方收到的错误。

| 路径 | 本阶段范围 |
| ---- | ---------- |
| A2/A3 普通 L2 Program，TMR 和 HBG，上板及仿真 | 补齐 AICore 首错保护，统一 prepare 和 finalize 的主错误选择。仅上板涉及完成事件的 `507018` 替换 |
| A5、A6 | 保持现有选码规则。启用前须按平台补齐所有支持的运行时的完成槽首错保护，并验证设备终态、事件归属和控制码重号。仅修改平台开关不足以启用该行为 |
| Kernel 执行模式、调用方自行提交、框架接管 | 沿用主线的错误优先级和资源管理协议 |
| 邮箱提交、L3/L4 跨进程传播、多卡错误归属 | 保留原规则。只有能确认父子运行与事件的对应关系后，才能扩展替换范围 |

## 1. 主线已经记录了什么

以 `tensormap_and_ringbuffer`（TMR）Kernel 索引越界为例。在主线上，即使设备已发布 `-200302`，调用方仍可能看到 `507018`。Host 读到设备码后仍可能返回流同步错误，Lane 也可能保留先前的等待异常。本地改动分别在 [Host 选择报告码](../../../src/common/platform/onboard/host/c_api_shared.cpp)和 [Lane 交付异常](../../../src/common/worker/chip_run_lane.cpp)时处理这两个问题。

同一次执行的错误按以下路径传递。

```mermaid
flowchart TD
    A["AICore 主动报告 200302"] --> B["执行块完成槽"]
    B --> C["AICPU 确认块结束，读取并转报"]
    C --> D["设备选择并发布 -200302"]
    D --> E["Host 在已有失败路径取得有效终态"]
    S["流同步返回 507018"] --> E
    E --> F["finalize 返回 -200302"]
    W["等待本次执行的完成事件时先报 507018"] --> L["Lane 核对原异常来源和运行归属"]
    F --> L
    L --> P["Python 异常报告 -200302"]
```

### 1.1 完成槽只传递当前执行块主动上报的错误

1. 调度器为每个核准备两个可复用的完成槽。派发时，`AsyncCtx.completion_error_code` 指向相应槽的 `error_code`。[TMR](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_cold_path.cpp) 和 [host_build_graph（HBG）](../../../src/a2a3/runtime/host_build_graph/runtime/scheduler/scheduler_cold_path.cpp) 都有这条路径。
2. TMR Kernel 调用 [`report_kernel_error`](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/kernel_error_api.h) 写入错误，随后立即从 `kernel_entry` 返回。若携带详情，先刷新详情，再发布带标志的错误码。
3. FIN 表示 AICore 已结束当前执行块，异步请求仍可能在途。AICPU [看到 FIN 或通过后续任务的 ACK/FIN 确认前一块结束](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_completion.cpp)后，按 `[core_id][expected_reg_task_id & 1]` 找到对应槽，先检查错误，再处理完成条件。失败块不能按成功释放下游依赖。
4. [TMR](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/scheduler/scheduler_completion.cpp) 尝试向编排槽转报错误，让等待中的编排器感知失败。转报时优先使用已观察到的调度错误，否则使用本块错误。已有编排错误保持不变。随后用本块错误走调度失败处理。[HBG](../../../src/a2a3/runtime/host_build_graph/runtime/scheduler/scheduler_completion.cpp) 只走调度路径。

AICPU 自己发现的调度错误直接进入调度槽，TMR 编排错误直接进入编排槽。HBG 在 Host 编排，[绑定失败](../../../src/a2a3/runtime/host_build_graph/host/runtime_maker.cpp)时用户图还未执行。以上路径均无需经过 AICore 完成槽。

### 1.2 设备选定一个运行结果

**首错按槽保留，主错误按主线规则选出。** 不同线程并发报错时，沿用已有优先级，无需跨核比较时间戳。

- [TMR](../../../src/a2a3/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp) 优先取编排槽，其次取调度槽。[HBG](../../../src/a2a3/runtime/host_build_graph/aicpu/aicpu_executor.cpp) 只有调度槽。[状态转换](../../../src/common/runtime_status/error_codes.h)将正码转为负值，已有负码保留原值。
- [`run_terminal_select`](../../../src/common/platform/include/common/run_terminal_accumulator.h) 优先取共享头的失败状态，其次取参与线程记录的失败。设备将选定的状态写入本次运行的 [`DeviceRunResultRegion`](../../../src/common/platform/include/common/device_run_result.h)，最后提交 `verdict`。

Host 先看到 `507018`，不会改变设备已经写好的 `-200302`。Host 只需读取本次运行的结果，不能从可能已被下一次运行复用的共享头补查错误。

## 2. 从记录到异常交付

新增的首错保护和主错误选择集中在 `src/common/runtime_status/`。AICore 通过 [`completion_error.h`](../../../src/common/runtime_status/completion_error.h) 判断异步错误能否写入完成槽。Host 上板和仿真通过 [`run_error.h`](../../../src/common/runtime_status/run_error.h) 选择主错误并给出等待异常的替换许可。运行时继续负责同步、刷新和资源释放，Lane 持有并交付异常。

### 2.1 AICore 只写入第一个有效错误

[`record_completion_error`](../../../src/common/runtime_status/completion_error.h) 统一检查新错误码非零、任务 token 有效、槽指针有效且槽内错误码为零。每个完成槽由对应的 AICore 写入。各调用点继续负责自己的参数校验、刷新和退出。

| 写入点 | 规则 |
| ------ | ---- |
| [TMR](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/completion_context.h) 与 [HBG](../../../src/a2a3/runtime/host_build_graph/runtime/async_kernel_api.h) 的 `defer_error` | 保持 `void` 接口。登记溢出仍返回失败，仅空槽写入 `200502`，不改动已登记的条目和数量 |
| [`report_kernel_error`](../../../src/a2a3/runtime/tensormap_and_ringbuffer/runtime/kernel_error_api.h) | 先校验错误类型和槽布局。只有首错可写详情，先刷新详情，再发布带标记的错误码 |
| [`SlabCompletionWriter::fail`](../../../src/common/platform_comm/async/slab_writer.h) 与 [RDMA `fail_request`](../../../src/a2a3/runtime/backend/rdma/rdma_completion_kernel.h) | 沿用原来的首错语义。保留 writer 的本地错误以及 RDMA 刷新和返回失败的行为 |

### 2.2 Host 只在已有的执行失败路径选码

**范围。** [`use_program_error_policy`](../../../src/common/worker/native_run_context.h) 同时用于 prepare 和 finalize。要求平台启用 `PLATFORM_PROGRAM_DEVICE_ERROR`，模式已锁定为 Program，由本地运行时提交和回收。排除独立提交、框架接管、邮箱提交、已发出对端取消请求的运行。finalize 还排除执行门取消。

**准备失败。** [`select_prepare_error`](../../../src/common/runtime_status/run_error.h) 保留普通准备失败码，另记回滚错误。对于 `RESOURCE_WAIT`、`PREPARED_INCOMPATIBLE` 和诊断容量等待，回滚失败时保留原控制协议，避免误报可以重试。

**执行失败。** `completion_rc` 保存首错，`execution_failure` 记录执行错误的来源。部分启动失败时记录 `Launch`，随后仍要 drain。即使 drain 发现设备失败且解绑也失败，首次 finalize 和清理重试都保留启动码。只有 drain 的执行错误最先写入时才记录 `DeviceDrain`。仅诊断失败时来源为 `None`。

[上板](../../../src/common/platform/onboard/host/c_api_shared.cpp)和[仿真](../../../src/common/platform/sim/host/c_api_shared.cpp)各自完成同步、读取结果和释放资源。在本次 finalize 的栈上保留 [`ProgramError`](../../../src/common/runtime_status/run_error.h)。平台函数的提前返回和正常返回都经过同一个 `report` 出口。该出口不再访问可能已销毁的上下文。

- 只有来源为 `DeviceDrain` 且本次运行有有效 `Failed` 终态时才选用设备码。结果缺失、读取失败、内容矛盾或设备记录为成功时保留执行码。
- 上板尚未确认物理完成时只允许使用已有缓存，仍保留上下文、工作区及设备可能使用的资源。仿真复用生产线程退出后的运行结果。
- 成功路径不增加回读、等待或轮询。仅输出、清理或诊断失败时沿用主线顺序。

**阻塞 C 接口。** `simpler_run` 在准备阶段遇到 `RESOURCE_WAIT`（`-1006`）时允许重试准备，在等待阶段遇到 `WAIT_INCOMPLETE`（`-1008`）时保留上下文供调用方重试 finalize。进入收尾后只调用一次 `simpler_finalize_run_with_origin`。若设备失败码恰好等于这两个保留值之一，[`blocking_run_status`](../../../src/common/runtime_status/run_error.h) 记录原始设备码并返回 `PTO_RUNTIME_ERR_INTERNAL`（`-1000`），避免重复提交或访问已销毁的上下文。其他设备失败码原样返回。分步调用的 finalize 仍报告原始设备码。

### 2.3 Lane 只替换本次完成事件的 `507018`

[流同步](../../../src/common/worker/chip_worker.cpp)返回的整数由 Worker 暂存，[非零的 finalize 返回值优先](../../../src/common/worker/chip_worker.cpp)。第 2.2 节的选码规则适用于这条路径。**若 Lane 已保存等待异常，只允许替换本次完成事件的 `507018`。** 下表假设执行失败，且 finalize 已确认本次设备码为 `-200302`。

| Lane 在 finalize 前保存的异常 | finalize 返回码 | 调用方看到的主码 |
| ----------------------------- | --------------- | ---------------- |
| 无，只有流同步返回 `507046` | `-200302` | `-200302` |
| 本次执行的完成事件返回 `507018` | `-200302` | `-200302` |
| 本次执行的完成事件返回 `507000` 或 `507046` | `-200302` | 分别保留 `507000` 或 `507046` |
| 线程绑定或跨运行等待先报 `507018`，后续清理可正常进行 | `-200302` | 保留原异常 `507018` |

[`507018` 只说明发生了 AICPU 通用异常](../../troubleshooting/device-error-codes.md#host-side-cann-codes)。其他 SDK 状态可能表示独立故障，不能仅凭设备已失败就覆盖。今后若要扩大替换范围，需验证新增状态确实来自本次执行，并测试同一码来自其他来源时仍保留原异常。

**平台给出替换许可。** 仅当以下两项同时成立，平台才返回 `replace_wait_error = 1`。

1. [首次失败的观察](../../../src/common/platform/onboard/host/device_runner_base.h)来自[本次完成事件](../../../src/common/platform/onboard/host/device_runner_base.cpp)，原始返回码为 `507018`。阻塞和协作观察共用同一记录，后续观察成功或失败均不覆盖它。线程绑定、对端取消、跨运行等待或退役先失败时，即使后来本次事件也返回 `507018`，仍保留原异常。
2. finalize 确认运行符合第 2.2 节的范围、执行确实失败，并选用了本次设备失败终态的错误码。

**平台和 Worker 传递带来源的结果。** [`simpler_finalize_run_with_origin`](../../../src/common/worker/runtime_c_api.h) 沿用 `simpler_finalize_run_with_detail` 的参数，返回 `SimplerFinalizeResult`。`code` 是报告码，`device_failure` 表明选用了设备终态，`replace_wait_error` 仅表示有权替换等待异常。仿真没有 SDK 完成事件，替换许可恒为零。未提供来源入口的模块由 [Worker](../../../src/common/worker/chip_worker.cpp) 只调用一次 `simpler_finalize_run_with_detail`，两个标记均为零。

**数值相同也要区分来源。** 设备码可能与 Core Swimlane 诊断、URMA 排空失败或执行门取消重号。Worker 对已确认的设备码抛出普通运行失败，不能按诊断异常处理、因数值相同而隔离完整的上下文，或把设备失败当作取消吞掉。真实的 Host 控制状态仍走原路径。

**仿真等待的保留值。** 仿真可直接返回设备码。若本地 A2/A3 Program 已完成，设备码恰为 `-1008`，`simpler_wait_run` 先返回 `PTO_RUNTIME_ERR_INTERNAL`，避免调用方误把已完成的运行当成 `WAIT_INCOMPLETE`。原始终态不变，finalize 仍报告带设备来源的 `-1008`。真正未完成的等待继续允许重试。

**Lane 统一处理异常引用。** 在 `ChipRunLaneState` 内集中完成记录和替换。每个运行只多保存一个临时的 `std::exception_ptr`，所有操作均在 Lane 锁内完成。

- **记录。** [阻塞等待](../../../src/common/worker/chip_run_lane.cpp)、[关闭或排空时等待](../../../src/common/worker/chip_run_lane.cpp)、[协作观察](../../../src/common/worker/chip_run_lane.cpp)及[协作观察失败后延后清理](../../../src/common/worker/chip_run_lane.cpp)统一调用 [`record_wait_error`](../../../src/common/worker/chip_run_lane.cpp)。仅当此次异常首次写入 `run->error` 时，同步保存其引用。沿用 [`poison_with`](../../../src/common/worker/chip_run_lane.cpp) 停止接收后续任务。延后清理时保留引用，不提前阻塞或执行 finalize。
- **交付。** 复用 [`finish()` 中的 `record_finalize_error`](../../../src/common/worker/chip_run_lane.cpp) 作为唯一替换点。只有 `replace_wait_error` 为 1、临时引用非空且仍等于本次 `run->error` 时，才将该异常换成 finalize 异常。`run->poison_error` 和 Lane 的 `poison` 仅在各自仍指向原异常时同步更新。保留独立异常和停止接收任务的状态。交付结束后清除临时引用，重复等待不再执行 finalize。

[普通 poll](../../../src/common/worker/chip_run_lane.cpp) 及其延后清理沿用原有优先级，不登记为等待异常。启动失败和其他运行的异常也不登记。整个判断不解析异常文本，不凭槽号或错误码相同认定来源。

## 3. 对外返回规则

按表从上到下匹配。第 4 行只决定 Lane 抛出哪个异常，平台 finalize 仍按后续各行选码。

| 顺序 | 条件 | 对外结果 |
| ---- | ---- | -------- |
| 1 | 不在第 2.2 节范围内，或调用本身无效、上下文归属不明 | 完整保留主线结果和异常 |
| 2 | 资源等待、准备回退、诊断容量等待、取消、[线程绑定失败](../../../src/common/platform/onboard/host/c_api_shared.cpp)、[`WAIT_INCOMPLETE` 或 URMA 尚未排空](../../../src/common/platform/onboard/host/c_api_shared.cpp) | 保留原协议。不得将可重试状态当作运行首错，也不得用设备码掩盖无法继续操作的状态 |
| 3 | 普通 prepare 失败，尚未提交用户图 | 报告准备失败码。回滚失败另记日志，只有[已确认释放](../../../src/common/worker/chip_worker.cpp)时才能按 `RunPreparationRefused` 交付 |
| 4 | Lane 已保留本次启动、等待或观察异常 | 符合第 2.3 节的等待异常进入下一行，其余保留原异常。其他运行的错误不得作为本次主错误 |
| 5 | 首次失败来自 drain 的执行错误，已有有效设备失败终态 | finalize 报告带符号的 `terminal.code`，Worker 和 Lane 透传。`simpler_run` 对设备 `-1006` 和 `-1008` 记录原码并返回 `-1000`。不同的同步状态、后续清理或诊断错误写日志 |
| 6 | 先有部分启动失败，或执行失败但没有有效设备码 | 保留原执行失败码。后续清理、回收或诊断错误写日志 |
| 7 | 准备与执行均成功，输出、解绑、资源释放或诊断失败 | 保留[上板](../../../src/common/platform/onboard/host/c_api_shared.cpp)和[仿真](../../../src/common/platform/sim/host/c_api_shared.cpp)原有失败顺序和异常类型，不能返回成功 |
| 8 | 全部完成且无错误 | 正常返回 |

**返回码与释放证据分别处理。** 主错误只用于报告。原始执行、回滚和清理状态继续驱动输出交付、释放与重试，不能用 `SimplerFinalizeResult::code` 或 `replace_wait_error` 覆盖这些状态。

- **准备回滚。** [上板](../../../src/common/platform/onboard/host/c_api_shared.cpp)和[仿真](../../../src/common/platform/sim/host/c_api_shared.cpp)按原条件发布释放凭据。即使准备失败码相同，Worker 也只在[消费到本次释放凭据](../../../src/common/worker/chip_worker.cpp)时抛出 `RunPreparationRefused`。缺少凭据时不得将本次拒绝视为安全，未释放资源仍由原持有者负责。
- **直接 C 调用。** 任一 finalize 接口返回错误后，在原上下文和存储上串行调用 [`simpler_query_run_cleanup(ctx, runtime)`](../../../src/common/worker/runtime_c_api.h)。`RETRYABLE` 表示保留参数和存储，只重试 finalize。`RELEASED` 表示本次借用已结束，可以复用存储，失败运行的输出仍不可用。`UNKNOWN` 表示无法确认，保留资源并停止自动重试。查询只读，不等待设备，也不消费准备阶段的释放凭据。下次 prepare 会使旧凭据失效。
- **清理提前返回。** [解绑失败](../../../src/common/platform/onboard/host/c_api_shared.cpp)或[资源释放失败](../../../src/common/platform/onboard/host/c_api_shared.cpp)时，已确定的主错误优先，清理码另记日志。保留原来的返回点和未释放资源。[Worker](../../../src/common/worker/chip_worker.cpp) 仍依据上下文标记、调用是否抛出及原协议状态，区分已销毁、仍可重试和必须隔离。Lane 的[独立故障](../../../src/common/worker/chip_run_lane.cpp)继续可见。
- **仅清理失败。** 提前返回时输出校验错误优先于解绑或释放错误。到达清理末尾时，上板依次检查时钟日志导出、输出校验、资源释放、工作区回收、结果区释放和诊断，仿真依次检查时钟日志导出、输出校验和解绑。

例如，Kernel 索引越界，等待和同步都返回 `507018`，本次运行的设备终态为 `Failed(-200302)`。原始 wait 返回值和 SDK 日志仍为 `507018`，最终 Python 异常的主错误为 `-200302`。省略运行标识和 Lane 状态前缀后如下。

```text
RuntimeError: finalize_native_run failed with code -200302
```

## 4. 验收用例

| 场景 | 返回码与状态分别断言 |
| ---- | -------------------- |
| [完成槽](../../../tests/ut/py/a2a3/nohardware/test_a2a3_async_context.py) | TMR、HBG 均忽略空码。空槽溢出写 `200502`，已有错误后重复溢出仍保留首码、登记数量和条目。另测 [TMR 详情](../../../tests/ut/cpp/a2a3/runtime/tensormap_and_ringbuffer/test_kernel_error.cpp)不被覆盖 |
| [准备和清理](../../../tests/ut/cpp/common/runtime_status/test_run_error.cpp) | 准备失败 `-4311` 后释放失败 `-919`，普通 Program 保留 `-4311`。未释放时无释放凭据，清理可按原协议重试 |
| [事件和结果](../../../tests/ut/cpp/common/platform/test_native_admission.cpp) | 覆盖相同数值的线程绑定失败和事件失败，连续观察、无有效终态及逆序观察。无物理完成证据时不得释放资源 |
| [部分启动与解绑](../../../tests/ut/cpp/common/platform/test_native_admission.cpp) | 启动失败 `-763` 后解绑失败 `-4324`，仍报告 `-763`。首次查询为 `RETRYABLE`，重试后主码不变，查询为 `RELEASED`，合计只 drain 一次 |
| [阻塞 C 接口](../../../tests/ut/cpp/common/platform/test_diagnostic_capacity_refusal_phase.cpp) | 上板和仿真均验证设备 `-1006`、`-1008` 返回 `-1000`，`-200302` 原样返回，完成后无在途运行。资源不足时先等待前一运行退役再提交，真实等待未完成时保留上下文 |
| [Worker 与 Lane](../../../tests/ut/cpp/common/hierarchical/test_chip_run_lane.cpp) | 阻塞、关闭、协作观察和延后清理共用替换规则。验证回退只调用一次，重复等待不重复清理，重号时仍抛出设备错误 |
| [控制码和隔离](../../../tests/ut/cpp/common/hierarchical/test_chip_run_lane_joined_launch.cpp) | 设备码与 URMA 排空失败同值时，完整上下文仍可按原条件重试。第二次 finalize 后确认上下文销毁、所有者清空。真实的排空失败和不完整的上下文仍按原规则隔离 |
| [Python 异常](../../../tests/st/a2a3/tensormap_and_ringbuffer/kernel_validation/test_kernel_validation.py) | AIC、AIV 索引越界均期望 `-200302`，同时检查后续提交被拒绝和关闭行为。主线输出拷贝由流执行，失败时不依赖缓冲区值判断成功 |
| 平台和模式 | 按开头的范围验证平台、调用方提交、框架接管、邮箱和取消。成功路径不引入额外结果回读或同步 |

返回值示例见[设备错误码说明](../../troubleshooting/device-error-codes.md#how-an-error-reaches-you)。[完成事件与流观察](../../design/run-completion-fence.md#local-program-error-reporting)说明了为什么报告设备错误后仍需单独确认资源可以释放。
