# HBG 顶层 Calendar 的分桶接口

## 目标与职责

在 A5、a5sim 和 A6 的 Host Build Graph 中，编排函数为每次绑定选择顶层
Calendar 桶。[#3942](https://github.com/hw-native-sys/simpler/issues/3942)
中的 MoE 编排可以按本卡的工作量分桶。每张卡在自己的 Callable 注册内查表，
不需要知道其他卡的桶号。组提交仍然产生一个 DAG 节点和一个完成句柄。

| 信息 | 决策方 | 生命周期 |
| ---- | ------ | -------- |
| 张量和标量 | 调用方通过 `TaskArgs` 或 `GroupTaskArgs` 提交 | 一次调用 |
| DFX 诊断、输出目录和 PGO 训练模式 | 调用方通过 `CallConfig` 指定 | 一次提交 |
| 顶层执行计划的桶号 | 顶层 C++ 编排通过 `rt_set_outer_calendar_hash` 声明 | 一个成员的一次绑定 |
| 子图执行计划的桶号 | 支持分桶的 `rt_submit_graph` 通过 `GraphSubmitOptions` 指定 | 一次子图调用 |
| 绕过缓存与训练 | Worker 初始化或 Callable 注册时设置 `disable_pgo` | Worker 或注册的生命周期 |

如果把桶号作为提交参数，调用方需要复制编排中的分支条件，并在组提交中维护
另一个按逻辑 rank 排序的列表。编排已掌握决定任务结构的全部信息，包括
Host 控制数据、实际核数和本地分支结果。将分桶放在编排内还避免了在本地
mailbox 和 Direct MPI 中传送桶号，以及在参数回放时复用过期的键。

`CallConfig.calendar_pgo_mode` 属于 DFX 配置。它控制缓存未命中时的训练范围，
可选 `default`、`graph_only` 和 `disabled`。三种模式共用同一缓存，
单独选择训练模式无需设置 `output_prefix`。`disabled` 仍会缓存静态执行计划。

## 编排接口

`orchestration_api.h` 提供 `void rt_set_outer_calendar_hash(uint64_t hash)`。
例如，仅当顶层结构完全由块数决定时，编排可以这样选择桶。

```cpp
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto rows = args.scalar<uint64_t>(0);
    const auto blocks = rows / 128 + (rows % 128 != 0);
    rt_set_outer_calendar_hash(blocks);
    for (uint64_t i = 0; i < blocks; ++i) {
        submit_block(args, i);
    }
}
```

`submit_block` 代表业务自己的任务提交函数。分桶不额外占用标量槽。
固定结构可以显式调用 `rt_set_outer_calendar_hash(0)`。整个 uint64 范围都有效。
允许在第一次提交前、任务构建中或最后一次提交后设置，最晚在顶层入口返回前完成。

运行时把传入的 64 位整数作为完整桶号。内部哈希表即使把两个桶号映射到
同一槽，也会按完整整数判等。调用方无需了解内部散列算法。
若两个不兼容的配置在调用前已被压成同一整数，运行时无法还原原始字段。
需要严格区分时，优先直接使用唯一编号，或按互不重叠的位段编码已校验范围的字段。

同一注册内，同一键要求普通任务的顺序、kernel、执行宽度、依赖及资源边、
同步约束和子图插入位置兼容。仅数值或地址变化且结构兼容时可以复用。
如果路由改变了通信依赖，即便本地行数相同，也应使用不同的键。
只切换子图自己的桶且外层约束不变时可以沿用顶层键。
从首次绑定起设置 `SIMPLER_HBG_CALENDAR_DFX_ENABLE=1` 可检查桶内结构。

## 绑定、失败和重试

1. 每次绑定以空的可选键开始。编排动态库通过当前 `OrchContext` 和 `OrchOps`
   将键写入本次编排的 Host 状态。禁止使用进程全局变量或注册级的可变键。
2. 顶层入口每次最多设置一次。重复设置，即使值相同，或在子图录制中设置，
   都会使本次编排失败。异步录制与同步录制遵循同一规则。
3. 在顶层编排结束并收齐录制结果后，缓存开启时必须已有键。漏设在 Host
   绑定阶段报告错误，失败成员不启动。禁用整个缓存时允许省略。A2/A3 和
   WSE 沿用各自的调度规则。子图桶与顶层桶独立。
4. `HostPreparePlan` 保存该键直到资源提交完成。资源等待后的重试只恢复执行计划，
   不重复调用用户编排。下一次绑定重新从空键开始。查找、训练和发布使用同一键。
5. 成员独立执行编排，因此 Python 提交前无法检查所有成员是否设置了键。
   如果本地多芯片组在派发时已获执行许可，L3 直接发送 `TASK_READY`。
   各 L2 完成本次编排和绑定后即可按本卡的 FIFO 顺序入队，无需等待其他成员
   准备完毕。仅获准备许可的请求仍需等待激活。
6. 任一成员绑定失败时，组只报告一次失败。L3 停止派发本次运行的后续任务，
   请求取消尚未启动的工作，并等待已启动的成员结束。Host 编排的副作用和
   其他成员的设备写入都不会回滚。无法在清理时限内确认执行结束时，必须
   隔离相关资源，直到 Worker 成功销毁。

## 开发与迁移

[操作表](../../../src/common/host_build_graph/host/orch_ops.h)中的
`set_outer_calendar_hash` 接收当前上下文和键。A5 和 A6 在构造顶层上下文时，
将目标指向本次 `HostPreparePlan` 的 `std::optional<uint64_t>`。
[Host 实现](../../../src/common/host_build_graph/host/runtime_core.cpp)先检查当前
线程是否在录制子图，再读写该键。这样即使录制线程和顶层入口并发，也只有
顶层线程能够访问键。每次绑定只需一个可选整数，无需额外遍历任务图。

[A5 的查表入口](../../../src/a5/runtime/host_build_graph/host/state.h)和
[A6 的发布入口](../../../src/a6/runtime/host_build_graph/host/state.h)
在获取注册项的 Calendar 缓存后检查键。关闭缓存时，即使编排设置了值也不会
创建缓存项。A2/A3 和 WSE 的 HBG 以及 A2/A3 和 A5 的 TMR 可编译同一份
共享编排源码，忽略顶层键。子图接口仍按平台区分。

从 [#3690](https://github.com/hw-native-sys/simpler/pull/3690) 的调用方式迁移时，
将分桶条件移入实际决定调度结构的编排分支。删除仅用来传递桶号的
`CallConfig` 构造、包装函数和调用参数。保留真正使用 DFX 的配置。
如果调用已提供行数、路由或控制张量，直接复用这些输入。显式参数列表与
`GroupTaskArgs` 模板都通过 `submit_next_level_group` 提交，每次提交生成一个组任务，
无需在 Python 端按 rank 维护额外参数。

Python 绑定、原生客户端、运行时和编排动态库必须用同一版本源码构建和部署。
本地 mailbox 的父子进程和 Direct MPI 的所有 rank 都必须使用同一版本的 Simpler。
[`CallConfig` 布局](../../direct-mpi/protocol.md#wire-encoding)包含 8 个 int32 和
1024 字节的输出目录，本地占 1056 字节。
保留每张卡各自的顶层和子图缓存、调度算法、训练与结构检查。

## 验收

验收使用显式参数列表和 `GroupTaskArgs` 模板，验证重排后的成员、实际输出和各自的缓存事件。
例如按行数分桶时，两个成员从 `[128, 256]` 变为 `[128, 384]`，
第一个成员应复用 128，另一个成员应首次构建 384。还需覆盖显式零、最大值、
固定桶、漏设、重复设置、子图误用、缓存关闭、异步回放与跨模式复用。

运行下面的模拟用例，分别检查各芯片的业务输出和 `kind=outer` 事件。
只检查 Python 提交成功无法证明键已生效。

```bash
python -m pytest tests/st/a5/host_build_graph/graph_calendar_cache \
    --platform a5sim --device 0-1 --runtime host_build_graph
```

[双卡场景](../../../tests/st/a5/host_build_graph/graph_calendar_cache/test_graph_calendar_cache.py)
将 worker 顺序反转，按执行宽度分桶。预热后第一张卡一直命中宽度 2，
另一张卡依次运行宽度 3、4、3、3，预期两次冷建后两次命中。
另一个用例让第二个成员漏设键，检查失败只报告一次。确认本次执行结束后，
补齐键再提交同一组，核对两张卡的输出。
[原生准备测试](../../../tests/ut/cpp/common/platform/test_native_admission.cpp)
覆盖资源等待、取消和失败释放。实际芯片验证依照[测试指南](../../testing.md)
在队列中逐个运行列表和模板用例。
