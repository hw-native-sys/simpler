# A5 HBG Calendar 的 Graph heap 复用设计

A5 Calendar 在同一个 phase 中调度顶层任务和 Graph 子任务，并串行执行复用同一私有 heap 地址的 Graph。Host 为每个 Graph 填写自己的 `packed_buffer_base/end`：当物理 heap 容量允许时为各非空 Graph 分配互不重叠的独立区间以避免人工串行与额外 cache 失效；当容量紧张时自动合并回共享的 `max(Graph::required_heap)` 区间。每个实例仍独占 `GraphExecution`、子任务记录和参数存储，AICPU 可以提前准备后续实例。 [A5 Graph 边界合同](../../../src/a5/runtime/host_build_graph/README.md#graph-boundaries)

## 地址与生命周期

Graph recording 将子任务的私有张量打包为相对偏移。`required_heap` 包含内部中间输出和 Graph 内 `rt_alloc_tensors` 产生的私有张量。设备绑定 `SUB_TASK` 张量时，将偏移加到该实例的 `packed_buffer_base`。Graph 间的数据通过 boundary 传递，例如 G0 写入调用方提供的 `OUTPUT_EXISTING`，G1 将同一个张量绑定为输入。顶层任务的分配依照原有 TensorMap 和依赖协议。 [Graph 参数绑定](../../../src/common/host_build_graph/docs/GRAPH_EXECUTION.md)

- Graph 内私有张量和 view 使用该 Graph 的 `packed_buffer_base/end`，有效期从本实例的首次访问到最后一次访问。
- `GraphExecution`、子任务记录、kernel args 和依赖数据使用该 Graph 的 `graph_execution_address/bytes`，有效期从 AICPU 开始准备该实例到 run 清退。
- Graph boundary 和顶层普通任务输出的地址由调用方或顶层任务提供，生命周期由其依赖关系决定。

## Host 布局和绑定

1. 缓存命中和延迟录制补齐都先用现有 `TaskAllocator` 分配各实例的执行存储。容量由 A5 的 `task_image::graph_storage_bytes` 计算。 [Graph 提交与补齐](../../../src/common/host_build_graph/host/graph_submit.cpp)
2. 所有 Graph 就绪后，`bind_recorded_graphs` 遍历 Graph，校验每个实例的执行存储，并统计 `max(required_heap)` 与按 `PACKED_OUTPUT_ALIGN`（1024 B）对齐后的独立总需求。当独立总需求在物理 heap 容量内时，为各非空 Graph 预留互不重叠的独立区间；随后 `plan_and_rewrite_host_heap` 若发现规划峰值超出 `heap_capacity`，会自动把各 Graph 输出合并回同一个共享的 `max(required_heap)` 物理区间并重写各 `packed_buffer_base/end`。最大值为零时，各实例得到空区间。没有 Graph 时跳过这一步。 [Host 绑定](../../../src/a5/runtime/host_build_graph/host/runtime_maker.cpp)
3. 镜像打包对每个 Graph 的业务数据地址和执行存储地址分别重定位。AICPU 从同一个 descriptor 读取两段地址，校验区间并用实例执行存储准备参数。子任务的私有张量和 packed buffer 都基于 `GraphExecution::heap_base`。A2/A3 按本运行时的连续块布局定位。 [A5 镜像打包](../../../src/a5/runtime/host_build_graph/host/image/image_pack.h) · [设备绑定](../../../src/common/host_build_graph/device/graph_execution.cpp)

Host 在统一 DAG 中将共享同一非空 heap 地址的前一实例的所有 sink 连到后一实例的所有入口任务，即使两个 shell 没有显式 DAG 边。登记的异步访问随对应任务的逻辑完成结算，后续实例随后可以覆盖相同地址。AICPU 提前准备参数时写入各自的执行存储，并发布已物化的绑定前缀。AICore 在读取 Graph 行的 dispatch 前等待对应前缀，或直接观察到全局绑定已发布。 [Graph 依赖构造](../../../src/a5/runtime/host_build_graph/host/calendar_phases.h) · [Calendar 镜像构造](../../../src/a5/runtime/host_build_graph/host/calendar_image.cpp)

## 容量和验证

令 `O` 为顶层分配，`M_i` 为第 i 个 Graph 的执行存储，`W_i` 为其 `required_heap`。忽略对齐时，原需求为 `O + sum(M_i) + sum(W_i)`，复用后为 `O + sum(M_i) + max(W_i)`。例如，顶层和执行存储合计 30 MiB，三个 Graph 分别需要 48、64、56 MiB 时，需求从 198 MiB 降至 94 MiB。

回归场景连续提交三个 Graph，由中间实例提出最大需求。仿真中旧布局需要 787 KiB，新布局需要 403 KiB；新布局在 402 KiB 时拒绝绑定，在 403 KiB 时正确执行。固定 GM heap 容量沿用 `runtime_env.ring_heap[0]`，需要减少设备保留量时可为新 context 配置更小的容量。 [Graph 执行回归](../../../tests/st/a5/host_build_graph/graph_execution/test_graph_execution.py) · [Host 容量检查](../../../src/a5/runtime/host_build_graph/host/runtime_maker.cpp)

DSpark 8K EP2/TP2 B12 的原始捕获中，每 rank 的 HBG heap 需求为 1,291.42 MiB，Graph 实例数为零。将 40 个 target layer 分别改为 Graph 后，按捕获重建的独立地址布局约为 1,293.09 MiB，复用地址布局约为 368.15 MiB。该估算涵盖 HBG GM heap，精确需求取决于改造后的 boundary、私有输出和 Graph。
