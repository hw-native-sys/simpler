# A5 HBG Calendar 的 Graph heap 复用设计

A5 Calendar 在同一次 run 中串行执行 Graph。Host 为每个 Graph 填写自己的 `packed_buffer_base/end`，当前给这些字段写入相同的地址，长度取本次 run 内最大的 `Graph::required_heap`。每个实例仍独占 `GraphExecution`、子任务记录和参数存储，AICPU 可以提前准备后续实例。 [A5 Graph 边界合同](../../../src/a5/runtime/host_build_graph/README.md#graph-boundaries)

## 地址与生命周期

Graph recording 将子任务的私有张量打包为相对偏移。`required_heap` 包含内部中间输出和 Graph 内 `rt_alloc_tensors` 产生的私有张量。设备绑定 `SUB_TASK` 张量时，将偏移加到该实例的 `packed_buffer_base`。Graph 间的数据通过 boundary 传递，例如 G0 写入调用方提供的 `OUTPUT_EXISTING`，G1 将同一个张量绑定为输入。顶层任务的分配依照原有 TensorMap 和依赖协议。 [Graph 参数绑定](../../../src/common/host_build_graph/docs/GRAPH_EXECUTION.md)

- Graph 内私有张量和 view 使用该 Graph 的 `packed_buffer_base/end`，有效期从本实例的首次访问到最后一次访问。
- `GraphExecution`、子任务记录、kernel args 和依赖数据使用该 Graph 的 `graph_execution_address/bytes`，有效期从 AICPU 开始准备该实例到 run 清退。
- Graph boundary 和顶层普通任务输出的地址由调用方或顶层任务提供，生命周期由其依赖关系决定。

## Host 布局和绑定

1. 缓存命中和延迟录制补齐都先用现有 `TaskAllocator` 分配各实例的执行存储。容量由 A5 的 `task_image::graph_storage_bytes` 计算。 [Graph 提交与补齐](../../../src/common/host_build_graph/host/graph_submit.cpp)
2. 所有 Definition 就绪后，`bind_graph_definitions` 遍历 Graph，校验每个实例的执行存储，并取 `max(required_heap)`。最大值非零时，正常 GM heap 的下一个地址按 `PACKED_OUTPUT_ALIGN`（1024 B）对齐，预留该大小并填入每个 Graph 的 `packed_buffer_base/end`。最大值为零时，各实例得到空区间。没有 Graph 时跳过这一步。 [Host 绑定](../../../src/a5/runtime/host_build_graph/host/runtime_maker.cpp)
3. 镜像打包对每个 Graph 的业务数据地址和执行存储地址分别重定位。AICPU 从同一个 descriptor 读取两段地址，校验区间并用实例执行存储准备参数。子任务的私有张量和 packed buffer 都基于 `GraphExecution::heap_base`。A2/A3 按本运行时的连续块布局定位。 [A5 镜像打包](../../../src/a5/runtime/host_build_graph/host/image/image_pack.h) · [设备绑定](../../../src/common/host_build_graph/device/graph_execution.cpp)

Graph phase 的 shell 在全部 sink 逻辑完成后发布完成。下一 Graph 的入口等待覆盖这条 phase 边界，即使两个 shell 没有显式 DAG 边。登记的异步访问随对应逻辑完成结算，后续实例可以覆盖相同地址。AICPU 提前准备参数时写入各自的执行存储，kernel 通过 phase 等待后才访问私有张量。未来允许 Graph 并行时，Host 可以为执行区间重叠的实例填写不同地址。 [Graph phase 排序](../../../src/a5/runtime/host_build_graph/host/calendar_phases.h) · [phase 等待构造](../../../src/a5/runtime/host_build_graph/host/calendar_image.h)

## 容量和验证

令 `O` 为顶层分配，`M_i` 为第 i 个 Graph 的执行存储，`W_i` 为其 `required_heap`。忽略对齐时，原需求为 `O + sum(M_i) + sum(W_i)`，复用后为 `O + sum(M_i) + max(W_i)`。例如，顶层和执行存储合计 30 MiB，三个 Graph 分别需要 48、64、56 MiB 时，需求从 198 MiB 降至 94 MiB。

回归场景连续提交三个 Graph，由中间实例提出最大需求。仿真中旧布局需要 787 KiB，新布局需要 403 KiB；新布局在 402 KiB 时拒绝绑定，在 403 KiB 时正确执行。固定 GM heap 容量沿用 `runtime_env.ring_heap[0]`，需要减少设备保留量时可为新 context 配置更小的容量。 [Graph 执行回归](../../../tests/st/a5/host_build_graph/graph_execution/test_graph_execution.py) · [Host 容量检查](../../../src/a5/runtime/host_build_graph/host/runtime_maker.cpp)

DSpark 8K EP2/TP2 B12 的原始捕获中，每 rank 的 HBG heap 需求为 1,291.42 MiB，Graph 实例数为零。将 40 个 target layer 分别改为 Graph 后，按捕获重建的独立地址布局约为 1,293.09 MiB，复用地址布局约为 368.15 MiB。该估算涵盖 HBG GM heap，精确需求取决于改造后的 boundary、私有输出和 Definition。
