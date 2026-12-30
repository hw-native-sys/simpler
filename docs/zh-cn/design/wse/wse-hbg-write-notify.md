# Simpler-WSE Auto Scope 阶段一的显式通信 Task 与每核 3D SRAM 管理

**Auto Scope 阶段一以 [DSv4.1 单 Device Retrieval](../../../../tests/st/wse/host_build_graph/dsv41/README.md#single-device-retrieval) 为部署参考。4 个 Reticle 属于同一 Device，由 Simpler 在一张完整 HBG 内统一排程。** 跨图 Tensor 由外部显式持有。PyPTO 或手写编排分别提交计算 Task 和通信 Task。Simpler 为通信 Task 独立排程，生成 WriteWithNotify 和核内等待。每个 Core 的固定 Tensor、图内存池和算子 workspace 共用应用 3D SRAM，按申请顺序分配。

本文描述 `wsesim / host_build_graph` 的直接 L2 提交路径。第 4 节区分模拟器实现与硬件协议草案，硬件语义参考《WSE-lite 同步方案》v0.1 第 1 章，任务链与缓冲管理参考《A Fully Distributed Runtime for WSE-lite》§3、§5.2。

## 1. 部署边界与显式通信

### 单 Device Retrieval 的部署要求

阶段一的开发和验收使用[标准 wsesim 配置](../../../../src/wse/platform/config/default_simulation.json)。一个 `Worker(WorkerSpec(2, device_id=0))` 绑定一个 `device_id`，管理 144 个 Core 和一个 GM 窗口。按每 36 个连续 Core 对应一个 Reticle 放置算子。四个[同步区域](../../../../src/wse/docs/groups-and-peer-dma.md#logical-ids-and-physical-synchronization-resources)共用一套 Calendar，跨 Reticle 的 SRAM 搬运仍是 Device 内跨核 DMA。区域划分决定 Group 资源范围，仿真结果不能据此推算跨 Reticle 的硬件时延。

沿用 [Retrieval 的部署方式](../../../../tests/st/wse/host_build_graph/dsv41/operators/retrieval/program.py)（详见 [`cases/operators/retrieval/test_retrieval.py`](../../../../tests/st/wse/host_build_graph/dsv41/cases/operators/retrieval/test_retrieval.py)）。Deploy 按逻辑 owner 顺序提供 `core_ids`。Retrieval 将 120 个 owner 分成四组，默认映射为 `core_ids[owner] = 36 * (owner // 30) + owner % 30`。

默认使用的物理 Core 为 0–29、36–65、72–101 和 108–137。迁移其他算子时，保留逻辑 rank、分片和归约顺序，让 Block、Group、Tensor、DMA 和接收端等待使用同一份物理映射。

### 单张 HBG 的规划边界

Host 在[构图与绑定](../../../../src/wse/runtime/host_build_graph/host/runtime_maker.cpp)时统一规划本张 HBG 的全部计算和通信节点。一张 HBG 可以覆盖多个算子和多个 Core。即使多张 HBG 属于同一 Layer 或同一次外层 `Worker.submit`，Simpler 仍逐图排程，不跨图推导等待或规划槽位复用。

- **图内中间 Tensor** 的所有读写都在本图内。Simpler 从首次写到最后一次使用管理存储，图内临时地址不能直接传给下一张图。
- **跨图 Tensor** 由外部编排层持有底层存储，分别以外部输出和外部输入绑定到生产图与消费图。各图跟踪图内读写依赖，并从可分配空间中排除该存储。外部编排层须保证消费图读取前生产结果已可见，并在所有图中访问该存储的计算和 DMA 都结束后，才能释放或覆盖该存储。

[L0 主路径](../../../../tests/st/wse/host_build_graph/dsv41/layers/l0_swa/program.py) 在单个 Device 上一次提交，图内包含完整的 [Gate → FFN](../../../../tests/st/wse/host_build_graph/dsv41/operators/ffn/kernels/orchestration/orchestration.h) 依赖，两者之间无需 Host 等待。[DMA 引擎](../../../../src/wse/platform/sim/host/dma_engine.cpp)允许访问同一 GM 域内已映射的远端 SRAM。阶段一迁移的任务链须在一个 L2 Worker 上一次提交，所有 Reticle 的生产、搬运和消费节点都在同一张 HBG 内。

### 显式通信 Task 是图中的读者和写者

以[五 Task 用例](../../../../tests/st/wse/host_build_graph/write_notify/test_write_notify.py)和 [C++ 编排](../../../../tests/st/wse/host_build_graph/write_notify/kernels/orchestration.cpp)为例，A 和 B 分别写本核结果，M0 和 M1 各写 X 的一个切片，C 在 Core 72 的 PE 2、3 上读取完整的 X。

```text
A 写 Y ──→ M0 读 Y，写 X[0, 2048)    ──┐
                                      ├──→ C 读 X[0, 3072)
B 写 Z ──→ M1 读 Z，写 X[2048, 3072) ──┘
```

M0 的一段 2048 B 和 M1 的四段 256 B 直接落在同一个 X 上。五次 DMA 提交产生两个独立的到达条件，M1 先到也只能放行只依赖 M1 的读者。Y、Z、X 共占三个中间存储对象。把接收核改为 Core 108 时，计算和搬运都使用新绑定。

### 当前编程入口与实现边界

Python 负责部署和提交，详见 [Worker 用法](../../../../src/wse/docs/sram.md#schedule-compute-and-transfers-on-one-device)。C++ 编排通过 [WSE 接口](../../../../src/wse/runtime/host_build_graph/common/orchestration_api.h) 分别提交计算和通信。计算保留 `rt_submit_wse_task` 与 [WseLaunchSpec](../../../../src/wse/runtime/host_build_graph/common/launch_spec.h) 的 Block 放置、参数和组协作方式。

1. **绑定外部存储。** 用 `memory.alloc_local` 分配常驻 Tensor、跨图 Tensor 和 workspace。已有只读输入可以通过 `memory.bind_input` 保护。应用在最后一个使用者完成后调用 `memory.free_local`。跨图交接使用同一外部分配，消费图等待生产图完成。直接在核窗口上做地址加法不会登记占用。
2. **提交图。** 应用只向 `TaskArgs` 写入业务 Tensor 和标量。WSE 根据编排的部署信息确定参与核和各核容量，接收核可由本次业务参数决定。每次 `worker.submit` 都独立申请图池。WSE 在原生参数副本中绑定池地址和长度，调用方的参数保持不变。
3. **声明逻辑张量。** 编排在首个 Task 之前调用一次 `rt_wse_bind_sram`，传入业务 Tensor 数量，包括应用自行分配的 workspace，不计标量和私有图池。WSE 部署在注册程序中记录私有图池数量。Host 先核对两边的声明，再按所属核绑定图池。遗漏绑定或数量不符时，Host 在下发前拒绝本次提交，无需开启诊断。单 Block 计算可用 `add_output(TensorCreateInfo)` 创建输出，再以 `get_ref` 取回。共享输出或多 Block 使用 `rt_wse_tensor(core, info)`，通过 `view` 声明各片段。覆盖区间从张量类型、偏移和 stride 推导。外部 `OUT` 起初没有可读数据，只有已写入的区间可读或转发。
4. **声明搬运。** `CoreTaskArgs` 依次添加 `add_input(src)` 和 `add_output(dst)`，可通过 `set_dependencies` 添加控制前驱。调用 `rt_submit_wse_comm_task(args, spec)`，默认由源核 PE 0 提交，可显式指定 `spec.pe`。连续等长视图可省略 `spec`。多行搬运以 `rows` 指定行数，`row_bytes`、`src_pitch` 和 `dst_pitch` 的单位均为字节。同图内展开连续轮次时，将上一笔写的 `task_id()` 传给 `spec.previous_round`。Host 校验同一落地切片和累加门限，并保留前一轮的读者。
5. **回收与诊断。** 应用通过 `run.wait()` 等待本次运行。配置独立的 `output_prefix` 后，模拟器在 DMA 排空后保存计数器终值，WSE 在成功完成时自动将提交时的分配快照写入 `wse_sram.json`，随后释放图池。等待超时会保留图池，直到确认执行结束。无法确认完成时关闭失效的 Worker，再在同一 Device 重新初始化。

受管图支持直接提交、形状和搬运长度在绑定时确定、无条件执行的 Task。需要由 Simpler 跟踪的区域不能通过 `NO_DEP` 或 `manual_dep` 与通信端点重叠。使用私有计数器的 DMA 由算子管理计数器。所有核内 DMA 都要在同一 PE 切回框架提交前释放所占的 ticket。Host 只能检查已声明的等待关系，无法从任意 kernel 的 C++ 控制流中推导隐藏等待。

独立通信 Task 表达一次从源视图到目的视图的搬运。复杂 AllGather 需要编排层先拆出各次搬运。每个片段的提交、通知和等待由 Simpler 生成。InCore 算子仍可调用集合通信原语或自行管理 DMA。每次物理搬运只交给一条路径执行。

### InCore 生产者声明数据就绪

| 数据通路 | 算子指定目的地址和通知 | 编排传入原始输出 Tensor |
| -------- | ---------------------- | ----------------------- |
| 异步 DMA | `wse::dma_submit(args, transfer)` | `wse::dma_with_notify(args, output, src, bytes, offset)` |
| 同步 TSTORE | `wse::tstore_publish(args, dst, tile, key)` | `wse::tstore_with_notify(args, output, tile, offset)` |

显式发送时，`dst` 是 PTO 目的视图，`key` 是接收核已初始化的 SA 计数器键。发送端从 `args` 取得 SA 上下文，写入成功后只发布一次。DMA 的 `transfer.notify_address` 可以使用同一个键，接收核按两者的累计字节数订阅和等待。参见[两个生产者共享计数器的示例](../../../../examples/wse/host_build_graph/sa_collectives/kernels/collectives.cpp)。

图管理的两个接口都由框架绑定通知，`offset` 是相对输出视图起点的字节偏移，省略时为 0。只有 DMA 返回需要回收的源端票据。

生产者通过 DMA 写入受管 SRAM 时，可以把通知绑定到逻辑 Tensor。以下示例中，Core 6 的计算 Task 将 1024 字节分两次写入 Core 2，两个消费者继续使用普通的 `add_input`。

```cpp
// Host 编排。部署时已为 Core 2 配置图池。
rt_wse_bind_sram(3);
const uint32_t shape[]{1024};
TensorCreateInfo info(shape, 1, DataType::UINT8);
auto x = rt_wse_tensor(2, info, DepMode::DATA_DRIVEN);
CoreTaskArgs a, b, c;
a.add_input(args.tensor(0).ref());
a.add_output(x);
b.add_input(x);
b.add_output(args.tensor(1).ref());
c.add_input(x);
c.add_output(args.tensor(2).ref());
rt_submit_wse_task(0, a, {.placement = {{6}}});
rt_submit_wse_task(1, b, {.placement = {{2, {0}}}});
rt_submit_wse_task(2, c, {.placement = {{2, {1}}}});
```

```cpp
// InCore 生产者，包含 <wse/dma.h>。本例输入、输出均为 UINT8。
const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
const auto src = input.buffer.addr + input.start_offset;
auto first = wse::dma_with_notify(args, output, src, 512);
auto second = wse::dma_with_notify(args, output, src + 512, 512, 512);
wse::dma_wait_source(args, first);
wse::dma_wait_source(args, second);
```

生产者也可以从本核寄存器同步写入远端 SRAM。包含 [`<wse/tensor_store.h>`](../../../../src/wse/platform/include/wse/tensor_store.h)，调用 `wse::tstore_with_notify(args, output, tile, dst_offset)`。框架按行连续写出 Tile 的有效矩形，写入成功后按有效字节数通知，无需回收 DMA 票据。两种写入可以共同构成一个输出。例如 DMA 写前 640 B，TStore 写偏移 640 B 处的 4 行、每行 96 B，接收核只需等一个 1024 B 的门限。

图输出和[显式 SA 写入](../../../../src/wse/platform/include/wse/tstore_with_notify.h)共用字节数检查、同步存储和写后通知逻辑。LINX 逐个写入 4 位元素时需要读回目的字节，即使列数为偶数也一样。两条路径都拒绝直接写入 4 位 Tile。生产者应先在本核打包成 `uint8_t` Tile，再按实际字节数写出。

- 编排只需在创建 Tensor 时选择模式。省略模式默认使用 `DepMode::AUTO`，两种写入都不计数，消费者按原有完成条件调度。WSE Runtime、编排库、PE Executor 和 Kernel 需要从同一版本构建并一起部署。
- 生产者传入原始输出参数的引用。DMA 接口的最后两个参数分别是传输字节数和相对于输出 View 起点的目的字节偏移，偏移默认值为 0。每个连续输出 View 由一个 Block 写入。算子负责让每个最终输出字节恰好参与一次通知，中间写入不计数。仅凭总字节数无法识别重复写入掩盖的缺口。
- Host 收齐读者信息后按提交顺序分配 Counter ID。写入同一 Core、消费它们的 Task 和 Block 集合完全相同且非空、合计字节数能用 32 位表示的输出 View 可以共享一个计数器。共享计数器的各个 View 仍占用互不重叠的落地空间。
- 无论计数器独占还是共享，WSEsim 都在生产核按 Block 和输出参数汇总各 PE 的提交字节数。生产者无需回读目的核计数器。超量写在提交前被拒绝，漏发通知或未回收 DMA 票据会在 Block 退出时报错。
- 数据到达只允许读取。显式控制前驱、其他普通输入、同一 Core 的队列顺序和存储复用约束继续生效。生产者可以在读者执行时继续处理其他输出。独立轮次可以使用各自的逻辑 Tensor。

普通 Block 需要在数据驱动输入的接收核上读取。若普通 Block 声明的输入要求跨核订阅，框架会在启动前拒绝执行。使用 `WseLaunchSpec::block_args` 分别传参时，普通 Block 只等待与自己输入范围相交的通知。同一份数据在一个 Block 内重复读取只登记一次。不同 Core 上的 Block 可以独立启动。同一 Core 上的 Block 按日历串行执行。共用参数列表或指定 `set_require_sync_start(true)` 时，所有 Block 仍等待整组输入就绪。普通输入和显式 Task 依赖继续约束整个 Task，后继的完成依赖仍需等待全部 Block 结束。

当 Task 绑定显式 Group 时，Host 将所需的生产者行排在该 Task 的首个 Block 之前。图中存在 Tensor 等待或核内复用顺序约束时，如果多个 Task 参与同一轮 Group 屏障，Host 还会将该轮各本地成员的外部前驱排在成员之前，避免先进入屏障的成员占住其他成员的前驱所需的 Core。等待某个成员整项完成的后继排在同轮全部本地成员之后，避免后继占据其他成员所需的 Core 队首。仅依赖数据到达的读者仍可在屏障前消费成员已发布的数据。这些约束仅影响日历排序，不会额外增加运行时的 Task 完成等待，也不会开启同步启动。

Host 把连续的输出编号压成区间。同一 Task 的所有 Block 按相同顺序读取相同输出时，共用一份等待表。`calendar.json` 的 `tensor_wait_bytes` 记录压缩后的表大小。`cores` 下每行对应一个消费 Block，`tensor_waits` 保留原始输入顺序和每个生产者的 Task、Block、输出参数下标、字节数及计数门限。每个 Core 只在第一次使用某个计数器的某一轮门限时检查 Ready，`ready_checks` 统计实际条件数，不含重试。图描述与核内上下文布局已更新，模拟器、执行器和 Kernel 需要一起重编，已有编排调用保持兼容。

`waits` 保留逻辑前驱，`sync_waits` 只列出实际检查的完成字。同核串行的后继依靠日历行序，远端后继和无执行行的控制节点保留完成等待。异步发送可以晚于发起行结束，仍需等待目的端到达。接收核上的后继直接等待本核门限，记录在 `arrival_waits`。其他核上的显式后继通过 `sync_waits` 等待接收核在数据到达且发送行退出后发布的公共完成字。

单核 Task 由最后执行的行报告完成。跨核 Task 没有完成等待者且无需 Group 或同步启动时，可以省去完成字。开启采集时，WSEsim 在 Host 逐 Block 统计，保留每个 Task 的准确完成事件。关闭采集后，所有核执行完本核日历、处理完控制节点并收齐发往本核的传输后会合，统一计入这类 Task 并核对总数。只有接收任务的核也要参加。

同一张展开的 HBG 内，可以显式复用 `DATA_DRIVEN` Tensor。提交完本轮全部读者后，调用 `x = rt_wse_next_round(x)`，再从返回的完整根创建下一轮的 View。旧句柄随即失效。各轮写入的字节区间必须相同，提交顺序可以不同。每段输出在换轮前至少需要一个读者。只有每轮的读者集合都相同的片段才能共享计数器。每轮合计写入 q 字节时，复用原核的落地槽和 Counter ID，前三轮的门限依次为 q、2q、3q，累计值不得超过 `UINT32_MAX`。

日历排定后，Host 逐个核对旧读者的完成能否先于下一轮每个写者的启动。检查会沿已有的 Task 完成依赖、同核行序和 Block 的 Ready 等待回溯。不同核的 tick 大小、同一 Task 的其他 Block 已发布数据，都不能证明读者结束。转发 DMA 在发送行退出后仍可能读源，必须能证明搬运完成。无法证明时，框架在下发前报告读写双方的 Task 和 Block 编号，不会补加控制依赖。

例如，Core 0 上的读者向 Core 2 发出通知时可能还在读 x，Core 2 不能仅凭这次通知就覆盖 x。如果 Core 2 将结果发回，Core 0 的后续 Block 接收结果后再向 Core 2 发出通知，同核行序就能证明原读者已经退出。只要其他读者也满足条件，Core 2 就能据此开始下一轮写入。参见[闭环与旁路读者用例](../../../../tests/st/wse/host_build_graph/write_notify/test_tensor_rounds.py)。

同一 Core 的落地槽在本次图执行期间互不重叠。Host 为 `DATA_DRIVEN` Tensor、受管跨核 DMA 的目的 Tensor、由其他核写入的 `AUTO` Tensor 保留整个根存储。不同 View 可以分别写入同一个根的不同区域。受管 DMA 按实际写入的行检查相交，固定目的地址也参与检查。受管 DMA 向同一个槽逐轮写入时，使用 `previous_round` 指定上一次传输，目的切片和行布局必须一致。

例如，同一核上的两个 512 B 落地槽分别从偏移 0 和 1024 开始。加上两个 4 B 计数器，图池至少需要 1544 B。即使两个生产者有完成依赖，640 B 池也会在启动前被拒绝。`wse_sram.json` 的 `intermediates` 用 `landing` 标出落地槽，其 `reused_from` 为空。

本核单 Block 计算输出若只供一笔受管跨核发送读取，Host 可以为同核的这类输出静态分配输出环。按提交顺序循环使用槽位，确保同时存活的输出不会重叠。容量允许时保留双槽以重叠计算与发送。绕回原槽前，发起核回收该槽对应的所有在途发送票据。显式依赖发送完成的后继仍然等待目的端到达。目的端使用独立的落地槽。环的槽号记录在 `wse_sram.json` 的 `output_ring_slot`。独立输出环放不下时沿用通用规划，核内 DMA 的票据契约保持不变。

多个 Task 绑定同一份 Group 声明时，普通 Task 布局已能放入图池的 Core 保留原布局。否则，输出环回绕可能让屏障成员等待一笔依赖同轮另一成员退出的发送。需要靠输出环满足容量限制时，即使图中没有 Tensor 等待，Host 也会把本核的发送与回绕顺序和 Group 轮次一起排程。

Host 先按 Task 完成关系规划工作区地址。若图中存在 Tensor 等待且某核超出池容量，Host 会按首次使用顺序重排等大的普通存储，保持原有依赖。如果仍超预算且没有多个 Task 共用同一 Group 声明，Host 可以将全部 Block 都在该核的计算 Task 按提交顺序排入日历。在该行序下，Host 先按声明顺序放置等大的普通存储，仍超出容量时再按首次使用顺序尝试。核内行序只约束编排，不增加设备等待或独立计数器。多笔受管发送共用同一个源时，必须为其保留空间或通过原有依赖保证每笔发送都已完成。若仍放不下或日历出现环，框架在启动前报错。

核间 SRAM 传输只允许源核发起 Push，目的核可以从本域 GM 预取片外 KV Cache。TLOAD、Gather 和标量解引用也只能读取本核的 SRAM。WSEsim 检测到非法读取后会拒绝同一 PE 本次调用后续的 DMA 提交、SA 初始化和发布、带通知的 TStore，并在 Kernel 返回时复查。四位 TStore 会读取目的字节，使用 `tstore_with_notify` 前应把四位数据打包成整字节 Tile。内核返回前须回收自行提交的 DMA 票据。无关的受管发送可以与本核后续计算重叠。

同一个 Tensor 可以由多个 Task 分片写入。下面的两个生产者分别向 Core 2 写入 512 字节，消费者使用普通的 `add_input` 读取完整的 1024 字节。这里假定两个输入分别位于 Core 6 和 Core 7，生产 Kernel 对各自的输出 View 调用一次 `dma_with_notify`，传输 512 字节，目的偏移均为 0。

```cpp
rt_wse_bind_sram(3);
const uint32_t full[]{1024}, half[]{512}, zero[]{0};
auto x = rt_wse_tensor(2, TensorCreateInfo(full, 1, DataType::UINT8), DepMode::DATA_DRIVEN);
auto left = x.view(half, zero);
auto right = x.view(half, half);

CoreTaskArgs a, b, reader;
a.add_input(args.tensor(0).ref());
a.add_output(left);
b.add_input(args.tensor(1).ref());
b.add_output(right);
reader.add_input(x);
reader.add_output(args.tensor(2).ref());
rt_submit_wse_task(0, a, {.placement = {{6}}});
rt_submit_wse_task(0, b, {.placement = {{7}}});
rt_submit_wse_task(1, reader, {.placement = {{2}}});
```

只有整读时，两个分片共用一个计数器，门限为 1024 字节。若再增加一个使用 `reader.add_input(right)` 的读者，则两个分片各用一个计数器，右半片的 512 字节到齐就能启动该读者。若由一个生产者声明整块输出并分两次 DMA 写入，右半片读者也要等这个输出的 1024 字节全部就绪。输出区间重叠或读取范围存在未写入的字节时，Host 拒绝提交，不会自动降级为 Task 完成依赖。

在 [WSEsim 测试](../../../../tests/st/wse/host_build_graph/write_notify/test_tensor_notify.py) 中，`calendar.json` 的 PE 行通过 `tensor_waits` 记录生产 Task、Block、输出参数下标、目标 Core、计数器和字节门限。

### K216 Query 分发

网络用例使用 MLA Prolog 的 [Query 搬运 K216](../../../../tests/st/wse/host_build_graph/dsv41/operators/mla_prolog/kernels/incore/t216_query_gather.cpp) 验证迁移。每个接收核按 head 顺序拼接 32 片各 1024 B 的数据。复用[已有的源分片和目标布局](../../../../tests/st/wse/host_build_graph/dsv41/operators/mla_prolog/program.py)，将端点映射到同一 Device，再按片声明通信 Task。已迁移片段只发送一次，保留其他读者需要的同步。核对接收端 32 KiB 的内容和次序，防止将源核编号误作 head 顺序。

[完整 K216 分发用例](../../../../tests/st/wse/host_build_graph/write_notify/query/test_query_delivery.py)以已完成投影的 BF16 Query 为输入。在默认映射下，64 个分片源向 8 个 token、每个 token 两组各 5 个接收核投递数据。一张 HBG 包含 2540 条跨核 WriteWithNotify、20 条同核复制和 80 个四 PE 消费 Task。检查每个接收核的 QK 输入排列与补齐行。该用例独立验证 K216 的数据交付，未运行上游投影、后续 QK 乘法与归约。

## 2. Host 如何从逻辑图生成执行计划

### 与算子内部集合通信的分工

[算子内部集合通信方案](https://github.com/hw-native-sys/simpler/pull/3908)由算子持有私有缓冲区、接收计数器和 DMA ticket，并在返回前保证已声明输出可见。受管通信 Task 的计数器和 ticket 由 WSE 调度器持有，调度器在目的数据可见时放行读者。同一个 PE 首次提交私有 DMA 或进入 Collective 的 `has_tickets` 检查时，需要先回收该 PE 已发出的受管 ticket。Collective 要求空闲 PE，后续可以占满两个槽。即使有一个空槽也要完成交接。纯计算可与受管 DMA 重叠。切回受管通信前，算子必须释放私有 ticket，否则运行时拒绝发起新传输。

[混合执行用例](../../../../tests/st/wse/host_build_graph/write_notify/progress/kernels/mixed.cpp)在同一张图内用 `rt_wse_tensor` 为 AllToAllV 声明 72 B 临时区，含 64 B 数据及各 4 B 的私有到达值和期望值。Host 将它和受管通信的 4 B 计数器放在同一个图池中。算子在组同步前初始化私有计数器，调度器初始化受管计数器。两条路径都通过同一个 `DmaPort` 收发，各自只消费自己提交的 ticket。

部署批次持有的输入、输出和权重可以跨运行复用。直接 L2 提交使用独立的单次运行图池，保持到计算和 DMA 都结束。旧的 L3 部署批次若已取得整核剩余空间，不能再从这部分空间为并发提交重复分配。当前没有从批次工作区切分并发图池的接口。受管通信目前限于单 Device。

### 登记区域与版本

[提交入口](../../../../src/wse/runtime/host_build_graph/host/submission.cpp) 在未启用托管池时保留已有的 [TensorMap](../../../../src/common/host_build_graph/host/tensormap.h) 行为。受管图由 [AutoSram](../../../../src/wse/runtime/host_build_graph/host/auto_sram.cpp) 为每个未绑定的中间 Tensor 创建图内唯一的逻辑键，按存储根、版本和实际访问区间生成前驱，再交给[图编排](../../../../src/wse/runtime/host_build_graph/host/graph_orchestrator.cpp)。禁止把未绑定地址统一填成零作为查询键，也不能因两个不同生命周期的 Tensor 最终复用同一地址而合并它们的逻辑身份。

1. **读源。** 按 [TensorMap 的读写规则](../../../../src/common/host_build_graph/host/dep_compute.h) 查找每个源区间在本图内的有效写者，形成生产者到通信节点的边。由外部输入提供的区间以图入口绑定的版本为初值。若前序结果尚未写回共享 SRAM，必须先完成可见性操作。
2. **写目的。** 将通信节点登记为目的切片的新写者。后续 `input(X)` 按本批有效区域匹配所有写者。切片保留 X 的存储标识和相对偏移，避免把各片段当成无关存储。允许不同节点填充不相交的片段，检查缺口、未排序的覆盖写、版本歧义、步幅与地址越界。跨行空隙不参与覆盖。
3. **保留旧值。** 另行追踪源被 DMA 读完、目的槽最后一次读取与转发、显式控制和副作用完成条件。只查最后写者无法保护在途读者。已有的缓冲复用约束和信用条件纳入初始图。

### 通信排程和运行镜像

[Host](../../../../src/wse/runtime/host_build_graph/host/runtime_maker.cpp) 在源核为通信 Task 排一条独立的 [Calendar](../../../../src/wse/runtime/host_build_graph/host/calendar_plan.h) 执行行。源数据就绪、显式前驱完成且目的槽可写时，指定的 PE 才发起搬运。`WseCommSpec.method` 默认为 `AUTO`，按已经声明的源和目的选择实现。

| 视图关系 | 实现 | 放行后继的条件 |
| -------- | ---- | -------------- |
| 同一地址、布局和版本 | `ALIAS` | 源及显式前驱就绪，保留通信行 |
| 同核不相交的存储 | `LOCAL_COPY` | 本地复制完成 |
| 不同 Core | `WRITE_WITH_NOTIFY` | 发送行退役且目的核累计值达到本轮门限 |

[运行镜像](../../../../src/wse/runtime/host_build_graph/runtime/launch.h) 中每个节点占 64 B。`WseNodePlan.comm_index` 为零时表示普通计算或控制节点，非零时按从 1 开始的连续下标引用 `WseCommPlan`。加载时校验表边界、索引、类型、核归属、视图跨度和计数器。每个目的核按计数器 ID 分配一份 `NotifySlot`，同一 ID 的有序通信轮次复用这份订阅。启动前校验整个清零范围属于该核的有效 SRAM 分配，包括未被引用的 ID。

### 每核 3D SRAM 的申请顺序与管理职责

[默认模拟器配置](../../../../src/wse/platform/config/default_simulation.json)为每个 Core 提供 100 MiB SRAM，其中 Runtime 占用 256 KiB，应用窗口为 99.75 MiB。Worker 直接使用原生接口返回的[应用窗口](../../../../src/wse/docs/sram.md#allocate-local-sram)。自定义 Runtime 保留量也由该窗口体现。

1. **分配外部存储。** 权重、输入输出、跨图 Tensor 和算子私有 DMA 缓冲区先通过 Worker 分配，外部持有者负责在最后一次引用结束后释放它们。
2. **按序申请 workspace。** 通过 `memory.alloc_local([core], shape=(nbytes,), dtype=DataType.UINT8)` 逐次申请。分配器按原有 128 B 对齐和补齐规则选择第一个能容纳请求的空闲区间。未申请时占用 0 B。例如接收核先分配 3072 B 输出，再分配 1024 B workspace，最后提交需要 4096 B 图池的编排。若应用窗口起点满足对齐，三者的起始偏移依次为 0、3072、4096 B。
3. **申请图池。** [WSE 绑定逻辑](../../../../python/simpler/wse/_arena.py)通过同一分配器按需申请各核图池，起点按 128 B 对齐，请求容量为 4 B 的正整数倍，包含通知计数器。图池只使用请求的字节数。例如请求 3080 B 时，分配器占用 3200 B，补齐的 120 B 不交给图规划器。若某核容量不足，回滚本次提交已分配的所有图池。其他运行及应用的分配保持有效。
4. **绑定和回收。** Host 在各核图池内为图中间 Tensor 和计数器规划位置。Worker 统一保护在途引用，确认运行结束后自动收回图池。诊断报告中的 `fixed_ranges` 记录提交时已有的普通分配，包括 workspace。图池身份单独记录，相同地址在不同运行中复用时可区分。

### 每核 3D SRAM 的自动分配与生命周期

Host 将存储根按 Core 分组，用[公共 Heap Planner](../../../../src/common/host_build_graph/host/heap_planner.h) 根据已有依赖判断能否复用。多个视图共享一个根。直到最后一次计算读取或 DMA 转发结束，整块存储都受保护。图外持有的缓冲始终排除在复用池之外。

例如 M0 提交后，Core 0 可以计算独立任务 U。如果 M0 仍可能读取 Y，规划器给 U 分配独立槽。只有已有依赖能证明 Y 的所有读者都已结束时，才允许 U 复用 Y。容量不足时在启动前报告核号、可用容量、峰值和活跃 Tensor，并回滚本次申请。

每核只有一个存储根时可以直接放置。多个根共有不超过 64 个使用任务时，Host 用一个 64 位掩码记录每条依赖路径上最近的本核使用者，把跨其他核的路径保留为这些使用者之间的依赖。公共规划器只需对缩小后的子图计算传递闭包。超过 64 个使用任务时仍使用完整依赖图。报告中的任务编号始终来自原图。

绑定结果同时回写计算参数、通信端点和消费者视图。每轮重绑重新校验地址、形状、布局和核归属。每次提交都通过[通用本地分配器](../../../../python/simpler/device_memory.py)取得独立的图池。

## 3. 计算与传输如何并行

[PE 执行器](../../../../src/wse/runtime/host_build_graph/pe/pe_executor.cpp) 按队列执行。计算行沿用原有的线程映射与组同步，所有参与者完成后才发布计算结果。通信行则区分三个时刻。

1. **提交完成。** 源 PE 通过 [ManagedDma](../../../../src/wse/runtime/host_build_graph/pe/communication.h) 发出各段并登记 ticket，随后可以执行无关计算。槽满时等待空槽。
2. **目的可读。** 发送行退役时登记本轮门限。行退役和 DMA 到达回调都会检查目的核的 `NotifySlot`。两者无论谁先发生，都要等发送行退役且累计字节数达到门限，才发布本轮就绪状态，每轮只发布一次。多个后继可以等待同一门限。例如 D 等 M0，M1 又等 D，D 只需等 M0，C 仍须等齐两笔写。
3. **资源归还。** 每个 ticket 经 `wait_source` 消费一次。最后一个读者和转发任务完成后才允许复用相应存储。失败时停止新增提交，唤醒等待方，并在引擎排空后归还图池。

### 当前算子怎样使用本核 SRAM

以 DSv4.1 [Sparse Attention](../../../../tests/st/wse/host_build_graph/dsv41/operators/sparse_attn/kernels/incore/t134_sparse_attention.cpp) 为例，算子已在本核 SRAM 中分片填充 `kv_block`，通过内部 `block.sync()` 交给 QK 和 PV 共用。迁移时，算子可在本核 workspace 中安排这类内部临时数据。供其他 Task 读取的输出由 Simpler 单独绑定。多个计算参与者共同生成一个输出时，后继通信行按声明的区域发送一次。L1 中已有可读的同版本视图可直接绑定，重用其物理空间必须等最后一个计算或 DMA 读者结束。

### 两核 AllGather → GEMM 的并发目标

两核分别生产 X2、X6。PyPTO 提交两条相反方向的独立通信 Task，并把沿 M 维互不依赖的本地行和远端行表达为两个 GEMM。下图中每个提交框都是一条独立通信行。发送队列提交 DMA 后执行本地 GEMM，接收方在远端 GEMM 前等待所需数据。

```text
Core 2  [生产 X2][提交 2→6][GEMM X2·W2][等 X6@2][GEMM X6·W2]
DMA 2→6                   [传输 X2 ……]
DMA 6→2                   [传输 X6 ………………]
Core 6  [生产 X6][提交 6→2][GEMM X6·W6][等 X2@6][GEMM X2·W6]
```

若 2→6 先完成，Core 6 算完本地行即可消费 X2，不必等待自己发出的 X6。若前端只提供一次整块 GEMM，框架必须等齐其全部输入。任务划分和归约精度仍由前端决定。链内按静态顺序执行，Host 应把独立计算排在可能阻塞的等待之前。将来增加多链选择时，可复用同一组输入条件。

## 4. WriteWithNotify 的硬件语义与资源管理

以下编码和订阅流程对应硬件草案。当前受管路径采用按有效字节累计的语义，其他硬件计数模式留给后端映射。

### 从逻辑搬运到物理描述符

硬件稿 §1.2.2（第 3～4 页）定义了 128 bit 的 DMA 描述符，仅支持本核 SRAM 到目的核 SRAM 的一维连续搬运。下表按位编码。Host 指针需经后端地址转换并校验范围，禁止截断后直接打包。

| 位段 | 字段 | 绑定规则 |
| ---- | ---- | -------- |
| `[3:0]` | Opcode | 4 bit，稿中 `WRITE_WITH_NOTIFY` 示例为 `0x1` |
| `[15:4]` | CounterID | 12 bit，0～4095 是编码范围，实际可用编号由目的核配置决定 |
| `[63:16]` | DstAddr | 48 bit，目的 SRAM 全局物理字节地址，整段必须属于同一目的核 |
| `[95:64]` | SrcAddr | 32 bit，相对本核 SRAM 基址的字节偏移 |
| `[127:96]` | Length | 32 bit，整段的有效字节数 |

**通信 Task、DMA 描述符和网络写的粒度相互独立。** 首版按通信 Task 声明的各行生成连续段描述符。DMA 可根据对齐和端口能力把每个描述符再拆成多笔写，子请求沿用同一个 CounterID。每笔有效字节数之和必须等于该描述符的 Length。

### 统一按成功且可见的有效字节计数

硬件稿 §1.2.3～§1.3.1（第 4～6 页）明确将早期编程稿的 NotifyID 映射为目的核 `counter_id`。**门限与增量均以有效字节为单位**，不按 512 B 块数、描述符数量或网络包数计算。门限为该计数器本轮开始前的累计目标加本轮所需的有效字节总数。

| 输入示例 | 发送方式 | 从零开始的门限 |
| -------- | -------- | -------------- |
| 连续 192 B | 一条描述符，示例拆成 64 B 和 128 B，均指向计数器 7 | 192。即使 128 B 先到，累计值也须达到 192 才能读整段 |
| 连续 4 KiB | 在地址和长度合法时发一条描述符，拆包由 DMA 完成 | 4096 |
| 4 行，每行 128 B，目的行距 160 B | 硬件发 4 条连续段描述符，整块消费可共用计数器 | 512，行间空隙和尾部填充都不计入 |

目的端 SRAM 控制器保留每笔写的事务标识、计数器编号和有效长度。收到成功响应且数据对目的核可见后，才向本地 SHA 提交 `cnt_arrive(counter_id, size)`。若一笔请求又拆成多次 SRAM 写，须等全部成功。SHA 反压时保留待提交项，失败写不计数，成功重试只计一次。自动计数的数据禁止再显式 `Arrive`。后者仅用于本核确认已可见且尚未计数的贡献。

例如两个专家各输出 4 KiB。若共用一个计数器，A 到 1536 B、B 到 2560 B 就可能错误放行只需要 A 的读者。首版为 A 和 B 分别等待 4096 B。每个目标区间的覆盖由框架保证，计数器只判断总量。

### 每核 Counter 资源

芯片公共区的 Counter 支持多对多发布和订阅。本节使用核旁的 Counter，每个 Counter 只允许所属 Core 订阅，其他 Core 可以向它写入。一次 Device Run 内，计数值跨 Task 保留。接收核为每个目的地分别注册，广播到多个核时各核使用自己的 Counter。

每个目标 Core 独立从 0 开始分配 Counter ID。Host 按输出 View 所在的 Core 绑定 `(core, counter_id)`，整张图的通知表下标只用来关联读者和生产者。数据驱动输出和受管跨核通信共用同一核的配额。例如，Core 2 和 Core 3 的首个输出都可使用本核 ID 0。之后发给 Core 2 的新通信使用该核 ID 1。显式 `previous_round` 校验目标核、目标区域和代次后继续使用原 ID。

`hardware.notify_counters_per_core` 支持统一整数或长度为 `core_count` 的逐核数组。每核可配 0 到 4096 个，省略时使用 12 位编码的上限 4096。容量为 0 时该核不能申请受管通知。某核配额用完会拒绝提交，其他核的空闲编号不能借用。编号在本次提交内有效，随图池一起回收。图优先分配所需编号，接收核调用 `sa.init(key)` 时从本核剩余编号中分配。算子在应用 SRAM 手工放置的原始 DMA 计数字不占用这些编号。

需要手工管理 SA 注册键时，参见 [DMA 与 SA 共用计数器](../../../../src/wse/docs/collectives.md#combining-dma-and-sa-on-one-counter)。受管 Tensor 的计数器由框架绑定，生产者使用输出参数即可，无需手工注册或额外发布。

在 `calendar.json` 的 `tensor_waits` 和 `arrival_waits` 中，通过 `core` 和 `counter_id` 确认归属，`counter` 是本次运行解析出的模拟地址。`wse_sram.json` 的 `hbg_pools` 按核记录容量 `counter_capacity`、实际申请数 `counter_count` 和按本核 ID 索引的终值 `counter_values`。

### wsesim 的映射边界

[现有 DmaTransfer](../../../../src/wse/platform/include/wse/dma_types.h) 具有行数、行距和 `notify_address`，适合作为功能模拟接口。[模拟后端](../../../../src/wse/runtime/host_build_graph/runtime/sim_counter_bindings.h)在装载图时将 `(dst_core, counter_id)` 映射到目的核图池末尾预留的 `uint32_t` 数组。`counter_id=0` 对应数组中的第一个字，模拟器用 `notify_address=0` 表示关闭计数。每个模拟计数器用 4 B，硬件按 SHA 条目核算。第 2 节的 X 在目的核占用 3072 B，两条通信分别占用一个模拟计数器，共 8 B。顺序等待时只需一条活动订阅和一个 SPR。

- [DmaEngine](../../../../src/wse/platform/sim/host/dma_engine.cpp) 每次复制后用 release 原子加有效字节。4096 B 复制步长仅用于模拟推进。使用一条带 stride 的模拟请求可验证功能，评估硬件提交压力时要按实际连续段数建模。
- [dma_subscribe](../../../../src/wse/platform/include/wse/dma.h) 当前只保存地址和绝对门限，[wait_counter](../../../../src/wse/platform/include/wse/dma_counter.h) 可重复检查字节数。受管路径使用相同的绝对累计门限。DMA 与 TStore 的完成通知根据目的核和通知地址定位本核 NotifyID，接收端用 acquire 读取对应计数器。私有 DMA 计数器不触发受管订阅。每个 ID 的各轮共用一份 16 B 的订阅状态。每轮只发布一次，累计就绪值达到或超过门限即可放行，晚到的读者仍可等待前一轮的门限。
- 用宽整数检查所有地址乘加、累计门限和资源占用。模拟器阈值不能超过 `UINT32_MAX`。硬件计数位宽独立于 Length 位宽，由后端能力决定。禁止通过回绕满足新一轮等待。

模拟器按连续行向 DMA 引擎提交 `DmaTransfer`，每段携带目的计数器地址。硬件编码表仅作协议说明。模拟器不把 Host 虚拟地址作为硬件物理地址下发，也不模拟 NoC 内部重试与 SHA 反压的周期时延。

### 按需订阅与一次性消费

硬件稿 §1.2.4～§1.3（第 4～7 页）给出两阶段接收。SSA 保存消费者上下文和 `spr_id`，SHA 保存 `ArriveCnt`、`ExpectCnt` 与订阅有效位。订阅和到达按同一计数器串行更新，每次更新都检查 `ArriveCnt >= ExpectCnt`。先写后订阅也能通知。一次订阅只通知一次，SSA 置位本地 SPR 后释放该次登记。

按 `(run, dst_core, counter_id, batch_id)` 维护目标值和订阅状态，`batch_id` 区分通信实例和轮次。每批首次登记时用宽整数检查 `previous_target + delta_bytes`，只推进一次目标值。目标由软件记录，硬件描述符没有代次字段。

- `Subscribe` 对应 `SyncOp.cnt_wait`，登记成功即可继续。按硬件稿伪代码为同一计数器保守地安排至多一条有效订阅。资源不足时调整订阅位置或分批等待，防止占用待释放的 SPR 形成等待环。
- 为每个到达事件指定一个等待者。`Wait(spr_id)` 成功返回清除就绪位并保证后续读可见。通过本核已有的有序执行或 release/acquire 交接，把本批已就绪状态传给其他读者。最后一个读者退出后才能回收该记录，禁止重复消费同一 SPR 事件。
- 读取完整 X 的任务等待 M0 和 M1 两个条件。若另一任务只读取 M0 写入的片段，它可以在 M0 到达后独立执行，后续读取完整 X 的任务复用 M0 的就绪状态。

[接收端进度](../../../../src/wse/runtime/host_build_graph/pe/pe_executor.cpp)由源端完成本行提交和 DMA 完成回调共同触发。两条路径在同一把调度锁下检查目的核的等待记录，提交和字节门限都满足时消费一次并发布就绪。目的核四个 PE 都在 kernel 内时仍能推进。接收回调在目的核独立记录，`pe` 为空。二级及以上泳道把每段 DMA 的最后一次有效数据写入连到同一逻辑传输的就绪点，再从该点连到实际等待的 PE。五 Task 用例让接收核的 PE 0 和 1 空闲，只有 PE 2 和 3 消费。模拟器保守地保护源到目的端可见。

### 分开跟踪源可复用、目的可读与最后使用

| 事件 | 可以做什么 | 不能推断什么 |
| ---- | ---------- | ------------ |
| DMA 描述符被接收，返回本地 ticket | 记录在途读者。完成本行提交汇合后可执行独立工作 | 源已读完、目的已可读 |
| `DmaWaitSource(ticket)` 返回 | 该请求不再读取源，所有 DMA 和本地读者结束后可覆盖源 | 目的端已写入且数据可见 |
| LSU 直发 `WriteWithNotify` 返回 | 该笔源数据已被本地接收，按源读者规则管理复用 | 对端已写入 |
| 目的端 `Wait(spr_id)` 返回 | 本轮所需的对应 SRAM 写可见，满足其他依赖后可读 | 所有读者已用完 |
| 最后一个消费和转发读者结束 | 满足下一轮写入约束后可复用落地槽 | 计数器和通知通道已经清空 |

Host 按物理区间检查别名，覆盖源之前对仍在读取该区间的所有 ticket 执行 `DmaWaitSource` 或验证等价的完成条件。跨 PE 复用须显式传递读完的先后关系。日历 tick 不同无法证明异步搬运已结束。转发中的落地槽也属于 DMA 源，必须受相同保护。

[现有模拟器](../../../../src/wse/platform/sim/host/dma_engine.cpp) 在最后一次字节累加后发布发送侧 `DmaEvent`。用它等待源释放是保守实现，可能延长源占用。评估双缓冲或跨任务复用时，应独立模拟“DMA 已取完且不再读源”。允许源释放早于远端可读。若模拟器仍要从源地址执行后续复制，就不能提前报告源释放。

当前 wsesim 每 Core 的四个 PE 共用一台引擎，每个 PE 有两个描述符槽。[DmaPort](../../../../src/wse/platform/include/wse/dma_types.h) 的 `test` 只查询状态，`wait_source` 同时消费 ticket 和归还对应槽。调度器轮询自己持有的 ticket，可以乱序回收。取消后停止提交，等待中的 PE 可以退出。引擎在解绑前排空所有已接受的请求，然后才能复用 SRAM。

### 多轮与错误处理

1. **初始化。** 目的核在放行任何生产者前执行 `CounterInit(id, initial)`，设置累计值，清除门限和有效订阅，确认所用 SPR 空闲且为零。模拟器保护管理区内的计数器存储，避免与载荷、其他调用或保留区重叠。[SramBinding](../../../../python/simpler/wse/sram_init.py) 准备时初始化一次，不能承担后续轮次的重置。
2. **连续轮次。** 按本批增量执行 `target += delta_bytes`，每轮 192 B 时前两次门限为 192、384。`Wait` 消费事件后可复用 SPR，SHA 保留累计值。保证后轮写不能先计入前轮，旧读者结束后才能覆盖同一落地槽。无法证明时，隔离计数器和缓冲。只更换软件轮次编号不够。
3. **重置与退出。** 在溢出前安排安全重置。先确认旧写、计数更新和通知全部处理完，无待消费的订阅或就绪事件，再初始化计数器和软件门限。模拟器可在每次独立运行开始前重置隔离的计数池。运行结束须排空后端在途操作，不能只检查 `TASK_DONE`。
4. **失败。** 不可恢复写错误必须能终止本轮等待。停止新增提交，取消相关等待，由 [DeviceRunner](../../../../src/wse/platform/sim/host/device_runner.cpp) 确认旧操作无法再写入后归还资源。禁止伪造计数达标。硬件错误上报及唤醒接口仍待定。

**跨轮活性。** 闭环图使用单槽时，必须证明每个读者和转发任务都在通往关环任务的路径上，下一轮写受关环结果约束。对开环输入，用显式反向信用约束下一次写入，或为有界在途批次分配互不混用的槽和计数器并限制并发数。未能证明安全时拒绝复用。

## 5. 验收与后续工作

### 后端参数与待确认项

硬件稿 §1.3.3（第 7 页）列出了待定规格。绑定时从设备能力或明确标注的仿真假设取得以下参数。示例中的编号和现有模拟器常量不能用来推断硬件上限。

- SHA 的累计值、门限位宽，每核可用计数器、SSA 登记和 SPR 数量，同一计数器允许的并发订阅数，以及消费者上下文与 PE 的映射。
- DMA 地址对齐、单笔写入上限、提交和反压能力、不可恢复错误的通知及唤醒路径。

### 现有功能基线

先运行[单 Device C1 Retrieval 用例](../../../../tests/st/wse/host_build_graph/dsv41/cases/operators/retrieval/test_retrieval.py)（默认 CI `--manual exclude` 覆盖 `history_513-remapped`；`--manual include` 覆盖含 `history_128k` 在内的完整矩阵），再核对底层 DMA、SRAM 绑定和手写通信场景。Retrieval 当前用一个计算 Task 的 120 个 Block 验证放置和数值。独立通信行和 WriteWithNotify 由下表的多 Task 用例另行验收。

```sh
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/operators/retrieval/test_retrieval.py --platform wsesim --runtime host_build_graph --device 0 --require-pto-isa --manual exclude
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/operators/retrieval/test_retrieval.py --platform wsesim --runtime host_build_graph --device 0 --require-pto-isa --manual include
python -m pytest tests/ut/py/wse --ut-arches wse
python -m pytest tests/st/wse/host_build_graph/write_notify --platform wsesim --runtime host_build_graph --device 0 --require-pto-isa --enable-chip-swimlane 2
python -m pytest tests/st/wse/host_build_graph/dma/test_dma_exchange.py --platform wsesim --device 0 --require-pto-isa
```

### Auto Scope 阶段一验收矩阵

| 场景 | 必须观察到的行为 |
| ---- | ---------------- |
| 单 Device Retrieval 回归 | C1 的 513、128K 历史长度与 C2 跨页用例均通过。每次使用 120 个不同的 Core，剩余 24 个 Core 的 PE 队列为空。重映射后核对分片归属、缓存绑定、分数和有序索引 |
| 同一张 HBG 内跨 Reticle | 第 1 节的五个 Task 一次提交，所有端点的 `device_id` 相同。核对 Core 0、36 到 Core 72 的两笔写，再将 C 和 X 迁到 Core 108 重跑。两次都在实际目的核等待，数据一致，图内无 Host 等待或 GM 中转 |
| 无地址构图与切片绑定 | 编排层不申请 Y、Z、X。Core 0、36、72 各生成一个中间存储对象，有效长度分别为 2048、1024、3072 B。两段目的地址分别等于 C 的 X 首地址和首地址加 2048 B，无额外中转槽 |
| 跨图交接 | 将 C 移入第二张 HBG，改由外部持有 X。第一张图的 M0、M1 写入外部 X，第二张图的 C 读取同一存储。延迟一笔目的写，C 不得早读。延迟 C，验证两张图的临时分配都不占用 X，外部持有者在 C 及相关 DMA 结束后可回收 X |
| 每核分配 | 在接收核申请 1024 B workspace 并写入首尾保护值，运行后确认未被覆盖。其余核的 workspace 占用为 0 B。交错申请和释放固定区间、图池和多个 workspace，检查对齐和空洞复用 |
| 区间边界 | 固定权重与在用空间重叠、重复提交或连续空闲空间不足时拒绝申请，并保留原有分配。Runtime 保留区始终排除在应用窗口之外 |
| 同核空间复用 | 在 Core 0 仅留一个对齐的 2048 B 空槽。Y 和同大小的后继临时量有明确先后时复用该槽。延迟 M0 取数时，后继不能提前覆盖 Y。若要求两者同时存活则报告容量不足 |
| 复用不牺牲并发 | 给 Core 0 留出两个槽，暂停 M0 取数。独立计算 U 应能在另一槽完成，规划前后任务前驱和等待集合不变。再用已有依赖保证读完，验证可复用原槽 |
| 公共规划器回归 | 扩展公共模块时重跑 [HBG Heap Planner 单测](../../../../tests/ut/cpp/common/host_build_graph/test_hbg_heap_planner.cpp)，保留 A5 的单域分配与回退语义。WSE 在不同核使用相同偏移时，物理地址应分别落在各自的 SRAM 窗口内 |
| 目的槽与并发运行 | 延迟 C 或从 X 转发的 DMA，下一轮发送不得覆盖旧 X。并发调用不得占用相同的活跃区间，结束或取消并排空后图内槽位可再次安全使用 |
| 容量与重绑 | 单核容量不足、固定范围冲突或步幅越界时在下发前失败并回滚。改变图内分配的基址后，源、目的和计算实参一致更新，其他核的空闲容量不能掩盖本核超限 |
| 独立通信行 | 第 1 节示例在 Calendar 中有 A、B、M0、M1、C 五条执行行。每段只提交一次。交换到达顺序，C 在 2048 B 和 1024 B 分别到齐后只执行一次。连续第二轮分别等 4096 B 和 2048 B |
| 额外前驱与转发 | 加入 D 后 M0 等 D 释放，M1 无此依赖。转发通信行在数据可读后才发送，转发期间保护原落地槽 |
| 混合搬运 | 同址直接绑定不发 DMA。M1 本地复制时仅 M0 贡献 2048 B。分别推迟本地复制和远端写，C 都不得早读。自管 DMA 不重复生成或重复计数 |
| 合法性与死锁 | 缺失片段、重复写、重复归属、越界、跨轮别名、门限溢出和无法解除的等待环均在下发前报错，指出任务及区间 |
| 参与集合与计算汇合 | 使用现有算子的真实放置，延迟最后一个计算参与者。首次受管发送和本行参与者的下一项均不得提前。无输出时同样检查，非参与者无需报到 |
| 提交与完成分离 | 让 D 依赖 M0 完成，M1 再依赖 D，C 消费整块 X。暂停 M0 的目的写，源核仍可执行无关计算，D 必须等待。恢复写入后 D 只等 M0 就能启动，C 仍须等 M1 |
| 同一执行队列内的重叠 | 参考 [copy_gate.cpp](../../../../tests/st/wse/host_build_graph/dma/copy_gate.cpp) 暂停 6→2 的 DMA。提交后 Core 6 可执行本地 GEMM，收到 2→6 后可执行远端 GEMM。Core 2 的远端 GEMM 仍等待 |
| 槽位与源释放 | 提交槽满时只等待必要的空槽。乱序完成后逐一回收。同一 PE 进入集合通信前完成受管 ticket 交接。扇出时所有源读者结束才能覆盖 |
| 通知与多读者 | 192 B 拆为 64+128，两种顺序、晚订阅、重试均只通知一次。共享副本只消费一次 SPR。独立消费 A 时，B 先到不能满足 A |
| 描述符与步幅 | 逐段核对源、目的地址和行距。4 行各 128 B、目的行距 160 B 拆 4 段，只计 512 B。保护区不变，地址溢出与计数器重叠不能通过 |
| 跨轮与取消 | 延迟最后一个读者或信用，下一轮不得覆盖槽。部分提交失败、参与者失败和运行退出均能解除等待并安全排空，后续运行不受污染 |

用受控事件的先后关系判定并发正确性。在 `calendar.json` 中导出每个 Task 的类型、前驱、执行行、控制等待、数据等待和视图绑定。在 [wse_sram.json](../../../../src/wse/docs/sram.md#runtime-reservation) 中导出每核图池范围、计数器终值、包含 workspace 的固定占用、中间 Tensor 的存储 ID、版本、槽偏移、保留字节、首次写、最后使用、复用对象与峰值。以 `(run, transfer_id, generation, segment)` 关联 `wse_events.jsonl` 与 [DMA 泳道](../../../../src/wse/docs/sram.md#trace-application-and-runtime-memory-in-wsesim)，核对计算汇合、提交、源释放、目的可见、SPR 消费和槽回收。

[阶段一用例目录](../../../../tests/st/wse/host_build_graph/write_notify/)按验证对象组织。`test_write_notify.py` 检查五 Task 的绑定表和分段请求。`handoff` 检查外部 X 的存续期。`validation` 检查容量、步幅、跨 Block 访问和非法图。`overlap` 暂停真实 DMA 取数，检查独立 GEMM 与转发的推进顺序。`rounds` 交换到达次序并连续使用两轮。`progress` 检查私有 DMA 和受管 DMA 混排。`partial` 与 `recovery` 覆盖取消、参与者失败和恢复。`query` 检查 DSv4.1 Query 分片、扇出与消费端布局。

### 后续优化

下一步在 DSv4.1 MLA Prolog 中选取包含投影和 Query 交付的真实算子，固定同一组输入、权重和核映射，对照手工布局与受管布局。逐项核对输出、含计数器在内的每核峰值 SRAM、复用槽位和 DMA 有效字节总量。现有 K216 用例从已投影的 Query 开始，Retrieval 用例继续覆盖原有放置路径。

首版以独立通信行的功能正确性和可观察的计算通信重叠为验收目标。待基线跑通并测得调度成本后，再评估把 DMA 提交放到生产行末尾以减少一次行调度，以及跨 Task 共享计数器、提前订阅和连续段合并。这些优化均不属于首版验收条件。
