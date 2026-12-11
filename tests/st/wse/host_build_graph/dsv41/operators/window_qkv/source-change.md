# window_qkv 迁移说明

## 来源与目标

- 来源仓库：`wse-kernel-lib`，`models/dsv41/operators/window_qkv/kernel.cpp`，配套 reference 为 `examples/dsv41/operators/window_qkv/` 与 `examples/dsv41/golden/`。
- 来源 native 适配：`simpler-cym` 的 DSv4.1 host-build-graph 迁移，作为本次目标结构参考。
- 目标仓库/分支：`simpler-ll/wse-1210`。
- 目标目录：`tests/st/wse/host_build_graph/dsv41/operators/window_qkv/`。

## 文件映射

| 原始职责 | 目标文件 |
| --- | --- |
| Q 投影入口 | `kernels/incore/project_window_q.cpp` |
| KV 投影入口 | `kernels/incore/project_window_kv.cpp` |
| KV 归约入口 | `kernels/incore/sum_window_kv.cpp` |
| KV 跨核收集入口 | `kernels/incore/gather_window_kv.cpp` |
| 共享计算、MX matmul、RoPE | `kernels/incore/{common,component,quantize,layout}.h` |
| Core/Device placement 与 task phases | `kernels/orchestration/{orchestration.cpp,deploy.py}` |
| Native 编译与 callable 注册描述 | `kernels/orchestration/deploy.py` |
| SRAM 打包、任务提交与结果下载 | `program.py` |
| 用例执行、结果比较与 pytest fixture | `../../cases/window_qkv/{application,golden,fixtures,conftest}.py` |
| 原始独立用例入口 | `../../cases/window_qkv/test_window_qkv.py` |
| CPU reference 与输入生成 | `../../cases/window_qkv/golden.py` 与同目录下的 `reference/` |

## 保留的契约

- Q 使用 64 个 logical output owners，每个 owner 计算一个 `[8, 512]` head；KV 使用 40 个 K-shard owners，每个 owner 输出 `[8, 512]` partial sum。
- Q task 使用 entry 17；KV 的三个阶段使用 entry 18、19、20，phase 顺序仍为 project → sum → gather。
- KV 仍以 40 份 `[8, 512]` FP32 结果发布，Q、KV code、KV scale 按逻辑 owner 顺序收集。
- MX K-panel 顺序、FP32 panel accumulator、显式 `TADD`、Q 的 BF16 写回及末 64 维 RoPE 边界均保持不变。
- 当前 Simpler 用例逐元素精确比较量化 code/scale，并对 Q 与 KV sum 检查误差及 NRMS。其比较规则沿用 `simpler-cym` 的适配版本。

## Native 适配差异

- 原 deploykit 的 `Scope`/`Context` 绑定被替换为 `ChipCallable`、`CoreCallable`、`TaskArgs` 和 `WseLaunchSpec`；数学计算仍位于 `kernels/incore/`，Host 不执行替代计算。
- Native 测试使用四个连续且对齐的 reticle，每个 reticle 的 Q 阶段使用 16 个 Core，KV 阶段使用 10 个 Core。逻辑 rank 按 `4 * local_core + logical_device` 计算，`group_mapping.h` 将 Group 成员映射到物理 device。
- KV 的跨阶段数据仍通过每个 Device 的 shared GM tensor 发布和读取；phase 边界、lane 同步、block 同步和 DMA wait/release 保留在原对应阶段。
- native 编译显式使用 `-ffp-contract=off`，以保留 RoPE 与 FP32 accumulation 的舍入边界。该选项是目标 CPU simulator 对源算术合同的适配，不改变数学公式。
- source kernel 使用的 ABI/context 已拆成普通 Tensor descriptor 加目标 runtime 的 `kernel_entry` 适配；现有设备端 `Context` 用于携带 Tensor 绑定及运行时参数。

## PTO/库调用审计

- 保留 `TLOAD`、`TSTORE`、`TMATMUL_MX`、`TADD` 的原有 panel 顺序和 storage layout。
- 设备端现有实现包含 `memcpy`、标准数学函数及参数校验异常。
- 共享 collective/Group 由目标仓库现有 host-build-graph orchestration API 与 `wse::Group` 提供；本算子只在 `group_mapping.h` 中声明 DSv4.1 的物理重映射。

## 验证状态

- 在 `wsesim` 的 0–3 号设备上，`synthetic`、`second`、`zero`、`fixed_batch` 均通过当前分支的 NumPy golden 检查。Q 与 KV sum 的最大绝对误差为 0，FP8 code 和 scale 逐元素一致，40 份 KV sum 副本逐位一致。
- LINX Group/DMA 基线通过，64 份算子调度记录均完整且 Core/PE 落位符合预期。
- 验证范围为 Simpler 仿真用例。源仓单独的 `final_checks` 和实际设备运行未执行。
