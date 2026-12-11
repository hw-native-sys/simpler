# DSv4.1 window_cache 迁移交接

- 源仓库为 `wse-kernel-lib` 的 `main@b06542787993d48eab2c50700f06ae6680a7eaf6`。
- 目标为 `simpler-ll/wse-1211`，基线为主仓 `main@7f52ef2b268a7a3cf7d755ea4e35f1d6a12f4031`。算子从 `wse-1210@2c6fe313f` 移植，运行时取目标基线的 WSE `host_build_graph`，目标 PTO ISA pin 为 `b226bae3f4908b808f460882563df14c4d11b01f`。
- 独立 ST 沿用目标仓已有的 `tests/st/wse/configs/l25_c1_reuse_30core.json`，四个同 GM 域的 reticle，每个 30 Core、每 Core 四 PE。配置的 SHA-256 为 `41b5e33bf8c14f5b86e7384aa8d412309f200e9e6c2d5c6f7e5c0114b3d774f0`。默认验收命令选择设备 0–3。

## 源文件和部署映射

| 源文件或入口 | 目标 |
| --- | --- |
| `models/dsv41/operators/window_cache/{kernel.cpp,cache_quant.h}`，入口 `prepare_cache_shard`（20） | `kernels/incore/{kernel.cpp,cache_quant.h}`，Core child 20 用 `kernel_entry` 解码普通 Tensor 和逻辑分片编号。计算 helper 仍为 `prepare_cache_shard`、`rms_inverse`、`rotate_cache_tail`、`quant_group` |
| `models/dsv41/operators/mla_prolog/deploy.py` 中的 `deploy_window_cache`、`bind_kv_cache` | `program.py` 负责 Host 输入装载和结果收集。 `kernels/orchestration/{deploy.py,orchestration.cpp}` 编译、注册并绑定实际 Core 和四 PE |
| `gather_window_replicas` → `deploykit/runtime/exchange.py:gather_blocks` → 平台 `gather_segments`（120） | 同名 Host 槽位语义由 `slot_plan` 生成元数据。Core child 120 的 `kernels/incore/gather_segments.cpp` 计算分片跨度并调用 `../common/gather_segments.h` 中的共享 `exchange::gather_segments` |
| `examples/dsv41/operators/window_cache/{application.py,golden.py}` | `../../cases/window_cache/{application.py,golden.py}`，保留 `cases`、`example`、`final_checks` 和 `check_precision` |
| `examples/dsv41/golden/{attention,generated_inputs,numerics}.py` | 将原算法保留在用例的 `reference/`。输入生成器保留窗口、槽位和 KV gamma 所需的分支，BF16、E4M3 和 MX32 辅助函数独立随用例提供 |
| `tests/test_dsv41_directory_contract.py::test_all_independent_recipes_compile_the_local_kernel` 中的 window_cache 条目 | `deploy.build` 显式编译本地算子源及共享头，并为 child 20 和 120 注册签名。本算子的 native 测试经同一构建入口运行。 `test_slot_plan` 和 `test_core_placement` 检查目标绑定契约 |

源平台锁定 `soc-sim@fd5c1595c4c8691937f854c524d7736ac7c72c66`。当前工作区缺少该平台的 `framework/collectives/exchange/segments.cpp` 及源 TileOp 模拟器实现。共享 DMA helper 按源仓公开的 `gather_blocks` 协议、调用者传入的跨度和 `tensor-shapes.md` 移植。平台内部指令与时序逐项核对仍待该依赖可用。源仓 `recipes.py` 是单独的生产 NPU 对照入口，此次迁移保留源 `final_checks` 路径，生产 NPU 对照脚本未移植。

`wse-1211` 的独立用例自带 fixture、输入生成和布局读取所需的 Python 代码。隔离模型的构建仍使用仓库已有的 WSE fixture 配置。

## 布局、落位和依赖

- 源逻辑生产者 80–111 仍对应八个 token × 四个 128 通道片，每片四 PE，每 PE 处理 32 通道。按 token 映射到 reticle `token % 4`。第 `i = 4 * (token // 4) + chunk` 个本地生产者位于 Core `6 * (i // 2) + 3 * (i % 2) + 2`。单 reticle 有 8 个生产 Core。源阶段中由 owner guard 跳过的空工作 Core 省去。
- 每个生产 Core 的应用 SRAM 包含 FP32 KV `[8,512]`（offset 0，16384 B）、先舍入到 BF16 再扩成 FP32 的 `[8,32,2]` 旋转参数（16384，2048 B）、本片 BF16 gamma `[128]`（18432，256 B）、四个 FP32 PE 局部和（18688，16 B）及本片 `128 B E4M3 + 8 B BF16`（18816，136 B）。Core child 20 的描述符顺序是本地 arena、GM 发布区、分片 rank。
- 每份完整窗口仍存于其 FA owner 的本地 SRAM。每个 reticle 的第 `i` 个 receiver 位于 Core `3 * (i // 2) + (i % 2)`（20 个），按 `30 * logical_reticle + core` 回收，共 80 份 `uint8[256,544]`。 `logical_reticle` 是同域设备列表内的索引。Core child 120 的描述符顺序是本地窗口、GM 发布区、GM 槽表。
- 原顺序为 20 生成分片，120 消费并更新窗口。原跨 Core SRAM 读取经目标 home GM 交接，发布区从 GM offset 4096 开始，32 个逻辑分片各有 256 B 的步长，紧随其后的 64 B 存放八组 U32 `(slot, token)`。两个阶段各提交一次四设备 L3 group，等全部生产者完成再提交消费者，消费者完成后才读取窗口。每阶段四个 Chip 调用，每 Chip 一个 Core launch，分别为 8 和 20 个 Block。发布区沿用到所有消费者完成。
- 目标窗口每个记录的码字段仍为 `128 * chunk`、尺度段仍为 `512 + 8 * chunk`。同槽取最后一个 token。每个 PE 处理对应片的 128 B 和 8 B 两段，同一 PE 的 DMA 请求依次提交、等待、释放。八个从未重复的槽位是源 `fixed_batch` 的输入，额外 Host 测试检查重复槽、槽 0、槽 255、越界和错误长度。
- 生产 Core 的本地 BlockGroup 成员顺序为 PE 0、1、2、3，每 PE 一次发布 barrier。scratch 每个 PE 独立写入，barrier 后四 PE 都按源顺序读取；本次 dispatch 内无二次复用。系统 Group ID 用量为 0。L3 group 只用于批量提交和整阶段完成。

## PTO 与数值边界

| 原操作 | 目标适配与影响 |
| --- | --- |
| `rms_inverse` 中 `TROWSUM → TCVT` 紧凑四个 FP32 行和，再 `TCOLSUM` | Native `TCOLSUM` 直接消费 `TROWSUM` 的四个有效行及一列。省去同 dtype 紧凑转换，仍按原来的行、列两级归约 |
| 同一函数中的四次 `GMOV` | 目标接口通过本地 SRAM 的 `TSTORE → pipe_sync → BlockGroup::sync → 四次 TLOAD` 发布与读取。保留 PE0、PE1、PE2、PE3 的显式 FP32 加法顺序，无附加舍入 |
| `rotate_cache_tail` 的 `TCI_ROW → TANDS → TCVT → TCMPS` 和源 `TSEL` 形式 | Native `TCI` 沿列生成序列，Native `TSEL` 可直接接 GPR 行谓词。FP32 M32 列使用固定的奇数行位掩码；两次 `TSHUF`、两次 `TMUL`、`TSUB/TADD`、末端 BF16 转换保持原顺序，选择结果用独立 Tile |
| 源 `gather_segments` 的 128 B M32 整片搬运与 8 B 尾段 | 跨 reticle SRAM 不可直读。生产阶段加同类型 PTO `TLOAD/TSTORE` 将本地码字及 scale 原样发布到 GM，消费阶段将原两段跨度 DMA 到最终窗口，无重新编码。保留两原入口的边界 |
| `quant_group` 的 `TCVT<LINX_RUP>` 和 E4M3 转换 | 保留 `TABS/TCOLMAX/TMAXS`、乘 `1/448`、E8M0 向上舍入、FP32 除法、clamp、E4M3 和 BF16 写回；使用目标 pin 的 native LINX `TCVT` 接口。编译使用 `-ffp-contract=off` |

设备实现仅用 native PTO、WSE BlockGroup/DMA 和地址、元数据标量处理。Host 复制输入、生成槽位元数据、提交任务及回收输出。原 kernel RMS epsilon 为 `1e-20`，原 golden 为 `1e-6`，两者保持各自源码值。用例保留 seed 41093、首行全零、原始槽位和 gamma 生成、80 份窗口逐字节比较，以及 payload、scale、未写槽和副本检查。

## 构建和验证

从 `simpler-ll` 执行。编译命令生成两个 Core child 及其 Chip callable，产物存于外部临时目录。

```bash
.venv/wsesim/bin/python -c 'import tempfile; from tests.st.wse.host_build_graph.dsv41.operators.window_cache.kernels.orchestration.deploy import build; print(tuple(build(tempfile.mkdtemp(prefix="window-cache-compile-"))))'
.venv/wsesim/bin/python -m pytest -p no:cacheprovider --collect-only -q --platform wsesim --device 0-3   tests/st/wse/host_build_graph/dsv41/cases/window_cache/test_window_cache.py
.venv/wsesim/bin/python -m pytest -p no:cacheprovider -q   tests/st/wse/host_build_graph/dsv41/cases/window_cache/test_window_cache.py -k 'slot_plan or core_placement'
```

编排、`kernel.cpp` 和 `gather_segments.cpp` 编译通过。pytest 收集到 3 项，两个 Host 契约测试通过。静态比对确认 `example`、`golden.py` 中的函数及类、窗口参考函数和相关输入生成分支与源实现一致。对 `window-20` 和 `kv_norm` 生成文件逐字节比对，与源输入生成器一致。Python 绑定已按新分支重建，沿用本地已有构建的 `CMAKE_DISABLE_FIND_PACKAGE_MPI=ON`，本用例使用 L3 local transport。

`fixed_batch` 数值、实际 GM 域映射、同步及传输行为尚未执行仿真验收。后续验收使用下列入口。隔离模型和生成的 fixture 位于 pytest 外部工作目录，`DSV41_FIXTURES` 可指定外部输入缓存。

```bash
TMPDIR=/tmp .venv/wsesim/bin/python -m pytest -q --platform wsesim --device 0-3   'tests/st/wse/host_build_graph/dsv41/cases/window_cache/test_window_cache.py::test_window_cache[fixed_batch]'
```
