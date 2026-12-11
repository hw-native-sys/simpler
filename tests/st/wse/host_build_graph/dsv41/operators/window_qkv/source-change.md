# DSv4.1 window_qkv 迁移交接

源仓为 `wse-kernel-lib/main@b06542787993d48eab2c50700f06ae6680a7eaf6`。目标为 `simpler-ll/wse-1211`，迁移起点及配套 WSE `host_build_graph` 运行时为 `2a71b4da1bfc32f78c5cae79ec368c428d62ed20`，PTO ISA pin 为 `b226bae3f4908b808f460882563df14c4d11b01f`，与目标构建实际检出的 ISA 一致。

本次选择独立 `window_qkv`，沿用同目录下 `window_cache` 的 120 Core 模型 `tests/st/wse/configs/l25_c1_reuse_30core.json`。配置 SHA-256 为 `41b5e33bf8c14f5b86e7384aa8d412309f200e9e6c2d5c6f7e5c0114b3d774f0`。每个 reticle 有 30 个 Core，每个 Core 有 4 个 PE。测试默认选择 0–3，可以选择同一 home GM 域中的其他对齐四元组。

## 源文件与入口

| 源仓 | 目标实现 |
| --- | --- |
| `models/dsv41/operators/window_qkv/kernel.cpp` 的 `project_window_q`（17） | `kernels/incore/kernel.cpp`，child 17。保留 `load_activation`、`project_column`、`project_query_panels`、`project_query`、`store_query` 和 `rope_q` |
| 同一源文件的 `project_window_kv`（18）及 `allreduce::sum_inplace` | 同一目标文件的 child 18、19、20。18 调用 `quantize_kv`、`project_kv` 并发布。19 归约。20 回填全部副本 |
| 原平台 `framework/collectives/allreduce/inplace.h` 的 `sum_inplace<2,512,512,40>` | `../common/allreduce.h` 中的 GM 发布、按 rank 累加及回填。回填使用已有的 `../common/gather_segments.h::exchange::gather_segments` |
| `models/dsv41/operators/mla_prolog/deploy.py` 的 `deploy_window_qkv` 与捕获读取、旋转和权重绑定函数 | `program.py` 校验捕获文件 SHA-256，按源 Q 头及 KV K 轴分片装入本地 SRAM。 `kernels/orchestration/{deploy.py,orchestration.cpp}` 构建、注册并放置 native 调用 |
| `examples/dsv41/operators/window_qkv/{application.py,golden.py}` | `../../cases/window_qkv/{application.py,golden.py}`。保留 `synthetic`、`fixed_batch`、`example`、`final_checks` 和 `check_precision` |
| `examples/dsv41/golden/{attention,generated_inputs,numerics,projection,quant}.py` | `../../cases/window_qkv/reference/` 下同名文件。提取此算子用到的输入分支和逻辑参考 |
| `tests/test_dsv41_directory_contract.py::test_all_independent_recipes_compile_the_local_kernel` 的 QKV 条目 | `deploy.build` 编译本地 `kernel.cpp`，注册各 child 对应签名。 `test_window_qkv` 通过同一入口执行，`test_qkv_owner_layout` 检查目标落位及 GM 边界 |

源仓编译使用锁定平台 `soc-sim@fd5c1595c4c8691937f854c524d7736ac7c72c66`。本机源 checkout 缺少该依赖的 `inplace.h` 和计算模拟器源码。归约 rank 顺序依据选定源仓的 `golden/projection.py::project_kv`，逐位核对平台内部归约顺序及旧 `MX_ACC` 的中间舍入仍待该依赖可用。分层 MLA Prolog 入口及其补偿编译选项属于组合部署。源 `recipes.py` 是独立的生产 NPU 对照入口，此次交接覆盖源应用的普通检查和 `final_checks`。

## 放置、张量及通信

逻辑 rank `r` 位于 `(device_ids[r % 4], r // 4)`，其中 `r % 4` 也是 Host Worker 子进程索引。Q 的 64 份结果按头分片，每 reticle 16 Core。KV 的 40 份输入保持每 rank K128，容量超过单 reticle 的 30 Core，跨设备归约需要共享 home GM。每 reticle 10 Core 计算 KV，第 0–7 个 Core 负责归约，10 个 KV owner 都接收结果。每阶段四个 reticle 通过一次 `submit_next_level_group` 提交。

| Core child | 每 reticle Core 数 | Core ABI 顺序及职责 |
| --- | ---: | --- |
| 17 `project_window_q` | 16 | 本地 arena。每 PE 算一头的 128 列，PE3 旋转末尾 64 列 |
| 18 `project_window_kv` | 10 | 本地 arena、GM 部分和、逻辑 rank。每 PE 量化两个 token，再投影 128 列。两次四 PE BlockGroup barrier 分别发布量化结果和完整投影行 |
| 19 `sum_window_kv` | 8 | GM 部分和、GM 结果、逻辑 chunk。每 PE 处理两个连续 token 的 1024 个 FP32 元素中的一个连续 32 元素片。32 个逻辑 chunk 覆盖每个 PE 的完整条带，每个片按 0–39 顺序读取 FP32 部分和 |
| 20 `gather_window_kv` | 10 | 本地 arena、GM 结果。每 PE 启动一次 4096 B home GM → 本核 SRAM 的 DMA，完成后释放 event，共回填 40 份 `[8,512]` |

本地 arena 为 783872 B。各 owner 的字段如下，未分配给该阶段的 owner 不读取对应字段。

| 字段 | offset (B) | 存储 |
| --- | ---: | --- |
| Qr / Qs | 0 / 10240 | E4M3 `[8,1280]` / E8M0 `[8,40]` |
| Wq / Sq | 10624 / 665984 | E4M3 `[1280,512]` / E8M0 `[512,40]` |
| Rotation / Query | 686464 / 688512 | 先舍入到 BF16 再扩回 FP32 的 `[8,32,2]` cos/sin / BF16 `[8,512]` |
| Norm | 696704 | BF16 `[2,8,64]`，按 `(shard, token, K)` |
| X / Xs | 698752 / 699776 | E4M3 `[8,128]` / E8M0 `[8,4]` |
| Wkv / Skv | 699904 / 765440 | E4M3 `[128,512]` / E8M0 `[512,4]` |
| Partial | 767488 | FP32 `[8,512]`，先存局部投影，回填后供 Host 读取 |

GM 从 home window offset 4096 开始存放 FP32 `[40,8,512]`。紧邻其后的 offset 659456 存放完整结果 FP32 `[8,512]`，二者各保留到消费阶段完成。目标的四个阶段合计 16 次 Chip 调用、176 个 Core Block。源 `18` 内的跨 Core lane 同步由 18→19→20 的全组完成依赖实现，local BlockGroup 仍按 PE 0、1、2、3 执行，系统 Group ID 用量为 0。源独立用例的 `cache_blocks=0`，因此 20 完成后即可交付，无层内 cache 消费屏障。

## PTO 差异

| 源操作 | 目标适配 |
| --- | --- |
| RoPE 与 KV 量化的 `TCI_ROW/TCI_COL`、移位和加法生成 byte offset | 目标 `TCI` 仅沿列生成序列。用编译期生成的等值 byte-offset 表和一次 `TLOAD`，保留每处 `MGATHER` 及其实际访存顺序 |
| `project_column` 的后续 `TMATMUL_MX_ACC(..., keep_acc())` | 目标 LINX 以旧累加值为种子逐 K 项 FMA。按选定源仓的 K128 `panel_dot` 参考及 skill 记录的旧模拟器 panel 语义，目标使用独立的 `TMATMUL_MX` 计算本 panel，再自然顺序加到旧 FP32 和。两个累加槽交替写，四个 N32 片继续复用单次激活载入。源锁定平台本机不可用，旧模拟器语义待核对 |
| `TCVT`、`TLOAD/TSTORE` 的 Tile 与全局描述符 | 原逻辑 M8 保持有效行 8，native M32 容器物理行数使用 32。目标 MX scale 使用 `Location::Scaling`。原大矩阵行距改用 native `RowMajor<有效行,有效列,行距>`，保留 K-major 权重及 N-major scale。Q 的 BF16 舍入、RoPE 的 `TUNPACK/TSHLS/TMUL/TSUB/TADD/TCVT/TPACK` 保持源顺序 |
| KV 量化原地重解释目的 Tile、`TCMPS/TSELS` | 目标 `reinterpret_tile` 产生只读 view。量化指数与倒数使用真实整数 Tile 和 `PredicateTile`，各步用独立目标 Tile。保留 BF16 指数字段掩码、逐行峰值、E8M0 指数、倒数生成、非有限选择、乘法、`[-448,448]` clamp 和 E4M3 RNE |
| 跨 Core 原地 `allreduce::sum_inplace` | 跨 reticle SRAM 不可直读。源 block barrier 后通过同类型 PTO `TLOAD/TSTORE` 发布局部和，按 rank 顺序 `TLOAD/TADD` 求 32 元素片并发布完整 FP32 结果，最后用原有共享 DMA helper 回填 SRAM。两次全组完成建立发布和消费边界，保留全部副本及 FP32 类型 |

设备实现只使用 native PTO、WSE 同步与 DMA，以及地址和元数据的标量处理。构建使用 `-ffp-contract=off`，每个入口的编译宏和该标志进入编译器的 cache token。

## 验证与交接

源 `example` 的逐分片 Q 容差（atol 0.002、rtol 1/128）、KV sum 容差（atol 1e-5、rtol 1e-4）、零超差与 NRMS ≤ 0.008、码字和 scale 的精确比较均保留。源 final check 的整张 Q 超差预算、每份 KV 参考比较和 KV 副本一致性检查也保留。目标在四类输出收齐后统一传入原 `check_precision`，shape、dtype 和逻辑 rank 都在 compare 中验证。

在 `simpler-ll` 中执行以下检查。编排与四个 Core child 编译通过，pytest 收集到两个源用例和一个目标 Host 落位测试，落位测试通过。离线对照还核对了两种用例的全部捕获字节及每个 owner 的 SRAM 输入布局。

```bash
.venv/wsesim/bin/python -c 'import tempfile; from tests.st.wse.host_build_graph.dsv41.operators.window_qkv.kernels.orchestration.deploy import build; print(tuple(build(tempfile.mkdtemp(prefix="window-qkv-compile-"))))'
.venv/wsesim/bin/python -m pytest -p no:cacheprovider --collect-only -q --platform wsesim --device 0-3 \
    tests/st/wse/host_build_graph/dsv41/cases/window_qkv/test_window_qkv.py
.venv/wsesim/bin/python -m pytest -p no:cacheprovider -q \
    tests/st/wse/host_build_graph/dsv41/cases/window_qkv/test_window_qkv.py -k qkv_owner_layout
```

两个用例的设备数值、GM 域实际映射、同步及 DMA 尚未在 wsesim 验收。以下入口留给后续的算子验证流程，生成物位于外部 pytest 工作目录。可用 `DSV41_FIXTURES` 指定外部输入缓存。

```bash
TMPDIR=/tmp OPENBLAS_NUM_THREADS=1 .venv/wsesim/bin/python -m pytest -q --platform wsesim --device 0-3 \
    tests/st/wse/host_build_graph/dsv41/cases/window_qkv/test_window_qkv.py
```
