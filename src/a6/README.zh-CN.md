# A6 单卡 Host Build Graph

基础冒烟用例是 [C++ Vector Add](../../tests/st/a6/host_build_graph/vector_add/test_vector_add.py)。在一张 A6 上创建二级 Worker，提交一个 AIV 任务，回传两张 FP32 张量的和。关闭 Worker 后，在同一进程、同一设备上重新创建 Worker 并重复执行。

## 执行路径

| 环节 | A6 的处理 | 代码入口 |
| ---- | --------- | -------- |
| 构建与加载 | 仅提供 `host_build_graph`。Cube 和 Vector 分别使用 `dav-920r1-cube` 和 `dav-920r1-vec` | [构建配置](runtime/host_build_graph/build_config.py) |
| 设备启动 | 54 个簇，每簇 1C1V。各核通过 GM 握手区报告就绪，AICPU 使用 CntNotify 发布 START。各核收到 START 后向 IPC4 写入 IDLE，按已就绪的 Calendar 行执行 | [启动与退出](runtime/host_build_graph/aicore/lane_loop.h) |
| 任务规划 | Host 为普通任务和 Graph 内的任务分配完成槽。同一依赖链和不同阶段可复用槽位。每个 ACSQ 最多使用 160 个 HSCB 组（ID 0–159），超出时 Host 在启动前报错 | [组号范围](platform/include/common/hscb_group.h) · [完成槽绑定](runtime/host_build_graph/host/calendar_bind.cpp) |
| 入口绑定 | 每次绑定时，Host 用当前注册的设备对象地址加上二进制偏移，将入口写进 Calendar。设备不接收对象表或入口表。开启参数转储时，Host 只为选中的任务下发签名和输出掩码，AICPU 采集实参 | [入口解析](../common/host_build_graph/host/callable_entry.h) · [转储规划](../common/host_build_graph/host/calendar_args_dump.h) |
| Graph 执行 | AICPU 分片校验屏障表。顺序表就绪且已有首段执行行时，可提前绑定首个 Graph，所有分片完成后才能发布首段。运行期间并行准备后续 Graph，通过 GM 中每簇的 `cluster_ready` 按序发布。各核在阶段边界通过 HWTS 汇合，用独立的 CntNotify 回报阶段进度和各核完成情况 | [参数准备](runtime/host_build_graph/aicpu/graph_prepare.h) · [阶段同步](runtime/host_build_graph/aicore/calendar_loop.h) |
| 执行与收尾 | 0 号核只复位本轮使用的 HSCB 组。满足条件的依赖使用 HWTS 屏障，其余依赖通过 HSCB Record 和 Wait、WaitSpr 交接。正常退休时，各核从 START 推导退出值，写入 GM 的 `retired_lifecycle` 并等待放行。异常退出时，AICPU 通过 CntNotify 广播 EXIT | [核间同步](runtime/host_build_graph/aicore/calendar_sync.h) |
| 算子报错 | 每个常驻核保留一条 64 字节记录，用于传回错误详情。出错的核停止发布完成计数 | [错误记录](runtime/host_build_graph/runtime/kernel_error_record.h) · [核执行](runtime/host_build_graph/aicore/lane_loop.h) |

## 在 A6 上运行

### 1. 在仓库根目录构建

先加载支持 `dav-920r1` 的 CANN 环境，激活独立的 Python 环境。需要 CMake、编译器、scikit-build-core、nanobind 2.x、pytest、NumPy 和 PyTorch 等依赖，版本见 [pyproject.toml](../../pyproject.toml)。构建会获取 `pto_isa.pin` 指定的 PTO-ISA，也可以提前在 `build/pto-isa` 准备相同提交的干净 Git 工作目录。

下面的命令只编译 Python 绑定、A6 HBG 和一个 Vector Add 用例。构建阶段无需设备。请在 Bash 下执行，保留日志。

```bash
set -eo pipefail
mkdir -p build/a6-check
git rev-parse HEAD | tee build/a6-check/commit.txt
python -m pip install --no-build-isolation --no-deps \
    --config-settings=build.targets=_task_interface -e .
python -m simpler_setup.build_runtimes --platforms a6 --runtime host_build_graph \
    2>&1 | tee build/a6-check/build.log

python - <<'PYTHON'
from pathlib import Path
from simpler_setup.runtime_builder import RuntimeBuilder

root = Path(RuntimeBuilder._LIB_DIR).resolve()
assert root == Path("build/lib").resolve(), root
binaries = RuntimeBuilder(platform="a6").get_binaries("host_build_graph")
for key in ("host_path", "aicpu_path", "aicore_path", "dispatcher_path"):
    path = Path(getattr(binaries, key)).resolve()
    assert root / "a6" in path.parents and path.stat().st_size, path
    print(key, path)
PYTHON

python -m simpler_setup.tools.scene_test_compile tests/st/a6/host_build_graph/vector_add \
    --platform a6 --runtime host_build_graph --manual only --require-pto-isa \
    2>&1 | tee build/a6-check/compile.log
grep -F 'compiled scene-test cache for 1 target(s)' build/a6-check/compile.log
```

构建成功后，`RuntimeBuilder` 将 Host、AICPU 和 AICore 的摘要写入同目录的 `calendar.sha256`。查找产物时会核对这三份文件。部署或回滚时请将它们与清单一起更新。若清单缺失或摘要不匹配，请重新构建整套运行时。

若打印的运行时路径指向其他工作目录，检查当前 Python 环境中已有的可编辑安装。看到一项用例编译成功后再上板。

### 2. 在一张已分配的 A6 上运行

沿用构建环境，将 `TASK_DEVICE` 设为分配给当前任务的设备编号。在同一个仓库根目录执行。

```bash
set -eo pipefail
python -m pytest tests/st/a6/host_build_graph/vector_add \
    --platform a6 --runtime host_build_graph --device "${TASK_DEVICE:?Set TASK_DEVICE}" \
    --manual only -k test_run --rounds 1 -s -v \
    --junitxml=build/a6-check/vector-add.xml 2>&1 | tee build/a6-check/run.log
```

预期输出为 `1 passed`。一个测试内部会在同一进程创建、执行并关闭两次 Worker。记录提交号、设备型号、CANN 版本和 pytest 结果。若失败，请保留 `build/a6-check/` 下的日志与 XML，注明失败发生在编译、首次运行还是重启后。

| 检查项 | 通过条件 |
| ------ | -------- |
| 构建 | 生成 Host、AICPU、AICore 和 AICPU dispatcher 四个产物，随后编译普通编排和 AIV 加法 |
| 运行 | 用例执行且未跳过。单个 pytest 测试覆盖两次 Worker 创建、执行和关闭 |
| 正确性 | 每次回传的 16 × 64 个 FP32 元素都与主机独立计算的 `x + y` 完全一致。第二次执行时 x 的每个元素加 32，避免上一次的结果通过比对。编排用 `INOUT` 将 NaN 初值传入设备，AIV 仍按 `OUT` 写出，漏写的元素会使比对失败 |

## HWTS 屏障和芯片泳道

[Host 规划器](runtime/host_build_graph/host/calendar_barriers.cpp)根据各核的日历行选择全核或部分核屏障。部分核场景中，同簇的 Cube 和 Vector 可通过 SSBUF 转交进度。只有所有消费者都无需读取完成计数时，生产者才会省略 HSCB Record。Graph 阶段间由全核同步保证顺序，末阶段由各核退休确认完成。仅用于阶段退出的计数可以省略，阶段内实际读取的 HSCB 计数仍然保留。带屏障的日历要求完整的 1C1V 启动拓扑，AICPU 在启动前检查参与核的数量、类型和顺序，并确认每对逻辑 Cube 和 Vector 属于同一物理簇。物理簇编号可以不连续。

在上面的 pytest 命令中加入 `--enable-chip-swimlane 2` 可采集任务执行和依赖等待。芯片泳道支持级别 1 至 4，默认关闭。直接用 Python 提交任务时，还需指定采集输出目录。

```python
from simpler.task_interface import CallConfig

cfg = CallConfig()
cfg.enable_chip_swimlane = 2
cfg.output_prefix = "./build_output/a6_capture"
```

保留本次执行输出目录中的 `chip_swimlane_records.json`，必要时手动转换。

```bash
python -m simpler_setup.tools.swimlane_converter "${RECORDS:?Set RECORDS to chip_swimlane_records.json}"
```

转换结果为同目录下的 `merged_swimlane.json`。检查原始记录的 `metadata.platform` 为 `a6`、`metadata.scheduler_model` 为 `calendar`。满配时，最后一个 Vector 对应簇 53 的 V0。Vector Add 可用于检查采集流程，验证 HWTS 还需要包含跨核依赖的任务链。

同一阶段内，每个核可一次绑定最多 12 个连续调用。符合条件的普通静态日历可在 START 前预绑定，实际执行仍须等待 START 和 HSCB 初始化。核在等待 HWTS 时可准备后继调用。普通阶段边界没有待确认的退出计数时，核可提前发出全核同步信号，进入下一个 Graph 前仍须确认该簇就绪。

条件任务在依赖满足后判断谓词。即使跳过内核，也会执行已选中的参数转储并通知后继。普通执行的 L2 泳道记录调用绑定区间，缓冲区足够时可在紧凑记录中保存窗口绑定时间。普通执行的 L2、L3 和 L4 泳道都保留 HWTS 输入屏障、完成信号和完成等待的独立时间区间。L2 还可逐项分析依赖等待。如果同一行先经过 HWTS 屏障，再等待 HSCB 计数或 SSBUF 信号，后续等待从对应的计数或信号检查开始计时。

### 原生 ACL Graph 捕获

启用 `SIMPLER_DFX` 构建时，Kernel 模式下由调用方持有的流支持 1 至 4 级芯片泳道。使用[原生接口](../common/worker/runtime_c_api.h)时，按以下顺序操作。

1. 在捕获前将 `CallConfig.enable_chip_swimlane` 设为 1 至 4，并指定非空的 `output_prefix`。调用 `simpler_prepare_caller_run` 准备采集资源。级别越界或缺少输出目录时，接口在执行用户编排前返回 `PTO_RUNTIME_ERR_INVALID_ARGUMENT`。
2. 在 `aclmdlRICaptureBegin` 和 `aclmdlRICaptureEnd` 之间调用 `simpler_submit_run_on_stream`。保留原始运行句柄、调用流和设备张量，直到最后一次执行完成。
3. 等待最后一次执行完成并销毁模型，调用 `simpler_finalize_run`。待 `simpler_flush_diagnostics_ctx` 成功后，在输出目录的 `recording_*/execution_*/` 下查看每次回放的 `chip_swimlane_records.json`。只捕获、未回放时没有执行记录。

回放记录包含每次执行的任务时间。需要分析 L2 的逐项依赖等待时，使用普通执行采集。框架在捕获过程中注册模型的路径仍不接受诊断选项。

## 支持边界

- 使用 `Worker(WorkerSpec(2, device_id=0), platform="a6", runtime="host_build_graph")`。启用外层日历缓存时，每次顶层 C++ 编排返回前调用一次 `rt_set_outer_calendar_hash(uint64_t)`，值 0 有效。
- 单卡支持普通同步任务、HBG Graph 执行与参数重绑，以及条件任务。多卡通信、VMM 共享和延迟完成（`may_defer`）不在支持范围内。保留加载器所需的通信符号，调用未支持的操作会报错。
- 核内泳道和 PMU 尚未开放。单 AIV 加法只检验基础执行和重启。ACL Graph 回放、跨核依赖、MIX 协同、长时间复用和异常恢复需要单独验证。
- AICPU 无法直接读取 HSCB 的逐次 Record 计数。为了减少 GM 访问，普通任务只在区间退出时回写完成进度，不逐块镜像计数或发送周期性心跳。若长时间没有可见的区间进度或新的核退出，正在执行的任务也可能触发调度超时。长任务可按[超时配置说明](../../docs/troubleshooting/local-timeout-defaults.md)调整 `SIMPLER_SCHEDULER_TIMEOUT_MS`。
- 与 [A5 的异常处理](../../docs/aicore-kernel-programming.md)一致，内核报错后保留首错，停止发布该任务的完成信号。AICPU 中止尚未就绪的 Graph，唤醒等待其 `cluster_ready` 的核。
- 如果其他核已进入 HWTS 硬件屏障或 HSCB WaitSpr 等待，软件中止信号无法直接唤醒它们，可能需要设备超时或平台恢复。在确认各核退出前，运行时保留相关资源，避免过早复用。
