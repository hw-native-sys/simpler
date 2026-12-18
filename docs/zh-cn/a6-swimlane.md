# A6 单卡运行与泳道图采集

两个例子均使用当前工作目录构建的 A6 `host_build_graph`，采集一轮 L2 并校验输出。调度器使用 HSCB 等待跨核依赖，符合条件的全核交接使用 HWTS。详见[平台说明](../../src/a6/README.zh-CN.md)。

| 例子 | 看什么 | 需要的源码 |
| --- | --- | --- |
| [Graph](#graph) | Graph 内外的任务顺序、同一张图换输入后再次执行 | 仓内已提供，可直接运行 |
| [DS4.1 lowlat](#ds41-lowlat) | 整网的 C/V 交接、全卡空白和 43 次投影间隙 | 主线提供 A5 整网，需另备匹配的 A6 单卡用例 |

## 公共准备

在仓库根目录的同一个 Bash 会话中完成准备，再任选一个例子。按[安装说明](../getting-started.md)在仓库内准备 `.venv` 和构建依赖。需要支持 `dav-920r1` 的 CANN、Host 和 AICPU 交叉编译器，以及 [pto_isa.pin](../../pto_isa.pin) 指定的 PTO-ISA。

```bash
set -eo pipefail
# 按本机 CANN 安装路径调整
source /usr/local/Ascend/cann/set_env.sh
source .venv/bin/activate
command -v ccec
python -m pip install --no-build-isolation --config-settings=build.targets=_task_interface -e '.[test]'
export PYTHONPATH="$PWD:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
git rev-parse HEAD
python -m simpler_setup.build_runtimes --platforms a6 --runtime host_build_graph
st=tests/st/a6/host_build_graph
logs=$(mktemp -d "$PWD/build/a6-swimlane.XXXXXXXX")
echo "$logs"

python - <<'PY'
from pathlib import Path
from simpler_setup.runtime_builder import RuntimeBuilder
lib = Path(RuntimeBuilder._LIB_DIR).resolve()
assert lib == Path.cwd().resolve() / "build/lib", f"请检查实际运行库目录 {lib}"
for name in ("libhost_runtime.so", "libaicpu_kernel.so", "aicore_kernel.o"):
    file = lib / "a6/onboard/host_build_graph" / name
    assert file.is_file() and file.stat().st_size, file
    print(file)
dispatcher = lib / "a6/dispatcher/libsimpler_aicpu_dispatcher.so"
assert dispatcher.is_file(), dispatcher
print(dispatcher)
PY
```

以上步骤构建调度运行库。下面每个例子先离线编译算子和编排，再上卡运行。执行 pytest 前将 `TASK_DEVICE` 设为已分配的 A6 在进程内的编号。使用队列时遵循[设备提交规则](../../.claude/rules/running-onboard.md)。保留 `--manual only` 手动选择用例，采图使用 `--rounds 1`，多轮模式会关闭诊断。

## Graph

[用例](../../tests/st/a6/host_build_graph/pypto_graph/test_pypto_graph.py)执行四次向量加法，中间两次在 Graph 内。初始输入和换值重绑后都应得到 `2*x + 3*y`。已提供生成的 C++，运行时无需安装 PyPTO 编译器。

只选择 `TestPyPTOGraph`。编译日志应显示一个测试类，pytest 应显示一项通过。

```bash
graph="$st/pypto_graph/test_pypto_graph.py::TestPyPTOGraph::test_run"
python -m simpler_setup.tools.scene_test_compile "$graph" \
    --platform a6 --runtime host_build_graph --manual only --require-pto-isa \
    2>&1 | tee "$logs/graph-build.log"
grep -F 'compiled scene-test cache for 1 class(es)' "$logs/graph-build.log"

touch "$logs/before-graph"
python -m pytest "$graph" --platform a6 --runtime host_build_graph \
    --device "${TASK_DEVICE:?请设置已分配的 A6 设备号}" --manual only \
    --rounds 1 --enable-chip-swimlane 2 --enable-dep-gen -v -s \
    2>&1 | tee "$logs/graph-L2.log"
```

初始输入和重绑各生成一张图。以下命令只检查本次采集并打印两张图的绝对路径。

```bash
python - "$logs/before-graph" <<'PY'
from pathlib import Path
import json, sys
since = Path(sys.argv[1]).stat().st_mtime_ns
for name in ("initial", "rebind"):
    raw = [p for p in Path("outputs").glob(f"TestPyPTOGraph_{name}_*/**/chip_swimlane_records.json")
           if p.stat().st_mtime_ns >= since]
    assert len(raw) == 1, (name, raw)
    path = raw[0]
    print("原始记录", path.resolve())
    data = json.loads(path.read_text())
    meta = data["metadata"]
    assert data["chip_swimlane_level"] == 2
    assert (meta["platform"], meta["runtime"], meta["scheduler_model"]) == ("a6", "host_build_graph", "calendar")
    info = meta["collection"]
    assert info["processing_complete"] and info["metadata_complete"] and info["execution_end"]["status"] == 0
    assert not any(info[k] for k in ("not_received_buffers", "unpublished_loss", "transport_retired_records"))
    view = path.with_name("merged_swimlane.json")
    assert json.loads(view.read_text())["traceEvents"], view
    print(name, view.resolve())
PY
```

## DS4.1 lowlat

**主线从哪里开始。** [A5 单卡用例](../../tests/st/a5/host_build_graph/ds4_1_lowlat_1card/README.md)在 `tests/st/a5/host_build_graph/ds4_1_lowlat_1card/`。它复用同级 [ds4_1_lowlat_2card](../../tests/st/a5/host_build_graph/ds4_1_lowlat_2card/README.md) 的模型、任务表和 [202 个算子入口](../../tests/st/a5/host_build_graph/ds4_1_lowlat_2card/kernel_config.json)。单卡使用测试权重，执行真实 Expert 和 TopK，跨卡收发在本卡 GM 内模拟。

**A6 还需要适配什么。** 仅把 A5 用例的 `--platform` 改成 `a6` 无法跑通。可在 `tests/st/a6/host_build_graph/ds4_1_lowlat_1card/` 单独适配，保留 A5 源文件。以下命令使用已完成这些改动的 A6 单卡用例。

| 位置 | A6 的改动及原因 |
| --- | --- |
| 编排和分核 | 按 54C/54V 排布。MIX 每块从 1C2V 改为 1C1V，调整成员和参数槽。普通 V 任务可分波执行。 |
| 日历缓存 | 默认开启在线优化时，固定布局的外层提交设置 `config.outer_calendar_hash = 0`。若调用 `rt_submit_graph`，还要传递 `simpler::hbg::GraphSubmitOptions{0}`。布局变化时按[缓存约定](../../src/a6/README.zh-CN.md#外层日历和-graph-如何复用)区分。 |
| 算子切分与同步 | 一个 V 接管原来两个 V 的分片、缓冲区和握手，重点检查稀疏收集、索引、专家和投影算子。四个索引 TopK 任务需 54 个 V 到齐，保留 32 份有效分片。 |
| 编译和数值 | 使用 `dav-920r1-cube` 和 `dav-920r1-vec`。适配 A5 导出的 VPTO 向量指令、移位参数、交织和归约语义，检查无效元素及 BF16 非有限值。 |
| 回放校验 | 保留模型状态、6 个活跃专家、token 接受结果和 646 次数据包发布的校验。按 1C1V 核对每个任务的成员覆盖和依赖顺序。 |

### 准备单卡用例

当前分支没有随附 A6 整网源码。已有适配目录时直接编译。否则，将 `A6_CASE_REF` 设为本地可解析、包含该目录的 Git 分支或提交号。下面只导出测试目录，调度器和编译工具继续使用当前分支。没有匹配用例时可独立运行 [Graph](#graph)。

```bash
low="$st/ds4_1_lowlat_1card"
if [[ ! -e "$low" ]]; then
    git archive "${A6_CASE_REF:?请指定带 A6 单卡用例的 Git 提交}" -- "$low" | tar -xf -
fi
test -f "$low/compile_model.py"
test -f "$low/test_ds4_1_lowlat_1card.py"
```

适配目录含 `compile_model.py`、`tiles.py`、`vpto.py`、`kernels/` 和单卡测试。用例会检查原始导出版本，若不匹配，先核对算子清单、切分和同步约定。

### 编译整网并采集一轮

编译应显示 `Compiled 202/202 entries`。只选择正常执行的 `test_run`，避免同时运行缺失 Mesh 通知的故障注入测试。

```bash
python -m tests.st.a6.host_build_graph.ds4_1_lowlat_1card.compile_model \
    --audit "$logs/lowlat-audit"
low="$st/ds4_1_lowlat_1card"
python -m pytest "$low/test_ds4_1_lowlat_1card.py::TestDS41LowlatSingleCard::test_run" \
    --platform a6 --runtime host_build_graph --device "${TASK_DEVICE:?请设置已分配的 A6 设备号}" \
    --manual only --rounds 1 --enable-chip-swimlane 2 --enable-dep-gen -v -s \
    2>&1 | tee "$logs/lowlat-L2.log"
```

### 转换泳道

日志中 `Artifacts at` 后是本轮目录。预期有 1,159 个任务、2,233 条依赖和 30,347 次成员执行。`handoffs.json` 记录 43 对 `proj_o_a_quant → proj_o_b` 的交接间隙。

```bash
capture=$(sed -n 's/.*Artifacts at //p' "$logs/lowlat-L2.log" | tail -1)
test -n "$capture"
test -s "$capture/handoffs.json"
raw=("$capture"/recording_*/execution_*/chip_swimlane_records.json)
[[ ${#raw[@]} == 1 && -s ${raw[0]} ]]
python -m simpler_setup.tools.swimlane_converter "${raw[0]}" \
    --deps-json "$capture/deps.json" --output "$logs/lowlat-L2.json"
realpath -e "$logs/lowlat-L2.json" "$capture/handoffs.json"
```

## 看图和记录

用 Perfetto 的 **Open trace file** 打开 Graph 的 `merged_swimlane.json` 或整网的 `lowlat-L2.json`。

- **Graph** 对照初始输入和重绑后的任务顺序。已由同核执行顺序保证的依赖可能没有 HSCB 等待事件。
- **整网** 在 Worker View 查看业务核区间，在调度事件中区分 `hscb_group`、HWTS 输入屏障和簇内放行。全卡空白等于首尾核窗口减去所有业务核区间的并集。只剩一核计算时仍计为忙。
- **计时** 单轮 L2 适合定位交接和等待。Device wall 取本轮 TIMING 日志的 `chip.run.runner_run.device_wall`，未记录时留空。性能对比需另采多轮无诊断数据。
- **排查** 保留提交、用例版本、CANN 版本、设备号、构建路径、Host 和设备日志。设备故障后按所在环境的恢复流程处理。

| 用例 | 核对内容 | 泳道绝对路径 |
| --- | --- | --- |
| Graph | 初始输入和换值重绑，两个结果均正确 | — |
| DS4.1 lowlat | 模型和通信校验、成员覆盖、43 次投影交接 | — |
