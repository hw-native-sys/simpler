# A6 单卡运行与泳道图采集

目的为在一张 A6 卡上执行三个小用例，检查结果，然后用一条 Graph 的 L2 泳道确认调度路径。所有命令在同一仓库根目录、同一个 Bash 环境中执行。[平台说明](../../src/a6/README.zh-CN.md)介绍通知和同步方式。

## 1. 准备工具链和运行库

先加载支持 `dav-920r1` 的 CANN 环境，激活独立 Python 环境。需要与设备配套的驱动、可用的 ccec、Host 编译器和 AICPU 交叉编译器。按照[安装说明](../getting-started.md)准备构建依赖，确认能获取 [pto_isa.pin](../../pto_isa.pin) 指定的版本。已有合适的 Torch 和构建依赖时无需重复安装它们。

```bash
set -eo pipefail
# 将下行路径改为本机 CANN 安装路径
source /usr/local/Ascend/cann/set_env.sh
: "${ASCEND_HOME_PATH:?请先加载 CANN 环境}"
command -v ccec
python -m pip install --no-build-isolation -e '.[test]'
export PYTHONPATH="$PWD:$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
git rev-parse HEAD
python -m simpler_setup.build_runtimes --platforms a6 --runtime host_build_graph

python - <<'PY'
from pathlib import Path
from simpler_setup.runtime_builder import RuntimeBuilder
root = Path.cwd().resolve()
lib = Path(RuntimeBuilder._LIB_DIR).resolve()
assert lib == root / "build/lib", f"实际加载目录为 {lib}，请检查 Python 环境"
for name in ("libhost_runtime.so", "libaicpu_kernel.so", "aicore_kernel.o"):
    file = lib / "a6/onboard/host_build_graph" / name
    assert file.is_file() and file.stat().st_size, file
    print(file)
dispatcher = lib / "a6/dispatcher/libsimpler_aicpu_dispatcher.so"
assert dispatcher.is_file(), dispatcher
print(dispatcher)
PY
```

构建运行库会编译调度器的 Host、AICPU 和常驻 AICore 程序。下一步才编译用例中的算子和编排。换仓库、工具链或提交后要重建，并核对上面打印的路径。

## 2. 编译用例与检查输出

用例已带 C++ 源，常规运行无需安装 PyPTO 编译器。以下离线编译可以在有对应工具链、没有 A6 卡的主机上完成。检查每个目录实际编译到的测试类数量，避免把空收集当作成功。

```bash
st=tests/st/a6/host_build_graph
logs=$(mktemp -d "$PWD/build/a6-check.XXXXXXXX")
for scene in pypto_graph predicated_dispatch; do
    python -m simpler_setup.tools.scene_test_compile "$st/$scene" \
        --platform a6 --runtime host_build_graph --manual only --require-pto-isa \
        2>&1 | tee "$logs/$scene.log"
done
grep -F 'compiled scene-test cache for 2 class(es)' "$logs/pypto_graph.log"
grep -F 'compiled scene-test cache for 1 class(es)' "$logs/predicated_dispatch.log"
```

以下步骤需要已分配的 A6 卡。把 `TASK_DEVICE` 设置为当前进程可见且已分配的设备号。队列已设置时沿用该值。保留 `--manual only`，否则默认会排除这些用例。

```bash
args=(--platform a6 --runtime host_build_graph --device "${TASK_DEVICE:?请设置已分配的 A6 设备号}" --manual only)
python -m pytest "$st" "${args[@]}" --rounds 3 -v -s 2>&1 | tee "$logs/correctness.log"
```

| 测试类 | 检查内容 |
| --- | ---- |
| TestPyPTOFlat | 四次向量加法，初始输入及换值后的输出均等于 `2*x + 3*y` |
| TestPyPTOGraph | 同样的计算，中间两个任务在 Graph 内，检查参数更新后结果仍一致 |
| TestPredicatedDispatchA6 | 条件为假时下游读到 42，为真时读到 999，同时检查本次日历模式为 5 |

期望三项通过，无跳过。若 Flat 通过、Graph 失败，优先核对参数准备和阶段进度。若条件为假时下游一直等待，检查跳过任务后的完成发布。此轮用于检查重复执行，保持数值校验开启。

## 3. 采集一轮 L2

场景框架会在 `--rounds > 1` 时关闭泳道等诊断。多次采集请重复单轮命令，每次保留独立输出。下面只选 Graph，初始输入和重新绑定各产生一份记录。

```bash
touch "$logs/before-l2"
python -m pytest "$st/pypto_graph" "${args[@]}" -k TestPyPTOGraph \
    --rounds 1 --enable-chip-swimlane 2 --enable-dep-gen -v -s \
    2>&1 | tee "$logs/graph-L2.log"

python - "$logs/before-l2" <<'PY'
from pathlib import Path
import json, sys
since = Path(sys.argv[1]).stat().st_mtime_ns
raw = sorted(p for p in Path("outputs").glob("TestPyPTOGraph_*/**/chip_swimlane_records.json")
             if p.stat().st_mtime_ns >= since)
assert raw, "本次未生成 Graph 原始记录"
for path in raw:
    print("原始记录", path.resolve())
    data = json.loads(path.read_text())
    meta = data["metadata"]
    assert data["chip_swimlane_level"] == 2
    assert (meta.get("platform"), meta.get("runtime"), meta.get("scheduler_model")) == (
        "a6", "host_build_graph", "calendar"), meta.keys()
    info = meta["collection"]
    assert info["processing_complete"] and info["metadata_complete"]
    assert info["execution_end"]["status"] == 0
    assert not any(info[k] for k in ("not_received_buffers", "unpublished_loss", "transport_retired_records"))
    view = path.with_name("merged_swimlane.json")
    assert json.loads(view.read_text())["traceEvents"], view
    print("可打开的泳道图", view.resolve())
PY
```

用 Perfetto 的 **Open trace file** 打开打印出的 `merged_swimlane.json`。文件通常位于 `outputs/TestPyPTOGraph_<输入名>_<时间>/recording_N/execution_M/`。若原始记录完整但自动转换失败，按上面打印的实际路径单独转换。

```bash
python -m simpler_setup.tools.swimlane_converter "${RAW:?将 RAW 设为该次 chip_swimlane_records.json 的完整路径}" \
    --output "$logs/graph-swimlane.json"
```

## 4. 看图和记录

- **Worker View** 看各成员业务核区间。全卡空窗用最后一个业务核结束减第一个业务核开始，再减所有成员执行区间的并集。即使只剩一个核在执行，也计为忙。
- **调度事件** 看 `wait_source=hscb_group`、HWTS 输入屏障和簇内放行。小图有些依赖由核内顺序保证，实际事件以日历为准。观察 MIX 的全局屏障时，分开看 C 核的全局等待与 V 核的本地放行。
- **耗时** 设备总耗时优先使用本轮 TIMING 日志里的 `chip.run.runner_run.device_wall`。单轮 L2 的业务核窗口与 Device wall 边界不同。缺少日志时把该项留空。不要把单轮 L2 当作多轮无诊断性能。
- **失败** 保留构建路径、提交、CANN 版本、设备号、完整 Host 和设备日志。先确认第一个错误以及是否有丢记录。设备故障后停止复测，按所在环境的设备恢复流程处理。

| 提交 / CANN / 设备 | Flat 初始与换值 | Graph 初始与换值 | 条件假 / 真 | L2 记录完整 | 泳道绝对路径 |
| -------------- | ---------- | ----------- | ------- | ------- | ------ |
| 待实测 | — | — | — | — | — |
