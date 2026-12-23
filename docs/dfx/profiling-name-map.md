# Profiling Name Map

## Problem

Profiling data (`chip_swimlane_records.json`) identifies tasks by numeric IDs
(e.g., `func_id: 0`).  Without a mapping, swimlane visualizations show
opaque labels like `func_0_a(r0t0)` instead of human-readable names like
`QK(r0t0)`.

## Design Principle: Each Level Owns Its Own Mapping

The runtime is organized in hierarchical levels (L2, L3, ...).  Each
level independently exports profiling data and a name mapping that
describes **its own tasks and the next level down**:

- **Perf data** declares which level it comes from.
- **Name map** declares which level it describes.
- The visualization tool matches them by level.  No cross-level
  merging or recursive expansion.

This keeps each level self-contained.  L3 treats L2 as an opaque
callable; L2 treats individual cores as opaque executors.

## Name Map Format

Every level uses the same structure:

```json
{
  "level": <int>,
  "orchestrator_name": "<display name or null>",
  "callable_id_to_name": {
    "<id>": "<name>",
    ...
  }
}
```

| Field | Meaning |
| ----- | ------- |
| `level` | Which level this mapping describes |
| `orchestrator_name` | Display name for the orchestrator at this level (optional, from `"name"` in CALLABLE) |
| `callable_id_to_name` | Maps next-level-down callable IDs to human-readable names |
| `task_id_to_name` | Optional WSE task names keyed by task ID within the captured run |

### L2 (Orchestration + Incores)

`callable_id` = incore `func_id` (the integer assigned in the CALLABLE
spec).  These are the same IDs that appear in chip swimlane data.

```json
{
  "level": 2,
  "orchestrator_name": "PagedAttn",
  "callable_id_to_name": {
    "0": "QK",
    "1": "SF",
    "2": "PV",
    "3": "UP"
  }
}
```

### L3 (Callables List)

`callable_id` = index in the `callables` list (0-based).  Both
ChipCallable entries and SubWorker entries share this index space.

```json
{
  "level": 3,
  "orchestrator_name": "run_dag",
  "callable_id_to_name": {
    "0": "vector_kernel",
    "1": "verify"
  }
}
```

### WSE task names

A WSE application can write `task_id_to_name` to its `name_map_<case>.json`.
Use each calendar task ID as a decimal string and a non-empty display name as its value.
The swimlane converter appends the task ID to the display name on each kernel slice.
Tasks without a name use the standard `SS` or `Group` label.

```json
{
  "level": 2,
  "task_id_to_name": {
    "0": "Embedding",
    "9": "Decode"
  }
}
```

## How to Define Names in SceneTest

Add optional `"name"` fields to the CALLABLE spec.  Entries without
`"name"` are omitted from the mapping and display with default labels.

### L2 Example

```python
@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestPagedAttention(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/orch.cpp",
            "function_name": "build_paged_attention_graph",
            "name": "PagedAttn",                          # optional
            "signature": [D.IN, D.IN, D.IN, D.OUT],
        },
        "incores": [
            {"func_id": 0, "name": "QK",  "source": "kernels/aic/qk.cpp",  "core_type": "aic"},
            {"func_id": 1, "name": "SF",  "source": "kernels/aiv/sf.cpp",  "core_type": "aiv"},
            {"func_id": 2, "name": "PV",  "source": "kernels/aic/pv.cpp",  "core_type": "aic"},
            {"func_id": 3, "name": "UP",  "source": "kernels/aiv/up.cpp",  "core_type": "aiv"},
        ],
    }
```

### L3 Example

At L3, callable entries already have a `"name"` field (used by
`CallableNamespace`).  These names are automatically included in the
mapping:

```python
@scene_test(level=3, runtime="tensormap_and_ringbuffer")
class TestL3Group(SceneTestCase):
    CALLABLE = {
        "orchestration": run_dag,
        "callables": [
            {
                "name": "vector_kernel",                  # already required at L3
                "orchestration": {"source": "...", "function_name": "build_vec"},
                "incores": [{"func_id": 0, "source": "...", "core_type": "aiv"}],
            },
            {
                "name": "verify",                         # already required at L3
                "callable": verify_fn,
            },
        ],
    }
```

## Automatic Dump and Consumption

When `--enable-chip-swimlane` is used, SceneTest automatically:

1. Extracts the name mapping from `CALLABLE` via `_extract_name_map()`.
2. Writes `<output_prefix>/name_map_<ClassName_casename>.json`.
3. Passes the file to `swimlane_converter.py` via `--func-names`.

If no `"name"` fields are defined, SceneTest skips the mapping file.
The converter falls back to a function ID when available or `task` otherwise.
For A5 HBG Calendar L1/L2 Graph members, the template index in
`graph_instances` selects a table in `graph_kernel_ids`. The converter
uses the local task and logical slot to look up the function ID. With a
name map this gives labels such as `G0#0/t2 · QK` without `deps.json`.
Other tasks use `deps.json` to resolve IDs (see
[dfx/chip-swimlane-profiling.md §3.5](chip-swimlane-profiling.md#35-dependency-arrows-from-dep_gen)).

## Tool Usage

The `--func-names` flag is available on both visualization tools. It takes
precedence over `-k` (kernel_config.py). When neither option is specified,
`swimlane_converter` loads a Program trace's unique `name_map*.json` at an
L2 prefix with one recording or a verified L3 dispatch. Multiple name maps
or multiple recordings at one L2 prefix require an explicit `--func-names`
selection in single-file mode.

```bash
# Automatic (via SceneTest profiling)
pytest tests/st/... --platform a5onboard --enable-chip-swimlane

# The Host writes the name map at the call prefix.
PREFIX=outputs/TestPA_basic_20260416_151301
EXECUTION="$PREFIX/recording_0/execution_1"
python -m simpler_setup.tools.swimlane_converter \
    "$EXECUTION/chip_swimlane_records.json" \
    --func-names "$PREFIX/name_map_TestPA_basic.json"

# For HBG use "$PREFIX/deps.json". This example uses TMR.
DEPS="$EXECUTION/deps.json"
python -m simpler_setup.tools.deps_viewer \
    "$DEPS" \
    --func-names "$PREFIX/name_map_TestPA_basic.json"

python -m simpler_setup.tools.deps_viewer \
    "$DEPS" \
    --format html \
    --func-names "$PREFIX/name_map_TestPA_basic.json"
```

## File Layout

Each test case writes its diagnostic artifacts under
`CallConfig::output_prefix` (chosen by
`scene_test.py::_build_output_prefix` as
`outputs/<ClassName>_<case>_<YYYYMMDD_HHMMSS>/`). The Host map is shared by the
[execution directories](README.md#ascend-output-layout) below that prefix.

```text
outputs/TestPA_basic_20260416_151301/
  name_map_TestPA_basic.json         # name mapping (SceneTest)
  recording_0/execution_1/
    chip_swimlane_records.json       # perf data (runtime)
    merged_swimlane.json             # Perfetto trace (converter)
```
