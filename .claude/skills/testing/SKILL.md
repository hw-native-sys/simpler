---
name: testing
description: Testing guide and pre-commit testing strategy for simpler. Use when running tests, adding tests, or deciding what to test before committing.
---

# Testing

To add a capability or fix a defect test-first, read [tdd](references/tdd.md)
before writing the test. It covers seams, the red-green loop, anti-patterns and
mocking boundaries; the sections below still decide which suite and platform to
run.

## Test Types

1. **Python unit tests (ut-py)** (`tests/ut/py/`) select common and platform-specific CPU cases with `--ut-arches`. SDK-only and device cases use `requires_toolkit` or `requires_hardware` with an explicit onboard `platforms` marker.
2. **C++ unit tests (ut-cpp)** (`tests/ut/cpp/`) use CTest architecture labels and separate execution labels for CPU, toolkit and device cases.
3. **Scene tests** (`examples/{arch}/*/`, `tests/st/{arch}/*/`) use pytest for both `@scene_test` classes and standalone functions. Direct `python test_*.py` execution only runs classes with a script entry point. Simulation runs on Linux and macOS. Hardware requires CANN and an Ascend device.

## Running Tests

Follow the [shared submission rules](../../rules/running-onboard.md#required-before-submission)
before submitting through `task-submit`. Collect and build tests outside the
device allocation. Follow the shared rules for development runs and CI batching.

**Important**: Always read `.github/workflows/ci.yml` first for the current
`--pto-session-timeout` values. Quarantines are marker-based, so mirror the
a2a3 sweep with `-m "not sdma and not sdma_fault" --exclude-level 4` rather than
copying a path list. PTO-ISA reproducibility comes from the repo-root `pto_isa.pin`.

**A2/A3 CI uses three passes.** Follow the ordinary sweep with the SDMA
tests and then the AICore fault cases. A5 keeps SDMA tests in its sweep
below level 4 on both x86_64 and ARM64.

| Marker | Tests | CI behavior |
| ------ | ----- | ----------- |
| `@pytest.mark.manual` / `CASES[*]["manual"]` | Standalone pytest tests / individual scene-test cases; optionally scoped to a platform list | Per-PR main sweep: excluded by default on the selected platforms; dedicated DFX steps: included; `daily.yml`: full sweep with `--manual include` |
| `@pytest.mark.sdma` | Prefetch and SDMA communication tests | a2a3: `-m "sdma and not sdma_fault" --exclude-level 4` in a separate task. A5 includes eligible cases in the sweep. |
| `@pytest.mark.sdma_fault` | A2/A3 TMR hang and trap, each with an idle workspace or after prefetch | `-m sdma_fault` in a separate one-device task, even when also marked `sdma` |

On A2/A3 and A5, each onboard L2 Worker that owns its program context
[prepares a local SDMA workspace](../../../docs/comm-domain.md#sdma-workspace-and-peer-access) during init.
The `sdma` marker selects tests. It does not control workspace provisioning,
pytest sorting or L2 Worker reuse. Keep fault injection separate because an
AICore fault can poison the device and force a reset. See the
[historical teardown investigation](../../../docs/investigations/2026-07-a2a3-sdma-fault-teardown.md)
for issue #1425.

When an onboard test fails, **run it alone before calling it a regression**.
If an SDMA test fails only in a group, check earlier cases for shared Worker
state and device errors. Reordering tests can hide these failures.

### SDMA and AICore fault preparation

Before requesting devices, use the same checkout and environment as pytest.
Match the pytest paths and selectors, including `--runtime` and `--manual`.
The A5 sweep includes [CMO prefetch](../../../docs/comm-domain.md#a5-local-l2-prefetch).
Its pytest preparation callback builds kernels and writes the device inputs.

```bash
python -m simpler_setup.tools.scene_test_compile examples tests/st \
    --platform a5 --exclude-level 4 --require-pto-isa
```

For the A2/A3 SDMA group, prepare the selected L2/L3 scene classes,
including each runtime's own prefetch callable.

```bash
python -m simpler_setup.tools.scene_test_compile examples tests/st \
    --platform a2a3 -m "sdma and not sdma_fault" --exclude-level 4 --require-pto-isa
```

For A2/A3 `sdma_fault`, prepare the hang, trap and TMR prefetch callables and
`build/aicore_op_timeout/prefetch.pt`. Skip this step for `host_build_graph`.

```bash
python -m simpler_setup.tools.scene_test_compile tests/st/aicore_op_timeout \
    --platform a2a3 -m sdma_fault --require-pto-isa
```

For the manual A5 TMR hang case only, include `--manual include` in both
preparation and pytest.

```bash
python -m simpler_setup.tools.scene_test_compile tests/st/aicore_op_timeout \
    --platform a5 --manual include --require-pto-isa
```

The [fault tests](../../../tests/st/aicore_op_timeout/test_aicore_op_timeout.py)
load cached callables only. Plain `pytest --collect-only` does not run their
preparation callback. If preparation fails, resolve it before acquiring a device.

### Runtime rebuild decision

Before running tests, determine whether runtime binaries need recompilation:

| What changed | Rebuild needed? | How |
| ------------ | --------------- | --- |
| Runtime/platform C++ (`src/{arch}/runtime/`, `src/{arch}/platform/`) | Yes | Re-run `pip install --no-build-isolation -e .` (incremental via `build/cache/`) |
| Nanobind bindings (`python/bindings/`) | Yes | Re-run `pip install -e .` |
| Python-only code, examples, kernels | No | Re-run the test. For affected AICore fault tests, repeat [cache preparation](#sdma-and-aicore-fault-preparation) first. |

In CI, `pip install .` pre-builds all runtimes before tests run.

```bash
# Python unit tests (no hardware)
pytest tests/ut -m 'not requires_hardware and not requires_toolkit'

# C++ unit tests (no hardware)
cmake -B tests/ut/cpp/build -S tests/ut/cpp && cmake --build tests/ut/cpp/build
ctest --test-dir tests/ut/cpp/build -L '^no_hardware$' --output-on-failure

# All simulation scene tests (extract --pto-session-timeout from ci.yml)
pytest examples tests/st --platform a2a3sim \
    --pto-session-timeout <timeout>

# Single runtime
pytest examples tests/st --platform a2a3sim --runtime host_build_graph

# Single example (pytest, uses pre-built binaries)
pytest tests/st/a2a3/host_build_graph/vector_example --platform a2a3sim --manual include

# Single example (standalone; re-run `pip install --no-build-isolation -e .` first if runtime C++ changed)
python tests/st/a2a3/host_build_graph/vector_example/test_vector_example.py \
    -p a2a3sim --manual include
```

For hardware, collect matching cases with the CI filters above and
`pytest --collect-only` outside the queue. Submit each selected pytest node
ID in a separate allocation. Select each hardware C++ case by its exact
CTest name with `-R '^test_name$'`. On shared hosts, run the architecture
precheck and that case in the same allocation.

## Pre-Commit Testing Strategy

When changed files require testing (C++, Python, or CMake), follow these steps to decide **what** to test and **how**.

### Step 1 — Platform Availability and Detection

```bash
command -v npu-smi &>/dev/null
```

| Result | Platforms to test |
| ------ | ----------------- |
| Found | `<arch>sim` (simulation) **and** `<arch>` (hardware) |
| Not found | Simulation only (default `a2a3sim`) |

**When `npu-smi` is found**, detect the platform by parsing chip name from `npu-smi info` output. If that call fails, retry it as `task-submit --run "npu-smi info"` — some shared hosts restrict DCMI to root — and judge by exit status, not by whether output appeared (see [running-onboard.md](../../rules/running-onboard.md#why)):

| Chip name contains | Platform |
| ------------------ | -------- |
| `910B` or `910C` | `a2a3` (sim: `a2a3sim`) |
| `950` | `a5` (sim: `a5sim`) |

Use the detected platform for all subsequent `--platform` flags.

Two different failures hide behind an empty chip name, and only one of them is safe to guess past:

- **Both the bare call and the `task-submit` retry exited non-zero** — the silicon was never identified. `command -v npu-smi` above only proves the binary exists, so this is the state on a DCMI-restricted host with no `task-submit`. Report the error and test **simulation only**; do not guess a hardware platform.
- **The query succeeded but the chip name matches no row** — genuinely unrecognized silicon. Warn and default to `a2a3`.

Guessing `a2a3` in the first case runs hardware tests against silicon nobody has identified, which is the `--platform` mismatch that [onboard-arch-precheck](../onboard-arch-precheck/SKILL.md) exists to refuse.

### Step 2 — Test Scope

Run `git diff --name-only` (or `git diff --cached --name-only` for staged changes) and match the **first** applicable rule.
Use the command patterns to select the scope. For hardware, collect the
matching cases first and submit them individually.

| Changed paths | Scope | Command pattern |
| ------------- | ----- | --------------- |
| `src/{arch}/platform/*` | Full (all runtimes) | `pytest examples tests/st --platform <platform>` |
| `src/{arch}/runtime/<rt>/*` | Single runtime | `pytest examples tests/st --platform <platform> --runtime <rt>` |
| `examples/{arch}/<rt>/<ex>/*` | Single example | `python <ex>/test_*.py -p <platform>` (or `pytest <ex> --platform <platform>`) |
| `tests/ut/*` (Python) | Python UT only | `pytest tests/ut` (add `--platform <platform>` on a device runner) |
| `tests/ut/cpp/*` | C++ UT only | `cmake -B tests/ut/cpp/build -S tests/ut/cpp && cmake --build tests/ut/cpp/build && ctest --test-dir tests/ut/cpp/build -LE requires_hardware` |
| Mixed (spans multiple categories) | Escalate to the **widest** matching scope | — |

> **Note on runtime C++ changes**: When changed paths include `src/{arch}/runtime/` or `src/{arch}/platform/`, re-run `pip install --no-build-isolation -e .` before testing to rebuild the runtime binaries in `build/lib/` (incremental via `build/cache/`). There is no rebuild-on-import — `editable.rebuild = false`.

### Step 3 — Parallel Strategy

Parallelism is handled by the `#591` scheduler (`simpler_setup/parallel_scheduler.py`) based on `--device` and `--max-parallel`:

**Simulation (`a2a3sim`)**: `--max-parallel auto` = `min(nproc, len(--device))`. Pass `--device 0-15` for a big virtual pool; `auto` caps in-flight at the CPU count. Override with `--max-parallel N` on CPU-constrained runners.

**Hardware**: Let `task-submit` schedule independent one-case jobs. Use the
device IDs assigned to each job.

### Step 4 — Device Detection (hardware only)

Inspect the queue with `task-submit --list`. Request only the number of
devices required by the case with `--device auto --device-num N`.
For same-card comparisons, request the previously assigned device in each
submission.

### Decision Tree

```text
git diff --name-only
  │
  ├─ Only docs/config? ──→ SKIP tests
  │
  └─ Code changed?
       │
       ├─ Determine SCOPE (Step 2)
       │    ├─ platform   → full (pytest --platform ...)
       │    ├─ runtime    → single runtime (--runtime ...)
       │    └─ example    → single example (standalone test_*.py or pytest <ex>)
       │
       ├─ Runtime C++ changed (src/{arch}/)? ──→ pip install --no-build-isolation -e . first
       │
       └─ npu-smi found?
            ├─ Yes → sim + hardware (submit each case)
            └─ No  → sim only
```

## Adding a New Scene Test

1. Create a directory under the appropriate arch and runtime:
   - Examples: `examples/{arch}/<runtime>/<name>/`
   - Device-only scene tests: `tests/st/{arch}/<runtime>/<name>/`
2. Add `test_<name>.py` with a `@scene_test`-decorated class (see [writing scene tests](../../../docs/testing/writing-tests.md#new-scene-test) for the full template: `CALLABLE`, `CASES`, `generate_args`, `compute_golden`). End with `if __name__ == "__main__": SceneTestCase.run_module(__name__)` so the file runs standalone.
3. The runtime determines the AICPU thread count. The framework rejects unknown `CASES[*]["config"]` keys at import time. The accepted keys are `runtime_env`, `device_count`, `num_sub_workers`, and `calendar_pgo_mode`. Each cached A5/A6 HBG orchestration calls `rt_set_outer_calendar_hash` once per bind. The harness groups cases by the [ring capacities and CMO request](../../../docs/testing/writing-tests.md#new-scene-test) in `runtime_env` and passes the settings to `Worker.init`. For A2/A3 and A5 `host_build_graph` cases that exceed the default heap, follow the [per-Worker heap sizing guidance](../../../docs/testing/writing-tests.md).
4. Add kernel source files under `kernels/aic/`, `kernels/aiv/`, and/or `kernels/orchestration/` — referenced by `CALLABLE["orchestration"]["source"]` / `CALLABLE["incores"][*]["source"]` as paths relative to the test file.
5. Pytest auto-discovers any `test_*.py` under `examples/` and `tests/st/`; no registration needed.
6. If a kernel waits for its siblings — a Mix task's 1C2V, or a sync_start cohort's blocks — **bound the wait by elapsed time, not by a poll count**, and write a poison value when it expires. A poll costs a different amount in the CPU-stub build than on silicon and more again when the machine is busy, so a count calibrated on a quiet box runs out beside other work and the case dies as a killed op instead of reporting its own give-up. Use the clock's matching tick rate: `1'000'000'000` ticks/s for the stub's nanosecond clock and `PLATFORM_PROF_SYS_CNT_FREQ` on device. Select the stub clock on `#ifdef PTO_CPUSTUB_HPP` — never on `#ifndef dcci`, which is unconditionally true and compiles the onboard cache maintenance away. Conversely, **do not decide co-residency from whether the wait expired**: use the `assert_cohorts_were_coresident` fixture, which judges interval intersection from the swimlane record. See [kernels that wait for siblings](../../../docs/testing/writing-tests.md#kernels-that-wait-for-siblings-mix-sync_start).

`assert_cohorts_were_coresident` is discovered automatically only under
`tests/st/a5/host_build_graph`. Tests outside that subtree must expose the
fixture in their own test module or local `conftest.py`, for example:

```python
from tests.st.a5.host_build_graph.conftest import (
    assert_cohorts_were_coresident as assert_cohorts_were_coresident,
)
```

## Related Skills

- **`git-commit`** — Complete commit workflow (runs testing as a prerequisite)
