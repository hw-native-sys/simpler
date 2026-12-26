# Writing New Tests

[Testing overview](../testing.md)

## New Scene Test

Omit `pipeline_depth`, `launch_depth` and `pending_run_depth` from scene
configs. The runtime determines admission for pytest and standalone runs.
For a serial control, wait for each handle before submitting the next run.

A cold-start L3 admission test can request a fresh Worker with
`@scene_test(level=3, runtime=..., automatic_admission=True)`.
This metadata isolates the test from previous resource use. Check
actual capacity, blocked callers, slot identities and launch markers to
establish which operations overlapped.

Create a `test_*.py` file using the `@scene_test` decorator:

```python
import torch
from simpler.task_interface import ArgDirection as D

from simpler_setup import SceneTestCase, TaskArgsBuilder, TensorArg, scene_test


@scene_test(level=2, runtime="tensormap_and_ringbuffer")
class TestMyKernel(SceneTestCase):
    CALLABLE = {
        "orchestration": {
            "source": "kernels/orchestration/my_orch.cpp",
            "function_name": "aicpu_orchestration_entry",
            "signature": [D.IN, D.OUT],
        },
        "incores": [
            {"func_id": 0, "source": "kernels/aiv/my_kernel.cpp", "core_type": "aiv"},
        ],
    }

    CASES = [
        {
            "name": "default",
            "platforms": ["a2a3sim", "a2a3"],
            "params": {},
        },
    ]

    def generate_args(self, params):
        return TaskArgsBuilder(
            TensorArg("x", torch.ones(1024, dtype=torch.float32)),
            TensorArg("y", torch.zeros(1024, dtype=torch.float32)),
        )

    def compute_golden(self, args, params):
        args.y[:] = args.x + 1

if __name__ == "__main__":
    SceneTestCase.run_module(__name__)
```

Run it:

```bash
# Via pytest (batch, ChipWorker reuse across tests)
pytest examples tests/st --platform a2a3sim

# Standalone (single case)
python test_my_kernel.py -p a2a3sim

# Prepare kernels and fault inputs before requesting hardware.
python -m simpler_setup.tools.scene_test_compile examples tests/st \
    -m "sdma and not sdma_fault" --platform a2a3 --exclude-level 4 --require-pto-isa
python -m simpler_setup.tools.scene_test_compile tests/st/aicore_op_timeout \
    -m sdma_fault --platform a2a3 --require-pto-isa

# Run the ordinary suite, SDMA demos and fault cases in separate hardware tasks.
pytest examples tests/st -m "not sdma and not sdma_fault" --platform a2a3 --exclude-level 4
pytest examples tests/st -m "sdma and not sdma_fault" --platform a2a3 --exclude-level 4 --device 4-5
pytest examples tests/st -m sdma_fault --platform a2a3 --device 4
```

Key fields:

- `level`: 2 = single ChipWorker, 3 = node-level Worker coordinating ChipWorkers and SubWorkers
- `CASES[].platforms`: which platforms each case supports (sim names end in "sim")
- `runtime`: which runtime to use
- `CALLABLE.orchestration.source` / `CALLABLE.incores[].source`: paths relative to the test file
- `CALLABLE.incores[].extra_include_dirs`: extra `-I` paths for that one kernel,
  on top of the runtime/platform includes every kernel already gets. Entries may
  be relative to the test file, or use `$VAR` — `$ASCEND_HOME_PATH/aarch64-linux/asc/include`
  keeps a CANN-linked kernel off machine-specific paths. They are resolved when
  the kernel is **compiled**, not when its module is imported, so a case that
  declares an SDK dependency is still collectable on sim/macOS runners that do
  not have that SDK. Paths that do not exist are dropped, letting one candidate
  list span SDK layouts; an unset variable raises, and so does a declared set
  where nothing survived (that means the SDK is missing). Used by
  [`qwen3_14b_decode`](../../examples/a2a3/tensormap_and_ringbuffer/qwen3_14b_decode/)
  for its CANN attention extern.
- `CASES[].config` is optional. The runtime selects the AICPU thread count.
- The framework owns the `config` namespace. Its keys are
  `runtime_env`, `device_count`, `num_sub_workers`, and `calendar_pgo_mode`.
  In A5 and A6 HBG tests with caching enabled, call `rt_set_outer_calendar_hash`
  once in the C++ entry. Cases sharing a Callable must use different buckets
  for incompatible task layouts, even when their names differ.
  The harness passes `runtime_env` to `Worker.init(runtime_env=...)`.
  Pytest and the standalone runner group cases by the ring capacities their
  runtime consumes.
  The ring fields are `ring_task_window`, `ring_heap`, and `ring_dep_pool`.
  TMR uses all four rings and accepts a scalar broadcast or four values
  per ring field.
  On A2/A3, A5, and A6, `host_build_graph` reads slot 0 of `ring_task_window`
  and `ring_heap`. The graph heap defaults to 256 MiB. Before the first run
  commits the pool, callers can measure demand with `Worker.probe_heap` and
  update capacity with `Worker.set_heap_capacity`. When a graph exceeds the
  configured capacity, use the probed or bind-diagnostic required byte count to
  size the heap for the largest graph sharing the Worker. Once committed, keep
  the capacity fixed across those cases and use a fresh Worker for a different
  capacity.
  WSE sizes its graph heap from the measured graph and ignores `ring_heap`.
  Unknown keys fail when the `@scene_test` class is imported instead of being
  silently ignored. Case-level extension keys outside `config` remain allowed.

## Kernels That Wait for Siblings (Mix, sync_start)

A Mix task's 1C2V and a sync_start cohort's blocks are co-residency
requirements: the subtasks are meant to be on cores at the same instant, and a
kernel that proves it does so by waiting for its siblings to arrive. Two rules
govern such a kernel, and they pull in opposite directions — **bound the wait
by time, but never decide the verdict by time.**

**Bound the wait by elapsed time, not by a poll count.** A poll costs a
different amount in the CPU-stub build than on silicon, and it costs more again
when the machine is busy, so a count calibrated while the case runs alone can
run out when it runs beside other work. What the case then reports is not its
own give-up value but a device op-execute timeout — the op is killed, and the
failure looks like a runtime hang rather than the missing rendezvous it is.
Convert a millisecond budget with the rate of the clock being read: nanoseconds
on the CPU stub, and the platform counter frequency on device:

```cpp
#ifdef PTO_CPUSTUB_HPP
constexpr uint64_t TICKS_PER_SECOND = 1'000'000'000u;
static uint64_t now_ticks() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}
#else
constexpr uint64_t TICKS_PER_SECOND = PLATFORM_PROF_SYS_CNT_FREQ;
static __aicore__ uint64_t now_ticks() { return get_sys_cnt(); }
#endif

constexpr uint64_t WAIT_MS = 2000;
const uint64_t deadline = WAIT_MS * (TICKS_PER_SECOND / 1000u);
const uint64_t started = now_ticks();
while (now_ticks() - started < deadline) { /* ... */ }
```

Note the host-side guard spelling. Select the stub path on
`#ifdef PTO_CPUSTUB_HPP`, which is how the kernels in this tree already do it —
**not** on `#ifndef dcci`. `dcci` is a *function* in both the CCE and
`cpu_stub.hpp` builds, so `#ifndef dcci` is unconditionally true and silently
compiles the whole cache-maintenance path out of the onboard build.

**Write a poison value when the wait expires** so the give-up is visible to
`compute_golden` (see [Output Validation](#output-validation)) rather than
only to someone reading a log. A value no correct run can produce — `-99.0` in
the existing cases — turns a missed rendezvous into a result mismatch naming
the lane.

**Do not judge co-residency by whether the wait expired.** That measures a race
against a wall clock, so the verdict moves with machine load: the same build can
report the defect when the case runs alone and report it fixed when the case
runs after the rest of the suite. Decide from the run's own record instead —
the `assert_cohorts_were_coresident` fixture in
`tests/st/a5/host_build_graph/conftest.py` reads `chip_swimlane_records.json`
and checks that each cohort's subtask intervals intersect (its latest start
precedes its earliest end). Load shifts where the intervals sit, never whether
they intersect. The bounded wait is what keeps a non-co-resident run from
hanging; the interval check is what decides whether it was co-resident.

That fixture is automatically available only below
`tests/st/a5/host_build_graph`. Tests elsewhere must register it in their own
test scope, for example by importing it into their local `conftest.py`:

```python
from tests.st.a5.host_build_graph.conftest import (
    assert_cohorts_were_coresident as assert_cohorts_were_coresident,
)
```

## Output Validation

By default every output tensor is compared against `compute_golden` with
`torch.allclose` at the class `RTOL` / `ATOL`. Two hooks cover the cases that
don't fit:

- **`CASES[].skip_golden`** (defaults to the class attribute `SKIP_GOLDEN`,
  itself `False`) — the case has no host-computable expected output and passes
  by running clean; `compute_golden` is never called for it. Use it when the
  output depends on a shape only the device knows, such as the SPMD grid width
  the runtime resolved. `--skip-golden` on the command line forces this on for
  every case (benchmark mode).
- **`compare_outputs(self, test_args, golden_args, output_names, params)`** —
  override to compare a subset of the outputs, apply a per-tensor tolerance, or
  derive the valid extent from the output itself (a task that writes one slot
  per SPMD block reports the grid width it actually ran with, and only that
  prefix is defined). Call `super().compare_outputs(...)` with the names you
  still want checked the default way.

Prefer a `compare_outputs` override to `skip_golden`: a self-describing output
still gets checked, whereas a skipped case only proves the run didn't crash.

## Case Selection and Manual Cases

`--case` is repeatable and accepts compound forms (useful when a test file declares multiple `SceneTestCase` classes):

| Form | Meaning |
| ---- | ------- |
| `--case Foo` | case named `Foo` in any class |
| `--case ClassA::Foo` | `Foo` in `ClassA` only |
| `--case ClassA::` | all cases in `ClassA` |
| `--case A::x --case B::y` | multiple selectors (repeatable) |

`--manual exclude` (default) skips `manual: True` cases and standalone tests
marked `@pytest.mark.manual`. A marked pytest scene method or parameter also
moves all of its cases on the specified platforms. When marks apply at multiple
levels, their platform lists are combined. `--manual include` runs manual and
ordinary tests together; `--manual only` runs only manual tests. The `only` filter applies to the
entire pytest session, so it also deselects ordinary standalone tests without a
`manual` marker. These compose orthogonally with `--case`: explicit selectors
still respect the manual filter — to run a manual case by name, pass
`--manual include`.

The separate `daily.yml` workflow runs the full corpus with `--manual include`
once per day on A2/A3 and A5, simulation and onboard. Mark a whole standalone
pytest test with `@pytest.mark.manual`; mark only one case in a `SceneTestCase`
by setting `"manual": True` on that `CASES` entry. The main Per-PR scene sweep
excludes those tests, while Daily runs them together with the regular corpus.
Dedicated DFX steps are the exception: they use `--manual include` in normal
Per-PR and Daily jobs, so marking a case under their target path removes only
its duplicate main-sweep execution. A caller selecting `--manual only` keeps
that mode in the DFX steps. The A2/A3 `network1` cases run in the same Daily
workflow through their existing two-machine job. Qwen golden checks and
DeepSeek smokes for both A2/A3 runtimes run Per-PR in their own parallel job
(`st-model-onboard-a2a3`, `--manual only` over the four model directories).
Their manual markers exclude them from the main Per-PR sweep; Daily retains
them in its full onboard sweep without a separate model job.

To move only selected platforms, pass the platform list to the same marker:
use `@pytest.mark.manual(["a2a3sim", "a5sim"])` (or the equivalent
`@pytest.mark.manual(platforms=["a2a3sim", "a5sim"])`) for a standalone test,
or `"manual": ["a2a3sim", "a5sim"]` for a scene-test case. Do not mix the two
standalone marker forms. An onboard execution remains in the default Per-PR
sweep only when that case also declares the corresponding onboard platform;
otherwise the selected architecture becomes Daily-only.

## Selecting tests and transports by hardware

Keep `platforms` and `manual` for static selection. For local pytest cases,
put `@pytest.mark.requires_capability("host_urma_read")` on the function,
class, method or individual `pytest.param` that needs it. Use exactly one
framework fixture, either `st_device_ids` or the default `st_worker`.
The default `SceneTestCase.test_run` inherits class markers. A class marker
applies to the entire pytest item, including all its matching `CASES`.
Keep controls that need different capabilities in separate items.

The default L2 fixture checks its device before initialization and checks
the actual pooled device again on reuse. L3 checks every allocated device
before choosing the transport and creating the Worker. For an explicit
`a3_fabric` requirement, A2 skips the item. An unmarked L3 scene using
`mpi_platforms=("a3",)` still selects mailbox on A2. Custom fixtures that
replace the framework allocation and remote Network1 devices are outside
this marker's scope.

Mark Direct MPI parameters with `direct_mpi`. Add `requires_capability("a3_fabric")`
only when the transfer needs A3 Fabric. For example, `local-mte-mpi` in
`test_a3_host_source_domain.py` uses Direct MPI without Fabric and must run on A2.
For local A5 Fabric Device domains, use `requires_capability("a5_fabric")`.
The probe checks that all allocated devices report the same valid superpod
ID. A failed ACL query fails the test. Do not apply a local capability
marker to Network1 cases with remote devices.
Keep independent native RDMA cases required and leave mailbox controls unmarked.

| Allocation | Explicit Fabric requirement | L3 scene with `mpi_platforms=("a3",)` | Host-source peer reads |
| ---------- | --------------------------- | ------------------------------------- | ---------------------- |
| A2 (`a2a3`) | Skip the marked parameter | Mailbox | Keep independent local MTE cases |
| A3 (`a2a3`) | Run | Direct MPI on Linux | Keep independent local MTE cases |
| A5 PR, typically PCIe | — | — | Run MTE, skip Host URMA on PCIe |
| A5 DT, typically UB | — | — | Run MTE and Host URMA on UB |

Use `requires_capability("host_sdma_mapping")` for a transfer that needs Host
SDMA on A2/A3. The framework queries `aclrtHostMemMapCapabilities` with
`ACL_RT_HAC_TYPE_SDMA` on every allocated device, independently of Fabric.
All devices must return 1. A 0 skips the transfer only if every query succeeded.
Leave the Host-domain rejection check active so it can verify unsupported mappings.

With `--environment-receipts`, the parent prints `HARDWARE_PROBE` lines from
each case's JUnit properties, including setup skips. For example,
`host_sdma_mapping={"4": 0, "7": 1}` pairs each allocated device ID with its
result. Fabric checks, including automatic L3 transport selection on
`mpi_platforms=("a3",)`, report `device_family`. Host URMA checks report
`host_link` for each allocated A5 device.
Use the node ID and outcome to distinguish a skipped transfer from a passing
rejection check. These diagnostics do not grant coverage exemptions.

The A5 decision follows the actual Host–Device links. HCCS also runs,
with transfer verification on hardware still pending. A5 Device-only URMA
and Host MTE need no Host URMA read requirement.

The framework projects the requirement into one platform-scoped
`coverage_skip` during collection. Collection and precompilation never
query ACL. After allocation, isolated processes identify every local device.
Any A2 or PCIe member rules out the corresponding transfer. An unknown model,
unknown link, failed query or execution failure is an error. A setup skip
does not count as an executed case. L4 local SDMA uses `fabric_export`
for its distinct coverage reason. Network1 requires a qualified A3 pair.
A local probe cannot certify the peer, so the two-host tests must run
without a local capability skip.

For L3 scenes that can run with either backend, use `mpi_platforms` without
a skip mark. The `a2a3` entry selects MPI across both families and `a3`
selects MPI only with Fabric. Add `a2a3sim` for Linux simulation. The
framework checks initialized chip endpoints and reports `l2_transport`.
For multi-device scripts the parent prints the verified backend with the
case name and the devices used by its Worker.
A mailbox result provides no Direct MPI evidence.

## Sharing an Example Between examples/ and tests/st/

If similar coverage exists in both `examples/` and `tests/st/`, collapse it into a single `test_*.py`: small cases get `platforms: ["a2a3sim", "a2a3"]`; large benchmark cases get `platforms: ["a2a3"], "manual": True`.
