# CI Pipeline

## Overview

The CI pipeline maps test categories (st, ut-py, ut-cpp) × hardware tiers to GitHub Actions jobs. See [testing.md](testing.md) for full test organization and hardware classification.

Design principles:

1. **Share setup by runner** — Python and C++ UT share the appropriate CPU or SDK-enabled host. SDK-only checks run outside the device allocation.
2. **Runner matches hardware tier** — no-hardware PR jobs run on `[self-hosted, cpu]`, with Ubuntu/macOS coverage in Daily; platform-specific tests run on self-hosted runners with the matching label (`a2a3`, `a5`).
3. **Select architecture and execution requirements independently** — CPU and SDK UT use `--ut-arches`. Device UT use `requires_hardware` with the matching `--platform`. CTest targets carry both architecture and execution labels.
4. **sim = no hardware** — `a2a3sim`/`a5sim`/`wsesim` PR jobs run on the self-hosted CPU pool alongside unit tests.
5. **Skip irrelevant platforms, and irrelevant suites** — `detect-changes` gates `st-sim-*` and `st-onboard-*` by platform, so a PR confined to one of A2/A3, A5 or WSE skips the other platforms' scene-test runs. The packaged offline tools under `simpler_setup/tools/wse/` belong to WSE. The shared swimlane converter still selects all platforms. The CPU `ut` job covers shared contracts on every platform. WSE-only changes skip both hardware UT jobs. Changes confined to `tests/st/` or `examples/` skip UT unless a unit test uses the changed files. The A5 HBG workspace CPU test includes the [full-width prefetch kernel](../examples/a5/host_build_graph/prefetch_full_width/kernels/aiv/kernel_prefetch_copy.cpp). The A5 CPU failure tests import the [resident failure scene](../tests/st/a5/host_build_graph/resident_failure/test_resident_failure.py). Changing either file alone selects A5 scene and CPU tests without requiring hardware or SDK unit tests. Changes confined to `tests/ut/` or `tools/` skip scene tests, except that the shared MPI setup inputs
   `tools/ci/direct-mpi-requirements.txt` and `tools/ci/verify_direct_mpi.py` select both suites. Changes to shared infrastructure such as the root `conftest.py`, `pyproject.toml`, `simpler_setup/` or `tests/lint/` select both suites.
6. **Non-code PRs automatically run pre-commit and docs, and nothing else** — `detect-changes` sets `non_code_only` when *no* changed file falls outside the `NON_CODE` set. Skipping the UT jobs is riskless there because nothing in that set can change what the code does, and each member already has its own gate: markdownlint inside `pre-commit` reads the markdown, `docs.yml` (unconditional on every PR) builds the site with `--strict`, and `pre-commit` itself is ungated so a `.pre-commit-config.yaml` change is fully exercised by it.

The A5 UT runner starts when `ut_sdk_a5` or `ut_hardware_a5` is true.
A change to an A5 CPU-only UT selects the common and A5 CPU suites. A5 framework and onboard scene tests
run when both `a5_changed` and `st_affected` are true. Affected PRs run the
DFX smokes on A5 simulation. Daily also runs the DFX smokes on A5 hardware.
A5 simulation, CPU tests and profiling remain automatic under their existing
change gates. Daily retains its A5 jobs. A2/A3 multi-machine Network1 validation
runs in Daily and on demand with `/run a3-network1`.

A5 hardware UT builds its test kernels, fixtures and native probes on the host.
Before requesting devices, it reloads every required callable from disk. A missing or
invalid cache entry fails preparation and skips the hardware step.
The host runs the execution-contract and PMU metadata probes with the CANN SDK driver stub.
Probe failures fail the job. Hardware UT still runs when its fixtures built successfully.
One four-card allocation runs the remaining resource-scheduled cases and then the single-card
cases with four pytest workers. Daily calls the same `ut-a5` job with only `include_cann_examples` enabled.
It builds the examples on the host and runs their smoke scripts on four cards.

Each hardware UT or CANN smoke task can execute for up to 30 minutes
after device allocation. See [Single-host NPU timeouts](#single-host-npu-timeouts).

Two Python hardware UTs run only as manual diagnostics on A5:

- `test_two_rank_comm_lifecycle` can time out during barrier stream synchronization
  ([#3232](https://github.com/hw-native-sys/simpler/issues/3232)).
- `test_two_rank_allocate_release_round_trip` can fail on the first domain
  allocation with [peer MapMem error 507899](https://github.com/hw-native-sys/simpler/actions/runs/49453246809/job/152232897988)
  in both HBG and TMR.

Use `--manual only` or `--manual include` to select these tests on A5.
A2/A3 retains automatic coverage.

## Full Job Matrix

The matrix covers automatic PR CI, on-demand PR commands and Daily.

| Category | CPU (no hardware) | a2a3 runner | a5 runner |
| -------- | ----------------- | ----------- | --------- |
| **ut** | `ut` (py + cpp) | `ut-a2a3` (py + cpp) | `ut-a5` (py + SDK cpp) |
| **st** | `st-sim-a2a3`, `st-sim-a5`, `st-sim-wse` | `st-onboard-a2a3`, `st-network1-onboard-a2a3` (Daily or `/run a3-network1`), `st-model-onboard-a2a3`, `st-framework-a2a3` | `st-onboard-a5`, `st-framework-a5`, `st-model-onboard-a5` |

## Single-host NPU timeouts

On a shared host, one runner can prepare tests while another uses the devices.
UT, scene, framework and model jobs limit each host step independently.
Checkout, cache restore, checks and uploads each have 10 minutes, environment
setup has 15, host Python tests, fixtures and probes have 20, and builds
(including the combined SDK C++ build and test step) have 30.

Each submission gets its own device queue wait (`queue_timeout_seconds`).
Runners need a version of `task-submit` that stops counting `--timeout` at
allocation. Each job logs the client revision before submitting work. If the
revision is unavailable, check `task-submit --help` on the runner to confirm
that only pending tasks count toward the queue timeout.

All limits below are in minutes. Each `task-submit` call starts a new queue
timer. After allocation, `--max-time` limits execution and pytest applies its
own session timeout within that limit. The submitting step has no additional
step timeout. A dash means no separate pytest session limit.

| Workflow | Device task | Queue | Execution | pytest session |
| -------- | ----------- | ----: | --------: | -------------: |
| Per-PR | A2/A3 and A5 hardware UT, A2/A3 CANN smoke | 120 | 30 | — |
| Per-PR | A2/A3 and A5 main scene sweep or native capture, A2/A3 model | 120 | 30 | 20 |
| Per-PR | A5 model | 120 | 30 | 25 |
| Per-PR | A2/A3 and A5 framework | 120 | 20 | — |
| Per-PR | A2/A3 SDMA and SDMA fault recovery | 120 | 30 | 10 |
| Daily | A5 CANN smoke | 180 | 30 | — |
| Daily | A2/A3 and A5 main scene sweep and framework, A5 model | 180 | 150 | 120 |
| Daily | A2/A3 SDMA and SDMA fault recovery, A2/A3 and A5 DFX smokes | 180 | 30 | 10 |

GitHub Actions still applies its [default 360-minute job limit](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#jobsjob_idtimeout-minutes).
It counts all steps and queue waits, so several long waits can still exhaust it.
Two-machine Network1 uses a separate shared deadline.

Daily also runs [vLLM eager integration](#vllm-eager-integration-a2a3)
on A2/A3 through `_st-vllm-eager-a2a3.yml` when model inputs are configured.

## GitHub Actions Jobs

`ci.yml` and `daily.yml` define
triggers, `needs:`, gate `if:` expressions, runner/setup inputs, and matrix
shape. The executable job bodies live in reusable workflows:
`_detect-changes.yml`, `_pre-commit.yml`, `_ut-no-hardware.yml`,
`_packaging.yml`, `_profiling-flags-smoke.yml`, `_st-sim-a2a3.yml`,
`_st-sim-a5.yml`, `_st-sim-wse.yml`, `_ut-npu-a2a3.yml`, `_ut-npu-a5.yml`,
`_st-npu-a2a3.yml`, `_st-npu-a5.yml`, `_st-network1.yml`,
`_st-model-a2a3.yml`, `_st-model-a5.yml`, and `_st-framework.yml`. The simulation,
ordinary onboard, and NPU unit-test bodies are split by architecture so each
job renders only its own steps. The framework environment shares `_st-framework.yml`;
callers supply matching `platform` and `runs_on` inputs. Shared step scaffolding
that is safe to run after checkout lives in composite actions under `.github/actions/`
(`apt-install`, `cache-ccache`, `cache-pip`, `run-onboard-dfx-smokes`,
`setup-framework`, `setup-gcc-15`, `setup-python`, `setup-venv`,
`upload-diagnostics`, and the three `network1-*` actions).
Optional onboard, Network1, and framework diagnostic uploads use the local
`upload-diagnostics` composite action. Its definition is fetched from the
workflow's `github.workflow_sha` into `.ci-support` at retention time, so an
older tested PR head need not contain the action. The tested checkout stays
at its admitted revision. Both helper checkout and upload retain
`continue-on-error: true`; upload runs only when helper checkout succeeds.
The runner loads the remote uploader when the final retention step runs,
rather than during job initialization. The action appends a fixed build-product
exclusion list after the caller's paths —
`objects/`, `CMakeFiles/`, `*.o`, `*.so`, `*.a`, `*.pyc`,
`__pycache__/` and ninja state. An artifact therefore keeps logs, results,
plans, capture manifests and their raw payloads, while excluding build products
compiled in the test's working directory. Payload bytes belong to the captured
execution and cannot be reconstructed from source; A5 args dumps retain both
`args_dump.json` and `args.bin` for replay.
`cache-pip` resolves its cache path with `python -m pip cache dir`, including
the macOS `~/Library/Caches/pip` default and any pip cache-directory override.
`setup-gcc-15` accepts a complete, pre-provisioned GCC 15 toolchain on any
Linux runner; automatic installation of missing Linux tools is Ubuntu-only,
while macOS installation uses Homebrew. `_packaging.yml` deliberately retains
its separate compiler setup: Linux packaging accepts the platform compiler and
also installs ccache, while its macOS fallback is outside the shared action's
strict GCC 15 contract. Only the compiler is required there — ninja comes from
PyPI with the venv, and both the workflow and `tools/verify_packaging.sh` run
without ccache — so a package manager that cannot serve ccache emits a warning
and the job continues. The packaging matrix preserves any explicit `CC`/`CXX`
selection and resolves its required `gcc`/`g++` pair once when neither is set,
so every install mode and its nested runtime builds use one compiler identity.
The job logs the default pair's resolved paths and compiler versions, and
reports an explicit runner-provisioning error if that pair is absent.
`apt-install` gives every apt operation a wall-clock
bound and attempts to repair an interrupted dpkg transaction before another apt
operation can run. It uses the runner's existing package indexes by default, avoiding a
full mirror refresh for ordinary CI dependencies. `setup-gcc-15` is the one
exception: after installing its pinned Toolchain PPA source, it refreshes only
that `.sources` file, retrying a failed refresh once with a 60-second bound per
attempt. This source-file refresh treats transient download errors as failed
attempts so they use the retry budget. It disables list cleanup, preserving the runner's
Ubuntu indexes for the following install. A failed refresh is a warning; the
required package install, bounded at four minutes and retried once for this
PPA workload, decides whether the job can continue. An install from cached
indexes that fails receives one bounded system-refresh retry. The acquire
timeouts remain a per-connection safeguard, not a wall-clock guarantee.

A2/A3 onboard builds use the pinned PTO-ISA headers for RDMA declarations
and the installed CANN libraries for communication.

```text
PullRequest
  ├── pre-commit             (self-hosted CPU)
  ├── packaging-matrix       (self-hosted CPU, Python ≥3.10)          — [needs !examples_only && !tests_only]
  ├── profiling-flags-smoke  (self-hosted CPU)         — (a2a3_changed || a5_changed) && !examples_only && !tests_only
  ├── ut                     (self-hosted CPU, Python ≥3.10)          — Python + C++ UT, no hardware [needs ut_affected]
  ├── detect-changes         (reusable; self-hosted CPU in ci.yml) — outputs non_code_only, {a2a3,a5,wse}_changed, {st,ut}_affected, examples_only, tests_only
  ├── st-sim-a2a3            (self-hosted CPU)          — a2a3_changed && st_affected
  ├── st-sim-a5              (self-hosted CPU)          — a5_changed && st_affected
  ├── st-sim-wse             (self-hosted CPU)          — wse_changed && st_affected
  ├── ut-a2a3                (a2a3 self-hosted)       — ut_sdk_a2a3 or ut_hardware_a2a3
  ├── ut-a5                  (a5 self-hosted)         — ut_sdk_a5 or ut_hardware_a5
  ├── st-onboard-a2a3        (a2a3 self-hosted)      — a2a3_changed && st_affected
  ├── st-onboard-a5          (a5 self-hosted)        — a5_changed && st_affected
  ├── st-framework-a2a3 (a2a3 self-hosted)     — a2a3_changed && st_affected
  ├── st-framework-a5   (a5 self-hosted)       — a5_changed && st_affected
  ├── st-model-onboard-a2a3       (a2a3 self-hosted)      — a2a3_changed && st_affected
  └── st-model-onboard-a5         (a5 self-hosted)        — a5_changed && st_affected

Maintainer/admin PR comment /run a3-network1
  └── CI Command → CI A3 Network1 → st-network1-onboard-a2a3 (two machines)

      CI Command Status / CI Command Progress (hosted)        — aggregate and suite visibility
```

| Job | Runner | What it runs |
| --- | ------ | ------------ |
| `ut` | self-hosted CPU, Python ≥3.10 | Common no-hardware cases plus Python and C++ cases for `ut_arches`. |
| `st-sim-a2a3` | self-hosted CPU | `pytest examples tests/st --platform a2a3sim` |
| `st-sim-a5` | self-hosted CPU | `pytest examples tests/st --platform a5sim` |
| [`st-sim-wse`](../src/wse/docs/README.md#build-and-test) | self-hosted CPU | `pytest examples tests/st --platform wsesim` |
| `ut-a2a3` | a2a3 self-hosted | SDK-only pytest and CTest run on the host. Device UT and CANN example smokes use the device queue. |
| `st-onboard-a2a3` | a2a3 self-hosted | `pytest examples tests/st -m "not sdma and not sdma_fault" --platform a2a3 --exclude-level 4 --device ...`, then separate SDMA-demo and `sdma_fault` device tasks. The sweep excludes the TMR and HBG RDMA cases. Daily adds the onboard DFX smokes. |
| `st-framework-a2a3` | a2a3 self-hosted | `pytest examples tests/st --platform a2a3 --test-environment torch_npu --manual exclude --require-pto-isa --device ... --max-parallel 4 -p no:xdist` in one exclusive four-device task, then verify plan/JUnit |
| `ut-a5` | a5 self-hosted | SDK-only pytest and CTest run on the host. Device UT runs on four allocated cards. |
| `st-onboard-a5` | a5 self-hosted | SDMA+URMA+RDMA build and `pytest examples tests/st --platform a5 --exclude-level 4 --device ...`, including SDMA and one URMA GET smoke but excluding the RDMA demo. Daily adds the other active URMA tests and onboard DFX smokes. |
| `st-framework-a5` | a5 self-hosted | `pytest examples tests/st --platform a5 --test-environment torch_npu --manual exclude --require-pto-isa --device ... --max-parallel 4 -p no:xdist` in one exclusive four-device task, then verify plan/JUnit |
| `st-network1-onboard-a2a3` (Daily or `/run a3-network1`) | a pair of `a2a3pod` machines | `pytest examples tests/st --level 4 --platform a2a3 --device ... --max-parallel 1 --require-direct-mpi` across two hosts |
| `st-model-onboard-a5` | a5 self-hosted | Run the two-card EP2 DSpark K5 HBG smoke in Per-PR and the golden comparison in Daily. |
| `st-model-onboard-a2a3` | a2a3 self-hosted | Qwen3-14B golden checks and DeepSeek V4 Flash smokes for both runtimes, selected with `--manual only` and scheduled across four devices, in parallel with `st-onboard-a2a3` in Per-PR |

### Job phase contract

Every reusable job body has the same three phases in the same order:
**preparation → run → post-run**. Two templates cover every job, and
`tests/ut/py/test_job_phases.py` reads the workflow files and fails when a
job drifts from them — the step names below are the contract.

CPU template (jobs whose runner is the CPU pool):

```text
Checkout target
[Validate manual mode]
[Checkout Python setup action → Set up Python]   (hosted variant)
Verify Python >= 3.10
Set up C++ compiler            (setup_variant: github)
Verify provisioned toolchain   (setup_variant: self-cpu)
Set up environment             (setup-venv)
<run>
```

NPU template (jobs that hold a device):

```text
[Record Network1 job start]   (Network1 only)
[Checkout trusted PR checks → Recheck the PR before checkout]   (PR commands only)
Checkout target
[Validate manual mode]
Set up environment             (setup-venv, or setup-framework)
<run>
[Checkout diagnostic upload action → Upload logs]
```

Read per job, the columns are the job `name:` values a caller shows in the
checks list. `✓` runs on every invocation, `hosted` / `pool` select by
`setup_variant`, `build` runs only when the diff needs a build and `lint` only
when it does not, and `—` is absent. Rows keep the template order above except
where the exception table below says otherwise.

CPU jobs:

| Step `name:` | ut | pre-commit | packaging | profiling-flags-smoke | st-sim-a2a3sim | st-sim-a5sim | st-sim-wsesim |
| ------------ | -- | ---------- | --------- | --------------------- | -------------- | ------------ | ------------- |
| `Checkout target` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Validate manual mode` | — | — | — | — | ✓ | ✓ | ✓ |
| `Checkout Python setup action` | hosted | — | hosted | — | hosted | hosted | hosted |
| `Set up Python` | hosted | — | hosted | — | hosted | hosted | hosted |
| `Verify Python >= 3.10` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Set up C++ compiler` | hosted | — | hosted | — | hosted | hosted | hosted |
| `Verify provisioned toolchain` | pool | build | — | ✓ | pool | pool | pool |
| `Cache pip packages` | hosted | — | hosted | — | hosted | hosted | hosted |
| `Set up environment` | ✓ | build | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Lint-only venv`, `Use lint venv` | — | lint | — | — | — | — | — |

NPU jobs:

| Step `name:` | st-onboard-a2a3 | st-onboard-a5 | ut-a2a3 | ut-a5 | `st-framework-<platform>` | `st-network1-onboard-<platform>` | `st-model-onboard-<platform>` |
| ------------ | --------------- | ------------- | ------- | ----- | ------------------------- | -------------------------------- | ----------------------------- |
| `Record Network1 job start` | — | — | — | — | — | ✓ | — |
| `Checkout trusted PR checks` | — | command | — | command | — | command | — |
| `Recheck the PR before checkout` | — | command | — | command | — | command | — |
| `Checkout target` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Validate manual mode` | ✓ | ✓ | — | — | ✓ | — | — |
| `Set up environment` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `Build framework artifacts` | — | — | — | — | ✓ | — | — |
| `Checkout diagnostic upload action` | ✓ | ✓ | — | — | ✓ | ✓ | — |
| `Upload logs` | ✓ | ✓ | — | — | ✓ | ✓ | — |

Network1 records the job start before any checkout on both Daily and PR runs.
The two steps marked `command` run immediately before `Checkout target` when
`inputs.pr_number` is nonempty so the runner can recheck the queued PR before
loading its code. Automatic PR CI and Daily skip both checks.
The A5 comment command remains disabled.

`Set up environment` is the one step that installs the project
itself, and everything the environment needs (compiler, apt packages) is
installed before it. Only dependencies the run payload itself needs —
GoogleTest and ccache — follow it. CPU jobs have
no post-run phase because their artifacts are reproducible on any developer
box. Hardware jobs upload diagnostic logs on failure or cancellation: every such step is
named `Upload logs`, and its `if:` requires `failure() || cancelled()` so a
green run leaves no artifact behind, plus `steps.diagnostics.outcome` because
the helper checkout is best-effort. Each job keeps one such step: a job with
several outputs — the default run root, the A2/A3 HBG capture, the A5
args-dump manifests and payloads — lists every path in that one upload.
The A5 model job also retains its functional receipt, logs and JUnit output after a successful run.

The run phase is the job's own content, but its step names are not. Each one
starts with `Compile` (AICore kernel sources), `Build` (anything cmake builds),
`Run` or `Verify`, and says what it acts on; a job pinned to one platform ends
every such name with that platform in parentheses. Scene-test and unit-test
jobs of the same platform therefore read alike — `Compile scene-test kernels
(a2a3)` / `Run pytest scene tests (a2a3)` against `Build hardware C++ unit tests (a2a3)`
/ `Run hardware unit tests (a2a3)`. A step that invokes pytest says so in its name.

The scene-test jobs report their suite in a named step such as
`Run pytest scene tests (<platform>)`. The A2/A3 and A5 UT jobs report SDK
pytest, SDK CTest and device UT in separate steps. A2/A3 also runs CANN example
smokes in its UT job. After setup succeeds, a failed SDK test leaves the selected
device suites enabled. Each failed step contributes to the job result.

Two orderings are load-bearing rather than cosmetic: `Validate manual mode`
runs before anything is installed, so a typo costs seconds instead of a
provisioned environment, and the NPU post-run checkout/upload pair carries
`continue-on-error` so artifact-service trouble cannot override a test
result.

| Workflow | Documented difference |
| -------- | --------------------- |
| `_pre-commit.yml` | A lint-only diff swaps `Set up environment` for `Lint-only venv` + `Use lint venv`, and preparation resolves the base SHA and lint build target first. It is CPU-pool only, so it has no Python setup, and it installs a compiler only when the image lacks one (`Find missing build and lint tools`) — `Verify provisioned toolchain` then asserts the result on both paths. Those names are pinned by `test_pre_commit_build_selection.py`. |
| `_profiling-flags-smoke.yml` | CPU-pool only: no hosted variant, so no Python setup and no compiler install; `Verify provisioned toolchain` checks the image unconditionally before `Set up environment`. |
| `_packaging.yml` | The apt compiler install sits between `Set up C++ compiler` and `Set up environment`: the matrix installs the project, which needs the compiler, so the venv must come after it. It has no `Verify provisioned toolchain` because its venv installs cmake and ninja itself, so the pool image carries no toolchain contract to check. |
| `_st-framework.yml`, `_st-network1.yml` | Framework runs one exclusive `task-submit`. Network1 stages, runs and tears down across two machines. |
| `_st-model-a2a3.yml` | Takes no `manual_mode` input (its run is `--manual only` by construction), so it has no `Validate manual mode` step; and its suite consists of standalone model tests, which the feature-coverage policy does not cover, so it has neither `--environment-receipts` nor a `Verify ... environment coverage` step. Qwen computes its torch golden and compares `out`, `k_cache`, and `v_cache`; only the DeepSeek wrappers pass `skip_golden=True`. The task explicitly receives `OMP_NUM_THREADS=16` and `MKL_NUM_THREADS=16` for torch input generation, golden computation and comparison. Kernel compilation stays outside the task with 32 workers for Qwen and 64 for DeepSeek. No post-run phase: it retains no artifact. |
| `_st-model-a5.yml` | The job builds the checked-in EP2 K5 HBG sources and verifies native reuse before allocating devices. It retains functional test receipts and logs for seven days. |
| `_ut-npu-a2a3.yml`, `_ut-npu-a5.yml` | No post-run phase: they emit no retained artifacts. |

### A5 full-model runner

The A5 model job runs on A5-relevant ST changes in Per-PR and in Daily.
It builds the checked-in K5 C++ and VPTO LLVM IR with CANN or restores the
callable from cache. A fresh process verifies reuse before TaskQueue
reserves the two devices declared by the EP2 case from one UB group. Both jobs
check one seeded synthetic K5 dispatch with DFX disabled and upload their
receipt, logs and JUnit. Daily additionally compares the token, state and RoPE
outputs with a CPU reference. The same pytest entry supports multi-round
timing, dependency graphs and chip swimlanes for Calendar tuning.

[DeepSeek V4.1 A5 HBG case](../tests/st/a5/host_build_graph/deepseek_v41_full_model/README.md)

### Multi-machine network1 jobs

`st-network1-onboard-a2a3` runs in Daily and on PRs through
`/run a3-network1`. The runner stages the checkout and reserves the peer's
devices over SSH. Pytest creates the root Worker on the runner. Each
two-host case declares the hosts and devices in a `WorkerSpec` tree.
`Worker.init()` starts the Direct MPI ranks for that tree. The root can be
an L4 parent or a standalone L3 with one local and one remote L2.
Everything that identifies either machine —
addresses, the device split, ports, the staging root, proxies — comes from a
`.env` the runner carries, so `_st-network1.yml` holds no machine-specific value.
Adding or re-addressing a machine is an edit to that file. Only a machine
hosting a runner needs one.

Two names in this job are provisioned on the machines rather than in this repo,
so they still carry the older word: the `a2a3pod` runner label and the `POD_*`
keys a machine's `.env` may use. The config loader accepts either prefix and
exports one, so a machine converts independently; a runner label cannot be
read either way, because a job matches every label in its list.

Its body splits by what is per-run and what is per-pytest session:

| Action | Called | What it does |
| ------ | ------ | ------------ |
| `network1-stage` | once | rsync this run's tree onto the peer and build it there |
| `network1-run-pytest` | once | reserve both device pools through `task-submit`, launch pytest on the controller and collect logs |
| `network1-teardown` | once after a successful target checkout if staging was not skipped | remove the peer tree only when `cleanup.json` records `complete: true` |

If staging fails before it provides the remote path and SSH helper, teardown
exits without deleting anything. Once both are available, a missing or
incomplete `cleanup.json` makes teardown fail and retain the peer tree for
diagnosis. A failed test can still leave a complete cleanup record if both
tasks have stopped and log collection succeeded.

If preflight or target checkout fails, Network1 skips staging, teardown,
diagnostic setup and log upload. After checkout, a failed or cancelled
job uploads logs only if diagnostic setup succeeded.

Staging and the peer-side build happen once. All tests reuse that tree and
venv. Pytest selects the Network1 suite with `--level 4`. Mark two-host cases
with `@scene_level(SceneTestLevel.NETWORK1)` and `@pytest.mark.direct_mpi`.
Declare the number of peer devices with `network1_remote_device_count`.
The `network1_mpi` fixture provides the local IP and an absolute Python
wrapper path shared by both hosts. Pass the path as `mpi_python_executable`
to the root Worker and use `st_network1_peer.host` for the peer address.

Network1 logs go to `output/network1-ci-<run>-<attempt>/pytest/` while the job is running.
Parent-side `ASCEND_PROCESS_LOG_PATH` is split per pytest nodeid by
`st_network1_logs`. Peer-side MPI rank and device logs are grouped for the pytest session.
Before either host reserves devices, the Network1 action compiles the selected
scene callables. Standalone device cases mark their preparation callbacks
with `@pytest.mark.precompile`. The execution task requires cache hits and
fails if any required artifact is missing.
For each Direct MPI peer-read pair, the job prints a `network1-result.json`
record after both rounds pass data verification and all three ranks confirm
cleanup. A skipped resource child cannot produce this record.
The directory is uploaded only when the job did not pass, and on a best-effort
basis: artifact-service failures are ignored so they cannot override the
`network1` test result. Preserve relevant diagnostics in the inline job log as
well when investigating a failure.

Both hosts need Linux, `task-submit` and matching MPICH, mpi4py and native MPI builds.
Both virtual environments install the same [pinned MPI packages](../tools/ci/direct-mpi-requirements.txt)
before building Simpler. Each host independently runs a three-rank
`mpirun -launcher fork` installation check before requesting devices.
Only the Worker launches ranks across hosts. Set `NETWORK1_LOCAL_IP` and `NETWORK1_REMOTE_HOST`
to reachable IPv4 addresses. Hydra uses the same peer SSH settings as staging.
The peer task atomically publishes its task ID and device allocation. Once
the runner confirms the ID, it submits local pytest. The peer holds its
allocation until pytest finishes and its MPI ranks shut down.
The job requires the marked Direct MPI cases to run.

The first step starts the 60-minute budget. Checkouts, PR preflight, builds
and queue waits all count against it. The task deadline reserves the last
90 seconds for cleanup and log collection. Pytest uses the time remaining
when its task starts. Both task bodies refuse to run at or after the deadline.
The runner records task IDs. Cleanup cancels pending tasks or kills running
ones and waits for terminal status.
If terminal status cannot be confirmed, it retains the peer tree for diagnosis.

MPI ranks started over SSH source a run-specific file with their host task's
`TASKQUEUE_TASK_ID` and device environment. The task daemon uses this marker
to clean up ranks that have detached from the task's original process group.
`npu-smi` and process snapshots are captured inside the allocated tasks; raw
work logs and task IDs are kept under `output/network1-ci-<run>-<attempt>/`.

See the [two-host examples](../examples/workers/README.md#examples-that-span-two-machines)
for Worker declarations and manual commands.

### Daily full scene-test sweep

An external scheduler dispatches [`daily.yml`](../.github/workflows/daily.yml)
on `main` at 00:00 Beijing time (16:00 UTC). The workflow uses only
`workflow_dispatch`. If the scheduler misses a run, check the Actions history
before starting it manually with `gh workflow run daily.yml --ref main`.
A new run cancels any active Daily run on the same ref.

Daily runs the regular and manual scene-test corpus within each job's
scope with `--manual include`. It also runs packaging and no-hardware
unit tests on macOS. A2/A3, A5 and WSE simulation runs on Ubuntu and macOS;
onboard runs on the A2/A3 and A5 self-hosted pools. Daily runs both simulation
and onboard DFX smokes. The A2/A3 `network1` corpus uses the same two-machine
workflow as `/run a3-network1`. The main Per-PR scene-test steps keep the
default `--manual exclude`. The dedicated step for native capture-only
changes uses `--manual include` within the affected capture tests.
See [Scheduling constraints](#scheduling-constraints) for the selection rules.

A3 and A5 onboard builds compile their RDMA providers by default. The standard
device pools cannot guarantee a RoCE pair. Per-PR and Daily exclude the TMR RDMA
demos and the [A2/A3 HBG RDMA test](../tests/st/a2a3/host_build_graph/rdma_defer_wait/)
from both kernel precompilation and execution. Run these cases explicitly on a
configured pair.

The A2/A3 Qwen and DeepSeek cases retain their `manual` markers. Per-PR runs
them in `st-model-onboard-a2a3`, with Qwen golden verification enabled and
DeepSeek retaining its completion-only smoke checks. The main Per-PR sweep
excludes them through `--manual exclude`. Daily keeps them in its full
`--manual include` onboard sweep and does not call a separate model job.
Kernel precompilation runs before `task-submit`; the model drivers still
validate and load their compile cache inside the task and may compile again
on a cache miss. Qwen input generation, torch golden computation, output
readback and comparison also remain inside that allocation. Moving those CPU
stages out requires a separate data handoff between preparation, device run
and verification.

WSE runs its dependency-capture smoke; its legacy PMU, chip-swimlane,
args-dump and scope-stats collectors are unsupported.
On affected PRs and in Daily, the A2/A3 and A5 simulation DFX steps include
manual cases under their target paths. The dep-gen, chip-swimlane, PMU,
TMR args-dump and scope-stats simulation steps honor an explicit
`manual_mode` of `only`. The scope-stats step passes `--enable-scope-stats`
so the test validates the `scope_stats.jsonl` artifact.
Daily runs the dedicated A2/A3 and A5 onboard DFX smokes with `--manual include`.

Use `"manual": True` on an individual `SceneTestCase.CASES` entry and
`@pytest.mark.manual` on a standalone pytest test. The reusable scene-test
workflows accept `manual_mode`; Per-PR callers use its `exclude` default and the
Daily caller passes `include`.

On A5 hardware, Per-PR keeps one URMA smoke test,
`TestUrmaDeferredCompletionDemo` (`peer_fetch`). Each rank reads 64 KiB
from its peer and checks the data and the dependent consumer's output.
Keep other URMA scene tests, including new cases, in Daily until the
stalls tracked in [#3085](https://github.com/hw-native-sys/simpler/issues/3085)
are resolved. Set `"manual": ["a5"]` on each scene case so pytest and
the standalone runner select the same cases. Use `@pytest.mark.manual(["a5"])`
for standalone pytest functions. Pass `--manual include` to both the
precompiler and pytest to reproduce Daily selection locally.

Use `--manual only` to select manual cases, optionally with `--case`
for a specific scene case. The HBG recovery script
`tests/st/a5/host_build_graph/urma_recovery/test_urma_host_drain.py`
calls pytest directly. Its default selection is empty. Pass
`--platform a5 --manual only` or `--platform a5 --manual include` to
select both `wait` and `poll`. Add `--collect-only` to inspect the selection
without running on devices.

The Sim host-build-graph invalid-input test keeps every distinct owner, output,
dependency, and block-count error path in Per-PR, with two wide-count boundaries.
Daily adds the remaining wide-count values.
For Sim, the Per-PR sweep keeps onephase Sum and Max Allreduce and the
bidirectional-ring non-Sum rejection check. Daily adds onephase Min/Prod,
twophase and ring non-Sum, and the ibing rejection check.
A2/A3 onboard Per-PR runs two-rank onephase Sum and the bidirectional-ring
Max rejection check. A5 onboard Per-PR runs two-rank onephase Sum.
Daily on both platforms runs the full two-rank matrix, including onephase
Max/Min/Prod and ibing Max rejection. A2/A3 Daily also runs the four-rank
cases, including the ibing rank-count rejection.
Storage readiness, local domain tensors, and SPSC
fault checks also remain in the Sim Per-PR sweep. A2/A3 Sim's L3 child-memory
and expert-dispatch examples and deferred-notify case run in Daily; A2/A3
onboard and A5 Sim retain their Per-PR executions.
The A5 predicate scenes exercise dispatch and skip of multi-block tasks.
`mix_predicated_dispatch` checks the per-role outputs and dependent retirement
witness, with a 32-cluster MIX case in the onboard Daily sweep.
A5 onboard Per-PR runs one HBG `resident_failure` case,
`test_two_wave_ticket_claim_timeout_keeps_failed_run_contained[7-1]`.
It stalls AIV lane 1 in a three-lane MIX, checks that the failed worker
refuses resubmission, and verifies recovery in a fresh process.
With a profiling capture, the test confirms that the run has finished using
both buffers and checks that the worker refuses to free each one.
If an aborted core leaves no capture, the test verifies the abort and
retained borrows without attempting individual frees.
Daily selects all 52 cases, including the nonreturning kernel watchdog tests.
The A5 HBG and TMR early-enqueue suites run in Daily. To run either directory
locally on A5 hardware, pass `--manual include` to pytest.
The A2/A3 onboard Per-PR main sweep keeps small paged-attention and batch-attention
cases, basic compute and SPMD, two-run early enqueue, result dependencies,
outstanding-close and lifetime checks, prepared-callable and stream-reuse contracts.
Daily adds the benchmark BGEMM, large attention and unroll shapes, ringbuffer and
sync-start stress, concurrent-prepare stress, longer early-enqueue sequences and
their diagnostic variants. Softmax preparation keeps four boundary shapes in Per-PR.
Daily runs the full matrix.
The existing TMR TPUSH/TPOP attention and 4D unroll cases retain their
Per-PR selection. On both A2/A3 and A5, the Per-PR onboard sweep excludes
`TestDepGenChain`. The main Daily onboard sweep checks its numerical results.
The dedicated simulation tests use `--enable-dep-gen` to verify the exported
dependency edges.
Timing and strace markers, joined-launch attribution, diagnostic export and
collector checks also run in Daily on A2/A3 onboard. L3 callable isolation keeps
same-callable reuse and alternating callables in Per-PR; Daily adds the single,
two-callable, short redispatch and fresh-worker sequences. The dual-domain
overlap, domain rank-map, FFN tensor-parallel and expert-dispatch/combine examples
also run in Daily on A2/A3 onboard.

For A2/A3 native Kernel tests, Per-PR keeps every existing functional capture,
replay and recovery scenario, including retained-heap refusal. Capture PMU,
swimlane and args-dump combinations run in Daily.
Per-PR validation covers success and `KERNEL_INVALID_OUTPUT` (`200301`) on AIC
and AIV. It checks `KERNEL_INDEX_OUT_OF_RANGE` (`200302`) on the AIC caller
stream in eager and capture modes and in the deferred and SDMA dispatch cases.
Other error-code combinations run in Daily. Runtime-fatal coverage
keeps explicit-fatal and tensor-wait-timeout cases in Per-PR.
The failed-run diagnostic-export check runs in Daily on A2/A3 onboard.

Collective algorithms, non-Sum operations and rejection variants retain their
existing Per-PR coverage. A5 and simulation selections retain their existing scope.
All of these deferrals use platform-scoped `manual` declarations; the Daily
`include` selection retains the complete corpus. Qwen and the dedicated DeepSeek
job keep their existing selection and compilation. Daily enables dependency capture,
chip swimlane, PMU and args dump in the dedicated onboard DFX smokes. SDMA and SDMA fault-recovery steps
also retain their existing coverage.

See [Single-host NPU timeouts](#single-host-npu-timeouts) for the Daily and
Per-PR limits. When a pytest session times out, its `HUNG` group lists the
cases still running. The separate A2/A3 Network1 job has a 60-minute limit.

For platform-specific pruning, the same `manual` value accepts a platform list,
for example `"manual": ["a2a3sim", "a5sim"]`; standalone tests use
`@pytest.mark.manual(["a2a3sim", "a5sim"])`. This removes only the listed Sim
executions from Per-PR. It retains same-architecture onboard coverage only when
the case also declares that onboard platform; otherwise that architecture's
path becomes Daily-only and must be called out in the PR's coverage analysis.

### Nightly sanitizer sweep

A **separate** workflow, [`sanitizers.yml`](../.github/workflows/sanitizers.yml),
runs on a nightly `schedule` — kept out of `ci.yml` so the cron fires only the
sanitizer jobs, never the PR/self-hosted pipeline. Its
`sanitizer-sim` job builds the sim runtime + kernels with ASAN or TSAN
(`pip install --config-settings=cmake.define.SIMPLER_SANITIZER=...`) and runs a
**scoped** subset under the matching `LD_PRELOAD` (a2a3sim/a5sim, ubuntu-only).
`dlopen_count` tests are excluded everywhere (they assert exact dlopen accounting
that the sanitizers perturb by interposing `dlopen`). The full suite is avoided
because ASAN/TSAN slow the sim enough that oversubscription-heavy cases livelock
on a 4-vCPU runner — so the scope is parallelism-limited per sanitizer:

- **ASAN** (~1.7x): `prepared_callable` + `dynamic_register` (where present),
  `--max-parallel 2`, skipping `parallel_broadcast`.
- **TSAN** (~5-15x): livelocks the chip-fork L3 cases even when run serially, so it
  runs only the light `prepared_callable` L2 tests, `--max-parallel 1`, with
  `TSAN_OPTIONS=halt_on_error=0:exitcode=0` (report races without aborting *or*
  failing the job — TSAN's default `exitcode=66` would otherwise redden the cell on
  every race; the job gates on hang/crash, triaging the reported races into a
  suppressions file is a follow-up).

Both sanitizer jobs gate (no `continue-on-error`). Not a PR gate; see
[sanitizers.md](sanitizers.md) for the design + usage.

### Parallel ST runs on hardware

For self-hosted jobs with multiple NPUs, pass a `--device` range (and
optionally pytest's `-x` for fail-fast) to get the full dispatcher
benefit — device bin-packing for L3, xdist fanout for L2, and a shared
`ChipWorker` for matching runtime, device and [startup settings](testing/parallel-execution.md#parallel-test-execution-and-resource-reuse).

```bash
# Prepare SDMA demos and fault inputs before reserving devices.
python -m simpler_setup.tools.scene_test_compile examples tests/st \
    -m "sdma and not sdma_fault" --platform a2a3 --exclude-level 4 --require-pto-isa
python -m simpler_setup.tools.scene_test_compile tests/st/aicore_op_timeout \
    -m sdma_fault --platform a2a3 --require-pto-isa

# Run each selection in a separate device task.
pytest examples tests/st \
    --ignore=examples/a2a3/tensormap_and_ringbuffer/rdma_async_completion_demo \
    --ignore=tests/st/a2a3/host_build_graph/rdma_defer_wait \
    -m "not sdma and not sdma_fault" --platform a2a3 --exclude-level 4 --device 4-7 -x
pytest examples tests/st -m "sdma and not sdma_fault" --platform a2a3 --exclude-level 4 --device 4-5 -x
pytest examples tests/st -m sdma_fault --platform a2a3 --device 4 -x

# Prepare A5 kernels and inputs before allocation. The RDMA demo requires RoCE.
python -m simpler_setup.tools.scene_test_compile examples tests/st \
    --ignore=examples/a5/tensormap_and_ringbuffer/rdma_deferred_completion_demo --platform a5 --exclude-level 4 --require-pto-isa
pytest examples tests/st --ignore=examples/a5/tensormap_and_ringbuffer/rdma_deferred_completion_demo --platform a5 --exclude-level 4 --device 0-7 -x
```

`-x` (`--exitfirst`) is appropriate for CI, where aborting on first
failure saves runner minutes. Local development usually wants the opposite
(let every failure surface) — just drop the flag. The short form is the
same in both pytest and standalone on purpose; see
[CLI design principles](testing/cli.md#cli-design-principles).

`pytest-xdist` is pulled in via the `test` extra. See
[Parallel test execution](testing/parallel-execution.md#parallel-test-execution-and-resource-reuse)
for the full hierarchy, fail-fast semantics, and the
profiling-vs-parallelism trade-off.

### Targeted runtime builds

The sim, onboard, and network1 jobs select one explicit
`build_package_<platform>` CMake target during package install. That aggregate
target depends on both the `_task_interface` binding and the selected platform's
runtime target, so scikit-build-core makes one `cmake --build` call and CMake can
build both dependencies in parallel while omitting unused platforms. The
selection is not a cached CMake variable, so a later ordinary package install
in the same worktree still uses the default `ALL` target and auto-detects every
available platform. The network1 stage passes the same target to its peer.
Pre-commit selects its build from the existing files in the merge-base diff,
the same file set its hooks inspect. `tests/lint/clang_tidy_paths.py` supplies
the shared path policy for the clang-tidy hook and this build selection. A
clang-tidy-eligible C/C++ change builds
the combined `build_package_sim` target so clang-tidy has both simulator
compile databases. Files excluded by the clang-tidy hook — vendored
`3rdparty/`, Python bindings, kernels, and AICore sources — do not trigger that
build. Python, documentation, and other recognized non-C++ changes also skip
it. Changes to `.pre-commit-config.yaml`, and all unrecognized paths, remain
conservative and build the combined target. Self-hosted CPU runs install and
run pre-commit directly in a lightweight venv; only diffs selected for clang-tidy
preparation install the package and prepare its compiler stand-ins. Each
sanitizer matrix cell selects its own platform. The profiling-flags smoke installs only the
`_task_interface` binding because its matrix builds every runtime configuration
itself.

### Sim jobs on CPU-constrained runners

PR simulation jobs (`st-sim-a2a3`, `st-sim-a5`, `st-sim-wse`) share the self-hosted CPU pool.
WSE passes `--max-parallel` explicitly because its width is variant-dependent:
one worker on the 4-vCPU hosted runner Daily uses, sixteen on the self-hosted
pool. The virtual-device pool and automatic parallelism below apply to A2/A3 and A5.
Daily also runs Ubuntu and macOS cells; a standard GitHub-hosted Ubuntu runner has **4 vCPUs**. `--device 0-15` is still the
right choice for the **pool size** (some L3 cases need several virtual ids), but
the default `--max-parallel auto` caps the in-flight subprocess count to
`min(nproc, len(--device))` — on a 4-core runner that becomes `4`. Note
`os.cpu_count()` reports the host's logical CPUs and ignores any cgroup CPU
quota, so this is the true core count, not a container limit.

```bash
# Sim: --max-parallel auto resolves to 4 on a standard ubuntu-latest runner
pytest examples tests/st --platform a2a3sim --device 0-15

# Throttle further on a CPU-starved runner: 4 concurrent cases (each forking
# several chip subprocesses with many threads) can oversubscribe 4 cores and
# trigger the sim handshake/deinit failures in
# troubleshooting/sim-oversubscription-hang.md. --max-parallel 2 trades
# throughput for stability.
pytest examples tests/st --platform a2a3sim --device 0-15 --max-parallel 2
```

On hardware jobs the `auto` default is `len(--device)` because each subprocess
is device-bound (host CPU mostly waits on the NPU), so hardware runners do
not need `--max-parallel` manually.

### Scheduling constraints

- PR simulation and no-hardware unit tests run on the self-hosted CPU pool; Daily retains GitHub-hosted coverage.
- PR jobs build and test the merge SHA from the original event. Change detection compares the original PR base and head. Daily jobs use their event SHA, and comment-triggered hardware jobs use their authorized merge SHA. Rerunning a job uses the same revision even after the PR or base branch moves.
- Change detection and pre-commit start with 100 commits of checkout history. They use the admitted PR base SHA when available, fetching only a missing base commit. If the merge-base is outside the shallow history, they deepen the head and base histories in two bounded rounds of 100 and 400 commits, without fetching every branch or tag. Unresolved history makes the detector run the full matrix; pre-commit fails with an explicit error rather than emitting an empty base SHA.
- `detect-changes` is implemented once in [`.github/workflows/_detect-changes.yml`](../.github/workflows/_detect-changes.yml) and computes four axes from the PR diff — non-code (`non_code_only`), architecture (`a2a3_changed` / `a5_changed` / `wse_changed`), test category (`st_affected` / `ut_affected`), and corpus (`examples_only` / `tests_only`) — **all of them derived from one `NON_CODE` set**: `docs/`, `.docs/`, `.claude/` except `.claude/skills/onboard-arch-precheck/check.sh`, `mkdocs.yml`, `.github/workflows/docs.yml`, `.gitignore`, `.pre-commit-config.yaml`, and any `*.md` file anywhere. Membership follows a file's *effect*, not its path — `mkdocs.yml` and `docs.yml` are docs tooling that happens to live outside `docs/`. Each architecture ignores files in the other platforms' trees (`src/{arch}/`, `examples/{arch}/`, `tests/{st,ut/cpp}/{arch}/`) and in `NON_CODE`. WSE also ignores the onboard architecture precheck. Changing only that script leaves `wse_changed=false` and selects A2/A3 and A5 scene tests plus A5 hardware UT. The shared native capture suite under `tests/st/common/kernel_capture/` affects A2/A3 and A5. The private adapters under `tests/st/{a2a3,a5}/kernel_capture/native/` affect their own platform. Each platform also owns its `tests/ut/py/{arch}/` directory. Anything else — shared C++ (`src/common/`), Python (`python/`, `simpler_setup/`), build files (`CMakeLists.txt`, `pyproject.toml`), shared test infra (top-level `tests/ut/py/` modules, `tests/lint/`), tooling (`tools/`), or any CI implementation workflow (`.github/workflows/ci.yml`, `.github/workflows/_*.yml`) — flips all three architecture flags to `true`. CI implementation workflows are deliberately excluded from `NON_CODE`: a change to the gates or reusable job bodies must run the complete automatic matrix.
- **Suite and UT selection.** The detector sets `st_affected=false` when all code changes match `UT_ONLY='^(tests/ut/|tools/)'`, with two shared inputs that also select scene tests
  (`tools/ci/direct-mpi-requirements.txt` and `tools/ci/verify_direct_mpi.py`). For each UT-affecting path the detector accumulates architectures in `ut_arches` and sets the device and SDK flags for the applicable architectures. Ordinary UT modules select CPU tests. A device or SDK module selects the matching environment. Shared infrastructure and an unavailable diff select all supported environments.
- **Corpus axis:** `EXAMPLES_ONLY='^examples/'` and `TESTS_ONLY='^(tests/)'`, same shape again, one per side of the product jobs' payload. `packaging-matrix` and `profiling-flags-smoke` build and install the product and then exercise it with a fixed, tiny payload — one entry-point script (a `tests/st/` file) and one `vector_example` — so neither reads either suite as a corpus, and a diff confined to `examples/` or to `tests/` cannot reach them: `wheel.packages` is `["simpler_setup", "python/simpler"]`, so both partitions are provably absent from the product. A payload file changed under either is still exercised by the scene-test job that reads the same corpus.
- **Scene tests.** Each automatic scene job requires its platform flag and `st_affected`. Simulation, framework and model jobs also require an empty `capture_changes` output.
- **Native capture only.** When all code changes are under `tests/st/{common,a2a3,a5}/kernel_capture/`, `capture_changes` carries the changed paths. Only the affected `st-onboard` jobs run after change detection and pre-commit. Each job [selects consumers of the changed probes](../tests/st/common/kernel_capture/run_ci.py), builds their inputs before booking one device, and runs pytest with `--manual include` and execution receipts. The parent collection fails if an explicitly selected file supplies no cases or if collection drops any selected case. Child processes can still narrow their selection to the assigned cases. For example, changing `capture_capacity_pressure.cpp` runs both capacity checks on HBG and TMR on both platforms, including manual TMR pressure. Changing the A5 retained-window test runs only that test on A5.
  Shared helpers and unknown capture paths select all capture cases on the affected platforms. A mixed code diff or unattributed diff keeps the usual matrix and full coverage checks. Daily and explicit reruns retain their own selection.
- **CPU UT and packaging.** `ut` retains the common CPU coverage on every UT-affecting diff and also runs the selected architectures. `packaging-matrix` checks the corpus flags because its wheel inputs exclude both `examples/` and `tests/`.
- **`non_code_only` is the same `NON_CODE` set, not a narrower one.** It is `true` when no changed file falls outside it. Nothing in the set can change what the code does, and no workflow consumes any of it beyond its own gate: `pre-commit` is ungated so it always exercises `.pre-commit-config.yaml` and `docs.yml` is unconditional on every PR so it always exercises `mkdocs.yml` / `docs/`. An **empty diff short-circuits the whole step**: attribution is impossible, so a single guard sets `non_code_only=false`, every arch and category flag `true`, and both corpus flags (`examples_only`, `tests_only`) `false`, then returns — running the full matrix, packaging and the profiling smoke included. That guard is deliberately one place; testing emptiness per flag is what previously left `non_code_only` false while the arch flags also came out false, running UT and packaging but skipping every scene test.

  The arch flags subtract `NON_CODE` before deciding, so a non-code-only change already makes all three `false`. An arch-gated job therefore needs no separate non-code check. See [`.claude/rules/ci-change-detection.md`](../.claude/rules/ci-change-detection.md) for the invariants these gates must keep.

- **SDMA tests run in isolated tasks inside `st-onboard-a2a3`.** The default
  test environment partitions the single-host corpus (`examples tests/st`)
  into three selections. The ordinary sweep uses `-m "not sdma and not sdma_fault"`
  and excludes both RDMA cases. A separate task runs `-m "sdma and not sdma_fault"`
  for the SDMA demos. Both use `--exclude-level 4`. Network1 tests run under
  `--level 4` in `st-network1-onboard-a2a3`. A dedicated one-device task runs
  `-m sdma_fault` for AICore fault injection. This isolates resets and device
  errors from other work on the card. The markers select tests independently
  of workspace provisioning. Each owned program Worker initializes SDMA.
  The compile step prepares the fault and prefetch kernels before device
  allocation so the fault cases can use cache-only reads.

### Feature coverage verification

`--environment-receipts --verify-feature-coverage --junitxml <result.xml>`
checks feature declarations and execution evidence. The default onboard and
framework reusable workflows enable these flags; this integration still requires
validation on real CI runners. The scene
corpus declares its features, and collect-only inventories can check the actual
selection without running fixtures. CPU contract tests exercise the real collection hooks,
dispatcher, xdist workers and JUnit verifier.

Workflow triggers, environment setup, device leases and SDMA isolation use the
same contracts across the environment suites. Default A2/A3 writes independent `main`, `sdma`
and `sdma_fault` plans and receipts under `outputs/default-ci`; A5 writes `main`.
Framework results remain under `outputs/framework-ci`. Final verification
uses `always()` to recheck the original JUnit files against the plan even after
a test failure. The default onboard jobs skip this step for capture-only runs.
The A5 default job also requires a successful target checkout. Verification
writes `coverage-summary.md`, `coverage-summary.json` and the GitHub step summary. It fails
if any expected partition is missing or its scope differs from the invocation.
For A2/A3 manual-only runs, the two SDMA steps are outside scope; Daily retains
their existing default manual exclusion. An empty framework manual-only run is
not successful qualification.

A failed or cancelled run can upload its plans, parent/child receipts, retry
manifests and summaries as partial evidence. A passing run uploads nothing.
In the A5 default job, preflight or target checkout failure skips verification,
diagnostic setup and log upload. Upload also requires successful diagnostic setup.
Default artifact names include platform,
host architecture, run ID and attempt. Artifact upload failure does not override
the test verdict. Sim, Network1, standalone model tests and DFX smokes keep their
existing validation paths and are not covered by these new summaries.

A5 onboard runs with a JUnit report also place CANN process and device logs in
an `ascend/` directory beside that report. Child processes inherit this location,
so the existing default-environment artifact retains the native failure details.
An explicit `ASCEND_PROCESS_LOG_PATH` takes precedence.

Program is the default product: a test declares
`runtime_product("kernel"|"auxiliary")` only when it is not Program. Kernel tests
also declare `execution_mode("eager"|"capture_replay")` to identify the tested
framework usage scenario. This marker does not select a Simpler execution path.
Program and auxiliary groups are mode-free. Runtime identity comes
from the existing runtime marker, scene class or parameter instance; conflicting
sources are errors. `SceneTestCase` defaults to Program through
`_st_runtime_product`; its `_st_execution_mode` default applies only when the
product is Kernel. A marker overrides those class defaults for an exceptional
method. Plain Program tests need no product or mode marker.
`coverage_runtime` supplies classification for runtime-independent probes or
legacy tests without a runtime selection marker, preserving `--runtime` filtering.
Filenames do not classify graph capture. Borrowed-context parameter instances in
the stateful eager tests are Kernel; owned-context instances are Program. The
common stream-capture probe is separate from HBG end-to-end capture qualification.
Auxiliary probes do not claim delivered Kernel features or satisfy mandatory
feature groups; they never narrow the corresponding Kernel capture gap.

Coverage groups are `program/<runtime>`, `auxiliary/<runtime>` and
`kernel/<runtime>/eager|capture_replay`. The policy in
`simpler_setup/test_coverage.py` requires Program and Kernel eager
for HBG and TMR in default onboard sweeps, plus native HBG capture on A2/A3 and A5.
Framework sweeps require Kernel eager for both runtimes and the graph-capture
groups declared in the applicable corpus, including their mandatory members.
The stock Torch-NPU native-capture tests declare Kernel capture/replay separately
from eager argument dumps. A capture group absent from the corpus remains a gap.
Undelivered capture
combinations remain explicit gaps. Manual-only, runtime/level and the existing
SDMA partitions narrow the obligations. Each workflow passes
`--coverage-partition main|sdma|sdma_fault|all` explicitly; the verifier never
infers the partition from the `-m` spelling. Ad-hoc `-k`/`-m` filtering cannot remove
mandatory members from the collected applicable corpus. Deleting a test and its
declaration entirely cannot be detected unless a required group disappears.

An optional default-environment test may declare
`coverage_skip(platforms=["a2a3"], reason="exact skip reason")`. This is a
reviewable exemption for those platforms, not a runtime capability probe.
The JUnit skip reason must match exactly; xfail is not an allowed skip. Exempt
members cannot replace a group's required members. Framework skip policy stays
strict. Summary counts distinguish selected tests, entry into the test body,
passes, failures, skips and missing results. Setup errors count as failures without
body entry; teardown errors fail a case even when its body passed. Setup skips do
not count as executed or passed. Poison-sink retries retain both attempts and count
each recovered node ID once; a failed attempt cannot become a recovered pass.

Failed verification preserves source-checked partial counts in the job summary and
its JSON document, with `verification_status` set to `failed` or `incomplete`.
Missing or invalid case evidence is never a pass. Foreign receipts and unapproved
duplicates fail verification; an invalid source plan has no attributable counts.
The JSON includes environment identity, source SHA, partition scope and evidence
paths; the summary links to the CI run and its artifacts. A diagnostic report
does not change the nonzero verification exit status or recreate a cached green
partition summary.

Collect the real corpus with its usual platform, environment and selection flags:

```bash
python -m pytest examples tests/st --collect-only --platform a2a3 \
  --exclude-level 4 -m "not sdma and not sdma_fault" \
  --environment-receipts --verify-feature-coverage --coverage-partition main \
  -p simpler_setup.tools.collection_inventory --collection-inventory inventory.json
```

The inventory includes exact selected node IDs, duplicate/classification errors,
feature declarations and policy obligations. Compare node IDs before and after
a migration for each existing CI partition. Collection is not execution evidence;
an empty manual-only framework selection remains empty, not a passing qualification.

The scoped skip audit preserves these existing exceptions:

| Existing condition | Coverage treatment |
| ------------------ | ------------------ |
| Direct MPI Fabric scenes on a confirmed A2 in the A2/A3 pool | Only `Direct MPI device domains require A3 Fabric on all allocated devices` is exempt. An unknown model or failed probe fails the test. |
| Local A5 Direct MPI Fabric scenes | Only `Direct MPI device domains require a shared valid A5 SuperPoD` is exempt when allocated cards report a missing or different superpod ID. An ACL query error fails the test. |
| MPI Host SDMA on a pair with zero Host mapping capability on either chip | Only `Host SDMA unsupported on the allocated devices` is exempt on A2/A3. The skipped case supplies no transfer receipt. |
| Early-enqueue classes' unused `test_run` placeholder | Explicit auxiliary test and exact skip reason; actual sequence tests remain required. |
| HBG unpublished-dlopen validation runs only on sim | Exact skip exception on its onboard architecture. |
| A2/A3 HBG graph-execution AICore SO-reload probe runs only on sim | Exact reason on A2/A3; reported as skipped, never qualified. |
| Quarantined A5 chunked URMA fetch | Exact existing quarantine reason on A2/A3 and A5: collection preserves explicit skip markers before platform filtering. It remains skipped and cannot satisfy required execution. |
| A5 URMA GETs over 256 MiB ([#3085](https://github.com/hw-native-sys/simpler/issues/3085)) in `TestUrmaMultiJettyLargeGets::test_run`, `TestUrmaMultiJettyTiming::test_run` and `TestHbgUrmaLargeGets::test_run` | A2/A3 and A5 accept only the reason `A5 URMA GETs over 256 MiB are isolated pending investigation (#3085)`. The limit applies per request. Daily runs GETs at exactly 256 MiB. Remove both skip markers once repeated large GETs and subsequent small transfers pass on the same A5 device pair without a reset. |
| A5 URMA PUTs over 256 MiB ([#3085](https://github.com/hw-native-sys/simpler/issues/3085)) in `TestUrmaChunkedPut::test_run`, `TestUrmaMultiJettyLargePuts::test_run` and `TestHbgUrmaLargePuts::test_run` | Collection preserves explicit skips before platform filtering, so A2/A3 and A5 accept only the reason `A5 URMA PUTs over 256 MiB can stall a device pair (#3085)`. Remove both `skip` and `coverage_skip` once repeated large PUTs and subsequent small URMA transfers pass on the same A5 device pair without a reset. |
| Visible-device remapping receives the identity two-device grant `[0, 1]` | Exact reason allowed on A2/A3 and A5; other skips fail verification. |
| A5 manual CSA frozen fixture absent | Exact exception; reported as skipped, never qualified. |
| Daily PMU counting-window case without `--enable-pmu 1` | Exact A2/A3 skip; the separate DFX smoke enables PMU and verifies actual counting. |
| Sim-only branches, unavailable `/proc/self/maps`, missing matching run-completion case | No new onboard exemption; unexpected skips fail. |
| L4 MPI/Network1 prerequisites missing | Outside these non-L4 sweeps; no blanket exemption for future L4 qualification. |

MXFP cases are generated conditionally from available torch dtypes before pytest
collection. Their absence cannot be detected by this inventory or by runtime-group
coverage alone. Compare inventories under the CI dependency versions before enabling
mandatory verification there. Platform-scoped exemptions permit the specified skip;
they do not independently establish that the capability is absent.

### vLLM eager integration (a2a3)

`st-vllm-eager-a2a3` is the Daily integration watch for the fixed-shape
Qwen3-14B vLLM path tracked by issue #2715. Tests declare
`@pytest.mark.test_environment("vllm_torch_npu")`. The dedicated A3 job installs
the pinned vLLM 0.20.2 / vLLM-Ascend 0.20.2rc1 pair with Torch-NPU 2.10.0 using
the staged upstream recipe, then runs the native vLLM baseline and the Simpler
decode smoke in separate processes. The same exclusive task then runs the
target-version framework eager suite through the `torch_npu_2_10` profile, so
the existing `test_environment("torch_npu")` declarations are qualified on
Torch-NPU 2.10.0 with their own plan/JUnit receipt. The heavy cases are marked
`manual`, so Daily includes them while ordinary PR sweeps exclude them. The
Daily job is skipped while `VLLM_MODEL_DIR` is unconfigured: its inputs are
maintainer-owned repository variables, and without them the job would install
the whole stack and then fail on the missing model.

The runner must provide the model, verified HBG artifact and frozen prompt IDs
through the `VLLM_MODEL_DIR`, `VLLM_ARTIFACT` and `VLLM_PROMPT_IDS` repository
variables. `VLLM_ADAPTER_ROOT` selects the adapter checkout, or the
`qwen3_14b_serving_effective` directory that contains the fixed-shape adapter
runner; when it is unset the in-repo
`examples/a2a3/host_build_graph/qwen3_14b_serving_effective/run_vllm_eager.py`
(merged with #2758) is used. A checkout that supports the official stage-0
release layout is required; an adapter predating #2758 needs the legacy
`hbg_artifact_manifest.json` and a 4096-row rope cache, so it cannot consume
this release unchanged. Its runner validates the canonical 3338-token prompt
(`83d41b1d59bda5281cf2489944632d71247d38c4fdf37bf347d4935297d4d00d`), so
`VLLM_PROMPT_IDS` must name that prompt file rather than another
3338-token workload.
`VLLM_ATB_ENV` pins the NNAL/ATB 9.0.0 environment script, and
`VLLM_SOURCE_DIR` / `VLLM_ASCEND_SOURCE_DIR` may point at cached source
checkouts. Without an explicit script, discovery tries versioned directories
and `latest` before the top-level `atb/set_env.sh`. The selected installation
must report exactly `9.0.0` in `version.info`. Missing metadata or mismatched
versions fail validation.

The action resolves the runner through the same helper the ST fixture uses, so
the executed adapter and the retained receipt cannot diverge: `identity.json`
records the resolved runner path, its sha256, and — when it is a checkout — the
checkout HEAD and whether the runner file is modified. The staged install also
records its deliberate dependency overrides: `numpy==1.26.4` is pinned for
triton-ascend, opencv 4.13 is installed with `--no-deps` even though its
metadata asks for `numpy>=2`, and `import cv2` verifies the combination. The
`pip check` output is retained, and the install fails if a declared package
(Torch, vLLM, triton-ascend, NumPy, OpenCV) reports any deviation beyond those
two known ones. Custom `vllm_ascend_C` kernels are off by default
(`compile_custom_kernels: "0"`); enabling the build requires clang/clang++ and
has not been validated in this job.

The job retains `identity.json`, the environment status/freeze files, the
plan/JUnit and per-case logs. Both backends run the 16-request cohort (Gate 4a)
and one active request with isolated fixed-shape padding (Gate 4b) through the
same adapter contract. It does not qualify numerical equivalence beyond the
two-token smoke; the 128-token gate remains with #2429.

### Framework environment qualification (a2a3 and a5)

The environment suite is named `st-framework-<arch>` and uses `_st-framework.yml`
and `setup-framework/`. Execution modes belong to test declarations and coverage
reports, so future qualified capture cases share this environment and device lease.
The suite includes Kernel eager and native graph capture/replay declarations;
actual qualification requires their source-bound passing execution receipts.
Both architectures prepare the bridge, native probe, destroy shim and consumer
kernel cache before acquiring four physical devices. Preparation uses the installed
wheel's `PYTHONPATH`, and the device task reuses those artifacts with one pytest
process per device.
The shared consumers and tests live in `examples/workers/l2/framework_kernel/`
and `tests/st/worker/framework_kernel/`. The two scenario labels remain separate
coverage groups so passing ordinary submission cannot qualify graph replay.

Framework jobs use the checked-out revision's `setup-framework/action.yml`
and `identity.py`. An older caller's passing
result qualifies only its own verification contract; candidate coverage summaries
require a caller that enables feature verification.

When deploying this naming migration, administrators must inspect both branch
protection and repository/organization rulesets for required check contexts. Replace
any `st-framework-eager-<arch> / st-framework-eager-<arch>` requirement with the
observed `st-framework-<arch> / st-framework-<arch>` context from the candidate CI
run, preserving the required-check app identity and enforcement settings. These
settings are external to Git and cannot be migrated by a YAML rename. Do not add
an extra suite merely to emit the retired name. Recheck merge requirements before
merging the migration; a public ruleset query does not inspect legacy protection.

`st-framework-a2a3` and `st-framework-a5` run automatically on affected PRs.
Each PR job uses its architecture's runner pool and the corresponding
`<arch>_changed && st_affected` gate. Both jobs also run in Daily.
All callers reuse `_st-framework.yml` with an explicit platform. Setup validates `a2a3|a5`, builds `build_package_<platform>`,
and records the matching onboard runtime roots. The exclusive task checks actual
silicon before backend import and passes the same platform to identity recording
and pytest. Artifacts are named separately by platform; a green A3 job does not
qualify A5.
Tests declare `@pytest.mark.test_environment("torch_npu")`. The job discovers
them across `examples tests/st` with `--test-environment torch_npu`; it does
not enumerate directories or cases. Ordinary sweeps and compile warm-up select
the implicit `default` environment, including in Daily. Framework dependencies
live only in `.venv-framework`, separate from the Program/fork sweep's `.venv`.
Environment selection is independent of `manual`. Framework PR jobs default
to `manual_mode: exclude` and run asynchronous diagnostics
(`TASK_QUEUE_ENABLE=1`) for both TMR and HBG. Daily sets `manual_mode: include`
and adds six cases per platform. Four cover ScopeStats across both runtimes
and both queue modes. Two cover synchronous diagnostics (`TASK_QUEUE_ENABLE=0`),
one per runtime. Pass `--manual include` to pytest to reproduce the full
Daily framework matrix.

The same declared suite has a target-version qualification profile,
`torch_npu_2_10`. It selects the `test_environment("torch_npu")` cases with the
vLLM-Ascend 0.20.2rc1 constraints in
`.github/actions/setup-vllm-eager/constraints.txt` (CPU Torch 2.10.0 and
torch_npu 2.10.0). The profile reuses the existing declarations instead of
duplicating cases; its receipt plan records both the selected profile and the
declared suite it qualifies.

The dedicated environment uses `--system-site-packages` and installs local,
pinned wheels for CPU Torch 2.7.1 and torch_npu 2.7.1.post4. CPU Torch comes
from the NJU PyTorch CPU mirror; other framework setup packages use the Aliyun
PyPI mirror. Pip uses the runner's existing download cache across jobs; a cache
hit still queries the index before installing the cached wheel into the fresh
venv. The pins constrain
subsequent test/SDK installation too. The profile selects an already installed
toolkit by its actual manifest. Selector and preflight share a minimum CANN
version line of 9.0, comparing numeric major/minor values without an architecture
allowlist. Separated release/build labels are opaque: 9.0.RC1, 9.1.T500,
9.2.0-beta.2, 9.10 and 10.0 meet the minimum. Missing or malformed versions and
version lines below 9.0 are rejected. This is an admission policy, not a claim
that all admitted releases and hardware combinations have been tested.

CANN 9.0.0 on x86_64 has framework CI coverage. CANN 9.2.0-beta.2 passed the
[ARM64 A3 framework experiment](https://github.com/hw-native-sys/simpler/actions/runs/40190729557/job/121165491940)
with these unchanged Torch pins. Those execution results remain the measured
compatibility evidence; A5 and other admitted combinations need their own actual
validation. Adding a platform route is not a claim that its tuple has passed.

An already active toolkit meeting the minimum is preferred. Otherwise setup scans its
existing roots in deterministic order, without using directory names as version
claims. The selected `set_env.sh` is used for installation, compilation and inside
the exclusive task; the system default symlink is not changed. If no installation meeting the minimum
exists, setup fails with the inspected toolkit inventory and required
minimum version line. Preflight checks the actual active manifest against
the same rule. Unknown versions, missing dependencies, and failed imports are
errors rather than skipped qualification. Runner labels alone do not establish
this compatibility. Setup prints Python, host architecture, CANN manifest,
distribution versions and module locations; backend imports happen inside the
exclusive device task with automatic backend loading disabled beforehand.

The ScopeStats consumer adds four queued calls with off/on/on/off selection
and independent output prefixes. TMR checks nested scope records and allocation
frontiers; HBG checks metadata only. Those cases enter the same collection plan
without a workflow case list.

The diagnostic-selection consumer queues four calls on one Worker: diagnostics
off, swimlane level 1 / PMU event 2, level 3 / event 4, then off again. It changes
the original CallConfig selectors and output prefixes after each accepted submit,
then checks the submitted selections, original export destinations and per-run
attribution. PMU and swimlane collection can wait; this does not qualify other
DFX collectors or claim overlapping execution.

One `task-submit` allocation of one device runs the selected consumers serially
for TMR/HBG × `TASK_QUEUE_ENABLE=0/1`. Same-stream and cross-stream consumers
perform three calls; the alias consumer performs three updates for each of
its full-alias and partial-overlap modes. Callback-failure recovery checks three
accepted runs, including the run whose Python callback reports an error, before
init-thread close without individual waits. Public L2 close uses the common
accepted-handle drain before workspace teardown, preserving late close-only
lane errors and retryable cleanup. Typed-value consumers perform three
DEVICE calls, plus three explicit HOST/NONE-control calls on HBG; TMR checks
clean HOST refusal followed by valid DEVICE work. Persistent-state consumers
perform twelve DEVICE cursor/count-controlled weighted updates to one cache,
including zero acceptance and revisited rows. Framework snapshots check the
entire backing against an independent multi-step reference, guards and unchanged
weights. No host control readback decides later kernel work. A session-scoped fixture
compiles the shared host bridge once. Argument-dump contract cases queue four
OFF/FULL/HYBRID/OFF attempts. A2/A3 (both runtimes) and A5 TMR accept all four,
each with two dependent tasks and a runtime-owned intermediate, and verify exact
task-time payloads, materialized geometry, per-call export ownership, Torch
outputs and guards. A5 HBG requires typed unsupported refusals for FULL/HYBRID,
unchanged inputs/outputs and no dump files, plus healthy OFF calls and reuse
after close. Its distinct refusal summary cannot count as verified payloads;
the required per-task capture remains unimplemented under
[#2666](https://github.com/hw-native-sys/simpler/issues/2666). Refusal tests do not
deliver that capability. All combinations
enter the same dynamic plan without a workflow case list. For Per-PR framework jobs,
each task can execute for 20 minutes after [device allocation](#single-host-npu-timeouts).
Daily uses the main-test limits listed above.

Pre-admission recovery consumers check stale Buffer registration and wrong
caller context refusals. Each refusal is followed by healthy work on the same
Worker; the wrong-context callback restores the caller context before its
healthy submit, and a third healthy request follows. Final stream reuse is
also checked. These are pre-admission checks, not native partial launch or
device-fault recovery.

The final pytest collection freezes a nonempty source/environment/nodeid plan
next to the JUnit file. Every case carries its original nodeid and plan/source
identity into JUnit. One shared verifier requires exactly that selected set to
pass, with no duplicates, foreign cases, skips, errors or failures. A new test
declaring the same environment automatically enters the plan. This verifies
execution of the selected set; the tests themselves declare the qualification
matrix. Strict receipts currently support direct pytest execution only; a
profile selecting resource-dispatched, SceneTestCase or xdist execution fails
explicitly rather than accepting incomplete child results. The default
environment retains its existing dispatcher and does not claim this strict
JUnit aggregation. Logs contain the
source/native build identities, runtime and framework module hashes, compiled
bridge identity and consumer results; when the run does not pass and artifact
upload succeeds, `framework-<platform>-*` retains JUnit and per-case logs.
Artifact upload is best-effort and does not override the verified test result.
This qualifies the reference
consumers' same-stream and cross-stream eager ordering, caller-owned lifetimes,
bounded aliased INOUT assertions, ordinary callback-error recovery and per-call
value semantics and bounded DEVICE-controlled persistent cache state. It does
not qualify native failed-drain recovery, pending
framework-callback close or early HOST-backing release. It does not establish
overlap, arbitrary strides/cross-tile aliasing, PyPTO dispatch or capture/replay.
Qualification is limited to the actual platform and environment in each receipt.

### PR hardware test commands

Maintainers and admins can request the A3 two-machine Network1 suite with
`/run a3-network1` or `/run-a3-network1`. Network1 tests the merge recorded by
automatic CI for this PR head. A clean advance of `main` keeps that snapshot
valid. A merge conflict with current `main` blocks a new request.
PR Checks shows the result and job-log link under `ci/run/a3-network1`.
A5 UT and onboard scene tests run through automatic PR CI on affected changes.
The A5 comment command is disabled.

See [PR hardware test commands](ci/pr-commands.md) for permissions and recovery.

### Self-hosted CPU runner contract

All eight no-hardware jobs in `ci.yml` (`detect-changes`, `pre-commit`, `ut`,
`packaging-matrix`, `profiling-flags-smoke`, `st-sim-a2a3`, `st-sim-a5`, `st-sim-wse`) use
`[self-hosted, cpu]`. The runner label accepts either ARM64 or X64 hosts.
Default installation discovers and builds WSE alongside A2/A3 and A5 when the
Host compilers are available. The WSE scene workflow selects only its runtime
with `--config-settings=build.targets=build_package_wsesim`.
The Python-consuming CPU jobs verify that the provisioned `python3` is at
least Python 3.10 before installing dependencies or running Python tools;
newer interpreters are accepted. GitHub-hosted variants retain Python setup
with the requested version, defaulting to 3.10. Only hosted jobs fetch and
run the local `setup-python` wrapper from the workflow's fixed SHA in
`.ci-support`, so CPU jobs do not prepare its remote setup action and old
tested PR heads need not contain the wrapper. CI static analysis also targets
Python 3.10. Daily retains separate GitHub-hosted Ubuntu/macOS coverage. The
docs jobs also use GitHub-hosted runners.

Provision Python 3.10 or newer, GCC 15, CMake, Ninja, GoogleTest, Graphviz, clang-tidy 18 and a matching CPU Torch wheel on each CPU runner. The distribution package names depend on the host OS. `setup-venv` installs a PyPI `ninja` into the venv on every lane, which shadows the dnf-provided `ninja-build` on `PATH` whenever the venv is active — deliberately, so CMake's generator selection is identical on CPU and GitHub-hosted runners. Same tool, different provenance; the dnf package stays in the contract for builds that run outside the venv. When the pre-commit selector requests clang-tidy preparation — for eligible C/C++, `.pre-commit-config.yaml`, or an unknown path — the job creates `g++-15` as a stand-in for the Ubuntu Toolchain PPA compiler. On the agents `g++` resolves to a conda GCC 15 prefix rather than `/usr/bin/g++`, so that diff's sim artifacts are built with GCC 15 and `compile_commands.json` names that prefix's `<triple>-g++`; `tests/lint/clang_tidy.py` drops the triple before replaying a command, without which clang-tidy adopts it as a target and resolves no C++ standard library at all. `ci.yml` lints with clang-tidy 18 and HCE 2.0 packages only LLVM 12, so an agent additionally provides 18 on `PATH` as `clang-tidy-18`, installed together with its clang builtin headers — a clang-tidy whose prefix carries no `lib/clang/<major>/include` resolves no resource dir and fails every `#include <stddef.h>`. The pre-commit job shadows the distro `clang-tidy` only on that build path; Python-only and other lint-only diffs do not build sim artifacts or create either compiler shim. On APT-based self-hosted CPU runners, the same bounded APT action used by the other CPU jobs installs missing build/lint tools before verification; an existing `clang-tidy-18` satisfies the lint-tool requirement. Non-APT runners must provide the tools in advance, and verification still fails if any required tool is unavailable.

Pip and compiler caches persist on these hosts; CPU jobs use their on-disk
caches without uploading or downloading them through `actions/cache`.

CPU-pool venvs are created with `--system-site-packages` and CI does not install
torch there: the runner's interpreter, CPU torch wheel and `[test]` dependencies
are what the job runs against, and `pip install .[test]` only fills in what is
missing. The provisioned interpreter must therefore already satisfy the `test`
extra (notably `torch>=2.3`). GitHub-hosted Daily legs still install torch from
the CPU index, because those images carry none.

### Direct MPI coverage

The Linux `ut` job and the Linux simulation and single-host scene jobs for
A2/A3 and A5 install the pinned mpi4py and MPICH wheels before building
Simpler. The same MPICH installation supplies the compiler wrapper, the
launcher, and the runtime library. Setup
checks the native extension and mpi4py in a three-rank job using the venv's
`mpirun`. Worker launches use the MPICH installation on `PATH`.

Tests that start a Direct MPI job use the `direct_mpi` marker. The Linux UT
Direct MPI lane, the regular Linux simulation lanes, Network1 and the main
single-host hardware lanes for A2/A3 and A5 pass `--require-direct-mpi`. A marked case
must pass or report a skip with the exact declared reason on an allowed
platform. The Linux UT lane exercises automatic dispatch to two A5Sim Python
SubWorkers without a chip. A5 simulation and onboard jobs run standalone L3
cases with two local chip ranks and with one chip rank plus two Python
SubWorkers. The onboard job compiles its vector-add kernels before requesting devices.
Nested Fabric Deferred Notify runs in simulation and on single-host
A3 with two allocated devices. The [hardware requirements](testing/writing-tests.md#selecting-tests-and-transports-by-hardware)
probe every allocated local device in isolation. The Fabric case may skip
when CANN identifies an A2 member and all probes succeed. The Network1 lane sets up
Direct MPI on both hosts and verifies the peer environment before running the Level 4 cases.

## Hardware Classification

Three hardware tiers, applied to all test categories. See [hardware classification](testing/environments.md#hardware-classification) for per-category selection mechanisms, and [Test Sources](#test-sources) for folder layouts.

| Tier | CI Runner | Job examples |
| ---- | --------- | ------------ |
| No hardware | `[self-hosted, cpu]` (PR); `ubuntu-latest` / `macos-latest` for `st-sim-*`, `macos-latest` for `ut` (Daily) | `ut`, `st-sim-*` |
| Platform-specific (a2a3) | `[self-hosted, a2a3]` | `ut-a2a3`, `st-onboard-a2a3` |
| Platform-specific (a5) | `[self-hosted, a5]` | `ut-a5`, `st-onboard-a5` |

The A2/A3 and A5 unit-test jobs build SDK and hardware C++ targets on the
host with at most four parallel build tasks per invocation. The build script
uses `ccache` by default when available and skips adding a second launcher
when the compiler already resolves to `ccache`.
It honors `CMAKE_CXX_COMPILER_LAUNCHER` (including an empty value) and
existing CMake cache entries. It sets `CCACHE_BASEDIR` to the checkout root
so runner workspaces can share objects. Versions supporting
`--show-log-stats` report
each build separately without resetting the runner's shared counters.

Self-hosted Actions runners share a local Git repository for PTO-ISA at
`~/.cache/simpler/pto-isa.git`. An absolute `CI_CACHE_ROOT` replaces
`~/.cache`. Use a private directory shared only by trusted jobs. Hits bypass the
writer lock. On a miss, the writer checks the pin again under the lock
before downloading it. Jobs wait up to 120 seconds for the writer lock
before falling back to a direct clone. Each new `pto_isa.pin` can reuse
Git objects from previous pins. The cache grows with fetched history
and has no per-pin working trees or size limit. Jobs fetch an independent shallow copy into
`build/pto-isa` and check the commit and working tree before use. The
runner cache can be removed between jobs without invalidating job copies.
A cache failure falls back to the regular GitHub and GitCode clone path.
If Git detects damaged objects after a successful fallback, the runner
tries to rebuild the cache from the verified checkout. It skips repair
if another writer holds the lock. Other pins may need to be fetched
again. Repair failures leave the job checkout usable. No runner cache
is uploaded.

On both X64 and ARM64 self-hosted runners, all single-host A2/A3 and A5
tasks that use NPUs queue through `task-submit` for exclusive access to the
requested devices. Host tests that require only the CANN SDK run without a
device allocation. See [Single-host NPU timeouts](#single-host-npu-timeouts)
for queue and execution limits. The same device-lock rule applies to
[local onboard work](../.claude/rules/running-onboard.md).

The A5 main scene sweep includes SDMA tests on both host architectures.
The A5 Daily CANN job reserves devices only after building its host and
device binaries.

For the main scene sweep, `st-onboard-a2a3` and `st-onboard-a5` compile the
selected kernels before entering the device queue. This warm-up populates
`build/cache/kernels/` without reserving devices. Once `task-submit` allocates
devices for the batch, pytest reconstructs each `ChipCallable` from the cache.
A5 also builds the native capture probes before requesting devices. The
pytest step reads the probe commands and capacity input hashes from the
job-specific manifest named by `SIMPLER_CAPTURE_PROBES`.
Both onboard jobs pass `--compile-workers 32`, which caps the entire warm-up at
32 compiler processes. Class-level concurrency and the parallel artifacts
inside a large callable share that budget instead of multiplying it. Without an
override the automatic budget reserves two logical CPUs and caps at eight. The
simulation jobs have no separate warm-up step. PR simulation jobs can reuse
the CPU runner's on-disk caches; Daily GitHub-hosted jobs start with a cold
local kernel cache.

Daily onboard DFX requests a separate device allocation after the main scene-test
sweep. The `run-onboard-dfx-smokes` action distributes the dependency graph,
chip swimlane, PMU and args-dump checks across the allocated devices. Each
device runs one pytest process at a time with `-p no:xdist`. The A5 HBG
args-dump modes also run in sequence because they share output paths.
The action reports each smoke's log and exit status before returning the
combined result.

A warm-up that cannot compile a class reports it and keeps going: the pass only
fills a cache, so the locked pytest run that follows is what recompiles the
class and attributes the failure to the case that owns it, instead of one
unbuildable kernel costing the whole batch its results.

`actions/checkout` cleans ignored files before each job, so the onboard jobs
restore and save `build/cache/kernels/` through `actions/cache`. Cache keys are
partitioned by target architecture, runner OS/architecture, and PTO-ISA pin.
The callable key covers the contents of its orchestration, incore, and
transitively included sources, the compiler identities and effective fixed
flags, a digest of the modules that decide artifact bytes
(`kernel_compiler.py`, `toolchain.py`, `compile_paths.py`, `elf_parser.py`), the binding's
serialized-callable ABI, a manual schema constant, and the owning test class's
qualified name. Each incore key covers the source closure, stable
compiler-visible paths, and the compilation inputs that affect that kernel
binary. The compiler runs from the checkout root and receives checkout-local
paths relative to it, so `__FILE__` and `__BASE_FILE__` stay stable when CI
runs on a different runner; paths outside the checkout remain absolute. The key
excludes orchestration, callable ABI, `func_id`,
signature, and owning test class, so callables that reference the same kernel
path can share its artifact.

This cache complements rather than replaces `ccache`: the packaging and
no-hardware-UT workflows use `ccache` for supported CMake compiler invocations,
while scene-test cache entries also retain serialized callables and final
incore bytes, including the CCEC/linker and ELF-section processing used by
onboard builds.

Entries are content-addressed and therefore never overwritten, so a run prunes
entries whose last use is more than 14 days old before it exits. Without that,
the directory grows by one entry per kernel change forever and the saved
`actions/cache` archive — one new entry per push, restored by prefix — would
crowd the repository's 10 GB cache budget and evict the pip and other caches
the other jobs depend on.

GitHub-hosted jobs restore and save the pip download cache, keyed by runner OS, runner architecture, and
`pyproject.toml`. Source-only changes therefore reuse the same dependency cache
instead of creating another roughly 200 MB archive; pip still resolves and
validates requested versions on every install.

Self-hosted CPU jobs use persistent pip and ccache directories without remote
cache restore or upload. Pre-commit runs directly in the selected Python
environment and reuses its local hook cache; it does not download the
`pre-commit/action` wrapper or that wrapper's remote cache action.

## Test Sources

### `tests/ut/` — Python unit tests (ut-py)

Python UTs run with the architecture and resource selectors described in
[unit-test classification](testing/environments.md#unit-tests).
`test_runtime_builder.py` exercises mocked build and discovery contracts.
`toolkit/test_runtime_builder_integration.py` verifies real compiler artifacts.
The simulated platforms compile on the CPU runner and onboard platforms compile
on their SDK-enabled hosts before device-backed tests start.

### `tests/ut/cpp/` — C++ unit tests (ut-cpp)

CTest applies architecture and execution labels. The CPU sweep includes
`ut_common` and each affected architecture. Currently A2/A3 has a device-backed
CTest and A5 has a host-side SDK CTest.

The no-hardware job follows ctest with two checks that read the build rather
than run it, catching what ctest structurally cannot.
`tests/lint/check_ut_cpp_axis.py`: a case built for one arch or one runtime
passes exactly like one built for every configuration.
`tests/lint/check_ut_cpp_stub_linkage.py`: a stub the support archive lost to a
weak fallback links fine and then hangs, so ctest only reaches it by timing
out. The first reads the build's compile lines, so that job configures with
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`. See
[unit-test build coverage](testing/unit-tests.md#how-many-times-a-case-is-built).

The two checks are scoped differently, by what decides their answer. The axis
check reads which configurations each case is built for, which the include
paths this repository's CMakeLists compose decide, so it runs on the Linux leg
only — and Linux is the leg that can establish it, because its build graph is
the superset: a non-Linux configure drops `test_thread_scheduling.cpp`, whose
wrapped `sched_*` symbols are a GNU ld feature. The stub-linkage check runs on
every leg, because which archive member resolves a symbol, and whether a weak
definition wins, is decided by the platform's linker instead.

That job also uses `ccache` through `CMAKE_CXX_COMPILER_LAUNCHER`, with the
directory restored and saved by the `cache-ccache` composite action. The
launcher is passed only when `ccache` is on `PATH`, so a runner whose package
manager could not serve it still builds; the step prints `ccache --show-stats`
after the build, which is the only place a restored-but-unusable cache is
distinguishable from a cold one. Self-hosted runners keep their home directory
between runs, so self-hosted CPU runs use the on-disk cache and skip the
upload.

### `examples/` — Small examples (sim + onboard)

Small, fast examples that run on both simulation and real hardware. Organized as `examples/{arch}/{runtime}/{name}/`. Discovered and executed by pytest via each example's `test_*.py` (`@scene_test` format).

### `tests/st/` — Scene tests (onboard-biased)

Large-scale, feature-rich hardware tests. Too slow or using instructions unsupported by the simulator. Organized as `tests/st/{arch}/{runtime}/{name}/`. Platform compatibility is declared per test via `@scene_test(platforms=[...])`.

### Shared structure

Both `examples/` and `tests/st/` cases follow the same layout:

```text
{name}/
  test_{name}.py                 # @scene_test class (generate_args, compute_golden)
  kernels/
    orchestration/*.cpp
    aic/*.cpp                    # optional
    aiv/*.cpp                    # optional
```

Cases are discovered by pytest via `test_*.py` files. Each test module ends with `if __name__ == "__main__": SceneTestCase.run_module(__name__)` so it can also run standalone as `python test_*.py -p <platform>`.

## Selection Scheme

### UT (pytest and CTest)

The CPU job includes common cases and the affected architecture scopes.
SDK checks execute on a matching host. Device checks use the matching device
queue. See [unit-test classification](testing/environments.md#unit-tests) for
case declarations and the corresponding pytest and CTest commands.

### st (`@scene_test`)

```python
@scene_test(level=2, platforms=["a2a3sim", "a2a3"], runtime="tensormap_and_ringbuffer")
class TestVectorExample(SceneTestCase):
    ...
```

| `--platform` | Behavior |
| ------------ | -------- |
| `a2a3sim` | Run if `"a2a3sim"` in `platforms` |
| `a2a3` | Run if `"a2a3"` in `platforms` |
| *(none)* | Skip with `--platform required` |

Select a platform explicitly for each invocation. The runner matches it against
each case's supported platforms; it does not automatically parametrize over
simulators. No additional markers are used.

## Platform notes

- **macOS libomp collision**: on macOS, the root `conftest.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` before `import pytest` to work around a duplicate-libomp abort triggered by homebrew numpy and pip torch coexisting in one Python process (see [troubleshooting/macos-libomp-collision.md](troubleshooting/macos-libomp-collision.md)). Standalone `python test_*.py` bypasses conftest — rely on the env var being exported by the shell or `tools/verify_packaging.sh`.
- **sim hangs / `rc=-1` under CPU oversubscription**: on a few-vCPU runner, high `--max-parallel` (or many concurrent sim cases) oversubscribes the host CPUs, where sim's busy-spin handshake can livelock (hang → `rc=124`) or the deinit timeout can false-trip (`simpler_run failed with code -1`). Mitigate with `--max-parallel 2`; onboard is unaffected (see [troubleshooting/sim-oversubscription-hang.md](troubleshooting/sim-oversubscription-hang.md)).
- **local runs time out more slowly than CI**: compiled defaults are lenient for serving workloads, while CI sets tighter `SIMPLER_*_TIMEOUT_*` env values to fail fast. Use the same env values locally when debugging suspected hangs (see [troubleshooting/local-timeout-defaults.md](troubleshooting/local-timeout-defaults.md)).
- **`st-onboard-a2a3` mass 507899 is not OOM**: a whole-suite collapse of `507899`/`507018`/`register_callable -1` is an AICPU device-fault cascade (`simpler_aicpu_exec` exception), not memory exhaustion. Diagnosis recipe and the per-device preinstall-name fix are in [troubleshooting/a2a3-507899-aicpu-shared-so-fault.md](troubleshooting/a2a3-507899-aicpu-shared-so-fault.md).
