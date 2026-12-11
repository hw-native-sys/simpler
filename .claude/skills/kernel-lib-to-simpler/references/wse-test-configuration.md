# WSE test-model selection

## Source and configuration contract

Use the target checkout, branch, backend, model/configuration and external build root selected by the invocation. Recheck actual HEAD and ISA pin; do not infer these inputs from this reference. Keep shared defaults and their documentation intact. As an example, the recorded checkout has a **36-Core** shared default and an independent L25_C1_REUSE fixture for **four reticles ×30 Cores ×4 PEs** at `tests/st/wse/configs/l25_c1_reuse_30core.json`; select that example only when it matches the assignment.

A model is an immutable build input, not a Python runtime topology override. CMake accepts `SIMPLER_WSE_CONFIG_FILE`; the test launcher builds a separate Host runtime and stages the current checkout's PE runtime and CPU context under an independent library root. It records selected JSON/hash, hardware values, library paths/hashes and unchanged canonical binaries in `profile.json`. Do not overwrite the shared JSON, canonical libraries or canonical build cache, copy an old runtime merely because it had 30 Cores, or mix live Workers from different profiles in one process.

Migration source generation records the selected fixture, its hash and placement/shape assumptions in its handoff. **The separate validation workflow executes** the build/probe/run commands below; this reference does not expand the source-migration skill into a simulation task.

## Explicit build and run handoff

From the selected Simpler checkout, first build/install its standard WSE runtime and bindings in the local venv. Current bindings validate the source Git revision: rebuild after a rebase or new commit, then keep HEAD fixed throughout validation. A commit during an active sweep can make later child imports fail even when native source layouts did not change. Do not disable this guard.

With dependencies already installed, the local build is:

```bash
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings=build.targets=build_package_wsesim -e .
```

Then select the caller's model and external build root (`TEST_CONFIG` and `MODEL_BUILD_ROOT` below are invocation-supplied shell values):

```bash
.venv/bin/python -m tests.st.wse.build_profile \
  --config "$TEST_CONFIG" \
  --build-root "$MODEL_BUILD_ROOT"
```

The no-script invocation builds and probes the selected model. Its isolated `cache/` and `lib/` live under the supplied work root; CMake tracks changes to the selected JSON. Keep different model/runtime variants in different work roots.

Repository-integrated tests live under `tests/st/wse/host_build_graph/dsv41/`. Their fixture uses this same isolated model builder and selects libraries before any Worker initializes. Read that directory's README for the current pytest command. `TMPDIR` selects an external pytest work root; `DSV41_FIXTURES` selects the external deterministic operand cache; `DSV41_RUN_ROOT` supplies genuine verified L20/L24 outputs for the complete layer. These paths are invocation inputs, never historical timestamps embedded in source. The context also accepts explicit paths for direct Python callers. Keep each model in an isolated process/library root and rebuild bindings after commits before another acceptance sweep.

## Required verification evidence

- Query actual windows: the selected model's last Core must exist and its first out-of-range Core must be rejected. For the 30-Core/four-PE example this means Core29 roundtrip, Core30 rejection and `[30, 4]` in each selected Device's actual SRAM records. A matching source JSON or passing numbers alone does not prove the loaded model.
- Compare canonical library hashes before and after the profile build, and record the selected Host/PE/context paths and hashes. Keep default and test configuration results separately labelled.
- Preserve full source dimensions and the assigned participating Device set. Map original logical stages to actual native phases and retain the selected source's terminal, replica and protocol requirements; do not import a historical run's field count. Record changed invocation counts when inter-Device communication requires decomposition. A larger default model does not satisfy a smaller selected topology merely because unused Cores left the numbers unchanged.
- Capture uses libraries built from the same current source and selected model. If a separately authorized instrumentation watchdog variant is needed, preserve the 30-Core fixture choice, isolate its build root, record its exact changes and actual loaded hashes, and distinguish it from ordinary numeric validation. Do not reuse a previous branch's private capture runtime.
- Report exact caller-selected checkout/fixture hashes, topology, run identity and actual acceptance scope. New execution traces come from the new run; old captures remain historical evidence. This reference supplies no destination branch, push or PR authorization.
