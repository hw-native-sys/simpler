# WSE test-model selection

## Source and configuration contract

The assigned `publish/groupsync` integration rebases onto upstream `8ce83bd86` or later. Recheck the actual HEAD and ISA pin. Upstream `src/wse/platform/config/default_simulation.json` is the **36-Core** shared default; keep it and its documentation intact. L25_C1_REUSE targets **four reticles ×30 Cores ×4 PEs**, using the independent fixture `tests/st/wse/configs/l25_c1_reuse_30core.json` in the selected Simpler checkout.

A model is an immutable build input, not a Python runtime topology override. CMake accepts `SIMPLER_WSE_CONFIG_FILE`; the test launcher builds a separate Host runtime and stages the current checkout's PE runtime and CPU context under an independent library root. It records selected JSON/hash, hardware values, library paths/hashes and unchanged canonical binaries in `profile.json`. Do not overwrite the shared JSON, canonical libraries or canonical build cache, copy an old runtime merely because it had 30 Cores, or mix live Workers from different profiles in one process.

Migration source generation records the selected fixture, its hash and placement/shape assumptions in its handoff. **The separate validation workflow executes** the build/probe/run commands below; this reference does not expand the source-migration skill into a simulation task.

## Explicit build and run handoff

From the selected Simpler checkout, first build/install its standard WSE runtime and bindings in the local venv. Current bindings validate the source Git revision: rebuild after a rebase or new commit, then keep HEAD fixed throughout validation. A commit during an active sweep can make later child imports fail even when native source layouts did not change. Do not disable this guard.

With dependencies already installed, the local build is:

```bash
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings=build.targets=build_package_wsesim -e .
```

Then explicitly select the L25 test model:

```bash
.venv/bin/python -m tests.st.wse.build_profile \
  --config tests/st/wse/configs/l25_c1_reuse_30core.json \
  --build-root /tmp/wse-l25-30
```

The no-script invocation builds and probes the selected model. Its isolated `cache/` and `lib/` live under the supplied work root; CMake tracks changes to the selected JSON. Keep different model/runtime variants in different work roots.

Repository-integrated tests live under `tests/st/wse/host_build_graph/dsv41/`. Their fixture uses this same isolated model builder and selects libraries before any Worker initializes. Read that directory's README for the current pytest command. `TMPDIR` selects an external pytest work root; `DSV41_FIXTURES` selects the external deterministic operand cache; `DSV41_RUN_ROOT` supplies genuine verified L20/L24 outputs for the complete layer. These paths are invocation inputs, never historical timestamps embedded in source. The context also accepts explicit paths for direct Python callers. Keep each model in an isolated process/library root and rebuild bindings after commits before another acceptance sweep.

## Required verification evidence

- Query actual windows: default Core0–35 exist and Core36 is rejected; the L25 fixture exposes Core0–29 and rejects Core30. Read/write the last valid Core, and check actual per-run SRAM records report `[30, 4]` on all four L25 reticles. A matching source JSON or passing numbers alone does not prove the loaded model.
- Compare canonical library hashes before and after the profile build, and record the selected Host/PE/context paths and hashes. Keep default and test configuration results separately labelled.
- Preserve full source dimensions and all four reticles in one attention invocation. For the full layer, map all original logical stages to their actual native phases, require the 110 original terminal golden checks and required replicas/protocol checks, and record changed invocation counts when inter-Device communication requires decomposition. Never accept a 36-Core run as the 120-Core deployment because unused extra Cores left the numbers unchanged.
- Capture uses libraries built from the same current source and selected model. If a separately authorized instrumentation watchdog variant is needed, preserve the 30-Core fixture choice, isolate its build root, record its exact changes and actual loaded hashes, and distinguish it from ordinary numeric validation. Do not reuse a previous branch's private capture runtime.
- Report exact checkout/fixture hashes, topology, run identity and actual acceptance scope. New execution traces come from the new run; old captures remain historical evidence. Use `publish/groupsync-operators` rebased onto validated `publish/groupsync`; do not push or open a PR without user authorization.
