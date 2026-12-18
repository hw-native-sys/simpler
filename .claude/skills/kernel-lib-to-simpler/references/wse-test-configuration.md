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

Repository-integrated tests live under `tests/st/wse/host_build_graph/dsv41/`. The execution-time fixture in `cases/conftest.py` selects the 30-Core L25 configuration for every case, including standalone `cases/q/`. It builds an isolated profile or verifies the supplied `DSV41_PROFILE` against that configuration and binary hashes before any Worker initializes. Building/probing an arbitrary `TEST_CONFIG` above does not make pytest use it; a supplied profile must match the selected model's hash, hardware, and binaries. Record the configuration actually loaded, not only the model most recently built.

For example, the validation owner can run the WO whole-operator cases through the ordinary parent scheduler below. `VALIDATION_ROOT` is an invocation-supplied external work directory. No private PTO checkout or pre-created profile is required; leave `DSV41_PROFILE` unset to exercise automatic model preparation.

```bash
mkdir -p "$VALIDATION_ROOT/tmp"
TMPDIR="$VALIDATION_ROOT/tmp" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest \
  tests/st/wse/host_build_graph/dsv41/cases/wo_projection \
  --platform wsesim --runtime host_build_graph --device 0-15 \
  --max-parallel 1 --environment-receipts \
  --junitxml="$VALIDATION_ROOT/results.xml" \
  --basetemp="$VALIDATION_ROOT/pytest" \
  -o cache_dir="$VALIDATION_ROOT/pytest-cache" -q
```

The resource dispatcher starts a fresh pytest child with its own command line. Parent `--basetemp` and JUnit options alone do not select child scratch/results. Set inherited `TMPDIR` for external child work, and use supported `--environment-receipts` with JUnit to retain and verify each assigned child case. The parent JUnit may contain zero direct tests even when the scheduled case passed; verify the exact child receipt set, not that parent count or a PASS line alone. Join runtime evidence to the same child/run and record its actual profile. A receipt/aggregation error is distinct from an operator numerical failure; preserve the first evidence and fix the validation reader without rewriting production code.

Keep fixtures and predecessor inputs distinct. `cases/conftest.py` supplies external temporary defaults for deterministic `DSV41_FIXTURES` operands, layer/multilayer work directories and `DSV41_RUN_ROOT`; an invocation may select those locations explicitly. Current WO `golden.make_inputs` calls `cases/common/golden/generated_inputs.py::generated`, which uses that operand cache; the retired private WO fixture is not the current data path. Layer runners use the run root for actual output exports and predecessor reads, not model selection. Without a supplied run root, execution-time setup runs the real L2 predecessor for L3, L20 for L24, and L20 then L24 for L25, using the allocated physical Devices. Each producer must pass its original complete golden and close its Worker before the consumer starts. A failed producer stops setup; it cannot publish accepted inputs. An explicitly supplied run root keeps its existing provenance checks. Never fabricate predecessors or imply that changing a cache/work path selects a different model. Direct Python callers retain their explicit environment/path contract. Keep each model in an isolated process/library root and rebuild bindings after commits before another acceptance sweep.

For L20/L24/L25, Daily CI runs `cases/layers/l25_c1_reuse/test_l25_c1_reuse.py` and `cases/multilayers/l20_l24_l25/test_l20_l24_l25.py` with `--manual include`. Per-PR CI excludes both tests. L20 and L24 retain their runners, golden functions and native exports; the L25 fixture calls those runners directly, executing their complete checks before accepting predecessor files. Avoid duplicate standalone pytest wrappers for the same L20/L24 work. Retain the resident three-layer chain as well: it checks device-backed cache, selected IDs, `x` and `pre_mix` handoff with an independent recursive CPU reference and its own original comparison rules. When changing this coverage, rerun both retained entries with `DSV41_RUN_ROOT` unset and preserve each predecessor's golden results, communication evidence, native manifest and downstream provenance. Sum-of-case durations does not establish parallel wall-clock savings.

## Required verification evidence

- Query actual windows: the selected model's last Core must exist and its first out-of-range Core must be rejected. For the 30-Core/four-PE example this means Core29 roundtrip, Core30 rejection and `[30, 4]` in each selected Device's actual SRAM records. A matching source JSON or passing numbers alone does not prove the loaded model.
- Compare canonical library hashes before and after the profile build, and record the selected Host/PE/context paths and hashes. Keep default and test configuration results separately labelled.
- Preserve full source dimensions and the assigned participating Device set. Map original logical stages to actual native phases and retain the selected source's terminal, replica and protocol requirements; do not import a historical run's field count. Record changed invocation counts when inter-Device communication requires decomposition. A larger default model does not satisfy a smaller selected topology merely because unused Cores left the numbers unchanged.
- Capture uses libraries built from the same current source and selected model. If a separately authorized instrumentation watchdog variant is needed, preserve the 30-Core fixture choice, isolate its build root, record its exact changes and actual loaded hashes, and distinguish it from ordinary numeric validation. Do not reuse a previous branch's private capture runtime.
- Report exact caller-selected checkout/fixture hashes, topology, run identity and actual acceptance scope. New execution traces come from the new run; old captures remain historical evidence. This reference supplies no destination branch, push or PR authorization.

## CI resource and path portability

The four-reticle shared-GM topology is deterministic: Devices 0..3 share domain 0 and 4..7 share domain 1. The bug fixed by [PR #3557](https://github.com/hw-native-sys/simpler/pull/3557) is CI allocation, not uncertain sharing within that topology. A pool of 0..15 with first-free selection can assign 5..8 to one four-reticle case when Device4 is busy. That selection crosses domains. The fix leaves runtime topology and operator checks unchanged and requests `pytest.mark.device_count(4, aligned=True)`. Consume the resulting `st_device_ids` in the actual Worker and every production binding. The scheduler waits for a complete aligned block in a fragmented pool and rejects a pool that can never satisfy the request before launching a child. Ordinary unrelated one-Device jobs keep their allocation behavior.

Check the whole allocation chain, including imported resident producers, cache-writeback/read-latest helpers and layer fixtures. A helper's default `(0, 1, 2, 3)` can remain a direct-call default, but a test allocated another domain must explicitly forward its physical list. For an Endpoint owned by child `c`, use the selected physical `device_ids[c]`; source logical owner numbering and native child indices are separate. For reordered participants such as `[11, 8, 12]`, the source at child 1 is D8. Resolve its Core window with `deviceid=device_ids[1]` even when the reference example uses D0. Exercise the same reuse graph on a nonzero aligned domain. Each Device still owns its own Group IDs 0..7: shared GM does not create a cross-Device Group namespace.

Hand validation a full-size run on a nonzero aligned domain, such as 4..7, and source/route evidence that every executing kernel, endpoint and Group binding names the selected Devices. Do not infer this from a marker or from numerical success on 0..3. Retain negative admission checks for cross-domain selections and impossible device pools, and preserve the original whole-operator numerical and reuse checks.

Audit the expected placement as well as the launch. Reversing four child slots uses `3 - child`; the physical Device is then `device_ids[3 - child]`, not `3 - device_id`. Keep the original independent Core/owner checks and adapt their physical mapping rather than deleting a failing assertion. A static check that a call accepts `device_ids` does not establish that its downstream comparisons use the correct namespace.

Per-Device balance checks enumerate the actual selected list, for example counting `record["consumer"]["device"] == device` for `device in device_ids`. Iterating `range(4)` here silently counts the wrong physical devices outside domain 0. Do not replace every `range(4)` mechanically: PE numbers, child slots, local group indexes and logical owners may legitimately use that range. Trace the value's producer and consumer to decide which namespace it belongs to.

Ordinary pytest cases use the compiler's managed pinned PTO resolver. Never derive dependencies from `PROJECT_ROOT.parents[...]`, another checkout's location or a private download tree, and do not read/forward ambient `PTO_ISA_ROOT`. PR #3557 removes both the checkout-relative path and that environment override: its poisoned-environment check deliberately points `PTO_ISA_ROOT` at a nonexistent directory while cases still use the managed pin. A direct-call `pto_isa_root` parameter explicitly selected by a separate caller is a different contract; verify/record its actual pin rather than treating an arbitrary process environment as that selection. An explicit test profile is prepared only when the test executes, in pytest's external temporary/build root, and must record configuration and binary hashes. Test collection must not compile or initialize a Worker. Missing genuine layer predecessors remain a stated prerequisite; portable setup does not authorize fabricating their bytes or claiming a blocked numerical test passed.

After updating main, rebuild native bindings and isolated model libraries before new results. Review the current DFX schema at its producer/consumer boundary rather than assuming old `run_id` or `run_epoch` labels identify an execution. Join WSE records using their actual dispatch/kernel identities; the Ascend DFX identity changes in main do not authorize renaming WSE's protocol fields or accepting records from another run.

Standalone pytest runners calling `program.build` directly do not automatically use the scene-test compiler cache. At the test entry, reuse the existing native binary cache with keys covering the actual source and transitive headers, the loader-injected LINX entry header, compiler identity and actual flags, recipe variants, the selected PTO headers and Host architecture. Preserve the original compilation path for unsupported or instrumented variants. Reuse compiled bytes only; every case must still initialize, execute, synchronize and run its original complete golden. Record cold/warm behavior and distinguish a whole-session deadline from an individual kernel failure. Framework-managed binaries may use the existing ignored `build/cache/kernels` directory; fixtures, profiles and run records stay in external test scratch, and none belongs in the operator/case source tree.

For an explicitly authorized isolated source trial, substitute the actual candidate path before calculating a cache key. A cache lookup using the original source can return its binary before a later compiler wrapper ever sees the candidate. Record the actual compiled source/header identity and binary digest; a hit on a different source is not candidate validation.

## Failure patterns and required evidence

Use these demonstrated failure patterns as review prompts, not as a replacement for source-to-target correspondence or the original whole-operator golden.

| Failure pattern | Cause and migration correction | Evidence to hand validation |
| --------------- | ------------------------------ | --------------------------- |
| Four-Device private runs pass but parallel CI fails admission | Four free IDs may cross GM domains. Request one aligned domain and retain Device-local Group namespaces. | Fragmented/impossible-pool scheduler regression and a full-size run in a nonzero domain; no kernel starts for an unsatisfiable request. |
| An aligned marker exists but another test's Devices are used | A runner, resident producer or layer fixture still constructs Devices 0..3. Thread the actual allocation through every public launch and binding boundary. | Normal parent dispatch and actual Worker/kernel/Endpoint Device IDs agree; do not infer this from the marker alone. |
| Cache publication or read-latest rejects a region or traps | An Endpoint labels `child` as its physical Device, or a nested prepare falls back to default IDs. Bind `device_ids[child]` and forward the same ordered list to cache, collective and consumer helpers. | Preserve the original logical cache owners; reproduce the binding failure before the fix, then run the original complete cache/writeback cases and reuse checks. |
| Remapped placement or balance assertions fail before precision checks | Expected data still computes `3 - device_id` or counts physical `range(4)`. Derive physical expectations from the selected list, preserving independent child/Core formulas and per-Device counts. | Keep the red record; check a nonzero/permuted list and reject an unbalanced example, then rerun all original operator cases. A Host formula check alone is insufficient. |
| Copied guidance cannot build/register a native callable | An incomplete build example or invented sync name was copied as an API. Check the selected binding signature; include signature/binary and use a native Group handle with lane.sync(). | Compare examples with actual operator build calls and native headers; check every required argument and referenced file, not only Markdown formatting. |
| A successful profile probe is reported as the pytest topology | The standalone builder input and execution fixture selection differ. Record the case-selected configuration and actual loaded library identity. | Verify supplied-profile matching and actual Core bounds; do not claim a TEST_CONFIG run when pytest selected L25 or the standalone Q profile. |
| A private checkout works but CI cannot find PTO or a model | Test setup relies on workspace parents, an ambient PTO override or an already-created profile. Ordinary pytest uses the managed pin and execution-time isolated profile setup. | Run a whole-operator case with `PTO_ISA_ROOT` deliberately nonexistent, plus ordinary parent scheduling without private setup. Verify the actual managed pin, selected topology and binary identity; collection remains free of builds and Workers. |
| A layer raises KeyError for DSV41_RUN_ROOT before launch | A private launcher supplied a directory that ordinary CI never creates. Allocate an external per-test root during execution and generate genuine required predecessors with the same allocated Devices before consumer Worker initialization. | Reproduce under normal parent dispatch with no DSV41 environment; preserve original golden, reject failed producers, check handoff provenance and keep collection free of side effects. |
| Parent dispatch passes but the verifier sees zero tests or misses artifacts | Resource children own their pytest execution and scratch; parent-only JUnit/basetemp assumptions are invalid. Use inherited external TMPDIR and supported strict child receipts. | Verify the selected child node IDs and original checks, reject missing/foreign receipts, and match profile/DFX by run identity. Preserve aggregation failures separately from kernel failures. |
| Static audit passes but real nonzero-domain execution exposes another assertion | Supported function signatures and text searches do not prove downstream values have the right namespace. Follow metadata into comparisons and reports as well as kernel binding. | Review the actual failure, preserve numerical acceptance, correct the narrow adapter and rerun affected full cases; update the handoff rather than preserving an overbroad static claim. |
| The pinned formatter still rejects a file after formatting it once | Some function-like macro sequences need successive formatting passes. Run the exact CI formatter until the file is stable, then check it with dry-run and warnings-as-errors. | Keep the macro tokens and preprocessor structure unchanged; record format-only equivalence separately from functional edits. |
| Complete cases pass alone but the normal suite exhausts its session budget during repeated builds | Standalone builds bypass the existing compiler cache. Integrate its source/header/compiler/recipe identity and locked binary storage at the test entry; retain actual execution and all original comparisons. | Preserve the timeout baseline, verify cold and reused binaries with complete cases, and record suite time separately from kernel time. Do not cache outputs or adjust numerical acceptance. |

Preserve the distinction between deployment, test-adapter and numerical failures. Do not weaken a golden to fix an allocation assertion, change the partition or PTO arithmetic to repair a descriptor ID, or declare a blocked layer accepted because its operators passed. New-base acceptance needs freshly rebuilt libraries and new run evidence; previous passing records remain historical. The migration handoff specifies these checks, while the validation workflow executes them.
