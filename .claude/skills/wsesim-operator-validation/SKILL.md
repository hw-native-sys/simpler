---
name: wsesim-operator-validation
description: Build and validate existing native Simpler WSE operators and composed layers against independent golden references, collect ordinary wsesim execution diagnostics, generate deployment/Perfetto/result reports and explicitly requested memory replay, and package the completed report directory as a downloadable ZIP. Use for operator verification and simulation delivery, not source migration.
---

# Validate operators and deliver simulation reports

## Inputs and boundaries

Take existing native operator sources (`incore/`, `orchestration/`, registration/bindings), their contract, an independent golden/input cases, selected Simpler checkout/branch and writable work directory. For kernel-lib migrations, the authority remains the **original** operator and examples at the recorded revision; migrated results are not an oracle. Other native WSE operators require an explicit independent reference.

Read repository instructions and record actual revisions, dirty state, toolchain, ISA pin and topology. The current target is `publish/groupsync-operators`, rebased onto the validated `publish/groupsync` runtime, using mainline's native LINX CPU backend, whose shared default is 36 Cores per reticle. For L25 use the independent 30-Core fixture under `tests/st/wse/`, giving four reticles ×30 Cores ×4 PEs; follow [explicit model selection](../kernel-lib-to-simpler/references/wse-test-configuration.md), isolate its cache/libraries and verify the actual loaded topology. Never change the shared default to fit the test. Record both runtime and operator revisions; validate the actual current operator source and rebuilt bindings. Preserve original inputs and submitted computation/deployment semantics unless fixes are authorized. Harness/capture corrections stay in the work directory; authorized runtime integration fixes belong on the assigned branch. Return defects with a repro to the migration owner; do not silently split kernels, remove barriers, drop replicas or weaken tolerances.

## Default observation mode

Use ordinary native simulation with existing DFX and sync tracing. Export deployment, numerical/protocol results and separate kernel/execution swimlanes from that run. Do not launch DynamoRIO, build a memory client, collect full/remote application accesses, or extend watchdogs automatically. Requests for validation, swimlanes or the four-report package do not authorize full memory capture. Enable it only when the user explicitly requests application-access replay; the optional capture instructions below apply only in that mode.

Retain the four-entry package layout. Without requested memory collection, `memory_replay.html` states **not collected**, explains the selected ordinary mode and links genuine DMA/sync observations. Do not fabricate a playable per-access replay or mark ordinary numerical/swimlane validation failed because this optional capture is absent.

## Build and close numerical/protocol checks

Follow [operator validation](references/operator-validation.md). Use the selected checkout's local venv and pinned offline dependencies. Rebuild Host/PE runtimes together after ABI changes; compile native sources with `KernelCompiler`, register callables and run actual `wsesim` Workers. Establish the required subsystem baseline before full operators.

Run original dimensions, cases, shards and replicas against the independent golden, preserving original tolerances and exact discrete comparisons. Check executing-Core SRAM ownership, observed placement, ordered/single-entry group barriers, DMA rows/ranges/completion and acknowledgement before reuse. Exercise two distinguishable generations and a meaningful zero/boundary input. Keep sources, builds, fixtures, raw observations and diagnostics in the work directory.

Before execution, audit the original-to-target verification mapping: original case/alias declarations, inputs and shared generators, independent golden/final checks, output reconstruction and applicable Host contract tests. Keep their logic and acceptance rules consistent with the selected kernel-lib revision; only adapt native execution, output collection, imports and caller-provided paths. Missing source checks remain gaps, even if added platform tests pass. Record original verification and additional placement/Group/DMA/reuse checks separately; follow [verification fidelity](references/operator-validation.md#verification-fidelity).

For the balanced four-reticle target, check per-stage participating logical owners against actual device/Core/PE records and memory bindings. The current directed-output WO has 16 producer owners and 20 output/reduction owners on **each** reticle; derive required replicas and stage roles from its selected source rather than importing an older allreduce/gather contract. Do not accept a 30/30/4/0 compute distribution because final numbers passed. Record justified topology/affinity exceptions explicitly; configured devices alone do not prove their participation.

Also compare the source and migrated submission/dependency graphs. Originally independent reticles must participate in the same native stage without an added Host completion boundary between subsets. Check actual submissions, compute entries and group leases; numerically correct sequential batches do not pass concurrency acceptance. For C1 FA, reject a device0/1-only attention batch followed by a device2/3-only batch. Require all four reticles' active compute owners in one grouped attention invocation and inspect real entry/group timing; an OS scheduling delay is distinct from an explicit dependency. Never realign separate captures to imply concurrency.

## Repository operators and complete-layer tests

For native code integrated under `tests/st/wse/host_build_graph/dsv41/`, follow [repository ST acceptance](references/repository-st-validation.md). It gives executable standalone and complete L25 commands, inherited external work/fixture roots, binding rebuild rules, actual 30-Core topology probes and physical quartet checks. Accept each original-size operator first, then connect real device outputs through one native layer session. The initial integrated suite has eleven operator test functions (47 internal case executions) and one complete-layer test; record the actual revision's cases and inspect child results.

A complete L25 pass requires genuine verified L20/L24 producer inputs, every logical source entry mapped to its actual native communication phases, all 110 original terminal fields, the current source-derived replica/bridge contract and one four-reticle C1 attention invocation with its declared Device-local ordered groups/rounds. The current mixed-revision integration declares 60 native calls and 33 internal checks; neither counts alone nor historical successful runs establish its acceptance. Missing predecessor skips and partial chains are not acceptance. Preserve source file sets/hashes across collection and execution; all generated material stays outside the checkout. Repository regression verifies numerical/protocol integration; report delivery uses ordinary diagnostics by default; only explicitly requested per-access replay requires the optional memory-capture steps below.

## Generate report entries from the selected observation mode

Read [report requirements](references/deliverables.md) **before execution**, so all needed evidence is collected. Record run start once, using `Asia/Hong_Kong` / UTC+08:00, and create `workspace/output/<YYYYMMDD_HHMMSS_ffffff>/` for reports only. Retain a parent-assigned run identity. One validation batch shares one timestamp root; each operator has its own named child directory, for example `workspace/output/<timestamp>/wo_projection/` and `window_qkv/`. Keep each operator’s captures, four report entries and assets separate; never combine independent operators into shared reports, traces or player assets. The timestamp root contains only a Chinese index README and operator directories. Independent workers stage their own candidates in work directories before copying into the assigned operator child.

For a single-operator-to-layer campaign, reserve **two batch identities**: one timestamp root for all standalone operator deliveries (operator-named children), and a second timestamp root for the composed layer delivery (a layer-named child). Reuse the assigned standalone batch when more components become ready; do not create another output root per operator, agent, retry or intermediate phase. Keep retries and partial diagnostics in the work directory. Record distinct actual execution/capture IDs inside the relevant reports.

| Entry | Required content |
| ----- | ---------------- |
| `deployment.html` | Actual orchestration/bindings, interactive 120-Core view, idle Cores, tensor/PE details and group dependencies; follow [visualization](references/deployment-visualization.md). |
| `memory_replay.html` | Ordinary mode: explicit not-collected status and links to real DMA/sync evidence. Opt-in memory mode: native playable pages from actual full-dimension application-access capture. |
| `kernel.perfetto.json` + `execution.perfetto.json` | Two importable views: actual kernel entry intervals; scheduling, DMA, Block/system-group waits and flows. Preserve one measured clock origin; follow [split-view rules](references/perfetto-acceptance.md#separate-kernel-and-execution-json-views). |
| `run.html` | Real build/golden/protocol results, source/input/capture provenance, failures, limitations and package acceptance. |

Each **operator child directory** contains its own Chinese `README.md` with environment, links to four report categories (including both Perfetto JSON files), opening/extraction instructions and result limits. Put only that operator’s necessary player/view data, compact native traces and JS/CSS in its own adjacent `assets/`. The run-root README links to these separate operator deliveries; do not put combined report entries at the timestamp root. Do not export source, build, fixtures, probe, raw JSONL, logs, environments or development scripts.

Check local dependency closure and trace counts/lanes/timing/flows. When memory capture was explicitly requested, also check payload preservation and trace indices and exercise every packaged native player. Otherwise mark per-access replay not collected. Distinguish DOM tests from graphical browser checks. Compilation or a small subsystem baseline is not full operator acceptance. Report failed tests and unavailable evidence honestly.

Apply the [Perfetto semantic checks](references/perfetto-acceptance.md) before claiming swimlane acceptance: named process/thread ownership must match every event and flow endpoint, physical kernel/group/DMA lanes must agree, and configured but idle reticles must be explained. Counts, unique TIDs and working replay controls alone are insufficient.

## Package for download

After simulation/report generation and package checks finish, freeze the directory and create its sibling ZIP **as part of delivery**:

```bash
python3 .claude/skills/wsesim-operator-validation/scripts/package_reports.py \
  workspace/output/<run-start-timestamp>
```

The helper checks the run-root index and every operator’s report-only layout and local dependency closure, packages the complete timestamp directory with separate operator children, verifies archive content hashes, extracts to a fresh temporary directory and rechecks extracted reports. It produces `workspace/output/<timestamp>.zip` and `<timestamp>.zip.sha256`; neither belongs inside the report directory or `assets/`. Compression must not rewrite native payloads or event indices.

Follow the [archive/download contract](references/deliverables.md#downloadable-archive). Update `workspace/output/README.md` with Chinese report-guide, ZIP and SHA-256 links. Return a clickable archive link and verified results/limits. If reports change, repeat affected checks and regenerate ZIP/checksum. Delivery is incomplete until its downloadable archive has been verified.
