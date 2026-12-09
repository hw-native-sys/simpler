# Report-only delivery requirements

## Select observations before running

Ordinary native simulation is the default for validation and swimlanes. Use actual runtime scheduling, kernel, DMA and Block/Group synchronization records; no DynamoRIO or full/remote application-access collection is required. Ordinary traces must retain their real run identity and unmodified clock. Full memory collection is opt-in only when the user explicitly requests per-access replay; do not start it merely to populate an HTML entry or package.

In ordinary mode keep `memory_replay.html` as a concise **not collected** status entry, optionally linking observed DMA transfers/byte counts and execution traces. Distinguish runtime DMA observations from PE load/store replay. No synthetic access stream, empty fake player or claim of full replay acceptance is permitted. Record memory capture/replay as **not requested**, separately from ordinary numerical/protocol and swimlane PASS. This status page is an intentional scope choice, not a failed required replay.

## Separate work from delivery

The input is an existing native operator and its source contract plus an independent golden. For kernel-lib migrations, retain the original operator/deployment as the reference authority. This skill validates the submitted implementation; it does not perform source migration. Compile, generate fixtures, probe APIs, collect raw captures and retain diagnostics in the assigned work directory outside `workspace/output/`. Sources remain in their worktree.

Record one batch start time and create `workspace/output/YYYYMMDD_HHMMSS_ffffff/`, using `Asia/Hong_Kong` (UTC+08:00). All operators in that batch use the **same timestamp root**, each in a subdirectory named after the operator. The timestamp root has only a Chinese index README and operator directories; every operator owns its four report entries, guide and assets:

```text
workspace/output/<run-start-timestamp>/
├── README.md                         # Batch index linking both operators
├── wo_projection/
│   ├── README.md                     # Environment and usage for this operator
│   ├── deployment.html
│   ├── memory_replay.html
│   ├── kernel.perfetto.json
│   ├── execution.perfetto.json
│   ├── run.html
│   └── assets/                       # WO dependencies only
└── window_qkv/
    ├── README.md
    ├── deployment.html
    ├── memory_replay.html
    ├── kernel.perfetto.json
    ├── execution.perfetto.json
    ├── run.html
    └── assets/                       # window_qkv dependencies only
```

Do not give each operator a different timestamp for the same batch, combine multiple operators in the same four entries, merge their root traces, or share replay assets across operator directories. Within one operator, cases/generations can have their own replay selections. All runtime/report links resolve **inside that operator directory**; opening it does not require sibling operators or the development checkout. Record distinct real capture/run identities; moving old reports is not a requested simulation rerun.

Do **not** export source files/repositories, compiled kernels, build directories, environments, fixtures, probes, scripts, raw JSONL captures, dumps, debug logs, patch archives or an `evidence/` directory. JS/CSS implementing the player and actual playback payloads are allowed dependencies, not operator-source exports. Retain only assets that a report/player actually uses. Inline concise versions, source/input hashes, capture identities and validated metrics in HTML; do not copy large working result objects or diagnostics merely to satisfy an old link.

When cleaning an existing export, first resolve player dependencies and preserve final native implementation code in its source worktree. Prepare and validate the report-only replacement, then delete the obsolete exported contents. Do not leave a hidden backup/export archive inside `workspace/output/`.

## Chinese README and deployment report

Each operator’s Chinese README links its own four report categories, including both kernel/execution JSON views, explains opening HTML/Perfetto and complete-folder extraction, and records batch start/timezone, baseline revisions, simulator mode, operator identity, actual new capture IDs and result limits. The timestamp-root README indexes operator guides and their separate reports. Link this common run guide and downloadable archive from `workspace/output/README.md`. Do not advertise scripts, fixtures or environments that are no longer exported.

Derive `deployment.html` from actual orchestration, callable registration, allocation and bindings, cross-checked against observed calendars and placement. Show entry/config names and child IDs, reticle/device_id versus child worker_id, Core/PE mapping, shapes/dtypes, partition axes, private SRAM ownership, shared GM exchange and producer/consumer dependencies. For group migration, show each system ID's ordered physical members and the original block/lane barriers retained inside each entry. Explain DMA completion, event release and acknowledgement before buffer reuse. Preserve the original collective, reduction order and required replicas; disclose changed payload transport. Source names/hashes and parsed API fields can be shown as provenance; omit full source listings and source-file links.

The deployment entry must include the [interactive physical-Core overview](deployment-visualization.md): four reticles with 30 visible Cores each for this target, explicit idle Cores, task/stage colors and per-Core tensor/PE details. Read that reference when building the report. A prose description or placement table alone does not meet this requirement. Validate its derived placement against actual observations and test its controls after packaging.

## Opt-in Simpler native memory replay

This section applies only after an explicit request for application-access replay. Skip its collector, instrumented rerun and player checks for ordinary validation.

Use the selected Simpler checkout's actual collector and native renderer. Read its `src/wse/docs/sram.md` and current CLI help. Current capture is `simpler_setup.tools.wse.memory_capture --mode all`; render with `simpler_setup.tools.wse.memory_report`. Rebuild kernels under the capture launcher so instruction probes exist. Never substitute static placement, reduced operator sizes, declared-only footprints or fabricated accesses for executed observations.

Inspect actual client compile/link flags: an unoptimized client/debug SDK can make full matrix capture impractical; the official SDK exposes optimized libraries through `RelWithDebInfo`. Bound the complete launcher process, not only TaskHandle.wait, and preserve failed attempts in the working directory. Use a distinct client build path rather than replacing a library loaded by a running capture. Keep DMA capture unfiltered: current task selection cannot attribute DMA completion records.

For new local AArch64 collector builds, use the installed DynamoRIO 11.91.20756 SDK: set `DynamoRIO_DIR=workspace/deps/dynamorio/11.91.20756/sdk/cmake` (resolve from the workspace root), and run that same SDK's `bin64/drrun`. The user requires retaining `drmgr_register_exit_event`; do not replace that interface to accommodate an older SDK. The original target collector has been built successfully without source changes against this SDK. Historical/in-flight builds using the retained 11.3 SDK remain separate, reproducible artifacts: record their actual client/source/SDK hashes and do not silently relabel them as 11.91 captures. The old registration incompatibility also affected the pre-group main baseline; it is not evidence of a group synchronization regression. Establish actual native grouped all+sync capture for a new client before expensive operator collection; an ordinary simulation pass does not establish collector compatibility.

Use a representative full-dimension instrumented case for replay; other required numerical and reuse cases still need real execution. Distinguish their run/capture IDs and source/input hashes in the report. Include actual local/remote SRAM, GM and Host paths, exact DMA row ranges, issuers and completed request identities where collected. Playback is an access/placement view, not a full memory-content snapshot or numerical re-execution.

Validate annotation extents against the actual bound arena, not just its named logical tensors. If a native access reaches a genuine alignment gap or reserved arena tail, first prove that range from the unchanged allocation/source contract, then label it explicitly as padding/reserved bytes in the operator-local report adapter. HC_QA exposed an omitted 512-byte reserved tail at this seam. Keep logical dtype/shape separate from byte allocation extents; do not enlarge logical tensors, suppress diagnostics, change measured footprints or alter kernels just to make correlation pass. Recheck full native payload/index/diagnostic acceptance after correcting annotations. An access outside the real allocation remains a defect.

For L3, the root native multi-device renderer is a **GM-only accounting table**. Per-dispatch selection through `memory_events._dispatch_capture` excludes Host copies because they have no dispatch identity. Produce both actual dispatch players and full-device Host deployment players: correlate each full device stream with all its actual dispatch intervals before native display selection. Core/PE display selection retains Host copies but excludes DMA, so preserve separate unfiltered dispatch pages for DMA. Do not invent Host-to-dispatch attribution.

Put native players and their embedded/external payloads in `assets/`; provide one `memory_replay.html` selector/index. Keep actual controls (Next/Previous, seek, Play/Pause and path filters) usable offline. Preserve data completeness and diagnostics. No player may fetch a removed `capture/`, raw record, source or work-directory file.

Test the selected branch's actual player semantics. Current native LINX players expose interval begin/end as separate steps: a playback frame index is not necessarily an access index, and two boundary frames are not two duplicated transfers. Check the real interval/phase, DMA request and overlap details when exercising seek/step/filter controls. Adapt validation assertions to the native API without modifying the player or dropping observations to satisfy an older harness.

For large whole-layer captures, measure the actual JavaScript engine's string/JSON limits before rendering a single full-device page. A native renderer emitting a page successfully does not prove its embedded payload can be parsed: the local V8 limit observed here is 536,870,888 characters. If necessary, divide each device's complete correlated stream into ordered temporal pages, targeting payloads below 230 MiB and complete HTML below 256 MiB. Keep the native player implementation, original access values, `source_index`, physical ownership, measured timestamps and scope identities unchanged. Preserve every access exactly once across that device's pages, including DMA and Host copies; retain initialization and terminal observations in their actual temporal positions. Mark scopes crossing page boundaries as partial rather than inventing kernel boundaries or attributing Host copies to a dispatch. Keep trace references consistent with the retained native indices. Prove complete, disjoint coverage and execute the real JavaScript parser and controls for every final page; test the selector and local dependency closure too. Do not downsample accesses or claim graphical-browser acceptance from a minimal-DOM test.

Bound and collect renderer/audit subprocesses as well as the capture launcher; a completion log marker does not establish a successful process exit. If a supervisor remains waiting after a real child finishes, preserve the already-rendered bytes, diagnose the tool lifecycle and resume their independent audits in isolated work jobs. Do not relabel a report supervisor wait as a numerical/capture failure or unnecessarily replace a successful capture.

Distinguish DynamoRIO capture scopes from native runtime entry intervals. Match their task/block/Core/PE identities using the native correlator's actual containment contract: an instrumented scope can begin later and end earlier than its enclosing entry. Preserve both original bounds, and verify native event objects against their genuine dispatch source; do not force equal timestamps, clip entry anchors or rename observation windows as kernels. In a multi-device package the unique access key is `(device_id, source_index)`; each device retains its original index space. Repeated complete scope/trace anchors across temporal pages are allowed, while access records must remain disjoint.

A linked trace is a dependency too. Either retain the required compact per-player trace in `assets/`, or link the single operator-level trace. When sharing/repacking a trace, remap native `slices[].event_index` and DMA `dma_event_index` references to the correct retained events; verify physical issuer, request ID, absolute timestamp and duration. Preserve playback payloads except this explicit link/index mapping. Do not label a new trace with stale event indices.

Check indirect references too: PE access `slice` and empty-PTO-call `slice` indices can change in a page-local slice array. Resolve them through that page's `slices[].event_index` and prove they still identify the same original native kernel event and physical task/block/Core/PE; comparing only the integer index is insufficient. Compare all other payload values using JSON representation rules (for example tuple ranges become arrays, and native uint64 sync values use the renderer's lossless decimal strings). Keep these conversions distinct from changing measured values or ignoring an association field.

## Perfetto and run results

Export actual intervals and events with the native exporter. Preserve capture identities, clock domains, real stage gaps and selected detail level. Same-host monotonic captures can share one measured origin; separate independent simulator instances in their process/thread namespaces, even if both use device IDs 0–3. Do not imply that independent instances share hardware. Cross-host alignment requires measured evidence.

For group-enabled operators, also use the native `group_trace` converter to validate actual barrier rounds and include arrive/release waits and flows in that operator’s trace. Check all members arrive before release and a PE stays in the same original kernel entry across in-entry barriers. Group baseline traces cannot substitute for the migrated operator's own records. Keep system group IDs, ordered rank/member identity and lease/epoch provenance available in the reports; never fabricate releases for failed/aborted captures.

Keep physical device/Core/PE/role lanes stable across dispatches and generations. Namespace **both pid and tid**: Perfetto imports thread IDs globally. Validate the reverse mapping from each tid to one physical instance/lane/role. Namespace flow IDs, preserve paired endpoints, and deduplicate metadata by `(name,pid,tid)` rather than full JSON. Native sort indices change when a dispatch has DMA lanes; choose one canonical physical Core/PE/DMA order.

Use the [Perfetto semantic acceptance checks](perfetto-acceptance.md) for PID/TID ownership, named physical endpoints, in-entry group placement, readable kernel names and explicit idle-reticle accounting. Passing numerical tests, event counts or player-control DOM tests does not establish that the exported Perfetto topology is correct.

Deliver two JSON views per operator using the [split-view contract](perfetto-acceptance.md#separate-kernel-and-execution-json-views). A compact kernel/DMA/calendar/synchronization overview is suitable. Required application access detail stays in the native replay payloads. Compare exported kernel counts, absolute timestamps/durations, DMA identities and flow pairs with the original working records before cleanup. Describe functional CPU elapsed time accurately; do not claim hardware cycles, bandwidth or overlap efficiency.

`run.html` presents actual compile/execution outcomes, full dimensions/shards/replicas, original golden provenance, input kind/seeds/hashes, tolerances, counts, exactness and errors. Include SRAM ownership/range checks, physical placement, DMA bounds/completion, producer/consumer ordering and two generations reusing buffers. State expected foreign-Core rejection separately. Show concise original error messages and corrections rather than exporting logs. Embed environment revisions/tool versions and capture/source lineage; indicate any source-only formatting differences between captured and final tested code.

## Package acceptance

Before publishing or replacing an export:

1. Check that the timestamp root has only its index README and operator-named directories; check the seven-entry allowlist (README, three HTML reports, kernel/execution JSON, assets) separately for each operator. Reject forbidden files, mixed-operator content and unreferenced assets.
2. Open/parse every HTML, resolve href/src/iframe/selector/CSS/JS references within the package, and reject missing or external working dependencies.
3. If memory replay was requested, parse every native payload, check complete coverage/diagnostics/source identity and exercise actual player controls. Otherwise verify the memory entry explicitly states not collected and makes no per-access replay claim. Distinguish DOM checks from graphical browser checks.
4. Validate trace parsing, counts, stable globally unique lanes, metadata, flows and absolute timing. Require every event/flow endpoint's pid/tid to match its named physical process/thread and group waits to match the enclosing kernel’s physical lane and interval across the two views. Check every rewritten replay-to-trace index against its target event. Confirm payload values were preserved.
5. Write the concise acceptance result into `run.html` and Chinese README. Then delete obsolete exported sources/builds/fixtures/probes/debug logs and staging directories; repeat the package-only checks after the original tree is gone.

For explicitly requested replay, a missing playable dependency or failed/unsupported capture remains incomplete. A broken report in either mode remains incomplete. Fix the export without weakening the numerical or deployment contract.

## Downloadable archive

After simulation outputs and all four reports are finalized, package the **entire timestamp directory** as `workspace/output/<timestamp>.zip`, with one top-level `<timestamp>/` directory. Include the common Chinese index README and each operator subdirectory with its own guide, four reports and necessary assets. Do not flatten operator folders or introduce a combined trace/report at the timestamp root. Keep the ZIP outside the directory being archived, so it cannot include itself. Do not add working sources, environments, fixtures, builds, probes, raw captures or logs to the archive.

Run `scripts/package_reports.py` from this skill. It creates the ZIP and sibling `.zip.sha256` checksum only after layout/link checks; it then verifies every archived file hash, extracts into a fresh temporary directory and checks the extracted run/operator layout and each operator’s independent local dependencies. Publish the final archive/checksum after these checks, not a partially written ZIP. A generated archive is not proof of numerical correctness: the earlier operator and real playback checks are still mandatory.

Keep original native payloads and event indices unchanged. The archive must open offline after extraction using only its own files; retain each linked native trace or the already-verified remapped operator trace. Finalized reports should not contain machine-local absolute runtime dependencies. Compare extracted bytes with the already-tested original pages/controllers; rerun controls when packaging changed their bytes or links. Never claim graphical browser testing based on a ZIP/hash or DOM check.

Add Chinese guide, ZIP download and SHA-256 links to `workspace/output/README.md`; return the direct archive link and file size in the final handoff. Explain extracting the complete folder before opening HTML. Do not put a self-referential ZIP checksum inside the archive. Keep the original report directory available alongside the download. If reports change after packaging, repeat affected checks and regenerate both archive and checksum.

## Whole-layer serial-chain delivery

The final `l25_c1_reuse` swimlane must come from one actual complete native layer execution, with a single layer run/capture identity and measured monotonic origin across all stages. Connect actual upstream device outputs to downstream native inputs, including cache/window updates, FA, WO, routing and FFN; Host orchestration may coordinate tasks but cannot substitute intermediate numerical computation. Component runs remain component evidence and cannot be stitched into a claimed layer execution.

Deliver both full-layer `kernel.perfetto.json` and `execution.perfetto.json` in the layer child of the separately assigned chain timestamp batch. Kernel shows actual entry intervals; execution shows real scheduling, DMA and synchronization with cross-stage correlations. Keep the same physical reticle/Core/PE lane identities across component stages. Keep co-located fused entries intact. For an unavoidable inter-Device collective, disclose its native publication/consumption decomposition and map every measured phase to the logical source entry; never invent internal substep durations. Trace namespaces must distinguish native invocation/lease generations when IDs are reused. Audit stage coverage against the actual orchestration, register semantic entry names and preserve true gaps/overlaps without shifting independently captured runs to hide missing links. A whole-layer golden/protocol check and complete ordinary native traces are required for chain acceptance. Replay completeness is additionally required only when per-access memory replay was explicitly requested.
