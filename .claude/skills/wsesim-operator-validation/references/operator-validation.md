# Native operator validation and observation

For checked-in DSv41 operator and complete-layer tests, use the concrete [repository ST procedure](repository-st-validation.md). Its scoped external workspace replaces the old work-local generator redirects below; do not monkeypatch repository reference modules or import historical validation scripts. Keep the source tree immutable during tests.

## Environment and build

Resolve the assigned native program and selected Simpler checkout, not an older migration or stale binary. Read `AGENTS.md`, `CLAUDE.md`, actual simulation configuration and `pto_isa.pin`. Record revisions, local changes, tool versions and input provenance. Use a project-local `--system-site-packages` venv with available local dependencies; never mutate global/user packages or assume network access.

Original `generated_inputs.generated()` writes its cache into the input library's `build/` directory. Redirect the generator to the assigned work fixtures **before importing golden modules**; `from ... import generated` captures an alias. Reuse the original `_generate` algorithm/seeds, record input hashes and verify all aliases/callers use work paths. Do not silently populate the original checkout while claiming isolation. If an accidental cache was created, preserve verified work copies and remove only files attributable to this run after coordinating readers.

Group ABI changes require rebuilding Host/PE runtimes together, using the checkout's supported offline target, for example:

```bash
python -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings=build.targets=build_package_wsesim -e .
```

Compile all delivered sources through `KernelCompiler`, register correct entry/config/children and initialize actual Workers. After group runtime changes, establish the native `tests/st/wse/host_build_graph/groups` baseline on wsesim. Its integer workload is not operator acceptance. A small actual PTO matrix/quantization probe should expose Tile-assignment, alignment or scale-layout mistakes before full arithmetic.

For native LINX integrations, verify `pto_isa.pin`, the runtime build metadata and kernel target/entry markers all agree with the selected branch. Use native LINX views/Tiles and the loader's actual PE binding; the old A2/A3 Tile assignment API and previously compiled ELF images are not valid substitutes. Run a genuine native matrix/load/store case on nonzero/noncontiguous physical PEs together with system groups, local Block synchronization and DMA. Check current local-transport Worker configuration. Rebuild any capture-only watchdog variant from the current source/pin: an old variant with matching filenames is not ABI or target evidence.

## Numerical and ownership acceptance

1. Run original dimensions, shard counts and named cases where available. Missing production fixtures are a stated limitation, never fabricated recording acceptance. Exercise a meaningful zero/boundary case and at least two distinguishable generations through the **same** buffers.
2. Use original independent golden calculations with identical logical inputs. Check input/weight hashes, logical ordering, quantization codes/scales, floating-point tolerances and every required replica. Do not demand floating bitwise identity unless required, relax a genuine failure, or copy candidate arithmetic into the oracle.
3. Check every Tensor/view against the executing physical reticle/Core's application SRAM, bounds and simultaneous lifetime overlaps. A slice does not move bytes. Verify observed Core/PE placement separately from final numbers. Count real Chip/Core ABI descriptors.
   For uniform standalone work on four reticles, audit per-stage owner counts and bindings across all four devices: WO has 64 compute ranks (16/device) and 80 gather ranks (20/device). Preserve logical rank order while checking physical endpoints; a valid total of 64 or 80 does not prove balanced placement. Confirm the fourth reticle has actual corresponding kernel, group and DMA evidence. Layer affinity constraints require their own declared and observed placement contract.
4. Include an actual foreign-Core binding rejection when required. Preserve originating child stderr: parent `finalize_native_run failed` may hide the real kernel error. A failure may poison its endpoint; collect observations before fault injection and close the failed Worker rather than reading its tensors afterward.
5. Preserve commands, source/input hashes, metrics, errors and observations outside the report export. Freeze tested sources or document captured/final differences. For a fix, preserve a failing repro at the seam and accept only after it passes.

Use explicit state/events/barriers, not sleeps, poll counts or relative speed, as correctness evidence. Timeouts bound waits. Stop dependent work on material numerical or deployment violations instead of accepting altered semantics.

Treat the original concurrency graph as a separate deployment acceptance item. Check grouped invocation membership and Host submit/wait boundaries, not just per-reticle totals. An eight-ID workaround that serializes independent reticle subsets is a failure even when every golden and final owner passes. Merge compatible synchronization sets while preserving logical tensors/reductions, then obtain a new real run/capture. For C1 FA, require one attention invocation with all320 active PEs across four reticles and four correctly ordered20-PE head Groups per Device, including the original fixed barrier schedule. Audit measured compute overlap, complete round membership and no added inter-reticle dependency; distinguish OS scheduling skew from a dependency imposed by the program.

## Groups, DMA and lifetimes

Read the target's `src/wse/docs/groups-and-peer-dma.md`, `sram.md`, `wse/group.h`, `dma.h` and native group/DMA examples. Check physical `device_id` versus child index, original entry boundaries, ordered `(device,Core,PE)` membership, group bindings, local/lane barrier positions, reduction order and replicas. Each physical Device independently owns Group IDs0-7; shared GM does not merge their namespaces. Local BlockGroup uses none. Participants use one `submit_next_level_group` invocation. Retain co-located in-entry barriers. An unavoidable inter-Device collective requires disclosed publication/consumption phases with real Host completion ordering and Device-local Groups; preserve arithmetic, rank order, conversions and all replicas. Do not substitute final-owner-only reduction. The user allows merging compatible PE lanes to fit eight IDs: verify flattened-PE versus original Core rank, all-PE arrival order, identical barrier counts including empty/tail work, original arithmetic/replicas, acknowledgement-before-reuse and declared stronger ordering. Do not reject an authorized all-PE merge merely because it differs from the previous one-ID-per-PE convention.

Cross-reticle payloads use declared shared home GM and supported DMA to the issuing Core's own SRAM; same-device remote-Core SRAM sources are also supported. Peer-reticle SRAM DMA is unavailable. Check every strided row, domain/owner, extent, byte count, slot and submit/begin/complete sequence. Each PE has two event slots. `dma_wait` precedes consumption; `dma_release` frees a slot, not the data lifetime. All relevant reads must finish before producer overwrite or staging reuse. Device-local sync SRAM is not a system barrier.

Set `CallConfig.output_prefix` and use the existing sync-trace capture control. Native `wse_barriers.*.jsonl` files independently record each dispatch, including startup, Block and explicit Group arrivals/releases and actual kernel intervals. Sync-only capture does not require instruction tracing or chip level2. Render actual rounds with:

```bash
python -m simpler_setup.tools.wse.group_trace RUN_DIRECTORY groups.perfetto.json
```

Check complete ordered members, all arrivals before release, and each in-kernel barrier inside the matching dispatch/PE kernel interval; startup waits must remain separately identified. Check Device, Group binding/generation, round and the last arriving PE. Missing releases, missing footers and foreign-run kernels must be incomplete/mismatched, never silently joined. The native converter supplies measured waits/flows and checks completeness. Never render aborts as successful releases. Verify DMA occurs after readiness and completes before acknowledgement. The current 15-second missing/divergent-member bound is not a hardware-performance expectation: inspect originating errors and actual skew under instrumentation; do not weaken membership or relocate barriers to hide timeouts.

Collect a representative full-dimension real memory capture separately from other numerical/reuse runs if necessary; distinguish run/capture IDs. Follow [report requirements](deliverables.md) for Host/DMA page selection, SDK compatibility and replay. If instruction capture omits DMA-thread accesses, retain actual DMA completion observations separately rather than fabricating loads. Functional Host elapsed time does not establish hardware cycles or bandwidth.

## A complete layer and instrumentation watchdogs

A full-layer check uses one actual Worker/session and genuinely connects upstream device outputs to downstream inputs. Reusing different physical placements across stages requires actual data movement and a declared field/endpoint/range ledger. Audit each bridge against measured publication/readiness, per-PE DMA rows/slots/completion, acknowledgement and the next consumer's actual entry; all relevant reads must finish before GM payload or metadata reuse. Distinguish Host initialization and static graph metadata from intermediate numerical payloads. Check the original complete terminal contract, rather than treating standalone or partial-chain passes as layer acceptance.

Exercise a reusable bridge with different generations without clearing destination/GM, odd byte lengths and empty PE slices. A source/destination/mail unsigned-wrap repro must be rejected before any pointer access; avoid reproducing a wrap bug by actually accessing an invalid pointer. For a foreign-Core negative, swap descriptors if a duplicate alias would be rejected by Host preflight first. Preserve the originating device guard error.

Heavy full-access instrumentation can exceed the simulator's 15s group or Block watchdog while computation is still progressing. Preserve the failed run and distinguish instrumentation skew from missing/divergent members. Do not relocate barriers, filter required accesses or report ordinary numerical runs as captured acceptance. First express unnecessary scalar staging as faithful native PTO transport where appropriate, then repeat the affected numerical/reuse/protocol checks.

If the authorized work scope permits a capture-only longer watchdog, use a separate source/build copy with a concrete minimal diff and bounded timeout; keep shared runtimes unchanged. Check ordinary execution on the original runtime, positive/error controls on the private variant, and the actual loaded Host/PE binary paths and hashes. Disclose which variant produced the final capture and retain earlier failures. Changing a waiting budget provides no hardware performance evidence and does not relax group membership, numerical tolerances or report completeness.

A former capture budget is not automatically sufficient after an ISA/backend update or a layer's larger live row count. Inspect missing members' real progress, source tile assignments and barrier sequence before classifying a timeout. A fused FFN entry can give PEs 0/1 two output tiles while other PEs wait. If a larger bounded capture budget is justified, preserve the old source/build/certificate and failed raw run, build a new private variant, repeat actual-load and fast-error controls, and use a fresh capture ID for the whole layer. Keep its Host wait long enough for all phases and document that capture-only bound separately. Do not splice successful stages from the failed run into the retry's trace or report it as a complete layer.

## Explicit WSE test configuration

The upstream shared model has 36 Cores per reticle. L25 validation selects `tests/st/wse/configs/l25_c1_reuse_30core.json` explicitly through `tests.st.wse.build_profile`, with isolated cache/libraries and actual boundary/last-Core probes. Follow [configuration and evidence](../../kernel-lib-to-simpler/references/wse-test-configuration.md); retain the normal 36 and selected 30 results separately. Full-layer SRAM records must show 30 Cores/4 PE on all four reticles. Passing golden values does not establish the 120-Core deployment, and historical captures cannot be relabelled after a rebase.
