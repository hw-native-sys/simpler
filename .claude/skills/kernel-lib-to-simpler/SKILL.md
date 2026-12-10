---
name: kernel-lib-to-wsesim
description: Migrate an original wse-kernel-lib operator and deployment into native Simpler WSE in-core and orchestration sources. Use for source migration; numerical validation, simulation capture and report exports belong to wsesim-operator-validation.
---

# Migrate an original kernel-lib operator to Simpler

## Inputs and scope

The input is an **original operator directory inside wse-kernel-lib**, usually `models/<model>/operators/<operator>/`, containing `kernel.cpp`, `deploy.py` and private headers. Matching `examples/<model>/operators/<operator>/` defines the application contract, golden semantics, cases and shapes. Resolve imported common implementations and encodings from that same revision. Never substitute an earlier migration for this source contract or mathematical reference.

An assignment names the original checkout/operator, target Simpler checkout/branch, writable source directory and topology. Read applicable `AGENTS.md` and Simpler `CLAUDE.md`. Keep inputs, simulator implementations and unrelated operators unchanged unless authorized. Independent migration assignments derive code from raw input and native examples, without reading prior migration solutions.

This skill produces native code and a migration handoff. It does not run numerical tests, execute simulation, collect traces, generate reports, create output directories or package artifacts. Those tasks use the separate [operator validation and simulation delivery skill](../wsesim-operator-validation/SKILL.md) when requested.

## Establish the source contract

Read original kernels and deployment together. Record logical shapes/dtypes, storage layouts, SRAM owners, PE partitions, logical-to-physical placement, communication and dependencies. Follow helpers to identify exact arithmetic, quantization, rounding, reduction order and required replicas. Distinguish ABI offsets from addresses and logical axes from K-major/N-major storage.

Identify standalone versus chained/fused deployment. They may overlap Q/KV owners, move ranks to different Cores or retain full gathered input replicas. Preserve the selected mode and describe any lifetime-safe weight-slot reuse or Host rebinding between original entries. A 120-Core topology does not imply 120 active Cores.

Preserve the source concurrency and dependency graph as part of the deployment contract. Do not fit the system-group budget by dividing originally independent reticles into sequential Host batches or adding completion dependencies that leave their ready work idle. Merge compatible synchronization groups while keeping tensor shards, logical reductions and original kernel boundaries distinct; follow [native groups](references/wse-groups.md#preserve-independent-reticle-work). Numerical correctness alone does not establish faithful parallel deployment. If the native API cannot express the source concurrency, report that limitation instead of accepting a serialized migration.

Use the assigned target. Operator work belongs on `publish/groupsync-operators`, rebased onto the validated `publish/groupsync` runtime; record both revisions before compiling. Runtime fixes belong on `publish/groupsync`, separately from operator adaptations. Recheck HEAD/local changes and `pto_isa.pin`; do not fall back to `progressing/simpler`, `src/simpler` or an archive. The upstream shared default is 36 Cores per reticle. The approved L25 topology is four reticles ×30 Cores ×4 PEs, selected with its independent `tests/st/wse/configs/l25_c1_reuse_30core.json` build fixture; never rewrite the shared default to obtain it. Read [test model selection](references/wse-test-configuration.md) when recording the migration build handoff. Read [native LINX CPU](references/native-linx-cpu.md) for the current compile/entry/storage contract before porting an earlier migration.

Separate logical owner numbering from physical placement. For a uniform standalone workload on this four-reticle target, distribute participating owners across all four reticles as evenly as capacity and the source contract allow. Read [reticle placement](references/reticle-placement.md); retaining logical owners 0–63 does not require filling physical Cores 0–63 consecutively. A contiguous-prefix mapping that leaves reticle 3 idle is not the default for this target.

## Preserve the source structure

Make the original and migrated computational code directly comparable. Retain source function names, helper boundaries, PTO instruction order, loop nesting, intermediate names, rounding points and guards wherever the target permits. Change platform entry/address binding and unsupported PTO details locally. Do not rewrite separate source algorithms into a generic projection engine, flatten their control flow, or move source operations between entries merely to make a port uniform. A passing earlier migration is evidence, not the template for another rewrite.

Use Simpler's `kernel_entry(int64_t *args)` ABI, with ordinary Tensor/scalar arguments decoded at the entry and passed directly to computational helpers. Do not carry over `SocKernelContext` or introduce an operator `Context`, `Core` facade, hidden argument runtime or method-based state container. Native Tensor and Group descriptors remain ordinary API objects. When compilation requires one `kernel_entry` per object, use thin wrappers around the corresponding source functions; keep one copy of their computational bodies.

Port the required source collective helpers, including `exchange::` and `allreduce::`, into `dsv41/common/` for operators to call. Preserve their namespaces, meaningful interfaces, rank/chunk iteration, reduction order, publication and reuse barriers as far as supported. Adapt group binding, peer addressing and supported transport at the narrowest common primitive. Do not inline or independently reimplement a collective protocol in every operator, or introduce a framework-sized compatibility layer. Read [native composition](references/native-composition.md) for the boundary between reusable computation and transport.

Keep deployment recognizable against the original `deploy.py`: preserve named regions, hierarchical grouping/partition loops, allocation and binding relationships, logical task order and producer/consumer edges. Translate these steps to native Host binding and C++ orchestration at their corresponding level; do not recreate deploykit's Context/Scope DSL or replace the source structure with an opaque stage/phase interpreter. Reticle placement should follow the source partition axes before applying a balancing formula.

Device-local Groups and unsupported cross-Device SRAM access are real limits. First examine whether an independent-axis reticle partition can preserve the source collective and entry structure without changing its mathematics, required replicas or live ranges. If it cannot, record the specific limitation and the smallest necessary phase/transport change; never present a changed entry sequence as a structurally unchanged port or hide it behind the original function name. See [native groups](references/wse-groups.md#keep-synchronization-inside-the-original-entry).

## Repository destination and clean test inputs

For repository-integrated DSv41 work, place operator code in `tests/st/wse/host_build_graph/dsv41/operators/<operator>/kernels/{incore,orchestration}/` and the composed layer under the neighboring `layers/<layer>/`. Keep reusable native registration/Host bindings in `program.py` and necessary pytest entry points in `test_<name>.py`. Share the operator sources with the layer rather than making another copy. Independent original NumPy reference code and the minimal input/placement helpers belong under `dsv41/reference/` and `dsv41/common/`.

Only source, static small contracts and necessary test support belong in ST. Do not migrate work directories, fixtures, build/cache trees, probes, debugging/capture scripts, raw records or exported reports. Test collection must not create files or initialize Workers. Scope generated inputs/builds/results to a caller-provided external workspace and keep the shared 36-Core model unchanged. For a different aligned quartet of physical devices, preserve logical reticle/member ordering and rebase both Host bindings and ordered native group membership; child indices are not physical device IDs.

## Implement native code

- Keep arithmetic in `incore/` using the pinned native LINX APIs and the source's computational structure. Inspect actual Tile types, physical layouts, scale orientation, rounding and temporaries. Native LINX Tiles own private instruction storage; do not import the retired A2/A3 `TileType`/`GlobalTensor`/`TASSIGN` conventions or add an adapter that changes the selected target. Bind application SRAM with ordinary Tensor descriptors and native global views; use disjoint live Tile/accumulator operands as required by the selected instruction.
- Keep placement/bindings in `orchestration/`. Use `WseLaunchSpec.block_args` and stable Tensor/argument storage. `CoreTaskArgs` is nonmovable: use a final-sized container or other stable storage. `.slice()` is only a view and never moves data. Count actual Chip/Core ABI slots.
- Bind private inputs, weights and intermediates to the executing Core's own application SRAM. Use ordinary Tensor descriptors rather than a custom address transport. For an arena, record every logical sub-tensor's offset, extent, dtype and owner.
- Use one L3 Worker with the selected branch's explicit local transport, `device_ids=[0,1,2,3]`, `num_sub_workers=0`. Physical `device_id` means reticle; child `worker_id` indexes that list. Obtain windows through `worker.device_memory(worker_id=...).get_base_addr(...)`. These devices share home GM domain 0; independent L2 Workers do not automatically share GM.
- Prepare fixed handles/addresses before submission; do not query a busy child's control endpoint from orchestration. L3 Host copies use `worker.create_buffer(nbytes)`, its shared-memory view, `copy_to`/`copy_from` and release after completion, rather than NumPy arrays directly.
- Supply native registration/binding code showing `ChipCallable.build(func_name=..., config_name=..., children=...)` and `worker.register(...)`. A CallableHandle names a program; a TaskHandle names an invocation. Do not emit a deploykit backend, transfer package, source translator or ELF wrapper.

## Preserve arithmetic across PTO implementations

Read the actual source emulator and the selected native LINX CPU implementation rather than assuming identical overload names have identical accumulation behavior. Preserve source K-panel order, the placement of the previous accumulator addition, FP32 intermediates and explicit output conversions. Original WSE MX accumulation computes each panel from zero and then adds the previous Tile; native LINX at the recorded pin instead carries it into each FMA. Express the original contract with native matrix and add instructions, as detailed in [native LINX CPU](references/native-linx-cpu.md). Check targeted FP32 and BF16 seams before choosing an overload. Do not use final BF16 tolerance alone as evidence of identical intermediate semantics.

Verify the current E4M3/E2M1 conversion API, RNE, clipping, nonfinite and signed-zero behavior; do not reuse an older target's constructor or rounding enum by spelling alone. Scalar RoPE multiplication/addition can be fused by the C++ compiler despite separate expressions. Preserve source FP32 multiplication then add/subtract, using a documented `-ffp-contract=off` build when needed. A work-local compiler specialization must include additional flags in its cache token; do not change the shared target selector merely to compile old application code. Numerical confirmation belongs to the validation skill.

## Compose original layer entries

For a component reused in a fused layer, read [native composition](references/native-composition.md). Expose ordinary-Tensor public helpers and thin standalone wrappers, retain original entry/barrier boundaries, and connect real device outputs across explicit stage-specific placement contracts. Hand the field/placement/lifetime ledger to validation; a sequence of independently initialized operators is not a composed layer.

## Preserve group and DMA semantics

**Recommended partitioning:** first split data across the four reticles (Device0–Device3) along an axis that does not require a collective between reticles; then use `group_sync` within each reticle. Each Device has its own independent Group IDs 0–7; shared GM does not merge these namespaces. Prefer independent batch, token or output shards when the source dependencies permit them, and keep each required collective's members within one Device. If the original computation requires cross-Device exchange or reduction, express it through explicit orchestration phases and supported shared-GM/DMA transport; preserve reduction order, conversions and required replicas. Do not eliminate required communication or serialize independent reticles to fit the Group-ID budget.

Read [native groups](references/wse-groups.md) and [DMA/data lifetime](references/wse-dma.md). Define ordered physical membership in C++, bind system IDs to launches and retain original `block.sync()` / `lane.sync()` inside their original entry when the participants fit on one Device. Preserve rank order, BF16 conversion points and every required full-result copy. Do not add unnecessary barriers, split an entry merely to bypass the local Group-ID budget, or replace replicated allreduce/gather with final-owner-only reduction. If an unavoidable inter-Device collective requires an entry decomposition, disclose the changed boundaries and preserve its publication, consumption and reuse contract. When more than eight IDs would be needed on one Device, the user authorizes merging PE lanes into an all-selected-PE group after checking compatible barrier sequences, unchanged data ownership and arithmetic, and deadlock freedom; follow the group reference.

`submit_next_level_group` supplies a grouped Host invocation, distinct from in-kernel `wse::Group` and local `BlockGroup`. Groups do not move payloads. Cross-reticle SRAM DMA is unavailable: use declared shared home GM and supported DMA into each consumer's local SRAM. Preserve publication/readiness, wait-before-consume and acknowledgement-before-reuse. Releasing a DMA event slot does not end the data lifetime.

## Source handoff

Leave native in-core/orchestration and necessary registration/binding sources in the assigned worktree. Add a concise Chinese handoff recording revisions, entry/child IDs, tensor contracts, placement formulas, group IDs/ordered members, barriers, lifetimes, original golden/case locations and unresolved implementation limits. Describe changed transport without claiming hardware timing equivalence.

Review source and target side by side before handoff: each computational helper and original deployment step must have a recognizable counterpart. Identify the imported common collective implementation and list necessary ABI, PTO, placement or entry-boundary differences with their concrete causes. Numerical success alone does not accept an unnecessary structural rewrite.

Source generation is not numerical or simulation acceptance. Hand the code and contract to the separate validation skill; report exports are outside migration scope.
