# L0 SWA full-layer case

The operator reference is PR #3683 at
`1e53e700343148eaa3e2558e289881e531afcf97`. Final integration uses merged
main and its PTO-ISA pin
`0beeffddf404c17dc7ff26e88c3e90bee1e3413a`. The initial integration base was
PR #3734 at `ff61a2537ffad3fee415f1c11be49d738b27e45e`. The native case retains batch 8, hidden 5120, 64 attention heads, 384 expert
scores and four complete expert-slot outputs. The selected runtime is the
explicit `tests/st/wse/configs/l25_c1_reuse_30core.json` model, four Devices,
30 Cores per Device, four PEs per Core. The shared default remains 36 Cores.

| Observation | Shape including owners | Dtype | Source logical owners |
| ----------- | ---------------------- | ----- | --------------------- |
| slot0_result .. slot3_result | [1,16,5120] each | decoded BF16 as FP32 | 0,30,60,90 |
| window | [80,256,544] | UINT8 | FA_GROUPS in source geometry |
| selected | [8,1,24] | UINT8 | 0..7 |
| weights | [8,1,6] | FP32 | 0..7 |
| slot0_count .. slot2_count | [24,1,8] each | UINT8 | respective EXPERT_UP members |
| slot3_count | [36,1,8] | UINT8 | shared EXPERT_UP members |
| slot0_map .. slot2_map | [1,16,8] each | UINT8 | respective expert root |
| slot0_index_i .. slot2_index_i, i=0..15 | [1,1,4] each | UINT8 | respective expert root |
| slot0_weight_i .. slot2_weight_i, i=0..15 | [1,1,1] each | FP32 | respective expert root |

Source logical rank and physical Core are separate. MLA hidden and WO projection
use balanced rank mappings; SWA retains token/half/lane geometry. Gate and FFN use
the common balanced expert placement with four logical roots on four Devices.
Each of the five output stages accepts its own [Block placement](../../../README.md).
WO Input reads the 16 attention roots in token/half order. The other stages
look up the producer's actual SRAM views before mapping their own Blocks.
Gate and FFN share the full-die Group across their dispatch and expert phases.
Per-expert communication retains its logical rank order.

The public outline is `input_window -> SWA -> output_ffn`.
`input_window` invokes MLA, retaining its independent Q and KV branches.
`output_ffn` calls WO input, WO projection, HC FFN, Gate and FFN in source order.
By default the case observes four complete slots without combine. Explicit
publication uses the existing independent FFN combine interface and requires
real remote expert outputs. No intermediate payload is reconstructed on Host.

Initial operands come from original deterministic seed generators. Set
`DSV41_FIXTURES` to an external input cache. The test runner writes builds,
profiles, captures and evidence only to its externally supplied work directory.

## L1 `with_engram`

The `with_engram` case selects L1. [Engram](../../engram/tensor-shapes.md)
uses the 80 dense HC owners. The BF16 `engram_y` view has shape
`[80,8,256]`. HC QA and HC FFN both consume the same local residual
addresses. The original floating check applies per owner with atol 0.002,
rtol 0.016 and max_nrms 0.008. The original `l0_swa` case has no Engram
input or output.

## Single-root deployment baseline

The PR #3734 base `ff61a2537ffad3fee415f1c11be49d738b27e45e`
passes the unchanged basic `l0_swa` case with PTO-ISA
`10c97c355511cbbd90913a6b68f05065e6d38ca5` and the explicit 30-Core
model. Instrumenting `Worker.submit` and `RunHandle.wait` records seven Host
submissions and ten wait API calls; some calls revisit already completed runs.
Level-two chip capture contains 220 native Device dispatch records. These are
the baseline counts, not the target single-root behavior.

Deployment changes preserve the existing Simpler base's arithmetic, operands,
full output set and numerical comparisons. Restructuring uses the Simpler
operator implementations at this base as its source contract.

See the [simpler-deploy skill](../../../../../../../../.claude/skills/simpler-deploy/SKILL.md)
for pending-output ownership, native task composition and validation.
Simulation inputs, profiles, builds, raw captures
and numerical evidence belong in the caller's external work directory.

## Native basic-L0 acceptance

The basic case passes all 110 original output checks. Each row below covers
one complete invocation over four Devices. The before column comes from the
reviewed Simpler revision `cfc614aaf`. Native tasks are counted once per
Run, dispatch, Device and Task ID. Compute includes collective and input
preparation entries other than the standalone copy and directory kernels.

| Metric | Before | After | Delta |
| ------ | -----: | ----: | ----: |
| Host submissions | 1 | 1 | 0 |
| NEXT_LEVEL nodes | 1 | 1 | 0 |
| Chip dispatches | 4 | 4 | 0 |
| Final waits | 1 | 1 | 0 |
| Copy | 2240 | 0 | -2240 |
| Directory | 248 | 240 | -8 |
| Compute and other | 120 | 68 | -52 |
| Native tasks | 2608 | 308 | -2300 |

The new graph has 77 tasks per Device. Consumers load the bound slices and
initialize only necessary fields. The address-directory tasks remain
separate to fit the 32-argument Core ABI. HC exposes its normalized output
before projection, allowing MLA to start the KV branch. KV projection,
reduction and gathering run together. A view carries an address and stride.
The kernel performs the actual loads. Counts measure scheduling work only.

The optional L1 Engram path passes 111 checks but has two Runs, five
NEXT_LEVEL nodes, twenty dispatches and three wait calls. This path has
separate Engram execution and does not pass the single-dispatch criterion.
The standalone three-operator WO chain exercises three grouped nodes in one
Run. Combine in the resident chain is checked separately for numerical and
storage correctness. Neither chain establishes single-dispatch acceptance.

To compare two complete captures, run the following from the repository root.
Keep the case, input, placement, model and ordered Device list identical.
Each directory contains the runner's `evidence.json` and `capture*` trees.
Missing evidence is reported as unverified.

```bash
python -m tests.st.wse.host_build_graph.dsv41.cases.common.dispatch_counts \
  "$BEFORE" "$AFTER" --output "$WORK/comparison"
```

Preparation retains future producer views. One native Composition orders local
tasks and Core reuse, and returns actual terminal tasks to consumers. Tail arena
views use explicit dependencies consistently, avoiding rediscovery of obsolete
field writers. Eight fixed Group roles provide real ready/consumed boundaries;
logical payload rank remains separate from physical barrier rank. The original
WO projection computation remains the selected basic-L0 implementation.

The runner archives original numerical checks and arrays, actual submission/wait
counts, routing and runtime identity, and execution captures. This acceptance
covers the basic L0 path; optional Engram and Combine remain separate callers.

## Shared deployment acceptance

Each of the eleven changed operators has one native `deploy.h`, called by its
standalone entry and the compound graph. `program.py` handles complete Host
operands and execution; `deploy.py::prepare()` binds native inputs and reserves
storage. Inputs with 128 or 256 window records retain their actual shape.
Per-Device argument tags declare actual local writers and remote readers.
Borrowed Tensor descriptors remain alive through batch submission.

The expanded operator corpus contains 38 cases, including standard/compensated
variants, empty/skewed routes, repeated execution and a resident WO-input -> WO
-> HC chain. Sparse attention and the resident chain both cover remapped Cores.
The chain reserves all resources before launch and uses real task
dependencies within one Host submission, with one outer wait per repetition.
The original Golden and comparison thresholds are unchanged.

The additional changed-input case reuses one compiled root and its storage,
then compares every one of its 110 actual arrays exactly with a fresh binding
on that same input. The original input passes all 110 checks. The additional
BF16(x * 0.875 + 0.0625) variant has four expert-result pointwise discrepancies
in both reused and fresh execution, as also observed in the initial staged
baseline; the other 106 checks pass. This test establishes reuse equivalence,
not broader arithmetic accuracy, and does not relax the original comparison.
