# DSv4.1 deployment acceptance

Use these checks with the [placement conventions](README.md) and the
[simpler-deploy workflow](../../../../../.claude/skills/simpler-deploy/SKILL.md).
These are acceptance targets for this application. Record actual observations
for each tested revision. A partial operator trial cannot certify a layer.

## Invocation and numerical checks

Use four local WSEsim Devices in one domain with 30 Cores per Device and
four PEs per Core. Freeze the runtime profile, inputs, numerical reference,
placement and tolerance policy. Compare the same mode before and after.

| Entry | Tasks | Blocks | Original checks |
| ----- | ----: | -----: | --------------- |
| Basic L0 SWA | 64 | 1360 | 110 |
| MLA Prolog component chain | 40 | 816 | 17 outputs |

For each invocation require one root submission, one Run, one grouped
NEXT_LEVEL, four Dispatches and one final wait. Count actual task IDs per
dispatch. Account separately for checks of an already completed handle.
There must be no intermediate waits, K219 directory tasks, K232 SWA bind
tasks, equivalent preparation tasks or in-kernel publication of static
addresses. Explain and verify every count difference. Preserve necessary
communication. Audit the real graph with the case runner and
[capture counters](cases/common/dispatch_counts.py).

Keep QA and Query independent of KV, including K1 and K20. Check both
directions for accidental paths. In L0 both branches must reach K134.
Preserve valid completion edges for shared cores. SWA consumes the projected
Query and the updated Window, preserving last-write order for duplicate
slots. Preload static sink, visible positions and controls. Keep dynamic
retrieval in the consumer. Preserve the logical 32 by 512 BF16 query,
eight valid rows padded to sixteen per PE, five-Core reduction and rounding.

Check each original Golden result independently. Compare actual arrays on
replay, same-Worker changed-input rebind and fresh-Worker execution against
independent CPU references. The L0 perturbation BF16(x * 0.875 + 0.0625)
has a recorded baseline of 106/110. Report slot0_result through slot3_result
and their out-of-tolerance counts separately, even when all arrays match the
baseline. Never relax tolerances or count these failures as a full pass.

## Physical handoffs and resources

- Resolve physical owners from actual activation and weight views. For
  default L0 verify local compute on all 64 Rotation, 64 Codes, 64 Scales
  and 80 Xffn consumers. Repeat for remapped Devices, noncontiguous Cores
  and independently reordered stages. Verify each missing range arrives
  before use. Check all remaining fields, including indirect operands.
- Check the content, allocation generation and lifetime of rotation copies.
  Exercise changed content, initialization failure and retired ownership.
  Inspect HC QA, Hidden, QR, Query and Window for runtime address stores.
- WO has 64 projection partials and 80 ordered consumer tables of 2560 B
  each. Check the actual sources and order of every table. Preserve
  synchronized start and last-read barriers. Test both Host and resident
  inputs. The 16 reduction-only frames need 1024 B of output plus the table
  and no projection weights. Check active fields and absolute alignment.
- Check Window table lifetime against Query writes. For HC FFN, Gate and
  each FFN slot audit active reservations, valid rows, selection, routing,
  static padding and dynamic exchange. Preserve real GM uses in Engram
  and Combine. Basic L0 and MLA must not stage computation through GM.
- Record H2D calls and bytes, diagnostics, per-Core SRAM high-water marks,
  GM use, synchronization rounds and transfer bytes. Distinguish requested
  ranges, observed Tile instructions and physical link measurements.
  Report missing observations as unverified.

## Regression coverage

For full application qualification start with these nine layer cases.
Include the actual upstream and downstream chain for each affected operator.
Exercise resident predecessors, K postprocessing, Combine with
`publish_layer_output=True`, remaps, replay and changed inputs.

| Layer | Cases |
| ----- | ----- |
| L0 SWA | default, with_engram |
| L2 C2 Full | default, with_engram |
| L3 C2 Reuse | default |
| L20 C1 Full | default |
| L24 C1 Reindex | default via the resident predecessor chain |
| L25 C1 Reuse | default |
| LM Head | full_vocabulary |

From the repository root in the project virtual environment, use the public
launcher. Check the collected IDs against child-process results. The paths
below select the core regression subset. Expand it for full qualification.

```bash
D=tests/st/wse/host_build_graph/dsv41/cases
python -m pytest tests/ut/py/wse --ut-arches wse -m 'not requires_hardware and not requires_toolkit'
python -m pytest -s --platform wsesim --runtime host_build_graph --manual include \
  --device 0-3 --max-parallel 1 "$D"/{wo_input,wo_projection,hc_ffn,gate,ffn,mla_prolog,layers/l0_swa}
```

Keep synthetic graph checks in WSE unit tests and actual submission checks
in WSE system tests. Verify non-WSE test selection separately from actual
CI execution. Record the first design, first implementation, negative
controls, independent findings and any post-review corrections.
