# Reproduce L1_SWA-PR3778.html

The bundled example reconstructs the standalone L1 report from source and one
original run. The output is a Chinese HTML document with inline charts. The
skill checkout and the source checkout can be different.

## Select the case

Run from the checkout containing the skill. Set `SOURCE` to the root of a
clean Simpler checkout at the indicated revision and `OUT` to an external
output directory. Use an existing checkout or fetch the commit in a separate
clone. A PR head can move.

```bash
SKILL="$PWD/.claude/skills/wse-visualizer"
REV=79f1bcc8a08646030bd3d970fb861f2610dca105
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$REV"
D=tests/st/wse/host_build_graph/dsv41
mkdir -p "$OUT"
```

At this revision, inspect `layers/sources.py`, `layers/l0_swa/program.py` and
`cases/layers/l0_swa/{golden.py,runner.py,tensor-shapes.md}` under `$D`.
The SWA runner maps `with_engram` to **L1**. The C2 runner uses the same case
label for L14. L0 omits K104. Neither is an L1 capture.

## Obtain evidence

Skip simulation when a matching successful capture is available. Otherwise
follow the target checkout's setup instructions, including its local virtual
environment, installed Simpler, simulator dependencies, and
`tests/st/wse/configs/README.md`. The default fixture builds the 30-Core
profile when `DSV41_PROFILE` is unset. Use an external, writable fixture cache.

```bash
(
  cd "$SOURCE" || exit 1
  export DSV41_FIXTURES="$OUT/fixtures"
  .venv/bin/python -m pytest \
    "$D/cases/layers/l0_swa/test_l0_swa.py::test_whole_layer[with_engram]" \
    --platform wsesim --runtime host_build_graph --manual include \
    --device 0-3 --max-parallel 1 --enable-chip-swimlane 1 \
    --pto-session-timeout 1200 -q
)
find "$SOURCE/outputs" -path '*/with_engram/evidence.json'
```

Use the directory containing the selected `evidence.json` as `CASE_DIR`.
Confirm the scheduler's case result, timestamp, source revision, runtime hash,
layer 1, default placement and active Engram. The capture does not attest its
own Git revision. Keep the run log with the source SHA. Avoid selecting the
first glob match. The physical Device IDs may differ from the CLI request.

| Evidence in CASE_DIR | Use |
| -------------------- | --- |
| `evidence.json` | Original numerical checks, counts, ordered physical Devices and config hash |
| `measurement.json` | Host submit, grouped next-level event and wait |
| `graph-checks.json` | Rank-local task IDs and explicit edge pairs |
| `capture/rank{0..3}/d0/deps.json` | Task IDs, kernels, Blocks and complete direct edges |
| `dispatch_identity.json` beside each graph | Shared owner, Run, task slot, rank and complete group membership |
| `wse_sram.json` beside each graph | Physical Device ID for the corresponding logical rank |
| `chip_swimlane_records.json` beside each graph | PE coverage and actual Block-to-Core order |
| `audit.json` | FFN shared payload by slot |

## Generate offline

Use Python 3.10+ with the standard library. Supply absolute directory paths.
Choose a new filename for every run. The renderer refuses to overwrite a file.

```bash
python3 -B "$SKILL/scripts/l1_swa.py" \
  --source "$SOURCE" --capture "$CASE_DIR" \
  --output "$OUT/L1_SWA-PR3778.html"
```

The adapter pins this revision and default layout. It reads the captures
without importing the target application. Each directory must match its
`chip_rank` and the corresponding entry in `device_ids`. Preserve the supplied
Device order. Group indices must cover the group exactly once and can differ
from rank order. Run `python3 -B "$SKILL/scripts/test_capture.py"` to test
these checks on synthetic captures without the simulator.

Trace the two projection branches from K201 through K216 and K221 to K134.
K104 also feeds K234 through the persistent residual. K1 supplies coefficients.
K229 precedes K1 in the task graph even though K1 reads K201. K20 precedes
K216 without supplying Query.

## Reconstruct the seven transfers

Use `operators/<op>/kernels/{orchestration,incore}` under `$D` to check both
ends. For striped front-end rank `r`, look up Block `r // 4` on logical Device
`r % 4`. For attention use Device `t // 2` and K134 Block
`10 * (t % 2) + 5 * half + lane`. Always translate Block indices through the
captured owner list. These formulas apply to this layout only.

| Action | Receiver rule and read size | Roles | Same Core B | Other local Core B | Remote Device B |
| ------ | --------------------------- | ----: | ----------: | -----------------: | --------------: |
| K229 Hidden | KV rank r reads K201 ranks 2r and 2r+1, 1,024 B each | 40 | 0 | 20,480 | 61,440 |
| K226 QR | Each K17 Head gathers 80 × (128 + 4) B from K14 | 64 | 8,448 | 160,512 | 506,880 |
| K216 Query | Each Token, half and Lane reads 32 K17 rows × 1,024 B | 80 | 20,480 | 634,880 | 1,966,080 |
| K221 Window | Update 8 slots × 4 K20 shards × 136 B per replica | 80 | 2,720 | 84,320 | 261,120 |
| K26 WO input | Each Head reads one 1,024 B row from Lane 0 for each Token | 64 | 8,192 | 122,880 | 393,216 |
| K238 Gate | Each dispatch root gathers 80 K234 shards × 1,024 B | 4 | 4,096 | 77,824 | 245,760 |
| K244 FFN | Down-only roles read 8 B count from their slot root | 180 | 0 | 328 | 1,112 |

For K26 Head `r`, use Device `(r % 32) // 8` and Block
`8 * (r // 32) + r % 8`. For K244 reproduce `balanced_expert_placement`
and `EXPERT_UP` from `common/deployment.py`. Subtract each slot's Up roles
from its Down readers. Reconcile counts 56, 56, 60 and 8 with the FFN audit.
These are logical reads across the selected operator boundaries. A communication
task can involve more synchronized Cores than receivers. A compute task can
read a remote shard.

## Acceptance

Expect 111 passing checks, one Run, one Host submit, one grouped NEXT_LEVEL,
four Device dispatches and one wait. The 68 tasks comprise 52 compute and
16 communication tasks with 1,440 Blocks. Each rank has 17 tasks, 360 Blocks,
26 direct edges and 17 edges after transitive reduction. Verify 19 tensor
arrows, all 512 receiver roles and the byte totals above. A mismatch calls
for inspecting the source, case and capture together. Keep estimated transfer
bytes separate from link measurements and profile timing.
