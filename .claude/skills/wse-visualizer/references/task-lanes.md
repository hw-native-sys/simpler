# WSE task lanes and wait sources

Use the offline renderer for ordinary Block tasks under the WSEsim
`host_build_graph` calendar. It joins the plan, physical launches, direct
waits and optional source annotations. The interactive report is in Chinese.
It needs Python 3.10+ and the standard library.

## Render one dispatch

Use a checked case directory as described in [the SWA recipe](l1-swa.md).
Supply its original `evidence.json`, `measurement.json` and
`capture/rankN/d0` directories. Every Device needs `deps.json`,
`wse_sram.json`, `calendar.json` and `chip_swimlane_records.json`.
The multi-rank reader also checks `dispatch_identity.json`. Keep one
dispatch per case. To inspect one Device without run checks, pass its
`dN` directory directly. The report identifies that scope as partial.

```bash
SKILL="$PWD/.claude/skills/wse-visualizer"
python3 -B "$SKILL/scripts/task_lanes.py" "$CASE_DIR" --out "$OUT/raw"
python3 -B "$SKILL/scripts/task_lanes.py" "$CASE_DIR" \
  --spec "$OUT/spec.json" --out "$OUT/annotated"
```

Start with the first command. Each output directory receives a standalone
`index.html` and a machine-readable `trace.json`. Existing files are protected.
Keep the outputs outside the checkout. Inspect Task IDs and kernel lists
before preparing the optional annotations for the second command.

Level 1 records kernel execution. Use `--enable-chip-swimlane 3` with
dependency capture for failed counter reads and wait intervals. Verify
that the target runner forwards the flag. Level 2 can omit failed loads.
The renderer requires matching local dependency and wait pairs, a complete
calendar and paired PE events. Inspect host completion, control nodes,
different task numbering or incomplete traces separately.

## Annotate a layer

The example below illustrates two launches of the same kernel. Replace
the IDs, order and evidence with the actual dispatch. Use string Task IDs
local to each Device. Use `devices` keyed by physical Device ID for complete
per-Device overrides of `default`.

```json
{
  "title": "Example layer",
  "version": "source revision",
  "default": {
    "composition_order": ["0", "1"],
    "tasks": {
      "0": {"kernels": [8], "name": "Prepare", "call": []},
      "1": {
        "kernels": [8],
        "name": "Consume",
        "call": ["0"],
        "inputs": [
          {"task": "0", "tensor": "X", "read_mode": "local",
           "producer_action": "Write one shard per Core",
           "read_detail": "Each Core reads its own shard"}
        ]
      }
    }
  }
}
```

- Trace the orchestration entry point through nested calls and deploy
  helpers to each submission. Record actual incoming Task IDs in `call`.
  Use an empty list only for a verified root. Omit unknown fields.
  `kernels` must match the nonnegative kernel IDs in order. The PE calendar selects the exact physical PEs per Block. Optional
  `pe_count` adds a check when all Blocks have the same width.
- Supply `composition_order` only if one Composition applies its
  `core_tail_` policy to the whole dispatch. Replay uses the previous
  submission on each occupied Core. Provide submission order from source,
  independently of execution timestamps. Skip this field for multiple
  compositions or direct submissions. Explicit edges left unexplained can
  come from argument dependencies or custom submission logic.
- Populate `inputs` from verified writes, bindings, versions and reads.
  Keep multiple inputs from a producer distinct. Link the exact revision
  in `writer`, `binding` and `reader` using HTTP(S) URLs. Optional `evidence`
  entries contain `label` and `url`. Specify `read_mode` as `local`, `pull`,
  `mixed` or `unknown`. Record whether the producer collected, reduced or
  sharded the result. Describe the consumer ranges and participating Cores
  in `read_detail`. Use `receivers` keyed by Device ID with arrays of Core
  IDs to focus a receiving Block. Document remote shards and external
  inputs without inventing a local producer.
- At task level, use `summary`, `source`, `external` and `roles` (Device ID,
  then Core ID, then text) for kernel details and locality. Each optional
  `communication` entry contains `operation`, `scope`, `detail`, a kernel
  `source` URL and an optional `deployment` URL. Keep inferred routes
  separate from measured traffic. Review annotation text before sharing.

## Interpret the report

1. Start in the combined graph. Solid arrows show direct Task waits.
   Dashed arrows show verified handoffs without a direct wait. Inspect
   the indirect path and verify remote synchronization separately.
   Missing annotations leave the data relationship unknown.
2. Filter the full table by origin. Each Task pair has one wait with
   all observed sources. `explicit` can match both call and Core reuse.
   Count additional reuse against declared calls. Count automatic
   `creator` and `tensormap` additions against all explicit pairs.
   Repeated TensorMap hits remain in `sources`. A creator hit can be
   coalesced by depgen. Zero automatic additions say nothing about
   whether a kernel consumes data. Reduction is for reachability only.
3. Compare the triggering Cores with all successor Blocks. Each PE checks
   the Task's predecessor list. A failed read means the completion word
   was below target when checked. In `trace.json`, `miss_cores` is null
   without successful reads from all participating PEs at Level 3 or
   higher. An empty list means no observed misses with that coverage.
4. Compare planned ticks with measured kernel envelopes on each Device.
   Concurrent Blocks on one Core occupy separate rows.
   Pinch or use the wheel to zoom, drag to select, shift-drag to pan,
   and double-click to reset. Jump to the longest PE waits. Purple marks
   predecessor waits and gold marks synchronized startup. Bands show
   unions across PEs. Check the first value, target and retries per PE.
   Investigate storage reuse, synchronization scope and placement before
   proposing to split a Task. Recheck correctness and measure end-to-end
   time for any proposed schedule.

Run the offline tests from the repository root with
`python3 -B -m unittest discover -s .claude/skills/wse-visualizer/scripts`.
