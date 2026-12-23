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

## Bind internal execution to the selected Block

Use task-level `steps` (short ordered operations), `stage` (explanation)
and `sync_only` (physical Device ID to list of verified sync-only Core
IDs). For nonuniform kernels derive top-level `blocks` from the actual
role assignment. Index by **physical Device ID → local Task ID → Block
ID**, then verify `core` against the calendar. Do not equate Block, Core,
collective rank or lane. Use Task IDs even for repeated Kernel IDs.

```json
{
  "blocks": {
    "7": {
      "1": {
        "0": {
          "kernels": [8], "core": 0,
          "name": "Receiver lane 2",
          "steps": "Fetch → Quantize → Publish",
          "cards": [
            ["Input shard and source endpoint"],
            ["Operations, PE partition and barriers"],
            ["Output bytes and consumer read method"]
          ],
          "note": "Distinguish in-kernel synchronization from sync_start.",
          "refs": [["Kernel", "https://example.org/revision/kernel.cpp#L42"]]
        }
      }
    }
  }
}
```

Pin refs to real source. Derive roles from deploy arguments and actual
branch guards. Record which stages are skipped. For each input identify
producer, same-Core reuse or remote pull, source Device/Core ranges,
shape, dtype and valid bytes. Trace intra-task forwarding separately.
For each output follow the next reader, including partial counts,
quantization scales and side outputs. Never infer broadcast from a
barrier or a common address alone. Distinguish participation in an
AllReduce from consuming the result. If roles change across Core IDs,
generate one entry per Block, checking source counts and placement
against the capture. Keep raw task annotations when evidence is missing.

## Interpret the report

1. Start in tensor flow. With no annotated inputs the report opens in
   direct waits. Click a node to compare handoffs and direct waits.
   Check any indirect wait path. Missing annotations leave data unknown.
2. Use the edge tags in both views. Each Task pair has one wait with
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
   Wait totals cover all predecessors. Do not assign that time to a single edge.
   Investigate storage reuse, synchronization scope and placement before
   proposing to split a Task. Recheck correctness and measure end-to-end
   time for any proposed schedule.

Run the offline tests from the repository root with
`python3 -B -m unittest discover -s .claude/skills/wse-visualizer/scripts`.

## Whole-layer views and transfer roles

The report shares one Task selection across the full DAG, direct wait
matrix and lanes. Deep link with `?d=0&t=1&b=0#inside` using logical
Device index, Task ID and Block ID. The DAG layout follows data branches.
Read the calendar for execution order. Open the map from Task details to check its receiver. When a Block has no
matching transfer entry, check the receiver label before drawing conclusions.

Use optional top-level `subtitle`, `links` (label and URL), task `kind`
(`compute` or `communication`) and input `shape` for source context.
Add `transfers` when a layer adapter can verify receiver and source roles.
Each item has a receiver Task ID, label, optional rule, bytes per shard
and rows of [role label, destination, sources]. Endpoints use logical rank
and physical Core. Repeat a source for every distinct logical read.
For example, a 16-byte local read and a 16-byte peer read produce one
32-byte receiver role.

```json
{
  "transfers": [
    {"task": "1", "label": "X", "size": 16,
     "rows": [["Lane 0", [0, 0], [[0, 0], [1, 2]]]]}
  ]
}
```

This route format requires a matching Task ID across ranks and one Block
on each receiving Core for that Task. Omit routes when these assumptions
do not hold. The source adapter must verify slice sizes, physical owners
and actual read conditions. The renderer checks the receiver placement
and source bounds and derives locality totals and the Device matrix.
