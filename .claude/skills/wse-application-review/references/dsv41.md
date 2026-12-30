# DSv4.1 cases

**Example.** Check the selected DSv4.1 model path against its actual variants,
shapes and topology. Apply each rule only where that contract holds. Sizes, IDs
and implementation choices here do not constrain other programs.

## Follow WO outputs through Combine

Compare standalone and nested builds, submissions and independent references. In a
standalone projection the Host supplies Projected. In composition the nearest owner
supplies Packed and Projected. The same WO implementation reads actual Packed and
weight shards, writes its target and uses only its own scratch. Check quantization,
groups and per-block deployment. If HC FFN needs a different endpoint, verify legal
co-location, supported direct notification to its target or a transfer from a local
result into a distinct receiver. Inspect the view HC actually reads after remapping.

WO Input packs Attention. HC FFN combines projection, residual, coefficients and
weights. Gate and FFN both read Hidden. FFN also needs routing from Gate. A single
Gate completion ID loses the shared input. A standalone expert test may end at expert
outputs. A layer requiring the next activation needs Combine with the residual to
deliver x and pre_mix. Verify ownership changes when intermediate observation is off.

Check private WO Input packet, rotation and gather storage separately from HC statistics,
partial sums, totals and private communication records. In one HC example 320 PEs
across 80 cores synchronize, four PEs join locally and one PE per rank initiates an
80-rank AllReduce. Trace all three scopes, including visibility before and after.

## Check C1 access and publication

Check per-call directions and every replica, including immutable pages, scales,
padding and read-only regions. Each layer reads x, pre_mix and its own weights,
updates only its own Window among the Windows and delivers the next activation when
Combine is selected.

| Field | Full | Reindex | Reuse |
| ----- | ---- | ------- | ----- |
| Shared main records | Update | Read | Read |
| Index records | Update | Read | Absent |
| Candidates | Produce | Read | Absent |
| Selection | Produce and use | Produce and use | Read selected generation |

Read-only page maps stay Inputs. Check pool identity, index transform basis,
history and valid generations even for standalone handoff. Reindex projects a fresh
query with its own weights. Reuse skips candidate generation and rescoring.

Trace MLA Prolog and Window update. Compressor reads Hidden. Indexer W reads Norm
and QB reads QR. In the L20 path, global Query Gather waits for local Q, W and QB.
It both delivers Q and publishes W and QB for postprocessing. Prove equivalent
visibility if split or replaced. Compare Indexer outputs independently. Trace
Retrieval from processed query, weights and index to candidates and initial Selection.
Attention consumes gathered query, Window, main cache, pages and this Selection.
Then follow the output branch through its declared endpoint.

## Trace each generation

- Selected L20, L24, L25 graph skips L21–23. L24 consumes L20 activations, index,
  candidates and main data. L25 takes activations and Selection from L24 and main
  cache with pages from L20. Verify three independent Windows, one grouped submission
  and one final wait for the illustrated four-device graph. Preserve real publication
  guarantees during migration. Check L20 Compensated WO-A and L24/L25 shared Standard
  WO-A against actual registered binaries. IDs 247 and 101 are program-local examples.
- Full Backbone passes activation from the preceding layer, including L23 to L24.
  Layers 0–1 use SWA. C2 Full at 2, 8 and 14 publishes a new compressed pool and
  selection root for each next five Reuse layers. Check Engram at 1 and 14. C1 Full
  at 20 supplies main records throughout. Reindex at 24, 28, 32 and 36 always uses
  the original L20 candidates and index. Each intervening Reuse through 39 reads
  the latest Full or Reindex Selection. Advancing a descriptor never retires old
  readers. A nested C1 segment and a standalone one can use the same function.
- Verify aliases between layer result fields and activation arrays. Logical layer
  indices need no permanent storage per layer. Reading every boundary changes the
  retention budget. Scope Backbone claims to embedding-shaped residual through L39
  combined residual. Embedding lookup, LM Head, sampling and real remote expert
  communication replaced by CPU responses remain unverified by that example.
- Model layers 2 and 3 can share one SRAM batch yet execute two Runs. Verify producer
  acceptance before Reuse and actual borrowing, replacement, timeout and return.
  Model layer numbers are independent of Worker levels.

## Check real records

In the illustrated case trace BF16 x [8,4,5120] as 80 [32,64] shards and FP32
pre_mix [8,4] as 80 replicas. Verify shared home GM U8 [1024,320] main records in the
1K case, pages, split K index and scales. Check independent U8 [256,544] Windows.
Eight candidate roots use I32[2049] records with local copies across 120 readers.
Match count, logical block IDs, padding and placement. Eight tokens with ten Selection
replicas each give 80 I32[513] records.

K138 sends bounded count and a valid ID prefix with a prefilled -1 tail. Full-record
validation can succeed while full-view notification is incomplete. Check every replica.
Consider complete delivery, a precise view known at construction, separate count and
data, or a proven private protocol. A device-determined count cannot define a static
view in advance.
