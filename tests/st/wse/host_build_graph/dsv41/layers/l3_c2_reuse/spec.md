# L3 C2 Reuse

L3 runs on one WSEsim Device with four Regions. Logical owner `o` maps to
physical Core `30 * (o // 30) + o % 30` by default. A standalone invocation
uses one Run. The caller owns the Worker and closes the returned batch after
reading its outputs.

## Inputs and lifetime

The layer takes its own activation, pre-mix, weights, EP inputs, private
Window, visible positions and sink. The read-only C2 source supplies one
byte pool with 320 bytes per row, a physical page map and eight ordered
selections of at most 512 IDs. Short uses 256 rows and two pages. At 128K
there are 65536 rows and 512 pages. Token lengths are 131065 through
131072 and each Window exposes the last 128 positions modulo 256.

- A standalone CPU fixture carries no native completion or archive provenance.
- A file handoff binds the L2 archive's pool, page map and eight I32[513]
  count-and-ID records to the same run and manifest digest. Unused ID slots
  contain -1. The CPU reference reconstructs the predecessor independently.
- A resident loan requires the same Worker, Device, completed L2 generation,
  original selection endpoints and page image. The loan lasts through the
  final L3 wait. Unconfirmed retirement quarantines the loan.
- The [resident pair](../../multilayers/l2_l3/program.py) plans both layers
  in one batch. L3 borrows the pending page replicas, Scan selection and
  read-only GM home. The parent accepts the completed L2 result before
  launching L3 and owns the batch until both Runs retire.

## Execution and outputs

The field entry uses `build_reuse` and `deploy_reuse` for fixed-placement
CPU and file inputs. The resident pair uses `prepare_c2` with the actual L2
pool, four main page replicas and the 80 ordered FA header endpoints. It
passes only the primary readers' valid header prefixes to L3. The separate
cross-batch loan uses the eight original K138 roots in token order.
Slots 1963–1970 hold the reader's page slices and slots 1971–1978
borrow eight U8[2052] records until the reader wait completes.

| L3 input | Short tensors | 128K tensors |
| -------- | ------------: | -----------: |
| CPU or file | 1995 | 2091 |
| Same batch | 1983 | 2031 |
| Cross batch | 1979 | — |

All signatures use zero scalars. The first 1771 slots are common.
Slots 0–79 hold private Windows. Slots 80–199 hold one contiguous writable
workspace per logical owner. Slot 360 is the read-only GM pool. Slots
1521–1640 hold independent read-only ModelWeights in the same owner order.
Each of the two per-Core allocations reserves the nonempty MLA, FA, WO/HC
and Gate/FFN segments in call order. Each segment starts on a 128-byte
boundary. Child code receives only its own bounded byte slice.

FA appends 16 results, 80 metadata records, 80 masks and 16 position rows.
CPU and file cases insert 16 or 64 record buffers after the results and append
one page prefix and ID segment for each of 8 or 32 primary readers.
Same-batch execution appends four original UINT32 page maps, local FA page
prefixes and borrowed header prefixes. FA page prefixes store unsigned
32-bit words. Position rows, IDs and headers use signed 32-bit words. These
FA fields use byte tensors with four-byte word alignment. Page prefixes
follow token and lane order. CPU ID segments follow physical Core order.

MLA computes Query and updates the private Window. K134 consumes both
branches and the accepted C2 inputs. Its sixteen outputs feed WO in token
and half order. The local tail runs K26, K101, K234, K238 and K244.
The local expert results terminate the Run before any Combine stage.

| Source terminal | Per-owner shape | Storage | Original logical owners |
| --------------- | --------------- | ------- | ----------------------- |
| window | [256,544] | u8 | all 80 FA owners: columns 0,1,3,4 on all rows/Regions |
| selected | [1,24] | u8 | 0..7 |
| weights | [1,6] | fp32 | 0..7 |
| slot0_result .. slot3_result | [16,5120] | bf16 | roots 0,30,60,90 |
| slot0_count .. slot2_count | [1,8] | u8 | each routed slot's original 24 members |
| slot3_count | [1,8] | u8 | 24,25,54,55,84,85,90..119 |
| slot0_map .. slot2_map | [16,8] | u8 | roots 0,30,60 |
| slot[0..2]_index_[row] | [1,4] | u8 | roots 0,30,60; all 16 capacity rows |
| slot[0..2]_weight_[row] | [1,1] | fp32 | roots 0,30,60; all 16 capacity rows |

The [layer tests](../../cases/layers/l3_c2_reuse/test_l3_c2_reuse.py)
compare every field in owner order using the [layer checks](../../cases/common/test_support/layer_outputs.py).
