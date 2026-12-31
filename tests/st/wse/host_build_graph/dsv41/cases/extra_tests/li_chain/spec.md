# LI projection chain

Both cases run four PEs on each of 80 logical Cores. Rank `r` maps to
physical Core `30 * (r % 4) + r // 4` by default for Q and Weights.
The registration replay case reuses the same Worker and binding after the first Run completes.

- [Q](../../../operators/indexer_q/spec.md) uses one E4M3 QR row of 1280 channels with
  40 E8M0 scales. Each of 32 complete-head jobs computes two 64-column
  projections. The jobs favor local QR shards and packet recipients.
  Ranks 72, 73 and 74 receive RoPE output and apply the explicit normalized
  Hadamard transform. The first receiver exports U8 `[32,68]` with 64 code
  bytes and four scales per head.
- [Weights](../../../operators/indexer_head_weights/spec.md) takes BF16 X `[8,64]` and W
  `[64,32]` on each of 80 split-K ranks. Rank 37 exports BF16 `[8,32]`
  after the FP32 reduction and scaling by 1/64.
- [K](../../../operators/indexer_k/spec.md) partitions BF16 `[8,512]` across eight K64
  ranks on the first selected Device. Each local
  operand has 128 rows with zero padding. Rank zero exports the FP32
  reduced projection, BF16 RoPE and normalized Hadamard outputs, each
  `[8,128]`, and U8 `[8,68]` records.

`li_chain` initializes the projection inputs from the seeded fixture.
`li_chain_bound` executes [QA normalization](../../../operators/qa_norm/spec.md)
in the same native graph. The Host writes the fixture's precomputed
normalized X directly into the eighty distinct rank slots. Rank 64 owns
the original full latent matrix. The K receivers assemble their own
K64 columns with one bounded exchange. The case checks
the ten QR code and scale shards for token zero, all normalized X shards
and the full latent output. The standalone input slots carry unrelated
bytes, so accidental reads fail the exact checks.

The in-core IDs are Q 0, exchange 1, Weights 2, K 3 and QA normalization
14. The QR and RoPE readers depend on the respective writes. W and K
read independent inputs. The scope's four-PE members, including empty
receivers, join ready and consumed Group barriers around each exchange
within the Device. Each Exchange Block has 12 Tensor slots. An idle
participant reads the group, dispatch and pair counts from the first
24 bytes of its private header. It has no data or notification operands.

The root carries all tensors before any scalars. The first two scalars
select QA and latent delivery. The remaining fields follow the order QA
(when present), Q, Weights, K and then K delivery (when present).
The default ordinary and bound placements use 520 tensors and 59 scalars,
and 889 tensors and 114 scalars, respectively. A QR packet written by QA
appears only once in the root. Each K receiver similarly shares its
delivery destination with its projection input. Readback checks the
exchange directory rows, source and destination Core order, offsets and
byte counts against the original transfer endpoints.

The registration reuse test also launches the same prepared Q, Weights and
K binding twice before retiring the single issued registration. Replay
retains the same SRAM allocations and performs no additional initialization.
The actual latest completed Run authorizes release. Both executions
check the full original LI outputs.
