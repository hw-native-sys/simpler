# LI projection chain

Both cases run four PEs on each of 80 logical Cores. Rank `r` maps to
the selected Device at index `r % 4` and Core `r // 4` for Q and Weights.
Each case runs twice on one Worker with fresh bindings after completion.

- [Q](../q/tensor-shapes.md) uses one E4M3 QR row of 1280 channels with
  40 E8M0 scales. Each of 32 complete-head jobs computes two 64-column
  projections. The jobs favor local QR shards and packet recipients.
  Ranks 72, 73 and 74 receive RoPE output and apply the explicit normalized
  Hadamard transform. The first receiver exports U8 `[32,68]` with 64 code
  bytes and four scales per head.
- [Weights](../weights/tensor-shapes.md) takes BF16 X `[8,64]` and W
  `[64,32]` on each of 80 split-K ranks. Rank 37 exports BF16 `[8,32]`
  after the FP32 reduction and scaling by 1/64.
- [K](../k/tensor-shapes.md) partitions BF16 `[8,512]` across eight K64
  ranks on the first selected Device. Each local
  operand has 128 rows with zero padding. Rank zero exports the FP32
  reduced projection, BF16 RoPE and normalized Hadamard outputs, each
  `[8,128]`, and U8 `[8,68]` records.

`li_chain` initializes the projection inputs from the seeded fixture.
`li_chain_bound` executes [QA normalization](../qa_norm/tensor-shapes.md)
in the same native graph. The Host writes the fixture's precomputed
normalized X directly into the eighty distinct rank slots. Rank 64 owns
the original full latent matrix. The K receivers assemble their own
K64 columns with one bounded exchange. The case checks
the ten QR code and scale shards for token zero, all normalized X shards
and the full latent output. The standalone input slots carry unrelated
bytes, so accidental reads fail the exact checks.

The in-core IDs are Q 0, exchange 1, Weights 2, K 3 and QA normalization
14. Native task completions order shared Cores. The scope's four-PE
members, including empty receivers, join ready and consumed Group
barriers around the cross-Device exchanges.

The registration reuse test also launches the same prepared Q, Weights and
K binding twice before retiring the single issued registration. Replay
retains the same SRAM allocations and performs no additional initialization.
The actual latest completed Run authorizes release. Both executions
check the full original LI outputs.
