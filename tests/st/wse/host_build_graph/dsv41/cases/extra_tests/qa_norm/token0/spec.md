# QA normalization to Indexer Q

`token0` uses 16 logical resident cores. Owners 0–9 run
`qa_norm` with four PEs each. Q projection uses owners 10 and 11. Owners
12 and 13 receive the final packed Q record. All owners use one Device. Each owner uses the physical Core selected by the deployment.
[Simpler case](test_qa_norm_indexer_q.py)

| Tensor | Shape or storage | Owners |
| ------ | ---------------- | ------ |
| QA | BF16 `[8,1280]`, all ones | Replicated to the ten QA producers. Each PE reduces 320 columns of token 0. |
| Gamma | BF16 `[1280]`, seeded QR values | Each producer receives 128 consecutive channels. |
| QR | E4M3 codes `[1,1280]`, E8M0 scales `[1,40]` | One K128 shard per producer, one 32-element group per PE. Codes and scales follow the 256 BF16 bytes at offsets 256 and 384. |
| Q projection inputs | U8 `[1,1280]` and `[1,40]` | Gathered into padded M64 payload and scale buffers on owners 10 and 11. |
| Q result | `[1,1,68]` packed record plus guards | Owners 12 and 13. |

A single graph submits K14 with ten Blocks. The Q exchange consumes the
128-byte code and four-byte scale slices in rank order. Each projection
owner reads twenty slices. The original Q source payload contains
`0xA5`, so projection must use the gathered producer bytes.

The exact checks cover QA and Gamma input readback, the ten producer code and
scale shards, both Q projection inputs, and Q records, guards and observed
state. The verifier must also reject the eleven single-byte corruptions used
by the source check. The gather uses same-Device and same-domain peer SRAM sources.
