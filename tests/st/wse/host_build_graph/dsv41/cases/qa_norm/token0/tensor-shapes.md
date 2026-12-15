# QA normalization to Indexer Q

`token0`, selected by the source's `qa_norm_q` alias, preserves the source's
16 logical resident cores. Owners 0–9 run
`qa_norm` with four PEs each. Q projection uses owners 10 and 11. Owners
12 and 13 receive the final packed Q record. Simpler maps logical owner
`b` to Device `device_ids[b % 4]` and local Core `b // 4`.
[Source case](https://github.com/zhusy54/wse-kernel-lib/blob/905c503/examples/dsv41/cases/qa_norm_indexer_q/tensor-shapes.md)

| Tensor | Shape or storage | Owners |
| ------ | ---------------- | ------ |
| QA | BF16 `[8,1280]`, all ones | Replicated to the ten QA producers. Each PE reduces 320 columns of token 0. |
| Gamma | BF16 `[1280]`, seeded QR values | Each producer receives 128 consecutive channels. |
| QR | BF16 `[1,1280]`, E4M3 codes `[1,1280]`, E8M0 scales `[1,40]` | One K128 shard per producer, one 32-element group per PE. |
| Q projection inputs | U8 `[1,1280]` and `[1,40]` | Gathered into padded M64 payload and scale buffers on owners 10 and 11. |
| Q result | `[1,1,68]` packed record plus guards | Owners 12 and 13. |

The ten producer shards run in two independent submissions within one Worker
run. The QA Norm launch uses the callables keyed by 3 and 2 Cores per Device.
The case runs in Daily and with explicit `--manual include`. The Q binding consumes the producer's resident
Endpoints after the producer run completes. The original Q source payload
contains `0xA5`, so projection must use the gathered producer bytes.

The exact checks cover QA and Gamma input readback, the ten producer code and
scale shards, both Q projection inputs, and Q records, guards and observed
state. The verifier must also reject the eleven single-byte corruptions used
by the source check. The gather records verify that the execution used both
same-Device SRAM and foreign GM routes.
