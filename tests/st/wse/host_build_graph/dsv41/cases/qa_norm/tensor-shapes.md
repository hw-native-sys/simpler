# QA normalization

The 80 logical source owners represent eight tokens and ten K128 shards per token. Logical owner `b` reads row `b//10` from its resident BF16 QA `[8,1280]`, and its local BF16 gamma `[128]`. Each PE accumulates ten K32 square sums for a quarter of that row. Each PE publishes its FP32 partial to a SharedTile with masked TMOV. All four PEs read the four partials into local Tiles and add them in PE order 0, 1, 2, 3. The kernel computes the RMS inverse with epsilon `1e-6`, normalizes its selected 32 columns, multiplies gamma, rounds to BF16, and quantizes that BF16 tile to MX32.

Logical owner `b` runs on `device_ids[b%4]`, physical Core `cores[b%4][b//4]`, with four PEs. The default Core list is 0–19 on each Device. Deployment uses the same ordered Core list for SRAM binding and dispatch. MLA uses the HC QA Core list so the QA producer and consumer share SRAM. Kernel 14 loads the Host QA rows or reads the existing HC replica directly. It loads gamma, computes the output and clears only the 60-byte tail and any unpublished BF16 QR field in the same task.

| Field | Per-owner shape and type | Logical position | Native SRAM offset | Bytes |
| ----- | ------------------------ | ---------------- | -----------------: | ----: |
| qa | `[8,1280]` BF16 | Complete source QA replica | 0 | 20480 |
| gamma | `[128]` BF16 | Columns `128*(b%10)` through `128*(b%10+1)` | 20480 | 256 |
| qr | `[1,128]` BF16 | Token `b//10`, the same columns | 20736 | 256 |
| qr_codes | `[1,128]` E4M3FN | The same token and columns | 20992 | 128 |
| qr_scales | `[1,4]` E8M0 | Groups starting at `4*(b%10)` | 21120 | 4 |

The native byte arena occupies 21184 bytes of its executing Core's application SRAM. Offsets are a native ABI contract, rather than the original platform's SRAM frame. All 80 owners run in one four-Device grouped Host invocation. No system Group ID or inter-Device barrier is needed by this standalone operation.

Each Device runs one task with 20 Blocks for eight tokens. The [token0](token0/tensor-shapes.md) case uses keys 2 and 3 to validate the per-Device Block counts before launching the same entry.

In the original composed layer, these producers publish codes and scales for the subsequent platform Gather. Q projection consumers receive `[8,1280]` codes and `[8,40]` scales; Indexer consumes the source owners, local addresses and completion point. This standalone implementation exposes the actual output addresses without pretending to execute that downstream Gather.

## Precision contract

QA, gamma and QR use BF16, matching the original Query/RMSNorm path. The inverse RMS and square sums are FP32. The shared `quantize_ocp32` derives E8M0 scales from BF16 exponents, scales and clips in FP32, and converts to E4M3FN with the original rounding behavior. Code and scale outputs are observed as U8.

The standalone cases are `fixed_batch`, `random`, and `boundary`. Fixed batch checks exact output, repeated execution, and the optional BF16 write. Boundary checks exact output at the MX rounding, scale, and underflow boundaries. Random includes `QA[0, -1] = 128` and an all-zero fourth row alongside six random rows. The complete random QR tensor uses absolute tolerance `1e-2`, relative tolerance `1/128`, and a budget of `round(0.005*N)` failing values. The first row has a separate check with zero failing values allowed, and the fourth row must be exactly zero. All cases require exact code and scale bytes and agreement with quantization of the published device QR. [Reference and checks](golden.py)

The MLA composition binds the existing HC QA output as a read-only SRAM Tensor on each rank. Its launch waits for HC completion and publishes only QR codes and scales. The standalone case initializes its own QA input and also publishes BF16 QR by default.

The `hc_sharded` and `hc_boundary` cases launch HC QA and pass its resident replica descriptors to QA Norm. Both runs check the original Tensor identities, offsets and strides. Their independent CPU reference computes HC from the original inputs and adds the QA projection in K64 rank order before BF16 rounding. The QA Norm reference uses that result and the original gamma to check QR, codes and scales exactly on both repetitions.
