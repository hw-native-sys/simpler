# QA normalization

The 80 logical source owners represent eight tokens and ten K128 shards per token. Logical owner `b` reads row `b//10` from its resident BF16 QA `[8,1280]`, and its local BF16 gamma `[128]`. Each PE accumulates ten K32 square sums for a quarter of that row. Four GMOV instructions collect the FP32 partials, which are added in PE order 0, 1, 2, 3. The kernel computes the RMS inverse with epsilon `1e-6`, normalizes its selected 32 columns, multiplies gamma, rounds to BF16, and quantizes that BF16 tile to MX32.

The native placement is `device_ids[b%4]`, Core `b//4`, with four PEs. Each selected Device hosts 20 owners. The standalone entry retains source kernel ID 14. The native CPU context attachment binds the existing four PE threads for GMOV; it does not create replacement PE threads or compute payloads.

| Field | Per-owner shape and type | Logical position | Native SRAM offset | Bytes |
| ----- | ------------------------ | ---------------- | -----------------: | ----: |
| qa | `[8,1280]` BF16 | Complete source QA replica | 0 | 20480 |
| gamma | `[128]` BF16 | Columns `128*(b%10)` through `128*(b%10+1)` | 20480 | 256 |
| qr | `[1,128]` BF16 | Token `b//10`, the same columns | 20736 | 256 |
| qr_codes | `[1,128]` E4M3FN | The same token and columns | 20992 | 128 |
| qr_scales | `[1,4]` E8M0 | Groups starting at `4*(b%10)` | 21120 | 4 |

The native byte arena occupies 21184 bytes of its executing Core's application SRAM. Offsets are a native ABI contract, rather than the original platform's SRAM frame. All 80 owners run in one four-Device grouped Host invocation. No system Group ID or inter-Device barrier is needed by this standalone operation.

In the original composed layer, these producers publish codes and scales for the subsequent platform Gather. Q projection consumers receive `[8,1280]` codes and `[8,40]` scales; Indexer consumes the source owners, local addresses and completion point. This standalone implementation exposes the actual output addresses without pretending to execute that downstream Gather.

## Precision contract

QA, gamma and QR use BF16, matching the original Query/RMSNorm path. The inverse RMS and square sums are FP32. The shared `quantize_ocp32` derives E8M0 scales from BF16 exponents, scales and clips in FP32, and converts to E4M3FN with the original rounding behavior. Code and scale outputs are observed as U8.

The original cases remain `fixed_batch`, `random`, `tail`, `zero`, and `boundary`. The fixed batch and boundary QR outputs require exact equality. The other QR outputs use the original QKV BF16 tolerance: absolute `1e-2`, relative `1/128`, and at most `round(0.005*N)` failing values over the complete logical tensor. Every case requires exact code/scale bytes, exact agreement with quantization of the published device QR, and the zero case requires an exactly zero fourth QR row. The reference and comparison logic remain in [golden.py](golden.py).
