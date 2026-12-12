# C1 reuse FA tensor contract

## Composition and placement

The native deployment preserves `gather_segments -> sparse_fetch -> sparse_attn` as three dependent task groups in one Worker submission. The referenced attention operator is independently implemented under `operators/sparse_attn`; the C1 consumer calls its public native interface and binds actual gather/fetch tensors.

Four Devices each handle two tokens. A query has two 32-head halves; each half uses five Cores along S, with eight heads per PE. The placement for token t, half h and lane l is Device `device_ids[t // 2]`, Core `6*l + 3*(t % 2) + h`. Gather includes all 30 Cores of each Device, including inactive data owners, in its two source synchronization points.

| Stage | Inputs and encoding | Partition and outputs |
| --- | --- | --- |
| Record lookup | Q BF16 `[8,64,512]`, sink FP32 `[64]`; up to 128 window slots and 512 compressed IDs per query | Two head halves and five S lanes per token; dense window split 26/26/26/25/25; sparse lane 0 handles the window and four other lanes handle up to 128 compressed records each |
| Window/cache gathering | Window U8 `[256,544]`: FP8 `[512]` plus BF16 `[16]` per record; compressed U8 `[320]`: FP4 E2M1 payload 256 bytes plus BF16 `[32]` scales | Page-table lookup uses 128 rows per page; invisible window slots are skipped; fetched buffers stay on the owning Core |
| Attention | Decoded BF16 K/V `[512]`, Q, sink, valid counts | QK in K16 panels, FP32 maxima and denominator; BF16-rounded unnormalized PV weights; five-Core merge counts sink once per head |
| Result | FP32 merged numerator and denominator | Divide once, cast to BF16 `[32,512]` at each of 16 roots; logical output `[8,64,512]` |

Original cases `fixed_batch` and `full_640` run at full dimensions. Each owner is checked for shape, finite values, original tolerances and NRMS; the original whole-output `operator_precision` final check is also retained. Physical roots are Cores 0,1,3,4 on each Device. No Host recomputation replaces device intermediate tensors.
