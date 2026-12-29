# Source tensor contract: window_cache

For standalone Host inputs, cos/sin are first rounded to BF16 using round-to-nearest-even, then written into FP32 slots. The complete layer reuses rotation prepared upstream. All 80 complete window copies are compared byte for byte with an independent CPU reference, covering written records and unwritten slots; decoded payload and scale are also checked under the original rules.

## Source 120-Core deployment

The complete layer's `window_kv` performs an in-place AllReduce of FP32 `kv_sum[8,512]` on logical Cores 80–119. Logical Cores 80–111 reuse the projection's parameter block and reduction buffer, performing RMSNorm, RoPE and quantization as 8 tokens × 4 shards. For the standalone case, the Host loads KV inputs and rotation parameters onto the same set of Cores.

Native entry 20 runs on local Cores 20–27 of each reticle by default. In the MLA composition, it reads the projection's local `kv_sum` and `rotation` Tensor views directly after the projection completes. Entry 20 takes those views, the local 128-channel `gamma` view, and the writable arena containing the 136-byte shard. The standalone tests check every receiver, including duplicate valid slots and invalid tail entries. Each resident input binding supplies one same-Core endpoint per rank and a producer completion. A producer submitted in the same orchestration supplies its dependency when entry 20 is launched.

Entry 20 receives the RMS epsilon as an FP32 scalar encoded in the launch arguments. The standalone operator and L25 use `1e-6`. Both Draft branches and the Target MLA component use `1e-20`.

The cache call carries 408 tensors and 22 scalars. The 232 INOUT views
cover 32 shards, 80 windows and 120 private workspaces. The 176 input views
cover 32 triples of projection, rotation and gamma plus 80 slot tables.
The last scalar, `valid_rows`,
is 8 on Target, the accepted input length (1 to 8) on the Draft history path,
and 7 for temporary Draft query records. K20 and K221 each receive it as the
third scalar. Only prefix slots are checked and updated. Padded rows keep
their scheduled PEs and cannot supersede a valid writer.

## Inputs, shards and delivery

| Stage | Logical inputs and types | Effective shards and compute members | Output, layout and delivery |
| ----- | ------------------------ | ------------------------------------ | --------------------------- |
| KV normalization, RoPE and quantization | kv_sum FP32 [8,512], gamma BF16 [512], rotation parameters FP32 [8,32,2] | 80–111 arranged as 8 rows × 4 channel shards; each Core handles 128 channels, with each of four PEs quantizing 32 channels | Each row has 512 FP8 codes and 16 BF16 scales, encoded as 544 B |
| FA window update | 32 source shards of 136 B, Host slot U32 [8] | A token's four shards come from logical Cores 80+4t+c; each Core has 128 B of FP8 and 8 B of BF16 scales | After source Cores finish, four reticle-local `wse::gather(8/9, 136 B)` calls collect each reticle's eight shards (1,088 B), `wse::allgather(4, 1,088 B)` assembles all 32 shards (4,352 B) across the four reticle representatives, and four `wse::broadcast(20, 4,352 B)` calls distribute the full packet to the 80 FA window receivers (24,576 B collective workspace per participating Core, fenced with `pipe_sync()` around `allgather`). Each receiver then writes the target slot rows (code offset `128c`, scale offset `512+8c`). The last token targeting a repeated slot supplies its record. |

In `prepare_cache_shard`, each of the four PEs uses an M32 Tile to reduce the squared sum of that token's 128 channels, then publishes its FP32 partial to a SharedTile with masked TMOV. Each PE reads the four partials into local Tiles and adds them in PE-number order. The normalized result is rounded to BF16 in the Tile; `TSHUF` exchanges even/odd pairs in the last 64 channels for forward rotation, followed by quantization in groups of 32 channels. Each Core writes 128 B of FP8 codes and 8 B of BF16 scales for the subsequent gather.

The default cache preparation uses Cores 20–27 on each Device. In MLA, its ordered
Core list is the first eight blocks of the KV projection list on that Device.
Cache preparation reads the producers' KV and RoPE SRAM views directly.
Logical source shard order and the FA window recipients are independent of this placement.

The following device final-state view is for `fixed_batch`. Shapes include the capacity and padding actually observed by this case.

| Final-state tensor | Observed shape per owner | dtype | Physical owner |
| ------------------ | ------------------------ | ----- | -------------- |
| `window` | `[256, 544]` | u8 | 0–1,3–4,6–7,9–10,12–13,15–16,18–19,21–22,24–25,27–28,30–31,33–34,36–37,39–40,42–43,45–46,48–49,51–52,54–55,57–58,60–61,63–64,66–67,69–70,72–73,75–76,78–79,81–82,84–85,87–88,90–91,93–94,96–97,99–100,102–103,105–106,108–109,111–112,114–115,117–118 |

[Physical coordinates, data types and address lookup](../common/tensor-shapes.md#coordinates-encoding-and-runtime-addresses) · [MLA Prolog deployment](../../operators/mla_prolog/kernels/orchestration/deploy.py)
