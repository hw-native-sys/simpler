# C2 compressor tensor contract

## Deployment on the 120-Core reticle

One grouped invocation of kernel 61 has twenty Blocks per Device and four PEs per Block.
Each ordered logical rank owns the K64 slice beginning at channel `64 * rank`.
The standalone cases use the supplied member and placement order.
The layer uses the exact physical owners of the eighty HC normalization shards.
Group 3 contains all 320 physical PEs in Device, Core and PE order.

The standalone program prepares one fixed SRAM batch at the requested arena offset.
It registers the headers, weights, Host shards, carry, scales, rotation and all indirect
tables as one static image. The same check holds for dynamically allocated frames in
a composed invocation. Replay keeps this generation until the batch retires. Runtime
writes exclude all those bytes and target only the used part of the latent buffer.
Only the main-cache variant passes the actual writable home-GM view to the writer.

The standalone resident entry takes the HC producer's current norm publication.
Each successful Run supplies 80 ordered BF16[8,64] slices at its own physical frame offsets with 128 B row strides.
Preparation checks the actual Run, Worker, allocation lifetime, generation and all ordered endpoints before uploading.
It waits the producer successfully and protects the original generation through the last consumer.
Replaying HC replaces the publication even when the address and bytes are unchanged.
Two live batches retain separate frame stacks until the compressor has finished reading both.

| Stage | Partitioning | Delivery and synchronization |
| ----- | ------------ | ---------------------------- |
| Projection | BF16 X[8,5120] feeds BF16 WK and WG[512,5120]. Each Core loads its BF16[8,64] input once through Shared. Each PE computes eight N16 tiles for both branches at its contiguous N128. | Host inputs are partitioned at deployment. A compatible resident shard is read in place. Displaced or strided rows arrive through per-batch AllToAllV plans. A local Block barrier publishes FP32 partials. |
| Ordered FP32 sum | Sixty-four distinct Cores each reduce one N32 chunk per PE over all eighty projection ranks in logical order. Job numbers 0–31 represent K and 32–63 represent G. | Each PE sends its N32 contributions to the 64 reducers. Each reducer has 80 source slots of 512 bytes per batch. The four PEs each accumulate their own 128-byte portion in FP32. |
| Pooling and normalization | Each of four pool owners gathers only missing K/G chunks for its pair. PE-local gated pooling rounds to BF16 RNE. Masked TMOV shares the four N128 squared sums. RMSNorm adds in PE order with epsilon `1e-6`. | Each owner directly stores its own N64 result and stages seven other N64 results. An AllToAllV sends seven N64 fragments per pool owner to the other receivers. Source completion protects the next reuse. |
| Main cache | Each pool owner writes one mapped 320-byte row per batch at the logical position `start//2 + row`. Each PE writes eight quantized groups. PE3 rotates the final 64 components using its row's cosine and sine pairs. | The four writers select their own local home view of shared GM. Only those writers receive rotation and 128 bytes of scratch. The layer colocates all four on child 0 and grants only their exact update rows. |
| Carry and state | An odd start reads the original FP32[2,512] carry for row zero. The next batch uses the previous projected token 7. The final state uses token 7 at odd starts and token 6 at even starts. | The initial carry remains immutable for replay. A second batch has its own carry workspace when required. Eight state owners assemble contiguous K and G values in consumed partial storage. |

## Outputs

| Tensor | Effective shape per owner | dtype | Placement |
| ------ | ------------------------- | ----- | --------- |
| `c2_state` | [2,64] | FP32 | Projection ranks 0–7, each holding 64 contiguous channels of K/G |
| `latent_k64` | [4,64] | BF16 | Standalone ranks 0–7 expose four live rows in an [8,64] allocation. In L2 each prefix belongs to the corresponding K input allocation on child 0. |

`fixed_batch` starts at position 11, `two_batches` starts at positions 11 and 19, and `even_start` starts at position 10.
Each case compares 3,072 state and latent elements across the eight logical outputs.
The resident two-batch cache case checks both invocations, all eight mapped records, the untouched slots and every original source shard.
Deployment initializes six arrival and target pairs per batch and a separate pair
for each remote input. Two batches need 96 bytes in the 128-byte phase area.
Each invocation uses one Group barrier. The four reduction lanes, pool/state delivery and K64
distribution have independent counters and receive regions.

Standalone C2 publishes two content images after the producing Run succeeds.
Call `deployment.wait(run, timeout=600)` on the handle returned by `deployment.launch`.
An interrupted wait leaves the same handle and updates live. Direct `run.wait()` also
works. The first output access, replay or retirement checks that terminal outcome.
Close `deployment.batch` after the final observation. Reprepare after a confirmed
submission failure. Unconfirmed cleanup requires Worker teardown.
Each image covers the eight live 512-byte outputs of one field.
The unused half of each standalone latent allocation is outside the published data.
A replay issues fresh images, even when the contents are identical.
An application write to any live byte invalidates that image.
For a composed writeback, the four valid rows go directly to the K receiver on child 0.
The two-batch path preserves distinct prefix allocations and one local forty-byte descriptor
per second prefix. The first set of normalized rows drains before a second pooling pass
reuses the private seven-shard storage.
Independent calls retain their single final latent and the 1024-byte backing contract.

The standalone operator uses RMSNorm epsilon `1e-6`. [C2 Full](../layers/l2_c2_full/tensor-shapes.md) builds this kernel with `DSV41_LAYER_RMS_NORM_EPS=1e-20f` to match the Flash checkpoint.
