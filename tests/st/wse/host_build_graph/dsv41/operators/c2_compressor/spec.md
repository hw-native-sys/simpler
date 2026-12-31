# C2 compressor tensor contract

## Deployment on the 120-Core reticle

Kernel 61 projects on 80 Cores of one Device with four PEs per Block. Each external source adds a sender Block.
Each ordered logical rank owns the K64 slice beginning at channel `64 * rank`.
The standalone cases use the supplied member and placement order.
The layer uses the exact physical owners of the eighty HC normalization shards.
Group 3 contains all 320 physical PEs in Device, Core and PE order.

The standalone program prepares one fixed SRAM batch at the requested arena offset.
It protects the header, activation, carry and rotation separately from writable fields.
WK and WG each use 65,536 model bytes. Pool owners also hold 2,048 bytes of gamma. The same check holds for dynamically allocated frames in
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
| Projection | BF16 X[8,5120] feeds BF16 WK and WG[512,5120]. Each Core loads its BF16[8,64] input once through Shared. Each PE computes eight N16 tiles for both branches at its contiguous N128. | Host inputs are partitioned at deployment. A compatible resident shard is read in place. Displaced shards use paired AllToAllV transfers. All PEs drain FP32 partials before the first Group barrier. |
| Ordered FP32 sum | All 80 projection Cores reduce both K and G FP32 partials (32,768 B total) in place via `wse::allreduce<float>(80, SUM)` into `ArDstOff` (offset `23296` within `ExchangeBytes = 155648`). | Each Core holds a `Table<80>` reduction entry. The second Group barrier retires the reduction before pool owners and state owners read `ArDstOff` locally (eliminating the separate reducer-to-pool fetch stage). |
| Pooling and normalization | Each of the four pool owners reads its pair of K/G slices locally from `ArDstOff`. PE-local gated pooling rounds to BF16 RNE. Masked TMOV shares the four N128 squared sums. RMSNorm adds in PE order with epsilon `1e-6`. | Each pool owner writes its own N64 row (`1,024 B`) and participates in `wse::gather(4, 1,024 B)` onto pool owner 0, which transposes the four rows and distributes missing rows via `wse::scatter(8/9, 512 B)` to the final eight receivers. The last barrier fences all reads. |
| Main cache | Each pool owner writes one mapped 320-byte row per batch at the logical position `start//2 + row`. Each PE writes eight quantized groups. PE3 rotates the final 64 components using its row's cosine and sine pairs. | The four writers select their own local home view of shared GM. Only those writers receive rotation and 128 bytes of scratch. The layer colocates all four on the Device and grants only their exact update rows. |
| Carry and state | An odd start reads the original FP32[2,512] carry for row zero. The next batch uses the previous projected token 7. The final state uses token 7 at odd starts and token 6 at even starts. | The initial carry remains immutable for replay. A second batch has its own carry workspace when required. Eight state owners copy contiguous K and G values locally from `ArDstOff` into consumed partial storage. |

## Outputs

| Tensor | Effective shape per owner | dtype | Placement |
| ------ | ------------------------- | ----- | --------- |
| `c2_state` | [2,64] | FP32 | Projection ranks 0–7, each holding 64 contiguous channels of K/G |
| `latent_k64` | [4,64] | BF16 | Standalone ranks 0–7 expose four live rows in an [8,64] allocation. In L2 each prefix belongs to the corresponding K input allocation on the Device. |

`fixed_batch` starts at position 11, `two_batches` starts at positions 11 and 19, and `even_start` starts at position 10.
Each case compares 3,072 state and latent elements across the eight logical outputs.
The resident two-batch cache case checks both invocations, all eight mapped records, the untouched slots and every original source shard.
A standalone invocation uses seven Group barriers for one batch and ten for two batches. Only the final batch publishes the standalone prefix.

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
For a composed writeback, the four valid rows go directly to the K receiver on the Device.
K61 receives separate first and second prefix addresses from the actual K input tensors. The first set of normalized rows drains before a second pooling pass
reuses the private seven-shard storage. The paired writeback uses fourteen Group barriers in total.
Independent calls retain their single final latent and the 1024-byte backing contract.

The standalone operator uses RMSNorm epsilon `1e-6`. [C2 Full](../../layers/l2_c2_full/spec.md) builds this kernel with `DSV41_LAYER_RMS_NORM_EPS=1e-20f` to match the Flash checkpoint.

## Resident backbone

In the backbone, C++ reserves the FP32 reduction payload and K records
within the cache budget and passes the checked addresses at submission.
The independent entry still accepts typed FP32 reduction tensors.
