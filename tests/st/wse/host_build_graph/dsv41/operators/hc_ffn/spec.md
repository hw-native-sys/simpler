# HC FFN

K234 runs one Task on one Device with 80 ordered owners plus actual
external senders, four PEs per Block. Each owner handles 64 hidden
channels. The entry takes 80 independent read-only weight records, 80 workspaces and 80 triples
of residual BF16[8,4,64], attention BF16[8,64] and coefficients
FP32[8,24], followed by three columns of 80 outputs. A Group scalar precedes 80 packed Core, remote mask and
workspace offset words. Remote inputs use paired AllToAllV transfers
of 4096, 1024 and 768 bytes respectively with per-field notifications.
The workspace includes 64 bytes of exchange state after the collective
storage and requires layout::REQUIRED bytes aligned to 64.

Fn has logical shape [24,20480]. Each rank stores HF32-in-FP32
[4,64,32] including eight padding columns. The 33088-byte weight record also
contains scale, bias and gamma. HC Post accumulates residual streams
in order and rounds to BF16 before pre-mixing. The four stream dot
products combine in a balanced FP32 tree. Statistics widen to FP64
for butterfly AllReduce. RMS normalization rounds the inverse RMS
to FP32 before scaling and applying gamma.

The leaf takes eight tensors and nine scalars. The post_z [8,4,64],
xffn [8,64] and ffn_coeff [8,24] results are independent outputs.
They contain BF16, BF16 and FP32 data. In C2, xffn is a U8[1024]
record for Gate. The coefficient input is U8[768] from HCQA.
The Engram path supplies the residual as a U8[4096] record.
A chain with external senders uses byte records for all activations
and results. Each attention-only sender reports eight 128-byte input
slices and sends one 1024-byte message.

In C2 each HC owner takes 65536 bytes of layer_workspace, following
the 65536-byte K26 slice where present. Its read-only weights follow
the WO projection record on the 64 projecting Cores. The other 16
HC owners need only the HC record. Keep xffn through its last Gate
or expert read and retain post_z and ffn_coeff until Combine finishes
where applicable. The standalone case checks all three outputs.
The backbone may place the projection weights and the HC weights on
different Cores. Only colocated stages share a model column or a scratch
column. Remapped deployments keep independent pack, projection and HC
orders. In resident graphs the FFN composition reserves xffn, post_z and
ffn_coeff on each HC owner before assigning the rest of the workspace
to WO/HC. Gate reads xffn and K136 reads post_z and ffn_coeff. These
reservations remain live through the last reader in each layer.
Draft supplies native BF16 and FP32 results, with offsets in
elements and tensor dependencies through the final MoE readers.
The resident chain checks K234's eight Tensor and nine Scalar slots
before registration.
