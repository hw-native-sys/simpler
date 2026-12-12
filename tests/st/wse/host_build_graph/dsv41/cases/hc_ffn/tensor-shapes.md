# HC-FFN tensor contract

The source full-size `fixed_batch` case has 8 tokens, 4 residual streams and
5120 hidden columns. The native standalone placement uses 80 logical owners,
with hidden columns `[64*r, 64*(r+1))` on owner `r`.

| Tensor | Logical shape | Per-owner storage | Type |
| --- | --- | --- | --- |
| Residual input | `[8, 4, 5120]` | `[8, 4, 64]` | BF16 |
| Attention input | `[8, 5120]` | `[8, 64]` | BF16 |
| Input coefficients | `[8, 24]` | Complete replica | FP32 |
| Mix weights | `[24, 4, 5120]` | `[4, 64, 32]`, coefficients 24–31 zero | HF32 in FP32 storage |
| Gamma | `[5120]` | Complete replica | BF16 |
| `post_z` | `[8, 4, 5120]` | `[32, 64]` | BF16 |
| Statistics | `[8, 32]` | Complete reduced replica on all 80 owners | FP32 |
| `xffn` | `[8, 5120]` | `[8, 64]` | BF16 |
| `ffn_coeff` | `[8, 24]` | Complete replica on all 80 owners | FP32 |

`device_id=device_ids[r%4]`, `core_id=r//4`: each selected Device uses Core0–19
and all four PEs. PE `p` handles tokens `2*p` and `2*p+1`. Physical Device IDs
are distinct from child Worker indices. The independent test model has 30 Cores
per Device; Core20–29 are idle.

[Deployment and SRAM allocation](../../operators/hc_ffn/kernels/orchestration/deploy.py)
and [private offsets](../../operators/hc_ffn/kernels/orchestration/layout.py)
define binding and lifetime. Numerical execution is pending main-thread validation;
compilation and collection do not establish a numerical pass.
