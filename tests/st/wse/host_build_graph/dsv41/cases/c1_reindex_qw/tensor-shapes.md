# c1_reindex_qw

The original contract is kernel-lib `905c503cf3446ca451de3b11add676dc61c4757e`.
Logical owner `r` binds physical Device `device_ids[r % 4]`, Core `r // 4`.
The full source cases and comparison rules remain in `application.py` and `golden.py`.

| Field | Owner-local shape | Encoding | Logical owners |
| ----- | ----------------- | -------- | -------------- |
| QR | 8 x 1280 | E4M3 + 8 x 40 E8M0 scales | 0..63 |
| Q weights | 1280 x 64 | K-major E4M3 + 64 x 40 scales | 0..63 |
| X | 8 x 64 | BF16 | 0..79 |
| W weights | 64 x 32 | K-major BF16 | 0..79 |
| Rotated Q | 8 x 64 | FP32 | 0..63 |
| W partial / ordered SUM80 | 8 x 32 | FP32 | 0..79 / row owners 64..71 |
| scan_q | 1 x 2176 | 32 records of 64 code + 4 scale bytes | all 120 |
| scan_weights | 1 x 32 | FP32 | all 120 |

All local fields lie inside a 229376-byte application-SRAM arena. The source-common
Host deployment publishes an explicit ordered Endpoint table recording actual source
Device/Core/address/extent. Same-Device consumers read that SRAM directly; only
foreign consumers read common publication storage. W contributions remain rank-ordered
0..79; Q owners 0..63 and W reducers 64..71 run concurrently after W publication.

Source entry65 is lowered into W publication then concurrent Q/W completion. Entry68
retains all 120 scan replicas and the original logical LI query assignment. C1 latent
entry69 additionally lowers row normalization and cross-Device shard delivery into two
completion-ordered phases. C2 optional prepare retains key projection, allreduce,
gather, normalization/rotation/encoding and replica publication as explicit phases.

This file records the source contract and candidate implementation. Numerical and
synchronization execution of the fresh candidate is pending the validation owner.
