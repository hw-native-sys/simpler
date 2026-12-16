# WO projection tensor and deployment contract

Source: kernel-lib `3523b69f8ff166e719d1b3761d4b37583ea683b4`,
`models/dsv41/operators/wo_projection` and its matching examples. The logical
entry remains `101 / project_wo` with four PEs per Core.

## Complete input storage

All six inputs use UINT8 storage for FP8 codes or E8M0 scales. Native inputs
already use the encoded axes and retain their original identity and strides.
Each field can independently be Host data or an existing native Tensor.

| Input | Original Host shape | Complete encoded shape |
| ----- | ------------------- | ---------------------- |
| `codes` | `[8,64,512]` | `[8,8,4096]` |
| `scales` | `[8,64,16]` | `[8,8,128]` |
| `wa` | `[8,32,4096,32]` | `[8,4096,1024]` |
| `sa` | `[8,64,1024,2]` | `[8,1024,128]` |
| `wb` | `[160,8192,32]` | `[8192,5120]` |
| `sb` | `[128,5120,2]` | `[5120,256]` |

`program.py` encodes/uploads each complete Host field. `deploy.prepare` binds
existing Tensors and reserves uniform storage. Only C++ orchestration selects
the original eight groups, eight parts per group, Tensor views and Core/PE
placement. No per-owner packing or mathematical slicing occurs in Python.

## Owners and private SRAM

Logical owner `r` maps to child `r % 4`, Core `r // 4`, using the caller's actual
physical Device list. Each Device has 16 producer owners and 20 output owners.
Core 0-15 computes WO-A, quantization and WO-B; Core 0-19 produces its final
output. Core 20-29 has no mathematical task.

| Private field | Per-Core reserved extent | Actual mathematical use |
| ------------- | ------------------------ | ----------------------- |
| FP32 partial | 163840 B, `[8,5120]` | 64 producers |
| BF16 output | 1024 B, `[8,64]` | 80 output owners |
| Binding/route observations | 17408 B | Metadata, not payload instrumentation |
| Uniform allocation capacity | 196608 B | Every one of the 120 Core windows |

Uniform capacity includes unused regions and idle Cores; it does not create
120 partial replicas. Native inputs resident in SRAM have their own actual
allocations and must also be counted. Read-only Host fields may reside in home
GM. Every private writable partial/output remains in its owning Core's SRAM.

## Computation and synchronization

The original private function order, WO-A K128 panels, GMOV Core4 gather,
TMATMUL_MX_ACC, quantization and output-owner reduction remain recognizable in
one `kernel.cpp`. Each output owner sums producers 0-63 in that order and rounds
once to BF16; there is no intermediate allreduce replica or separate gather.

The source's 80-member lane crosses four native Devices. The native graph uses
one local Group-bearing projection task, a common ready fence, a Group-free
ordered-reduction task and a common consumed fence per Device. Local Group IDs
0-3 each contain the same PE on Core 0-19 of that Device. GM carries the address
directory and bounded CPU-control counters, while partial payload is read
directly from its producer SRAM using PTO. This phase boundary strengthens
readiness across PEs; it is not a claim of identical source overlap or timing.

## Whole-operator verification

The original `fixed_batch` and `native_grouped_projection` callbacks and golden
mathematics are retained. Each output contains 40960 elements and keeps the
original `atol=0.01`, `rtol=0.0078125`, `max_error_ratio=0.005` rule: at most
205 failing elements. Native GM and mixed peer-SRAM/Host cases additionally
check addresses, strides, balanced owners and repeated reuse.

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/wo_projection \
  --platform wsesim --runtime host_build_graph --device 0-3 \
  --max-parallel 1 --require-pto-isa --pto-session-timeout 1800
```

The execution fixture selects the independent 30-Core model; shared defaults
remain unchanged. Ordinary native PE/sync traces measure Host elapsed time,
not hardware cycles. Full memory-access capture and the original NPU Recipes
replay are separate from this native functional acceptance.
