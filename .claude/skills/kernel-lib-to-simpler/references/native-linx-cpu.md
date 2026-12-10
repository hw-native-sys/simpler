# Native LINX CPU target

Read this for `publish/groupsync` integrations on mainline `8fe68ce7e` or later.
The recorded starting ISA pin is `b226bae3f4908b808f460882563df14c4d11b01f`;
the selected checkout's actual `pto_isa.pin` remains authoritative.

## Build and entry identity

`KernelCompiler("wsesim")` selects `PTO_CPU_SIM_TARGET_LINX` and injects
`wse/linx_kernel_entry.h`. Keep the ordinary `kernel_entry(int64_t *)` body.
The loader verifies the WSE target marker and LINX binding entry, and binds
LINX's thread-local PE identity to the actual scheduled WSE PE. Do not manually
override that identity, load an older kernel image, or use an A2/A3 target flag
to make an earlier migration compile. A clean textual group-feature replay
does not establish entry, ABI or numerical compatibility.

Read native examples such as WSE `direct_launch/kernels/matmul_add.cpp`,
`linx_member.cpp` and Qwen's `gemv.h`, plus the pinned
`include/pto/cpu/linx/` implementation. Typical public types are
`Tile<Location::Vec, T, M, N>`, `CubeTileM32`, `CubeTileN8`,
`CubeAccumulatorM32`, and `global_tensor<T, RowMajor<...>>`. Check exact
valid-shape and stride parameters instead of mechanically substituting names.

## Private instruction storage and SRAM

Native Tiles own private instruction storage; the old `TileType`, five-axis
`GlobalTensor` and explicit `TASSIGN` API belong to a different CPU target.
Do not recreate those interfaces in a compatibility shim. Budget native Tile
capacity separately from the executing Core's application SRAM views. Observe
instruction limits, including the selected pin's local matrix operand size
limits and distinct accumulator/destination requirements. Keep private Tile
liveness bounded across loops and helper calls.

Ordinary Tensors still bind each Core's actual SRAM slice. A global view does
not transfer data or imply a shared-GM allocation. The selected wsesim can issue
direct PTO loads/stores to admitted SRAM of another Core on the same Device;
the memory_access ST scene demonstrates both directions. Use WSE Group/BlockGroup
readiness and reuse boundaries. DMA is an option when local staging is needed,
not a mandatory GM round trip for same-Device communication. Other Devices'
SRAM is not mapped by this backend.

Inspect the actual launch adapter before retaining a Core4 instruction. At the
recorded pin, `GMOV` is available in the CPU headers but exchanging with another
PE requires `linx_cpu::runCore` and its shared Core context. The selected WSE
`linx_kernel_entry.h` binds PE identity only, so compilation alone does not prove
a peer GMOV can execute. Do not launch nested CPU threads, replace the WSE
launcher, or change thread identity inside an operator. If the source collective
must be lowered to supported PTO storage operations and native PE synchronization,
preserve the real producer PE's bit patterns and all rendezvous/reuse boundaries,
and itemize the extra instructions/storage in the source-change report. Never
replace a peer operand with the invoking PE's value or treat a self-copy as a
successful Core4 exchange. Recheck assembly/type APIs at the selected pin too.

## Arithmetic and capture seams

Recheck matrix/mixed-format support, operand layouts, scale carriers,
accumulation order, conversions and special values on the current pin. Keep
source reduction order and rounding boundaries; neither an old workaround nor
a newly available fused instruction automatically establishes equivalence.
Use actual native matrix instructions, not scalar matrix loops introduced to
bypass a compile failure. Keep original dimensions and logical replicas.

At pin `b226bae3`, `operations.hpp::matrix` seeds an accumulating instruction
from its previous accumulator, then performs an FP32 FMA for each K element.
Do not infer the original platform's rounding from the `_ACC` spelling.
The recorded source-platform example selects `SuperScalarModel`
`34c110137a5c039f0283118749450e7966556118`, which
implements MX accumulation as `MatrixMul` from zero, followed by `MatrixAdd`
of the explicit previous Tile. Its original `golden/projection.py::panel_dot`
likewise sums K128 panels separately. Preserve that contract with genuine native
`TMATMUL_MX(panel, ...)` followed by native `TADD`, rather than replacing it
mechanically with native `_ACC`. If another source platform defines carried
FMA instead, use distinct destination/previous objects with that instruction.

The L25 integration exposed two real Q values whose carried-FMA results matched
the native device but crossed BF16 rounding boundaries against the original
panel reference; the error propagated through FA, WO and quantized FFN inputs.
Keep directed FP32 and BF16 seam comparisons, actual-input diagnostics and the
unchanged full-layer golden. Standalone tolerance or API spelling alone does
not establish equivalence. Record exact source-model provenance and distinguish
source inspection from an actual emulator run. Check the assignment's qualified
platform revision separately; a lock in a different local checkout does not
prove the original CI platform revision or a new emulator execution.

The WSE `pipe_sync()` helper orders native CPU transfers, which complete inline
on the invoking PE. It does not rendezvous PEs or devices. Retain explicit
Group/Block publication and acknowledgement barriers at their source locations;
do not recreate retired A2/A3 pipeline-flag identifiers to make code compile.

The native LINX trace wrapper observes actual operands: masked/padded/indexed
loads can be nonrectangular. Update capture consumers against the selected
branch's schema; never synthesize a full rectangle from declared Tile shapes.
Keep sources and input lineage in the migration handoff. Compilation, numeric
execution, synchronization and full capture are separate acceptance claims.
