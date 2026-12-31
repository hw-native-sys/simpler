# Derive two programs from one computation

## Start from the result

Two logical ranks each own contiguous FP32[8] vectors `x[r]` and `w[r]` on distinct Cores. Compute `p[r] = x[r] + k*w[r]` for integer `1 <= k <= 8`. One caller needs both shards. The second needs only `y = p[0] + 3*p[1]` on a third Core. The equations and exposed results define the operator. The distinct Core placements are deployment constraints.

- The multiply and add share a PE and have no intermediate reader. Keep both in one Kernel. Both ranks can start independently. Use separate Tasks so a transfer can follow its own producer without waiting for the other rank. A multi-Block Task can save submissions when the next stage needs every rank together. Here it would delay independent sends.
- Both the shard and the final computation fit the same local Kernel. Choose two IN vectors, one OUT and a Scalar. The leaf owns this ABI. The pair function maps logical ranks to Cores. Its caller chooses external destinations or internal roots.
- Standalone needs no pool. In the combined graph the parent moves one 32 B result per source, then reads both received Views. Moving both operands instead would double the traffic. A local Kernel plus framework transfers avoids a private protocol.
- Each source needs one 64 B reservation. Two simultaneous roots on the receiver start at 0 and 1024 B. Allow 1088 B plus two 4 B counters. These budgets, one PE and Kernel ID 0 are choices for this example.

Save the three files together in a matching Simpler environment with WSEsim, g++-15 and PTO-ISA. Run `python run.py`. Build compiles once. The combined program selects pool owners from the Core Scalars of each submission. Both Entries take `x0, x1, w0, w1` followed by two shard outputs or one final output. Scalars are `k, core0, core1` and, for the combined case, `dst`.

## run.py

```python
from pathlib import Path
from struct import pack, unpack

from simpler import Worker, WorkerSpec
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, DataType, TaskArgs, TensorArgType as T
from simpler.wse._arena import build_hbg_callable
from simpler_setup.kernel_compiler import KernelCompiler

HERE = Path(__file__).resolve().parent
RT = "host_build_graph"


def build():
    compiler = KernelCompiler("wsesim")
    binary = compiler.compile_incore(
        str(HERE / "mix.cpp"), core_type="", extra_include_dirs=compiler.get_orchestration_include_dirs(RT)
    )
    mix = CoreCallable.build(signature=[D.IN, D.IN, D.OUT, D.SCALAR], binary=binary)
    entry = compiler.compile_orchestration(RT, str(HERE / "entry.cpp"))
    pair = ChipCallable.build(
        signature=[D.IN] * 4 + [D.OUT] * 2 + [D.SCALAR] * 3,
        func_name="pair_entry", binary=entry, children=[(0, mix)], platform="wsesim",
    )
    combined = build_hbg_callable(
        signature=[D.IN] * 4 + [D.OUT] + [D.SCALAR] * 4,
        pools=((lambda a: a.scalar(1), 64), (lambda a: a.scalar(2), 64), (lambda a: a.scalar(3), 1096)),
        func_name="combined_entry", binary=entry, children=[(0, mix)],
    )
    return pair, combined


def execute(program, combined, cores, k):
    if len(cores) != (3 if combined else 2) or len(set(cores)) != len(cores) or not 1 <= k <= 8:
        raise ValueError("invalid placement or coefficient")
    src = cores[:2]
    dst = cores[2:] if combined else src
    data = [[10 * j + i for i in range(8)] for j in range(4)]
    p = [[a + k * b for a, b in zip(data[r], data[r + 2])] for r in range(2)]
    expected = [[a + 3 * b for a, b in zip(*p)]] if combined else p
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime=RT) as worker:
        worker.init()
        handle = worker.register(program)
        mem = worker.device_memory()
        shape, dtype = (8,), DataType.FLOAT32
        x = mem.alloc_local(src, shape=shape, dtype=dtype)
        w = mem.alloc_local(src, shape=shape, dtype=dtype)
        y = mem.alloc_local(dst, shape=shape, dtype=dtype)
        args = TaskArgs()
        for addr, values in zip(x + w, data, strict=True):
            worker.copy_to(addr, bytearray(pack("=8f", *values)))
            args.add_tensor(addr.tensor(shape, dtype), T.INPUT)
        for addr in y:
            args.add_tensor(addr.tensor(shape, dtype), T.OUTPUT_EXISTING)
        for value in (k, *cores):
            args.add_scalar(value)
        run = worker.submit(handle, args, CallConfig())
        run.wait()
        for addr, ref in zip(y, expected, strict=True):
            result = bytearray(32)
            worker.copy_from(result, addr)
            got = unpack("=8f", result)
            if got != tuple(ref):
                raise AssertionError((cores, got, ref))
        mem.free_local([*x, *w, *y])
        worker.unregister(handle)


if __name__ == "__main__":
    pair, combined = build()
    for placement in ((6, 2, 9), (2, 9, 6)):
        for k in (2, 5):
            execute(pair, False, placement[:2], k)
            execute(combined, True, placement, k)
```

## entry.cpp

```cpp
#include "orchestration_api.h"
#include <array>
#include <stdexcept>

namespace {
using V = simpler::hbg::Tensor;
using Pair = std::array<V, 2>;
using Cores = std::array<uint32_t, 2>;
struct Inputs { Pair x, w; };

void mix(const V &x, const V &w, V &out, uint32_t k, uint32_t core) {
    CoreTaskArgs op;
    op.add_input(x, w);
    op.add_output(out);
    op.add_scalar(k);
    WseLaunchSpec launch;
    launch.placement.emplace_back(core);
    rt_submit_wse_task(0, op, launch);
}

void mix_pair(const Inputs &in, Pair &out, uint32_t k, const Cores &cores) {
    for (int r = 0; r < 2; ++r) {
        mix(in.x[r], in.w[r], out[r], k, cores[r]);
        if (rt_is_fatal()) return;
    }
}

void combine(const Inputs &in, V &out, uint32_t k, const Cores &cores, uint32_t dst) {
    const uint32_t shape[]{8};
    const TensorCreateInfo info(shape, 1, DataType::FLOAT32);
    Pair local, received;
    for (int r = 0; r < 2; ++r) {
        local[r] = rt_wse_tensor(cores[r], info);
        if (rt_is_fatal()) return;
        received[r] = rt_wse_tensor(dst, info);
        if (rt_is_fatal()) return;
    }
    mix_pair(in, local, k, cores);
    if (rt_is_fatal()) return;
    for (int r = 0; r < 2; ++r) {
        CoreTaskArgs copy;
        copy.add_input(local[r]);
        copy.add_output(received[r]);
        rt_submit_wse_comm_task(copy);
        if (rt_is_fatal()) return;
    }
    mix(received[0], received[1], out, 3, dst);
}

uint64_t check(const V &v, uint32_t core, uint32_t pool = 0) {
    const auto win = rt_wse_local_sram(core);
    const uint32_t unit = pool ? 1 : 4, bytes = pool ? pool : 32;
    if (v.address_space != AddressSpace::DEVICE || v.manual_dep ||
        v.dtype != (pool ? DataType::UINT8 : DataType::FLOAT32) ||
        v.ndims != 1 || v.shapes[0] != bytes / unit || v.strides[0] != 1 ||
        v.buffer.size < bytes || v.start_offset > (v.buffer.size - bytes) / unit ||
        v.start_offset > (UINT64_MAX - v.buffer.addr) / unit)
        throw std::invalid_argument("invalid operand");
    const auto start = v.buffer.addr + unit * v.start_offset;
    if (start % (pool ? 64 : 4) || start > UINT64_MAX - bytes ||
        start < win.base || win.bytes < bytes || start - win.base > win.bytes - bytes)
        throw std::invalid_argument("wrong endpoint");
    return start;
}

void entry(const ChipTaskArgs &a, bool combined) {
    if (a.tensor_count() != (combined ? 8 : 6) || a.scalar_count() != (combined ? 4 : 3))
        throw std::invalid_argument("signature mismatch");
    for (int i = 0; i < a.scalar_count(); ++i)
        if (a.scalar<uint64_t>(i) > UINT32_MAX) throw std::invalid_argument("wide scalar");
    const auto k = a.scalar<uint32_t>(0);
    const Cores cores{a.scalar<uint32_t>(1), a.scalar<uint32_t>(2)};
    const auto dst = combined ? a.scalar<uint32_t>(3) : cores[0];
    if (!k || k > 8 || cores[0] == cores[1] || (combined && (dst == cores[0] || dst == cores[1])))
        throw std::invalid_argument("invalid coefficient or cores");
    Inputs in;
    Pair out;
    for (int r = 0; r < 2; ++r) {
        in.x[r] = a.tensor(r).ref();
        in.w[r] = a.tensor(2 + r).ref();
        auto x = check(in.x[r], cores[r]);
        auto w = check(in.w[r], cores[r]);
        if (combined) {
            check(a.tensor(5 + r).ref(), cores[r], 64);
        } else {
            out[r] = a.tensor(4 + r).ref();
            auto y = check(out[r], cores[r]);
            if ((y < x + 32 && x < y + 32) || (y < w + 32 && w < y + 32))
                throw std::invalid_argument("output aliases input");
        }
    }
    if (combined) {
        auto y = a.tensor(4).ref();
        check(y, dst);
        check(a.tensor(7).ref(), dst, 1096);
        rt_wse_bind_sram(5);
        if (rt_is_fatal()) return;
        combine(in, y, k, cores, dst);
    } else {
        mix_pair(in, out, k, cores);
    }
}
}  // namespace

extern "C" void pair_entry(const ChipTaskArgs &a) { entry(a, false); }
extern "C" void combined_entry(const ChipTaskArgs &a) { entry(a, true); }
```

## mix.cpp

```cpp
#include "tensor.h"
#include <cstdint>

extern "C" void kernel_entry(int64_t *args) {
    const auto &x = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &w = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &y = *reinterpret_cast<const Tensor *>(args[2]);
    const auto k = static_cast<uint32_t>(args[3]);
    const auto *a = reinterpret_cast<const float *>(x.buffer.addr) + x.start_offset;
    const auto *b = reinterpret_cast<const float *>(w.buffer.addr) + w.start_offset;
    auto *c = reinterpret_cast<float *>(y.buffer.addr) + y.start_offset;
    for (unsigned i = 0; i < 8; ++i) c[i] = a[i] + k * b[i];
}
```

## Verify both boundaries

The Host owns the Worker and disjoint allocations. Both placements run with k=2 and k=5. Reject a standalone output overlapping either input on its Core. On failure the context manager closes the Worker. Never free unconditionally after a failed wait. At `k=2` all values are exact in FP32. First and last elements are 40 and 61 for `p[0]`, 70 and 91 for `p[1]` and 250 and 334 for `y`.

Use the [capture snippet](boundary.md#collect-evidence-for-a-direct-l2-run-on-wsesim) to check two unrelated producer Tasks on both placements. In the combined case each transfer follows only its own producer. The final mix waits for both 32 B arrivals. Identify each invocation by Task and Core because all three compute Tasks use Kernel 0.
